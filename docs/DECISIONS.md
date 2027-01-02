# Decision record

Initial agreement: 2026-09-07. The user selected Python and JAX and accepted the
proposed overall direction. Use stable decision IDs; a later change supersedes an
earlier entry with a new dated rationale rather than erasing it.

Decisions D001 through D400 (2026-09-07 to 2026-11-26) are preserved verbatim in
[DECISIONS_D001_D400.md](history/DECISIONS_D001_D400.md). This file holds D401
onward. Consult [Architecture](ARCHITECTURE.md), [Current plan](CURRENT_PLAN.md),
[Roadmap](ROADMAP.md) and [Progress](../PROGRESS.md) for present scope and
priorities. From D454 onward, entries record the UTC date only (no manual
`written-at` minute timestamps; Git commit metadata records commit time).

## D401: the docs refresh and two record tidy-ups are landed; FR-43 part 3's judge is tagged; the two-version check; FR-52 and FR-65's coupling start

2026-11-26, written at 20:50 UTC. The user: "1. push 2. yes and as you and adviser see fit".

- **Landed, with no src change:**
  - **The docs refresh** (4b2ee019, tag `docs-refresh-landed-2026-11-26`):
    - The README's status sections are brought up to 26 November from PROGRESS and DECISIONS only. They keep every failure and caveat, so
      they are about a quarter longer, as the user saw in the diff.
    - FR-55 is retitled as closed until a same-patch record exists.
    - Seven feature-index rows are brought up to date, with a dated correction of D347's GPU label in D380's words.
    - `docs/README.md`'s regulation entry is updated.
  - **The rename record's tidy-up** (8b93b968, tag `id-record-tidy-landed-2026-11-26`). The move's records lagged the tree, so `id_moves.py check` had
    69 problems; it now has 0.
    - Removed: the 59 plant rows that the move rewrote, and the four re-spell pin rows whose pins went stale by decision.
    - `verify` still holds, and the landing's trial passed (76).
    - The tool's `choices_problems` lacks a guard for a completed move. That is a tooling note for later.
  - **The tier records' run folders** (d5ec298f, tag `tier3-folders-landed-2026-11-26`):
    - They are copied byte for byte to `/mnt/workspaces/Cells/tier3-records/slimming-20261126/`, and both records are repointed by exact string
      replacement.
    - The landing's trial passed (109).
    - Four `measured_provenance` roots still name the slimming's snapshots, as records of where the measurements ran.
- **FR-43 part 3's judge is tagged:** `fr43-part3-cowriters-judge-2026-11-26`, on 995e6222. The tag covers:
  - the rulings of D394;
  - the scorer that implements them;
  - the lead's three dated notes of the format samples;
  - the final sample's structure read, with no departure;
  - the rehearsal's planter (53 of CRITERIA §4's faults) and its perturbed coarsest rung, which the protocol makes the judge's;
  - 152 self-tests;
  - C0 with no fault.

  No contract change was needed. No criterion reads a refusal's message, only its kind. The rehearsal's engine runs have started.
- **The two-version check** (D397 item 4): all seven older majors are still live, so none is retired. Their uses include judged worlds, G1 and
  crossrev, FR's set, the replacement model and the GARD default. Retiring any of them waits on a move the user would decide:
  - FR-50's held-fuel worlds to the transporter's @2;
  - S3's egg after S5's Q7(b);
  - the availability law's judged worlds requalified on @2;
  - GARD's default to @2.

  The check's agent was refused writing its report as a file. The lead did not write it on its behalf.
- **FR-52's build starts** (the user's yes). A fresh builder first amends its note for D400, then builds on its own branch. It lands only after the
  co-writers' registration tag, because it changes the operator that comparison runs.
- **FR-65's coupling step** (D375 Q1 (b)) shares `contract.py` and the composition table with FR-52, so for now it is a design section only. Its code
  starts once FR-52 lands.

## D402: FR-43 part 3's co-writers comparison is registered; a late build tag disclosed; a run-view defect in FR-51's block; FR-45's first rulings and contract; FR-52, FR-50 phase 2 and FR-65's coupling decided

2026-11-26, written at 21:41 UTC, before any registered table of FR-43 part 3 exists.

- **FR-43 part 3, the co-writers' registration** (its protocol's §5 and §6):
  - **The judge's tag** `fr43-part3-cowriters-judge-2026-11-26` (995e6222) covers:
    - the lead's rulings of D394;
    - the scorer;
    - the lead's three dated notes of the format samples, the last from the exporter after D400;
    - the final sample's structure read, with no departure;
    - the rehearsal's tools;
    - 152 self-tests;
    - C0 with no fault.
  - **The build tag** `fr43-part3-cowriters-build-2026-11-26` (458302ba) was made after the judge's tag, against the protocol's order (step 4
    before step 5). Its commit predates the judge's tag, and its sample was hashed and read before it. The slip is the lead's.
  - **The rehearsal** (CRITERIA §10) ran all 132 invented runs from a clean snapshot of 458302ba. The lead hashed the tables before the judge
    opened them.
    - 2,646 of 2,646 honest entries pass, as do all 6 families and all 3 arms.
    - 20 of 20 plants are caught, and 53 of 53 planted faults are flagged as §4 says.
    - The perturbed coarsest rung owes the retry, and passes after it.
  - **The registration tag** `fr43-part3-cowriters-registered-2026-11-26` is on 2421e9e9, the lead's merge of the build and judge tags.
    - All four tags are its ancestors.
    - Nothing differs from the build tag under src, tests, scripts or the builder's files.
    - The spec is the criteria tag's plus the three notes, and the references are their tag's.
    - Its message carries five disclosures made before any table: the late build tag; the lead's hash record made after the judge's first C0
      pass; the trace counts added after the criteria tag (D397, D400); the builder's reading of the two invented files; the rehearsal's result.
    - The runs' snapshot is the lead's (`snap-2421e9e9`, clean, empty patch). Its SNAPSHOT.json records 2421e9e9.
  - **The strings note** (c6549cd1, tag `fr43-part3-cowriters-strings-2026-11-26`) follows the registration tag.
    - It was parsed from the snapshot first: 282 runs, none refused.
    - It equals the rehearsal's list, and the protocol's §3 models through the rename map.
  - The 250 registered runs are running from the snapshot. No retry run is made before the judge's `retry_owed.json` exists and the lead has hashed
    it.
  - A fresh, independent checker is building its own recomputation (step 9).
- **A defect in FR-51's landed block, metadata only.** `run_view.prepare` refuses to write a run view for any blocked world that declares no kind:
  "declares no axes, unit or layer for its field channel_unblocked_fraction". `InnerImplementation` folds `view_declarations()` only where kinds are
  declared.
  - No program, number or record is touched, and FR-51's judged result stands.
  - FR-50 phase 2 found it by a probe and confirmed it by running the writer. The fix lands with that build, with one row.
  - FR-30's series-gate refusal is by design (D262).
- **FR-45, the lead's first rulings** (`/mnt/workspaces/Cells/fr45-readings-20261126/RULINGS-1-2026-11-26.md`):
  - **Q7:** the registration binds at the protocol's own tag, still to be made at a head that merges the amendment-3 spec, references v2 and
    main's `agreement.py`. The 23 November tag 6e92d0ec is a waypoint.
  - **Q8:** P5 on W7 is scored on C6 and C4a (CRITERIA:125, D371). The references hold both.
  - **Reading 2:** P5 and P7 are caught only when both their named criteria fail; P3 and P6 are caught by either.
  - **The engine-table contract** the registration lacked is written as `validation/fr45/spec/TABLE.md` on branch `fr45-contract`. Its author, who
    is not the builder, printed reference values from four files once by mistake. That is disclosed in the contract's §15.
    - The authorship stands, because only the references agent is bound to blindness, the contract fixes formats, and no number in it comes from
      those values.
    - A fresh reviewer who has seen no value reads it before the binding tag.
  - The remaining readings and the contract's eight decisions come before that tag.
- **FR-52's build** started at the user's word. Its note gains §9 for D400.
  - The qualification world joins crossrev's `qualification` set.
  - At a division, the partition's finiteness check reads the cohort record. That is stated, and it refuses only after an engine fault.
  - It lands after the co-writers' registered comparison.
- **FR-50 phase 2's plan is approved:** one-way records for @3's routes, faces and channels, the channel split built from `channel_rates`' own factors.
  - No new registration is needed: `fr50-one-way-records-v1` §3 and the tagged judge's `--phase 2` cover it.
  - The kinds' records are refused under `execution.projective`.
  - The price is 3.25 to 3.75 agent-days. FR-64 waits for it.
- **FR-65's coupling step** is designed (§11 of its note, branch `fr65-coupling`). The user left its two questions to the lead and the adviser.
  - **Every read site,** each with a row planted at the starting volume; a site with no such row stays refused.
  - **Both versions,** with @1's program unchanged as a claim until the round's pair check.
  - D244's Q2 was the user's, so the site source's concentration beside water stays as declared, and refused.
  - The price is 2.1 to 3.05 agent-days, against D375's 2 to 2.5. Its code waits for FR-52's landing, since the two share `contract.py`.
- **Five stale watcher shells,** left by agents of 25 November and polling for files that will never appear, were stopped.

## D403: FR-43 part 3's co-writers registered comparison passes; the judge and the independent checker agree

2026-11-26, written at 22:22 UTC.

- **The verdict: pass.** The registration is `fr43-part3-cowriters-registered-2026-11-26` (2421e9e9), with its strings note
  `fr43-part3-cowriters-strings-2026-11-26`.
  - All three arms pass: W5, second order beside the reactions; W5-exact, exact event times at constant rates; W6, second order beside the gene unit.
  - All six families pass, in both declared orders of each arm.
  - All 20 plants are caught, and no retry was owed.
  - The judge's first pass (from the registration snapshot, `fr43-cowriters-judge-20261126/registered-2421e9e9/first/record.json`, sha256
    f93041e6…) scores 5,230 entries, all passing, with no flag.
  - C0 finds no fault in the references.
- **The independent checker agrees.** Its own code was frozen before it read the table (`fr43-checker-20261126/MANIFEST-before-table.json`), and it
  recomputed from the hashed table and the references alone. It then compared entry by entry with the judge's record, with no disagreement.
  - The judge's 5,230 entries cover the checker's 5,206 one to one. The other 24 are the Lie runs' D entries, which the checker applies as P3's
    scorability condition (ruling 6d), with the same outcome.
  - The S entries, pairs, rungs, R entries and plant statistics are equal to the last bit.
  - Two differences decide nothing. P4's recorded planted distance differs by about 2e-10 relative: the published shift against an RMS of the
    shifted times, both caught. Identity residuals differ at rounding level: rationals against floats, with a worst ratio of 0.0024 of the bound.
- **The order of work kept** (D394, D401, D402):
  - the lead hashed the references, every format sample and the table before the judge opened them, and hashed `retry_owed.json`;
  - the 250 runs ran cold and one-threaded from the lead's clean snapshot of the registration commit, 21:33–22:08 UTC;
  - every record names that commit;
  - the strings note was parsed from the snapshot before it was committed.
- **Disclosed:**
  - the build tag was made after the judge's tag (D402);
  - the lead's references hash record was made after the judge's first C0 pass;
  - the trace counts were added to the engine after the criteria tag (D397, D400), so the counts check tests the engine's own record;
  - the builder read the two invented input files that its SPEC requires;
  - the lead's hash file showed the checker the judge's empty retry list before its run, and it opened neither file.
- **What this pass does not show** (CRITERIA §11, protocol §9):
  - the choice of a channel, since each site's two subunits alternate;
  - a timing or amount error below τ;
  - the order of `made` and `exits`, judged by size alone;
  - books formed from rows;
  - the order of W5's reactions' own half-step;
  - an engine's error above the registered ladder, or at λ·dt of order one;
  - W5-exact's amounts;
  - anything the engine records but the table does not.

  The claim holds for the registered worlds and ladders on CPU.
- **A follow-up for the exporter, which decided nothing here.** A row-check failure is classed `check` only when a frame named `check_values` is in
  the traceback; otherwise it becomes `domain`, a refusal instead of a D fail. No run was refused. The builder fixes it before the exporter is reused.
- **Landed with this entry:** the registration branch, which carries the builder's worlds, exporter and Lie patch, the judge's reader and scorer
  with the lead's rulings, the references, the spec with the lead's three dated notes, and the strings note, under `validation/fr43_part3_cowriters/`.
  It changes no src file.
- **Next:** FR-52 may land after its own D148 round, now that this comparison is judged (D401).

## D404: FR-52 is landed; crossrev's record renewed for it

2026-11-27, written at 00:13 UTC.

- **Landed** at ab8b599c (tag `fr52-landed-2026-11-27`), from 56502459, after the co-writers' registered comparison was judged (D403, D401). The
  landing's trial ran the three changed test files and the guard set: 292 passed.
- **What it builds** (D371, D375, D377; the note `docs/PASSIVE_COHORT_DESIGN.md` with its §9 for D400 and §10 as built):
  - `cells.operator.integer_unit_population@1` gains, in place, an optional `cohorts` key. Its engine record, kept at each event, holds the expected
    surviving initial and newly assembled units per label, and a host readout reads it.
  - The kernel is `src/cells/numerics/unit_cohorts.py`.
  - The independent reference, `validation/fr52_cohorts/`, never imports the kernel. It rebuilds counts from the declared stoichiometry and
    checks them against `integer_trace_counts` at every event.
  - The world `FR52_cohorts` joins crossrev's qualification set.
  - D400's pair check is now a committed tool, `validation/fr43_part3/pair_check.py`.
  - Where no cohort is declared, the record is zero-size and every value is unchanged. At a division, the partition's finiteness check reads the
    record; that is stated, and it refuses only after an engine fault.
- **The D148 round** on 56502459 (main 10225759 merged), against 10225759:
  - the derivative programs: every program file identical;
  - the pair check: every field equal at every step in D400's nine worlds, and the eliminated programs identical in eight. The dividing world's
    step adds only that finiteness test;
  - FR's set passes;
  - crossrev: identical apart from the co-writer world's four program texts and bindings, and `FR52_cohorts`'s nine new files;
  - G1: 113 of 113;
  - tiers 1 and 2: 495 files, none changed;
  - FR-43 part 3's evidence is byte-identical, the twins hold, and the tier-3 statistics file passes;
  - test IDs: 79 added, none removed.
- **The builder stopped one of its own lane-A units.** At 23:23 the unit was running tiers on a tier record that would have skipped FR-52's two
  test files, so its result could not have been used. The lead rules the stop right: it ended a gate run with a wrong record, not a science run.
  The correct run followed at once.
- **Crossrev's record** (`record-cda5dc82`): the co-writer world's five changed files are renewed, with the old ones kept in
  `reactions-superseded-20261127/`, and `FR52_cohorts` adds nine files to `qualification/`. The renewal is dated in
  `RENEWAL-20261127-fr52-cohorts.txt`. The renewal's 18 files are byte-identical to the round's own crossrev output, as the lead checked. The renewed
  G1 saves stay beside G1's record.
- **Next:** FR-65's coupling step, whose code is built, reruns D327's sequence probe with FR-52 landed, then takes its D148 round. FR-50 phase 2's
  round is running.

## D405: FR-50 phase 2 is landed, its judged comparison passing; FR-45's second rulings, after a fresh review of the contract

2026-11-27, written at 01:47 UTC.

- **FR-50 phase 2 landed** at d92403cc (tag `fr50-phase2-landed-2026-11-27`), from aede3147. The landing's trial passed 239 tests.
  - **What it builds:** an optional `one_way_records` key on `cells.model.resolved_pump_tissue@3`, for membrane routes, junctions, uncharged faces
    and channels. The channel split comes from `channel_rates`' own factors. D402's plan and rulings 1 to 7 apply.
  - **D402's run-view fix:** wherever the run-view declarations add something, they are folded in.
  - **Disclosed:** two water spec files each carry the new model field, so that water worlds parse.
  - **The D148 round** at 42d9719c, against 10225759, passes: crossrev 11 of 11 identical, G1 113 of 113, tiers 1 and 2 with 0 changed, and
    tier 3's water and replacement files.
  - **Stacked on main with FR-52** (D229 rule 2), at 070720ac:
    - crossrev and G1 identical;
    - tiers 1 and 2 had one failure: the old-spelling guard caught a bare ID in the new D327 rows;
    - the test-only fix, aede3147, passes that guard, its file and the guard set;
    - beside `cohorts`, the new records are refused by name: they stand next to `cells.operator.integer_unit_population@1` until a world
      qualifies the pair (D327).
  - **The judged run** of `fr50-one-way-records-v1 --phase 2` ran once, at aede3147, from a clean snapshot, on the timed cores, in phase 1's
    form (D363). It used the tagged judge and erratum 1, and took the references by `git archive`. It **passes**: E1 to E6 are inside their
    bands, all four plants are caught, and all four E5 refusals pass. The verdict's sha256 is ad6f2505…, as the lead hashed it.
  - **Next:** FR-64's build follows, once the lead has ruled its new note's questions (D399). FR-65's coupling step merges main and reruns
    D327's probe against the new records. Its D148 round runs after tonight's nightly.
- **FR-45's contract had a fresh review** by an agent that has seen no reference value (`/mnt/workspaces/Cells/fr45-contract-review-20261127/`).
  It found 7 blocking problems, 14 should-fix and 14 wording points, and it confirmed that it never saw a draft of the rulings.
- **FR-45's second rulings** are `/mnt/workspaces/Cells/fr45-readings-20261126/RULINGS-2-2026-11-27.md`, hashed with their census at
  01:08 UTC.
  - **Coverage:** the remaining readings, the contract's eight open items, and every review finding. 34 of the 35 findings are accepted; S1
    is not needed.
  - **A census** of the tagged reference files records keys, types, counts and words, never a result. It shows:
    - no compared pair or heat is above the convergence threshold;
    - every catching plant entry is sized above one bound (P4 is caught by its verdict);
    - the invented sample shares no result with the registered files.
  - **The two rules:** on an honest run, a missing or faulty entry fails its criterion. On a plant run, it is not caught.
  - **Plants:** each registered entry, and each variant, must fail. Only a named `check` refusal catches. The honest run's same entry must
    pass.
  - **New for the user to know:** a registered world first runs in the judged run itself. The builder develops and tests on invented worlds
    only.
  - **Next:**
    - an editor that has seen no value applies the rulings to the contract, and writes the format sample and the expected-inputs file;
    - the reviewer then reads the whole final contract;
    - then come the binding tag and the build.

## D406: FR-64's rulings and its note on main, its build held for the queue; FR-45's contract after three reads and a source check; questions for the user

2026-11-27, written at 03:00 UTC.

- **FR-64.** The lead's rulings are `/mnt/workspaces/Cells/d172-restructure-20261115-01/fr64-rulings-20261127.md`.
  - **The note's rulings:** questions 1, 4 and 5, options O1 to O4 and the retired fallback are ruled as the note recommends.
  - **Added by the lead:** a D327 check for FR-50 phase 2's channel records on a shifted population, and port checks of FR-51's and FR-50's
    judges on the translated drivers. Those port checks compare rows byte for byte, base against head; the registered verdicts stay D363, D377 and
    D405.
  - **The plan step** re-read the note against main 7149f90a. Its seven questions are ruled.
  - **The note is on main** (9664c46f, `docs/FR64_VOLTAGE_SHIFT_DESIGN.md` §17), replacing the earlier one.
  - **The price** moves to 5.45 to 6.7 agent-days, for the pair's check, the port-check harness and the shared matrix files.
  - **The build is held before any code.** D393's queue puts liquid routing before FR-64.
- **FR-45's contract** (branch `fr45-contract`) had three reads by an agent that has seen no reference value. Each finding is ruled in RULINGS-2 §7
  and §8 (`/mnt/workspaces/Cells/fr45-readings-20261126/`).
  - **A source check** confirmed from `src/` that the engine holds SPEC's units natively. It was made by a reviewer who is not the builder.
  - **It found what the contract lacked:**
    - every world needs host entities: a held bath, a walled cell and contact patches, the form main's wash fixtures run;
    - three declarable keys move a check's bound (the material tolerance, the solver, `energy_check`), so the run's execution record is fixed and
      compared;
    - two one-population set names need a fixed map.
  - **The lead's cross-check** compared the expected-inputs file with the references' own echo of the inputs, printing key paths only: 444
    comparisons, no real problem. The reviewer typed SPEC's inputs again independently: no difference.
  - **The binding tag** waits for the third round of edits and its read. It is not made tonight.
- **The first-run rule (RULINGS-2, Who c):** a registered world first runs in the judged run itself. The builder develops and tests on invented
  worlds, and a parse-only pass is not a run.
- **For the user:**
  1. **FR-64's question 2.** Keep `cells.model.resolved_pump_tissue@3` and the block law's @1 when FR-51's `reference` key moves, refusing the old
     key by name? The lead recommends yes: it changes a spelling, not a meaning, as the rename did. The landing waits for the answer.
  2. **The queue.** May FR-64 build in parallel with liquid routing, which is ahead of it (D393) and not yet started? Or should it wait?
  3. **X2 (D224).** D224 makes X2 a check that registered and judged runs must select, each with its own cap.
     - Since D224, only FR-8's and XC0's runs selected it; ten other registrations did not.
     - On FR-45's path X2 would count nothing, since the ligand bookings are exact.
     - The choice: amend FR-45 with a cap and re-tag it before any registered run, or waive X2 for it. Then there is the wider question of the
       other registrations.
     - X2 blocks FR-45's judged run, not its tag.
  4. **A refused write.** The harness refused a subagent's report file ("subagents should return findings as text"). The lead did not write it
     for the agent; its findings came back as text and are in the lead's log. The lead holds this for the user's word.

## D407: FR-65's coupling step is landed; tier 3's record refrozen for its four files; FR-45's contract nears its tag

2026-11-27, written at 04:09 UTC.

- **The coupling step landed** at 00cfbda1 (tag `fr65-coupling-landed-2026-11-27`), from ae26d6e6. The landing's trial passed 318 tests.
  - **What it builds** (D375, D402): R2′ in the operator contract, and the coupling's version 1.1 in both versions. These read the current cell
    volume beside water, with their refusals by name. Every read site has a row planted at the starting volume.
  - **Sequences:** 32 are newly admitted, and none is lost.
  - **D327, as the change that lands second:**
    - nothing newly parses beside FR-52's `cohorts`;
    - beside FR-50 phase 2's records, the coupling with water and @3's own records is refused by name.
  - **The D148 round** at 7cce9790, against 7149f90a, ran after tonight's nightly passed:
    - crossrev 11 of 11;
    - G1 113 of 113;
    - tiers 1 and 2: 497 files, none changed;
    - FR's set passes;
    - tier 3: 13 files exit 0;
    - the derivative programs are identical;
    - the pair check of 21 coupling worlds is identical against main and against 10225759;
    - the planted controls are caught as recorded, with records bit for bit those of 10225759.
  - **Disclosed:**
    - the controls file's signature change under R2′;
    - the timed cores' idle-check sample. Contention only adds time, and every file stays in tier 1;
    - a docs commit after the round;
    - tier 3's record refrozen for the step's four files (this decision): one renamed ID, six added, seconds under lane load, and 4 of 90
      entries changed. The evidence is in `/mnt/workspaces/Cells/tier3-records/fr65-coupling-20261127/`.
- **FR-45's contract** (`fr45-contract`) had a fifth read with no blocking finding. RULINGS-2 §10 settles its six should-fix points, from the
  source check's answers:
  - the execution record compares declared keys only, never the engine's computed allowances, which follow each run's state;
  - every ion's permeability is fixed at 0.0 on every patch. The source check ran this bath form at every registered size, and W2's shape
    through a wash keeps every ion amount exactly constant;
  - the solver is spelled `cells.solver.imex_ars222_face_electromigration@1`, as `definition` records it.

  The editor applies §10, and the binding tag follows its read.

## D408: FR-45 is bound by its protocol's tag

2026-11-27, written at 04:27 UTC.

- **The tag:** `fr45-protocol-registered-2026-11-27`, an annotated tag (object 8e26dff4) on f30b1512. It is pushed with branch `fr45-contract`.
- **What it binds:**
  - the amendment-3 spec (98cd33db);
  - references v2 (b62ce23c);
  - main's `agreement.py` (blob c29f2771);
  - the engine-table contract `validation/fr45/spec/TABLE.md` (dated 26 November and changed seven times on 27 November), with its
    expected-inputs file, an engine-table format sample written by an agent that is not the builder, and byte copies of the lead's rulings in
    `validation/fr45/spec/rulings/`.
- **The tag of 23 November** (6e92d0ec) was a waypoint (RULINGS-1, Q7).
- **Before the tag:**
  - **Six reads** of the contract were made by a reviewer who has seen no reference value. Each finding was ruled in RULINGS-2 §7 to §11. The
    reviewer twice typed SPEC's inputs again independently, with no difference.
  - **A source check** was made against `src/` by a reviewer who is not the builder (D406, D407).
  - **The lead's census and cross-check** printed no value.
  - **A trial merge onto main** e008df81 was clean, and its guards, `test_model_table.py` and `test_declarations.py` passed (81).
  - **The lead's hash record** is `/mnt/workspaces/Cells/d172-restructure-20261115-01/fr45-binding-tag-hashes-20261127.json`.
- **What follows:**
  - **The build.** A registered world first runs in the judged run; the builder works on invented worlds. The build's tree holds none of
    `validation/fr45/references/`.
  - **The registration reaches main** by the lead's merge of this tag after the build lands, before the judged run.
  - **Before any registered run,** the contract's addenda: the refusal mapping, the list of checks, the execution record, the plants' changes, and
    the host-entity values. Each is confirmed where the contract says so, and hashed.
  - **The judged run.**
  - **X2** (D224) is the user's to settle before the judged run: a cap and a re-tag, or a waiver.

## D409: FR-45's build: the plan's questions ruled, the engine built and its D148 round passing; a stale crossrev record renewed; a gap in results_baseline

2026-11-27, written at 09:14 UTC.

- **FR-45's build plan** (`/mnt/workspaces/Cells/fr45-build-20261127/PLAN.md`) re-read the design note after three landings.
  - **The lead's rulings** are `/mnt/workspaces/Cells/d172-restructure-20261115-01/fr45-build-rulings-20261127.md`.
    - θ on a shared set takes the note's form. It differs from B_b/S_s only by the moiety residual, which C9 carries.
    - D327's admissions are the note's §15 partners, each with its check. Everything else beside site sets is refused by name, internalisation
      anywhere in the world included.
    - The stage name is host-side, with the stricter verdict.
    - The host values are the wash fixtures' form.
    - There is a dress rehearsal before the addenda.
  - **The price** is about 10.25 to 12.75 agent-days, against the design's "about 4". Most of the difference is the registered comparison's
    tooling. It is reported to the user.
- **The engine part** is built on branch `fr45-build` (a225d106; the round ran on c968a22f).
  - **It adds:** shared site sets in `cells.operator.site_occupancy@1`, widened in place behind a static switch, with the first-stage step report,
    the stage identification and a per-set free-site readout.
  - **X2 beside sets** is refused at binding. The user's open X2 question (D406) may reverse that.
  - **Three new compiled files:**
    - `test_site_competition_runs.py`, in tier 2 (42 s);
    - the batch file (70 s) and the partners file (82 s), placed in tier 3 by the lead's ruling, to keep the routine gate's cost down (D224).
  - **Its D148 round passes,** main c7ba9fd8 against the head:
    - the first probe: all 31 site worlds have identical programs after dead-code elimination, and equal fields at every step;
    - crossrev: exactly the 10 declared files of FR-3's two site worlds differ (the bindings' four zero-size leaves);
    - G1: 113 of 113;
    - tiers 1 and 2: 498 files, none changed;
    - FR's set passes;
    - the 31 site worlds' run paths are identical at both revisions;
    - the invented set world's five paths agree;
    - the two tier-3 files pass;
    - test IDs: 46 added, none removed.
  - **The judges' derivative programs step,** which D327 asks for before the renewal, is held. The plan step's one search for the tool was refused,
    and that is with the user (D406). The engine's landing waits for it.
- **A stale crossrev record, renewed by the lead.** `record-cda5dc82`'s acceptances held two checked-step files from before the cleanup's charge
  rule (e7871b95; D387 step 0; D390's eight programs): `fr1_load_and_degrade` and `fr1_load_and_react`.
  - They are renewed from main c7ba9fd8's own crossrev output, with the superseded files kept. The note is `RENEWAL-20261127-acceptances-charge-rule.txt`.
  - Every other file of the two worlds already equalled the record.
- **A gap in `validation/results_baseline.py`.** Its `flatten` saves nothing for checkpoints held as jax arrays.
  - **What was never compared:** `runner.run`'s, `run_windowed`'s and `run_batch`'s final states, in every run-paths comparison it makes, G1's
    included.
  - **What still covers those paths:** their histories are saved and compared, and the pair check's full-recording windows cover `run_windowed`.
  - **The fix:** save jax arrays as arrays, then renew G1's c1 at a known revision. It is proposed to the user.

## D410: the user's answers on the seven questions (D406, D409), with the adviser; the crossrev record re-baselined

2026-11-27, written at 10:53 UTC. The user: "Sounds good on your suggestions for all 7 but please get adviser also in on it". The adviser was in.

1. **FR-64's question 2:** keep `cells.model.resolved_pump_tissue@3` and the block law's @1, and refuse FR-51's old `reference` key by name. FR-64's
   note (§17.1) and its index row now say so.
2. **The queue:** FR-64 builds now, in parallel. Liquid routing's proposal is still owed, and this does not start it.
   - FR-45's engine lands first and also changes the matrix files, so FR-64 takes `pump_composite.py`, `composition_matrix.py` and
     `PUMP_COMPOSITE.md` only after it.
   - FR-64's D327 list gains "a declared shift beside site sets".
3. **X2 (D224) had no suggestion to approve, so it is asked again with one.**
   - **The recommendation:** waive X2 for FR-45. It fits what is tagged and built: the contract fixes "no `energy_check`", and the engine refuses X2
     beside sets. On FR-45's path X2 counts nothing.
   - **The alternative:** select X2. That needs a cap, a contract change, a re-tag and X2 qualified beside sets.
   - **The ten other registrations** that did not select X2 are a separate question. They are being listed with their solvers and judged dates,
     since X2 covers ARS(2,2,2) only.
   - X2 blocks only FR-45's judged run.
4. **Refused actions.**
   - **(a)** A subagent's report file refused by the harness: its findings as text are enough, as the user agreed.
   - **(b)** The derivative-program tool: the lead read its path from FR-65's round scripts (`final-gate-20261126/tools/derivative_programs.py`,
     through `derivative_side.sh`). It traces only through the stationary analysis, which refuses composite worlds. And no file of FR-3's judges
     (`validation/fr3/`) uses the stationary analysis or a derivative program. So D327's clause "whether FR-3's judges take derivative programs" is
     answered no, and D148's derivative criterion holds with nothing of FR-45's to compare. The step runs for the record.
5. **FR-45's price:** continue at about 10.25 to 12.75 agent-days. The tooling reaches the contract's §12.3 step 5 early, where contract errors
   surface while an erratum is still allowed.
6. **FR-64's price:** 5.45 to 6.7 agent-days.
7. **`results_baseline`'s gap:** fixed and landed on its own, after FR-45's engine.
   - Checkpoints held as jax arrays are saved as arrays, with a planted row in the existing test.
   - G1's c1 is renewed additively: every existing array byte-identical, with new keys only.
   - The lead confirmed the gap on c1: a world's `final` holds only `final.time` and `final.step_index`.
- **The crossrev record, re-baselined** (`record-cda5dc82`, `RENEWAL-20261127-full-rebaseline.txt`).
  - **Why:** the adviser asked for the whole record to be compared with main's own output. It had fallen behind in about 222 files across ten
    sets: device-check and step-program texts, rhs texts, and one layout key. Earlier renewals patched only each landing's changed worlds.
  - **No value changed:** in the four differing replication npz files, all 153 arrays are bit-identical, and one layout key is added.
  - **Done:** 195 files in ten sets now equal main c7ba9fd8's output, with the whole previous record kept in
    `record-cda5dc82-superseded-20261127-full/`.
  - **What the gate uses:** only the record's listing, which is unchanged. Rounds compare main against the head afresh.
  - **Not done:** `replication/` (27 files) is read-only since 18 November and was left untouched. Whether to renew it is the user's.
  - **A correction:** D409's two-file renewal and its attribution to e7871b95 rested on the builder's reading. The whole-record comparison
    supersedes both, and no file-by-landing attribution is claimed.

## D411: FR-45's engine is landed

2026-11-27, written at 11:02 UTC.

- **The landing:** de72e530 (tag `fr45-engine-landed-2026-11-27`), from 465cc836. The landing's trial passed 384 tests.
- **What it builds** (the design note approved in D327; the build rulings, D409):
  - shared site sets in `cells.operator.site_occupancy@1`, widened in place under D148 behind a static switch;
  - one free-site count per set as state, the stage condition summed per set, heat booked once per set at each facing node, and a moiety ledger
    per set;
  - W5's first-stage report, the stage identification and a free-site readout.
- **The D148 round passes** (D409, and the derivative step since):
  - the judges' derivative programs: 261 files identical. FR-3's site worlds are refused by the stationary analysis at both revisions, and FR-3's
    judges take no derivative program (D410).
- **Crossrev's record:** FR-3's two site worlds are renewed (10 files) at this landing, with the superseded files kept.
- **Tier 3:** its record gains the two qualifying compiled files, placed there by the lead's ruling. Tiers 1 and 2 fold the four other files.
- **Next:**
  - FR-45's registered-comparison tooling, on a new branch from main, reaching the contract's §12.3 step 5 first.
  - FR-64 may now merge main and take the matrix files.
  - The `results_baseline` fix lands on its own.

## D412: X2 is waived for FR-45, and D224's X2 rule is narrowed; the crossrev record's replication set is renewed

2026-11-27, written at 11:09 UTC. The user: "1. As yoiu suggest 2. as you suggest".

1. **X2 (D224).**
   - **FR-45 waives X2.**
     - This fits what is tagged and built: the contract fixes "no `energy_check`", and the engine refuses X2 beside sets.
     - On FR-45's path X2 would count nothing, since the site heat is booked exactly and no ion moves.
     - No re-tag is needed, and FR-45's judged run is no longer blocked by X2.
   - **D224 is narrowed from here.** A registration must select X2 only when its criteria judge energy readouts (heat, free energy or an energy
     identity) on ARS(2,2,2) worlds; elsewhere X2 is optional.
   - **The listing behind it:** of the ten registrations since D224 that did not select X2, only FR-25 (inconclusive), FR-38's first comparison
     (failed), FR-38 v2 (passed, D381) and FR-43 part 2 (passed, D324) judge energy readouts on ARS(2,2,2). The rest judge none, or run on other
     solvers.
   - **A confirmation for the two that passed:** FR-38 v2's and FR-43 part 2's judged worlds run once with X2 on, as development runs, not a
     re-judging, against X2 off at the same revision.
2. **The replication set.** Crossrev's record's `replication/` is renewed from main's own output: 27 files, with the previous ones kept.
   - The folder was made writable for the copy, then read-only again.
   - Its four npz files differ only by one added layout key, and all their arrays are bit-identical.
   - Every set of the record now equals main's crossrev output, FR-45's landing renewal included.

## D413: the results_baseline fix is landed, and G1's c1 is renewed additively

2026-11-27, written at 12:55 UTC.

- **Landed** at 8381f54f (tag `results-baseline-final-state-landed-2026-11-27`), from 3961cafb. The landing's trial passed 307 tests.
- **The fix** (D410): `validation/results_baseline.py` now saves a checkpoint held as jax arrays.
  - Every G1 world had lost its final state, as had run-paths' `run`, `run_windowed` and `run_batch`. Histories were saved and compared all along.
  - A planted row fails before the fix and passes after.
- **G1's c1 is renewed** by D307's sequence on lane A: `global-charge-bound-20261122/c1-813dd072/`, read-only, with a renewal record.
  - Rule A: all 13,902 old arrays are byte-identical. Rule B: all 3,733 added final states equal their run's last history row, bit for bit.
    Rule C: the scalar paths are equal. No exception.
  - `gate.sh` and `cache_qualify.sh` point to it.
  - The additive check enters the checkout as `scripts/gates/c1_additive_check.py`, with a row of five planted faults.
- **The final gate** at the pointer commit: G1 113 of 113, with final states compared, and the full tiers (498 files, none changed).
- **Noted:**
  - `channel_activity` is now filled. No gate passes `--padding`.
  - `legacy_port`'s compare takes the union of keys, so across tool versions compare only the old keys.
  - `cache_qualify`'s default trees predate D305 (pre-existing).
  - The workspace tool `final-gate-20261126/tools/g1_run.sh` still names the old c1. Rounds copy it with the new path; the original is cited
    evidence and stays.
  - `test_results_baseline.py`'s row (11 to 13 tests) is folded by the next measurement.
  - The scope map is refreshed by the nightly, and heads in flight merge main before their gate.

## D414: the X2 confirmation of FR-38 v2 and FR-43 part 2; a refinement of D412's X2 rule for the user

2026-11-27, written at 13:17 UTC.

- **The confirmation** (D412): FR-38 v2's and FR-43 part 2's judged worlds were run with X2 on and off, at one revision (a clean snapshot of main
  4fd3d042), as development runs.
  - The cap was 2e-3, FR-8's. Nothing was tagged or re-judged.
  - The evidence is in `/mnt/workspaces/Cells/x2-confirmation-20261127/`.
- **No honest result changes.**
  - Every honest value is bit-identical with X2 on, and every honest criterion's verdict is unchanged.
  - No run is refused by the cap. The largest Σ|a|/F on an admitted run is 2.67e-7, and on most runs X2 counts no step at all.
  - The X2-off runs reproduce D381 and D324 in every number.
- **X2 refuses planted runs.** Six plant runs are refused by its whole-run order condition, because a plant breaks the integrator's error order.
  - **FR-38 v2:** P9 is caught by that refusal instead of in amounts, and the verdict is unchanged. Its judge leaves the refusal to the checker to
    confirm.
  - **FR-43 part 2:** C2.8's rule requires the V0 plants' miss to show in amounts, not only in energy. X2's refusal pre-empts that, so C2.8 would
    turn from pass to fail on plant scoring alone. With X2 on the honest runs only, it would pass.
- **For the user, a refinement of D412's rule:** where a registration must select X2, it applies to the honest runs. Plant runs follow the
  registration's own plant rule, unless the registration states otherwise.
- **A separate finding:** FR-38 v2's frozen builder no longer runs on main as registered.
  - The ID move rewrote its shared helper, so its definitions mix spellings, and main refuses the old ones (D345).
  - The confirmation translated them at the parse (D371 Q7) and restored the registered spelling in the records. All 86 equal the registered
    definitions.
  - D381 stands at its own revision.

## D415: FR-45's tooling is landed, and its registration is merged into main

2026-11-27, written at 13:23 UTC.

- **The tooling landed** at 60b276ef (tag `fr45-tooling-landed-2026-11-27`), from d09b6544, with no `src/` change. The landing's trial passed 140
  tests.
  - **What it adds:** `validation/fr45/`'s worlds, driver, exporter, plants and judge, built to the contract.
  - **The contract's §12.3 step 5:** the exporter's output matches the format sample in structure, and the plant rule finds no departure.
  - **The dress rehearsal,** on 23 invented runs: all 15 criteria pass and all nine plants are caught, and a damaged copy fails as it should.
  - **The lead's readings for the edge cases** are in `fr45-build-rulings-20261127.md`, among them G's call form. The lead smoke-tested it as a
    non-builder, with invented amounts.
  - **Tests:** `test_fr45_judge.py` in tier 1 (0.62 s), and `test_fr45_driver.py` in tier 2 (37.9 s), both measured cold on the timed cores.
- **The registration is merged** into main at b3a5ec0b, from the tag `fr45-protocol-registered-2026-11-27`: 44 files, each equal to the tag's
  blob. The build's tree held none of them until both landings were in (D408).
- **Next:**
  1. the parse-only passes, for the execution record and the host-entity values, never of W1eq;
  2. the contract's addenda: the refusal mapping, the checks list, the execution record, the plants' changes and patches, the host values and
     the floors;
  3. their confirmation by a reviewer who is not the builder (N1, N2, B4);
  4. the lead's hashes;
  5. the judged run.

## D416: FR-45 v1's judged run passes

2026-11-27, written at 14:57 UTC.

**FR-45 v1, several ligands competing for one shared, wash-retained site capacity, passes its registered comparison.**
All 15 criteria pass on their 904 entries, and all nine plants are caught. The verdict's total of 1,024 entries also
counts 120 baseline-only entries, which serve the plants and are not tallied by the criteria. Every one of them passed.
No entry failed, was unformed, was faulted or was inconclusive, and the judge found no fault. X2 was waived for this registration (D412).

- **The addenda** landed at 0c888d9a (tag `fr45-addenda-landed-2026-11-27`), after the parse-only passes of twelve
  registered worlds (W1eq never). There are six: the refusal mapping, the checks list, the execution record, the plants'
  changes and patches, the host-entity values and the species floors.
  - A reviewer who is not the builder confirmed them against `src/` (N1, N2, B4).
  - The review found one driver bug: a failure was named by message prefix, so `electrode_work`'s was named
    `electrode`. Failures are now named by the engine's exact message, with a planted row. It also corrected two
    sentences.
  - The same reviewer then re-confirmed the landed state: the diff, the plant runs through the landed driver, and the
    judge's three literals (the refusal mapping, the operators list and P2's path).
- **The job command** landed at 3e4635cb (tag `fr45-jobs-landed-2026-11-27`). It moved the building of the judged jobs
  into the checkout before any run, so the run's snapshot holds it, and the launcher only queues.
- **The lead's checks before launch,** made as a non-builder with no world stepped:
  - **Timing:** invented worlds at the registered sizes took about 4.3 minutes and under 1 GB. Each run had 4G and no
    time limit.
  - **G:** the references' G, called through the judge's own path for every world and heat node, returns.
  - **Names:** every amount name the references hold is formed by the engine from the registered inputs.
  - **Run table:** the judge's built-in run table equals the 23 job files in world, dt, saved steps, horizon and wash
    time.
  - **W1eq's start:** the driver reads it at the contract's paths.
  - **Registered names:** every invented-name branch in the driver, exporter and judge takes the registered path.
  - **Job files:** checked against the parse passes, and hashed.
  - **The lead's table reader:** an independent copy of the contract editor's reader, adapted to registered names.
  - **Launch note version 3** fixed what every outcome would mean before the run.
- **The run:**
  - **Snapshot:** `fr45-registered-runs-20261127/source-3e4635cb` (`freeze_snapshot.py --scope full
    --require-clean`, 3,988 files).
  - **Runs:** 23, from 14:40 to 14:54 UTC, two at a time on CPUs 6 and 7. Every driver exited 0, and no run was
    refused by the harness.
  - **Unchanged afterwards:** the snapshot and the job files.
- **Outcomes:**
  - Every honest run completed except W5, which the stage condition refused at its first step, as C7 requires.
  - Six plant runs were refused, all by named checks.
  - P2, P3, P9 and W5-P4 completed and were judged on their entries.
- **The table** (sha256 b7651cd6…), hashed by the lead before any judge step:
  - the lead's reader finds no fault;
  - the judge's structure pass finds no fault, and its plant rule no departure;
  - against the format sample it shows no extra pattern. It lacks only the sample's missing run and its
    externally installed module.
- **The verdict** (`fr45-judge-run-20261127/judgement/verdict.json`, sha256 57df599d…), by criterion:

  | Criterion | Entries |
  | --- | --- |
  | C1 | 321 |
  | C2a | 37 |
  | C2b | 25 |
  | C3a | 57 |
  | C3b | 57 |
  | C3c | 59 |
  | C4a | 42 |
  | C4b | 18 |
  | C4c | 8 |
  | C5 | 120 |
  | C6 | 9 |
  | C7 | 1 |
  | C8 | 14 |
  | C9 | 124 |
  | C10 | 12 |

  These 904 entries all pass. The 120 baseline-only entries (`BASELINE_ONLY`) are W1p's C1 (30), C3b (6) and C9 (14),
  and W3p's C1 (70). Each passed as its plant's baseline, with no baseline failure.
- **How each plant was caught:**
  - in the amounts: P1 and P2 (C1), and P9 (C9);
  - in the heat: P3 (C3b);
  - by W5-P4's admission: P4 (C7);
  - by its own check's refusal:
    - P1, by its dissipation check as well;
    - P6, by its energy ledger;
    - P8, by its moiety ledger;
    - P5 in W2 and W7, by their energy ledger after the wash, with C6 also catching it;
    - P7, by its moiety ledger at step 1, as the lead's step-5 reading foresaw.
- **What follows:**
  - FR-45's washed worlds W2 and W7 have now run, so the wash's retirement (D364) waits only on FR-49's World B and C1,
    or on pinning them.
  - FR-49's site pairing follows FR-45 (D327).
  - FR-64's D148 round is under way.
- **Records:**
  - the runs: `/mnt/workspaces/Cells/fr45-registered-runs-20261127/`, with `LAUNCH-NOTE.md` (version 3, versions 1 and
    2 kept), the snapshot, the job files, the runs, the records and the table;
  - the judge and the lead's tools: `/mnt/workspaces/Cells/fr45-judge-run-20261127/`;
  - the lead's hash records: `/mnt/workspaces/Cells/d172-restructure-20261115-01/fr45-judged-run-inputs-hashes-20261127-3e4635cb.json`,
    `fr45-judged-jobs-hashes-20261127.json` and `fr45-table-sha256-20261127.json`.

  The annotated tag `fr45-judged-2026-11-27` marks 3e4635cb, the commit from which the runs and the judge ran.
- **Corrected after the push,** in a follow-up commit. As first pushed, D416:
  - gave 1,024 entries without the split above;
  - said seven plant runs were refused (it is six; the seventh refusal was W5, an honest run);
  - listed P1 under its refusal only;
  - gave a typed time.

  The pushed commit message of f073086e and the tag's message keep "1,024 entries", the verdict's total with the
  baselines.

## D417: the user's answer on D414: X2 applies to a registration's honest runs, and its plant runs follow its own plant rule

2026-11-27, written at 15:29 UTC.

- **The user's answer to D414's question is yes.** Where a registration must select X2 (D412: its criteria judge energy
  readouts on ARS(2,2,2) worlds), X2 applies to its honest runs. Its plant runs follow the registration's own plant
  rule, unless the registration states otherwise.
  - **The adviser agrees,** at the user's request:
    - X2 is a requirement on the runs a claim rests on;
    - a plant is a control whose detection path the registration fixes in advance;
    - D414 measured that X2 changes no honest value, so on plant runs it could only change how they are scored.
- **Readings** by the lead and the adviser, so that the rule can be applied without a further question:
  1. **A plant run carries no `energy_check`** unless its registration says otherwise. A registration that turns X2
     on for its plants also says whether X2's refusal catches a plant.
  2. **"Honest" means every run that is not a plant run,** a plant's baseline twin and any convergence runs included.
  3. **A plant run then differs from its honest twin in `execution.energy_check`.**
     - A contract that takes a plant run's execution record as its honest run's names `energy_check` as the one
       allowed difference.
     - Its judge checks both sides: the honest runs carry X2 at the registered cap, and the plant runs carry none.
       Otherwise the difference would score as a departure, and the plant would escape.
  4. **It holds from D417 on, and nothing judged is re-scored.** D381 (FR-38 v2) and D324 (FR-43 part 2) stand, and
     D414's confirmation is closed.
  5. **D414's "FR-43 part 2 would pass with X2 on its honest runs only" was derived, not run.** It follows from two
     measured facts: the honest values are bit-identical with X2 on, and the X2-off runs reproduce D324.
- **A check follows, and does not block:** each registration tagged but not yet judged (liquid routing's, and FR-49's
  World B and C1 and C2) is checked for two things:
  - whether D412 makes it select X2;
  - whether its plant-twin comparison reads `execution`.

  Where both hold, it is amended before its run.

## D418: FR-64, a declared voltage shift on a channel population, is landed

2026-11-27, written at 15:54 UTC.

- **Landed** at ff5c5fdc (tag `fr64-landed-2026-11-27`), from e90e6e1e. The landing's trial passed 370 tests, the
  tier-3 record's test among them.
  - **What it adds:** one optional key on a channel population of `cells.model.resolved_pump_tissue@3`.
    - The population's gates and its open-channel block read V − ΔV, where ΔV is an ion's reversal or a declared shift
      per pH unit of the local free protons.
    - Permeation, its heat and its charge still read the membrane voltage.
    - The set of shifts is closed.
  - **FR-51's block `reference` key** moves into the declaration with no alias, and is refused by name at its old
    place. @3 keeps its major (D410). The Lean lane's drivers that declare the old key reach that lane through the
    user, as FR-64's rulings say.
  - **D327:** each newly admitted pairing has a check, or a refusal by name:
    - FR-50's one-way records on a shifted population: compiled, with three plants;
    - six host rows for the operators that reach a reader's inputs;
    - the sparse field solver: a twin row.

    FR-45's site sets and X2 are refused by name beside a shift until qualified.
    - The site-set refusal is the disclosed edit of `src/cells/operators/site_occupancy.py`.
    - That file's docstring still calls the X2 question open. It is left as is, so that the landed head is the gated
      one, and is corrected at the file's next change.
- **The D148 round passes 9 of 9** (`/mnt/workspaces/Cells/fr64-build-20261127/round/verdict.json`):
  - **The measurement,** cold, one file per core: `test_voltage_shift_compiled.py` enters tier 2 at 78.56 s.
  - **The port checks:** 44 groups byte for byte, and FR-51's and FR-50 phase 2's verdicts at the head equal D377's and
    D405's.
  - **The judges' derivative programs:** 261 files identical.
  - **`gate.sh`,** at 2167b327 against 3e4635cb:
    - IDs: 75 added and 2 removed, each renamed or moved and covered;
    - crossrev: 11 of 11 sets identical;
    - tiers 1+2: 501 files, none changed;
    - G1: 113 of 113 worlds equal to the renewed c1.
  - **FR's bitwise set** passes.
  - **After the gate:**
    - only docs lie between the gated head and the landing head: the note's §17.11 sentence and main's D416 and D417
      records;
    - the measured head, 12e58d36, differs from the landing head in no `src/` or test file.
- **Disclosed:**
  - **Costs at the frozen head:**
    - a shifted world costs 7.9 % more a step than its unshifted twin, and the composed world 6.7 % more;
    - an unshifted world's cost is covered by the identical derivative programs, not by a timing;
    - O2(b)'s saving is within noise, and O2(b) stands for its clarity.
  - **Departures:** six in the note's §17.9. Among them is the calcium-store pH row's small margin; if it moves, the row
    is re-derived from theory, never re-tuned.
- **The tier record:** main's equals the record the gate ran against, and tier 3 is unchanged.
  - Four rows are stale. They are main's, not FR-64's: each count is the same at base 3e4635cb.

    | File | Recorded | Now |
    | --- | --- | --- |
    | `test_cell_owned_compartments.py` | 235 | 241 |
    | `test_field_solver_enforcement.py` | 76 | 78 |
    | `test_fr45_judge.py` | 58 | 60 |
    | `test_results_baseline.py` | 11 | 13 |

  - They are folded at the next measurement.
- **Next:** FR-63's calibration report (D399).

## D419: FR-63's registered comparison is left to the lead; the rule is fixed before its calibration report lands

2026-11-27, written at 16:26 UTC. The user: "lets go on the decision as you see fit".

- **The decision delegated:** whether FR-63 gets a registered comparison against held-out quantities (D399), after the
  Lean track's audit found candidates. The delegation covers this decision only. The adviser's view is taken, at the
  user's standing request. The rule is fixed now and applied when the calibration report lands.
- **The rule:**
  1. **A held-out quantity must lie inside its preparation's declared pH window.**
     - FR-64's pH shift requires a closed `ph_window`, and refuses a world whose pH leaves it. A wider window is an
       extrapolation that a registration would own (`docs/FR64_VOLTAGE_SHIFT_DESIGN.md` §3.5).
     - Each preparation's window is its two calibration levels.
     - So the extra pH levels lie outside: Trapani's 6.2, 8.0 and 8.5, Longobardo's 5.5 and 10.0, and Kehl's 5.9. They
       are evidence about the range, reported as indications, not held-out tests.
  2. **In-window kinetics test the base law `kv1p5_mh@1` and the shift together:** Longobardo's activation time
     constant at +60 mV, and its tail-decay times at pH 7.4 and 6.5.
     - A comparison is fair only if the base law reproduces that readout at control pH in that preparation.
     - That is a registered gate: if it fails, the result is inconclusive, not a fail.
  3. **Kehl's conductance across pH:** the shift moves no conductance, so it stays with the K–pH interaction as an
     indication.
  4. **One study:** a verdict on one preparation's quantity is an indication, and a fail changes no law form.
  5. **Bands:** set by a stated rule on the reported errors. No engine output at a candidate readout is computed before
     a tag.
  6. **The outcome:**
     - **If the rule gives yes:** the first step is a short design note with its price, reported to the user at FR-63's
       normal priority.
     - **If no:** the calibration report is FR-63's check (D399), and the candidates stay listed as indications.
- **A disclosure.** While weighing rule 2, the lead evaluated `kv1p5_mh@1`'s activation time-constant formula, from
  FR-64's note, at +60 mV and at the tail voltage of −40 mV.
  - So the lead is not blind to the model's side of those two readouts.
  - Any registration using them is written and banded by an agent who has not seen it, under rule 5, and states this
    exposure.
  - The report agent was told to save no kinetics from the engine.

## D420: FR-63's calibration report is landed; D419's rule gives no registered comparison now; the Kv1.5 midpoint gap is put to the user

2026-11-27, written at 16:44 UTC.

- **The report landed** at 03d96f54 (tag `fr63-calibration-report-landed-2026-11-27`), from a2fda668: `docs/FR63_CALIBRATION_REPORT.md`
  and `validation/fr63/calibration_check.py`, with no `src/` change.
  - The trial merge's ID guard found the law's bare old spelling in a comment of the check. The lead wrote it in full
    (a2fda668). So the landed driver differs from check-02's (5b95145d) by that one comment.
  - **Each preparation's shift per pH unit,** a secant with one SE:

    | Preparation | Shift per pH unit |
    | --- | --- |
    | Trapani and Korn (HEK293) | −23.4 ± 5.1 mV |
    | Longobardo et al. (Ltk−) | −19.2 ± 2.5 mV |
    | Kehl et al. (HEK293) | −7.8 ± 2.2 mV |

    Each carries FR-64's declaration and a closed window over its two levels.
  - **The development check** shows the engine's steady-state midpoint moving by exactly the declared shift. That is
    circular, and calibrates nothing.
  - **The held-out quantities** are listed, and none was computed.
- **D419's rule, applied: no registered comparison now.** The calibration report is FR-63's check (D399).
  - **Rows 1 to 3** are the extra pH levels. They lie outside their windows, so they are indications.
  - **Row 6,** Kehl et al.'s conductance, is an indication. Its pH levels are not in the Lean files, which is a relay to
    the Lean track.
  - **Rows 4 and 5,** Longobardo et al.'s kinetics at the calibration levels: not now. They reopen if the law is aligned
    with that preparation.
    - The law's control midpoint sits 8.2 mV above that preparation's, and its slope factor is 6.4 mV against the
      fitted 4.9 and 5.2 mV.
    - So a control-pH gate would test a law already off that preparation's steady state.
    - D419's exposure stands: the lead has evaluated the law's time-constant formula at those readouts' voltages.
- **The Kv1.5 control-midpoint gap, under the user's rule** that two or more independent studies confirming something
  Cells does not reproduce must be explained and fixed.
  - **The gap:** three studies put the control midpoint at −14.2 to −18.3 mV. The law's m∞ midpoint is −6.0 mV.
  - **Only its direction and rough size are established.** The labs' midpoints are fits to tail currents after
    prepulses (Trapani and Korn's fit form is unprinted), and the engine's is m∞'s.
  - **Why:** `cells.channel.kv1p5_mh@1` is a parity law. Its coefficients are BETSE v1.5.0's Kv1p5 model (SPEC-006).
    That model cites Philipson et al. 1991 (Kv1.5 in oocytes), but nothing ties −6.0 mV to that paper. The law was
    never fit to these cells. This corrects the lead's earlier "oocytes, so expected", which was an inference.
  - **Options for the user:**
    - **(a) A declared constant shift.** It is a new kind, so a new request: the FR-64 note's closed set admits
      `reversal_of` and `ph` only.
      - It aligns a preparation's steady-state midpoint, and nothing else.
      - It moves the whole gate, and the gate's domain check reads the shifted voltage (−120 to +60 mV). So each
        offset lowers the highest admitted voltage by 8 to 12 mV, below the preparations' own +60, +65 and +100 mV
        protocol steps.
      - It also re-fits a parity law from the world's side.
    - **(b) A sourced Kv1.5 law fit to mammalian cells, beside the parity law.** A design note comes first, with its
      price.
      - It starts from a source survey, with two or more studies per parameter. The midpoint has three studies; the
        slope and the kinetics are Longobardo et al.'s alone, so an indication.
      - It names the fit data before any fit, and keeps rows 4 and 5 out.
    - **(c) Document only.** The parity law reproduces its reference simulator by design. Whether the two-studies rule
      covers a parity law is the user's call.
  - **The question for the user:** must Kv1.5 reproduce these cells' steady-state midpoints only, or their currents and
    kinetics too?
- **Disclosed:** the report agent read `lean/PROGRESS.md` lines 1 to 80, FR-51's progress sections included. It
  opened neither FR-51's figure nor `kir_spermine_potassium.json`.
- **From now on,** builders' briefs ask for the guard set and `test_model_table.py` before hand-back.

## D421: the Kv1.5 midpoint gap: a sourced law for mammalian cells, gated on a like-for-like count of the studies

2026-11-27, written at 17:02 UTC. The user: "lets go adviser you and you dccide on this".

- **The choice, by the lead and the adviser under the user's delegation:** option (b) of D420, gated.
  - **(b)** is a sourced Kv1.5 law for mammalian cells, beside the parity law.
  - **(a),** a constant shift, is dropped. It would align the midpoint only, and it lowers the admitted voltage below the
    studies' own protocol steps.
  - **(c),** document only, is taken only if the gate below closes the gap. Exempting a parity law would narrow the
    user's two-studies rule.
  - The delegation covers the choice, not the build. The design note's price goes to the user before any build.
- **The gate, written before any run.** It counts the studies like for like.
  1. **A study counts** only if all three hold:
     - its control midpoint's fit form, error type and n are known, from the paper or the Lean files;
     - its control protocol runs inside the parity law's declared domain, −120 to +60 mV;
     - it is independent of the other counted studies.

     A missing item goes to the Lean relay, and the study is not counted meanwhile.
  2. **For each counted study,** a fresh agent runs the lab's own control protocol (its prepulses, tail voltage, control
     pH and external K) on the unshifted parity law. It fits the law's tail currents with the lab's own fit form, and
     saves the fitted midpoint only:
     - no decay time;
     - no activation time constant;
     - nothing at acid pH.

     The same protocol produces row 4's decay, which stays unscored.
  3. **A study shows a gap** when |V½(lab) − V½(law, lab's protocol and fit)| exceeds twice the lab's standard error of
     the control midpoint (the SEM, or the SD over √n).
  4. **Two or more counted studies with a gap in the same direction:** a source survey and a design note follow, by a
     fresh agent.
     - Every parameter the law fixes needs two or more independent studies, looking beyond FR-63's three.
     - A one-study parameter is carried from the old form and labelled an indication. If only the midpoint qualifies,
       the note says plainly that the result is the old form with a sourced midpoint, and that the +60 mV ceiling
       stays.
     - The note names the fit data before any fit, and keeps Longobardo et al.'s kinetics (rows 4 and 5) out of it.
       Once the law is tagged, those rows become the comparison D420 left open.
     - The note answers four more questions:
       - who else on main would use the law (never build for one experiment);
       - a fixed-number law against a general gate with declared parameters;
       - the provenance class, which is not parity;
       - that the parity law stays untouched, and that no code or coefficients are taken from another simulator.
  5. **Fewer than two:** (c). The gap is recorded as an indication in FR-63's records. The gate reopens if new studies
     appear.

## D422: the Kv1.5 like-for-like gate (D421) is open: no study is countable yet, for missing information, and the relay goes to the Lean track

2026-11-27, written at 17:35 UTC.

- **The result:** the gate agent counted no study.
  - Every "no" is "not established", read from the Lean files alone, and no item is an "established no".
  - No engine run was made, no like-for-like midpoint formed, and no 2 SE test applied.

  | Study | Established | Not established |
  | --- | --- | --- |
  | Trapani and Korn | — | the fit form (a "modified Boltzmann" with its exponent unprinted); the prepulse range and durations |
  | Longobardo et al. | — | the fitted equation (and whether its maximum was fixed); the holding potential and the prepulse range; independence from Kehl et al. |
  | Kehl et al. | the protocol, inside the law's domain | the error type, n and the fit form of the control midpoint; independence from Longobardo et al. |
- **Reading D421,** whose own two sentences conflict: "(c) only if the gate closes the gap", against "fewer than two:
  (c)". The lead and the adviser read it so:
  - rule 5 applies once each study is either compared, or established as uncountable;
  - an item the paper does not print is an "established no";
  - until then the gate is open, nothing is built, and the gap stays D420's indication.

  The 2 SE test and "midpoint only" stand.
- **The refusals,** reported to the user as they are:
  - Longobardo et al.'s and Trapani and Korn's publisher pages returned HTTP 403;
  - the tool refused an archived copy of Kehl et al.'s former journal site (web.archive.org).

  None was retried, and no further fetch is sent; the Lean track reads these papers.
- **The engine, corrected.** The agent's "no voltage clamp" rested on a name search.
  - The engine has no voltage-clamp operator, but a peak tail may need none.
  - The gates can be held at a prepulse voltage by the charge anchor, with the population closed, as check-01 did
    through a compiled run.
  - The clamped entry point (`clamped_channel_flux`, FR-34) gives the instantaneous current at a tail voltage, from the
    state's gates.
  - Whether a lab's tail needs a step inside a run is settled when a run is in sight. If a step is truly missing, it is
    a general feature with a price for the user, and no clamp is written in `validation/`.
- **The relay to the Lean track,** through the user, asks for rule 1's items only:
  - per study: the fit form as printed, the error type and n of the control midpoint, and the control prepulse range;
  - whether Longobardo et al. and Kehl et al. share authors;
  - how the Lean track's own replay held and stepped the voltage.

  The replay's fitted midpoints were not read: they are the parity law under near-lab protocols, which is the gate's
  answer.
- **The gate's driver** (`validation/fr63/like_for_like.py`, branch `fr63-like-for-like`, ee9d503d) runs no engine
  model. AGENTS.md makes landing such tooling the user's approval, so it is not landed. Its record (43 citations and 4
  absence checks) is in `/mnt/workspaces/Cells/kv15-gate-20261127/`.
- **Disclosed:**
  - some of the agent's reads ran outside a memory scope, unpinned;
  - listings showed other Lean sections' headings and file names, FR-51's among them, never their content;
  - the FR-51 figure and `kir_spermine_potassium.json` were not opened.

## D423: the Kv1.5 like-for-like gate closes at (c): one countable study, so the midpoint gap is an indication

2026-11-27, written at 20:18 UTC. The Lean track answered D422's relay, through the user.

- **Countability, by D421 rule 1** and D422's reading that an item the paper does not print is an "established no":
  - **Longobardo et al. 2001: counts.**
    - Its fit form is printed: Equation 1, y = 1/[1 + exp(−(E − Eₕ)/s)], with the normalized maximum fixed at 1, Eₕ being
      the 50 % activation voltage.
    - Error type and n: SEM, n = 38, for the control midpoint.
    - Its control protocol is inside the law's domain: held at −80 mV, prepulses −80 to +60 mV in 10 mV steps of 250 ms
      each, then a −40 mV tail at pH 7.4.
  - **Trapani and Korn 2003: established uncountable.** The Methods name a "modified Boltzmann" but print no activation
    equation, so the fit form is not printed. Its −15.3 ± 0.8 mV (SE, n = 5) is the fitted quantity the authors call
    half-activation, and its relation to the 50 % crossing cannot be checked.
  - **Kehl et al. 2002: established uncountable.**
    - The midpoint's own n is unreported; the caption's n = 6 belongs to the relative maximal conductance.
    - The paper does not say whether the 1.9 in −18.3 ± 1.9 mV is the SD across cells or a pooled fit's parameter
      uncertainty.
  - **Independence:** the authors do not overlap. Longobardo et al. are a Madrid group, and Kehl et al. a British
    Columbia group.
- **The outcome, by D421 rule 5: (c).** One countable study cannot make the rule's two, so Longobardo et al.'s
  like-for-like midpoint is not computed: it could not change the outcome.
  - The Kv1.5 control-midpoint gap is recorded as an indication in FR-63's records, and nothing is built.
  - The parity law stays as it is.
  - The gate reopens if a study with the rule's items appears, or if the missing items are found in a source.
- **The engine question of D422 is answered** by the Lean track's own replay: a peak-tail protocol needs no voltage
  clamp.
  - The replay advanced the native gate kinetics at a constant prepulse voltage, with the engine's exponential update.
  - It then passed the gate state and the tail voltage to `clamped_channel_flux`, which reads the instantaneous tail
    current.

  The replay's fitted midpoints were not read.
- **Not landed:** the gate's driver (`validation/fr63/like_for_like.py`, branch `fr63-like-for-like`). It is tooling, and
  the Lean track's answers supersede its countability record.

## D424: three plans read together: FR-44's admission by species, FR-49's pairing and narrowing, and liquid routing's proposal

2026-11-27, written at 23:24 UTC. The user: "lets go", and "use up to 5 agents". The adviser's view is taken.

- **The plans:**
  - `/mnt/workspaces/Cells/fr44-admission-plan-20261127/PLAN.md`;
  - `/mnt/workspaces/Cells/fr49-pairing-plan-20261127/PLAN.md`;
  - `/mnt/workspaces/Cells/liquid-routing-plan-20261127/PLAN.md`.

  All three were read-only, and their parse probes ran only on the CPUs they were given.
- **The order,** which all three plans give:
  1. FR-44's admission by species;
  2. FR-49's site pairing and wash narrowing, landing together, with World B, C1 and C2 judged on the wash before FR-49
     merges;
  3. liquid routing's shared edits and landing;
  4. C4 on the wash;
  5. liquid routing's phase 1, the lift landing, and phase 2;
  6. the wash's retirement.

  The router's compartments entry waits for the retirement, with a C1 takeover check.
- **FR-44's rulings,** on its plan's questions:
  - `ROW_MOVES` and `written_rows` serve the step: D327's `written_species` hook was replaced by FR-43 part 3.
  - `cells.operator.site_occupancy@1` alone is admitted by species. The six other writers keep today's message.
  - The partners are the wash, the reactions, turnover and exchange, shown by one compiled labelled/unlabelled twin in
    a new tier-2 file. Every other law, and the inner model's five later options, are refused by name.
  - **C4's four-way form has one home:** a refusal by name in the partner rule in `species_labels.py`. A parse row
    with FR-49's two list entries patched in shows that it holds, and FR-49 adds no clause of its own.
  - **An internalising population is refused by name.** No registered world needs it.
  - It lands first. Its price is about 0.95 agent-day, against D327's 0.5.
- **FR-49's rulings,** on its plan's twelve questions:
  - It lands together, with one World B twin at 0.1 s, the literal reading.
  - The facing refusal is a new name in `site_occupancy.REFUSALS`, not a prefix of any other.
  - The wash's compartment refusal sits in `wash_schedule.py`, through the helper `compartment_nodes`.
  - World B is a compiled test in a new file. C1 and C2 are covered by parse rows.
  - No FR-49 criterion selects X2, since none judges an energy readout.
  - The refusal in `templated_polymerisation` stays, and is reworded.
  - C4's amendment is written against the wash.
  - **Two more items need a check:** `cells.operator.species_regulated_availability@2` reading a lumen-facing population,
    and sets with a wash elsewhere. Each gets a host row, or a refusal by name, not "inherited, with no world".
  - **Plants (b) and (d)** are what the new refusals refuse. So they are in-process patches below the checks, reviewed
    by an agent who is not the builder before the judge's tag, as FR-45's were (N1).
  - **Part H's Matrix row** (REGISTRATION §2) is a landing host row, not a judged criterion, so it takes a dated
    reading before the landing, not an erratum.
    - Its marks are read against today's numbering.
    - The trafficking-first rule that FR-52 later extended survives for `cells.operator.integer_unit_population@1`
      only.
    - The regenerated block must equal the committed one.
  - **The judge,** `judge_bc.py`, imports `LABELS_ONLY` from `judge_l.py`. Its reader is checked on invented
    format samples and tagged before any result is read (D308).
  - **The runs** follow FR-45's pre-launch list: jobs built in the checkout and checked, the registered names, the
    judge's literals against the jobs, and a launch note. The lead runs the judge.
  - Its price is about 3.25 to 4.0 agent-days, with its D148 round and twelve judged runs.
- **Both builders** run FR-64's D327 sequence probe, head against base. Each newly parsing set gets a check or a refusal
  by name, and the probe covers the inner model's later options, X2 among them. Both run the guard set and
  `test_model_table.py` before handing back.
- **Liquid routing is held for the user.** Nothing of it starts, its judge and its new files included, until the user
  has answered:
  - **The price:** 15.5 to 21.5 agent-days, against the note's 8.25 to 10.5, calibrated on FR-45's overrun (D409).
  - **X2,** whose reach the plan corrects to arms 1 to 6, all of which judge a heat on ARS(2,2,2). The planner
    recommends a reasoned waiver, with the engine refusing X2 by name beside the router.
    - **For the waiver:** X2 would count only the default face heat's step error, in arms 1 and 2. T4 already bounds
      that error at every judged default run: by class R, equal to the declared closed form to rounding, and by
      class B, within the law's Taylor remainder. Elsewhere, events are held steps and flow heats are exact per
      portion.
    - **The blindness cuts both ways.** A cap chosen now is not blind, since the dt study's residuals were seen. But
      FR-8's 2e-3 predates that study, and the seen residuals inform a waiver just as much.
    - **The fallback** is amendment 7: about 1 to 1.5 days and a re-tag, with a 2e-3 cap, exempting the expected stops,
      the recorded runs and P8.
  - **Two builders,** if elapsed time matters.
- **Corrections:**
  - the note of record is `docs/LIQUID_ROUTING_DESIGN.md` at 968bd182, whose five commits after f66a4828 hold the 25
    November rulings that the tagged spec uses;
  - D417's check said arms 5 and 6, and it is arms 1 to 6.
- **For the router, later:** FR-45's driver will need a delimited message head, not a prefix match, which is what
  misnamed `electrode_work`.

## D425: FR-44 step 3, admission by species, is landed

2026-11-28, written at 01:41 UTC.

- **Landed** at c9ab3207 (tag `fr44-admission-landed-2026-11-28`), from 754ee7ef. The trial passed 98 tests.
  - Beside the label owner, `cells.operator.site_occupancy@1` is admitted where none of its `written_rows` is a labelled
    species.
  - Its partners are the wash, the reactions, turnover and exchange.
  - **Refused by name:**
    - every other law, FR-49's C4 included (its one home, D424);
    - the inner model's five later options;
    - an internalising population;
    - a population facing a cell, which goes beyond D424 and is disclosed.
  - Only `species_labels.py` changes in `src/`.
- **The D148 round,** on the gated head 03dea4de:
  - IDs: 31 additions only;
  - crossrev: 11 of 11 sets identical;
  - tiers 1+2: 501 files, none changed;
  - G1: 113 of 113;
  - FR's set passes.

  The derivative programs were not run, since the change is host-only.
- **Tiers:**
  - the compiled twin (`test_neutral_labels_sites.py`) measured 90.14 s, over the cap, so it is in tier 3, gated by the
    host rows, and its tier-3 record is frozen;
  - the labels file is in tier 2 at 80.81 s, measured beside the twin's compile; its 30 new rows take about 3 s.

  The landing folded the labels file's row only, since tier-3 files are never folded.
- **Next:** FR-49 merges main and regenerates the matrix block. C4's four-way form now meets this step's partner rule.

## D426: FR-49's site-occupancy pairing and wash narrowing are landed, and World B, C1 and C2 pass their registered judgement

2026-11-28, written at 04:32 UTC.

- **Landed** at f2cca425 (tag `fr49-bc-landed-2026-11-28`), from 4ce7d5d1. The trial passed 175 tests.
  - **The pairing:** `cells.operator.site_occupancy@1` joins `cells.operator.cell_owned_compartments@1`'s admitted list.
    - A population or set facing the compartment, or owned by its node, is admitted.
    - An inward one on a bounding patch is refused by name.
    - The compartments join the site sets' partners.
  - **The narrowing:** `cells.operator.scheduled_compartment_wash@1` joins the list. A compartment's node among the washed
    nodes is refused by name.
  - **Also refused by name:** the inner model's later options in such worlds, by the builder's `refuse_later_options`,
    kept and disclosed.
  - **C4's four-way form** is refused by FR-44's partner rule, its one home (D424, D425).
- **The registered judgement passes:**
  - the judge was tagged `fr49-compartment-compositions-v1-judge-bc-2026-11-28` on 4ce7d5d1, before any registered run;
  - the judged revision is marked by `fr49-bc-judged-2026-11-28`;
  - the verdict is `/mnt/workspaces/Cells/fr49-judge-bc-run-20261128/judgement/verdict.json`, sha256 50c1446d….
  - **World B:**
    - B1, every host check on every row;
    - B2, conservation, with a relative gap of 1.4e-16 against a 1e-10 bound;
    - B3, the transient's order ratio, 8.20 in [7.2, 8.8];
    - B4, the equilibrium, within 4.4e-14;
    - B5, the wash elsewhere: no array differs from the twin, the well was washed once and lys never, and the twin had no
      event;
    - B6, the node-owned variant's layout, bit for bit.
  - **C1:**
    - C1-1: 53 arrays of O, C and their non-W patches, bit for bit the twin's;
    - C1-2: W's amounts at 902 s are LAWS.md §4's, within 1e-13;
    - C1-3: every host check passes, with the label closure at 1.42e-16 against 64 ε.
  - **C2:**
    - C2-1, conservation, within 1.1e-16;
    - C2-2, the order ratio, 8.21;
    - C2-3, the equilibrium, within 8.8e-13.
  - **The plants, each caught by its registered criterion:**
    - (a) by B4 (2.9 %);
    - (b) by B2 and B4;
    - (c) by B4 (1.3 %);
    - (d) by B2, B4 and B5;
    - C1's plant by C1-2;
    - C2's plant by C2-3 (2.9 % and 6.1 %).
  - **The runs:** 12, from a clean snapshot of 4ce7d5d1, each in its own process, 03:47 to 03:53 UTC, all completed.
    - Before the judge ran, the snapshot and job files were unchanged, the records were hashed
      (`fr49-bc-records-hashes-20261128.json`), and the references equalled their tag's blobs.
    - The lead read the real references by structure only before the runs, with no value printed. That settled C1's
      well-check key.
- **The readings,** each dated before the tag:
  - READING-1: Part H's Matrix row, read against today's numbering;
  - READING-2: the judge's seven readings and the review's four fixes;
  - READING-3: C1-1's entity rule, the well list and the first-run rules.
- **The non-builder review,** four passes, by a reviewer who is not the builder: the plants, the driver and the judge.
  - Each finding was ruled, and every ruling made the judge stricter.
  - **Disclosed:** its first pass ran registered worlds at their registered horizons before the judge's tag. The lead's
    brief did not forbid it, and FR-49's registration has no first-run rule. Those runs are review evidence, not
    results, and the builder never opened them.
- **The D148 round, 5 of 5:**
  - IDs: 117 added and 2 removed, as declared;
  - crossrev: 11 of 11 sets identical;
  - tiers 1+2: 503 files, none changed;
  - G1: 113 of 113;
  - FR's bitwise set passes;
  - the judges' derivative programs: 261 files identical.

  Tiers: `test_fr49_world_b.py` enters tier 2 at 27 s, and `test_fr49_judge_bc.py` tier 1 at 6.7 s.
- **What follows:**
  - FR-49's C4, by amendment, written against the wash (D424), now that admission by species has landed;
  - the wash's retirement (D364): FR-45's W2 and W7 and FR-49's World B and C1 have all run, so it waits only on liquid
    routing's takeover, which is held for the user's answer on its price and X2 (D424).

## D427: the user's answers: liquid routing builds at its price, with X2 waived and two builders; FR-49's C4 plan starts

2026-11-28, written at 10:41 UTC. The user: "1. yes. 2. yes".

- **Liquid routing (FR-54 and FR-57) builds at its plan's price,** 15.5 to 21.5 agent-days (D424).
  - **X2 is waived for its registration,** by the reasoned waiver D424 recommended.
    - X2 would count only the default face heat's step error, in arms 1 and 2.
    - T4 already bounds that error at every judged default run: by class R, equal to the declared closed form, and by
      class B, within the law's Taylor remainder.
    - Elsewhere, events are held steps and flow heats are exact per portion.

    No amendment is made, and the engine refuses X2 beside the router by name, as beside site sets and a shift.
  - **Two builders,** the lead's reading of "yes" to that part. They split the protocol's Builder role:
    - one takes the operator and the lift branch;
    - the other takes `validation/liquid_routing/worlds.py`, the exporter, the format sample, `takeover_map.json` and
      `takeover_pairs.json` with its script.
  - **The order is the protocol's own** (`docs/LIQUID_ROUTING_PROTOCOL.md` §5, at `liquid-routing-amendment-6-2026-11-25`).
    - The judge writes its rules from the spec, untagged, before any engine code exists (D308's order).
    - The builders start once those rules are committed.
  - **The note of record,** `docs/LIQUID_ROUTING_DESIGN.md` at 968bd182 (D424), lands on main first, docs only.
- **FR-49's C4 begins with a plan step:** the amendment, the code-blind references, the judge and the engine's lifting of
  C4's refusal, written against the wash before it retires (D424, D426).

## D428: FR-49's Amendment 2 (C4) is tagged and landed; C4's build and liquid routing's two builders start, after the judge's rules

2026-11-28, written at 12:11 UTC.

- **FR-49's Amendment 2** is tagged `fr49-compartment-compositions-v1-amendment-2-2026-11-28` (on 9273259d) and landed on
  main (c536bf77). The adviser's view was taken.
  - **The step:** C4 runs at 0.5 s. At C1's 2 s, World B's sites fail the site operator's stage condition at the first
    step.
  - **The lift:** C4's refusal is lifted for qualified sets anchored on the compartments, not by a flat partner-list
    addition. That admits 8 new law sets, against 48 for the flat form, and each of the seven proper subsets gets a
    host row or a refusal by name.
  - **References: none new (R1).** C4's values are pointers into `cases.json`'s L, C1 and B entries, judged against
    `fr49-references-2026-11-24`. Registered values and decoupling gates refuse to judge any run whose definition
    breaks them. The registration never promised C4 a reference, so this corrects D427's line, which said "the
    code-blind references".
  - **The remedy:** if development shows a bitwise claim (C4-1, C4-4 or C4-7) failing, it is a dated further amendment
    before any registered run, never a narrowed reading.
  - **A refusal:** the planner's recursive search for a frozen list that might hold `REGISTRATION.md` was refused by
    the permission classifier, since the walk would have entered `lean/`. No one retried it.
    - The question was settled by the enforcement itself instead: tier 1 at the amendment's commit (314 files, none
      changed against the record) and FR-49's tier-2 files (7 passed).
    - The lead read L.json by structure only: its 61 sample times all lie on the 0.5 s grid.
- **C4's build** starts on branch `fr49-c4`, by FR-49's builder. A non-builder reviews plants (d) and (e) before the
  judge's tag. C4 holds `species_labels.py`, `composition_matrix.py`, `PUMP_COMPOSITE.md` and the labels docs until it
  lands.
- **Liquid routing:**
  - **The judge's rules** are written and committed untagged (`lr-judge` at e04e16ce, 101 of 101 synthetic checks),
    before any engine code, as the protocol's §5 step 5 requires. Its open readings and four TABLE layout gaps are the
    lead's to rule before the judge's tag.
  - **Builder A** builds the operator and the lift branch (`lr-engine`). **Builder B** builds the worlds, the exporter,
    the format sample and the takeover files (`lr-tooling`).
  - Each reads only what the protocol's Builder row allows, and edits C4's shared files only after C4 lands.

## D429: liquid routing's amendment 7 and the lead's reading note are committed; its judge's agent is stopped by a safeguard; C4's plant (e) takes a horizon of its own; more agents for the backlog

2026-11-28, written at 14:06 UTC.

- **Liquid routing's judge readings, ruled with the adviser:**
  - **J10 is off.** CRITERIA §3.4 is explicit that an unresolved pair is reported, not judged, and V7 names §3.5 alone.
    It is the one ruling that removes an inconclusive outcome. The judge's selftest is 101 of 101 at `lr-judge` 29514bd3.
  - **J12 is kept,** as the text: "An event adds 8 u s, once" (CRITERIA §1).
  - **A correction of the lead's own:** a relay to builder B of the judge's reading of TABLE broke the protocol's
    independence (the exporter is written from TABLE alone) and was withdrawn. Builder B found most of it binding in the
    tagged text anyway.
- **Amendment 7 and the lead's reading note** are committed on `lr-amendment-7` (head 1bba5faf, docs only, four paths;
  274 citations checked against their lines). An author agent sorted the judge's 39 readings (12 the text, 15 silences
  filled strictly, 12 to the amendment) and builder B's 34 points (14, 18 and 2). The spec auditor re-runs on that head
  before its tag. The lead's rulings in it:
  - the author's stricter proposals over the judge's readings on a duplicate key, a run named twice, τ's accuracy and
    the step test (no tolerance enters);
  - a P8 run that completes with a provenance fault is unscorable (V2, R10);
  - J12's term counts per event, deliveries included: looser than once per run by at most 16 u s, disclosed;
  - a ledger's error counts as an amount in arm 7's map, so the router maps the wash's ion-ledger error as a ninth
    meaning (builder A, A-FORMS);
  - an error nothing names is kind `harness`, never `domain`;
  - an invented world differs from every registered one by a factor of at least 2 in one group its outputs depend on.
  - **Item 10(b), the user's to overrule before the registration tag:** a retry's finer step is not a plant place. That
    reads §6.1's "every exact step" on the registered grid, against its literal words, because no plant's power was
    stated there before any run. The tagged references hold a plants row at every place §6.1 names (the lead's check by
    name, no value read), so they need no change.
  - Builder B may read `references/out/inputs_invented.json` alone, as protocol §5 step 9 needs.
- **The builds:**
  - Builder A's c1 to c3 are on `lr-engine` (658fafd1, 020afd4e, 626fb785), and the lift branch is at 7df37889. An
    invented wash pair runs compiled with every shared state field and all nine mapped records bit for bit.
  - Builder B's tooling without the router is at `lr-tooling` 2905f5b5. Its first smoke batch reused folder numbers; that
    is disclosed, and the batch was rerun on its own numbers.
- **The judge's agent was stopped by Anthropic's safeguards** (a flagged message, "reasoning_extraction") while it
  answered the lead's question on ten unused reading numbers. Its committed work stands. The lead did not take up its
  work and asked the user how to continue; the lead and the adviser recommend a fresh judge agent in the same role after
  amendment 7's tag.
- **FR-49's C4:**
  - The gate-free K leak beside C4's set is refused by name (`CHANNEL`, acfb3d54), after a parse check found no
    registered world declaring it. The judge (`judge_c4`) and its tier-1 test (33 rows, about 7 s) are written
    (08139131). The lead's reader check on the references tag's invented samples passes. Reading 4 (6858da3c) records
    plant (e)'s layout check, and that a plant record that does not complete forms no catch.
  - **The plant review:** (d) passes. On C4's own declared values, (e) is caught to 1260 s, but its site load rises
    toward five times θ and would most likely be refused near 2862 s of 3600 s, so it would not be a catch.
  - **The ruling, with the adviser, the user's to overrule before the launch:** a dated Amendment 3, by A2.7's
    further-amendment route, gives (e) its own registered horizon of 1800 s, with its mechanism unchanged. C4-8 for (e)
    is then read at 31 of L's 61 sample times, a registered change. The amendment discloses that the horizon was chosen
    from the plant's predicted trajectory, the reviewer's out-of-engine integration of a reduced model to 3600 s, and
    every development run of (e).
  - **The launch is held** until the reviewer bounds every other registered run's load over the whole horizon, host-only.
    The truncation premise is tested by a development pair of the unbound twin, and the launcher is rehearsed on a
    development job.
  - The reviewer's first pass used an invented stand-in for `references/spec/cases.json`, which the lead's brief had
    barred; leave to read that file alone followed.
- **The backlog,** on the user's word ("we can use more agents if we need if we can speed up the backlog"), up to the cap
  of seven:
  - a digest of the design notes' questions, now with the user;
  - a scout's next steps;
  - FR-39's Phase B laws sheet and plan, a measurement plan for the cost of long runs (D299 item 3), and FR-40's
    metadata-only source search, all docs or workspace only.

## D430: the user's answers of 28 November: a fresh judge for liquid routing, the three small builds first, and the lead's rulings on the rest

2026-11-28, written at 15:41 UTC. The user answered the lead's list: "1. Agreed / 2. All agreed as you see fit /
3. you decide / 4. as you suggests / 5. as you suggest / 6. sounds good". The recommendations were the lead's and the
adviser's.

1. **Liquid routing's judge:** a fresh judge agent in the same role (protocol §3) continues from its predecessor's
   committed code (`lr-judge` 29514bd3), the spec at amendment 7's tag and the reading note. Every self-test outcome it
   changes traces to a named item of amendment 7. The record discloses that two agents held the role. The question on
   ten unused reading numbers is dropped: none appears in the committed code or its history (amendment 7's note).
2. **The three small builds go first,** ahead of FR-61/62 and the high items (a change to D365's and D393's order), as
   one stack:
   - **FR-56:** 1a 2a 3a 4a 5a. A preparation's measured (temperature, area) rows are read at parse into the footprint,
     as an optional key of the bilayer geometry, with no new ID, refused outside the rows, and with no registered
     comparison. It guards only worlds that declare rows; FR-68's design covers the rest.
   - **FR-60:** 2a, and the rest as its note recommends. Its price must include an independent acceptance of the
     work's closed form.
   - **FR-66:** 1b 2a 3b 4a 5a. Its approval as tooling (AGENTS.md) is the user's, given here.
   - **A general rule:** a claim that is an identity or a closed form needs no registered comparison, provided an agent
     who is not the builder evaluates it as an independent acceptance, and a plant shows the check can fail. Where the
     energy ledger itself becomes an identity (FR-59's case), an outside reference is still needed.
3. **The lead's rulings, delegated** (with the adviser): FR-59 1a 3a 4a, its Q2 after landing 1. FR-58 1a 3a 4a, with
   no row fuel now and a fresh price at its plan step. FR-61/62 Q4 (a) and Q6 (a), each deferring part of FR-62's
   request, and 1a 2a 3a 5a, selecting X2 rather than waiving it, its build decided at the plan's price. FR-53 is parked
   until a world near 10⁴ cells or a GPU qualification is wanted; its Q5 is answered with D380's GPU question after the
   cost plan reports. These build after liquid routing.
4. **The cost of long runs (D299 item 3):** the minimum scope first: P0 (the old 52 ms rerun under the timing lock),
   the cache-key fix and the core timing table, about 4 to 5 agent-days and 9 timed-core hours. Accuracy is labelled by
   its class where no independent reference exists. Figures taken while the sibling CPUs were busy are voided. The
   composite's GPU figures require XLA's deterministic flag. A cheaper X2 gets a note of options after the campaign. The
   two million-step runs go side by side in one night; D307's grounded allowance already closed D305's charge refusal.
   The GPU planner and GH200 wait for the CPU table. Builder B moves off CPUs 20-21 before P0.
5. **FR-39's three citations** of the two comparison papers stay unverified, after the permission system refused
   their fetch. The laws' equations are taken from independent sources. No one fetches those papers.
6. **On record, unchanged:** liquid routing's item 10(b) (a retry's step is no plant place) stands, overrulable by the
   user before the registration tag. FR-49's Amendment 3 has already been applied in C4's passing judged run.

## D431: FR-49's C4 passes its judged run and is landed: the four-way form is admitted

2026-11-28, written at 16:23 UTC.

- **The judged run.** C4's judge is tagged `fr49-compartment-compositions-v1-judge-c4-2026-11-28` (3fa360da), after a
  non-builder review in four passes and the lead's reader check on the references tag's invented samples (record
  byte-equal at 08139131 and 3fa360da). The eight jobs, written from a clean frozen snapshot of 3fa360da and byte-equal
  to the reviewer's, ran detached on lane B, after a rehearsal of the launcher on a development job of the honest world.
  All eight completed. The lead hashed the records, then ran the tagged judge with the references archived from
  `fr49-references-2026-11-24`. **Verdict: passed** (verdict.json sha256 e0abe6af…).
  - C4-1 to C4-8 pass, and none is inconclusive.
  - Every plant is caught: (a) by C4-6; (c) by C4-6; (d) by C4-1 and C4-5; (c1) by C4-2; (e) by C4-7 and C4-8, at its
    own 1800 s (Amendment 3, D429).
- **The landing** (03f217e2, tag `fr49-c4-landed-2026-11-28`). The builder's D148 round, on the landing head against
  ccb953b7, gave crossrev 11 of 11 sets identical; tiers 1 and 2 on 504 files with no outcome or count changed; G1's
  113 of 113 worlds equal to c1 bit for bit; FR-49's set passing; and the derivative programs identical. So the
  qualified worlds' physical values are bit for bit through the lift, and nothing needed renewal. The fold adds
  `test_fr49_judge_c4.py` to tier 1 (8.29 s) and re-measures `test_neutral_arrival_labels.py` (58.53 s, tier 2). By
  Amendment 2's A2.7 and D327, the qualified sets' lift lands with the pass.
- **Disclosed** (as in D429): the lead's first brief barred the declared-inputs file, so the reviewer's first pass ran
  on an invented stand-in; the reviewer integrated a reduced model of plant (e)'s system outside the engine; every
  development run of (e) is in Amendment 3's A3.7.
- **Next:** liquid routing's label path (builder A's c8) now proceeds, and the wash's retirement waits only on liquid
  routing's arm 7.

## D432: liquid routing's amendment 7 and judge are tagged, and its rehearsal runs; the three small builds are accepted and re-gated; the mitochondria world's step limit moved

2026-11-28, written at 23:07 UTC.

- **Liquid routing:**
  - **Amendment 7** is tagged `liquid-routing-amendment-7-2026-11-28` (3d05aadb). The spec auditor re-ran on the amended
    head and confirmed the fixes to the places where its first pass found the text hiding a fail: item 8's bound pairs,
    item 11's named entries, J16 (the lead's own ruling, reversed) and an arm whose reference C0 refuses (item 17).
  - **The judge** is tagged `liquid-routing-judge-2026-11-28` (cd5e5b51), after step 7. Its self-test passes 156 of 156.
    C0 passes on every reference file, 837 of 837. The format sample's 45 files recompute against the lead's dated note
    of their sha256s. Its structure, and L1's and L3's layout samples, parse with no fault. Two agents held the role,
    which the tag discloses.
  - **The lead's C0 dry run** (step 8), from the tagged judge on the tagged references, printing names only: every file
    passes, 837 PASS and 0 FAIL.
  - **The builds:** builder A's label path and shared docs (c8, c9; `lr-engine` 2218c8e2, `lr-lift` 9f5dc09c) keep all
    17 label worlds identical, with crossrev identical. Labels beside a flow at a faced node are refused by name,
    since no registered world declares labels and a face together. Builder B's format sample covers every kind.
  - **The rehearsal (step 9) runs,** on the lead's strings note for it (`lr-spec-notes` c4b748d3). Builder B drafted the
    note; the lead verified it by its own derivation from the 72 definitions and its own canonical hash of the pair.
  - **A refusal, with the user's leave:** Claude Code's safety check refused a compound command of the judge's, because
    of an `rm -rf` on a variable path. Nothing ran. The user gave leave, and only the merge and the archive were run,
    into a new folder, with no removal.
- **FR-56, FR-60 and FR-66** were each accepted by an independent reviewer who is not their builder. FR-56 and FR-60
  were each first rejected narrowly, for a check that could not fail: `pytest.approx` with only `rel` keeps an
  absolute tolerance of 1e-12, and a planted cache fault went unseen. FR-66's three findings were fixed.
  - **The stacked gate** (D229), with the X2 cache-key fix, found one real fault: three old-spelling IDs in FR-60's new
    code, caught by the rename's guard, now fixed (e90f23e8). Its other refusals were files killed at the 300 s cap under
    load. The re-gate is queued to start when the machine is quiet.
  - The lead's first declaration omitted each head's `additions_from`, so the IDs check refused it first.
- **The cost of long runs (D299 item 3):**
  - **P0:** the old 52 ms was load; the doubled step costs 15.2 to 15.6 ms.
  - **The mitochondria world's step limit moved.** The material term of 25 November (78c6184c, 4edf35c3) lowered MT-1b
    Step 0's admissible step from at least 16 µs to 14 µs, and no gate held that world. At 14 µs its error stays far
    inside the bands, so the rule binds on stability, not accuracy; whether the synthase's term should bind is a separate
    engine question. The user agreed a host row against a stated ceiling (branch `mt1b-step-row`). MT-1b's world parses
    only with the same development lift of the closure-lag budget that every MT-1b figure since D302 used.
  - **State 3** passes at 4 µs.
  - **The sparse field solver** is not bit for bit @2 on the 825-node tissue. D330's equality was shown on its own field
    world only, and the design note says the sparse solver is not bitwise in general.
- **A correction:** the gates' load was not only external. The lead's own agents ran on lane A CPUs in scopes without
  the lane lock, and `lane_busy` counts `cells-*` units only. An outside workload, which is not a Cells unit, also loaded
  every CPU from about 22:40. Pinning or pausing it is the user's.
- **The user's answers, 28 November:** leave for the judge's rerun; FR-39's Phase B as recommended, with the adviser's
  view taken; the MT-1b row; FR-40 waits for a better-matched study.
- **FR-39's Phase B** is redrafted under the adviser's conditions. The revised price is 8.25 to 12.0 agent-days. Version 1
  is a linear stretch law on a measured modulus; the comparison papers are uncited; an independent acceptance covers
  both the relaxation and the opening statistics. One home for the water flux law is the user's choice.

## D433: liquid routing's engine lands and c1 is renewed; FR-39's laws sheet gains four amendments before its acceptance; FR-61/62's protocol is audited and revised

2026-11-29, written at 03:58 UTC.

- **Liquid routing's engine is landed** at 15790e80 (tag `liquid-routing-engine-landed-2026-11-29`), from `lr-engine`
  769682a7.
  - Its D148 round ran at 9a372d80 and carries over to 769682a7 by D229, since the two later commits change test files
    only. The round record is `/mnt/workspaces/Cells/liquid-routing-build-20261128/round/SUMMARY.md`.
  - FR's bitwise landing set passed on lane B at 03:15 UTC: every windowed run bitwise, and nothing unexpected.
  - The trial merge onto main 9708e408 passed 533 tests: the changed test files, FR-38 v2's build test (main's only
    non-docs change since the round's base) and the guard set. The quiet measurement's seconds are folded.
  - **c1 is renewed** for G1's one declared difference. `crossrev-base/replacement_steady` is refused at both revisions
    by the same check, and the head's message gains FR-54 item 2's M1 tail. The new c1
    (`round/c1-769682a7/merged`, now read-only) is the old one copied as real files with that world's record replaced.
    The additive check names that one exception, and G1 at 769682a7 against it is 113 of 113 equal. `gate.sh` and
    `cache_qualify.sh` now default to it; the old c1 is kept read-only.
  - **Next:** step 10's registration tag, then step 11's strings tag and phase 1's runs. The stack of FR-56, FR-60,
    FR-66 and the X2 cache-key fix was gated on the earlier base, so its landing first checks the combination with this
    engine by D229.
- **FR-39's Phase B laws sheet** gains amendments 1 to 4, each tagged before any acceptance run and each only appending
  (`fr39-phase-b-laws-amendment-1` to `-4-2026-11-29`).
  - The code-blind references found that A2 as first written would fail a correct engine. An opening's allowed timing
    error moved every later value far outside the episode's bands. Amendment 2 conditions each episode's reference on
    the engine's recorded opening state, so the opening's error is judged once, at the opening.
  - Amendment 3 judges event rows as events. Amendment 4 judges the clock H in a swelling at its declared accuracy
    (D309's bound), not at the solver's tolerance, which the sheet says does not control it.
  - Landing 1 is conformed (77098910), and its D148 round passes. Landing 2's eight design decisions are accepted. One is
    the builder's recorded reading of a silence in the sheet: a σ_max lysis while a pore is open releases from the open
    state.
  - **A1's acceptance** is run by a non-builder. Its seeds and specs were hashed before any run and recorded by the lead.
    The lead's first brief left out the sheet's swelling comparison; that was corrected before any run.
  - **The slot count moved from 32 to 4** by the sheet's own remedy. At 32 slots the builder's development seeds reached
    0.913 of the clock bound, after openings re-step the population, and a refused honest run would fail A1. At 4 slots
    every seed stayed at 0.26, so A1 runs 384 populations, N = 1,536.
- **FR-61/62's registered protocol** is audited by a spec auditor at 609af8ef.
  - The audit found four points that would change what the references publish: P21's weak place at G6b, check 3 against
    LAWS §0's reading of N_A, an undefined scale s_R, and a missing plant key. It also found many smaller points.
  - The author's dated round (ceb63590) resolves them under ten strict-side rulings of the lead. Every published entry
    is now judged, and every criterion and sub-rule has a plant or a judge self-test.
  - The builder answered fourteen engine questions from the code. **The lead's ruling 3 is withdrawn:** a root
    residual above its bound stays a `domain` refusal, because naming a stage's residual needs a core change, logged as
    a follow-up. A root defect therefore leaves its arm inconclusive, never passed.
  - Four more rulings fold into a short follow-up round: the argument domain, the lock's integer parser, the end-of-run
    pairs, and P7's ledgers. The auditor re-runs before any tag.
- **Also landed:**
  - FR-61/62's design note of record (tag `fr61-62-note-landed-2026-11-29`);
  - FR-38 v2's live driver (tag `fr38-v2-live-landed-2026-11-29`);
  - FR-61/62 marked as designed, with FR-62's two deferred parts logged as waiting (9708e408).
- **The cost of long runs:**
  - The 14 µs step held to 12.6 s with no refusal.
  - The timed long runs use 12 µs, because 14 s was not reached before the deadline.
  - The timed block is quiet-gated from 03:15 UTC.
- **Found, not caused by this work:**
  - The origin-of-life invariance gate's frozen probe sets predate the law-ID hierarchy of 25 November, so the gate
    fails identically at main and at FR-39's head.
  - OL5's stored probe world predates the founder rule and is refused on main.
  - Both are reported to the user with a proposal.

## D434: liquid routing is registered and FR-54 passes its judged run; FR-39's landing 1 is accepted and landed; FR-66, FR-56, FR-60 and the X2 cache fix land

2026-11-29, written at 07:05 UTC.

- **Liquid routing (FR-54, FR-57):**
  - The tooling landed at 307d2f97, with no `src/` change. Its first format sample named a home-folder worktree as each
    record's snapshot, which the privacy scan caught before anything was pushed. The sample was regenerated from frozen
    `/mnt` snapshots on a clean branch whose history never held the path. The lead's second dated hash note was
    recomputed independently of the builder's list, and the judge's tagged reader re-parsed the sample with no fault.
  - **Registered** at 004c008d (tag `liquid-routing-registered-2026-11-29`), by fast-forwarding main to the exact commit
    the lead's step-10 checks ran on. Those checks:
    - the builder's checks;
    - the judge's 156 self-tests and C0's 837 passes;
    - the sample regenerated equal under the masks, with the restart manifest's source hash read as a source-identity
      hash;
    - the guard set and 46 readers.
  - Main moved during the first pass (FR-66), so step 10 was repeated at the moved head, and main was held still until
    both tags.
  - The strings note followed as the next commit (7da377de, tag `liquid-routing-strings-2026-11-29`). It was checked by
    parse at the registration head: the 129 definitions, strings, ledgers and 21 retries are identical to the verified
    draft.
  - **Phase 1** ran 129 runs in 8 minutes from the tag's clean snapshot, with no driver failure. The lead recorded the
    tables' hashes before the judge opened them.
  - **FR-54 passes**, not provisionally. Arm 1 passes on all 521 entries and arm 2 on all 3,219, the stopped-run report
    passes, and all six of FR-54's plants are caught. No retry is owed.
  - **FR-57's phase-1 lines pass:** flow alone (arms 3 to 5) and the takeover (arm 7), with all ten of their plants caught.
    FR-57 stays inconclusive until arm 6 runs in phase 2.
  - **A regression the round missed:** the weekly tier 3 found three tests in `test_secreted_species_guards.py` reading
    a refusal by its exact ending, which FR-54 item 2's M1 tail changed. They are fixed to read the message head (test
    only, 8a7ccb82), and a search finds no other such reader.
  - The lift's gated landing for phase 2 is in its gate.
- **FR-39's Phase B, landing 1, is accepted and landed** at cccd3ccf (tag `fr39-phase-b-landing-1-landed-2026-11-29`).
  - **A1**, by a non-builder against the code-blind references, accepted 77098910:
    - all 19 counts of 1,536 vesicles in their pass bands;
    - every opening within the clock's declared accuracy;
    - the swelling within its bands;
    - P1 to P3 caught as the sheet names them;
    - the decade check not admitted, as the sheet provides.
  - The slot count moved from 32 to 4 by the sheet's own remedy. At 32, development seeds reached 0.913 of the clock
    bound after openings re-step the population; at 4, every seed stayed at the pre-opening floor of 0.26.
  - The laws sheet gained amendments 1 to 4, each tagged before any run:
    - inputs defined exactly;
    - A2 conditioned on the engine's recorded opening state, since as first written it would fail a correct engine;
    - event rows judged as events;
    - the clock judged at its declared accuracy (D309), not at the solver's tolerance.
  - Landing 1's merge with main reproduces A1's runs bit for bit, and its gate passed.
  - **Landing 2 (pore episodes)** is built. Two engine faults were found by development runs and fixed. Amendment 5 is
    being drafted from the build's evidence that the episode books' drift is rounding, not a leak; its bands are tested
    on seven development records before any tag. A2 does not start before the user's choice between rtol 10⁻¹³ with
    rounding-derived bands, and the named clock change.
- **Landed:** FR-56 and FR-60 (5797c801), the X2 cache-key fix (c35d708a) and FR-66 (e7252d96).
  - The stacked gate of 28 November was invalid, because its unit had a 6 GB memory cap and 19 test files were killed
    for memory; that was the lead's error. The re-gate on today's main blamed FR-66 alone, for a test stand-in lacking
    an attribute that liquid routing's engine reads. Its fixture was fixed (test only), and FR-66 passed its own gate.
- **FR-61/62's protocol:**
  - Two spec-audit rounds and fifteen engine questions answered by the builder from the code.
  - The lead's root-stop ruling was withdrawn: a root defect stays a `domain` refusal, inconclusive, never a pass.
  - The ω-start ruling was replaced by a stricter one: the anchors are declared as ±C·V₀, so the start voltage is exact
    by construction.
  - Part 4 is under the auditor's check before the criteria tag.

## D435: liquid routing's registered comparison passes: FR-54 and FR-57, confirmed by the independent checker

2026-11-29, written at 08:50 UTC.

- **`liquid-routing-v1` passes for both requests.**
  - **FR-54** passes on all three lines in phase 1: the first step (arm 1), the exchange (arm 2) and the stopped-run
    report. All of its plants are caught.
  - **FR-57** passes on all three lines: flow alone (arms 3 to 5) and the takeover (arm 7) in phase 1, and flow beside
    diffusion (arm 6) in phase 2. Every plant is caught.
  - No retry was owed in either phase.
  - **Phase 1** ran 129 runs from the registration tag's clean snapshot (004c008d). **Phase 2** ran 5 runs from the lift's
    gated landing (9017859a, tag `liquid-routing-phase2-registered-2026-11-29`), with its strings note the next commit.
  - The tagged judge (cd5e5b51) was unchanged throughout. C0 ran before each table was opened, and the lead's hashes of
    each table predate the judge's reading.
- **Phase 2's departure from the protocol's letter, and its remedy.** Phase 2's `src` differs from phase 1's by the lift
  and by FR-39's landing 1, which landed between the two phases. A trace of arm 6's runs found three executed files that
  differ from the rehearsed lift branch, none in arm 6's physics: the energy check, the mechanics interfaces and the ID
  checks. By protocol §5 step 13, arm 6's rehearsal was repeated at the landing before its tag, and it passed with no
  miss. The rehearsal's strings note took the landing's revision as `lift_revision` in a dated copy.
- **The independent checker** (protocol §5 step 14) confirms all six of its duties:
  - provenance of all 134 runs, with snapshots equal to their tags' trees and tables equal to the lead's hashes;
  - the exporter's refusal kinds, against the engine's own refusals;
  - the strings notes against every run;
  - the judge's scoring, re-run from its own archive and byte-identical in both phases;
  - the three recorded flags on `F7 h=1.0`, as CRITERIA §3.1's expected difference from its no-router twin;
  - the first-run rule: no registered world was stepped before its tag, and the rehearsals used invented worlds only.

  It names three departures of letter, none touching a verdict: phase 2's wider `src` difference (above); the second
  format-sample note's name, which is not amendment 7 item 9's form; and a cosmetic log line. The record is in
  `/mnt/workspaces/Cells/lr-checker-20261129/`.
- **Next:** the wash's retirement landing (protocol §3.3), once FR-49's B and C1 have run; and the collector's opening as
  a node, later.

## D436: the afternoon's rulings of 29 November: A2's go, FR-59's plan, FR-38 v3's second audit round, and the rotor's format sample

2026-11-29, written at 15:05 UTC. The lead's rulings under D430's delegation. The adviser timed out, so each was made
on the stricter reading.

- **FR-39 landing 2's acceptance A2 is running** (route (a), D433), from 14:49:47 UTC, as seven units in cells.slice.
  - **Bound before any registered run:** `spec/a2-seeds.json` (6237a7a2…), `spec/a2-spec.json` (4918b2cb…) and
    `registered/manifest.json` (792da519…). They bind the sheet's amendment 5 tag (30a057a8), the build 6f7e3ccb and
    `conditioned_am7.py` in its default form.
  - **The seed check departs from A1's method, accepted.** No integer literal lies inside the seed block, which was
    chosen before the new reference outputs existed. A1's 10⁷ margin below the block can no longer be met: the new
    float-heavy outputs leave no gap that wide anywhere in [10⁹, 2³²), the largest being 7.4 × 10⁶. The margin's 16
    hits are each classified, per file, as a float fragment, none seed-like. Both scans are bound in the seeds file.
  - The lanes are CPUs 12, 13, 22, 28, 29 and 31, with 28 in place of the planned 30.
- **FR-59: the plan step's rulings,** for landing 1 (`/mnt/workspaces/Cells/fr59-build-20261129/PLAN.md`).
  - **L1 (c):** the trapezoid below the floor, with the excess recorded. **L3:** no composite operator beside the
    booking. **The calcium pumps:** under Q3 (a), the exact pick is refused by name; admitting it later takes its own
    D327 check.
  - **The order is the note's:** landing 1 first, then the protocol, tagged after Q2, with no registered world stepped
    before its tag. The independent acceptance of landing 1's identity claims comes before landing 1 lands.
  - **The held bath:** the note's §5.2 adds zFφ_b to a voltage that already holds it. The general form is adopted: each
    end's divided potential (RT ln c_b at a held node) and the patch's mean voltage. On the engine's own rows the general
    form closes @3's ledger within 2.4 ε of the flows, and the doubled form misses by about 9.5 %, which gives the
    acceptance a sized plant. The booking makes the ledger an identity, so the closure is consistency, not evidence.
    Arm 3, a held bath at +20 mV, joins the registered comparison as its outside reference (D430's rule).
  - **The price, accepted:** landing 1 at 2.55 to 3.6 agent-days and about 3 to 4 CPU-hours, against the note's 2.15 to
    2.65. The excess is D148's round, D327's probe and X2's development run, which the note did not price. FR-59 in all
    is 6.45 to 9.2 agent-days with Q2 (a), against the note's 4.8 to 6.1, or 4.4 to 6.3 with Q2 (b). Q2 is decided after
    landing 1.
- **FR-38 v3: the spec audit's second round** (`/mnt/workspaces/Cells/fr38-v3-protocol-20261129/AUDITOR-ROUND2-RELAY.md`).
  - **κ_M is 128**, the engine's declared share domain (`SHARE_ULPS`), replacing N_ℓ/2. On synthetic share states the
    auditor showed that the filed bound fails states the engine's own check accepts. A bound below the engine's domain
    can fail an honest engine. N_ℓ/2 stays in the constants note as the expected value, with residuals reported
    against it beside the verdict.
  - **F13 is narrowed:** E, F, `int_S` and `int_J_I` keep their C2 judged, and only their order (C3) is reported. The
    auditor's engine-like stand-in found no resolved order outside [2.5, 3.5], so dropping C2 was not supported.
  - **The residuals R01 to R10 are ruled:**
    - a plant is caught only where the honest entry at h passes;
    - a table refused for its `SHA256SUMS` still has its entries judged, and the refusal caps the verdict;
    - the judge forms the export's net itself;
    - C0's label series are required at cells and finite nodes only.
    Four of them wait on engine facts from the builder (R02, R03, R05, R06). Seven sub-rules gain owed self-tests.
- **The rotor's format sample** (TABLE.md §7): the judge's structure-only parse of the sample at 983f16bf found one
  departure, and it is the sample's.
  - **The departure:** a parse-refused run echoes the raw definition's `"rpm"`, where TABLE §4 wants the registered
    block's `"rad_per_s"`. §7's "must find no fault" is read strictly: the builder fixes the exporter, the sample is
    regenerated with a second dated note of its sha256s, and the judge's tag follows a clean parse.
  - Arm 6's empty `checks`, with each lane's closure under the record's `extra`, is accepted.
  - The judge's reader refuses to judge when any note line is malformed, so that no malformed line can drop a sample's
    refusal.
- **The lead's privacy scan** (outside the checkout) compared main with main when run as `main HEAD` from a worktree. It
  now defaults to the worktree it runs in and refuses a range that adds no commit. Every scan quoted today was rerun or
  named its branch.
- **Two test splits and their quiet measure.** The splits are FR-39 landing 1's permeating-lumen file and the rotor's
  runs file. They are gated as stack 12 on main b96cab59, with the rotor's tooling, on lane A's CPUs 0, 2, 16 and 18.
  - **The measure:** cold, at cap 90 s, on the trial tree. The new worlds file measured 89.46 s, under the cap but
    without margin at the day's load, and is to be re-measured on a quiet machine.
  - **The timed block's figures:** from about 14:04 UTC jobs outside Cells were pinned to the timed cores' siblings, so
    the block's figures from then on are void under its own rule.

## D437: FR-58's plan step: its fresh price and the lead's rulings, and the wash's retirement begins

2026-11-29, written at 15:35 UTC. These are the lead's rulings under D430's delegation, on the plan
`/mnt/workspaces/Cells/fr58-plan-20261129/PLAN.md`. The design note of record landed at 2a06bac5 (tag
`fr58-note-landed-2026-11-29`, docs only).

- **The landings:**
  - **L1:** groups carried through the reactions by K1.
  - **L2a:** an addendum to the note, docs and a probe, giving (b)'s frozen values, its plants and its kernel. It comes
    before any (b) code.
  - **L2:** option (b) on the cycle kind.
  - Each landing has an independent acceptance before it lands.
- **L2 is built, not held for row fuel.** D385 ruled (b), and D430 approved its limited claim with no row fuel now.
  - Without row fuel, (b) reaches no phosphoryl carrier in any world in the checkout. It does reach the unheld redox
    rows (NADH and NAD, Q and QH2, cytochrome c), O2 and AMP of the one world that declares the one-end cycle laws.
  - Until L2 lands, a carrier that a cycle mode changes at one end is refused by name.
  - Holding L2 would save 2.5 to 3.5 agent-days now. That is the user's to choose.
- **The rulings on the plan's ten questions (§8):**
  1. The names are as proposed.
  2. L1 and L2 are built in turn, and L2a whenever an agent is free.
  3. L2's kernel is K4, the step's departures solved at their exact fixed point, if L2a's probe confirms that it keeps
     totals exact, stays non-negative and is second order. K2 drifts label totals between unequal pools. Conserved
     accounting decides between them, and K2's lower cost does not.
  4. A group row's ID is `<group>/<carrier id>`, which can never be a species ID.
  5. The compiled rows go in the existing neutral-arrival world. They move out only if a quiet re-measure passes 80 s.
  6. The allow-list is as listed: nine partners are admitted, each with its check, and the rest are refused by name,
     each a priced door.
  7. X2 and the projective mode beside groups are refused by name in version 1.
  8. There is one independent acceptance per landing, each before its landing.
  9. **The order:** L1 after the wash's retirement lands. L2 after FR-59's landing 1, since both edit
     `surface_pump_v3.py`.
  10. **The two domain claims under D430's rule:** each is an inequality with a proof, so each is treated as a proved
      bound. The acceptance checks the proof and runs the row, and a plant shows that the check can fail.
- **The fresh price, accepted:**
  - L1: 4.9 to 6.05 agent-days, against the note's 4 to 4.75. L2: 3.35 to 4.7, against 1.5 to 2.
  - FR-58 in all: 8.25 to 10.75 agent-days and about 18.5 to 28.5 CPU-hours, against the note's 5.5 to 6.75 and no
    CPU figure.
  - **L1's gap:** an allow-list with a check per partner, the D327 probe, the partners added since the note's revision,
    and the plants.
  - **L2's gap:** the kinds' hook reports only a row crossing between nodes, so a carry from row to row needs its own
    report. K1 does not apply inside the IMEX step, and (b) had no frozen values or plants.
  - The price is reported to the user.
- **The wash's retirement begins** (`docs/LIQUID_ROUTING_DESIGN.md` §3.1; protocol §3.3). Its three conditions are met:
  arm 7's bitwise check passed (D435), FR-49's B and C1 runs have finished (D426), and FR-45's W2 and W7 have finished
  (D416).
  - `scheduled_compartment_wash@1` becomes a refusal at parse that names the router.
  - Its tests are renamed with the operator, and the frozen checkpoints of washed worlds are renewed (D350).
  - Tagged registrations and old tags keep their names.

## D438: the Xenopus bioelectric cancer lane restarts at XC1 as the highest priority, with the user's decision on its options

2026-11-29, written at about 18:10 UTC. The user, on the lane idle since XC0's pass (D359): "lets get it back with highest
priority", and "get adviser also in on the restart of XC". On the plan step's report: "Lets go as you see fit and I accept
the options you and adviser agree on".
- **The plan step** (`/mnt/workspaces/Cells/xenopus-xc1-plan-20261129/`; D226's order: the evidence ledger, then a
  parse-only probe of the carrier) found, for Chernet and Levin 2013's matched three KRAS arms:
  - fold changes in incidence, Table 2's 1.32 (P = 0.01) for Kir4.1 and 1.02 (P = 0.4) with the SLC5A8 block, the
    1.3-fold figure confirmed;
  - no sample sizes, intervals or voltages for those arms. KRAS's depolarisation is "data not shown".
  - Counting each published number's role, the free parameters (at least 6) exceed the scored numbers that bear on
    transport (2) in every counting. **So on the KRAS arms XC1 cannot fail as a replication.** Its result there is worded
    "tested physics plus conditional projections" (D226), and the user accepts that wording.
- **The scored part is the paper's Xrel3 and GlyR family:** five membrane voltages (n = 5 each), kept separate from the
  KRAS arms, as the lane's review requires. The plan's engine probe covered the carrier and the inward rectifier, not
  that family's chloride side, so a parse-only probe of the chloride side comes next.
- **The options, as the lead and the adviser agree them:**
  - **now:** option 0, the repair of XC0's builder, whose IDs predate the rename of 25 November (validation only);
  - **then** the chloride-side probe;
  - **then** option B: the carrier's and the inward rectifier's physics, qualified against independent oocyte
    electrophysiology by a code-blind references agent, in one-cell, two-cell and mosaic worlds, with a fitted response
    layer on the validation side whose KRAS incidences are projections only. It stops at D226's decision point.
  - Option C, HDAC and incidence inside the engine, waits for the data question. Writing to the 2013 authors for the
    supplement's table, the raw counts and any KRAS voltages is the user's own choice.
- **Butyrate inside the cell** starts at a small non-zero value, as XC0 did, which keeps FR-59's empty-pool work off the
  path.
- **The carrier's stoichiometry** has no butyrate-specific source. Lactate's 2:1 comes from two laboratories' abstracts, an
  indication only, so the sodium count stays a declared parameter, shown at 2, 3 and 4 (the single-study rule).
- **The engine gaps found are general features, each its own landing with its acceptance:**
  - a material term for the charged trace rows a carrier moves;
  - the parameter on every edge of the diagram form (the gap queued at D310 and D329);
  - the carrier's anion leak;
  - sourced kinetics.
  HDAC binding with charged ligands, and any incidence model, are new engine work for option C.
- **The roles:** the plan agent read both the scored numbers and the engine, so it is neither XC1's builder nor its
  references agent. A fresh references agent works from the physics alone (D226), and the builder never receives the
  withheld numbers. The lane's agents run on Sonnet (D226).
- **Capacity:** XC1 takes the next free agent slot and gate lane. FR-38 v3's work yields first.

## D439: rotary-load-v1's registered judgement: FR-61 and FR-62 fail on arm 3's line; arms 4, 5 and 6 pass

2026-11-29, written at about 22:30 UTC. The judge's first pass on the registered tables. It owes no retry, so it is the
whole judgement. The independent checker confirms it next.
- **The registration:** `rotary-load-registered-2026-11-29` (3aae7f44), with the strings note `rotary-load-strings-2026-11-29`
  (a141b6ed).
- **The runs:** all 55, from the tag's clean frozen snapshot. The lead recorded the four tables' sha256 values before any
  judge read them. The judge ran from a clean extraction of its tag (009c3b9c), and C0 passed on every reference file.
- **Arm 3 fails.** 13 C3.1 entries of the `reverse` series (the population's reverse one-way record) exceed their tolerance,
  by 1.13 to 1.82 times, all at the finest step h = 1/256, in worlds L1-0 and L1-1.
  - The same worlds pass at h = 1/16, L1-h passes at both steps, and every other series passes.
  - The judge's separate recomputation of those 13 tolerances, from CRITERIA §1 and LAWS §9 without its own code, agrees
    to six printed digits.
- **Arms 4, 5 and 6 pass, and all 21 plants are caught** by their named paths.
- **The verdicts:** FR-61 and FR-62 each fail on line 3, the loop with a chemical source at a held drive (protocol §6).
  - **The fail is final** for this registration, and the fail stands on record beside any later pass.
  - **No bound is corrected after a registered run** (CRITERIA §10). The rehearsal met this bound, with `reverse` at
    0.50 of it, so CRITERIA §10's rule that no final fail rests on an unmet rounding bound does not apply.
- **Next:**
  - the independent checker (protocol §5 step 13);
  - a diagnosis, non-blind and labelled post-verdict, by an agent who is not the author, the judge or the checker:
    whether the cause is the engine's arithmetic for the reverse record, the bound's rounding count, the reference or the
    scale. It changes no verdict.
  - Any new run is a new registration, the user's decision.

## D440: no request to any paper's authors; XC1 works around the missing data from published and independent sources

2026-11-29, written at about 22:45 UTC. The user: "So we're not sending anything to authors in this resarch we must work
around it get adviser in on it".
- **No request to any paper's authors,** for raw counts, supplements, constructs or unpublished values. This replaces
  D438's "writing to the 2013 authors … is the user's own choice". The plan's option 0 and the XC2 ranking proposed such
  requests; both are superseded. The letter drafted in the lane folder is kept for the record, marked never to be sent.
- **The adviser's constraint:** a test counts only if its scored numbers exceed its free parameters and its outcome is not
  already known. The lane's agents have now seen every 2013 voltage and the closed-form results, so anything re-run on those
  voltages is labelled analysis, not a registered test.
- **The workaround, in order:**
  1. **The one author-free comparison that can fail:** option B's qualification of the carrier and the inward rectifier
     against independent oocyte electrophysiology.
     - Each source's availability and licence is checked through Europe PMC's metadata, not inferred from a blocked fetch.
     - The full texts pass D421's countability gate (fit form, error type, n). With lactate's 2:1 from two laboratories,
       the two-studies rule then applies.
     - What an oocyte current–voltage world needs (the charged-row material term, the parameter on every diagram edge, a
       clamp or held-drive form) is probed by parse, and only those engine gaps are unheld.
  2. **The 2014 counts as a held-out test.** They carry n, so intervals exist. The question is whether a model calibrated on
     2013 predicts a 2014 arm blind: the same oncogene, readout and stage, and an arm that does not rest on the
     unmeasured chloride. If the response observer's free parameters are at least the scored arms, these are projections
     again.
  3. **The 2013 voltages as projections over declared alternatives:** the recording bath, the balancing cation, and steady
     state against transient. Only statements that hold in all of them are drawn.
  4. **"No n" is verified** against the public record, Table 2's footnotes and the supplement's availability, before
     anything rests on it.
- **The note on main is corrected** (ac349e00). The published GlyR hyperpolarisation needs either a transporter at steady
  state or an impalement within minutes of the bath change, since a passive cell shows a transient of about 12 to 16 mV.
  The published data cannot choose between them.

## D441: rotary-load-v1's independent checker confirms the registered fail

2026-11-29, written at about 22:55 UTC. The checker wrote its own code from CRITERIA, LAWS and READOUTS. It hashed its
results before it opened the judge's record (`/mnt/workspaces/Cells/rotary-load-checker-20261129/`, `checker_record.json`).
- **All seven duties are confirmed:**
  1. **Provenance:** the snapshot equals the tag's tree, the tables equal the lead's hashes, and all 55 records are bound.
  2. **Every run's `definition` agrees with its `inputs`.**
  3. **The strings note** holds against every run's IDs.
  4. **The engine constants** are found in the snapshot's source where the derivation says.
  5. **Every `host_patch`** matches its patch file.
  6. **The checker's own recomputation of every entry, plant and verdict** agrees with the judge throughout. The 13 failing `reverse` entries agree to the judge's six printed digits, each formed three ways.
  7. **The first-run rule** held.
- **The verdicts stand (D439).** Arm 3 fails, and arms 4, 5 and 6 pass. All 21 plants are caught, and FR-61 and FR-62 each fail
  on line 3. The fail stays on record beside any later pass.
- **The failing entries' size:** errors of about 4 × 10⁻²² to 4 × 10⁻²¹ fmol against tolerances about 1.1 to 1.8 times
  smaller, at the finest step only. The other 51 `reverse` entries of the two worlds pass, the largest at 0.95 of its
  tolerance. A post-verdict diagnosis, labelled and non-blind, is running.
- **Three departures of letter, none touching a verdict:**
  - The constants note's derivation names `src/cells/laws/forms.py` where it means `src/cells/laws/cycles/forms.py`. The file
    is equal at both revisions, and the constants are where the derivation says.
  - Plants P5 and P9 differ from the reviewed head (6998240e) in docstring lines only, which reading 6 asked for. Their code
    is equal by syntax tree.
  - The lead filed no separate record of the patches' sha256s (protocol §5 step 6). Each run's `host_patch` sha256 equals the
    snapshot's patch file, which binds the same thing.

## D442: rotary-load-v1's fail is diagnosed: a defect of the registered rounding bound, not of the engine's physics

2026-11-29, written at about 23:05 UTC. The diagnosis is non-blind and labelled post-verdict, by an agent who is not the
comparison's author, judge or checker. It changes no verdict: the fail of D439 and D441 stands
(`/mnt/workspaces/Cells/rotary-load-diagnosis-20261129/DIAGNOSIS-POST-VERDICT.md`).
- **The cause:** LAWS.md §9.3's rounding count leaves out a path the engine's `reverse` record takes.
  - FR-50's one-way closure (`one_way_split.close_one_way`) adds to `reverse`, each step, its own trapezoid and the closure
    gap's negative part. The gap carries the rounding of the net count's two adds per step, so it is rounded at the net
    count's size, here about 200 times the record's own.
  - §9.3's premise, that every rounding is relative to at most the record's own scale, fails for the roundings the
    closure imports. At a held drive the gap keeps its sign within a binade of the count, so the excess accumulates.
  - It grows linearly with the step count S, at a slope up to about 400 units of the record's scale per step against the
    count's 32. So the coarse step passes, and only the finest fails.
- **The evidence:**
  - A pure-Python replay of the engine's arithmetic matches it bit for bit at every step of nine runs.
  - On a 48-world scan of the same shape, 23 fail at h = 1/256 and none at h = 1/16, so L1-0 and L1-1 are typical, not
    outliers.
  - An exact decomposition shows the net count's rounding as the term that grows.
  - The reference meets its 40-digit requirement, and the record's own scale is right for its own roundings.
- **A corrected count, for a later registration only** (CRITERIA §10 allows none for this one). The bound adds 2(S + 1) u times
  the net count's total variation, and a term per unit time for the gap's other parts. It is derived, not fitted. Under it,
  every registered arm 3 `reverse` entry lies at most at 0.03 of its tolerance.
- **Why the rehearsal passed:** its one strong-drive world spent its steps in binades where the count's two adds nearly
  cancelled, peaking at 0.50 of the bound. CRITERIA §10's condition was met, so the fail stands.
- **A separate engine finding:** the one-sided closure makes the smaller one-way record inherit the net count's rounding. Its
  relative error grows as about S u (J/J⁻), reaching 1.4 × 10⁻⁷ in an invented world at a concentration ratio of 10⁶.
  - **A candidate fix,** tested only in the replay: put the gap, of either sign, on the larger record.
  - It changes FR-50's closure, the rule FR-42 shares, so it is an engine change with its own D148 round and qualification.
- **What follows is the user's decision:** whether there is a version 2 of the comparison, with the corrected count and new
  runs as a new registration, and whether the engine fix comes first.

## D443: the night of 29 to 30 November: FR-59's landing 1 passes its independent acceptance, FR-38 v3's judge is tagged and its label constant re-filed, and FR-58's L1 passes its D148 round

2026-11-30, written at about 00:35 UTC (committed 00:39).
- **FR-59's landing 1: the independent acceptance.** D436's order puts the acceptance of landing 1's identity claims
  before it lands. A fresh reviewer, with its own worlds, harness and 50-digit yardstick, read the code at 66ced021
  (`/mnt/workspaces/Cells/fr59-acceptance-20261129/out/results_index.json`).
  - **The five claims hold:**
    1. the raw sum closes on every step (13 honest runs, at most 0.0102 of its bound);
    2. the energy ledger less the recorded excess closes to rounding (at most 0.108 B_K, where the default booking on the
       same worlds is at 2.7 × 10⁴ to 2.7 × 10¹⁴ B_K);
    3. the state is bit for bit the default's outside the picked heat fields and the excess, on the host, jitted and
       compiled paths;
    4. a restart is bit for bit, in the same process and in a fresh one;
    5. X2 holds an exact step whose excess changes, out of band and counted toward the cap.
  - **Four qualifications, ruled by the lead as fixes before landing:**
    1. **The bound:** B_K = 2.5 ε (K·M_K + S_K), from X2's M and the shares' floor terms, not from the flows. S_K is
       carried in `exact_heat_terms_pJ`.
    2. **X2's mirror case,** where either half's excess changes while the full step's does not. The doubled step returns a
       sixth flag only where the state carries the excess, and the step is held out of band and counted toward the cap.
    3. **A run-time identity check.** `validate_checkpoint` had accepted a checkpoint with the excess dropped, since the
       ledger did not read it.
       - A new ledger, `exact_energy`, is the energy ledger less the excess.
       - Exact-alone worlds are held to B_K. Mixed worlds are held to today's energy bound (ruling (iii); (i) was the
         fallback, had an honest mixed world failed).
       - X2's residual stays the raw ledger (ruling (a)).
    4. **The note:**
       - the patch-wide swap is accepted as L1 (c);
       - "grows" becomes "changes";
       - the flows-relative figures are marked world-dependent;
       - the trapezoid plant is named as the exemption's removal;
       - a compiled default-against-exact row goes in tier 3.
  - **Built and re-checked.** The builder's one `src/` commit is 4f4c1947, at head 7fa7400e. The same reviewer re-checked
    it on its own worlds (`out7/results_index_7fa7400e.json`).
    - **Items 1 to 3 are confirmed:** each plant is refused at its row, and every honest and mixed world passes, so
      (iii)'s condition held.
    - **Item 4 is confirmed but for one sentence.** Removing the swap alone is caught by the dissipation check where an
      element's heat would fall by more than its 10⁻¹² pJ resolution, and by no check below it, not "only by the
      registered comparison's heat".
    - That sentence and four docstrings were corrected at 121d4282, docs and tests only.
  - **Disclosed:** in a mixed world a dropped level is caught only when it is large against today's bound: 10× is
    caught and 0.1× is admitted.
  - **D148's round,** at cc9fe22f against main 1ea8ab80: 16 of 16 worlds are identical, and X2's three worlds' doubled-step
    programs are byte-equal. The D327 probe is unchanged.
  - **Tests (D224):**
    - `test_exact_charged_heat_runs.py`, tier 2: the claims' honest worlds and plants at run time. It took 33.95 s cold,
      on two CPUs at a load of about 21.
    - `test_exact_charged_heat_x2.py`, tier 3, at the 90 s cap: the mirror flag and the compiled default-against-exact
      row.
    - A quiet re-measure is owed.
  - **What remains:** the stack gate with FR-58's L1 after the nightly, then the landing.
- **FR-38 v3: the judge is tagged.**
  - **The format sample** was assembled from `fr38-v3-build` at 236e6c7c, against the spec at 23bf48ee. It holds 36
    records, run at 8ec89c02 from a clean worktree, in nine files, with one refused entry of each kind. The lead's note
    of its sha256s (9152d441) was recomputed independently.
  - **Reading 5** (cfd35c1f) answers the judge's parse:
    - an entry refused at parse is one of refusal kind `definition`;
    - `checks` is null at a refused entry.

    Under it the sample conforms with no regeneration. The judge also gained a check that `checks` is an object at a
    completed entry.
  - **The tag,** `fr38-v3-judge-2026-11-30` at d55d0dc8:
    - C0 passes the six reference files with 0 faults;
    - the EXECUTION-KEYS note passes;
    - the self-tests give 266 of 266.
  - **An order departure, the lead's.** Protocol §6 item 8 puts the non-builder reviewer's confirmation of the engine
    constants before the judge's tag, and the judge was tagged first. The judge reads the latest constants note at
    judgement, so its code does not depend on the values.
  - **The constants review** (`/mnt/workspaces/Cells/fr38-v3-review-20261130/REVIEW.md` §1). The reviewer derived each
    constant from `src/` at 3cb45223 before reading the builder's draft. All seven values agree with the code.
    - κ_A's derivation left out the export's backward part, whose relative error reaches 2¹³ u in A and 2¹⁴ u in C.
      κ_A stays 4.
    - With that term, the filed count for κ_L gives 5.2 per step at C's `space_0` labels, above the filed 5.
  - **The lead's ruling: κ_L = 6,** the corrected count's value.
    - **Why:** CRITERIA §7 allows no filed value an honest run can exceed, and the rotor's bound failed an honest engine
      on an omitted path (D442).
    - The reviewer's projection count, about 3.5 there, is recorded as tighter, and nothing relies on it.
    - Every plant margin is formed at the ceilings, so no plant changes. The change is looser by one unit at labels.
    - The author files `ENGINE-CONSTANTS-2026-11-30`, and the judge's tag stands.
  - **Disclosed by the judge:** reading 5 makes a domain refusal a run-time kind, while TABLE's line on a domain refusal at
    parse remains. Such an entry would be refused under C0, the same outcome, and no registered run can reach one.
- **FR-58's L1 passes its D148 round:** head 08b6c3bc against main 55cc9d76, with no `src/` change on main since.
  - The label compare passes per world, 17 of 17, with only the six zero-size layout leaves new.
  - 261 derivative programs are identical.
  - The tier-3 readers are 6 of 6 unchanged.
  - The D327 probe is as listed.
  - FR's bitwise landing set passed.
  - Disclosed: the round script's compare call passed the wrong folders, and the compare was redone per world from the same
    traces.
  - **Test cost:** tier 2 would rise about 95 s against the plan's 20 to 31 s. The lead asked for at most about 45 s, or
    each row's seconds and reason.

## D444: 30 November, early: FR-59's landing 1 and FR-58's L1 are landed, A2 accepts FR-39's landing 2, and FR-38 v3's rehearsal passes, its constants moving to κ_A 7 and κ_L 8

2026-11-30, written at about 03:50 UTC.
- **FR-59's landing 1 is landed** at d299b46f (tag `fr59-landing-1-2026-11-30`; D443).
  - **The first stack gate refused** at A7's entity-sum guard: three new entity sums were not listed. The builder reviewed them and added the rows (87f933e0, tests only).
  - **The second gate passed:** tiers 1+2, 517 files, 0 changed; crossrev 11 of 11 identical; G1 113 of 113 identical.
  - The landed tree equals the gated trial. The 02:30 nightly ran on it and passed, which refreshed the scope map.
  - **The lead's landing tool:** a mistyped revision made its trial merge fail silently, and its real merge then refused, so nothing was committed. The tool now resolves the revision first, and refuses a trial merge that did not start.
- **FR-58's L1 is landed** at dac491a2 (tag `fr58-l1-landed-2026-11-30`).
  - **The independent acceptance,** at c81e7153 (src = 08b6c3bc), on the reviewer's own worlds and a 60-digit reference: all six claims are confirmed, each with a plant its own check catches, and no engine departure (`/mnt/workspaces/Cells/fr58-l1-acceptance-20261130/`, `verdicts.json` and `results_index.json`).
  - **Its four note findings,** folded at febcbd15:
    - §9's shares are bitwise only on the host or where nothing arrives;
    - fine windows and the projective mode are refused by their own rules;
    - §6.4 is corrected;
    - §7.1's cost is recorded as a known item.

    A parse-only row now checks the X2 and batch refusals from real definitions.
  - **The refused write:** the harness refused the reviewer's write of its `REPORT.md`. The reviewer did not retry, and the lead did not write the file on its behalf. Its report stands in its records and here.
  - **Tests:** the partners' seam row was restored at the lead's ask (0.95 s). Tier 2 rises about 87 s, with the compiled twin kept, since it is the only compiled check that groups leave the physics bit for bit.
  - **The stack gate passed:** tiers 1+2, 519 files, 0 changed; crossrev 11 of 11 identical; G1 113 of 113 identical. The landed tree equals the gated trial.
- **FR-39's landing 2: A2 accepts** (`/mnt/workspaces/Cells/fr39-acceptance-a2-20261129/registered/out/a2_verdict.json`).
  - 128 of 128 honest runs pass, the plants Q1 to Q6 are caught by their named checks, and there are no first-check failures.
  - **The decade repeat was not admitted:** the pore clock's bound refuses at the repeat setting. The laws sheet's A1.3 allows that outcome, and the per-vesicle check and the bands then stand alone.
  - Its inputs were bound before the runs (D436). Its builder merges today's main into landing 2 and re-checks it before its gate.
- **FR-38 v3: the review and the rehearsal.**
  - **The non-builder review** finished with no blocker, including its re-check of the driver at eb134358.
  - **Readings 7 and 8** set the kind of a refusal before the first accepted step. No verdict depends on them.
    - Where the engine refuses the declaration, the kind is `definition`, in reading 4's forms.
    - The driver's admission, the restart's load, memory and crashes are `harness`.
  - **The rehearsal** (protocol §6 item 11) ran at `fr38-v3-build` 1a7b4498 on the references' invented inputs.
    - The first table passes FR-38 v3: every run passes, and all 15 plants are caught.
    - The retry table has no C0 fault.
    - The restart reproduces the uninterrupted run bit for bit, at h and at 0.25 s.
  - **The judge's defect in invented mode:** its EXECUTION-KEYS confirmations were formed from the invented horizons. It was fixed, and the judge re-tagged `fr38-v3-judge-fix-1-2026-11-30` at 928a506e.
  - **D's hold `H@rel` resolves at q 2.32 at the retry. It is third order, so no amendment:**
    - in the code it is the SSPRK(3,3) extents;
    - at fixed output times it converges at third order: 8.67, 8.33 and 8.16 at 60 s, and rising to 6.63 at 30 s, where an opposing h⁴ term shows;
    - the 2.32 is the max norm pairing two output times;
    - at the registered horizon the first triple sits in its window (3.12), and the retry is made only for inconclusive runs (CRITERIA §1).
  - **Disclosed as a class:** C's `int_Q@tx` sits at a margin of 0.025 in the first triple, the likeliest trigger of a retry.
- **FR-38 v3: a third omitted term (D3), and the constants.**
  - **D3** is the free machines' stored rounding, which E, H, the counters and R inherit.
  - **The reviewer's sweep** covers the whole class: every rounding inherited from a stored state that feeds another row's flux. It bounds every path at once in the max-relative norm. On the filed count:
    - κ_A needs 5.27 at the declared-rate e^x and 6.09 at the domain bound;
    - κ_L needs 7.02;
    - the other five constants are unchanged.
  - **The lead's ruling, with the adviser: κ_A 7 and κ_L 8.**
    - The value is what the filed counting method gives once the omitted terms are in, D2's rule. Keeping 4 and 6 on a tighter count found only now would read as fitting.
    - κ_A is taken at the domain bound: F07 allows no filed value an honest run can exceed, and the declared-rate e^x is not guaranteed over a run. κ_M is likewise the declared domain.
    - Within the hour this replaced two earlier rulings: 5 and 7, on the reviewer's withdrawn figure of 4.78, and 6 and 8, on the declared e^x.
  - **The effects at 7 and 8,** from the judge's re-score of both rehearsal tables:
    - no verdict moves;
    - 12 of 710 readouts become unresolved, nine of them judged;
    - plant sizing is unchanged, since every margin is formed at the ceilings;
    - τ_h is wider at the amount- and label-named plants.
  - **Before the note's final form,** an independent agent checks the sweep's premise and arithmetic.
    - The note is filed as `ENGINE-CONSTANTS-2026-11-30-2` (542a2d54, with κ_A 6 as first filed), and is updated to 7 after the check.
    - The judge's reader accepts a same-date `-2` (dc7090f5), and the judge is re-tagged with it.
  - **The carry-over:** the rehearsal's engine is main at 9da99611, before the wash's retirement.
    - The builder traces FR-38 v3's invented worlds there and at the registration head, which is main with FR-59 and FR-58.
    - The reviewer checks every cited code line at the landed revision.

## D445: FR-38 v3 is registered and passes its registered judgement; the independent checker follows

2026-11-30, written at about 07:05 UTC. This is the third registered comparison of FR-38 (D354), the three readout
controls.
- **The registration** (protocol §6, item 12): `fr38-v3-registered-2026-11-30`, at 7dfa17c2.
  - **The head:** main, the spec, the references (`fr38-v3-references-2026-11-29`), the build and the judge. It
    landed through one stack gate with two heads: tiers 1+2, 521 files, 0 changed; crossrev 11 of 11; G1 113 of 113.
    The landed trees equal the gated trials.
  - **The spec carries:**
    - the criteria at their amendment 1 tag;
    - readings 1 to 9;
    - the EXECUTION-KEYS note;
    - the engine constants of record, `ENGINE-CONSTANTS-2026-11-30-2` (κ_A 7, κ_L 8; D444);
    - both format-sample notes.
  - **The judge:** `fr38-v3-judge-fix-2-2026-11-30` (2c5eb88b), the only judge that reads the note of record.
  - **The re-checks at the head:**
    - parse_check, with no cap risen;
    - the builder's tests and the guards;
    - the judge's self-tests and C0;
    - the format sample, regenerated, whose structure equals the 29 November sample's;
    - a nine-world trace against the rehearsal's engine, identical apart from FR-58's six declared zero-size leaves.
- **The runs** (item 13): 37, from a clean frozen snapshot of the registration tag, one cold process each on its own
  CPU (6, 7, 13, 22, and lane A's free half, 0, 2, 16 and 18, under its lock), from 06:40 to 06:59 UTC.
  - Every record names the snapshot and revision 7dfa17c2, with a clean checkout.
  - None was refused.
- **The table** (item 14): built from the records alone at 06:59:35, with A 17 entries, C 9 and D 11, nothing missing.
  The lead hashed it, and committed and pushed the hashes (700645a8, 07:01 UTC), before any reference value was read.
  The table folder is read-only.
- **The judgement** (item 15): the judge's code ran from a clean frozen snapshot of its fix-2 tag, with the
  registration snapshot's spec and references (07:02 UTC). **FR-38 v3 passes:**
  - all nine runs pass, with no fail, inconclusive, held entry, refusal or open confirmation;
  - the support runs' flags are their designed differences;
  - all 15 plants are caught by their named checks;
  - the controls (a), (c) and (d) pass, and no run is owed the retry;
  - the constants read are the note of record, and the execution keys raise no fault or flag.

  The record is `/mnt/workspaces/Cells/fr38-v3-registered-runs-20261130/judge/first-table.json`, read-only, with its
  sha256 beside it.
- **What the pass means.** FR-38's release into two pools, and its labels and per-producer accounting, now hold
  against code-blind references on the three readout controls. Their rounding bounds were derived from the engine's
  code and confirmed independently before the tag. The disclosures of D443 and D444 stand. That includes the
  first triple's nearest C3 edge, C's `int_Q@tx` at a margin of 0.025.
- **What follows:** protocol item 16, the independent checker, which has started. Its confirmation, or not, is the next
  decision.

## D446: FR-38 v3's independent checker confirms the registered pass; departures of letter and a correction to D445

2026-11-30, written at about 07:38 UTC. The checker is a fresh agent, not the comparison's author, builder, references
agent, judge or reviewer (`/mnt/workspaces/Cells/fr38-v3-checker-20261130/`).
- **It confirms the registered pass of FR-38 v3.**
  - **Its own scoring:** it rescored every entry from the criteria's text, not a sample, and froze and hashed its numbers
    before reading the judge's per-entry detail or code. Its scores agree with the judge's readout for readout.
  - **The verdict it reaches:** all nine runs pass, all 15 plants are caught by their named checks, (a), (c) and (d)
    pass, and no run is owed the retry.
  - **Its own plant sizes:** the record holds catch lists, not sizes. Pa1 is caught at 1.2 × 10⁹ τ_h, Pc3 at 3,333 to
    24,895 τ_h, Pd1 at 320 of 321 outputs, and Pd2 by C0. Every negative control holds bit for bit.
  - **The judge reproduced:** it re-ran the judge from the fix-2 snapshot with the recorded arguments, and got the
    record byte for byte (5d452404…).
- **Its provenance checks:**
  - **The records:** every record names the registration snapshot and revision 7dfa17c2, clean, with one CPU each and
    the compilation cache off.
  - **The snapshot:** every one of its files equals git at the tag.
  - **The table:** its hashes equal the lead's note, which was pushed at 07:01:29 before the judge started at 07:02:24.
  - **The echoes:** every echo equals its own definition and the registered blocks.
  - **The keys:** every entry's execution keys equal the EXECUTION-KEYS note leaf for leaf, with the trace estimate equal
    to `max_trace_bytes` to the byte.
- **Its departures of letter,** none of which can move a verdict:
  1. **`A reordered`'s controls:** its recorded definition lists `membrane_controls` and `polymerisation_controls` in
     reverse order, where the protocol keeps the controls' order. E3 holds bit for bit, labels included, and its `checks`
     differ, so the reordering reached the engine.
  2. **Pd4's count:** its catch count includes R_s's summed-loss identity, which the plant cannot move.
  3. **The table's build was relaunched:** the lead's first table-builder unit ended at once and built nothing. Its
     script was overwritten and not preserved. The relaunch built the table once.
  4. **The checkpoint's identity** in `A restart` rests on its content and timing, not on a recorded hash.
  5. **The EXECUTION-KEYS note** was filed at engine revision f7d7b60f. The builder's parse_check at the registration
     head found W unchanged.
- **A correction to D445.** "C's `int_Q@tx` at a margin of 0.025" was the rehearsal's figure, on invented inputs (D444),
  not the registered table's.
  - In the registered table, C's `int_Q@tx` is unresolved.
  - The nearest C3 edges are D's `H@rel`, resolved at q 3.132 inside its window, and D's `int_Q@tx`, unresolved.
- **The references' regeneration,** which the protocol's checker row lists and the lead's first brief left out. Added at
  about 08:00 UTC, after the checker's second report:
  - the references' own `regenerate.sh` and `regen_check.py` ran unchanged from the registration snapshot, from 07:42 to
    07:56 UTC;
  - all nine files of `references/out/` regenerate byte for byte under the seeds 11, 29 and 1129, with their check
    reporting "9 files equal under seeds [11, 29, 1129]";
  - the snapshot has no git repository, so the checker gave the writer a private read-only git view at the tag. That
    affects only the git details stamped in each file, and they came out identical.
- **FR-38's registered comparisons now stand as:** the first failed (D313), and the second (D381) and the third pass, each
  checked independently.

## D447: FR-58's L2 is landed after its independent acceptance found and confirmed the fix of one defect; FR-58's reach, for the user

2026-11-30, written at about 08:47 UTC.
- **L2 is landed** at acf3826d (tag `fr58-l2-landed-2026-11-30`). It is option (b) on the cycle kind (D385, D437): a label
  carried through a cycle kind's one-end changes by K4, once per inner step, as a row split.
  - **The kernel:** K4, capped at 64 sites, a larger world refused by name.
  - **The kinds' contract:** the one-end listing, the traced cycles report and the complete-cycle carriers.
  - **The transporter:** it admits those carriers, and reports crossings alone when cycles are asked. That fixed a
    double count found during the build. It sits behind a static switch, so today's program is unchanged.
  - **The owner:** its map, its refusals by name, and the cross-node map refused.
- **The evidence, split by the lead's ruling (with the adviser).** Physics the engine lacks stays out of `validation/`.
  - **The kernel's arithmetic,** at array level with nothing registered: §16.5's five frozen cases hold to 7.9e-16, and
    plants P1 to P10 are each caught.
  - **The engine path, on registered laws only,** in `host_p_world`, whose one-end laws need its closure, with raised
    capacities as test inputs:
    - the tracers follow FR-50's one-way records;
    - the twin is bit for bit;
    - restart is bitwise.
  - **D148's round,** per world: 17 of 17 label worlds and 13 of 13 kinds' worlds, with the 11 new layout leaves all
    zero-size; 261 derivative programs identical; FR's bitwise set passed; D327 with 30 stepped and none failed.
  - **The gate:** tiers 1+2, 522 files, 0 changed; crossrev 11 of 11; G1 113 of 113. The landed tree differs from the
    gated trial only by main's later docs.
- **The independent acceptance (IA2)** confirmed all six claims on its own worlds and an 80-digit reference, and found
  one real defect, F1.
  - **F1:** K4 took 1 − e^−u by subtraction, from the stored amounts, so slow carries lost relative accuracy. In engine
    runs the slow tracers were off by 24% to 45%, though at most 5e-15 of the pools in absolute terms.
  - **The lead's ruling:** fix it, not just disclose it, since a tracer of a slow exchange would be wrong in its own terms.
  - **The fix:** u solved from the step's reported losses, with expm1 and a series. A site every copy leaves passes its
    labels on (F9).
  - **IA2's re-check:**
    - the slow tracers now sit within 1.3e-7, 6.1e-8 and 6.7e-10 of the records;
    - its small-u probe is within 5.8e-16;
    - the domain holds to u = 9.3 × 10¹⁶;
    - F9 holds under strict float traps.
  - **Fixed alongside:**
    - F5: two converting kinds are refused by name across groups, a latent misread before;
    - F2: a refusal row that tested the wrong refusal;
    - F7: a docstring.
  - IA2 disclosed one error in its own tooling: three of its saved runs were overwritten after their analyses were made,
    then re-run and restored.
- **For the user, one item:**
  - **The reach:** (b) reaches the NAD, Q and cytochrome c bodies of `host_p_world`, not O2 or AMP as D437 recorded.
    Those fail the map's balance, are held by the closure, or have no partner carrier.
  - **The price:** about 4.15 to 5.7 agent-days with L2a, against D437's 3.35 to 4.7.
  - **The case (b) cannot reach:** a cross-node map, which no registered law reaches today. It is refused by name in
    version 1, and would need a generic one-end law in `src/`. That would be a new feature for the user to log, with its
    own note, D148 round and acceptance.
  - **Tests (D224):** tier 2 rises about 67 s. Both compiled rows are kept, as each is the only check of its claim.

## D448: completions and corrections to D446 and D447, from the adviser's review of the night

2026-11-30, written at about 08:55 UTC.
- **D446, the constants against the registered snapshot** (CRITERIA §7 gives the checker this check).
  - The checker read `SHARE_ULPS` and `FLOOR_FMOL` at the snapshot. The non-builder reviewer's line check of every cited
    range ran at dac491a2.
  - Every cited source file is byte-identical between dac491a2 and the registration's 7dfa17c2: `templated_polymerisation.py`,
    `label_shares.py`, `species_labels.py`, `species_reactions.py`, `contract.py`, `pump_composite.py`,
    `cell_replacement.py`, `records/io.py` and `execution/runner.py`. The only `src/` between them is FR-39's landing 2, in
    `assembly_lineages_v2` and `model_table.py`.
  - So the reviewer's line check stands at the registered snapshot.
- **D446, a departure the lead left out: the memory scope.** The protocol (§9, at the tag) says every run of family A,
  the retry's included, runs in a scope of at least 8 GB.
  - The lead's queue units ran at `MemoryMax=7G`. That is the lead's departure.
  - The peak was at most 2.71 GiB, under either figure, and no run was refused, so no verdict depends on it.
- **D447, what carried L2's D148 round to the landed head.** The round ran at 6f577f35. `src/` changed after it, with
  F1's and F9's K4, F5's refusal and `ALL_OUT`, so D229's no-src carry-over does not apply.
  - What carried it is three things:
    - the developer re-traced three of the round's worlds (`fr42_kinds_world`, `fr49_c4` and `labels_kinds`) at the
      fixed heads, identical against both the round's head and base traces;
    - the changed code runs only behind a `"cycles": "complete"` group, which no round world declares;
    - the final gate passed: crossrev 11 of 11, G1 113 of 113, tiers 1+2.
  - D327's probe and FR's bitwise set were not re-run after the fix.
- **The quiet tier rows (8d52150e)** went through the landing script's trial and guards, not a stack gate. The three test
  files that read `tests/test_tiers.json` pass at main, 247 tests. PROGRESS no longer lists the change among the
  independently accepted landings.
- **Two new tier-3 files have no entry yet** in `tests/tier3_record.json`: L2's twin and FR-59's x2 file. Its diff reports
  a new file as information, not as a block, so they are frozen at the record's next refresh.

## D449: the user's answers of 30 November on XC1, the rotor, FR-58 and the scratch folders; the agreed plans

2026-11-30, written at about 15:40 UTC. The user's words, verbatim:

> 1. go, I could not download those papers either there was no PDF download like on some others from the same providers 2.
> use sonnet if you have Opus safeguard, I'm not sure why it would be triggering we're not doing anything dangerious.
> 2. as you and adviser agree on
> 3. same
> 4. I give you approval for deleting stale scratch folders

- **XC1: go on the engine-gaps landing, logged as FR-70.**
  - It is an identity landing:
    - `cells.cycle.na2_anion_symport_diagram@2`, with zero new zetas, bitwise against @1, which is retired;
    - the material term declared in both sodium-anion laws.
  - Making XC0's builder faithful to its eight-edge design changes XC0's numbers, so it is a separate, stated step.
  - O1, whether a gated world declares the transporter kind, is left to the round and the gate. The near-empty heat
    item stays held.
  - A fresh agent makes the independent acceptance, against an exact kinetic reference.
  - **What it buys:** the carrier's arithmetic, qualified against an exact reference. It is not a replication.
  - **The held papers are unavailable to the user too.** That closes the option of two-lab agreement from them, and
    the role count is redone before any references agent starts.
- **XC2:** its design note, stopped by Opus 5.5's safeguards, runs again on Sonnet with the same brief, as the user
  directs. If Sonnet is stopped too, it is held again.
- **The rotor, agreed with the adviser: the engine fix first, then a version 2.**
  - **First, a plan step,** with no code. FR-50's one-way closure is shared by FR-42, and FR-58 L2's compiled check
    reads its records. So the plan lists every world and judged comparison whose `forward` or `reverse` changes, and
    whether G1 and c1 need renewing. Earlier passes stand at their tags.
  - **The constraint that decides the fix:** every one-way increment stays non-negative, and forward − reverse equals the
    net count exactly. That includes the case where the gap exceeds the larger record's increment, near stall.
  - **Version 2** is a new registration after the fix lands:
    - the bound is re-derived for the new closure;
    - every imported rounding is swept in all arms, with an independent check before the tag;
    - it is rehearsed on a scan of the failing shape at the finest step;
    - it discloses that its people have seen version 1's values.
  - XC1's landing gates first.
- **FR-58, agreed with the adviser: closed at L2.**
  - The reach and price stand as D447 records them.
  - No generic one-end law is built, since no registered law reaches a cross-node map.
  - One loose end: a backward-carry case is added to the existing parametrized seam row. IA2 found the row fed backward
    0, and F1's fix solves u on that path.
- **The scratch folders:** the approval covers the four under `fr38-v3-build-20261129/sample/`. They are deleted only if
  no committed note, decision entry or CHANGES section cites them.

## D450: XC2's design note, option C started, and option A's gate fixed before C reports (the lead's rulings with the adviser, under the user's delegation)

2026-11-30, written at about 15:44 UTC. The user delegated the Xenopus lane's options to what the lead and the adviser
agree (D438, D449). These rulings are the user's to overrule.
- **The XC2 design note** (`docs/lanes/XC2_REMOTE_INFLUENCE_DESIGN.md`, branch `xc2-design`).
  - It ran on Sonnet, after Opus 5.5's safeguards had stopped the first attempt (D449).
  - **Its conclusions:** XC2 cannot fail as a replication, since in every family the scored numbers do not exceed the
    response layer's free parameters. Its honest class is a mechanism test plus conditional projections.
  - **What its desk figures suggest, on assumed inputs:** passive voltage spread and a tissue field fall short by orders
    of magnitude. A diffusible signal needs D_eff ≥ 1e-10 m²/s and a half-life above about 30 h. Butyrate uptake by the
    remote cells has the wrong sign. The paper's own data imply a relay through remote HDAC1.
  - **Before it lands,** the lead's review asked for two wording fixes:
    - no exclusion is claimed ahead of sourced inputs;
    - the assumptions sit beside the 3 to 3.5 sigma figure.
- **Option C starts now,** on Sonnet: the search for independent sources, through official APIs only, of:
  - remote or mosaic data;
  - junctional coupling;
  - the medium's resistivity;
  - effective diffusivities and loss;
  - **the exclusion threshold itself.**

  Held texts stay held, since the user cannot fetch them either. **XC1's role-count redo** (owed by D449) goes with it.
- **Option A's gate, fixed now, before C reports.** A is the mechanism-exclusion study, with no new engine feature.
  - **An exclusion** means that, with C's independently sourced input ranges, the engine's closed-form-qualified signal at
    the published separation falls below a threshold taken from independent physiology.
  - **If the threshold can only come from the incidence data, A is a projection, not a test.** The lead then stops and
    tells the user.
  - **A starts with a plan step:** which of its three closed-form checks the engine already passes (cable, point-source
    field, diffusion with loss), building only what is new.
  - The note's writer and C's agent are neither A's builder nor its references agent.
- **Options B, D and E stay with the user.**
  - **B:** anatomy as data and an embryo mosaic.
  - **D:** regulation to behaviour and charged-ligand occupancy, only with two independent datasets.
  - **E:** a bacterial population, which the note does not recommend.

## D451: option C's first results; option A stopped by its gate; XC1's role count redone

2026-11-30, written at about 16:08 UTC. Option C (D450) ran on Sonnet through Europe PMC's REST API alone, reading
abstracts. Nothing was blocked or retried. Its notes, outside the repo:
`/mnt/workspaces/Cells/xenopus-xc1-plan-20261129/xc2-search/C_FINDINGS_20261130.md`.
- **No independent remote or mosaic data.** Every remote-effect source found is the original laboratory's. Two
  independent leads remain to read:
  - a mechanical neighbour effect of oncogene clusters in Xenopus (CC BY);
  - a measured millisecond long-range depolarisation after injury in zebrafish (CC BY-NC, analysis only: its numbers
    are never committed).
- **The embryo's junctional coupling** is a real gap: the classic sources are closed and held. P1 would sweep the
  coupling rather than source it.
- **No loss rate** for butyrate in embryo tissue is found. For a diffusing signal, A could state only the properties it
  requires, not an exclusion.
- **The exclusion threshold:**
  - **A physics floor exists for a field,** from the thermal-noise limit. On assumed inputs a field falls short at the
    broadband limit, but **not** at the narrow-band one. The note's §9 says so.
  - **The pathway threshold,** the smallest change at the oncogene site that alters the pathway, has no independent
    source. It can come only from the incidence data.
- **Option A is stopped by its gate (D450).** Apart from statements against a physics floor, A would be a projection,
  not a test. Whether to run A as a projection, or narrowed to its physics-floor statements, is the user's decision.
- **XC1's role count, redone** with the held papers closed:
  - **The count:** 4 to 6 scored numbers against 8 to 10 free parameters, or about 13 with the carrier's constants. So
    XC1 still cannot fail as a replication.
  - **What stays failable on permitted public data:**
    - the carrier and the rectifier against independent oocyte electrophysiology, with **no study countable today:**
      Coady 2004 and 2007 are closed, and Gopal 2004's full text is on the publisher's site only;
    - the chloride inequality against independent chloride data, of which none is found after the 4-cell stage;
    - the engine's physics qualifications.
  - **What FR-70 buys:** carrier arithmetic qualified against an exact kinetic reference, as D449 says. It is not a
    replication.
- **The XC2 design note is landed** at c5d6cc1d (docs only), with the two wording fixes and §9. C's last reads follow as
  a further commit.

## D452: the user pauses the Xenopus (XC) lane

2026-11-30, written at 16:35 UTC. The user's words: "so so lets  pause the XC work", then "not sure what it is". The
second refers to the safety classifiers that had stopped work in the lane.
- **Paused:** every XC item.
  - FR-70's build is held on its branch `fr70-build`. Its D148 round runs to its end only if it had already started.
  - XC2's search agent is stopped. Its last commit to the note, which adds §9.1, stays unlanded on `xc2-design`.
  - Option A stays stopped (D451).
- **Kept as they are:** the XC2 design note landed at c5d6cc1d, and D449 to D451.
- **Not affected:** the rotor's closure-fix plan, which is not XC work. With FR-70 paused, the closure fix no longer
  waits for FR-70's landing (D449).

## D453: the rotor's closure fix is shared and in place, with its round's pass rule fixed before it runs; a correction to D447

2026-11-30, written at 16:57 UTC. These are the lead's rulings with the adviser, under the user's delegation (D449), and they are
the user's to overrule. The plan is `/mnt/workspaces/Cells/rotor-closure-fix-plan-20261130/PLAN.md`.
- **Why the gap is one-sided today.** It was a deliberate rule: FR-42 stage 2 put the O(dt³) gap "on the side its sign
  gives", so both one-way records stay ≥ 0, and FR-50 inherited the rule (its design §2.1; D327, ruling 3).
  - At a held drive, the gap is the net count's rounding at the count's size.
  - The side its sign gives can be the record 200 to 10⁶ times smaller. That is what failed `rotary-load-v1` (D442).
- **D442's candidate fails the constraint.** Putting the gap on the larger record goes negative in 11,505 of 52,000
  adversarial cases.
- **The chosen rule, "larger, clamped":**
  - where F_t ≥ B_t: f = max(B_t + net, 0) and b = max(B_t, −net);
  - otherwise: f = max(F_t, net) and b = max(F_t − net, 0).
- **What the rule guarantees:**
  - every increment ≥ 0;
  - f − b = net, with one rounding, and exactly when the clamp acts;
  - the smaller record bit for bit wherever the net agrees with F_t − B_t;
  - the gap fields unchanged.
- **What the replays show:** the failing scan goes from 23 of 48 worlds to 0, with the worst ratio from 2.06 to 0.026.
- **Ruling (i), shared:** all five callers of `close_one_way` change together, labels included. Records only would
  break FR-58 L2's tier-2 tracer check.
- **Ruling (ii), in place, with no new ID** (D449; the pre-alpha rule that reproducibility rests on tags, not old code).
  One-way records and label shares move in every world that declares them. These passed comparisons would not reproduce
  at the head, though they stand at their tags:
  - FR-50's registered comparison;
  - `rotary-load-v1` arms 3 to 5;
  - FR-49's World L;
  - liquid routing's labelled worlds;
  - FR-38's, if the round finds them changed.
- **What it supersedes, by name:** FR-42 stage 2's one-sided rule and D327's ruling 3. FR-50's design §2.1 is updated in
  the same landing.
- **The round's pass rule for changed worlds, fixed before it runs.** D148's identity cannot apply to them. A world with
  records or labels passes when:
  - every other field is bit for bit, and so are the gap fields;
  - forward − reverse meets the net as today;
  - each record lies within the recorded gap of its base value;
  - label closure and the partition hold.

  The round also classifies each of these as identical or changed: FR's bitwise set, the 261 derivative programs, the
  17 label worlds, the 13 kinds' worlds, and FR-38 v3's nine invented worlds.
- **The acceptance, by a fresh agent:**
  - an exact reference for forward and reverse separately, at a held drive and a fine step;
  - the tie case F_t = B_t, with its rule stated and the host equal to the compiled run;
  - plants: today's rule, a smaller-kernel error that the records must catch, and a larger-kernel error that only the gap
    sees.
- **A correction to D447.** In FR-58 L2's compiled world, c1's backward flow of about 1.4 × 10⁻³ of the forward was this
  closure's gap, not chemistry.
  - So IA2's engine-level slow-tracer figures were measured on that artefact.
  - K4's fix rests on the array-level probe and the seam rows, so L2 is not reopened.
- **FR-70** (paused, D452): its staged snapshots and rehearsal traces go stale when this fix lands, and its resume
  freezes them again.
- **Version 2,** after the fix lands:
  - redrawn worlds, with the draw bound before any reference output exists;
  - a bound re-derived for the new closure;
  - a sweep of every inherited rounding, and an independent check before its tag;
  - a rehearsal on the failing-shape scan;
  - a disclosure of who has seen version 1.
- **Prices:** the fix at 2.75 to 3.75 agent-days and 6 to 9 CPU-hours; version 2 at 4.75 to 6.75 agent-days and 11 to 16
  CPU-hours.

## D454: Lead-takeover review: revised approvals for repository cleanup, gate speed, risk-based acceptance and science order (A1–A4, B1–B3)

2026-11-30. User and adviser's revised approvals on the lead-takeover review. Optimization and cleanup tracks (A1–A4) proceed in parallel with active science (B1–B3); science does not wait for the optimization programme.

- **A1 — Worktree, branch and scratch hygiene:**
  - Save active `rotor-closure-fix` work first.
  - Inventory and remove verified finished worktrees while preserving active, dirty, locked, unmerged or detached work, unique commits, frozen evidence, `rotor-closure-fix`, `visualizer` and `fr70-build`.
  - Inspect retired `agent-work/` before any deletion.
  - Run a dry-run `git worktree prune` and ordinary `git gc` after recovering space.
- **A2 — Focused, measured gate-speed sprint:**
  - Land confirmed hygiene fixes and run the D321 Step 2 two-lane/two-tree concurrent replay, leading to qualified CPU compilation caching in ordinary gates while keeping `test_tiers.py measure`, the cold nightly control, and registered/judged runs cold and intact.
  - Profile actual XLA compile misses before adding any executable cache; any new cache requires complete keys, bounded memory and an explicit reset path.
  - Apply lazy fixture imports, improved shard/test scheduling, equivalent guard optimizations, and deduplication of identical successful pre-lock tests.
  - Preserve provenance-sensitive `SNAPSHOT.json` checks.
  - Projected 2.5× / 4–6× gains remain targets until measured.
- **A3 — Bounded shadow-mode scope selection and coordinated resource leases:**
  - Run a bounded shadow-mode pilot of allowlisted leaf-`src/` test selection evaluated against full gates before any activation.
  - Retain full coverage for shared numerical, execution, registry, contract and accounting changes and whenever dependencies are uncertain.
  - Introduce coordinated resource leases to borrow idle cores (including visualizer capacity when available) while keeping lane and timing isolation intact.
- **A4 — Risk-based acceptance and documentation/process reset:**
  - Preserve D430's actual scope: algebraic identities and closed-form claims use independent acceptance (non-builder reviewer plus planted failures) rather than a full registered comparison, while new dynamics or numerical behaviour still require appropriate independent references and advance acceptance criteria.
  - Reduce unnecessary role count and repeated paperwork while retaining scientific independence.
  - Design a shared validation harness (`docs/VALIDATION_HARNESS_DESIGN.md`) that reduces driver boilerplate while strictly preserving independent reference calculations, code-blind separation and durable evidence under `/mnt/workspaces/Cells`.
  - Drop manual `written-at` minute timestamps from decision entries (commit metadata carries wall time).
  - Nightly runs own quiet cold tier timings.
  - Archive monolithic logs (`docs/DECISIONS.md` D001–D400, pre-reset `PROGRESS.md`, and unreferenced Oct-11 `docs/BETSE_*.md` notes) under `docs/history/`, and refresh `AGENTS.md`, `docs/CURRENT_PLAN.md` and `docs/FEATURE_REQUESTS.md`.
- **B1 — Rotor closure fix and `rotary-load-v2`:**
  - Continue D453's rotor closure fix (`rotor-closure-fix`), kept separately attributable from speed/optimization changes and following D453's stated acceptance rules, preserving the failed `rotary-load-v1` verdict (D439, D441) on record.
  - Follow with `rotary-load-v2` as a new registration; do not wait for the optimization programme.
- **B2 — FR-59 Q2(a) true-zero Landing 2:**
  - Build FR-59 Q2(a) true-zero Landing 2 within narrow scope, verified against independent heat and work references.
- **B3 — Architecture queue, scaling, backlog ordering and GPU policy:**
  - Execute the minimum D299 item 3 CPU cost campaign first, then the executable static level-of-detail pair (D299 item 4), then profiling-led FR-43 scaling (with FR-59 progressing alongside).
  - Schedule FR-67 and FR-69 by the next concrete lane blocker; treat FR-68 as a thermodynamic consistency follow-up; consolidate FR-39 and FR-31 under a shared design note.
  - Require qualified deterministic GPU settings for judged runs and reported timings, and retain existing refusals for unqualified GPU paths (D336, D380).

## D455: D453 rotor closure fix landed separately attributable (`9bd987c41`); A1 cleanup complete; release hold for A2/R4 stack, `rotary-load-v2`, FR-59 acceptance, D299 cost campaign and spatial replay M0

2026-12-01. User and reviewer release the hold on completed D454 work and confirm the integration order.

- **D453 rotor closure fix landed on `main` first, separately attributable (`9bd987c41`, tag `d453-rotor-closure-landed-2026-12-01`):**
  - Merges `rotor-closure-fix` (`0538dfa84`) directly onto `main` (`6b82af179`) before any A2/A3 speed changes, with tree bitwise identical to `0538dfa84` and exact source parity confirmed against `d453-round-20261130/snap-head` (`dd6d73197`, differing in `src/` only by the `63cf5d27f` binary64 FTZ/DAZ domain docstring in `src/cells/numerics/one_way_split.py`).
  - **Retained evidence (all kept together):**
    - 39-world D453 round (`/mnt/workspaces/Cells/d453-round-20261130/d453-verdict.json`): **PASS 39/39** (`14` identical, `17` programs-only including all 9 FR-38 v3 with 0 field drift, `8` changed fields meeting all four D453 rules).
    - 261 derivative programs (`/mnt/workspaces/Cells/d453-round-20261130/deriv-compare.json`): **identical (`0 differ`)**; all 3 D327 probes pass; `342/342` targeted + deliberate Tier-3 pytest pass (`/mnt/workspaces/Cells/d453-round-20261130/pytest/`).
    - Fresh independent acceptance (`/mnt/workspaces/Cells/d453-acceptance-20261130/{REPORT.md,verdict.json}`, preserved unmodified) plus separate independent disposition (`/mnt/workspaces/Cells/d453-acceptance-20261130/DISPOSITION.md`): 60-digit Decimal held-drive references, all 3 required plants, 36 direct + 3 compiled non-finite injections, and 5-caller audit passed; all 3 original FAIL flags independently adjudicated with **0 engine blockers** (XLA:CPU subnormal FTZ/DAZ `< 2^-1022` documented in `src/cells/numerics/one_way_split.py`; World 2B `0.24999999999999997` proven exact binary64; World 4B `mem_B` 2nd-order convergence reproduced to 10 digits independently, proving an old-rule analytical bug in `accept_d453.py`).
    - FR bitwise landing set (`/mnt/workspaces/Cells/d453-round-20261130/fr-landing/fr-landing/verdict.json`): **PASS** (`9/9` quick + 20,000-step windowed `T` & `R` bitwise, cold check `0`).
    - Full cold Lane A landing gate (`/mnt/workspaces/Cells/d453-gate-20261130/out/{done,gate.log}`): **PASS (`done=0`)**, `4,292 s` total wall-clock (`877 s` pre-lock, `11,879` IDs identical, `192 s` crossrev `11/11`, `2,560 s` tiers 1+2 `522/522` `0 changed`, `661 s` G1 `113/113`, all cold checks `0`); D376 privacy scan `0/0/0/0`.
  - The failed `rotary-load-v1` registration (D439, D441) stays permanently on record beside this fix and the upcoming `rotary-load-v2` registration.
- **A1 disk & worktree cleanup complete:**
  - `rotor-closure-fix` saved first; `agent-work/` verified to contain 0 tracked files (leftovers preserved in tag `native-betse-frozen-2026-11-08`) and removed (`778 MiB`); 119 verified finished worktrees removed normally without `--force`; 3 stale registrations pruned after dry-run; `git gc` run (`12 GiB / 99%` → `35–38 GiB / 96%` free; `465 → ~348` worktrees). Preserved `visualizer`, `fr70-build`, and all active/dirty/locked/unmerged work.
- **Reviewer adjustments adopted for the next wave:**
  - Treat `speedup-r4-configure-caches` (`src/cells/execution/output_paths.py` `shared_compilation_cache()`) and `a2-gate-speed` (`GATE_JAX_CACHE=shared` default) as a qualified combination, placing `speedup-r4-configure-caches` before `a2-gate-speed` in the landing stack so `configure_caches()` honors the shared CPU cache whenever the warm default is active. Report D321's `2.52×` (`3,092 → 1,229 s`) precisely as the measured G1-plus-tier replay speedup, and capture complete full-gate wall-clock timing on the first normal warm gate after landing.
  - Execute one bounded independent arithmetic/discrimination review for `rotary-load-v2` covering root vs evaluated flux (`sign_exact_flux`), closure/clamp, work/heat cancellation, sequential running-sum worst-case $O(N^2 u |q|)$ bounds, and voltage scale, checking that planted faults remain distinguishable before freezing tags.
  - Keep FR-59 Landing 2 acceptance focused on unchanged non-opt-in behavior/programs, strict node/species scoping of `initially_empty`, and outside heat/work references.
  - Put essential `rotary-load-v2` and static LoD contracts into the repository (starting with `docs/STATIC_LOD_CONTRACT_DESIGN.md` and `validation/rotary_load_v2/`), keeping static LoD's accepted readouts explicit (material/uptake within envelope E1–E4, distinct from binding thermodynamics).
  - Spatial replay M0 real-run work (`src/cells/records/` recorder/validator + `validation/spatial_replay/m0_rotor.py`) is approved by the owner (1 December, recorded on `visualizer` at `1a5d33443`) for the visualizer lane to draft in its own worktree (`spatial-replay-recorder`) and the lead to review and land.

## D456: Qualified A2/R4/cost stack landed (`d9615afe0`, tag `a2-r4-cost-stack-landed-2026-12-01`); D321 Step 2 warm gate default activated after R4 `configure_caches()` guard; `rotary-load-v2` criteria tagged (`558ce483e`)

2026-12-01.

- **Qualified 3-head stack landed on `main` (`d9615afe0`, tag `a2-r4-cost-stack-landed-2026-12-01`):**
  - Landed in strict dependency order as three separately attributable merge commits on `main` (`b1396d5d0`):
    1. `4102f6fe8` (`speedup-r4-configure-caches`, `7c5a5f959`): D321 `output_paths.configure_caches()` shared CPU compilation cache guard (`shared_compilation_cache()`) and `cells.ensemble.worker` GPU cache disable, retiring the Step 1 ensemble caveat.
    2. `15ac75d18` (`a2-gate-speed`, `1fec65108`): hygiene fixes (`fingerprints_landing.sh` c1 SHA + drift assertion, `threadpoolctl==3.8.0` in `requirements-lock.txt`), lazy `tests/conftest.py` `parse_spec` import, LPT/queue/atomic-write/`--skip-files` scheduling in `scripts/test_tiers.py`, equivalent cold guard speedups (`test_continuity_bypass.py` `3.61×`, `test_engine_betse_boundary.py` `3.12×`), Stage 2→4 pre-lock deduplication + advisory changed-file `ruff`, A3 observational leaf-`src/` shadow pilot (`scope.py shadow-select`/`shadow-audit`, full coverage retained), coordinated idle-core leases (`scripts/gates/core_lease.py`), and D321 Step 2 qualified CPU compilation cache default (`GATE_JAX_CACHE=shared`) in `gate.sh`/`stack.sh` (keeping `test_tiers.py measure`, `nightly_tiers.sh`, `weekly_tier3.sh`, `fr_landing_set.sh`, `fr_landing_holder.sh`, and registered/judged runs strictly cold).
    3. `d9615afe0` (`cost-campaign`, `ebbe36f5b`): D299 item 3 CPU cost profiling harness (`scripts/profile_world_cost.py`).
  - **Qualifying evidence:**
    - D321 Step 2 two-lane / two-tree concurrent replay (`/mnt/workspaces/Cells/d321-step2-replay-20261130/verdict.json`): **PASS** (`5,917/5,917` cache entries clean, `0` torn writes, `452/452` G1 bitwise, `2,088/2,088` Tiers 1+2 `0 changed`, measured **2.52× G1-plus-tier replay speedup** `3,092 s → 1,229 s`, saving ~31 min). Complete full-gate wall-clock timing will be captured on the first normal warm gate after landing.
    - Cold Lane A 3-head stack gate (`/mnt/workspaces/Cells/stack-a2-r4-cost-20261201/out-v2/{stack.json,gate/gate.log}`): **PASS (`done=0`)** — `11,879 → 11,896` IDs (`+23` additions, `6` replaced `test_every_gate_script_disables_the_compilation_cache[...]` IDs listed in `removed_ok`), `13/13` pre-lock (`224 s`), `11/11` crossrev identical (`172 s`), `522/522` Tiers 1+2 (`0 changed`, `3,038 s`), `113/113` G1 identical (`613 s`), all cold checks `0`; D376 privacy scan `0/0/0/0` on all three heads.
- **B3 docs consolidation & D142 Static LoD design landed (`b1396d5d0`):**
  - `docs/VESICLE_PORES.md` (consolidating landed FR-31 and FR-39) and `docs/STATIC_LOD_CONTRACT_DESIGN.md` (explicitly qualifying material/uptake readouts within E1–E4 as distinct from binding thermodynamics) merged (`66/66` guards, privacy `0/0/0/0`).
- **`rotary-load-v2` criteria tagged (`rotary-load-v2-criteria-2026-12-01` at `558ce483e`):**
  - Bounded independent pre-tag arithmetic & planted-fault discrimination review (`/mnt/workspaces/Cells/rotary-load-v2-pretag-review-20261201/REVIEW.md`) verified all five post-D453 arithmetic paths and all 22 planted-fault margins (P1–P22, minimum `130×` over the `10×` floor), caught three pre-tag contract/isolation defects (B1–B3, fixed at `558ce483e`), and signed off `APPROVE TO TAG`. Code-blind references (`rotary-load-v2-references`) and tooling/plants build (`rotary-load-v2-build`) are running off the tag.
- **Spatial replay v2 contract revision 1.6 agreed (`e1842a1e9:visualizer/schema/SPATIAL_REPLAY.md`):**
  - Lead agreed revision 1.6 as written for freeze, selected option `(b)` (single compiled run) for `test_spatial_replay_m0.py` passivity, and answered the post-M1 `SURFACES.md` proposal (unifying sheets and single-body surfaces; preferring a named-member axis for multi-species records; directional relationships for junctions).

## D457: FR-59 Q2(a) true-zero Landing 2 landed (`028172347`, tag `fr59-landing-2-2026-12-01`); `mt1b-step-row` landed (`82335874e`); `rotary-load-v2` references/judge tagged & two-stage rehearsal passed; spatial replay rev 1.6 freeze & `SHAPES.md` answered

2026-12-01.

- **FR-59 Q2(a) true-zero Landing 2 landed on `main` (`028172347`, tag `fr59-landing-2-2026-12-01`; D436, D454, D455):**
  - Adds `cells.cycle.nak_atp_mass_action_nonnegative@1` and narrow-scope `initially_empty` (reversible transport into an initially empty finite ion pool beside `cells.heat.exact_free_energy_heat@1`), hardening `species_registry.check_background` (`amount == 0.0` check on declared `initially_empty` rows) and projecting `CompositeModel` specs in `StepChecks.empty_row_rate`.
  - **Independent acceptance & preserved v1 failure:** Fresh independent reviewer (`08ed5f2d`) wrote code-blind 60-digit `Decimal` and SciPy `DOP853`/`Radau` outside heat/work references (zero `cells` imports) and 6 planted failures (including Plant 5, a 5% ledger-preserving shift from work $W$ into heat $Q$ where internal engine and X2 passed, caught *only* by outside $W$/$Q$ references at `5.00%`/`14.67%`). Round 1 (`/mnt/workspaces/Cells/fr59-landing2-acceptance-20261201/{REPORT.md,verdict.json}`, preserved untouched) caught a real composite-runner crash (`F1_COMPOSITE_EMPTY_ROW_RATE_CRASH`) on admitted `cells.model.resolved_pump_composite@1` with `operators: []` + `initially_empty`. After fixing `F1` and `N1` and adding a composite+`CompositeChange` regression test, independent v2 re-acceptance (`/mnt/workspaces/Cells/fr59-landing2-acceptance-20261201/{REPORT_v2.md,verdict_v2.json}`) **PASSED** (`47/47` refusal/admission audit, bitwise `@3` parity, outside heat/work agreement across all 5 regimes, convergence orders `2.002` ARS / `1.001` IMEX / `2.03–2.05` coupled reversal, restarts, X2 `0.1555`/`0.1671`, `6/6` plants, cold check `0`).
  - **D148 static-absence round (`/mnt/workspaces/Cells/fr59-landing2-d148-20261201/d148-out-v2/`):** **19/19 worlds bitwise identical** (`16/16` standard + `3/3` positive-start `exact_free_energy_heat@1` worlds without `initially_empty`, all 4 traced programs/constants/bindings/fields identical, `4/4` X2 identical, cold check `0`).
  - **Warm full `src/` landing gate (`/mnt/workspaces/Cells/gate-fr59-landing2-20261201/out-v2/gate/gate.log`):** **PASS (`done=0`)**, `2,614 s` complete wall-clock under host load (`487 s` pre-lock, `ruff` 0 errors, `11,897 → 11,941` IDs `+44`, `13/13` reused; `229 s` crossrev `11/11` identical; `1,602 s` Tiers 1+2 `523/523` `0 changed`; **`296 s` warm G1** `113/113` identical vs `661 s` cold = **`2.23×`**, all `OUT` cold checks `0`; D376 privacy `0/0/0/0`).
- **`mt1b-step-row` landed via first shared-cache full gate (`82335874e`):**
  - Complete wall-clock `2,199 s` (`184 s` pre-lock, `171 s` crossrev `11/11`, `1,209 s` warm Tiers 1+2 `522/522` `0 changed` = **`2.51×`** vs `3,038 s` cold, `635 s` cold-populating G1 `113/113`, all `OUT` cold checks `0`, privacy `0/0/0/0`).
- **`rotary-load-v2` pre-registration tags & two-stage cold rehearsal complete:**
  - Tagged `rotary-load-v2-references-2026-12-01` (`103db5192`, strictly code-blind 64–70-digit Decimal, `12/12` `SPEC.md §8` checks, `6/6` `PYTHONHASHSEED` identical, min plant margin `129.818 >= 10`) and `rotary-load-v2-judge-2026-12-01` (`92c6bb39e`, C0 `all_accepted: true` across all 5 tagged reference files, `22/22` T1–T20 pass, `0` faults on lead-hashed `format_sample/`, non-author audit of `p1..p9` + `p22` + `ENGINE-CONSTANTS-2026-12-01.json` PASS).
  - **Two-stage cold rehearsal (`/mnt/workspaces/Cells/rotary-load-v2-rehearsal-20261201/`):** Stage 2 standard invented rehearsal **PASS** (`4,346/4,346` honest entries, `28/28` runs, `0` clamps `max_gap=1.88e-6`, `22/22` plants P1–P22 caught, `15/15` `§4` injected faults caught, cold `0`); Stage 1 `48+8+8` + 10 plant probes scan (`134` cold runs) **PASS** (`124/124` honest runs completed with `0` clamps `max_gap=4.16e-14`, `0` check/analytical misses, `10/10` engine plants caught — noting `P4` shifted `omega` by `3.154e-5`, `~3×10^8×` above C3.1 tolerance, below the worker script's hardcoded `1e-3` check; `P22` confirmed `forward`/`reverse` bitwise equal with `gap=9.536e-7`, cold `0`). Cleared for `rotary-load-v2-registered-2026-12-01` and cold registered runs.
- **Spatial replay v2 freeze & `SHAPES.md` (`3a61b8a75`):**
  - Lead answered `SHAPES.md` (post-freeze: all 6 forms + `see_through` + `camera_presets@1` + `helix.start` + interior-only `see_through` agreed as built, asking for explicit numeric tolerances in spec prose when promoted), confirmed revision 1.6 freeze marking, and took the visualizer lane's rev 1.6 + option `(b)` draft (`2429ebdba`) for clean `main`-based warm-gated landing.

## D458: Spatial Replay v2 Milestone 0 landed (`7f0d364004bc`, tag `spatial-replay-m0-landed-2026-12-02`); `SURFACES.md` (`8b4480ee6`) Q6–Q11 answered

2026-12-02.

- **Spatial Replay v2 Milestone 0 landed on `main` (`7f0d364004bc`, tag `spatial-replay-m0-landed-2026-12-02`; D455–D457):**
  - Integrates the 7 engine, validation, and unit-test files from `2429ebdba` (contract revision 1.6 cleanups + option `(b)` single compiled run for `test_spatial_replay_m0.py`) plus `9eb9769ed` (`norm_of()` sequential float sum matching JS) via clean `main`-based branch `spatial-replay-m0-land` (`abd21c06f`, zero `visualizer/` files; fresh `/usr/bin/python3 -I -B` zero NumPy/JAX loaded; cold timings folded in `tests/test_tiers.json`: `test_spatial_replay_recorder.py` `2.88 s` Tier 1, `test_spatial_replay_m0.py` `36.75 s` Tier 2).
  - **Warm full Lane B `src/` landing gate (`/mnt/workspaces/Cells/gate-spatial-replay-m0-20261201/out-9eb9769ed/gate/gate.log`):** **PASS (`done=0`)**, `preflight` `0`, `ruff` `0`, IDs `11,941 → 11,954` (`+13`, additions only), pre-lock `9/9` (`9` reused), **`11/11` crossrev identical** (`458 s`), **`525/525` Tiers 1+2 `0 changed`** (`1,788 s`), **`113/113` warm G1 identical** (`292 s`), all `OUT` cold checks `0`.
  - **Validated real M0 source replay package:** `/mnt/workspaces/Cells/spatial-replay-m0-rev16-20261201/m0-source-package-9eb9769ed/package` (`73,689` bytes, rev 1.6, `readable: true`, `problems: []`, zero machine paths, `snapshot_manifest_sha256: 9c35db1dabe5d3d649632f787665f55c3d0a1050425ea17f1201713937e46d80`).
- **Contract freeze marking & post-freeze `SURFACES.md` (`8b4480ee6`) Q6–Q11:**
  - Confirmed freeze header wording for `visualizer/schema/SPATIAL_REPLAY.md` (`Status: frozen — revision 1.6 (2026-12-01, D456/D457/D458)` referencing landed commit `7f0d364004bc` and tag `spatial-replay-m0-landed-2026-12-02`).
  - Answered `SURFACES.md` (`8b4480ee6`) Q6–Q11: agreed Q6–Q10 (`f`–`j`, noting Q7 single entity mask suffices for today's shared-lifetime species arrays with per-member missingness deferrable as an explicit later opt-in if ever needed; Q8 three `directed` modes plus undirected default; Q9 `segment` shape for non-shared-edge seams; Q10 strict capability declaration post-promotion); on **Q11** (8 MiB view cap reached near 10k cells with full junctions), kept the 8 MiB JSON cap intact for rev 1.6 and recommended compact typed-array epoch tables (`.npy` static arrays per epoch for bulk homogeneous cells and junctions) for large sheets post-M1 rather than inflating JSON caps to 100+ MiB.

## D459: `rotary-load-v2` registered judgement & independent checker audit — `FR-61 = FAIL`, `FR-62 = FAIL` solely on `P h=0.0625` X2 step-1 root-solve residual (49/50 honest runs PASS, 22/22 plants CAUGHT) + correlated 28-digit C0 finding

2026-12-02.

- **Permanent record (beside failed `rotary-load-v1` in D439/D441):**
  - Pre-registration tags pushed untouched: `rotary-load-v2-criteria-2026-12-01` (`558ce483e`), `rotary-load-v2-references-2026-12-01` (`103db5192`), `rotary-load-v2-judge-2026-12-01` (`92c6bb39e`), `rotary-load-v2-registered-2026-12-01` (`2c8a256ef`), and `rotary-load-v2-strings-2026-12-01` (`5298fff6a`, `registered_strings.json` sha256 `972927283ee0...`).
  - All `62/62` strictly cold registered runs completed and sealed cleanly from clean `snap-registered` (`2c8a256ef`) in `2,126.9 s` wall (`cold_check: 0`; `/mnt/workspaces/Cells/rotary-load-v2-registered-20261201/table/SHA256SUMS`: `table_arm3.json=0ef2afc6...`, `table_arm4.json=ba382e34...`, `table_arm5.json=b4879958...`, `table_arm6.json=d8bdeaad...`).
- **Tagged independent judge (`/mnt/workspaces/Cells/rotary-load-v2-registered-20261201/judge/`):**
  - `judge_record.json` (`cdfe91c6...`), `judge_summary.json` (`2dda228d...`), `retry_owed.json` (`[]`, `0` retries owed).
  - **Verdicts:** **`FR-61 = FAIL`**, **`FR-62 = FAIL`** (`Arm 3 = FAIL`, `Arm 4 = PASS`, `Arm 5 = PASS`, `Arm 6 = PASS`).
  - **Every readout, closure, restart, convergence, register, and plant check passed:** `49/50` non-plant runs `PASS` (`48/49` judged + support `W4a h=0.015625 restart` `2,124/2,124` outputs bit-for-bit identical), `16,438/16,438` produced entries `PASS` (`0` readout `FAIL`, `0` `INCONC`, `144` post-stop `REFUSED` on `P h=0.0625`), `0` clamp violations across all `2,411` honest `cycle_one_way_gap_relative` rows (global max `4.56e-5 < 0.5`), and **`22/22` plants (`P1`–`P22`) `CAUGHT`** (including D453 blind-spot plant `P22` failing `cycle_one_way_gap_relative` at `4.45e6×` tolerance while `forward` and `reverse` passed at `0.0097×` / `0.0218×`).
- **Fresh independent checker (`/mnt/workspaces/Cells/rotary-load-v2-checker-20261201/`):**
  - Phase 1 blind recomputation sealed in `CHECKER-RECOMPUTATION-SHA256` (`f3de1b954504...`, `2026-12-02T10:37:57Z`) strictly before opening judge code/records or `src/cells/` (`sha_match = True`).
  - **100% Judge–Checker agreement (`0` discrepancies):** `16,582/16,582` judged entries matched (`0` verdict or `owed_retry` mismatches, max tolerance rel diff `<= 2.85e-28`), `50/50` non-plant runs matched, `22/22` plants matched, `retry_owed` matched (`[]`), and **`7/7` snapshot & provenance checks (`PROTOCOL.md §4` Step 8) PASS** (`4,485/4,485` snapshot files hashed, `ENGINE-CONSTANTS-2026-12-01.json` AST-verified against `src/cells/`, `10/10` `host_patch` digests across 12 plant runs, `62/62` echoed definitions, genuine two-process restart checkpoint, X2 on `47/47` honest Arms 3–5 and off on `12/12` plants + `3/3` Arm 6, cold check `0` across all 62 runs).
  - Overall checker status: **`CONFIRMED_FAIL_WITH_C0_28DIGIT_FINDING`** (`FR-61 = FAIL`, `FR-62 = FAIL` under both strict C0 and C0-pass).
- **Two genuine, cleanly isolated findings (for remediation before any `rotary-load-v3` registration):**
  1. **Engine / X2 root-solve mismatch on honest Arm 3 run `P h=0.0625` (sole cause of `FR-61 = FAIL`, `FR-62 = FAIL`):** X2 (`cells.execution.step_doubled_energy@1`, `src/cells/execution/energy_check.py`) stopped `P h=0.0625` at accepted step 1 (`|C_1| = 2.779e-22 pJ > 2.088e-22 pJ`, `ratio = 1.331`, `sum |a| = 0`, `F = 3.762e-7 pJ`). In `src/cells/kinds/transporter.py`, rotor `drag_heat`/`external_work` use `t.solved` while cycle heat/work use `t.j = j^+(t.solved) - j^-(t.solved)`, producing a constant-rate $O(\Delta t)$ energy mismatch $RT\,w\,(J_{\text{solved}} - J_{\text{net}})$ that is bounded by `SOLVE_SHARE` in the `rotor_energy` ledger (`transporter.py:3083`) but omitted from whole-world X2's step-1 floor `2.5 * eps * M_1` (and unsubtractable by step-doubling).
  2. **Correlated 28-digit `Decimal` truncation bug in references & judge C0:** Both `validation/rotary_load_v2/references/math_core.py` (`L40, L42, L135`) and `validation/rotary_load_v2/judge/math_v2.py` (`L35, L42`) evaluated `TWO_PI = Decimal(2) * PI` and `U = Decimal(1) / (2**53)` at module import time under Python's default 28-digit context (`+7.02e-29` / `-8.18e-29` rel error vs C0's `1e-30` tol). Replicating only those two truncated constants collapses all `8,177` strict 80-digit C0 errors across `invented, arm3, arm4, arm5` to `0/0/0/0/0` (`0` other reference defects; `0` impact on binary64 `10^-16` engine scoring or verdicts). Both must move inside `localcontext(prec=70)` before any future registration.
- **This fail stands permanently on record beside `rotary-load-v1` (D439, D441).** All frozen `rotary-load-v2` tags and `/mnt/workspaces/Cells/rotary-load-v2-*` evidence remain untouched.

## D460: Static-switched turned-rotor solve-share floor in X2 energy check landed (`5f8ed90a9`, tag `x2-rotor-solve-floor-landed-2026-12-02`)

2026-12-02.

- **Root cause addressed (D459 finding 1):**
  - On turned-rotor worlds (`cycle_turning_mode = "turned"`), `src/cells/kinds/transporter.py` evaluates rotor `drag_heat` and `external_work` from the root-solved flux `t.solved` while cycle heat and work use `t.j = j^+(t.solved) - j^-(t.solved)`, leaving a constant-rate $O(\Delta t)$ residual bounded by `SOLVE_SHARE` in the `rotor_energy` ledger (`transporter.py:3083`) that cannot be subtracted by step-doubling and was omitted from X2 (`cells.execution.step_doubled_energy@1`).
- **Host-side static-switched fix (`8fca87db8`, merged at `5f8ed90a9`):**
  - `src/cells/execution/energy_check.py` adds `rotor_solve_floor(history, layout)` and `rotor_solve_floor_at(state, layout)` (`ROTOR_FLOOR_FIELD = "rotor_energy_scale_pJ"`), returning `None` statically for every non-rotor and free-rotor world (zero device program or kernel changes, zero extra ops on non-rotor worlds). On turned-rotor worlds, X2 adds `1e-3 * R * T * LOAD_BOUND * SOLVE_SHARE * turnover` (matching `transporter.py:3083` verbatim, refusing non-finite or negative values) to the `allowance` in `check_segment` and `end_pair`, with `runner.py` threading `layout` into `end_pair`.
  - Preserves X2's misbooking discrimination across both regimes: constant-rate misbookings below the solve floor (e.g. `1e-12 * F`) are caught by X2's order condition (`median step ratio 1 outside [3.5, 4.6]`), while larger step jumps (`1e-10 * F`) are caught at step 1 by `|C| > allowance`.
- **Verification & gate:**
  - `tests/unit/test_step_doubled_energy_windows.py` (`7/7` PASS, new test row `3.71 s`); end-to-end compiled `runner.run(spec)` on the exact D459 `P h=0.0625` world completes all 16 steps (`max_step_doubled_energy_ratio = 1.174e-4`, `end_pairs` matching `rotor_energy`) with bitwise-identical snapshot restart at `t = 0.5 s`.
  - **Cold D148 static-absence round (`/mnt/workspaces/Cells/x2-rotor-solve-floor-d148-20261202/x2_compare.json`):** `4/4` worlds bitwise identical (`exchange_x2`, `free_rotor_x2`, `heredity_n2_trapezoid`, `junctions_x2`, `jax_cache_entries: 0`, `567.1 s`).
  - **Warm Lane A full `src/` landing gate (`/mnt/workspaces/Cells/gate-x2-rotor-solve-floor-20261202/out/gate/gate.log`):** **PASS (`done=0`, `27 min` total)** — `preflight` 0, `ruff` 0, IDs `11,954 → 11,955` (`+1`), pre-lock `8/8` (`145 s`, cold `0`), `crossrev` `11/11` sets identical (`155 s`, cold `0`), Tiers 1+2 `525/525` `0 changed` (`1,096 s`, cold `0`), warm G1 `113/113` worlds identical (`180 s`, cold `0`), privacy scan `0/0/0/0`.

## D461: Spatial Replay v2 recorder `0.2.0` follow-up landed (`acad935e4`, tag `spatial-replay-recorder-0.2.0-landed-2026-12-02`)

2026-12-02.

- **Scope (`81763aa23`, merged at `acad935e4`, 3 files: `src/cells/records/spatial_replay.py`, `tests/unit/test_spatial_replay_recorder.py`, `validation/spatial_replay/m0_rotor.py`; zero diff in `spatial_replay_validate.py` / `spatial_replay_contract.py` and zero `visualizer/` files):**
  - **(a) Curves over topology epochs (strictly frozen rev 1.6, version `0.2.0`):** Adds `Domain` (`kind="material_curve"`) and curve, material-frame, and per-point quantity tracks over topology epochs with mandatory `at_boundary` at epoch changes and omitted masked boundary padding; refuses unpromoted proposal fields/kinds (`flat`, `members`, `directed`, `see_through`, `junction_from`, `junction_to`, non-`material_curve` domains, non-entity/non-`material_point` associations, unknown view sections) by name while leaving optional capability names open per rev 1.6.
  - **(b) Mandatory `visibility`:** `write()` now requires `visibility` as a keyword-only argument with no default so a private run can never be emitted as `public` by omission; `m0_rotor.py` and recorder tests state `public`.
  - **(c) Non-engine source statement (`producer_source`):** Adds `producer_source(name, revision, *, clean, patch_sha256=None, says=None)` writing `{"engine": false, "name", "revision", "clean"[, "patch_sha256"][, "says"]}` (200-char limit for `name`/`revision`, 1,000 for `says`, single-line printable strings, host-path refusal via `V.machine_paths`, clean runs refusing non-empty `patch_sha256`, dirty runs permitted to omit `patch_sha256`) with no process-state/module check; `source=None` and `engine_source()` remain byte-identical.
- **Verification & gate:**
  - Local checks: `ruff check` & `ruff format --check` clean; `tests/unit/test_spatial_replay_recorder.py` + `tests/unit/test_spatial_replay_m0.py` `24/24` passed (`12.42 s`, no new compiled world; recorder file `~1.6 s`); privacy scan `0/0/0/0`.
  - **Warm Lane A full `src/` landing gate (`/mnt/workspaces/Cells/gate-spatial-replay-recorder-020-20261202/out/gate/gate.log`):** **PASS (`done=0`, `28 min` total)** — `preflight` 0, `ruff` 0, IDs `11,955 → 11,966` (`+11`), pre-lock `8/8` (`169 s`, cold `0`), `crossrev` `11/11` sets identical (`154 s`, cold `0`), Tiers 1+2 `525/525` `0 changed` (`1,119 s`, cold `0`), warm G1 `113/113` worlds identical (`173 s`, cold `0`), privacy scan `0/0/0/0`.

## D462: B3 Item 2 executable Static Level-of-Detail pair `cells.operator_representation.site_uptake_saturable_sink@1` landed (`7253576e5`, tag `static-lod-site-sink-landed-2026-12-02`)

2026-12-02.

- **Scope (`10e7ab04c`, merged at `7253576e5`, 19 files incl. folded `tests/test_tiers.json`; zero device kernel edits):**
  - Implements [STATIC_LOD_CONTRACT_DESIGN.md](STATIC_LOD_CONTRACT_DESIGN.md) (D142, D175, D299 item 4, D301): static, opt-in, definition-time operator representation `cells.operator_representation.site_uptake_saturable_sink@1` lowering `cells.operator.site_occupancy@1` binding-and-internalisation populations into `cells.operator.scheduled_species_exchange@1` saturable sinks through one physical interface, with zero runtime switching and zero `site_*` state/layout/control/observation leaves or traced jaxpr references on full reduction.
  - Adds `src/cells/registry/representations.py`, `src/cells/laws/representations/site_uptake_saturable_sink.py` (pure law-module surface via `cells.modules`), registry/declarations integration, always-on `REPRESENTATION_CONFLICT` dual-writer refusal (both with and without `model.representations`), collective per-node E1 capacity-to-affinity check across multi-entry declarations, E2/E3/E4 validity envelope refusals, R3 `UNSUPPORTED_READOUT` guard (`species_regulated_availability@2`), static mixed-detail support, and lossless `to_dict()` round-trip (`declared_operators` preserved when opted in; zero new keys/leaves when `model.representations` is omitted).
- **Independent two-phase acceptance (`/mnt/workspaces/Cells/static-lod-acceptance-20261202/{REPORT.md,verdict.json}`):**
  - **Phase 1 (code-blind outside references sealed in `REF-SHA256SUMS`):** pure stdlib + 60-digit `Decimal` (`R-qss`, semigroup err `2.50e-53`) + SciPy `Radau`/`DOP853` (`R-ode`, worst discrepancy `4.16e-12`, conservation `3.23e-15`), `cells_imports = []`, 17 cases across 6 benchmark suites (`B1`–`B6`).
  - **Phase 2 (strictly cold on CPU `15`, `total_jax_cache_entries = 0`, `sha256sum -c REF-SHA256SUMS` OK before & after) — `VERDICT: PASS` (zero blockers):**
    - `B1` ($\varepsilon$-ladder `5e-2`, `1e-2`, `1e-3`, plus empty start $\theta_0 = 0$): coarse vs 60-digit `R-qss` `5.42e-17`–`2.17e-16`; coarse vs fine within $2\varepsilon_{\text{node}}$ across all rungs; empirical OLS convergence orders `0.9941` ($n_o$), `0.9928` ($n_c$), `0.9935` (bound-in-transit), all inside `[0.85, 1.15]`; mass conservation $\le 2.17\times 10^{-16}$; coarse energy closure $\le 1.95\times 10^{-15}$.
    - `B2` ($\alpha/\nu$ scaling invariance): all 4 iso-capacity triples bitwise identical (`0.0`); $\alpha = 0.5$ $2\times$ time-rescaling diff `1.08e-16`.
    - `B3` (multi-epoch $(m_b, m_i)$ schedule): exact lowered `(V_max, K_M)` transitions, `0.0` idle drift, `3.47e-16` vs `R-qss`.
    - `B4a` (shared outside node, 2 distinct-$K_M$ populations): single-entry vs split-entry coarse bitwise identical; mixed-detail unreduced pair `0.0` diff vs pure-fine control.
    - `B6` (stiff fast-binding): fine refused at `dt = 1 ms` (`max_hL = 1.05 > 0.5` & `NumericalError`), coarse runs cleanly at `dt = 0.05 s` (`2.17e-16` vs `R-qss`), `to_dict()` lossless, `write_snapshot`/`load_snapshot` restart bit-for-bit identical.
    - **`21/21` §4 named refusal codes PASS**, **`6/6` planted failures (`P1`–`P6`) CAUGHT** (`6.7×`–`22.0×` margins), and **cold D148 static-absence round (`dc8316f1b` vs `d06bf7f06`, `3/3` worlds)** 100% bitwise identical across `jaxpr`, `consts`, `initial_state`, `initial_layout`, `parameters`, `controls`, `history`, `to_dict`, `identity`, `batch_signature`, and `summarize`.
    - Logged 3 non-blocking v1.1 hardening notes in `REPORT.md §6` (collective per-node E3 sum, passive-buffer `m_b > 0, m_i = 0` partner in collective E1, and wiring `check_readout_columns` into future observation filters).
- **Tier measurement & warm Lane A full `src/` landing gate:**
  - Two compiled Tier-2 tests measured strictly cold (`dirty: false`, `cap_seconds: 90.0`, `/mnt/workspaces/Cells/gate-static-lod-20261202/measured.json`): `tests/unit/test_static_lod_site_sink_mixed.py` (`61.43 s`) and `tests/unit/test_static_lod_site_sink_runs.py` (`71.35 s`), folded into `tests/test_tiers.json`.
  - **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-static-lod-20261202/out-v2/gate/gate.log`):** **PASS (`done=0`)** — `preflight` 0, `ruff` 0 (`18` files), IDs `11,966 → 11,974` (`+8`), pre-lock `12/12` (`161.2 s`, cold `0`), `crossrev` `11/11` sets identical (`166 s`, cold `0`), Tiers 1+2 `527/527` `0 changed` (`1,168 s`, cold `0`), warm G1 `113/113` worlds identical (`191 s`, cold `0`), privacy scan `0/0/0/0`.

## D463: `rotary-load-v3` (FR-61, FR-62) passed registered judgement & independent code-blind check (`rotary-load-v3-registered-2026-12-02` at `20ac6c5a0`)

2026-12-02.

- **Pre-registration tags (all 5 frozen & pushed before registered runs, preserving failed `rotary-load-v1` D439/D441 and failed `rotary-load-v2` D459 permanently untouched):**
  1. `rotary-load-v3-criteria-2026-12-02` (`f071ea83b`): fresh `DRAW_SEED = 20261202` (all 30 worlds distinct from v1 & v2, `worlds.json` sha256 `7016ffc4510a...`), `ENGINE-CONSTANTS-2026-12-02.json` (`b2f2ab18bc0a...`), mandatory 70-digit `localcontext` constant rule (`PI >= 80` digits) + `T21` + strict 80-digit C0 gate (`0/0/0/0/0`), independently reviewed (`APPROVE TO TAG`, `/mnt/workspaces/Cells/rotary-load-v3-pretag-review-20261202/REVIEW.md`).
  2. `rotary-load-v3-references-2026-12-02` (`1fc4e6910`): strictly code-blind (`cells_imports=[]`), `prec=70` max constant err `2.49e-69`, strict 85-digit check `0/0/0/0/0`, `207/207` `SPEC §8` checks, `6/6` `PYTHONHASHSEED` byte-identical, `22/22` plants passing ceilings (min `P21 = 127.48×`).
  3. `rotary-load-v3-judge-2026-12-02` (`edfff2666`): independent (`95`-digit `PI`, AST-verified `0` module-level `Decimal` binary ops outside `localcontext`), `23/23` `T01–T21` PASS, strict 80-digit C0 on all 5 tagged references `0/0/0/0/0` (`max rel diff 5.85e-40 <= 1e-30`).
  4. `rotary-load-v3-registered-2026-12-02` (`20ac6c5a0`): clean octopus merge on top of D453 (`9bd987c41`) and D460 (`5f8ed90a9`) (`git diff cb1a5c4d4..20ac6c5a0 -- src/cells` empty) after Non-Author Patch Review `APPROVE` (`/mnt/workspaces/Cells/rotary-load-v3-rehearsal-20261202/PATCH_REVIEW.md`), Stage 1 cold scan (`124/124` honest PASS, `0` clamps, `12/12` post-D460 `P`-shape X2 PASS, `10/10` plants CAUGHT), and Stage 2 cold invented rehearsal (`11,049/11,049` honest PASS incl. live retry path, `22/22` plants, `15/15` §4 faults, `1,548/1,548` bitwise two-process restart, `jax_cache_entries == 0`).
  5. `rotary-load-v3-strings-2026-12-02` (`6931de6c0`): `registered_strings.json` (`23f27cdc0300...`, `62` runs, privacy `0/0/0/0`).
- **62 strictly cold registered runs & frozen tagged judge (`/mnt/workspaces/Cells/rotary-load-v3-registered-20261202/`):**
  - Clean `snap-registered` (`4,495/4,495` files, empty `checkout.patch`, `done=0`, `1,329.1 s` wall, `cold_check: {jax_cache_entries: 0}`, `sha256sums_verified: true`).
  - `50/50` non-plant runs completed with zero stops (`49` judged + `1` two-process restart at `t = 2.5 s`); `7/7` stop-path plants refused; `5/5` completing plants completed.
  - Frozen tagged judge (`edfff2666`, `judge_record.json` `eac302bb...`, `judge_summary.json` `b2b83d86...`, `retry_owed.json` `6420a404...`): **`Arm 3 = PASS` (`5,202` readouts + `34` `D`), `Arm 4 = PASS` (`9,005` + `7` `D`), `Arm 5 = PASS` (`2,438` + `6` `D`), `Arm 6 = PASS` (`45` + `3` `D`)** — **`16,740/16,740` entries PASS**, **`22/22` plants (`P1`–`P22` incl. D453 `P22`) CAUGHT**, **`retry_owed = []`**, **`FR-61 = PASS`, `FR-62 = PASS`**.
- **Independent two-phase code-blind checker sign-off (`/mnt/workspaces/Cells/rotary-load-v3-checker-20261202/{CHECKER_REPORT.md,checker_verdict.json}`):**
  - **Phase 1 (code-blind, sealed before reading judge/references/`src/cells`):** `CHECKER-RECOMPUTATION-SHA256 = d7a90dffecd8afb1ca4c55e9e2636217f57fd01c7ec7ec7dab23648fd5e981c0` (`cells_imports == []`, 80-digit vs 100-digit constants max rel err `1.14e-79`, Arm 4 `GL20` vs `IRK10` max rel diff `2.85e-58` / `4.67e-51`, verified OK before & after Phase 2).
  - **Phase 2 (judge comparison, strict 80-digit C0 & `PROTOCOL.md §4` Step 8 audit) — Final Sign-Off: `PASS` (`0` discrepancies):**
    - `16,740/16,740` entries (`16,690` readouts + `50` `D`) and `22/22` plants match the frozen judge with **`0` verdict/class/status discrepancies** (`max_rel` across `33,648` numeric comparisons: `0.000` on C3.1/C4.1/C4.2/C5.1/C6.2 statistics, `1.08e-36` on C6.3 `z`, `4.98e-80` on C4.1 `q`, `<= 1.13e-24` on tolerances).
    - Strict 80-digit C0 against `rotary-load-v3-references-2026-12-02`: `38,863/38,863` numeric fields checked across all 5 reference JSONs with **`0/0/0/0/0` discrepancies `> 1e-30`** (`max_rel = 1.82e-40`) and `0` module-level `Decimal` binary ops.
    - Full Step 8 provenance & AST audit: `4,495/4,495` snapshot files re-hashed (`0` mismatches), all 5 tags byte-identical, `10/10` `ENGINE-CONSTANTS-2026-12-02.json` AST checks passed against `snap-registered/src/cells/`, `10/10` distinct plant `host_patch` digests verified across 12 plant runs, `62/62` echoed definitions & cold flags verified (`jax_cache_entries = 0`), genuine two-process restart at `t = 2.5 s` (`2,124/2,124` bitwise identical), and all v1 & v2 frozen tags/directories confirmed untouched.
- **Closure & scope:** Closes **FR-61** and **FR-62** within their registered generic-rotor CPU scope (Arm 1 / Arm 2 independent acceptance recorded separately per `CRITERIA.md §3.0a–§3.0b`; finite-reservoir exact-event form and calibration-range readout remain deferred per `docs/FEATURE_REQUESTS.md`). Both failed `rotary-load-v1` (D439, D441) and failed `rotary-load-v2` (D459) remain permanently on record beside this pass.

## D464: Static LoD collective E3 / held-pool E1 / switching-bolus repair & cost-profiler / D328 hardening stack landed (`e88d96a29`, `436a5030d`)

2026-12-03.

- **Head 1 — Static LoD correctness repair (`4466baa66`, merged at `e88d96a29`, 3 files: `src/cells/laws/representations/site_uptake_saturable_sink.py`, `docs/STATIC_LOD_CONTRACT_DESIGN.md`, `tests/unit/test_site_occupancy.py`; zero device kernel edits, zero new test files):**
  - **Adviser review finding reproduced compiled (`814b87ce3`, `/mnt/workspaces/Cells/static-lod-e3-fix-20261202/repro_before.json`, cold `jax_cache_entries=0`):** Single-population `eps_node = 0.001, theta_0 = 0.041` (`delta_init = 0.040001 <= max_epsilon = 0.05`) was admitted before the fix and violated the advertised `2 * eps_node = 0.002` trajectory bound (`1.984%` $n_o$, `1.988%` $n_c$, `3.972%` combined at $t = 0.5\text{ s}$, `19.86×` budget).
  - **Contract hardening (including two multi-epoch loopholes caught by non-builder Round 1 independent review, [REVIEW.md](/mnt/workspaces/Cells/static-lod-e3-fix-20261202/review/REVIEW.md)):**
    1. **Collective E3 tied to `epsilon_node`:** enforces $\delta_{\text{init,node}} = \sum_{k \text{ reduced on }(L,o)} |B_{0,k} - B_{\text{qss},k}(c_{0,o})| / n_{0,o} \le \varepsilon_{\text{node}}$ across single and split `model.representations` entries, with exact empty-start cancellation and safe $n_0 = 0$, fully-idle, and idle-at-0 branches.
    2. **Passive-buffer & frozen bound-pool retention in collective E1 (Round 1 B1):** includes passive-buffer (`m_b > 0, m_i = 0`, $K_M = K_d$) epochs in collective E1 and retains post-active `held_eps[pid]` across subsequent `active → idle` (`m_b = m_i = 0`) transitions so staggered frozen bound pools cannot exceed `max_epsilon` or under-report `epsilon_node`.
    3. **Cumulative `K_M`-switching bolus bound (Round 1 B2 Option a):** records `switch_bolus` on `NodeMetrics` and enforces $\delta_{\text{init,node}} + \text{switch\_bolus}_{\text{node}} \le \varepsilon_{\text{node}}$ so multi-cycle `K_M`-switching QSS ratchets are refused at parse time while constant-$K_M$ and single-transition worlds (including all D462 `B1`–`B6` suites) remain admitted.
    4. **Docs & metadata cleanup (Round 1 NB1–NB4):** clarifies transient windows, all 3 E3 initial branches, closed-pair `n_o(0)` normalization, and post-D462 accepted status across `STATIC_LOD_CONTRACT_DESIGN.md` and `LAW.{source,preserves,qualified}`.
  - **Independent Round 2 re-review (`/mnt/workspaces/Cells/static-lod-e3-fix-20261202/review/REVIEW_ROUND2.md`): `APPROVE` (0 blocking, 0 non-blocking findings):** `51/51` adversarial ODE stress cases PASS/OK (`0` breaks; tightest admitted margin `0.9994 × 2ε`; all Round 1 breaking geometries `G_*` and `K1`–`K3` refused), plus strictly cold D148 static-absence (`814b87ce3` vs `4466baa66`, `2/2` non-LoD compiled worlds, `jax_cache_entries = 0`) 100% bitwise identical.
- **Head 2 — Cost-profiler eligibility hardening, D328 factor-width estimator & doc refresh (`7ae256131`, merged at `436a5030d`, 5 files: `scripts/profile_world_cost.py`, `src/cells/operators/species_reactions.py`, `tests/unit/test_species_reactions.py`, `docs/CURRENT_PLAN.md`, `docs/FEATURE_REQUESTS.md`):**
  - `scripts/profile_world_cost.py`: adds `--require-quiet` to `wrap`, strictly voids rows in `figure_row()` whenever `quiet_met is not True`, `exit != 0` (or `bool`), or sibling busy / own steal / `cpu_over_wall` monitors are missing; adds `Window valid` and `Repeats valid` columns to Markdown tables and JSON summary; expands `selftest` (`0.051 s`, all planted faults caught).
  - `src/cells/operators/species_reactions.py`: fixes D328 factor-width term in `LocalSpeciesReactions.fixed_working_size()` (`8 * (count * (6 * k + 4 * width + 16) + factors)`), keeping factor-free FR-43 chains identical while maintaining `>= 8×` coverage over bound layout bytes at arbitrary factor widths (`test_fixed_working_size_scales_with_factor_width`, `0.23 s`, host-only).
- **Warm Lane A full `src/` stack gate (`/mnt/workspaces/Cells/gate-static-lod-cost-stack-20261202/out/gate/gate.log`):**
  - **PASS (`done=0`, `28 min` total, tree verified identical to gated top `952c7520394f`):** `preflight` 0, `ruff` 0 (`5` changed `.py` files), IDs `11,974 → 11,976` (`+2` additions only, `0` missing), pre-lock `9/9` (`207 s`, cold `0`), `crossrev` `11/11` sets identical (`169 s`, cold `0`), Tiers 1+2 `527/527` `0 changed` (`1,157 s`, cold `0`), warm G1 `113/113` worlds identical (`183 s`, cold `0`), privacy scan `0/0/0/0`.

## D465: `visualizer` Spatial Replay v2 branch merged into `main` (`49bd9e5a8`) & overnight D299 CPU cost tables audited

2026-12-03.

- **`visualizer` merge (`5aa633bff`, merged at `49bd9e5a8`, 250 files strictly inside `visualizer/`, `0` files outside `visualizer/`):**
  - **Green tested head (`7af1c7912`, merged `main` at `94d1ea2ed`):** viewer unit suite `1,001` tests (`995` pass, `0` fail, `6` skipped); full browser check **`120 / 120` scenarios, `2,831 / 2,831` checks**.
  - **Doc-only tip (`5aa633bff`, 2 docs past `7af1c7912`: `MILESTONE_0.md`, `VIEWER_AND_PACKAGER.md`):** records idle-processor Spatial Replay v2 measurements and card performance budgets:
    - Graphics card: first picture `1.36 s` (budget `<= 2.5 s`), drawn seek `18 ms` (budget `<= 35 ms`), frame interval while playing `16.7 ms` (`60 Hz`, budget `<= 20 ms`), heap growth after 200 seeks `0.78 MB` (budget `< 2 MB`).
    - Software single-core: first picture `28 s`, seek `18 ms` hand-over / up to `3.2 s` drawn, `3.1 s` between frames, `0.41 MB` heap growth after 160 seeks (software playback pace and automatic step-down cadence remain open for the visualizer lane).
  - **Bound Lane B non-`src/` scope-selected engine gate (`/mnt/workspaces/Cells/gate-visualizer-5aa633bff-20261203/out/gate/gate.log`):** **PASS (`done=0`, `17 min` total, tree verified identical to gated top `d48185eec1d2` on `main` `459c6f8d4`)** — `preflight` 0, IDs `11,976 → 11,976` (`0` additions, `0` missing), pre-lock `7/7` guards (`cold=0`), scope-selected Tiers 1+2 `342/342` `0 changed` (`897 s`, `cold=0`). Privacy scan verified `0` real hits (`0` filenames, `0` commit messages; only 7 verified false positives on an enzyme name and DOM pointer coordinates inside `visualizer/`).
- **Overnight D299 item 3 minimum CPU cost campaign complete & audited (`/mnt/workspaces/Cells/d299-cost-20261201/{TABLES.md,tables.json}`):**
  - Strictly cold on quiet CPUs `4,20` (`snap-2978ceecb`, `2026-12-03T05:07–11:21Z`): **`84 / 85` valid figures** across `A1`, `A3`, `A4`, `A7`, `B1`, `B2`, `B3`.
  - Audited all **`85 / 85`** on-disk `wrap.jsonl` logs directly against D464's hardened `scripts/profile_world_cost.py`: **`84 / 85` PASS** (`quiet_met == True`, `exit == 0`, all sibling/steal/`cpu_over_wall` monitors present and within limits, `0` window-IQR failures, `0` repeat-spread failures; the 1 voided figure `a1-m4-today-dev-16384-r3` caught a real `0.0777` sibling-busy spike and was already voided).
  - Key measured baselines guiding next B3 work: `A3` `K=16 → 256 → 1024` executes at `0.245 → 14.9 → 343 ms/step` ($O(K^2)$ dense `[species, route]` scaling — direct evidence for FR-43 sparse reaction layout); `A1 M4` device vs host row checks `9.29 vs 105 ms/step` (`11.3×`); `A7 T825` sparse vs dense field solver `31.6 vs 47.6 ms/step` (`34%` faster); X2 execute overhead `2.68×–3.90×` across M4/H2/T825/K256; `B1–B3` E825 ensemble CPU baseline (`W=1..64`: `95.5 → 97.9 ms/world-step` vectorized, `67.2 → 73.5 ms` sequential, `54.1 ms` scalar; `1.76 → 8.09 GiB` RSS).

## D466: FR-43 per-entry sparse reaction layout landed in place (`a940280c8`, tag `fr43-sparse-reactions-landed-2026-12-03`)

2026-12-03.

- **Motivation (D454 B3, D465 D299 CPU cost tables):**
  - Overnight D299 `A3` profiling showed dense `[k, R]` stoichiometry in `cells.operator.local_species_reactions@1` scaled as $O(K^2)$ (`0.245 → 14.9 → 343 ms/step` from `K=16 → 256 → 1024`, `~6.25M` `log()` ops and `18` `k`-step scans per step at `K=1024`).
- **In-place sparse layout (`6b652049b`, merged at `a940280c8`, 7 files, `0` new test files; law ID `cells.operator.local_species_reactions@1` kept in place per D148):**
  - `src/cells/laws/reactions/mass_action.py`: adds `reversible_flux_entries()` sharing `_flux_from_logs()` with dense `reversible_flux` (dense helper untouched) and folding via `cells.modules.species_sum`.
  - `src/cells/operators/species_reactions.py`: replaces dense `[k, R]` `reaction_reactants`/`reaction_products`/`reaction_catalyst` with dynamic static width `M` per network (`[R, M]` `reaction_entry_row` sorted strictly ascending with `0` pad, `reaction_entry_alpha`, `reaction_entry_beta`, plus `[R]` `reaction_route_catalyst` & `reaction_route_has_catalyst`, supporting uncapped product counts including `M = 9` unrolled and `M = 20 > 16` scan fallback); computes `log_n` once on `[k, N]`, uses route-major `_scatter_entries`, applies `jax.lax.optimization_barrier` on `divided_potential()` (matching `liquid_routing.barrier`, caught in Round 1 review) so mixed-node ledger bookings keep exact `0 ULP` dense bits, and updates `fixed_working_size()` (`8 * (2*k + 1 + count*(3*M + 4*width + 16) + factors)`, preserving `>= 8×` coverage over bound `LAYOUT_FIELDS`).
- **Measured cold `A3` speedup & memory (`/mnt/workspaces/Cells/fr43-sparse-reactions-20261203/speedup_probe.json`, CPU `12`, `400` steps, `jax_cache_entries = 0`):**
  - `K = 16`: `0.421 → 0.314 ms/step` (**`1.34×`**), layout `4.5 KB → 1.4 KB`, `0 ULP` bitwise identical.
  - `K = 256`: `30.112 → 1.130 ms/step` (**`26.64×`**), layout `1.54 MB → 28.8 KB` (`53.7×`↓), `0 ULP` bitwise identical.
  - `K = 1024`: **`636.764 → 3.089 ms/step` (`206.14×` faster!)**, RSS `1,748 → 1,606 MiB`, layout `25.05 MB → 116.3 KB` (`215×`↓), `fixed_working_size` `50.1 MB → 195.9 KB` (`256×`↓), **`0 ULP` bitwise identical**.
- **Independent non-builder review & D148 / Lane A full `src/` gate:**
  - Round 1 ([REVIEW.md](/mnt/workspaces/Cells/fr43-sparse-reactions-20261203/review/REVIEW.md)) caught `1–7 ULP` XLA FMA fusion shift in `divided_potential()` across `6/9` G1 reaction worlds; resolved by the 1-line `optimization_barrier` in `6b652049b`. Round 2 ([REVIEW_ROUND2.md](/mnt/workspaces/Cells/fr43-sparse-reactions-20261203/review/REVIEW_ROUND2.md)) signed off **`APPROVE` (`0` open findings)**: `9/9` G1 reaction worlds (`1,386/1,386` arrays), `enzyme_mm_catalyst` (`140/140`), `hill_two_factor` (`140/140`), and `chain_world(256)` (`104/104`) all **`0 ULP` bitwise identical** with zero barrier slowdown; `M = 20` scan fallback, `debug_nans`/`debug_infs`, snapshot restart, FR-42/FR-58 labels, and `3/3` planted faults (`P1`–`P3`) verified.
  - **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-fr43-sparse-reactions-20261203/out/gate.log`):** **PASS (`done=0`, `31 min` total)** — `preflight` 0, `ruff` 0 (`7` files), IDs `11,976 → 11,978` (`+2` additions in `test_species_reactions_halfstep.py`, `0` missing), pre-lock `10/10` (`202 s`, cold `0`), `crossrev` `8/11` sets identical + `3/11` as declared (`74` replaced-layout files across `reactions`/`acceptances`/`replication` per `crossrev_expected.txt`; `89/89` `.consts.json` identical; `161 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`1,236 s`, cold `0`), warm G1 **`113/113` worlds bit-for-bit identical** (`277 s`, cold `0`), privacy scan `0/0/0/0`.

## D467: Shared physical state table restored (`1c75ec300`), `visualizer` declarations refresh (`abcf7dfc7`) & Rank #2a cost-profiler / `vector_windows` preflight fix (`545797142`) landed

2026-12-04.

- **Docs restoration on `main` (`1c75ec300`, `docs/CURRENT_PLAN.md`):**
  - Clarified for the `visualizer` lane that D454 intentionally dropped the retired 12-Nov eight gates (superseded by `A1–A4`/`B1–B3`), while dropping `"The central abstraction: shared physical state"` was unintended (still cited by `PUMP_COMPOSITE_V2_DESIGN.md` and `EXCITABLE_TISSUE_DESIGN.md` and parsed by `visualizer/tools/extract_architecture.py`). Restored that section verbatim on `main` at `1c75ec300`.
- **Head 1 — `visualizer` declarations, laws library & card readings refresh (`d4519e7c9`, merged at `abcf7dfc7`, 17 files strictly under `visualizer/`, `0` files outside `visualizer/`):**
  - Refreshes the Engine map and Laws library to the engine's declarations at `0ee645318` (69 laws, 6 kinds, 36 operators, 14 models: four new laws, retired wash operator gone) and refreshes Experiments cards' readings for the new map revision.
  - Viewer checks: `npm test` `1,001` (`995` pass, `0` fail, `6` skipped) at `d4519e7c9`; `tools/check_all.mjs` `120 / 120` scenarios (`2,831` checks) at `c80f7b946`.
- **Head 2 — Rank #2a cost-profiler double-count fix, `batched_worlds_study` preflight accounting & weakref parsed-spec preflight (`6c74f318b`, merged at `545797142`, 7 files, `0` new test files, `0` device-program / jaxpr / numerical changes):**
  - `scripts/profile_world_cost.py`: removes `window_device_row_check_seconds` double-count inside `window_analysis_seconds`, adds `device_row_check_s` diagnostic column, and extends `selftest`.
  - `validation/ensemble/batched_worlds_study.py`: `steady_ms_per_batch_step()` subtracts `preflight_seconds` so steady-state timing excludes host preflight.
  - `src/cells/definitions/specs.py`, `src/cells/execution/{windows,batch,vector_windows}.py`, `tests/unit/test_vector_windows.py`: replaces repeated `parse_spec(spec.to_dict())` calls during cohort validation with an O(1) GC-safe weakref registry (`_PARSED_SPECS` / `_mark_parsed_spec()` / `is_parsed_spec()`) while keeping all `MODEL_ID` dispatch branches directly inside `parse_spec()` (preserving `test_model_table.py`'s AST guard) and retaining fail-closed `parse_spec(spec.to_dict())` fallback for unregistered or mutated specs; short-circuits heterogeneous cohorts in `cohort_limits()`.
  - **Evidence:**
    - Non-destructive recomputed D299 tables (`/mnt/workspaces/Cells/d299-cost-20261201/TABLES_RECOMPUTED_20261203.md` & `tables_recomputed_20261203.json`; frozen `TABLES.md` / `tables.json` untouched): `fixed_s + marginal_s <= end_to_end_s` rises from `13/36` to **`36/36`** (`a1-m4-today-dev-16384` `9.29 → 7.34 ms/step`, `b3-e825-scalar` `54.1 → 51.8 ms/step`, `b1-endtoend-w64` `97.9 → 68.2 ms/w-step`).
    - Cold preflight probe (`/mnt/workspaces/Cells/cost-and-vector-preflight-20261203/preflight_probe.json`, `jax_cache_entries = 0`): `W=16` `plan_vector_windows` `111.51 s → 10.35 s` (**`10.78×`** speedup, `0` parses); compiled `W=4` `run_vector_windowed` `preflight_seconds` `22.62 s → 1.64 s` (**`13.80×`**) with `100%` bitwise-identical checkpoints/observations/diagnostics and byte-identical XLA memory analysis.
    - Non-builder Round 2 independent review (`/mnt/workspaces/Cells/cost-and-vector-preflight-20261203/review/REVIEW_ROUND2.md`): **`APPROVE`** (`31/31` adversarial B1–B4 mutations exact match, `4/4` batch mutations refused, B5 canonicalization + weakref GC/race safety PASS). Overnight Lane A gate `test_model_table.py` AST-guard failure fixed in `6c74f318b` (`11/11` targeted tests PASS).
- **Warm Lane A full `src/` 2-head stack gate (`/mnt/workspaces/Cells/gate-viz-and-cost-stack-20261204/out/gate/gate.log`):**
  - **PASS (`done=0`, `27.7 min` total, merged tree `9d3a0aa1a82e` verified bit-for-bit identical to gated stack top `2448b7c636fb`):** `preflight` 0, `ruff` 0 (`7` changed `.py` files), IDs `11,978 → 11,979` (`+1` in `tests/unit/test_vector_windows.py`, `0` missing), pre-lock `7/7` (`162 s`, cold `0`), `crossrev` **`11/11` sets identical** (`165 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`1,061 s`, cold `0`), warm G1 **`113/113` worlds bit-for-bit equal** (`224 s`, cold `0`), privacy scan `0/0/0/0`.

## D468: `visualizer` shared-state layer return & archived source links merged (`5344b1f55`)

2026-12-04.

- **`visualizer` merge (`b1fe88f39`, merged at `5344b1f55`, 16 files strictly under `visualizer/`, `0` files outside `visualizer/`):**
  - Restores the Shared state layer on the Engine map (6 parts, 48 links) read from the restored `"The central abstraction: shared physical state"` table at `1c75ec300` while keeping the retired 12-Nov gates removed (`69` laws, `6` kinds, `36` operators, `14` models).
  - Re-points `526` of `669` source links across the D454 docs reset to `docs/history/DECISIONS_D001_D400.md` and `docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md`, reducing unplaced Experiments card map sources from `128` to `20` (74 remaining map sources cite pre-reset `docs/CURRENT_PLAN.md` text with no archive file yet).
  - Viewer checks at `b1fe88f39`: `npm test` `1,001` (`995` pass, `0` fail, `6` skipped); `tools/check_all.mjs` `120 / 120` scenarios (`2,831` checks).
- **Warm Lane B full gate (`/mnt/workspaces/Cells/gate-visualizer-b1fe88f39-20261204/out/gate/gate.log`):**
  - **PASS (`done=0`, `26.1 min` total, merged tree `d1c575720d28` verified bit-for-bit identical to gated top `06c52a5371ab`):** `preflight` 0, IDs `11,979 → 11,979` (`0` additions, `0` missing), pre-lock `7/7` (`103 s`, cold `0`), `crossrev` **`11/11` sets identical** (`138 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`1,063 s`, cold `0`), warm G1 **`113/113` worlds bit-for-bit equal** (`229 s`, cold `0`), privacy scan `0/0/0/0`.

## D469: Rank #2b `vector_windows` selective `SharedLeaf` (`in_axes=None`) landed (`b9484bc7e`); FR-71 & FR-72 logged

2026-12-04.

- **Probe-driven design pivot (D454 B3, Rank #2b):**
  - Interleaved E825 full-window probes (`/mnt/workspaces/Cells/vector-shared-leaves-20261204/probe_interleaved_window.py`) disproved two naive hypotheses: (1) unfusing `_vector_window` into 2 scans or 2 JITs was slower (`+0.8%`), compiled `31 s` longer, and allocated `933 MB–5.83 GB` of `[window, W, ...]` history buffers; (2) sharing all ~80 small scalar/1D leaves regressed SIMD throughput (`59.6 → 64.9 ms/w-step`). Sharing only large cohort-identical resident leaves (`>= 256 KiB` = `SHARED_LEAF_MIN_BYTES`, covering 6 dense field matrices = `19.90 MB` / `96.5%` of E825 `params`, and 53 sparse arrays on FR-17 sparse) via a registered JAX pytree `SharedLeaf` mapped with `in_axes=None` kept all 9 window seams untouched while delivering substantial memory and throughput gains.
- **Changes (`96a9b9c67`, merged at `b9484bc7e`, 3 files, `0` new test files, `0` physics/model/crossrev changes):**
  - `src/cells/execution/vector_windows.py`: adds `SharedLeaf` pytree, `_vmap_axes`, `_unwrap_shared`, `_bytes_equal`, `_shared_leaf_info`, `device_stack` identity fast-path with module-level `_gather_tree`, `_resident_host_trees` `model.parameters` caching, `_abstract_resident` matching `SharedLeaf` without `np.stack`, and `window_key` carrying `shared_tree` while keeping `window_key[0] == spec_world_key`.
  - `validation/ensemble/batched_worlds_study.py`: `part_components` unwraps `SharedLeaf` and broadcasts `matrix` for standalone Cholesky timing.
  - `tests/unit/test_vector_window_seams.py`: adds `test_shared_leaf_in_axes_none_seams_and_parity` (`+1` ID; D224 landing note: ~`38–51 s` cold single-core to compile and verify shared-leaf `in_axes=None` parity, cache-key isolation, and all vector-window seams).
- **Measured cold E825 isolated-subprocess benchmark (`/mnt/workspaces/Cells/vector-shared-leaves-20261204/bench_probe.json`, CPU `12`, `jax_cache_entries = 0`):**
  - `W = 16` hetero: arg bytes `250.6 → 33.7 MB` (`-86.5%`), XLA `arg+out+temp` `1,053.4 → 643.8 MB` (`-38.9%`), Peak RSS `3,120.5 → 2,599.6 MiB` (`-521 MiB`), steady execute `106.8 → 87.8 ms/w-step` (**`1.22×`**), bitwise state & exact diagnostics.
  - `W = 64` replica: arg bytes `1,002.5 → 91.6 MB` (`-90.9%`), XLA total `4,211.4 → 2,508.5 MB` (`-1.70 GB`, `-40.4%`), Peak RSS `6,035.9 → 4,065.8 MiB` (**`-1.92 GiB`**), steady execute `84.6 → 81.6 ms/w-step`, bitwise state & exact diagnostics.
  - `W = 64` hetero: arg bytes `1,002.5 → 91.6 MB` (`-90.9%`), XLA total `4,211.4 → 2,508.5 MB` (`-1.70 GB`, `-40.4%`), Peak RSS `7,566.5 → 5,645.9 MiB` (**`-1.88 GiB`**), steady execute `110.1 → 84.1 ms/w-step` (**`1.31×`**), exact diagnostics.
- **Independent non-builder review & warm Lane A full `src/` gate:**
  - Independent review (`/mnt/workspaces/Cells/vector-shared-leaves-20261204/review/REVIEW.md`): **`APPROVE`** (`0` blocking issues; `11/11` adversarial unit checks, `19/19` mixed dtypes, `16/16` `window_key` masks, `@3` dense 17 shared & FR-17 sparse 53 shared both `0 ULP` bitwise under `XLA_FLAGS=--xla_disable_hlo_passes=algsimp,fusion` vs unshared vector & scalar `run_windowed`, `ruff` clean, privacy `0/0/0/0`).
  - **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-vector-shared-leaves-20261204/out/gate/gate.log`):** **PASS (`done=0`, `37.7 min` total, merged tree `4ec8c13395b9` verified bit-for-bit identical to gated stack top `2d40838acb67`):** `preflight` 0, `ruff` 0 (`3` changed `.py` files), IDs `11,979 → 11,980` (`+1` in `tests/unit/test_vector_window_seams.py`, `0` missing), pre-lock `8/8` (`142 s`, cold `0`), `crossrev` **`11/11` sets identical** (`210 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`1,572 s`, cold `0`), warm G1 **`113/113` worlds bit-for-bit equal** (`294 s`, cold `0`), privacy scan `0/0/0/0`.
- **Feature requests logged in `docs/FEATURE_REQUESTS.md`:**
  - **FR-71:** Generalized composition of ion-coupled rotors (`cells.cycle.ion_rotary_step@1`), monoprotic rapid proton buffers (`cells.kind.rapid_proton_buffer@1` and one-ligand monoprotic `cells.binding.rapid_binding@1`), passive membrane proton leak (`cells.kind.passive_routes@1`), and passive closed charge-balanced shared-inventory reactions (`cells.operator.local_species_reactions@1`), in active build & verification.
  - **FR-72:** Follow-up to support non-negative trapezoid heat booking (`cells.heat.trapezoid_nonnegative@1`) beside public rotors (`src/cells/kinds/transporter.py:3236`), addressing spurious negative-heat guard trips from ARS(2,2,2)'s negative tableau weight (`-0.7071`) during sharp reservoir switches.

## D470: `visualizer` Engine-map dynamic `lean/claims.json` read merged (`676ca3c78`)

2026-12-05.

- **`visualizer` merge (`88d989e6e`, merged at `676ca3c78`, 4 files strictly under `visualizer/`, `0` files outside `visualizer/`, nothing under `lean/` touched):**
  - Engine map's Lean proofs part now reads `lean/claims.json` dynamically at the map's revision (`1c75ec300`, equal to `main`'s `lean/`): `134` claims, `134` proved, numerical checks `128` checked / `2` failed / `4` open; future `lean/` landings (such as `lean-neon-parity-20261202` raising claims to `140`) are picked up automatically on the next map refresh without viewer edits.
  - Viewer checks at `88d989e6e`: `npm test` `1,002` (`996` pass, `0` fail, `6` skipped, `+1` test row); `tools/check_all.mjs` `120 / 120` scenarios (`2,831` checks).
- **Non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-visualizer-88d989e6e-20261204/out/gate/gate.log`):**
  - **PASS (`done=0`, `23.6 min` total, merged tree `75c042a0ba4f` verified bit-for-bit identical to gated top `f3e59f762b40`):** `preflight` 0, IDs `11,980 → 11,980` (`0` additions, `0` missing), pre-lock `7/7` guards (`58 s`, cold `0`), scope-selected Tiers 1+2 **`404/404` `0 changed`** (`397` ran + `7` reused, `1,187 s`, cold `0`), privacy scan `0/0/0/0`.

## D471: `visualizer` software-drawing & links (`5e9e90dee`), `lean-neon-parity-20261202` (`603978118`) merged; pre-reset `CURRENT_PLAN.md` archived

2026-12-05.

- **`visualizer` merge (`c697585a5`, merged at `5e9e90dee`, 32 files strictly under `visualizer/`, `0` files outside `visualizer/`):**
  - Software-drawing frame-time budget in `look.js`/`stage.js`: drops full-size contact shade after `10–15 s` on slow software frames (`3.1 s → ~0.2 s` per playing frame in `10/11` openings), leaving GPU rendering unchanged (`16.65 ms/frame`, step 0).
  - Restates adapter test against `out/runs` holding every run to the run view's contract; fixes `49` additional source links by hand (including 5 species citations through their build tools, `91` remaining of which `74` cite pre-reset `docs/CURRENT_PLAN.md`).
  - Viewer checks at `c697585a5`: `npm test` `1,005` (`999` pass, `0` fail, `6` skipped); `tools/check_all.mjs` `120 / 120` scenarios (`2,831` checks).
  - **Passed both gates (merged tree `a7966bc54401` verified bit-for-bit identical to gated top `78a80be34779`):**
    - Lane B non-`src/` gate (`/mnt/workspaces/Cells/gate-visualizer-c697585a5-20261205/out/gate/gate.log`): **PASS (`done=0`, `5.8 min`)** — IDs `11,980 → 11,980`, `7/7` guards, scope-selected Tiers 1+2 `50/50` `0 changed` (`199 s`), cold `0`.
    - Lane A full restack (`/mnt/workspaces/Cells/gate-viz-and-fr71-stack-20261205/out/restack/gate/gate.log`): **PASS (`done=0`, `21.6 min`)** — IDs `11,980 → 11,980`, `7/7` guards, `crossrev` **`11/11` identical** (`98 s`), Tiers 1+2 **`527/527` `0 changed`** (`984 s`), warm G1 **`113/113` equal** (`153 s`), cold `0`, privacy `0/0/0/0`.
- **`lean-neon-parity-20261202` merge (`5918f056c`, merged at `603978118`, 38 files strictly under `lean/`, `0` files outside `lean/`):**
  - Adds `20` new axiom-clean Lean 4.19 theorems across `VesicleMechanics.lean`, `LoadedRotor.lean`, `ElectrogenicPumps.lean`, and `AssemblyMixing.lean`, raising verified Lean claims from **`134 → 140`** (`empty-pool-pump-rates`, `fixed-count-potential-work`, `loaded-rotor-rate`, `vesicle-pore-cargo-balance`, `vesicle-stretch-energy`, `vesicle-water-dissipation`).
  - Because `main` landed `cells.operator_representation.site_uptake_saturable_sink@1` after the 2 Dec gate, the merged tree holds direct proofs for **`61 of 69` laws** and **`36 of 36` operators**; Lean's follow-up is regenerating `lean/registry.json`, `lean/COVERAGE.md`, and `lean/README.md`.
  - Cold gate (`/mnt/workspaces/Cells/lean-neon-parity-20261202`, `done=0`) and `lean-ready.sh 5918f056c /mnt/workspaces/Cells/lean-neon-parity-20261202 5e9e90dee` returned **`== GO`** (`0/0` privacy).
- **Pre-reset `CURRENT_PLAN.md` archive (`docs/history/CURRENT_PLAN_BEFORE_2026-11-30.md`):**
  - Archived `e5dcba91c:docs/CURRENT_PLAN.md` (`561` lines; verbatim apart from one D376 privacy-scan wording trim on line 369, outside all `visualizer/` anchors) under `docs/history/CURRENT_PLAN_BEFORE_2026-11-30.md` at the user's direction so `visualizer` can mechanically re-point the remaining `74` pre-reset source links (matching `DECISIONS_D001_D400.md` and `PROGRESS_2026-11-08_TO_2026-11-25.md`).

## D472: FR-71 generalized buffered proton-rotor-reaction composition landed (`4bb93a34b`); `ROADMAP.md` priorities line synced to D454

2026-12-05.

- **Changes (`buffered-rotor-reactions` `171c8ad59`, merged at `4bb93a34b`, 12 files: 7 `src/`, 4 existing `tests/unit/`, 1 regenerated library page; `0` new test files, `0` new `LAYOUT_FIELDS`):**
  - Admits CPU IMEX (`cells.solver.imex_ars222_face_electromigration@1`) fixed-volume composite worlds combining any subset of: `>= 1` public ion-coupled rotors (`cells.cycle.ion_rotary_step@1`, both orientations `N="a"` and `N="b"`), a monoprotic rapid proton buffer (`cells.kind.rapid_proton_buffer@1` or one-ligand monoprotic `cells.binding.rapid_binding@1` with `B >= 1` inert binders across `>= 1` buffered cells or finite outside nodes), passive membrane proton leak (`cells.kind.passive_routes@1`: `proton_constant_field_leak@1`/`@2`) and non-buffered bulk ion routes, and `>= 1` passive closed charge-balanced shared-inventory reactions (`cells.operator.local_species_reactions@1`, arbitrary stoichiometries incl. `|ν_H| = 2`, plus spectators).
  - `src/cells/registry/buffered_proton_composition.py` (new): definition-time fail-closed admission predicates (`monoprotic_buffer_closure`, `passive_reactions_refusal`, `buffered_reactions_refusal`, `admitted_buffered_reactions`, `admitted_reactions_beside_rotors`) refusing non-CPU backends, RK4, templates, volume-changing operators (`VIEW_FIELDS` & `ENTITY_WRITES["volume_increment_pL"]`), driven/open/factor/catalyst reactions, binder-naming reactions, multi-ligand or non-monoprotic closures, and missing proton standard potentials.
  - `src/cells/laws/cycles/ion_rotary_step.py` + `docs/library/cells/laws/cycle.ion_rotary_step@1.md`: declares `reads=("cells.binding.rapid_binding@1",)` and `forms="base"` and refreshes the generated `touches` block.
  - `src/cells/kinds/proton_buffer.py`: adds `_v1_free_log_sensitivity` (`(dh/dH)/(V*h)`, statically dispatched only when `"proton_buffer_rows"` and `"rotor_count"` are both in layout fields, preserving standalone v1 buffer programs), and fixes host-only `_general_readouts` to read `exp(u)` directly from `_general_solve` (matching v1 `readouts()` and removing `~3.11e-12` total-to-free increment cancellation in `free_ligand_mM`).
  - `src/cells/kinds/transporter.py`, `src/cells/models/pump_composite.py`, `src/cells/registry/species_registry.py`: admits `ion_rotary_step@1` moving buffered protons on CPU symmetrically for v1 and general closures (refusing non-CPU and non-rotor material-term laws), admits verified passive `local_species_reactions@1` beside rotors and monoprotic buffers, and propagates exact refusal reasons.
  - `src/cells/operators/species_reactions.py`: reads existing `proton_buffer_*` / `binding_*` layout arrays under static `_has_monoprotic_buffer(p)` (`0` new `LAYOUT_FIELDS`/`STATE_AXES`/`fixed_working_size` changes), evaluates free protons, computes exact multi-binder $\Delta S_c = RT V \int_{H_0}^{H_1}\ln(h/H)\,dH$ via cancellation-free `log1p` and `species_sum(..., barrier=ROW_BARRIER)` (A7 compliant), tightens the buffered SSPRK(3,3) denominator to `min(n_H, V h / (dh/dH))`, and enforces `rapid_proton_buffer.envelope_valid` on net reaction proton rates summed across all reactions.
- **Cold independent verification & handoff matrix checks (`/mnt/workspaces/Cells/buffered-rotor-reactions-20261204/`):**
  - Independent pure-SciPy ODE suite (`independent_ode.py`, `verify_composition.py`, `0` `cells` imports): Suite A `12/12` matrix combinations × `dt = 1 ms, 0.5 ms` with torque reversal PASS (partition residual `<= 2.02e-15`, angle error `<= 5.97e-12 rad`, pH error `<= 1.51e-8`, energy `<= 3.35e-16 pJ`); Suite B `G1–G5` (multi-rotor, proton leak + bulk ion leak, 4 simultaneous passive reactions incl. `|ν_H| = 2`, multi-binder `B=2` + mixed buffered/unbuffered 2-cell exact `4.00×` 2nd-order convergence, idle & checkpoint bitwise parity) ALL PASS; Suite C `13/13` refusals PASS; Suite D planted faults `P1–P4` ALL CAUGHT (`P3` Jacobian check `2.98e+05×`).
  - Independent matrix/control reproduction (`handoff_repro/upstream_handoff_report.json`): `12/12` `cases`, `4/4` `original_v1_cases`, `6/6` `added_controls`, `6/6` `guard_controls` (with multi-reaction admitted), and `3/3` plants CAUGHT (`binding_partition_relative <= 3.62e-16`, `reference_angle_rad <= 1.86e-10`, `native_max_energy_residual_pJ <= 9.07e-15`, `unexplained_reaction_work_pJ = 0.0`).
- **Independent non-builder review (2 rounds):**
  - Round 1 (`/mnt/workspaces/Cells/buffered-rotor-reactions-20261204/review/REVIEW.md`: `REQUEST_CHANGES`) caught dead `_volume_changing_operator` (`PROVIDES_VIEW` instead of `VIEW_FIELDS` / `ENTITY_WRITES["volume_increment_pL"]`) masked by a malformed Refusal 6 test, plus N2 reason propagation and N3 general-closure GPU symmetry. All three fixed in `3c00bd411`; Round 2 (`/mnt/workspaces/Cells/buffered-rotor-reactions-20261204/review/REVIEW_ROUND2.md`) signed off **`VERDICT: APPROVE`** (`269/269` tests green, `0` bare short IDs, `0` diff `ruff` issues, privacy `0/0/0/0`).
- **D148 static-absence & D224 test-cost notes:**
  - `0` new `LAYOUT_FIELDS`; `11/11` `crossrev` identical (`0` declared); `113/113` G1 worlds bit-for-bit equal. Note (review N1): host-only `_general_readouts` in `proton_buffer.py` improves `free_ligand_mM` observation accuracy on `cells.binding.rapid_binding@1` worlds (eliminating `~3.11e-12` total-to-free increment cancellation, matching v1 `readouts()`) without altering any device state, jaxpr, or ledger.
  - D224 additions (`+3` IDs across 3 existing test files, `0` new files): `tests/unit/test_rotary_load_free_rotors.py::test_buffered_multi_rotor_proton_leak_and_passive_reactions_close_ledgers` (`~50.25 s` cold, file total `~64.5 s` Tier 2; compiles and checks a 2-rotor + 2-buffer + proton-leak + 2-reaction world on device with host checks and bitwise checkpoint restart); `tests/unit/test_stage_read_operators.py` (`+1` ID, `5.91 s`, host admissions/refusals); `tests/unit/test_species_reactions_halfstep.py` (`+1` ID, `3.71 s`, host exact multi-binder $\Delta S_c$ & lag envelope).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-buffered-rotor-reactions-20261205-r3/out/gate/gate.log`):**
  - **PASS (`done = 0`, `26.7 min` total, merged tree `d15df6ef51c2` verified bit-for-bit identical to gated top `91776e5075ba`):** `preflight` 0, IDs `11,980 → 11,983` (`+3`, `0` missing), pre-lock `11/11` (`220 s`, cold `0`), `crossrev` **`11/11` identical** (`177 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`1,010 s`, cold `0`), warm G1 **`113/113` equal** (`156 s`, cold `0`), privacy scan `0/0/0/0`.
- **Docs alignment (`docs/ROADMAP.md` lines 28–32):**
  - Replaced stale pre-reset D145 12-Nov gate sentence under `## Current development priorities` with D454's active parallel order (`A1–A4` / `B1–B3`) pointing to `docs/CURRENT_PLAN.md` (flagged by `visualizer` Round 6 audit).

## D473: FR-73 (`09a34f2e1`) and FR-74/FR-75 (`85623525c`) landed via 2-head Lane A stack gate

2026-12-06.

- **Head 1 — FR-73 (`fr73-size-division-both-daughters` `2499920f1`, merged at `09a34f2e1`, 5 files: 4 `src/`, 1 existing `tests/unit/`; `0` new test files):**
  - Adds opt-in `continuation="both"` with `slots` (`1 <= slots <= MAX_SLOTS`) to `cells.operator.size_threshold_division@1` in `cells.model.assembly_lineages@2` (CPU only), preserving `continuation="first"` bit-for-bit.
  - `src/cells/models/assembly_lineages_v2/population.py`: guards `lysis_at` with static `if structure.geometry is not None else jnp.asarray(False)` (geometry-world jaxprs unchanged).
  - `src/cells/models/assembly_lineages_v2/size_division.py`: adds chunk-size-invariant `population_event` / `population_program` (halting scan on committed membrane join reaching `size` or `last_molecule == "extinct"` depletion, masking post-stop uniforms) and `run_both_daughters(spec)` returning a full `WorldRun` with one shared finite pool, single exact domain-2 `exact_fraction` partition, signed external split work (`sink = 0.0`), exact boundary extinction heat, canonical `s:c` sub-lineage keys, extinct descendants retained in the life table (`len(lives) == 1 + 2 * len(splits)`), sorted `lives`, committed-only `event_uniforms`, and clean `status="incomplete"` (`incomplete_reason="slots_exhausted"`) with closed ledgers when no free slot remains.
  - `src/cells/models/assembly_lineages_v2/runner.py` & `records.py`: dispatches `continuation="both"` in `runner.run` (refusing checkpoints and `run_lanes`), adds `SIZE_DIVISION_BOTH_RECORDS` / `SIZE_DIVISION_BOTH_BASES` / `SIZE_DIVISION_BOTH_DRAW`, lifecycle `"incomplete"`, and `cells.relations@2` slot/event/source tables in `size_division_tables` so `records.write_run`, `records.read`, and `relations.read` round-trip cleanly.
- **Head 2 — FR-74 & FR-75 (`fr74-fr75-neutral-empty-and-zero-inlet` `624d665bb`, merged at `85623525c`, 6 files: 4 `src/`, 2 existing `tests/unit/`; `0` new test files, `0` new `LAYOUT_FIELDS`):**
  - **FR-74 (`surface_pump_v3.py`, `pump_composite.py`, `species_reactions.py`):** preserves FR-59's charged `initially_empty` refusals unchanged and admits neutral-only `model.initially_empty` rows at finite extracellular nodes on CPU beside driven `mass_action` `cells.operator.local_species_reactions@1` (and `cells.operator.liquid_routing@1`), refusing passive/saturable laws, catalysts, templates, inner movers (membranes/junctions/faces/channels/pumps), cell/reservoir nodes, mixed charged+neutral empty declarations, RK4, non-CPU backends, and other operators. Every new branch in `species_reactions.py` is statically gated on `hasattr(p, "empty_outside_rows")` (D148 static-absence): handles zero concentrations in `route_rates` (polynomial & Hill activation/inhibition), `stage_rates` / `stage_report`, `half_step_terms` (exact `from_empty` and `to_empty` chemical free-energy transitions), and `reactions_domain_valid`.
  - **FR-75 (`liquid_routing.py`):** admits exact-zero (`0.0 mM`) neutral inlet concentrations on balanced partial single-node washes (`0 < f < 1`) on CPU, refusing negative inlets, full replacement (`f = 1.0`), charged species at `0.0 mM`, multi-node/collector/continuous-flow/unbalanced shapes, and non-CPU backends. Guards `wash_terms` logs and scales at zero (leveraging `ideal_mixing.phi` for exact ideal-solution dilution mixing heat `-RT (1 - f) n ln(1 - f)` and exact `0.0` on sterile rows), admits empty outside rows in `_wash_form`, and admits zero neutral inlets in `LiquidRouting.control_valid` on partial-wash layouts.
- **Cold qualification, parity & independent non-builder review (`/mnt/workspaces/Cells/fr73-74-75-20261205/`):**
  - **Qualification (`qualification_results.json`):** exact SHA-256 bitwise parity vs stock `5d6376bfc` on positive batch, positive routed, and `first`-daughter histories; positive control diff `0`; two 90% sterile passages C/N/S residual `<= 1.69e-14`, sterile supply `0.0 fmol`, mixing heat error `<= 2.11e-15 pJ`; FR-73 growth (`160` events / `10` splits / `20` daughters / gen `5`, residual `5.68e-14 k_BT`), loss (`24/46` extinct retained, `5.33e-15 k_BT`), `slots=1` (`status="incomplete"`), held-pool (`1.14e-13 k_BT`), and `regular_mixing` (`6.22e-14 k_BT`) all closed and passed bundle/`relations.read` round-trips; planted faults all caught; `test_composite_crossrev.py` `16/16` passed.
  - **Independent non-builder review (`review/REVIEW.md`, 2 rounds):** Round 1 approved FR-74/FR-75 (`624d665bb`; 50-digit Decimal dilution heat `<= 5.5e-16` rel error, zero-order/depletion/autocatalysis/Hill/combined compiled runs, full refusal matrix, D148 static-absence) and caught blocking finding `B1` on FR-73 (`event_uniforms` recording uncommitted terminal draws on `complete`/`inert`/`capacity`/zero-event runs). Fixed in `2499920f1` (`committed_mask` filtering + sorted `lives` + `both`-mode discard descriptions + `complete`/zero-event regression checks); Round 2 verified `12/12` cold adversarial probes, `32/32` unit/guard tests, `0` library-page findings, and signed off **`VERDICT: APPROVE`** on both branches.
- **D224 test-cost notes (`+3` IDs across 3 existing test files, `0` new test files):**
  - `tests/unit/test_assembly_lineages_v2_size_division.py::test_both_daughters_shared_pool_extinction_incomplete_and_refusals` (`~27.0 s` cold, file total `81.3 s` Tier 2; compiles and checks shared-pool growth, chunk-size and extra-slot invariance, slot exhaustion `incomplete`, extinction boundary heat, `complete`/zero-event uniform alignment, `cells.relations@2` bundles, and refusals).
  - `tests/unit/test_species_reactions_halfstep.py::test_neutral_initially_empty_driven_reactions_and_refusals` (`< 0.3 s`, host-only).
  - `tests/unit/test_liquid_routing_wash_form.py::test_exact_zero_neutral_inlet_balanced_partial_wash_and_sterile_rows` (`< 0.3 s`, host-only; updates `"an exact zero"` refusal row to test the new `f = 1.0` full-wash boundary).
- **Warm Lane A 2-head full `src/` stack gate (`/mnt/workspaces/Cells/gate-fr73-74-75-stack-20261205/out/gate/gate.log`):**
  - **PASS (`done = 0`, `26.8 min` total, merged tree `6b80bbcb5121` verified bit-for-bit identical to gated stack top `20edde914cc9`):** `preflight` 0, `ruff` 0 (`11` changed `.py` files), IDs `11,983 → 11,986` (`+3`, `0` missing), pre-lock `10/10` (`213 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `136 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`517` ran + `10` reused, `1,067 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `158 s`, cold `0`), privacy scan `0/0/0/0`.

## D474: `visualizer` old-plan link archive and Engine map refresh merged (`14ad28e87`); OL4 Engine-map ruling recorded

2026-12-06.

- **Merged `origin/visualizer` (`66032d484` → `14ad28e87`, 11 files strictly under `visualizer/`, `0` outside):**
  - Re-points `72` pre-reset plan citations in `visualizer/` data files to `docs/history/CURRENT_PLAN_BEFORE_2026-11-30.md`, refreshes the Engine map and viewer declarations against `main` (`c2de9fc1f` — corrected from `961ac50c7` per D477; `140` Lean claims, `66` cards), and preserves the Round 6 pre-reset wording audit handoff.
  - Verification: `npm test` `971` pass / `0` fail / `34` sandbox skips (`1,005` total), privacy scan `0/0/0/0`, and [Lane B non-`src/` gate](/mnt/workspaces/Cells/gate-visualizer-66032d484-20261206/out/gate/gate.log) **PASS (`done = 0`, `19.6 min`, merged tree `e1f22e6c0d88` verified bit-for-bit identical to gated top `dcaf7a4f5060`):** `preflight` 0, IDs `11,986 → 11,986` (`0` changes), pre-lock `7/7` guards (`105 s`, cold `0`), full warm Tiers 1+2 **`527/527` `0 changed`** (`520` ran + `7` reused, `1,028 s`, cold `0`).
- **Origin-of-life OL4 factual ruling & `docs/CURRENT_PLAN.md` tightening:**
  - Verified on `main` (`961ac50c7`): `src/cells/models/assembly_lineages_v2/interfaces.py` still refuses every driven law (`"none is declared in this family yet (OL4): refused (U2, D199)"`), and `docs/ORIGIN_OF_LIFE_FUEL_DESIGN.md` confirms OL4 was designed only (option (d), D245/D247) and never built (only L1's pool/lumen refusal landed in `transition_state.py`).
  - Ruling relayed for the Engine map: **`qualified` within `OL1–OL3, OL5, and OL6`; `OL4` designed only (`D245/D247`, not built); `OL7–OL9` not built**. Tightened `docs/CURRENT_PLAN.md` line 88 from shorthand `"OL1–OL6"` to `"OL1–OL3, OL5, and OL6 (OL4 designed only, D245/D247, not built)"`.

## D475: FR-72 non-negative trapezoid heat booking beside public rotors landed (`36dd9de28`)

2026-12-06.

- **Merged `fr72-trapezoid-rotors` (`bc5274238` → `36dd9de28`, 4 files: 3 `src/`, 1 existing `tests/unit/`; `0` new test files, `0` new `LAYOUT_FIELDS`/`STATE_AXES`):**
  - Lifts the version-1 refusal (`docs/ROTARY_LOAD_DESIGN.md` §14.1 item 8) of `cells.heat.trapezoid_nonnegative@1` on `cells.kind.transporter@1` beside public rotors (`cells.cycle.ion_rotary_step@1`) under `cells.solver.imex_ars222_face_electromigration@1` and `cells.solver.imex_ars222_implicit_conductances@1`, while continuing to fail closed on IMEX Euler (`cells.solver.imex_euler_face_electromigration@1`, whose one-way turnover records use start-only weights), RK4, `net_flow`, `execution.projective`, and batch/vector paths.
  - `src/cells/registry/kind_registry.py`: adds validated `trapezoid_companion_fields: tuple = ()` on `Kind` and `KindFields` (`declaration_errors` and `bound`, requiring distinct own state field names and `cells.heat.trapezoid_nonnegative@1` in `heat_bookings`).
  - `src/cells/models/surface_pump_v3.py`: extends `trapezoid_fields(structure)` to append each booked kind's `trapezoid_companion_fields` after its `role == "heat"` state fields, staying statically `()` without `heat_bookings` and unchanged on rotorless entries; `transporter.book()` runs after trapezoid updates so `rotor_energy_scale_pJ` accumulates exact trapezoid increments.
  - `src/cells/kinds/transporter.py`: declares `ROTOR_TRAPEZOID_WORK_FIELDS = ("rotor_external_work_pJ", "rotor_population_energy_pJ")` on `RotorEntry` (preserved through `OneWayEntry(RotorEntry(...))`) and allow-lists `ROTOR_TRAPEZOID_SOLVERS` in `_check_population_axis` (surface-clean, `0` private imports).
- **Cold verification & independent adversarial non-builder review (`/mnt/workspaces/Cells/fr72-trapezoid-rotors-20261206/`):**
  - **Standalone cold verification (`verify_fr72_results.json`, `8/8` PASS):** compiled `ARS(2,2,2)` stall-crossing K-leak transient (default tableau trips dissipation monotonicity `-6.47e-12 pJ` / cycle `-7.15e-16 pJ`; FR-72 keeps all step heats `> 0`, physical state bitwise identical, `rotor_energy = 3.86e-22 pJ`, `rotor_turns = 3.13e-13 rad`), compiled `N2 + X2` mixed turned/free/locked rotors (`rotor_energy = 3.64e-21 pJ`), compiled `X2` + $O(dt^2)$ global energy convergence (`4.084×`, `4.042×`), compiled `FR-71 + FR-72` buffered multi-rotor + passive reactions (`rotor_energy = 6.48e-29 pJ`, bitwise restart), transient checkpoint restart SHA-256 parity, `3/3` planted companion-field omissions caught on `rotor_energy`, `3/3` refusals, and exact SHA-256 D148 parity vs `main` (`b74e713dd`).
  - **Independent non-builder review (`review/REVIEW.md`, **`VERDICT: APPROVE`**, `0` blocking findings):** `ruff` clean, `library_pages.py --check` `0` findings, `0` lines `> 100`, privacy `0/0/0/0`, `61/61` surface/model/seam/heat-booking tests + `44/44` rotor/trapezoid tests green, and `11/11` adversarial probes PASS (held rows + sharp transients + X2 `median q = 3.93–4.21`, exact bisected `net == 0` turnover-shrinkage `max(|rotor_energy|/bound) <= 7.74e-5`, `cells.binding.rapid_binding@1` + FR-71 + FR-72 `1.99e-23 pJ`, scalar/windows/checkpoint bitwise parity, `fine_windows` ARS/N2, `crossing=True` floating capacitor & World B, mixed populations & refusals, `faces: exact_free_energy_heat@1` + rotor trapezoid + 7-field multi-class trapezoid, zero-step/stall/availability/lock `0`-ULP `rotor_energy_scale_pJ`, and 5-world 4-program jaxpr+constants+state D148 parity against both `961ac50c7` and `b74e713dd`).
- **D224 test-cost note (`+1` ID in existing `tests/unit/test_cycle_kind.py`, `0` new test files):**
  - `tests/unit/test_cycle_kind.py::test_trapezoid_booking_beside_rotors_closes_ledgers_and_keeps_heat_nonnegative` (`~2.5 s` cold, host-only; covers stall-crossing default stop vs FR-72 pass, bitwise physical state parity, planted companion omission, free/locked/N2 rotors, and static/dynamic `kind_registry` seam validation) plus updated IMEX Euler refusal row.
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-fr72-trapezoid-rotors-20261206/out/gate/gate.log`):**
  - **PASS (`done = 0`, `28.7 min` total, merged tree `e684d4a9efed` verified bit-for-bit identical to gated stack top `9b0c14bf6307`):** `preflight` 0, `ruff` 0 (`4` changed `.py` files), IDs `11,986 → 11,987` (`+1`, `0` missing), pre-lock `8/8` (`244 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `164 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,141 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `174 s`, cold `0`), privacy scan `0/0/0/0`.

## D476: Rank #3 FR-17 sparse Cholesky `int32` and `<= 3`-band level slimming landed (`606aae27b`); L4 GPU probe completed

2026-12-06.

- **Merged `rank3-sparse-cholesky-bands` (`0f80c7d08` → `606aae27b`, 4 files: 2 `src/cells/numerics/`, 1 `validation/`, 1 existing `tests/unit/`; `0` new test files, `0` dense layout/jaxpr changes):**
  - `src/cells/numerics/sparse_cholesky.py`: slims all sparse plan index arrays (`FactorPlan`, `SolvePlan`, `ProductPlan`, `pairwise_plan`, `positions`, `index_array`) from `int64` to `INDEX_DTYPE = np.int32` with fail-closed `ValueError` overflow (`> 2^31 - 1`) and negative-index guards; adds an exact `O(K · L^2)` DP partitioning large multi-level elimination trees (`1`-band cost `>= 16,384` and DP saving `> 15%`) into up to `MAX_BANDS = 3` contiguous level bands stored as flat `NamedTuple` arrays (unused bands empty `(0, ...)` and compiled out statically, small/diagonal/arrowhead patterns unchanged single-band); caps multi-band unrolling at `min(UNROLLED_LEVELS, 1)` to keep XLA compile graphs compact; adds `factor_levels(plan)` and `solve_levels(plan)` helpers.
  - `src/cells/numerics/surface_field.py` & `validation/tissue/sparse_field_probe.py`: stores `operator_laplacian_face` and `operator_assembly_entry` via `sparse.index_array` (`int32`); reports total levels across bands via `sparse.solve_levels`.
- **Cold verification, scaling benchmarks & independent adversarial review (`/mnt/workspaces/Cells/rank3-sparse-cholesky-20261206/`):**
  - **Standalone cold verification (`verify_rank3_results.json`, `4/4` PASS):** on `t825-sparse` (`825`-node tissue), total layout shrank **`3.42×`** (`31.16 → 9.12 MB`, `field_int64_bytes`: `26.60 MB → 0`), sparse plan entries shrank **`2.38×`** (`3.94M → 1.65M`), full `imex_step` sped up **`1.48×–1.57×`** (`35.6 → 22.6 ms/step` quiet; `56.0 → 37.9 ms/step` busy) with **exact `0 ULP` SHA-256 bitwise parity** after 21 steps vs `main`; 1-band and 3-band `write_snapshot`/`load_snapshot`/`validate_checkpoint`/mid-run resume exact SHA-256 identical; `50×50` (`2,500`-node) 2D grid dropped from `28.17M` entries (`167.9%` of `SPARSE_MAX_ENTRIES`, previously refused) to `10.72M` (`63.9%`, admitted, error `<= 1.78e-15`, `0 ULP` host/device factor, planted missing band caught at `2.20`); dense `t825` D148 parity exact.
  - **Independent non-builder review (`review/REVIEW.md`, **`VERDICT: APPROVE`**, `0` blocking findings):** `ruff` clean, `0` lines `> 100`, `library_pages.py --check` `0` findings, privacy `0/0/0/0`, `54/54` + `49/49` unit/field tests green, `0` DP cost mismatches across `1,848` candidate bands on `13` graphs (`100%` brute-force optimal), natural 2-band (`arrowhead(500)`, `star500`) + 1-band + 3-band + `row_checks="device"` + `vector_windows` (`SharedLeaf` + batched `b1`/`b2`, `W=2`) + `run_batch` + checkpoints all `0 ULP` identical vs `b74e713dd`, and `7/7` dense worlds verified `0` layout/`int32`/state/jaxpr changes (D148).
- **D224 test-cost note (`+1` ID in existing `tests/unit/test_sparse_cholesky.py`, `0` new test files):**
  - `tests/unit/test_sparse_cholesky.py::test_int32_and_banded_plans_match_single_band_bitwise_and_shrink_entries` (`~1.5 s` cold, no world compiled; verifies `int32` dtypes, single-band small patterns, `grid(14)` automatic multi-band `> 1.5×` entry shrinkage and `0 ULP` host/eager/jit/`fori_loop` parity, and overflow/negative/`max_bands` guards).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-rank3-sparse-cholesky-20261206/out/gate/gate.log`):**
  - **PASS (`done = 0`, `27.6 min` total, merged tree `61cf57b92b11` verified bit-for-bit identical to gated stack top `50950e15a3cd`):** `preflight` 0, `ruff` 0 (`4` changed `.py` files), IDs `11,987 → 11,988` (`+1`, `0` missing), pre-lock `8/8` (`142 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `150 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,189 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `176 s`, cold `0`), privacy scan `0/0/0/0`.
- **Read-only NVIDIA L4 GPU probe (`/mnt/workspaces/Cells/gpu-l4-probe-20261206/`, `XLA_FLAGS=--xla_gpu_deterministic_ops=true`):**
  - Single-world `t825` on L4: dense `15.47 ms/step` (`57.6 MB` VRAM), `main` sparse `33.42 ms` (`45.0 MB`), **Rank #3 sparse `24.31 ms` (`1.38×` faster, `22.3 MB` / `2.01×` lower VRAM, `0 ULP` CUDA parity vs `main` sparse)**, all 2-repeat bitwise deterministic.
  - Batched `vector_windows` (`SharedLeaf`, heterogeneous) on L4: `e825` dense `W=64` achieves **`26.66 ms/world-step`** (`5.10 GB` VRAM, ~`2.0–2.5×` faster than 1-core CPU).
  - D336 `G2` root-cause verification on `@3` and `825`-node `resolved_pump_composite@1`: all ledger spreads `<= 3.32e-4`, and **Neumaier compensated summation** on `total` reduces L4 summation error vs exact `math.fsum` from `4.23e-7` to **`8.67e-23` of `atol`** (`1.52e-23` on composite) at only `100.2 µs/step` (`2.3%` of `device_checks`). Existing GPU refusals stay intact pending a fresh pre-registered qualification.

## D477: `visualizer` OL4 Engine-map ruling and FR-71 to FR-75 refresh merged (`22d9621ef`)

2026-12-06.

- **Merged `origin/visualizer` (`66c7625e2` → `22d9621ef`, 10 files strictly under `visualizer/`, `0` outside):**
  - Applies D474's verified OL4 Engine-map ruling (`qualified` within `OL1–OL3, OL5, and OL6`, `OL4` designed only / not built, `OL7–OL9` not built; map counts move from `18 → 17` designed and `51 → 52` qualified), refreshes the Engine map, Laws library, viewer declarations, and Experiments cards against `main` (`b74e713dd`, covering FR-71 and FR-73–FR-75, with FR-72 merged at `66c7625e2`), and clarifies the FR-75 zero-inlet refusal wording on liquid routing.
  - Verification: `npm test` at `66c7625e2` (`1,005` total: `997` pass, `0` fail, `8` skipped; `999/1,005` or `1,004/1,005` with engine checkout; `tools/check_all.mjs` `120/120` scenarios / `2,831` checks on graphics card), privacy scan `0/0/0/0`, and [Lane B scope-selected non-`src/` gate](/mnt/workspaces/Cells/gate-visualizer-66c7625e2-20261206/out/gate/gate.log) **PASS (`done = 0`, `16.7 min`, merged tree `c8cd9779beed` verified bit-for-bit identical to gated top `84c9f5a43fbe`):** `preflight` 0, IDs `11,988 → 11,988` (`0` changes), pre-lock `7/7` guards (`102 s`, cold `0`), scope-selected warm Tiers 1+2 **`400/400` `0 changed`** (`393` ran + `7` reused, `857 s`, cold `0`).
- **Correction to D474 & D433 OL5 probe status:**
  - Corrected D474's Engine-map revision citation from `961ac50c7` to `c2de9fc1f` (verified from `visualizer/data/engine/README.md`; this D477 merge refreshes at `b74e713dd`, so the next refresh will pick up FR-72 / D475 and Rank #3 / D476).
  - D433's two origin-of-life items: item 1 (invariance gate's frozen probe sets predating the 25 Nov law-ID rename) was settled and renewed at `f49d68417` (29 Nov 2026); item 2 (**OL5's stored probe world predating the founder rule**) remains **unsettled / not renewed** on `main` (it is a stale pre-founder-rule probe artifact only, not a defect in OL5's engine code or Protocol G qualification).

## D478: Binary `TwoSum` tree compensated global material (`total`) ledger landed in place (`fc2b5d7b9`)

2026-12-07.

- **Merged `compensated-total-sum` (`805565e3c` → `fc2b5d7b9`, 25 files: 1 new numerics module, 17 `src/`, 3 existing `tests/`, `tests/species_sum_entity_sums.json`, 3 `scripts/gates/`; `0` new test files, GPU refusals left untouched on `main`):**
  - `src/cells/numerics/compensated_sum.py`: implements IEEE-754 Knuth error-free `two_sum`, double-double `pair_add` (outer `jax.lax.optimization_barrier` on device, `np.errstate(invalid="ignore", over="ignore")` on host), fixed-depth $O(\log_2 N)$ binary reduction tree `compensated_axis_pair` / `compensated_axis_sum` (level-0 single-`two_sum`, preserving `-0.0` signbit for `N = 1`), and chained `(s, c)` helpers (`compensated_total_pair`, `add_total_pair`, `add_total_term`, `add_total_vector`, `finalize_total`).
  - Wired host AND device global material (`total`) ledgers symmetrically across `surface_tissue`, `surface_pump_checks`, `surface_pump_v2`, `surface_pump_v3`, `pump_composite`, `kinds/transporter.py` (double-double `produced` + `produced_compensation` in `kind_registry.LEDGER_TERM_ROLES` and `_check_device_hooks`), `modules/__init__.py`, and all 9 `total`-updating operators (`cell_replacement`, `current_injection`, `liquid_routing`, `partition`, `population_unit_turnover`, `site_occupancy`, `species_reactions`, `species_turnover`, `templated_polymerisation`).
  - Extended the A7 AST entity-sum guard (`tests/unit/test_species_sum_sites.py` & `tests/species_sum_entity_sums.json`, `321` sites) to track `ENTITY_HELPERS = ("entity_sum", "compensated_axis_sum", "compensated_axis_pair", "compensated_total_pair")`.
- **D148 in-place landing audit & renewed read-only `C1` baseline (`/mnt/workspaces/Cells/compensated-total-sum-20261206/`):**
  - **D148 C1 audit (`c1-13a14aee5/renewal_summary.json`):** across all `113/113` qualified worlds (`17,635` arrays), **`non_total_diffs_count == 0`** (every physical state, observation, and non-`total` ledger array is bitwise identical), `0` added arrays, `3,733` final states equal to last rows, `self_compare_equal == 113`; only `diagnostics.max_global_balance_error_fmol` moved (`70` entries across `66` multi-node worlds, `55/70` strictly smaller). Locked read-only at `/mnt/workspaces/Cells/compensated-total-sum-20261206/c1-13a14aee5/merged` (old `c1-769682a7/merged` preserved untouched) and wired as default `C1` in `scripts/gates/{gate.sh,cache_qualify.sh,fingerprints_landing.sh}`.
  - **D148 `crossrev` audit (`d148-audit/d148_summary.json`, `crossrev_expected.txt`):** across all `11/11` sets, `0` diffs in `checked_step`, `rhs`, `bindings`, or `.consts.json`; only the `185` declared `device_checks` / `device_balances` jaxprs changed for the binary `TwoSum` tree (`crossrev` base auto-renews in `gate-cache` at `fc2b5d7b9`).
- **Cold NVIDIA L4 verification & independent 2-round non-builder review (`/mnt/workspaces/Cells/compensated-total-sum-20261206/`):**
  - **L4 verification (`verify_l4_results.json`):** `gj_field` (`625` cells, `D = 1e-13`, 8 × 32 steps, FR-17 sparse) collapsed `total` host-vs-L4 spread from `0.4886` to **`6.94e-18`** (host `0.2015 → 0.0344`, L4 `0.6901 → 0.0344`, `0.0` vs `math.fsum`, `0` handbacks, bitwise host == L4 across all 8 windows, planted `+2 × atol` single-cell fault caught on both); `gj_field` (`D = 0`) bitwise host == L4 (`max_spread_worst = 1.03e-17`, `0` handbacks); `t825_sparse` bitwise host == L4 (`0.0`); `10,000`-cell (`100 × 100`) D336 host-cliff stress (`atol = 1e-20 fmol`) dropped from `7,687× atol` (host) / `6,191× atol` (L4) to **`0.0× atol` bitwise identical**; binary tree runs `10.3×` faster than serial Neumaier scan on L4 (`0.210 ms/row` vs `2.165 ms/row`, `0.0185 ms/row` vmapped).
  - **Independent non-builder review (`review/REVIEW.md` Round 1 `REQUEST_CHANGES` → `review/REVIEW_ROUND2.md` Round 2 `VERDICT: APPROVE`):** Round 1 caught blocking B1 (finite-fuel transporter `produced` low-word leakage on 64 cells) and B2 (A7 AST guard for `compensated_axis_*`), plus 4 hardening notes; all resolved in `13a14aee5` and verified in Round 2 (`+0.000e+00` exact `Fraction` closure on real 16- and 64-cell finite-fuel runs, planted `produced`/`produced_compensation` faults and hook refusals, A7 bypass scan, 20-barrier isolated HLO, `408/408` cold tests, `library_pages` `0` findings, `ruff` `0`).
- **D224 test-cost note (`+1` ID in existing `tests/unit/test_species_sums.py`, `0` new test files):**
  - `tests/unit/test_species_sums.py::test_compensated_tree_sum_matches_fsum_and_is_bitwise_host_vs_device` (`< 2 s` cold, no world compiled; verifies exact `math.fsum` parity, bitwise NumPy/JAX CPU equality, `-0.0` `N = 1` signbit, `±inf`/`NaN` finite guards, `add_total_pair`/`add_total_vector` chaining, and `sign` refusal).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-compensated-total-sum-20261206/out/gate.log`):**
  - **PASS (`done = 0`, `26.2 min` total, merged tree `8f49b72f8ffb` verified bit-for-bit identical to gated snapshot `snap-head-805565e3c`):** `preflight` 0, `ruff` 0 (`21` changed `.py` files), IDs `11,988 → 11,989` (`+1`, `0` missing), pre-lock `8/8` (`113 s`, cold `0`), `crossrev` **`11/11` as declared** (`185` device-check jaxprs, `135 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,081 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `244 s`, cold `0`), privacy scan `0/0/0/0`.

## D479: FR-76 bulk kind-schedule expansion (`ba22c0bd0`) and FR-77 face-free neutral bath concentration-range qualification (`d1f2b11a1`) landed

2026-12-07.

- **Head 1 — FR-76 (`fr76-schedule-bulk` `2f430d5e7` → `ba22c0bd0`, 2 files, `0` new test files, `0` new test IDs):**
  - `src/cells/definitions/surface_pump_v3_spec.py`: replaces the per-timestamp `schedule.at(time)` loop in `Experiment._held_availabilities()` with a single `np.asarray(times, dtype=np.float64)` + `schedule.values(name, time_array).tolist()` expansion zipped per kind in canonical order ($O(T^2) \to O(T \log T)$ on long piecewise-constant schedules, bitwise identical FP64 values).
  - `tests/unit/test_kind_schedules.py`: extends `test_breakpoints_join_the_change_times_and_split_the_step_grid` with a `512`-breakpoint multi-kind, unequal multi-series, `-0.0`-preserving bitwise parity check against `Schedule.at`.
  - Independent non-builder review (`/mnt/workspaces/Cells/fr76-fr77-review-20261207/REVIEW.md`, **`VERDICT: APPROVE`**, `0` findings): confirmed `100%` bitwise identity vs `850707327` on `to_dict`, `fingerprint`, `changes`, `timeline`, `control_values`, full compiled cold trajectories, `-0.0`/subnormals/`nextafter`, and strictly safer `ValueError` fail-closed behavior on programmatic negative timestamps; `21/21` cold tests, `ruff` 0, `library_pages` 0, privacy `0/0/0/0`.
- **Head 2 — FR-77 (`fr77-bath-neutral-range` `5206cf104` → `d1f2b11a1`, 3 files, `0` new test files, `+13` parametrized rows in `tests/unit/test_bath_schedule_steps.py`):**
  - `src/cells/operators/bath_schedule.py` & `docs/BATH_SCHEDULE_DESIGN.md` (§8.4): qualifies `cells.operator.scheduled_bath_composition@1` on face-free neutral solute steps (`face_rates(spec, bath, s) == []` and per-cell summed passive membrane rate $\sum P A / V \le 1.0\text{ s}^{-1}$ across all patches touching `bath`, including `cells.kind.passive_routes@1` tuple routes) over `FACE_FREE_MEASURED_POINTS`: `up (400.0, 0.02 mM)`, `up (100.0, 5.0 mM)`, and `down (1e5, 5.0 mM)` under `cells.solver.imex_ars222_face_electromigration@1` (`dt <= 1 ms`) and `rk4` (`dt <= 0.1 ms`), while keeping all face-attached, ionic, and faster-membrane refusals intact.
  - Independent non-builder 2-round review (`/mnt/workspaces/Cells/fr76-fr77-review-20261207/REVIEW.md`, Round 1 `REQUEST_CHANGES` → Round 2 **`VERDICT: APPROVE`**): Round 1 caught two rate-cap bypasses (`cells.kind.passive_routes@1` tuple iteration and per-patch vs per-cell summation), both fixed and regression-tested in `5206cf104`; verified all 3 face-free corners from sharp equilibrium under `ARS(2,2,2)` `1 ms` and `rk4` `0.1 ms`, full withdrawal/restoration cycle (`5.0 → 5e-5 → 0.02 → 2.0 → 5.0 mM`, `row_checks="device"` bitwise vs host across `401` rows, contemporaneous reservoir-work err `1.78e-14 pJ` vs planted 1-step-late `1.48e-01 pJ`), `89/89` cold tests, `ruff` 0, `library_pages` 0, privacy `0/0/0/0`.
- **D224 test-cost note (`+13` IDs in existing `tests/unit/test_bath_schedule_steps.py`, `0` new test files):**
  - All `+13` rows are parse/refusal definition checks (`< 1 s` total, zero compiled worlds).
- **Warm Lane A 2-head full `src/` stack gate (`/mnt/workspaces/Cells/stack-fr76-fr77-fr78-20261207/out/restack/gate/gate.log`):**
  - **PASS (`done = 0`, `73.2 min` total, merged tree `ad6744b528e7` verified bit-for-bit identical to gated top `997222b54c6e`):** `preflight` 0, `ruff` 0 (`4` changed `.py` files), IDs `11,989 → 12,002` (`+13`, `0` missing), pre-lock `9/9` (`553 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `2,160 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`518` ran + `9` reused, `1,192 s`, cold `0`), G1 **`113/113` equal** (`problems 0`, `489 s`, cold `0`), privacy scan `0/0/0/0`.
- **Doc sync:** updated stale "Not started" status line in `docs/FEATURE_REQUESTS.md` under `## FR-17` to reflect Stage 1 (D317) and Rank #3 (D476).

## D480: `lean-ncx-20261207` (`ccc92307f`) and `visualizer` `850707327` refresh (`1314336f7`) merged via Lane B stack gate

2026-12-07.

- **Head 1 — `lean-ncx-20261207` (`1503eb6a6` → `ccc92307f`, 12 commits, 23 files strictly under `lean/`, `0` outside):**
  - Supersedes and consolidates all four 7 December Lean branches (`lean-registry-sync-20261207` `3d7d953da`, `lean-site-rotor-daughters-20261207` `3abc1338d`, `lean-symport-20261207` `58957da33`, and `lean-ncx-20261207` `1503eb6a6`): refreshes `lean/registry.json`, `lean/COVERAGE.md`, and `lean/README.md` against live engine laws/operators, adds 5 new Lean 4.19 claims (`140 → 145`: steady site uptake with paired EGF evidence, rotor trapezoid work, both-daughter inventory, reversible electroneutral symport with Haas 1982 reversal evidence, and `3:1` cardiac sodium–calcium exchanger reversal with mixed Hinata/Fujioka ventricular evidence; paired wet-lab evidence now covers `52/145` claims across `77` comparisons).
  - Pre-merge checks: `/mnt/workspaces/Cells/lead-tools/lean-ready.sh 1503eb6a6 ... origin/main` passed trial merge (`23` files, `0` outside `lean/`), cited-commit check (`0` missing), and both privacy pattern lists (`0 / 0` across all `12` commits and messages). Superseded/cold Lane B Lean units (`cells-lean-symport-gate`, `cells-lean-ncx-gate`) were replaced under D224 by the single warm shared-cache Lane B stack gate below.
- **Head 2 — `origin/visualizer` (`37923710b` → `1314336f7`, 10 files strictly under `visualizer/data/`, `0` outside):**
  - Refreshes the Engine map, Laws library, declarations, and Experiments cards against `main` (`850707327`, after D475, D476, and D478): places `src/cells/numerics/compensated_sum.py` on "One identity per species" (`341/341` engine files, `1,197` relations), adds FR-72 / D475 trapezoid-beside-rotors and D478 compensated-sum notes, and updates Field solver status from "not started" to FR-17 Stage 1 (D317) + Rank #3 slimming (D476).
  - Viewer checks: `npm test` `1,005` total (`999` pass / `0` fail / `6` skipped; `1,004` pass / `1` skipped with engine checkout), `tools/check_all.mjs` `120/120` scenarios (`2,831` checks), `0` broken source anchors, privacy scan `0/0/0/0`.
- **Warm Lane B 2-head non-`src/` stack gate (`/mnt/workspaces/Cells/stack-lean-viz-20261207/out/gate/gate.log`):**
  - **PASS (`done = 0`, `49.1 min` total, merged tree `c01534955244` verified bit-for-bit identical to gated stack top `f74560b2a278`):** `preflight` 0, `ruff` 0 (`3` changed `.py` files), IDs `12,002 → 12,002` (`0` changes, `0` missing), pre-lock `7/7` guards (`1,266 s`, cold `0`), full warm Tiers 1+2 **`527/527` `0 changed`** (`520` ran + `7` reused, `1,678 s`, cold `0`), privacy scan `0/0/0/0`.

## D481: FR-78 joint SPD viscous rotor loads and `cells.cycle.ion_rotary_serial@1` landed (`1fdcbf083`)

2026-12-07.

- **Merged `fr78-coupled-rotors` (`23bdd3bea` → `1fdcbf083`, 14 files: design note `docs/COUPLED_ROTARY_LOAD_DESIGN.md`, `docs/library/cells/kinds/kind.transporter@1.md`, new law module `src/cells/laws/cycles/ion_rotary_serial.py`, 5 `src/` files, `tests/species_sum_entity_sums.json`, 5 existing `tests/unit/` files; `0` new test files):**
  - **Joint reciprocal SPD viscous rotor loads:** adds opt-in symmetric positive-definite viscous resistance coupling across body-relative rotor axes (`rotor_couplings` / `CoupledRotorEntry` wrapping 3-field `RotorEntry`, `ROTOR_COUPLED_LAYOUT_FIELDS` in `"VW"` lifecycle axis order, coupled Newton solver `solve_coupled_turning` in `src/cells/laws/mechanics/overdamped_rotor.py`, coupled stage/material/voltage Jacobians & `_coupled_cross_material` in `src/cells/kinds/transporter.py`, with exact quadratic mechanical power closure $\boldsymbol{\omega}^T R \boldsymbol{\omega}$ and full A7 `entity_sum` guard compliance across all 7 non-species law/rotor axes). Uncoupled and rotorless worlds preserve exact D148 static-absence (`0` jaxpr diffs).
  - **Reversible loaded motor kinetic interface (`cells.cycle.ion_rotary_serial@1`):** adds a two-step serial reversible loaded ion-coupled rotary motor law (`src/cells/laws/cycles/ion_rotary_serial.py`, registered in `model_table.py`, subtraction-free `serial_one_way` in `overdamped_rotor.py` preserving exact local detailed balance $J_+/J_- = e^{-(x+w)}$ across `ARGUMENT_BOUND = 60` without float64 cancellation) composing cleanly with shared inventories, rapid proton buffers (`cells.kind.rapid_proton_buffer@1` / `cells.binding.rapid_binding@1`, FR-71), passive leaks/reactions, non-negative trapezoid heat (`cells.heat.trapezoid_nonnegative@1`, FR-72), and one-way transfer records (FR-50).
- **Independent 4-round non-builder review (`/mnt/workspaces/Cells/fr78-review-20261207/REVIEW.md`, Round 1–2 `REQUEST_CHANGES` → Round 3–4 **`VERDICT: APPROVE`** on `23bdd3bea`):**
  - Caught and verified closed B1 (`"VW"` lifecycle axis order & `CoupledRotorEntry`), B2 (coupled cross-species/cross-patch `material_term`, `mat_rate/rho = 1.000000`, `imex_step` `0.99/mr` admit / `1.01/mr` refuse, buffered two-patch `H+`), B3 (subtraction-free `serial_one_way`, 2,025-point 60-digit `Decimal` audit `< 1e-13`), B4 (exact `0`-diff jaxprs vs `850707327` for both closed-over and parameter-traced `p` across `rotorless_pop_axis`, `uncoupled_rotary_step`, `uncoupled_free_rotor`), and Round 4 A7 `test_species_sum_sites.py` (`3/3`, all 7 `entity_sum` axes strictly non-species); `library_pages.py --check` `0` findings; privacy `0/0/0/0`.
- **D224 test-cost note (`+2` IDs in existing unit files, `0` new test files):**
  - `tests/unit/test_cycle_kind.py::test_coupled_rotors_and_serial_loaded_motor_match_reference_and_close_ledgers` (`~8.6 s` cold, host-only; verifies SPD coupled solve, reciprocal neighbor slowing, serial motor load/drive/back-driving curvature, exact local detailed balance, mechanical power closure, and fail-closed refusals).
  - `tests/unit/test_rotary_load_free_rotors.py::test_coupled_serial_rotors_buffered_membrane_trapezoid_and_restart` (`~98 s` cold, compiled end-to-end; verifies coupled `cells.cycle.ion_rotary_serial@1` rotors composed with FR-71 proton buffers, FR-72 non-negative trapezoid heat, `dt/2` convergence, and bitwise checkpoint restart).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/stack-fr78-gpu-20261207/out/restack/gate/gate.log`):**
  - **PASS (`done = 0`, `54.7 min` total, all 14 merged files verified bit-for-bit identical to gated snapshot `snap-m1` / top `23b6727e9f1d`):** `preflight` 0, IDs `12,002 → 12,004` (`+2`, `0` missing), pre-lock `12/12` (`1,518 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `187 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`518` ran + `9` reused, `1,291 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `283 s`, cold `0`), privacy scan `0/0/0/0`. (Note: in the initial 2-head stack run alongside Lane B, `test_cycle_kind.py` and `test_rotary_load_free_rotors.py` timed out transiently under concurrent load, passed on bisect, and passed cleanly here on restack; `gpu-l4-qualify` runs its own dedicated full `src/` gate on Lane B.)

## D482: Pre-registered NVIDIA L4 GPU device row checks and composite vector windows qualified and landed (`1e475e0b2`)

2026-12-07.

- **Merged `gpu-l4-qualify` (`04843cb80` → `1e475e0b2`, 10 files: `docs/GPU_DEVICE_CHECKS_QUALIFICATION.md`, `docs/WINDOW_DEVICE_CHECKS_DESIGN.md`, `src/cells/execution/{row_checks,vector_windows}.py`, `validation/execution/gpu_row_checks.py`, `tests/test_tiers.json`, and 4 existing test files; `0` new test files):**
  - Supersedes D336's failed GPU attempt (kept permanently on record in `docs/WINDOW_DEVICE_CHECKS_DESIGN.md §10.1–§10.4`; re-qualification recorded in §10.5) following D478's binary Knuth `TwoSum` tree compensated global material (`total`) ledger.
  - **Qualified GPU scope admitted fail-closed (`row_checks.admit` and `vector_windows.refuse_unqualified_gpu`):** admits `cells.model.resolved_pump_tissue@1`, `cells.model.resolved_pump_tissue@2`, `cells.model.resolved_pump_tissue@3`, and `cells.model.resolved_pump_composite@1` under `cells.solver.capacitive_reduction_gauged_damped_newton@2` (dense) and `cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1` (FR-17 Rank #3 sparse) on GPU **strictly** when `XLA_FLAGS` unambiguously sets `--xla_gpu_deterministic_ops=true` (rejecting unset, non-string, malformed quotes, substring traps, and conflicting/negated tokens like `=false`/`=0`/`--noxla_gpu_deterministic_ops`). Keeps fail-closed `ConfigError` refusals for live retiring operators (`_live_retiring`), unqualified field solvers (`@3`, etc.), unqualified `DEVICE_CHECKS` models (`cells.model.resolved_pump_water@1`/`@2`, `cells.model.resolved_pump_replacement@1`), and `jit=False`, with zero change to CPU or `row_checks="host"` paths. Closes D336's batched `@1`/`@2`/`@3` determinism follow-up as well.
- **Pre-registered cold NVIDIA L4 qualification evidence (`gpu-l4-device-checks-qualify-2026-12-07` at `bf55274d3`, immutable snapshot `snap-bf55274d3`, `/mnt/workspaces/Cells/gpu-l4-qualify-20261207/out/qualification_verdict.json` — `FINAL VERDICT: PASSED`, zero post-registration amendments):**
  - **`G1`/`G2` (`5/5` worlds, `8 × 32` steps):** `c1_identical == true` on all `5/5` worlds (`W_GJ_13`, `W_GJ_0`, `W_T825_D`, `W_T825_S`, `W_C825_S`), `"total"` spread `0.0` on `4/5` worlds and `6.939e-18` on `W_GJ_13` (down from `0.514` in D336; bound `<= 1e-12`), worst non-total spread `4.620e-04 <= 0.1`, `0` handbacks.
  - **`G3`–`G6`:** `33/33` CUDA tests passed (`694.08 s`, `g3_gpu_tests.log`) plus batched `world_id = 3` `checked_step` planted fault refused with `WorldCheckError`; `20,000`-step `W_GJ_13` long run (`625` windows, `1,087.2 s`) had `0` refusals, `0` handbacks, worst spread `5.595e-14`, `"total"` spread `6.939e-18`, peak `29.43 MB`; scalar VRAM `29.4–103.8 MB <= 2 GiB` & batched `W = 64` VRAM `3.70 GB <= 12 GiB`; `5/5` multi-process flagged repeats `100%` byte-identical, batched parity `"total"` spread `0.0`, and diagnostic unflagged `W_GJ_13` confirmed non-deterministic (`identical = false`).
  - **`G7` (informational L4 vs quiet single-core CPU):** scalar device-mode speedups `1.50×–4.55×` (`2.31×` on `W_GJ_13`, `4.55×` on `W_T825_D`); batched `W_VEC_E825` `W=16/64` steady `19.54 / 24.55 ms/world-step`, `W_VEC_GJ` `W=16` `43.24 ms/world-step`.
- **Independent 2-round non-builder review (`/mnt/workspaces/Cells/gpu-l4-qualify-20261207/review/REVIEW.md`, Round 1 `REQUEST_CHANGES` → Round 2 **`VERDICT: APPROVE`** on `04843cb80`):**
  - Independently confirmed D308 pre-registration integrity (`bf55274d3` tag & `snap-bf55274d3` manifest) and recomputed every raw `G1`–`G7` JSON/log with `0` discrepancies; caught three pre-CUDA host-side admission gaps (conflicting `XLA_FLAGS`, fail-open `water@1`/`water@2`/`replacement@1` + dead `CompositeModel` branch, and missing `_live_retiring` check in `vector_windows`), all closed and regression-tested in `04843cb80` with Tier 3 `tests/integration/test_continuity_acceptance.py -k gpu` migrated to a qualified `resolved_pump_composite@1` cohort (`2 passed in 227.95s` cold), `27/27` cold unit/ID tests, `ruff` `0` gate errors, privacy `0/0/0/0` (no GPU re-run required since fixes strictly tightened host-side pre-CUDA guards).
- **D224 test-cost note (`+2` IDs in existing unit files, `0` new test files; folded into `tests/test_tiers.json` from cold `gpu_measured/measured.json`):**
  - `tests/unit/test_window_row_checks.py::test_gpu_guard_band_refusal_and_handback_on_cuda` (`0 s` on CPU, skipped unless `CELLS_TEST_GPU=1`; verifies L4 guard-band handback and refusal).
  - `tests/unit/test_window_row_checks_composite.py::test_gpu_composite_gj_line_and_planted_total_fault_on_cuda` (`0 s` on CPU, skipped unless `CELLS_TEST_GPU=1`; verifies L4 sparse composite GJ line parity, mixed band merge, and planted `+2 × atol` single-cell `total` fault).
- **Warm Lane B full `src/` gate (`/mnt/workspaces/Cells/gate-gpu-l4-20261207/out/gate/gate.log`):**
  - **PASS (`done = 0`, `53.6 min` total, all 10 merged files incl. folded `tests/test_tiers.json` verified bit-for-bit identical to gated snapshot `snap-m1` / top `11db43be83be`):** `preflight` 0, `ruff` 0 (`7` changed `.py` files), IDs `12,002 → 12,004` (`+2`, `0` missing), pre-lock `10/10` (`1,501 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `219 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`517` ran + `10` reused, `1,245 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `248 s`, cold `0`), privacy scan `0/0/0/0`. Pre-registration tag `gpu-l4-device-checks-qualify-2026-12-07` pushed alongside `main`.

## D483: `visualizer` `d4be55668` merged — charts workbench, body models, path trails, slow playback, spatial replay v2 proposals (`622bfd90e`)

2026-12-07.

- **Merged `visualizer` (`d4be55668` → `622bfd90e`, 61 files strictly under `visualizer/`, 0 changes under `src/cells/` or `visualizer/schema/SPATIAL_REPLAY.md`; contract remains at revision `1.6`):**
  - **Viewer capabilities:** two slower playback speeds (`1/10` and `1/100` of true speed in `src/replay/player.js`), on-demand multi-chart workbench under one cursor (`src/charts/`, `src/spatial/series.js`, `src/lenses/spatial_workbench*.js`, `tools/chart_replay.mjs`: `line`/`strip`/`rows`/`pair`, long-series pixel-column min/max, SVG/PNG/CSV export, `charts` URL parameter), body models (`src/bodies/`, `src/lenses/spatial_body.js`: species models driven by recorded pose & turning-part phase, illustration vs recorded geometry toggle, `body` parameter), unthinned trajectory trails (`src/spatial/places.js`, `src/lenses/spatial_path.js`, `path` parameter), deterministic origin press check (`tools/check_origin.mjs`), and three synthetic fixtures (`moving-rod`, `schematic-mounts`, `tools/make_chart_fixture.py`).
  - **Spatial Replay v2 design documents (`visualizer/docs/spatial_replay_v2/`):** `NEXT_REVISION.md`, `FIELDS.md`, `POPULATIONS.md`, `COMPARISONS.md`, `PRESENTATION.md`, `FOR_THE_LEAD.md`, and `BODY_MODELS.md` with lead rulings recorded.
  - **Viewer-side checks:** `tools/check_all.mjs` `120/120` scenarios (`2,934` checks, GPU browsers), `npm test` `1,032` (`1,026` pass / `0` fail / `6` skipped), privacy scan `0/0/0/0`.
- **Warm Lane B non-`src/` gate (`/mnt/workspaces/Cells/gate-visualizer-d4be55668-20261207/out/gate/gate.log`):**
  - **PASS (`done = 0`, `20.9 min` total, merged tree `cd4360fc4dae` verified bit-for-bit identical to gated top `d0a72808e9ba`):** `preflight` 0, IDs `12,006 → 12,006` (`0` changes, `0` missing), pre-lock `7/7` guards (`137 s`, cold `0`), full warm Tiers 1+2 **`527/527` `0 changed`** (`520` ran + `7` reused, `1,115 s`, cold `0`), privacy scan `0/0/0/0`.

## D484: Spatial Replay v2 revision `1.7` contract, recorder `0.3.0`, and validator hardening landed (`076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`)

2026-12-08.

- **Merged `spatial-replay-recorder-030-v2` (`ff89a21e0` → `076fda0bb`, 4 files strictly under `src/cells/records/` and `tests/unit/test_spatial_replay_recorder.py`; zero engine/JAX/`visualizer/` imports, `SCHEMA_VERSION == "2.0.0"`, all `@2` formats preserved):**
  - **Contract revision `1.7` promotion (`spatial_replay_contract.py`, `spatial_replay_validate.py`):** promotes all five additive revision `1.7` capabilities (`sheet_geometry@1`, `surface_quantity@1`, `shape_forms@1`, `quantity_members@1`, `junctions@1`; 16 capabilities total, `RESERVED_CAPABILITIES = ()`) and adds 4 validator codes (`surface.faces`, `surface.vertices`, `surface.entities`, `junction.ends`; 91 total), keeping `camera_presets` / `camera_presets@1` unpromoted and refused.
  - **Recorder `0.3.0` (`spatial_replay.py`):** writes static and moving surfaces (`sheet_geometry@1`, `surface_quantity@1`), 6 declared shape forms + `see_through` (`shape_forms@1`), multi-member quantities (`quantity_members@1`), and junction relationships/signed quantities/segments (`junctions@1`), with automatic capability inference and exact byte-for-byte additive parity against `0.2.0` on entity and curve packages (only `"0.2.0" → "0.3.0"` in manifest/evidence).
  - **Untrusted-input validator hardening (`ff89a21e0`, caught by Round 1 independent review):** fixes three reproducible crashes in `spatial_replay_validate.py` (`check_unit_rows` `count == 0` guard preventing `ZeroDivisionError` on `[T, 0, 4]` `material_frames`; `check_tracks` domain-track `places == 0` and `validity.shape[1] != places` guard preventing `IndexError` & silent misalignment on categorical surface/curve quantities; `len(ids) != 1` guard before `sampled.append` preventing `IndexError` in `check_lives` on multi-entity domain tracks with `validity`).
  - **Versioning ruling recorded for Spatial Replay v2:** additive revision `1.7` keeps `@2` + `"schema_version": "2.0.0"`; breaking revision `2.0` will advance all five document formats (`experiment_package`, `run_view`, `source_arrays`, `visualizer.replay`, `presentation`) to `@3` + `"schema_version": "3.0.0"`.
- **Independent 2-round non-builder review (`/mnt/workspaces/Cells/recorder-030-review-20261207/REVIEW.md`, Round 1 `REQUEST_CHANGES` on `9c613d7e2` → Round 2 **`VERDICT: APPROVE`** on `ff89a21e0`):**
  - Round 1 ran 127 structured adversarial probes + 28,568 JSON type-mutation fuzzer cases and caught B1–B3; Round 2 independently verified all 3 fixes across 43 targeted adversarial probes (0 crashes, 0 false passes), `29/29` cold tests, `test_no_old_spelling_is_left_in_scope`, `ruff --select E9,F,B023` `0`, and privacy `0/0/0/0`.
- **D224 test-cost note (`+10` added / `-5` retired revision-1.6 refusal IDs in `tests/unit/test_spatial_replay_recorder.py`, `0` new test files):**
  - Whole file (`26` tests, `0` compiled worlds, host-only stdlib + NumPy) runs in `~2.3 s` (`test_spatial_replay_recorder.py` + `test_spatial_replay_m0.py`: `29` tests, `~10.0 s`).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-recorder-030-20261208/out/gate/gate.log`):**
  - **PASS (`done = 0`, `26.1 min` total, merged tree `c40e5962f6ac` verified bit-for-bit identical to gated top `e500dd6dc829`):** `preflight` 0, `ruff` 0 (`4` changed `.py` files), IDs `12,006 → 12,011` (`+10` / `-5` declared `removed_ok`, `0` missing), pre-lock `8/8` (`103 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `155 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,132 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `175 s`, cold `0`), privacy scan `0/0/0/0`. Tag `spatial-replay-recorder-0.3.0-landed-2026-12-08` pushed alongside `main`.

## D485: FR-80 buffered held-bath equilibrium thermodynamics landed (`c7e972850`, tag `fr80-buffered-held-bath-landed-2026-12-08`)

2026-12-08.

- **Merged `fr80-buffered-held-bath` (`9647a7764` → `c7e972850`, 12 files: `docs/BUFFERED_HELD_BATH_DESIGN.md`, `src/cells/models/inner_laws.py`, `src/cells/kinds/proton_buffer.py`, `src/cells/models/surface_pump_v3.py`, `src/cells/models/surface_tissue.py`, `src/cells/models/surface_pump_checks.py`, `src/cells/models/surface_pump.py`, `src/cells/registry/species_registry.py`, `src/cells/operators/bath_schedule.py`, `src/cells/definitions/projective_spec.py`, `tests/unit/test_proton_buffer_kind.py`, `tests/unit/test_rapid_binding_parse.py`; `0` new test files):**
  - **Envelope-theorem buffered held-bath pricing:** lifts the held-bath refusal on both `cells.kind.rapid_proton_buffer@1` and general `cells.binding.rapid_binding@1` (`InnerStructure.buffered_held_baths: bool = False`, static layout fields `reservoir_free_mask` and `reservoir_free_concentration_mM` carrying exact 53-bit host equilibrium free concentrations for buffered held-bath rows), pricing held-bath supply work across `imex_step`, host `balances`, device `tissue_balances`, and `ledger_magnitudes` at $\mu_s^{\text{free}}$ while masking held-bath `stored_pJ` to exact `0.0` (avoiding $O(V_b \varepsilon)$ drift even at $V_b = 10^9\text{ pL}$). Preserves exact D148 static-absence (`0` jaxpr diffs) on all worlds without buffered held baths.
  - **Fail-closed boundaries:** refuses `cells.operator.scheduled_bath_composition@1` targeting any buffered held bath (while admitting it on separate unbuffered held baths in multi-bath worlds), refuses `cells.operator.scheduled_membrane_trafficking@1` carriers naming stage-read rows, and refuses `execution.projective`, `structure=None`, and non-`cells.kind.rapid_proton_buffer@1` stage-read kinds on held baths.
- **Independent non-builder review (`/mnt/workspaces/Cells/fr80-review-20261208/REVIEW.md`, Round 1 **`VERDICT: APPROVE`** on `9647a7764`):**
  - Independently verified the envelope-theorem finite-difference identity across v1 2-buffer with nonzero $\mu^\circ$ (`4.8e-11`), general S3 multi-ligand (`<= 2.2e-11`), S4 C5 release (`<= 3.8e-10`), and S7 mixed-sign release (`<= 2.4e-9`); verified full mover/solver coverage (`forms_faces`, `passive_routes@1`, `ph_condition@1`, active channels, Na/K & Ca pumps, `ion_rotary_step@1` + `ion_rotary_serial@1` + `trapezoid_nonnegative@1` + `local_species_reactions@1`, `Euler`/`ARS(2,2,2)`/`N2` + X2, `vector_windows` `SharedLeaf` & axis-0 batched, on-disk restart), exact `0`-diff jaxprs (`33/33`), `150/150` cold tests (+ 1 CUDA skip), `library_pages --check` 0, `test_species_sum_sites.py` 3/3, `ruff` 0, and privacy `0/0/0/0`.
- **D224 test-cost note (`+5` added / `-2` retired held-bath refusal IDs across `tests/unit/test_proton_buffer_kind.py` [tier 3] and `tests/unit/test_rapid_binding_parse.py` [tier 1], `0` new test files):**
  - `test_rapid_binding_parse.py`: `+1/-1` parse-only (`~0.1 s`, 0 compiled worlds).
  - `test_proton_buffer_kind.py` (tier 3): `+4/-1` tests (`~204 s` total for both files combined, verifying unbuffered free-H⁺ reference parity to `1.3e-13`, planted `227.5 mV` total-H pricing failure, coupled buffered-bath + buffered-cell + rotors + trapezoid + reactions + `dt/2` + restart + device checks, general monoprotic & multi-ligand S3, and fail-closed boundaries).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-fr80-20261208/out/gate/gate.log`):**
  - **PASS (`done = 0`, `27.4 min` total, merged tree `c8ee8fda3e7b` verified bit-for-bit identical to gated top `5fab3f3f5c88`):** `preflight` 0, `ruff` 0 (`11` changed `.py` files), IDs `12,011 → 12,014` (`+5/-2` declared `removed_ok`, `0` missing), pre-lock `8/8` (`119 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `182 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,190 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `159 s`, cold `0`), privacy scan `0/0/0/0`. Tag `fr80-buffered-held-bath-landed-2026-12-08` pushed alongside `main`.

## D486: FR-81 qualified rotor composition with scheduled bath and liquid routing landed (`12d0da14b`, tag `fr81-rotor-exchange-composition-landed-2026-12-08`)

2026-12-08.

- **Merged `fr81-rotor-exchange-composition` (`e958a6ec8` → `12d0da14b`, 8 files: `docs/ROTOR_EXCHANGE_COMPOSITION_DESIGN.md`, `src/cells/models/pump_composite.py`, `src/cells/registry/species_registry.py`, `tests/unit/test_bath_schedule_runs.py`, `tests/unit/test_cycle_kind.py`, `tests/unit/test_liquid_routing_runs.py`, `tests/unit/test_rotary_load_restart.py`, `tests/unit/test_rotary_load_runs.py`; `0` new test files):**
  - **Host-side composite admission (`pump_composite.ROTOR_ADMITTED`, `pump_composite.rotor_errors`, `species_registry.check_stage_read_rows`):** admits `cells.operator.scheduled_bath_composition@1` and `cells.operator.liquid_routing@1` beside declared rotors (`cells.cycle.ion_rotary_step@1`, `cells.cycle.ion_rotary_serial@1`, uncoupled and FR-78 SPD coupled, with or without FR-71 rapid proton buffers & passive closed reactions, FR-72 `cells.heat.trapezoid_nonnegative@1`, and FR-50 one-way records) inside `cells.model.pump_composite@1` while keeping all other composite operators refused by name and refusing `liquid_routing@1` at routed outside nodes where a stage read holds a neutral (valence 0) row (and retaining FR-80's refusal of `scheduled_bath_composition@1` targeting buffered held baths). Zero inner-step kernel, layout field, or JAX program changes on existing qualified worlds (D148 static-absence).
- **Independent non-builder review (`/mnt/workspaces/Cells/fr81-review-20261208/REVIEW.md`, Round 1 **`VERDICT: APPROVE`** on `e958a6ec8`):**
  - Independently verified step-boundary views across bath switches and partial washes (`trapezoid_nonnegative@1` never mixing pre-/post-event bath views, exact `bath_dose`/`bath_dose_free_energy`/`bath_neutrality`/`reservoir_work` reconciliation, exact `routing_material`/`routing_volume`/`routing_ions` closure, exact `rotor_energy` and `rotor_turns` closure, 1-to-1 host & device ledger alignment across 12+ base/kind/operator ledgers, coupled FR-78 SPD shafts + FR-71 buffers + FR-72 trapezoid + FR-50 + `dt/2` + restart + X2, `0`-diff D148 jaxprs, all fail-closed refusals), `ruff` 0, and privacy `0/0/0/0`.
- **D224 test-cost note (`+5` IDs balanced across 4 existing unit files reusing compiled `device_run` windows, `0` new test files; all measured cold on 1 core):**
  - `tests/unit/test_rotary_load_runs.py` (Tier 2): `+2` IDs (`93.5 s` cold single-core whole file).
  - `tests/unit/test_bath_schedule_runs.py` (Tier 2): `+1` ID (`114.2 s` cold single-core whole file).
  - `tests/unit/test_liquid_routing_runs.py` (Tier 2): `+1` ID (`82.8 s` cold single-core whole file).
  - `tests/unit/test_rotary_load_restart.py` (Tier 3): `+1` ID (X2 step-doubled energy check, `151.4 s` cold single-core whole file).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/stack-fr79-fr81-fr82-20261208/out/restack/restack/gate/gate.log`):**
  - **PASS (`done = 0`, `23.9 min` total, merged tree `ef2469bf01fc` verified bit-for-bit identical to gated top `daecbbbb0d85`):** `preflight` 0, `ruff` 0 (`7` changed `.py` files), IDs `12,014 → 12,019` (`+5` additions only, `0` missing), pre-lock `11/11` (`194 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `102 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`516` ran + `11` reused, `987 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `151 s`, cold `0`), privacy scan `0/0/0/0`. Tag `fr81-rotor-exchange-composition-landed-2026-12-08` pushed alongside `main`.

## D487: `visualizer` `d1be41e8b` merged — Spatial Replay v2 revision `1.7` viewer, B1–B3 breach rows, Engine map refresh (`65f08d4cf`)

2026-12-08.

- **Merged `origin/visualizer` (`d1be41e8b` → `65f08d4cf`, 83 files strictly under `visualizer/`, 0 changes outside `visualizer/`):**
  - **Spatial Replay v2 revision `1.7` viewer side (paired with D484 `076fda0bb` / `spatial-replay-recorder-0.3.0-landed-2026-12-08`):** updates the JS reader, validator, packager, schemas, fixtures, and scene views (`spatial_surface.js`, `spatial_junctions.js`, `spatial_kinds.js`, `spatial_edges.js`) for surfaces, face/vertex quantities, quantity members, junctions, six shape forms, and `see_through`; removes camera presets; updates `visualizer/schema/SPATIAL_REPLAY.md` status line to revision `1.7` naming D484, `076fda0bb`, and tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`.
  - **Cross-validator parity (B1–B3):** adds 8 breach rows shared by both Python and JS validators (`visualizer/tests/spatial_replay.test.mjs`) holding B1–B3 together; sweeps of `52,208` and `2,046` broken packages produced zero verdict differences.
  - **Engine map, Laws library, cards & charts refresh:** refreshes declarations/map/cards through `c7765550a` (D479–D482: 70 laws incl. `cells.cycle.ion_rotary_serial@1`, FR-77 scheduled bath range, D482 GPU scope in words, Lean at `145` claims); records second set of lead rulings in `BODY_MODELS.md`, `PRESENTATION.md` (`cells.presentation@3`), `NEXT_REVISION.md`, and `FOR_THE_LEAD.md`; brings charts level with answer 22 (exact pair count, unjoined samples-only tracks, explicit population track entity, no scale-setting hints, quantity members charted).
  - **Viewer-side checks:** `tools/check_all.mjs` `120/120` scenarios (`2,986` checks, GPU browsers), `npm test` `1,055` (`1,049` pass / `0` fail / `6` skipped), privacy scan `0/0/0/0`.
- **Lead rulings recorded on the 4 viewer questions:**
  1. Engine map keeps `"GPU-native execution"` and vector windows at `"landed"` with D482's qualified scope in words (broader parts remain wider than D482's scope).
  2. Agreed to align Python validator's oversized-curve-array check in `src/cells/records/spatial_replay_validate.py` (`FOR_THE_LEAD.md` 1.7 Q5) in the next `src/cells/records/` pass.
  3. Approved JS validator rule 15 omission of redundant `track.array` when segment times themselves cannot be read (package remains refused by its time error, matching Python validator).
  4. Refuse float taxon literals such as `83333.0` in the Python recorder while accepting whole-number values in JSON/JS reader validation.
- **Warm Lane A non-`src/` gate (`/mnt/workspaces/Cells/gate-visualizer-d1be41e8b-20261208/out/gate/gate.log`):**
  - **PASS (`done = 0`, `18.8 min` total, merged tree `1cd62af94bc7` verified bit-for-bit identical to gated top `ab05e7853547`):** `preflight` 0, IDs `12,019 → 12,019` (`0` changes, `0` missing), pre-lock `7/7` guards (`105 s`, cold `0`), full warm Tiers 1+2 **`527/527` `0 changed`** (`520` ran + `7` reused, `1,025 s`, cold `0`), privacy scan `0/0/0/0`.

## D488: FR-79 (`f8570d48e`), FR-82 (`eaaa5be6e`), and FR-68 (`e730ade68`) landed via 3-head Lane A full `src/` stack gate

2026-12-08.

- **Head 1 — FR-79 fast exact initial-state schedule validation (`fr79-fast-schedule-prep` `488ae1b5d` → `f8570d48e`, tag `fr79-fast-schedule-prep-landed-2026-12-08`, 15 files, `0` new test files, `+2` IDs in `tests/unit/test_kind_schedules.py`):**
  - Replaces the per-row Python/JAX initial-state schedule check loops across `surface_pump_v3`, `surface_pump_v2`, `surface_kinetic`, `pump_composite`, and `overdamped_rotor` with exact vectorized NumPy host validation (`~723×` speedup measured at `33,307` schedule rows) while preserving identical admission/refusal decisions and exact D148 static-absence (`0`-diff jaxprs on all 22 audited worlds), registering 13 audited non-species `entity_sum` sites in `tests/species_sum_entity_sums.json`.
  - Independent 3-round non-builder review (`/mnt/workspaces/Cells/fr79-review-20261208/REVIEW.md`: Round 1 caught `LinAlgError`, `0`-d vs `(1,)` signature collision, and unkeyed `membrane_process` cache aliasing → Round 2 & Round 3 A7 **`VERDICT: APPROVE`** on `488ae1b5d`, `22/22` `0`-diff jaxprs, `524 + 133` cold tests, `test_species_sum_sites.py` `3/3`).
- **Head 2 — FR-82 integer `Affine` stoichiometry counts and four general bioenergetic cycle laws (`fr82-bioenergetic-cycles` `01c9074a1` → `eaaa5be6e`, tag `fr82-bioenergetic-cycles-landed-2026-12-08`, 24 files, `0` new test files, `+4` IDs in `tests/unit/test_cycle_kind.py`):**
  - Generalizes `CycleLaw` stoichiometry parameters to validated exact integer `Affine` expressions (`laws.resolve_count`), and registers four general Frame-B reversible bioenergetic membrane cycle laws with library pages (`docs/library/cells/laws/`): `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1` (configurable `H⁺/ATP`, `stage_term` + `material_term`), `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1` (`0 H⁺/e⁻`, `material_term`), `cells.cycle.quinol_oxygen_proton_cycle@1` (configurable `H⁺/e⁻` and O₂ affinity, `stage_term` + `material_term`), and `cells.cycle.pep_sugar_phosphotransferase@1` (electroneutral group translocation, `material_term`), updating expected law declarations in `test_law_registry.py` and `test_cell_owned_compartments.py`.
  - Independent 3-round non-builder review (`/mnt/workspaces/Cells/fr82-review-20261208/REVIEW.md`: Round 1 caught prose & exact-int `resolve_count` → Round 2 & Round 3 **`VERDICT: APPROVE`** on `01c9074a1`, `297 + 277` cold tests, `library_pages --check` `0`, `0`-diff D148 jaxprs).
- **Head 3 — FR-68 standard-potential provenance, reference conditions, and exact rational loop-closure audit (`fr68-thermodynamic-consistency` `602e2d92a` → `e730ade68`, tag `fr68-thermodynamic-consistency-landed-2026-12-08`, 5 files, `0` new test files, `+5` IDs in `tests/unit/test_species_registry_forms.py`):**
  - Adds pure-host (zero JAX imports) `src/cells/registry/thermodynamic_consistency.py`, `species_registry` provenance/condition/citation/transform declarations (`CitedReaction`, `ConditionTransform`, two-form `B[+H]` support), exact rational RREF nullspace Hess-law & Wegscheider loop-closure checks (`rational_nullspace`, `audit_reaction_network`, `audit_spec`), and `python -m cells audit-thermodynamics` CLI.
  - Independent 2-round non-builder review (`/mnt/workspaces/Cells/fr68-review-20261208/REVIEW.md`: Round 1 caught F1–F10 → Round 2 **`VERDICT: APPROVE`** on `602e2d92a`, `10/10` findings verified closed, `145` cold tests in `44.21 s`, `5/5` D148 `0`-diff jaxprs, `library_pages --check` `0`).
- **D224 test-cost note (`+11` IDs across 3 existing unit files, `0` new test files, `0` removed IDs):**
  - `tests/unit/test_kind_schedules.py` (Tier 1): `+2` IDs (host-only, `< 10 s`).
  - `tests/unit/test_cycle_kind.py` (Tier 2): `+4` IDs (whole changed suite within `120.6 s` pre-lock budget).
  - `tests/unit/test_species_registry_forms.py` (Tier 1): `+5` IDs (host-only, `0` JAX imports, whole file `~9.7 s`).
- **Warm Lane A 3-head full `src/` stack gate (`/mnt/workspaces/Cells/stack-fr79-fr82-fr68-20261208/out/gate/gate.log`):**
  - **PASS (`done = 0`, `25.0 min` total, all 3 merge trees `55dc59978815`, `7b2e9541fb4e`, and `b25e40f45e68` verified bit-for-bit identical to gated trial snapshots `M1`–`M3` / top `9b4702c7ca9f`):** `preflight` 0, IDs `12,019 → 12,030` (`+11` additions only, `0` missing), pre-lock `12/12` (`232 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `137 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`515` ran + `12` reused, `982 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `151 s`, cold `0`), privacy scan `0/0/0/0`. Tags `fr79-fast-schedule-prep-landed-2026-12-08`, `fr82-bioenergetic-cycles-landed-2026-12-08`, and `fr68-thermodynamic-consistency-landed-2026-12-08` pushed alongside `main`.

## D489: FR-83 scheduled buffered held-bath thermodynamics landed (`068dbebb5`, tag `fr83-scheduled-buffered-bath-landed-2026-12-08`)

2026-12-08.

- **Merged `fr83-scheduled-buffered-bath` (`54623c0f2` → `068dbebb5`, 10 files: `docs/SCHEDULED_BUFFERED_BATH_DESIGN.md`, `docs/ROTOR_EXCHANGE_COMPOSITION_DESIGN.md`, `src/cells/definitions/pump_composite_spec.py`, `src/cells/kinds/proton_buffer.py`, `src/cells/laws/reactions/rapid_proton_buffer.py`, `src/cells/models/pump_composite.py`, `src/cells/operators/bath_schedule.py`, `src/cells/registry/species_registry.py`, `tests/unit/test_bath_schedule.py`, `tests/unit/test_proton_buffer_kind.py`; `0` new test files):**
  - **Exact scheduled buffered held-bath thermodynamics (`BufferedScheduledBathComposition` / `BUFFERED_OPERATOR`):** lifts FR-80's refusal of `cells.operator.scheduled_bath_composition@1` on `cells.kind.rapid_proton_buffer@1` (both v1 and general `cells.binding.rapid_binding@1`) held baths via precomputed 53-bit host equilibrium free concentrations (`proton_buffer.evaluate_held_bath_targets`) and cancellation-free change-scale speciation energy (`rapid_proton_buffer.speciation_change_pJ`), booking exact $\Delta F_{\text{dose}} = \Delta F_{\text{ideal}} + \Delta S_c$ (even at $V_b = 10^9\text{ pL}$ and across changing binder totals / weak-acid `HA` titrations), updating live `reservoir_free_concentration_mM` on `(bath_scheduled & reservoir_free_mask)`, and reconciling `reservoir_work` using equilibrium free concentration ratios. Static dispatch leaves all worlds without scheduled buffered held baths bit-for-bit identical (D148 static-absence).
  - **Fail-closed admission boundary:** unbuffered-solute steps on a buffered held bath follow standard `_check_standard_step` rules ($\Delta S_c = 0$); closure-changing steps require `cells.kind.rapid_proton_buffer@1`, CPU backend, `ARS(2,2,2)` at `dt <= 1 ms`, face-free bath topology, unconditional refusal of any inward rectifier facing the bath (`bath_has_inward_rectifier`), per-cell passive $\sum PA/V \le 1.0\text{ s}^{-1}$, and step bounds within `BUFFERED_FACE_FREE_MEASURED_POINTS`. Composes cleanly with FR-81 declared rotors (`ion_rotary_step@1` + `ion_rotary_serial@1` + `trapezoid_nonnegative@1` + buffered cells + passive closed `local_species_reactions@1`), `vector_windows` (`SharedLeaf`), `run_batch`, `row_checks="device"`, and X2.
- **Independent 2-round non-builder review (`/mnt/workspaces/Cells/fr83-review-20261208/REVIEW.md`, Round 1 `CHANGES REQUESTED` on `c2c73707e` → Round 2 **`VERDICT: APPROVE`** on `54623c0f2`):**
  - Round 1 caught blocking A7 AST guard F1 (resolved by moving `speciation_change_pJ` to `src/cells/laws/reactions/rapid_proton_buffer.py`; `test_species_sum_sites.py` `3/3`), minor F2 (unconditional `bath_has_inward_rectifier`), F3 (FR-81 merge sync + coupled rotor sub-check + design docs), and F4 (`view()` inline note). Round 2 independently verified 64-pt Gauss–Legendre reversible work closure (`0.0` to `3.89e-16` relative across v1 $B=2$, $V_b=10^9\text{ pL}$, S3 multi-ligand, and S4 release), `1.4e-13` match vs piecewise unbuffered `@3` reference, `4.00×` $O(dt^2)$ RK4 convergence, `vector_windows` & `run_batch`, 32 fail-closed probes, `7/7` `0`-diff D148 worlds (incl. FR-81 rotor world), `ruff` `0`, `library_pages --check` `0`, and privacy `0/0/0/0`.
- **D224 test-cost note (`+4` IDs across 2 existing unit files, `0` new test files, `0` removed IDs):**
  - `tests/unit/test_bath_schedule.py` (Tier 1): `+2` IDs (host-only NumPy/parse/refusal, `4.69 s` whole file cold).
  - `tests/unit/test_proton_buffer_kind.py` (Tier 3): `+2` IDs (compiled ODE, quadrature, X2, restart, `rapid_binding@1`, and FR-81 rotor sub-check; `75.8 s` & `149.9 s`).
- **Warm Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-fr83-20261208/out/gate/gate.log`):**
  - **PASS (`done = 0`, `26.9 min` total, merged tree `b4c46e7ba401` verified bit-for-bit identical to gated top `2cc9d0646d3a`):** `preflight` 0, `ruff` 0 (`8` changed `.py` files), IDs `12,030 → 12,034` (`+4` additions only, `0` missing), pre-lock `8/8` (`115 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `138 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,207 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `152 s`, cold `0`), privacy scan `0/0/0/0`. Tag `fr83-scheduled-buffered-bath-landed-2026-12-08` pushed alongside `main`.

## D490: FR-85 (`c2ebd3258`, tag `fr85-scheduled-rotor-controls-landed-2026-12-08`) and Docs & Validator Alignment (`215458355`) landed via 2-head Lane A full `src/` restack gate

2026-12-08.

- **Head 1 — FR-85 piecewise-constant scheduled rotor direction/gear, scalar drag, and coupled SPD viscous resistance (`fr85-scheduled-rotor-controls` `135920923` → `c2ebd3258`, 8 files: `docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md`, `docs/library/cells/kinds/kind.transporter@1.md`, `src/cells/laws/mechanics/overdamped_rotor.py`, `src/cells/kinds/transporter.py`, `src/cells/definitions/surface_pump_v3_spec.py`, `tests/unit/test_cycle_kind.py`, `tests/unit/test_kind_schedules.py`, `tests/unit/test_rotary_load_restart.py`; `0` new test files):**
  - **Opt-in piecewise-constant step-start schedules (`ScheduledRotorEntry`, zero D148 impact on static/uncoupled/FR-78 worlds):** adds optional `direction` ($\gamma_i \in \{+1, -1\}$ strict int) and `drag` (positive scalar viscous resistance on uncoupled rotors) to `experiment["rotor_controls"]`, and optional `experiment["rotor_coupling_controls"]` (piecewise-constant symmetric positive-definite $g \times g$ viscous resistance matrices, strict `eigvalsh` + Cholesky SPD validation at parse time, batched host Cholesky assembly compatible with FR-79).
  - **Exact motor-frame involution (`overdamped_rotor.motor_frame_load`):** maps $R_{\text{motor}} = \Gamma R_{\text{phys}} \Gamma$ and $\boldsymbol{\tau}^{\text{motor}}_{\text{ext}} = \Gamma \boldsymbol{\tau}^{\text{phys}}_{\text{ext}}$ ($\Gamma = \mathrm{diag}(\gamma_i)$), reversing physical velocity $\omega^{\text{phys}}_i = \gamma_i \omega^{\text{motor}}_i$ while keeping the coupled ion cycle running forward down its electrochemical gradient (inward flux, zero applied torque $\implies W_{\text{ext}} \equiv 0$, exact $\boldsymbol{\omega}^T R \boldsymbol{\omega}$ closure, exact geared `rotor_turns` integral, zero edge impulse across switches, exact pre/post-edge isolation for FR-72 `trapezoid_nonnegative@1`). Composes with `N2`+`X2`, `row_checks="device"`, FR-71 buffers & reactions, FR-81 `scheduled_bath_composition@1` & `liquid_routing@1`, `to_dict()` round-trip, and `branch_checkpoint`.
  - **Independent 2-round non-builder review (`/mnt/workspaces/Cells/fr85-review-20261208/REVIEW.md`, Round 1 `CHANGES REQUESTED` on `739ce160d` → Round 2 **`VERDICT: APPROVE`** on `135920923`):** caught and verified closed F1 (sorted global rotor order before Cholesky), F2 (canonical `Schedule` series order for `to_dict()`/`branch_checkpoint`), F3 (relative `eigvalsh` guard refusing float64 rank-1 singular PSD matrices), F4 (block-diagonality on `rotor_resistance_chol_ctrl`), and F5 (0-ulp `per="Hz"` division); `13/13` adversarial audit, `47/47` fail-closed probes, `28/28` `0`-diff D148 jaxprs, `3/3` A7 guard, `102.9 s` cold 1-core `test_cycle_kind.py`, `ruff` `0`, `library_pages` `0`, privacy `0/0/0/0`.
- **Head 2 — Docs & Spatial Replay Validator Alignment (`cleanup-docs-validator-20261208` `4a1761d18` → `215458355`, 12 files, `0` new test files, `0` added/removed IDs):**
  - Aligns `src/cells/records/spatial_replay_validate.py` with the JS validator on oversized domain-track/curve arrays (viewer D487 Q2 / `FOR_THE_LEAD.md` 1.7 Q5: `0` diffs across `1,201` mutated play packages and `31/31` Node `spatial_replay.test.mjs`), enforces strict positive integer `taxon` in `src/cells/records/spatial_replay.py` (refusing float literals like `83333.0`, viewer D487 Q4), updates `src/cells/laws/cycles/forms.py` docstring (5 kinetic forms incl. `serial_loaded`) & closes its lone `ruff B023` advisory (`0`-diff D148 jaxpr), adds missing library page `docs/library/cells/laws/cycle.ion_rotary_serial@1.md` (`0 findings over 20 pages`), and reconciles `docs/ARCHITECTURE.md`, `docs/WINDOW_DEVICE_CHECKS_DESIGN.md` §9.2, `docs/BATH_SCHEDULE_DESIGN.md` §8.1, `docs/COUPLED_ROTARY_LOAD_DESIGN.md`, and `docs/CURRENT_PLAN.md`.
- **D224 test-cost note (`+4` IDs across 3 existing unit files, `0` new test files, `0` removed IDs):**
  - `tests/unit/test_kind_schedules.py` (Tier 1): `+1` ID (host FR-79+FR-85 16-fault parity, `< 5 s`).
  - `tests/unit/test_cycle_kind.py` (Tier 2): `+1` ID (host unit/refusal/balance, `102.9 s` cold 1-core whole file).
  - `tests/unit/test_rotary_load_restart.py` (Tier 3): `+2` IDs (compiled 5-shaft reversal + SPD resistance + `N2`+`X2` + FR-81 composition + restart; `222 s` & `345 s` cold 1-core).
- **Warm Lane A 2-head full `src/` restack gate (`/mnt/workspaces/Cells/stack-fr85-fr84-cleanup-20261208/out/restack/gate/gate.log`):**
  - **PASS (`done = 0`, `23.8 min` total, both merge trees `d0212a3849fc` and `2da927f18ff2` verified bit-for-bit identical to gated trial snapshots `M1`–`M2` / top `5c0ad9a03e44`):** `preflight` 0, `ruff` 0 (`10` changed `.py` files), IDs `12,034 → 12,038` (`+4` additions only, `0` missing), pre-lock `10/10` (`178 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `105 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`517` ran + `10` reused, `998 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `149 s`, cold `0`), privacy scan `0/0/0/0`. Tag `fr85-scheduled-rotor-controls-landed-2026-12-08` pushed alongside `main`.

## D491: `visualizer` `96e1ce174` (`ce2e02d62`) and FR-84 Phase 1 (`2730fb2f3`, tag `fr84-moving-field-phase1-landed-2026-12-09`) landed via 2-head Lane A full `src/` stack gate

2026-12-09.

- **Head 1 — `visualizer` `96e1ce174` (`96e1ce174` → `ce2e02d62`, 18 files strictly under `visualizer/`, 0 changes outside `visualizer/`):**
  - Refreshes the Engine map, Laws library, declarations, and cards through `be5d76b46` (D484–D489: Spatial Replay rev `1.7`, FR-68, FR-79–FR-83), brings Laws card exact integer affine wording and rotary-law descriptions into alignment, and records the D487 lead rulings in `visualizer/docs/spatial_replay_v2/FOR_THE_LEAD.md`, `BODY_MODELS.md`, and `PRESENTATION.md`. Privacy scan `0/0/0/0`.
- **Head 2 — FR-84 Phase 1 conservative moving-cell ↔ 3D continuum field exchange (`fr84-moving-field-phase1` `93d5e3211` → `2730fb2f3`, 13 files: `docs/MOVING_FIELD_EXCHANGE_DESIGN.md`, `docs/PUMP_COMPOSITE.md`, `src/cells/numerics/continuum_grid.py`, `src/cells/operators/continuum_field_exchange.py`, `src/cells/operators/liquid_routing.py`, `src/cells/models/pump_composite.py`, `validation/regions/readouts.py`, `validation/tissue/composition_matrix.py`, `tests/species_sum_entity_sums.json`, `tests/unit/test_species_exchange.py`, `tests/unit/test_exchange_current_area_runs.py`, `tests/unit/test_species_reactions_view.py`, `tests/unit/test_species_registry_movers.py`; `0` new test files):**
  - **3D continuum diffusion & exact finite-amplitude stencil exchange (`src/cells/numerics/continuum_grid.py`):** pure NumPy/JAX `float64` uniform 3D Cartesian Strang-split ADI Crank–Nicolson solver (`periodic`, `neumann`, and face-centered `dirichlet` with exact boundary work $W_{\text{grid,bc}}$ and `MAX_DIFFUSION_SUBSTEPS = 32`, exact discrete mass conservation, positivity, and non-negative $Q_{\text{grid,diff}} \ge 0$), normalized conservative footprints (`trilinear`, `nearest`, `gaussian_3x3x3`), and exact Theorem 3 finite-amplitude uptake (concentration-weighted debit, $N'_m > 0$ unconditionally) & secretion (volume-weighted credit, cancellation-free tiny-$\eta$ factorization `< 3.1e-16` rel vs 80-digit `Decimal` down to $\eta = 10^{-16}$) stencil exchange with non-negative $Q_{\text{stencil}} \ge 0$.
  - **Coupled Finite-Extracellular-Node Staging (`cells.operator.continuum_field_exchange@1`):** binds each continuum port $p$ 1-to-1 to a live finite `@3` extracellular staging node (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$), eliminating start-of-interval $O(\Delta t_{\text{exch}})$ held-pricing depletion drift (`~9e-17–4.7e-16 pJ` residual even at deep depletion $c/c_0 \sim 10^{-6}$, `0.0 fmol` zero-uptake periodic-seam drift, zero `@3` kernel edits), with `EVENT = True`, `SPLIT = True`, `ROW_MOVES = "conversion"`, `VIEW_FIELDS = ()`, `ENTITY_WRITES = {"extracellular_amount_increment": ("field_restage_delta_fmol",)}`, `sole_rows`, `WORK_FIELDS`/`HEAT_FIELDS`, `view_events`, R3 `QUANTITIES["port_concentration_mM"]`, all 6 independent raw-voxel audit fields (`< 1e-14` rel reconstruction catching maintained-bath substitutions), exact mid-interval & boundary telescoping ledgers, `row_checks="device"` parity (`<= 31` device checks), `vector_windows` (`SharedLeaf`), heterogeneous `run_batch`, bitwise checkpoint restart & `branch_checkpoint`, guarded Phase 1 rotor admission (`pump_composite.py`), and 15 audited non-species spatial/port/stencil A7 `entity_sum` sites.
  - **Phase 1 fail-closed boundary:** single moving/stationary cell, CPU FP64 only, neutral continuum species on finite staging ports (refusing charged continuum species, stage-read species, `reservoir = True` ports, `@3` `faces`/`forms_faces` touching continuum ports, overlapping Phase 1 ports, `liquid_routing@1`, osmotic water partners, `RK4`, X2, GPU, and `execution.projective`), while admitting hybrid FR-80 static buffered held baths + declared rotors + `trapezoid_nonnegative@1` + passive `local_species_reactions@1`.
  - **Independent 3-round non-builder review (`/mnt/workspaces/Cells/fr84-review-20261208/REVIEW.md`, Round 1 `CHANGES REQUESTED` on `f68a5ad56` → Round 2 & Round 3 **`VERDICT: APPROVE`** on `93d5e3211`):** Round 1 caught F1 (refusing `m.faces`/`m.forms_faces` on continuum ports) + polish NB1–NB2; Round 2 & Round 3 independently verified $O(\Delta t^2)$ & $O(\Delta x^2)$ 3D Fourier convergence across all 3 BCs, periodic-seam invariance (`< 1e-14`), Theorem 3 99.9999% uptake & $\eta = 10^4$ secretion, `4.67e-16 pJ` deep depletion (`c/c_0 = 1.13e-6`), `vector_windows` `SharedLeaf` (`32^3`), `branch_checkpoint`, all 4 built-in operator checklists (`191/191`), `8/8` `0`-diff D148 jaxprs, `3/3` A7 guard, `ruff` `0`, `library_pages` `0`, and privacy `0/0/0/0`.
- **D224 test-cost note (`+34` IDs across 3 existing unit files, `0` new test files, `0` removed IDs):**
  - `tests/unit/test_species_exchange.py` (Tier 1): `+31` IDs (host-only ADI-CN, Theorem 3, footprints, parse round-trip, R3, 24 refusals; `6.07 s` whole file cold 1-core).
  - `tests/unit/test_exchange_current_area_runs.py` (Tier 2): `+2` IDs (compiled single-port conservation/depletion/secretion/shared/audit & distinct two-port opposing dissipation heat; `125.1 s` whole file cold 1-core `< 140 s`).
  - `tests/unit/test_species_reactions_view.py` (Tier 2): `+1` ID (compiled hybrid FR-80 buffered static bath + rotor + reactions + continuum field port with `row_checks="device"` & mid-interval/boundary restart; `106.3 s` whole file cold 1-core `< 140 s`).
- **Warm Lane A 2-head full `src/` stack gate (`/mnt/workspaces/Cells/stack-fr84-viz-20261209/out/gate/gate.log`):**
  - **PASS (`done = 0`, `24.4 min` total, both merge trees `5238f5107e76` and `517cd218c481` verified bit-for-bit identical to gated trial snapshots `M1`–`M2` / top `3962cc243d28`):** `preflight` 0, `ruff` 0 (`10` changed `.py` files), IDs `12,038 → 12,072` (`+34` additions only, `0` missing), pre-lock `11/11` (`172 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `137 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`516` ran + `11` reused, `1,007 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `150 s`, cold `0`), privacy scan `0/0/0/0`. Tag `fr84-moving-field-phase1-landed-2026-12-09` pushed alongside `main`.

## D492: Coupled-rotor viscous heat reporting notes and automated cross-language spatial-replay parity gate guard landed (`2f38e015d`)

2026-12-09.

- **Scope (`polish-rotor-heat-parity-guard` `2734678b6` → `2f38e015d`, 11 files, `0` `src/` changes, `0` new test files):**
  - **Coupled-rotor group-total viscous heat reporting notes & doc sync:** Adds explicit reporting/interpretation boundaries to `docs/COUPLED_ROTARY_LOAD_DESIGN.md` (§2.5) and `docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md` (§3.2) stating that per-entry Cholesky-mode allocations $q_{\text{drag}, i} = 10^{-9} N_r (L^T \boldsymbol{\omega})_i^2$ depend on rotor ordering and must not be presented as uniquely localized per-shaft viscous heat (report group-total viscous dissipation $\sum_{i \in g} Q_{\text{drag}, i}$ for coupled groups); updates `docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md` status header to landed (`c2ebd3258`, D490) and refreshes the platform baseline lines in `docs/CURRENT_PLAN.md` to post-D491.
  - **Automated cross-language spatial-replay parity guard (`scripts/gates/{freeze_snapshot.py,gate_steps.py,gate.sh,stack.sh,README.md}`):**
    - `freeze_snapshot.py --scope full` retains the compact spatial-replay contract/reader/test parity subset (`+41` tracked files, `< 1.5 MiB`, zero `node_modules/` or viewer data bundles) while keeping all other `visualizer/` files excluded.
    - `gate_steps.py` adds `spatial-replay-changed HEAD BASE` (with clean pre-migration base handling) plus `spatial-replay` stop/bisection support; `gate.sh` (pre-lock, before taking a lane lock) and `stack.sh` (`rerun`) execute `CELLS_ENGINE_PYTHON="$PY" node --test visualizer/tests/spatial_replay.test.mjs` inside a writable scratch copy that symlinks read-only `$S/src` (keeping `0o555` frozen snapshots immutable), failing fast on parity drift, missing `node`, or a deleted test file.
    - `tests/unit/test_spatial_replay_recorder.py` adds a `0.001 s` host-only equality check against `visualizer/schema/spatial_replay/registry.json` (`0` added IDs).
- **D224 test-cost note (`+2` IDs across 2 existing Tier-1 gate test files, `0` new test files, `0` removed IDs):**
  - `tests/unit/test_gates_fr_landing_set.py` (`+1` ID): verifies `--scope full` includes spatial-replay parity files while still excluding unrelated `visualizer/` files.
  - `tests/unit/test_gates_gate.py` (`+1` ID): verifies pre/post-migration triggers, read-only `0o555` snapshot execution with `CELLS_ENGINE_PYTHON`, skip on unrelated changes, and planted failure/deletion refusals before taking the lane lock (`5.0 s`).
- **Warm Lane A non-`src/` gate (`/mnt/workspaces/Cells/gate-polish-20261209/out/gate.log`):**
  - **PASS (`done = 0`, `20.7 min` total, merge tree `c784f583f609` bit-for-bit identical to gated `snap-head-v2`):** `preflight` 0, `ruff` 0 (`10` `.py` files), IDs `12,072 → 12,074` (`+2` additions only, `0` missing), pre-lock `10/10` (`205 s`, cold `0`), full warm Tiers 1+2 **`527/527` `0 changed`** (`517` ran + `10` reused, `1,038 s`, cold `0`), privacy scan `0/0/0/0`.

## D493: FR-86 multi-ATP synthase (`ed8c46b46`), FR-68 exact rational joint-feasibility certification (`2fb72899c`), FR-84 Phase 1 hardening (`d8d1a717b`), and Lean proofs (`ffcb791ae`, `de9bfe8a6`) landed

2026-12-09.

- **Lean proof track merges (`1dbffcc34` → `ffcb791ae` and `5e7dfb1e9` → `de9bfe8a6`, strictly under `lean/`):**
  - Merged Lean tips `1dbffcc34` (16 `lean/` files: ATP cargo stall, FR-68 reference-interval check, FR-84 continuum field exchange proofs; `lean-ready.sh GO`, privacy `0/0/0/0`) and `5e7dfb1e9` (11 `lean/` files: FR-78 serial ion-rotor proofs & load evidence; Lane B gate `done = 0`, `527/527` `0 changed`, `lean-ready.sh GO`, privacy `0/0/0/0`), bringing Lean coverage to **`148` verified claims** (`54/148` with paired wet-lab evidence across `79` comparisons; `67/74` pre-FR-86 laws & `37/37` operators).
- **1. FR-86 (`fr86-multi-atp-synthase` `086de8d85` → `ed8c46b46`, tag `fr86-multi-atp-synthase-landed-2026-12-09`, 17 files, `0` new test files, `+3` IDs in `test_cycle_kind.py`):**
  - **Engine & docs:** Generalizes `CycleForm` mode counts in `src/cells/laws/cycles/forms.py` to exact multi-parameter integer linear combinations (`Linear(terms, offset)`), allows `MonomialRate.share` to bind a declared integer parameter in `[1, MAX_SHARE]` (with duck-typed `count_parameters`/`resolve_count` in `laws.py`, `kind_registry.py`, `transporter.py`, and `_format_count` in `scripts/library_pages.py`; zero traced JAX kernel edits), and registers **`cells.cycle.proton_coupled_multi_atp_synthase@1`** (`src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py`, `model_table.py`, `docs/MULTI_ATP_SYNTHASE_DESIGN.md`, `docs/library/cells/laws/cycle.proton_coupled_multi_atp_synthase@1.md`, regenerated library pages: `0 findings over 21 pages`). Supports integer `(n_H, n_ATP)` stoichiometry (`n_H` `1..24`, `n_ATP` `1..6`, releasing `n_H - n_ATP` N-side protons and `n_ATP` explicit neutral `Water@P` equivalents with charge transfer `q = -n_H`), selectable Horiuti–Boreskov affinity-share reversible kinetics $J = k a S_0 (1 - e^{X/m})$ (`affinity_share` `1..8`, ADP/Pi Michaelis saturation), exact `1 M` ↔ `1 mM` standard-state invariance, and full signed extent/charge/heat/boundary-work accounting.
  - **Independent non-builder review (`/mnt/workspaces/Cells/fr86-review-20261209/REVIEW.md`, `VERDICT: APPROVE`):** `371/371` adversarial contract/round-trip probes, `274/274` code-blind 60-digit `Decimal` & FD checks across 6 gears (`max |J-J_dec|/|J_dec| = 2.77e-15`, exact `X == 0 -> J == 0.0`, `1 M ↔ 1 mM` `dx = 0.0`, FD parity with `rapid_binding@1`), `155/155` compiled `@3` multi-window `row_checks="device"` & `17/17` planted-fault checks (16-digit `1 M ↔ 1 mM` compiled match, `work_err_pJ == 0.0`, bitwise restart), `26/26` `0`-diff D148 jaxprs across 5 existing worlds, cold 1-core `test_cycle_kind.py` `218/218` in `113.56 s` (`< 140 s`, compiled FR-86 test `17.76 s`), privacy `0/0/0/0`. Pre-gate hygiene commit `086de8d85` restored untouched FR-82 stall tolerance (`1e-14`) without altering `src/`. (Earlier single-branch gate `/mnt/workspaces/Cells/gate-fr86-20261209` hit 300 s teardown timeouts on 2 unrelated assembly-lineage tests under concurrent host load with 0 test failures and is preserved as failed evidence.)
- **2. FR-68 exact rational joint-feasibility certification (`fr68-joint-feasibility` `739111037` → `2fb72899c`, 3 files, `0` new test files, `+1` ID in `test_species_registry_forms.py`):**
  - Resolves the Lean audit finding where RREF basis-only loop checks could exit `0` or `2` depending on edge ID ordering on jointly infeasible reference intervals (e.g., three estimates `0, +1.5, -1.5 RT` each `±1 RT`). Adds an exact pure-stdlib `fractions.Fraction` bounded dual Farkas simplex solver (Bland's anti-cycling rule, zero JAX/SciPy/NumPy imports) to `src/cells/registry/thermodynamic_consistency.py` certifying joint feasibility across all cycles via a self-verified primal potential witness $\mu^* \in \mathbb{Q}^k$ or a self-verified primitive integer violating cycle $c \in \ker(S) \cap \mathbb{Z}^m$ (100% invariant under edge ID permutations), and explicitly labels reports `"certification": "joint_feasibility"` (when `loop_tolerance_RT` is `None` or `0.0`) vs `"basis_cycles_only"` (when `loop_tolerance_RT > 0.0`), updating `docs/THERMODYNAMIC_CONSISTENCY_DESIGN.md`.
  - **Independent non-builder review (`/mnt/workspaces/Cells/fr68-joint-feasibility-review-20261209/REVIEW.md`, `VERDICT: APPROVE`):** `628` adversarial cases (`192/192` exact agreement with code-blind `scipy.optimize.linprog`, `384/384` exhaustive permutation invariance, `1e-55 RT` boundary precision, end-to-end CLI exit-code checks across all 4 Lean cases, pure-stdlib & D148 static-absence verified, new test `0.43 s`, privacy `0/0/0/0`).
- **3. FR-84 Phase 1 doc & numerical hardening (`fr84-lean-findings-fix` `4a76826c9` → `d8d1a717b`, 4 files, `0` new test files, `+2` IDs in `test_species_exchange.py`):**
  - Resolves both Lean FR-84 findings (and the multi-voxel silent-`NaN` bug uncovered by extending Finding 2): corrects Theorem 3 item 3(ii) in `docs/MOVING_FIELD_EXCHANGE_DESIGN.md` (uniform stencils eliminate $Q_{\text{pre}}$ only, while fractional-weight return homogenization releases $Q_{\text{ret}} > 0$ matching `0.218956 / 0.129747 pJ`), qualifies the exact IEEE-754 float64 single-voxel debit refusal boundary (strict `< 0.5 * ulp_-(n_in)` and ties-to-even at exact equality per Lean's `dd737b5f9` replay), updates §3.3 `FIELDS.md` references, adds overflow/underflow-free both-tail `_safe_log_ratio`, `ideal_dF_endpoints_pJ`, and `ideal_dF_endpoints_magnitude_pJ` in `src/cells/numerics/continuum_grid.py` (guarding `< 2^-40` and `> 2^40`, `s0/V`, `phi_ratio` `+inf`/huge ratios, and `phi(0+) = 1.0` underflow), and wires `df_ok`, `restage_ok`, `staged_pos_ok`, and `n0_ok` finiteness/positivity guards across `unstage_ports`, `apply_event`, and `_grid_energy_residual` (zero edits to `pump_composite_adapter.py` or `@3`).
  - **Independent non-builder review (`/mnt/workspaces/Cells/fr84-lean-findings-review-20261209/REVIEW.md`, 2 rounds, `VERDICT: APPROVE`):** `0` failures across 55 endpoint pairs (`5e-324` to `1e+300`, `<= 2.06e-16` rel vs 60-digit `Decimal`, `0` `RuntimeWarning`s in NumPy and `jax.jit`), `1e-300 -> 1e+10` restaging, `1e200 -> 1e-200` `Q_ret` (`1.52e-16` rel closure), `17/17` planted faults including `grid=+inf`, `0`-diff D148 jaxprs across 3 non-field worlds, cold 1-core `test_species_exchange.py` `52/52` in `11.65 s` (`9.84 s` standalone without `JAX_ENABLE_X64`), privacy `0/0/0/0`.
- **Warm Lane A 3-head full `src/` stack gate (`/mnt/workspaces/Cells/stack-fr86-fr68-fr84-20261209/out/gate/gate.log`):**
  - **PASS (`done = 0`, `38.4 min` total, all three merge trees `36484804a8ff`, `22d160cca832`, `ef33d409a369` verified bit-for-bit identical to gated trial snapshots `M1`–`M3` / top `dd737b5f9035`):** `preflight` 0, `ruff` 0 (`16` changed `.py` files), IDs `12,074 → 12,080` (`+6` additions only, `0` missing), pre-lock `12/12` (`553 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `197 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`515` ran + `12` reused, `1,263 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `232 s`, cold `0`), privacy scan `0/0/0/0`. Tag `fr86-multi-atp-synthase-landed-2026-12-09` pushed alongside `main`.

## D494: FR-84 Phase 2a overlapping multi-cell continuum field exchange (`d3339c177`), `visualizer` `341b0c441` (`221237864`), and Lean proofs through `a31449aed` (`a63db9d53`, `8bf7217a4`, `92f275e59`) landed; Wave 1 historical archival completed

2026-12-09.

- **1. FR-84 Phase 2a (`fr84-phase2a-overlapping-field` `bb7d518af` → `d3339c177`, tag `fr84-phase2a-overlapping-field-landed-2026-12-09`, 16 files, `0` new test files, `+4` IDs across `test_species_exchange.py`, `test_exchange_current_area_runs.py`, and `test_species_reactions_view.py`):**
  - **Engine & design (`docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md`):** Generalizes `cells.operator.continuum_field_exchange@1` and `src/cells/numerics/continuum_grid.py` from Phase 1 single-cell disjoint ports to arbitrary multi-cell overlapping neutral continuum field exchange (32+ moving cells sharing one 3D grid) using **Law A*** volume-partitioned simultaneous finite staging (`compute_overlap_partitions` $W_v = \sum_{p,k: j_{p,k}=v} w_{p,k}$, $\sigma_p = \min_{k: w_{p,k}>0} \min(1, 1/W_{j_{p,k}})$, dynamic $V_{\text{stage},p} = \sigma_p V_{\text{vox}}$, `stage_ports_overlapping`, `unstage_ports_overlapping` with exact finite-amplitude uptake & secretion stencil dissipation, zero-warning `tiny_u_sec -> 0+` continuous limit $\eta \ln(1 + 1/\eta)$ matching 70-digit `Decimal` to `<= 2.31e-16` relative, and pure-`xp` `_canonical_scatter_add_1d` / `_canonical_scatter_add_batched` sorting lexicographically by `(voxel_index, |value|, value)` into zero-initialized buffers for exact 0-ULP bitwise port-declaration permutation invariance). Adds host-only multi-gauge support (`closure.gauge_references`, normalized `_gauge_ids` in `src/cells/operators/compartments.py`), per-slot `field_last_interval_slot_debit_fmol` audit export aligned with Spatial Replay v2 `field_exchange@1`, and `tests/species_sum_entity_sums.json` A7 registrations (`0` traced JAX edits for existing worlds; 32-cell 65-node hybrid compiled world fits within `17 <= 31` device checks).
  - **Independent non-builder review (`/mnt/workspaces/Cells/fr84-phase2a-review-20261209/REVIEW.md`, 3 rounds, `VERDICT: APPROVE`):** Round 1 caught order-dependent FP64 scatter (independently reproducing both Lean IEEE-754 order controls: 3-port `(1,0), (2^-53, 1-2^-53), (2^-53, 1-2^-53)` allocation in `compute_overlap_partitions` and 2-port `(2^-55, 2^-54)` return in `unstage_ports_overlapping` / public `OverlappingContinuumFieldExchange.half_step`), extreme secretion `1e-300 -> 1e+10` warnings, and multi-gauge bypass in `compartments.py`; Round 2 caught silent JAX subnormal `u_sec = 4e-310 -> 0` underflow on steep mixed gradients (`g=[1e-300, 1e+10]` and `[1e-300, 1e+30]`). Round 3 verified all fixes: **6/6** permutations exact `W[0] = 1 + 2^-52` and **2/2** return orders symmetrically refusing & rolling back in NumPy and `jax.jit`, **0-ULP** 32-port `S_g=3` and reversed 2-cell compiled world (`rev_diff = 0.00e+00`), `0` `RuntimeWarning`s and `<= 3.36e-16` First-Law closure on steep `tiny_u_sec` cases, `40/40` refusal probes (`test_cell_owned_compartments.py` `248/248`), `5/5` `0`-diff D148 jaxprs, cold 1-core pytests within budget (`test_species_exchange.py` `27.45 s`, `test_exchange_current_area_runs.py` `118.02 s`, `test_species_reactions_view.py` `105.89 s`), `ruff` 0, privacy `0/0/0/0`. Separately, the Lean lane independently reproduced `12/12` extreme and `32/32` ordinary heat checks and confirmed symmetric refusal in both port orders on `bb7d518af`.
- **2. `visualizer` `341b0c441` (`221237864`, 11 files strictly under `visualizer/`, `0` outside):**
  - Refreshes the Engine map, Laws library, declarations, and cards through `8cd57e352` (D490–D492: 74 pre-FR-86 laws, 6 kinds, 37 operators, 14 models, 349/349 engine files placed, 272 parts, 1,230 relations; adds FR-84 Phase 1 continuum field exchange & grid parts, FR-85 scheduled rotor controls, and D492 parity checks), and measures the Cell view card uncapped (`fitCard` in `visualizer/src/ui/viewer.js`) so web-font fallback text no longer clips (`check_all.mjs` `120/120`, `2,986` checks; `npm test` `1,049 pass / 0 fail / 6 skipped`; privacy `0/0/0/0`).
- **3. Warm Lane A 2-head restack full `src/` gate (`/mnt/workspaces/Cells/stack-fr84p2a-fr87-viz-20261209/out/restack/gate/gate.log`):**
  - Initial 3-head stack (`fr84-phase2a-overlapping-field` + `fr87-live-motor-control` `ab675b279` + `visualizer` `341b0c441`, `/mnt/workspaces/Cells/stack-fr84p2a-fr87-viz-20261209/out/stack.log`, preserved on record) tripped `tests/unit/test_continuity_bypass.py::test_engine_call_sites_pass_no_record` on `live_session.py:1983` (`continuity=` keyword pass-through) and automatically bisected blame to Head 2 (`fr87-live-motor-control`), restacking `[fr84-phase2a-overlapping-field, visualizer]` on `main` (`8bf7217a4`).
  - **Restack PASS (`done = 0`, `26.4 min` total, both merge trees `82205108f5b4` and `f45cdbcce309` verified bit-for-bit identical to gated trial snapshots `M1`–`M2` / top `29c6f7a364fe`):** `preflight` 0, `ruff` 0 (`14` `.py` files), IDs `12,080 → 12,084` (`+4` additions only, `0` missing), pre-lock `10/10` (`199 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `151 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`517` ran + `10` reused, `1,066 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `169 s`, cold `0`), privacy scan `0/0/0/0`. FR-87 (`ab675b279`, independent review `/mnt/workspaces/Cells/fr87-review-20261209/REVIEW.md` **`APPROVE`**) is patching the 2-line `continuity=` pass-through for its standalone Lane A gate.
- **4. Lean proof track merges (`3096d2201` → `a63db9d53`, `ced898b55` → `8bf7217a4`, and `a31449aed` via `9a0eeda25` → `92f275e59`, strictly under `lean/`):**
  - Merged three Lean tips sequentially (each `Lane B done = 0`, `527/527` `0 changed`, `lean-ready.sh GO`, privacy `0/0/0/0`): `3096d2201` (18 `lean/` files: FR-86 ATP synthase stall, FR-68 joint reaction intervals, FR-84 updates), `ced898b55` (10 `lean/` files: shared-voxel allocation & conservation proofs), and `a31449aed` via `9a0eeda25` (27 `lean/` files: shared field heat balance, respiratory quinone cycle laws, sugar phosphotransfer & Hill product parity), bringing Lean coverage to **`156` verified claims** (`60/156` with paired wet-lab evidence across `87` comparisons; **`73/75` laws & `37/37` operators**).
- **5. Operational housekeeping & doc sync:**
  - Completed Wave 1 zero-loss historical workspace archival (`cells-archive-tier2a-wave1-20261209.service`, `/mnt/datasets/Cells/workspace-archive/archive_wave1_20261209.log`): `100/100` strictly-clean Tier 2A Sep–Dec 6 historical folders (`0` git worktrees, `0` code/test/validation/viz/service references) verified by full file/byte/symlink inventory and atomically symlinked to `/mnt/datasets/Cells/workspace-archive/`, lifting `/mnt/workspaces` from `39 GiB` (`99%`) to **`250 GiB` free (`92%`)**.
  - Reconciled stale engine-doc status/boundary notes flagged by the visualizer lane (`docs/MOVING_FIELD_EXCHANGE_DESIGN.md` §3.2/§5, `docs/ROTOR_EXCHANGE_COMPOSITION_DESIGN.md` header/§1, `docs/BUFFERED_HELD_BATH_DESIGN.md` §5 row 1, `docs/FEATURE_REQUESTS.md` FR-68/80/81/84/86/87, `PROGRESS.md`, `docs/CURRENT_PLAN.md`).

## D495: FR-87 compile-once live / event-time public motor control and stateful segment continuation landed (`405f0a28e`, tag `fr87-live-motor-control-landed-2026-12-09`)

2026-12-09.

- **Scope (`fr87-live-motor-control` `8b26fe88c` → `405f0a28e`, tag `fr87-live-motor-control-landed-2026-12-09`, 7 files, `+3,662 / -52`, `0` new test files, `+4` IDs: `+1` in Tier 1 `tests/unit/test_cycle_kind.py` `3.83 s` standalone host-only and `+3` in Tier 3 `tests/unit/test_rotary_load_restart.py`):**
  - **Engine & design (`docs/LIVE_MOTOR_CONTROL_DESIGN.md`):** Adds `cells.execution.live_session.LiveMotorSession` (`src/cells/execution/live_session.py`), pure host NumPy SPD resistance helpers (`_assemble_coupled_resistance`, `assemble_coupled_resistance_step`, `validate_live_spd_matrix`) in `src/cells/kinds/transporter.py`, and an optional host `controls=None` keyword on `observe_history` in `src/cells/models/surface_pump_v3.py` and `src/cells/models/pump_composite.py` (zero traced JAX kernel edits; zero changes to `runner.py`, `windows.py`, `grid.py`, `state.py`, or `records/io.py`). Enables compile-once (`compile_count == 1`, `row_checks_compile_count == 1`) online on-grid and off-grid control updates (`direction`, coupled physical SPD `coupling_resistance`, uncoupled `drag`, `torque`, `locked`) on `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` (interleaving with `scheduled_bath_composition@1`, `liquid_routing@1`, and `continuum_field_exchange@1`) on the exact zero-anchored `EventGrid` lattice (with D283 `near_miss` refusals), right-continuous `t+` `observe()`/`readouts()`, segment-atomic rollback on `NumericalError`, standard schema-v1 `save_snapshot`/`load_snapshot` split-checkpoint continuation, and `export_fr85_controls()`/`export_replay_spec()` offline FR-85 replay parity.
  - **D239 guard fix (`8b26fe88c`):** Removes the `continuity=` passthrough from `LiveMotorSession.load_snapshot` (and `docs/LIVE_MOTOR_CONTROL_DESIGN.md`) caught by `tests/unit/test_continuity_bypass.py::test_engine_call_sites_pass_no_record` during D494's initial 3-head stack.
- **Independent non-builder review (`/mnt/workspaces/Cells/fr87-review-20261209/REVIEW.md`, `VERDICT: APPROVE`, `0` blocking issues):**
  - Audit 1 (`compile_count == 1`, `row_checks_compile_count == 1` across 28 single-motor and 65 5-shaft coupled SPD mixed switches, 0-ULP offline parity, zero aliasing), Audit 2 (4-shaft non-monotonic buffered proton world, 0-ULP `run_windowed`/`observe()`/`readouts()`/4-arm split-checkpoint parity, all 12 ledgers closed), Audit 3 (adversarial SPD/time/D283/snapshot refusals with 0-bit mutation, planted mid-segment chunk-2 `NumericalError` rollback, composite interleaving), Audit 4 (clean `git archive` D148 static-absence `0`-diff jaxprs/consts/layouts/controls across 4 worlds), Audit 5 (`test_cycle_kind.py` `219/219`, new host test `3.83 s` standalone; `test_rotary_load_restart.py -k test_live_motor_session` `3/3`; structural guards `26/26`; `ruff` 0; privacy `0/0/0/0`).
- **Standalone warm Lane A full `src/` stack gate (`/mnt/workspaces/Cells/gate-fr87-20261209/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `26.2 min` total, merge tree `d5333b6ad5d5` verified bit-for-bit identical to gated trial snapshot `M1` / top `d35af36aac8b` on `main` `4255323d7`):** `preflight` 0, `ruff` 0 (`6` `.py` files), IDs `12,084 → 12,088` (`+4` additions only, `0` missing), pre-lock `8/8` (`214 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `142 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,043 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `156 s`, cold `0`), privacy scan `0/0/0/0`.

## D496: FR-84 Phase 2b buffered and charged 3D exterior voxels (`20f074ad2`, tag `fr84-phase2b-buffered-field-landed-2026-12-10`) and Lean proof track 100% law/operator coverage (`d7c7821c8`) landed

2026-12-10.

- **1. FR-84 Phase 2b (`fr84-phase2b-buffered-field` `c860d71b2` → `20f074ad2`, tag `fr84-phase2b-buffered-field-landed-2026-12-10`, 11 files, `+5,486 / -40`, `0` new test files, `+3` IDs across `tests/unit/test_species_exchange.py` [Tier 1], `tests/unit/test_proton_buffer_kind.py` [Tier 3], and `tests/unit/test_rotary_load_restart.py` [Tier 3]):**
  - **Engine (`src/cells/numerics/continuum_grid.py`, `src/cells/operators/continuum_field_exchange.py`, `src/cells/definitions/pump_composite_spec.py`, `src/cells/models/pump_composite.py`, `src/cells/registry/species_registry.py`, `src/cells/registry/buffered_proton_composition.py`, `src/cells/operators/species_reactions.py`, `tests/species_sum_entity_sums.json`):** Adds static-dispatched `BufferedContinuumFieldExchange` (`BUFFERED_OPERATOR`, same `LAW_ID = "cells.operator.continuum_field_exchange@1"`, zero inner `@3` IMEX or buffer-law kernel edits) lifting all five Phase 1/2a limits onto buffered & charged 3D exterior voxels:
    - Per-voxel conserved totals + rapid equilibrium speciation (`cells.kind.rapid_proton_buffer@1` v1 and general `cells.binding.rapid_binding@1`) with overflow-free exact change-scale buffered grid free energy (`buffered_speciation_change_pJ`, `volume_gauge_bridge_diff_pJ` strictly $O(|\Delta n|)$ with zero bulk cancellation) and consistent v1/general $dB/dt \neq 0$ lag checking (`buffered_voxel_lag_check`).
    - **Exact Fractional-Volume Well-Mixed Return (`unstage_ports_buffered`):** manifestly non-negative speciation heat $\Phi_{\text{spec}} \ge 0$, unconditional $t^* > 0$, and exact 0-ULP bitwise port-declaration permutation invariance across NumPy and `jax.jit`.
    - **Facilitated buffered diffusion (`adi_cn_3d_step_buffered`):** equal-$D$ Thomas, immobile-buffer ($D_B = 0$), and unequal-$D$ ($D_H \neq D_B$) 1D tridiagonal M-matrix Newton (`_be_1d_facilitated_monoprotic`) with second-order $O(\Delta t^2, \Delta x^2)$ convergence across `neumann`, `periodic`, and asymmetric `dirichlet` boundaries and strictly non-negative dissipation.
    - **Two-plate membrane capacitance & uniform exterior gauge ($\phi_o \equiv 0$):** live buffered staging ports carry $Q_{o_p} = -C_p V_{i,p}$ (`|Q_c + Q_o| <= 1.04e-26 C`, `0.0 C` electroneutral counter-ion restage shift, `0.0` electrode work), guarded at definition time so every charged/buffered port is a `0 V` gauge reference isolated from `reservoir=True` baths and other grounded nodes, and at runtime by the swamping-salt liquid-junction envelope $|\Delta\phi_{\text{LJ}}| \le \Delta\phi_{\max}$. Admits passive proton leak, electrogenic bioenergetic cycles (`FR-82` / `FR-86`), and coupled serial rotors (`ion_rotary_serial@1` + `trapezoid_nonnegative@1`) on overlapping buffered voxels within `15 <= 31` device checks (`row_checks="device"` bitwise vs host).
  - **Independent 2-round non-builder review (`/mnt/workspaces/Cells/fr84-phase2b-review-20261209/REVIEW.md`, Round 1 `REQUEST CHANGES` on `dcd31c11d` → Round 2 **`VERDICT: APPROVE`** on `c860d71b2`):** Round 1 caught 3 blocking defects (F1 `buffered_speciation_change_pJ` `log1p(-1.0)` at `n1/n0 <= 1e-16` and v1 extreme-ratio overflow; F2 `volume_gauge_bridge_diff_pJ` bulk $O(V_{\text{vox}} B)$ cancellation; F3 missing fail-closed grounding guard on charged/buffered continuum ports beside `o_bath`) plus minor items M1–M3 (`volume_gauge_bridge_pJ` subnormal `sigma`, v1/general $dB/dt \neq 0$ lag discrepancy, `_be_1d_facilitated_monoprotic` intermediate warnings). Round 2 independently verified all 6 fixes: `24/24` F1 extreme-ratio checks `0` warnings (`0.00e+00` rel vs 100-digit `Decimal`), `10/10` F2 large-voxel checks `1.06e-22`–`3.47e-18 pJ` and compiled coarse-voxel `6.62e-23` / `1.32e-22 pJ`, `6/6` F3 adversarial floating/coupled/nonzero-potential topologies refused fail-closed while hybrid neutral-port positive control passes, M1–M3 closed, clean `git archive f8d84c32e` vs `c860d71b2` `jax.make_jaxpr` **EXACT 0-DIFF** across all 6 unaffected world classes, `46/46` structural guards, `ruff` 0, privacy `0/0/0/0`.
  - **D224 test-cost note (`+3` IDs across 3 existing files, `0` new test files, cold 1-core timings):**
    - `tests/unit/test_species_exchange.py` [Tier 1]: `+1` ID (`test_continuum_field_exchange_phase2b_kernels_bdf_equivalence_and_refusals`, `9.98 s`; whole file `55 passed in 27.37–27.72 s`).
    - `tests/unit/test_proton_buffer_kind.py` [Tier 3]: `+1` ID (`-k phase2b`, `375.90 s` cold 1-core).
    - `tests/unit/test_rotary_load_restart.py` [Tier 3]: `+1` ID (`-k phase2b`, `459.01 s` cold 1-core).
  - **Standalone warm Lane A full `src/` stack gate (`/mnt/workspaces/Cells/gate-fr84-phase2b-20261210/out/{stack.json,stack.log,gate/gate.log}`):**
    - **PASS (`done = 0`, `25.0 min` total, merge tree `b2bf30e0ddd9` verified bit-for-bit identical to gated trial snapshot `02f98db2cfc8` on `main` `d7c7821c8`):** `preflight` 0, `ruff` 0 (`10` `.py` files), IDs `12,088 → 12,091` (`+3` additions only, `0` missing), pre-lock `8/8` (`136 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `140 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,051 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `151 s`, cold `0`), privacy scan `0/0/0/0`.
- **2. Lean proof track merge (`9d7e29def` → `d7c7821c8`, 22 files strictly under `lean/`, `0` outside):**
  - Landed after Lane B `done = 0` (`527/527` `0 changed`, `/mnt/workspaces/Cells/lean-assembly-cav-parity-20261209/gate/gate.log`), `lean-ready.sh == GO` (`/mnt/workspaces/Cells/lean-assembly-cav-parity-20261209/ready.log`), and privacy scan `0/0/0/0`. Brings Lean 4.19 formal coverage to **`158` verified claims** (`61/158` paired with wet-lab evidence across `89` comparisons; **`75/75` laws & `37/37` operators — 100% coverage**). Records a new empirical biology finding for `CaV1.2` peak-current retention after a 5 ms recovery (~75% measured vs 99% voltage-only in Cells; compiled gates match reference equations).
- **3. Engine documentation alignment (Viz lane item G pure-doc fixes):**
  - Tightened D486 wording in `docs/DECISIONS.md`, `PROGRESS.md`, and `docs/FEATURE_REQUESTS.md` to match `species_registry.check_stage_read_rows` (`liquid_routing@1` refuses routed outside nodes where a stage read holds a neutral valence-0 row); added FR-86's `Linear(terms, offset)` count and parameterized `MonomialRate.share` to `docs/library/DECLARATIONS_FORMAT.md`; aligned `docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md` §5.1 with `uses_overlapping_staging` (requiring declared `overlap_mode: "volume_partitioned"`); and updated `docs/PUMP_COMPOSITE.md` for FR-84 Phases 1, 2a, and 2b. (`src/` docstring/declarations-manifest updates and the continuum-exchange library page stay queued for a gated `src/` landing.)

## D497: Wave 2 landed via 3-head Lane A full `src/` stack gate — FR-89 (`e4b1ed8a3`), FR-88 (`0e8d3a4eb`), and FR-84 Phase 2c (`f0ad458b4`)

2026-12-10.

- **Head 1 — FR-89 reversible saturable/allosteric/affinity-share passive intracellular metabolic kinetics and full bioenergetic/rotor/bath/Phase 2b composition (`fr89-reversible-metabolic-network` `5af24a349` → `e4b1ed8a3`, tag `fr89-reversible-metabolic-network-landed-2026-12-10`, 11 files, `+4,183 / -32`, `0` new test files):**
  - **Engine & design (`docs/REVERSIBLE_METABOLIC_NETWORK_COMPOSITION_DESIGN.md`):** Adds static-dispatched `ExtendedLocalSpeciesReactions` (`EXTENDED_OPERATOR`, `PASSIVE_SATURABLE_LAW = "cells.species_reaction.reversible_saturable_detailed_balance@1"`, zero legacy `LocalSpeciesReactions` runtime edits and zero edits to Phase 2b's `_volume_changing_operator` / `_volume_read_nodes`):
    - Implements `"common_modular"` (Liebermeister et al. 2010, refusing `"convenience"` fail-closed) and `"independent"` denominators, `Factor.basal_fraction`, Horiuti–Boreskov affinity share $m \in \{1..8\}$, max molecularity `12`, log-space concentration ratios (`log(c) - log(K)` / `logaddexp`, 0 warnings through `c=1e200, K=1e-200`), $O(\text{entries})$ spectral contraction bound `h * rho_bound <= 1.0`, routed-node `_extended_buffer_context`, mixed-node `nonreversing & (share >= 0.0)` heat attribution (preventing negative endpoint shares on forward stages), single signed energy-rounding policy (`-dG* >= -1e-12 pJ` pre-allocation check, zero silent clamping, `reaction_route_heat_pJ` in `EXTENDED_SIGNED_FIELDS` outside `HEAT_FIELDS`), `LocalSpeciesReactions.species_moieties` closed-reaction admission tightening, and FR-68 exact rational Wegscheider loop-closure widening (`thermodynamic_consistency.py`).
  - **Independent non-builder review (`/mnt/workspaces/Cells/fr89-review-20261210/REVIEW.md`, Round 1 **`VERDICT: APPROVE`**):** verified 80-digit `Decimal` kinetics, exact 4-species adviser mixed-node `Q`-matrix counterexample + 300-trial mixed-node stress (`0` negative route heats, `max |W - dG - H| = 8.88e-16 pJ`), zero silent clamping, $O(h^3)$/$O(dt^2)$ refinement, `vector_windows` (`SharedLeaf`) & `run_batch`, FR-42/FR-58 `m=3` isotopic exchange, Worlds A (+ offline X2), B (Phase 2a), C (`LiveMotorSession` X2-off), and **World D (FR-84 Phase 2b + FR-89 combined compiled witness)** (`max |reaction_work_pJ| == 0.0`, `|sum_r H_r - H_node| == 0.0`, `max |Q_c + Q_o| = 9.205e-26 C`, `row_checks="device"` bitwise, 0-ULP restart, buffered port reaction refused), `6/6` exact `0`-diff D148 `jax.make_jaxpr` vs `398e54c07`, `77/77` guards + writer tests, cold Tier 1 files `2.85–11.98 s` (`< 20 s`), `ruff` `0`, privacy `0/0/0/0`.
- **Head 2 — FR-88 live closed-loop moving-port updates, propulsion/field/extent readouts, prescribed-prefix preservation, XLA FMA barrier, and Phase 2b composition in `LiveMotorSession` (`fr88-live-moving-field` `d6b0aa324` → `0e8d3a4eb`, tag `fr88-live-moving-field-landed-2026-12-10`, 5 files, `+5,125 / -60`, `0` new test files):**
  - **Engine & design (`docs/LIVE_MOVING_FIELD_SESSION_DESIGN.md`, `src/cells/execution/live_session.py`, `src/cells/operators/continuum_field_exchange.py`):** Extends `LiveMotorSession` (`compile_count == 1`, `row_checks_compile_count == 1`, zero `@3` inner IMEX edits) with segment-boundary `set_port_positions` / atomic `set_controls` / `map_port_positions` (reflecting axial + periodic transverse box rules cross-checked fail-closed against `grid.boundaries`), `field_readout()` / exact host `sample_field_at()` across Phase 1, Phase 2a, and Phase 2b (`rapid_proton_buffer@1` and general `cells.binding.rapid_binding@1`), `extents_readout()`, body-frame-labeled `propulsion_readout()` (`BodyPropulsionState`) + complete-block `GrandResistanceCoupling` validation across all 5 setters including inherited `set_rotor_controls` (`1e14` SI scale ratios), prescribed-prefix preservation across restart/export (`K_exch=4` step-4 midpoint preserved to 0 ULP, `step_hold = step_b - 1` hold waypoints), and a surgical lazy `jax.lax.optimization_barrier` helper `_evaluate_port_positions_m` at the 3 `apply_event*` sites in `continuum_field_exchange.py` eliminating XLA CPU LLVM FMA contraction on `step_count * field_dt_s - field_port_anchor_time_s` (fixing both `K_exch == 1` 4-ULP drift and exact wall/periodic-seam offline replay crashes across all `K_exch >= 1`).
  - **Independent 2-round non-builder review (`/mnt/workspaces/Cells/fr88-review-20261210/REVIEW.md`, Round 1 `REQUEST CHANGES` on `f9353f09e` → Round 2 **`VERDICT: APPROVE`** on `d6b0aa324`):** Round 1 caught same-step partial-dict counter erasure (Finding 1) and XLA LLVM FMA contraction on `t_k - anchor_time_s` (Finding 2A/2B) plus Minor Notes 1–2; Round 2 independently verified all 4 reproducers at `0-ULP` with zero wall-landing crash (`K_exch = 1, 2, 4`), compiled Phase 2b v1 & general `cells.binding.rapid_binding@1` (`H+Mg`, `ATP+Pi`) multi-cell overlapping witnesses (`compile_count == 1`, `0-ULP` restart/replay), `46/46` structural guards (zero D239 `continuity=` bypass), cold Tier 2 host test `4.89–5.05 s`, exact `0`-diff D148 jaxprs on all 3 non-FR-84 worlds + `0`-ULP Phase 2a/2b offline parity (`BARRIER_DELTA = +2`), `ruff` `0`, privacy `0/0/0/0`.
- **Head 3 — FR-84 Phase 2c opt-in `grid.face_flux_readout` and increment-form `finite_reservoir` box boundary faces (`fr84-phase2c-faces-reservoirs` `7cb8cc519` → `f0ad458b4`, tag `fr84-phase2c-faces-reservoirs-landed-2026-12-10`, 8 files, `+3,588 / -94`, `0` new test files, `0` Tier 2 files touched, advection strictly excluded):**
  - **Engine & design (`docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md`, `src/cells/numerics/continuum_grid.py`, `src/cells/operators/continuum_field_exchange.py`, `pump_composite_spec.py`, `pump_composite.py`, `tests/species_sum_entity_sums.json`):** Adds opt-in canonical `(x, y, z)` `grid.face_flux_readout` (`"none"` default / `"axis_totals"` / `"full_faces"`) across Phase 1, Phase 2a, and Phase 2b (equal-$D$, immobile-$B$, facilitated unequal-$D$, exact discrete divergence `< 1e-15`, `0-ULP` invariance vs `"none"`, `run_view` orientation metadata, `working_size`/`MemoryRefusal`) and opt-in `finite_reservoir` box boundary faces on Phase 1 & Phase 2a neutral grids (`EE` combined voxel+reservoir CFL + `BE` host-precomputed closed-form Rank-2 Schur / Sherman–Morrison solve, `W_bc == 0.0`, authoritative increment-form `field_reservoir_amount_increment_fmol` + `_n_dst_phi_delta` + `ideal_dF_anchor_change_pJ`, zero extra device ledgers keeping `n_checks <= 31`, fail-closed `unsupported_finite_reservoir_buffered_phase2c` on buffered grids).
  - **Independent 3-round non-builder review (`/mnt/workspaces/Cells/fr84-phase2c-review-20261210/REVIEW.md`, Round 1 & Round 2 `REQUEST CHANGES` → Round 3 **`VERDICT: APPROVE`** on `7cb8cc519`):** Round 1 caught $O(V_b \varepsilon)$ bulk cancellation for $V_b \ge 10^3\text{ pL}$ (resolved via increment-form reservoir state across 21 orders of magnitude $V_b = 10^{-6}\text{–}10^{15}\text{ pL}$ at `<= 4.00e-15 pJ`) and 3 retired `rapid_binding@1` comment spellings in `test_species_exchange.py`; Round 2 caught `recon_res_ok` false-failing past `128×` small-reservoir depletion; Round 3 independently verified `4,299.9×` compiled `row_checks="device"` deep depletion (`1.24e-14 pJ`, 0-ULP host-vs-device), planted Schur tampers still caught fail-closed, `vector_windows` (`SharedLeaf`) & `run_batch`, `LiveMotorSession`, `50/50` refusals, `5/5` exact `0`-diff D148 jaxprs vs `398e54c07`, cold Tier 1 `test_species_exchange.py` `56 passed in 34.29–36.16 s`, `ruff` `0`, privacy `0/0/0/0`.
- **D224 test-cost note (`+54` IDs across 7 existing unit files, `0` new test files, `0` removed IDs; all cold 1-core):**
  - `tests/unit/test_species_reactions_refusals.py` [Tier 1]: `132 passed in 11.28–11.67 s` (`< 20 s` cap).
  - `tests/unit/test_species_reactions_halfstep.py` [Tier 1]: `22 passed in 11.54–11.98 s` (`< 20 s` cap).
  - `tests/unit/test_species_reactions.py` [Tier 1]: `21 passed in 2.73–2.85 s` (`< 20 s` cap).
  - `tests/unit/test_species_exchange.py` [Tier 1]: `56 passed in 34.29–36.16 s`.
  - `tests/unit/test_cycle_kind.py` [Tier 2]: `+1` host-only ID (`4.89–5.05 s` cold standalone).
  - `tests/unit/test_proton_buffer_kind.py` [Tier 3]: `+1` compiled ID (`test_fr89_full_bioenergetic_composition_worlds_a_b_c`, `469–533 s` cold 1-core).
  - `tests/unit/test_rotary_load_restart.py` [Tier 3]: `+3` compiled IDs (FR-88 `+2` `144.6 s` & `93.4 s`; FR-84 Phase 2c `+1` `280.5 s` cold 1-core).
- **Warm Lane A 3-head full `src/` stack gate (`/mnt/workspaces/Cells/stack-wave2-20261210/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `28.0 min` total, all three merge trees `4dd02cf7d6af`, `9f6d6afb4f77`, and `cd8b20393e43` verified bit-for-bit identical to gated trial snapshots `M1`–`M3` / top `fd13293ca586` on `main` `398e54c07`):** `preflight` 0, `ruff` 0 (`15` `.py` files), IDs `12,091 → 12,145` (`+54` additions only, `0` missing), pre-lock `12/12` (`280 s`, cold `0`), `crossrev` **`11/11` identical** (`0` declared, `142 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`515` ran + `12` reused, `1,079 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `157 s`, cold `0`), privacy scan `0/0/0/0`. Tags `fr89-reversible-metabolic-network-landed-2026-12-10`, `fr88-live-moving-field-landed-2026-12-10`, and `fr84-phase2c-faces-reservoirs-landed-2026-12-10` pushed alongside `main`.

## D498: Coupled Wave 2 demonstration, nightly Tier-2 `strace` recovery (`d056818c6`), operator `MANIFEST_VARIANTS` & library pages (`7604394c3`, `44fc47090`), Item 5 strictly 0-ULP CPU overhead speedups (`3e065a73f`, `15075d163`), README cleanup (`d88495f1a`), and Lean Wave 2 formal proofs (`37c5629f4`, `a028a1385`) landed

2026-12-11.

- **1. Coupled Wave 2 end-to-end demonstration (`/mnt/workspaces/Cells/wave2-coupled-demo-20261210/{run_wave2_coupled_demo.py,DEMO_REPORT.md,metrics.json}` at `a890f2577`):**
  - **Demo A (full integrated stack):** Two autonomous bioenergetic swimmers on a `6×4×4` buffered, charged 3D continuum at `1 fL` bacterial scale (`dx = 1 μm`, `D_Water = 0.0`, `40` steps / `20` intervals, `dt = 50 μs`, `15 <= 31` device checks), combining FR-84 Phase 2b + FR-89 + FR-82/FR-86 (`proton_coupled_multi_atp_synthase@1`) + coupled `ion_rotary_serial@1` (`8×8` SI `GrandResistanceCoupling`) + FR-88 `LiveMotorSession` (SO(3) Rodrigues lab pose, Law A* overlap `min σ = 0.8065`, `1` periodic `y`-wrap, `1` axial `x`-reflection, mid-interval motor reversal, atomic `set_controls`) + FR-84 Phase 2c `face_flux_readout="full_faces"`: `compile_count = 1`, `row_checks_compile_count = 1`, `max |field_grid_energy|/mag = 8.00e-13`, `max |energy| = 6.42e-11 pJ`, `max |Q_c + Q_o| = max |Q_o + C V_m| = 3.92e-29 C`, `reaction_work_pJ = 0.0`, route-heat sum closure `1.63e-19 pJ`, 3D buffered divergence `1.09e-17 fmol`, `sample_field_at()` error `1.93e-15` rel conc / `8.88e-16` pH, `max |Δφ_LJ| = 1.59 μV`, **0/85** mismatches across split-checkpoint restart, offline replay, and host-vs-device; cold JIT `171.61 s`, warm closed-loop segment `536.0 ms` median (`268.0 ms/step`), warm offline replay `8.83 s`.
  - **Supported precision boundary quantified:** Because `field_amount_fmol` stores total voxel inventory, `1 ULP` of `55,000 mM Water` (`proton_coupled_multi_atp_synthase@1` `Water@P`) amplifies via $RT\ln(55{,}000) \approx 28.15\text{ pJ/fmol}$ into $2.05\times 10^{-10}\,(V_{\text{vox}}/1\text{ pL})\text{ pJ}$ (`~5–9e-9 pJ` with `D_Water > 0` at `V_vox = 1 pL`); microbial `<= 1 fL` / `D_Water = 0.0` closes cleanly, while macroscopic diffusive bulk solvent requires increment-form 3D grid storage.
  - **Demo B (Phase 2c `finite_reservoir` companion):** `30 pL` vs `10^9 pL` chamber + `full_faces` + `LiveMotorSession`: `compile_count = 1`, cold JIT `45.07 s`, warm segment `45.69 ms` median, `W_bc = 0.0 pJ`, `field_grid_energy = 3.55e-15 pJ` ($V_b = 10^9\text{ pL}$), 3D divergence `1.09e-15 fmol`, reservoir-vs-face conservation `1.25e-16 fmol`, `0` replay mismatches, and fail-closed `unsupported_finite_reservoir_buffered_phase2c` verified.
- **2. Nightly `20261210` `strace`-timeout hygiene & cold nightly recovery (`nightly-tier2-strace-hygiene` `4b985fde8` → `d056818c6`):**
  - Relocated 5 heavy self-contained FR-84 Phase 1/2a compiled tests from Tier 2 (`test_exchange_current_area_runs.py` → `24.6 s` cold; `test_species_reactions_view.py` → `~20 s` cold) into Tier 3 (`test_secreted_species_runs.py` `+3`, `test_species_reactions_composition.py` `+2`, `5/5` passed; IDs `12,145 → 12,145`), aligned FR-84 docs and regenerated `docs/PUMP_COMPOSITE.md` via `validation/tissue/composition_matrix.py --write`. Lane A gate (`/mnt/workspaces/Cells/gate-nightly-hygiene-20261210/out/gate/gate.log`, tree `2c737b88749e` exact match) **PASS (`done = 0`, `527/527` `0 changed`)**; scheduled `20261211` cold nightly (`/mnt/workspaces/Cells/nightly/20261211/{verdict.json,nightly.log}`) **PASSED (`tiers_exit = 0`, `527/527` `0 changed` in `2,238 s` cold with `strace`, `map_verdict = "passed"`, fresh `scope-map.json` published)**; `/mnt/workspaces/Cells/gate-cache/selection-stopped` cleared.
- **3. Operator `MANIFEST_VARIANTS` & library pages (`viz-item-g-continuum-polish` `1df6107e5` → `7604394c3`; `species-reactions-manifest-variants` `ddafcb4ee` → `44fc47090`):**
  - `7604394c3`: updated `continuum_field_exchange.py` Phase 1–2c docstrings and cross-phase `refuse_attached` wording, added generic `MANIFEST_VARIANTS` merging in `src/cells/registry/declarations.py` (`_operator_variants`/`_merge_mapping`, exposing all 18 continuum runtime variants as `34` manifest fields with zero runtime mutation), authored `docs/library/cells/operators/operator.continuum_field_exchange@1.md` (`library_pages --check` `0 findings`), and added `+1` ID (`0.95 s` cold) in `test_declarations.py`. Independent review (`/mnt/workspaces/Cells/viz-item-g-review-20261210/REVIEW.md`: **`APPROVE`**, `8/8` `0`-diff jaxprs, `8/8` planted variant faults); Lane A restack gate (`/mnt/workspaces/Cells/stack-item5-vizg-20261211/out/restack/gate/gate.log`, tree `5bf4a421b328` exact match) **PASS (`done = 0`, `11/11` `crossrev`, `527/527` Tiers 1+2 `0 changed`, `113/113` G1 equal, `0/0/0/0` privacy)**.
  - `44fc47090`: opted `LocalSpeciesReactions` into `MANIFEST_VARIANTS = (ExtendedLocalSpeciesReactions,)` (exposing `reaction_route_heat_pJ` & `reaction_dissipation_rate_pJ_per_s` cleanly outside `HEAT_FIELDS`, zero runtime mutation), authored `docs/library/cells/operators/operator.local_species_reactions@1.md` (`0 findings over 23 pages`), and updated `test_species_reactions_view.py` & `test_declarations.py` (`0` new test files / `0` new IDs, `< 0.01 s` marginal). 2-round independent review (`/mnt/workspaces/Cells/species-reactions-manifest-review-20261211/REVIEW.md`: Round 2 **`APPROVE`** after prose fixes F1–F3 & N1–N4, `6/6` planted faults); Lane A stack gate (`/mnt/workspaces/Cells/stack-species-manifest-20261211/out/gate/gate.log`, tree `b745171d354b` exact match) **PASS (`done = 0`, `11/11` `crossrev`, `527/527` Tiers 1+2 `0 changed`, `113/113` G1 equal in `153 s`, `0/0/0/0` privacy)**.
- **4. Item 5 strictly 0-ULP CPU host & bookkeeping speedups (`item5-host-overhead-zero-ulp` `ef4f16358` → `3e065a73f`; `item5-phase2-zero-ulp` `9624106f8` → `15075d163`):**
  - **Phase 1 (`3e065a73f`, 16 files, `0` new test files, `+0.68 s` cold added tests):** empty-window `observe_history` fast-path (`#1`, `239×`, guarded to default `controls`), single `transporter._evaluate` per observed row + host exact fixed-point break in `overdamped_rotor.solve_coupled` (`#2`, `2.5×`), `DeviceRowChecks._window_checks` `jax.lax.while_loop` + `dynamic_index_in_dim` skipping disabled padding slots (`#4`, `4.2×–5.0×`, exact 0-ULP, intentionally modifying `replication`'s 5 `window_checks.txt` jaxprs only under D148), bounded caches for `ids.reason`/`LawRegistry.laws`/`transporter.hosted_laws`/`surface_pump_v3.structure` (`#5`, `17×–20×`), identity/D190-guarded BLAS verification cache (`#6`, `59×`), and host NumPy tail slicing (`#7`, `550×`). 2-round independent review (`/mnt/workspaces/Cells/item5-review-20261210/REVIEW.md`: Round 2 **`APPROVE`**, `19/19` adversarial checks, 0-ULP parity); solo Lane A gate (`/mnt/workspaces/Cells/gate-item5-solo-20261211/out/gate.log`, tree `d01cee5196e6` exact match, `CROSSREV_EXPECTED` declaring `replication`'s 5 `window_checks.txt` files) **PASS (`done = 0`, `10/11` `crossrev` identical + `1/11` as declared, `527/527` Tiers 1+2 `0 changed` in `1,040 s`, `113/113` G1 equal in `175 s` down from `270 s`, `0/0/0/0` privacy)**.
  - **Phase 2 (`15075d163`, 14 files, `0` new test files, `+1.05 s` cold added tests, zero traced JAX edits):** hoisted `_WindowExecution` static prep + fail-closed `PiecewiseControlTable` + `LiveMotorSession` byte-verified padded input caches (`#3`, `10.2×–20.4×` warm window prep, `2.6×` live prep), `check_values(..., layout=)` reuse + single-pass `own_ledgers` (`3×` fewer `_grid_energy_residual` calls) + pure-host `compensated_sum.host_errstate_ignored()` (`#8`), deferred host history in `run_windowed` incl. `@3` `InnerImplementation` (`#9`, `617×–1,045×` transfer / `52×–175×` lower peak host history RAM), and vectorized `EventGrid.slice_array`/`windows`/`timeline` (`#10`, `31×–38×`). 2-round independent adversarial review (`/mnt/workspaces/Cells/item5-phase2-review-20261211/REVIEW.md`: Round 2 **`APPROVE`**, `20/20` `0`-diff jaxprs vs `ef4f16358`, `7/7` `0-ULP` parity, `447/447` tests, all 6 §6 hardening guards verified live); Lane A stack gate v3 (`/mnt/workspaces/Cells/stack-item5-phase2-20261211/out3/gate/gate.log`, tree `64200422b4d8` exact match, after fixing 3 retired comment spellings of `cells.operator.neutral_arrival_labels@1` caught by `test_model_table.py` on v2) **PASS (`done = 0`, `11/11` `crossrev` identical `0` declared, `527/527` Tiers 1+2 `0 changed` in `1,054 s`, `113/113` G1 equal in `160 s`, `0/0/0/0` privacy)**.
- **5. README readability cleanup (`readme-cleanup` `0b8e02512` → `d88495f1a`):**
  - Moved the 1,446-word `## Where things stand` status table from `README.md` into `docs/STATUS.md` (indexed in `docs/README.md`) behind a compact 4-bullet `## Current status` pointer (`-21.4%` words in `README.md`), added a top-level Contents bar and scannable `###` subheadings, and verified `0` dropped non-status words, `11/11` images, `4/4` external URLs/DOIs, `3/3` code blocks, all relative links & inbound anchors, and privacy `0/0/0/0`.
- **6. Lean Wave 2 formal proof merges (`85939f3d9` → `37c5629f4`, `ef0bc404b` → `a028a1385`, strictly under `lean/`):**
  - Landed `85939f3d9` (`12` `lean/` files: FR-84 Phase 2b `BufferedFieldMixing.lean` + finite-volume return replay) and `ef0bc404b` (`21` `lean/` files: FR-89 `SaturableReaction.lean` & `ReactionSpectralBound.lean`, FR-84 Phase 2c `ReservoirFaceBalance.lean`, and FR-88 `GrandResistance.lean`), each verified with Lane B `done = 0`, `lean-ready.sh == GO`, and privacy `0/0/0/0`. Brings Lean 4.19 formal coverage to **`164` verified claims** (`63/164` paired wet-lab evidence across `91` comparisons; `75/75` standalone laws & `37/37` operators — 100%). Lean's numerical checks also flagged two extreme float64 intermediate-overflow edge cases in FR-89 `ExtendedLocalSpeciesReactions` (active fix in `fr89-float64-overflow-fix`).

## D499: Spatial Replay v2 revision `2.0` (`da7a19d4f`, tag `spatial-replay-v2-rev20-landed-2026-12-11`), FR-89 float64 overflow/XLA FTZ repair (`2fa76c45e`), and Lean proofs (`3e5d73939`, `c20be5a24`) landed

2026-12-12.

- **Head 1 — Spatial Replay v2 revision `2.0` (`@3`, `schema_version 3.0.0`, recorder `0.4.0`, `spatial-replay-20-promote` `9569d9ad3` → `da7a19d4f`, tag `spatial-replay-v2-rev20-landed-2026-12-11`, `158` files, `+62,550 / -3,607`, `0` new test files):**
  - **Breaking cut over revision `1.7` (`@2`, recorder `0.3.0`):** Promotes the Viz lane's complete revision `2.0` contract, schemas, packager (`visualizer/tools/pack_fields.py`), viewer, Engine map / Laws library / cards at `398e54c07` (`origin/visualizer` `2d6b120ca`, closing Round 1 review blockers B1–B5 & NB1–NB4, bounded-search limits F1–F15, O28 nesting cap `64`, O29 `sample`-axis index-map refusal, `ID_LIMIT = 256`, Round 2 D1–D2, and D3 pre-scanned `entity.id` / stream-id length bounds), the four opening presentation hints (`fields` drawn modes, `exchange`, `trails_of`, `select`), and the `catalogue-benches` check fix. Packages of revision `1.7` and earlier (`@2`) are refused by format.
  - **Lead promotion pass:** Added `"visualizer/tools/pack_fields.py"` to `SPATIAL_REPLAY_PARITY_FILES` (`scripts/gates/freeze_snapshot.py`) and `SPATIAL_REPLAY_WATCH_FILES` (`scripts/gates/gate_steps.py`); froze `visualizer/schema/SPATIAL_REPLAY.md` at revision `2.0` (`D499`, `@3`, `3.0.0`, recorder `0.4.0`, tag `spatial-replay-v2-rev20-landed-2026-12-11`); and re-recorded Milestone 0 (`visualizer/tests/engine-packages/m0-free-rotor/`) from a clean frozen snapshot of `ec30e32a2` (`frozen_snapshot: true`, `readable: true`, `11` files / `75,095` bytes; all binaries, views, indexes, and events identical bit-for-bit to the checkout build).
  - **D224 test-cost note:** `tests/unit/test_spatial_replay_recorder.py` (`143` replay tests passed, `8.85 s` cold 1-core; `+117` net IDs with `3` declared `revision 1.7 → revision 2.0` refusal-label renames in `REMOVED_OK.txt`), `60/60` cross-language Node parity (`visualizer/tests/spatial_replay.test.mjs`), `ruff` 0, `replay_schema.py --check` 0.
- **Head 2 — FR-89 float64 intermediate-overflow & XLA compile-time FTZ/DAZ repair (`fr89-float64-overflow-fix` `a1093da8c` → `2fa76c45e`, `3` files, `+915 / -75`, `0` new test files):**
  - **Engine (`src/cells/operators/species_reactions.py`, zero edits to legacy `LocalSpeciesReactions`):** Resolves both Lean-reproduced extreme float64 failures in `ExtendedLocalSpeciesReactions`:
    - Computes one-way `ps_forward` / `ps_reverse` first and evaluates `ps_net` via `-ps_forward * expm1(ps_x)` (`ps_x <= 0`) / `ps_reverse * expm1(-ps_x)` (`ps_x > 0`), eliminating `Inf * 0 = NaN` and `±Inf` while preserving the exact JAX autodiff equilibrium slope `±1/m` across `m = 1..8`.
    - Adds `_scaled_rate_over_denom` (safe box `[1e-100, 1e100]` + log-space `exp(log(h) + log(rate) - log(denom))`), `_barrier` (`jax.lax.optimization_barrier`) on `h * rate` before division/scaling to block XLA compile-time FTZ/DAZ reciprocal-constant folding (`h = 6e-307`, `capacity = 1e306`), and `extreme_h` guards on `extent`, `quadrature`, and `_extended_one_way_moves` plus sibling guards E1–E3.
  - **Independent 2-round non-builder review (`/mnt/workspaces/Cells/fr89-float64-overflow-review-20261211/REVIEW.md`, Round 1 `REQUEST CHANGES` → Round 2 **`VERDICT: APPROVE`** on `4e7a78347`; `a1093da8c` fixed one comment spelling caught by `test_no_old_spelling_is_left_in_scope`):** Tier 1 `tests/unit/test_species_reactions.py` `23 passed in 7.44 s` quiet cold 1-core (`+2` IDs), Tier 3 `tests/unit/test_species_reactions_composition.py` `10 passed` (`+1` compiled ID), `lean/checks/saturable_reaction.py` exit `0`, legacy `0`-diff jaxprs, `ruff` `0`, privacy `0/0/0/0`. Lean independently reproduced `43380ee66` across all 6 extreme-rate controls and 5 NumPy/JAX execution modes (`admit` at `h*rho = 0.2`, `refuse` at `1.2` and `6.0`).
- **2-head Lane A full `src/` stack gate (`/mnt/workspaces/Cells/stack-rev20-fr89-20261211/out2/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `44.0 min` total, `PRELOCK=lane`, both merge trees `83f247d408bc` and `2f2f3fd16fc0` verified bit-for-bit identical to gated trial snapshots `M1` & `M2` / top `c7d312f3cc02` on `main` `c20be5a24`):** `preflight` 0, `ruff` 0 (`15` `.py` files), IDs `12,157 → 12,274` (`+120` additions, `3` declared rev `1.7 → 2.0` renames, `0` missing), pre-lock `9/9` + `60/60` Node parity (`fail 0`, `skipped 0`), `crossrev` **`11/11` identical** (`0` declared, `217 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`518` ran + `9` reused, `1,572 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `349 s`, cold `0`), privacy scan `0/0/0/0`. (Preserved prior attempt `out/` failed solely in `nice 10` light-CPU pre-lock on CPU 23 under external `load ~40` contention; zero code defects.)
- **Lean formal proof merges (`c1f67d03f` → `3e5d73939`, `16e93dadc` → `c20be5a24`, strictly under `lean/`):**
  - Landed `lean-reservoir-solvability-20261211` (`13` `lean/` files: reservoir solvability, release history arrays, FR-89 range checks) and `lean-moving-inventory-20261211` (`11` `lean/` files: moving-port inventory across division and field increment checks), each verified with Lane B `done = 0`, `lean-ready.sh == GO`, and privacy `0/0/0/0`. Brings Lean 4.19 formal coverage to **`166` verified claims** (`63/166` paired wet-lab evidence across `93` comparisons; `75/75` standalone laws & `37/37` operators — 100%).
- **Workspace hygiene:** Retired `37` strictly Main-owned, clean, unlocked historical worktrees (Nov 11–28) from `.claude/worktrees/` while preserving every branch ref in `.git`, logged in `/mnt/datasets/Cells/workspace-archive/retired-main-worktrees-2026-12-11.tsv` (`~6.6 GiB` freed off `/`).

## D500: `visualizer` follow-up (`1088dbab1`), D499 docs sync (`9ef8d668c`), and pure-host 3D continuum Spatial Replay v2 exporter (`cbc5b97e5`) landed; `20261213` cold nightly green

2026-12-13.

- **Head 1 — `visualizer` follow-up (`origin/visualizer` `59a126fbc` → `1088dbab1`, `67` files strictly under `visualizer/`, `0` `src/` files):**
  - Refreshes the Engine map, Laws library, declarations, and cards to `7813b80b9` (D498–D499: `75` laws, `6` kinds, `37` operators, `14` active models, `351/351` engine files placed, `166` Lean claims); adds public site replay staging (`visualizer/data/site/packages.json`, `256 MiB` public cap, private packages strictly blocked) and owner-server unlisted experiment link mode (`visualizer/tools/unlisted_experiment.mjs`, `visualizer/deploy/`); delivers the view and reader speed rounds across six watched reader files (`arrays.js`, `exchange_reader.js`, `grid_reader.js`, `package.js`, `places.js`, `resolver.js`; `check.js` and `contract.js` untouched); and raises parity wall-clock bounds in `visualizer/tests/spatial_replay.test.mjs` to `120 s` with deterministic problem/report-size counts and updated Milestone 0 comment.
- **Head 2 — D499 documentation synchronization (`docs-sync-d499` `c6447e96f` → `9ef8d668c`, `4` files strictly under `docs/`):**
  - Brings `docs/FEATURE_REQUESTS.md` and `docs/ROADMAP.md` level with `PROGRESS.md` and `docs/CURRENT_PLAN.md` through D499 (`179/179` relative/internal links and `56/56` SHAs / `36/36` tags verified), and fixes the 5 stale status/path notes flagged by the visualizer map audit in `docs/LIVE_MOVING_FIELD_SESSION_DESIGN.md` (lines 7, 118, 255, 275) and `docs/MOVING_FIELD_EXCHANGE_DESIGN.md` (line 21).
- **Head 3 — Pure-host 3D continuum Spatial Replay v2 (`@3`) exporter & Wave 2 coupled swimmers driver (`continuum-replay-v2` `b932a0ac0` → `cbc5b97e5`, `3` files, `0` new test files):**
  - Adds zero-JAX `src/cells/records/continuum_replay.py` (`ContinuumReplayRecorder`, `export_continuum_replay`) wiring `cells.operator.continuum_field_exchange@1`'s `field_last_interval_slot_debit_fmol`, 3D concentration/pH grids (`field_grid@1`), `sampled_from` body concentrations, `rod_bacterium` body models (`body_model@1`), turning rotor parts (`phase_attachment@1`), exact switch/wrap/reflection events (`events@1`), and opening hints (`cells.presentation@3`), plus public `MIT` Demo A driver `validation/spatial_replay/wave2_coupled_swimmers.py`.
  - Independent 2-round non-builder review (`/mnt/workspaces/Cells/continuum-replay-v2-review-20261211/REVIEW.md`: Round 2 **`VERDICT: APPROVE`** after closing Round 1 blockers B1–B5 — incl. Lean's independent missing-boundary refusal and partial-stride flush timestamp findings — and notes N1/N3–N6).
  - **D224 test-cost note:** Added `+4` pure-host unit-test IDs (`0.86 s` total cold 1-core; `0` JAX compilations, AST + isolated `python -I -B` zero-JAX check, B1–B5 regressions, bit-for-bit `.tobytes()` conservation, and `check_replay_package.py --json` `0` problems/`0` notes) inside `tests/unit/test_spatial_replay_recorder.py`.
- **3-head Lane A full `src/` stack gate (`/mnt/workspaces/Cells/stack-a-viz-docs-replay-20261212/out2/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `41.0 min` total, `PRELOCK=lane`, all three merge trees `6af47faaa84e`, `7f593a9d4bc4`, and `541bcc8b09d0` verified bit-for-bit identical to gated trial snapshots `M1`–`M3` / top `b457b4635baf` on `main` `7813b80b9`):** `preflight` 0, `ruff` 0 (`3` `.py` files), IDs `12,274 → 12,278` (`+4` additions only, `0` missing), pre-lock `8/8` + **`60/60` Node parity (`fail 0`, `skipped 0`)**, `crossrev` **`11/11` identical** (`0` declared, `182 s`, cold `0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,567 s`, cold `0`), warm G1 **`113/113` equal** (`problems 0`, `272 s`, cold `0`), privacy scan `0/0/0/0`. (Preserved prior attempts under `stack-viz-docs-20261212/out` and `stack-a-viz-docs-replay-20261212/out` hit `300 s` wall caps on `test_cycle_kind.py` under shared-host `load 55–62`; zero code defects.)
- **Scheduled cold nightly (`20261213`):** `/mnt/workspaces/Cells/nightly/20261213/verdict.json` **PASSED** on `7813b80b9` (`tiers_exit = 0`, `changed = []`, `map_verdict = "passed"`, `526` traced).

## D501: `visualizer` head 3 (`ce46d7fde`) and Lean FR-89 verification update (`67780b509`) landed; stale `selection-stopped` marker cleared after passing `20261213` nightly

2026-12-13.

- **Stale `selection-stopped` cleared after `20261213` cold nightly pass:** `/mnt/workspaces/Cells/gate-cache/selection-stopped` (written `2026-12-12` on a single `300 s` `strace` timeout in `tests/unit/test_rotary_load_free_rotors.py`, `0` assertion failures) was cleared with written explanation in `/mnt/workspaces/Cells/nightly/20261212/selection-stopped.cleared-20261213.txt` after cold nightly `20261213` (`7813b80b9`, `/mnt/workspaces/Cells/nightly/20261213/verdict.json`) passed (`tiers_exit = 0`, `changed = []`, `map_verdict = "passed"`, `526` traced) and published a fresh `cells.scope_map@3` to `/mnt/workspaces/Cells/gate-cache/scope-map.json`.
- **`visualizer` head 3 (`origin/visualizer` `62bbacd49` → `ce46d7fde`, `59` files strictly under `visualizer/`, `0` `src/` files):**
  - Adds `process.cpuUsage()` CPU-time bounds beside the `120 s` safety wall cap in `visualizer/tests/spatial_replay.test.mjs`, prioritized `gridCheck().first()` field-row verification order in `visualizer/src/spatial/grid_reader.js` and `package.js` (`3` watched files total; zero format, schema, verdict, or engine changes), and the view's flagella, many-whole-cells, live-field-following, and unlisted demonstration package round (`129/129` browser `3,500/3,500`, `1,173` `npm test`, `183/183` site check).
  - **Governed non-`src/` scoped Lane A gate (`/mnt/workspaces/Cells/gate-viz-62bbacd49-20261213/out2/{stack.json,stack.log,gate/gate.log}`, D223/D229/D358):** **PASS (`done = 0`, `9.8 min`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact landing tree `980189f9050c` verified identical to gated trial `0d0cc195b6bc` on `main` `7d0f1b340`):** `preflight` 0, IDs `12,278 → 12,278` (`0` additions, `0` missing), pre-lock `7/7` + **`60/60` Node parity (`fail 0`, `171.0 s`)**, `strace`-selected Tiers 1+2 **`101/101` `0 changed`** (`94` ran + `7` reused, `353 s`, cold `0`), privacy scan `0/0/0/0`. (Preserved `out` timed out solely on `test_cycle_kind.py` during a host `load 34` burst; zero defects.)
- **Lean FR-89 verification merge (`lean-fr89-landed-20261212` `59ea2ea0c` → `67780b509`, `9` files strictly under `lean/`):**
  - Clears both historical FR-89 numerical range failures (`saturable-reaction-balance`, `reaction-equilibrium-spectral-bound`) in `lean/claims.json` and claim records after replaying the published D499 CPU fix (`2fa76c45e`), and adds `lean/checks/saturable_reaction_range.py` plus linear reaction extent proof in `ReactionSpectralBound.lean`.
  - Verified via `/mnt/workspaces/Cells/lead-tools/lean-ready.sh 59ea2ea0c /mnt/workspaces/Cells/lean-fr89-landed-20261212 HEAD`: **`GO`** (`Lane B gate done = 0` on exact tip, empty patch, clean trial merge, `9` `lean/`-only files, privacy `0/0/0/0`).

## D502: Engine Stack 1 landed — FR-84 Phase 2d increment grid (`851c4feb9`), FR-65/FR-73 Phases A0 & A2 (`e0366122e`), and FR-91 liquid replacement beside site internalisation (`3874113c8`)

2026-12-13.

- **Head 1 — FR-84 Phase 2d increment-form 3D continuum grid storage (`fr84-increment-grid` `683755254` → `851c4feb9`, `16` files, `0` new test files):**
  - Adds opt-in `grid.storage_mode = "increment"` and per-species `baseline_concentration_mM` (`docs/MOVING_FIELD_EXCHANGE_INCREMENT_GRID_DESIGN.md`) across `src/cells/numerics/continuum_grid.py` (additive increment-form ADI-CN, cancellation-free change-scale energy, widened centered split-log guard `V/2 <= base <= 2V` & `|(base - V) + d| <= V/2` closing Lean Finding 3 with `17/17` near-unit controls on NumPy & JAX CPU), `continuum_field_exchange.py` (increment staging/unstaging & `27` audited non-species A7 `entity_sum` sites), `pump_composite_spec.py`, `pump_composite.py`, `live_session.py`, `operator.continuum_field_exchange@1.md`, `src/cells/records/continuum_replay.py` (pure-host zero-JAX baseline+increment display reconstruction preserving direct debit fields, closing Lean Finding 1a), and `validation/spatial_replay/wave2_coupled_swimmers.py`.
  - Lifts the `55,000 mM Water` 1-ULP total-inventory ceiling at `V_vox = 1 pL, D_Water = 2e-9 m^2/s` (`field_grid_energy = 2.57e-14 pJ`, `water_mat = 3.31e-23 fmol` vs `"total"` refusal). Independent 2-round review (`/mnt/workspaces/Cells/fr84-increment-grid-review-20261212/REVIEW.md`: **`APPROVE`**; `6/6` `0`-byte D148 static absence, `60/60` deep-uptake `0.0`); Lean's `checks/field_increment_native.py` and `checks/field_increment.py` both exit **`0`**.
  - **D224 test-cost note:** `+11` IDs across `test_spatial_replay_recorder.py` (`+0.28 s` pure-host), `test_species_exchange.py`, `test_species_reactions_view.py`, and Tier 3 `test_rotary_load_restart.py` / `test_secreted_species_runs.py` (`0` new test files).
- **Head 2 — FR-65/FR-73 Phases A0 & A2 (`fr65-fr73-phase-a2` `d908c0e6a` incl. `fr65-fr73-phase-a0` `1c8cbd2c1` → `e0366122e`, `17` files, `0` new test files):**
  - **Phase A0 (`1c8cbd2c1`, Round 2 [review](/mnt/workspaces/Cells/fr65-fr73-phase-a0-review-20261212/REVIEW.md) `APPROVE`, `11/11` `0`-diff D148 jaxprs):** adds grounded-finite field refresh (`field_gauge_mask`, `field_offset_free`), $O(N)$ diagonal multi-gauge block refresh lifting `FIELD_INPUT_NODE_CAP = 64` (`N = 128` `0.0` diff, `0` Cholesky ops), shared arbitrary-$\sigma > 0$ `src/cells/numerics/buffered_volume_gauge.py` (`<= 9.43e-16` primal / `<= 2.02e-16` `jax.grad` vs 80-digit `Decimal` & `scipy.integrate.quad`; Lean `checks/volume_gauge.py` PASS), and `docs/GROWTH_DIVISION_MOVING_FIELD_DESIGN.md`.
  - **Phase A2 (`d908c0e6a`, Round 1 [review](/mnt/workspaces/Cells/fr65-fr73-phase-a2-review-20261212/REVIEW.md) `APPROVE`, `16/16` `0`-diff D148 jaxprs):** adds dynamic `view.membrane_area` osmotic conductance (`VIEW_READS`/`SCOPED_READS`) and opt-in `"buffered_osmolarity": true` (`BufferedWater` subclass using `buffered_volume_gauge.py`, `2` audited non-species A7 `entity_sum` sites) on `cells.operator.ideal_osmosis_linear_compliance_water@1`, updating `species_registry.py`, `operator.ideal_osmosis_linear_compliance_water@1.md`, `composition_matrix.py`, and `docs/PUMP_COMPOSITE.md`.
  - **D224 test-cost note:** `+10` IDs across `test_surface_field.py`, `test_pump_composite_adapter.py` (`11.16 s`), `test_rapid_binding_kernel.py` (`16.79 s`), and Tier 3 `test_pump_composite_water.py` (`0` new test files).
- **Head 3 — FR-91 single liquid replacement beside surface site internalisation (`fr91-routing-site-internalisation` `2559c37ad` → `3874113c8`, `5` files, `0` new test files):**
  - Scoped fail-closed admission (`_is_equal_volume_replacement_node`, `admitted_site_internalisations` in `src/cells/operators/liquid_routing.py`, updating `composition_matrix.py` & `docs/PUMP_COMPOSITE.md`, zero runtime kernel edits) for events-only instantaneous equal-volume single-node liquid replacement beside outward-patch neutral-ligand `cells.operator.site_occupancy@1` internalisation (preserving `site_bound_fmol`, `site_internalised_fmol`, and intracellular stocks bit-for-bit across replacement, with `<= 4.44e-16 pJ` from-scratch energy closure, SciPy `DOP853` ODE agreement `<= 5e-7`, and exact event-time snapshot/restart parity; flows, `neutral_arrival_labels@1`, `site_sets`, charged ligands, collectors/node-to-node links on the node, and touching faces remain refused).
  - Independent Round 1 non-builder review: **`VERDICT: APPROVE`** (`0` blockers across 8 adversarial probe suites, `0` dropped test IDs).
  - **D224 test-cost note:** `+2` IDs across Tier 1 `test_liquid_routing_wash_form.py` (`+1.39 s` cold 1-core, `11.32 s` total) and Tier 2 `test_site_occupancy_stage.py` (`+12.35 s` cold 1-core, `43.44 s` total; `0` new test files).
- **3-head Lane A full `src/` stack gate (`/mnt/workspaces/Cells/stack-engine1-inc-a0a2-fr91-20261213/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `30.0 min` total, `PRELOCK=lane`, all three merge trees `c7eaaf0831b7`, `4953f64fd98d`, and `76e365c5bc88` verified bit-for-bit identical to gated trial snapshots `M1`–`M3` / top `ef2401c7423b` on `main` `ab4b3e59a`):** `preflight` 0, `ruff` 0 (`28` `.py` files), IDs `12,278 → 12,301` (`+23` additions only, `0` missing), pre-lock `16/16` (`cold 0`), `crossrev` **`11/11` identical** (`0` declared, `214 s`, `cold 0`), Tiers 1+2 **`527/527` `0 changed`** (`511` ran + `16` reused, `1,152 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `173 s`, `cold 0`), privacy scan `0/0/0/0`.

## D503: Engine Stack 2 landed — FR-65/FR-73 Phase A1 `cells.operator.cell_growth@1` (`065a51bc6`) and public frozen-snapshot Demo A Spatial Replay v2 package (`d87680e85`)

2026-12-13.

- **Head 1 — FR-65/FR-73 Phase A1 continuous cell growth & online `LiveMotorSession` drag scaling (`fr65-fr73-phase-a1` `6b252ede5` → `065a51bc6`, `18` files, `+4,526 / -237`, `0` new test files):**
  - Adds `cells.operator.cell_growth@1` (`src/cells/operators/cell_growth.py`, `docs/library/cells/operators/operator.cell_growth@1.md`, `docs/library/GLOSSARY.md`, `docs/library/README.md`, `src/cells/records/run_view.py`): exact Strang half-step cell volume/area/capacitance/channel-abundance growth (`rod_constant_radius`, `isotropic_sphere`, `explicit`), buffered/unbuffered chemical dilution work & ledger bridge via `buffered_volume_gauge.buffered_volume_change_pJ` on representable stored endpoints (`base + (inc + d)` — closing Lean Finding 2; Lean `checks/cell_growth_accounting.py` exits **`0`** with `0.0 pJ` composite residual on `2×16 s` and `32×1 s` in NumPy & JAX CPU), Mode 1 (`dissipated_heat`) and Mode 2 (`electromechanical_work`) fixed-charge capacitance relaxation with grounded-finite `Q_c + Q_o = 0` parity, dilute-suspension `max_voxel_volume_fraction` guard supporting both `"total"` and `"increment"` continuum grids (closing Lean Finding 1b), and live coexistence with `continuum_field_exchange@1`, `local_species_reactions@1`, `membrane_entity_state@1`, `rapid_proton_buffer@1`/`rapid_binding@1`, and coupled rotors (`pump_composite.py`, `continuum_field_exchange.py`, `buffered_proton_composition.py`, `species_common.py`, `species_reactions.py`, `liquid_routing.py`, `validation/regions/readouts.py`, `validation/tissue/composition_matrix.py`, `docs/PUMP_COMPOSITE.md`).
  - Extends `cells.execution.live_session.LiveMotorSession` (`src/cells/execution/live_session.py`) with compile-once (`compile_count == 1`) online growth-rate updates and `spherocylinder_grand_resistance` Stokes-drag scaling.
  - Scopes `species_common.check_volume_changers` to `admitted=(WATER,)` by default, opting `cell_growth@1` in strictly for `local_species_reactions@1` (keeping `species_regulated_availability@1/@2`, `species_turnover@1`, and `templated_polymerisation@1` fail-closed against `cell_growth@1` with exact preserved refusal wording) and classifies `cell_growth@1` in fail-closed `REFUSED` in `validation/regions/readouts.py` (fixing the two Tier 1+2 catches from preserved attempt `out2`).
  - **D224 test-cost note:** `+7` IDs across Tier 1 `tests/unit/test_pump_composite_writers.py` and Tier 3 `tests/unit/test_rotary_load_restart.py` (`0` new test files; `tests/species_sum_entity_sums.json` audited).
- **Head 2 — Public frozen-snapshot Demo A Spatial Replay v2 package (`demo-a-public-package` `e913878ed` → `d87680e85`, `8` files, `760 KB`):**
  - Records `visualizer/tests/engine-packages/coupled-bioenergetic-swimmers/` (`7` untouched recorder files + 1-row provenance entry in `visualizer/tests/engine-packages/README.md`) from clean frozen snapshot `/mnt/workspaces/Cells/demo-a-frozen-20261213/snapshot` of `f4996e40f` (`clean: true`, `frozen_snapshot: true`, `visibility: "public"`, `licence: "MIT"`, title `"Coupled bioenergetic swimmers in a buffered 3D field"`, recorder `0.4.0`, `max_3d_divergence_fmol = 9.77e-18`, `min_overlap_sigma = 0.806`, `1` periodic wrap, `1` axial reflection). Validated **`0` problems / `0` notes** by both Python `check_replay_package.py` and Node JS reader (`checkPackage` + `openPackage` + `stagingRefusal: null` + `run.verify()` + `framesAt`), ready for the visualizer lane to refresh the Engine map and add `coupled-bioenergetic-swimmers` to `visualizer/data/site/packages.json`.
- **2-head Lane A full `src/` stack gate (`/mnt/workspaces/Cells/stack-engine2-a1-bug1-demoa-20261213/out3/{stack3.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `26.4 min` total, `PRELOCK=lane`, both merge trees `59dc68baa6c6` and `c9657cc2bb51` verified bit-for-bit identical to gated trial snapshots `M1` & `M2` / top `a4b1409f7bfc` on `main` `f4996e40f`):** `preflight` 0, `ruff` 0 (`13` `.py` files), IDs `12,301 → 12,308` (`+7` additions only, `0` missing), pre-lock `8/8` (`120 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `168 s`, `cold 0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,127 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `167 s`, `cold 0`), privacy scan `0/0/0/0`. (Preserved prior attempts: `out` identified Bug #1's 14 by-design `LocalSpeciesReactions` `.checked_step.txt` JAXPR diffs for its solo `CROSSREV_EXPECTED` gate; `out2` passed `525/527` and bisected the two `readouts.py`/`check_volume_changers` catches fixed in `6b252ede5`.)

## D504: Bug #1 landed — mask unused passive exponentials in `species_reactions.py` (`036747b85`)

2026-12-13.

- **Engine fix (`species-reactions-passive-guard` `d7bcb85bc` → `036747b85`, `2` files, `+396 / -23`, `0` new test files):**
  - Masks unused passive exponentials in `src/cells/operators/species_reactions.py` (`route_rates` via `passive_active = net.passive & (net.passive_scale > 0.0)`, preserving `-0.0` signed-zero D148 parity on `reactions_idle`, and `half_step_terms` computing `end_affinity` via `species_sum` without an unused `exp` evaluation), eliminating NumPy floating-point overflow warnings and `0 * inf = NaN` corruption on driven-only (`k_passive == 0`) or switched-off (`multiplier == 0`) passive routes at large standard chemical potential differences (e.g. `+1400 RT`) while leaving every active route and every qualified world's physical fields bitwise unchanged.
  - **Independent 2-round non-builder review (`VERDICT: APPROVE` on `d7bcb85bc`):** Round 1 caught the switched-off passive `multiplier == 0` at `+1400 RT` case; Round 2 verified `0` blockers, `0` non-blockers, all adversarial probes clean under warnings-as-errors, and `0-ULP` D148 parity across all 11 crossrev worlds (`0/0/0/0` privacy).
  - **D224 test-cost note:** `+1` ID in Tier 1 `tests/unit/test_species_reactions.py` (`0` new test files; whole changed file `4.1 s` prelock budget).
- **Solo Lane A full `src/` gate (`/mnt/workspaces/Cells/gate-bug1-20261213/{crossrev-expected.txt,out/gate.log}`):**
  - **PASS (`done = 0`, `32.9 min` total, `PRELOCK=lane`, merge tree `ef9f80efc477` verified bit-for-bit identical to gated trial snapshot `snap-head` `467b276b5eec` on `main` `084d8e720`):** `preflight` 0, `ruff` 0 (`2` `.py` files), IDs `12,308 → 12,309` (`+1` addition only, `0` missing), pre-lock `8/8` (`163 s`, `cold 0`), `crossrev` **`8/11` identical + `3/11` exact match to the `14` declared by-design `LocalSpeciesReactions` `.checked_step.txt` JAXPR files** (`reactions` [9], `acceptances` [1], `replication` [4], `226 s`, `cold 0`), Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,384 s`, `cold 0`, observational `shadow-audit` `clean_pass`), warm G1 **`113/113` equal** (`problems 0`, `200 s`, `cold 0` — confirming D148 bitwise field & verdict invariance across all qualified worlds), privacy scan `0/0/0/0`.

## D505: Engine Stack 3 landed — `cell_growth` 1-ULP voxel-cap fix (`468b1915d`) and FR-90 `local_species_reactions@1` + `isopotential_partition@1` composition (`0e567014f`)

2026-12-14.

- **Head 1 — `cell_growth` 1-ULP XLA reciprocal-division fix (`cell-growth-voxel-cap-fix` `179818871` → `468b1915d`, `2` files, `+51 / -3`, `0` new test files, `0` new test IDs):**
  - Resolves Lean's D503 finding on `src/cells/operators/cell_growth.py::max_voxel_volume_fraction` (where XLA:CPU lowered vector division `vox_vol / p.field_voxel_volume_pL` into reciprocal multiplication and still folded scalar division by a compile-time-constant denominator into reciprocal multiplication under fixed-`p` `jax.jit`). Evaluates `xp.max(vox_vol) / denom` with `jax.lax.optimization_barrier(denom)` on JAX (and aligns host init `check_dilute_volume_fraction_at_init` to `np.max(vox_vol) / g.voxel_volume_pL`).
  - Adds a compact regression check inside `tests/unit/test_pump_composite_writers.py` (`0` new IDs) covering both exact equality (`3/32`) admission and 1-ULP overshoot (`nextafter(0.0032768, inf) / 0.032768 > 0.10`) refusal across `"total"` and `"increment"` storage in NumPy, runtime-`p` CPU JAX, and constant-`p` CPU JAX. Lean independently verified `179818871` across all 5 execution modes (`60/60` decisions and `60/60` reported fractions, `8/8` ordinary growth checks unchanged, `/mnt/workspaces/Cells/lean-voxel-jit-20261213/`).
- **Head 2 — FR-90 `local_species_reactions@1` + `isopotential_partition@1` composition (`fr90-reactions-partition` `2650d68ff` → `0e567014f`, `9` files, `+856 / -76`, `0` new test files):**
  - Admits `cells.operator.local_species_reactions@1` beside equal-volume (`volume_fraction == 0.5`) symmetric `cells.operator.isopotential_partition@1` divisions in either operator order (1-generation and 2-generation, driven and passive mass-action reactions, frozen retired-parent accumulators, idle pending daughter slots, exact conserved totals and energy accounting across checkpoints/restarts at the split time), updating `src/cells/operators/species_reactions.py`, `docs/library/cells/operators/operator.local_species_reactions@1.md`, `validation/tissue/composition_matrix.py`, and `docs/PUMP_COMPOSITE.md`.
  - Independent non-builder review verified `0` scientific, numerical, conservation, D148, or fail-closed defects across all 8 adversarial probe suites (`23/23` fail-closed refusals, `5/5` exact SHA-256 D148 jaxprs, bitwise parity across both operator orders, 1-gen/2-gen/staggered 2-gen/disk-snapshot restarts).
  - **D224 test-cost note:** `+5` added IDs and `2` declared intentionally lifted refusal IDs (`tests/unit/test_species_reactions_refusals.py::test_providers_and_closers_of_what_it_reads_as_declared_are_refused[bridge]` and `[partition]`, net `+3` IDs) across `tests/unit/test_partition.py`, `tests/unit/test_partition_runs.py`, `tests/unit/test_species_reactions.py`, and `tests/unit/test_species_reactions_refusals.py` (`0` new test files).
- **2-head Lane A full `src/` stack gate (`/mnt/workspaces/Cells/stack-engine3-voxel-fr90-20261213/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `25.1 min` total, `PRELOCK=lane`, both merge trees `c7421b20df6e` and `43f9da88cfdd` verified bit-for-bit identical to gated trial snapshots `M1` & `M2` / top `8be2eb900896` on `main` `b0a70fa56`):** `preflight` 0, `ruff` 0 (`9` `.py` files), IDs `12,309 → 12,312` (`+5` additions, `2` declared lifted removals, `0` missing), pre-lock `11/11` (`113 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `147 s`, `cold 0`), Tiers 1+2 **`527/527` `0 changed`** (`516` ran + `11` reused, `1,070 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `175 s`, `cold 0`), privacy scan `0/0/0/0`.
- **Overnight scheduled controls noted for follow-up:**
  - `nightly/20261214` (`b0a70fa56`): `522/527` passed; all `5` changed files (`test_assembly_lineages_kernel.py`, `test_kind_ledgers.py`, `test_rotary_load_free_rotors.py`, `test_site_occupancy_controls.py`, `test_site_occupancy_vector.py`) hit `300 s` `strace` timeouts (`0` assertion failures), setting `selection-stopped` (non-`src/` gates fall back to full tiers until next clean nightly).
  - `weekly/20261213` Tier 3 (`7813b80b9`): caught a real test-only cache-invalidation interaction in `tests/unit/test_surface_pump_v3_gates_equivalence.py::test_without_channels_reproduces_resolved_pump_tissue_2[ARS222]` (Item 5's `_STRUCTURE_CACHE` in `surface_pump_v3.structure()` was populated on line 137 before `monkeypatch.setattr(surface_pump_v3, "crossing_junctions", ...)` on line 138, leaving Fix (A) active with its documented `1.17e-7` difference vs `@2`; zero engine physics defect), plus `test_proton_buffer_kind.py` reaching `18/19` at the `1,800 s` cap and reflecting FR-80's intentional removal of `test_a_buffered_held_bath_is_refused`. Queued for a clean fix + Tier-3 record refresh.

## D506: Lean D505 verification merge (`1be032002`) and `visualizer` head 4+5 (`500012722`) landed

2026-12-14.

- **Lean D505 verification merge (`lean-d505-replay-20261214` `beedb149b` → `1be032002`, `37` files strictly under `lean/`):**
  - Replays published D502–D505 on `6c43294dd` (`voxel_cap` `60/60` decisions & fractions across all 5 NumPy/JAX modes clearing the D503 voxel-limit entry, `cell_growth_accounting` `8/8`, `volume_gauge` `5/5`, `reaction_division` `0.0 fmol` delta in NumPy & JAX, `passive_cycles` `3.33e-16`, plus `GroundedCapacitor.lean` and `VoxelVolumeFraction.lean` proofs and fish taurine swelling-loss references). Brings Lean 4.19 formal coverage to **`171` verified claims** (`164` numerical checked, `46` axiom checks; **`75/75` standalone laws & `38/38` operators — 100% coverage**).
  - Verified via `/mnt/workspaces/Cells/lead-tools/lean-ready.sh beedb149b7e4c2f6f4afecf6956788e76a4acad6 /mnt/workspaces/Cells/lean-d505-replay-20261214/qualification HEAD`: **`GO`** (`Lane B gate done = 0` on exact tip, `527/527` `0 changed`, empty patch, clean trial merge, `37` `lean/`-only files, privacy `0/0/0/0`).
- **`visualizer` head 4+5 (`origin/visualizer` `d7ab91acd` holding head 4 `54fb4c5cc` → `500012722`, `228` files strictly under `visualizer/`, `0` `src/` files):**
  - Adds the 3D field volume view (amber volume & eaten mode with body-depth occlusion), six unlisted demonstration packages, the scale Machines bench for *E. coli* and the planarian, Demo A (`coupled-bioenergetic-swimmers`) listed in `visualizer/data/site/packages.json` (packed from `visualizer/tests/engine-packages/coupled-bioenergetic-swimmers/`), comparison card wording fixes, `tools/check_site.mjs` Referer-based late-fetch guard (`240/240`), and the Engine map / Laws library / cards refreshed at `6c43294dd` (`354/354` engine files placed, `119` pieces adding `cells.operator.cell_growth@1`; note for the record that the map's Lean index reads `166` claims from `6c43294dd` and will pick up `171` from `1be032002` at the next refresh). Owner confirmed on 14 December that head 4's one-column Layers legend layout stays as built.
  - Only `1` watched file touched (`visualizer/package.json`, npm scripts only; zero format, schema, reader, or engine changes). Lane verified `129/129` release browser scenarios (`3,545/3,545` rows), `1,191` `npm run test:release` (`0` failed), `240/240` site check, privacy `0/0/0/0`.
  - **Governed non-`src/` Lane A gate (`/mnt/workspaces/Cells/gate-viz-d7ab91acd-20261214/out/{stack.json,stack.log,gate/gate.log}`, D223):** **PASS (`done = 0`, `35.2 min` total, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto` falling back to full tiers due to `nightly/20261214` `selection-stopped`, exact landing tree `0bc475c77a1b` verified identical to gated trial `100e44bd0edf` on `main` `1be032002`):** `preflight` 0, IDs `12,312 → 12,312` (`0` additions, `0` missing), pre-lock `7/7` + **`60/60` Node parity (`fail 0`, `317.8 s`)**, full Tiers 1+2 **`527/527` `0 changed`** (`520` ran + `7` reused, `1,602 s`, `cold 0`), privacy scan `0/0/0/0`.

## D507: D506 docs sync (`2ca510ceb`) and `surface_pump_v3` `_STRUCTURE_CACHE` monkeypatch guard (`846d84d1a`) landed

2026-12-14.

- **Head 1 — D506 documentation synchronization (`docs-sync-d506` `50b2d666e` → `2ca510ceb`, `2` files, `+69 / -35`):**
  - Brings `docs/FEATURE_REQUESTS.md` and `docs/ROADMAP.md` level with `PROGRESS.md`, `docs/CURRENT_PLAN.md`, and `docs/DECISIONS.md` through D506 (`FR-11`, `FR-12`, `FR-65`, `FR-73`, `FR-84` Phase 2d `851c4feb9`, `FR-89` Bug #1 `036747b85`, new `FR-90` `0e567014f` and `FR-91` `3874113c8`, Demo A `d87680e85`, `visualizer` heads 2–5 `1088dbab1`/`ce46d7fde`/`500012722`, and Lean `171` claims / `75/75` laws / `38/38` operators at `1be032002`). Verified `189/189` relative/anchor links, `48/48` SHAs, `11/11` tags, `33/33` file paths, spelling guard `1/1`, privacy `0/0/0/0`.
- **Head 2 — `surface_pump_v3` `_STRUCTURE_CACHE` monkeypatch guard (`tier-hygiene-cache-fix` `6d235bcfa` → `846d84d1a`, `1` file in gated tree, `+9 / -0`):**
  - Resolves the `weekly/20261213` Tier-3 test-only failure in `tests/unit/test_surface_pump_v3_gates_equivalence.py::test_without_channels_reproduces_resolved_pump_tissue_2[ARS222]` by recording `_DEFAULT_CROSSING_JUNCTIONS` and `_DEFAULT_FLOATING_NODES` sentinels in `src/cells/models/surface_pump_v3.py` and returning `None` from `_structure_cache_key` whenever either helper is monkeypatched (preserving cache hits and exact `0-diff` JAXPR on unpatched runs; all 3 solver arms pass `3/3` in `78.48 s`, `test_surface_pump_step_checks.py` `47/47`).
  - Note: `stack-build` (`scripts/gates/gate_steps.py:901`) intentionally preserves `main`'s `tests/test_tiers.json` unless `measured` fold files are supplied, so the `test_rotary_load_free_rotors.py` (`168.23 s` cold 1-CPU) Tier-2 → Tier-3 relocation is kept separate for a direct non-`src/` `gate.sh` run (`nightly/20261214` forensics confirmed the other 4 timeouts were normal `20–83 s` files caught on one contended physical core; `weekly/20261213` forensics confirmed `test_proton_buffer_kind.py` passed `#1–#18` in `1,501.5 s` before `#19` hit the `1,800 s` cap at `298.5 s`).
- **2-head Lane A full `src/` stack gate (`/mnt/workspaces/Cells/stack-hygiene-docs-20261214/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `24.8 min` total, `PRELOCK=lane`, exact gated trial commits `2ca510ceb` [tree `7df71aa253a0`] and `846d84d1a` [tree `590050a42fc7`] landed bit-for-bit on `main` `342924a86`):** `preflight` 0, `ruff` 0 (`1` `.py` file), IDs `12,312 → 12,312` (`0` additions, `0` missing), pre-lock `7/7` (`108 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `148 s`, `cold 0`), Tiers 1+2 **`527/527` `0 changed`** (`520` ran + `7` reused, `1,066 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `162 s`, `cold 0`), privacy scan `0/0/0/0`.

## D508: Tier-2 relocation of `test_rotary_load_free_rotors.py` to Tier 3 landed (`5309880ae`)

2026-12-14.

- **Tier-2/3 manifest hygiene (`tier-relocate-free-rotors` `223e81d3a` → `5309880ae`, `1` file `tests/test_tiers.json`, `+8 / -8`):**
  - Relocates `tests/unit/test_rotary_load_free_rotors.py` (`168.23 s` cold 1-CPU baseline, `263–300 s` under `strace`, `2` timeouts in `3` recent nights) from Tier 2 to Tier 3 (`317` Tier 1 / `209` Tier 2 / `97` Tier 3; `526` Tiers 1+2, `623/623` files total, `0` IDs removed) ahead of the `02:30 UTC` `20261215` cold nightly so the nightly can pass cleanly and clear `selection-stopped`.
  - Gated directly via non-`src/` `scripts/gates/gate.sh` (bypassing `stack-build`'s intentional `tests/test_tiers.json` reset at `scripts/gates/gate_steps.py:901` noted in D507).
- **Direct non-`src/` Lane A gate (`/mnt/workspaces/Cells/gate-tier-relocate-20261214/out/gate.log`):**
  - **PASS (`done = 0`, `22.5 min` total, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=off`, merge tree `6e4699698144` verified bit-for-bit identical to gated snapshot `223e81d3a` on `main` `6b3d71c01`):** `preflight` 0, IDs `12,312 → 12,312` (`0` additions, `0` missing), pre-lock `7/7` (`107 s`, `cold 0`), full Tiers 1+2 **`526/526` `0 changed`** (`519` ran + `7` reused, `1,240 s`, `cold 0`), privacy scan `0/0/0/0`.

## D509: FR-65/FR-73 Phase B1 `cells.operator.moving_slot_division@1` (`91414880c`) and Continuum/Replay/Lean-order review fixes (`434ed804d`) landed

2026-12-15.

- **Head 1 — FR-65/FR-73 Phase B1 static-shape dormant-slot both-daughters division (`fr65-fr73-phase-b1` `fa1716007` → `91414880c`, `25` files, `0` new test files):**
  - Adds `cells.operator.moving_slot_division@1` (`src/cells/operators/moving_slot_division.py`, `docs/library/cells/operators/operator.moving_slot_division@1.md`, `TransporterMovingSlotDivision`, `RotaryMovingSlotDivision`) with Option-2 monotonic slot awakening (`division_active_cell_mask` / `outside_mask` `0 -> 1`, fixed-shape `DivisionEventPayload` + `apply_division_event`), exact conserved volume/area/capacitance/channel/gate/species/fixed-charge/`cycle_capacity`/`rotor_count` splits, exterior counter-ion plate-charge split (`H_div = 0.0`, `Delta U_cap = 0.0`, `Q_c + Q_o = 0`), `proton_buffer` lifecycle metadata (`PartitionRole` imported via `cells.modules`), dormant-port static masking across both `"total"` and `"increment"` 3D continuum storage (`dormant_ports_operator` & `dormant_increment_operator`, explicit `UNSUPPORTED_COMP` for Phase 2c options), `DormantLocalSpeciesReactions` / `DormantExtendedLocalSpeciesReactions`, `cell_growth` dormant masking, `OPTIONAL_VIEW_FIELD_AXES` in `run_view.py` + `ALL_VIEW_FIELD_AXES` in `declarations.py`, `validation/regions/readouts.py`, `validation/tissue/composition_matrix.py`, `docs/PUMP_COMPOSITE.md`, and audited `tests/species_sum_entity_sums.json`.
  - **2-round independent non-builder review ([REVIEW.md](/mnt/workspaces/Cells/fr65-fr73-phase-b1-review-20261214/REVIEW.md): Round 2 `APPROVE`):** closed Round 1 Blockers 1–3 (fixed-charge zero-guard `A1–A4`, **7/7 exact 0-diff SHA-256 JAXPRs** vs base including standalone FR-89, `storage_mode="increment"` dormant support & `24/24` Phase 2c refusals, `4×2×2` `140 mM K+` grid `|field_grid_energy| = 1.15e-22 pJ`, compiled `N_max = 4` simultaneous divisions `compile_count == 1`, `len(DEVICE_CHECKS) = 23 <= 31`, 0-ULP checkpoint/restart parity, `0 findings over 25 pages` on `library_pages.py --check`, plus prelock surface/run_view/declarations alignment).
  - **D224 test-cost note:** `+11` IDs (`+3` in `tests/unit/test_pump_composite_writers.py` [whole file `43.71 s` cold 1-CPU], `+1` in Tier 3 `tests/unit/test_rotary_load_restart.py`, `+1` in `tests/unit/test_pump_composite_kinds.py`, and `+6` auto-parametrized in `tests/unit/test_kind_lifecycle_roles.py` [`5.17 s`]; `0` new test files, `0` removed IDs).
- **Head 2 — External review Continuum/Replay fixes (Findings 2, 5, 6, 9, 10) + Lean shared-voxel dilute-cap order invariance (`review-continuum-replay-fixes` `b60b27fb8` → `434ed804d`, `6` files, `0` new test files):**
  - **Finding 2 (`continuum_grid.py::_gaussian_3x3x3_stencils`):** per-axis log-sum-exp shift + fail-closed `NaN` on invalid rows, eliminating narrow-Gaussian underflow onto voxel 0 (`3×3×1` `(1,1,50) µm`, `sigma=0.5 µm`, `z: 25→1 µm` stays exact `2.0 mM` on `"total"` and `"increment"`).
  - **Finding 5 + Lean `ce42d867e` `order` finding (`cell_growth.py`, `continuum_field_exchange.py`):** enforces standalone runtime `max_dilute_volume_fraction` across all total/increment/disjoint/overlapping/buffered/dormant variants (preserving 0-diff D148 static absence when `max_dilute_volume_fraction is None`), with exact `Fraction` host-init accumulation and barrier-guarded canonical `(idx, val_hi, val_lo)` segmented `TwoSum`/`TwoProd` runtime accumulation (`Lean field_observations.py` **6/6 sections PASS** incl. `order` **`72/72`**; D505 `voxel-cap` **`60/60`** across all 5 execution modes).
  - **Finding 6 (`continuum_replay.py::_extract_cell_intra_and_pH`):** computes live cell volume (`cell_volumes_pL + growth_volume_increment_pL` / `volume_increment_pL`, dormant-slot safe) for exported intracellular concentrations and fallback pH (`[2.0, 4/3, 1.0] mM` verified on finalized package readback, `0` validator problems).
  - **Finding 9 (`continuum_field_exchange.py::_evaluate_initial_increment_grid`):** direct `explicit - baseline` without mean-subtraction round-trip (preserving `[3e-17, 1.0]` & `[1e-18, 1.0] mM` at `baseline=0.0` to `0.000%` error).
  - **Finding 10 (`continuum_grid.py::_diffusion_1d_cn_substep_buffered_increment`):** increment-based explicit total transfers in equal-$D$ buffered increment mode (preserving exact `4/9 * 5e-17` amplitude at `0 ULP` error across all `face_flux_readout` modes).
  - **2-round independent non-builder review ([REVIEW.md](/mnt/workspaces/Cells/review-continuum-replay-audit-20261215/REVIEW.md): Round 2 `APPROVE`):** verified `0` blockers across all 5 findings + Lean `order` `72/72` + D505 `60/60` + weighted/growing/dormant 24-perm probes + 22 invalid/extreme fail-closed cases + D148 static absence.
  - **D224 test-cost note:** `+2` compact IDs (`tests/unit/test_spatial_replay_recorder.py` `0.16 s` call; `tests/unit/test_species_exchange.py` `3.77 s` call; `0` new test files, `0` removed IDs).
- **2-head Lane B full `src/` stack gate (`/mnt/workspaces/Cells/stack-b1-continuum-20261215/out2/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `23.5 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `91414880c` [tree `deaba583176b`] and `434ed804d` [tree `451171bb4596`] landed bit-for-bit on `main` `22af73fce`):** `preflight` 0, `ruff` 0 (`22` `.py` files), IDs `12,312 → 12,325` (`+13` additions only, `0` missing), pre-lock `12/12` (`87 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `107 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`514` ran + `12` reused, `1,025 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `154 s`, `cold 0`), privacy scan `0/0/0/0`. (Preserved prior Lane A attempts caught `test_modules_surface.py`, `run_view.py`/`SLOT_CHANGERS`/`test_species_condition_kind.py`, `test_kind_lifecycle_roles.py` IDs, `declarations.py:264`, and contended-core `300 s` timeouts on `test_cycle_kind.py`/`test_gates_gate.py`/`test_assembly_lineages_v2_population.py`.)

## D510: External review Live Session fixes (`cc39c7353`, Findings 1, 3, 13) and Host Execution fixes (`6c6c381ca`, Findings 7, 8, 14, 15) landed

2026-12-15.

- **Head 1 — External review Live Session fixes (`review-live-session-fixes` `c6a839fb9` → `cc39c7353`, `3` files, `0` new test files, `+0` IDs):**
  - **Finding 1 (`src/cells/execution/live_session.py`, `docs/GROWTH_DIVISION_MOVING_FIELD_DESIGN.md` §2.5, `tests/unit/test_pump_composite_writers.py`):** corrects `spherocylinder_grand_resistance` to the published Tirado & García de la Torre diameter aspect ratio $p = L / (2R)$ on `[2, 30]`, returns the exact isotropic Stokes sphere at $L = 2R$, and fails closed with `ConfigError` outside (`1 < p < 2` and `p > 30`), verified against independent 60-digit `Decimal` reference values with `atol=0.0` (`L=3 µm, R=0.5 µm` → axial `1.56623e-8 kg/s`, pitch `3.83785e-20 kg·m²/s`).
  - **Finding 3 (`src/cells/execution/live_session.py`, `tests/unit/test_pump_composite_writers.py`):** validates the realized schedule through `bind_step_checks` before committing `set_growth_rate`, `set_controls`, or `advance_segment`, restoring checkpoints atomically on refusal and guaranteeing exact 0-ULP offline `export_replay_spec` acceptance parity.
  - **Finding 13 (`src/cells/execution/live_session.py`, `tests/unit/test_pump_composite_writers.py`):** reconstructs restored off-grid growth event step indices from `EventGrid.exact_index` instead of `round(t / dt)`.
  - **Independent non-builder review ([REVIEW.md](/mnt/workspaces/Cells/review-live-session-audit-20261215/REVIEW.md): Round 1 `APPROVE`):** `0` blockers, `ruff 0`, privacy `0/0/0/0`, `3/3` compiled Tier-3 `cell_growth` pass, `-0.53 s` cold test delta (`+0` IDs).
- **Head 2 — External review Host Execution fixes (`review-host-execution-fixes` `e959dd327` → `6c6c381ca`, `10` files, `0` new test files, `+3` lean IDs):**
  - **Finding 7 (`src/cells/models/pump_composite.py`, `tests/unit/test_pump_composite_values.py`):** `_departing_step_starts` looks up the actual preceding step boundary from `EventGrid` instead of `t - dt`, fixing departing-occupant rate readouts across schedule transitions (`0.0019577` → exact `0.0009788682 fmol/s`).
  - **Finding 8 (`src/cells/execution/{schedule.py,windows.py,runner.py}`, `tests/unit/test_windows.py`):** pre-allocation `max_bytes` check in `prepare_control_table` falls back to $O(\text{window})$ controls whenever padded schedule expansion would exceed remaining working-memory budget (`8.2 MB` → `0 B` retained under a `2 MiB` budget, 0-ULP parity including late restarts).
  - **Finding 14 (`src/cells/kinds/transporter.py`, `tests/unit/test_cycle_kind.py`):** `_freeze_arrays` freezes cached host arrays read-only and copies public NumPy outputs so in-place caller mutation cannot alias or corrupt subsequent independent host readouts.
  - **Finding 15 (`src/cells/execution/blas_threads.py`, `tests/unit/test_blas_threads.py`):** $O(1)$ glibc `dl_iterate_phdr` `(dlpi_adds, dlpi_subs)` generation counter (`~3.9 µs`) invalidates the pinned OpenBLAS fast path whenever a shared library is loaded or unloaded at runtime.
  - **2-round independent non-builder review ([REVIEW.md](/mnt/workspaces/Cells/review-host-execution-audit-20261215/REVIEW.md): Round 2 `APPROVE`):** `0` blockers after hardening the `test_blas_threads.py` fail-closed assertion (`e959dd327`), `ruff 0`, privacy `0/0/0/0`.
  - **D224 test-cost note:** `+3` compact IDs (`tests/unit/test_pump_composite_values.py` `+1` [`0.31 s`], `tests/unit/test_windows.py` `+1` [`2.10 s`], `tests/unit/test_blas_threads.py` `+1` [`0.69 s`]; `test_cycle_kind.py` `+0` [`~0.002 s`]; `0` new test files, `0` removed IDs).
- **2-head Lane B full `src/` stack gate (`/mnt/workspaces/Cells/stack-review-wave2-20261215/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `37.5 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `cc39c7353` [tree `f0727e52daed`] and `6c6c381ca` [tree `64c2c8f1983f`] landed bit-for-bit on `main` `3dec903ee`):** `preflight` 0, `ruff` 0 (`12` `.py` files), IDs `12,325 → 12,328` (`+3` exact additions, `0` missing), pre-lock `11/11` (`306 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `210 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`515` ran + `11` reused, `1,442 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `228 s`, `cold 0`), privacy scan `0/0/0/0`.

## D511: `visualizer` head 6 (`8d966a80e` → `383585ebf`, External Review Findings 16–18, cached Eaten scales, self-contained view links, site-check cover wait) landed

2026-12-15.

- **`visualizer` head 6 (`origin/visualizer` `8d966a80ef59` → `383585ebf8e1`, `23` files strictly under `visualizer/`, `0` `src/` files, `0` watched files):**
  - **External Review Findings 16–18 (`7299a0ab3`, zero package-byte or reader changes):**
    - Finding 16: `setSelection` notifies the field (`FieldChoice.chosenChanged`) so switching or clearing a body while paused refreshes the Eaten overlay, scale, and legend immediately.
    - Finding 17: passes the selected field member through every reader query and both cache keys so multi-member packages (e.g. `field-exchange` `m1`) draw their own totals (`32 amol`, max `2.5`) instead of defaulting to `m0`.
    - Finding 18: shared `valueOffset` rule applies the half-spacing offset (`uSpEatHalf`) only to cell-centred grids, keeping node-grid values anchored on nodes (e.g. node `28` `1.25 amol`).
  - **Cached Eaten scales (`e69353de7`), self-contained view links (`fa6b1a6ba`–`2e2ded6d5`), and site-check cover wait (`d0969faf2`):** caches shared and per-body Eaten scales without hiding the cloud during selection changes; adds `charts=none`, `centre=`, `runs=`, `target=`, `up=` URL parameters and a `"Copy link"` control; waits for parsed cover status words in `visualizer/tools/check_site.mjs`.
  - **Lane verification:** `129/129` release browser scenarios (`3,571/3,571` rows), `1,191` `npm run test:release` (`0` failed, re-run after merging `3dec903ee`), `240/240` staged site check, privacy scan `0/0/0/0`. Engine map refresh will follow as a single head once `review-species-reactions-fixes` and FR-65/FR-73 Phase B2 land.
- **Governed non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-viz-8d966a80e-20261215/out/{stack.json,stack.log,gate/gate.log}`, D223):**
  - **PASS (`done = 0`, `20.8 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto` falling back to full tiers due to `selection-stopped`, exact gated trial commit `383585ebf8e1` [tree `89687153e180`] landed bit-for-bit on `main` `9314bb875`):** `preflight` 0, IDs `12,328 → 12,328` (`0` additions, `0` missing), pre-lock `7/7` (`128 s`, `cold 0`), full Tiers 1+2 **`526/526` `0 changed`** (`519` ran + `7` reused, `1,082 s`, `cold 0`), privacy scan `0/0/0/0`.

## D512: External review Species Reactions fixes (`bff63f365` → `588d11c36`, Findings 4, 11, 12) landed — completing 18/18 external review findings

2026-12-15.

- **External review Species Reactions fixes (`review-species-reactions-fixes` `bff63f365` → `588d11c36`, `2` files `src/cells/operators/species_reactions.py` & `tests/unit/test_species_reactions.py`, `0` new test files, `+1` lean ID):**
  - **Finding 4 (mixed passive + driven negative half-step heat):** enforces `nonreversing & (share >= 0.0)` in classic `LocalSpeciesReactions.half_step_terms` (matching FR-89's extended safeguard), routing negative endpoint shares to the nonnegative stage-quadrature path on both NumPy and compiled CPU JAX (standalone 4-species counterexample & FR-90 `isopotential_partition@1` parent/daughter splits).
  - **Finding 11 (passive guard distinguishing explicit zero from float64 underflow + extreme-regime hardening):** unifies `_passive_ideal_flux` and `_safe_scale_product` so explicit `k_passive == 0` / `multiplier == 0` routes remain masked without overflow while float64 scale-product underflow (`k = 1e-200`, `m = 1e-200`, `dmu0 = +400 ln 10`) falls back to log-space evaluation (recovering exact `-1.0 fmol/s` flux, or failing closed `valid=False` at `dmu0 = 2000` with zero warnings across NumPy & JAX), plus Round 2 guards on `_extended_half_step_terms` (`inf / inf`), `_passive_ideal_flux`/`_extended_route_rates` (`inf * 0.0`), classic `route_rates` (`~net.passive` masking for driven branch), and `divided_potential` (`xs = where(small, x, 0.0)`).
  - **Finding 12 (differentiable equilibrium JAX AD):** replaces non-differentiable `sign * abs` formulation with smooth signed `expm1`, restoring exact `d(extent)/dS = +0.047583333333` (`|err| = 6.94e-18`) at exact `S <-> P` equilibrium and across `2A <-> B` and `PASSIVE_SATURABLE_LAW`.
  - **2-round independent non-builder review ([REVIEW.md](/mnt/workspaces/Cells/review-reactions-audit-20261215/REVIEW.md): Round 2 `APPROVE`):** closed all 4 Round 1 extreme-regime blockers + non-blocking scale-product overflow note; verified **`0 / 872` D148 bitwise numerical differences** across 6 classic worlds + FR-89 mixed + FR-90 division (NumPy & compiled CPU JAX), exact **`14` `CROSSREV_EXPECTED` `.checked_step.txt` files** (`0` constant changes, `0` binding changes), `ruff 0`, privacy `0/0/0/0`. (Lean also independently verified `11/11` on `373fea92e`.)
  - **D224 test-cost note:** `+1` ID (`tests/unit/test_species_reactions.py::test_passive_mixed_heat_sign_and_equilibrium_autodiff`, `4.17 s` cold 1-CPU call; `0` new test files, `0` removed IDs).
- **Solo D148 Lane B full `src/` gate (`/mnt/workspaces/Cells/gate-review-reactions-20261215/{crossrev-expected.txt,out3/gate.log}`):**
  - **PASS (`done = 0`, `23.5 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commit `588d11c36` [tree `763835cb405c`] landed bit-for-bit on `main` `33a36e88a`):** `preflight` 0, `ruff` 0 (`2` `.py` files), IDs `12,328 → 12,329` (`+1` exact addition, `0` missing), pre-lock `8/8` (`63 s`, `cold 0`), `crossrev` **`8/11` sets identical + `3/11` (`reactions`, `acceptances`, `replication`) exact match to all 14 declared `LocalSpeciesReactions` `.checked_step.txt` files** (`106 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`518` ran + `8` reused, `1,037 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `203 s`, `cold 0`), privacy scan `0/0/0/0`. (Preserved prior attempts `out` and `out2` passed `crossrev` and `525/526` Tiers 1+2 while hitting an unrelated `2.0 s` wall-clock child-spawn timeout in `test_spatial_replay_recorder.py:2728` when concurrent subagents ran alongside Lane B.)
- **External review closure (2026-12-15 review of `22af73fce`):** With D509 (Findings 2, 5, 6, 9, 10 + Lean `order` `72/72`), D510 (Findings 1, 3, 7, 8, 13, 14, 15), D511 (Findings 16, 17, 18), and D512 (Findings 4, 11, 12), all **18/18** findings from the 15 December 2026 external review are now resolved, independently reviewed, gated, and landed on `main`.

## D513: FR-65/FR-73 Phase B2 (`b95005ded`) and `moving_slot_division` / `spatial_replay` hygiene fixes (`46ea58787`) landed

2026-12-16.

- **Head 1 — FR-65/FR-73 Phase B2 online moving-slot division & lineage (`fr65-fr73-phase-b2` `901e8dab85` → `b95005ded10c`, `3` files `src/cells/execution/live_session.py`, `tests/unit/test_pump_composite_writers.py`, `tests/unit/test_rotary_load_restart.py`, `0` new test files, `+2` IDs):**
  - Extends `LiveMotorSession` with compile-once online `divide_cell`, `evaluate_division_triggers`, and `advance_to(..., auto_trigger=True)` (`compile_count == 1`, `row_checks_compile_count == 1`, `len(DEVICE_CHECKS) = 23 <= 31`), CoM-preserving daughter port displacement with pre-commit dilute volume-cap validation across growth and standalone continuum modes (`"total"` & `"increment"`), dynamic `GrandResistanceCoupling` block expansion + `step_propulsion` preserving Tirado $p = L/(2R)$ on `[2, 30]` and exact isotropic Stokes sphere at $L = 2R$ (D510 Finding 1), realized `(growth, division)` schedule `bind_step_checks` validation with atomic rollback and coarse-grid division parity (`live_session_off_grid_division`, D510 Finding 3), `EventGrid.exact_index` restoration + strict fail-closed `live_division_meta.json` validation (`live_session_invalid_snapshot_meta`) and exact Gen-2+ pending-division reload without metadata (D510 Finding 13), multi-subsegment observation collection under `auto_trigger=True`, clean `slots_exhausted` (`status="incomplete"`), `cells.relations@2` lineage export (`write_relations`), 0-ULP `export_replay_spec` & `save_snapshot`/`load_snapshot` parity, and Reference 5 (`N_max = 4`, `1 → 2 → 4` simultaneous Gen-2 + `slots_exhausted`, `7` validated lives, `max|Q_c + Q_o| = 7.23e-27 C`, `field_debit_sync = 0.0`, `|energy| = 9.10e-13 pJ`).
  - **2-round independent non-builder review ([REVIEW.md](/mnt/workspaces/Cells/fr65-fr73-phase-b2-review-20261215/REVIEW.md): Round 2 `APPROVE`):** closed all 4 Round 1 blockers (pre-commit dilute volume cap, `_advance_to_auto_division` observation handling, `30/30` adversarial `live_division_meta.json` tamper/malformed refusals, Gen-2+ pending-division reload without metadata) and 3 non-blockers (`live_division=False` history/relations sync, `PropulsionMobilityCoupling` dormant refusal, uniform `end_time` boundary); verified exact **0-ULP D148 static absence** on non-dividing worlds across all `80` state & `127` observation fields, `ruff 0`, privacy `0/0/0/0`.
  - **D224 test-cost note:** `+2` IDs (`tests/unit/test_pump_composite_writers.py::test_live_motor_session_moving_slot_division_online_lineage_and_exhaustion` [`14.04 s` cold 1-CPU call] and Tier-3 `tests/unit/test_rotary_load_restart.py::test_live_motor_session_moving_slot_division_reference5_compiled` [`173.16–208.57 s`]; `0` new test files, `0` removed IDs).
- **Head 2 — Division empty-population & replay CPU-bound hygiene (`hygiene-division-replay-bounds` `a31e65953` → `46ea58787a77`, `3` files, `0` new test files, `+0` IDs):**
  - Guards `RotaryMovingSlotDivision.ledger_terms` (`src/cells/operators/moving_slot_division.py:2010–2023`) behind `if p.cycle_turns.shape[0]:` (matching lines `1046` and `1434`), eliminating `IndexError` on `external_source`-only rotors with `populations=()` while keeping identical ops/JAXPR when `populations` is non-empty; regression added inside existing `tests/unit/test_pump_composite_kinds.py` (`23/23` pass, `0` new IDs).
  - Adds optional `cpu_seconds=None` (`resource.RLIMIT_CPU`) to `bounded(...)` in `tests/unit/test_spatial_replay_recorder.py` and updates `test_many_maps_over_many_axes_cost_their_maps` (`:2733`) from `seconds=2.0` to `seconds=10.0, cpu_seconds=2` (`147/147` pass, `0` new IDs), preserving exact 2-second CPU-time regression sensitivity (independently verified killing a CPU-burn loop in `2.02 s`) while eliminating shared-load wall-clock flakes. Independent non-builder review (`REVIEW.md` Round 2): **`APPROVE`**.
- **2-head Lane B full `src/` stack gate (`/mnt/workspaces/Cells/stack-phase-b2-hygiene-20261216/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `28.3 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `b95005ded10c` [tree `85b89d0a4a11`] and `46ea58787a77` [tree `77df67391132`] landed bit-for-bit on `main` `8bc40cf37`):** `preflight` 0, `ruff` 0 (`6` `.py` files), IDs `12,329 → 12,331` (`+2` exact additions, `0` missing), pre-lock `10/10` (`140 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `144 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`516` ran + `10` reused, `1,190 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `183 s`, `cold 0`), privacy scan `0/0/0/0`.

## D514: `visualizer` head 7 (`6814fef6e` → `4493a4fe4`, Engine map / Laws library / cards refreshed at `33a36e88a`) landed

2026-12-16.

- **`visualizer` head 7 (`origin/visualizer` `6814fef6e694` → `4493a4fe468f`, `11` files strictly under `visualizer/`, `0` `src/` files, `0` watched files):**
  - Refreshes the Engine map, Laws library, and cards from `6c43294dd` to `33a36e88a` (D506–D511): `355/355` engine files placed with `0` warnings; `120` pieces (`75` laws, `6` kinds, `39` operators, `14` models) adding `cells.operator.moving_slot_division@1` (D509) in its own part and listing it on the composite model; Lean index updated from `166` to `171` claims (`1be032002`); closes head 5's open placement item by giving `src/cells/numerics/buffered_volume_gauge.py` its own numerics part referenced by both osmotic water and cell growth. Page size `6,663,703 B` (`< 6,860,000 B` cap). Note: written before D512/D513; the next refresh picks up D512 (`species_reactions.py`) and D513 (Phase B2 `live_session.py` + `moving_slot_division.py` guard).
  - **Lane verification (`eb8553bcb`):** `129/129` release browser scenarios (`3,571/3,571` rows), `1,191` `npm run test:release` (`0` failed), `240/240` staged site check, privacy scan `0/0/0/0`.
- **Governed non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-viz-6814fef6e-20261216/out/{stack.json,stack.log,gate/gate.log}`, D223):**
  - **PASS (`done = 0`, `21.0 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto` falling back to full tiers due to `selection-stopped`, exact gated trial commit `4493a4fe468f` [tree `0df6df764f0c`] landed bit-for-bit on `main` `80b91d5ee`):** `preflight` 0, IDs `12,331 → 12,331` (`0` additions, `0` missing), pre-lock `7/7` (`110 s`, `cold 0`), full Tiers 1+2 **`526/526` `0 changed`** (`519` ran + `7` reused, `1,110 s`, `cold 0`), privacy scan `0/0/0/0`.
- **Cold nightly `20261216` (`80b91d5ee`, `02:30–03:31 UTC`, Lane A):** `524/526` passed (`0` assertion failures); `tests/unit/test_cycle_kind.py` (`300.1 s`) and `tests/unit/test_gates_gate.py` (`300.0 s`) hit the `300 s` cap under `strace -f` (`~3.5×` overhead), leaving `selection-stopped` active until D515 raises the `strace`-traced nightly cap.

## D515: `strace`-aware nightly cap (`CAP=600`/`300`) and balanced 2-file Tier-3 split of `test_proton_buffer_kind.py` landed

2026-12-16.

- **Non-`src/` nightly & Tier-3 hygiene (`nightly-tier3-hygiene` `709a7b681`, `5` files, `0` `src/` files, `0` net test ID change):**
  - **`scripts/gates/nightly_tiers.sh` & `tests/unit/test_gates_gate.py`:** sets `CAP` default to `600 s` when `TRACE != 0` (covering `strace -f`'s `~3.5×` overhead on healthy `75–89 s` cold Tier-2 files) and `300 s` when `TRACE = 0`, leaving untraced `scripts/gates/gate.sh` at `--cap 300`; adds `"CAP"` to `TOOL_ENV` and checks `cap_seconds` (`600.0` vs `300.0`) inside existing `test_the_nightly_takes_a_free_lane_and_publishes_or_stops_selection` (`207/207` passed, `0` new IDs).
  - **`tests/unit/test_proton_buffer_kind.py`, `tests/unit/test_proton_buffer_kind_part2.py`, & `tests/test_tiers.json`:** splits the `19` Tier-3 tests (`1,800+ s` combined in `weekly/20261213`) into an optimal ~50/50 runtime split while keeping all `11` surviving `tests/tier3_record.json` tests in Shard 1 (`0` new `removed` blocking entries) and preserving all `19` test bodies AST-identical verbatim (`14` tests in Shard 1 + `5` FR-80/FR-84 Phase 2b tests in Shard 2; `317 / 209 / 98`, `624` test files; cold verified `14/14` & `5/5`, calibrated `~1,100–1,180 s` and `~1,030–1,060 s` quiet 1-core, comfortably below the `1,800 s` weekly cap).
- **Direct non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-nightly-tier3-hygiene-20261216/{removed-ok.txt,out2/gate.log}`):**
  - **PASS (`done = 0`, `20.3 min` total, `LANE=B`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=off`, merge tree `24421060d5bf` verified bit-for-bit identical to gated snapshot `709a7b681` on `main` `088e53f8e`):** `preflight` 0, `ruff` 0 (`3` `.py` files), IDs `12,331 → 12,331` (`+5` in `test_proton_buffer_kind_part2.py`, `-5` declared in `removed-ok.txt`, `0` missing, `0` outside), pre-lock `8/8` (`123 s`, `cold 0`), full Tiers 1+2 **`526/526` `0 changed`** (`518` ran + `8` reused, `1,093 s`, `cold 0`), privacy scan `0/0/0/0`. (Preserved prior attempt `out` passed `525/526` with an unrelated `300 s` timeout on `test_assembly_lineages_v2_kernel.py`.)

## D516: Lean D508–D513 verification and mitochondrial charge proofs (`a9e8ef783` → `aaf0f2a97`, `183` verified claims) landed

2026-12-16.

- **Lean update (`lean-mito-charge-20261216` `a9e8ef783a93` → `aaf0f2a97ec5`, `43` files strictly under `lean/`, `0` `src/` files):**
  - Reaches **`183` verified Lean claims** (`+12` from `171`, `177` numerical checked / `6` failed; **`75/75` standalone laws and `39/39` operators — 100% coverage**; `66/183` claims paired with wet-lab evidence across `97` comparisons).
  - Replays D508–D513 engine landings: confirms all nine previously failing D508 checks pass on D512, verifies D513 field and `moving_slot_division@1` charge/work checks (`16/16`), adds proofs and checks for `IdealReactionLimits`, `MovingSlotDivision`, `FieldObservations`, `ReleaseEnergy`, `TurnoverVolume`, and `MitochondrialCharge` (MT-1b G5 matrix/IMS steady charge balances), and documents the two new D513 numerical observations (`moving-slot-rotors` integer rotor rounding boundaries and standalone `ideal-flux-sensitivity` equilibrium derivative).
- **Qualification & landing check (`/mnt/workspaces/Cells/lean-mito-charge-20261216/qualification-retry3`):**
  - Exact-tip `/mnt/workspaces/Cells/lead-tools/lean-ready.sh a9e8ef783a93f8dd4734f403237f9ba3798f1d17 /mnt/workspaces/Cells/lean-mito-charge-20261216/qualification-retry3 HEAD` returned **`GO`** against `f9eb97add` (D515): Lane B gate `done = 0` (`526/526` Tiers 1+2, `0 changed`), gated head exact tip, empty patch, clean trial merge, `43/43` files strictly under `lean/`, all cited commits valid, privacy scan `0/0/0/0` across all `21` commits.

## D517: 16 December external follow-up review Wave 1 (`a3e7f1623`, `7568d918b`, `479560c5a` — Findings 1–8) landed

2026-12-16.

- **Head 1 — Division operator inheritance, template compatibility & rod floor (`review2-division-operator` `ad013eb3f` → `a3e7f162336e`, `2` files, `0` new test files, `+0` IDs; Findings 2, 3, 4):**
  - Replaces positional declaration-order pairing across patches (`membranes`), channels, transporters, rotors, and `rotor_couplings` with canonical static-template correspondence (`_patch_static_fields`, `_match_patch_entities`), failing closed on indistinguishable multi-patch or same-patch duplicates while remaining 0-ULP invariant under arbitrary daughter declaration permutations (Finding 2).
  - Enforces strict dormant-slot template compatibility across membranes, channels, transporters, rotors, couplings, growth, reactions, rapid buffers, and continuum ports — validating all unscheduled dormant slots regardless of founder count while cleanly separating immutable static rotor/coupling templates from legitimate dynamic `t=0` founder live controls in `LiveMotorSession.export_replay_spec()` / `save_snapshot()` (Finding 3).
  - Enforces the spherocylinder minimum volume floor $V \ge \tfrac{4}{3}\pi R^3$ (`_ROD_VOLUME_REL_TOL = 4 * eps`) across static initial/dormant rod geometry (removing the `max(2*R, ...)` clamp), static schedule checks, NumPy, and compiled CPU JAX runtime splits (Finding 4). Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/review2-division-operator-audit-20261216/REVIEW.md), Round 2): **`APPROVE`** (`6/6` probes, `65/65` tests, `2/2` compiled moving-slot/Reference 5).
- **Head 2 — Live session chronological propulsion, per-division work invariance & aligned rod guard (`review2-live-session` `f58090914` → `7568d918baef`, `2` files, `0` new test files, `+0` IDs; Findings 1, 4, 5):**
  - Preserves per-interval propulsion couplings and integrates body/lab displacement and SO(3) orientation chronologically via `_PropulsionSubSegment` (`step_propulsion` and `advance_to` agree to `< 1e-14` with interval-by-interval stepping across no-division, intermediate, endpoint, multi-gen, and `slots_exhausted` runs, exact `0.0` newborn pre-birth displacement, consistent endpoint instantaneous readouts across symmetric twins, and 0-ULP parity on late-attached `propulsion=None` segments; Finding 1).
  - Splits prescribed/live execution internally across scheduled division boundaries with canonicalized work keys (`_scheduled_division_split_boundaries` / `_advance_to_boundaries`, `compile_count == 1`, `row_checks_compile_count == 1`), making per-division work history and exported `division_records.npz` bit-for-bit invariant across call stops and restarts, and failing closed if `>= 2` non-zero historical split instants lack `live_division_meta.json` (Finding 5).
  - Adds live pre-commit rod sphere-minimum guard (`_check_rod_division_minimum_volume`) aligned bit-for-bit to `_ROD_VOLUME_REL_TOL = 4 * eps` with exact atomic rollback and zero factory invocations on rejection (Finding 4). Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/review2-live-session-audit-20261216/REVIEW.md), Round 2): **`APPROVE`** (`0-ULP` D148 parity, `20/20` writers, `1/1` compiled Reference 5).
- **Head 3 — Spatial replay entity lifetimes, dormant buffered-port masking & bounded window/schedule control memory (`review2-replay-memory` `8ab17572b` → `479560c5a737`, `5` files, `0` new test files, `+2` lean IDs; Findings 6, 7, 8):**
  - Emits canonical `lifetimes@1` (`birth_s`/`death_s`), lineage, and track `validity` in pure-host `src/cells/records/continuum_replay.py` so dormant slots report `alive == false` before birth while preserving byte-for-byte non-dividing parity (`0` problems/`0` notes in Python & Node, `60/60` Node parity; Finding 6), and masks dormant buffered ports in both `"total"` and `"increment"` storage modes while keeping active `<= 0`/`NaN` fail-closed refusals (Finding 7).
  - Switches `src/cells/execution/schedule.py` and `src/cells/operators/bath_schedule.py` to gather-first $O(\text{len(times)})$ control evaluation plus bounded chunked buffered closure validation in `refuse_unmeasured_steps` (`<= 32` states / `<= 64 KB` batch cap, dropping peak temporary allocation from `10.9 MB` to `32.9 KB` alternating / `116.3 KB` across `2,000` distinct buffered states with zero `(2000, 4, 32)` allocations and 0-ULP parity; Finding 8). Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/review2-replay-memory-audit-20261216/REVIEW.md), Round 2): **`APPROVE`** (`335/335` branch tests + `60/60` Node parity).
  - **D224 test-cost note:** `+2` lean IDs (`tests/unit/test_spatial_replay_recorder.py::test_continuum_replay_buffered_division_lifetimes_and_dormant_ports` [`2.49 s` cold] and `tests/unit/test_windows.py::test_window_bath_schedule_avoids_full_history_allocation` [`10.83 s` cold]; `0` new test files, `0` removed IDs).
- **3-head Lane B full `src/` stack gate (`/mnt/workspaces/Cells/stack-review2-wave1-20261216/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `29.0 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `a3e7f162336e` [tree `085acfb54b91`], `7568d918baef` [tree `50e3375eed7a`], and `479560c5a737` [tree `9a250bf63331`] landed bit-for-bit on `main` `5597ed22f`):** `preflight` 0, `ruff` 0 (`9` `.py` files), IDs `12,331 → 12,333` (`+2` exact additions, `0` missing), pre-lock `10/10` (`155 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `150 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`516` ran + `10` reused, `1,148 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `243 s`, `cold 0`), privacy scan `0/0/0/0`.

## D518: 16 December external follow-up review Wave 2 (`8c5d0be59` → `3532e7b21` — Finding 10) landed — completing 9/9 engine findings

2026-12-16.

- **Species reactions extreme-scale NumPy/JAX parity (`review2-reactions-underflow` `8c5d0be59f09` → `3532e7b214ad`, `2` files, `0` new test files, `+0` IDs; Finding 10):**
  - Hardens `_safe_scale_product` and FR-89 `_extended_route_rates` (`driven_high`) in `src/cells/operators/species_reactions.py` with `TINY_NORMAL` / `LOG_NORMAL_MIN` intermediate subnormal/overflow tracking, log-space recovery, pre-`log` subnormal exclusion (`nz = fin & (xp.abs(f) >= TINY_NORMAL)`, eliminating x86_64 XLA:CPU MXCSR DAZ+FTZ `0.0 / subnormal = NaN` VJP poisoning across classic and FR-89 laws), and right-to-left suffix partial log-sum guarding for reverse-mode AD (`24/24` Finding-10 permutations achieve `max_val_rel = 1.15e-14` and `max_normal_grad_rel = 1.15e-14`, 100% NumPy == compiled CPU JAX forward parity across extreme and subnormal inputs, exact equilibrium `jax.grad`, `1,332/1,332` D148 arrays 0-ULP bitwise identical).
  - Hardens regression assertions inside existing `tests/unit/test_species_reactions.py::test_passive_mixed_heat_sign_and_equilibrium_autodiff` (`+0` IDs, `25 == 25`). Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/review2-reactions-underflow-audit-20261216/REVIEW.md), Round 2): **`APPROVE`** (`201/201` branch/guard tests).
- **Solo D148 Lane B full `src/` gate (`/mnt/workspaces/Cells/gate-review2-reactions-20261216/{crossrev-expected.txt,out/gate.log}`):**
  - **PASS (`done = 0`, `28.1 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commit `3532e7b214ad` [tree `6d01ae000170`] landed bit-for-bit on `main` `a645a94f8`):** `preflight` 0, `ruff` 0 (`2` `.py` files), IDs `12,333 → 12,333` (`+0` exact, `0` missing), pre-lock `8/8` (`125 s`, `cold 0`), `crossrev` **`8/11` identical + `3/11` exact match to all `14` declared `.checked_step.txt` files** (`154 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`518` ran + `8` reused, `1,211 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `196 s`, `cold 0`), privacy scan `0/0/0/0`.

## D519: `visualizer` heads 8+9 (`ca6065c8c` → `381c0cbcd` — Finding 9, completing 10/10 review findings) and Engine O1 standing declarations (`bdb381abf` → `00120e7ec`) landed

2026-12-16.

- **Head 1 — `visualizer` heads 8+9 (`origin/visualizer` `ca6065c8cc29` [fast-forward on `8d2e1db92`] → `381c0cbcd335`, `16` files strictly under `visualizer/`, `0` `src/` files, `0` watched files, `+0` IDs):**
  - Refreshes the Engine map, Laws library, and cards at `80b91d5ee` (D512–D513), fixes `visualizer/tools/check_site.mjs` first-look cover parsing (keeping `"As of 22 Nov 2026"` until the statuses head lands), and fixes External Review Finding 9 (`visualizer/src/lenses/spatial_eaten.js` / `spatial_field.js` on runs past the read budget, completing **10/10** 16 December external follow-up review findings; lane checks `129/129` browser `3,571/3,571`, `1,191` Node tests, `240/240` site check, privacy `0/0/0/0`).
- **Head 2 — Engine O1 single standing record & `cells.standing_manifest@1` (`o1-standing-declarations` `bdb381abfe33` → `00120e7ec794`, `12` files, `0` physics/operator/model/execution files, `0` new test files, `+1` pure-host ID):**
  - Implements Option O1 from the cross-lane scaling review (`/mnt/workspaces/Cells/visualizer-scratch-20261130-v2spec/reviews-20261216/scaling-options.md`, §§1–10): adds single-source `docs/library/standing.json` (`format: "cells.standing@1"`, strictly outside `src/cells/` so future standing updates never touch `source_hashes()` and travel via fast non-`src/` gates) seeded with `15` verified pieces (including `moving_slot_division@1`, `shear_fission@1`, `ion_rotary_step@1`, `patch_damage@1`, FR-51 Kir2.1, `cell_growth@1`, `continuum_field_exchange@1`, `liquid_routing@1`) + `2` core models + `105` `legacy_unstated_pieces` (`120/120` partition).
  - Wires `src/cells/registry/declarations.py` to populate `status` & `status_source` in backward-compatible `cells.declarations@3` (degrading cleanly when `standing.json` is absent, failing closed on malformed standing files or `--out == --standing-out` collisions), adds deterministic `--standing-out` emitting `cells.standing_manifest@1` (`revision`, `dirty`, `origin`, `status_vocabulary`, `pieces`, `models` with mandatory single-line `scope`, resolvable `status_source`, and optional multi-protocol `records`), updates `scripts/library_pages.py` so piece pages and `docs/library/README.md` always render `status` + `scope` + `status_source` together (`0 findings over 25 pages`), and updates `docs/library/DECLARATIONS_FORMAT.md`. Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/o1-standing-declarations-review-20261216/REVIEW.md), Round 2): **`APPROVE`** (`74/74` checks `0 FAIL`, full §10.4 4-artifact toggle round-trip PASS, `29/29` tests).
  - **D224 test-cost note:** `+1` pure-host O(1)-ID contract test (`tests/unit/test_declarations.py::test_standing_record_contract_and_roundtrip`, **`0.31–0.38 s` cold 1-CPU**, zero JAX imports, `+0` test IDs for all future standing entries; `0` new test files, `0` removed IDs).
- **2-head Lane B full `src/` stack gate (`/mnt/workspaces/Cells/stack-viz89-o1-20261216/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `26.0 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `381c0cbcd335` [tree `e66390303d34`] and `00120e7ec794` [tree `7d4efe60589f`] landed bit-for-bit on `main` `9307ac02f`):** `preflight` 0, `ruff` 0 (`3` `.py` files), IDs `12,333 → 12,334` (`+1` exact addition, `0` missing), pre-lock `8/8` (`112 s`, `cold 0`), `crossrev` **`11/11` identical** (`0` declared, `156 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`518` ran + `8` reused, `1,080 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `172 s`, `cold 0`), privacy scan `0/0/0/0`.

## D520: Lean O1 registry revision provenance & content-based inventory comparison (`6d9511acf` → `4cf9106d2`) landed

2026-12-16.

- **Lean O1 update (`lean-o1-registry-20261216` `6d9511acf7b3` → `4cf9106d29d2`, `5` files strictly under `lean/`, `0` `src/` files):**
  - Records clean provenance (`"revision": "5597ed22f58bf59ae76f5e7c817374d2217d84ed"`, `"dirty": false`) in `lean/registry.json`, filters `lean/scripts/generate_claims.py` `coverage()` to law/operator piece tables so metadata keys are never iterated as pieces, and compares O1 law/operator inventory by contents (`--live-registry --check`) so Lean-only commits leave inventory checks green while preserving historical comparisons (`lean/checks/test_claim_docs.py`, `lean/COVERAGE.md`, `lean/README.md`).
- **Qualification & landing check (`/mnt/workspaces/Cells/lean-o1-registry-20261216/qualification`):**
  - Exact-tip `/mnt/workspaces/Cells/lead-tools/lean-ready.sh 6d9511acf7b31c1e36c026241598706f61e41e8d /mnt/workspaces/Cells/lean-o1-registry-20261216/qualification HEAD` returned **`GO`** against `7b27e564f` (D519): Lane B gate `done = 0`, gated head exact tip, empty patch, clean trial merge, `5/5` files strictly under `lean/`, all cited commits valid, privacy scan `0/0/0/0`.

## D521: `visualizer` heads 10+11 (`310041b19` → `7a7ee4e34`), D520 docs sync (`a653cb576` → `579374b17`), and passing `nightly/20261217` (clearing `selection-stopped`) landed

2026-12-17.

- **Head 1 — `visualizer` heads 10+11 (`origin/visualizer` `310041b19254` → `7a7ee4e3456c`, `68` files strictly under `visualizer/`, `0` `src/` files, `0` watched files, `+0` IDs):**
  - Camera preset framing drawn into the room left by cards (`src/core/focal.js`, `PRESENTATION.md` unchanged), Scope-tab statuses and statements brought level with the record on the lead's nine answers (moving the curated-review `"As of"` date to 16 December 2026), and two new Scope features in the record's own scope words (`src/lenses/parts/growth.js` prescribed cell growth; `src/lenses/parts/rotor.js` generic CPU ion-driven rotor D463). Lane checks at `6b22f3c5b`: `129/129` browser scenarios (`3,627/3,627` rows), `1,196` `npm run test:release` (`0` failed), `240/240` site check, privacy `0/0/0/0`.
- **Head 2 — D520 docs sync (`docs-sync-d520` `a653cb576df8` → `579374b17a3a`, `2` files strictly under `docs/`, `0` `src/` files, `+0` IDs):**
  - Brings `docs/ROADMAP.md` (item 7 FR-65/FR-73 growth & moving-slot division kept distinct from endogenous cell-cycle/mitosis, D507–D520 platform baseline & milestones) and `docs/FEATURE_REQUESTS.md` (FR-11, FR-12, FR-13, FR-65, FR-73, FR-79, FR-83, FR-84, FR-87–FR-91) up to date through D520 (`111/111` headings unchanged, `188/188` links, `73/73` SHAs, `13/13` tags, `42/42` paths, `27/27` `docs/library/standing.json` anchors, `1/1` spelling guard, `1/1` standing contract, `0 findings` `library_pages.py --check`, privacy `0/0/0/0`).
- **2-head non-`src/` Lane B stack gate (`/mnt/workspaces/Cells/stack-viz1011-docs-20261216/out2/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `24.0 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commits `7a7ee4e3456c` [tree `5f3f6e87a61b`] and `579374b17a3a` [tree `20cb8374cfb1`] landed bit-for-bit on `main` `9c8d70d2a`):** `preflight` 0, IDs `12,334 → 12,334` (`+0`, `0` missing), pre-lock `7/7` (`68 s`, `cold 0`), full Tiers 1+2 **`526/526` `0 changed`** (`519` ran + `7` reused, `1,303 s`, `cold 0`), privacy scan `0/0/0/0`. (Preserved prior attempts: `gate-viz-310041b19/out` hit transient `< 4 GiB` disk reserve on `/mnt/workspaces` in `test_betse_tissue_contact.py`; `stack-viz1011-docs/out` hit a transient `301 s` timeout on `test_assembly_lineages_v2_pore_episode.py` during concurrent `du` I/O.)
- **Cold nightly `20261217` PASSED & `selection-stopped` cleared (`/mnt/workspaces/Cells/nightly/20261217/{verdict.json,nightly.log}`):**
  - Ran cold on Lane A (`02:30–03:22 UTC`, `9c8d70d2a`, D515 `CAP=600` traced): **`526/526` `0 changed` (`3,134 s`, `cold 0`), `map_verdict: "passed"` (`524` traced, `16,363` paths), `done = 0`**, publishing fresh `/mnt/workspaces/Cells/gate-cache/scope-map.json`. Cleared stale `20261216` `selection-stopped` marker to `/mnt/workspaces/Cells/nightly/20261216/selection-stopped.cleared-20261217.txt`, re-enabling fast `strace`-verified `SELECT=auto` non-`src/` gates.
- **Cold Tier-3 proactive baseline run (`/mnt/workspaces/Cells/tier3-refresh-20261216/20261216/verdict.json`, `9c8d70d2a`, Lane A, `7,709 s`, `98/98` files cold):**
  - Caught two actionable Tier-3 items ahead of Sunday's weekly run: (1) `tests/unit/test_species_reactions_runs.py::test_every_unused_branch_and_padded_entry_stays_finite_in_jax` triggered `jax.debug_infs(True)` on eager `sign * xp.inf` in `src/cells/operators/species_reactions.py:1445` (`_safe_scale_product`, D518); (2) `tests/integration/test_continuity_acceptance.py` stale line-anchor literal moved by D517's `src/cells/execution/schedule.py` update (plus expected lifted refusal `test_a_buffered_held_bath_is_refused`). Both queued for surgical repair before freezing refreshed `tests/tier3_record.json`.

## D522: `visualizer` heads 12+13 (`c10e40638` → `022ca9386` — Viewer O1 standing resolver, per-piece Lean claims, `7b27e564f` refresh & Machines bench) landed — completing all 3 lanes of O1

2026-12-17.

- **`visualizer` heads 12+13 gated as one head (`origin/visualizer` `c10e40638fcd` → `022ca9386e55`, `74` files beyond D521 / `127` files vs `9c8d70d2a`, strictly under `visualizer/`, `0` `src/` files, `0` watched files, `+0` IDs):**
  - Completes the viewer's O1 leg (`laws_standing.js`, `laws_claims.js`, `extract_lean_claims.py`, `data/engine/standing.json`, `data/laws/claims.json`): single standing resolver reading `cells.standing_manifest@1` (never displaying a status without scope & source; Machines panels reading law standing through the resolver rather than hand-written levels), per-piece direct `formal.about` counts deduplicated by claim ID, searchable global index of all `183` Lean claims, Engine map / Laws library / cards refreshed at `7b27e564f` (D519), and Machines bench updates (`nuclear pore`, `axonemal dynein`, filaments). Lane checks at tip: `129/129` browser scenarios (`3,649/3,649` rows), `1,211` `npm run test:release` (`1,210` passed, `0` failed, `1` skipped), `240/240` staged site check, privacy `0/0/0/0`.
- **Fast `strace`-scoped non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-viz-c10e40638-20261217/out/{stack.json,stack.log,gate/gate.log}`, D358):**
  - **PASS (`done = 0`, `6.0 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `022ca9386e55` [tree `5ebcba0b2af8`] landed bit-for-bit on `main` `4e900df25`):** `preflight` 0, IDs `12,334 → 12,334` (`+0`), pre-lock `7/7` (`100 s`, `cold 0`), `strace`-selected Tiers 1+2 **`52/52` `0 changed`** (`45` ran + `7` reused, `222 s`, `cold 0`), privacy scan `0/0/0/0`.

## D523: Tier-3 surgical fixes (`1e87ab7c7` → `d709dca12` — `species_reactions` `jax.debug_infs` / XLA DAZ bit-pattern guard & `test_continuity_acceptance` anchor) landed

2026-12-17.

- **Tier-3 surgical fixes (`tier3-fixes-20261217` `1e87ab7c721e` → `d709dca12180`, `3` files, `0` new test files, `+0` IDs):**
  - Resolves both actionable failures caught by the proactive cold Tier-3 baseline run (`/mnt/workspaces/Cells/tier3-refresh-20261216/20261216/diff.json`):
    1. `src/cells/operators/species_reactions.py`: replaces eager `sign * xp.inf` / `xp.nan` inside `_safe_scale_product` (which tripped `jax.debug_infs(True)` in Tier-3 `test_species_reactions_runs.py::test_every_unused_branch_and_padded_entry_stays_finite_in_jax`) with guarded `xp.where` selections, and introduces `_float64_mag_bits` (`jax.lax.bitcast_convert_type` + `stop_gradient` + `& 0x7FFFFFFFFFFFFFFF` in JAX; contiguous `uint64` bitmask in NumPy) to close a latent XLA:CPU MXCSR DAZ+FTZ fusion hazard on subnormal magnitudes while preserving zero-ULP D148 parity (`1,332/1,332` arrays) and `<= 1.15e-14` Finding-10 precision.
    2. `tests/unit/test_species_reactions.py`: adds eager `jax.debug_nans(True)` / `jax.debug_infs(True)` assertions inside the existing regression test (`+0` IDs).
    3. `tests/integration/test_continuity_acceptance.py`: updates `EDITS["binding"]` anchor on `execution/schedule.py` from `replacement.control_values(spec, times)` to `_replacement_control_values(spec, times)` (moved in D517).
  - Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/tier3-fixes-20261217-review/REVIEW.md)): **`APPROVE`** (`0` blockers, `1,332/1,332` D148 0-ULP, `202/202` unit tests, both Tier-3 tests PASS, `ruff 0`, privacy `0/0/0/0`).
- **Solo D148 Lane B full `src/` gate (`/mnt/workspaces/Cells/gate-tier3-fixes-20261217/{crossrev-expected.txt,out/gate.log}`):**
  - **PASS (`done = 0`, `30.5 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commit `d709dca12180` [tree `40a8cdaea803`] landed bit-for-bit on `main` `6611baf16`):** `preflight` 0, `ruff` 0 (`3` `.py` files), IDs `12,334 → 12,334` (`+0`, `0` missing), pre-lock `8/8` (`113 s`, `cold 0`), `crossrev` **`8/11` identical + `3/11` exact match to all `14` declared `.checked_step.txt` files** (`144 s`, `cold 0`), Tiers 1+2 **`526/526` `0 changed`** (`518` ran + `8` reused, `1,347 s`, `cold 0`; D454 A3 shadow-audit `clean_pass`, `eligible: true`, `saved_cpu_seconds: 4306.1`), warm G1 **`113/113` equal** (`problems 0`, `226 s`, `cold 0`), privacy scan `0/0/0/0`.

## D524: Standing backfill for 7 respiratory & ATP-synthase cycle laws (`56bfb98c1` → `60d5a7c7f`) landed

2026-12-17.

- **Standing backfill (`standing-cycle-laws-backfill` `56bfb98c1208` → `60d5a7c7f4e1`, `5` files strictly under `docs/library/`, `0` `src/` files, `+0` IDs):**
  - Adds record-verified standing entries in `docs/library/standing.json` (`15 → 22` stated pieces, `105 → 98` `legacy_unstated_pieces`, `2` models) for the 7 respiratory / ATP-synthase cycle laws displayed on the visualizer's Machines bench and regenerates the affected `docs/library/` pages (`docs/library/README.md` and 3 existing cycle-law pages; `scripts/library_pages.py --check` `0 findings`, `24/24` pytest passed):
    - Older mitochondria-lane laws (D235/D236 Frame B, landed 20 Nov 2026 in `mito-laws-head1-landed-2026-11-20`, lane paused in D268): `cells.cycle.proton_coupled_atp_synthesis_cycle@1`, `cells.cycle.nadh_ubiquinone_proton_cycle@1`, `cells.cycle.ubiquinol_cytochrome_c_proton_cycle@1`, and `cells.cycle.cytochrome_c_oxygen_proton_cycle@1` (`paused` top-level citing D268, with both `landed` and `paused` scoped records).
    - FR-82 (D488) and FR-86 (D493) configurable stoichiometric cycle laws (`landed` on CPU with independent non-builder review and full stack gate, no pre-registered comparison yet): `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, `cells.cycle.quinol_oxygen_proton_cycle@1`, and `cells.cycle.proton_coupled_multi_atp_synthase@1`.
- **Fast `strace`-scoped non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-standing-backfill-20261217/out/{stack.json,stack.log,gate/gate.log}`, D358):**
  - **PASS (`done = 0`, `18.5 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `60d5a7c7f4e1` [tree `1103fc551044`] landed bit-for-bit on `main` `9206b344b`):** `preflight` 0, IDs `12,334 → 12,334` (`+0`), pre-lock `7/7` (`198 s`, `cold 0`), `strace`-selected Tiers 1+2 **`264/264` `0 changed`** (`257` ran + `7` reused, `855 s`, `cold 0`), privacy scan `0/0/0/0`.

## D525: `visualizer` head 14 (`49fad978e` → `aa4217490` — O1 `fc66f4a23` refresh carrying D524 standing rows) landed

2026-12-17.

- **`visualizer` head 14 (`origin/visualizer` `49fad978e04e54be655200445d555e0cbe66bf57` → `aa42174902e148d749067ede39d3b37ad31271d6`, `15` files strictly under `visualizer/`, `0` `src/` files, `0` watched files, `+0` IDs):**
  - Refreshes the viewer's committed engine files byte for byte at `fc66f4a23` (`120` pieces, `14` models; `22` stated pieces & `2` models in `visualizer/data/engine/standing.json`, picking up D524's 7 respiratory / ATP-synthase cycle laws on the Machines bench with no viewer-code change to the standing pipeline), brings the Laws list, Engine map/cards, and `not stated` regression tests level with the record (retaining planted `"not stated"` coverage), adds D520/D523/D524 notes, and fixes full heading link text rendering in `visualizer/src/lenses/laws_standing.js`.
  - Viz-lane checks recorded in `visualizer/docs/spatial_replay_v2/FOR_THE_LEAD.md`: whole browser check `129/129` scenarios (`3,649/3,649` rows), `npm run test:release` `1,211` tests (`1,210` passed, `0` failed, `1` skipped), staged site check `240/240`, privacy scan `0/0/0/0`.
  - Notes two genuine record-wording discrepancies observed on the 4 older D235/D236 mitochondria-lane cycle laws (`mito-components-registration-2026-11-20` vs D524 `"non-registered MT-1..."` / `"mitochondria-lane review"` wording); queued for an engine-side `docs/library/standing.json` wording cleanup on a future refresh.
- **Fast `strace`-scoped non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-viz-49fad978e-20261217/out/{stack.json,stack.log,gate/gate.log}`, D358):**
  - **PASS (`done = 0`, `16.25 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `aa42174902e1` [tree `4eca770101af`] landed bit-for-bit on `main` `fc66f4a23`):** `preflight` 0, IDs `12,334 → 12,334` (`+0`), pre-lock `7/7` (`166 s`, `cold 0`), `strace`-selected Tiers 1+2 **`264/264` `0 changed`** (`257` ran + `7` reused, `746 s`, `cold 0`), privacy scan `0/0/0/0`.

## D526: Overdamped 3-D Helfrich triangulated membrane mechanics M1 (`cells.model.triangulated_membrane_mechanics@1`, `a52ad96ab` → `2f11675cc`) landed

2026-12-17.

- **Track 1 M1 (`triangulated-membrane-m1` `a52ad96ab88c` → `2f11675ccce1`, `14` files: `8` new + `6` wiring/config `+59/-0`, `+5` Tier-2 IDs, `0` edits to existing qualified models, `0` external/copyleft imports):**
  - **Design & O1 standing:** `docs/TRIANGULATED_MEMBRANE_MECHANICS_DESIGN.md` (D142 design note) and explicit `development` standing entry in `docs/library/standing.json` (`2 → 3` stated models, `scripts/library_pages.py --check` `0 findings`).
  - **Engine mechanics & registered model:** `src/cells/laws/mechanics/membrane_surface.py`, `src/cells/definitions/triangulated_membrane_spec.py`, `src/cells/models/triangulated_membrane.py` (`cells.model.triangulated_membrane_mechanics@1`, wired into `model_table.py`, `models.py`, `specs.py`, `schedule.py`) — deterministic CPU FP64 padded fixed-topology 3-D triangular meshes (closed orientable genus-0/1 manifolds + periodic rectangular planar sheets), $C^2$ quintic smooth-Meyer mixed dual area across $90^\circ$ ($\cos\theta \in [0, 0.05]$), cotangent-Laplacian mean curvature $2H_v\hat{\mathbf{n}}_v$, exact discrete Gauss–Bonnet angle deficits, Helfrich bending ($\kappa, \bar\kappa, C_0$) + quadratic area stretch + volume/pressure energy, `jax.grad` conservative forces, face-scattered Hessian `step_rate_bound_from_geometry`, Euler/RK4 overdamped relaxation with exact energy/dissipation/control-work/momentum/Gauss–Bonnet closure, bitwise checkpoint/restart parity, NumPy == compiled JAX parity, single-cycle vertex-umbrella manifold checks, Stokes projected-area check on periodic sheets, and fail-closed GPU refusal.
  - **Pure-host read-only morphometrics & discrepancy observer:** `src/cells/analysis/membrane_morphometrics.py` (`membrane_morphometrics@1`, strictly zero JAX) — discrete $(H_v, K_v)$, Gauss–Bonnet, scale-normalized generalized Laplace–Beltrami eigenvalues, read-only per-vertex $E_{\text{data}}/E_{\text{bend}}$ discrepancy localization with 1-ring coherence penalty & pure-NumPy central-FD physical force-balance residual, and periodic-displacement $(\kappa, \xi)$ degeneracy scanner.
  - **Pure-host Spatial Replay v2 `@3` exporter:** `src/cells/records/membrane_replay.py` (strictly zero JAX, zero contract bump) — writes checked `sheet_geometry@1` + `surface_quantity@1` + `entity_quantity@1` packages with demand-only periodic seam vertex unwrapping, verified by both Python `spatial_replay_validate.check` and Node `visualizer/src/spatial/package.js`.
  - **Independent references & compact Tier-2 test:** `validation/membrane/helfrich_benchmarks.py` (sphere $O(h^2)$ to `0.61%`, Laplace–Hooke radius `0.016%`, Willmore/Clifford torus `1.09%`, periodic planar dispersion `4.82%`, independent SciPy continuum axisymmetric Helfrich solver reproducing the Seifert–Berndl–Lipowsky crossover $v^* \approx 0.652$ with `n_modes = 6` vs `14` convergence $\le 3.1 \times 10^{-8}$ and 3-D vesicle agreement `2.81%` prolate / `4.63%` oblate, and BUD-like localized-$C_0$ inclusion localization `AUROC = 0.935`, rank-1 degeneracy ratio `1.57e-11`); single Tier-2 test file `tests/unit/test_triangulated_membrane_mechanics.py` (`5 passed`, cold single-core `27.63 s` folded via `/mnt/workspaces/Cells/gate-triangulated-membrane-m1-20261217/measure/measured.json`).
  - **3-round independent non-builder audit (D430/D454 A4, [REVIEW.md](/mnt/workspaces/Cells/triangulated-membrane-m1-review-20261217/REVIEW.md)):** **`APPROVE`** (`0` open blockers, `0` nits; Round 1 caught 8 blockers B1–B8 + 8 nits, Round 2 caught 2 edge cases R2-B1/R2-B2, all independently verified fixed on `a52ad96ab`).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/gate-triangulated-membrane-m1-20261217/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `24.9 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commit `2f11675ccce1` [tree `f4ba1bde263d`] landed bit-for-bit on `main` `b08d568a3`):** `preflight` 0, `ruff` 0 (`11` `.py` files), IDs `12,334 → 12,339` (`+5`, `0` missing), pre-lock `8/8` (`117 s`, `cold 0`), `crossrev` **`11/11` identical** (`143 s`, `cold 0`), full Tiers 1+2 **`527/527` `0 changed`** (`519` ran + `8` reused, `1,071 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `165 s`, `cold 0`), privacy scan `0/0/0/0`.

## D527: `visualizer` head 15 (`b0de281a0` → `c1cfb5e7f` — Variant B legend vocabulary, strict `status_vocabulary` guard & 4 single-piece operator standing panels) landed

2026-12-18.

- **`visualizer` head 15 (`origin/visualizer` `b0de281a05c5fb50baca7c6367d47bd4cdc258de` → `c1cfb5e7f3395e564ececcfc8537fd47f0b820bd`, `29` files strictly under `visualizer/`, `0` `src/` files, `0` watched files, `+0` IDs):**
  - Implements Variant B for the Engine map's legend (`registered` / `"Registered pass or judgement"`, `guarded` / `"Implemented and guarded"`, `routine` / `"In routine use"`), adds an exception-free case-insensitive guard in `visualizer/tools/extract_architecture.py` refusing any legend ID or label that collides with `status_vocabulary`, opens the legend stating that map statuses are the map's reading while the engine's own record lives in the Laws library, and wires the four single-piece operator parts (`liquid_routing@1`, `continuum_field_exchange@1`, `cell_growth@1`, `moving_slot_division@1`) to display the engine's standing beside the map's reading via `visualizer/src/lenses/map_standing.js`.
  - Viz-lane checks recorded in `visualizer/docs/spatial_replay_v2/FOR_THE_LEAD.md`: whole browser check `129/129` scenarios (`3,650/3,650` rows), `npm run test:release` `1,211` tests (`1,210` passed, `0` failed, `1` skipped), staged site check `240/240`, privacy scan `0/0/0/0`.
- **Cold nightly `20261218` (`7914b6608`, post-D526) PASSED (`/mnt/workspaces/Cells/nightly/20261218/verdict.json`):** `527/527` `0 changed`, `tiers_exit: 0`, `map_exit: 0`, `map_verdict: "passed"`, `525` traced (refreshing `scope-map.json` with D526).
- **Fast `strace`-scoped non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-viz-b0de281a0-20261218/out/{stack.json,stack.log,gate/gate.log}`, D358):**
  - **PASS (`done = 0`, `5.65 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `c1cfb5e7f339` [tree `05430b43bf92`] landed bit-for-bit on `main` `7914b6608`):** `preflight` 0, IDs `12,339 → 12,339` (`+0`), pre-lock `7/7` (`110 s`, `cold 0`), `strace`-selected Tiers 1+2 **`52/52` `0 changed`** (`45` ran + `7` reused, `229 s`, `cold 0`), privacy scan `0/0/0/0`.

## D528: Standing record wording reconciliation for 4 older D235/D236 mitochondria cycle laws (`3c0ae74b4` → `0bc4829ba`) landed

2026-12-18.

- **Standing wording fix (`standing-mito-wording-fix` `3c0ae74b48b0` → `0bc4829ba870`, `1` file: `docs/library/standing.json`, `0` `src/` files, `+0` IDs):**
  - Resolves both record-wording discrepancies flagged by the visualizer lane at head 14 on the 4 older D235/D236 mitochondria-lane cycle laws (`cells.cycle.cytochrome_c_oxygen_proton_cycle@1`, `cells.cycle.nadh_ubiquinone_proton_cycle@1`, `cells.cycle.proton_coupled_atp_synthesis_cycle@1`, `cells.cycle.ubiquinol_cytochrome_c_proton_cycle@1`): updates their first scoped record from `"landed"` (which conflicted with `status_vocabulary["landed"]`'s independent non-builder review definition and misstated the component check as non-registered) to `"established"` citing `docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md#runs` and the registered code-blind MT-1 component references (`mito-components-registration-2026-11-20`: every row in band, worst rows `0.020`/`0.110`/`0.191`/`0.035`, both plants caught on every row; landed in `mito-laws-head1-landed-2026-11-20`), while keeping top-level `"paused"` citing D268 for the uncompleted coupled whole-organelle MT-1b/MT-2 comparison (`scripts/library_pages.py --check` `0 findings`, `24/24` pytest passed).
- **Fast `strace`-scoped non-`src/` Lane B gate (`/mnt/workspaces/Cells/gate-standing-mito-fix-20261218/out/{stack.json,stack.log,gate/gate.log}`, D358):**
  - **PASS (`done = 0`, `5.75 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `0bc4829ba870` [tree `c7469af365f4`] landed bit-for-bit on `main` `bf8df76f0`):** `preflight` 0, IDs `12,339 → 12,339` (`+0`), pre-lock `7/7` (`114 s`, `cold 0`), `strace`-selected Tiers 1+2 **`52/52` `0 changed`** (`45` ran + `7` reused, `230 s`, `cold 0`), privacy scan `0/0/0/0`.

## D529: FR-69 conservative volume↔connected-surface exchange operator (`cells.operator.volume_surface_exchange@1`, `439bdae9d` → `c664e640c`) landed

2026-12-18.

- **FR-69 (`fr69-volume-surface-exchange` `439bdae9d1eb` → `c664e640cf77`, `13` files: `5` new + `8` wiring/governance, `+5` Tier-2 IDs, `0` edits to `pump_composite.py`/`pump_composite_spec.py`/`surface_pump_v3.py`, `0` external/copyleft imports):**
  - **Design & O1 standing:** `docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md` (D142 design note) and explicit `development` standing entry in `docs/library/standing.json` (`22 → 23` stated pieces, `scripts/library_pages.py --check` `0 findings`).
  - **Engine operator & zero-overhead static absence:** `src/cells/operators/volume_surface_exchange.py` (`cells.operator.volume_surface_exchange@1`, auto-discovered by `cells.operators` with `0` edits to core composite solvers, plus `+4` host-only refusal lines in `liquid_routing.py`, composition-matrix wiring in `validation/tissue/composition_matrix.py` / `docs/PUMP_COMPOSITE.md`, and inventory updates in `validation/regions/readouts.py`, `tests/species_sum_entity_sums.json`, `tests/unit/test_species_registry_movers.py`) — conservative bulk↔unequal-area membrane patch binding $J_p = k_{\text{on}} c_{b(p)} - k_{\text{off}} \sigma_p$ and symmetric shared-edge / cotangent lateral diffusion across unequal face-to-rim joins, Henry-surface chemical potential $\mu^{\circ,\text{surf}} = RT \ln(1000\,k_{\text{off}}/k_{\text{on}})$, SSPRK(3,3) discrete 2nd-law Jensen positivity & dissipation closure under $h L_{\max} \le 0.5$ with 0-ULP host-vs-device `L_max` parity, Knuth `TwoSum` species & moiety ledgers, temperature scaling, `mesh_graph_from_membrane_surface` bridging D526's `membrane_surface.Topology`, and fail-closed refusals (GPU, float32, X2, `fine_windows`, `projective`, one-sided irreversible binding, incompatible operators).
  - **Pure-host mesh bridge & Spatial Replay v2 `@3` exporter:** `src/cells/records/volume_surface_replay.py` (strictly zero JAX, zero edits to `membrane_replay.py` or replay contracts) — oriented 2-manifold `triangulated_mesh_patch_graph` with exact `MEYER_BLEND_COS_BAND = 0.05` smooth Meyer dual areas & nonnegative cotangent conductances, plus direct `@3` Spatial Replay v2 exporter stamping authentic FR-69 provenance/approximation and verified across `static_multi`, `static_single`, `moving_multi`, and `moving_single` via Python `spatial_replay_validate.check`, `pack_replay.py`, and Node.js `visualizer/src/spatial/package.js`.
  - **Independent references & compact Tier-2 test:** `validation/membrane/fr69_volume_surface_benchmarks.py` (independent SciPy `expm` & `solve_ivp(DOP853)` across all 4 FR-69 benchmarks: 2-patch `(6.0, 1.5, 4.5)` to `7.99e-14 fmol`, 1-patch `0.25/s` relaxation to `2.56e-9 /s`, face-to-rim unequal-area pulse `5.89e-8 fmol` & bitwise `0.0` uniform-density drift, coupled unequal bulks + moiety + $O(\Delta t^3)$ orders `[3.104, 3.052]`, and 42-vertex 3-D prolate mesh `5.37e-8 fmol` with `|dG + H| = 2.66e-14 pJ`); single Tier-2 test file `tests/unit/test_volume_surface_exchange.py` (`5 passed`, cold single-core `22.33 s` folded via `/mnt/workspaces/Cells/gate-fr69-20261218/measure/measured.json`).
  - **2-round independent non-builder audit (D430/D454 A4, [REVIEW.md](/mnt/workspaces/Cells/fr69-volume-surface-review-20261218/REVIEW.md)):** **`APPROVE`** (`0` open blockers; Round 1 caught 4 blockers B1–B4 + 2 nits N1–N2, all independently verified resolved on `439bdae9d`).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/gate-fr69-20261218/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `51.6 min` under host load, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commit `c664e640cf77` [tree `8dac84561f8f`] landed bit-for-bit on `main` `39a77a84e`):** `preflight` 0, `ruff` 0 (`8` `.py` files), IDs `12,339 → 12,344` (`+5`, `0` missing), pre-lock `9/9` (`191 s`, `cold 0`), `crossrev` **`11/11` identical** (`691 s`, `cold 0`), full Tiers 1+2 **`528/528` `0 changed`** (`519` ran + `9` reused, `1,849 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `364 s`, `cold 0`), privacy scan `0/0/0/0`.

## D530: 10-way Tier-3 sharding of `test_rotary_load_restart.py`, refreshed 0-timeout 107-file `tests/tier3_record.json` & D526/D529 Tier-2 wording fixes (`13b83f7c2` → `11b1c055b`) landed

2026-12-19.

- **Tier-3 sharding, refreshed record & doc wording (`rotary-restart-tier3-split` `13b83f7c2e85` → `11b1c055b93b`, `15` non-`src/` files, `0` `src/` files, `+0` net IDs):**
  - **10-way verbatim Tier-3 sharding (`tests/unit/test_rotary_load_restart.py` + `part2`..`part10`):** splits the `17` cold-compilation Tier-3 tests verbatim across `10` files (`5, 2, 1, 1, 2, 1, 2, 1, 1, 1` tests; `+12` additions / `12` declared removals in `removed-ok.txt`, `+0` net test IDs) so every shard runs strictly cold well below the `1,800 s` weekly Tier-3 cap (`445.22 s` [`part10`] to `1,419.78 s` [`part6`]), with a lazy `__getattr__` in `test_rotary_load_restart.py` preserving all `5` moved helper imports (including `lean/checks/moving_slot_division.py`) with `0` edits to `lean/`.
  - **Official cold tier registry & refreshed 0-timeout Tier-3 baseline:** folds cold single-core `--cap 90` measurements (`/mnt/workspaces/Cells/gate-tier3-refresh-20261219/measure/measured.json`) into `tests/test_tiers.json` (`317` Tier 1 / `211` Tier 2 / `107` Tier 3; `528` Tiers 1+2) and freezes `tests/tier3_record.json` (`2026-12-19T16:20:51+00:00`, `cap_seconds: 1800.0`) across all **`107/107`** Tier-3 files (`1,354` tests: `1,346 passed` + `8` expected CPU-only skips, **`0` failures, `0` timeouts, `0` unaligned**) from cold post-D523/D529 runs (`tier3-refresh-20261216`, `tier3-refresh-20261217`, `tier3-rotary-10shards-20261218`, and single-file `tier3-rotary-part6-20261218`) ahead of Sunday `2026-12-20 04:00 UTC` weekly Tier-3.
  - **D526/D529 Tier-2 wording fixes:** aligns `docs/DECISIONS.md`, `PROGRESS.md`, and `docs/FEATURE_REQUESTS.md` with `tests/test_tiers.json` (`fast_seconds = 20.0`, placing `test_triangulated_membrane_mechanics.py` [`27.63 s`] and `test_volume_surface_exchange.py` [`22.33 s`] in Tier 2).
- **Cold nightly `20261219` (`98439e4b9`, post-D529):** `/mnt/workspaces/Cells/nightly/20261219/verdict.json` passed `525/528` (`0` assertion failures, including both D526 and D529 new suites), with `3` heavy Tier-2 files hitting the `strace` `CAP=600` timeout (`test_bath_schedule_runs.py`, `test_cycle_kind.py`, `test_liquid_routing_labelled_resume.py`), leaving `/mnt/workspaces/Cells/gate-cache/selection-stopped` active so non-`src/` gates fall back safely to full Tiers 1+2 until the next clean nightly.
- **Governed Lane B non-`src/` stack gate (`/mnt/workspaces/Cells/gate-tier3-refresh-20261219/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `20.1 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto` → full Tiers 1+2 under `selection-stopped`, exact gated trial commit `11b1c055b93b` [tree `4ba0726ccfe9`] landed bit-for-bit on `main` `98439e4b9`):** `preflight` 0, `ruff` 0 (`10` `.py` files), IDs `12,344 → 12,344` (`+12` additions / `12` declared removals, `0` missing), pre-lock `7/7` (`111 s`, `cold 0`), full Tiers 1+2 **`528/528` `0 changed`** (`521` ran + `7` reused, `1,095 s`, `cold 0`), privacy scan `0/0/0/0`.

## D531: `visualizer` heads 16–18 (`ac5d65e5b` → `b0cac9f37` — engine refreshes through D529, larger scene labels & Scope label column fix) landed, cold `nightly/20261220` PASSED, and weekly Tier-3 `20261220` recorded

2026-12-20.

- **`visualizer` heads 16–18 (`origin/visualizer` `ac5d65e5b503b97c71bce583ee60c541ae64e30a` [fast-forward on `b0de281a0`] → `b0cac9f37df43788838ae07f240c2abde785a920`, `25` files strictly under `visualizer/`, `0` `src/` files, `0` watched files, `+0` IDs):**
  - **Head 16 (`b46e3de70`):** engine refresh at `7914b6608` (D526 `cells.model.triangulated_membrane_mechanics@1`, 5 engine files placed on the map, 3rd stated model in standing).
  - **Head 17 (`ff4d0ace5`):** larger scene labels, Scope label column fix (fixing `cell-thalecress`), and refresh at `39a77a84e` (D528 4 older mitochondria cycle laws reconciled as `established` component-level + `paused` overall; map part kept at `"Implemented and guarded"` per lead ruling).
  - **Head 18 (`ac5d65e5b`):** refresh at `98439e4b9` (D529 `cells.operator.volume_surface_exchange@1` on the map, `"Implemented and guarded"` beside engine `"development"`), page fetch bound raised to `7,550,000` (`6,869,835` bytes), and lead notes 16–18 in `visualizer/docs/spatial_replay_v2/FOR_THE_LEAD.md`.
  - Viz-lane checks: `npm run test:release` `1,210/1,211` passed (`0` failed, `1` skipped), staged site check `240/240`, whole browser check `128/129` (`3,653/3,654` — pre-existing view-card rebuild click race documented in note 18, `0/160` lost in plain press test), privacy scan `0/0/0/0`.
- **Governed Lane B non-`src/` stack gate (`/mnt/workspaces/Cells/gate-viz-ac5d65e5b-20261219/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `33.4 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto` → full Tiers 1+2 under pre-nightly `selection-stopped`, exact gated trial commit `b0cac9f37df4` [tree `261e909dd4a0`] landed bit-for-bit on `main` `b5b0aed5f`):** `preflight` 0, IDs `12,344 → 12,344` (`+0`), pre-lock `7/7` (`197 s`, `cold 0`), full Tiers 1+2 **`528/528` `0 changed`** (`521` ran + `7` reused, `1,806 s`, `cold 0`), privacy scan `0/0/0/0`.
- **Cold `nightly/20261220` (`b5b0aed5f`, post-D530) PASSED (`/mnt/workspaces/Cells/nightly/20261220/verdict.json`):** `528/528` `0 changed` (`3,909 s`, `cold 0`), `tiers_exit: 0`, `map_exit: 0`, `map_verdict: "passed"`, `526/528` traced; published fresh `/mnt/workspaces/Cells/gate-cache/scope-map.json` (`16,482` paths) and cleared the Dec 19 timeout-only `selection-stopped` marker to `/mnt/workspaces/Cells/nightly/20261219/selection-stopped.cleared-20261220.txt`.
- **Cold weekly Tier-3 `20261220` (`b5b0aed5f`, Lane A `CPUs 0–3`, `cap_seconds: 1800.0`, `/mnt/workspaces/Cells/weekly/20261220/{verdict.json,diff.json}`):** **`0` assertion failures** across all `107` files (`104/107` files passed, including **all `10/10` new `test_rotary_load_restart*` shards**, `0` timeouts on rotary shards); `3` pre-existing heavy files near the `1,800 s` cap timed out under 4-way weekly load (`test_proton_buffer_kind.py` `13/14` reached [baseline `1,645 s`], `test_proton_buffer_kind_part2.py` `4/5` reached [baseline `1,287 s`], `test_surface_pump_v3_imex.py` `13/21` reached [baseline `1,492 s`]) — queued for balanced Tier-3 sharding before next Sunday.

## D532: FR-69 float64 limits fixes in `volume_surface_exchange@1` (`fd039f7b5` → `f96678d8d`, resolving Lean D530 findings) landed

2026-12-20.

- **FR-69 float64 limits (`fr69-float64-limits` `fd039f7b5c41` → `f96678d8db10`, `3` files: `src/cells/operators/volume_surface_exchange.py`, `docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md`, `tests/unit/test_volume_surface_exchange.py`; `0` edits to shared qualified code or `lean/`, `+0` net pytest IDs):**
  - **Instantaneous dissipation (`VolumeSurfaceExchange.observe`):** replaces overflowing `a / b` ratios with `log1p` near equilibrium (`min >= 0.5 * max`) and log differences (`log a - log b`) on extreme positive ratios (matching Lean's `21,978.18 pJ/s` finite reference across binding and lateral routes), recovers intermediate `c_adj` / `sigma` underflow & overflow via `_safe_exp_host` so `r_bind` / `f_lat` and log affinities can never flip sign (`D >= 0` across the entire float64 domain, plus `inf - inf` and warning-free off-domain masking), and reports **`+inf`** for active routes filling an exactly empty receiver (verified clean under `write_run` + `run_view.validate`: `problems = None`, and exact `+0.0` on disabled/both-empty routes).
  - **Finite-step surface & bulk free energy (`surface_free_energy_change_pJ`, used for both surface and bulk in `compute_half_step`) + `mu0_rt`:** keeps double-where guarded `log1p(dn / n0)` for small relative changes (`|dn| <= 0.5 * n0`) and uses overflow-safe direct endpoint log differences `G(n1) - G(n0)` for larger changes (`|dn| > 0.5 * n0`), matching Lean's `1,205.996266 pJ` and `598.419867 pJ` half-step heats across NumPy and compiled CPU JAX under `jax.debug_infs(True)`, with consistent `rt * (n * log_s)` boundary parenthesization and log-difference `mu0_rt`.
  - **Unit prose & regression assertions:** corrects `1 fmol/µm³ = 1,000 mM` in both `volume_surface_exchange.py` and `docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md` §1, and adds compact regression assertions inside `test_volume_surface_exchange.py::test_refusals_and_planted_faults` (`+0` IDs).
  - **2-round independent non-builder audit (D430/D454 A4, [REVIEW.md](/mnt/workspaces/Cells/fr69-float64-limits-review-20261220/REVIEW.md)):** **`APPROVE`** (`0` open blockers; Round 1 caught an intermediate `c_adj`/`sigma` underflow/overflow Second-Law sign-flip blocker + 3 nits, all independently verified resolved on `fd039f7b5` with `<= 1.14e-13` vs 80-digit `Decimal` and `185/185` extreme float64 fuzz states passing cleanly); Lean's `checks/membrane_surface.py` passed **`76/76`** (`limits` `12/12`, `exchange` `40/40`, `geometry` `24/24`).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/gate-fr69-float64-limits-20261220/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `25.5 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commit `f96678d8db10` [tree `f3966efec2ef`] landed bit-for-bit on `main` `a3175024b`):** `preflight` 0, `ruff` 0 (`2` `.py` files), IDs `12,344 → 12,344` (`+0`, `0` missing), pre-lock `8/8` (`113 s`, `cold 0`), `crossrev` **`11/11` identical** (`147 s`, `cold 0`), full Tiers 1+2 **`528/528` `0 changed`** (`520` ran + `8` reused, `1,100 s`, `cold 0`; `shadow-audit`: `clean_pass`, `0` false negatives), warm G1 **`113/113` equal** (`problems 0`, `169 s`, `cold 0`), privacy scan `0/0/0/0`.

## D533: Non-`src/` hygiene stack — D526/D529/D532 `standing.json` wording update (`9bdc4f209` → `88aad94b1`) & verbatim Tier-3 sharding of 3 heavy files with 0-timeout 112-file `tests/tier3_record.json` (`ed711656a` → `3be33eeba`) landed, and cold `nightly/20261221` PASSED

2026-12-21.

- **Head 1 — Standing & design-doc wording refresh (`standing-d526-d529-promotion` `9bdc4f20983f` → `88aad94b1945`, `3` docs files, `0` `src/` files, `+0` IDs):**
  - Clears pre-audit `"awaiting independent review and gate"` prose on `cells.model.triangulated_membrane_mechanics@1` and `cells.operator.volume_surface_exchange@1` in `docs/library/standing.json`, `docs/TRIANGULATED_MEMBRANE_MECHANICS_DESIGN.md`, and `docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md` (citing D526, D529, and D532) while explicitly **retaining `development` status** per the 20 December external review until folded-membrane conditioning and FR-69 mesh/input/replay hardening land (`scripts/library_pages.py --check` `0 findings over 25 pages`, `18/18` declarations/model-table pytest passed, privacy `0/0/0/0`).
- **Head 2 — Verbatim Tier-3 sharding of the 3 heavy `weekly/20261220` files & refreshed 0-timeout 112-file `tests/tier3_record.json` (`tier3-heavy-three-split` `ed711656aa3a` → `3be33eeba72b`, `10` non-`src/` files, `0` `src/` files, `+0` net pytest IDs):**
  - Shards `test_proton_buffer_kind.py` (`14 → 11` + `part3` [`2` FR-83] + `part4` [`1` FR-89]), `test_proton_buffer_kind_part2.py` (`5 → 3` + `part5` [`1` coupled FR-80] + `part6` [`1` Phase 2b continuum]), and `test_surface_pump_v3_imex.py` (`21 → 17`, dropping unused RK4 from Part 1, + `part2` [`4` RK4 dissipation/order]) verbatim (`+5` files, `+9` additions / `9` declared removals, `40 == 40`, all Lean/test helper imports preserved with `0` edits to `lean/`).
  - Strictly cold Lane A verification (`/mnt/workspaces/Cells/tier3-heavy3-verify-20261220/run/run.json`, `CPUs 0–3`, `--cap 1800`): **all `8/8` shards PASSED (`40/40` tests, `0` failures, `0` timeouts)** — `535 s`, `811 s`, `339 s`, `1,209 s`, `424 s`, `1,782 s`, `1,265 s`, `1,338 s`. Folded official cold `--cap 90` measurements into `tests/test_tiers.json` (`317` Tier 1 / `211` Tier 2 / `112` Tier 3) and refroze **`tests/tier3_record.json`** (`112/112` files, `1,354` tests, `0` failures, `0` timeouts, `0` unaligned).
- **Cold `nightly/20261221` (`4bca23a9f`, post-D532) PASSED (`/mnt/workspaces/Cells/nightly/20261221/verdict.json`):** `528/528` `0 changed`, `tiers_exit: 0`, `map_exit: 0`, `map_verdict: "passed"`, `526/528` traced.
- **Fast `strace`-scoped 2-head non-`src/` Lane B stack gate (`/mnt/workspaces/Cells/gate-hygiene-20261221/out/{stack.json,stack.log,gate/gate.log}`, D358):**
  - **PASS (`done = 0`, `7.6 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commits `88aad94b1945` [tree `ba9b3c5874b2`] and `3be33eeba72b` [tree `842ae9b3c816`] landed bit-for-bit on `main` `4bca23a9f`):** `preflight` 0, `ruff` 0 (`8` `.py` files), IDs `12,344 → 12,344` (`+9` additions / `9` declared removals, `0` missing), pre-lock `7/7` (`105 s`, `cold 0`), `strace`-selected Tiers 1+2 **`62/62` `0 changed`** (`55` ran + `7` reused, `351 s`, `cold 0`), privacy scan `0/0/0/0`.

## D534: 20 December external review wave (all 8 engine findings + Lean motor-allocation rounding) landed as 3-head stack (`5925f9107`, `e67424344`, `b580f46fe`)

2026-12-21.

- **Head 1 — Track A: Chronological daughter placement, observation-invariant propulsion & exact motor-allocation floor (`review3-division-motion` `eab879cbea0c` → `5925f9107fab`, `4` files: `src/cells/execution/live_session.py`, `src/cells/operators/moving_slot_division.py`, `tests/unit/test_pump_composite_writers.py`, `tests/unit/test_rotary_load_restart_part10.py`; `+0` net pytest IDs):**
  - **Review Finding 1 (High):** Records chronological division placement and start-of-segment port snapshots across sub-segments in `LiveMotorSession` so `step_propulsion` advances each parent to the split instant first, applies volume-weighted CoM-preserving daughter placement and orientation inheritance, and advances descendants from their inherited poses (with explicit vs omitted starting `positions` matching to `0 ULP` and `0.0` newborn pre-birth displacement).
  - **Review Finding 2 (High):** Records explicit empty propulsion sub-intervals during auto-division so stopping at `4 ms` when propulsion attaches at `4 ms` yields `0.0` pre-attachment travel, making 1-call (`0 → 6 ms`), 2-call (`0 → 4 → 6 ms`), and 3-call (`0 → 2 → 4 → 6 ms`) travel identical (`61.757 nm` on Reference 5) across NumPy and compiled CPU JAX while keeping the legacy fallback for direct `LiveSegmentResult` callers.
  - **Lean motor-allocation rounding:** Replaces `xp.floor(rf * nr_m_round + 1e-12)` in `apply_division_event` with exact Dekker/Veltkamp `_two_prod` floor (`_exact_product_floor`). Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/review3-division-motion-audit-20261221/REVIEW.md)): **`APPROVE`** (`0` blockers; Lean `moving_slot_division.py` `rotors` `48/48`, `precision` `32/32`, `compare_products` `6,607/6,607`, `windows` `2/2`, `paired` `32/32`; `28,446`-pair IEEE-754 sweep `0` misses; Reference 5 physical state 0-ULP bitwise identical to `4bca23a9f`).
- **Head 2 — Track B: Folded-normal & Meyer–Voronoi membrane stiffness bounds, normal-conditioning floor & authentic replay provenance/categorical tracks (`review3-membrane-and-replay` `2b89be15c825` → `e67424344624`, `5` files: `src/cells/laws/mechanics/membrane_surface.py`, `src/cells/models/triangulated_membrane.py`, `src/cells/records/membrane_replay.py`, `docs/TRIANGULATED_MEMBRANE_MECHANICS_DESIGN.md`, `tests/unit/test_triangulated_membrane_mechanics.py`; `+0` net pytest IDs):**
  - **Review Finding 3 (High):** Adds exact Loewner-order spectral bounds on all normal-derivative bending Hessian terms (`d\hat n_v`, `d^2\hat n_v`), a unified weighted Cauchy–Schwarz Term I bound using closed-form Meyer–Voronoi and smoothstep-blend corner area gradients plus acute Term III `vor_d2_f`, and a fail-closed `NORMAL_CONDITION_FLOOR = 1e-8` on `||N_v|| / sum A_f` in `domain_valid_from_geometry` (eliminating both the `265×` folded-normal under-bound and the Round 1 audit's `1.25×` acute high-aspect-ratio Meyer–Voronoi breach while tightening smooth-mesh bounds on 4 of 5 reference meshes).
  - **Review Findings 6–7 (High/Medium):** Replaces placeholder replay provenance and date in `membrane_replay.py` with `spatial_replay.engine_source()`, live UTC timestamps, explicit external `producer_source` handling, and fail-closed unit calibration (`length_scale` + `time_scale_s` or explicit `allow_uncalibrated_schematic=True` restricted strictly to `origin_kind="illustrative"`), and adds contract-valid integer categorical tracks (`uint8`/`int32`/`uint32`, `int64` narrowing, `"hold"`/`"sample_only"`, periodic seam unwrapping, pure-host zero-JAX). 2-round independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/review3-membrane-and-replay-audit-20261221/REVIEW.md)): **`APPROVE`** (`0` blockers, `0` nits; `0` breaches across `2,400` hill-climber + `88` targeted + `64` Term III exact-Hessian evaluations, `helfrich_benchmarks.py` `5/5`, Lean `geometry` `24/24`, Node `package.js` `0/0`).
- **Head 3 — Track C: Non-manifold pinch refusal, strict species keys, FR-69 replay provenance/categorical tracks & extreme-scale XLA FTZ / 0-ULP SSP hardening (`review3-fr69-and-replay` `8a2d9c1a9980` → `b580f46fe757`, `4` files: `src/cells/operators/volume_surface_exchange.py`, `src/cells/records/volume_surface_replay.py`, `docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md`, `tests/unit/test_volume_surface_exchange.py`; `+0` net pytest IDs):**
  - **Review Findings 4–5 (High):** Enforces an `O(F)` single-cycle / single-chain vertex-umbrella manifold check across both `triangulated_mesh_patch_graph` and `mesh_graph_from_membrane_surface` (rejecting pinched single-vertex topologies) and rejects unknown/misspelled species keys and boolean values fail-closed in `MeshPatchGraph.to_operator_blocks` and `parse_declaration`.
  - **Review Findings 6–7 (High/Medium):** Uses authentic `spatial_replay.engine_source()` and live UTC timestamps in `export_volume_surface_replay`, preserves contract integer categorical tracks across `entity_quantities` and `vertex_quantities` (pure-host zero-JAX, zero Spatial Replay v2 contract bump).
  - **Review Finding 8 (Low):** Replaces direct intermediate `n/V`, `n/A`, and `D_lat * w` evaluations with IEEE-754 normal `frexp`/`ldexp` exponent-scaled arithmetic hoisted once per half-step (`_PrecomputedStepFactors`), adds 0-ULP power-of-2 prescaled SSPRK(3,3)/scatter/increment combinations and FTZ-safe subnormal cancellation guards closing XLA:CPU float64 FTZ/DAZ transport erasure and mass loss, and unifies `bind_check_steps` and `compute_half_step` through `_prepare_step_factors` for strict 0-ULP static-vs-dynamic SSP parity. 2-round independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/review3-fr69-and-replay-audit-20261221/REVIEW.md)): **`APPROVE`** (`0` blockers; `25/25` non-manifold topologies rejected, `1,000`-case extreme FTZ/`DBL_MAX` sweep `0` bugs under `debug_infs` + `debug_nans`, `2,500/2,500` `±2 ULP` SSP boundary parity `0` mismatches, Lean `membrane_surface.py` `76/76`, benchmarks `4/4`, Node `package.js` `0/0`).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-review3-r2-20261221/out/{stack.json,stack.log,gate/gate.log}`):**
  - First attempt (`/mnt/workspaces/Cells/stack-review3-20261221/out/`) caught test-only checkout assumptions (`frozen_snapshot is False`) inside frozen gate snapshots in Track B/C replay tests (fixed with zero `src/` edits) plus a transient 2 s `ITIMER_REAL` wall-clock flake in unrelated `test_spatial_replay_recorder.py` under 4-worker load.
  - **PASS (`done = 0`, `25.2 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `5925f9107fab` [tree `011b62df08c7`], `e67424344624` [tree `7585e2d6a5f7`], and `b580f46fe757` [tree `8873600ee880`] landed bit-for-bit on `main` `beafaf739`):** `preflight` 0, `ruff` 0 (`11` `.py` files), IDs `12,344 → 12,344` (`+0`, `0` missing), pre-lock `10/10` (`102 s`, `cold 0`), `crossrev` **`11/11` identical** (`121 s`, `cold 0`), full Tiers 1+2 **`528/528` `0 changed`** (`518` ran + `10` reused, `1,093 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `157 s`, `cold 0`), privacy scan `0/0/0/0`.

## D535: Lean D534 membrane/division replays & 40/40 operator inventory refresh (`lean-d534-replay-20261221` `909069ecb` → `b4a6e59a7`) landed

2026-12-21.

- **Lean D534 replay & 40/40 inventory refresh (`lean-d534-replay-20261221` `909069ecbecc` → `b4a6e59a7038`, `18` strictly `lean/`-only files, `0` files outside `lean/`, `+0` pytest IDs):**
  - Refreshes `lean/registry.json` cleanly to D534 (`revision: 0abc6e761e5c5a24054e8b60740b8eab1ac22fc3`, `dirty: false`) achieving **100% coverage of all `75/75` laws and `40/40` operators** (adding `cells.operator.volume_surface_exchange@1`).
  - Adds 6 new verified Lean 4.19 claims & proofs (`TriangulatedMembrane.lean`, `VolumeSurfaceExchange.lean`, `lean/checks/membrane_surface.py`: `triangulated-membrane-curvature`, `triangulated-membrane-geometry`, `volume-surface-equilibrium`, `volume-surface-increment-log`, `volume-surface-rate-limit`, `volume-surface-step`) and clears `moving-slot-rotors` on D534 (bringing totals to **`189` proved claims: `184` numerical checked, `5` failed**).
- **Lane B `strace`-scoped gate & `lean-ready.sh` (`/mnt/workspaces/Cells/lean-d534-replay-20261221/qualification/{gate/gate.log,ready.log}`):**
  - **PASS & `GO` (`done = 0`, `18.6 min`, `CHECKS=tiers`, `SELECT=auto`, `PRELOCK=light`):** `preflight` 0, `ruff` 0 (`2` `.py` files), IDs `12,344 → 12,344` (`+0`), pre-lock `7/7` (`157 s`), selected Tiers 1+2 **`270/270` `0 changed`** (`263` ran + `7` reused, `956 s`, `cold 0`), `lean-ready.sh` **`GO`** (clean trial merge, `18` `lean/`-only files, all cited commits verified, privacy scan `0/0/0/0`).
  - Note: Lean's 1-commit docs follow-up `lean-d534-docs-20261221` (`bf81f46c3`, `12` `lean/` Markdown/JSON files on top of `909069ecb`) hit transient CPU-contention timeouts during concurrent host `scripts.sensory_panel` runs (`test_spatial_replay_recorder.py` / `test_cycle_kind.py` in Lean's run, `test_gates_gate.py` in re-gate) and will land once the host quiets down.

## D536: `visualizer` head 19 (`8d0fbaf92` → `67562b0ec` — D535 refresh + 20 Dec review Findings 9 & 10) landed

2026-12-22.

- **`visualizer` head 19 (`8d0fbaf92154` → `67562b0ec130`, `23` files strictly under `visualizer/`, `0` `src/` files, `0` `src/spatial/` or watched parity files, `+0` pytest IDs):**
  - Refreshes the Engine map, Laws library, cards, and Lean claims to D535 (`2409504c2`: `121` pieces, `15` models, `189` Lean claims — `184` checked / `5` failed with `moving-slot-rotors` cleared, `lean/registry.json` at `0abc6e761` with `40/40` operators), showing D533's `standing.json` and D534 apart without making a verdict pending the engine's `standing.json` promotion.
  - **20 Dec Review Finding 9:** Fixes rapid backward-seek stuck-loading state in the view (`spatial_eaten.js`, `spatial_exchange.js`, `spatial_field_grid.js`; zero reader/contract edits), keeping last successful display separate from pending reads with regression rows that fail without the fix.
  - **20 Dec Review Finding 10:** Carries `lean/claims.json` `numerical.result` verbatim across all `189` claims (`extract_lean_claims.py`, `laws_claims.js`), displays the three revisions separately (engine revision, Lean `registry.json` inventory revision, per-comparison tested engine/record revisions), and pins full-claim `lean/claims/<id>.md` links to `909069ec` (newest commit touching `lean/`).
  - Viewer checks at `fdf9113c3` (note-only commit above): Node `1,211` passed / `0` failed / `1` not run; browser `128/129` (`3,667/3,668`, sole miss a local test-server request drop in untouched `layers-example`, passing `6/6` standalone).
- **Lane A `strace`-scoped non-`src/` stack gate (`/mnt/workspaces/Cells/gate-viz-8d0fbaf92-20261222/out/{stack.json,stack.log,gate/gate.log}`, D358):**
  - **PASS (`done = 0`, `17.8 min` total, `LANE=A` `CPUs 0–3, 16–19`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `67562b0ec130` [tree `64aae91f423a`] landed bit-for-bit on `main` `2409504c2`):** `preflight` 0, IDs `12,344 → 12,344` (`+0`, `0` missing), pre-lock `7/7` (`104 s`, `cold 0`), `strace`-selected Tiers 1+2 **`270/270` `0 changed`** (`263` ran + `7` reused, `900 s`, `cold 0`), privacy scan `0/0/0/0`.

## D537: Lean D534 setup/replay docs follow-up (`lean-d534-docs-20261221` `bf81f46c3` → `b7fd693f8`) landed, and cold `nightly/20261222` passed

2026-12-22.

- **Lean docs follow-up (`lean-d534-docs-20261221` `bf81f46c3b3f` → `b7fd693f8`, `12` strictly `lean/`-only Markdown/JSON files, `0` files outside `lean/`, `+0` pytest IDs):**
  - Refreshes Lean setup and replay commands (`lean/README.md`, `lean/PROGRESS.md`, `lean/COVERAGE.md`) and repairs historical evidence links across `lean/claims.json` and 8 claim pages.
- **Qualification retry & `lean-ready.sh` (`/mnt/workspaces/Cells/lean-d534-docs-20261221/qualification-retry-20261222/qualification.result`):**
  - Exact-tip `/mnt/workspaces/Cells/lead-tools/lean-ready.sh bf81f46c3b3fb0c028ead10bc98ff6a66f198e1c /mnt/workspaces/Cells/lean-d534-docs-20261221/qualification-retry-20261222` returned **`GO`** against `origin/main` (`404083312`): gate `done = 0`, gated head exact tip, empty patch, clean trial merge, `12` strictly `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0`.
- **Cold `nightly/20261222` (`404083312`, Lane A):** **[PASSED](/mnt/workspaces/Cells/nightly/20261222/verdict.json)** (`tiers_exit: 0`, `map_exit: 0`, `map_verdict: "passed"`, `0 changed`, `525/528` traced, fresh `scope-map.json` published).

## D538: O2 first declared runnable molecular machine (`cells.machine.atp_synthase@1`, `bf2240829` → `a4d36358a`) and `visualizer` heads 20+21 (`0e103a4d3` → `914b2ece6`) landed

2026-12-22.

- **Head 1 — O2 declared runnable molecular machine (`o2-atp-synthase-machine` `bf2240829719` → `a4d36358a20c`, `17` files, `+1` test file `tests/unit/test_atp_synthase_machine.py` [cold measured `67.79 s`, Tier 2], `+3` pytest IDs):**
  - Introduces the neutral O2 machine registry (`src/cells/registry/machines.py`: `MachineRegistry`, `MachineDeclaration`, `BoundPiece`, `BiologicalIdentity`, `BiologicalPreparation` with optional `c_ring_subunits`, positive-only stoichiometry, and mandatory callable `build_transporter` + `build_world_definition` structurally refusing illustration-only entries) and `docs/O2_DECLARED_MACHINES_DESIGN.md` (scaling cost: `4` hand-edited files for the next machine, `0` registry/manifest/page-tool edits).
  - Adds the first declared runnable molecular machine `cells.machine.atp_synthase@1` (`src/cells/machines/atp_synthase.py`, `EC 7.1.2.2`, `GO:0045259`) with 4 `stoichiometry_only` biological reference preparations (`yeast_mito_c10` taxon `4932`, `bacillus_ps3_c10` taxon `2334`, `bovine_mito_c8` taxon `9913`, `spinach_chloroplast_c14` taxon `3562`), aligned `1000.0 mM` defaults across thermodynamic stall-potential / $\Delta\mathrm{pH}$ helpers and vesicle builders, runnable in both `resolved_pump_tissue@3` and `resolved_pump_composite@1` with compiled device/host restart parity.
  - Emits companion `cells.machines_manifest@1` via `python -m cells declarations --machines-out` alongside `--out` and `--standing-out` (`docs/library/DECLARATIONS_FORMAT.md`), leaving `cells.declarations@3` (`121` pieces, `15` models) and `cells.standing_manifest@1` backwards-compatible, adds `machines` standing record (`docs/library/standing.json`) and auto-generated library page (`docs/library/cells/machines/machine.atp_synthase@1.md`, `scripts/library_pages.py --check` `0` findings over `26` pages).
  - **2-round independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/o2-atp-synthase-audit-20261221/REVIEW.md)):** **`APPROVE`** (`0` open blockers/nits, `104/104` adversarial probes, `27/27` immutable frozen-snapshot tests, read-only `visualizer/tools/extract_laws.py` `0` errors/warnings, Lean `--live-registry` `75` laws / `40` operators, `ruff 0`, privacy `0/0/0/0`).
  - **D224 test-cost note:** `+3` pytest IDs (`tests/unit/test_atp_synthase_machine.py` `+2`, cold 1-file measured `67.79 s`, Tier 2, `/mnt/workspaces/Cells/o2-atp-synthase-measure-20261221/measure/measured.json`; `tests/unit/test_declarations.py` `+1`; `0` removed IDs).
- **Head 2 — `visualizer` heads 20+21 (`origin/visualizer` `0e103a4d351b` → `914b2ece6b27`, `52` files strictly under `visualizer/`, `0` `src/` files, `0` watched parity files, `+0` pytest IDs):**
  - Head 20 (`80d60c39c`): content-addressed `/r/store/<hash>/<name>` release store (`stage_site.mjs`), small page shell (`59 KB` / `15 KB` gzipped vs `6.9 MB`), `cells.visualizer.files@1` block (`files.js`), and browser-side public replay keep (`spatial_keep.js`, capped at `768 MiB` / half quota, digest-verified, About panel forget button).
  - Head 21 (`0e103a4d3`): fixes two drawing/UI faults (shared renderer reflection studio eliminating `12 MB`/open GPU memory leak in `environment.js`; single protein-search listener in `atlas_nav.js`), skips hidden picking triangles (`stage.js`), uses hardware 32-bit volume filtering where supported (`spatial_field_grid.js`), reduces replay panel layout/style thrashing (`styles.js`, `spatial_card.js`, body-model text cache), omits press-only forms from draw, and removes unused `src/standalone/laws-options/`.
  - Viewer checks at `e49a0338d` (note-only commit above): Node `1,233` passed / `0` failed / `1` not run; browser `129/129` (`3,681/3,681`); staged site check `272/272`; privacy scan `0/0/0/0`.
- **2-head Lane B full `src/` stack gate (`/mnt/workspaces/Cells/stack-o2-viz2021-b-20261222/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `29.5 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `a4d36358a20c` [tree `e177657a1d02`] and `914b2ece6b27` [tree `257153a067af`] landed bit-for-bit on `main` `9fc4cb1b9`):** `preflight` 0, `ruff` 0 (`11` `.py` files), IDs `12,344 → 12,347` (`+3` exact additions, `0` missing), pre-lock `11/11` (`174 s`, `cold 0`), `crossrev` **`11/11` identical** (`149 s`, `cold 0`), full Tiers 1+2 **`529/529` `0 changed`** (`518` ran + `11` reused, `1,276 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `167 s`, `cold 0`), privacy scan `0/0/0/0`.

## D539: Lean independent review fixes for `cells.machine.atp_synthase@1` (`o2-lean-review-fixes` `4cdfd6913` → `032b84836`) landed

2026-12-22.

- **O2 Lean review fixes (`o2-lean-review-fixes` `4cdfd691312c` → `032b8483601a`, `3` files `src/cells/machines/atp_synthase.py`, `docs/library/cells/machines/machine.atp_synthase@1.md`, `tests/unit/test_atp_synthase_machine.py`; `0` new test files, `+0` pytest IDs, `0` kernel edits):**
  - Resolves all 4 findings from Lean's independent review of O2 (`/mnt/workspaces/Cells/lean-o2-machine-20261222/REPORT.md`):
    1. **Implicit water:** adds law-aware `explicit_water: bool = True` to `thermodynamic_stall_potential_V` and `thermodynamic_stall_delta_ph` (`explicit_water=False` omits `mu["Water"]` and `ln(water / c0)` for `SINGLE_ATP_LAW_ID` and refuses non-unit `water_p_mM`), and refuses incompatible explicit water inputs (`water_p_mM`/`water_n_mM != c0`, `held_water=False`, non-zero `potentials["Water"]`) on `SINGLE_ATP_LAW_ID` builders with `ConfigError`.
    2. **Signed log-sum stall arithmetic & finite-output guards:** replaces intermediate concentration products/ratios with `_finite_fsum` signed log sums across reaction quotients, proton gradients, and buffer `mu_hb` (exact `0.0` for balanced loads across `1e-300..float_max`, exact `-18.7607463 V` / `+17.8380867 V` across extreme proton gradients, fail-closed `ConfigError` on non-finite outputs).
    3. **Positive finite capacity product:** validates `capacity_fmol_s = rate_constant * abundance` is finite and strictly `> 0.0` before returning the population (refusing `1e-200 * 1e-200 -> 0.0` and `1e200 * 1e200 -> inf`).
    4. **Biological metadata & primary structural citations:** replaces mixed organism stalk labels with conserved F-type functional roles noting bacterial (`b₂δ`/`γε`), chloroplast (`bb'δ`/`γε`), and mitochondrial (single `b` / `γδε`) lineage differences, cites primary structures (`PDB:2XOK`, `PDB:6N2Y`, `PDB:2XND`, `PDB:2W5J`) alongside turnover studies with tight-coupling `c/3` caveats, and regenerates `docs/library/cells/machines/machine.atp_synthase@1.md` (`scripts/library_pages.py --check` `0 findings over 26 pages`).
  - **Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/o2-lean-review-audit-20261222/REVIEW.md)):** **`APPROVE`** (`0` blockers; Lean's exact reproducer driver passed **`30/30` ordinary** and **`11/11` `--limits`** with exit `0`, `41/41` standalone edge probes, `27/27` immutable frozen-snapshot tests, `ruff 0`, privacy `0/0/0/0`).
- **Lane B full `src/` restack gate (`/mnt/workspaces/Cells/stack-change1-o2fix-20261222/out/restack/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `24.0 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commit `032b8483601a` [tree `912bbc77beeb`] landed bit-for-bit on `main` `3b504652f`):** `preflight` 0, `ruff` 0 (`2` `.py` files), IDs `12,347 → 12,347` (`+0`, `0` missing), pre-lock `8/8` (`65 s`, `cold 0`), `crossrev` **`11/11` identical** (`109 s`, `cold 0`), full Tiers 1+2 **`529/529` `0 changed`** (`521` ran + `8` reused, `1,102 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `166 s`, `cold 0`), privacy scan `0/0/0/0`.

## D540: Three priority moving-swimmer upgrades — exact motor timing (`4c3f536ce`), compensated restaging accounting (`eb075ed13`), and one physical box contact across mesh sizes (`fe6bcd526`) landed

2026-12-22.

- **Head 1 — Exact motor timing with a fixed field clock (`swimmer-change1-motor-timing` `2d1e121f0b34` → `4c3f536ce29f`, `11` files, `0` new test files, `+3` pytest IDs):**
  - Adds Markovian `field_substep_elapsed_s` (`["field_clock"]`, `"level"`, `"s"`), `SUBSTEP_END_RTOL = 1e-9`, and optimization-barrier-protected `_field_tick_span_s` across all 8 `apply_event*`, `_first_half`, `_second_half_mid`, all 9 `_second_half*` / `_second_half_boundary*`, and all `own_valid*` paths in `src/cells/operators/continuum_field_exchange.py` so motor events split cell/rotor integration inside a step while staging, unstaging, ADI-CN diffusion, and port moves stay strictly on original field dates (`elapsed == 0.0` & `step_count % K_exch == 0`), carrying live signed `field_interval_uptake_fmol` transfers across reversals with zero double-counting of motion, heat, or work.
  - Removes `continuum_field_exchange@1` from `_FIXED_DT_ALWAYS` in `src/cells/execution/live_session.py` (retaining `liquid_routing@1` fixed-dt guards), separates `field_step_count` / `field_substep_elapsed_s` from `EventGrid.step_index` across port moves, division triggers, trajectory export, and mid-step snapshot reload, guards `moving_slot_division.apply_division_event` (`elapsed == 0.0`) and `ContinuumReplayRecorder` mid-step cadence, refreshes `docs/library/cells/operators/operator.continuum_field_exchange@1.md`, and adds the `48.828125 µs` reversal inside a `195.3125 µs` step regression (`compile_count == 1`, `row_checks_compile_count == 1`, `0-ULP` mid-step snapshot & replay parity).
  - **Independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/swimmer-change1-audit-20261222/REVIEW.md)):** **`APPROVE`** (`0` blockers; verified 12-split dense reversals, `k = 50,000`, real coupled H+ mid-step sign reversals across all 6 ledgers, `0-diff` non-field jaxpr, `0-ULP` unsplit CFE parity across 10 runs, frozen-snapshot cold tests, `ruff 0`, privacy `0/0/0/0`).
- **Head 2 — Compensated accounting across repeated port contact (`swimmer-change2-compensated-restage` `81f3469ca511` → `eb075ed130f4`, `23` files vs Head 1, `0` new test files, `+3` pytest IDs):**
  - Carries Knuth double-double low parts `field_restage_delta_comp_fmol` and `field_counter_ion_restage_delta_comp_fmol` (`two_sum` / `pair_add` with XLA `optimization_barrier`) across all 8 `apply_event*` updates, `own_valid*`, `field_debit_sync`, `BufferedContinuumFieldExchange.summary`, `docs/library/cells/operators/operator.continuum_field_exchange@1.md`, and generic snapshots/checkpoints (`records/io.py`, `windows.py`, `LiveMotorSession`), dropping `|field_port_reference_amount_fmol|` from `IncrementContinuumFieldExchange.own_magnitudes` while retaining it in `magnitude_terms` for `base_mode != "disjoint"`.
  - Adds elementwise `OUTSIDE_PAIR_KEY` / `add_outside_pair` / `add_outside_term` / `finalize_outside` in `src/cells/numerics/compensated_sum.py` and static opt-in `keep_outside_pair=False` across `surface_tissue.py`, `surface_pump_checks.py`, `surface_pump_v2.py`, `surface_pump_v3.py`, `pump_composite.py` (with fail-closed mutation guard), and all 11 co-operating `outside`-mutating operators (`0-diff` jaxprs on all non-CFE worlds).
  - Reduces peak `55,000 mM` Water discrepancies across repeated port contact/separation from `~4.44e-12 fmol` to **`<= 2.03e-20 fmol` (`< 4.75e-20 fmol`)** across `field_debit_sync`, separate `outside` balance (moving, stationary collided, and stationary disjoint ports), and `total`, with `0-ULP` mid-contact checkpoint parity and planted-fault verification.
  - **2-round independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/swimmer-change2-audit-20261222/REVIEW.md)):** **`APPROVE`** (`0` blockers; Round 2 delta verified exact Change 1+2 merge integrity, `10.7×` 1-CPU test trim to `8.70 s` in `test_species_exchange.py` with compiled `LiveMotorSession` + mid-step-reversal check in Tier-3 `part6`, `0-diff` D148 jaxprs, `ruff 0`, privacy `0/0/0/0`).
- **Head 3 — One physical contact across mesh sizes (`swimmer-change3-physical-contact` `5ea9559bece6` → `fe6bcd526cc3`, `10` files vs Head 2, `0` new test files, `+5` pytest IDs):**
  - Adds physical `"box"` contact footprint (`FOOTPRINT_BOX = 3`, `size_m` scalar or `[Lx, Ly, Lz]`, supporting a `2 µm` cube across `2 µm` and `1 µm` meshes with one exterior node `o_p` of declared volume $V_{0,p} = V_{\text{contact},p}$, `PHYSICAL_CONTACT_LAYOUT_FIELDS` attached statically only on box variants so non-box worlds keep exact `0-diff` D148 jaxprs).
  - Implements `_merge_1d_axis_stencils` + `_box_overlap_stencils` with compensated proportional 3D normalization (guaranteeing unique merged voxel overlaps before staging, competition, and work, and `f_max - 1 <= 2 ULPs` up to `K = 512`), generalizes Law A* competition (`D_v = sum rho_p w_{p,v}` so isolated and boundary-sharing disjoint cubes stay at `sigma = 1.0`), threads `s_p = sigma_p * rho_p` and `V_{0,p}` across all neutral/overlapping/buffered total/increment staging, unstaging, volume-gauge bridge, `cell_growth`, and `LiveMotorSession` paths while keeping Cells' conservative exchange law as the default, and fixes `continuum_replay._reconstruct_phase1_slot_debit` for `rho != 1`.
  - Combined `1 + 2 + 3` check (two `2 µm` cubes on a `1 µm` `55,000 mM` Water increment mesh with repeated contact + mid-step sub-tick splits) achieves `max|field_debit_sync| = 4.04e-28 fmol`, `max|outside|` `<= 3.61e-23 fmol` (moving & stationary), `max|total| = 3.61e-23 fmol`, and `max_field_grid_energy = 1.54e-20 pJ`.
  - **3-round independent non-builder audit ([REVIEW.md](/mnt/workspaces/Cells/swimmer-change3-audit-20261222/REVIEW.md)):** **`APPROVE`** (`0` blockers; Round 2 closed all 3 Round 1 blockers — 3D proportional rescaling up to `K=512`, `9/9` `0-diff` D148 jaxprs, and cold `test_species_exchange.py` trim with compiled buffered+rotor check in Tier-3 `part7`; Round 3 verified `0` dropped lines across all 34 merged files, `9/9` `0-diff` jaxprs vs `81f3469ca`, cold `test_species_exchange.py` `63/63` in `69.86 s`, `ruff 0`, privacy `0/0/0/0`).
- **D224 test-cost note:** `+11` exact pytest IDs across existing files (`0` new test files, `0` removed IDs): `test_species_exchange.py` (`+5`, combined cold `63/63` in `69.86 s`), `test_pump_composite_writers.py` (`+1`, `18.00 s`), `test_spatial_replay_recorder.py` (`+2`, `0.07 s` + `0.74 s`), `test_species_sums.py` (`+1`, `0.16 s`), Tier-3 `test_rotary_load_restart_part6.py` (`+1`, `66.4 s`), and Tier-3 `test_rotary_load_restart_part7.py` (`+1`, `64.7 s`).
- **3-head Lane B full `src/` stack gate (`/mnt/workspaces/Cells/stack-swimmer-123-20261222/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `27.8 min` total, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, exact gated trial commits `4c3f536ce29f` [tree `d5c0f580352b`], `eb075ed130f4` [tree `b88f636c01cc`], and `fe6bcd526cc3` [tree `1e6152386ef8`] landed bit-for-bit on `main` `51a03e6bc`):** `preflight` 0, `ruff` 0 (`33` `.py` files), IDs `12,347 → 12,358` (`+11` exact additions, `0` missing), pre-lock `13/13` (`254 s`, `cold 0`), `crossrev` **`11/11` identical** (`149 s`, `cold 0`), full Tiers 1+2 **`529/529` `0 changed`** (`516` ran + `13` reused, `1,090 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `172 s`, `cold 0`), privacy scan `0/0/0/0`.

## D541: Non-`src/` `standing.json` D534/D540 update (`8b06d46fb`), `visualizer` head 22 (`5e9f3ee6f`), and Lean D539 ATP synthase proofs (`4679e4c79`) landed

2026-12-22.

- **Head 1 — Non-`src/` `standing.json` D534/D540 update (`standing-d534-d540-20261222` `5d847503ee5b` → `8b06d46fb08e`, `7` strictly `docs/`-only files, `+0` pytest IDs):**
  - Promotes `cells.model.triangulated_membrane_mechanics@1` and `cells.operator.volume_surface_exchange@1` from `development` → `landed` in `docs/library/standing.json` (recording D534 hardening while preserving earlier `development` records and explicit CPU-only / fixed-topology / no-pre-registered-comparison limits).
  - Adds D540 standing record and updated scope on `cells.operator.continuum_field_exchange@1` (exact motor-event sub-stepping, Knuth compensated restaging/outside balance, and physical `"box"` contact across mesh sizes, keeping existing limits) and D534/D540 records on `cells.operator.moving_slot_division@1`.
  - Refreshes standing text in `docs/TRIANGULATED_MEMBRANE_MECHANICS_DESIGN.md`, `docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md`, and `docs/O2_DECLARED_MACHINES_DESIGN.md`, and auto-renders `docs/library/cells/operators/operator.continuum_field_exchange@1.md`, `docs/library/cells/operators/operator.moving_slot_division@1.md`, and `docs/library/README.md` (`scripts/library_pages.py --check` `0 findings over 26 pages`, `test_library_pages.py` + `test_declarations.py` `15/15`).
- **Head 2 — `visualizer` head 22 (`origin/visualizer` `5601dba1edbe` → `5e9f3ee6fb9c`, `15` files strictly under `visualizer/`, `0` `src/` or watched parity files, `+0` pytest IDs):**
  - Makes many-body replay openings non-blocking (custom tubes, shared body-form geometry, one form per task: longest task `1.3–1.9 s` → `181–204 ms`), speeds values-table seek layout (`40–61 ms` → `23 ms`), retries dropped replay data requests (`src/replay/source.js`), and releases all remaining body-model GPU resources on leave.
  - Viewer checks at `38761d031` (note-only commit above): Node `1,235` passed / `0` failed / `1` not run; browser `129/129` (`3,681/3,681`); privacy scan `0/0/0/0`.
- **2-head Lane B `strace`-scoped non-`src/` stack gate (`/mnt/workspaces/Cells/stack-standing-viz22-20261222/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `17.0 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commits `8b06d46fb08e` [tree `423a6ab14258`] and `5e9f3ee6fb9c` [tree `845b14b16aa9`] landed bit-for-bit on `main` `2f2c701ac`):** `preflight` 0, IDs `12,358 → 12,358` (`+0`, `0` missing), pre-lock `7/7` (`67 s`, `cold 0`), `strace`-selected Tiers 1+2 **`410/410` `0 changed`** (`403` ran + `7` reused, `955 s`, `cold 0`), privacy scan `0/0/0/0`.
- **Lean D539 ATP synthase proofs & replay (`lean-o2-d539-20261222` `15710639b79d` → `4679e4c794d0`, `8` strictly `lean/`-only files, `+0` pytest IDs):**
  - Adds `lean/CellsProofs/Chemistry/ATPSynthaseMachine.lean` (proving ATP synthase clamp identities) and `lean/checks/atp_synthase_machine.py` (recording D539 replay and resolved boundary cases), and links the published machine replay to proof and source checks in `lean/claims/atp-synthase-stall.md`, `lean/claims.json`, `lean/COVERAGE.md`, `lean/PROGRESS.md`, and `lean/README.md` (`189` claims: `184` checked / `5` failed).
  - Exact-tip `/mnt/workspaces/Cells/lead-tools/lean-ready.sh 15710639b79da518ed8c1eb48578b379b7933fbd /mnt/workspaces/Cells/lean-o2-machine-20261222/qualification-d539 5e9f3ee6fb9cbf081e1b81fa968ed78d002f957c` returned **`GO`**: Lane B gate `done = 0` (`409` selected files, `0 changed`), gated head exact tip, empty patch, clean trial merge touching `8` strictly `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0`.

## D542: `visualizer` head 23 (`a175e11bc` → `64fe36755`, D541 refresh & declared machine) landed, and cold `nightly/20261223` passed

2026-12-23.

- **`visualizer` head 23 (`origin/visualizer` `a175e11bc108` → `64fe3675544c`, `36` files strictly under `visualizer/`, `0` `src/` or watched parity files, `+0` pytest IDs):**
  - Refreshes the Engine map, Laws library, Machines bench, and cards to D541 (`d2118347b`, clean: `declarations.json`, `standing.json`, and new companion `machines.json` byte-for-byte from `python -m cells declarations`; `121` pieces, `15` models, `23` stated pieces, `3` stated models, `1` declared runnable machine `cells.machine.atp_synthase@1`, `189` Lean claims `184` checked / `5` failed from `15710639b`).
  - Places `cells.machine.atp_synthase@1` on the Engine map ("Declared machines") and Machines bench in the engine's words (landed not qualified, 5 of 6 bound pieces runnable, 4 `stoichiometry_only` preparations, FR-13 three-layer machine unbuilt, schematic drawing distinct from engine machine; held to manifest by 15 planted faults), adds D540's three moving-swimmer upgrades and D541's `landed` promotions (`triangulated_membrane_mechanics@1`, `volume_surface_exchange@1`) beside prior `development` records, and closes older card/map link gaps.
  - Viewer checks at `2f01c5821` / `b942ac6be` (note-only commit above): Node `1,236` passed / `0` failed / `1` not run; browser `128/129` (`3,682/3,683` under host load, sole chart-wait miss in `spatial-shapes` passing `3/3` standalone and `74/74` after `b942ac6be` wait fix); privacy scan `0/0/0/0`.
- **Lane B `strace`-scoped non-`src/` stack gate (`/mnt/workspaces/Cells/gate-viz-h23-20261223/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `8.2 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `64fe3675544c` [tree `0478c841c978`] landed bit-for-bit on `main` `d2118347b`):** `preflight` 0, IDs `12,358 → 12,358` (`+0`, `0` missing), pre-lock `7/7` (`151 s`, `cold 0`), `strace`-selected Tiers 1+2 **`54/54` `0 changed`** (`47` ran + `7` reused, `341 s`, `cold 0`), privacy scan `0/0/0/0`.
- **Cold `nightly/20261223` (`d2118347b`, Lane A):** **[PASSED](/mnt/workspaces/Cells/nightly/20261223/verdict.json)** (`tiers_exit: 0`, `map_exit: 0`, `map_verdict: "passed"`, `0 changed`, `526/529` traced, fresh `scope-map.json` published).

## D543: Lean D540 operator-link refresh & box-contact proofs/reproducer (`lean-d540-box-contact-20261222` `67c8ce527` → `125a368cb`) landed

2026-12-23.

- **Lean D540 inventory & box-contact branch (`lean-d540-box-contact-20261222` `67c8ce527a25` → `125a368cb6a5`, `9` strictly `lean/`-only files, `+0` pytest IDs):**
  - Includes `b0be02df4` (refreshes `lean/registry.json` & `lean/COVERAGE.md` for nine operator source links moved by D540, retaining `75/75` laws and `40/40` operators) plus `lean/CellsProofs/Tissue/BoxContact.lean`, `lean/checks/box_contact.py`, and updated `lean/claims/overlapping-field-exchange.md` / `lean/claims.json` / `lean/PROGRESS.md` / `lean/README.md`.
  - All `80/80` NumPy-geometry allocation and return cases pass; opens an actionable compiled CPU JAX sampling finding on D540 aligned physical box contacts (`6/16` field events fail under compiled CPU JAX while `8/8` NumPy pass, linked to XLA FMA/lower-edge rounding in `src/cells/numerics/continuum_grid.py:_box_overlap_stencils`) — queued for immediate engine fix.
  - Exact-tip `/mnt/workspaces/Cells/lead-tools/lean-ready.sh 67c8ce527 /mnt/workspaces/Cells/lean-d540-box-contact-20261222/qualification origin/main` returned **`GO`** against `2b3d1fb7b`: gate `done = 0`, gated head exact tip, empty patch, clean trial merge (`9` strictly `lean/`-only files), all cited commits valid, privacy scan `0/0/0/0`.

## D544: `visualizer` head 24 (`ae9052170` → `cc77dc279`, 3D PDB-measured Machines bench shapes) landed

2026-12-23.

- **`visualizer` head 24 (`origin/visualizer` `ae90521702a8` → `cc77dc279964`, `99` files strictly under `visualizer/`, `0` `src/` or watched parity files, `+0` pytest IDs):**
  - Replaces flat cards on the Machines bench with 3D shapes measured from experimental PDB structures across species benches (drawn/cards: planarian `73/0`, human `76/0`, mouse `76/0`, fruit fly `73/0`, thale cress `39/5`, *M. pneumoniae* `10/1`, Syn3A `8/1`, with all 7 remaining cards stating their reasons and borrowed relative structures disclosing entry, organism, and approximation upfront without changing any Cells modelling claim or status).
  - Viewer checks at `714ac313f` (note + main docs merge above): browser `129/129` (`3,685/3,685`), Node `1,237` passed / `0` failed / `1` not run; privacy scan `0/0/0/0`.
- **Lane B `strace`-scoped non-`src/` stack gate (`/mnt/workspaces/Cells/gate-viz-h24-r2-20261223/out/{stack.json,stack.log,gate/gate.log}`):**
  - First attempt (`/mnt/workspaces/Cells/gate-viz-h24-20261223/out/`) passed `53/54` and hit a transient `300 s` wall-clock timeout on unrelated `tests/unit/test_gates_gate.py` (`now: [null, {}]`, zero assertion failures, passing in `88 s` on bisect) under heavy concurrent host load.
  - **Retry PASS (`done = 0`, `237 s` tiers / `5.7 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=tiers`, `SELECT=auto`, exact gated trial commit `cc77dc279964` [tree `4724b3cdcc87`] landed bit-for-bit on `main` `7b4eec429`):** `preflight` 0, IDs `12,358 → 12,358` (`+0`, `0` missing), pre-lock `7/7`, `strace`-selected Tiers 1+2 **`54/54` `0 changed`** (`47` ran + `7` reused, `237 s`, `cold 0`), privacy scan `0/0/0/0`.

## D545: Lean D540 split-field timing & compensated restaging proofs (`lean-field-clock-20261223` `8a2277c15` → `1ead1ea9a`) landed

2026-12-23.

- **Lean D540 field-clock & compensated-restaging branch (`lean-field-clock-20261223` `8a2277c1533e` → `1ead1ea9a202`, `9` strictly `lean/`-only files, `+0` pytest IDs):**
  - Adds `lean/CellsProofs/Tissue/FieldClock.lean` (`10` new axiom-checked Lean 4.19 theorems proving split-field timing and compensated restaging invariants) and `lean/checks/field_clock.py`, updating `lean/CellsProofs.lean`, `lean/COVERAGE.md`, `lean/PROGRESS.md`, `lean/README.md`, `lean/claims.json`, `lean/claims/field-increment.md`, and `lean/claims/moving-port-inventory.md`.
  - Independent numerical verification: **`60/60`** split-versus-unsplit field comparisons pass across NumPy and compiled CPU JAX; exact per-port accounting confirmed across repeated contact/separation (deliberately removing compensation produces opposite $\pm 2^{-56}\text{ fmol}$ errors invisible to global conservation); 3 existing engine regression tests pass (including compiled motor reversal and checkpoint restart).
  - Exact-tip `/mnt/workspaces/Cells/lead-tools/lean-ready.sh 8a2277c1533e2d836930bcb715d44b0b846ab527 /mnt/workspaces/Cells/lean-field-clock-20261223/qualification origin/main` returned **`GO`** against `5b8692dfa`: gate `done = 0`, gated head exact tip, empty patch, clean trial merge (`9` strictly `lean/`-only files), all cited commits valid, privacy scan `0/0/0/0`.

## D546: Compiled CPU JAX physical box-contact sampling fix (`fix-box-contact-fma-20261223` `0cbab0281` → `ce0b5624a`) landed

2026-12-23.

- **Compiled CPU JAX box-contact sampling fix (`fix-box-contact-fma-20261223` `0cbab0281506` → `ce0b5624a87d`, `2` files, `+0` pytest IDs):**
  - Resolves the D543 Lean finding (`lean/checks/box_contact.py --events` `6/16` compiled CPU JAX failures) and 23 December external review Finding 1 (compiled periodic passive chemical transfer reversal on aligned `2 µm` box contact) in `src/cells/numerics/continuum_grid.py:_box_overlap_stencils` (`+25/-2`) with aligned-face and partial `jax.vmap` regressions in `tests/unit/test_species_exchange.py` (`+106`).
  - Root cause: XLA `AlgebraicSimplifier` replaced `/ dx` with `* (1 / dx)` and XLA loop fusion duplicated `i0 = floor(u_c - h_d)` into two separate fused kernels (one with LLVM FMA yielding `i0 = -1` for `idx_d` and one without FMA yielding `i0 = 0` for `ov`), zipping mismatched voxel indices and overlap weights.
  - Fix: optimization-barrier-protected true IEEE-754 `divide`, `(u_c, h_d)`, `(u_a, u_b, i0)`, partial-`vmap`-safe `dx_m[d]` shape preservation (`xp.where(pos_ok & size_ok, dx_m[d], dx_m[d])`), and a `w_3d` barrier immediately prior to `compensated_axis_sum`, preserving strict `0-diff` D148 jaxprs across all non-box footprints.
  - Independent read-only audit (`/mnt/workspaces/Cells/fix-box-contact-fma-audit-20261223/REVIEW.md`, Round 1 + Delta Check): **`APPROVE`** (`0` blockers, `0` nits; `lean/checks/box_contact.py` `80/80` + `--events` **`16/16`** exit `0`, `10/10` true IEEE-754 divides in HLO, bitwise `0.0` NumPy-vs-JAX parity including partial `vmap` & `rho=216`, `9/9` `0-diff` non-box jaxprs).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-boxfix-o2m2-20261223/out/restack/{stack.json,stack.log,gate/gate.log}`):**
  - Initial 2-head stack run (`/mnt/workspaces/Cells/stack-boxfix-o2m2-20261223/out/gate/tiers-1+2/summary.json`) passed `crossrev 11/11` and `529/530` Tiers 1+2 before hitting a transient `300 s` wall-clock timeout on unrelated `tests/unit/test_cycle_kind.py` (`now: [null, {}]`, `0` assertion failures) under heavy concurrent host load, triggering `stack.sh`'s automatic solo restack of Head 1 (`fix-box-contact-fma-20261223`).
  - **Restack PASS (`done = 0`, `25.0 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `ce0b5624a87d` [tree `ebccdf530ce5`] landed bit-for-bit on `main` `383117c83`):** `preflight` 0, `ruff` 0 (`2` `.py`), IDs `12,358 → 12,358` (`+0`, `0` missing), pre-lock `8/8` (`116 s`, `cold 0`), `crossrev` **`11/11` identical** (`114 s`, `cold 0`), full Tiers 1+2 **`529/529` `0 changed`** (`521` ran + `8` reused, `1,103 s`, `cold 0`), warm G1 **`113/113` equal** (`166 s`, `cold 0`), privacy scan `0/0/0/0`.
  - Remaining 23 Dec external review items (Finding 1 full 20 ms regression, Findings 2–3 double-double face-touch & translation geometry, Finding 5 linear-memory overlap check, Finding 4 manual-division replay history, and Findings 6–8 O2 defaults/validation/atomic publication stacked on `o2-second-machine-20261223`) follow in Wave A on top of D546.

## D547: 23 Dec external review Wave A1 (`36fc5593a`, `f3d118f22`) — box-contact geometry/memory hardening, 2nd O2 machine `bacterial_flagellar_motor@1`, and O2 validation/atomic publish landed

2026-12-23.

- **Head 1 — Box-contact geometry, translation & linear-memory disjointness hardening (`review4-box-geom-memory-20261223` `c315929c6422` → `36fc5593a526`, `3` files, `+0` pytest IDs; 23 Dec Review Findings 1 full-run, 2, 3, 5):**
  - Upgrades `src/cells/numerics/continuum_grid.py:_box_overlap_stencils` to unified double-double local-voxel coordinates (`two_sum` + `pair_add`, barriered Dekker/Veltkamp `_two_prod(i0, dx)` residual refinement, `_dd_div`, exact width symmetry, and `np.errstate` host warning hygiene), eliminating NumPy's `3.47e-17` spurious face-touch overlap (`x = 2.8 µm` exact `0.0` with `-1 ULP` overlap preserved) and `32-ULP` translation occupancy drift (`x = 27.2–10027.2 µm` `+0.0 ULP`), while keeping `22/22` true IEEE-754 divides in XLA HLO, `0/683` FMA fusions, and `8/8` `0-diff` non-box jaxprs.
  - Replaces quadratic `(P·K)^2` broadcasting in `cg.footprints_overlap` with $O(PK \log(PK))$ lex-sort duplicate detection (`np.lexsort` / `jax.lax.sort`) and adds `_disjoint_ok_if_enforced` across all 4 buffered event paths in `src/cells/operators/continuum_field_exchange.py` (`tracemalloc` peak at `P=8, K=512` drops `48.01 → 0.173 MiB`, `277×` reduction; `apply_event_buffered`/`increment` `0.358–0.359 MiB`).
  - Adds full 20 ms compiled/host reversed-transfer regressions (`1.5 mM` outward & `0.5 mM` inward across periodic & reflecting boundaries) plus Finding 2/3/5 regressions in `tests/unit/test_species_exchange.py` (consolidated to `120.91 s` cold solo).
  - 2-round independent read-only audit (`/mnt/workspaces/Cells/review4-box-geom-audit-20261223/REVIEW.md`): **`APPROVE`** (`0` blockers, `0` nits; `384/384` exact `Fraction` randomized checks, `151/151` `footprints_overlap` checks, Lean `box_contact.py` `80/80` + `--events` `16/16` exit `0`).
- **Head 2 — 2nd O2 declared runnable molecular machine `cells.machine.bacterial_flagellar_motor@1`, Viz Head-23 doc polish, and O2 review hardening (`review4-o2-validation-publish-20261223` `687bb10be031` incl. `o2-second-machine-20261223` `bd041f22c11d` → `f3d118f22ef2`, `16` files + folded `tests/test_tiers.json`, `+2` pytest IDs; 23 Dec Review Findings 6, 7, 8):**
  - Adds `cells.machine.bacterial_flagellar_motor@1` (`src/cells/machines/bacterial_flagellar_motor.py`, `docs/library/cells/machines/machine.bacterial_flagellar_motor@1.md`, `tests/unit/test_bacterial_flagellar_motor_machine.py` cold `115.97 s` Tier 2 folded into `tests/test_tiers.json`): `0` O2 registry/page infrastructure edits, `5/5` runnable bound pieces, `4` verified `stoichiometry_only` preparations, plus Viz Head-23 doc polish (`CURRENT_PLAN.md`, `FEATURE_REQUESTS.md`, `LIVE_MOTOR_CONTROL_DESIGN.md`, `standing.json`).
  - **Finding 6:** Unifies `DEFAULT_PH_N = 7.4` and `DEFAULT_PH_P = 6.8` across `thermodynamic_stall_delta_ph` and `build_atp_synthase_vesicle_definition` in `src/cells/machines/atp_synthase.py` (`12/12` zero-flux stall parity across all 4 preparations on NumPy & compiled CPU JAX; `lean/checks/atp_synthase_machine.py --limits` PASS).
  - **Finding 7:** Hardens `cells.machines_manifest@1` validation in `src/cells/registry/declarations.py` (`validate_machines_manifest`, unhashable-JSON `TypeError` guards, unique `preparation_id`, non-empty citation/DOI/cited-provenance checks, controlled `status_vocabulary`, and full bidirectional registry reconciliation across all models and required/optional `bound_pieces`) with `0` schema key changes and unmodified `visualizer/tools/extract_laws.py` exiting `0` with `0` stderr bytes.
  - **Finding 8:** Makes multi-file manifest publication (`--out` / `--standing-out` / `--machines-out`) atomic via upfront path/parent validation, in-memory payload verification, umask-preserving sibling temp files + `os.replace`, and rollback on error (`0` partial/temp files on failure, clean retry, direct `python -m cells.registry.declarations` guard).
  - Independent read-only audits (`/mnt/workspaces/Cells/o2-second-machine-audit-20261223/REVIEW.md` Round 2 & `/mnt/workspaces/Cells/review4-o2-audit-20261223/REVIEW.md` Round 2): both **`APPROVE`** (`0` blockers, `29/29` frozen-snapshot tests, `library_pages.py --check` `0 findings over 27 pages`).
- **2-head Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-waveA1-boxgeom-o2-20261223/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `37.7 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=crossrev,tiers,g1`, exact gated trial commits `36fc5593a526` [tree `dd5fbf9b7a87`] and `f3d118f22ef2` [tree `86e9ef3eab23`] landed bit-for-bit on `main` `07dde1695`):** `preflight` 0, `ruff` 0 (`10` `.py`), IDs `12,358 → 12,360` (`+2`, `0` missing), pre-lock `11/11` (`471 s`, `cold 0`), `crossrev` **`11/11` identical** (`342 s`, `cold 0`), full Tiers 1+2 **`530/530` `0 changed`** (`520` ran + `10` reused, `1,286 s`, `cold 0`), warm G1 **`113/113` equal** (`165 s`, `cold 0`), privacy scan `0/0/0/0`.

## D548: 23 Dec external review Wave A2 — manual-division historical propulsion replay (`7d1f0059e` → `8fa16e9e6`, closing Finding 4 & 8/8 engine findings) landed

2026-12-23.

- **Manual-division & non-dividing historical propulsion replay hardening (`review4-manual-division-history-20261223` `7d1f0059e60a` → `8fa16e9e61ec`, `3` files, `+0` pytest IDs; 23 Dec Review Finding 4):**
  - Resolves Finding 4 in `src/cells/execution/live_session.py` (where re-reading a saved `0–4 ms` pre-propulsion segment after manual division and advancing to `6 ms` invented `107.625 nm` travel and halved daughter x-separation from `2 µm` to `1 µm`) and closes three deeper edge cases caught by independent audit:
    1. Persists sparse `_BoundarySnapshot` records strictly on boundary mutations (divisions, propulsion/port/control changes) indexed by sorted `_boundary_times` with $O(\log K)$ `bisect` lookup (`len == 0` over `2,000` steady non-dividing steps; `0.99×` lookup ratio across `10,000` keys vs Round 1 $O(N^2)$).
    2. Records explicit empty `_PropulsionSubSegment(couplings={})` on every `advance_to` segment executed without propulsion (removing the asymmetric `_record_empty_propulsion` split so `auto_trigger=False`, `auto_trigger=True` with `0` divisions, and `0→2→4 ms` all produce exact `0.000000 nm` on `0–4 ms` and identical `0–6 ms` travel while retaining the `_propulsion_subsegments is None` fallback strictly for manually constructed legacy segments).
    3. Tags `LiveSegmentResult` with a non-serialized per-session `_session_token` so pre-reload (`load_snapshot`) and cross-session historical reads fail closed with `ConfigError`.
    4. Persists immutable historical base port positions (`_end_port_positions` / `_BoundarySnapshot.port_positions`) so `BodyPropulsionStep.mapping` stays 0-ULP invariant across later multi-generation divisions and `set_port_positions` calls.
  - Adds NumPy & compiled CPU JAX (`compile_count == 1`) regressions in `tests/unit/test_pump_composite_writers.py` and `tests/unit/test_rotary_load_restart_part10.py`.
  - 2-round independent read-only audit (`/mnt/workspaces/Cells/review4-manual-div-audit-20261223/REVIEW.md`): **`APPROVE`** (`0` blockers, `0` nits; `8/8` core matrix + multi-gen + multi-toggle + rollback + fail-closed probes all PASS).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-waveA2-B-find4-m2-20261223/out-r2/restack/{stack.json,stack.log,gate/gate.log}`):**
  - Initial 2-head stack run (`/mnt/workspaces/Cells/stack-waveA2-B-find4-m2-20261223/out-r2/`) caught a pre-lock `test_modules_surface.py` import guard on Head 2 (`m2-coupled-membrane-surface-20261223`), bisected cleanly to Head 2, and automatically restacked Head 1 (`review4-manual-division-history-20261223`) solo (M2 fixed in `fabd926ae`, audited `APPROVE`, and queued immediately next).
  - **Restack PASS (`done = 0`, `39.7 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=lane`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `8fa16e9e61ec` [tree `d76bd83ceb97`] landed bit-for-bit on `main` `238d5e548`):** `preflight` 0, `ruff` 0 (`3` `.py`), IDs `12,360 → 12,360` (`+0`, `0` missing), pre-lock `8/8` (`148 s`, `cold 0`), `crossrev` **`11/11` identical** (`171 s`, `cold 0`), full Tiers 1+2 **`530/530` `0 changed`** (`522` ran + `8` reused, `1,810 s`, `cold 0`), warm G1 **`113/113` equal** (`255 s`, `cold 0`), privacy scan `0/0/0/0`.
  - Closes all **8/8 engine findings** of the 23 December external review across D546–D548.

## D549: M2 coupled moving triangulated Helfrich membrane + FR-69 volume–surface exchange (`m2-coupled-membrane-surface-20261223` `fabd926ae` → `8c6d23ed5`) landed

2026-12-23.

- **M2 coupled moving membrane + volume–surface transport model (`m2-coupled-membrane-surface-20261223` `fabd926aee11` → `8c6d23ed582c`, `12` branch files + folded `tests/test_tiers.json`, `+1` new test file `tests/unit/test_coupled_membrane_transport.py` [cold measured `99.83 s`, Tier 2], `+5` pytest IDs):**
  - Introduces `cells.model.coupled_membrane_transport@1` (`docs/COUPLED_MEMBRANE_TRANSPORT_M2_DESIGN.md`, `src/cells/definitions/coupled_membrane_spec.py`, `src/cells/laws/mechanics/coupled_membrane_surface.py`, `src/cells/models/coupled_membrane_transport.py`, registered in `specs.py`, `schedule.py`, `model_table.py`, `models.py`, and recorded under `development` in `docs/library/standing.json`) coupling moving triangulated Helfrich membrane mechanics with FR-69 volume–surface solute/solvent exchange via symmetric Strang splitting, exact-Hessian-verified stability bounds, and DAZ/FTZ-immune energy/mass ledger closure.
  - Uses self-contained uint64 bit-exact Knuth TwoSum law helpers in `coupled_membrane_surface.py` satisfying `tests/unit/test_modules_surface.py` and `tests/unit/test_species_sum_sites.py` with zero extra `cells.*` imports inside `src/cells/laws/`.
  - Includes a strictly pure-host zero-JAX Spatial Replay v2 `@3` exporter (`src/cells/records/coupled_membrane_replay.py`) and independent reference benchmarks (`validation/membrane/coupled_membrane_benchmarks.py`).
  - **D224 test-cost note:** `+5` exact pytest IDs in `tests/unit/test_coupled_membrane_transport.py` (cold 1-CPU measured `99.83 s`, `5 passed`, Tier 2, `jax_compilation_cache: disabled`, `/mnt/workspaces/Cells/m2-coupled-membrane-measure-20261223/measure/measured.json`; `0` removed IDs).
  - **3-round independent read-only audit (`/mnt/workspaces/Cells/m2-coupled-membrane-audit-20261223/REVIEW.md`):** **`APPROVE`** (`0` blockers; Round 3 delta verified self-contained TwoSum helpers pass `test_modules_surface.py` and `test_species_sum_sites.py`).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-m2-gpu-ws1-ws2-20261223/out/restack/restack/{stack.json,stack.log,gate/gate.log}`):**
  - In the initial 3-head stack (`M2 + WS1 + WS2`), `stack.sh` cleanly bisected and separated Head 3 (`gpu-ws2-fr89-modifiers-20261223`, whose intentional `EXTENDED_MAX_MOLECULARITY: 12 → 16` replacement of `R4_mol13_refused` requires `removed_ok`) and Head 2 (`gpu-ws1-swimmer-gates-20261223`, one old-ID docstring spelling in `test_gpu_swimmer_gates.py:1053`, fixed in `7d500b85f`), automatically restacking Head 1 (`m2-coupled-membrane-surface-20261223`) solo.
  - **Restack PASS (`done = 0`, `23.0 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `8c6d23ed582c` [tree `a3f51c386333`] landed bit-for-bit on `main` `f359c1201`):** `preflight` 0, `ruff` 0 (`10` `.py`), IDs `12,360 → 12,365` (`+5`, `0` missing), pre-lock `8/8` (`104 s`, `cold 0`), `crossrev` **`11/11` identical** (`105 s`, `cold 0`), full Tiers 1+2 **`531/531` `0 changed`** (`523` ran + `8` reused, `1,116 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `159 s`, `cold 0`), privacy scan `0/0/0/0`.

## D550: Native GPU swimmer support Wave 1 — deterministic GPU swimmer gates (`7d500b85f` → `8e56b0419`) and FR-89 detailed-balance constitutive modifiers (`faa0f4fac` → `b527e9aa5`) landed

2026-12-23.

- **Head 1 — Deterministic GPU moving-swimmer gates & FMA-immune EFT (`gpu-ws1-swimmer-gates-20261223` `7d500b85fe37` → `8e56b0419e4e`, `7` branch files + folded `tests/test_tiers.json`, `+1` new test file `tests/unit/test_gpu_swimmer_gates.py` [cold measured `76.69 s`, Tier 2], `+19` pytest IDs):**
  - Adds `src/cells/numerics/gpu_eft.py` (XLA optimization-barrier-protected FMA-immune two-word Kahan/Knuth error-free transformations preserving world energy closure under GPU FMA contraction) and `docs/GPU_BATCHED_SWIMMER_DESIGN.md`.
  - Lifts CPU-only gates under qualified deterministic GPU execution (`--xla_gpu_deterministic_ops=true`, retaining fail-closed refusals without the flag) across `src/cells/execution/live_session.py` (batched GPU window stepping, exact event-boundary sub-stepping, discrete multi-shaft CW/CCW & bundle disruption state, four control policies including on-device 16-knot piecewise degree-5 barycentric Chebyshev lookup, runtime `WorldParams`), `src/cells/registry/buffered_proton_composition.py` (buffered H⁺ equilibrium, membrane capacitor voltage with signaling valence charge, warm-started Newton multi-shaft motor solve, secant `ChannelHeat`), `src/cells/operators/continuum_field_exchange.py` (`backend="gpu"` analytical and grid field exchange), and `src/cells/kinds/transporter.py` (coupled rotors `rotor_couplings`, scheduled rotor direction/drag/coupled-resistance controls, `serial_loaded` kinetics, and `rotor_proton` buffered proton rows).
  - **D224 test-cost note:** `+19` exact pytest IDs in `tests/unit/test_gpu_swimmer_gates.py` (cold 1-CPU measured `76.69 s`, `15 passed, 4 skipped`, Tier 2, `jax_compilation_cache: disabled`, `/mnt/workspaces/Cells/gpu-ws1-measure-20261223/measure/measured.json`; `0` removed IDs).
  - **3-round independent read-only audit (`/mnt/workspaces/Cells/gpu-ws1-audit-20261223/REVIEW.md`):** **`APPROVE`** (`19/19` `XLA_FLAGS` edge checks, `1.91M`- and `2.68M`-char `0-diff` D148 CPU jaxprs, `19/19` live L4 GPU tests PASS `< 1e-12` vs CPU, `ruff 0`, privacy `0/0/0/0`).
- **Head 2 — FR-89 `cells.operator.local_species_reactions@1` constitutive law extensions (`gpu-ws2-fr89-modifiers-20261223` `faa0f4fac7f6` → `b527e9aa5d4d`, `5` files, `0` new test files, `+73` / `-1` pytest IDs):**
  - Raises `EXTENDED_MAX_MOLECULARITY` from `12` to `16` and adds validated `lumped_elementary_witness` verification in `src/cells/operators/species_reactions.py` (replacing the old cap-12 parametrized test `R4_mol13_refused` with `R4_mol17_refused`).
  - Adds six thermodynamically neutral detailed-balance-preserving symmetric kinetic modifiers (`collective_team_activity`, `workload_competition`, `rational_activity_factor`, `power_binding`, `discrete_motor_gate`, `precursor_renewal`) with strict fail-closed validation and zero silent modifier dropping, plus declarative `export_extended_reaction_graph` (`docs/REVERSIBLE_METABOLIC_NETWORK_COMPOSITION_DESIGN.md`).
  - **D224 test-cost note:** `+73` additions across existing `tests/unit/test_species_reactions.py`, `tests/unit/test_species_reactions_halfstep.py`, and `tests/unit/test_species_reactions_refusals.py`, and `1` declared intentional removal (`tests/unit/test_species_reactions_refusals.py::test_fr89_refusals_fail_closed[R4_mol13_refused-<lambda>-side molecularity above 12]`, superseded by the cap-16 refusal).
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/gpu-ws2-audit-20261223/REVIEW.md`):** **`APPROVE`** (`77/77` adversarial probes, `408,069 == 408,069` byte `0-diff` D148 jaxprs, `275/275` cold solo tests, privacy `0/0/0/0`).
- **2-head Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-gpu-ws1-ws2-ws5-20261223/out/restack/{stack.json,stack.log,gate/gate.log}`):**
  - Initial 3-head stack (`WS1 + WS2 + WS5`) caught a `nice -n 10` pre-lock assertion in Head 3's test fixture (`test_hybrid_executor.py`, fixed test-only in `1535a33d1` for the next stack) and cleanly auto-restacked Heads 1 and 2 (`WS1 + WS2`).
  - **Restack PASS (`done = 0`, `24.0 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commits `8e56b0419e4e` [tree `176b1fdc2731`] and `b527e9aa5d4d` [tree `3b13ed438c74`] landed bit-for-bit on `main` `9325b94a5`):** `preflight` 0, `ruff` 0 (`10` `.py`), IDs `12,365 → 12,456` (`+92` additions, `1` declared removal, `0` missing), pre-lock `11/11` (`165 s`, `cold 0`), `crossrev` **`11/11` identical** (`154 s`, `cold 0`), full Tiers 1+2 **`532/532` `0 changed`** (`521` ran + `11` reused, `1,127 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `160 s`, `cold 0`), privacy scan `0/0/0/0`.

## D551: Native GPU swimmer support Wave 2 — fused graph-to-CUDA backend (`148d1cbf6` → `db33828e9`) and generic hybrid CPU+GPU executor (`1535a33d1` → `327f8acbd`) landed

2026-12-23.

- **Head 1 — Fused graph-to-CUDA execution backend (`gpu-ws3-fused-cuda-backend-20261223` `148d1cbf6375` → `db33828e9e4c`, `11` branch files + folded `tests/test_tiers.json`, `+1` new test file `tests/unit/test_cuda_fused_backend.py` [cold measured `1.17 s`, Tier 1], `+12` pytest IDs):**
  - Adds the neutral open-source fused CUDA backend `src/cells/execution/cuda_fused/` (`__init__.py`, `toolchain.py`, `graph_ir.py`, `codegen.py`, `engine.py`, `kernels/{common.cuh,chem_graph_thread.cuh,chem_graph_warp.cuh,swimmer_driver.cu}`) and `docs/FUSED_CUDA_SWIMMER_BACKEND_DESIGN.md`.
  - Compiles declarative `FusedGraphIR` chemical-mechanical graphs into single fused CUDA kernels with dynamic SM 8.9/9.0 toolchain discovery, atomic content-addressed `.so`/header/log caching keyed by rendered header SHA-256, coalesced SoA thread-per-cell dispatch (`B >= 512`, SM-wave-aligned L2/VRAM chunking) and zero-atomic SMEM 32-lane warp-per-cell dispatch (`warps_per_block = 1`, `0 B` spills), thread-local outer `cudaGraph_t` window pipelines, FMA-immune `__dadd_rn`/`__dsub_rn` Kahan EFT accumulators, cached-log degree-6 Taylor `log1p` + Newton reciprocal secant heat alongside `exact_log=True` audit mode, unified 4-tier recording (`endpoint | study | viz | forensic` + `off | viz | full` aliases, 0-ULP bitwise invariance, statically gated unwrapped rotor phases), fixed-motor-history `IMPOSED_SCHEDULE` 16-knot Chebyshev calibration, on-GPU Philox-4x32-10 alongside precomputed external tapes, RAII CUDA resource cleanup, pre-launch clock/shape/OOB guards, study-mode `final_cycles` independent boundary-work reconstruction catching cancelling faults, and `MultiGpuFusedEngine` local `0..K_sub-1` table/tape sharding with true outer `wall_ms`.
  - **D224 test-cost note:** `+12` exact pytest IDs in `tests/unit/test_cuda_fused_backend.py` (cold 1-CPU measured `1.17 s`, `11 passed, 1 skipped`, Tier 1, `jax_compilation_cache: disabled`, `/mnt/workspaces/Cells/gpu-ws3-measure-20261223/measure/measured.json`; `0` removed IDs).
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/gpu-ws3-audit-20261223/REVIEW.md`):** **`APPROVE`** (`0` blocking findings; `15/15` concurrent 4-shard multi-GPU CUDA Graph stress PASS, `15/15` pre-launch guards, `11/11` invalid IR refusals, `0-ULP` 4-tier invariance across both FMA modes & thread/warp, `12/12` live L4 GPU tests PASS, quiet-L4 `B = 11,136` 438-reaction reference benchmark `30.49 ms / 25 s swim` precomp / `31.00 ms` GPU Philox under default `max_batch_chunk=None`, `ruff 0`, privacy `0/0/0/0`).
- **Head 2 — Project-agnostic hybrid CPU+GPU executor & cross-project contracts (`gpu-ws5-hybrid-executor-20261223` `1535a33d1dde` → `327f8acbd490`, `3` branch files + folded `tests/test_tiers.json`, `+1` new test file `tests/unit/test_hybrid_executor.py` [cold measured `3.67 s`, Tier 1], `+16` pytest IDs):**
  - Adds `src/cells/execution/hybrid.py` and `docs/HYBRID_CPU_GPU_EXECUTION_DESIGN.md` with zero eager JAX/CUDA imports: `spawn`-based 1-to-1 core-pinned `CpuPoolBackend` (enforcing pairwise disjoint `worker_cores`/`reserved_gpu_cores`/`reserved_async_cores`, single-thread BLAS/OpenMP, normal priority probe `probe_workers()`), work-stealing `HybridExecutor` (left-pop saturated GPU chunks, right-steal small CPU units, `cpu_tail_guard`, `cpu_only_below`, exact `0..N-1` reassembly & per-item provenance), zero-copy `remap_local_tables`/`slice_batch_inputs`, bounded `AsyncPipelineOverlap` (idempotent per-handle metrics, semaphore backpressure, non-silent thread pinning), and standardized cross-project contracts (`validate_clock_and_batch_inputs`, IEEE-754 `compute_compiler_fingerprint` + `SeedProvenance`, `study`/`quick` audit separation with cancelling-fault & reserve self-checks, and `BenchmarkBreakdown` + `probe_gpu_exclusivity`).
  - **D224 test-cost note:** `+16` exact pytest IDs in `tests/unit/test_hybrid_executor.py` (cold 1-CPU measured `3.67 s`, `15 passed, 1 skipped`, Tier 1, `jax_compilation_cache: disabled`, `/mnt/workspaces/Cells/gpu-ws5-measure-20261223/measure-r3/measured.json`; `0` removed IDs).
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/gpu-ws5-audit-20261223/REVIEW.md`):** **`APPROVE`** (`0` findings; `16/16` live L4 GPU tests PASS, `0-ULP` bitwise L4 + 4 spawned pinned CPU workers parity, verified under `nice -n 10 taskset -c 23` pre-lock and single-CPU `taskset -c 20`, `ruff 0`, privacy `0/0/0/0`).
- **2-head Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-gpu-ws3-ws4-ws5-20261223/out/restack/{stack.json,stack.log,gate/gate.log}`):**
  - Initial 3-head stack (`WS3 + WS4 + WS5`) passed `crossrev 11/11` and `534/535` Tiers 1+2 before catching `dataclasses.asdict(WindowPolicy(1, "full"))` in `tests/unit/test_ensemble_reexpression.py` on Head 2 (WS4; fixed & Round 3 audited `APPROVE` in `c864ed09f` for immediate follow-up `D552`), automatically restacking Heads 1 and 3 (`WS3 + WS5`).
  - **Restack PASS (`done = 0`, `23.2 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commits `db33828e9e4c` [tree `1ee36c107b70`] and `327f8acbd490` [tree `eab8f96707e9`] landed bit-for-bit on `main` `36feb5ff1`):** `preflight` 0, `ruff` 0 (`8` `.py`), IDs `12,456 → 12,484` (`+28` exact additions, `0` missing), pre-lock `9/9` (`92 s`, `cold 0`), `crossrev` **`11/11` identical** (`105 s`, `cold 0`), full Tiers 1+2 **`534/534` `0 changed`** (`525` ran + `9` reused, `1,126 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `158 s`, `cold 0`), privacy scan `0/0/0/0`.

## D552: Native GPU swimmer support Wave 3 — project-agnostic 4-tier zero-overhead GPU recording, two-pass hero replay & `@3` spatial bridge (`c864ed09f` → `a4c8c4c25`, completing WS1–WS5) landed

2026-12-23.

- **Project-agnostic 4-tier zero-overhead GPU recording, hero replay & `@3` spatial replay bridge (`gpu-ws4-zero-overhead-replay-20261223` `c864ed09f462` → `a4c8c4c2534d`, `6` branch files + folded `tests/test_tiers.json`, `+1` new test file `tests/unit/test_gpu_zero_overhead_replay.py` [cold measured `21.81 s`, Tier 2], `+13` pytest IDs):**
  - Adds generic project-agnostic 4-tier `RecordingPolicy` (`endpoint | study | viz | forensic` plus `off | viz | full` aliases) and declarative `ModelVizSchema` across `src/cells/execution/windows.py` and `src/cells/execution/vector_windows.py` (documented in `docs/GPU_ZERO_OVERHEAD_REPLAY_DESIGN.md`), preserving D148 exact 3-field `dataclasses.asdict(WindowPolicy(...))` compatibility (`tests/unit/test_ensemble_reexpression.py`) and `0-diff` legacy jaxprs.
  - Adds statically-gated device-side accumulation of exact unwrapped per-shaft rotor phases and body counter-roll (zero state/FLOP cost under `off`/`endpoint`/`study`), compact decimated `viz_stride` telemetry streaming, failure-instant `RefusalSnapshot` on `WorldRefusal`, two-pass deterministic hero escalation (`src/cells/execution/hero_replay.py`: `replay_hero` / `replay_selected_worlds`, failing closed on endpoint drift or missing hero verification), and a strictly pure-host zero-JAX `cells.experiment_package@3` bridge (`src/cells/records/gpu_spatial_replay.py`) supporting `populations@1`, `body_model@1` (`"simulated"` rotor tracks), `comparisons`, `field_rule@1`, `field_grid@1` / `field_exchange@1`, and `engine_source()` provenance passing `spatial_replay_validate`, `pack_replay.py`, and `check_replay_package.py`.
  - **D224 test-cost note:** `+13` exact pytest IDs in `tests/unit/test_gpu_zero_overhead_replay.py` (cold 1-CPU measured `21.81 s`, `12 passed, 1 skipped`, Tier 2, `jax_compilation_cache: disabled`, `/mnt/workspaces/Cells/gpu-ws4-measure-20261223/measure-r2/measured.json`; `0` removed IDs).
  - **3-round independent read-only audit (`/mnt/workspaces/Cells/gpu-ws4-audit-20261223/REVIEW.md`):** **`APPROVE`** (Round 2 verified B1–B5 & M1–M4 closed, `46/46` adversarial probes PASS, `0-diff` D148 legacy jaxprs, `13/13` live L4 GPU tests PASS, quiet-L4 `B = 1,024` benchmark `/mnt/workspaces/Cells/gpu-ws4-verify-20261223/benchmark.json` proving `off` `-0.33%` kernel / `-1.34 MB` VRAM / `0 B` D2H, `viz` `-0.14%` kernel+D2H / `0.30%` of `full` D2H & VRAM, `1,024/1,024` bitwise `0.0` invariance, hero replay `0.0` + planted drift refused; Round 3 pure-CPU delta verified `WindowPolicy` 3-field `asdict`, `tests/unit/test_ensemble_reexpression.py` `61 passed in 13.61 s`, cold CPU `12 passed, 1 skipped in 12.27 s`, `ruff 0`, privacy `0/0/0/0`).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-gpu-ws4-20261223/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `27.7 min` under lock / `31.9 min` wall, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `a4c8c4c2534d` [tree `f60bb781b2cc`] landed bit-for-bit on `main` `a6236e7cc`):** `preflight` 0, `ruff` 0 (`5` `.py`), IDs `12,484 → 12,497` (`+13` exact additions, `0` missing), pre-lock `8/8` (`198 s`, `cold 0`), `crossrev` **`11/11` identical** (`192 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`527` ran + `8` reused, `1,307 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `164 s`, `cold 0`), privacy scan `0/0/0/0`.
- **Milestone note:** Completes all five open-source native GPU & hybrid execution workstreams (WS1–WS5) on `main` across D550–D552.

## D553: `visualizer` head 25 (`1d5c5e0f7` → `46dd94032`, organelle & bacterial structure shelves plus 23 Dec external review Findings 9–11 fixes) landed

2026-12-24.

- **`visualizer` head 25 (`origin/visualizer` `1d5c5e0f7eab` → `46dd9403276b`, fast-forward of `ae9052170` with `main` `a50fe0086` merged in; `48` strictly `visualizer/`-only files, `0` watched files, `0` `src/`, `+0` pytest IDs):**
  - Converts `16/18` remaining flat shelf cards into 3D shapes at sourced scales, adds bacterial structure shelves across the bacterial benches, standardizes shelf sizing provenance (`schema/MACHINE_CATALOGUE.md`), and closes Findings 9, 10, and 11 from the 23 December external review (single Web Lock cross-tab replay cache accounting, species-first borrowed-size ordering across all benches/shelves, and clearing stale error banners on successful shape retry) — closing all `11/11` findings from the 23 December review.
  - Viewer release checks reported in `visualizer/docs/spatial_replay_v2/FOR_THE_LEAD.md`: browser `129/129` (`3,709/3,709`), Node `1,240/1,240` (`1` skipped needing run folder), L4 preview site check `272/272`, engine-reading Node rows `387` pass / `1` skipped against `d2118347b` and `382` pass / `0` fail / `6` skipped against `a50fe0086`.
- **Lane B stack gate (`/mnt/workspaces/Cells/gate-viz-h25-20261224/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `30.7 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `46dd9403276b` [tree `6dcb64397772`] landed bit-for-bit on `main` `a50fe0086`):** `preflight` 0, IDs `12,497 → 12,497` (`+0`, `0` missing), pre-lock `7/7` (`94 s`, `cold 0`), `crossrev` **`11/11` identical** (`156 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`528` ran + `7` reused, `1,359 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `326 s`, `cold 0`), privacy scan `0/0/0/0`.

## D554: 24 Dec external review remediation Wave 1 — hybrid audit/grouping/pipeline (`25b51c4fd` → `8c260a905`), replay refusal/event/hero parity (`a2d1a1f94` → `018bf6b2a`), and M2 coupled membrane fixes (`a37528a91` → `f8024f04c`) landed

2026-12-24.

- **Head 1 — Hybrid executor world identity, audit hardening & async pipeline (`review5-hybrid-audit-dispatch-20261224` `25b51c4fde89` → `8c260a905c97`, `3` files, `+0` pytest IDs; 24 Dec Review Finding 2, hybrid audit hardening, Other #1 & #2):**
  - Unifies canonical row permutation/slicing across NumPy arrays, CPU/GPU JAX arrays, activity masks, `table_ids`, and `per_item_keys` in `src/cells/execution/hybrid.py`, failing closed (`ConfigError`) on ambiguous array-likes and conflicting shared/per-item declarations.
  - Hardens `evaluate_trajectory_audit` against broadcasting, partial pairs, unknown/empty `expected_trajectories` keys, nested bool/numeric Python lists, nonfinite readings, and negative reserve minima; replaces `MappingProxyType` with pickle-serializable `dict`s on `AuditReport`/`ClassAuditReport` for process-backed audits.
  - Adds immediate fail-fast cancellation, audit-gated staged packaging, per-handle `drained`/generation preemption race guards (`0/1,400` live preemption hits), unobserved exception surfacing on `close()`/`__exit__()`, and strict pairwise process-affinity disjointness across external `CpuPoolBackend`/`AsyncPipelineOverlap`/`HybridExecutor` instances.
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/review5-branchA-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, `0` NB items, live L4 GPU `16/16` in `9.20 s`, `nice -n 10 taskset -c 23` `4.67 s`, `taskset -c 20` `8.98 s`, zero eager JAX/CUDA imports, `ruff 0`, privacy `0/0/0/0`).
- **Head 2 — Zero-overhead replay refusal masking, population events & two-pass hero parity (`review5-replay-refusal-hero-20261224` `a2d1a1f946d0` → `018bf6b2a63b`, `5` files, `+1` pytest ID in `tests/unit/test_gpu_zero_overhead_replay.py`; 24 Dec Review Finding 5):**
  - Propagates per-world/per-frame validity masks into every dependent `@3` population and hero track (`position`, `rigid_pose`, `direction`, scalar/categorical `quantity`, `body_roll_rad`, simulated & reconstructed rotors) with masked (`validity == 0`) non-finite sanitization and fail-closed unmasked non-finite checks; preserves population discrete events (`<domain_id>:<number>`) and overflow diagnostics while failing closed (`RecordingRefused`) on silent event discard/clobbering unless `allow_discard_events=True`.
  - Hardens `src/cells/execution/hero_replay.py` with immutable Pass-1 deep-copy `_EndpointSnapshot`s before Pass 2, strict wrapper/container structural parity (refusing `Checkpoint`-vs-raw-state swaps), and strict input-iteration-order positional index resolution (`{7: ..., 0: ...}` index `0` -> key `7`); keeps `windows.py` untouched (`tests/unit/test_ensemble_reexpression.py` `61/61`) and `gpu_spatial_replay.py` strictly pure-host zero-JAX.
  - **D224 test-cost note:** `+1` pure-host pytest ID (`test_population_export_masks_refused_worlds_and_preserves_events_and_overflow`, `1.14 s`) in `tests/unit/test_gpu_zero_overhead_replay.py` (cold 1-CPU `25.91 s`, `13 passed, 1 skipped`, `0` removed IDs).
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/review5-branchC-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, `10/10` blocker + `6/6` NB probes PASS, `spatial_replay_validate` + `pack_replay.py` + `check_replay_package.py` PASS, `ruff 0`, privacy `0/0/0/0`).
- **Head 3 — M2 coupled membrane canonical reload, event-time pressure readouts, checkpoint reconciliation & periodic seam IDs (`review5-m2-membrane-fixes-20261224` `a37528a91803` → `f8024f04c4e1`, `5` files, `+0` pytest IDs; 24 Dec Review Findings 6a, 7, Other #4 & #5):**
  - Canonicalizes sorted moiety/dict key order across `coupled_membrane_spec.py` and `coupled_membrane_transport.py` so sorted JSON snapshots reload cleanly and match uninterrupted runs bitwise.
  - Evaluates right-continuous active controls at requested event observation times in `observe_history` (consistent `pressure_difference`, mechanical energy, `total_control_work`, `max_force`, and `energy_residual == 0` at interior, checkpoint, and final event times) while keeping continuation states separate to prevent double-counting.
  - Reconciles cumulative checkpoint route totals (`binding_net`, `lateral_net`, `bulk_increment`, `surface_increment`, `dissipated_chem`, `chem_energy_magnitude`, `energy_allowance`) on both disabled and enabled routes (`18/18` tampers refused), and emits `source_vertex_id` (`int32` categorical) + unique physical `total_surface_amount_<sid>` in pure-host zero-JAX `coupled_membrane_replay.py` (passing Python `spatial_replay_validate`, `pack_replay.py`, `check_replay_package.py`, and Node `visualizer/src/spatial/package.js`).
  - **Independent read-only audit (`/mnt/workspaces/Cells/review5-branchD-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, cold 1-CPU `74.16 s`, `0` extra XLA compiles, `0` removed IDs, `test_modules_surface.py` + `test_species_sum_sites.py` PASS, `ruff 0`, privacy `0/0/0/0`).
- **3-head Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-review5-wave1-acd-20261224/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `24.1 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commits `8c260a905c97` [tree `ba2b3e5925ea`], `018bf6b2a63b` [tree `e70730819b0b`], and `f8024f04c4e1` [tree `bc12d072fc5c`] landed bit-for-bit on `main` `a6a014da0`):** `preflight` 0, `ruff` 0 (`10` `.py`), IDs `12,497 → 12,498` (`+1` exact addition, `0` missing), pre-lock `10/10` (`181 s`, `cold 0`), `crossrev` **`11/11` identical** (`159 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`525` ran + `10` reused, `1,125 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `164 s`, `cold 0`), privacy scan `0/0/0/0`.

## D555: 24 Dec external review remediation Wave 2 — fused CUDA audit/env/clock/verifier/VRAM (`2d60921f3` → `c5eaa18c9`), FR-89 canonical reload & observation finiteness (`ef8f1ce3e` → `b7c601fcc`), and `visualizer` head 26 D552 refresh (`88cf21e46` → `a8b5d6087`) landed

2026-12-24.

- **Head 1 — Fused CUDA study-audit integrity, constant bath/motor proposal-bound unification, pair-graph verifier & duration/tier VRAM sizing (`review5-cuda-fused-env-graph-20261224` `2d60921f3bfa` → `c5eaa18c9ed5`, `10` files, `+0` pytest IDs; 24 Dec Review Findings 1, 3, 4 & Other #3):**
  - Enforces strict pre-arithmetic rank, shared batch-size, and column validation across `FusedGraphIR.audit_batch` and `verify_planted_fault` (refusing dropped-row broadcasting with `ValueError`) and brings finiteness and physical reserve minima (`minimum_energy_ratio > 0`, `minimum_biochemical_uM > 0`, non-negative pool/acceptor reserves, positive finite `final_x`, `minimum_step_heat_pJ >= -1e-13`) directly inside `passed` with zero `RuntimeWarning`.
  - Adds explicit `WorldFieldMode` (`GAUSSIAN_PLUME=0`, `LOGISTIC_SLOPE=1`, `CONSTANT=2`), authoritative `resolve_world_and_bath()` refusing contradictory `world`/`bath_uM` overrides, and authoritative `resolve_proposal_bound_rate()` threaded end-to-end through C++ ABI, device kernels, event thresholds, `generate_tapes_gpu`, and `MultiGpuFusedEngine`/Chebyshev calibration (verified live on L4 GPU: `constant_bath(7.0)` across `sign = -1, 0, +1` gives `max|held - 7| = 0.0`, `max|exp/T - 7| = 0.0`; `12/s` vs `24/s` halves acceptance fraction and preserves invariant switching rate).
  - Hardens `FusedGraphIR.verify()`, `codegen.py`, and kernel `static_assert`s against inconsistent pair endpoints, OOB class-local indices, `n_pairs == 0` site-block UB, unsupported `binding_exponent not in (1, 2)`, unset `renewal` port indices, and malformed `inventory_matrix` shapes, and includes duration/frame count and recording tier in `plan_l2_batch_chunk` with optional command-schedule output buffers (`record_command_schedules=False` default at `endpoint`/`study`/`viz`).
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/review5-branchB-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, cold 1-CPU `1.11 s` Tier 1, live L4 GPU `12/12` in `198.70 s` with `-W error::RuntimeWarning`, `ruff 0`, privacy `0/0/0/0`).
- **Head 2 — FR-89 canonical dict key ordering & observation-path `power_binding`/modifier finiteness (`review5-fr89-canonical-finite-20261224` `ef8f1ce3efe7` → `b7c601fccee6`, `2` files, `+2` pytest IDs in `tests/unit/test_species_reactions.py`; 24 Dec Review Finding 6b & Other #6):**
  - Canonicalizes sorted dict key ordering across FR-89 modifier parsers, `lumped_elementary_witness`, `PASSIVE_SATURABLE_LAW`, and `export_extended_reaction_graph` so unsorted snapshots reload cleanly (`write_snapshot → load_snapshot → continue` bitwise identical) and all `3! = 6` permutations of extreme cancelling weights yield identical fingerprints, layouts, and team activities; preserves strict D148 `0-diff` legacy jaxprs.
  - Enforces `LOG_EXP_MAX` and finiteness checks on `power_binding` and composed modifiers in `evaluate_constitutive_modifiers`, `half_step`, `stage_report`, `observe`, and `observe_history` (including `DormantExtendedLocalSpeciesReactions`), refusing extreme int64-overflowing exponents and `inf` rates/dissipations while cleanly admitting underflow to `0.0`.
  - **D224 test-cost note:** `+2` pytest IDs (`test_fr89_canonical_dict_order_snapshot_reload_and_cancelling_weights`, `0.99 s`; `test_fr89_extreme_power_binding_refuses_nonfinite_in_observe_and_step`, `~4.0 s` default / `9.02 s` cold 1-CPU compiling NumPy + CPU JAX overflow checks) in `tests/unit/test_species_reactions.py` (cold 1-CPU `40.17 s` total, `0` removed IDs).
  - **Independent read-only audit (`/mnt/workspaces/Cells/review5-branchE-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, `253/253` FR-89 tests PASS, `test_modules_surface.py` + `test_species_sum_sites.py` PASS, `ruff 0`, privacy `0/0/0/0`).
- **Head 3 — `visualizer` head 26 (`origin/visualizer` `88cf21e4639f` → `a8b5d6087c6a`, fast-forward of `1d5c5e0f7` with `main` `a6a014da0` merged in; `30` strictly `visualizer/`-only files, `0` watched files, `0` `src/`, `+0` pytest IDs):**
  - Refreshes Engine map, Laws library, Machines bench, and cards to `a50fe0086` (`121` pieces, `16` models, `2` declared machines, `189` Lean claims at `1ead1ea9a`, D546–D552 entries; Node `1,241/1,241`, browser `3,709/3,709`, privacy `0/0/0/0`).
- **3-head Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-review5-wave2-be-viz26-20261224/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `31.7 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commits `c5eaa18c9ed5` [tree `cdad0421070e`], `b7c601fccee6` [tree `ea2fbc05499b`], and `a8b5d6087c6a` [tree `dfea5370aa5b`] landed bit-for-bit on `main` `aadd0cb6b`):** `preflight` 0, `ruff` 0 (`7` `.py`), IDs `12,498 → 12,500` (`+2` exact additions, `0` missing), pre-lock `9/9` (`161 s`, `cold 0`), `crossrev` **`11/11` identical** (`188 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`526` ran + `9` reused, `1,511 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `204 s`, `cold 0`), privacy scan `0/0/0/0`.
- **Independent combined fixed-cohort check (`/mnt/workspaces/Cells/review5-cohort-verify-20261224/REPORT.md`):**
  - Verified `0.0 ULP` alone/batch/hybrid parity, uniform `7 µM` control, `12/s` vs `24/s` switching, `@3` refused-world + events + live L4 hero replay, and bitwise M2/FR-89 unsorted snapshot reload on `a8b5d6087`, and surfaced 2 surgical `hybrid.py` follow-ups (`AsyncPipelineOverlap.__exit__()` staged-pack exception swallow and `CpuPoolBackend` `JAX_ENABLE_X64=1` propagation), queued immediately for `D556`.

## D556: End-to-end fixed-cohort follow-up — `AsyncPipelineOverlap` staged-pack exit surfacing & `CpuPoolBackend` `JAX_ENABLE_X64=1` propagation (`03e73e3f3` → `dfe63a979`, 4/4 cohort pillars PASS) landed

2026-12-24.

- **Surgical `hybrid.py` fixes (`fix-hybrid-async-exit-x64-20261224` `03e73e3f3930` → `dfe63a979823`, `2` files, `+0` pytest IDs):**
  - Adds distinct `aborted_by_upstream: bool` tracking on `_AsyncHandleState` in `src/cells/execution/hybrid.py` so cascade-aborted downstream pack futures (`submit_gated_pack`, `submit_pack`, `submit_spatial_replay_write`) awaited during `close()`/`__exit__()` never flip `_error_observed = True`, guaranteeing unobserved in-flight audit exceptions always raise on context exit with zero post-failure packaging and zero double-raises (`0/1,500` live preemption stress trials).
  - Sets `JAX_ENABLE_X64=1` (via `setdefault`), `JAX_PLATFORMS=cpu`, and `CUDA_VISIBLE_DEVICES=""` in `_enforce_single_thread_runtime()` before spawned `CpuPoolBackend` worker unpickling (zero eager JAX import), eliminating silent float32 truncation (`1.41e-08` -> exact `0.0` float64 drift) on CPU-stolen JAX arrays.
  - **Independent read-only delta audit (`/mnt/workspaces/Cells/fix-hybrid-async-exit-x64-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, `0/1,500` preemption hits, `nice -n 10 taskset -c 23` `14.11 s`, `taskset -c 20` `9.45 s`, zero eager JAX/CUDA imports, `ruff 0`, privacy `0/0/0/0`).
  - **Round 2 independent combined fixed-cohort check (`/mnt/workspaces/Cells/review5-cohort-verify-20261224/REPORT.md`, `results_round2.json`):** **`4/4` pillars PASS** on uncontended live NVIDIA L4 GPU (`0.0` float64 drift on default `CpuPoolBackend` + live L4 GPU/CPU work-stealing, `0.0 ULP` `alone`/`batch`/`HybridExecutor` parity, `max|held-7|=0.0` & `max|exp/T-7|=0.0` across signs `-1, 0, +1`, `12/s` vs `24/s` switching invariant, `6/6` direct `with AsyncPipelineOverlap` staged-pack exit cases raising cleanly, `6/6` `FusedGraphIR.audit_batch` study PASS `<= 1.90e-15 pJ` with dropped-row/bad-minima refused, `@3` refused-world + `12` events + `28` overflow + live L4 hero replay PASS, and bitwise M2/FR-89 unsorted snapshot reload + control-jump restart agreement).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-fix-hybrid-async-exit-x64-20261224/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `30.6 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `dfe63a979823` [tree `076ed1164e4b`] landed bit-for-bit on `main` `a8168eafd`):** `preflight` 0, `ruff` 0 (`2` `.py`), IDs `12,500 → 12,500` (`+0`, `0` missing), pre-lock `8/8` (`257 s`, `cold 0`), `crossrev` **`11/11` identical** (`233 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`527` ran + `8` reused, `1,423 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `177 s`, `cold 0`), privacy scan `0/0/0/0`.

## D557: 24 Dec afternoon external review remediation Wave 1 + dynamic SM-aware CUDA warp threshold — fused CUDA saturation/tagged tapes/sigmoid & `auto_warp_max_batch` (`dada8326c` + `8fea7597a` → `147eb9b81`), replay unsorted world IDs/non-aligned horizon tail/canonical fingerprints (`ae33962b3` → `09ddaff36`), and FR-89 compensated weights & broadcast-denominator barriers (`6f44d3cfe` → `cea968786`) landed

2026-12-24.

- **Head 1 — Fused CUDA saturation/tagged motor tapes/bound parity/safe sigmoid + dynamic SM-aware `auto_warp_max_batch` (`cuda-hooks-wave0-warp-batch-20261224` `8fea7597a304`, descending directly from `review6-cuda-sat-tapes-sigmoid-20261224` `dada8326ca86`, → `147eb9b81b92`, `8` files, `+0` pytest IDs; 24 Dec Afternoon Review Findings 3, 4 & Other #1 + Wave 0 tuning):**
  - Requires rank-2 `(n_cycles, nk)` `km`/`sat_index` tables cross-verified against every `ActiveCycleSpec.saturation` term in `FusedGraphIR.verify()` and `codegen.py` (refusing flattened/mismatched saturation specs so compiled cycles can never silently lose saturation).
  - Tags `PrecomputedTapes` with `bound_rate_s` (failing closed on untagged or mismatched replays across single- and multi-GPU paths), restores exact host/device upper-bound parity (`default_motor_bound_rate(1.2, 0.1) == 12.0`), and replaces naive `1 / (1 + exp(-x))` with overflow-safe logistic sigmoid on both host `graph_ir.py` and CUDA `common.cuh`.
  - Adds dynamic SM-aware `compute_auto_warp_max_batch(sm_count) = min(1024, 16 * sm_count)` (`928` on 58-SM L4, `1024` on GH200, `DEFAULT_AUTO_WARP_MAX_BATCH = 896` fallback), exposes `CudaDeviceInfo.max_optin_smem_bytes` via `cells_cf_get_device_info`, caches per-device `CudaDeviceInfo` under `self._dev_lock`, and dispatches per-shard SM thresholds cleanly on heterogeneous `MultiGpuFusedEngine`.
  - **Independent read-only audits (`/mnt/workspaces/Cells/review6-branchB2-audit-20261224/REVIEW.md`, `/mnt/workspaces/Cells/cuda-hooks-wave0-audit-20261224/REVIEW.md`):** **`APPROVE`** on both (`0` blockers, `29/29` saturation attacks refused, ABI-intercepted `24.0`/`12.0` exact, host-vs-C++17 sigmoid bit-for-bit, `nvcc 13.4` 0 warnings, cold CPU `1.13 s`, `ruff 0`, privacy `0/0/0/0`).
- **Head 2 — Replay unsorted population world IDs, non-aligned `viz_stride` terminal frames & canonical hero fingerprints (`review6-replay-ids-horizon-fp-20261224` `ae33962b36cd` → `09ddaff36864`, `5` files, `+1` pytest ID in `tests/unit/test_gpu_zero_overhead_replay.py`; 24 Dec Afternoon Review Replay Findings 1, 2 & Other #2):**
  - Canonically reorders unsorted `uint32` population world IDs and writes an injective `population_world_mapping` (with lossless `>2^53-1` string-tagged int encoding and bool/float/collision/2D-exchange guards).
  - Captures exact terminal frames on non-aligned `viz_stride` horizons and flags uncovered post-sample tails (`simulation_end_time_s`, `partial`) so truncated replays can never appear complete while silently dropping late events.
  - Adds canonical SHA-256 model/layout identity fingerprinting in `src/cells/execution/hero_replay.py` (unifying bare NumPy/JAX and mapping wrappers, preserving plain-string model identity, and verifying raw `.layout`).
  - **D224 test-cost note:** `+1` pure-host pytest ID (`test_unsorted_population_world_ids_and_nonaligned_horizon_tail`, `< 1 s`) in `tests/unit/test_gpu_zero_overhead_replay.py` (cold 1-CPU `25.17 s`, `0` removed IDs).
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/review6-branchC2-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, `test_ensemble_reexpression.py` `61/61`, pure-host zero-JAX, `ruff 0`, privacy `0/0/0/0`).
- **Head 3 — FR-89 compensated modifier summation & broadcast-denominator XLA barriers (`review6-fr89-compensated-weights-20261224` `6f44d3cfe47a` → `cea968786c94`, `2` files, `+0` pytest IDs; 24 Dec Afternoon Review Numerical Finding):**
  - Replaces naive FR-89 constitutive modifier sums with barrier-protected Knuth `TwoSum` compensated summation across `evaluate_collective_teams`, `_weighted_log_activity`, `workload_competition`, `precursor_renewal`, and `route_log_mod`, and places optimization barriers on broadcast denominators (`scale_2d`, `sh_scale_2d`, `vol_2d`) before division so XLA `AlgebraicSimplifier` cannot hoist reciprocals (`0.0` drift across all 16 scales, `half_step` `3.38e-16` rel diff, strict D148 `0-diff` legacy jaxprs).
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/review6-branchE2-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, `28/28` PASS, HLO verified true elementwise `divide`, `ruff 0`, privacy `0/0/0/0`).
- **3-head Full `src/` stack gate (`/mnt/workspaces/Cells/stack-review6-wave1-w0ce-20261224/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `40.1 min` under lock on dedicated idle `CPUs 13–15, 29–31`, `PRELOCK_CPU=28` to avoid contention with an unrelated host science job pinned to `0–12, 16–27`; full `CHECKS=crossrev,tiers,g1`, exact gated trial commits `147eb9b81b92` [tree `377216ce87ff`], `09ddaff36864` [tree `a2ec9c2881b3`], and `cea968786c94` [tree `045891d94fb2`] landed bit-for-bit on `main` `14952fb60`):** `preflight` 0, `ruff` 0 (`11` `.py`), IDs `12,500 → 12,501` (`+1` exact addition, `0` missing), pre-lock `10/10` (`212 s`, `cold 0`), `crossrev` **`11/11` identical** (`216 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`525` ran + `10` reused, `1,894 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `295 s`, `cold 0`), privacy scan `0/0/0/0`.

## D558: 24 Dec afternoon external review remediation Wave 2 — hybrid audit enforcement/cancellation/crash-safe x64 workers (`48483d582` → `f1cc7d189`) & M2 coupled membrane overflow refusals/surface-track wording (`212344a17` → `94e294260`), closing all 11/11 afternoon review findings, landed

2026-12-24.

- **Head 1 — Hybrid scientific audit enforcement, atomic/cross-process cancellation & crash-safe x64 worker admission (`review6-hybrid-audit-x64-20261224` `48483d582174` → `f1cc7d189230`, `3` files, `+0` pytest IDs; 24 Dec Afternoon Review Findings 1, 2 & Cancellation/Double-Raise):**
  - Enforces `AuditFailedError` whenever a scientific audit returns `passed=False` (covering `AuditReport` and custom verdicts across inline, thread, and process modes), blocking all gated packaging (`0` packs written) with atomic `cancel()`-vs-promotion locking, 2/3-hop cascading cancellation without poisoning `has_failed`, per-generation cross-process cancel sentinel files checked pre-execution and pre-commit, and single-raise `wait(h_pack) + drain()` semantics.
  - Protects parent-env `JAX_ENABLE_X64=1` spawn propagation with `_SPAWN_ENV_LOCK` (exact `os.environ` restore), replaces CPython 3.13 `Barrier`/`Event` wait deadlock on partial worker crash with a crash-safe filesystem marker handshake (`0.24–0.36 s` clean abort on `os._exit`), and round-trips a float64 precision-sensitive value on every worker before admitting work.
  - **2-round independent read-only audit (`/mnt/workspaces/Cells/review6-branchA2-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, `nice -n 10 taskset -c 23` `31.74 s`, quiet `taskset -c 20` `12.36 s`, `ruff 0`, privacy `0/0/0/0`).
- **Head 2 — M2 coupled membrane non-finite overflow refusals & surface-only `@3` replay label wording (`review6-m2-overflow-label-20261224` `212344a177da` → `94e2942603fa`, `4` files, `+0` pytest IDs; 24 Dec Afternoon Review Membrane Overflow & Replay Label Findings):**
  - Fails closed with `NumericalError` on non-finite energy, control work, force, overdamped dissipation rate (`||F||^2 / eta`), and non-finite/non-positive vertex friction (`0` `RuntimeWarning`) across `check_values` (every `spec.experiment.changes[0:]`, final active row, and `steps=None`), `observe_history`, `validate_checkpoint`, `branch_checkpoint`, `write_snapshot`, `write_run`, and zero-step/full `run`, maintaining exact `32 == 32` XLA compiles (`+0`) and `136/136` bitwise finite parity (`0` byte-diffs vs `14952fb60`).
  - Removes `"conserved"` wording from surface-only `@3` replay tracks and periodic seam notes in pure-host zero-JAX `src/cells/records/coupled_membrane_replay.py` (all 4 `@3` closed/planar source & play packages pass `spatial_replay_validate` and `check_replay_package.py`).
  - **3-round independent read-only audit (`/mnt/workspaces/Cells/review6-branchD2-audit-20261224/REVIEW.md`):** **`APPROVE`** (`0` blockers, exact `32` XLA compiles, `136/136` bitwise parity, `ruff 0`, privacy `0/0/0/0`).
- **2-head Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-review6-wave2-ad-docs-20261224/out/restack/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `29.6 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commits `f1cc7d189230` [tree `cc2564f0f099`] and `94e2942603fa` [tree `b84b8060e186`] landed bit-for-bit on `main` `9bfe32013`):** `preflight` 0, `ruff` 0 (`5` `.py`), IDs `12,501 → 12,501` (`+0`, `0` missing), pre-lock `9/9` (`246 s`, `cold 0`), `crossrev` **`11/11` identical** (`270 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`526` ran + `9` reused, `1,339 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `166 s`, `cold 0`), privacy scan `0/0/0/0`.

## D559: Standing record, library pages & lagging engine docs refresh (`ba567797a` → `ac858688e`) landed; D558 extended fixed-cohort verification complete

2026-12-25.

- **Docs & standing refresh (`docs-standing-refresh-d556-20261224` `ba567797a1ab` → `ac858688e5aa`, `14` strictly `docs/` + `AGENTS.md` files, `+0` pytest IDs):**
  - Promotes `cells.model.coupled_membrane_transport@1` from `development` to `landed` in `docs/library/standing.json` (resolving the `visualizer` Head 26 standing note with D549 and D554 audit/gate provenance), updates D546–D556 standing scopes (`local_species_reactions@1`, `continuum_field_exchange@1`, `ion_rotary_serial@1`, `ion_rotary_step@1`, `bacterial_flagellar_motor@1`, `resolved_pump_composite@1`, `moving_slot_division@1`), syncs design docs, `docs/CURRENT_PLAN.md`, `docs/FEATURE_REQUESTS.md`, and `AGENTS.md` tier counts, and regenerates all `27` rendered library pages (`library_pages.py --check`: `0 findings`, `declarations.validate_standing`: OK, `25/25` pytest PASS).
- **Extended combined fixed-cohort check on landed D558 (`732ab41eb`, `/mnt/workspaces/Cells/review6-cohort-verify-20261224/REPORT.md`):**
  - Verified all 6 Review-6 afternoon pillars end-to-end on landed `main` (`AuditFailedError` blocking `0` packs & `0` double-raises across inline/thread/process; top-level `import jax` + `__main__` x64 `0.0` drift on spawned workers; host B2/Wave 0 checks PASS; `@3` unsorted population IDs & 23-step `viz_stride=5` tail PASS; M2 `1e160` overflow refusals & zero `"conserved"` surface labels PASS; FR-89 `16/16` scale `0.0` drift with true elementwise `divide(` in XLA HLO).
- **Full Lane B stack gate (`/mnt/workspaces/Cells/stack-cuda-hooks-ad-docs-20261224/out/restack/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `27.8 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `ac858688e5aa` [tree `8b8267ad50fe`] landed bit-for-bit on `main` `732ab41eb`):** `preflight` 0, IDs `12,501 → 12,501` (`+0`, `0` missing), pre-lock `7/7` (`92 s`, `cold 0`), `crossrev` **`11/11` identical** (`150 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`528` ran + `7` reused, `1,306 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `214 s`, `cold 0`), privacy scan `0/0/0/0`.

## D560: Fused graph-to-CUDA Hooks A–D (`a6a2cd062` → `0eb2e15f5`, live-L4 verified `18/18`) landed

2026-12-25.

- **General-purpose fused CUDA extensions (`cuda-hooks-stage2b-hookd-integrate-20261224` `a6a2cd062b98` → `0eb2e15f5d49`, `15` branch files + folded `tests/test_tiers.json`, `+6` pytest IDs in `tests/unit/test_cuda_fused_backend.py` measured cold at `3.42 s` Tier 1; `0` new test files per D224):**
  - **Zero-overhead compile-time gating & memory discipline:** Adds `src/cells/execution/cuda_fused/hooks.py` (pure-Python/NumPy specs, `.npy` sidecars + SHA-256 verification, CPU reference evaluators) and four modular CUDA device headers (`kernels/{lut_hook,hydro_5x5,discrete_jump,poisson_stream}.cuh`). Disabled hooks compile out via `if constexpr` (preserving `2^3 = 8` trajectory template instantiations, `0-ULP` bitwise baseline invariance, and `3,800 B` baseline spill), `codegen.py` enforces total emitted `__constant__ <= 52 KiB` (`14.29 KiB` with all 4 hooks enabled simultaneously), large Hook A and Hook D lookup tables live in per-device persistent read-only global memory accessed via `__ldg` (zero NVCC recompilation on coefficient-only updates), and `WarpSwimSmem` is verified against `prop.sharedMemPerBlockOptin` pre-launch (`-13`).
  - **Hook A (`lut_hook.cuh`):** 3D tensor-product Horner polynomial coupled-activity LUT (`CoupledActivityLutSpec`, `CoupledActivityFallbackMode` `FAIL_CLOSED` / `CLAMP_BOUNDARY` / `ANALYTIC_PAIR` / `EXACT_CONTACT_PATCH`, `err_code = 24`) and `IonReadoutMode.SPLIT_BOUND_FRACTION`, with `FusedCudaEngine.probe_coupled_lut()`.
  - **Hook B (`hydro_5x5.cuh`):** 5×5 Stokes-pivot hydrodynamics with register-resident unrolled Cholesky-damped interior Newton (`0 B` spills, `err_code = 25`), `SO(3)` Rodrigues travel/kick (midpoint twist and exact helical integral), exact exponential viscoelastic bundle shear storage & hinge dissipation (`audit_batch` independent mechanical power closure), `initial_tangents` upfront orthonormality enforcement, `quaternions_from_heading_tangent`, extended viz channels (`-20..-23`), `@3` `rigid_pose@1` + simulated rotor phases, and `probe_stokes_pivot()`.
  - **Hook C (`discrete_jump.cuh`):** Hybrid continuous-ODE + discrete integer-molecule Poisson midpoint stepper (`DiscreteJumpSpec`, `err_code = 26`) with stateless counter-addressed SplitMix64 (`0-ULP`), exact secant-reservoir midpoint detailed balance, `WarpJumpSmem` (`16.38 KiB` for 768 channels, `0 B` spills) + 32-lane warp `warp_argmin`, sub-quantum continuous internal cofactor zero-propensity guard (`0 < x <= q -> 0.0`) with strict fire-time depletion refusal, continuous-vs-discrete species overlap and `cin == cout` static refusals, and bounded forensic `max_jump_log`.
  - **Hook D (`poisson_stream.cuh`):** Zero-heap `StreamingRefreshQueue` (`408 B/cell`, `<= 20` streams), Lewis–Shedler thinning (`err_code = 27/28`, bounded `max_thinned_log`), `PolicyMode.REVERSIBLE_MARK_SWITCH` (`4`) and `PolicyMode.IMPOSED_DIRECTION_TAPE` (`5`) via `__ldg` read-only switch tables, tagged `DirectionTapeBundle` / `resolve_proposal_bounds()` / `record_direction_tape=True` across chunked and `MultiGpuFusedEngine` execution (`-12`, `err_code = 29`), and `probe_refresh_queue()` / `probe_switch_rings()`.
- **Independent audits & live NVIDIA L4 verification:**
  - Stage 1 (Hooks A–C) 2-round audit (`/mnt/workspaces/Cells/cuda-hooks-stage1-audit-20261224/REVIEW.md`) **`APPROVE`**; Stage 2 (Hook D + combined A–D) 3-round audit (`/mnt/workspaces/Cells/cuda-hooks-stage2-audit-20261224/REVIEW.md`) **`APPROVE`** (`0` NVCC 13.4 warnings across all configs, `ruff 0`, privacy `0/0/0/0`).
  - Live idle NVIDIA L4 hardware verification (`/mnt/workspaces/Cells/cuda-hooks-l4-verify-20261224/REPORT.md`): **`18 passed, 0 failed, 0 skipped, 0 warnings`** (Hook A 10k-pt `5.55e-17` / `study` `9.41e-17 pJ`; Hook B 32 masks × `{rigid, visco}` `max rel |Δj| = 5.29e-16` / `SO(3) <= 2.22e-16` / mech `<= 2.12e-22 pJ` / `@3` replay validated; Hook C `thread` vs `warp` `0.0` exact jump count/sequence / `study` `7.48e-17 pJ`; Hook D 10k-event queue bit-exact `streams`/`draws`/`ords` & `<= 2 ULP` times / `0.0 pJ` switch closure / bit-exact donor→follower replay across single/chunked/4-shard `MultiGpuFusedEngine`; combined A+B+C+D `6.48e-17 pJ`).
- **Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-cuda-hooks-ad-20261225/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `24.8 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `0eb2e15f5d49` [tree `7906466e990b`] with folded `measured.json` landed bit-for-bit on `main` `438db177f`):** `preflight` 0, `ruff` 0 (`6` `.py`), IDs `12,501 → 12,507` (`+6` exact additions, `0` missing), pre-lock `8/8` (`143 s`, `cold 0`), `crossrev` **`11/11` identical** (`158 s`, `cold 0`), full Tiers 1+2 **`535/535` `0 changed`** (`527` ran + `8` reused, `1,150 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `181 s`, `cold 0`), privacy scan `0/0/0/0`.

## D561: Deterministic GPU FP64 admission for `cell_growth@1` & `moving_slot_division@1` beside rotors (`c3b94fd20` → `2edb2914c`) and 3rd O2 declared machine `cells.machine.quinol_oxidase@1` (`588846a5a` → `ef8548d49`) landed

2026-12-25.

- **Head 1 — Deterministic GPU FP64 admission for `cell_growth@1` & `moving_slot_division@1` beside rotors and continuum fields (`gpu-growth-division-rotors-20261225` `c3b94fd20255` → `2edb2914c5a5`, `5` files, `+7` pytest IDs in `tests/unit/test_gpu_swimmer_gates.py`, `skipped == 4` unchanged, `0` new test files per D224):**
  - Admits `cells.operator.cell_growth@1` and `cells.operator.moving_slot_division@1` on `backend="gpu"` beside rotors and `continuum_field_exchange@1` strictly when `XLA_FLAGS` includes unambiguous `--xla_gpu_deterministic_ops=true`, closing a previously missing rotor-free non-deterministic GPU guard on `cell_growth@1` (`check_definition`, `bind`, `bind_check_steps`, `check_steps`) while preserving all existing refusal contracts (`"cpu backend only"`, `"cpu backend required"`, post-bind `XLA_FLAGS` mutation checks).
  - Applies FMA-immune `_exact_split` (`gpu_eft.barrier_mul` / `gpu_eft.barrier_sub`) across all 8 zero-sum multiplicative division splits plus barrier-protected `u_m0`/`u_d0` channel-unit baselines in `moving_slot_division.py` (restoring exact `0-ULP` NumPy==compiled-JAX parity and `division_geometry_split == [0, 0, 0, 0]`, keeping `test_species_sum_sites.py` 3/3 untouched and D148 crossrev worlds strictly 0-diff).
  - **2-round independent non-builder audit (`/mnt/workspaces/Cells/gpu-growth-division-audit-20261225/REVIEW.md`):** **`APPROVE`** (`0` blockers, `102 passed, 4 skipped` CPU suite, `ruff 0`, privacy `0/0/0/0`).
  - **Live NVIDIA L4 hardware verification (`XLA_FLAGS="--xla_gpu_deterministic_ops=true"`):** offline 5-operator `iter_windows` (`sym_int` `max_rel = 2.06e-14`, `asym_cont` `1.59e-14`, `0` handbacks, `compile_count == 1`, exact 2-run SHA-256 match) and online `LiveMotorSession` growth + `divide_cell` + snapshot restart + replay (`< 1e-12` vs CPU, `0-ULP` restart/replay, `row_checks_compile_count == 1`, `host_decided == 0`, post-bind `XLA_FLAGS` refusal) PASS (`26/26` on `528bd2d25` + live-L4 re-verify PASS on `c3b94fd20`, `0` warnings).
- **Head 2 — Third O2 declared runnable molecular machine `cells.machine.quinol_oxidase@1` (`o2-quinol-oxidase-machine-20261225` `588846a5a5db` → `ef8548d49335`, `10` branch files + folded `tests/test_tiers.json`, `+2` pytest IDs in `tests/unit/test_quinol_oxidase_machine.py` measured cold at `147.22 s` Tier 2; `0` O2 infra edits, `0` kernel edits):**
  - Declares `cells.machine.quinol_oxidase@1` (`src/cells/machines/quinol_oxidase.py`) backed by `cells.cycle.quinol_oxygen_proton_cycle@1` (`landed`, D488, `BEARD_2005` potentials) on `cells.kind.transporter@1` with four `stoichiometry_only` biological preparations across three proton-pumping gears (`ecoli_cytochrome_bo3` `n_H=8`, `ecoli_cytochrome_bd1` `n_H=4`, `mtb_cytochrome_bd` `n_H=4`, `tbrucei_alternative_oxidase` `n_H=0`, `GO:0098803` / `GO:0009319`), exact thermodynamic stall helpers aligned to vesicle defaults (`pH_in=7.4, pH_out=7.0`), `n_H=0` electroneutrality (`Delta V_m == 0.0`), and regenerated library pages (`library_pages.py --check`: `0 findings over 28 pages`, `visualizer/tools/extract_laws.py`: exit `0`).
  - **Independent non-builder audit (`/mnt/workspaces/Cells/o2-quinol-oxidase-audit-20261225/REVIEW.md`):** **`APPROVE`** (`0` blockers, 60-digit `Decimal` stall parity `<= 5.7e-14` over 108 cases, immutable read-only frozen-snapshot `27/27` PASS, `ruff 0`, privacy `0/0/0/0`).
- **2-head Full Lane B `src/` stack gate (`/mnt/workspaces/Cells/stack-gpu-growth-o2-clean-20261225/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `23.5 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light`, `CHECKS=crossrev,tiers,g1`, exact gated trial commits `2edb2914c5a5` [tree `04ac78cafd20`] and `ef8548d49335` [tree `c25eaf4382bf`] with folded `measured.json` landed bit-for-bit on `main` `c5030d352`):** `preflight` 0, `ruff` 0 (`9` `.py`), IDs `12,507 → 12,516` (`+9` exact additions, `0` missing), pre-lock `11/11` (`161 s`, `cold 0`), `crossrev` **`11/11` identical** (`112 s`, `cold 0`), full Tiers 1+2 **`536/536` `0 changed`** (`525` ran + `11` reused, `1,138 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `160 s`, `cold 0`), privacy scan `0/0/0/0`.

## D562: Fused CUDA Stage 3 occupancy & Hooks A–D extensions plus closure of all six D560 external review findings (`f0bb3b13c` → `28f352c58`, live-L4 verified `13/13`) landed

2026-12-25.

- **Combined Stage 3 + D560 External Review Closure (`cuda-hooks-stage3-ws3i-integrate-20261225` `f0bb3b13cf65` → `28f352c589b2`, `15` branch files + folded `tests/test_tiers.json`, `+3` pytest IDs in `tests/unit/test_cuda_fused_backend.py` measured cold at `3.87 s` Tier 1; `0` new test files per D224):**
  - **All six 25 December D560 External Review Findings closed (4 P0 + 2 P1):**
    1. **P0 #1 (Hook C reaction-rate scaling & parent-reaction consistency):** `FusedGraphIR.with_reaction_rate_scale` proportionally rescales mapped `DiscreteJumpSpec.rate_const` channels and rehashes both specs (shifting jump propensities, generated CUDA code, and first jump times while preserving forward/reverse ratios); `FusedGraphIR.verify()` & `DiscreteJumpSpec.verify()` enforce parent-reaction rate and thermodynamic detailed-balance agreement (refusing single-sided tampering and unrecorded omitted continuous site-pair channels).
    2. **P0 #2 (Hook C Python vs CUDA propensity parity):** Wired `APPLY_ACTIVITY_FACTOR` (`write_k_act`, `erase_k_act`, `basal_act`) into Python `eval_jump_channel_propensity` / `step_hybrid_discrete_jump_cpu`, eliminating the Python-vs-C++ discrepancy with activity modifier both ON and OFF.
    3. **P0 #3 (Strict motor tape & direction-tape validation):** Preserves `event_mode`, `bound_rate_s`, explicit `exit_bound_rate_s` (including explicit `None` across `to_dict`/slicing/concatenation), `n_shafts`, `issue_dt_s`/`n_issues`/`duration_s`, and per-cell ordered `(time_s, shaft, sign)` event schedules; rejects duration, shaft-count, mode, and cross-schedule substitution mismatches upfront with `0` CUDA dispatches (opt-in `allow_cross_schedule_intervention=True` required for intentional interventions).
    4. **P0 #4 (Study-mode Hook B/C/D audit completeness & switch-ring reciprocal logs):** `audit_batch(mode="study")` fails closed (`passed=False`, blocking packaging) whenever required Hook B, Hook C (`evolving` `final_jump_copies`), or Hook D energy records are missing or perturbed (no silent zero-fill; partial `unmeasured_checks` passes restricted to `mode="quick"`); `SwitchRingSpec.verify()` enforces reciprocal `switch_log_table` detailed balance against `switch_rate_table` and independent fixed-occupancy `0 -> 1 -> 0` zero-sum cycle heat.
    5. **P1 #5 (Hook A `[0, 1]` physical activity bounds):** Enforces `0.0 <= a <= 1.0` on evaluated polynomial LUT outputs across Python and both `eval_coupled_activity_one` and `eval_coupled_activity_all` in `lut_hook.cuh` (`FAIL_CLOSED -> err 24`, `CLAMP_BOUNDARY -> [0, 1]`, exact fallbacks bounded).
    6. **P1 #6 (Hook B second-order midpoint bundle-shape predictor):** Predicts intermediate viscoelastic `shape_mid` at `t + dt/2` via `PivotPoint.shape_rate` in thread, warp, and CPU integrators, restoring `O(h^2)` (`4.01–4.05x`) step-halving convergence while keeping rigid mode `0-ULP` unchanged.
  - **Stage 3 Occupancy & Hooks B/C/D/WS-3E Extensions (`/mnt/workspaces/Cells/cuda-hooks-stage3-plan-20261225/DESIGN_PLAN.md`):**
    - **WS-3A (`<= 12 KiB` `WarpSwimSmem` & `<= 52 KiB` `__constant__`):** Moves cold per-step scratch to L2-resident `WarpCellCold` and Hook C hazards/counters to warp-coalesced `[b * N_CH + e]` buffers, emits Hook C static per-channel arrays as `__device__ const` (`.rodata` L2-cached via `__ldg`), sets `cudaSharedmemCarveoutMaxShared`, and exposes `cells_cf_get_warp_smem_bytes` and `cells_cf_get_warp_occupancy` (`WarpSwimSmem = 1,712 B` baseline / **`10,488 B` (`10.24 KiB`)** full 136-sp / 768-ch combined A+B+C+D; `__constant__ = 40,480 B <= 53,248 B`; **`8 warps/SM` on SM 8.9 L4** across all configs).
    - **WS-3B (Hook B):** `coupling_mode="mask_averaged"`, `body_roll_ratio[32]`, `PivotPoint.{shape_rate, roll_rate}`, and optional Newton `j_warm` warm-start (`0 B` `stokes_pivot_solve` stack frame).
    - **WS-3C (Hook C):** `remainder_mode="evolving"` (`x == copies * q + y_rem`, separable free-energy telescoping) and `chemistry_integrator="rk3_simpson"` (`O(h^3)` convergence, `~8x` step halving).
    - **WS-3D (Hook D):** `ring_occupancy_mode="complement_empty"` (with upfront host `signal0`/`seed_x` bounds validation), `refresh_transition_mode` (`boltzmann_ring_flip` cleanly isolating conformational `aux.ring_states` from motor direction `aux.m.active`/`aux.native_active` + `was_cw` body/native switch guards, and `occupancy_step` with zero-safe `common.cuh` `FAST_LOG`/`exact_log` boundary helpers and `FusedGraphIR.verify()` ring-slot & stoichiometry guards), `allow_zero_ring_species`, `continuous_ring_exchange_disabled`, and `decoupled_native_ring=True` yoked mechanical replay.
    - **WS-3E:** `AdaptiveSubstepConfig` (`launch_double_first_exchange`, `post_switch_window_s`, `post_switch_substep_factor`) and heterogeneous `world_params_batch` (`worlds_arr[B, 10]` across chunking and `MultiGpuFusedEngine` sharding, `0-ULP` matching single-world launches).
- **Independent audits & live NVIDIA L4 verification:**
  - **3-round independent non-builder audit (`/mnt/workspaces/Cells/cuda-hooks-stage3-audit-20261225/REVIEW.md`):** **`APPROVE`** (`0` blockers, `0` NVCC 13.4 warnings across all configs, all 6 external review fixes verified in Python & host C++17, D560 default IR hashes bit-identical, `ruff 0`, privacy `0/0/0/0`).
  - **2-round live idle NVIDIA L4 hardware verification (`/mnt/workspaces/Cells/cuda-hooks-stage3-l4-verify-20261225/REPORT.md`):** **`13/13` pillars PASS** (`0` RuntimeWarnings; `8 warps/SM` on real SM 8.9 across baseline, minimal, and full 136-sp/768-ch A+B+C+D; all 6 external review fixes PASS on real L4 including 2× rate shift, Python/thread/warp parity, upfront replay refusals, 4-row study audit, Hook A `1.004 -> err 24`, Hook B `4.01–4.05x` step-halving; Hook C `evolving`+`rk3_simpson` `0.00e+00` `x == cp*q + y_rem` / `9.71e-17 pJ`; Hook D `boltzmann_ring_flip` 8/8 valid donor + 4/4 `decoupled_native_ring` replay `<= 9.45e-16 pJ` and `occupancy_step` `24 + 16` `0 <-> x` finite under both `FAST_LOG` & `exact_log` / `9.10e-16 pJ`; WS-3E `AdaptiveSubstepConfig` `4.64e-16 pJ` + 4-geometry `world_params_batch` `0-ULP`).
- **Full `src/` stack gate (`/mnt/workspaces/Cells/stack-cuda-hooks-stage3-20261225/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `32.6 min` under lock on idle `CPUs 13–15, 29–31`, `PRELOCK_CPU=28`, `CHECKS=crossrev,tiers,g1`, exact gated trial commit `28f352c589b2` [tree `756424a74117`] with folded `measured.json` landed bit-for-bit on `main` `3073b34e3`):** `preflight` 0, `ruff` 0 (`6` `.py`), IDs `12,516 → 12,519` (`+3` exact additions, `0` missing), pre-lock `8/8` (`151 s`, `cold 0`), `crossrev` **`11/11` identical** (`190 s`, `cold 0`), full Tiers 1+2 **`536/536` `0 changed`** (`528` ran + `8` reused, `1,566 s`, `cold 0`), warm G1 **`113/113` equal** (`problems 0`, `198 s`, `cold 0`), privacy scan `0/0/0/0`.

## D563: `visualizer` heads 27 and 28 (`31af437cf` → `3d1e0f2a0`, graphics quality levels, directional lighting/shadows, film gel, Syn3A to-scale protein/ribosome slice & Machines shelves) landed

2026-12-25.

- **`visualizer` heads 27 & 28 combined (`origin/visualizer` `31af437cfb12` → `3d1e0f2a0f19`, fast-forward of head 27 `9ba5abe25`; `70` strictly `visualizer/`-only files, `0` watched files, `0` `src/`, `+0` pytest IDs):**
  - Adds viewer graphics quality levels (`Standard`, `High`, `Film`) without UI freezes during level changes, directional lighting and soft shadows at `High`, clear gel at `Film`, Machines shelves updates, and Syn3A "To scale" thin-slice rendering of counted proteins and ribosomes with names on hover (`visualizer/docs/spatial_replay_v2/FOR_THE_LEAD.md`, "The twenty-eighth head").
  - Viewer checks reported by the viewer lane: Node `1,267/1,268` (`0` failed, `1` not run), browser `3,776/3,777` (single miss passed `4/4` repeats), trial merge against `438db177f` engine-reading rows `442/449` (`0` failed, `7` not run) and document-reading tests `541/541`, privacy scan `0/0/0/0`.
- **Canonical Lane B non-`src/` stack gate (`/mnt/workspaces/Cells/stack-viz-h27-28-clean-20261225/out/{stack.json,stack.log,gate/gate.log}`):**
  - **PASS (`done = 0`, `17.1 min` under lock, `LANE=B` `CPUs 8–11, 24–27`, `PRELOCK=light` CPU `23`, `SELECT=auto`, `CHECKS=tiers`, exact gated trial commit `3d1e0f2a0f19` [tree `c89b4453c49d`] landed bit-for-bit on `main` `de48f7246`):** `preflight` 0, IDs `12,519 → 12,519` (`+0`, `0` missing), pre-lock guards `7/7` (`96 s`, `cold 0`), `SELECT=auto` tiers **`416/416` `0 changed`** (`409` ran + `7` reused, `1,024 s`, `cold 0`), privacy scan `0/0/0/0`.

## D564: Lean D556 inventory refresh, membrane pressure work proof & reaction modifier checks (`1c5f9562c` → `786721fbe`) landed

2026-12-25.

- **Lean proofs, checks & inventory refresh (`lean-d556-refresh-20261224` `1c5f9562c5c5` → `786721fbe`, `4` commits, `22` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs; replaces held `498d0c52c`):**
  - Refreshes D556 operator links and proof/coverage catalog (`lean/COVERAGE.md`, `lean/claims.json`, `lean/registry.json`), adds Lean proofs and independent numerical check harnesses for `CellsProofs/Chemistry/ReactionModifiers.lean`, `CellsProofs/Tissue/CoupledMembrane.lean`, and `CellsProofs/Tissue/MembranePressure.lean` (proving the pressure work identity and verifying both pulse directions across an M2 restart), and records D556 pressure/reaction replays while preserving D552 field results.
  - All four recent CPU replays reproduced identically on D563 (`9be158d9a`, `/mnt/workspaces/Cells/lean-d563-status-20261225/`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d556-refresh-20261224/qualification`, `/mnt/workspaces/Cells/lean-d563-status-20261225/ready.log`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`9be158d9a`): **`GO`** (`gate done = 0` on `1c5f9562c5c5`, `371` selected files with `0` changed, empty patch, clean trial merge, `22` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0`).

## D565: Lean quinol oxidase stall proofs, signed team reduction & discrete jump energy proofs (`ee38902c8` → `9271841d4`) landed

2026-12-26.

- **Lean proofs, checks & D564 coverage refresh (`lean-modifiers-hook-c-20261226` `ee38902c87e0` including `lean-quinol-oxidase-20261225` `6c29ee346` → `9271841d4`, `6` commits, `28` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Proves three `cells.machine.quinol_oxidase@1` thermodynamic stall conditions (`CellsProofs/Chemistry/QuinolOxidaseMachine.lean`, `checks/quinol_oxidase_machine.py`, `claims/quinol-oxidase-stall.md`) and links D561 operator updates (`growth-voxel-limit`, `moving-slot-charge`, `moving-slot-rotors`).
  - Proves signed team reduction & weighted team activity (`CellsProofs/Chemistry/CollectiveActivity.lean`, `checks/collective_activity.py`) and Hook C discrete jump separable energy & integer copy conservation (`CellsProofs/Chemistry/DiscreteJump.lean`, `checks/discrete_jump.py`), exposing two precision/audit limits now actively being closed in Stage 4 engine tracks (connected-component integer copy checks in `FusedGraphIR.audit_batch`, 4-limb `_compensated_fold_pair` + precision-loss guard in `species_reactions.py`, and extreme-ratio `_safe_log_ratio` in `hooks.py`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-modifiers-hook-c-20261226/qualification`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`9881b8944`): **`GO`** (`gate done = 0` on `ee38902c87e0`, empty patch, clean trial merge, `28` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0`).

## D566: Lean switch-ring, Stokes-pivot, switch-square, quad-fold & periodic-cube proofs (`5b7b0711b` → `da456a3e4`) landed

2026-12-26.

- **Lean proofs, checks & Stage 4 formal coverage (`lean-stage4-followup-20261226` `5b7b0711bd46`, superseding `lean-switch-ring-20261226` `02dbd0f9a` and `lean-switch-precision-contact-20261226` `80037ccac` → `da456a3e4`, `14` commits, `29` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds Lean proofs, independent CPU check drivers, and registered claims for switch-ring detailed balance & rate-ratio logarithms (`CellsProofs/Transport/SwitchRing.lean`, `checks/switch_ring.py`), five-axis Stokes-pivot mechanics (`CellsProofs/Transport/StokesPivot.lean`, `checks/stokes_pivot.py`), four-state conformational switch-square balance & common-shift precision (`CellsProofs/Transport/SwitchSquare.lean`, `checks/switch_square.py`), four-word team reduction & truncation bounds (`CellsProofs/Chemistry/QuadFold.lean`, `checks/quad_fold.py`), and continuous periodic cube-contact mass/export/meter conservation (`CellsProofs/Tissue/PeriodicContact.lean`, `checks/periodic_cube.py`).
  - Updates `lean/COVERAGE.md`, `lean/README.md`, `lean/PROGRESS.md`, `lean/WET_LAB_EVIDENCE.md`, and `lean/claims.json`, pairing independent literature comparisons (`motor_switch_swimming.json`, `switch_conformations.json`) and reproducers that directly validated and hardened our Stage 4 engine tracks prior to landing.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-stage4-followup-20261226/qualification-physical`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`82d141693`): **`GO`** (`gate done = 0` on `5b7b0711bd46`, `60/60` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock, `test_cycle_kind.py` `222/222` in `253.18 s`, empty patch, clean trial merge, `29` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0`).

## D567: Fused CUDA Stage 4 (`SwitchTableMode.CONFORMATIONAL`, persistent `FusedCudaSession`, Hook C copy audit, and periodic cube-contact CUDA continuum operator; `308ef12f7` + `7d9df0476` → `9d6c5218c`) landed

2026-12-26.

- **Head 1 (`cuda-fused-stage4-ab-session-20261226`, `308ef12f7` → `1771d27cb`, `11` files, folded Tier-1 measure `tests/unit/test_cuda_fused_backend.py`: `19 passed, 5 skipped`, `19.57 s`, `exit_code: 0`, `jax_compilation_cache: disabled`):**
  - **Conformational switch-table mode (`SwitchTableMode.CONFORMATIONAL`):** Adds backward-compatible `SwitchRingSpec.switch_table_mode="direction"` (default `0-ULP` & IR-hash identical) alongside `"conformational"` (requiring `boltzmann_ring_flip`), indexing `switch_rate_table`/`switch_log_table` by conformational sub-state `aux.ring_states[j]` with transition heat `k_B T * (L[j,n,s,1-d] - L[j,n,s,d])`, enforcing fixed-conformation and mixed four-state `(s, d)` cycle closure (including uncoupled `refresh_couple_direction_log=False`), and evaluating Boltzmann ring-flip log-ratios from state differences first (`dsub_rn`/`dadd_rn`/`dmul_rn`) across verifier, CPU, and CUDA device so common additive offsets (`2^19`, `2^52`) cancel identically (`678/678` host C++17 `0-ULP`, `0-ULP` live L4 on `thread` and `warp`).
  - **Hook C connected-component integer copy conservation & overflow-safe rate logarithms:** Adds `DiscreteJumpSpec.connected_components()` and exact `int64` per-component copy checks in `FusedGraphIR.audit_batch` (`max_jump_copy_err == 0`, failing closed in `mode="study"` and reporting `"jump_copy_conservation"` in `unmeasured_checks` when omitted in both `"frozen"` and `"evolving"` remainder modes), plus `_safe_log_ratio(num, den)` guarded by `ratio >= sys.float_info.min` in `SwitchRingSpec.verify` and `DiscreteJumpSpec.verify`.
  - **Persistent GPU-resident stateful step session (`FusedCudaEngine.open_session` / `FusedCudaSession`):** Adds `src/cells/execution/cuda_fused/session.py` and 6 C ABI symbols (`cells_cf_session_{open,step,step_prescribed,step_device_ptrs,finish,close}`) with `+0 B` `WarpSwimSmem` growth (`1,712 B` baseline, `10,488 B <= 12 KiB` full 136-species / 768-channel Hooks A+B+C+D), odd-frame early `finish(require_complete=False)` guard, sticky fail-closed device error latch across `step`/`step_prescribed`/`step_device` (including descriptive `decode_cuda_error(17)`), and `0-ULP` equivalence against monolithic execution across `80 Hz`, `160 Hz`, and single-launch `step_prescribed` runs.
  - **Verification:** Independent audits R1–R3 **`APPROVE`** (`/mnt/workspaces/Cells/stage4-trackAB-audit-20261226/REVIEW.md`), NVCC 13.4 SM 8.9 `0` warnings across all 29 kernels, all 6 Lean switch/jump CPU suites pass (`switch_square.py` default / `--limits` `56/56` / `--uncoupled` / `--offsets`, `discrete_jump.py --audit` `6/6`, `switch_ring.py` `24/24`), and live NVIDIA L4 `tests/unit/test_cuda_fused_backend.py` **`24 passed, 0 failed, 0 skipped, 0 warnings`** (`/mnt/workspaces/Cells/stage4-trackAB-l4-verify-20261226/REPORT.md`).
- **Head 2 (`cuda-fused-stage4-c-periodic-contact-20261226`, `7d9df0476` → `9d6c5218c`, `4` new files, folded Tier-1 measure `tests/unit/test_periodic_cube_contact_gpu.py`: `49 passed, 12 skipped`, `19.78 s`, `exit_code: 0`, `jax_compilation_cache: disabled`):**
  - **Continuous periodic cube-contact continuum operator (`PeriodicCubeContactGpu` / `PeriodicCubeContactCpu`):** Adds `src/cells/execution/cuda_fused/periodic_contact.py`, `kernels/periodic_cube_contact.cu`, `docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md`, and `tests/unit/test_periodic_cube_contact_gpu.py`, implementing Gauss-Legendre lag 0–1 real-space periodic heat integrals + damped orthonormal trigonometric long-lag modes (`shared`, `focal_self`, `focal_matched`) across batched chambers with cross-stream event handoff, sticky async error checks, zero-copy device-pointer coupling (`offer_device`/`take_device`), 106-bit FMA-immune double-double compensation on the `k = 0` spectral mode and mass meter (`0 B` spills across all 9 kernels), and 70-digit `Decimal` independent conservation auditing separating the binary64 meter check (`mass_tol_uM = 1e-14`) from exported binary64 coefficient rounding (`export_rel_tol = 2 * eps`).
  - **Verification:** Independent audits R1–R5 **`APPROVE`** (`/mnt/workspaces/Cells/stage4-trackC-periodic-contact-audit-20261226/REVIEW.md`), all 6 Lean `periodic_cube.py` CPU modes pass (`40/40`: default, `--mass`, `--restart`, `--export`, `--initial`, `--meter`), live NVIDIA L4 `tests/unit/test_periodic_cube_contact_gpu.py` **`61 passed, 0 failed, 0 skipped, 0 warnings`** + `36/36` GPU `0-ULP` cases + **6/6 coupled live-L4 `FusedCudaSession` × `PeriodicCubeContactGpu`** runs matching host, zero-copy device-pointer, and single-launch `step_prescribed` to **`0-ULP`** (`study <= 4.45e-16 pJ`, continuum `<= 3.36e-20 uM`, `0 MiB` per-PID VRAM leak; `/mnt/workspaces/Cells/stage4-trackC-l4-verify-20261226/REPORT.md`, `/mnt/workspaces/Cells/stage4-trackAB-l4-verify-20261226/REPORT.md`).
- **Full `src/` Landing Gate (`/mnt/workspaces/Cells/stack-stage4-d567-final-20261226/out/restack`):**
  - Passed **`done = 0`** against `efc5b0a51` on physical cores `6,7,8,9,10,11,13,14`: `crossrev` **`11/11` identical** (`109 s`), Tiers 1+2 **`537/537` (`0` changed, `993 s`)**, `G1` **`113/113` worlds bitwise equal (`problems 0`, `220 s`)**, `jax_cache_entries: 0`, privacy scan `0/0/0/0`.
  - Track D (FR-89 4-limb precision & DAZ hardening, `fedb30116`, R7 `APPROVE`, `crossrev 11/11` identical) was separated only by a transient 300 s host-load timeout on `test_cycle_kind.py` (`536/537` passed) and is queued immediately as D568.

## D568: Lean D567 replays, FR-89 sensor transfer bounds & exact periodic meter proofs (`961f408e7` → `07ea959e4`) landed

2026-12-27.

- **Lean proofs, checks & D567 replay record (`lean-d567-replay-20261226` `961f408e7ace`, including `lean-fr89-budget-20261226` `45e209be0` → `07ea959e4`, `23` commits, `26` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Records D567 CPU replays on engine `9d6c5218c` (`56/56` rate decisions, `6/6` copy controls, `112/112` motor cycles, `40/40` ordinary periodic cases) and updates Lean coverage (`75/75` laws, `40/40` operators) in `lean/COVERAGE.md`, `lean/PROGRESS.md`, `lean/README.md`, `lean/claims.json`, `lean/scripts/generate_claims.py`, and claim pages (`lean/claims/*.md`).
  - Adds formal proofs and CPU check drivers for FR-89 logit cutoff rounding gaps, sensor product/input loss, strict receptor transfer ordering, and relative transfer bounds (`CellsProofs/Chemistry/QuadFold.lean`, `CellsProofs/Chemistry/ReactionSpectralBound.lean`, `CellsProofs/Chemistry/CollectiveActivity.lean`, `lean/checks/quad_fold.py`), plus exact fraction-based periodic meter comparison and two-word inventory limits distinguishing meter rounding from inventory error (`CellsProofs/Tissue/PeriodicContact.lean`, `lean/checks/periodic_cube.py`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-stage4-recheck-20261226/qualification`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`8329d73cd`): **`GO`** (`gate done = 0` on `961f408e7ace`, `61/61` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `427 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `26` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `23` commits and messages).

## D569: FR-89 4-limb compensated quad precision, exact normal-range `RNDU` bounds & DAZ hardening (`fedb30116` → `9f3fd59cd`) landed

2026-12-27.

- **Scope (`fr89-compensated-fold-precision-20261226`, `fedb30116` → `9f3fd59cd`, `2` files: `src/cells/operators/species_reactions.py`, `tests/unit/test_species_reactions.py`, `+0` new pytest IDs: `28 == 28`):**
  - **4-limb compensated quad reduction & fail-closed precision checks:** Upgrades `_compensated_fold_pair` and FR-89 collective-team reduction to exact 4-limb compensated quad propagation with fail-closed precision-loss checks across all permutations (closing Lean's `[2^110, 2^55, 1, -2^55, -2^110]` cancellation finding), exact normal-range `RNDU` error budgets, exact sensor-product error tracking (`_exact_prod_err`), raw-bit DAZ/FTZ and subnormal round-up-to-`2^-1022` guards, width-batched `_safe_nonneg_div`, and static `_has_collective_teams(p)` gating so non-team worlds retain bitwise-identical jaxpr graphs (`crossrev 11/11` identical with zero declared diffs).
  - **FR-89 sensor input contract:** Collective-team scores are defined on binary64 concentrations `c = node_amounts / V` (matching Lean's rounded-concentration replay to `2.84e-16` relative with zero mass/energy residuals) rather than propagating raw two-word `(ref, inc)` storage pairs into the modifier.
- **Verification & Full `src/` Landing Gate (`/mnt/workspaces/Cells/stack-d569-fr89-20261227/out`):**
  - Independent audits R1–R7 **`APPROVE`** (`0` blockers, `0` non-blocking; `/mnt/workspaces/Cells/trackD-fr89-precision-audit-20261226/REVIEW.md`), passing all 7 Lean FR-89 CPU suites (`quad_fold.py` default `4/4`, `--offsets` `24/24`, `--budget` `24/24`, `--products` `18/18`, `--coefficients` `28/28`; `collective_activity.py` default & `--limits` `120/120`), D148 `0-ULP` invariance, and `ruff` `0`.
  - Passed **`done = 0`** against `0e456e585` on physical cores `6,7,8,9,10,11,13,14`: `prelock` `216 s` (`12583 == 12583` IDs), `crossrev` **`11/11` identical** (`104 s`), Tiers 1+2 **`537/537` (`0` changed, `727 s`)**, `G1` **`113/113` worlds bitwise equal (`problems 0`, `114 s`)**, `jax_cache_entries: 0`, privacy scan `0/0/0/0`.

## D570: Lean D569 binary64 concentration replays (`20/20` scheduled) & `SensorPrecision` proofs (`0f89423ab` → `18a569cc6`) landed

2026-12-27.

- **Lean proofs, checks & D569 registry refresh (`lean-d569-sensors-20261227` `0f89423abebc` → `18a569cc6`, `5` commits, `11` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Records independent D569 (`5eb96b0bf`) replays confirming all 7 cited `quad_fold.py` / `collective_activity.py` checks pass and `quad_fold.py --trajectory --binary64` matches **`20/20`** (`<= 2.84e-16` max relative booking difference), closing the scheduled FR-89 case under D569's binary64 concentration contract.
  - Adds `lean/CellsProofs/Chemistry/SensorPrecision.lean`, updates `lean/checks/quad_fold.py`, `lean/claims.json`, `lean/claims/collective-team-{roundoff,score}.md`, `lean/claims/weighted-team-activity.md`, `lean/COVERAGE.md`, `lean/PROGRESS.md`, `lean/README.md`, and refreshes `lean/registry.json` from the clean D569 registry; isolates 4 injected-state CPU JAX DAZ/FTZ splits in `_add_subnormal_zero_safe` (`quad_fold.py --formation --binary64`: `30/34`, NumPy `17/17`) for a small follow-up.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d569-sensors-20261227/qualification`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`5eb96b0bf`): **`GO`** (`gate done = 0` on `0f89423abebc`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `981 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `11` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `5` commits and messages).

## D571: Periodic cube-contact exact `Fraction` `meter_cut` audit & FMA-immune 3-limb mass meter (`26d36bd75` → `eaee49250`) landed

2026-12-27.

- **Scope (`periodic-contact-exact-audit-20261227`, `26d36bd75` → `eaee49250`, `3` files: `src/cells/execution/cuda_fused/periodic_contact.py`, `src/cells/execution/cuda_fused/kernels/periodic_cube_contact.cu`, `tests/unit/test_periodic_cube_contact_gpu.py`, `+0` new pytest IDs: `61 == 61`):**
  - **Exact `Fraction` `meter_cut` rounding reference in `audit_periodic_contact_conservation`:** Replaces the 70-digit `Decimal` meter target with exact rational `Fraction` arithmetic implementing Lean's `PeriodicContact.meter_cut` signed-square comparison (`a * |a| * V - d * |d|` without rounding `sqrt(V)`), 63-step IEEE-754 ordered-bit fallback binary search with exact midpoint ties-to-even, overflow/subnormal handling, exact 80-digit `Decimal` `k = 0` tolerance comparison with fail-closed non-finite guards, and cancellation-free conjugate rationalization.
  - **FMA-immune 3-limb scalar mass meter & exact volume division (CPU & CUDA):** Upgrades scalar mass accumulators (`cum_uptake`, `cum_err`, plus optional `cum_err2` and `incoming_err2` in `focal_matched`) to a branchless 3-limb (~159-bit) expansion (`td_renorm4`, `td_add_d`, `td_add_td`, `warp_td_sum`) with exact power-of-2 prescaled 3-limb volume long division (`td_div_td_rn` including 4th quotient + exact midpoint residual `R_mid`) and Boldo–Melquiond round-to-odd final IEEE-754 rounding (`td_to_f64_rn`), preserving backward-compatible `export_state()`/`import_state()` (with strict real-numeric dtype validation), `0 B` spills across all 9 kernels, `0 B` SMEM growth, `0` NVCC warnings, and strictly `11` `cells_pcc_*` C ABI symbols (`nm -D`).
- **Verification & Full `src/` Landing Gate (`/mnt/workspaces/Cells/stack-d571-periodic-contact-20261227/out`):**
  - Independent adversarial audits R1–R2 **`APPROVE`** (`0` blockers; `/mnt/workspaces/Cells/periodic-contact-exact-audit-20261227/REVIEW.md`), closing `B1`–`B3` and `NB2`–`NB4` across `32,000+` adversarial midpoint, subnormal, `±DBL_MAX`, and mixed-scale `_two_prod` probes.
  - Live NVIDIA L4 GPU: `tests/unit/test_periodic_cube_contact_gpu.py` **`61 passed, 0 failed, 0 skipped, 0 warnings`** (`-W error::RuntimeWarning`), `0-ULP` CPU == GPU parity across all `--midpoint`, `--initial-boundary`, multi-body, subnormal, and `2^998` checks (`fmad=False` & `fmad=True`), `ptxas` **`total_spill_bytes = 0`**.
  - Lean CPU replay (`lean-periodic-words-20261227`, `96b7dc1a58` on `26d36bd75`): **`208/208` PASS across all `10/10` `periodic_cube.py` checks** (including `30/30` inventories & reloads within `10^-14 uM`, `--initial-boundary 54/54`, `--meter-reference 42/42`, `--midpoint 42/42`).
  - Full `src/` gate passed **`done = 0`** against `33103ef5e` (disjoint from `visualizer/`-only Head 31 `9b65f8a88`) on physical cores `8–11, 13–14`: `prelock` `220 s` (`12583 == 12583` IDs), `crossrev` **`11/11` identical** (`300 s`), Tiers 1+2 **`537/537` (`0` changed, `1483 s`)**, `G1` **`113/113` worlds bitwise equal (`problems 0`, `232 s`)**, `jax_cache_entries: 0`, privacy scan `0/0/0/0`.

## D572: Lean D571 periodic-contact replays (`208/208` + `96/96` meter), FR-89 scheduled-source proofs & FR-67 tube network proofs (`eb93c2b8d` → `70c965a96`) landed

2026-12-27.

- **Lean proofs, checks & D571 replay record (`lean-d571-periodic-sensor-tubes-20261227` `eb93c2b8d42f` → `70c965a96`, `32` commits, `23` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Records independent published D571 (`3af085287`) CPU replays confirming **`208/208`** periodic cube-contact checks pass (including complete 3-word inventory & reload reads within `10^-14 uM`) and **`96/96`** midpoint meter readings match (up from `48/96` on D567), while registering proofs and reproducers for two new periodic-contact boundary controls (`--peer-sign` and `--inventory-return` in `CellsProofs/Tissue/PeriodicContact.lean` and `lean/checks/periodic_cube.py`).
  - Adds FR-89 scheduled-source stage/boundary proofs and checks (`CellsProofs/Chemistry/SensorPrecision.lean`, `lean/checks/quad_fold.py`), FR-67 tube network pressure, compliance, wall-work, solvability, and two-layer transport proofs, checks, wet-lab observations, and claims (`CellsProofs/Tissue/Tube{Network,Pressure,Transport}.lean`, `lean/checks/tube_network.py`, `lean/checks/data/tube_observations.json`, `lean/claims/tube-*.md`), and imported-placeholder checking in `lean/scripts/CheckClaims.lean`.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-periodic-sensor-tubes-20261227/qualification`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`3af085287`): **`GO`** (`gate done = 0` on `eb93c2b8d42f`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `1045 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `23` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `32` commits and messages).

## D573: Lean midpoint sensor supply-read proofs, periodic mode-decay & partial-profile moment bounds (`4161c035d` → `9e3736dff`) landed

2026-12-27.

- **Lean proofs, checks & D572 replay record (`lean-profile-bounds-20261227` `4161c035d119` superseding `lean-d572-mode-decay-20261227` `9c47937a3664` → `9e3736dff`, `15` commits, `20` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Registers `214` proved claims across `75/75` laws and `40/40` operators (`25` new clean axiom reports), adding midpoint sensor supply-read proofs and checks (`CellsProofs/Chemistry/SupplyRead.lean`, `lean/checks/quad_fold.py`, `lean/claims/midpoint-sensor-availability.md`), free periodic mode-decay proofs with sharp spectral bounds and exact mean conservation across both full-checkpoint and spectrum-only restarts (`CellsProofs/Tissue/PeriodicDiffusion.lean`, `lean/checks/periodic_diffusion.py`, `lean/claims/periodic-diffusion.md`), and five partial-profile mean and first-mode uncertainty bounds (`CellsProofs/Tissue/PartialProfile.lean`, `lean/checks/data/periodic_profiles.json`, `lean/claims/partial-profile-moments.md`).
  - Records D572 CPU diffusion replays (`96/96` quiet intervals passing with exact mean recovery on both restart paths; `5/5` planted errors detected) and separates proof/measurement docs (`lean/README.md`, `lean/docs/CPU_REPLAYS.md`, `lean/docs/EXAMPLES.md`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-profile-bounds-20261227/qualification`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`84f14f523`): **`GO`** (`gate done = 0` on `4161c035d119`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `1261 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `20` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `15` commits and messages).

## D574: Lean short-lag quadrature bounds, peer-order monotonicity, frozen-site uniqueness & switch-ring cycle/redraw proofs (`3f2b9ccbd` → `97885df07`) landed

2026-12-27.

- **Lean proofs, checks & D573 replay record (`lean-short-lag-sign-20261227` `3f2b9ccbd8ad` superseding `lean-direction-cycle-20261227` `a6439a067` → `97885df07`, `11` commits, `20` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Registers `215` proved claims (`29` new theorems, all axiom-clean) across `75/75` laws and `40/40` operators (`199` checked, `12` failed, `4` open), adding stationary periodic short-lag quadrature bounds (`CellsProofs/Tissue/PeriodicShortLag.lean`, `lean/checks/periodic_short_lag.py`), matched peer-order monotonicity proofs and `--peer-order` checks (`CellsProofs/Tissue/PeriodicContact.lean`, `lean/checks/periodic_cube.py`), Hook C frozen-site count separation proofs and `--frozen-sites` checks (`CellsProofs/Chemistry/DiscreteJump.lean`, `lean/checks/discrete_jump.py`, `lean/claims/frozen-site-count.md`), and coupled/uncoupled direction-switch cycle & individual redraw-gap precision proofs with `--redraw-precision` and `--large-rings` checks (`CellsProofs/Transport/DirectionSwitch.lean`, `lean/checks/switch_square.py`).
  - Records D573 (`8664dff1a`) replays (`27/27` replay outputs matching prior records byte-for-byte).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-short-lag-sign-20261227/qualification`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`8664dff1a`): **`GO`** (`gate done = 0` on `3f2b9ccbd8ad`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `971 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `20` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `11` commits and messages).

## D575: Periodic-contact peer-sign/order & stock audit (`92b88f398`), FR-89 subnormal DAZ arithmetic (`1edfe35ff`), and `cuda_fused` Stage 5 Wave 1 speedups + D571 review & Lean switch/frozen-site fixes (`ec6f93804` → `5c3947592`) landed

2026-12-27.

- **Head 1 — Periodic cube-contact peer-sign, peer-order, inventory-return & stock/re-offer hardening (`periodic-contact-peer-sign-20261227`, `92b88f398` → `0e1c0ae21`, `4` files: `periodic_contact.py`, `periodic_cube_contact.cu`, `test_periodic_cube_contact_gpu.py`, `docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md`, `+0` pytest IDs: `61 == 61`):**
  - Exact deferred-limb 3-limb peer-offer rounding (`split_scale_td` + `td_renorm4`, zero-peer shortcut removed for strict peer-withdrawal monotonicity), final negative chamber-stock audit via exact `Fraction` signed-square, fail-closed stale-position clearing before CPU/GPU/C-ABI offer validation, and short-lag Gauss-Legendre quadrature accuracy qualification in `docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md`.
  - Independent audits R1–R5 **`APPROVE`** (`/mnt/workspaces/Cells/periodic-contact-peer-sign-20261227-audit/REVIEW.md`), live NVIDIA L4 **`61/61` PASS (`0` warnings)**, `ptxas` **`0 B` spills** across all 9 kernels + 4 `static __noinline__` helpers, `0 B` SMEM growth, `nm -D` strictly `11` `cells_pcc_*` symbols, and all **`13/13` Lean `periodic_cube.py` modes (`256/256`, including `--peer-sign 18/18`, `--peer-order 6/6`, `--inventory-return 24/24`) PASS** plus `156/156` exact-subtraction signs.
- **Head 2 — FR-89 subnormal-safe DAZ collective-team arithmetic & batched LLVM bit-barriers (`fr89-subnormal-add-daz-20261227`, `1edfe35ff` → `a0496578a`, `4` files: `species_reactions.py`, `pump_composite.py`, `species_regulated_availability.py`, `test_species_reactions.py`, `+0` pytest IDs: `28 == 28`):**
  - Statically gated on `_has_collective_teams(p)` (`4/4` non-team `crossrev` `split_step` jaxprs byte-for-byte identical): subnormal-safe add/mul/div/log/comparator (`_f64_le_subnormal_safe`), subnormal-safe `divided_potential` & `_chemical_energy_subnormal_safe`, and batched tuple `optimization_barrier` bit-casts preventing LLVM `InstCombine` DAZ `fcmp` folding while cutting cold `tests/unit/test_species_reactions.py` runtime to `137–152 s` (well below the `300 s` tier cap).
  - Independent audits R1–R4 **`APPROVE`** (`/mnt/workspaces/Cells/fr89-subnormal-add-daz-20261227-audit/REVIEW.md`), compiled HLO barrier verification, and **`13/13` Lean FR-89 CPU drivers PASS** (`88/88` source checks, `34/34` binary64 inputs, `20/20` scheduled transfers).
- **Head 3 — `cuda_fused` Stage 5 Wave 1 speedups, D571 review fixes (#1, #2, #3, #5) & Lean switch/frozen-site checks (`cuda-fused-d575-integrated-20261227`, `ec6f93804` → `5c3947592`, `7` files: `codegen.py`, `engine.py`, `graph_ir.py`, `hooks.py`, `session.py`, `swimmer_driver.cu`, `test_cuda_fused_backend.py`, `+0` pytest IDs: `24 == 24`):**
  - **Stage 5 Wave 1 (`dc20227ed`):** `resolve_kernel_mode(..., has_discrete_jumps)` Hook C auto-warp lock (`9.31x` on `B=1024`), lockstep `.rodata` + `__ldg` CSR evaluators for `compiled_eval_nonsite_one` & `compiled_eval_cycle_one` (`+0 B` `__constant__`, `1.23x` faster `nvcc`), and register-hoisted `min_ref_t` inline refresh guard (`+8.1%–9.0%` on 136-sp warp, `-45%` refresh overhead).
  - **D571 Review 🔴 #1 & 🔴 #2 (`3adca78f8`):** Restores configured/spatial bath via `__noinline__ eval_cell_world_g_mM` before `issue_command_device` (`PolicyMode.CHEBYSHEV_LOOKUP`) and substep 0 on `bath_uM=None` transitions (`0%` excess exposure); refuses C-ABI partial direction-tape extraction (`-12`) prior to session finalization, suppresses `direction_tape` on `finish(require_complete=False)` with `DirectionTapeBundle.complete` validation, and exports exact `h_completed_marks_out` for ragged buffer trimming.
  - **D571 Review #3 & #5 + Lean switch/frozen-site checks (`2b6246b4b`):** Direct signed-increment frozen-site audit `(x_final - x_seed) - (n_final - n_seed) * q`, strict non-bool `[0, 2^31 - 1]` jump-copy range validation with Python-int fallback, parent `ModifierSpec` `direction`/`team_class` verification, and O(1)-bounded / full-range `_plan_ring_k_audit` + weight-free algebraic cycle & individual redraw-gap verification in `SwitchRingSpec.verify()`.
  - Independent audits (Wave 1, Session Timing/Replay, Audit/Motor R1–R3, and Combined Integration Audit, `/mnt/workspaces/Cells/cuda-fused-d575-integrated-20261227-audit/REVIEW.md`) all **`APPROVE`**: live NVIDIA L4 **`24/24` PASS (`0` warnings)**, **`66/66` live L4 arrays `0-ULP` identical** vs D574, `0` NVCC warnings, `+0 B` `WarpSwimSmem` / `__constant__`, `0 B` spills across all `8/8` `base fmad=True` and `16/16` `hookd_136 fmad=True/False` `k_advance_issues_warp` variants, and **all `10/10` Lean switch/jump checks PASS** (`switch_square` 6/6 including `--redraw-precision 20/20` & `--large-rings 24/24`, `switch_ring --limits 24/24`, `discrete_jump` 3/3 including `--audit 6/6` & `--frozen-sites 14/14`).
- **Full `src/` Three-Head Landing Gate (`/mnt/workspaces/Cells/stack-d575-clean-sweep-20261227/out`):**
  - Passed **`done = 0`** in `40m 21s` on physical cores `8–11, 13–14` (`PRELOCK_CPU=15`, D321 Step 2 shared CPU cache): `prelock` `403 s` (`12583 == 12583` IDs, `ruff` `0` issues), `crossrev` **`11/11` identical** (`189 s`), Tiers 1+2 **`537/537` (`0` changed, `1579 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `254 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.

## D576: Lean D575 published replays (6 failures closed), coupled direction fixture update, periodic offer two-word bounds & tube cycle/pressure proofs (`c670a0bdb` → `e4324fd01`) landed

2026-12-27.

- **Lean proofs, checks & D575 replay record (`lean-pressure-readout-20261227` `c670a0bdbbbd` superseding `lean-offer-certificates-20261227` `57080018f` → `e4324fd01`, `17` commits, `37` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Records published D575 (`289d7bbbd`) CPU replays (`40/43` commands passing, including all `13/13` sensor and `12/12` switch commands), updates the coupled direction fixture in `lean/checks/switch_ring.py` (`L01 = -0.25`) to test both sides of the cycle tolerance, adds `53` new theorems across `CellsProofs/Tissue/PeriodicOffer.lean`, `PeriodicShortLag.lean`, and `TubeCycle.lean`, retains all `342` earlier comparison records, and registers `14` new records across `16` claims — closing `6` numerical failures (`205` checked, `6` failed, `4` open across `215` proved claims, `75/75` laws & `40/40` operators).
  - Adds periodic two-word `(H, L)` offer sign bounds (`CellsProofs/Tissue/PeriodicOffer.lean`, `lean/checks/periodic_images.cpp`, `lean/checks/periodic_short_lag.py`) and integrated tube-network cycle, tracer, pressure-fraction timing, and compliance calibration proofs (`CellsProofs/Tissue/TubeCycle.lean`, `lean/checks/tube_network.py`, `lean/checks/data/tube_observations.json`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-pressure-readout-20261227/qualification`):**
  - Exact-tip `lean-ready.sh` against `origin/main` (`289d7bbbd`): **`GO`** (`gate done = 0` on `c670a0bdbbbd`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `996 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `37` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `17` commits and messages).

## D577: FR-89 exact subnormal JAX AD & 106-bit `range_valid` (`4a0fdafd8`), periodic-contact composite GL & two-word short-lag debit (`28146c995`), and `cuda_fused` Stage 5 Wave 2A/2B + calibration/session/jump hardening (`b8a10b97f` → `27b06af1d`) landed

2026-12-28.

- **Head 1 — FR-89 exact `@jax.custom_jvp` AD, subnormal moves/stages & 106-bit `TwoProd` `range_valid` (`fr89-d576-ad-labels-range-20261228`, `4a0fdafd8` → `2ee90ca6f`, `3` files: `species_reactions.py`, `species_regulated_availability.py`, `test_species_reactions.py`, `+0` pytest IDs: `28 == 28`):**
  - Adds flat analytic `@jax.custom_jvp` rules across all subnormal bit-cast helpers (`_neg_part_subnormal_safe`, `_abs_subnormal_safe`, scaling/unscaling, log/mul/div, `_chemical_energy_subnormal_safe_jax`, and `_divided_potential_subnormal_safe_jax`), restoring exact `jacfwd`/`jacrev` parity on `reaction_consumed_fmol`, `reaction_outside_consumed_fmol`, `reaction_energy_magnitude_pJ`, and `reaction_outside_energy_magnitude_pJ` with zero masked-lane `NaN` leaks and zero NumPy `RuntimeWarning`s.
  - Preserves booked positive subnormal increments under compiled CPU JAX in `_extended_one_way_moves` and `conversion_stages`, and replaces division in `species_regulated_availability.range_valid` (on collective-team species routes) with exact 106-bit Veltkamp-Dekker `TwoProd` cross-multiplication (`_exact_prod_cmp_bounds`).
  - Independent audits R1–R4 **`APPROVE`** (`/mnt/workspaces/Cells/fr89-d576-ad-labels-range-20261228-audit/REVIEW.md`): `600/600` 5-arg Jacobian entries across `30/30` normal/subnormal/overflowing regimes (`0` NaNs), `0/26` masked-lane leaks, `0/641` `_exact_prod_cmp_bounds` mismatches vs `Fraction`, `13/13` Lean FR-89 checks PASS, `5/5` non-team `crossrev` jaxprs byte-for-byte identical vs `307bfbb3b`, cold `test_species_reactions.py` `28 passed in 174.33 s` (`0` warnings), and `test_species_regulated_availability*.py` `202 passed`.
- **Head 2 — Periodic cube-contact composite-panel Gauss-Legendre, FMA-immune two-word `(short_hi, short_lo)` debit & per-step stock audit (`periodic-contact-d576-quad-twoword-stock-20261228`, `28146c995` → `3e4616e27`, `4` files: `periodic_contact.py`, `periodic_cube_contact.cu`, `test_periodic_cube_contact_gpu.py`, `docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md`, `+0` pytest IDs: `61 == 61`):**
  - Upgrades `build_gauss_legendre_nodes` with cached double-double GL panels split around the `erfc` turn-on knee (keeping `[gl_inner + gl_outer, 3]` ABI with zero extra GPU nodes; `< 1e-12` lag-0/lag-1 relative error down to `w = 0.005 µm`, fixing both `0.1 µm` and `0.01 µm` small-width near-depletion sign flips) and init-time double-double `(self_k0_hi, self_k0_lo)`.
  - Replaces host glibc / CUDA `libdevice` `exp`/`erfc` in the short-lag path with pure IEEE-754 FMA-immune double-double `dd_exp_neg` / `antiderivative_1d_dd` / `kernel_1d_dd`, carrying `(short_hi, short_lo)` separately through 4-term `td_peer_offer_rn` (`d_short_lo`, `warp_dd_sum`, `+0 B` SMEM), and adds exact rational `Fraction` per-step running prefix-sum stock positivity checks in `audit_periodic_contact_conservation` across `shared`, `focal_self`, and `focal_matched`.
  - Independent audit R1 **`APPROVE`** (`/mnt/workspaces/Cells/periodic-contact-d576-quad-twoword-stock-20261228-audit/REVIEW.md`): **`3/3` `lean/checks/periodic_short_lag.py` (`414/414`: `18/18` default, `240/240` `--margin`, `156/156` `--thresholds`) PASS**, **`14/14` `lean/checks/periodic_cube.py` (`352/352`) PASS**, `2,020` adversarial `td_peer_offer_rn` checks `0` errors, live NVIDIA L4 **`61 passed` (`0` warnings)**, `0-ULP` CPU==GPU (`fmad=0/1`), `ptxas` `0 B` spills across all `9` kernels & `33` `Function properties` blocks, `+0 B` SMEM, and strictly `11` exported `nm -D` symbols.
- **Head 3 — `cuda_fused` Stage 5 Wave 2A/2B & D576 review calibration/session/jump hardening (`cuda-fused-d577-integrated-20261228`, `b8a10b97f` → `27b06af1d`, `7` files: `discrete_jump.cuh`, `swimmer_driver.cu`, `graph_ir.py`, `engine.py`, `session.py`, `hooks.py`, `test_cuda_fused_backend.py`, `+0` pytest IDs: `24 == 24`):**
  - **Stage 5 Wave 2A (`bfe8429d7`):** Fused RK3 Stage-C extent accumulation & cofactor caching in `discrete_jump.cuh` (`1.89x–2.69x` live L4 speedup on 136-sp/768-ch `B=464` Hook C RK3, `0-ULP` parity across `136` live L4 arrays vs `289d7bbbd`, `+0 B` SMEM / user `__constant__`).
  - **Stage 5 Wave 2B (`c617cfa5f`):** Rank-2 per-cell initial states (`seed_x`, `seed_delta`, `initial_ring_states`, `seed_jump_copies`, Hook B `initial_tangent`/`initial_pivot_shape` + rank-2 `audit_batch`), windowed exchange-Hz `bath_tape_uM` + `record_exch_bath`, `decoupled_native_ring` native outputs (`native_direction_tape`, `final_native_ring_states`), and zero-SMEM sparse `sample_frames` snapshots via backward-compatible POD extension C ABI (`CellsCfWave2bArgs`/`CellsCfWave2bFinishArgs`).
  - **D576 Review Branch C (`9f845340a`):** Preserves and cross-checks all `PrecomputedTapes`/dict schedule metadata in `_assemble_key_tapes` / `calibrate_chebyshev_tables`, enforces `completed_marks[b] == m_tot` in full-length `FusedCudaSession.finish()`, checks monotonic mark timestamps against the exact CUDA execution horizon `final_edge_s = (n_issues * step_ticks) * h_phys` with `1e-15` clock tolerances and exact integer shaft IDs / non-zero int32 tokens across `engine.py` & `hooks.py`, and rejects bool/float/overflow coercion in `DiscreteJumpSpec.__post_init__`/`create()`/`from_dict()`.
  - Individual R1 audits (`Wave 2A`, `Wave 2B`, `Branch C`) and Combined Integration Audit (`/mnt/workspaces/Cells/cuda-fused-d577-integrated-20261228-audit/REVIEW.md`) all **`APPROVE`**: live NVIDIA L4 **`24/24` PASS (`0` warnings)**, **`12/12` Lean switch/jump checks PASS**, `0` NVCC warnings across `16` builds, `+0 B` `WarpSwimSmem` / `__constant__`, and `0/0 B` spills across baseline & Hook D `k_advance_issues_warp` variants.
- **Full `src/` Three-Head Landing Gate (`/mnt/workspaces/Cells/stack-d577-clean-sweep-20261228/out`):**
  - Passed **`done = 0`** in `32m 58s` on Lane B (`8–11, 24–27`, `PRELOCK_CPU=23`, D321 Step 2 shared CPU cache): `prelock` `412 s` (`12583 == 12583` IDs, `ruff` `0` issues), `crossrev` **`11/11` identical** (`160 s`), Tiers 1+2 **`537/537` (`0` changed, `1232 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `174 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.

## D578: Lean moving periodic-contact proofs/checks, two-word reader pinning & tube reserve proofs (`9524f7a2b` → `a20dd1ad4`) landed

2026-12-28.

- **Lean proofs, checks & D576 replay record (`lean-contact-reserves-20261228`, `9524f7a2bb53` → `a20dd1ad45ae`, `9` commits, `15` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `25` verified lemmas across `CellsProofs/Tissue/PeriodicMotion.lean`, `PeriodicOverlap.lean`, and `TubeTransport.lean` proving moving-cube short-lag overlap tail bounds, two-word `(H, L)` offer sign separation across periodic translations (`16` and `20 ms`, quarter- and half-period shifts), and exact packet-sum reserve bounds.
  - Adds `lean/checks/periodic_short_lag.py --moving` (`96` moving-contact sign/translation decisions), updates `lean/checks/periodic_cube.py`, `periodic_images.cpp`, and `tube_network.py`, pins the moving-offer reader to the two-word CPU debit diagnostics, and records D576 (`307bfbb3b`) CPU moving-contact (`72/96`) and separate development-host tube settlement (`96/192`) replays.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-contact-reserves-20261228/qualification`):**
  - Exact-tip `lean-ready.sh` reconfirmed against D577 `origin/main` (`ea9040afd`): **`GO`** (`gate done = 0` on `9524f7a2bb53`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `1040 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `15` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `9` commits and messages).

## D579: Lean D577 contact-quadrature & ideal-reaction-gradient proofs/checks and operator link refresh (`547263d0e` → `02d20f638`) landed

2026-12-28.

- **Lean proofs, checks & D577 replay record (`lean-d577-contact-gradients-20261228`, `547263d0ee51` superseding `3d64cdd84` → `02d20f638330`, `7` commits, `16` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `32` supporting theorems across `CellsProofs/Chemistry/IdealFluxDerivative.lean`, `CellsProofs/Tissue/GaussianGap.lean`, and `CellsProofs/Tissue/PeriodicQuadrature.lean`, plus three CPU comparisons (`lean/checks/periodic_quadrature.py`, `lean/checks/ideal_reaction_limits.py columns`, and updated `lean/checks/periodic_short_lag.py`), refreshes the three D577 operator links in `lean/registry.json`, and updates `lean/README.md`, `lean/COVERAGE.md`, `lean/PROGRESS.md`, `lean/docs/CPU_REPLAYS.md`, and `lean/docs/EXAMPLES.md` (`215` proved claims, `75/75` laws, `40/40` operators; historical outcomes preserved).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d577-contact-gradients-20261228/qualification`):**
  - Exact-tip `lean-ready.sh` against D578 `origin/main` (`f6a56c16a`): **`GO`** (`gate done = 0` on `547263d0ee51`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `1507 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `16` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `7` commits and messages).

## D580: Periodic-contact double-double GL tables & selectable `short_lag_precision` (`3c45ec4d8`), `cuda_fused` Stage 5 Wave 3 cooperative ring-binding discrete jumps (`b50e449fd`), and `mass_action._flux_from_logs` equilibrium AD (`170591759` → `b06072555`) landed

2026-12-28.

- **Head 1 — Periodic cube-contact double-double GL tables, overlapping-cube quartic panel & selectable `short_lag_precision` (`periodic-contact-d578-moving-dd-table-20261228`, `3c45ec4d8` → `544d9bbbb`, `4` files: `periodic_contact.py`, `periodic_cube_contact.cu`, `test_periodic_cube_contact_gpu.py`, `docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md`, `+0` pytest IDs: `61 == 61`):**
  - Retains double-double low words across all three GL node-table columns `(b, w_lag0, w_lag1)` on CPU & GPU (`build_gauss_legendre_nodes_dd`, nullable `h_nodes_lo` / `d_nodes_lo`), refines `[0, u_0]` via a quartic `v`-panel for standard overlapping cubes (`40×40×25 µm` overlapping lag-0 abs error cut `3,850×` to `3.07e-13`; `0.5*W` lag-0 `1.39e-17`) and symmetric `u_img` margin for anisotropic `(5, 20, 100)` (`W = 0.50 µm` `4.86e-13`), keeping unchanged default `40 + 12 = 52` nodes.
  - Adds `short_lag_precision: Literal["double_double", "auto", "fp64"] = "double_double"` symmetrically on CPU & GPU (unchanged default `spec.sha256`), adaptive DD Taylor/CF depths, zero-host-sync per-body Pass-2 DD refinement in `"auto"` mode guarded by `short_abs` & `max(1e-10, 1e-12 * (b_max / W)^2)`, and explicit `!is_finite_d` / `!(x <= lim)` `NaN`-safe loops for instant `-20` fail-closed handling on `offer_device`.
  - Independent audits R1–R4 **`APPROVE`** (`/mnt/workspaces/Cells/periodic-contact-d578-moving-dd-table-20261228-audit/REVIEW.md`): **`4/4` `lean/checks/periodic_short_lag.py` (`510/510`, incl. `--moving 96/96`)**, **`51/51` `lean/checks/periodic_quadrature.py --series`**, and **`14/14` `lean/checks/periodic_cube.py` (`352/352`)** PASS under both `"double_double"` and `"auto"`; live NVIDIA L4 **`61 passed` (`0` warnings)**, `54/54` device-`NaN`/`±Inf` instant `-20`, uncontended `M = 10 × 43` `80 Hz` **`fp64 = 2.127` / `auto = 2.098 s/sim-s`** (`~71–95×` speedup), `ptxas` `0 B` spills across all `11` kernels / `38` func-props (`+0 B` SMEM, `0` NVCC warnings), and strictly `11` exported `nm -D` symbols.
- **Head 2 — `cuda_fused` Stage 5 Wave 3 (`2B.5`): 40 cooperative ring-binding discrete jump channels (`cuda-fused-stage5-wave3-ring-jumps-20261228`, `b50e449fd` → `2693a468a`, `9` files: `kernels/ring_binding_jump.cuh`, `poisson_stream.cuh`, `discrete_jump.cuh`, `swimmer_driver.cu`, `codegen.py`, `hooks.py`, `graph_ir.py`, `engine.py`, `test_cuda_fused_backend.py`, `+0` pytest IDs: `24 == 24`):**
  - Adds `CooperativeRingJumpSpec` (strict non-bool/non-float/range validation) and `kernels/ring_binding_jump.cuh` covering all `N_SHAFTS × 4` cooperative ring-binding pairs (`8 * N_SHAFTS` channels) with offset-cancelling `dsub_rn`/`dadd_rn`/`dmul_rn` `Δell`, Lewis–Shedler thinning (`LOCAL_LIMIT`/`REVERSE_LIMIT`, `ERR 27/28`), `reversible && is_cw && n == 0` zero-rate lock across all `8` ring channels + both `boltzmann_ring_flip` rates in `poisson_stream.cuh`, exact zero-drift `z * q` ring stoichiometry, independent `Phi_ring` study-mode audit, and a `log1p`/Taylor 55 M solvent cancellation fix in `graph_ir.py::fuel_gibbs_batch` (`2.38e-13 pJ -> 3.95e-17 pJ`).
  - Independent audit R1 **`APPROVE`** (`/mnt/workspaces/Cells/cuda-fused-stage5-wave3-ring-jumps-20261228-audit/REVIEW.md`): full 136-sp / 808-ch Hooks A+B+C+D keeps **`+0 B` `WarpSwimSmem` (`8 -> 8 warps/SM`), `+0 B` `__constant__`, `0` NVCC warnings**, and `0/0 B` spills across all `39` baseline/Hook-D kernel variants; zero C ABI signature changes; default-path `0-ULP` parity (`14/14` arrays) & bit-identical `FusedGraphIR.sha256`; live NVIDIA L4 **`24/24` PASS (`0` warnings)**, **`12/12` Lean checks PASS**, `1,724` jumps / `7,364` thinning offers `CPU == thread == warp` exact parity, live 136-sp / 808-ch study audit `max_world_pJ = 1.205e-16, copy_err = 0`, and all planted faults fail closed.
- **Head 3 — `mass_action._flux_from_logs` exact equilibrium `@jax.custom_jvp` AD (`mass-action-eq-ad-20261228`, `170591759` → `b06072555`, `2` files: `src/cells/laws/reactions/mass_action.py`, `tests/unit/test_species_reactions_halfstep.py`, `+0` pytest IDs: `24 == 24`):**
  - Implements exact analytic `@jax.custom_jvp` for `_flux_from_logs_jax` (matching `IdealFluxDerivative.signed_tangent` for 1st- and 2nd-order `jacfwd`/`jacrev`/`jax.hessian` at equilibrium with double-`where` masked-lane guards and zero-stoichiometry guards in `reversible_flux`/`reversible_flux_entries`) while keeping forward primals `0-ULP` bitwise identical on NumPy & JAX.
  - Independent audit R1 **`APPROVE`** (`/mnt/workspaces/Cells/mass-action-eq-ad-20261228-audit/REVIEW.md`): **`lean/checks/ideal_reaction_limits.py` `5/5` sections PASS** (`scale 6/6`, `tangent 3/3`, `heat 2/2`, `flux 9/9`, **`columns 36/36`**), `27/27` 1st-/2nd-order AD regimes, `18/18` masked invalid patterns (`0` leaks), `18/18` `0-ULP` primal parity, cold `test_species_reactions_halfstep.py` **`24 passed in 80.16 s`** (`0` warnings), zero `crossrev` impact.
- **Full `src/` Three-Head Landing Gate (`/mnt/workspaces/Cells/stack-d580-clean-sweep-20261228/out`):**
  - Passed **`done = 0`** in `36m 20s` on Lane A (`0–3, 16–19`, `PRELOCK_CPU=23`, D321 Step 2 shared CPU cache): `prelock` `596 s` (`12583 == 12583` IDs, `ruff` `0` issues), `crossrev` **`11/11` identical** (`169 s`), Tiers 1+2 **`537/537` (`0` changed, `1243 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `171 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.

## D581: Lean coupled reaction-relaxation proofs, D577 CPU JAX derivative replays & binding-study register (`24423b08b` → `ccdba269e`) landed

2026-12-28.

- **Lean proofs, checks & D577 coupled-reaction replay record (`lean-reaction-relaxation-20261228`, `24423b08b5ea` → `ccdba269e593`, `4` commits, `13` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `23` verified theorems across `CellsProofs/Chemistry/ReactionRelaxation.lean` and `RelaxationReadout.lean`, confirms all `8/8` coupled D577 operator checks on CPU JAX (`512` derivative entries verified within `5.56 × 10⁻¹⁷` against exact arithmetic), adds `lean/checks/data/reaction_relaxation.json`, updates `lean/checks/ideal_reaction_limits.py`, `lean/claims/reaction-equilibrium-spectral-bound.md`, `lean/WET_LAB_EVIDENCE.md`, `lean/README.md`, `lean/COVERAGE.md`, `lean/PROGRESS.md`, and replay docs (`215` proved claims, `75/75` laws, `40/40` operators; all `360` earlier comparisons preserved).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-reaction-relaxation-20261228/qualification`):**
  - Exact-tip `lean-ready.sh` reconfirmed against D580 `origin/main` (`8835c7d7e`): **`GO`** (`gate done = 0` on `24423b08b5ea`, `275/275` selected files with `0` changed outcomes on physical cores `8–11` under the Lane B lock in `1065 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `13` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `4` commits and messages).

## D582: Lean D580 periodic-contact & ideal-flux replays, paired table reader and two-threshold proof (`e836792bf` → `73ea27d3f`) landed

2026-12-28.

- **Lean proofs, checks & D580 replay record (`lean-d580-replay-20261228`, `e836792bf18b` superseding `536d4ec22` → `73ea27d3facb`, `6` commits, `12` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Integrates the held paired-word periodic-contact table reader and term-by-term two-threshold proof in `lean/CellsProofs/Tissue/PeriodicQuadrature.lean` (`536d4ec22`), updates `lean/checks/periodic_quadrature.py` and `lean/checks/periodic_short_lag.py`, and records published D580 (`b06072555`) CPU replays while preserving all `361` earlier records and adding `4` D580 comparisons across `lean/claims.json`, `lean/claims/{ideal-flux-sensitivity,periodic-cube-response,reaction-equilibrium-spectral-bound}.md`, `lean/COVERAGE.md`, `lean/PROGRESS.md`, `lean/README.md`, `lean/docs/CPU_REPLAYS.md`, and `lean/docs/EXAMPLES.md`.
  - D580 replay outcomes: default CPU periodic contact **`534/534`** (resolving all `6` false refusals), both cutoff bounds **`51/51`**, quartic panel **`4/4`** configurations, and CPU JAX reactions **`64/64`** (`36/36` four-input cases and `9/9` unit slopes); GPU and optional precision modes remained outside this replay. Formal catalogue stands at **`215` proved claims (`207` numerically checked, `4` failed, `4` open)** covering **`75/75` laws** and **`40/40` operators**.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d580-replay-20261228/qualification`):**
  - Exact-tip `lean-ready.sh` reconfirmed against `origin/main` (`57473c111`, Viewer Head 32): **`GO`** (`gate done = 0` on `e836792bf18b`, `275/275` selected files — `268` run, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `1232 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `12` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `6` commits and messages).

## D583: Lean cooperative-ring inventory & heat proofs/replays and signed binding feasibility diagnostics (`b47da0017` → `b12046321`) landed

2026-12-28.

- **Lean proofs, checks & replays (`lean-cooperative-ring-20261228`, `b47da00176cf` → `b12046321388`, `6` commits, `16` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `20` verified theorems across `lean/CellsProofs/Transport/CooperativeRing.lean` and `lean/CellsProofs/Chemistry/BindingFeasibility.lean`, plus `lean/checks/cooperative_ring.py`, `lean/checks/data/cooperative_ring.json`, updated `lean/checks/binding_feasibility.py`, and new claim documents `lean/claims/cooperative-ring-inventory.md` and `lean/claims/cooperative-ring-heat.md` alongside register/coverage/doc updates (`217` proved claims: `209` numerically passed, `4` failed, `4` open; all `365` earlier comparison records intact).
  - **Cooperative ring CPU replay:** passes all `40` channels, `100,800` directed rates, and `41,630` reversible pairs (both paths restore site counts and consume one ligand and one water; net cooperative heat `0`, total heat `2.37113 kBT`; no GPU or wet-lab heat claim).
  - **Two `rapid_binding` diagnostics logged for `main` follow-up:** (1) signed direct-kernel release guard gave `21/108` wrong verdicts in NumPy and `16/108` in compiled CPU JAX on exact zero-sum boundary permutations (`H = -1.7 mM`, binder totals `(0.5, 0.6, 0.6)`), plus `11–42×` high free `H` on `45` admitted tiny margins (signed starts are outside the tissue reader); (2) trace positive `H = volume * 2^-52 mM` (`< 2e-7` molecule equivalents, outside register; ordinary / `1e-12 mM` / 1- and 10-molecule controls pass) produced `8` setup refusals on `S1`/`S5` where a two-form `log1p` calculation matched all `80` high-precision line-search decisions.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-cooperative-ring-20261228/qualification`):**
  - Exact-tip `lean-ready.sh` verified against D582 `origin/main` (`0815fdf1b`): **`GO`** (`gate done = 0` on `b47da00176cf`, `275/275` selected files — `268` run, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `1923 s`, `jax_cache_entries: 0`, empty patch, clean trial merge, `16` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `6` commits and messages).

## D584: Periodic-contact CPU DD speedup, narrow-gap quadrature & checkpoint precision (`71164da2e` → `7864ed50e`) and `cuda_fused` motor-init decoupling, cooperative accounting, empty-ring & rank-2 calibration fixes (`a481165e` → `22d72494c`) landed

2026-12-29.

- **Head 1 — Periodic cube-contact `0-ULP` CPU DD speedup, narrow-gap smooth quadrature & checkpoint precision alignment (`periodic-contact-d584-gap-checkpoint-20261228`, `d6846ad82` + `71164da2e` → `7864ed50e`, `3` files: `src/cells/execution/cuda_fused/periodic_contact.py`, `tests/unit/test_periodic_cube_contact_gpu.py`, `docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md`, `+0` pytest IDs: `61 == 61`):**
  - Implements a `0-ULP` CPU double-double speedup (nested Taylor/CF loops, bounded `@lru_cache(64)` immutable geometry cache, stationary `d = (0, 0, 0)` fast path, and `math.fma` matching C++17 `std::fma`), cutting single-core CPU `test_periodic_cube_contact_gpu.py` from `176.6–269.7 s` to `36.7–45.1 s`.
  - Replaces narrow-gap split tables for `W <= min(L)/2` with unsplit smooth 44-digit `Decimal` `sinh` (`20 <= n_in < 60`) / `cosh-1` (`n_in >= 60`) double-double Gauss–Legendre maps (removing the `n0 <= 12` cap while keeping `0-ULP` wide-cube and geometry-free invariance and `< 1e-12` extreme focal `b_max/W > 60` self-contact): reduces `W = 0.5 µm, d = 0.525 µm` `(40, 12)` error `136,000×` (`1.343e-6 → 9.86e-12`), `(80, 24)` to `2.55e-15`, overlapping-cube error `20×` to `1.48e-14`, and `W = 0.01 µm` `(80, 24)` to `<= 1.63e-13`; exposes `O(1)` `estimated_short_lag_quadrature_tol` excluded from `to_dict()` / `sha256`.
  - Aligns effective `short_lag_precision` in `self._spec` via `dataclasses.replace` on CPU & GPU constructor overrides (preserving default `"double_double"` `spec.sha256`), persists `"short_lag_precision"` in `export_state()`, and enforces fail-closed `import_state(..., allow_precision_change=False)`.
  - Independent audit R1 **`APPROVE`**: live NVIDIA L4 **`61 passed` (`0` warnings)** with untouched `.cu`, `913/913` Lean periodic-contact checks PASS, and independent Lean replay on `71164da2e` passing **`70/70` gap cases** and **`21/21` restart cases**.
- **Head 2 — `cuda_fused` `CooperativeRingJumpSpec` re-export, decoupled `initial_motor_states`, policy-unified cooperative motor accounting, empty-ring `NaN` guard & rank-2 calibration expansion (`cuda-fused-d583-motor-init-export-20261228`, `50528f6ce` + `85471dfa` + `a481165e` → `22d72494c`, `10` files: `src/cells/execution/cuda_fused/{__init__,codegen,engine,graph_ir,hooks,session}.py`, `kernels/{common.cuh,poisson_stream.cuh,swimmer_driver.cu}`, `tests/unit/test_cuda_fused_backend.py`, `+0` pytest IDs: `24 == 24`):**
  - Re-exports `CooperativeRingJumpSpec` from `cells.execution.cuda_fused` and adds optional `initial_motor_states` (`[N_SHAFTS]` or `[B, N_SHAFTS]`, default `None`) decoupling `d0` from `s0` across `run_trajectories`, `open_session`, `FusedCudaSession`, `MultiGpuFusedEngine` (including the single-group fast path), `CellsCfWave2bArgs` (trailing field, `176 B`, backward-compatible C ABI), and `k_init_cells`.
  - Unifies cooperative motor energy accounting and policy guards across host, device, and audit: enforces `extract_uncoupled_coop_direction_dL` in `verify()`/`codegen`/`audit_batch`, adds `policies` kwarg to `audit_batch`/`verify_planted_fault` (accepting valid `+ln(2)` mark heat and rejecting erased `0/0` heat), unifies `(COUPLE_DIR_LOG != 0) && is_ring_pol` across `poisson_stream.cuh`, `swimmer_driver.cu`, and `hooks.py` (`0.000000 kBT` closed 4-step cycle under both `REVERSIBLE_MARK_SWITCH` and `CLOSED_LOOP`), and fails closed on non-ring policies paired with coupled `boltzmann_ring_flip` or `CooperativeRingJumpSpec` (host & C ABI `-1`).
  - Fixes empty-ring division-by-zero in `common.cuh::compute_proposals` (defining `0.0` at zero sites, enforcing finiteness `err_code = 21` before committing `db.aux[b] = aux` in `k_init_cells` and in `issue_command_device`), and adds rank-2 per-cell initial-state slicing/expansion across all `6` initial-state kwargs in single- and multi-GPU `calibrate_chebyshev_tables`.
  - Independent audit R2 **`APPROVE`** (`/mnt/workspaces/Cells/cuda-fused-d583-motor-init-export-20261228-audit/REVIEW.md`): live NVIDIA L4 **`24/24` + targeted audit probes PASS**, `0` NVCC warnings, `+0 B` `WarpSwimSmem` & `__constant__`, `0/0 B` spills on baseline/Hook-D kernels, bit-identical `FusedGraphIR.sha256`, and `13/13` Lean checks PASS.
- **Full `src/` Two-Head Auto-Restack Gate (`/mnt/workspaces/Cells/stack-d584-clean-sweep-20261229/out/restack`):**
  - Passed **`done = 0`** in `32m 38s` on Lane A (`0–3, 16–19`, `PRELOCK_CPU=12`, D321 Step 2 shared CPU cache): `prelock` `222 s` (`ruff` `0` issues, `12583 == 12583` IDs, `9/9` prelock files), `crossrev` **`11/11` identical** (`240 s`), Tiers 1+2 **`537/537` (`528` ran, `9` reused, `0` changed, `1299 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `197 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.
  - The initial 3-head stack gate held Head 3 (`reactions-binding-d584-integrated-20261229`, `e7b6245ba`) via auto-restack after 3 overnight load timeouts (which Lean confirmed passed in isolation) and Lean's trial diagnostics on `divided_potential.py` and `binding_reference.py --joint`; Head 3 is retained for follow-up refinement in D586.

## D585: Lean divided-potential, flux-curvature, binding-release-bounds & periodic-gap proofs and D583 replays (`c10d14f3c` → `e92220089`) landed

2026-12-29.

- **Lean proofs, checks & D583 replay record (`lean-divided-potential-20261229`, `c10d14f3c073` including `3f3039951` and `c6218aa14` → `e92220089`, `13` commits, `23` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `46` verified theorems across `lean/CellsProofs/Chemistry/{BindingDirections,BindingReference,BindingReleaseBounds,DividedPotential,FluxCurvature}.lean` and `BindingFeasibility.lean`, `4` new claim documents (`binding-reference-shift.md`, `binding-shared-release.md`, `divided-potential.md`, `ideal-flux-curvature.md`), `4` CPU verification drivers (`lean/checks/{binding_reference,divided_potential,flux_curvature,periodic_gap}.py`), and `5` D583 comparisons alongside register/coverage/doc updates.
  - Formal catalogue now stands at **`221` proved claims**, **`1,524` distinct theorems**, **`75/75` laws**, and **`40/40` operators** (`208` numerically checked, `9` failed, `4` open; all `367` earlier records and wet-lab dispositions intact).
  - Records D583 baseline diagnostics and trial findings on held D584 Head 3 (`e7b6245ba`) that guide D586 refinement: `divided_potential.py` fixed-increment slope scaling under DAZ/FTZ and curvature/near-empty-withdrawal behavior in `species_reactions.py`, plus `binding_reference.py --joint` common-denominator clearing and unbound-binder shared-balance checks in `rapid_binding.py`.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-divided-potential-20261229/qualification-retry2`):**
  - Exact-tip `lean-ready.sh` reconfirmed against D584 `origin/main` (`d72844acb`): **`GO`** (`gate done = 0` on `c10d14f3c073`, `61/61` automatically selected files after the `20261229` D583 nightly refreshed the scope map — `54` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `998 s` (`prelock` `173 s` + `tiers` `825 s`), `jax_cache_entries: 0`, empty patch, clean trial merge, `23` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `13` commits and messages).

## D586: Lean D585 periodic-gap closure, binding-budget & tube-readout proofs and replays (`fec56a247` → `5d598dd91`) landed

2026-12-29.

- **Lean proofs, checks & D585 replay record (`lean-d585-contact-tubes-20261229`, `fec56a24765a` → `5d598dd91`, `9` commits, `22` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `15` verified theorems within `221` proved claims across `lean/CellsProofs/Chemistry/BindingReleaseBounds.lean`, `lean/CellsProofs/Tissue/TubeReadout.lean`, and `lean/CellsProofs/Tissue/TubeTransport.lean`, plus `lean/checks/binding_budget.py`, `lean/checks/data/tube_observations.json`, updated `lean/checks/tube_network.py`, and claim/coverage/doc updates (`239` audited doc files; all `372` earlier comparisons retain their original revisions).
  - **Published D585 CPU replay closes the periodic gap comparison** (`66/66` coefficients, `4/4` offers including `0.025 µm` gap, `21/21` restart/precision, `538/538` earlier contact rows, `51/51` two-word error bounds, `13/13` cooperative-ring commands), reducing numerical failures from `9` to `8`; registers independent shared-release concentration bounds alongside the D585 shared-release failure and notes the four tube host comparisons remain open until FR-67 lands (`852/852` on development host `a21306798`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d585-contact-tubes-20261229/qualification`):**
  - Exact-tip `lean-ready.sh` verified against `origin/main` (`ecc4c687d`, Viewer Head 33): **`GO`** (`gate done = 0` on `fec56a24765a` against D585 `3c8e93528`, `113/113` selected files — `106` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `825 s` (`prelock` `151 s` + `tiers` `674 s`), `jax_cache_entries: 0`, empty patch, clean trial merge, `22` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `9` commits and messages).

## D587: Lean field-depletion, increment-sensitivity & tube-annular-mean proofs and D586 replays (`96f535418` → `559fd45b6`) landed

2026-12-29.

- **Lean proofs, checks & D586 replay record (`lean-d586-field-depletion-20261229`, `96f5354182dd` → `559fd45b6`, `6` commits, `21` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `26` compiled & axiom-checked theorems across `lean/CellsProofs/Chemistry/IncrementSensitivity.lean`, `lean/CellsProofs/Tissue/FieldDepletion.lean`, and `lean/CellsProofs/Tissue/TubeTransport.lean`, plus `lean/checks/field_depletion.py`, `lean/checks/data/continuum_field_release.json`, `--increment` mode in `lean/checks/divided_potential.py`, and updated `lean/checks/tube_network.py`, `tube_observations.json`, claims, coverage, and docs (`221` proved claims, `75/75` laws, `40/40` operators; `209` checked, `8` failed, `4` open; all `375` earlier records preserved).
  - **Two engine follow-up findings logged from D586 replays:** (1) FR-84 `continuum_grid.py` compiled CPU JAX scatter order differs from NumPy on `16/80` rows (`4` acceptance flips on sub-molecule endpoints; `field_depletion.py` & `--trajectory 4`), recoverable in reduced expression by isolating scatter with `jax.lax.optimization_barrier` before adding stock; (2) `divided_potential.py --increment` signed-change slope/curvature order reversals near the `1e-6` / `1e-2` polynomial cutovers in `species_reactions.py`, recoverable for `|x| <= 1/8` via degree-18 Horner series (`< 8e-18` truncation before scaling).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d586-field-depletion-20261229/qualification-v2`):**
  - Exact-tip `lean-ready.sh` verified against D586 `origin/main` (`8a1c1eb21`): **`GO`** (`gate done = 0` on `96f5354182dd`, `113/113` selected files — `106` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `1197 s` (`prelock` `225 s` + `tiers` `972 s`), `jax_cache_entries: 0`, empty patch, clean trial merge, `21` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `6` commits and messages).

## D588: Lean increment-series, port-returns & finite-bath-readout proofs and D587 replays (`f268885b1` → `e68ca252e`) landed

2026-12-29.

- **Lean proofs, checks & D587 replay record (`lean-d587-remainders-20261229`, `f268885b1ccf` → `e68ca252e`, `5` commits, `19` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `25` verified & axiom-checked theorems across `lean/CellsProofs/Chemistry/{IncrementSensitivity,IncrementSeries}.lean`, `lean/CellsProofs/Tissue/PortReturns.lean`, and `lean/CellsProofs/Transport/FiniteBathReadout.lean`, plus `lean/checks/data/caffeine_transfer.json`, `lean/checks/neutral_permeation.py`, updated `lean/checks/{divided_potential,field_depletion}.py`, and claim/coverage/doc updates (`3` existing claims retain their D587 numerical status; caffeine pair checks transfer direction only).
  - Lean also independently verified our queued D589 engine heads prior to landing: `19a765119` (`src/` identical to `3093030e8`) passed `80/80` `field_depletion.py` kernel cases and `9/9` passive histories; `abebf5f23` passed all `5/5` CPU checks (`1,040/1,040` derivatives, `32/32` separated intervals, `--increment` `23/23` rows and `22/22` orders, and the zero-change splice Hessian check returning `-1` within rounding vs `+0.5` on D587).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d587-remainders-20261229/qualification`):**
  - Exact-tip `lean-ready.sh` verified against D587 `origin/main` (`ce90af691`): **`GO`** (`gate done = 0` on `f268885b1ccf`, `113/113` selected files — `106` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `1046 s` (`prelock` `127 s` + `tiers` `919 s`), `jax_cache_entries: 0`, empty patch, clean trial merge, `19` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `5` commits and messages).

## D589: Higher-order JAX AD & common log-shift stability in `mass_action.py` and `species_reactions.py`, `divided_potential` DAZ/FTZ slopes, 4-mode curvature, near-empty withdrawal & degree-18 Horner `--increment` accuracy (`abebf5f23` → `18f63144f`) landed

2026-12-29.

- **Scope (`ad-d584-second-order-shift-20261228`, `abebf5f2307a` → `18f63144fc16`, `4` files: `src/cells/laws/reactions/mass_action.py`, `src/cells/operators/species_reactions.py`, `tests/unit/test_species_reactions_refusals.py`, `tests/unit/test_species_reactions_against_references.py`, `+0` pytest IDs: `12583 == 12583`):**
  - Restores exact 2nd-order JAX AD (`jacfwd`/`jacrev`/`hessian`) on `mass_action._flux_from_logs` (dense & sparse equilibrium curvature `= 2`) and fixes common log-activity shift cancellation at extreme scales (`10^20`, slope `= 1`), plus recursive `@jax.custom_jvp` across subnormal-safe helpers in `species_reactions.py` restoring squared recorded consumption curvature (`D582 #4a/#4b/#4c`).
  - Fixes `divided_potential(..., subnormal_safe=True)` across all 4 AD modes (`ff/fr/rf/rr`) via bit-level DAZ/FTZ-immune normalization (`_norm_mant_exp_jax`), 5-step `±512` power-of-two scaling (`_scale_mul_pow2_5step_jax`, `mant` at step 5), `rt`-free `_dp_slopes_norm_jax(n, dn)` + primal-only `_norm_rt_linear_jax`/`_trilinear_pow2_jax`/`_inv_vol_norm_jax`/`_log_vol_scaled_jax` (zero `NaN` leaks on subnormal `vol = 2^-1050` valid & masked lanes), Sterbenz near-empty withdrawal branch (`dn < -0.5 * n`), and degree-18 Horner evaluation on `|x| <= 0.125` for `--increment` slopes, curvatures, and strict monotonicity orders while preserving normal-range `0-ULP` forward primal parity.
  - Relocates standalone regressions into Tier-1 `test_species_reactions_refusals.py` and `test_species_reactions_against_references.py` (restoring `test_species_reactions_halfstep.py` and `test_species_reactions.py` to `0` diff vs `97eba0c05`), keeping `~100 s` cold single-core headroom below the `300 s` cap.
- **Independent audits & Lean verification:**
  - Independent Audit Round 3 **`APPROVE`** (`0` blockers; all **8/8** Lean CPU checks PASS: `divided_potential.py` `13/13`, `--curvature` `10/10`, `--increment` `23/23` rows & `22/22` adjacent orders, `flux_curvature.py` `24/24` Hessians & `9/9` forward shifts, `ideal_reaction_limits.py` `6/6`, `collective_activity.py`, `quad_fold.py --formation` `34/34` & `--trajectory` `20/20`; `±0.125 ± 1 ULP` max rel err `1.97e-14`; `36/36` `species_reactions_crossrev` byte-identical). Lean independently confirmed `9/9` commands PASS on trial `18f63144f` (`208/208` Hessian directions, splice `-1` within rounding).
- **Full `src/` Gate (`/mnt/workspaces/Cells/stack-d589-clean-sweep-20261229/out/restack/restack`):**
  - Passed **`done = 0`** in `34m 40s` on Lane A (`0–3, 16–19`, `PRELOCK_CPU=12`, D321 Step 2 shared CPU cache): `prelock` `281 s` (`ruff` `0` issues, `12583 == 12583` IDs, `9/9` prelock files), `crossrev` **`11/11` identical** (`110 s`), Tiers 1+2 **`537/537` (`528` ran, `9` reused, `0` changed, `1411 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `278 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.
  - Audited Heads `ab11631e5` (`rapid_binding.py`) and `3093030e8` (`continuum_grid.py`) — dropped only by transient VM-load `300 s` timeouts during the earlier stack pass (`0` test failures) — are queued next as a clean 2-head D590 stack.

## D590: Lean D589 derivative-failure closures, joint-potential, shift-resolution, debit-pairing & rounded-returns proofs and replays (`dedfde46c` → `57bebcad4`) landed

2026-12-29.

- **Lean proofs, checks & D589 replay record (`lean-d589-signed-20261229`, `dedfde46cb3e` including `0ddfd3fb3` and `06f98aba3` → `57bebcad4`, `13` commits, `21` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `33` verified & axiom-checked proofs across `lean/CellsProofs/Chemistry/{IncrementSensitivity,JointPotential,ShiftResolution}.lean` and `lean/CellsProofs/Tissue/{DebitPairing,RoundedReturns}.lean`, updates `lean/checks/{divided_potential,field_depletion,flux_curvature}.py`, refreshes the two moved declaration line links in `lean/registry.json`, and updates claims, coverage, and replay docs.
  - **Closes two D589 derivative failures** in the published Lean register from the D589 (`5be84c2a9`) CPU replay (`9/9` reports passing byte-for-byte: `208/208` joint curvature directions, `24/24` flux Hessians, `9/9` forward shifts, `9/9` & `36/36` standalone controls), while distinguishing rounded-debit parity from exact voxel stock recovery and logging signed-binding follow-ups for D591 (`> 256` primitive integer ray directions and centered PSD covariance for `rapid_binding.py`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d589-signed-20261229/qualification`):**
  - Exact-tip `lean-ready.sh` verified against D589 `origin/main` (`5be84c2a9`): **`GO`** (`gate done = 0` on `dedfde46cb3e`, `275/275` selected files — `268` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `2492 s` (`prelock` `479 s` + `tiers` `2013 s`), `jax_cache_entries: 0`, empty patch, clean trial merge, `21` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `13` commits and messages).

## D591: Lean signed-binding curvature, projection, pivot, scale, margin & demand proofs and D589 replays (`16ee0e6eb` → `91db66290`) landed

2026-12-29.

- **Lean proofs, checks & D589 replay record (`lean-binding-demand-20261229`, `16ee0e6ebaa2` including `e11f30809` and `313cad173` → `91db66290`, `29` commits, `27` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `81` new verified theorems across `lean/CellsProofs/Chemistry/{BindingCurvature,BindingDemand,BindingMargin,BindingMultiplicity,BindingPivot,BindingProjection,BindingResolution,BindingScale}.lean`, `6` new CPU verification drivers (`lean/checks/binding_{demand,margin,pivot,projection,resolution,scale}.py`), updated `lean/checks/{binding_reference,binding_response}.py`, and `10` new comparisons across claims, coverage, and replay docs (all four previous commands retain byte-identical outputs; live registry and link audit pass).
  - Formally characterizes signed direct-kernel binding curvature, primitive integer ray projections, normalized margin ordering (`binding_margin.py` `80/80` on D589), and demand-selected basis pivoting (`argmax(-t_i / (T k_i))`, bounding relative quadratic response error `<= 1.09e-14`), keeping the D589 response failure open pending D592 landing and published replay.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-binding-demand-20261229/qualification`):**
  - Exact-tip `lean-ready.sh` verified against D590 `origin/main` (`b36ac02a1`): **`GO`** (`gate done = 0` on `16ee0e6ebaa2`, `275/275` selected files — `268` ran, `7` reused, `0` changed outcomes, all `222` cycle tests passed — on physical cores `8–11` under the Lane B lock in `1863 s` (`prelock` `139 s` + `tiers` `1724 s`), `jax_cache_entries: 0`, empty patch, clean trial merge, `27` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `29` commits and messages).

## D592: Signed `rapid_binding` release-guard order invariance (margins & decisions), positive trace `log1p` stability, continued-fraction primitive ray recovery, Sylvester `LDL^T` PSD covariance gating & `fori_loop` hoisting (`a2549431f` → `de92d450c`) landed

2026-12-30.

- **Scope (`rapid-binding-d584-signed-trace-20261228`, `a2549431fbf4` → `de92d450c50a`, `2` files: `src/cells/laws/reactions/rapid_binding.py`, `tests/unit/test_rapid_binding_kernel.py`, `+0` pytest IDs: `12583 == 12583`):**
  - Fixes signed `rapid_binding` release-guard permutation sensitivity on margins and acceptance decisions (`216/216` order-invariant margins & decisions across `(0.5, 0.6, 0.6)` permutations; compiled CPU JAX exhibits a `1 ULP` `log H` difference on one permutation within root tolerance, so the order-invariance claim is explicitly scoped to margins and decisions), tiny-margin cancellation, and positive trace `log1p` stability.
  - Replaces the fixed `_VERTEX_DENOM_CAP = 256` with vectorized continued-fraction primitive integer ray recovery (`_CF_STEPS = 34`, `_CF_MAX_Q = 2^20`, `_EXACT_INT_CAP = 2^44`, with host early-exit `break`), adds ray-adapted Newton & projected shared-balance checks (`BindingReleaseBounds`), adds exact Sylvester `LDL^T` PSD covariance gating (`_cov_ldl_unsafe`) plus shifted `_log_partition` gating (`|sum(p_exp) - 1| > 8*eps`) preserving `0-ULP` ordinary `S1`–`S7` & `5/5` `stage_read` parity vs `97eba0c05`, adds a Gill-Murray pivot floor, and hoists `fori_loop` setup out of loop bodies (`0` loop-body `optimization_barrier`s).
- **Independent audit & Lean trial verification:**
  - Independent Audit Round 3 **`APPROVE`** (`0` blockers; cold single-core `test_rapid_binding_kernel.py` `91 passed` in `56.1–61.2 s`; `0-ULP` ordinary `S1`–`S7` and `5/5` `stage_read` parity).
  - Lean independently verified `de92d450c` across all `18` binding reports byte-for-byte (`orders` `216/216` margins & decisions, `reference` `11/11` signed & `16/16` positive, `rays` `30/30` incl. two below-range refusals, `budget` `8` certified + `14` refusals, `margin` `80/80`, `curvature` `15/21` positive / `6` zero / `0` negative with strict `(7, 9, 11)` entry-tolerance test retained, `projection`, `demand`, `pivot`, `scale`, `resolution`). Two non-blocking items remain open as separate follow-ups: the strict `(7, 9, 11)` curvature entry-tolerance test and Lean's newly reported `65`-form binder refusal (`lean/checks/binding_ladder.py`) in the undamped small-step Newton override.
- **Full `src/` Gate (`/mnt/workspaces/Cells/stack-d592-binding-field-20261229/out/restack`):**
  - Passed **`done = 0`** on Lane A (`0–3, 16–19`, `PRELOCK_CPU=12`, D321 Step 2 shared CPU cache): `prelock` `190 s` (`12583 == 12583` IDs, `8/8` prelock files), `crossrev` **`11/11` identical** (`183 s`), Tiers 1+2 **`537/537` (`529` ran, `8` reused, `0` changed, `1293 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `167 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.
  - Audited Head 2 (`continuum-grid-d588-scatter-barrier-20261229` @ `3093030e8539`) — dropped from the initial 2-head pass only by a transient `300.81 s` timeout on `test_exchangeable_labels_cycles.py` (`0` test failures; independently confirmed cold-passing in `170.62 s` with `0` calls to either changed scatter helper) — is queued next for a clean standalone gate after Lean D593.

## D593: Lean binding trial/Armijo/start and tube certificate/decay/observed proofs and D591 replays (`1919a954a` → `9d2deaf6c`) landed

2026-12-30.

- **Lean proofs, checks & D591 replay record (`lean-binding-trials-tubes-20261229`, `1919a954ac49` → `9d2deaf6c`, `6` commits, `25` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `33` verified & axiom-checked theorems across `lean/CellsProofs/Chemistry/{BindingArmijo,BindingStart,BindingTrial}.lean` and `lean/CellsProofs/Tissue/{TubeCertificate,TubeDecay,TubeObserved}.lean`, plus `3` new CPU check drivers (`lean/checks/{binding_ladder,binding_trial,tube_bench}.py`), updated `lean/checks/data/tube_observations.json`, and updated claims, coverage, wet-lab evidence, and replay docs (`221` proved claims, `404` comparisons, `0` broken links; law and operator counts stay `75` and `40`).
  - Records D591 binding refusal findings (`binding_ladder.py`: `65`-form binder oscillation in the undamped small-step Newton override; sufficient descent condition proved in `BindingArmijo.lean` requiring per-binder span `<= 1` across present forms with response quadratic `<= 1.25 * (-slope)`) and tube pressure-residual, midpoint-decay, and phase-exchange bounds from observed volumes.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-binding-trials-tubes-20261229/qualification`):**
  - Re-verified exact-tip `lean-ready.sh` against D592 `origin/main` (`c6941ec63`): **`GO`** (`gate done = 0` on `1919a954ac49`, `275/275` selected files — `268` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `1752 s` (`prelock` `168 s` + `tiers` `1584 s`), `ruff` `0` issues, `jax_cache_entries: 0`, empty patch, clean trial merge, `25` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `6` commits and messages).

## D594: FR-84 zero-buffer scatter-add `optimization_barrier` isolation in `continuum_grid.py` (`3093030e8` → `cdc778a13`) landed

2026-12-30.

- **Scope (`continuum-grid-d588-scatter-barrier-20261229`, `3093030e8539` → `cdc778a13cb2`, `2` files: `src/cells/numerics/continuum_grid.py` (`+10/-2`), `tests/unit/test_field_solver_composite.py` (`+97/-0`), `+0` pytest IDs: `12583 == 12583`):**
  - Wraps the zero-buffer scatter outputs in `_canonical_scatter_add_1d` and `_canonical_scatter_add_batched` behind `jax.lax.optimization_barrier(out)` so XLA `AlgebraicSimplifier` cannot fuse `stock + delta_total` into stock-first scatter-add, closing the D586/D587 compiled-CPU-JAX vs NumPy scatter-order discrepancy on FR-84 sub-molecule port returns (`16/80` rows, `4` acceptance flips).
  - Places the compiled-JAX vs NumPy permutation & zero-buffer regression inside non-parametrized Tier-1 `tests/unit/test_field_solver_composite.py` (`34 passed in 38.88 s` cold single-core; `0` diff on `tests/unit/test_species_exchange.py`).
  - Explicitly distinguishes this rounded zero-buffer sequential-posting parity (`80/80` 2/4-port, `80/80` 8-port, `24/24` pairing) from exact two-word remaining-stock recovery (`SplitReturns.lean`), which remains a separate open follow-up.
- **Independent audit & Lean verification:**
  - Independent Audit Round 2 **`APPROVE`** (`0` blockers; all `13` HLO contexts zero-buffer isolated, `344/344` sub-molecule permutations match NumPy == compiled CPU JAX).
  - Lean independently verified `80/80` 2/4-port kernels, `80/80` 8-port debits, `24/24` pairing cases, and `9/9` passive histories against the sequential zero-buffer rule.
- **Full `src/` Gate (`/mnt/workspaces/Cells/stack-d594-continuum-grid-20261230/out`):**
  - Passed **`done = 0`** on Lane A (`0–3, 16–19`, `PRELOCK_CPU=12`, D321 Step 2 shared CPU cache): `prelock` `210 s` (`ruff` `0` issues, `12583 == 12583` IDs, `8/8` prelock files), `crossrev` **`11/11` identical** (`168 s`), Tiers 1+2 **`537/537` (`529` ran, `8` reused, `0` changed, `1257 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `174 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.

## D595: Lean binding guard/anchor/contrast and split-endpoint return proofs and controls (`42b01aea0` → `cbb96ff85`) landed

2026-12-30.

- **Lean proofs, checks & D591 controls (`lean-endpoint-returns-20261230`, `42b01aea07f0` including `8497d07d2` over D593 `1919a954a` → `cbb96ff85`, `7` commits, `17` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `25` verified & axiom-checked theorems (`11` in `8497d07d2` + `14` in `42b01aea0`) across `lean/CellsProofs/Chemistry/{BindingAnchor,BindingContrast,BindingGuard}.lean` and `lean/CellsProofs/Tissue/SplitReturns.lean`, plus `lean/checks/{binding_contrast,binding_guard}.py`, `--split` mode in `lean/checks/field_depletion.py`, and updated claims, coverage, and docs (preserving the original D591 failure verdicts; all `75` law and `40` operator IDs match; `0` broken links).
  - Formally specifies the three engine follow-up mechanisms: (1) keeping the small-step Newton shortcut only when `max |d_i| <= 1/4` and each binder's physical log-weight shift span is `<= 1` after the basis transform (`BindingGuard.lean`); (2) preserving product rounding errors through anchor subtraction for the mixed `(Y, Z)` binding response (`BindingContrast.lean`) and projecting counts before variance (`BindingAnchor.lean`); and (3) one-voxel withdrawal-first `pair_add` posting of `TwoSum(endpoint, -staged_share)` (`SplitReturns.lean`, noting spatial scattering and heat remain open).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-endpoint-returns-20261230/qualification`):**
  - Re-verified exact-tip `lean-ready.sh` against D594 `origin/main` (`850af0d0b`): **`GO`** (`gate done = 0` on `42b01aea07f0`, `275/275` selected files — `268` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `1178 s` (`prelock` `106 s` + `tiers` `1072 s`), `ruff` `0` issues, `jax_cache_entries: 0`, empty patch, clean trial merge, `17` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `7` commits and messages).

## D596: Fail-closed decoupled motor audit and `DirectionTapeBundle.initial_motor_states` preservation in `cuda_fused/` (`2dab4ec07` → `068b3f8d8`) landed

2026-12-30.

- **Scope (`cuda-fused-d595-audit-replay-20261230`, `2dab4ec071b8` → `068b3f8d8009`, `5` files: `src/cells/execution/cuda_fused/{graph_ir,hooks,engine,session}.py`, `tests/unit/test_cuda_fused_backend.py`, `0` CUDA ABI changes, `+0` pytest IDs: `12583 == 12583`):**
  - **Fail-closed decoupled motor audit (`graph_ir.py`, closing D595 review #1):** Adds optional `final_native_ring_states` and `decoupled_native_ring` kwargs to `FusedGraphIR.audit_batch` and `verify_planted_fault`, refuses disagreement when both `final_motor_states` and `final_native_ring_states` are supplied, and disallows fallback to physical `final_view[:, motor{j}]` whenever `decoupled_native_ring is True` or `policies` includes `PolicyMode.IMPOSED_DIRECTION_TAPE` (unless `decoupled_native_ring is False`), marking `"cooperative_ring_potential_pJ"` unmeasured and `switch_phys_ok = False` in both `study` and `quick` modes so erased `0/0` heat can never pass while keeping coupled `REVERSIBLE_MARK_SWITCH` callers backward-compatible.
  - **Direction recordings preserve independent starting directions (`hooks.py`, `engine.py`, `session.py`, closing D595 review #3):** Adds validated optional `initial_motor_states: np.ndarray | None = None` to `DirectionTapeBundle` (`to_dict`/`from_dict`/`select`/`concat` with fail-closed mixed presence), records effective starting motor states matching `k_init_cells` on both `direction_tape` and `native_direction_tape` in `FusedCudaEngine.run_trajectories` and `FusedCudaSession.finish()`, preserves them through chunking and `MultiGpuFusedEngine` sharding, synthesizes mixed-batch-safe `init_motors_arr` on replay when `initial_motor_states is None`, and fails closed (`ValueError`) on mismatch with explicit `initial_motor_states` or on `SwitchTableMode.DIRECTION` with `d0 != s0`.
- **Independent audit & full `src/` Gate (`/mnt/workspaces/Cells/stack-d596-cuda-fused-audit-replay-20261230/out`):**
  - Independent Adversarial Audit **`APPROVE`** (`0` blockers; `55 passed, 10 skipped` across `test_cuda_fused_backend.py`, `test_gpu_swimmer_gates.py`, and `test_gpu_zero_overhead_replay.py`; `ruff` `0` issues).
  - Passed **`done = 0`** on Lane A (`0–3, 16–19`, `PRELOCK_CPU=12`, D321 Step 2 shared CPU cache): `prelock` `209 s` (`ruff` `0` issues, `12583 == 12583` IDs, `8/8` prelock files), `crossrev` **`11/11` identical** (`119 s`), Tiers 1+2 **`537/537` (`529` ran, `8` reused, `0` changed, `1688 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `264 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.

## D597: Equilibrium-gated `mass_action` JVP curvature fix and secondary `species_reactions` curvature edge cases (`c052752b3` → `bd133e752`) landed

2026-12-30.

- **Scope (`ad-d595-curvature-regression-20261230`, `c052752b3f18` → `bd133e75286f`, `3` files: `src/cells/laws/reactions/mass_action.py`, `src/cells/operators/species_reactions.py`, `tests/unit/test_species_reactions_against_references.py`, `+0` pytest IDs: `12583 == 12583`):**
  - **`mass_action.py` (`_flux_from_logs_jax_jvp`, closing D595 review #5):** Gates the coupled `expm1` differential strictly on `near_eq = ok & (jnp.abs(affinity) < one)` with both one-way rates finite (`c_net_ok = near_eq & cs_fin & jnp.isfinite(c_net_raw) & cf_ok & cr_ok`), falling back to the separable differential `s * exp_f * dforward - s * exp_r * dreverse` whenever `|affinity| >= 1.0` (while retaining `dnet_both_ovf` for simultaneous overflow). Eliminates the D589 coupled-branch mixed-partial asymmetry (`H[F, R] == H[R, F] == 0.0` at `(709, 0, 1)`, `(700, -50, 1)`, `(2, 1, 3)`, `(500, 0, 1e200)`) and the `4` `NaN` Hessian entries at overflowing equilibrium `(500, 500, 1e200)`, while preserving `0-ULP` forward primals, `(J^2)'' = 2` (dense & sparse), and `1e20` common log-shift slopes across all 4 AD modes (`ff/fr/rf/rr`).
  - **`species_reactions.py` (3 secondary curvature edge cases):** Guards `rt == 0.0` in `_trilinear_pow2_jax` / `_dp_out_and_mean_jax_jvp` (`stop_gradient(b)` + tiny-`c` `use_bc` pre-scaling) for tiny/subnormal `n` and `vol`, extends `_dp_slopes_norm_impl_jax` `need_pad` to `raw_n_end < u_sub_pad` for near-empty subnormal withdrawals (`n = 2^-1014, n + dn = 2^-1050`), and restores `+ c_n_o` (with `|rt| > 2^260` pre-scaling) in `_chemical_energy_subnormal_safe_jax_jvp` `low_dn_only` so `∂²/∂dn² == RT / n` across all 4 AD modes.
- **Independent audit & full `src/` Gate (`/mnt/workspaces/Cells/stack-d597-ad-curvature-20261230/out`):**
  - Independent Adversarial Audit **`APPROVE`** (`0` blockers; **`12/12`** Lean reaction/potential CPU checks pass; `36/36` `species_reactions_crossrev` jaxpr texts & constants identical; `0-ULP` forward primal parity; cold single-core `test_species_reactions_against_references.py` `5 passed in 140.49 s`).
  - Passed **`done = 0`** on Lane A (`0–3, 16–19`, `PRELOCK_CPU=12`, D321 Step 2 shared CPU cache): `prelock` `480 s` (`ruff` `0` issues, `12583 == 12583` IDs, `8/8` prelock files), `crossrev` **`11/11` identical** (`159 s`), Tiers 1+2 **`537/537` (`529` ran, `8` reused, `0` changed, `1300 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `173 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`.

## D598: Lean D596 field and D597 mixed-derivative replays and `FluxCurvature` proofs (`486555417` → `5e7fb950b`) landed

2026-12-30.

- **Lean proofs, checks & D596/D597 replay record (`lean-d597-replays-20261230`, `4865554179b8` → `5e7fb950b`, `3` commits, `13` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `2` verified & axiom-checked proofs in `lean/CellsProofs/Chemistry/FluxCurvature.lean`, extends `lean/checks/flux_curvature.py` with mixed-derivative ideal-rate checks, refreshes `lean/registry.json`, and records D596 field and D597 derivative replays across claims, coverage, and docs (`75/75` laws, `40/40` operators, `221` proved claims, `1,764` distinct theorems; `210` checked, `7` failed, `4` open; pre-fix D596 source pins preserved).
  - Independently confirms D597 (`0e0912284`) restores both log Hessians to **`13/13`** across all four CPU JAX modes (up from `5/13` on D596) while passing all `9` earlier derivative commands, and confirms D596 (`cf1e3122a`) matches all `184/184` rounded sequential-posting field results (with exact two-word stock recovery remaining open under `SplitReturns.lean`).
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-d597-replays-20261230/qualification-retry1`):**
  - Re-verified exact-tip `lean-ready.sh` against D597 `origin/main` (`0e0912284`): **`GO`** (`gate done = 0` on `4865554179b8`, `275/275` selected files — `268` ran, `7` reused, `0` changed outcomes, including all `222` cycle tests in `193 s` — on physical cores `8–11` under the Lane B lock in `2043 s` (`prelock` `121 s` + `tiers` `1922 s`), `ruff` `0` issues, `jax_cache_entries: 0`, empty patch, clean trial merge, `13` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `3` commits and messages).

## D599: `periodic_contact` near-depletion refinement, 3-limb `k=0` delayed mass & legacy checkpoint guard (`d27c50fd9`) and `rapid_binding` unit-span Newton guard, compensated contrast, reverse-mode AD & congruence sensitivity (`f419cb11b`) landed (`7820b3f28`)

2026-12-31.

- **Head 1 — `periodic-contact-d595-depletion-legacy-20261230` (`d27c50fd9ce1`, `3` files: `src/cells/execution/cuda_fused/periodic_contact.py`, `src/cells/execution/cuda_fused/kernels/periodic_cube_contact.cu`, `tests/unit/test_periodic_cube_contact_gpu.py`, `+0` pytest IDs):**
  - **Near-depletion sign reliability (closing D595 review #6):** Extends the smooth analytic map (`sinh` / `cosh - 1`, scaled by `ell = min(W, gap)`) to all `off_diagonal=True` (`SHARED`) geometries including `W > min(L)/2` and removes the focal `n0 <= 12` cap while keeping `off_diagonal=False` wide-cube linear-in-`u` base tables `0-ULP` identical (`periodic_quadrature.py --series` `51/51` `exact_match_base=True`); tracks exact 3-limb `k = 0` delayed mass (`_delayed_mass`, `_delayed_mass_err`, `_delayed_mass_err2`) separated from the modal sum in `offer()` via a 5-stream 9-swap `td_peer_offer_rn` sorting network on both CPU and GPU; fixes `_estimate_short_lag_quadrature_tol` (including moving wide-cube `FOCAL_*` Panel-0 `n0` bounds) and adds device-resident async near-zero adaptive quadrature refinement (`(80, 24) -> (160, 48) -> (256, 64)`) for flagged near-zero cells only (zero overhead on far-from-zero production steps, `0-ULP` CPU == L4 GPU parity across `fmad=False` and `fmad=True`, `0` register spills).
  - **Legacy checkpoint fail-closed guard (closing D595 review #7):** Tightens `PeriodicCubeContactCpu.import_state()` to fail closed (`ValueError`) when a legacy checkpoint omits `"short_lag_precision"` (`state_prec is None`) and `allow_precision_change=False`, requiring explicit `allow_precision_change=True` to resume unverified legacy states atomically. *(Intentional contract tightening noted for Lean: `lean/checks/periodic_gap.py` passes `70/70` default and `18/21` `--restart` with only the 3 legacy-checkpoint rows now failing closed.)*
  - **Independent Audit Round 2 `APPROVE` (`0` blockers):** Verified `61/61` live L4 GPU tests (`0.000e+00` CPU == GPU across all 36 moving wide-cube focal pairs), `51/51` `periodic_quadrature.py`, `510/510` `periodic_short_lag.py`, `352/352` `periodic_cube.py`, `96/96` `periodic_diffusion.py`, `ruff` `0` issues.
- **Head 2 — `rapid-binding-d593-span-contrast-20261230` (`f419cb11ba61`, `2` files: `src/cells/laws/reactions/rapid_binding.py`, `tests/unit/test_rapid_binding_kernel.py`, `+0` pytest IDs):**
  - **Lean D593/D595 binding fixes (compile-lean):** Gates the small-step Newton shortcut on `(size <= FULL_STEP) & (span <= 1.0)` (`_form_span` across active binders' present forms in `step_std` and `step_ray`, fixing `binding_ladder.py` 65-form refusal while passing `binding_guard.py`) and adds barrier-free double-double compensated form-score anchor subtraction (`_forms_dd`) strictly in public `residual()` and `_hessian()` (out of `fori_loop` bodies, keeping `bodies_world` `stage_read` jaxpr smaller than D595 at `5877 eqns / 2 conds / 0 in-loop barriers`, passing `binding_contrast.py` `18/18` mixed `(Y, Z)` entries, `--directions` `21/21`, and `binding_response.py --curvature` `21/21` entry tolerances).
  - **Reverse-mode AD & congruence sensitivity (closing D595 review #2 & #4):** Replaces `xp.minimum(1.0, STEP_CAP / xp.maximum(size, TINY_mM))` with `0-ULP`-equivalent `STEP_CAP / xp.maximum(size, STEP_CAP)` in `step_std` and `step_ray` (restoring exact `jax.grad`/`jacrev` matching `jacfwd` on `0.5 / 1.0 / 2.0 mM` and coupled multi-ligand systems), and adds `_safe_total_b` (IEEE-754 sign-bit + subnormal-safe log-domain reconstruction) plus gated ray-adapted congruence inversion (`_congruence_basis`, `_spd_solve_checked` with zero-diagonal `jacrev` hardening) in `free_log_sensitivity_block` and `lag_first_order` (`~2e-16` accuracy across `386×`–`115,000×` tight-facet regimes while preserving `0-ULP` parity on `S1`–`S7` and `5/5` `stage_read` / full world rollouts; downstream `lag_first_order` Gram conditioning at `log_weight = 80` remains a separate open follow-up).
  - **Independent Audit Round 3 `APPROVE` (`0` blockers):** Verified `120/120` `_safe_total_b` non-positive/non-finite edge cases, `0-ULP` ordinary parity, all `24` Lean binding checks (`binding_ladder`, `binding_guard`, `binding_contrast` `18/18` & `--directions` `21/21`, `--rays` `30/30`, `--orders` `216/216`), cold single-core `test_rapid_binding_kernel.py` `91 passed in 104.76 s`, `ruff` `0` new warnings.
- **Full 2-Head `src/` Gate (`/mnt/workspaces/Cells/stack-d599-periodic-binding-20261230/out`):**
  - Passed **`done = 0`** on Lane A (`0–3, 16–19`, `PRELOCK_CPU=12`, D321 Step 2 shared CPU cache): `prelock` `750 s` (`12583 == 12583` IDs, `9/9` prelock files), `crossrev` **`11/11` identical** (`368 s`), Tiers 1+2 **`537/537` (`528` ran, `9` reused, `0` changed, `1634 s`)**, `G1` **`113/113` worlds equal (`problems 0`, `275 s`)**, `jax_cache_entries: 0` across all cold checks, privacy scan `0/0/0/0`. Closes all `7/7` D595 review findings.

## D600: Lean binding inverse-resolution and lag-conservation proofs and D597 records (`89e787aac` → `dbf261b7b`) landed

2026-12-31.

- **Lean proofs, checks & D597 record (`lean-binding-inverse-20261230`, `89e787aac80a` → `dbf261b7b`, `3` commits, `13` strictly `lean/`-only files, `0` `src/`, `+0` pytest IDs):**
  - Adds `lean/CellsProofs/Chemistry/BindingInverse.lean` (plus `BindingResolution.lean` update), `lean/checks/binding_inverse.py` (default inverse-storage check & `--lag` conservation-solve check), new claims `binding-inverse-resolution.md` and `binding-lag-conservation.md`, and updated `claims.json`, `COVERAGE.md`, `PROGRESS.md`, `README.md`, `CPU_REPLAYS.md`, and `EXAMPLES.md` (`223` proved claims, `75/75` laws, `40/40` operators; `0` new historical source differences by comparison ID).
  - Separates the stored rounded-inverse action limit from the conservation-matrix Gram solve (`lag_first_order` / `continuum_grid.buffered_voxel_lag_check` at `log_weight = 80`: singular Gram matrix in NumPy, `NaN`/`∞` in CPU JAX even at rest `t = 0`), proving a positive-pivot row-reduction control (`b + 2xp/(x+p) > 0`) for the symmetric two-ligand fixture and logging the general network conditioning follow-up for the engine.
- **Qualification & readiness (`/mnt/workspaces/Cells/lean-binding-inverse-20261230/qualification`):**
  - Re-verified exact-tip `lean-ready.sh` against D599 `origin/main` (`fa580cb47`): **`GO`** (`gate done = 0` on `89e787aac80a`, `275/275` selected files — `268` ran, `7` reused, `0` changed outcomes — on physical cores `8–11` under the Lane B lock in `2239 s` (`prelock` `214 s` + `tiers` `2025 s`), `ruff` `0` issues, `jax_cache_entries: 0`, empty patch, clean trial merge, `13` `lean/`-only files, all cited commits valid, privacy scan `0/0/0/0` across `3` commits and messages).

## D601: Rapid-binding conservation-row-reduced lag Gram solve (`ea540baee` → `70bb54ba2`) and facilitated Newton reverse-mode step-cap AD hardening (`3f999e030` → `092f9e437`) landed

2026-12-31.

- **Head 1 — Rapid-binding `lag_first_order` conservation row reduction & congruent shift (`rapid-binding-d600-lag-gram-20261231`, `ea540baee` → `70bb54ba2`, `2` files, `+0` pytest IDs):**
  - Adds `_spd_ill` and concentration-ordered conservation row reduction (`_reduce_conservation`) prior to weighting by `conc` in `src/cells/laws/reactions/rapid_binding.py` (gated on `ill_g`, `0-ULP` ordinary parity, `jax.lax.cond` with `gram_safe` on JAX) plus cancellation-free anchor-centered binder form shift `(dc_z - dmean_z) @ dz` inside `congruent_du`, generalized to arbitrary multi-ligand, multi-binder, and non-unit/coprime stoichiometry networks, with regression tests in `tests/unit/test_rapid_binding_kernel.py`.
  - Closes Lean D600's #1 priority: `lean/checks/binding_inverse.py` (`4/4` PASS) and `--lag` (`12/12` PASS on NumPy & CPU JAX), plus `continuum_grid.buffered_voxel_lag_check` (`log_weight = 80`, `t ∈ {0, 2⁻¹²⁶, 2⁻¹²⁵}` exact on NumPy & compiled CPU JAX — also independently replayed `12/12` + `12/12` PASS by Lean).
  - Independent adversarial audit: `APPROVE` (`0` blockers; threshold sweep `s = 10..120`, coprime/multi-binder networks, rank-deficient/bad-lane mixed batches, `jax.vmap` & `jacfwd`/`jacrev` `<= 5e-16` rel diff, `0-ULP` parity on `S1`–`S7` & `5/5` `stage_read`, identical `bodies_world` `stage_read` jaxpr `5877 eqns / 2 conds`, cold single-core `test_rapid_binding_kernel.py` `91 passed` in `151.45 s`).
- **Head 2 — Facilitated Newton reverse-mode step-cap AD hardening (`continuum-grid-d600-facilitated-ad-20261231`, `3f999e030` → `092f9e437`, `2` files, `+0` pytest IDs):**
  - Replaces `cap = xp.minimum(1.0, FACILITATED_STEP_CAP / xp.maximum(du_max, 1e-300))` with `cap = FACILITATED_STEP_CAP / xp.maximum(du_max, FACILITATED_STEP_CAP)` at all 4 facilitated Newton loops in `src/cells/numerics/continuum_grid.py` (`L4670`, `L4919`, `L8423`, `L8704`), with non-tautological regression tests in `tests/unit/test_field_solver_composite.py`.
  - Independent adversarial audit: `APPROVE` (`0` blockers; eliminates all `20–24` `+inf` VJP tape residuals per solver across `48/48` solver × regime cases with `0` infs / `0` NaNs, `jacrev == jacfwd <= 1.15e-15`, `8/8` second-order `jacfwd(jacrev)` finite `<= 3.32e-16`, `0/48` `0-ULP` forward parity diffs across uncapped and capped regimes, cold single-core `test_field_solver_composite.py` `34 passed` in `71.07 s`, `lean/checks/field_depletion.py` byte-identical).
- **Landing gate (`/mnt/workspaces/Cells/stack-d601-lag-gram-facil-ad-20261231/out`):**
  - Lane A 2-head stack (`done = 0`, `GATE_JAX_CACHE=shared`): `prelock` `9/9` (`358 s`, `12583 == 12583` `+0` IDs), `crossrev` `11/11` sets identical (`156 s`), `tiers 1+2` `537/537` (`528` ran + `9` reused, `0` changed, `1347 s`), `G1` `113/113` worlds equal (`0` problems, `169 s`), privacy scan `0/0/0/0`.

## D602: FR-67 v1 compliant tube network host kernels (`d4864f5df`), Lean proofs & pinned evidence (`469004bbc`), and user guide/docs (`898e394fd`) landed

2026-12-31.

- **Engine host kernels (`lean-fr67-converge-20261231`, `a18bfb5e1` → `d4864f5df` on D601 `dc9010c52`, `+10` pytest IDs `12583 → 12593`):**
  - Integrates direct CPU host models `src/cells/models/tube_network.py` (Hagen–Poiseuille / Kirchhoff steady flow, implicit-midpoint compliant vessel/chamber mechanics, exact rational unshifted-load wall-rate certification, mechanical energy ledger) and `src/cells/models/tube_transport.py` (conserved two-layer core/rim upwind solute transport, mixed-chamber & stationary pools, typed 1:1 local `Transfer` reaction hooks, exact dyadic debit guard & `fsum` settlement, optional `replace_local` control), together with `tests/unit/test_tube_network.py` (`10` tests, `1.37 s` cold Tier 1 folded into `tests/test_tiers.json`) and `docs/TUBE_NETWORK.md`.
  - Carries all three submitted FR-67 host commits (`97eba0c05..a21306798`) plus independent audit hardening (`063f4db69`: dict-order-invariant `_fsum` wall energy ledger, `np.errstate` + strictly positive diagonal pivot checks in `sparse_cholesky`, strict `bool`/`Pool`/`inlet`/`species` validation, `ZeroDivisionError`/`OverflowError` → `ValueError` guards, label-invariant wall component shift, `np.float32`/`Fraction` boundary support), static one-wall component certification (`a8542cd94`), and signed NumPy/quadratic-energy scalar-limit fixes (`a18bfb5e1`: float promotion before negation/abs preventing unsigned wraparound, `2C` overflow guard, `_square_over` rational fallback for underflowing/overflowing quadratic terms).
  - Direct CPU scope only; zero organism-specific chemistry or data, zero new registry IDs; structural remodelling, world adapters, and accelerators remain deferred.
- **Lean proofs, pinned evidence & user guide (`469004bbc` and `898e394fd`):**
  - `lean-fr67-v1-evidence-20261231` (`469004bbc`): adds `lean/CellsProofs/Tissue/TubeSealed.lean`, updates `TubeNetwork.lean`, `TubeTransport.lean`, `lean/checks/tube_network.py`, and pins all four FR-67 claims (`tube-pressure-flow.md`, `tube-wall-work.md`, `tube-layer-carriage.md`, `tube-donor-reserve.md`; `112` FR-67 theorems total), retaining the known optional `cap = 1.0` near-dry concentration boundary (`1.25 µM` vs exact `1 µM` on two nearly dry steps that the default `0.90` cap refuses) visibly in the register.
  - `fr67-v1-guide-20261231` (`898e394fd`): updates `docs/TUBE_NETWORK.md`, `docs/FEATURE_REQUESTS.md`, `docs/CURRENT_PLAN.md`, `docs/README.md`, and `README.md` to document FR-67 v1 CPU scope, acceptance checks, and deferred structural remodelling.
- **Independent acceptance & landing gates (`/mnt/workspaces/Cells/lean-fr67-v1-20261231`):**
  - Independent acceptance (`REPORT.md`, `ENGINE_ACCEPTANCE.md`, `independent-signed/REVIEW.md`): **`APPROVE`** (`1,014/1,014` CPU host cases, `165` focused tests, `48/48` signed & `14/16` conditioning limit checks, `58/58` targeted numerical/type guards, `24/24` planted failures caught).
  - All three gates passed **`done = 0`** with `538/538` tier files unchanged (`0` changed outcomes) and privacy **`0/0/0/0`**: engine Lane B stack (`11/11` `crossrev`, `538/538` tiers, `113/113` bitwise G1), Lean exact-tip `lean-ready.sh == GO` (`469004bbc`), and guide gate (`898e394fd`, `300 s` cap).

## D603: Lean binding certificates, free-ligand residual bounds, and FR-67 split-transfer control (`5c5d5d92f`) landed

2027-01-01.

- **Lean branch (`lean-binding-certificates-20261231`, `5c5d5d92f8f151496513f3dd3871a72facdaa476` fast-forwarded on D602 `8071067f5`, `30` `lean/` files, `10` commits, `+0` pytest IDs):**
  - Joins and supersedes both earlier binding tips (`lean-free-ligand-20261231` `d6a61d96d` and `lean-binding-residual-20261231` `6f98bc246`) cleanly onto D602 (`8071067f5`), adding `45` new public Lean theorems (`226` proved claims total across `75/75` laws and `40/40` operators; `219` numerically checked, `7` published numerical failures retained visibly against D602):
    - `BindingFreePool.lean`, `BindingEqualDrive.lean`, `BindingCommonMode.lean`, `BindingResidual.lean`, and checks `binding_free_pool.py`, `binding_voxel_lag.py`, `binding_common_mode.py`, `binding_residual.py`, `binding_refinement.py` (certifying competitive free-ligand bounds, equal-drive voxel-lag decision flips on D602, and signed-residual error certificates without a second solve).
    - `TubeTransport.lean` and `lean/checks/tube_network.py` split-transfer control: traces the FR-67 `cap = 1.0` near-empty mixed-transfer concentration drift (`14/36` uniform vs `36/36` when retaining both layer-volume and amount-product remainders at each endpoint, excluded under the default `0.90` cap), while reproducing all `1,014/1,014` established FR-67 host cases byte for byte.
- **Qualification gate (`/mnt/workspaces/Cells/lean-binding-certificates-20261231/qualification-retry2`):**
  - Lane A `done = 0`: `prelock` `7/7` (`117 s`, `ruff` clean, `12593 == 12593` `+0` IDs), `tiers 1+2` `538/538` (`531` ran + `7` reused, `0` changed, `1534 s`, `test_cycle_kind.py` `222 passed` in `241.66 s`), exact-tip `lean-ready.sh == GO`, clean trial merge (`30` `lean/` files only), privacy scan `0/0/0/0`.

## D604: Five-suite test-tier rebalance (`2292e3842`), viewer head 36 (`8ab4f8d2a`), and Lean FR-67 outlet-splits proofs (`96112035f`) landed

2027-01-01.

- **Head 1 — Five-suite test-tier rebalance (`test-tier-rebalance-20261231`, `0bfa9437d` → `2292e3842`, `33` `tests/unit/*.py` files + folded `tests/test_tiers.json`):**
  - Splits the five oversized suites that drove `nightly` `600 s` timeouts (`test_species_reactions.py`) and recurring `300 s` gate timeouts (`test_species_reactions_halfstep.py`, `test_species_exchange.py`, `test_pump_composite_writers.py`, `test_cycle_kind.py`) into balanced Tier-1/Tier-2 files (`5` slimmed originals + `28` new siblings, `tests/test_tiers.json` folded to `323` Tier-1 / `241` Tier-2 / `114` Tier-3 files) with `100%` AST assertion/raises/warns parity, preserved cross-file imports and law citations, and `2` irreducible single-JIT Tier-3 files (`test_species_reactions_halfstep_modifiers_jax.py`, `test_species_reactions_subnormal_supply_jax.py`).
  - Every split Tier-1/Tier-2 file measures cold single-core well below `90 s` (`test_pump_composite_writers*.py` `7.88–39.86 s`, `test_cycle_kind*.py` `35.75–51.64 s` solo cold).
- **Head 2 — Viewer head 36 (`origin/visualizer` `f2e106c2c` → `8ab4f8d2a`, `15` `visualizer/` files only, `6` commits):**
  - Living cell travels with five selectable speeds (`20,000×` to `40×` slowed) and clickable single-molecule following; no engine, law, status, or watched-file changes.
- **Stack gate (`/mnt/workspaces/Cells/stack-d604-rebalance-viz-h36-20270101/out`):**
  - Lane B 2-head stack (`done = 0`, `CHECKS=tiers`, `GATE_JAX_CACHE=shared`): `prelock` `27/27` (`632 s`, `ruff` clean on all `33` `.py` files, `ids` `"additions only"` `12593 → 12607` with `98` additions and `0` missing), `tiers 1+2` **`564/564`** (`537` ran + `27` reused, `0` changed, `0` timeouts, `1549 s`), privacy scan `0/0/0/0`.
- **Lean FR-67 outlet-splits branch (`lean-fr67-outlet-splits-20270101`, `e3e7770d3` → `96112035f`, `11` `lean/` files only, `4` commits):**
  - Adds `TubeDrain.lean`, `TubeOutlets.lean`, `lean/checks/tube_drain.py`, and `lean/checks/tube_outlets.py` (`18` new Lean theorems, `54/54` default-cap `0.90` FR-67 cases passing, `18` near-empty `cap = 1` split-transfer cases documented with retained-fraction control `45/45`).
  - Qualified on D603 `31c630f7b` (`/mnt/workspaces/Cells/lean-fr67-outlet-splits-20270101/qualification-v2`): Lane B `done = 0`, `538/538` `0` changed, exact-tip `lean-ready.sh == GO`, privacy scan `0/0/0/0`.

## D605: Two-word withdrawal-first `SplitReturns` stock recovery (`f309a292a`) and post-loop strong-binding free-ligand equilibrium refinement (`8aedc6030`) landed

2027-01-01.

- **Head 1 — Two-word withdrawal-first `SplitReturns` stock recovery (`continuum-grid-d604-split-returns-20270101`, `1e90e93bc` → `f309a292a`, `3` files, `+0` pytest IDs):**
  - Upgrades all five `unstage_ports*` kernels (`unstage_ports`, `unstage_ports_overlapping`, `unstage_ports_buffered`, `unstage_ports_overlapping_increment`, `unstage_ports_buffered_increment`) in `src/cells/numerics/continuum_grid.py` to two-word withdrawal-first canonical stock recovery with XLA-FMA-safe input barriering (`_two_sum_safe`, `_pair_add_safe`), broadcast `alpha` denominator barrier, compensated two-word `w_rem_vox`, deep vs shallow `K > 1` split, and `-0.0` normalization (`x != 0.0`), with regressions in `tests/unit/test_continuum_field_exchange_compiled.py` (`4 passed`, `69.46 s` cold) and `tests/unit/test_continuum_field_exchange_box_closure_compiled.py` (`3 passed`, `65.40 s` cold; `test_species_exchange.py` untouched).
  - Independent Round-2 audit: **`APPROVE`** (`0` blockers; `0/50` `ok` mismatches & `0-ULP` NumPy == compiled CPU JAX across all 5 kernels on non-power-of-two deep depletion, `O(1)` non-unrolled `lax.scan`, `jacrev == jacfwd`, `vmap`, `lean/checks/field_depletion.py --debits` **`80/80`**, `--pairing` **`24/24`**, `--trajectory 1/2/4` **`3/3`**, `--split` **`22/22`**, `overlapping_field_exchange.py` **`6/6`**, `continuum_field_exchange.py` **`9/9`**, `buffered_field_mixing.py` `[-55, -54]` exact `3 * 2^-55`).
- **Head 2 — Post-loop strong-binding free-ligand equilibrium refinement & stopping certification (`rapid-binding-d602-free-ligand-20261231`, `f88933f41` → `8aedc6030`, `2` files, `+0` pytest IDs):**
  - Adds post-loop anchor-congruent refinement gated behind one top-level `jax.lax.cond` outside `_newton_solve`'s `fori_loop` (leaving `_newton_solve`, `_forms_dd`, `speciation`, `booked_change_pJ`, `free_log_sensitivity_block`, and `lag_first_order` untouched), with `fori_loop(0, 2)` macro-passes, dual step/form-span trust-capped `CONGRUENT_STEPS = 24` congruent Newton, loop-free 1-shot log-asymptotic jump, `_dot_sum2`, barrier-free `@jax.custom_jvp` `_jax_exact_offset_fn`, anchor-selected `safe_top` in `_log_probs_basic` (eliminating tied-maximum JVP tangent splitting), and `_congruent_converged` stopping verification, plus regressions in `tests/unit/test_rapid_binding_kernel.py` (`91 passed`, `+0` IDs).
  - Independent Round-3 audit: **`APPROVE`** (`0` blockers; all `20/20` published Lean D603 binding checks `rc = 0` including `binding_free_pool.py` **`18/18`** & `--mixtures`, `binding_voxel_lag.py --equal` **`28/28`** equal + **`12/12`** prescribed & opposite **`28/28`**, `binding_common_mode.py` **`10/10`**, `binding_residual.py` **`116/116`**, `binding_refinement.py` **`28/28` + `28/28`**, `16/16 <= 1 ULP` nearest-log, `0-ULP` byte-for-byte identical `binding_response.py --curvature`, tied-max `jax.jvp([1, -1]) == [2.0, -2.0]` to `1.11e-16` & `0.00e+00` symmetry error across `lw ∈ {12, 16, 40, 80}`, `48/48` extreme `lw ∈ {12..600}` & `4/4` hard asymmetric cases, `bodies_world` `stage_read` jaxpr `7,300` eqns / `587` pjits, `0-ULP` ordinary parity on `S1`–`S7` & `5/5` `proton_buffer.stage_read`).
- **Lean replay note:** D605 resolves the previously retained D602/D603 numerical failures for `SplitReturns` stock recovery (`field_depletion.py --debits/--pairing`, `continuum_field_exchange.py`, `buffered_field_mixing.py`) and strong-binding free-ligand equilibrium (`binding_free_pool.py`, `binding_voxel_lag.py --equal`, `binding_common_mode.py`, `binding_residual.py`, `binding_refinement.py`); Lean can now replay and refresh those evidence entries against D605.
- **Landing gate (`/mnt/workspaces/Cells/stack-d605-split-returns-free-ligand-20270101/out`):**
  - Lane A 2-head full `src/` stack (`done = 0`, `GATE_JAX_CACHE=shared`): `prelock` `10/10` (`334 s`, `12607 == 12607` `+0` IDs), `crossrev` **`11/11` sets identical** (`154 s`), `tiers 1+2` **`564/564`** (`554` ran + `10` reused, `0` changed, `0` timeouts, `1293 s`), `G1` **`113/113` worlds equal** (`0` problems, `160 s`), privacy scan `0/0/0/0`.

## D606: Neutral GPU Stokes RPY hydrodynamics (`1fadb9746`), swept polyline clearance (`ca302a47e`), and `cuda_fused` exports (`7ba55c646`) landed

2027-01-01.

- **Head 1 — Neutral generalized RPY Stokes mobility & resistance (`cuda-rpy-mobility-20270101`, `78344008d` → `1fadb9746`, `4` files, `+45` pytest IDs):**
  - Adds `src/cells/execution/cuda_fused/rpy_mobility.py`, `src/cells/execution/cuda_fused/kernels/rpy_mobility.cu`, and `tests/unit/test_rpy_mobility_gpu.py` (`0.87 s` cold Tier 1 folded into `tests/test_tiers.json`), plus backwards-compatible versioned `cuBLAS`/`cuSOLVER` library/header discovery, optional linker flags, and `CUDA_VISIBLE_DEVICES` masking in `src/cells/execution/cuda_fused/toolchain.py`.
  - Implements Zuk et al. (2014) Eq. 3.1 translational RPY (arbitrary unequal radii across separated, overlapping, and containment regimes, optional cyclic sector copies and group coupling) and Eqs. 3.2–3.5 equal-shell & split-shell `(b, u)` tangent-spin coupling `(G, D)`, certified mixed-precision iterative refinement (`cusolverDnSpotrf` + exact FP64 `cublasDgemm` residual against untouched `d_M` + fail-closed `cusolverDnDpotrf` fallback, `CUBLAS_PEDANTIC_MATH`, `--fmad=false`, sticky-`NaN` `atomicMinDouble`/`atomicMaxDouble`, `precision="auto"` architecture dispatch), reusable pinned host D2H staging, whitened Cholesky spin factors, and ordered block decomposition with GPU Hager–Higham 1-norm `rcond`, paired with `DenseRpyMobilityCpu` and a 32-point Gauss–Legendre split-shell Stokeslet oracle.
  - Independent Round-2 CPU + live-L4 audit: **`APPROVE`** (`0` blockers; `45 passed` on live L4, `19` kernels, `0` spills, `0` compiler warnings, `rel_res = 4.27e-16`, independent 128×32 spherical surface integral `<= 3.78e-15`, live FP32-indefinite/FP64-SPD fallback at `kappa = 1.55e8`, `rcond / dpocon = 1.000000` across `kappa ∈ [10, 10^8]`, overflow/`NaN` & coincident-site plants verified fail-closed with `0` warnings).
- **Head 2 — Neutral swept polyline clearance & 92-direction separating planes (`cuda-swept-clearance-20270101`, `8e0d33d37` → `ca302a47e`, `3` files, `+39` pytest IDs):**
  - Adds `src/cells/execution/cuda_fused/swept_clearance.py`, `src/cells/execution/cuda_fused/kernels/swept_clearance.cu`, and `tests/unit/test_swept_clearance_gpu.py` (`0.92 s` cold Tier 1 folded into `tests/test_tiers.json`).
  - Implements generic piecewise-Legendre polyline centerline evaluation, capsule and foreign-anchor exclusion margins, explicit `per_wire_layout` (`"active"` / `"wire"`), 16-cell AABB broad-phase with fail-closed overflow error code `-4`, canonical `(i, j)` wire-pair 8-corner swept projection with early-stop, and overflow-safe exact 92-direction convex-hull separating-plane certification (`(1 - 64 * DBL_EPS) / norm`), paired with `SweptPolylineClearanceCpu`.
  - Independent Round-2 CPU + live-L4 audit: **`APPROVE`** (`0` blockers; `39 passed` on live L4, `5` kernels, `0` spills, `0` compiler warnings, `269/269` independent LP/QP convex-hull oracle checks strictly conservative, exact integer count and `<= 1e-15` parity across static/swept/colliding/extreme-scale `1e160..1e307` and `M = 370` grid-stride cases, strict `layer > 0` and `-4` overflow plants verified fail-closed with `0` warnings).
- **Head 3 — Top-level `cuda_fused` exports (`cuda-mechanics-exports-20270101`, `1b954ea59` → `7ba55c646`, `1` file, `+0` pytest IDs):**
  - Re-exports all public symbols from `rpy_mobility` and `swept_clearance` in `src/cells/execution/cuda_fused/__init__.py`.
- **Landing gate (`/mnt/workspaces/Cells/stack-d606-cuda-mechanics-20270101/out`):**
  - Lane A 3-head full `src/` stack (`done = 0`, `GATE_JAX_CACHE=shared`): `prelock` `9/9` (`155 s`, `ruff` `All checks passed!`, `ids` `"additions only"` `12607 → 12691` `+84` tests, `0` missing), `crossrev` **`11/11` sets identical** (`155 s`), `tiers 1+2` **`566/566`** (`557` ran + `9` reused, `0` changed, `0` timeouts, `1290 s`), `G1` **`113/113` worlds equal** (`0` problems, `180 s`), privacy scan `0/0/0/0`.

## D607: Lean D605/D606 field and binding replay refresh closing four numerical failures (`a7cba8c05`) landed

2027-01-01.

- **Lean branch (`lean-d605-published-20270101`, `a7cba8c058ee95ad04cc63fb5fffd312642f592b` fast-forwarded on D606 `1e8646121`, `23` `lean/` files only, `3` commits, `+0` pytest IDs):**
  - Independently replays and verifies both D605 engine fixes on published D606 (`1e8646121`), closing all four actionable numerical failures in `lean/claims.json` (`overlapping-field-exchange`, `continuum-field-exchange`, `binding-free-pool`, `binding-equal-drive`) and bringing the Lean register to **`223/226`** passing numerical checks across `75/75` laws and `40/40` operators (retaining only the three known items: optional `cap = 1` tube withdrawal, binary64 stored dense binding matrix response, and version-1 GARD pair heat):
    - **Field (`SplitReturns`):** `80/80` eight-port debits, `24/24` grouping cases, `9/9` moving histories, and `16/16` endpoint-loss refusals passing (retaining the prior one-word debit diagnostics separately).
    - **Binding (strong-binding free-ligand):** `116/116` free-ligand readings and `28/28` equal-drive voxel-lag decisions passing (`6/21` stored dense matrix projections remain zero as proved).
- **Qualification gate (`/mnt/workspaces/Cells/lean-d605-published-20270101/qualification-v1`):**
  - Lane B `done = 0`: `prelock` `7/7` (`179 s`, `ruff` clean, `12691 == 12691` `+0` IDs), `tiers 1+2` **`566/566`** (`559` ran + `7` reused, `0` changed), exact-tip `lean-ready.sh == GO`, clean trial merge (`23` `lean/` files only), privacy scan `0/0/0/0`.

## D608: Wave-2 test-tier rebalance (`fd5d1cb95`), `PROGRESS.md` refresh (`04bfd7dbf`), and Viewer Head 37 (`ccb4aa0b5`) landed

2027-01-01.

- **Stack 1 — Wave-2 test-tier rebalance + `PROGRESS.md` refresh (`7582bd2eeadf` → `8438d8827`, `17` files):**
  - **Head 1 (`test-tier-rebalance-wave2-20270101`, `fd5d1cb95`, `14` `tests/unit/*.py` files + folded `tests/test_tiers.json`):** splits the remaining three stale Tier-1 heavyweight suites (`test_species_reactions_refusals.py` → `6.72 s` + 4 Tier-2 siblings; `test_species_reactions_against_references.py` → `10.81 s` + 3 Tier-2 siblings; `test_rapid_binding_kernel.py` → `20.59 s` + 4 Tier-2 siblings) into `14` balanced Tier-1/Tier-2 files (`0` Tier-3 spills, all `<= 77.5 s` cold single-core, `100%` AST assertion/raises/warns parity, exact Lean-cited line ranges and `lean/checks/` exports preserved, `tests/test_tiers.json` folded to `324` Tier-1 / `253` Tier-2 / `114` Tier-3 files).
  - **Head 2 (`docs-progress-refresh-d606-20270101`, `04bfd7dbf`, `2` files):** archives `PROGRESS.md` `2026-11-26`–`2026-12-25` verbatim to `docs/history/PROGRESS_2026-11-26_TO_2026-12-25.md` and refreshes `PROGRESS.md` through D606 (`27/27` links valid, `46/46` decisions D561–D606 & `145/145` SHAs verified, `25 passed` doc/guard tests).
  - **Stack gate (`/mnt/workspaces/Cells/stack-d607-rebalance-w2-progress-20270101/out`):** Lane A 2-head stack (`done = 0`, `CHECKS=tiers`, `GATE_JAX_CACHE=shared`): `prelock` `21/21` (`1237 s`, `ruff` `All checks passed!` on `14` `.py` files, `ids` `"additions only"` `12691 → 12700` with `50` additions and `0` missing), `tiers 1+2` **`577/577`** (`556` ran + `21` reused, `0` changed, `0` timeouts, `1454 s`), privacy scan `0/0/0/0`.
- **Stack 2 — Viewer head 37 (`origin/visualizer` `ccb4aa0b5` → `109847e9f`, `13` `visualizer/` files only, `13` commits):**
  - Partial redraw of moving regions for `living=1` views while the camera rests (`visualizer/src/core/partly.js` and supporting stage/lens/test updates; `0` watched/lock/engine/law/status file changes; Node `1,321/1,327`, engine rows `449/456`, browser `135/135` `4,215/4,215`, site `278/278`).
  - **Stack gate (`/mnt/workspaces/Cells/stack-viz-h37-20270101/out`):** Lane B (`done = 0`, `CHECKS=tiers`, `GATE_JAX_CACHE=shared`): `prelock` `7/7` (`108 s`, `12691 == 12691` `+0` IDs), `tiers 1+2` **`566/566`** (`559` ran + `7` reused, `0` changed, `0` timeouts, `1470 s`), privacy scan `0/0/0/0`.

## D609: Recovery cold nightly (`20270101-182823`), `selection-stopped` cleared, and Lean passive-flow / two-site mechanics proofs (`45e5f856e`) landed

2027-01-01.

- **Recovery cold nightly & `scope.py` test selection restored:**
  - `cells-nightly-tiers.service` recovery run (`/mnt/workspaces/Cells/nightly/20270101-182823`) on published D608 (`487052e63df0832c2d074c4c77d927c1403db565`): `done = 0`, cold `tiers 1+2` **`577/577`** (`0` changed, `0` timeouts, `3513 s`, `jax_cache_entries = 0`), `scope.py build` **`passed`** (`573/577` traced, `17,061` paths), published to `/mnt/workspaces/Cells/gate-cache/scope-map.json`.
  - Archived the root-cause explanation for the `20261231` and `20270101` nightly failures (both solely `600 s` `strace` timeouts on unsplit `tests/unit/test_species_reactions.py`, resolved by D604 + D608) at `/mnt/workspaces/Cells/nightly/SELECTION_STOPPED_20270101_EXPLANATION.md` and removed `/mnt/workspaces/Cells/gate-cache/selection-stopped` to re-enable `scope.py` test selection.
- **Lean branch (`lean-flow-mechanics-20270101`, `45e5f856e9e7d323fbcd5840cfa75f39e5d97d25` → `cab6210bd`, `23` `lean/` files only, `3` commits, `+0` pytest IDs):**
  - Adds `TubeHistory.lean`, `PairMobility.lean`, `SweptClearance.lean`, `BindingTilt.lean`, `GardRounding.lean`, and five permanent readers (`tube_history.py`, `pair_mobility.py`, `swept_clearance.py`, `binding_tilt.py`, `gard_pair_grid.py`; `24` new public theorems, standard Lean axioms only), bringing the Lean register to **`229` proved claims (`224` checked, `5` failed)** across `75/75` laws and `40/40` operators, with `13/13` byte-identical D607/D608 parity:
    - **Two-site RPY translational mobility:** `36/36` CPU cases passing.
    - **D606 swept polyline clearance (`swept_clearance.py`):** identifies four rounding-scale positive lower bounds on static overlapping straight segments at `pad = plane_pad = 0` (`5/9` passing) due to `proj - h` slack loss and unguarded dot-product/cost rounding errors on both centroid and plane-retry candidates; queued for engine repair in D610.
    - **FR-67 passive history (`tube_history.py`):** `16/16` layered reversing junction steps pass; `4,096`-step round-trip reversal accumulates `2^-53 amol`/step on the forward leg (peak `2.91e-13` relative error, cancelling to exact on return; `5,553/8,192` prefixes within `2e-13`).
- **Qualification gate (`/mnt/workspaces/Cells/lean-flow-mechanics-20270101/qualification-v1`):**
  - Lane B `done = 0`: `prelock` `7/7` (`179 s`, `ruff` clean on `5` `.py` files, `12691 == 12691` `+0` IDs), `tiers 1+2` **`566/566`** (`559` ran + `7` reused, `0` changed), exact-tip `lean-ready.sh == GO` against D608 `487052e63`, clean trial merge (`23` `lean/` files only), privacy scan `0/0/0/0`.

## D610: Opt-in FR-67 exact packet settlement (`a41821b3f`) and Lean transport/swept-clearance proofs (`45130446f`) landed

2027-01-02.

- **Head 1 — Opt-in FR-67 exact packet settlement (`lean-tube-rounding-20270101`, `a41821b3f` → gated merge `2b753bafa`, `4` files, `+0` pytest IDs):**
  - Adds opt-in `exact_settlement: bool = False` to `carry` and `redistribute` in `src/cells/models/tube_transport.py` (retaining exact `Fraction` sums of accepted binary64 packets across repeated stages, checking unrounded gross debits against the reserve cap, keeping volumes/packets/hook views/concentrations binary64, and normalizing fixed-width integer components of incoming `Fraction` objects in `src/cells/models/tube_network.py` on both paths), plus documentation in `docs/TUBE_NETWORK.md` and regressions inside `tests/unit/test_tube_network.py`.
  - Default binary64 path remains byte-identical across `25` parity reports (`1,062` host rows); opt-in exact settlement passes `8,192/8,192` prefixes on the 4,096-step round-trip reversal (`5.55e-17` peak relative error vs `2.91e-13` default, `0` stock drift at reversal across `14,338` two-chamber prefixes + `16` layered junction steps + `462` JSON round trips; independent non-builder reviewed `a41821b3f` with `0` blockers).
  - **Full `src/` stack gate (`/mnt/workspaces/Cells/lean-contact-transport-20270101/engine-v1/out`):** Lane B (`done = 0`): `prelock` `8/8` (`217 s`, `ruff` clean on `3` `.py` files, `12700 == 12700` `+0` IDs), `crossrev` **`11/11` sets identical** (`162 s`), `tiers 1+2` **`577/577`** (`569` ran + `8` reused, `0` changed, `1318 s`, `shadow-audit clean_pass`), `G1` **`113/113` worlds equal** (`0` problems, `172 s`), privacy scan `0/0/0/0`.
- **Head 2 — Lean transport & swept-clearance proofs (`lean-swept-bounds-20270101`, `45130446f` → `625df825e`, combined tree `cc3c1edd22a6`, `11` `lean/` files only, `7` commits, `+0` pytest IDs):**
  - Adds `10` new theorems (`2` in `TubeHistory.lean`, `8` in `SweptClearance.lean` covering attained gap, corner error, stored-center enclosure, pair retention, and relative motion bounds; standard Lean axioms only) and expands `lean/checks/swept_clearance.py` (`--bounds` `36` cases, `--filters` `22` cases) and `lean/checks/tube_history.py` (`229` proved claims, `75/75` laws, `40/40` operators).
  - **Qualification gate (`/mnt/workspaces/Cells/lean-contact-transport-20270101/qualification-v1`):** Lane B `done = 0` (`64/64` scope-selected files, `0` changed — first Lean gate using the restored D609 `scope-map.json`), exact-tip `lean-ready.sh == GO` against both D609 `aaadb9fa5` and gated FR-67 merge `2b753bafa`, clean trial merge (`11` `lean/` files only), privacy scan `0/0/0/0`.

## D611: Full IEEE-754 conservative swept-clearance certification (`e791bf787`) and Lean FR-67 mixed-withdrawal guard proofs (`2969fb351`) landed

2027-01-02.

- **Head 1 — IEEE-754 conservative swept polyline clearance, pair retention, and `TwoDiff` relative motion (`cuda-swept-clearance-d611-full-20270102`, `e791bf787` → gated merge `398e38e4e`, `4` files including folded `tests/test_tiers.json`, `+5` pytest IDs):**
  - Implements bit-identical directed IEEE-754 rounding primitives (`nextup_finite`, `nextdown_finite`, `add_up_nonneg`, `mul_up_nonneg`, `sub_down`, `sub_up`, `add_up_signed`) across `src/cells/execution/cuda_fused/swept_clearance.py` and `src/cells/execution/cuda_fused/kernels/swept_clearance.cu`:
    - **Narrow-phase clearance bounds (`SweptClearance.lean` `eight_corners`, `retry`, `dot_error`, `corner_upper`):** eliminates `proj - h` slack loss via direct upward-rounded `slack` and `plane_cost`, applies max-component rescaled `(1 - 64*DBL_EPS)/norm` unit normalization + unconditional `8*DBL_EPS*abs_sum + 8*DBL_MIN` dot/endpoint-difference deduction on both centroid and 92-direction separating-plane candidates before `max(h, alt)`, and certifies upward-rounded `wire_upper`.
    - **Certified pair retention (`sweep_ball`, `keep_axis`, `keep_pair`):** uses overflow-safe `cell_c = 0.5*x0[prev] + 0.5*x0[curr]`, encloses actual `x0` (and `x1` when moving) endpoints about `cell_c` via `norm3_up_diff`, builds directed-rounded AABBs (`sub_down`/`add_up_signed`) with fail-closed `sub_down(lo, hi) > lim` broadphase (closing the `1e308` NaN asymmetry), and screens spheres with `dc_lo <= rsum` (`!isfinite(dc) || !(dc_lo > rsum)`).
    - **Certified active-layer relative speed (`motion_allowance`, `relative_motion`):** evaluates endpoint relative displacement via Knuth's Error-Free Transformation `two_diff` + upward-rounded `rate_d` and `sp_t` (preserving exact `0.0` for static/identical translations while keeping `0 B` spills across all `5` CUDA kernels on `sm_89`).
  - **Independent CPU + live-L4 audit:** **`APPROVE`** (`0` blockers; all **`67/67`** Lean `swept_clearance.py` checks pass — `9/9` original, `36/36` `--bounds`, `22/22` `--filters` — on CPU and live L4 with exact `0-ULP` parity at `fmad=False` and `67/67` passing at `fmad=True`; independently cross-verified `67/67` by Lean on `e791bf787`; `17,662` primitive exact-rational checks + `477` end-to-end adversarial CPU/L4 cases with `0` violations and `0` `RuntimeWarning`s; `44 passed` live L4 pytest; `29 passed, 15 skipped` CPU cold Tier 1 `1.77 s`; `0` compiler warnings and `0 B` spill stores/loads across all `5` kernels).
  - **Full `src/` stack gate (`/mnt/workspaces/Cells/stack-d611-swept-clearance-full-20270102/out`):** Lane A (`done = 0`): `prelock` `8/8` (`170 s`, `ruff` clean, `ids` `"additions only"` `12700 → 12705` `+5` IDs, `0` missing), `crossrev` **`11/11` sets identical** (`161 s`), `tiers 1+2` **`577/577`** (`569` ran + `8` reused, `0` changed, `0` timeouts, `1382 s`), `G1` **`113/113` worlds equal** (`0` problems, `180 s`), privacy scan `0/0/0/0`.
- **Head 2 — Lean FR-67 mixed-withdrawal concentration guard (`lean-tube-guard-20270102`, `2969fb351` → `ba560fb8b`, `13` `lean/` files only, `3` commits, `+0` pytest IDs):**
  - Adds `TubeGuard.lean` (`8` new theorems, standard Lean axioms only) and `lean/checks/tube_guard.py`, replaying D610 exact settlement (`14,354/14,354` history steps across `462` reloads) and predicting `428/428` concentration verdicts before host evaluation (`60/127` single-step misses remain explicit `cap = 1` limits; runtime policy unchanged; `229` proved claims, `75/75` laws, `40/40` operators).
  - **Qualification gate (`/mnt/workspaces/Cells/lean-tube-guard-20270102/qualification-v1`):** Lane B `done = 0` (`121/121` scope-selected files: `114` ran + `7` reused, `0` changed), exact-tip `lean-ready.sh == GO` against D610 `97dbe70e0`, clean trial merge (`13` `lean/` files only), privacy scan `0/0/0/0`.
- **Scheduled cold nightly (`nightly/20270102`, `02:30 UTC` on D610 `97dbe70e0`):** `done = 0`, cold `tiers 1+2` **`577/577`** (`0` changed, `3052 s`, `jax_cache_entries = 0`), `scope.py build` **`passed`** (`573/577` traced), refreshed `/mnt/workspaces/Cells/gate-cache/scope-map.json`.

## D612: Viewer Head 38 (`8f7cd0dfa` → `90d683d40`) landed and `pack_fields.py` `<= 1 MiB` small-field time grouping approved

2027-01-02.

- **Viewer Head 38 (`origin/visualizer` `8f7cd0dfa9b141111ce1d5a3675c6e33dfc9c80a` → gated merge `90d683d40b3b3bb3072a9752b707b15105b95204`, `102` `visualizer/`-only files, `+0` pytest IDs):**
  - Reviewed all `7` watched files (`visualizer/schema/SPATIAL_REPLAY.md`, `visualizer/src/spatial/{package,grid_reader,arrays,resolver,exchange_reader}.js`, `visualizer/tests/spatial_replay.test.mjs`): opt-in `atOnce` parallel whole-check with bounded `AHEAD = 16 MiB` read-ahead and deterministic error/code order, single-use `holdTo` `WeakMap` digest handoff for cached files (length still checked, fetched files hashed by `ArrayStore`), bounded `KEEPING = 16 MiB` cache-write backpressure, O(1) `viewsOf` view release, in-budget retention of verified field rows, TypedArray-preserving single-join `whole`, and matching contract prose; plus replay playhead read-ahead, lighter Scope graphics, visible scaled-cell ribosomes, and `tools/release.mjs`.
  - **Lane A stack gate (`/mnt/workspaces/Cells/stack-viz-h38-20270102/out`, `CHECKS=tiers`):** `done = 0`: `prelock` `7/7` (`331 s`, `12705 == 12705` `+0` IDs, full Node `spatial-replay` parity on the `7` watched files exited `0` with `0` fail / `0` skipped in `173.8 s`), `tiers 1+2` **`577/577`** (`570` ran + `7` reused, `0` changed, `0` timeouts, `1304 s`), privacy scan `0/0/0/0`.
- **`pack_fields.py` small-field time grouping approved (for future viewer branch):**
  - Approved `visualizer/tools/pack_fields.py` grouping consecutive saved times of small grid fields into shared resource files up to `1 MiB` (preserving separate resources per pyramid level, disjoint per-chunk `byte_offset`/`byte_length`/`row_start`/`row_count`/`time_min_s`/`time_max_s`/`value_min`/`value_max`, existing per-time `4 MiB` brick grouping whenever one saved time exceeds `1 MiB`, and updated grouping prose in `SPATIAL_REPLAY.md` / `FIELDS.md`).

## D613: `PROGRESS.md` refreshed through D612 (`081f229a5` → `5ab8016e7`)

2027-01-02.

- **Docs refresh (`docs-progress-refresh-d612-20270102`, `081f229a5` → gated merge `5ab8016e7`, `1` file, `+0` pytest IDs):**
  - Updates `PROGRESS.md` Active Tracks, dated entries (D607–D612), Lean inventory (`229` claims, `75/75` laws, `40/40` operators, `224` checked / `5` failed), visualizer status (through Head 38), and Test Suite Baseline (`324` Tier-1 / `253` Tier-2 / `114` Tier-3 = `691` files, `12,705` pytest IDs, green `nightly/20270102`), with `16/16` links and `165/165` SHAs verified.
  - **Lane A scope-selected stack gate (`/mnt/workspaces/Cells/stack-d613-progress-d612-20270102/out`, `CHECKS=tiers SELECT=auto`):** `done = 0`: `prelock` `7/7` (`163 s`, `12705 == 12705` `+0` IDs), `tiers 1+2` **`121/121` scope-selected** (`114` ran + `7` reused, `0` changed, `452 s`), privacy scan `0/0/0/0`.

## D614: D612 external review high-priority fixes — swept-clearance both-endpoint acceleration (`006541e00`) and RPY mobility conditioning & per-column residual certification (`85f59954c`) landed

2027-01-02.

- **Head 1 — Swept-clearance both-endpoint acceleration, curved-motion broadphase enclosure, and conservative capsule/anchor rounding (`d614-swept-accel-20270102`, `006541e00` → gated merge `ae5c89b46`, `4` files including folded `tests/test_tiers.json`, `+6` pytest IDs):**
  - Upgrades CPU (`src/cells/execution/cuda_fused/swept_clearance.py`) and CUDA (`src/cells/execution/cuda_fused/kernels/swept_clearance.cu`) narrow-phase, separating-plane retry (`enable_planes=True`), active-layer `max_relative_speed`, and broad-phase `cell_r` to take `max_up(acc[u, i], acc[u, i+1])` and `max_up(acc[v, j], acc[v, j+1])` across both cell endpoints and include `0.125 * acc_cell` in `base_span` (enclosing returning `x0 == x1` `C^2` curved motion even when `speed_cover == 0`); eliminates vertex-order sign flips on moving-rod and middle-hinge intersections (`rotate612`, `swept612`).
  - Applies bit-identical IEEE-754 directed rounding (`norm3_lo_finite`, `norm3_lo_diff` with downward-scaled `nextdown_finite(DBL_MAX * DOWN_NORM_SCALE)` overflow floor, upward `cover`/`cap_cost`/`anc_cost`, downward axial clamping and subtraction) to capsule and foreign-anchor margins, closing tiny-overlap `+1e-16` and near-`DBL_MAX` overflow false positives at `pad = 0`, and documents per-vertex units/indexing.
  - **Independent CPU + live-L4 audit:** **`APPROVE`** (`0` blockers after fixing near-`DBL_MAX` overflow floor caught in audit round 1; `0/1,000` random near-`DBL_MAX` primitive failures + `0/100` end-to-end near-`DBL_MAX` failures; `0/400` adversarial `C^2` curved-motion trials; `0/3,500` non-overflow primitive & `0/2,500` tiny-overlap trials; `50 passed` live L4 pytest; `33 passed, 17 skipped` CPU cold Tier 1 `3.22 s`; **`67/67`** Lean `swept_clearance.py` witnesses PASS; `0` warnings and `0 B` spill stores/loads across all `5` kernels on both `fmad=False` and `fmad=True`).
- **Head 2 — RPY mobility scale-invariant equilibrated SPD invertibility and exact per-column 2-norm relative residual certification (`d614-rpy-cert-20270102`, `85f59954c` → gated merge `317fb8ba5`, `4` files including folded `tests/test_tiers.json`, `+4` pytest IDs):**
  - Replaces `eigvalsh(R).min() > 0` with `_certify_spd_invertible` (symmetric unit-diagonal equilibration `R_hat = (R / s[:, None]) / s[None, :]`, `rcond_hat = lam_min / lam_max >= 1e-12`, Cholesky `cho_factor(R_hat)`, and equilibrated reciprocity `< 1e-7`) across CPU & GPU `resistance`, `joint_resistance`, `coupled_spin_factors` (`R`, `R_bare`), and `ordered_block_resolve` (`R_block`, `R_lead`, `R_full`, `R_all`), plus zero-norm RHS column refusal on CPU & GPU (`k_validate_rhs_cols_fp64`, `rc == -2`).
  - Replaces aggregate matrix-wide residuals with exact scaled per-column 2-norm relative residuals `max_c ||r_c||_2 / ||b_c||_2` (with sticky `NaN` propagation and fail-closed `+inf` on zero RHS/overflow via `k_max_col_rel_res_fp64` and `k_max_col_diff_rel_res_fp64`) governing CPU & CUDA mixed-precision IR convergence, FP64 fallback, and final certification so a large easy column can never mask a failing opposing-motion column; also fixes near-overlap axial cancellation in `gauss_legendre_split_shell_rpy_reference` and the closed-form overlap numerator (`3*p*q + 2*b*h`, `rel <= 1.72e-15` down to `sep/a = 1e-11`).
  - **Independent CPU + live-L4 audit:** **`APPROVE`** (`0` blockers; verified `[x, y, x + y + 1e-9 z]` and redundant `[x, y, x + y]` refused across all solvers, `[x, y, x + y + 1e-4 z]` scale-invariant across `[1e-50, 1, 1e50]`, `nrhs` up to `300` with `dim = 330 > 256` on live L4, `49 passed` live L4 pytest, `40 passed, 9 skipped` CPU cold Tier 1 `0.97 s`, **`36/36`** Lean `pair_mobility.py` PASS, `0` warnings and `0 B` spill stores/loads across all `20` kernels on both `fmad=False` and `fmad=True`).
- **Full `src/` Lane A stack gate (`/mnt/workspaces/Cells/stack-d614a-swept-rpy-20270102/out`, top `317fb8ba5cf9`):** `done = 0`: `prelock` `9/9` (`167 s`, `ruff` clean on `4` `.py` files, `ids` `"additions only"` `12705 → 12715` `+10` IDs, `0` missing), `crossrev` **`11/11` sets identical** (`163 s`), `tiers 1+2` **`577/577`** (`568` ran + `9` reused, `0` changed, `0` timeouts, `1311 s`), `G1` **`113/113` worlds equal** (`0` problems, `165 s`), privacy scan `0/0/0/0`.

## D615: Lean D614 CPU replays and FR-67 passive pressure & long-step wall bounds (`3f27cedaa` → `67b2bdb83`) landed

2027-01-02.

- **Lean branch (`lean-fr67-wall-bounds-20270102`, `3f27cedaa6d646fbab89c67cbc74c7f288c0a48c`, including `bbe586a86` → merge `67b2bdb83`, `14` `lean/`-only files, `6` commits, `+0` pytest IDs):**
  - Records published D614 (`d040b9ea7`) CPU replay closure across all `67/67` straight-wire swept-clearance cases and `36/36` two-site mobility cases while retaining both open FR-67 transport discrepancies (`cap = 1.0` donor-concentration misses `60/80` per mode; default-settlement history misses `2,639` of `14,354` vs exact settlement `14,354/14,354`; default `0.90` cap stays `47/47` admitted within tolerance and `51` refused).
  - Adds `6` new Lean theorems in `lean/CellsProofs/Tissue/TubeBounds.lean` (`1,899` theorem names total across `229` claims, standard Lean axioms only) proving passive component pressure bounds and propagation of nodal rate uncertainty to long-step wall volume, plus `lean/checks/tube_network.py` checks (`7/7` planted reader faults caught; D614 `20/24` vs D616 tube candidate `24/24` on the `1024 Pa` `±2^-44 Pa` `10^12 s` wall-volume check).
- **Qualification gate (`/mnt/workspaces/Cells/lean-fr67-wall-bounds-20270102/qualification-v1/gate`):** Lane A (`done = 0`): `prelock` `7/7` (`117 s`, `ruff` clean on `1` `.py` file, `12715 == 12715` `+0` IDs), `tiers 1+2` **`121/121` scope-selected** (`114` ran + `7` reused, `0` changed, `459 s`), exact-tip `lean-ready.sh == GO` against D614 (`d040b9ea7`), clean trial merge (`14` `lean/`-only files), privacy scan `0/0/0/0`.












