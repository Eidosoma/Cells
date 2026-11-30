# Progress

Last updated: 2026-11-30 UTC (post-D454).

This is the single current-status log. The working order and gates live in
[Current plan](docs/CURRENT_PLAN.md), longer milestones in [Roadmap](docs/ROADMAP.md),
scientific references in [Scientific basis](docs/SCIENTIFIC_BASIS.md), active feature
status in [Feature requests](docs/FEATURE_REQUESTS.md), and dated rulings in
[Decisions](docs/DECISIONS.md) (D401–D454; D001–D400 archived in
[DECISIONS_D001_D400.md](docs/history/DECISIONS_D001_D400.md)).

Historical progress logs are preserved verbatim:
- **8 November to 25 November 2026** (plus pre-reset 26–28 Nov bullets, BETSE parity table, and per-run log): [PROGRESS_2026-11-08_TO_2026-11-25.md](docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md)
- **Up to 8 November 2026** (complete earlier history): [PROGRESS_BEFORE_2026-11-08.md](docs/history/PROGRESS_BEFORE_2026-11-08.md)

## Active tracks as of 2026-11-30 (D454)

Optimization tracks (**A1–A4**) and active science (**B1–B3**) proceed in parallel; science does not wait for the optimization programme.

- **B1 — Rotor closure fix and `rotary-load-v2` (active, immediate science priority; D453, D454):**
  Shared in-place `"larger, clamped"` fix to `close_one_way` in progress on `rotor-closure-fix`, kept separately attributable from speed changes and following D453's acceptance rules. The failed `rotary-load-v1` verdict (D439, D441) remains on record beside the upcoming `rotary-load-v2` registration.
- **B2 — FR-59 Q2(a) true-zero Landing 2 (next; D436, D454):**
  Narrow-scope build for reversible transport into an initially empty finite ion pool, verified against independent heat and work references.
- **B3 — Architecture, scaling and GPU policy (queued; D299, D454):**
  Minimum D299 item 3 CPU cost campaign → executable static level-of-detail pair (D299 item 4, D301) → profiling-led FR-43 scaling (FR-59 alongside); FR-67 and FR-69 scheduled by next concrete lane blocker; FR-68 as thermodynamic consistency follow-up; FR-39 and FR-31 consolidated under a shared design note; qualified deterministic GPU settings required for judged runs and reported timings, retaining existing refusals for unqualified GPU paths (D336, D380).
- **A1–A4 — Hygiene, gate speed, scope pilot and process reset (parallel; D454):**
  - **A1:** Save `rotor-closure-fix` first; remove verified finished worktrees while preserving active/dirty/locked/unmerged/detached work, unique commits, frozen evidence, `rotor-closure-fix`, `visualizer`, and `fr70-build`; inspect retired `agent-work/` before deletion; dry-run prune and ordinary `git gc`.
  - **A2:** Measured gate-speed sprint — confirmed hygiene fixes + D321 Step 2 concurrent two-lane/two-tree replay → qualified CPU compilation caching in ordinary gates (`measure`, cold nightly control, and registered/judged runs remain cold); profile actual XLA compile misses before any new executable cache; lazy fixture imports, scheduling, guard optimizations, and pre-lock deduplication; preserve `SNAPSHOT.json` checks.
  - **A3:** Bounded shadow-mode pilot of allowlisted leaf-`src/` selection against full gates before activation (full coverage kept for shared numerical, execution, registry, contract and accounting changes); coordinated resource leases for idle cores including visualizer capacity when available.
  - **A4:** Risk-based acceptance preserving D430's scope for identities/closed forms and independent references/advance criteria for new dynamics; shared validation harness design ([VALIDATION_HARNESS_DESIGN.md](docs/VALIDATION_HARNESS_DESIGN.md)); manual `written-at` timestamps dropped; nightly owns quiet tier timings; monolithic logs archived and live docs refreshed.
- **Paused — Xenopus (XC) lane (D452):**
  All XC work paused by user direction. FR-70 is held on `fr70-build` (preserved under A1; staged snapshots and rehearsal traces must be re-frozen after D453's closure fix lands); XC2's search and option A (stopped by its gate, D451) remain stopped. The XC2 design note stands on main (`c5d6cc1d`).

## 30 November 2026

**Engine and test landings (gated: tiers 1+2 0 changed, crossrev 11/11, G1 113/113):**
- **FR-59 Landing 1** (`d299b46f`, tag `fr59-landing-1-2026-11-30`; D443, D444): `cells.heat.exact_free_energy_heat@1` exact charged heat booking with recorded excess and run-time `exact_energy` identity check; independently accepted (all 4 qualifications fixed and re-checked).
- **FR-58 L1** (`dac491a2`, tag `fr58-l1-landed-2026-11-30`; D444): exchangeable-group labels carried through reactions by K1; independently accepted.
- **FR-58 L2** (`acf3826d`, tag `fr58-l2-landed-2026-11-30`; D447) and **L2 follow-up** (`dfc5382e`, tag `fr58-l2-followup-landed-2026-11-30`; D449): option (b) one-end label carry on the cycle kind by K4 (reaching NAD, Q and cytochrome c); independent acceptance caught and confirmed the fix of K4's slow-carry defect (F1); follow-up added a backward-carry seam test row. Closed at L2 (D449); D453 noted compiled world's c1 backward flow was the closure-gap artefact (K4 fix rests on array probe/seam rows, L2 not reopened).
- **FR-39 Phase B Landing 2** (`777bc319`, tag `fr39-phase-b-landing-2-landed-2026-11-30`; D444): `cells.assembly_mechanics.pore_episode@1`, accepted by A2 (128/128 honest runs, plants Q1–Q6 caught) under amendment 5.

**Registered judgement:**
- **FR-38 v3 passes** (tag `fr38-v3-registered-2026-11-30` at `7dfa17c2`; D445, D446, D448): all 9 runs and 3 readout controls pass, all 15 plants caught; independent checker rescored every entry, reproduced the judge byte-for-byte, and regenerated all 9 reference files byte-for-byte under seeds `[11, 29, 1129]`. Rounding constants (`κ_A = 7`, `κ_L = 8`) were derived from code and independently confirmed pre-tag. FR-38 is closed (v1's fail D313 stays on record).

**Docs, maintenance and rulings:**
- **Quiet cold tier rows** (`8d52150e`, tag `quiet-rows-landed-2026-11-30`; D448): 9 files re-measured cold on quiet cores.
- **XC2 design note** (`c5d6cc1d`, tag `xc2-design-note-landed-2026-11-30`; D450, D451): mechanism test plus conditional projections; XC lane paused in D452.
- **Rulings:** D449 (user answers, FR-70 logged), D450–D452 (XC2 option C, option A gate stop, XC lane pause), D453 (rotor shared `"larger, clamped"` closure fix ruled), D454 (lead-takeover review approvals A1–A4, B1–B3).

## 29 November 2026

- **Liquid routing (FR-54, FR-57) passes registered comparison** (`liquid-routing-registered-2026-11-29` at `004c008d`, phase 2 `9017859a`, engine `15790e80`, tooling `307d2f97`; D433–D435): all arms (including phase 2 arm 6 and takeover arm 7) pass, every plant caught, independent checker confirms ([phase 1](/mnt/workspaces/Cells/liquid-routing-judge-20261128/phase1-20261129/record/), [phase 2](/mnt/workspaces/Cells/liquid-routing-judge-20261128/phase2-20261129/record/), [checker](/mnt/workspaces/Cells/lr-checker-20261129/)).
- **Wash retirement landed** (`72351c6d`, tag `wash-retirement-landed-2026-11-29`; D437): `cells.operator.scheduled_compartment_wash@1` refused at parse, naming `liquid_routing@1`; nine takeover admissions verified bitwise.
- **FR-39 Phase B Landing 1 landed** (`cccd3ccf`, tag `fr39-phase-b-landing-1-landed-2026-11-29`; D433, D434): area-elasticity law and permeating lumen, independently accepted by A1 (1,536 vesicles; [record](/mnt/workspaces/Cells/fr39-acceptance-a1-20261129/)).
- **Small builds and fixes landed:** FR-56 and FR-60 (`5797c801`, tag `fr56-fr60-landed-2026-11-29`; D430, D434), FR-66 (`e7252d96`, tag `fr66-landed-2026-11-29`; D430, D434), X2 cache-key fix (`c35d708a`), tier-3 readers fix (`8a7ccb82`), FR-61/62 engine (`21ac29f6`).
- **`rotary-load-v1` (FR-61, FR-62) fails registered judgement** (`rotary-load-registered-2026-11-29` at `3aae7f44`; D439, D441, D442): arm 3 fails on 13 C3.1 `reverse` entries at h = 1/256; arms 4–6 pass and all 21 plants caught; independent checker confirms ([judge](/mnt/workspaces/Cells/rotary-load-registered-runs-20261129/judge/), [checker](/mnt/workspaces/Cells/rotary-load-checker-20261129/)). Post-verdict diagnosis (D442) identified one-sided `close_one_way` inheriting net-count rounding; fail stands on record beside D453/B1.

## 26–28 November 2026 (summary)

Detailed entries live in [DECISIONS.md](docs/DECISIONS.md) (D401–D432) and the [8–25 Nov archive](docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md).

- **Cleanup and suite hygiene (26 Nov):** legacy cleanup (`805c48a4`, D390), BETSE file removal (`fc94f893`, D397), test slimming + weekly tier 3 (`033bde25`, D396).
- **FR-43 part 3 co-writers (26 Nov):** engine build (`4be34f74`, D395), per-event trace counts (`7f98d838`, D400), and registered comparison **passed** (`799a6070`, tag `fr43-part3-cowriters-passed-2026-11-26`; 5,230 entries, 20/20 plants; D402, D403).
- **FR-65, FR-52, FR-50 phase 2, `results_baseline` (26–27 Nov):** FR-65 turnover beside changing volume (`ae349721`, D398) and coupling (`00cfbda1`, D407); FR-52 passive cohorts (`ab8b599c`, D404); FR-50 phase 2 (`d92403cc`, passed D405); `results_baseline` final-state fix + additive G1 c1 renewal (`8381f54f`, D413).
- **FR-45 v1 (27 Nov):** engine (`de72e530`, D411), tooling (`60b276ef`, D415), and judged run **passed** (`3e4635cb`, tag `fr45-judged-2026-11-27`; 904 judged + 120 baseline entries, 9/9 plants, X2 waived; D416). X2 honest-vs-plant rule settled (D412, D417).
- **FR-64, FR-63, FR-51 (26–27 Nov):** FR-64 voltage shift landed (`ff5c5fdc`, D418); FR-63 calibration report landed (`03d96f54`, D420; Kv1.5 midpoint gate closed as indication, D423); FR-51 two-potassium registration stopped by §3 (D391).
- **FR-44 and FR-49 (28 Nov):** FR-44 species admission (`c9ab3207`, D425); FR-49 pairing/narrowing World B, C1, C2 (`f2cca425`, passed D426) and C4 four-way form (`03f217e2`, passed D431).

## Failed or inconclusive judged comparisons (kept on record)

Failures and inconclusive verdicts remain on record beside any later pass:

- **`rotary-load-v1` (FR-61, FR-62; D439, D441):** failed arm 3 (`reverse` C3.1 at h = 1/256); diagnosed D442; D453 fix + `rotary-load-v2` in progress (B1).
- **FR-38 v1 (D313, D316):** R1 failed, R2 inconclusive (definitional); v2 (D381) and v3 (D445, D446) passed beside it.
- **OL6 Protocol D v1 (D318):** failed D6 criterion M (arithmetic artefact); v2 passed on fresh seeds (D368).
- **FR-30 Revilla 1999 benchmark (D320, D366):** 4/6 comparisons (missed at −80 mV); stays development-only.
- **XC0 v1 (D329, D332):** C7/C8 failed, C6 not testable; v2 passed (D359, disclosed non-blind on diagnosed rows).
- **FR-17 GPU device-mode qualification (D330, D335, D336):** closed failed on G2; GPU device row checks remain refused.
- **FR-25 one-gene expression unit (D282):** inconclusive (30/32 passed, A1 order unsettled).
- **FR-7 item 4 Maverick & Tamkun 2022 (D275):** inconclusive.
- **E07-v1 heredity turnover assay (D145–D156):** written disc did not renew (8/15 predictions held; full record in archive).

## Test suite baseline (as of 2026-11-30)

From `tests/test_tiers.json` (cold CPU measurements, `fast_seconds = 20 s`, `cap_seconds = 90 s`):
- **Tier 1:** 318 files (~31.0 CPU-min; ~7.8 min wall cold on 4 cores).
- **Tier 2:** 204 files (~170.0 CPU-min; ~42.5 min wall cold on 4 cores).
- **Tier 3:** 96 files (~144.1 CPU-min; ~36.0 min wall cold on 4 cores; weekly Sundays 04:00 UTC, D396).
- **Nightly control:** cold full tiers 1+2 at 02:30 UTC owns quiet tier timings and scope-map refreshes (D358, D454).
