# Progress

Last updated: 2026-12-04 UTC (post-D468).

This is the single current-status log. The working order and gates live in
[Current plan](docs/CURRENT_PLAN.md), longer milestones in [Roadmap](docs/ROADMAP.md),
scientific references in [Scientific basis](docs/SCIENTIFIC_BASIS.md), active feature
status in [Feature requests](docs/FEATURE_REQUESTS.md), and dated rulings in
[Decisions](docs/DECISIONS.md) (D401–D468; D001–D400 archived in
[DECISIONS_D001_D400.md](docs/history/DECISIONS_D001_D400.md)).

Historical progress logs are preserved verbatim:
- **8 November to 25 November 2026** (plus pre-reset 26–28 Nov bullets, BETSE parity table, and per-run log): [PROGRESS_2026-11-08_TO_2026-11-25.md](docs/history/PROGRESS_2026-11-08_TO_2026-11-25.md)
- **Up to 8 November 2026** (complete earlier history): [PROGRESS_BEFORE_2026-11-08.md](docs/history/PROGRESS_BEFORE_2026-11-08.md)

## Active tracks as of 2026-12-04 (D468)

Optimization tracks (**A1–A4**) and active science (**B1–B3**) proceed in parallel; science does not wait for the optimization programme.

- **B1 — `rotary-load-v3` (FR-61, FR-62) PASSED registered judgement & independent check (`rotary-load-v3-registered-2026-12-02` at `20ac6c5a0`; D453, D460, D463):**
  All 62 strictly cold registered runs (`cold_check=0`), frozen tagged judge (`edfff2666`), and independent two-phase code-blind checker (`CHECKER-RECOMPUTATION-SHA256 = d7a90dff...`) agree with `0` discrepancies: `Arm 3 = PASS`, `Arm 4 = PASS`, `Arm 5 = PASS`, `Arm 6 = PASS`, `16,740/16,740` entries PASS (`16,690` readouts + `50` `D`), `22/22` plants CAUGHT (incl. D453 `P22`), `retry_owed = []`, strict 80-digit C0 `0/0/0/0/0` (`38,863` fields), `4,495/4,495` snapshot files & `10/10` AST constants verified — **`FR-61 = PASS`, `FR-62 = PASS`** within registered generic-rotor scope. Failed `rotary-load-v1` (D439, D441) and failed `rotary-load-v2` (D459) stay permanently on record.
- **B2 — FR-59 Q2(a) true-zero Landing 2 LANDED (`028172347`, tag `fr59-landing-2-2026-12-01`; D436, D457):**
  `cells.cycle.nak_atp_mass_action_nonnegative@1` + narrow-scope `initially_empty` passed D148 static-absence (`19/19` bitwise, `4/4` X2), independent v2 re-acceptance with outside heat/work references (`47/47` refusals, `6/6` plants, v1 `F1` crash fixed and preserved), and warm full gate (`done=0`, `2,614 s` total, warm G1 `296 s`).
- **B3 — Architecture, scaling and GPU policy (FR-43 sparse reaction layout LANDED `a940280c8` `206×` at `K=1024` D466; Rank #2a cost-profiler & `vector_windows` preflight LANDED `545797142` D467; D299 tables audited D465 & recomputed `36/36`; Static LoD hardened D464; Rank #2b starting next; D299, D454–D467):**
  [VESICLE_PORES.md](docs/VESICLE_PORES.md), [STATIC_LOD_CONTRACT_DESIGN.md](docs/STATIC_LOD_CONTRACT_DESIGN.md), hardened `scripts/profile_world_cost.py`, D328 factor-width + FR-43 per-entry sparse `species_reactions` (`a940280c8` D466: `206.14×` speedup at `K=1024`, `26.64×` at `K=256`, `0 ULP` bitwise parity), Rank #2a cost-profiler double-count & weakref `vector_windows` preflight fix (`545797142` D467: `10.78×` `W=16` plan / `13.80×` `W=4` run preflight speedup, `36/36` recomputed D299 table additivity), and executable Static LoD pair `cells.operator_representation.site_uptake_saturable_sink@1` (`7253576e5` D462, hardened `e88d96a29` D464) are all on `main`. Next: Rank #2b (unfused `_vector_window` device checks + shared-topology `in_axes=None`).
- **A1–A4 — Hygiene, gate speed, scope pilot and process reset (all landed on `main`; D454–D458):**
  - **A1:** Complete (+25–26 GiB initially freed, 119 finished worktrees removed, `agent-work/` verified & removed, `git gc`).
  - **A2/A3:** Landed (`d9615afe0`, `a2-r4-cost-stack-landed-2026-12-01`); warm full gates measured `1,525–3,267 s` (`1,877 s` on D466).
  - **A4:** Landed (`6b82af179`).
- **Spatial replay v2 M0, Recorder `0.2.0` & `visualizer` — ALL LANDED ON `main` (`7f0d364004bc`, `acad935e4`, `49bd9e5a8`, `abcf7dfc7`, `5344b1f55`; D458, D461, D465, D467, D468):**
  Revision 1.6 engine/validation/test modules, recorder `0.2.0`, the full `visualizer` Spatial Replay v2 viewer/packager/reader (`49bd9e5a8`, D465), the declarations/laws/cards refresh (`abcf7dfc7`, D467), and the Shared state layer return + archived source links (`5344b1f55`, D468; `526/669` anchors re-pointed, `995/1,001` tests, `120/120` browser scenarios / `2,831` checks) are all on `main`.
- **Paused — Xenopus (XC) lane (D452):**
  All XC work paused by user direction. FR-70 is held on `fr70-build`; XC2 search and option A remain stopped.

## 4 December 2026

- **`visualizer` shared-state layer return & archived source links merged (`5344b1f55`; D468):**
  Merged `origin/visualizer` (`b1fe88f39`, 16 files strictly under `visualizer/`, `0` outside): restores the Engine map's Shared state layer (`6` parts, `48` links) from `1c75ec300` while keeping retired 12-Nov gates out, re-points `526/669` anchors into `docs/history/` (unplaced card sources `128 → 20`), `npm test` `995/1,001` pass / `0` fail / `6` skipped, `check_all.mjs` `120/120` scenarios (`2,831` checks). [Warm Lane B full gate](/mnt/workspaces/Cells/gate-visualizer-b1fe88f39-20261204/out/gate/gate.log) **PASS (`done=0`, `26.1 min`)**: IDs `11,979 → 11,979`, `11/11` `crossrev` identical, `527/527` Tiers 1+2 `0 changed`, `113/113` warm G1 equal, cold `0`, privacy `0/0/0/0`.

- **Shared physical state table restored (`1c75ec300`), `visualizer` declarations/laws/cards refresh (`abcf7dfc7`) & Rank #2a cost-profiler / `vector_windows` preflight fix (`545797142`) landed (D467):**
  - Restored `"The central abstraction: shared physical state"` verbatim in `docs/CURRENT_PLAN.md` (`1c75ec300`, keeping retired 12-Nov eight gates removed) so `PUMP_COMPOSITE_V2_DESIGN.md`, `EXCITABLE_TISSUE_DESIGN.md`, and `visualizer/tools/extract_architecture.py` stay aligned.
  - Head 1 (`d4519e7c9` → `abcf7dfc7`, 17 files strictly under `visualizer/`): refreshes Engine map & Laws library to `0ee645318` declarations (`69` laws, `6` kinds, `36` operators, `14` models) and Experiments cards' readings (`npm test` `995/1,001` pass / `0` fail / `6` skipped; `check_all.mjs` `120/120` scenarios / `2,831` checks).
  - Head 2 (`6c74f318b` → `545797142`, 7 files, `0` new test files, `0` device-program changes): removes `window_device_row_check_seconds` double-count in `scripts/profile_world_cost.py`, subtracts `preflight_seconds` in `validation/ensemble/batched_worlds_study.py`, and replaces redundant `parse_spec(spec.to_dict())` calls in `windows`/`batch`/`vector_windows` with O(1) GC-safe weakref registry `_PARSED_SPECS` in `specs.py` (keeping `MODEL_ID` dispatch inside `parse_spec()` for `test_model_table.py`). Evidence: [recomputed D299 tables](/mnt/workspaces/Cells/d299-cost-20261201/TABLES_RECOMPUTED_20261203.md) (`36/36` additivity vs `13/36`, frozen `TABLES.md` untouched), [preflight_probe.json](/mnt/workspaces/Cells/cost-and-vector-preflight-20261203/preflight_probe.json) (`10.78×` `W=16` `plan_vector_windows` `111.51 → 10.35 s`, `13.80×` `W=4` `preflight_seconds` `22.62 → 1.64 s`, bitwise identical), Round 2 independent review ([REVIEW_ROUND2.md](/mnt/workspaces/Cells/cost-and-vector-preflight-20261203/review/REVIEW_ROUND2.md): **`APPROVE`**, `31/31` B1–B4 mutations exact match), and [warm Lane A 2-head stack gate](/mnt/workspaces/Cells/gate-viz-and-cost-stack-20261204/out/gate/gate.log) **PASS (`done=0`, `27.7 min`)**: IDs `11,978 → 11,979` (`+1`), `7/7` prelock, `11/11` `crossrev` identical, `527/527` Tiers 1+2 `0 changed`, `113/113` warm G1 equal, all cold checks `0`, privacy `0/0/0/0`.

## 3 December 2026

- **FR-43 per-entry sparse reaction layout landed in place (`a940280c8`, tag `fr43-sparse-reactions-landed-2026-12-03`; D466):**
  Replaced dense `[k, R]` stoichiometry in `src/cells/operators/species_reactions.py` with dynamic-width `[R, M]` sparse arrays + additive `reversible_flux_entries` in `src/cells/laws/reactions/mass_action.py` + `optimization_barrier` in `divided_potential()` (`6b652049b`, 7 files, `0` new test files, keeping `local_species_reactions@1` in place). Evidence: [speedup_probe.json](/mnt/workspaces/Cells/fr43-sparse-reactions-20261203/speedup_probe.json) (**`206.14×`** speedup at `K=1024`: `636.8 → 3.09 ms/step`, **`26.64×`** at `K=256`: `30.1 → 1.13 ms/step`, `215×` smaller layout, `0 ULP` bitwise identical), Round 2 independent review ([REVIEW_ROUND2.md](/mnt/workspaces/Cells/fr43-sparse-reactions-20261203/review/REVIEW_ROUND2.md): **`APPROVE`**, `9/9` G1 reaction worlds & `enzyme_mm_catalyst`/`hill_two_factor` `0 ULP` bitwise, `M=20` scan fallback, `3/3` plants caught), and [warm Lane A full gate](/mnt/workspaces/Cells/gate-fr43-sparse-reactions-20261203/out/gate.log) **PASS (`done=0`, `31 min`)**: IDs `11,976 → 11,978`, `10/10` prelock, `crossrev` `8/11` identical + `3/11` as declared (`74` layout files), Tiers 1+2 `527/527` `0 changed`, warm G1 `113/113` bit-for-bit identical, all cold checks `0`, privacy `0/0/0/0`.

- **`visualizer` Spatial Replay v2 branch merged into `main` (`49bd9e5a8`; D465) & overnight D299 CPU cost tables audited:**
  - Merged `origin/visualizer` (`5aa633bff`, 250 files strictly inside `visualizer/`, `0` files outside; green tested head `7af1c7912` with `995/1,001` pass, `0` fail, `6` skipped, full browser check `120/120` scenarios / `2,831/2,831` checks; idle-processor card perf `1.36 s` first picture, `18 ms` seek, `16.7 ms` `60 Hz` frame interval, `0.78 MB` heap growth / 200 seeks). Bound [Lane B non-`src/` engine gate](/mnt/workspaces/Cells/gate-visualizer-5aa633bff-20261203/out/gate/gate.log) **PASS (`done=0`, `17 min`)**: `preflight` 0, IDs `11,976 → 11,976`, `7/7` guards, scope-selected Tiers 1+2 `342/342` `0 changed` (`897 s`, cold `0`).
  - Audited all `85/85` on-disk `wrap.jsonl` records of the completed overnight D299 minimum CPU cost campaign ([TABLES.md](/mnt/workspaces/Cells/d299-cost-20261201/TABLES.md)) directly against D464 hardened `profile_world_cost.py`: **`84/85` PASS** (`quiet_met == True`, `exit == 0`, `0` missing monitors, `0` window/repeat-spread failures; sole voided run `a1-m4-today-dev-16384-r3` caught a real `0.0777` sibling spike).

- **Static LoD correctness repair & cost-profiler / D328 hardening stack landed (`e88d96a29`, `436a5030d`; D464):**
  - `static-lod-e3-fix` (`4466baa66` → `e88d96a29`): reproduces adviser's `eps_node=0.001, theta_0=0.041` counterexample compiled ([repro_before.json](/mnt/workspaces/Cells/static-lod-e3-fix-20261202/repro_before.json), `19.86×` budget), tightens E3 to collective `delta_init_node <= epsilon_node`, adds passive-buffer (`m_b>0, m_i=0`) and post-active frozen bound-pool retention to collective E1 (Round 1 B1), enforces `delta_init_node + switch_bolus_node <= epsilon_node` on `K_M`-switching boluses (Round 1 B2), and updates `STATIC_LOD_CONTRACT_DESIGN.md` & `LAW` metadata. Non-builder Round 2 independent re-review ([REVIEW_ROUND2.md](/mnt/workspaces/Cells/static-lod-e3-fix-20261202/review/REVIEW_ROUND2.md)) **`APPROVE`** (`51/51` adversarial ODE cases PASS/OK, `0` breaks, cold D148 static-absence `2/2` bitwise identical).
  - `cost-and-d328-hardening` (`7ae256131` → `436a5030d`): hardens `scripts/profile_world_cost.py` (`--require-quiet`, strict voiding on `quiet_met != True`, non-zero exit, or missing sibling/steal/`cpu_over_wall` monitors, `Window valid` / `Repeats valid` columns, extended `selftest`), fixes D328 factor-width term in `species_reactions.fixed_working_size`, and refreshes `CURRENT_PLAN.md` & `FEATURE_REQUESTS.md`.
  - [Warm Lane A full `src/` stack gate](/mnt/workspaces/Cells/gate-static-lod-cost-stack-20261202/out/gate/gate.log) **PASS (`done=0`, `28 min`)**: `preflight` 0, `ruff` 0 (`5` files), IDs `11,974 → 11,976` (`+2`), pre-lock `9/9` (`207 s`, cold `0`), `crossrev` `11/11` identical (`169 s`, cold `0`), Tiers 1+2 `527/527` `0 changed` (`1,157 s`, cold `0`), warm G1 `113/113` identical (`183 s`, cold `0`), privacy `0/0/0/0`.

## 2 December 2026

- **`rotary-load-v3` (FR-61, FR-62) passed registered judgement & independent code-blind check (`rotary-load-v3-registered-2026-12-02` at `20ac6c5a0`; D463):**
  All 5 pre-registration tags frozen & pushed (`criteria = f071ea83b`, `references = 1fc4e6910`, `judge = edfff2666`, `registered = 20ac6c5a0`, `strings = 6931de6c0`). All `62/62` strictly cold registered runs completed & sealed (`done=0`, `1,329.1 s` wall, `cold_check: jax_cache_entries = 0`, `50/50` non-plant runs with `0` stops, `7/7` stop-path plants refused, `5/5` completing plants completed). Frozen tagged judge ([judge_summary.json](/mnt/workspaces/Cells/rotary-load-v3-registered-20261202/judge/judge_summary.json)) and fresh two-phase code-blind independent checker ([CHECKER_REPORT.md](/mnt/workspaces/Cells/rotary-load-v3-checker-20261202/CHECKER_REPORT.md), `CHECKER-RECOMPUTATION-SHA256 = d7a90dff...`) agree with `0` discrepancies across all `16,740/16,740` entries (`16,690` readouts + `50` `D` across Arms 3–6), `22/22` plants CAUGHT (incl. D453 `P22` at `4.45e6×`), `retry_owed = []`, strict 80-digit C0 `0/0/0/0/0` (`38,863` fields, `max_rel = 1.82e-40`), `4,495/4,495` snapshot files & `10/10` AST engine constants verified, and `2,124/2,124` two-process restart bit-for-bit identical — **`FR-61 = PASS`, `FR-62 = PASS`** within registered generic-rotor CPU scope. Failed `rotary-load-v1` (D439, D441) and failed `rotary-load-v2` (D459) stay permanently on record.

- **B3 Item 2 executable Static LoD pair `cells.operator_representation.site_uptake_saturable_sink@1` landed (`7253576e5`, tag `static-lod-site-sink-landed-2026-12-02`; D462):**
  Static, opt-in, definition-time lowering of `site_occupancy@1` into `scheduled_species_exchange@1` saturable sinks with zero device kernel edits and zero `site_*` leaves on full reduction (`10e7ab04c`, 19 files incl. folded `tests/test_tiers.json`). Evidence: sealed Phase-1 blind references (`REF-SHA256SUMS`, `cells_imports=[]`), [Phase-2 independent acceptance](/mnt/workspaces/Cells/static-lod-acceptance-20261202/REPORT.md) (`VERDICT: PASS`, coarse vs 60-digit `R-qss` `5.4e-17`–`2.2e-16`, $\varepsilon$-ladder orders `0.993–0.994`, `21/21` §4 refusals, `6/6` plants `P1`–`P6` caught at `6.7×–22.0×`, cold D148 static-absence `3/3` worlds 100% bitwise identical, `total_jax_cache_entries=0`), cold Tier-2 measurements (`61.43 s` mixed, `71.35 s` runs), and [warm Lane A full gate](/mnt/workspaces/Cells/gate-static-lod-20261202/out-v2/gate/gate.log) (`done=0`, IDs `11,966 → 11,974`, `11/11` crossrev `166 s`, `527/527` Tiers 1+2 `0 changed` `1,168 s`, `113/113` warm G1 `191 s`, all cold checks `0`, privacy `0/0/0/0`).


- **Spatial Replay v2 recorder `0.2.0` follow-up landed (`acad935e4`, tag `spatial-replay-recorder-0.2.0-landed-2026-12-02`; D461):**
  3 files (`81763aa23`: curves over topology epochs in frozen rev 1.6, mandatory `visibility`, `producer_source(...)`, proposal-name refusals; zero diff in validator/contract and zero `visualizer/` files). Evidence: `24/24` local tests (`12.42 s`), privacy `0/0/0/0`, and [warm Lane A full gate](/mnt/workspaces/Cells/gate-spatial-replay-recorder-020-20261202/out/gate/gate.log) (`done=0`, `1,675 s`, IDs `11,955 → 11,966`, `11/11` crossrev `154 s`, `525/525` Tiers 1+2 `0 changed` `1,119 s`, `113/113` warm G1 `173 s`, all cold checks `0`).


- **X2 turned-rotor solve-share floor fix landed (`5f8ed90a9`, tag `x2-rotor-solve-floor-landed-2026-12-02`; D460):**
  Host-side static-switched `rotor_solve_floor` / `rotor_solve_floor_at` in `src/cells/execution/energy_check.py` + `runner.py` (`None` statically on non-rotor and free-rotor worlds; exact `transporter.py:3083` `SOLVE_SHARE` floor on turned-rotor worlds). Evidence: `tests/unit/test_step_doubled_energy_windows.py` (`7/7`, incl. exact D459 `P h=0.0625` 16-step pass + bitwise restart + `1e-12*F` order-condition plant & `1e-10*F` step-1 plant), [cold D148 static-absence](/mnt/workspaces/Cells/x2-rotor-solve-floor-d148-20261202/x2_compare.json) (`4/4` bitwise identical, cold `0`), and [warm Lane A full gate](/mnt/workspaces/Cells/gate-x2-rotor-solve-floor-20261202/out/gate/gate.log) (`done=0`, `1,621 s`, `11/11` crossrev `155 s`, `525/525` Tiers 1+2 `0 changed` `1,096 s`, `113/113` warm G1 `180 s`, all cold checks `0`).

- **`rotary-load-v2` (FR-61, FR-62) judged & independently checked — `FR-61 = FAIL`, `FR-62 = FAIL` on `P h=0.0625` X2 step 1 (`rotary-load-v2-registered-2026-12-01` at `2c8a256ef`; D459):**
  All `62/62` cold runs sealed (`cold_check=0`). Tagged judge (`92c6bb39e`, [judge_summary.json](/mnt/workspaces/Cells/rotary-load-v2-registered-20261201/judge/judge_summary.json)) and fresh independent checker (`f3de1b95...`, [CHECKER_REPORT.md](/mnt/workspaces/Cells/rotary-load-v2-checker-20261201/CHECKER_REPORT.md)) agreed on `16,582/16,582` entries (`0` discrepancies, `7/7` provenance checks PASS): `49/50` non-plant runs PASS, `16,438/16,438` produced readouts PASS, `0` clamp violations (`max_gap=4.56e-5`), `22/22` plants (`P1`–`P22` incl. D453 `P22`) CAUGHT, `0` retries owed; sole failure is honest Arm 3 run `P h=0.0625` stopping at X2 step 1 (`ratio = 1.331`, rotor `t.solved` vs cycle `t.j` constant-rate residual omitted from X2 floor). Checker also isolated a correlated 28-digit `Decimal` import truncation bug (`TWO_PI`/`U`) in references + judge C0 (`0` impact on binary64 scoring). Permanently kept on record beside `rotary-load-v1` (D439, D441).
- **Spatial Replay v2 Milestone 0 landed (`7f0d364004bc`, tag `spatial-replay-m0-landed-2026-12-02`; D458):**
  7 engine/validation/test files (`2429ebdba` rev 1.6 + `9eb9769ed` `norm_of()` sequential sum, 0 `visualizer/` files). Evidence: [warm Lane B full gate](/mnt/workspaces/Cells/gate-spatial-replay-m0-20261201/out-9eb9769ed/gate/gate.log) (`done=0`, `11/11` crossrev `458 s`, `525/525` Tiers 1+2 `0 changed` `1,788 s`, `113/113` warm G1 `292 s`, cold `OUT` checks `0`) and validated rev-1.6 M0 source package (`/mnt/workspaces/Cells/spatial-replay-m0-rev16-20261201/m0-source-package-9eb9769ed/package`, `73,689` bytes, `readable: true`, `problems: []`).

## 1 December 2026

- **FR-59 Q2(a) true-zero Landing 2 landed (`028172347`, tag `fr59-landing-2-2026-12-01`; D436, D457):**
  `cells.cycle.nak_atp_mass_action_nonnegative@1` + narrow-scope `initially_empty` (`species_registry.check_background` hardened, composite `empty_row_rate` projection fixed). Evidence: [D148 v2](/mnt/workspaces/Cells/fr59-landing2-d148-20261201/d148-out-v2/compare.json) (`19/19` bitwise, `4/4` X2), [v1 acceptance](/mnt/workspaces/Cells/fr59-landing2-acceptance-20261201/verdict.json) (`FAIL` on `F1`, preserved) + [v2 re-acceptance](/mnt/workspaces/Cells/fr59-landing2-acceptance-20261201/verdict_v2.json) (`PASS`, `47/47` refusals, `6/6` plants incl. ledger-preserving work/heat shift caught only by outside $W$/$Q$ refs), and [warm full gate](/mnt/workspaces/Cells/gate-fr59-landing2-20261201/out-v2/gate/gate.log) (`done=0`, `2,614 s`, `11/11` crossrev, `523/523` tiers `0 changed`, `113/113` G1 in `296 s`, cold `OUT` checks `0`).
- **`mt1b-step-row` landed (`82335874e`, D457):** first warm full gate (`2,199 s`, warm Tiers 1+2 `1,209 s` = `2.51×` vs `3,038 s` cold, `11/11` crossrev, `522/522` tiers `0 changed`, `113/113` G1).
- **`rotary-load-v2` references & judge tagged + two-stage rehearsal passed (`103db5192`, `92c6bb39e`; D453, D457):** Stage 2 invented rehearsal `4,346/4,346` honest PASS (`22/22` plants, `15/15` `§4` faults, `0` clamps); Stage 1 `48+8+8` scan `124/124` honest PASS (`0` clamps `max_gap=4.16e-14`, `10/10` engine plants caught).
- **Qualified A2/R4/cost stack landed (`d9615afe0`, tag `a2-r4-cost-stack-landed-2026-12-01`; D321, D454, D456):**
  Landed `speedup-r4-configure-caches` (`4102f6fe8`) → `a2-gate-speed` (`15ac75d18`) → `cost-campaign` (`d9615afe0`) in strict dependency order. Cold Lane A stack gate passed (`done=0`: `11/11` crossrev identical, `522/522` Tiers 1+2 `0 changed`, `113/113` G1 identical, all cold checks `0`, privacy `0/0/0/0`). Activates qualified D321 Step 2 warm CPU gate default (`2.52×` G1-plus-tier replay speedup) while keeping `measure`, nightly, weekly, FR sets, and registered runs cold, and lands `scripts/profile_world_cost.py` on `main`.
- **B3 docs consolidation & D142 Static LoD design landed (`b1396d5d0`; D454, D456):**
  Published [VESICLE_PORES.md](docs/VESICLE_PORES.md) and [STATIC_LOD_CONTRACT_DESIGN.md](docs/STATIC_LOD_CONTRACT_DESIGN.md) (`66/66` guards, privacy `0/0/0/0`).
- **`rotary-load-v2` criteria tagged (`rotary-load-v2-criteria-2026-12-01` at `558ce483e`; D453, D456):**
  Independent pre-tag review verified all 5 arithmetic paths and P1–P22 discrimination (`>= 130×`, `/mnt/workspaces/Cells/rotary-load-v2-pretag-review-20261201/REVIEW.md`) and signed off `APPROVE TO TAG`.
- **D453 rotor closure fix landed (`9bd987c41`, tag `d453-rotor-closure-landed-2026-12-01`; D453, D455):**
  Shared `"larger, clamped"` `close_one_way` fix across all five callers (records & labels) + `Binary64 domain` XLA:CPU FTZ/DAZ docstring (`src/cells/numerics/one_way_split.py`) + FR-50 design §2.1 update. Landed separately attributable before A2/A3 speed changes.
  - Evidence: [39-world D453 round](/mnt/workspaces/Cells/d453-round-20261130/d453-verdict.json) (`39/39` PASS), [261 derivative programs](/mnt/workspaces/Cells/d453-round-20261130/deriv-compare.json) (`0 differ`), 3 D327 probes & `342/342` targeted + Tier-3 pytest, [independent acceptance verdict](/mnt/workspaces/Cells/d453-acceptance-20261130/verdict.json) + [independent disposition](/mnt/workspaces/Cells/d453-acceptance-20261130/DISPOSITION.md) (`0` engine blockers), [FR bitwise landing set](/mnt/workspaces/Cells/d453-round-20261130/fr-landing/fr-landing/verdict.json) (PASS, cold `0`), and [full cold Lane A landing gate](/mnt/workspaces/Cells/d453-gate-20261130/out/gate.log) (`done=0`, `4,292 s` total, `11,879` IDs identical, `11/11` crossrev, `522/522` tiers 1+2 `0 changed`, `113/113` G1 identical, all cold checks `0`).
- **A1 disk & worktree cleanup completed (D454, D455):** recovered `12 → 35–38 GiB` free on `/dev/nvme0n1p1` (`465 → ~348` worktrees).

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

- **`rotary-load-v2` (FR-61, FR-62; D459):** failed Arm 3 solely on `P h=0.0625` X2 step 1 (`ratio = 1.331`, rotor `t.solved` vs cycle `t.j` root-solve residual omitted from X2 floor); `49/50` non-plant runs PASS, `16,438/16,438` produced readouts PASS, `0` clamps, `22/22` plants CAUGHT; independent checker confirmed (`0` discrepancies) and also isolated a correlated 28-digit `TWO_PI`/`U` C0 bug.
- **`rotary-load-v1` (FR-61, FR-62; D439, D441):** failed arm 3 (`reverse` C3.1 at h = 1/256); diagnosed D442; D453 fix landed (`9bd987c41`).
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
