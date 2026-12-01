# Current plan (as of 2026-11-30, post-D454)

Status: **active operational view ([D454](DECISIONS.md)).** Supersedes the 12–17 November working order (D145, D156, D214; archived in [DECISIONS_D001_D400.md](history/DECISIONS_D001_D400.md)).

- **What this file owns:** the active execution order, parallel engineering tracks, completion criteria, and paused/parked queues.
- **Where other state lives:** current run status and landings in [PROGRESS.md](../PROGRESS.md); per-feature status in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md); long-term milestones in [ROADMAP.md](ROADMAP.md); governance and gate rules in [AGENTS.md](../AGENTS.md).

## Operating principle (D454)

Repository cleanup, gate-speed engineering and process improvements (**A1–A4**) proceed **in parallel** with active science (**B1–B3**). Science does not wait for the optimization programme to complete, and scientific engine changes remain separately attributable from speed or tooling changes.

## Active science order (B1–B3)

### B1 (active now): Rotor closure fix and `rotary-load-v2` (D449, D453, D454)

- **Engine fix (`rotor-closure-fix`):** apply D453's shared, in-place `"larger, clamped"` rule across all five callers of `close_one_way` (records and labels), superseding FR-42 stage 2's one-sided rule and D327 ruling 3 (and updating FR-50 design §2.1 in the same landing).
- **Attribution & acceptance:** keep separately attributable from A2/A3 speed changes; satisfy D453's advance pass rule for changed worlds (non-record/label fields and gaps bitwise, `forward − reverse` meeting net, each record within recorded gap of base, label closure holding) plus fresh independent acceptance (exact forward/reverse reference at held drive and fine step, `F_t = B_t` tie case host-vs-compiled, and three planted faults).
- **Successor registration (`rotary-load-v2`):** the failed `rotary-load-v1` verdict (D439, D441) stays permanently on record. After the fix lands, run `rotary-load-v2` as a new registration with redrawn worlds bound before reference outputs exist, a rounding bound re-derived for the new closure with every inherited rounding swept and independently verified pre-tag, a rehearsal on the failing-shape scan, and disclosure of v1 exposure.

### B2 (next): FR-59 Q2(a) true-zero Landing 2 (D436, D443, D454)

- Build FR-59 Q2(a) true-zero Landing 2 (reversible transport into an initially empty finite ion pool) within narrow scope on top of Landing 1 (`d299b46f`, `cells.heat.exact_free_energy_heat@1`).
- Verify against independent heat and work references (preserving D430/D436's outside-reference rule where the energy ledger itself becomes an identity); tag protocol after Q2 with no registered world stepped before its tag.

### B3 (subsequent queue): Architecture, scaling, backlog and GPU policy (D299, D430, D454)

1. **Minimum D299 item 3 CPU cost campaign:** P0 rerun under the timing lock plus the core timing table on quiet cores (accuracy labelled by class where no independent reference exists; sibling-busy figures voided). Packed GPU planner and GH200 work wait for these CPU numbers.
2. **Executable static level-of-detail pair (D299 item 4, D301):** site binding against exchange's saturable sink through one physical interface — opt-in at definition time (never runtime switching), declared validity envelope and error budgets, out-of-envelope refusal, and one-writer conservation check.
3. **Profiling-led FR-43 scaling** (with FR-59 progressing alongside).
4. **FR-39 / FR-31 consolidation (done):** unified as-built design note landed in [VESICLE_PORES.md](VESICLE_PORES.md) covering tension-driven pore opening that either reseals after leaking or ruptures.
5. **FR-67 and FR-69:** scheduled by the next concrete lane blocker (FR-67 compliant tube flow checked against FR-57 liquid routing; FR-69 conservative bulk–surface binding and lateral membrane diffusion).
6. **FR-68:** thermodynamic consistency follow-up on standard potentials, declared sources/conditions, and cycle closure.
7. **GPU policy:** judged runs and reported timings require qualified deterministic GPU settings (such as XLA's deterministic flag where qualified, D181/D430); retain existing refusals for unqualified GPU paths (including composite device row checks, D336/D380).

## Parallel engineering and process tracks (A1–A4)

| Track | Scope & deliverables | Guardrails |
| --- | --- | --- |
| **A1 — Hygiene** | Save `rotor-closure-fix` active work first; inventory & remove verified finished worktrees; inspect retired `agent-work/` before any deletion; dry-run `git worktree prune` and ordinary `git gc` after space recovery | Preserve active, dirty, locked, unmerged or detached work, unique commits, frozen evidence, `rotor-closure-fix`, `visualizer`, and `fr70-build` |
| **A2 — Gate speed** | Confirmed hygiene fixes + D321 Step 2 concurrent two-lane/two-tree replay → qualified CPU compilation caching in ordinary gates; profile actual XLA compile misses before adding any executable cache; lazy fixture imports, scheduling, equivalent guard optimizations, pre-lock test deduplication | Keep `test_tiers.py measure`, cold nightly control, and registered/judged runs cold; any new executable cache requires complete keys, bounded memory and explicit reset; preserve `SNAPSHOT.json` checks; 2.5× / 4–6× are targets until measured |
| **A3 — Scope pilot & leases** | Bounded shadow-mode pilot of allowlisted leaf-`src/` selection against full gates before activation; coordinated resource leases to borrow idle cores including visualizer capacity when available | Full coverage retained for shared numerical, execution, registry, contract and accounting changes and uncertain dependencies; preserve lane and timing isolation |
| **A4 — Acceptance & docs reset** | Risk-based acceptance; shared validation harness design ([VALIDATION_HARNESS_DESIGN.md](VALIDATION_HARNESS_DESIGN.md)); drop manual `written-at` timestamps; nightly owns quiet tier timings; archive monolithic logs and refresh `AGENTS.md`, `CURRENT_PLAN.md`, `FEATURE_REQUESTS.md`, `PROGRESS.md` | Preserve D430's scope for identities/closed forms and independent references + advance criteria for new dynamics; retain scientific independence and durable evidence under `/mnt/workspaces/Cells` |

## Current platform baseline (as of 2026-11-30)

- **Core architecture & IDs:** unified modular tissue model `cells.model.resolved_pump_tissue@3`, composite `cells.model.resolved_pump_composite@1`, law/operator registries, declarations manifest (`cells.declarations@3`), plain-language library pages (`docs/library/`), run-view writer (`cells.run_view@1`), relationship tables (`cells.relations@1`), and clean post-legacy-cleanup `cells.<family>.<name>@major` IDs (D390).
- **Qualified & landed mechanism highlights (CPU, each within its registered/accepted scope):**
  - **Compartments, chemistry & binding:** FR-1 closed compartments, FR-3 site occupancy, FR-4/5 pH & state-conditioned transfer, FR-10 bath schedules, FR-24/26/28 site rates/replacement/wall sites, FR-43 shared inventories (1,024 species, shared pools, integer units + co-writers), FR-45 multi-ligand site competition, FR-49 four-way compartment composition (H/L/B/C1/C2/C4), FR-65 turnover & coupling beside changing volume.
  - **Transport, routing & labels:** FR-54 & FR-57 `liquid_routing@1` (diffusion + prescribed advection; `scheduled_compartment_wash@1` retired at `72351c6d`, D437), FR-33 regional readouts, FR-38 RNA release (v2 & v3 passed; closed), FR-42/44 neutral arrival labels, FR-50 one-way transfer records (phases 1 & 2), FR-52 passive cohorts, FR-58 exchangeable-group labels (L1 & L2 + follow-up; closed), FR-59 Landing 1 exact charged heat booking, FR-60 scheduled state-energy work, FR-66 passive fluorescence reader.
  - **Channels, fields & mechanics:** BETSE parity on `@1`–`@3` (CPU and L4), FR-15 S1/P2, FR-17 stage 1 sparse field solver, FR-34 channel readouts, FR-51 two-mode voltage block, FR-64 declared voltage shift, FR-8 rung 1 long-duration mode (fine-window executor + implicit conductances), 2D vertex mechanics (MG1), prescribed division operators (S2–S5a).
  - **Origin of life & assemblies:** OL1–OL6 deterministic representation (`cells.assembly_representation.rate_equations@1`), FR-20/21/22/35 washout/shell/checkpoint/withdrawal, FR-31 rupture Phase A, FR-39 Phase B Landings 1 & 2 (permeating lumen + pore episodes; consolidated in [VESICLE_PORES.md](VESICLE_PORES.md)), FR-46/47/48 inner-face binding, deterministic shell washes, lumen standard potential, FR-56 temperature-dependent lipid footprint.
- **Test gates & cadence:** `scripts/gates/gate.sh` and `stack.sh` with `strace`-verified non-`src/` selection (D358); cold four-core timings ~8 min Tier 1 (318 files), ~42.5 min Tier 2 (204 files); nightly cold full tiers 1+2 (`02:30 UTC`) owns quiet tier timings and scope-map refreshes; Tier 3 (96 files) runs weekly Sundays `04:00 UTC` (D396).

## Paused, parked and held items

- **Paused — Xenopus (XC) lane (D452):** all XC work paused by user direction. FR-70 is held on `fr70-build` (preserved under A1; staged snapshots and rehearsal traces must be re-frozen after D453 lands); XC2 search and option A (stopped by its gate, D451) stay stopped.
- **Parked or data-gated:**
  - FR-29 vacuolar proton-return mode (failed registered test; D258, D268);
  - FR-30 homotypic Cx43 voltage kinetics (development-only; undetermined published data; D320, D366, D379);
  - FR-41 vesicle shrinkage retention (awaiting paired tabulated study; D292);
  - FR-51 two-potassium holdout (stopped under §3; external-K arm stays development-only; D391);
  - FR-53 global-ledger rounding allowance (parked until ~10⁴ cells or GPU qualification; D430);
  - FR-55 input-dependent closing rate (closed unless same-patch two-Ca record appears; D390, D394);
  - FR-63 Kv1.5 control-midpoint gap (closed as indication; D423);
  - Mitochondria lane (paused; D268).
- **Deferred / lower priority:** external installed module stage 1 (D185, D214), FR-26 L shared division lifecycle (D268), FR-36 age-selective loss (D273), FEP track (D179), E07-v2 (proposed; D181), GH200 / JUPITER runs (awaiting access and CPU cost table; D430), human cardiac law set (Track E; D184).

## Coordination and limits

A single lead coordinates this checkout with at most seven subagents on disjoint files (D155, D171). Long jobs (≥10 min) launch detached via `scripts/run_detached.sh` with durable logs and artifacts. Full rules for D148 in-place rounds, D308 judge-before-code, D376 privacy scans, D412/D417 X2, D430/D454 risk-based acceptance and Git path-scoped commits live in [AGENTS.md](../AGENTS.md).
