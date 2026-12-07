# Current plan (as of 2026-12-06, post-D473)

Status: **active operational view ([D454–D473](DECISIONS.md)).** Supersedes the pre-reset working order (D145, D156, D214; archived in [CURRENT_PLAN_BEFORE_2026-11-30.md](history/CURRENT_PLAN_BEFORE_2026-11-30.md) and [DECISIONS_D001_D400.md](history/DECISIONS_D001_D400.md)).

- **What this file owns:** the active execution order, parallel engineering tracks, completion criteria, and paused/parked queues.
- **Where other state lives:** current run status and landings in [PROGRESS.md](../PROGRESS.md); per-feature status in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md); long-term milestones in [ROADMAP.md](ROADMAP.md); governance and gate rules in [AGENTS.md](../AGENTS.md).

## Operating principle (D454)

Repository cleanup, gate-speed engineering and process improvements (**A1–A4**) proceed **in parallel** with active science (**B1–B3**). Science does not wait for the optimization programme to complete, and scientific engine changes remain separately attributable from speed or tooling changes.

## Active science order (B1–B3)

### B1 (closed 2026-12-02): `rotary-load-v3` (FR-61, FR-62) PASSED on top of D453 & D460 (D449, D453–D455, D459–D460, D463)

- **Engine fixes (landed):**
  - D453's shared, in-place `"larger, clamped"` rule across all five callers of `close_one_way` landed separately attributable on `main` at `9bd987c41` (`d453-rotor-closure-landed-2026-12-01`; D455), with 39/39 D453 round, 261 identical derivative programs, independent acceptance + independent disposition (0 engine blockers, XLA:CPU subnormal FTZ/DAZ domain documented), FR bitwise landing set, and full cold Lane A gate (`done=0`).
  - D460's host-side static-switched turned-rotor solve-share floor in X2 (`cells.execution.step_doubled_energy@1`, `src/cells/execution/energy_check.py` + `runner.py`) landed on `main` at `5f8ed90a9` (`x2-rotor-solve-floor-landed-2026-12-02`; D460), with 4/4 cold D148 static-absence bitwise identical and warm Lane A full gate (`done=0`, `1,621 s`).
- **Permanent failure records (`rotary-load-v1` & `rotary-load-v2`):** both failed `rotary-load-v1` (D439, D441; Arm 3 `reverse` C3.1 closure gap) and failed `rotary-load-v2` (`rotary-load-v2-registered-2026-12-01` at `2c8a256ef`, D459; `49/50` non-plant runs PASS, `16,438/16,438` produced readouts PASS, `0` clamp violations, `22/22` plants caught, sole failure Arm 3 `P h=0.0625` X2 step-1 root-solve residual, plus correlated 28-digit `Decimal` import truncation finding in references/judge C0) stay permanently frozen on record.
- **Passed registration (`rotary-load-v3`, D463):** registered on top of D453 and D460 (`rotary-load-v3-registered-2026-12-02` at `20ac6c5a0`, fresh draw seed, 28-digit C0 finding fixed). All 62 cold runs, frozen tagged judge (`edfff2666`), and two-phase code-blind independent checker (`CHECKER-RECOMPUTATION-SHA256 = d7a90dff...`) agree with `0` discrepancies across `16,740/16,740` entries, `22/22` plants caught, `retry_owed = []`, strict 80-digit C0 `0/0/0/0/0` (`38,863` fields), `4,495/4,495` snapshot files & `10/10` AST constants verified — **`FR-61 = PASS`, `FR-62 = PASS`** within registered generic-rotor CPU scope.

### B2 (landed 2026-12-01): FR-59 Q2(a) true-zero Landing 2 (D436, D443, D454, D457)

- Landed on `main` at `028172347` (`fr59-landing-2-2026-12-01`): `cells.cycle.nak_atp_mass_action_nonnegative@1` + narrow-scope `initially_empty` on top of Landing 1 (`d299b46f`, `cells.heat.exact_free_energy_heat@1`), passing D148 static-absence (`19/19` bitwise, `4/4` X2), independent v2 re-acceptance with outside heat/work references (`47/47` refusals, `6/6` plants; v1 `F1` crash fixed and preserved), and warm full gate (`done=0`, `2,614 s`).

### B3 (active queue): Architecture, scaling, backlog and GPU policy (D299, D430, D454–D473)

1. **Minimum D299 item 3 CPU cost campaign (complete, audited & recomputed `36/36`; D465, D467):** `scripts/profile_world_cost.py` landed at `d9615afe0` (D456), hardened at `436a5030d` (D464), and fixed for `window_device_row_check_seconds` double-counting at `545797142` (D467); untimed triples (`3a–3g`) and the strictly cold timed core campaign (`/mnt/workspaces/Cells/d299-cost-20261201/TABLES.md`, non-destructively recomputed in `TABLES_RECOMPUTED_20261203.md` with `36/36` additivity) passed direct on-disk hardened audit (`84/85` valid; sole voided run `a1-m4-today-dev-16384-r3` caught a `0.0777` sibling spike). Provides the measured CPU baseline for FR-43 sparse reaction layout and packed GPU / GH200 planning.
2. **Executable static level-of-detail pair (landed & hardened; D299 item 4, D301, D456, D462, D464):** [STATIC_LOD_CONTRACT_DESIGN.md](STATIC_LOD_CONTRACT_DESIGN.md) (`b1396d5d0`) and `cells.operator_representation.site_uptake_saturable_sink@1` (`7253576e5` D462, hardened at `e88d96a29` D464) are on `main` — static, opt-in, definition-time lowering of `site_occupancy@1` into `scheduled_species_exchange@1` saturable sinks through one physical interface (never runtime switching), enforcing collective E1 with passive-buffer and post-active frozen bound-pool retention, collective E3 (`delta_init_node + switch_bolus_node <= epsilon_node`), `21/21` named refusals, `6/6` plants caught, `51/51` Round 2 adversarial ODE stress cases (`0` breaks, `APPROVE`), cold D148 static-absence bitwise identity, and warm Lane A full gates (`done=0`).
3. **Profiling-led scaling (Rank #1 FR-43 sparse reactions LANDED `a940280c8` D466; Rank #2a cost/preflight fix LANDED `545797142` D467; Rank #2b `vector_windows` selective `SharedLeaf` LANDED `b9484bc7e` D469):**
   - Rank #1 (`a940280c8`, tag `fr43-sparse-reactions-landed-2026-12-03`): D328 factor-width `fixed_working_size` (`436a5030d`) and per-entry sparse `[R, M]` reaction layout deliver **`206.14×`** speedup at `K=1024` (`636.8 → 3.09 ms/step`, `215×` smaller layout) and **`26.64×`** at `K=256` (`30.1 → 1.13 ms/step`), **`0 ULP` bitwise identical** (`113/113` G1, `527/527` Tiers 1+2, `done=0`).
   - Rank #2a (`545797142`, D467): `profile_world_cost.py` double-count fix, `batched_worlds_study.py` preflight subtraction, and weakref `_PARSED_SPECS` fast path delivering `10.78×` (`W=16` plan) / `13.80×` (`W=4` run) preflight speedup with `11/11` crossrev and `113/113` G1 bit-for-bit identical.
   - Rank #2b (`b9484bc7e`, D469): selective `SharedLeaf` (`>= 256 KiB`) `in_axes=None` sharing and `device_stack` identity fast-path in `vector_windows.py` delivering `-86.5% to -90.9%` arg bytes, `-1.70 GB` (`-40.4%`) XLA memory, `-1.88 to -1.92 GiB` Peak RSS, and `1.22×–1.31×` hetero execute speedup at `W=16–64` (`11/11` crossrev, `527/527` Tiers 1+2, `113/113` G1 equal, `done=0`).
   - **FR-71 (`4bb93a34b`, D472):** generalized CPU IMEX composition of `>= 1` `ion_rotary_step@1` rotors, monoprotic rapid proton buffers (`rapid_proton_buffer@1` or one-ligand monoprotic `rapid_binding@1`, `B >= 1` binders), passive proton leak (`proton_constant_field_leak@1`/`@2`), and `>= 1` passive closed charge-balanced `local_species_reactions@1` reactions with exact multi-binder $\Delta S_c$, `0` new `LAYOUT_FIELDS`, `11/11` `crossrev`, `527/527` Tiers 1+2, `113/113` G1 equal, `done=0`.
   - **FR-73 / FR-74 / FR-75 (`09a34f2e1`, `85623525c`, D473):** CPU `continuation="both"` shared-pool size-threshold division in `cells.model.assembly_lineages@2` (single domain-2 partition, extinct denominator, signed split work, `cells.relations@2` bundles, `status="incomplete"` on slot exhaustion), neutral `initially_empty` finite extracellular rows beside driven `mass_action` `cells.operator.local_species_reactions@1` (`0` new `LAYOUT_FIELDS`), and exact-zero neutral inlets on balanced partial single-node washes (`0 < f < 1`) in `cells.operator.liquid_routing@1` (`11/11` `crossrev`, `527/527` Tiers 1+2, `113/113` G1 equal, `done=0`).
   - Next: **FR-72** (`cells.heat.trapezoid_nonnegative@1` beside public rotors; queued) and **Rank #3** (FR-17 sparse field `int32` pattern slimming / D181+D336 deterministic GPU qualification of composite checks).
4. **FR-39 / FR-31 consolidation (done, D456):** unified as-built design note landed in [VESICLE_PORES.md](VESICLE_PORES.md) (`b1396d5d0`) covering tension-driven pore opening that either reseals after leaking or ruptures.
5. **FR-67 and FR-69:** scheduled by the next concrete lane blocker (FR-67 compliant tube flow checked against FR-57 liquid routing; FR-69 conservative bulk–surface binding and lateral membrane diffusion).
6. **FR-68:** thermodynamic consistency follow-up on standard potentials, declared sources/conditions, and cycle closure.
7. **GPU policy:** judged runs and reported timings require qualified deterministic GPU settings (such as XLA's deterministic flag where qualified, D181/D430); retain existing refusals for unqualified GPU paths (including composite device row checks, D336/D380).

### Spatial Replay v2 (M0, Recorder `0.2.0` & `visualizer` viewer ALL LANDED on `main`; D455–D458, D461, D465, D467, D468, D470, D471)

- **Milestone 0 (`7f0d364004bc`, D458)**, **recorder `0.2.0` (`acad935e4`, D461)**, **`visualizer` Spatial Replay v2 viewer/packager/reader (`49bd9e5a8`, D465)**, **declarations/laws/cards refresh (`abcf7dfc7`, D467)**, **Shared state layer return + archived source links (`5344b1f55`, D468)**, **dynamic Engine-map `lean/claims.json` read (`676ca3c78`, D470)**, and **software-drawing frame budget + restated adapter test + `49` source link fixes (`5e9e90dee`, D471; `999/1,005` tests, `120/120` browser scenarios / `2,831` checks)** are all on `main`. Pre-reset `CURRENT_PLAN.md` is archived at [CURRENT_PLAN_BEFORE_2026-11-30.md](history/CURRENT_PLAN_BEFORE_2026-11-30.md).

## Parallel engineering and process tracks (A1–A4 — landed on `main`, D454–D458)

| Track | Status & landed deliverables | Standing guardrails |
| --- | --- | --- |
| **A1 — Hygiene** | **Landed (D455):** `rotor-closure-fix` saved & landed (`9bd987c41`); 119 verified finished worktrees removed; retired `agent-work/` verified and removed; `git worktree prune` and `git gc` completed (+25–26 GiB initially freed) | Preserve active, dirty, locked, unmerged or detached work, unique commits, frozen evidence, `visualizer`, and `fr70-build` |
| **A2 — Gate speed** | **Landed (`d9615afe0`, tag `a2-r4-cost-stack-landed-2026-12-01`; D456):** `speedup-r4-configure-caches` (`4102f6fe8`) + `a2-gate-speed` (`15ac75d18`) + D321 Step 2 concurrent two-lane/two-tree replay (`2.52×` G1-plus-tier replay speedup) activated qualified warm CPU gate default (`GATE_JAX_CACHE=shared`); subsequent warm full gates measured `1,525–3,267 s` | Keep `test_tiers.py measure`, cold nightly/weekly controls, FR landing sets, and registered/judged runs cold; preserve `SNAPSHOT.json` checks; any new executable cache requires complete keys, bounded memory and explicit reset |
| **A3 — Scope pilot & leases** | **Landed (`15ac75d18`, D456):** observational leaf-`src/` shadow pilot (`scope.py shadow-select`/`shadow-audit`) and coordinated idle-core leases (`scripts/gates/core_lease.py`) on `main` | Full coverage retained for shared numerical, execution, registry, contract and accounting changes and uncertain dependencies; preserve lane and timing isolation |
| **A4 — Acceptance & docs reset** | **Landed (`6b82af179`, D454):** risk-based acceptance; [VALIDATION_HARNESS_DESIGN.md](VALIDATION_HARNESS_DESIGN.md); UTC-date-only `DECISIONS.md` entries; nightly-owned quiet tier timings; archived monolithic logs and refreshed operational docs | Preserve D430's scope for identities/closed forms and independent references + advance criteria for new dynamics; retain scientific independence and durable evidence under `/mnt/workspaces/Cells` |

## The central abstraction: shared physical state

When two mechanisms affect the same physical thing, they must change the same state.
Examples:
- a channel assembled by the molecular machinery joins the population that membrane
  transport uses;
- water movement changes the concentrations that transport and reactions see;
- division partitions those same inventories.

The ownership contract to make explicit, consolidating the division design's entities:

| Entity | Primary state it owns | What other mechanisms contribute |
| --- | --- | --- |
| Compartment | Material amounts, volume, fixed-charge background | Reactions, transport, synthesis, removal, water movement |
| Membrane domain | Area, capacitance, location and orientation | Insertion, retrieval, deformation, partition |
| Functional-unit population | Identity (catalogue reference), abundance, internal state | Assembly, trafficking, turnover, regulation, inheritance |
| Contact | Endpoints, geometry, junction abundance, gate state | Formation, closure, remodelling, topology changes |
| Cell and lineage | Stable identity, membership, ancestry | Birth, division, replacement, death |
| Extracellular environment | Its own material, geometry and boundary conditions | Secretion, uptake, diffusion, external supply |

**How contributions combine** is checked when a model is built:
- fluxes add;
- availability factors multiply;
- an event may replace a value, but books what it removed and supplied;
- every derived observation has exactly one declared owner.

## Current platform baseline (as of 2026-12-06, post-D476)

- **Core architecture & IDs:** unified modular tissue model `cells.model.resolved_pump_tissue@3`, composite `cells.model.resolved_pump_composite@1`, law/operator/representation registries, declarations manifest (`cells.declarations@3`), plain-language library pages (`docs/library/`), run-view writer (`cells.run_view@1`), Spatial Replay v2 recorder & validator (`0.2.0`, frozen contract rev 1.6, D458/D461), relationship tables (`cells.relations@1`), and clean post-legacy-cleanup `cells.<family>.<name>@major` IDs (D390).
- **Qualified & landed mechanism highlights (CPU, each within its registered/accepted scope):**
  - **Compartments, chemistry & binding:** FR-1 closed compartments, FR-3 site occupancy, FR-4/5 pH & state-conditioned transfer, FR-10 bath schedules, FR-24/26/28 site rates/replacement/wall sites, FR-43 shared inventories (1,024 species, shared pools, integer units + co-writers), FR-45 multi-ligand site competition, FR-49 four-way compartment composition (H/L/B/C1/C2/C4), FR-65 turnover & coupling beside changing volume, FR-71 generalized monoprotic proton buffer + ion-coupled rotor + proton leak + passive reaction composition (`4bb93a34b`, D472), FR-72 non-negative trapezoid heat + companion work booking beside public rotors (`36dd9de28`, D475), FR-74 neutral `initially_empty` finite extracellular rows beside driven mass-action reactions (`85623525c`, D473), executable Static LoD pair `cells.operator_representation.site_uptake_saturable_sink@1` (D462).
  - **Transport, routing & labels:** FR-54 & FR-57 `liquid_routing@1` (diffusion + prescribed advection; `scheduled_compartment_wash@1` retired at `72351c6d`, D437), FR-75 exact-zero neutral partial-wash inlets (`85623525c`, D473), FR-33 regional readouts, FR-38 RNA release (v2 & v3 passed; closed), FR-42/44 neutral arrival labels, FR-50 one-way transfer records (phases 1 & 2, updated under D453), FR-52 passive cohorts, FR-58 exchangeable-group labels (L1 & L2 + follow-up; closed), FR-59 Landing 1 exact charged heat booking (`d299b46f`, D443) and Landing 2 `nak_atp_mass_action_nonnegative@1` + narrow-scope `initially_empty` (`028172347`, D457), FR-60 scheduled state-energy work, FR-66 passive fluorescence reader.
  - **Channels, fields & mechanics:** BETSE parity on `@1`–`@3` (CPU and L4), FR-15 S1/P2, FR-17 stage 1 sparse field solver (slimmed under Rank #3 `606aae27b`, D476: `int32` indices + `<= 3`-band exact-DP level partitioning, `5.68×` smaller plans, `1.57×` CPU / `1.38×` L4 step speedup, `0 ULP`), FR-34 channel readouts, FR-51 two-mode voltage block, FR-64 declared voltage shift, FR-8 rung 1 long-duration mode (fine-window executor + implicit conductances), 2D vertex mechanics (MG1), prescribed division operators (S2–S5a).
  - **Origin of life & assemblies:** OL1–OL3, OL5, and OL6 deterministic representation (`cells.assembly_representation.rate_equations@1`; OL4 designed only, D245/D247, not built), FR-20/21/22/35 washout/shell/checkpoint/withdrawal, FR-31 rupture Phase A, FR-39 Phase B Landings 1 & 2 (permeating lumen + pore episodes; consolidated in [VESICLE_PORES.md](VESICLE_PORES.md)), FR-46/47/48 inner-face binding, deterministic shell washes, lumen standard potential, FR-56 temperature-dependent lipid footprint, FR-73 `continuation="both"` shared-pool size-threshold division (`09a34f2e1`, D473).
- **Test gates & cadence:** `scripts/gates/gate.sh` and `stack.sh` with qualified warm CPU cache default (D321 Step 2, D456) and `strace`-verified non-`src/` selection (D358); `tests/test_tiers.json` holds 317 Tier 1 + 210 Tier 2 (`527` Tiers 1+2) and 96 Tier 3 files; warm full gates run in ~25–55 min (`1,525–3,267 s`), nightly cold full tiers 1+2 (`02:30 UTC`) owns quiet tier timings and scope-map refreshes, and Tier 3 runs weekly Sundays `04:00 UTC` (D396).

## Paused, parked and held items

- **Paused — Xenopus (XC) lane (D452):** all XC work paused by user direction. FR-70 is held on `fr70-build` (preserved under A1; staged snapshots and rehearsal traces must be re-frozen on resume after D453/D460); XC2 search and option A (stopped by its gate, D451) stay stopped.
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
