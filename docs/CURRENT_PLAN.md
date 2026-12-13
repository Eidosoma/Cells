# Current plan (as of 2026-12-13, post-D501)

Status: **active operational view ([D454–D501](DECISIONS.md)).** Supersedes the pre-reset working order (D145, D156, D214; archived in [CURRENT_PLAN_BEFORE_2026-11-30.md](history/CURRENT_PLAN_BEFORE_2026-11-30.md) and [DECISIONS_D001_D400.md](history/DECISIONS_D001_D400.md)).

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

### B3 (active queue): Architecture, scaling, backlog and GPU policy (D299, D430, D454–D497)

1. **Minimum D299 item 3 CPU cost campaign (complete, audited & recomputed `36/36`; D465, D467):** hardened `scripts/profile_world_cost.py` and strictly cold timed core campaign (`/mnt/workspaces/Cells/d299-cost-20261201/TABLES_RECOMPUTED_20261203.md`) established the CPU baseline driving Rank #1–#3 scaling.
2. **Executable static level-of-detail pair (landed & hardened; D299 item 4, D301, D456, D462, D464):** [STATIC_LOD_CONTRACT_DESIGN.md](STATIC_LOD_CONTRACT_DESIGN.md) and `cells.operator_representation.site_uptake_saturable_sink@1` (`7253576e5`, `e88d96a29`) are on `main`.
3. **Profiling-led scaling & compensated GPU qualification (Rank #1–#3, D478 & D482 ALL LANDED on `main`):**
   - **Rank #1 FR-43 sparse reactions (`a940280c8`, D466)**, **Rank #2a preflight fix (`545797142`, D467)**, **Rank #2b `vector_windows` selective `SharedLeaf` (`b9484bc7e`, D469)**, and **Rank #3 FR-17 sparse Cholesky `int32` + `<= 3`-band level slimming (`606aae27b`, D476)** are all landed (`0 ULP` bitwise parity).
   - **Binary `TwoSum` tree compensated `total` ledger (`fc2b5d7b9`, D478):** replaced uncompensated global material sums across host & device (`src/cells/numerics/compensated_sum.py`), collapsing the D336 rounding cliff and renewing `C1` (`113/113`, `0` non-`total` diffs).
   - **NVIDIA L4 GPU device row checks & composite vector windows (`1e475e0b2`, D482):** pre-registered cold L4 qualification (`G1`–`G6` PASS) qualified `resolved_pump_tissue@1/@2/@3` and `resolved_pump_composite@1` under dense `@2` and FR-17 sparse `@1` strictly when `XLA_FLAGS` unambiguously sets `--xla_gpu_deterministic_ops=true`; broader/unqualified GPU paths retain fail-closed refusals.
4. **Landed science mechanisms on `main` (FR-68 & FR-71–FR-87, D472–D495):**
   - **FR-71 (`4bb93a34b`, D472) & FR-72 (`36dd9de28`, D475):** buffered proton–rotor–reaction composition and `cells.heat.trapezoid_nonnegative@1` beside public rotors.
   - **FR-73 / FR-74 / FR-75 (`09a34f2e1`, `85623525c`, D473):** both-daughters shared-pool size-threshold division, neutral `initially_empty` finite extracellular rows beside driven reactions, and exact-zero neutral inlets on balanced partial washes.
   - **FR-76 (`ba22c0bd0`, D479) & FR-79 (`f8570d48e`, D488):** bulk kind-schedule expansion and fast vectorized exact NumPy initial-state schedule validation.
   - **FR-77 (`d1f2b11a1`, D479), FR-80 (`c7e972850`, D485) & FR-83 (`068dbebb5`, D489):** face-free neutral bath range up to `5 mM`, buffered held-bath equilibrium thermodynamics, and scheduled buffered held-bath thermodynamics.
   - **FR-78 (`1fdcbf083`, D481), FR-81 (`12d0da14b`, D486), FR-85 (`c2ebd3258`, D490), FR-87 (`405f0a28e`, D495) & FR-88 (`0e8d3a4eb`, D497):** joint reciprocal SPD viscous rotor loads, `cells.cycle.ion_rotary_serial@1`, rotor composition with `scheduled_bath_composition@1` and `liquid_routing@1`, piecewise-constant scheduled rotor `direction` gear/sense, scalar `drag`, and coupled SPD `rotor_coupling_controls`, and compile-once live event-time public motor, moving-port, and propulsion control (`cells.execution.live_session.LiveMotorSession`) with prescribed-prefix preservation, `GrandResistanceCoupling`, and FR-84 Phase 2b composition.
   - **FR-82 (`eaaa5be6e`, D488), FR-86 (`ed8c46b46`, D493), FR-68 (`e730ade68` D488, `2fb72899c` D493) & FR-89 (`e4b1ed8a3`, D497):** exact integer `Affine` and `Linear` stoichiometry counts, parameterized `MonomialRate.share`, five configurable bioenergetic cycle laws (including `cells.cycle.proton_coupled_multi_atp_synthase@1`), pure-host standard-potential provenance / exact rational Farkas simplex joint-feasibility certification (`python -m cells audit-thermodynamics`), and reversible `"common_modular"`/`"independent"` saturable, allosteric, and Horiuti–Boreskov affinity-share passive intracellular metabolic kinetics (`ExtendedLocalSpeciesReactions`) composing with buffers, rotors, FR-83, and FR-84 Phase 2b.
   - **FR-84 Phase 1 (`2730fb2f3`, D491; hardened `d8d1a717b`, D493), Phase 2a (`d3339c177`, D494), Phase 2b (`20f074ad2`, D496) & Phase 2c (`f0ad458b4`, D497):** conservative moving-cell ↔ 3D continuum field exchange (`cells.operator.continuum_field_exchange@1` + `src/cells/numerics/continuum_grid.py`), spanning single-cell disjoint neutral ports (Phase 1), 32+ overlapping moving neutral cells via Law A* volume-partitioned simultaneous finite staging & canonical scatter (Phase 2a), buffered/charged 3D exterior voxels with Exact Fractional-Volume Well-Mixed Return, facilitated buffered diffusion ($D_H = D_B$, $D_B = 0$, $D_H \neq D_B$), two-plate membrane capacitance under uniform $\phi_o \equiv 0$, liquid-junction envelope, and electrogenic/rotary continuum ports (Phase 2b), and opt-in `(x, y, z)` `face_flux_readout` & increment-form `finite_reservoir` box boundary faces (Phase 2c; XLA FMA port-evaluation barrier landed in `0e8d3a4eb`).
   - **FR-39 / FR-31 consolidation (done, D456):** unified in [VESICLE_PORES.md](VESICLE_PORES.md).
5. **Next queue (post-D501, 2026-12-13):**
   - **Completed (D496–D501):** Wave 2 engine scope (`FR-84` Phases 2b & 2c, `FR-89`, `FR-88`) + FR-89 float64 overflow/XLA FTZ repair (`2fa76c45e`), coupled Wave 2 end-to-end demonstration (Demos A & B), Spatial Replay v2 revision `2.0` (`@3` / `3.0.0`, recorder `0.4.0`, `da7a19d4f`, tag `spatial-replay-v2-rev20-landed-2026-12-11`), `visualizer` follow-ups (`1088dbab1`, `ce46d7fde`), D499 docs sync (`9ef8d668c`), pure-host 3D continuum Spatial Replay v2 exporter + public Wave 2 Demo A driver (`cbc5b97e5`), `20261213` cold nightly green, operator `MANIFEST_VARIANTS` & library pages (`7604394c3`, `44fc47090`, `23` pages `0 findings`), Item 5 strictly 0-ULP CPU overhead Phases 1 & 2 (`3e065a73f`, `15075d163`, G1 `270 s → 160 s`), README cleanup (`d88495f1a`, `docs/STATUS.md`), and Lean proofs (`166` claims, clearing both FR-89 range failures at `67780b509`).
   - **Active engine landing queue:**
     1. **Engine Stack 1:** `fr84-increment-grid` (FR-84 Phase 2d increment-form 3D continuum grid storage + Lean `20261213` `continuum_replay.py` & centered-log fixes) and `fr65-fr73-phase-a2` (including `fr65-fr73-phase-a0`: grounded-finite & $O(N)$ diagonal field refresh, arbitrary-$\sigma > 0$ `buffered_volume_gauge.py`, dynamic `view.membrane_area` conductance + opt-in `buffered_osmolarity: true`).
     2. **Engine Stack 2:** `fr65-fr73-phase-a1` (`cells.operator.cell_growth@1`, Lean `20261213` shared volume-endpoint & increment-shape fixes) reconciled onto post-Stack-1 `main`, plus frozen-snapshot public Demo A recording (`visualizer/tests/engine-packages/coupled-bioenergetic-swimmers/`) and Bug #1 (`species_reactions.py` passive exponential masking).
     3. **In build / review:** **FR-90** (`local_species_reactions@1` + `isopotential_partition@1`) and **FR-91** (`liquid_routing@1` + `site_occupancy@1` internalisation).
   - **Next build after active queue:** **FR-65/FR-73 Phases B1 & B2** (dormant-slot both-daughters division `moving_slot_division@1` + `LiveMotorSession` online division & `cells.relations@2` lineage).
   - **Lower priority / deferred:** multi-cell mechanical/hydrodynamic pair interactions, **FR-67** (compliant tube flow), **FR-69** (bulk–surface binding & lateral membrane diffusion), and FR-84 Phase 2d buffered `finite_reservoir` / multi-port buffered cells / divergence-free advection.
6. **GPU policy:** judged runs and reported timings require qualified deterministic GPU settings (`--xla_gpu_deterministic_ops=true`, D181/D430/D482); retain fail-closed refusals for all unqualified GPU paths (missing/conflicting flag, live retiring operators, unqualified solvers, and unqualified `DEVICE_CHECKS` models).

### Spatial Replay v2 & Lean proofs (rev `2.0` / recorder `0.4.0`, `visualizer` head 3, continuum exporter & `166` Lean claims on `main`; D458–D501)

- **Spatial Replay v2 revision `2.0` & recorder `0.4.0` (`da7a19d4f`, tag `spatial-replay-v2-rev20-landed-2026-12-11`, D499; automated Node parity gate guard `2f38e015d` D492 + `pack_fields.py` D499), pure-host 3D continuum exporter (`cbc5b97e5`, D500)** and the paired **`visualizer` revision `2.0` viewer & speed rounds** (`2d6b120ca` merged at `da7a19d4f`, `59a126fbc` merged at `1088dbab1`, `62bbacd49` merged at `ce46d7fde`: `@3` / `schema_version 3.0.0`, comparisons, 3D rule & grid fields up to `4 GiB`, populations, exchanges, body models, modelled parts, opening presentation hints, `ID_LIMIT = 256` & hostile-input bounds, Milestone 0 frozen-snapshot recording, Engine map/Laws library/cards at `7813b80b9`, public site replay packages, unlisted experiment links, view & reader speed rounds, parity CPU-time bounds, prioritized field-row checking, and flagella/many-whole-cells view round) are on `main`; rev `1.7` (`@2`) packages are refused by format. Pre-reset `CURRENT_PLAN.md` is archived at [CURRENT_PLAN_BEFORE_2026-11-30.md](history/CURRENT_PLAN_BEFORE_2026-11-30.md).
- **Lean formal proofs (`ccc92307f` D480; `ffcb791ae`, `de9bfe8a6` D493; `a63db9d53`, `8bf7217a4`, `92f275e59` D494; `d7c7821c8` D496; `37c5629f4`, `a028a1385` D498; `3e5d73939`, `c20be5a24` D499; `67780b509` D501):** `166` verified Lean 4.19 claims (`63/166` paired with wet-lab evidence across `93` comparisons; **`75/75` standalone laws & `37/37` operators — 100% coverage**; both historical FR-89 range failures cleared after D499 replay).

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

## Current platform baseline (as of 2026-12-13, post-D500)

- **Core architecture & IDs:** unified modular tissue model `cells.model.resolved_pump_tissue@3`, composite `cells.model.resolved_pump_composite@1`, law/operator/representation registries, declarations manifest (`cells.declarations@3` with `MANIFEST_VARIANTS` operator merging), plain-language library pages (`docs/library/`, `23` pages, `0` findings), run-view writer (`cells.run_view@1`), Spatial Replay v2 recorder & validator (`0.4.0`, frozen contract rev `2.0` / `@3` / `schema_version 3.0.0`, D499; automated `60/60` cross-language parity gate guard D492/D499), relationship tables (`cells.relations@1` / `@2`), binary `TwoSum` tree compensated global `total` ledger (D478), strictly 0-ULP CPU host/bookkeeping speedups (Item 5 Phases 1 & 2, D498), and clean `cells.<family>.<name>@major` IDs (D390).
- **Qualified & landed mechanism highlights (CPU, plus L4 GPU where noted; each within its registered/accepted scope):**
  - **Compartments, chemistry & binding:** FR-1 closed compartments, FR-3 site occupancy, FR-4/5 pH & state-conditioned transfer, FR-10/77/80/83 bath schedules (face-free neutral range up to `5 mM`, buffered held-bath & scheduled buffered held-bath equilibrium thermodynamics), FR-24/26/28 site rates/replacement/wall sites, FR-43 sparse shared inventories (1,024 species, shared pools, integer units + co-writers), FR-45 multi-ligand site competition, FR-49 four-way compartment composition, FR-65 turnover & coupling beside changing volume, FR-68 standard-potential provenance & exact rational Farkas simplex joint-feasibility audit (`e730ade68` D488, `2fb72899c` D493), FR-71 generalized buffered proton–rotor–reaction composition, FR-72 non-negative trapezoid heat beside public rotors, FR-74 neutral `initially_empty` finite extracellular rows beside driven mass-action reactions, FR-76/79 bulk schedule expansion & fast vectorized schedule validation, FR-82/86 integer `Affine` & `Linear` stoichiometry, parameterized affinity share & 5 configurable bioenergetic cycle laws (`eaaa5be6e` D488, `ed8c46b46` D493), FR-89 reversible `"common_modular"`/`"independent"` saturable, allosteric & affinity-share passive intracellular metabolic networks (`e4b1ed8a3` D497), executable Static LoD pair `cells.operator_representation.site_uptake_saturable_sink@1` (D462).
  - **Transport, routing & labels:** FR-54 & FR-57 `liquid_routing@1` (diffusion + prescribed advection; `scheduled_compartment_wash@1` retired at `72351c6d`, D437), FR-75 exact-zero neutral partial-wash inlets, FR-33 regional readouts, FR-38 RNA release (closed), FR-42/44 neutral arrival labels, FR-50 one-way transfer records (updated under D453), FR-52 passive cohorts, FR-58 exchangeable-group labels (closed), FR-59 Landing 1 exact charged heat booking and Landing 2 `nak_atp_mass_action_nonnegative@1` + narrow-scope `initially_empty`, FR-60 scheduled state-energy work, FR-66 passive fluorescence reader.
  - **Channels, fields, mechanics & GPU:** BETSE parity on `@1`–`@3` (CPU and L4), FR-15 S1/P2, FR-17 stage 1 + Rank #3 sparse field solver (`int32` + `<= 3`-band level slimming, D476), D482 qualified L4 GPU device row checks & composite vector windows (`resolved_pump_tissue@1/@2/@3` & `resolved_pump_composite@1`, dense `@2` & sparse `@1`, `--xla_gpu_deterministic_ops=true`), FR-34 channel readouts, FR-51 two-mode voltage block, FR-61/62/78/81/85/87/88 rotary loads (`ion_rotary_step@1`, `ion_rotary_serial@1`, joint SPD viscous coupling, composition with `scheduled_bath_composition@1`, `liquid_routing@1` & `continuum_field_exchange@1`, piecewise-constant scheduled `direction`, scalar `drag` & coupled SPD resistance, and compile-once live event-time & closed-loop moving-port/propulsion `LiveMotorSession`), FR-64 declared voltage shift, FR-8 rung 1 long-duration mode, FR-84 Phase 1, Phase 2a, Phase 2b & Phase 2c conservative single-cell, overlapping multi-cell neutral, buffered/charged, and opt-in face-flux/finite-reservoir 3D continuum field exchange (`cells.operator.continuum_field_exchange@1`, D491/D493/D494/D496/D497), 2D vertex mechanics (MG1), prescribed division operators (S2–S5a).
  - **Origin of life & assemblies:** OL1–OL3, OL5, and OL6 deterministic representation (`cells.assembly_representation.rate_equations@1`; OL4 designed only, D245/D247, not built), FR-20/21/22/35 washout/shell/checkpoint/withdrawal, FR-31 rupture Phase A, FR-39 Phase B Landings 1 & 2 (consolidated in [VESICLE_PORES.md](VESICLE_PORES.md)), FR-46/47/48 inner-face binding/shell washes/lumen standard potential, FR-56 temperature-dependent lipid footprint, FR-73 `continuation="both"` shared-pool size-threshold division.
- **Test gates & cadence:** `scripts/gates/gate.sh` and `stack.sh` with qualified warm CPU cache default (D321 Step 2, D456) and `strace`-verified non-`src/` selection (D358); `tests/test_tiers.json` holds `527` Tiers 1+2 and `96` Tier 3 files (`12,145` IDs at D497); warm full gates run in ~24–55 min, nightly cold full tiers 1+2 (`02:30 UTC`) owns quiet tier timings and scope-map refreshes, and Tier 3 runs weekly Sundays `04:00 UTC` (D396).

## Paused, parked and held items

- **Paused — Xenopus (XC) lane (D452):** all XC work paused by user direction. FR-70 is held on `fr70-build` (preserved under A1; staged snapshots and rehearsal traces must be re-frozen on resume after D453/D460); XC2 search and option A (stopped by its gate, D451) stay stopped.
- **Parked or data-gated:**
  - FR-29 vacuolar proton-return mode (failed registered test; D258, D268);
  - FR-30 homotypic Cx43 voltage kinetics (development-only; undetermined published data; D320, D366, D379);
  - FR-41 vesicle shrinkage retention (awaiting paired tabulated study; D292);
  - FR-51 two-potassium holdout (stopped under §3; external-K arm stays development-only; D391);
  - FR-53 global-ledger rounding allowance (superseded in practice by D478's binary `TwoSum` tree compensated `total` ledger on CPU & L4 GPU; remains parked unless non-`total` ledgers hit a scale cliff; D430, D478);
  - FR-55 input-dependent closing rate (closed unless same-patch two-Ca record appears; D390, D394);
  - FR-63 Kv1.5 control-midpoint gap (closed as indication; D423);
  - Mitochondria lane (paused; D268).
- **Deferred / lower priority:** external installed module stage 1 (D185, D214), FR-26 L shared division lifecycle (D268), FR-36 age-selective loss (D273), FEP track (D179), E07-v2 (proposed; D181), GH200 / JUPITER runs (awaiting access and CPU cost table; D430), human cardiac law set (Track E; D184).

## Coordination and limits

A single lead coordinates this checkout with at most seven subagents on disjoint files (D155, D171). Long jobs (≥10 min) launch detached via `scripts/run_detached.sh` with durable logs and artifacts. Full rules for D148 in-place rounds, D308 judge-before-code, D376 privacy scans, D412/D417 X2, D430/D454 risk-based acceptance and Git path-scoped commits live in [AGENTS.md](../AGENTS.md).
