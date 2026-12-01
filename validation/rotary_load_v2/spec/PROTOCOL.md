# Protocol: `rotary-load-v2` — registered comparison for FR-61 and FR-62 (post-D453)

**Status:** Pre-tag specification drafted 2026-12-01 on branch `rotary-load-v2-spec` from post-D453 `main` (`b1396d5d0`), pending the bounded independent pre-tag arithmetic & planted-fault discrimination review (D455) before any criteria tag, reference computation, or engine run exists (D308, D453).

**What it registers.** This protocol (`validation/rotary_load_v2/spec/PROTOCOL.md`) together with `LAWS.md`, `CRITERIA.md`, `draw_worlds.py`, `worlds.json`, and `check_spec.py` defines the redrawn registration `rotary-load-v2` (schema/kind literals `version 2`).

---

## 1. Provenance: failed `rotary-load-v1`, D453 landing, and documented v1 Arm 6 limitation

1. **Failed `rotary-load-v1` preserved untouched on record (D439, D441):**
   - `rotary-load-v1` (registered at `rotary-load-registered-2026-11-29` / `3aae7f44`, strings `rotary-load-strings-2026-11-29` / `a141b6ed`) failed on Arm 3: 13 `reverse` one-way record entries in `L1-0` and `L1-1` at $h = 1/256$ s exceeded v1's rounding bound by $1.13\times$ to $1.82\times$, while Arms 4, 5, and 6 passed and all 21 plants were caught.
   - The independent checker confirmed the fail (D441). Post-verdict diagnosis (D442) identified the root cause: FR-50's pre-D453 one-sided closure rule put `cycle_count`'s rounding gap onto whichever side its sign chose, contaminating the $200\times$ smaller `reverse` record at net-count magnitude.
   - **Everything of `rotary-load-v1` remains permanently frozen and byte-identical:** `validation/rotary_load/`, `docs/ROTARY_LOAD_PROTOCOL.md`, all `rotary-load-*-2026-11-29` tags, and `/mnt/workspaces/Cells/rotary-load-*` evidence. The failed v1 verdicts for FR-61 and FR-62 stay permanently on record beside `rotary-load-v2`.
2. **D453 rotor closure fix landed separately attributable (`9bd987c41`, tag `d453-rotor-closure-landed-2026-12-01`, D455):**
   - Replaced `src/cells/numerics/one_way_split.py`'s one-sided closure with the shared **`"larger, clamped"`** rule across all five callers: where $F_t \ge B_t$, $f = \max(B_t + \text{net}, 0)$ and $b = \max(B_t, -\text{net})$; otherwise $f = \max(F_t, \text{net})$ and $b = \max(F_t - \text{net}, 0)$.
   - Preserves non-negativity, closure to `net`, and bit-for-bit accuracy of the smaller record whenever $|g| < \max(F_t, B_t)$ ($r < 0.5$); transfers any larger-direction kernel defect strictly into `cycle_one_way_gap_relative` (requiring `cycle_one_way_gap_relative` to be judged and probed by **NEW Plant P22**).
   - Commit `63cf5d27f` documented the exact **normal binary64 / XLA:CPU FTZ/DAZ domain boundary** (`|x| = 0` or `|x| >= 2^-1022`, without overflow) in `one_way_split.py:30-36`.
   - Landed with full cold Lane A gate (`done=0`), 39/39 D453 round pass, 261/261 derivative programs identical, FR bitwise landing set pass, and fresh independent acceptance + disposition (`0` engine blockers).
3. **Newly documented v1 Arm 6 C6.2 limitation (recorded beside v1, fixed in v2):**
   - Pre-v2 imported-rounding sweep (D455) revealed that `assembly_lineages_v2/kernel.py:536,538` accumulates `lane.work += work` and `lane.heat += heat` by sequential binary64 summation. While actual error does not necessarily grow quadratically (for dyadic $A - w$, partial sums are exact so addition rounding is identically zero), the worst-case absolute error bound grows as $\frac{1}{2} N(N+1) u |A - w|$, plus per-event `log_extent` and `ln k_0` cancellation in `heat`.
   - `rotary-load-v1`'s Arm 6 worlds (`G6a`/`G6c` at $A - w = \pm 2$, dyadic integer) passed v1's linear C6.2 bound only by dyadic luck; non-dyadic $A - w$ (such as `rotary-load-v2`'s $A = 4.2, w = 1.9 \implies A - w = 2.3$) exceeds v1's linear bound by $\sim 2.4\times$.
   - This limitation is documented here beside frozen v1 (without modifying v1) and fixed in `rotary-load-v2` by both re-deriving C6.2 (`LAWS.md §9.4`, `CRITERIA.md §3.5`) and deliberately drawing **non-dyadic** Arm 6 worlds (`G6a`/`G6c`).

---

## 2. Engine models and risk-based scope (D430, D454 A4)

- **Registered arms (Arms 3–6, 30 worlds, 62 runs):**
  - Arms 3–5: `cells.model.resolved_pump_tissue@3` (alone or under `cells.model.resolved_pump_composite@1` with empty operator list), `cells.solver.imex_ars222_face_electromigration@1`, `cells.kind.transporter@1` (rotor axis), `cells.cycle.ion_rotary_step@1`, and `cells.execution.step_doubled_energy@1` (X2, `cap = 0.002`) on every honest run.
  - Arm 6: `cells.model.assembly_lineages@2` with `cells.reaction.stochastic_mass_action@1` (exact events; exempt from X2).
- **Independent acceptance arms (Arms 1–2, D430 / D454 A4):**
  - Arm 1 (FR-61 free-rotor algebraic/closed-form rows) and Arm 2 (FR-62 detailed-balance rate-ratio table) remain governed by independent acceptance (non-builder reviewer + planted failures, `CRITERIA.md §3.0a–§3.0b`) recorded beside the registered verdict.
- **No claim beyond stated domains (`CRITERIA.md §0`):** single-molecule mechanics, unstated composite operators, trapezoid heat booking beside a rotor, angle-dependent torques, low-count finite closures, subnormal binary64 FTZ parity, or unregistered worlds are outside the claim.

---

## 3. Redrawn worlds bound before any reference output exists

- **Deterministic draw:** `validation/rotary_load_v2/spec/draw_worlds.py` (`DRAW_SEED = 20261201`) generates `validation/rotary_load_v2/spec/worlds.json` byte-deterministically using Python's standard library alone.
- **Strict distinctness from v1 (`check_spec.py` verified):**
  - Fresh temperature $T = 300.15\text{ K}$ (vs v1's $298.15\text{ K}$); fresh `steps_per_turn` (`4` in Arms 3/5 vs v1's `3`; `10` in Arm 4 vs v1's `12`); fresh `count` (`640` in `T`, `192` in Arm 4).
  - Arm 3 (22 worlds, 42 runs incl. 8 engine plants): redrawn `L1-{0,h,1}` (v1 failing shape $c_P/c_N = 166.3 \in [140, 250]$, $r b^+ = 0.00486 \in [0.003, 0.01]$), `L2-{0,h,1}`, `L3-{0,h,1}`, **NEW `SR-{0,h,1}`** (strong ratio $c_P/c_N = 4.12 \times 10^5 \in [10^4, 10^6]$, $r b^+ = 0.00545$, verified `minus_parts <= 42 <= 60`), `T-{0,h,1}`, `Z-{0,h,1}`, `S` ($|X^*| \le 10^{-14}$), `P`, `R`, `H`.
  - Arm 4 (2 worlds, 8 runs incl. `W4a h=0.015625 restart` at `2.5 s` and `P7`): redrawn `W4a` (forward relaxation $\to$ past-stall reversal at `2.5 s` $\to$ lock `4.5..5.5 s` $\to$ unlock) and `W4b` (reversed drive, opposite shares $\lambda = 1, \zeta = 0$), at $h = 1/32, 1/64, 1/128$ s (retry $1/256$ s).
  - Arm 5 (3 worlds, 9 runs incl. `P4, P5, P6`): fresh 18-switch schedule from `DRAW_SEED = 20261201`; redrawn `T5f` (per-Hz free rotor, zero/positive levels), `T5r` (**unequal reversing levels** `+5.3` / `-2.61` pN·nm), and `T5c` (turned rotor with two unequal opposing levels short of stall).
  - Arm 6 (3 worlds, 3 runs): **non-dyadic** $A = 4.2$, $w \in \{1.9, 4.2, 6.5\}$ ($A - w = +2.3, 0, -2.3$), $k_0 = 16.0\text{ s}^{-1}$, 2048 lanes, fresh seeds `62062601..03` (retry `62062611..13`).
  - Plants: P1–P21 at redrawn places + **NEW P22** (`J+`-only `1 + 2^-20` in `_population_one_way` on `SR-h h=0.00390625`).
- **First-run rule:** No registered world of `worlds.json` is run on the engine before the cold registered run at the registration tag. Development, smoke, format sample, and both rehearsals run invented worlds only.

---

## 4. Order of work, D308 tag sequence, two-stage rehearsal, and cold registered execution

1. **Pre-tag specification & bounded independent arithmetic/discrimination review (D455):**
   - Spec author commits `validation/rotary_load_v2/spec/{PROTOCOL.md,LAWS.md,CRITERIA.md,draw_worlds.py,worlds.json,check_spec.py}` on `rotary-load-v2-spec`, passing `check_spec.py`, `ruff check`, and D376 privacy scan with zero engine or reference runs.
   - A **separate independent reviewer** (not this author, not the future builder) audits all five arithmetic paths in `LAWS.md §9` directly against post-D453 `src/` (`b1396d5d0`) and verifies the P1–P22 planted-fault discrimination ratios in `CRITERIA.md §5.2` BEFORE freezing tags.
2. **Criteria tag (`rotary-load-v2-criteria-<yyyy-mm-dd>`):**
   - Freezes `validation/rotary_load_v2/spec/` (spec, formulas, ceilings, `worlds.json`, `ENGINE-CONSTANTS` derivation).
3. **Code-blind references (`rotary-load-v2-references-<yyyy-mm-dd>`):**
   - A fresh **code-blind references agent** reads ONLY the value-silent, code-free specification: `LAWS.md §0–§8 & §10–§11`, `CRITERIA.md §0–§4 & §5.1 & §6`, `worlds.json`, plus the frozen v1 baseline schema/check documents `validation/rotary_load/spec/{SPEC.md,READOUTS.md,TABLE.md}` as amended by `CRITERIA.md §4` — **explicitly excluding `LAWS.md §9` (source-code derivations), `CRITERIA.md §5.2` (pre-tag discrimination sizing table), `PROTOCOL.md`, `src/cells/`, and any engine outputs**. It computes 60-digit Decimal references (`reference_arm3.json..reference_arm6.json`) plus `inputs_invented.json` / `reference_invented.json`, passes all 12 internal reference checks (`SPEC.md §8`), verifies `PYTHONHASHSEED` determinism, and confirms every plant P1–P22 clears margin $\ge 10$ at ceilings.
4. **Builder v2 tooling, format sample, patches P1–P9 + P22, and non-author review (pre-judge tag):**
   - Judge rules are written independently from `spec/` alone (zero reads of builder code or `src/cells/`, D308).
   - Builder writes v2 worlds/driver/exporter (`version 2` schema, exporting `cycle_one_way_gap_relative` with unit `"gap": "1"`), `format_sample/` (generated from `spec/` on invented data with meaningless numbers), `smoke.py`, and patches `p1.py..p9.py` + `p22.py`. Non-author reviews every patch and confirms `ENGINE-CONSTANTS-<yyyy-mm-dd>.json` against `src/` (`PATCH-SHA256SUMS`); lead hashes `format_sample/` before judge parse.
5. **Judge tag (`rotary-load-v2-judge-<yyyy-mm-dd>`, D308) and two-stage rehearsal:**
   - Judge (reading `spec/`, tagged references, `format_sample/`, strings layout, and `ENGINE-CONSTANTS` only; zero `src/cells/` or builder code reads) passes C0 on `reference_invented.json` and `reference_arm*.json`, parses `format_sample/` in structure-only mode with zero faults, and passes self-tests **T1–T20** before the `rotary-load-v2-judge-<yyyy-mm-dd>` tag.
   - **Stage 1 — Failing-shape scan rehearsal (`48 + 8 + 8`):** runs a fresh-seed scan of **48** L1-shape held-drive invented worlds ($c_P/c_N \in [140, 250]$, low drag, $h = 1/16, 1/256$), **8** strong-ratio `SR`-shape invented worlds ($c_P/c_N \in [10^4, 10^6]$), and **8** multi-segment/reversing/non-dyadic Arm-5/Arm-6 invented worlds — all **cold** (`JAX_ENABLE_COMPILATION_CACHE=false`), X2 on honest ARS(2,2,2) runs, verifying `0` clamps (`gap < 0.5`), `0` honest misses, and P1–P9 + P22 caught.
   - **Stage 2 — Standard invented rehearsal:** full end-to-end scoring of `inputs_invented.json` vs `reference_invented.json` (all classes E/R/S/Z/D/M, two-process restart, all 22 plants, and `CRITERIA.md §4` injected faults).
6. **Registration & strings tags (`rotary-load-v2-registered-<yyyy-mm-dd>`, `rotary-load-v2-strings-<yyyy-mm-dd>`):**
   - Privacy scan + scoped gate pass; format sample regenerated and verified; merge head tagged `rotary-load-v2-registered-<date>`.
   - Next commit adds `registered_strings.json` (`version 2`, naming exact `revision`, run IDs, 13+ ledgers, and `constants_sha256`), verified by parse, tagged `rotary-load-v2-strings-<date>`.
7. **Cold registered runs & sealed tables:**
   - Frozen clean snapshot (`scripts/gates/freeze_snapshot.py --scope full --require-clean`), launched detached (`scripts/run_detached.sh`, NO `--jax-cache`, **`JAX_ENABLE_COMPILATION_CACHE=false`** enforced throughout), single-threaded, one machine, X2 (`cap = 0.002`) on honest Arms 3–5, off on all plants and Arm 6.
   - Lead seals and hashes `table/table_arm{3..6}.json` (`SHA256SUMS`) before judge opens any table.
8. **Judgement, conditional retry, independent checker, and closeout:**
   - Judge runs C0, scores tables, writes `retry_owed.json`; if retries are owed, only those run cold in `table-retry/`.
   - **Independent checker** writes its own recomputation from `spec/` alone and hashes its record BEFORE opening the judge's record, verifying provenance, snapshot parity, `ENGINE-CONSTANTS` vs snapshot `src/`, `host_patch` hashes, `definition` vs `inputs`, restart path, and every entry/plant/verdict.
   - Lead records final verdicts in `PROGRESS.md` and date-only `docs/DECISIONS.md` (D454), preserving `rotary-load-v1`'s fail permanently on record beside `rotary-load-v2`.

---

## 5. Disclosure of `rotary-load-v1` exposure (D453 requirement)

To preserve full transparency about information flow across v1 and v2:

| Role / Agent | Exposure to `rotary-load-v1` | Isolation guarantee for `rotary-load-v2` |
| --- | --- | --- |
| **Spec & Arithmetic Author (this agent, `e816e624`)** | Read `docs/DECISIONS.md` (D439, D441, D442, D453–D455), `docs/ROTARY_LOAD_PROTOCOL.md`, `validation/rotary_load/` spec/tooling/plants/judge code, scratch blueprint `rotary_load_v2_blueprint.md`, and post-D453 `src/cells/` (`b1396d5d0`) read-only to derive exact operation counts for all 5 arithmetic paths. Did **not** open any `/mnt/workspaces/Cells/rotary-load-*` run output tables, did **not** run the engine, and did **not** generate any reference files. | All v2 worlds were drawn deterministically from fresh seed `DRAW_SEED = 20261201` (verified distinct from all 27 v1 worlds), every tolerance is an exact code-derived operation count (never fitted), and this author will **not** serve as the pre-tag independent reviewer, code-blind references agent, judge, or independent checker. |
| **Lead / Coordinator** | Saw v1 judgement, checker report, post-verdict diagnosis (D442), and D453 round/acceptance evidence (D455). | Owns tags, freezes, hashing, and launches only; writes no references, judge logic, or independent check. |
| **Pre-tag Independent Reviewer (D455)** | Must be a **separate fresh agent** (not this author, not the builder). May read `validation/rotary_load_v2/spec/` and post-D453 `src/cells/` to audit all 5 arithmetic paths and P1–P22 discrimination ratios before the criteria tag. | Reviews counts from `src/` directly; runs no registered worlds. |
| **Code-blind References Agent** | Must be a **fresh agent** with **zero** exposure to v1 outputs/diagnosis, `PROTOCOL.md`, `LAWS.md §9`, `CRITERIA.md §5.2`, `src/cells/`, or engine runs. | Reads ONLY the value-silent, code-free specification: `LAWS.md §0–§8 & §10–§11`, `CRITERIA.md §0–§4 & §5.1 & §6`, `worlds.json`, plus frozen v1 `validation/rotary_load/spec/{SPEC.md,READOUTS.md,TABLE.md}` baselines as amended by `CRITERIA.md §4`. |
| **Judge & Independent Checker** | Must be **separate fresh agents** with **zero** exposure to `src/cells/` (except checker's final read-only snapshot check of `ENGINE-CONSTANTS` and patches after hashing its own recomputation). | Judge reads `LAWS.md §0–§8 & §10–§11`, `CRITERIA.md`, `PROTOCOL.md`, frozen v1 `SPEC.md`/`READOUTS.md`/`TABLE.md` baselines, `worlds.json`, tagged references, `format_sample/`, strings note, constants note, and sealed tables only (no `LAWS.md §9` or `src/cells/`); checker writes and hashes its own recomputation from `spec/` alone before opening the judge's record. |
