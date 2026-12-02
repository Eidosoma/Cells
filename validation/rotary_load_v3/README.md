# `rotary-load-v3`: pre-registration specification and filed post-D460 constants (FR-61, FR-62)

Pre-registration specification for the freshly redrawn post-D460 registered comparison
`rotary-load-v3` (schema literal `"rotary-load inputs, version 3"`, tag sequence
`rotary-load-v3-{criteria,references,judge,registered,strings}-2026-12-02`), bound on post-D460
`main` (`cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8`) **before any reference output or engine run
exists** (D308). Nothing here implements engine physics.

## Provenance disclosure (D439, D441, D453, D459, D460)

- **Failed `rotary-load-v1` (D439, D441):** failed Arm 3 on 13 `reverse` entries under pre-D453
  one-sided one-way closure (resolved in `src/cells/numerics/one_way_split.py` by D453 `9bd987c41`,
  tag `d453-rotor-closure-landed-2026-12-01`). All v1 files, tags (`rotary-load-*-2026-11-29`), and
  evidence remain permanently frozen and untouched.
- **Failed `rotary-load-v2` (D459):** `49/50` non-plant runs `PASS`, `16,438/16,438` produced
  readouts `PASS`, `0` clamp violations (`max_gap = 4.56e-5 < 0.5`), and `22/22` plants (`P1`–`P22`)
  `CAUGHT`. Sole failure: honest Arm 3 run `P h=0.0625` stopped at X2 accepted step 1
  (`|C_1| = 2.779e-22 pJ > 2.088e-22 pJ`, `ratio = 1.331`) because whole-world X2 omitted the
  turned-rotor root-solve floor already present in `transporter.py`'s `rotor_energy` ledger. The
  fresh independent checker additionally isolated a correlated 28-digit `Decimal` import-truncation
  bug in `TWO_PI` / `U` in both v2 `references/` and `judge/`. All five
  `rotary-load-v2-*-2026-12-01` tags and `/mnt/workspaces/Cells/rotary-load-v2-*` evidence remain
  permanently frozen and untouched.
- **Landed D460 fix (`5f8ed90a9`, tag `x2-rotor-solve-floor-landed-2026-12-02` on `cb1a5c4d4`):**
  `src/cells/execution/energy_check.py` adds static-switched `rotor_solve_floor` /
  `rotor_solve_floor_at` (`ROTOR_FLOOR_FIELD = "rotor_energy_scale_pJ"`), adding
  `1e-3 * R * T * LOAD_BOUND * SOLVE_SHARE * turnover` to X2 `allowance` on turned-rotor worlds
  while returning `None` statically on every non-rotor and free-rotor world (`runner.py:682`
  threads `extra_floor` into `check_segment` and `end_pair`).
- **70-digit `Decimal` constant precision & strict 80-digit C0 gate (D459 finding 2):** ALL derived
  `Decimal` constants (`TWO_PI = Decimal(2) * PI`, `U = Decimal(1) / (2**53)`, `TWO_POW_NEG_52`,
  etc.) in both `references/` and `judge/` MUST be computed inside `localcontext(prec=70)` (or
  higher) — never at module import time under Python's 28-digit default context — and a strict
  80-digit C0 check MUST report `0` discrepancies across all 5 sets (`invented`, `arm3`, `arm4`,
  `arm5`, `arm6`) at `1e-30` relative tolerance prior to tagging `references` or `judge`.

## Pre-tag layout (`rotary-load-v3-spec`)

| Path | Role | Code-blind visibility |
| --- | --- | --- |
| `spec/LAWS.md` | Physical laws (§0–§8, §10–§11, code-free) and post-D460 arithmetic & X2 floor derivations (§9, line-cited against `cb1a5c4d4`) | References & Judge read **§0–§8 & §10–§11 only** (never §9) |
| `spec/CRITERIA.md` | Domains (§0), tolerance formulas & 70-digit Decimal mandate (§1), Arm 1–6 rules (§2–§3), `version 3` schema & strict 80-digit C0 (§4), plants P1–P22 (§5), retry/verdicts/X2 (§6) | References read **§0–§4 & §5.1 & §6 only** (never §5.2); Judge reads §0–§6 |
| `spec/PROTOCOL.md` | Provenance disclosure (v1, D453, v2, D460), redrawn world summary, D308 tag sequence, and exposure table | Excluded from Code-blind References Agent |
| `spec/draw_worlds.py` | Pure-stdlib deterministic generator (`DRAW_SEED = 20261202`, Arm 6 seeds `62062701..03`, retry `62062711..13`; zero `cells` imports) | Spec authoring & verification |
| `spec/worlds.json` | 30 redrawn worlds & 62 runs (`"rotary-load inputs, version 3"`), verified distinct from all v1 and v2 worlds | Shared across References, Builder, Judge, Checker |
| `spec/check_spec.py` | Pure-stdlib pre-tag self-test (determinism, schema, v1/v2 distinctness, all §0 domains, and P1–P22 ceiling margins $\ge 10$) | Pre-tag verification (zero engine/reference runs) |
| `ENGINE-CONSTANTS-2026-12-02.json` | Filed post-D460 constants (`"rotary-load engine constants, version 3"`, 7 exact keys at `cb1a5c4d4`) | Consumed by Judge & verified by Checker against snapshot `src/` |
| `ENGINE-CONSTANTS-2026-12-02.md` | Exact post-D460 source-line derivations for `L_br`, `c_+`, `c_-`, `c_net`, `a_max`, `SOLVE_SHARE`, `LOAD_BOUND`, and `ROTOR_FLOOR_FIELD` | Excluded from Code-blind References & Judge Agents |

Post-criteria-tag D308 components (`references/`, `driver/`, `plants/`, `format_sample/`, `judge/`)
are built on subsequent branches off `rotary-load-v3-criteria-2026-12-02` under the role isolation
contract in `spec/PROTOCOL.md §4–§5`.

## Engine-quantity to table-series mapping (baseline `TABLE.md §3`, `CRITERIA.md §4`)

**Series (Arms 3-5):**

| Name | Engine quantity | Unit / conversion | Worlds |
| --- | --- | --- | --- |
| `theta` | `state.rotor_angle_rad[0]` | `rad` (none) | all |
| `omega` | `observe_history(...).rotor_speed_rad_s[:, 0]` | `rad/s` (none) | all |
| `drag_heat` | `state.rotor_dissipated_energy_pJ[0]` | `pJ` (none) | all |
| `external_work` | `state.rotor_external_work_pJ[0]` | `pJ` (none) | all |
| `population_work` | `state.rotor_population_energy_pJ[0]` | `pJ` (none) | turned |
| `kinetic_heat` | `state.cycle_dissipated_energy_pJ[0]` | `pJ` (none) | turned |
| `forward` | `state.cycle_forward_fmol[0, 0]` | `fmol` (none) | turned |
| `reverse` | `state.cycle_backward_fmol[0, 0]` | `fmol` (none) | turned |
| `cycle_one_way_gap_relative` | `state.cycle_one_way_gap_relative[0, 0]` | `1` (`units.gap`, none) | turned |
| `n_P`, `n_N` | `model.physical_amounts(state, p)` for `ion` at `cell_P`, `node_N` | `fmol` (none) | arm 4 |
| `V_PN` | `observe_history(...).membrane_voltage_V[:, 0] * 1e3` | `mV` (`* 1000`) | arm 4 |

**Lanes (Arm 6):** `start`, `final`, `forward`, `reverse`, `supplied_drive_hi`,
`supplied_drive_lo`, `supplied_load_lo`, `supplied_load_hi`, `reservoir_work`, and `heat` from
`cells.models.assembly_lineages_v2.runner.run_lanes`.

## Cold execution, X2, refusal kinds, and first-run rule

- **Cold execution:** `JAX_ENABLE_COMPILATION_CACHE=false` enforced across every run and child
  process (including Arm 4 restart leg 2); persistent JAX cache variables refused/stripped.
- **X2:** `cells.execution.step_doubled_energy@1` (`cap = 0.002`, `other = {}`, post-D460
  turned-rotor solve-share floor) on honest Arms 3–5 runs; refused on all plant runs (D417 reading
  1) and all Arm 6 runs.
- **Refusal kinds (baseline `TABLE.md §5`):** `definition`, `domain`, `check` (engine ledger,
  dissipation, or X2 stop with `time_s` = failing row time), and `harness`.
- **First-run rule:** No registered world of `spec/worlds.json` runs on the engine before the cold
  registered execution at `rotary-load-v3-registered-2026-12-02` / `rotary-load-v3-strings-2026-12-02`
  (`ROTARY_LOAD_V3_WORLDS`, `ROTARY_LOAD_V3_STRINGS`, `"rotary-load registered strings, version 3"`).
