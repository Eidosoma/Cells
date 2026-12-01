# `rotary-load-v2`: builder tooling, plants, constants, and format sample

Builder-side tooling for the post-D453 registered comparison `rotary-load-v2`
(`spec/PROTOCOL.md`, `spec/LAWS.md`, `spec/CRITERIA.md`, `spec/worlds.json`, and baseline
`validation/rotary_load/spec/{SPEC.md,READOUTS.md,TABLE.md}` as amended by `spec/CRITERIA.md §4`).
Nothing here implements engine physics.

| Path | Role |
| --- | --- |
| `driver/worlds.py` | Translates `worlds.json` blocks (`version 2`) into engine definitions, reads back TABLE §4 echoes, and enforces value-based recognition for the first-run rule |
| `driver/jobs.py` | Builds per-run `version 2` job files from any `worlds.json`-schema inputs file |
| `driver/runner.py`, `driver/__main__.py` | Cold single-process runner (`JAX_ENABLE_COMPILATION_CACHE=false`), Arms 3-6, two-process Arm 4 checkpoint restart, X2 enforcement, `cycle_one_way_gap_relative` readout extraction, plant patch loader, and refusal classifier |
| `driver/exporter.py` | Writes `version 2` tables (`table_arm<k>.json`, `units.gap = "1"`), `records/<run>.json`, `record_sha256`, and `SHA256SUMS` |
| `driver/constants.py` | Forms and checks `ENGINE-CONSTANTS-<yyyy-mm-dd>.json` (`version 2`, 7 exact keys, ceilings, and post-D453 `src/cells/` parity) |
| `driver/sample.py`, `format_sample/` | Generates the `version 2` format sample on invented worlds with meaningless numbers (`INTEGER = 7`, `REAL = 0.5`) and leaf-type `README.md` |
| `plants/` | Clean minimal host patches `p1.py`..`p9.py` + NEW `p22.py` (`J+`-only `1 + 2^-20` in `transporter._population_one_way`) and `PATCH-SHA256SUMS` |
| `ENGINE-CONSTANTS-2026-12-01.{json,md}` | Filed post-D453 constants (`b1396d5d0`) and exact source-line derivation |
| `smoke.py` | Quick cold smoke check on one tiny invented world (verifies driver, `version 2` exporter, first-run guard, constants, `PATCH-SHA256SUMS`, and `p22`) |
| `scan_rehearsal.py` | Stage 1 failing-shape scan rehearsal driver (`48 + 8 + 8` invented worlds + engine plant probes) |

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

- **Cold execution:** `driver.runner.enforce_cold_env()` refuses if `JAX_ENABLE_COMPILATION_CACHE`
  is truthy or `CELLS_JAX_CACHE` is set, forces `JAX_ENABLE_COMPILATION_CACHE=false`, strips all
  JAX persistent cache env vars, sets `jax_enable_compilation_cache=False`, and propagates a cold
  environment to child processes (including Arm 4 restart leg 2).
- **X2:** `cells.execution.step_doubled_energy@1` (`cap = 0.002`, `other = {}`) on honest Arms 3-5
  runs; refused if attached to any plant run (D417 reading 1) or Arm 6 run.
- **Refusal kinds (TABLE §5):** `definition` (parse/binding `ConfigError` not matching a domain
  pattern), `domain` (parse/binding domain pattern, admission step bound, or run-time `NumericalError`
  named by `transporter.turning_refusals` / stage domain), `check` (engine ledger, dissipation, or
  X2 stop with `time_s` = failing row time), and `harness` (driver/limit/unnamed error).
- **First-run rule:** `worlds.registered(block)` checks canonical value equality against
  `spec/worlds.json` (or `ROTARY_LOAD_V2_WORLDS`), failing closed if absent. Any registered world
  is refused before stepping unless `job["registered"]` is true and `ROTARY_LOAD_V2_STRINGS` holds
  a `"rotary-load registered strings, version 2"` note matching the running `engine_revision`.
