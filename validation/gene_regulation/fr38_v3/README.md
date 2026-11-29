# FR-38 v3's build

The builder's code for FR-38's third registered comparison
(`docs/FR38_THIRD_COMPARISON_PROTOCOL.md`; its spec folder, `spec/`, governs). It holds:
- the worlds;
- the runs and the exporter that writes `spec/TABLE.md`'s table;
- the plants' patches, the invented inputs, the parse-only check;
- the smokes' reader and the format sample.

The series themselves come from the shared tooling `validation/gene_regulation/world_readouts.py`, which
reads every place's series of a composite run keyed by ID.

## Files

| File | What it does |
| --- | --- |
| `worlds.py` | Every run's engine definition, from an inputs file of the schema `cells.fr38_v3.inputs@1`: the registered `spec/inputs.json` by default, or an invented file. Also each family's execution keys |
| `campaign.py` | One run per process into its record, through `cells.execution.runner.run`; the echo; C0's comparison rule; the table |
| `invented.py` | The builder's invented inputs: the registered shapes and timing, with rates changed so that each family departs by 2.5 in one group of CRITERIA.md §9's first-run rule |
| `parse_check.py` | Every registered (run, key), the retry's included, parsed and admitted with no step taken, its echo checked; each family's W and execution keys, and the execution-keys note's draft |
| `plants/` | The eight in-process patch plants, each a wrapper of one engine function |
| `smoke.py` | The step and plant smokes, read from their records |
| `format_sample.py` | The format sample: the table code on invented worlds, every number scrubbed, with its README |

## A run

- **One process per run,** cold (no compilation cache), every BLAS at one thread (the engine refuses
  otherwise).
- **The definition** is `worlds.definition(inputs, run, step, part)`. A plant's definition is its
  honest run's, with the registered change of a world-data plant. A patch plant's patch is installed
  after the parse and before the first compile.
- **The stages, which name a refusal's kind:** `definition` (parse and bind), `admission`
  (`runner.timeline`: the whole-grid trace budget and every step check, X2's among them), `run`
  (`runner.run`) and `export` (the series, the checks and the record).
- **The record**, `<out>/<run>/<key>/record.json`, holds:
  - the run's identity, and the inputs file's path and sha256;
  - the definition: the whole parsed definition (`spec.to_dict()`, X2's block included), or at a
    parse refusal the declaration as submitted (reading 4); the events and X2's declaration;
  - the outputs' times and every series;
  - the engine's checks at the end;
  - the restart's checkpoint and a patch plant's `host_patch`;
  - the refusal, and the source (`engine_run.provenance`, the versions, the BLAS threads);
  - the process's peak resident memory and its scope's `memory.peak`, and the wall times.

  Run inside one systemd unit, `memory.peak` is the unit's cumulative peak, so a run's own peak is
  `peak_rss_bytes`.
- **The restart.** Part 1 runs the world to the checkpoint's time and writes its final checkpoint
  through `cells.records.io.write_snapshot`, with X2's run-level record on an honest run. Part 2, in a
  second process, loads it with `load_snapshot` and runs the whole definition from it. The plain path
  admits a restart against the whole grid from t = 0, so part 2 needs its family's full trace cap.

## The refusal kinds (`spec/TABLE.md` §5)

The exporter sets the kind from the stage that raised and what was raised
(`world_readouts.refusal_kind`):

| Stage | Raised | Kind |
| --- | --- | --- |
| `definition` (parse, bind, a patch's install) | `ConfigError` | `definition` |
| `admission` | `ConfigError` naming `max_trace_bytes` (the trace budget) | `definition` |
| `admission` | any other `ConfigError` (a step check, X2's admission of a step) | `domain` |
| `run` | `NumericalError` that is a domain stop: the stepper's refusal of a step outside the operators' domains (the runner's "domain failure" messages), or a row whose head is the model's `domain` check (x_E or a loss's y above −1, c above 1 M, a non-positive amount) | `domain` |
| `run` | any other `NumericalError`: a ledger, the heat's monotonicity, X2's per-row cap or whole-run conditions | `check` |
| any | anything else: the exporter, the driver, memory, a crash | `harness` |

A refused run has no rows (E3): `t` is [] and `series` {}. At a parse refusal (reading 4)
`definition` holds the declaration as submitted, while `inputs`, `execution`, `energy_check` and a
part 2's `restart` are null and `events` is []. `refusal.time_s` is the failing row's
time, read from the stop's message (`accepted step k`, or the failing interval's end), and null at
parse.

## The echo (`spec/TABLE.md` §3.1)

`campaign.echo` reads each run's world back from the definition the engine parsed and ran, in
`inputs.json`'s vocabulary, with exactly §3.1's keys:
- **`inputs.grid.step_s`:** the run's step (amendment 1, item 13, Q3).
- **`inputs.exports.<id>.chain`:** the one chain in the export's cell whose product is the exported
  row. The engine's export names no chain.
- **`inputs.patches.<id>.permeability`:** the patch's one common value over its species'
  permeabilities. A patch whose values differ is refused by the exporter.
- **`inputs.labels`:** null for a twin, whose definition holds no label owner; then no `windows`.

`campaign.role_echo` forms each role's expected echo from the inputs file (§3.1's role table), and
`campaign.compare_echo` applies C0's rule. `parse_check.py` runs both on every registered
(run, key).

## The execution keys (amendment 1, item 1)

One block per family, the same at every run and key but `dt` and `energy_check` (`worlds.family_execution`):
- `max_steps` = ⌈horizon / 0.25 s⌉ + 8;
- `max_trace_bytes`: the family's largest whole-grid estimate at the retry's 0.25 s on the
  registered definitions;
- W, the model's `working_size`, recorded beside it.

`parse_check.py` recomputes them and writes the note's draft. The author files it as
`spec/EXECUTION-KEYS-<date>.json`.

## The plants (`plants/`)

Each patch wraps one engine function's module attribute and makes its registered change only:
- Pa2: `species_labels.source_controls`;
- Pa3: `species_labels.advance_event`;
- Pa4: `templated_polymerisation.poly_event`;
- Pa5: `cells.records.io.load_snapshot`, at part 2's load only;
- Pc1 and Pc2: `templated_polymerisation._export_moves`;
- Pc4: `templated_polymerisation.one_way_moves`;
- Pd5: `templated_polymerisation.fluxes`.

`host_patch.change` is the run's registered change, in the inputs file's words. The world-data
plants, Pa1 and Pd1, are definitions (`worlds.definition`).

## What the builder reads

The spec folder, its own code, and the references' `out/invented_inputs.json` (reading 1, item 3).
Before the registration tag it steps no registered world: a registered world's first run is the
registered run (CRITERIA.md §9).
