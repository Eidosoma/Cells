# The engine table: the contract

This is the contract between the builder, whose exporter writes the table, and the judge, whose reader parses it.
**Each reads only this folder, and never the other's code.** The contract is what this file says. It carries every
binding of the exporter but two, which it names: the series' names, units and definitions are READOUTS.md's, and a
check's message form is CRITERIA.md §3.6's, restated in §5. Nothing else the exporter must do stands in another file. A key the judge needs that is not
here is asked for through the lead and added by a dated change to this file, never taken from the other side's code.
Outside `inputs`, `execution` and `ids`, extra keys are allowed and ignored.

## 1. Files

- `table/table_arm<k>.json` for k = 3, 4, 5 and 6, and `table/SHA256SUMS`: one line per table, the sha256 in 64
  lowercase hex digits, two spaces, the file's name. The retry's tables go in `table-retry/` (`table_arm4.json`,
  `table_arm6.json`, as owed), with their own `SHA256SUMS`. The rehearsal's one table is
  `table-rehearsal/table_arm0.json` (§7).
- **Records:** each run's own record file at `<folder>/records/<run name>.json`, named in the entry's `record` by that
  path relative to the table, and bound by `record_sha256`. `SHA256SUMS` lists the tables alone.
- A table whose sha256 is missing from its folder's `SHA256SUMS`, or departs from it, is refused: every run in it is
  refused, and its entries are still judged (CRITERIA.md §4). A folder with no `SHA256SUMS` is the same for every table
  in it: an unbound table can pass nothing.
- The lead records each table's sha256 before any reference value is read.
- **The exporter writes nothing that needs a second run:** no difference, ratio, estimate or statistic. The judge forms
  those.
- **JSON:** a file with a duplicate key at any level is refused (the reader uses a pairs hook). NaN and Infinity may
  appear where the engine produced them and are read as such, never written as null.

## 2. Top-level keys, all required

| Key | Type |
| --- | --- |
| `kind` | the string `rotary-load engine table, version 1` |
| `arm` | integer: 3 to 6, the file's own; 0 in the rehearsal's |
| `runs` | object: run name to entry. Names are `inputs.json`'s, or the retry's by CRITERIA.md §7 |
| `missing` | list of run names for which no record was found |
| `units` | `{"angle": "rad", "speed": "rad/s", "energy": "pJ", "amount": "fmol", "voltage": "mV", "time": "s", "register_energy": "kBT", "register_count": "1"}` |

A run in neither `runs` nor `missing` is missing. Matching is by name, never by position or key order. "Missing" is
decided over all of the tables together, the first run's and the retry's. A retry run found outside `table-retry/` is
judged where it stands, with a provenance fault. A departing `kind`, `arm` or `units` is a provenance fault of every run
in the file. An entry under a name that no rule registers is refused (CRITERIA.md §4).

## 3. A run's entry: one shape for every run

Every entry holds all of these keys, whatever its arm, role or status.

| Key | Type and meaning |
| --- | --- |
| `status` | `"completed"` or `"refused"` |
| `world`, `variant`, `plant` | strings: the registered world; the run's registered variant or null; its plant's ID (`"P1"` …) or null. A retry run's variant is null |
| `ids` | `{"model", "solver", "kinds", "laws", "operators"}`: the IDs the engine ran, strings for the first two and sorted lists of strings for the rest, in the new form. Compared exactly with the strings note's for the run |
| `step_s`, `steps` | the registered step as a number, bit for bit, and the registered grid's step count (end_s/step_s), an integer; both null in arm 6 |
| `seed` | arm 6: the integer seed the run used; null elsewhere |
| `execution` | `{"energy_check": null or {"id": string, "cap": number, "other": object}, "material_tolerance_fmol": number or null}`, read back from the execution the engine ran. X2's block has exactly two keys, `check` and `integration_error_cap`, with no defaults, which the exporter writes as `id` and `cap`. **`other` is exactly {}:** X2 has no other configuration, so a key in it is an execution departing from the registered one (CRITERIA.md §4, §12). X2's module constants (its allowance's fraction, its band, its counting factor, its held cap and its floor) are code: the exporter may record them in the run's record file, never here. Arm 6's `material_tolerance_fmol` is null. Exactly these keys at the top of `execution` and of `energy_check` |
| `t` | list of numbers: the rows' times, strictly increasing, the first 0 (the restart's: its restart time, or the first output after it). Arm 6: `[end_s]` |
| `series` | object: READOUTS.md §1's names to lists, each as long as `t`. `{}` in arm 6 |
| `lanes` | arm 6: READOUTS.md §2's names to lists of M integers or numbers, in lane order. `{}` elsewhere. A lane array of another length is a refused readout |
| `inputs` | the echo: §4 |
| `definition` | the engine's own declaration as run (recorded); for a run refused at parse, the declaration submitted |
| `checks` | the engine's own ledgers and checks at the end: `{name: {"residual": number, "tolerance": number}}`, each the pair that a small engine helper forms from the engine's own functions on the final row (each ledger's balance and limit, and the kind's own ledger terms and bounds), with the strings note's ledger names. Under X2 the energy ledger's pair is X2's (its residual against its allowance), and the ordinary energy pair, computed but not enforced there, is not exported. Read by CRITERIA.md §3.7 alone, where it can catch only an exporter's fault |
| `restart` | null, or `{"time_s", "step_index", "through"}`: the checkpoint's time, that time over the step, and how it was saved and loaded (a string, recorded for the checker: the registered path, below) |
| `host_patch` | null, or `{"id", "change", "sha256"}` on a plant run: its plant ID, its declared change as `inputs.json`'s variant states it, and the sha256 of the patch's source file |
| `refusal` | null, or `{"kind", "message", "time_s"}`: §5 |
| `source` | `{"engine_revision", "checkout_dirty", "snapshot", "snapshot_patch_sha256", "python", "numpy", "scipy", "jax", "blas_threads", "machine"}`: strings, but `checkout_dirty` (boolean) and `blas_threads` (integer) |
| `record`, `record_sha256` | the run's own record file (§1), and 64 lowercase hex digits |

- **A completed run's `refusal` is null; a refused run's is not.**
- **Every series a completed run of arms 3 to 5 carries** has READOUTS.md §1's name, and each series its world needs is
  present: every world `theta`, `omega`, `drag_heat` and `external_work`; a turned rotor's world also
  `population_work`, `kinetic_heat`, `forward` and `reverse`; arm 4 also `n_P`, `n_N` and `V_PN`. Extra series are
  allowed and recorded.
- **`t` holds t = 0 and every registered output** that the run's step divides (CRITERIA.md §1); extra rows are allowed
  and recorded. A refused run keeps the rows it has, and holds no row at or after the row that failed.
- **`omega` at a row** is the speed solved at that row's saved state, with the torque and lock in force there
  (READOUTS.md §1). A step may take its rates at its start and at an inner stage, so a stage's speed is not a row's. The
  engine's readout is the row's: it evaluates its readouts at each observed row from that row's saved state, with each
  schedule's value in force at the row's time (the builder's reading of the code), so the exporter reads it.
- **The restart run** (`W4a h=0.015625 restart`): `restart.time_s` is its variant's time, and `restart.step_index` that
  time over its step; its `t` starts there. `restart` is null in every other run.
- **The restart's registered path:** the checkpoint, X2's run-level record with it, is written to a file at the
  restart's time and loaded from it in a second process, on its twin's machine and snapshot, with one thread in each
  (`source`); `restart.through` says so, for the checker. In one process the engine restarts bit for bit (the
  builder's reading of its test). Across two it rests on programs compiled again giving the same bits, which the
  build's tier row and the rehearsal's restart show before the registration tag; a miss there is a defect to fix before
  it. C4.3's restart stays bit for bit.
- **Arm 6's entries:** `t` is `[end_s]`, `series` is `{}`, `step_s` and `steps` are null, and `lanes` holds every array
  of READOUTS.md §2.
- **Signs and units** are READOUTS.md's and LAWS.md §0's: P to N is the forward sense, V_PN = φ_P − φ_N, energies in pJ
  (the register's in k_BT), amounts in fmol. The exporter's README states how each engine quantity maps to each name,
  with any conversion, and the rehearsal shows the mapping.

## 4. The echo, `inputs`

- **What it is:** the world's block in `inputs.json`, without `outputs_s`, `compare_s` and `execution`, read back from
  **the definition the engine parsed and ran**, and projected onto the block's keys: not a copy of this folder's
  numbers.
- **Key for key, at every level.** The echo holds exactly the block's keys, with null where the block has null (a
  `membrane`, `population`, `ion` or `volumes_pL` of null), lists in the block's order (the schedules), and
  `start_mM`, `volumes_pL` and the `register` block as declared. A key that the block lacks, or one that it holds and the
  echo lacks, is a departing echo (CRITERIA.md §4). The schedules are echoed as the engine holds them, each as
  `[time_s, value]`.
- **Projections,** where the engine's definition holds a block's meaning in another form:
  - a world whose torque schedule holds only 0.0 may be declared with no torque schedule and no torque's supplier (the
    engine refuses a torque schedule with no supplier); its echo is then `[[0.0, 0.0]]`;
  - a world whose lock schedule holds only 0 may be declared with no lock schedule; its echo is then `[[0.0, 0]]`;
  - a free rotor's empty population axis is echoed as `"population": null`;
  - a held ion, whose two rows the population declares held, is echoed with `"held": true`, its held levels read back
    as `start_mM` (each the row's amount over its volume), and `"volumes_pL": null`, whatever volumes the definition
    gives the rows;
  - a per-Hz drag is kept in the declaration as declared and converted once, at parse, so the echo reads the declared
    `{"value", "per"}` pair.
- **Not echoed:** the definition's declarations that no block key names, recorded under `definition` alone: arm 4's
  gauge (`closure.gauge_reference`, the outside node, SPEC.md §1), each node's charge anchor (±C V₀, which the checker
  confirms there), and the impermeant counter-ion's amounts. The gauge fixes the potentials' reference alone, and
  `V_PN` is a difference.
- **`start_voltage_mV`** is projected from the declared anchors: the start voltage that they give across the declared
  capacitance, with V_PN's sign (SPEC.md §1).
- **Numbers** compare to 10⁻¹² relative, exact zeros exactly, and `start_voltage_mV` to 10⁻⁶ mV absolute: the anchors'
  start voltage returns V₀ to rounding, far within 10⁻⁶ mV, which is far below every tolerance on `V_PN`. For a
  real-valued key a JSON 4 equals 4.0; the booleans and the integer-typed keys are compared with their types too
  (below).
- **Types.** Booleans (`held`, `turned`) are JSON `true` and `false`, the echo's projections of the held rows and of
  the rotor's turning population. **The integer-typed keys** are exactly these: the lock's values, `rotor.count`,
  `population.steps_per_turn`, `register.lanes` and `register.states`. Every other number, `ion.valence` among them, is
  real-valued. The build parses the lock with a parser of its own that admits only the integers 0 and 1, refuses any
  other value, and writes them back as integers, and the echo compares them as integers. A value of the wrong type
  with an equal value (1 for `true`, `true` for 1, 1.0 for an integer-typed key, `true` for a real-valued key such as
  `ion.valence`) is a provenance fault, not a departing echo (CRITERIA.md §4): the physics is the registered one.
- **A plant run's echo** differs from its world's block only at the keys its declared change touches: P3's
  `population.slip`, which holds `{"capacity_fmol_s": 5e-10}` (κ/20 at its place), and P6's `rotor.drag`, which holds
  one of exactly two forms, each with the declared value: its world's own pair, with `"per": "Hz"` (a patch at the
  conversion, the declaration written back as declared), or `"per": "rad_per_s"` (a patch that rewrites the
  declaration). Either way the patch reads the per-Hz value as per rad/s. Every other plant's echo is its world's block.
- **A run refused at parse** echoes its world's block as registered, with `step_s` added, key for key, and never the
  engine's raw definition; its `definition` is the declaration submitted, and the checker confirms the two agree.
- **`step_s` is added** to the echo, equal bit for bit to the registered step (null in arm 6); `end_s` is a number.
  The run's arm is not in the echo: it is the run's own, in `inputs.json`'s `runs`.

## 5. Refusals: their kinds, their naming and their message

The exporter sets `refusal.kind` from what the engine raised. Its README lists the mapping, and the checker confirms it.

| Kind | What produced it |
| --- | --- |
| `domain` | The engine refused, by name, a value outside a declared domain, at parse or at run time: a step its admission refuses (its step terms, or X2's step group), a load share or drag outside its range, a stage its root guard refuses (a non-finite root, or an exponential argument whose parts' absolute sum exceeds the declared bound, LAWS.md §9.4) |
| `definition` | A declaration the engine could not read or does not support, at parse |
| `check` | The engine's own energy, material, charge or rotor ledger, its dissipation check, or X2's per-row cap or whole-run conditions, failed a completed row or the whole run |
| `harness` | Anything the engine did not raise, or did not name: the exporter, the driver, memory, a crash, an unnamed numerical error |

- **Naming at run time.** A run-time error is named by the engine's own refusal conditions, run on the refused step's
  start state. Every condition that applies is run, and the message records every name found, in the order run. The
  kind is `domain` where any condition names the error. Among the conditions is the build's bound on the exponentials'
  arguments (LAWS.md §9.4): the engine refuses such a stage through its validity, with a generic domain failure as its
  message, so the naming pass alone names it. A stage that the root's guard refuses for a non-finite root is `domain`
  where a condition names its cause at the step's start state, and `harness` otherwise; either is refused, not failed.
  **An error that nothing names is `harness`,** recorded as unnamed with the engine's message as raised: never
  `domain`, which needs a name, and never `check`, which needs a check's residual.
- **A check's message** (kind `check`) holds, for the ledger that failed, the form
  `<ledger> ledger: residual <num> <unit>, tolerance <num> <unit>` (CRITERIA.md §3.6, M1's form), with the ledger's
  name and unit as the strings note gives them: `rotor_energy` in pJ, `rotor_turns` in rad, and the shared ledgers in
  theirs. This is the engine's own form, which liquid routing's build makes it before this build starts (the lead's
  ruling of 29 November): a stop's message holds a clause for every ledger failing on its row, each in this form (with
  further fields after it, which the form allows), and the rotor's two ledgers write it too. The dissipation check's
  clause names `dissipation`, in pJ. **X2's stops carry the form too:** at the registration tag each holds the clause
  `energy ledger: residual <num> pJ, tolerance <num> pJ`, with X2's |C| and its allowance.
- **The judge reads the message, not only the kind:** a refusal of any kind whose message meets M1's form, an
  occurrence of any ledger of the note with both numbers finite and |residual| > tolerance, is a stop (CRITERIA.md
  §3.6). The exporter still sets the kind as this table says.
- **`time_s`** is the time of the row that failed for kind `check` (a number), and null otherwise.
- **A refusal at parse** has no rows: `t` is [], `series` and `lanes` are {}, and `time_s` is null.
- **Every refused, restarted, retry, plant and support run** uses the one shape of §3. There are no special tables, and no
  key appears only for one kind of run.

## 6. The strings note and the engine constants note

- **The strings note,** `validation/rotary_load/registered_strings.json`, is the lead's, committed and tagged on the
  commit after the registration tag (a file in the tagged commit cannot hold its own revision):

  ```json
  {"kind": "rotary-load registered strings, version 1", "revision": "<40 hex>",
   "ids": {"model": "", "inner_model": "", "solver": "", "kind": "", "law": "", "x2": "",
           "register_model": "", "register_reaction": ""},
   "runs": {"<run name>": {"model": "", "solver": "", "kinds": [], "laws": [], "operators": []}},
   "ledgers": {"<ledger>": "<unit>"},
   "roles": {"rotor_energy": "<ledger>", "rotor_turns": "<ledger>", "energy": "<ledger>", "material": "<ledger>"},
   "constants_note": "ENGINE-CONSTANTS-<yyyy-mm-dd>.json", "constants_sha256": "<64 hex>"}
  ```

  The lead writes it from the protocol's §2 and each world's declared composition, never from a table, and checks it by
  parse before its tag. `runs` holds every registered run, and a retry run's entry is its world's; a run whose model is
  @3 alone names it as `model`, and one under the composite with no operator has `operators` []. `roles` names, for each
  ledger a plant's row names by its role, the engine's name for it. **`ledgers` names every ledger that a clause can
  name, with its unit:** the engine's ten shared ledgers, `local`, `outside` and `total` (fmol), `charge`, `electrode`
  and `global_charge` (C), and `energy`, `reservoir_work`, `electrode_work` and `metabolic_work` (pJ); the rotor's
  `rotor_energy` (pJ) and `rotor_turns` (rad); and the dissipation check's `dissipation` (pJ). **The thirteen are a
  floor,** the builder's list (B4, B12): a note that lacks one is refused (CRITERIA.md §4). The note may name more,
  since the rule governs: it lists every ledger that the registered build's stop can name. A ledger that the build
  renames changes this list first, by a dated change to this file, and the note follows it.
  The material role is the engine's `local`: a stop's head names the first failing ledger in the engine's order,
  `local` before `outside`, and `outside`, which carries the same residual under P7, has a clause of its own, recorded
  (CRITERIA.md §3.6). **A note with a key repeated at any level is refused,** as a table with a duplicate key is
  (CRITERIA.md §4). `ids.x2` is `execution.energy_check.id`'s registered value. A typo is corrected by a dated second
  note with its own tag, before any table is hashed, and never after. Its rehearsal counterpart, `registered_strings_rehearsal.json`, holds every
  invented run.
- **The engine constants note** is CRITERIA.md §11's, in this folder.

## 7. The format sample, and the rehearsal's table

- **The format sample** is the builder's own table code, run on **invented** worlds, with every JSON number replaced by a
  meaningless one of its type, `arm`, `steps`, `seed` and `step_index` included, and every string kept. It covers a
  completed run of each arm 3 to 6, a turned and a free rotor, a refused run of each kind, a stopped run, the restart, a
  plant with its `host_patch`, the retry folder, and the register's lanes. It stands in
  `validation/rotary_load/format_sample/`, and the builder lists every key and type, to the leaf, in a README beside it.
- **"Invented"** means: its volumes, rates, torques, drags, times and concentrations are its own, none of
  `inputs.json`'s; and it differs from every registered world by a factor of at least 2 in one dimensionless group its
  outputs depend on, or by its schedule's structure. The groups are those of LAWS.md: among them A, r b⁺, w₀/A, Θ, N_r,
  b⁺ h, λ and ζ (§2, §3); the capacitor's z²F²/(C RT) against 1/n_N, and the relaxation's rate times h (§6); the
  levels' ratio and the number of switches (§7); and μ±, A − w and M (§8). A rescaled copy is the registered world. The
  groups that a refusal depends on (h against a rate, X2's step group, and each exponential argument's absolute sum of
  parts against a_max, LAWS.md §9.4) may keep their registered values, so that a smoke finds a step or a stage the
  engine refuses.
- **The lead's notes of its sha256s** stand in this folder: `FORMAT-SAMPLE-SHA256SUMS-<yyyy-mm-dd>`, for the sample the
  judge parses before its tag, and `FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<yyyy-mm-dd>`, for the sample the lead
  regenerates at the registration tag. Each lists every file of its sample (tables, `SHA256SUMS`, records, README) in
  `SHA256SUMS` form, with paths of any depth relative to the sample's root.
- **The judge parses the sample before its tag** with the code that will read the registered tables, in a
  structure-only mode (keys, nesting and types, no number), must find no fault, and reports the entry kinds found and any
  departure. A departure of the sample is the builder's to fix; a change of the contract is a dated change to this file
  by the author, before the judge's tag.
- **Never taken from it:** a number, a list length, an order of keys or entries, an equality between its numbers. No
  tolerance, scale or verdict depends on it. A table whose sha256 is a line of either note is refused in judgement, and
  nothing of it is judged.
- **At the registration tag** the lead regenerates the sample at the merged head and compares it key by key and type by
  type. A difference returns to the author, before the tag, never after.
- **The rehearsal's table** is one file, `table-rehearsal/table_arm0.json`, with its `SHA256SUMS`, holding every run of
  `inputs_invented.json`, each with the arm that file gives it, and names prefixed `inv-`. Its `engine_revision` is
  checked against `registered_strings_rehearsal.json`'s `revision`. Every other rule applies.
