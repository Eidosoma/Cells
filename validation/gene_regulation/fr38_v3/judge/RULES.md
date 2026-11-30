# FR-38's third comparison: the judge's rules

**Written on 29 November 2026 from the spec at the criteria tag `fr38-v3-criteria-2026-11-29` (f272df69),
before any engine-side code (D308).** Branch `fr38-v3-judge`, cut from that tag.
- **Rules commit:** 982ca1f1, with nineteen questions open.
- **Reading 1** (`spec/READING-1-2026-11-29.md`, 7dc49559) came in by a fast-forward merge.
- **Amendment 1** (`spec/AMENDMENT-1-2026-11-29.md`, tagged `fr38-v3-criteria-amendment-1-2026-11-29` at
  40bdb4f7) came in by a merge. It rules every question this file raised, Q1 to Q26 (§18).
- **Readings 2 to 5** came in by merges:
  - reading 2 (4bb0ae30) confirms the three readings this file took of amendment 1;
  - reading 3 (e09471e2) fixes how the references form route-2 plant distances, which the judge reads unchanged;
  - reading 4 (23bf48ee) gives an entry refused at parse its forms (§7.2);
  - reading 5 (cfd35c1f) marks a refusal at parse by its kind, sets `time_s` by kind, and sets `checks` null at a
    refused entry (§7.2).

**What this file states.**
- How the judge implements CRITERIA.md, TABLE.md, SPEC.md §8 to §12, READOUTS.md, LAWS.md §9, `inputs.json`,
  reading 1 and amendment 1, and which key it reads for each quantity.
- Where the spec says something, the spec governs. A dated reading or amendment governs where it rules. This
  file adds no band, class or criterion.

**What its author read and did not open.**
- **Read:** the protocol and the spec folder at the criteria tag, by `git archive`; the sheet sections that
  LAWS.md §0 names, at the same tag; reading 1; amendment 1 with the fifth section of CHANGES.
- **Not opened:** `src/`, `tests/`, `lean/`, any `references/` folder, any builder code, FR-38's earlier judges
  and references, `validation/assembly_lineages_v2/agreement.py` and `validation/gene_regulation/cohort.py`
  (the lead's ruling on Q22).

## 1. The judge's inputs

| Input | Where | Read by |
| --- | --- | --- |
| The registration's inputs | `spec/inputs.json` | §2's reader. Its sha256 is computed from its bytes at run time |
| The lead's dated reading and the amendment | `spec/READING-1-2026-11-29.md`, `spec/AMENDMENT-1-2026-11-29.md` | By the judge's author, into these rules |
| The invented worlds' inputs | `references/out/invented_inputs.json`, in `inputs.json`'s schema (reading 1, item 3) | §2's reader. It stands in for `inputs.json` for the invented files and the rehearsal |
| The references | `references/out/reference_invented_{A,C,D}.json` first, then `reference_{A,C,D}.json` | §2, then C0 (§6) |
| The tables | `table/table_{A,C,D}.json` with `table/SHA256SUMS`; the retry's in `table-retry/` | §2, then C0 (§7) |
| The engine constants | `spec/ENGINE-CONSTANTS-<date>.json`, the latest | §15 |
| The execution keys | `spec/EXECUTION-KEYS-<date>.json`, the latest (amendment 1, item 1) | §15 |
| The format sample's two notes | `spec/FORMAT-SAMPLE-SHA256SUMS-<date>[-n]`, `spec/FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<date>[-n]` | §16 |

- Nothing else is read.
- **No sha256 is a literal in the judge's code** (AGENTS.md). Each hash is computed from bytes at run time,
  or read from the lead's notes.

## 2. The strict reader

Every JSON file goes through one reader.
- **A duplicate key** in any object refuses the file, naming the key and its path.
- **`NaN`, `Infinity`, `-Infinity`,** and a literal that overflows binary64 (such as `1e400`), refuse the file,
  naming it.
- **Number tokens keep their type.** A token with no `.`, `e` or `E` is a JSON integer; every other number is
  a JSON real. `true` and `false` are booleans and never numbers.
- **The sign of zero is kept:** `-0.0` reads back as −0.0.
- A file that does not parse is refused, naming the parser's position.

## 3. The family model, formed from a family block

Every rule is formed from a family block: `inputs.json`'s for a registered world, and
`invented_inputs.json`'s for an invented world. The run list and `judge_plants` come from the same file. None
is formed from a literal of a registered world.
- **Places** and their kinds (`cell`, `finite node`, `held bath`) and volumes. The rows at a place are the keys
  of `starts.<place>`.
- **The output grid:** t_i = i × `output_every_s` for i = 0 … `horizon_s` / `output_every_s`, so N_out outputs.
  At a step dt, S = `horizon_s` / dt.
  - h is the judged step: 0.5 s, and 0.25 s at the retry, where S_h = horizon / 0.25 s in e_round and ρ_R
    (amendment 1, item 13, Q20 (a)).
- **Events and generations,** from `replacements`. Each slot's founder g0 is born at 0. Generation k is born
  at its event's `time_s` and dies at the slot's next event. A generation of a slot with no event lives
  throughout. Version 1 admits one event per slot.
- **Routes:** chains with their releases, fates and pools; loss routes (`degradations`, `outside_degradations`,
  and `zero_rate_route` in `D rate0` and its plant); exports. A route at rate 0 is idle.
- **The labels** of a labelled row, in SPEC.md's order.
  - First come `labels.declared`, in order.
  - Then, for each chain of `labels.producers` in its order, and for each generation k of its cell in birth
    order: `<cell>-g<k>-<chain>`, followed by `<cell>-g<k>-<chain>-<w>` for each of the producer's windows in
    its order.
  - N_ℓ is their number.
- **Cohorts,** from `cohorts[]`: chain, generation, fate, row, window, label, places, `t2_s` and `ts_s`.

## 4. Series: names, kinds, and what is published

**Every series name of READOUTS.md §1 maps to one kind.** For C2 and C3 it fixes p, κ, s_y and the status. κ is
held as a symbol and read from §15's note. The p column is amendment 1, item 12's table.

| Series | Kind | p | κ | s_y (READOUTS.md §4) | C3 |
| --- | --- | --- | --- | --- | --- |
| `n_<row>@<place>`, `H@<release>` | amount | 3 | κ_A | max_t \|y\| | judged |
| `E@<chain>`, `F@<pool>` | machines | 3 | κ_A | max_t \|y\| | reported |
| `int_J_I@<chain>`, `int_S@<chain>`, with their `/g<k>` | stage sums | 3 | κ_A | max_t \|y\|; a generation's: max_t \|X\| of its cumulative counter X | reported |
| `int_Q@<chain>`, `int_Q@<release>/<fate>`, `int_D@<route>`, `int_D_row@<row>@<place>`, with their `/g<k>` | counter | 3 | κ_A | the same | judged |
| `int_E@<export>`, with its `/g<k>` | net export, formed by the judge as fwd − bwd (R09) | 3 | κ_A | max_t \|y\|; a generation's: max_t \|`int_E@<export>`\| (reading 1, item 6) | judged |
| `int_E_fwd@<export>`, `int_E_bwd@<export>`, with their `/g<k>` | one-way counter | §15's p (2 without a note) | κ_A | max_t \|y\|; a generation's: max_t \|X\| | judged |
| `rem_C@<chain>`, `rem_W@<chain>`, `rem_H@<release>` | removal counter | 3 | κ_A | max_t \|y\| | judged |
| `replaced_removed_<row>@<cell>`, `replaced_supplied_<row>@<cell>` | replacement record | 3 | κ_A | max_t \|y\| | judged |
| `label_<row>@<place>/<label>` | label | 2 | κ_L | max_t `n_<row>@<place>` | judged |
| `removed_<row>@<cell>/<label>` | removal record by label | 2 | κ_L | max_t `n_<row>@<cell>` | judged |
| `removed_H@<release>/<label>` | removal record by label | 2 | κ_L | max_t `H@<release>` | judged |
| `C@<chain>/<j>`, `W@<chain>` | reported | 3 | κ_A | max_t \|y\| | reported |
| `H_tx@`, `H_rel@`, `H_deg@`, `H_exp@` | heat, reported | 2 | κ_A | READOUTS.md §4's heat scale | reported |
| `G_minus_G0`, `G_out`, `G_in`, `G_rem@` | energy, reported | 3 | κ_A | READOUTS.md §4's rows | reported |

- **Where the scale is formed.** s_y for the rounding term is formed on the engine's own series at h. For C0,
  it is formed on the reference's own values.
- **A reported readout's κ.** κ_A is taken for every reported readout. It only enters a reported tolerance, so
  no verdict rests on it.
- **The published series** of a family are READOUTS.md §2's. The judge forms them from the family block by
  that section's rules, and its self-test checks that they reproduce §2's lists at `inputs.json`.
  - **Rows:** a row at a place is published where a route of the family moves it there: a chain's draws,
    releases and fates at its cell, a loss route's row and monomer at its place, an export's row at its cell
    and node, and its coupling rows at its cell.
  - **Books:** every hold, machine, stage complex and transit. Every counter of LAWS.md §6 for the family's
    chains, releases, loss routes and exports, with the removal counters only for a replaced slot's chain and
    release (LAWS.md §6; reading 1). `int_D_row` for each fate row at each cell holding its chain, and for
    each exported row at its node.
  - **The replacement:** `replaced_*` for every row at the replaced cell. The generations' counters for the
    slot's chain, release, degradations and exports: READOUTS.md §1's list, with `int_E@<export>/g<k>`
    formed from its parts.
  - **Removal records by label:** each labelled row at the replaced cell, and the slot's hold.
  - **Labels:** each labelled row's labels at every cell and finite node where the row is published.
  - **Energy:** every heat class, `G_minus_G0`, and in a family with an event `G_out`, `G_in` and
    `G_rem@<chain>`.
- **The status** is READOUTS.md §5's. A reported series' constant entries are still judged by C1.
- **Not compared, recorded only:** every series that is not published, such as K and Y, the node's N, a held
  bath's rows, and `label_R_s@space_0/*`. They enter E1 to E4 and C4.

## 5. The entry classes (SPEC.md §8, as amendment 1, item 10 amends rule 10)

**The judge forms every (run, series, output) class from SPEC.md §8's rules, never from a file** (CRITERIA.md
§2). Every entry that no rule makes `constant` is `stepped`; there is no `spread`.

| Rule | The judge's test (t an output) |
| --- | --- |
| 1 | a label at t = 0, unless it is `pool0` |
| 2 | a label of generation k ≥ 1, at t ≤ its birth |
| 3 | a window label `<cell>-g<k>-<chain>-<w>` whose window has `from_s` ≥ the generation's death or `to_s` ≤ its birth, at every t |
| 4 | a window label at t ≤ its window's `from_s` |
| 5 | on a row that no export moves: a producer's label at a cell other than its producer's cell, at every t |
| 6 | on a row that no export moves, at a replaced cell, at t > t_e: every label but the declared base (`labels.in_force`) and the newcomer generation's labels |
| 7 | the base label of a row with no loss route in use (none, or only rate-0 routes) at any place, in a family with no replacement, at every t |
| 8 | `removed_<row>@<cell>/<label>` at t ≤ t_e, and at t > t_e where `label_<row>@<cell>/<label>` at t_e is constant by rules 1 to 7 |
| 9 | `removed_H@<release>/<label>` at every t for every label but the base, and the base's at t ≤ t_e |
| 10 | at t = 0: every counter of LAWS.md §6 with the generations' own (`int_E@<e>/g<k>` among them), **every summed loss `int_D_row`** (amendment 1, item 10), every heat, `G_minus_G0`, every `C@<chain>/<j>`, `W@<chain>`, and `E@<chain>` where the machine is `returned` |
| 11 | at t ≤ t_e: every removal counter, `replaced_*`, `G_out`, `G_in` and `G_rem@<chain>`; and every generation's own counter at t ≤ its birth |
| 12 | at every t: `int_D_row` of a row with no route in use at its place, and `int_D@<r>` and `H_deg@<r>` of an idle route |
| 13 | a cohort's count, or its route-2 target at any place or in total, at a sample where its label's class is constant at every one of its places by rules 1 to 7. The ratio is `null` where the count at t2 is constant, and `constant` +0.0 where only the count at ts is |

- **Checked against the protocol's enumeration** (its §12). At `inputs.json`, rules 1 to 7 give 5270 constant
  label entries in A, 189 in C and 486 in D (one run each). Rule 8 makes 12 removal-record labels constant after
  the event in A. The classifier reproduces each count, and a self-test asserts it.
- **A run's classes are its reference run's** (§13's mapping). `D rate0` takes `D`'s classes for the series it
  shares with `D`, and rule 12 for its route's two series.

## 6. C0 on the references (CRITERIA.md §3.0)

**The order:** the three invented files first, then each reference file, before any engine run and again at
judgement. **Any fault refuses the file, naming it.**

1. `kind` is `cells.fr38_v3.reference@1`, and `family` is the file's.
2. **Units:** `units` holds `amount` `fmol`, `energy` `pJ`, `time` `s`, `volume` `pL`, and `copy_fmol` bit equal
   to the inputs' `constants.copy_fmol`.
3. **The inputs:** `inputs` equals the family block of `inputs.json`, value for value: strings and booleans
   equal, numbers equal in value, objects with the same keys, and lists with the same length and order.
   - `inputs_sha256` is the sha256 of the bytes of `inputs.json` at the revision the judge runs from.
   - For an invented file, both checks read `references/out/invented_inputs.json` instead (reading 1, item 3).
4. **The times:** `times_s` is the family's output grid, bit for bit.
5. **The runs:** one entry per reference run of SPEC.md §5 (`A`; `C`; `D` and `D rate0`). Each holds `series`,
   `survival`, `route2` and `checks`.
   - **`D rate0`'s entry** holds only its route's two series (reading 1, item 1).
   - Its `survival` and `route2` are empty lists.
   - Its `checks` are its own, every check present, with its idle route in `largest_y`.
6. **Every published series** of §4 is present, with `class`, `value` and `accuracy`, each a list of N_out
   entries, plus `scale` and `status`.
   - **Classes:** `class` is `constant` or `stepped`; `spread` refuses.
   - **Constant entries:** the value is +0.0 bit for bit, and the accuracy null.
   - **Stepped entries:** the value is a finite real, and the accuracy a finite real ≥ 0.
   - **Status:** `status` is READOUTS.md §5's.
7. **Every class** equals §5's at every entry, rule 10's `int_D_row` among them. A difference refuses the
   file, naming the run, series and time.
8. **Every scale** is checked against READOUTS.md §4's formula, formed from the published doubles: \|stated −
   formed\| ≤ 10⁻¹² × formed (amendment 1, item 4).
   - Where the formed scale is zero, the stated one must be exactly +0.0.
   - `int_E@<e>/g<k>` is scaled by `int_E@<e>` (reading 1, item 6).
   - `D rate0`'s scales are formed with `D`'s shared series beside its own two, since its heat scale sums over
     the run's heat classes.
9. **Every judged entry's accuracy** is ≤ 10⁻¹¹ s_y against its own scale. That covers each stepped entry of a
   judged series, each stepped survival count, each stepped ratio (whose s_y is 1), and each stepped route-2
   entry.
10. **Survival:** one entry per cohort and ts, with `cohort`, `t2_s`, `ts_s`, `alive_t2`, `alive_ts`, `ratio`
    (an entry, or null) and `scale`. Classes follow rule 13.
11. **Route 2:** one entry per cohort, ts and place of the cohort's `places`, and one with `place` `total`. Each
    has `class`, `value`, `accuracy` and `scale`. Classes follow rule 13.
12. **Checks:** in every run, every check of SPEC.md §9 for the family is present by its SPEC.md §11 name.
    `largest_x_E` holds every export ID, and `largest_y` every loss route ID of the run. Their values are
    recorded.
13. **Plants** (reading 1, item 2; amendment 1, item 8). Every entry has SPEC.md §11's keys and `distance_over`.
    - **Its `quantity`** is a series name, `route2/<cohort>@<place>` or `@total`, or
      `survival_ratio/<cohort>`.
    - **`distance_over`** is `"stepped entries"`, `"every output"` or `"no stepped entry"`.
      - It is `"every output"` for `Pd1`'s three C1 quantities and `Pa2`'s labels, and nowhere else.
      - Elsewhere it is `"no stepped entry"` exactly where §5's classes give the quantity no stepped entry,
        and `"stepped entries"` otherwise.
    - **A `"no stepped entry"` entry** has null `time_s`, `honest` and `planted`, `relative_distance` 0.0, and
      for route 2 a null `grid_error`.
    - **Every other entry** has real `time_s`, `honest` and `planted`, a real `relative_distance`, and for
      route 2 a real `grid_error`.
    - **A null `relative_distance`** is accepted only with a stated scale of 0.0.
    - **Every quantity that SPEC.md §10 names** for a plant the references size has its entry, a distance of 0
      included. A quantity missing is a fault.
14. **Method and provenance:** the keys of SPEC.md §11's layout are present. Their values are recorded.

## 7. C0 on the table (CRITERIA.md §3.0; TABLE.md; amendment 1)

### 7.1 The files

- **`SHA256SUMS`** (TABLE.md §1). The judge computes each table's sha256.
  - A table missing from `SHA256SUMS`, or whose hash departs, is refused for its hash.
  - An absent `SHA256SUMS`, a malformed line, or a name listed twice (amendment 1, item 14) leaves the table it
    should name missing from the list.
  - **This refusal is not a C0 refusal:** its entries are judged, a fail among them stands, and it caps the
    verdict of every run in the table (R07).
- **A table whose sha256 is in either sample note** is refused in judgement (§16).
- **Top-level keys:** `kind` (`cells.fr38_v3.engine_table@1`), `family` (the file's), `runs`, `missing` (a list
  of [string, string] pairs) and `units` (the four of TABLE.md §2).
- **Run names.**
  - A judge plant's name (`judge_plants`) is ignored and recorded.
  - Any other name that the inputs file does not register for the family is refused, nothing of it is judged,
    and the family is at best inconclusive.
  - Names are matched exactly, never by position.
- **Keys.**
  - A run's keys are its `inputs.json` `keys`, or in `table-retry/` the retry's three steps (`A restart`: its
    two parts).
  - A key outside them is a fault.
  - A registered (run, key) in neither `runs` nor `missing` is missing. One in both is a fault.

### 7.2 An entry

Each check names the fault it finds. A C0 refusal of an entry refuses that rung, and its numbers are not read
(CRITERIA.md §4.1, item 3).

1. **Keys and types:** every key of TABLE.md §3 is present, with amendment 1's `execution`.
   - `status` is `completed` or `refused`.
   - `run` is the run's name, and `role` its role in the inputs file.
   - `step_s` is a real equal to the key's step (for `A restart`'s and `Pa5`'s parts, the run's step), and
     `steps` an integer. `steps` is flagged, never refused, where it departs from the horizon over the step.
   - `t` is a list of reals, and `series` an object of lists of reals.
   - `events` is a list.
   - `energy_check` is null or `{id, cap, other}`; `restart` is null or `{time_s, step_index, through}`;
     `host_patch` is null or `{id, target, change}`; `refusal` is null or `{kind, message, time_s}`.
   - `execution` is an object, and null at a refusal at parse.
   - `checks` is a JSON object at a completed entry (amendment 1, item 2).
   - `source` is checked by item 4.
   - `record` is a string, and `record_sha256` 64 hexadecimal digits.
2. **Status:** `completed` has `refusal` null. `refused` has a `refusal` whose `kind` is TABLE.md §5's
   (`domain`, `definition`, `check` or `harness`), and whose `message` is a string. **A refused entry has no
   rows:** `t` is [] and `series` {} whatever its kind (amendment 1, item 9). A refused entry with rows is a
   fault.
   - **`time_s` by kind** (reading 5): null at `definition`; a real at `domain` and `check`, the failing row's
     time; at `harness` a real (the last row written) or null (no row written).
   - **`checks`** is null at every refused entry and an object at every completed one (reading 5; amendment 1,
     item 2).
   - **An entry refused at parse is one of kind `definition`** (reading 5). It takes reading 4's forms, and only
     it:
     - `inputs` null, since nothing was parsed to read back;
     - `definition` an object, the declaration as submitted;
     - `execution` null;
     - `events` [];
     - `restart` null, a part 2's included;
     - `energy_check` null, which is not counted as a departing execution.

     A departure from any of these is a fault. Every other kind keeps the forms of a parsed run, a `harness`
     refusal after parse among them, and elsewhere each of these forms remains the fault it is (items 7 to 11).
3. **The type rule** (amendment 1, item 6) covers the contract's own keys:
   - `t` and `series`, each number a finite JSON real;
   - the time keys `step_s`, `events[].time_s`, `restart.time_s` and `refusal.time_s`, and `energy_check.cap`,
     each a JSON real;
   - the integer keys `steps`, `source.blas_threads`, `restart.step_index` and `events[].generation`, each a
     JSON integer.

   It does not reach inside the recorded objects `definition`, `execution`, `energy_check.other`, `checks` and
   `restart.through`, whose integers and nulls pass.
4. **`source`:** its ten keys of TABLE.md §3, all strings except `checkout_dirty` (a boolean) and
   `blas_threads` (an integer).
   - It refuses where a key is missing, a type departs, or `checkout_dirty` is true.
   - All of it is recorded. Entries that differ from one another in `engine_revision` or `snapshot` are
     flagged, and so is a `snapshot_patch_sha256` that is not the sha256 of an empty file (computed at run
     time).
5. **The output times.** A completed entry's `t` is its run's grid, bit for bit: 0 to the horizon, part 1 to
   the checkpoint, part 2 from it.
6. **The series.** A completed entry carries every series of TABLE.md §4.1 for its role, each as long as `t`.
   - A twin carries no label and no removal record by label, and lacks none.
   - A series the role does not list is recorded, and judged nowhere. So is a label at a held bath.
7. **`inputs`,** against the role's echo of TABLE.md §3.1, formed from the family block, with exactly its keys:
   an extra key refuses (amendment 1, item 6).
   - `step_s` stands at `inputs.grid.step_s` (amendment 1, item 13, Q3).
   - `Pa1`'s `labels.schedules` is `{<source>: <the change's schedule list>}` (Q4).
   - Reals agree to 10⁻¹² relative, and a declared zero exactly. Integers, strings and booleans agree exactly.
   - An integer-typed key holds a JSON integer; a real-typed key holds any JSON number.
   - Each role's designed difference is TABLE.md §3.1's: the twin, `D rate0`, the restart's parts and the
     plants.
8. **`events`.** In a family with replacements, it is exactly the registered ones: `kind` `replacement`, with
   `time_s`, `slot`, `template` and `generation` equal to the family block's. Elsewhere it is [].
9. **`energy_check`.** An honest run has `id` `cells.execution.step_doubled_energy@1` and `cap` 0.002, compared
   exactly; a plant run has null.
   - **A departure on an honest run is a departing execution** (amendment 1, item 13, Q11): the rung is refused,
     its numbers are read, and a fail among them stands.
   - **A plant run with an energy check** is unscorable (§14).
10. **`execution`** (amendment 1, item 1). It is compared at every rung and part with its family's filed keys
    (§15), leaf for leaf: integers, strings and booleans exactly, other numbers bit for bit, every key both
    ways.
    - **At an honest run** a departure is a departing execution: refused, its numbers read, a fail standing.
    - **At a plant** it is a definition differing beyond its change: the plant is unscorable.
    - **Without a usable note** nothing is compared, and FR-38 v3 is at best inconclusive.
11. **`restart`** is an object on `A restart`'s and `Pa5`'s part 2, and null elsewhere. Its values are recorded
    for the checker, and a `time_s` other than the checkpoint is flagged.
12. **`host_patch`** is `{id, target, change}` on a patch plant, with `id` its name, and null elsewhere.

## 8. C1, C2, C3 and survival (CRITERIA.md §3.1 to §3.3)

- **Bit for bit:** two binary64 values agree when their encodings are identical, so +0.0 and −0.0 differ. JSON
  integers agree when their values do. Objects and lists agree when every leaf does and their shapes are equal.
- **C1:** every constant entry, in judged and reported series alike, at every rung that runs: the engine's
  value is +0.0 bit for bit. One wrong value fails. It is implemented directly (Q22); the lead checked
  `agreement.judge_constant` against the same cases.
- **C2,** per readout over its compared times: **the stepped entries** (amendment 1, item 8).
  - d₁ = max_t \|y_2h − y_h\| and d₂ = max_t \|y_4h − y_2h\|.
  - est = max(d₁ / (2^p − 1), d₂ / (2^p (2^p − 1))).
  - e_round = κ ε S_h s_y, with ε = 2⁻⁵².
  - τ_r = 3 est + e_ref + e_round, with e_ref the largest stated accuracy over the compared times.
  - It passes when max_t \|y_h − y_ref\| ≤ τ_r.
- **C3:** a readout is resolved where d₁ > 10 e_round and d₂ > 10 e_round. Its order q = log₂(d₂ / d₁) must
  then lie in [p − 0.5, 3.5]. Otherwise q is reported.
  - C3 is reported, not judged, for `E@`, `F@`, `int_S@` and `int_J_I@` with their generations' counters, and
    for route 2. Their C2 stays judged.
  - The reported readouts carry the τ and the q that C2 would form, at amendment 1, item 12's p.
- **Survival,** per cohort.
  - **The count** at a sample is Σ_q `label_<row>@q/<cohort label>`, summed in binary64 over the cohort's
    `places` in order. The counts at t2 and at each later ts form one C2 readout: p 2, κ_L, and s_y =
    max_t Σ_q `n_<row>@q` on the engine's series at h.
  - **The ratio** is the judge's: alive_ts / alive_t2, undefined where alive_t2 is +0.0. Its tolerance is
    τ (1 + ratio_ref) / alive_t2,ref, with τ the counts' τ.
  - **Where a count is constant** (rule 13): constant at t2 means both counts +0.0 bit for bit, the ratio
    undefined, and a ratio of 0, NaN or infinity fails. Constant at ts only means that count +0.0 and the ratio
    +0.0, bit for bit. Anywhere else an undefined ratio fails.

## 9. Route 2's host form (LAWS.md §9; CRITERIA.md §3.2)

Per cohort (chain ρ, generation g, fate f, window [t1, t2)), on its `places` P, over the run's outputs.
- **Loss:** on interval i, K_q,i is the sum of the declared rates of f's loss routes at q, read from the family
  block. From an event on, the replaced cell's routes take their template's rates.
- **Export e from c into o:** α_e,i = ΔE⁺_e,i / I_c,i and β_e,i = ΔE⁻_e,i / I_o,i.
  - ΔE± are the increments of `int_E_fwd@e` and `int_E_bwd@e`.
  - I_q,i = (n_f,q(t_i) + n_f,q(t_(i+1))) h_i / 2, from `n_<f>@<q>`.
  - On the interval leaving an event, the replaced cell's start value is `replaced_supplied_<f>@<cell>`'s
    increment at that event.
- **Inflow:** u_i = ΔA_i / h_i at the producer's cell, on intervals inside [t1, t2), and 0 elsewhere. A is the
  generation's own release counter into f: `int_Q@<release>/<fate>/g<k>` at a replaced slot, and
  `int_Q@<release>/<fate>` for a chain with one generation.
- **The update:** x(t_(i+1)) = exp(K_i h_i) x(t_i) + [∫₀^h_i exp(K_i s) ds] u_i e_c, with x(t1) = 0. Both terms
  come from one matrix exponential of the augmented generator, by scaling and squaring.
- **At an event at t_e:** the value at t_e is read before the removal. Then x_c is set to 0 at the replaced
  cell, and every other place keeps its amount.
- **Readouts:** x_q(ts) at each place, and Σ_q x_q(ts), summed in the order of `places`.
- **The structural zero:** where every ΔA_i inside the window is exactly 0, every readout is +0.0 by rule.
- **The grid error g(ts):** \|the form on every output − the form on the outputs of even index\|, per readout,
  at h. It is refused for insufficient resolution where [t1, t2) holds no odd-index output, or where t1, t2, t_e
  or a ts is not an even-index output.
- **est:** the form on each rung's records, at the lowest p among the counters it reads: the release counter's
  3, and the one-way counters' §15 p where the cohort's row is exported (amendment 1, item 12).
- **τ(ts)** = 3 g(ts) + 3 est + e_ref + (κ_A ε S_h + 64 ε N_out) s_y, with s_y the maximum over outputs of A's
  counter on the engine's series at h. The test is per sample: \|y_h(ts) − y_ref(ts)\| ≤ τ(ts).

## 10. C4, the engine-only identities (CRITERIA.md §3.4)

**At every output of every rung that runs,** with S that rung's steps and max|terms| the largest magnitude among
the identity's terms there: \|residual\| ≤ FLOOR + κ_I ε S max|terms|, unless a row says otherwise.

| Identity | The terms the judge reads |
| --- | --- |
| Membership sum | Σ `label_<row>@q/<ℓ>` in §3's order, left to right, against `n_<row>@q`, at every published place: bound (κ_M + N_ℓ + 1) ε n. Reported beside it: the residual against (κ_M,expected + N_ℓ + 1) ε n, with κ_M,expected from §15 |
| Removal records | Σ `removed_<row>@<cell>/<ℓ>` against `replaced_removed_<row>@<cell>`, and Σ `removed_H@<rel>/<ℓ>` against `rem_H@<rel>`: the same bound |
| The hold | H(0) + `int_Q@<chain>` = `H@<rel>` + Σ_f `int_Q@<rel>/<f>` + `rem_H@<rel>`. `rem_H` is 0 at a release no event empties (LAWS.md §6; the sheet's §9.7) |
| Each fate row at its cell | n(t) = n(0) + `int_Q@<rel>/<f>` − `int_D_row@<f>@<cell>` − Σ_e (fwd − bwd) + (`replaced_supplied_<f>@<cell>` − `replaced_removed_<f>@<cell>`), the event terms 0 at a cell with no event |
| The node | `n_<f>@<o>`(t) = `n_<f>@<o>`(0) + Σ_e (`int_E_fwd@e` − `int_E_bwd@e`) − Σ `int_D@<route at o>` |
| The export's parts | `int_E@e` = `int_E_fwd@e` − `int_E_bwd@e`: recorded, counts in no verdict (R09) |
| The summed loss | `int_D_row@<row>@<place>` = Σ_(r at place) `int_D@r`, at every published `int_D_row` |
| Per producer and generation | H(t_b⁺) + A_g = H_g,end + Σ_f [n_f(t_end) − n_f(t_b⁺)] + Σ_f D_g,f + E_g, with CRITERIA.md's readings: `/g<k>` counters at a replaced slot, the cumulative ones for one generation; g0 of a replaced slot ends at t_e with H_g,end = `rem_H@<rel>`; a newcomer starts from `replaced_supplied_<f>@<cell>` with H(t_e⁺) = 0. A generation's identity is formed at outputs from its birth (t ≥ 0 for g0, t > t_e for g1) |
| The machines | `F@<pool>` + Σ_(chains on pool) `E@<chain>` − M_pool = 0, with M_pool = `machines_copies` × `copy_fmol` |
| The residues | r `int_S@<chain>` = `W@<chain>` + L `int_Q@<chain>` + `rem_W@<chain>`, with `rem_W` 0 at a chain no event touches |
| The moieties | Σ_places Σ_rows w_m n + w_m,res (W + L H) − its value at t = 0 = Σ_rows w_m (supplied − removed) − w_m,res (`rem_W` + L `rem_H`), with w_m from `species.<row>.moieties` and w_m,res the product row's weight over L |

- **H(0), n(0) and the totals at t = 0** are read from the run's own rows at t = 0.
- **`A restart`** is one run in two parts (amendment 1, items 11 and 13, Q16 and Q24).
  - S is the horizon over h at both parts.
  - Part 1's identities run on its own rows.
  - Part 2's identities run on part 1's rows before the checkpoint followed by its own, so their t = 0 terms
    and g0's n_f(t_e) come from part 1. Only part 2's outputs are judged there. Without part 1's rows, part 2's
    C4 is not formed.
  - `Pa5`'s part 2 carries no C4.
- **A twin** forms every identity but the two that read labels.
- **An engine-refused rung** has no rows and forms no identity (amendment 1, item 9).

## 11. E1 to E4 (CRITERIA.md §3.5; amendment 1, item 2)

At every rung both runs completed, bit for bit unless stated, over the named series, matched by name and by
output time.

| Equality | The judge compares |
| --- | --- |
| E1, a run against its twin | Every series the twin's role carries (TABLE.md §4.1), the unpublished rows included. And `checks`: the twin's is a bit-equal subset of its run's. Every path through object keys is a path of the run's, with the same JSON type and a bit-equal leaf; a list is a leaf compared whole, element by element, at the same length; the run may hold paths the twin lacks |
| E2, `A restart` against `A` at h | Every series of TABLE.md §4.1: part 1's at each output to the checkpoint, and part 2's from it to the horizon. And part 2's `checks` against `A`'s: the same paths both ways, bit equal at every leaf |
| E3, `A reordered` against `A` | E1's physical series bit for bit. Each label and removal record by label within ρ_R = κ_R ε S_h s_y, with s_y the label's scale on `A`'s series at that rung and S_h the judged step's count at every rung (Q20 (b)) |
| E4, `D rate0` against `D` | Every series of `D`'s role, the labels included |

- **A difference in any other key** is flagged to the checker and reported, and fails nothing by itself. So is
  a `checks` difference in E3 or E4.
- **An equality is formed only where both entries completed** and neither is C0-refused.

## 12. Engine stops and refusals (CRITERIA.md §3.7; TABLE.md §5; amendment 1)

| Case | The judge's outcome for that rung |
| --- | --- |
| An honest run refused with kind `check` | Fails by its record, whatever else it shows |
| Kind `domain`, `definition` or `harness` | Refused. The entry has no rows, so nothing of the rung is judged (amendment 1, item 9) |
| A C0 fault in the entry | Refused, its numbers not read |
| A table refused for its `SHA256SUMS` | Its entries judged, and its runs at best refused |
| A departing execution: an honest run whose `energy_check` or `execution` departs (§7.2, items 9 and 10) | Refused, its readouts judged and a fail standing |

- No refused run takes the retry.
- Two places can hide a fail behind a refusal: a C0 refusal's entry, and an engine-refused rung, whose state
  the engine does not write (amendment 1, item 9).

## 13. Verdicts, the mapping and the retry (CRITERIA.md §4)

**The mapping.**
- **Every table run maps to its family's reference run:** `A` and every plant whose honest run is `A`,
  `A reordered` or `A restart` map to the reference's `A`; `C`'s runs map to `C`; `D`, `D unlabelled` and
  `Pd5` map to `D`.
- **`D rate0` and `Pd1` map to `D`** for every series they share with it, and to `D rate0` for the route's two.
- **Support runs are never compared with the reference.**
- **Series match by name.** The judge forms `int_E` and `int_E/g<k>` from their parts, and forms survival and
  route 2 itself; it matches those to the reference's entries by cohort, ts and place.

**A run** (§4.1, item 2 as amendment 1, item 7 amends it).
1. **Every entry that can be formed is judged:** a stepped entry needs its three rungs; C1, C4 and E entries are
   judged at the rungs that ran.
2. **It fails** if any judged entry fails: a C1, C4 or E entry; or a C2 entry whose readout's order is inside
   its window or unresolved, or is reported rather than judged (route 2 and §3.3's four sums). It also fails on
   a stop by an engine check.
3. **It is refused** if no entry fails and a rung is refused or missing.
4. **It is inconclusive** if any readout whose order C3 judges is resolved outside its window.
5. **Otherwise it passes.**

**A support run** passes, fails or is refused by its E equality, its C4 identities and its C1 entries. It is
never inconclusive.

**`D rate0`** is a judged run. E4 counts in its verdict.

**The retry.**
- Only an inconclusive judged run takes it, from `table-retry/` with h = 0.25 s, together with its support runs.
- Its outcome replaces the first triple's for every run it re-makes. The first triple's equalities at their own
  steps stay judged, and a fail among them stands.
- An inconclusive retry leaves the run inconclusive.

**Controls.**
- **(a) and (c):** a control passes when every run passes and every plant is caught. It fails when a run fails
  or a scorable plant is not caught. Otherwise it is inconclusive.
- **(d)** has three sub-controls, mapped by CRITERIA.md §4.2's table, with every other judged entry of family D
  counting for all three.
  - A row of that table that names no run covers its readouts in `D` and `D rate0` alike (amendment 1, item
    13, Q19).
  - (d) passes when all three pass, fails when one fails, and is otherwise inconclusive.

**FR-38 v3** passes when (a), (c) and (d) pass, fails when one fails, and is otherwise inconclusive.

**Caps:**
- an unregistered run name caps its family at inconclusive;
- a missing or refused constants note, or no usable EXECUTION-KEYS note, caps FR-38 v3 at inconclusive (§15);
- an unscorable plant caps its control at inconclusive;
- a table refused for its hash refuses its runs unless a fail stands.

## 14. Plants (CRITERIA.md §6; amendment 1, items 3, 8 and 13)

**Unscorable,** whatever the plant's entries show:
- its honest run's verdict is refused (Q23);
- every entry its named checks read lies on a refused or missing honest rung (Q23). `Pd1`'s C1 check reads no
  honest rung, so only its honest run's refusal leaves it unscorable;
- its entry is refused, by C0 or by the engine;
- it carries an energy check;
- its definition differs beyond its registered change: its echo does, or its `execution` departs from the filed
  keys;
- its negative control fails;
- no named check has a scorable entry (N01, which governs FR-47's rule; per check for `Pd4`).

**Negative controls.**
- **`Pa1`, `Pa2`, `Pa3`, `Pa4`, `Pc1`, `Pc2` and `Pc4`:** E1's physical series equal the honest run's at h, bit
  for bit (for `Pa4`, less the generations' counters). Never `checks`.
- **`Pa5`'s part 1** equals `A` at h in every series at every output to the checkpoint.

**Catches,** each by a named check of CRITERIA.md §6.1, in the plant's must-catch run. Any one named check
catches the plant, and a check over several readouts catches at any one of them (amendment 1, item 3 (b)).

| Kind of catch | The rule |
| --- | --- |
| C2, with one step | At a stepped entry (never a constant one, amendment 1, item 8). The honest first triple's entry at h must pass there, \|y_h − y_ref\| ≤ τ_h (R01), and τ_h must be at most the reference's planted distance over the stepped entries. The plant is then caught if \|y_plant,h − y_ref\| > τ_h. τ_h is the first triple's, never the retry's, formed with the filed constants (Q21) |
| C4 (`Pd4`) | The summed-loss identity on the planted record at h exceeds its bound, at an output where the honest record's same identity passes. No sizing (amendment 1, item 3 (a)) |
| E3 (`Pa2`) | Any label of the planted reordered run departs from `A`'s at h by more than ρ_R at some output |
| E2 (`Pa5`) | Any series of part 2 departs from `A` at h, from the checkpoint. `checks` never counts |
| C1 (`Pd1`) | Any of `int_D@deg_R_s`, `H_deg@deg_R_s` and `label_R_s@cell_0/resyn` departs from +0.0 at a constant entry |
| C0 (`Pd2`) | C0's series check on the judge's copy of `D`'s entry at h, less `int_D_row@R_s@cell_0`, names that series |

- **The planted distance** of a (plant, quantity) is \|planted − honest\| in the reference's entry for it.
  - It is taken over the stepped entries for C2-named quantities (amendment 1, item 8).
  - A `"no stepped entry"` quantity has none, sizes nothing and catches nothing.
  - Route 2's quantity is `route2/<cohort>@<place>` (or `@total`), one per readout at its largest ts, and its
    τ_h(ts) is compared with that distance at each ts. The survival ratio's quantity is
    `survival_ratio/<cohort>`.
- **N01:** a plant with no honest-passing entry among its named checks' entries is unscorable. A C4 check's
  entries are its outputs at h, each scorable where the honest identity passes. A plant with an honest-passing
  entry where no catch fires is not caught, including where τ_h exceeds its planted distance (FR-47's rule).
- **The judge's own plants,** formed from the honest records at h:
  - `Pc3`: route 2 with every β = 0;
  - `Pd2`: `D`'s entry less `int_D_row@R_s@cell_0`;
  - `Pd3`: route 2 for `tx/g0/win/durable` with K = `deg_R_a`'s rate;
  - `Pd4`: `D`'s entry with `int_D_row@R@cell_0` replaced by `int_D@deg_R_a`;
  - `Pd6`: the ratio n_R(ts) / n_R(t2) for `tx/g0/win/durable`.

  A table entry under one of these names is ignored and recorded.

## 15. The engine constants note and the execution keys note

**The engine constants** (CRITERIA.md §7).
- **The judge holds every constant as a symbol.** It reads the values from the latest
  `spec/ENGINE-CONSTANTS-<date>[-n].json`, and holds CRITERIA.md §7's ceilings as its own literals: κ_A, κ_L, κ_I
  and κ_R 64; κ_M 256; FLOOR 10⁻²⁰ fmol.
  - A second note on one date takes `-2`, as the format-sample notes do, and a bare date counts as 1.
  - The latest note is by date, then by suffix.
- **It refuses the note, naming the fault,** where:
  - it is missing or does not parse, or has a duplicate key (named);
  - its `kind` is not `cells.fr38_v3.engine_constants@1`;
  - a value of κ_A, κ_L, κ_M, κ_I, κ_R, FLOOR_fmol, p_int_E_fwd or p_int_E_bwd is missing or not a positive
    finite number;
  - `kappa_M_expected` lacks a family;
  - a `ceilings` entry departs from CRITERIA.md §7's.
- **A value above its ceiling** refuses the note, and the judge reports that the registration stops.
- **A note missing or refused** forms every entry at the ceilings, with p = 2 for the one-way counters and
  κ_M,expected = (N_ℓ + 1)/2. A fail stands, and FR-38 v3 is at best inconclusive.

**The execution keys** (amendment 1, item 1).
- **The note:** `spec/EXECUTION-KEYS-<date>.json`, the latest. Its keys are `kind`
  (`cells.fr38_v3.execution_keys@1`), `date`, `filed_by`, `engine_revision` and `families`. `families` maps each
  family to `{"execution": {…}, "W": <integer>}`.
- **Each family's `execution` is E1's block less `dt` and `energy_check`,** exactly fourteen keys:
  - the integers `capacity`, `extracellular_capacity`, `membrane_capacity`, `edge_capacity`, `face_capacity`,
    `channel_capacity`, `max_steps` and `max_trace_bytes`;
  - the boolean `jit`;
  - the strings `backend`, `precision`, `solver` and `field_solver`;
  - `material_balance_atol_fmol`, an object from the family's declared species to numbers.

  `W` is a positive integer.
- **A note is refused** where it is missing, malformed or of another kind. Malformed covers a note that is
  unparseable, holds a duplicate key (named), lacks a key or a family, holds an `execution` block that departs
  from the fourteen keys and their types, or has a non-positive W. A refused note leaves no comparison, and
  FR-38 v3 is at best inconclusive.
- **Two confirmations, recorded as flags for the checker** and never as faults: `max_steps` against
  ⌈horizon / 0.25 s⌉ + 8, and `max_trace_bytes` against R06's estimate at 0.25 s from W. Both are formed on the
  registered `inputs.json` in every mode, the rehearsal's included, since the note is filed for the registered
  definitions (the first rehearsal's finding).

## 16. The format sample's notes (TABLE.md §6; amendment 1, item 5)

- **The two notes:** `spec/FORMAT-SAMPLE-SHA256SUMS-<date>`, for the sample the judge parses before its tag, and
  `spec/FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<date>`, for the sample regenerated at the registration tag. A
  second note of either kind on one date takes `-2`.
- **Their form:** `sha256sum`'s text form, 64 lowercase hexadecimal digits, two spaces, then the path under the
  sample's root. Every file of the sample is listed: `table/` and `table-retry/` with their `SHA256SUMS`, and
  the README.
- **The reader** reads every file matching either pattern directly in the spec folder, before any table.
  - A malformed line, a note that is not UTF-8, or a path listed twice stops the judgement before any table is
    read, naming the file and the line.
  - A missing note stops it the same way, naming the note. The pre-tag note is required at every judgement.
    The regenerated note is required at the registered judgement, and not at the rehearsal, which comes before
    the lead files it.
  - The union of their hashes is refused in judgement.
- **Before its tag the judge checks the sample** against the latest pre-tag note. Every file under the sample's
  root must be listed with its hash, every listed path must exist, and each hash is recomputed. A file the
  note does not list, a listed file that is missing, or a departing hash is a fault, and a fault stops the tag.
  The tables are then read structure-only:
  - **Kept:** keys, nesting and types; reals where TABLE.md requires reals and integers at the integer keys;
    the entry shape; status and refusal consistency; `source`'s types; the series' value types.
  - **Not checked:** values, the echo, registered run lists and lengths, which series are present, and a family
    table the sample may lack.
  - **Reported:** the entry kinds and run names found, and every key or type that departs.
- **Nothing is taken from the sample:** no number, length, order or equality.

## 17. Reader paths (D308)

Every scored quantity has a reader path from TABLE.md's keys, with amendment 1's `execution`.

| Quantity | Where the judge reads it |
| --- | --- |
| Every C1, C2 and C3 series | `runs.<run>.<step>.series.<name>` at each output of `t` |
| `int_E`, `int_E/g<k>` | formed from `series.int_E_fwd@<e>[/g<k>]` and `series.int_E_bwd@<e>[/g<k>]` |
| Survival | `series.label_<row>@<q>/<label>` for each place of the cohort; s_y from `series.n_<row>@<q>` |
| Route 2 | `series.int_Q@<rel>/<fate>[/g<k>]`, `int_E_fwd@`, `int_E_bwd@`, `n_<row>@<q>`, `replaced_supplied_<row>@<cell>`; rates from the family block |
| C4 | §10's series; M_pool, weights, r and L from the family block; t = 0 values from the run's row 0, part 1's for the restart |
| E1 to E4 | `series`, and `checks` as amendment 1, item 2 defines it |
| A departing execution | `energy_check`, and `execution` against the EXECUTION-KEYS note |
| A plant's change | `inputs` against the honest echo with the change, `execution`, and `host_patch` |
| The planted distance | the reference's `plants[]` by (plant, quantity), over stepped entries with `distance_over` |
| Engine stops | `status`, `refusal.kind` and `refusal.time_s` |

## 18. The questions, and where each is ruled

None is open. `rulings.py` holds the same list.

| Question | The ruling | Where |
| --- | --- | --- |
| Q1, the execution keys | The EXECUTION-KEYS note, compared leaf for leaf (§7.2, §15) | Amendment 1, item 1 |
| Q2, `checks` | E1 a recursive subset with lists compared whole; E2 equality (§11) | Item 2 |
| Q3, `step_s` | `inputs.grid.step_s` | Item 13 |
| Q4, `Pa1`'s schedules | `{<source>: <the change's schedule list>}` | Item 13 |
| Q5, `Pd4` | A C4 catch at honest-passing outputs; either check catches; N01 per check (§14) | Item 3 |
| Q6, the scale check | Within 10⁻¹² relative of the formed scale; a zero scale exactly 0.0 (§6) | Item 4 |
| Q7, the invented inputs | `invented_inputs.json` and the sha256 of its bytes | Reading 1, item 3 |
| Q8, the sample notes | §16 | The lead's ruling; item 5 |
| Q9, `int_E`'s scale | `int_E@<e>` | Reading 1, item 6 |
| Q10, the type rule and extra keys | The contract's own keys; extra keys in `inputs` refuse (§7.2) | Item 6 |
| Q11, `energy_check` | A departing execution | Item 13 |
| Q12, a failing C2 where C3 reports | Fails the run (§13) | Item 7 |
| Q13, the compared times | The stepped entries; plant distances over stepped entries (§8, §14) | Item 8 |
| Q14, `D rate0`'s entry | Its two series, empty survival and route 2, its own checks | Reading 1, item 1 |
| Q15, the plants' names | `route2/<cohort>@<place>`, `survival_ratio/<cohort>`, `grid_error` | Reading 1, item 2; item 8 |
| Q16, C4 on part 2 | Part 1's rows give the t = 0 terms and g0's n_f(t_e) (§10) | Item 13 |
| Q17, a refused rung's rows | A refused run has none, and forms nothing (§12) | Item 9 |
| Q18, `int_D_row` at t = 0 | Constant (§5, rule 10) | Item 10 |
| Q19, `D rate0` in (d) | A row naming no run covers `D` and `D rate0` alike (§13) | Item 13 |
| Q20, h at the retry; E3's S_h; one-way generations' p | As implemented | Item 13 |
| Q21, scoring's τ_h | The filed constants, or the ceilings where the note is missing | Item 13 |
| Q22, the two files | Not opened; C1 and route 2 implemented directly | The lead's ruling; item 13 |
| Q23, an honest run refused | Unscorable where its verdict is refused, or where every named entry reads a refused rung (§14) | Item 13 |
| Q24, S on the restart's parts | The horizon over h at both (§10) | Item 11 |
| Q25, the orders | Amendment 1's p table; the reported readouts' orders (§4) | Item 12 |
| Q26, a name twice in `SHA256SUMS` | That table missing from the list, refused for its hash, its entries judged (§7.1) | Item 14 |

**One reading this file takes and states.** Amendment 1, item 5 requires the notes "at judgement". The judge
requires the regenerated note at the registered judgement, but not at the rehearsal, which comes before the
lead files it.

## 19. Self-tests (CRITERIA.md §8 and amendment 1), and how to run the judge

Self-tests 1 to 15 run on invented data only, in this folder's `selftest.py`, with every case amendment 1 adds
to them. Each states its outcome as the texts do.
- **Added checks:** the classifier's counts (§5); the published lists against READOUTS.md §2 (§4); the
  constants note's refusals; and the notes' rules (§15, §16).
- **The invented data:** `synth.py` builds it. It keeps the registered blocks' IDs and shapes and invents every
  number the tests read.
- **The fixtures:** a world at rest that satisfies every C4 identity, with or without one replacement, and a
  reference that mirrors the engine. They let the tests drive a run to pass, refused, failed or inconclusive.

**Commands.** Run each from this folder with the venv's Python, one thread, in a memory scope:
- `python selftest.py [--out FILE]`: the self-tests;
- `python judge.py c0-references --spec ../spec --references ../references/out`: C0 on the references, the
  invented files first;
- `python judge.py sample --spec ../spec --sample DIR`: the format sample, structure-only, against the lead's
  pre-tag note;
- `python judge.py execution-keys --spec ../spec`: the EXECUTION-KEYS note read, with its sha256, its schema and
  the checker's two confirmations per family;
- `python judge.py judge --spec ../spec --references ../references/out --tables DIR/table [--retry
  DIR/table-retry] [--invented]`: the judgement, or with `--invented` the rehearsal against the invented files.
