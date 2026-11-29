# FR-38's third comparison: the judge's rules

**Written on 29 November 2026 from the spec at the criteria tag `fr38-v3-criteria-2026-11-29` (f272df69),
before any engine-side code (D308).** Branch `fr38-v3-judge`, cut from that tag. It then took the lead's
reading 1 (`spec/READING-1-2026-11-29.md`, 7dc49559) by a fast-forward merge.

- These rules state how the judge implements CRITERIA.md, TABLE.md, SPEC.md §8 to §12, READOUTS.md, LAWS.md §9,
  `inputs.json` and the lead's dated readings, and which key it reads for each quantity. Where the spec says
  something, the spec governs, and a dated reading governs where it rules. This file adds no band, class or
  criterion.
- **Items marked open (Qn) are not implemented** until the lead rules them as dated notes. §18 lists them with
  the lines that raise them. No reading is chosen for them here.
- **Read:** the protocol and the spec folder at the criteria tag, by `git archive`; the sheet sections that
  LAWS.md §0 names, at the same tag. **Not opened:** `src/`, `tests/`, `lean/`, any `references/` folder, any
  builder code, FR-38's earlier judges and references, `validation/assembly_lineages_v2/agreement.py` and
  `validation/gene_regulation/cohort.py` (Q22).

## 1. The judge's inputs

| Input | Where | Read by |
| --- | --- | --- |
| The registration's inputs | `spec/inputs.json` | §2's reader. Its sha256 is computed from its bytes at run time |
| The lead's dated readings | `spec/READING-<n>-<date>.md` | By the judge's author, into these rules: reading 1 is folded in |
| The invented worlds' inputs | `references/out/invented_inputs.json`, in `inputs.json`'s schema (reading 1, item 3) | §2's reader. It stands in for `inputs.json` for the invented files and the rehearsal |
| The references | `references/out/reference_invented_{A,C,D}.json` first, then `reference_{A,C,D}.json` | §2, then C0 (§6) |
| The tables | `table/table_{A,C,D}.json` with `table/SHA256SUMS`; the retry's in `table-retry/` | §2, then C0 (§7) |
| The engine constants | `spec/ENGINE-CONSTANTS-<date>.json`, the latest dated note | §15 |
| The format sample and the lead's two notes of its hashes | `spec/FORMAT-SAMPLE-SHA256SUMS-<date>`, `spec/FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<date>` | §16 |

- Nothing else is read.
- **No sha256 is a literal in the judge's code** (AGENTS.md). Each hash is computed from bytes at run time,
  or read from the lead's note.

## 2. The strict reader

Every JSON file goes through one reader.
- **A duplicate key** in any object refuses the file, naming the key and its path.
- **`NaN`, `Infinity` and `-Infinity`** refuse the file, naming the path.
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
  At a step dt, S = `horizon_s` / dt. h is the judged step: 0.5 s, and 0.25 s at the retry (Q20).
- **Events and generations,** from `replacements`. Each slot's founder g0 is born at 0. Generation k is born
  at its event's `time_s` and dies at the slot's next event. A generation of a slot with no event lives
  throughout.
- **Routes:** chains with their releases, fates and pools; loss routes (`degradations`, `outside_degradations`,
  and `zero_rate_route` in `D rate0` and its plant); exports. A route at rate 0 is idle.
- **The labels** of a labelled row, in SPEC.md's order. First `labels.declared`, in order. Then, for each chain
  of `labels.producers` in its order, and for each generation k of its cell in birth order:
  `<cell>-g<k>-<chain>`, followed by `<cell>-g<k>-<chain>-<w>` for each of the producer's windows in its
  order. N_ℓ is their number.
- **Cohorts,** from `cohorts[]`: chain, generation, fate, row, window, label, places, `t2_s` and `ts_s`.

## 4. Series: names, kinds, and what is published

**Every series name of READOUTS.md §1 maps to one kind.** For C2 and C3 it fixes p, κ, s_y and the status. κ is
held as a symbol and read from §15's note.

| Series | Kind | p | κ | s_y (READOUTS.md §4) | C3 |
| --- | --- | --- | --- | --- | --- |
| `n_<row>@<place>`, `H@<release>` | amount | 3 | κ_A | max_t \|y\| | judged |
| `E@<chain>`, `F@<pool>` | machines | 3 | κ_A | max_t \|y\| | reported |
| `int_J_I@<chain>`, `int_S@<chain>`, with their `/g<k>` | stage sums | 3 | κ_A | max_t \|y\|; a generation's: max_t \|X\| of its cumulative counter X | reported |
| `int_Q@<chain>`, `int_Q@<release>/<fate>`, `int_D@<route>`, `int_D_row@<row>@<place>`, with their `/g<k>` | counter | 3 | κ_A | the same | judged |
| `int_E@<export>`, with its `/g<k>` | net export, formed by the judge as fwd − bwd (R09) | 3 | κ_A | max_t \|y\|; a generation's: max_t \|`int_E@<export>`\| (reading 1, item 6) | judged |
| `int_E_fwd@<export>`, `int_E_bwd@<export>`, with their `/g<k>` | one-way counter | §15's p (2 if none) | κ_A | max_t \|y\|; a generation's: max_t \|X\| | judged |
| `rem_C@<chain>`, `rem_W@<chain>`, `rem_H@<release>` | removal counter | 3 | κ_A | max_t \|y\| | judged |
| `replaced_removed_<row>@<cell>`, `replaced_supplied_<row>@<cell>` | replacement record | 3 | κ_A | max_t \|y\| | judged |
| `label_<row>@<place>/<label>` | label | 2 | κ_L | max_t `n_<row>@<place>` | judged |
| `removed_<row>@<cell>/<label>` | removal record by label | 2 | κ_L | max_t `n_<row>@<cell>` | judged |
| `removed_H@<release>/<label>` | removal record by label | 2 | κ_L | max_t `H@<release>` | judged |
| `C@<chain>/<j>`, `W@<chain>` | reported | – | κ_A | max_t \|y\| | – |
| `H_tx@`, `H_rel@`, `H_deg@`, `H_exp@`, `G_minus_G0`, `G_out`, `G_in`, `G_rem@` | energy, reported | – | – | READOUTS.md §4's rows | – |

- **Where the scale is formed.** s_y for the rounding term is formed on the engine's own series at h. For C0,
  it is formed on the reference's own values.
- **A one-way counter's generation counters** take the one-way counters' p (Q20).
- **The published series** of a family are READOUTS.md §2's. The judge forms them from the family block by
  that section's rules, and its self-test checks that they reproduce §2's lists at `inputs.json`.
  - **Rows:** a row at a place is published where a route of the family moves it there: a chain's draws,
    releases and fates at its cell, a loss route's row and monomer at its place, an export's row at its cell
    and node, and its coupling rows at its cell.
  - **Books:** every hold, machine, stage complex and transit. Every counter of LAWS.md §6 for the family's
    chains, releases, loss routes and exports, with the removal counters only for a replaced slot's chain and
    release (LAWS.md §6). `int_D_row` for each fate row at each cell holding its chain, and for each exported
    row at its node.
  - **The replacement:** `replaced_*` for every row at the replaced cell. The generations' counters for the
    slot's chain, release, degradations and exports: READOUTS.md §1's list, with `int_E@<export>/g<k>`
    formed from its parts.
  - **Removal records by label:** each labelled row at the replaced cell, and the slot's hold.
  - **Labels:** each labelled row's labels at every cell and finite node where the row is published.
  - **Energy:** every heat class, `G_minus_G0`, and in a family with an event `G_out`, `G_in` and
    `G_rem@<chain>`.
- **The status** is READOUTS.md §5's. Judged: every published row, the holds, the machines, every counter,
  every replacement record, every label, every removal record, `survival` and `route2`. Reported: the stage
  complexes, the transit and every energy readout. A reported series' constant entries are still judged by C1.
- **Not compared, recorded only:** every series that is not published, such as K and Y, the node's N, a held
  bath's rows, and `label_R_s@space_0/*`. They enter E1 to E4 and C4.

## 5. The entry classes (SPEC.md §8)

**The judge forms every (run, series, output) class from SPEC.md §8's rules, never from a file** (CRITERIA.md
§2). Every entry that no rule makes `constant` is `stepped`; there is no `spread`. Every rule is read from the
family block (§3).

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
| 10 | at t = 0: every counter of LAWS.md §6 with the generations' own (`int_E@<e>/g<k>` among them), every heat, `G_minus_G0`, every `C@<chain>/<j>`, `W@<chain>`, and `E@<chain>` where the machine is `returned`. Whether `int_D_row` counts here is open (Q18) |
| 11 | at t ≤ t_e: every removal counter, `replaced_*`, `G_out`, `G_in` and `G_rem@<chain>`; and every generation's own counter at t ≤ its birth |
| 12 | at every t: `int_D_row` of a row with no route at its place, and `int_D@<r>` and `H_deg@<r>` of an idle route |
| 13 | a cohort's count, or its route-2 target at any place or in total, at a sample where its label's class is constant at every one of its places by rules 1 to 7. The ratio is `null` where the count at t2 is constant, `constant` +0.0 where only the count at ts is |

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
   to `inputs.json`'s `constants.copy_fmol`.
3. **The inputs:** `inputs` equals the family block of `inputs.json`, value for value. Strings and booleans
   are equal; numbers are equal in value; objects have the same keys; lists have the same length and order.
   `inputs_sha256` is the sha256 of the bytes of `inputs.json` at the revision the judge runs from.
   **For an invented file** both checks read `references/out/invented_inputs.json` in its place: its family
   block, and the sha256 of its bytes (reading 1, item 3).
4. **The times:** `times_s` is the family's output grid, bit for bit.
5. **The runs:** one entry per reference run of SPEC.md §5 (`A`; `C`; `D` and `D rate0`). Each holds `series`,
   `survival`, `route2` and `checks`.
   - **`D rate0`'s entry** (reading 1, item 1) holds only its route's two series, `int_D@<route>` and
     `H_deg@<route>`.
   - Its `survival` and `route2` are empty lists.
   - Its `checks` are its own, with every check present, and `largest_y` holding its idle route.
6. **Every published series** of §4 is present, with `class`, `value` and `accuracy`, each a list of N_out
   entries; `scale`; and `status`.
   - **Classes:** `class` is `constant` or `stepped`; `spread` refuses.
   - **Constant entries:** the value is +0.0 bit for bit, and the accuracy null.
   - **Stepped entries:** the value is a finite real, and the accuracy a finite real ≥ 0.
   - **Status:** `status` is READOUTS.md §5's (§4).
7. **Every class** equals §5's at every entry. A difference refuses the file, naming the run, series and time.
8. **Every scale** equals READOUTS.md §4's formula on the reference's own values, with `int_E@<e>/g<k>` scaled
   by `int_E@<e>` (reading 1, item 6). The tolerance of this comparison is open (Q6).
9. **Every judged entry's accuracy** is ≤ 10⁻¹¹ s_y: each stepped entry of a judged series, each stepped
   survival count and ratio (a ratio's s_y is 1), and each stepped route-2 entry, each against its own scale.
10. **Survival:** one entry per cohort and ts, with `cohort`, `t2_s`, `ts_s`, `alive_t2`, `alive_ts`, `ratio`
    (an entry, or null) and `scale`. Classes follow rule 13.
11. **Route 2:** one entry per cohort, ts and place of the cohort's `places`, and one with `place` `total`.
    Each has `class`, `value`, `accuracy` and `scale`. Classes follow rule 13.
12. **Checks:** in every run, every check of SPEC.md §9 for the family is present by its SPEC.md §11 name.
    `largest_x_E` holds every export ID, and `largest_y` every loss route ID of the run, `D rate0`'s idle route
    among them. Their values are recorded.
13. **Plants** (reading 1, item 2). Every entry has SPEC.md §11's keys. Its `quantity` is one of three:
    - a series name;
    - `route2/<cohort>@<place>` or `route2/<cohort>@total`, at the ts of its largest distance, with that ts as
      `time_s` and g(ts) there as `grid_error`;
    - `survival_ratio/<cohort>`.

    Every quantity that SPEC.md §10 names for a plant the references size has its entry, a distance of 0
    included. A quantity missing is a fault. §14 says where scoring reads these entries.
14. **Method and provenance:** the keys of SPEC.md §11's layout are present. Their values are recorded.

## 7. C0 on the table (CRITERIA.md §3.0, TABLE.md)

### 7.1 The files

- **`SHA256SUMS`** (TABLE.md §1). The judge computes each table's sha256.
  - A table missing from `SHA256SUMS`, or whose hash departs, is refused for its hash.
  - An absent `SHA256SUMS`, or a malformed line, leaves the table it should name missing from the list.
  - **This refusal is not a C0 refusal:** its entries are judged, and it caps the verdict of every run in the
    table (§13).
- **A table whose sha256 equals one of the format sample's** is refused in judgement.
- **Top-level keys:** `kind` (`cells.fr38_v3.engine_table@1`), `family` (the file's), `runs`, `missing`
  (a list of [string, string] pairs) and `units` (the four of TABLE.md §2).
- **Run names.**
  - A name of a judge plant (`judge_plants`) is ignored and recorded.
  - Any other name that `inputs.json` does not register for the family is refused, nothing of it is judged,
    and the family is at best inconclusive.
  - Names are matched exactly, never by position.
- **Keys.**
  - A run's keys are its `inputs.json` `keys`, or in `table-retry/` the retry's three steps (`A restart`: its
    two parts).
  - A key outside them is a fault.
  - A registered (run, key) in neither `runs` nor `missing` is missing. One in both is a fault.

### 7.2 An entry

Each check below names the fault it finds. A C0 refusal of an entry refuses that rung, and its numbers are not
read (CRITERIA.md §4.1, item 3).

1. **Keys and types:** every key of TABLE.md §3 is present.
   - `status` is `completed` or `refused`.
   - `run` is the run's name, and `role` its `inputs.json` role.
   - `step_s` is a real equal to the key's step (for `A restart`'s and `Pa5`'s parts, the run's step), and
     `steps` an integer. `steps` is flagged, never refused, where it departs from the horizon over the step.
   - `t` is a list of reals, and `series` an object of lists of reals.
   - `events` is a list.
   - `energy_check` is null or `{id, cap, other}`; `restart` is null or `{time_s, step_index, through}`;
     `host_patch` is null or `{id, target, change}`; `refusal` is null or `{kind, message, time_s}`.
   - `source` is checked by item 4.
   - `record` is a string, and `record_sha256` 64 hexadecimal digits.
2. **Status:** `completed` has `refusal` null. `refused` has a `refusal` whose `kind` is TABLE.md §5's
   (`domain`, `definition`, `check` or `harness`), whose `message` is a string, and whose `time_s` is a real
   or null. A refusal at parse (`time_s` null) has `t` [] and `series` {}.
3. **Numbers:** every number in `t`, `series` and the time keys (`step_s`, `events[].time_s`,
   `restart.time_s`, `refusal.time_s`) is a finite JSON real. Integers stand at `steps`, `blas_threads` and
   `step_index`. Whether the rule covers the recorded keys and `events[].generation` is open (Q10).
4. **`source`:** its ten keys of TABLE.md §3, all strings except `checkout_dirty` (a boolean) and
   `blas_threads` (an integer).
   - It refuses where a key is missing, a type departs, or `checkout_dirty` is true.
   - All of it is recorded. Entries that differ from one another in `engine_revision` or `snapshot` are
     flagged, and so is a `snapshot_patch_sha256` that is not the sha256 of an empty file, computed at run
     time.
5. **The output times.** A completed entry's `t` is its run's grid, bit for bit: 0 to the horizon, part 1 to
   9600 s, part 2 from 9600 s. A refused entry's `t` is a prefix of it.
6. **The series.** A completed entry carries every series of TABLE.md §4.1 for its role, each as long as `t`.
   - A twin carries no label and no removal record by label, and lacks none.
   - A series the role does not list is recorded, and judged nowhere. So is a label at a held bath.
   - A refused entry's series are each as long as its `t`.
7. **`inputs`,** against the role's echo of TABLE.md §3.1, formed from the family block.
   - Reals agree to 10⁻¹² relative, and a declared zero exactly.
   - Integers, strings and booleans agree exactly.
   - An integer-typed key holds a JSON integer; a real-typed key holds any JSON number.
   - Each role's designed difference is TABLE.md §3.1's: the twin, `D rate0`, the restart's parts and the
     plants.
   - Open: where `step_s` stands (Q3); `Pa1`'s `labels.schedules` (Q4); whether a key outside the echo
     refuses (Q10).
8. **`events`.** In a family with replacements, it is exactly the registered ones: `kind` `replacement`, with
   `time_s`, `slot`, `template` and `generation` equal to the family block's. Elsewhere it is [].
9. **`energy_check`.** An honest run has `id` `cells.execution.step_doubled_energy@1` and `cap` 0.002,
   compared exactly; a plant run has null. Whether a departure on an honest run is a C0 refusal or a
   departing execution is open (Q11).
10. **`restart`** is an object on `A restart`'s and `Pa5`'s part 2, and null elsewhere. Its values are
    recorded for the checker; a `time_s` other than the checkpoint is flagged.
11. **`host_patch`** is `{id, target, change}` on a patch plant, with `id` its name, and null elsewhere.

## 8. C1, C2, C3 and survival (CRITERIA.md §3.1 to §3.3)

- **Bit for bit:** two binary64 values agree when their encodings are identical, so +0.0 and −0.0 differ.
  JSON integers agree when their values do. Objects and lists agree when every leaf does and their shapes
  are equal.
- **C1:** every constant entry, in judged and reported series alike, at every rung that runs: the engine's
  value is +0.0 bit for bit. One wrong value fails. The comparison is implemented directly, not through
  `agreement.judge_constant` (Q22).
- **C2,** per readout r of run w over its compared times. Whether these are every output or the stepped
  entries is open for plant catches (Q13). For an honest run the two readings give the same verdict.
  - d₁ = max_t \|y_2h − y_h\| and d₂ = max_t \|y_4h − y_2h\|.
  - est = max(d₁ / (2^p − 1), d₂ / (2^p (2^p − 1))).
  - e_round = κ ε S_h s_y, with ε = 2⁻⁵².
  - τ_r = 3 est + e_ref + e_round, with e_ref the largest stated accuracy over the compared times.
  - It passes when max_t \|y_h − y_ref\| ≤ τ_r.
- **C3:** a readout is resolved where d₁ > 10 e_round and d₂ > 10 e_round. Its order q = log₂(d₂ / d₁) must
  then lie in [p − 0.5, 3.5]. Otherwise q is reported. C3 is reported, not judged, for `E@`, `F@`, `int_S@`
  and `int_J_I@` with their generations' counters, and for route 2.
- **Survival,** per cohort.
  - **The count** at a sample is Σ_q `label_<row>@q/<cohort label>`, summed in binary64 over the cohort's
    `places` in order. The counts at t2 and at each later ts form one C2 readout: p 2, κ_L, and s_y =
    max_t Σ_q `n_<row>@q` on the engine's series at h.
  - **The ratio** is the judge's: alive_ts / alive_t2. It is undefined where alive_t2 is +0.0. Its tolerance
    is τ (1 + ratio_ref) / alive_t2,ref, with τ the counts' τ.
  - **Where a count is constant** (rule 13): constant at t2 means both counts +0.0 bit for bit, the ratio
    undefined, and a ratio of 0, NaN or infinity fails. Constant at ts only means that count +0.0 and the
    ratio +0.0, bit for bit. Anywhere else an undefined ratio fails.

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
- **The update:** x(t_(i+1)) = exp(K_i h_i) x(t_i) + [∫₀^h_i exp(K_i s) ds] u_i e_c, with x(t1) = 0. The judge
  forms both terms from one matrix exponential of the augmented generator, by scaling and squaring.
- **At an event at t_e:** the value at t_e is read before the removal. Then x_c is set to 0 at the replaced
  cell, and every other place keeps its amount.
- **Readouts:** x_q(ts) at each place, and Σ_q x_q(ts), summed in the order of `places`.
- **The structural zero:** where every ΔA_i inside the window is exactly 0, every readout is +0.0 by rule.
- **The grid error g(ts):** \|the form on every output − the form on the outputs of even index\|, per readout,
  at h. Where [t1, t2) holds no odd-index output, the entry is refused for insufficient resolution.
- **est:** the form on each rung's records, at the lowest p among the counters it reads: the release
  counter's 3, and the one-way counters' §15 p where the cohort's row is exported.
- **τ(ts)** = 3 g(ts) + 3 est + e_ref + (κ_A ε S_h + 64 ε N_out) s_y. s_y is the maximum over outputs of A's
  counter on the engine's series at h. The test is per sample: \|y_h(ts) − y_ref(ts)\| ≤ τ(ts).

## 10. C4, the engine-only identities (CRITERIA.md §3.4)

**At every output of every rung that runs,** with S that rung's steps and max|terms| the largest magnitude
among the identity's terms there: \|residual\| ≤ FLOOR + κ_I ε S max|terms|, unless a row says otherwise.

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

- **H(0), n(0) and the totals at t = 0** are read from the entry's own row at t = 0.
- **C4 on a restart's part 2 is open (Q16):** part 2 has no row at t = 0, and none at t_e.
- **A twin** forms every identity but the two that read labels.

## 11. E1 to E4 (CRITERIA.md §3.5)

At every rung both runs have, bit for bit unless stated, over the named series, matched by name and by output
time.

| Equality | The judge compares |
| --- | --- |
| E1, a run against its twin | Every series the twin's role carries (TABLE.md §4.1), the unpublished rows included. And `checks`, the twin's a bit-equal subset of its run's: what "subset" means for nested objects and lists is open (Q2) |
| E2, `A restart` against `A` at h | Every series of TABLE.md §4.1: part 1's at each output to 9600 s, and part 2's from 9600 s to the horizon. And part 2's `checks` against `A`'s, bit for bit (Q2 for its shape) |
| E3, `A reordered` against `A` | E1's physical series bit for bit. Each label and removal record by label within ρ_R = κ_R ε S_h s_y, with s_y the label's scale on `A`'s series at that rung and S_h the judged step's count at every rung, as written (Q20) |
| E4, `D rate0` against `D` | Every series of `D`'s role, the labels included |

- **A difference in any other key** is flagged to the checker and reported, and fails nothing by itself.
  So is a `checks` difference in E3 or E4.
- **An equality is formed only where both entries are present** and neither is C0-refused.

## 12. Engine stops and refusals (CRITERIA.md §3.7; TABLE.md §5)

| Case | The judge's outcome for that rung |
| --- | --- |
| An honest run refused with kind `check` | Fails, whatever else it shows |
| Kind `domain`, `definition` or `harness` | Refused |
| A C0 fault in the entry | Refused, its numbers not read |
| A table refused for its `SHA256SUMS` | Its entries judged, and its runs at best refused |
| A departing execution (an honest run without X2, with another cap, or with an execution key that differs from its family's honest runs) | Refused, its readouts judged and a fail standing. The execution keys have no reader path (Q1), and `energy_check`'s branch is open (Q11) |

- **Whether a refused rung's partial rows** are read for C1, C4 and E entries is open (Q17).
- **No refused run takes the retry.**

## 13. Verdicts, the mapping and the retry (CRITERIA.md §4)

**The mapping.**
- **Every table run maps to its family's reference run:** `A` and every plant whose honest run is `A`,
  `A reordered` or `A restart` map to the reference's `A`; `C`'s runs map to `C`; `D`, `D unlabelled` and
  `Pd5` map to `D`.
- **`D rate0` and `Pd1` map to `D`** for every series they share with it, and to `D rate0` for the route's two
  series.
- **Support runs are never compared with the reference.**
- **Series match by name.** The judge forms `int_E` and `int_E/g<k>` from their parts, and forms survival and
  route 2 itself; it matches those to the reference's entries by cohort, ts and place.

**A run** (§4.1).
1. **Every entry that can be formed is judged:** a stepped entry needs its three rungs; C1, C4 and E entries
   are judged at the rungs that ran.
2. **It fails** if any judged entry fails: a C1, C4 or E entry, or a C2 entry whose readout's order is inside
   its window or unresolved. It also fails on a stop by an engine check. For a readout whose order C3 only
   reports, the case of a failing C2 with a resolved order outside the window is open (Q12).
3. **It is refused** if no entry fails and a rung is refused or missing.
4. **It is inconclusive** if any readout whose order C3 judges is resolved outside its window.
5. **Otherwise it passes.**

**A support run** passes, fails or is refused by its E equality, its C4 identities and its C1 entries. It is
never inconclusive.

**`D rate0`** is a judged run. E4 counts in its verdict.

**The retry.**
- Only an inconclusive run takes the retry, from `table-retry/` with h = 0.25 s, together with its support runs.
- The retry's outcome replaces the first triple's for every run it re-makes. The first triple's equalities at
  their own steps stay judged, and a fail among them stands.
- An inconclusive retry leaves the run inconclusive.

**Controls.**
- **(a) and (c):** a control passes when every run passes and every plant is caught. It fails when a run fails
  or a scorable plant is not caught. Otherwise it is inconclusive.
- **(d)** has three sub-controls, mapped by CRITERIA.md §4.2's table, with every other judged entry of family
  D counting for all three. How `D rate0`'s non-R_s readouts map is open (Q19). (d) passes when all three pass,
  fails when one fails, and is otherwise inconclusive.

**FR-38 v3** passes when (a), (c) and (d) pass, fails when one fails, and is otherwise inconclusive.

**Caps:**
- an unregistered run name caps its family at inconclusive;
- a missing or refused constants note caps FR-38 v3 at inconclusive (§15);
- an unscorable plant caps its control at inconclusive;
- a table refused for its hash refuses its runs unless a fail stands.

## 14. Plants (CRITERIA.md §6)

**Unscorable,** in this order, whatever the plant's entries show:
- the plant's entry is refused, by C0 or by the engine;
- it carries an energy check;
- its echo departs from its honest run's beyond its registered change;
- its honest run is refused (Q23 for what that reads);
- its negative control fails.

**Negative controls.**
- **`Pa1`, `Pa2`, `Pa3`, `Pa4`, `Pc1`, `Pc2` and `Pc4`:** E1's physical series equal the honest run's at h,
  bit for bit (for `Pa4`, less the generations' counters). Never `checks`.
- **`Pa5`'s part 1** equals `A` at h in every series at every output to 9600 s.

**Catches,** each by the named check of CRITERIA.md §6.1 alone, in the plant's must-catch run:

| Kind of catch | The rule |
| --- | --- |
| C2, with one step | At an entry where the honest first triple's entry at h passes (\|y_h − y_ref\| ≤ τ_h, R01), and where τ_h ≤ the reference's planted distance for that run and quantity, the plant is caught if \|y_plant,h − y_ref\| > τ_h. τ_h is the honest first triple's, never the retry's |
| E3 (`Pa2`) | Any label of the planted reordered run departs from `A`'s at h by more than ρ_R at some output |
| E2 (`Pa5`) | Any series of part 2 departs from `A` at h, from 9600 s. `checks` never counts |
| C1 (`Pd1`) | Any of `int_D@deg_R_s`, `H_deg@deg_R_s` and `label_R_s@cell_0/resyn` departs from +0.0 at a constant entry |
| C0 (`Pd2`) | C0's series check on the judge's copy of `D`'s entry at h, less `int_D_row@R_s@cell_0`, names that series |
| C4 (`Pd4`'s second check) | Open (Q5) |

- **The planted distance** of a (plant, quantity) is \|planted − honest\| in the reference's `plants` entry for
  it. Route 2's quantity is `route2/<cohort>@<place>` (or `@total`), one per readout at its largest ts, and the
  survival ratio's is `survival_ratio/<cohort>` (reading 1, item 2). A route-2 readout's τ_h(ts) is compared
  with that one distance at each of its ts.
- **N01:** a plant with no honest-passing entry among its named readouts is unscorable, and this governs
  FR-47's rule. A plant with an honest-passing entry where no catch fires is not caught, including where τ_h
  exceeds its planted distance (FR-47's rule).
- **The judge's own plants,** formed from the honest records at h:
  - `Pc3`: route 2 with every β = 0;
  - `Pd2`: `D`'s entry less `int_D_row@R_s@cell_0`;
  - `Pd3`: route 2 for `tx/g0/win/durable` with K = `deg_R_a`'s rate;
  - `Pd4`: `D`'s entry with `int_D_row@R@cell_0` replaced by `int_D@deg_R_a`;
  - `Pd6`: the ratio n_R(ts) / n_R(t2) for `tx/g0/win/durable`.

  A table entry under one of these names is ignored and recorded.
- **Several named readouts:** a catch at any one of them catches the plant. Whether two named criteria
  (`Pd4`) need one catch or both is open (Q5).

## 15. The engine constants note (CRITERIA.md §7)

- **The judge holds every constant as a symbol.** It reads the values from the latest
  `spec/ENGINE-CONSTANTS-<date>.json`, and holds CRITERIA.md §7's ceilings as its own literals: κ_A, κ_L, κ_I
  and κ_R 64; κ_M 256; FLOOR 10⁻²⁰ fmol.
- **It refuses the note, naming the fault,** when:
  - the note is missing or does not parse, or has a duplicate key (named);
  - `kind` is not `cells.fr38_v3.engine_constants@1`;
  - a value of κ_A, κ_L, κ_M, κ_I, κ_R, FLOOR_fmol, p_int_E_fwd or p_int_E_bwd is missing or not a positive
    finite number;
  - `kappa_M_expected` lacks a family;
  - a `ceilings` entry departs from CRITERIA.md §7's.
- **A value above its ceiling** refuses the note, and the judge reports that the registration stops
  (CRITERIA.md §7).
- **A note missing or refused** forms every entry at the ceilings, with p = 2 for the one-way counters and
  κ_M,expected = (N_ℓ + 1)/2. A fail stands, and FR-38 v3 is at best inconclusive.

## 16. The format sample (TABLE.md §6)

- **The lead's two notes** (the lead's ruling on Q8, which the author's dated amendment states in TABLE.md):
  `spec/FORMAT-SAMPLE-SHA256SUMS-<date>`, for the sample the judge parses before its tag, and
  `spec/FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<date>`, for the sample regenerated at the registration tag. A second
  note on one date takes `-2`.
- **Their form:** `sha256sum`'s text form, 64 lowercase hexadecimal digits, two spaces, then the path under the
  sample's root. Every file of the sample is listed: `table/` and `table-retry/` with their `SHA256SUMS`, and the
  README.
- **The reader** reads every file matching either pattern directly in the spec folder, before any table.
  - A malformed line, a note that is not UTF-8, or a path listed twice stops the judgement before any table is
    read, naming the file and the line.
  - The union of their hashes is refused in judgement: a registered table with one of those hashes is refused.
- **Before its tag the judge checks the sample** against the latest pre-tag note (by date, then `-n`): every file
  under the sample's root is listed with its hash, every listed path exists, and each hash is recomputed. A file
  the note does not list, a listed file that is missing, or a departing hash is a fault, and a fault stops the
  tag.
- **It reads every file with §7's code in a structure-only mode:** keys, nesting and types, with no number, no
  echo value and no registered list length.
  - Kept: the JSON types (reals where TABLE.md requires reals, integers at the integer keys), the entry
    shape, status and refusal consistency, `source`'s types, and the series' value types.
  - Not checked: values, registered run lists, list lengths, and which series are present.
  - It reports the entry kinds and run names found, and every key or type that departs. A fault stops the tag.
- **Nothing is taken from the sample:** no number, length, order or equality.

## 17. Reader paths (D308)

Every scored quantity has a reader path from TABLE.md's keys, except those marked open.

| Quantity | Where the judge reads it |
| --- | --- |
| Every C1, C2 and C3 series | `runs.<run>.<step>.series.<name>` at each output of `t` |
| `int_E`, `int_E/g<k>` | formed from `series.int_E_fwd@<e>[/g<k>]` and `series.int_E_bwd@<e>[/g<k>]` |
| Survival | `series.label_<row>@<q>/<label>` for each place of the cohort; s_y from `series.n_<row>@<q>` |
| Route 2 | `series.int_Q@<rel>/<fate>[/g<k>]`, `int_E_fwd@`, `int_E_bwd@`, `n_<row>@<q>`, `replaced_supplied_<row>@<cell>`; rates from the family block |
| C4 | §10's series; M_pool, weights, r and L from the echo; t = 0 values from row 0 (open on part 2, Q16) |
| E1 to E4 | `series` and `checks` (Q2) |
| Departing execution | `energy_check` (Q11); the other execution keys have no path (Q1) |
| A plant's change | `inputs` against the honest echo with the change (Q4 for `Pa1`), and `host_patch` |
| The planted distance | the reference's `plants[]` by (plant, quantity), with reading 1's names for route 2 and the survival ratio |
| Engine stops | `status`, `refusal.kind` and `refusal.time_s` |

## 18. Open questions, with the lines

- Line numbers are those of the files at the criteria tag.
- No reading is chosen for an open question.
- Reading 1 has ruled Q7, Q9, Q14 and Q15, and the lead has ruled Q8 and Q22.
- Fifteen are open and held: Q1 to Q6, Q10 to Q13, Q16 to Q19 and Q23.
- Q20, Q21 and Q24 to Q26 are implemented as written, and await the lead's confirmation.
- **Q3 gates every verdict.** Every entry's echo check rests on where `step_s` stands, so until Q3 is ruled no
  run's verdict can be more than held. A fail stands regardless.

1. **Q1, the execution keys have no reader path.** CRITERIA.md:221–227 refuses a departing execution with "an
   execution key that differs from its family's honest runs", whose keys are "recorded in `definition`", and
   self-tests 10 and 11 (CRITERIA.md:517–522) need them. TABLE.md:56 gives `definition` as "the engine's own
   declaration, as run (recorded)", with no structure, so neither `max_trace_bytes` nor any other execution key
   can be found. **Held:** the departing-execution rule beyond `energy_check`.
2. **Q2, the shape of `checks`.** TABLE.md:58 pins no type. E1 asks for "the twin's being a bit-equal subset of
   its run's" (CRITERIA.md:195), and E2 for `checks` at the end (CRITERIA.md:196). What is a subset of a nested
   object, and of a list: each of the twin's leaves present at the same path with a bit-equal value, or
   something else? **Held:** both comparisons of `checks`.
3. **Q3, where `step_s` stands in the echo.** TABLE.md:55 has `inputs` "with `step_s` added". TABLE.md:85's row
   for `grid` reads "`horizon_s` … and `output_every_s`; and `step_s`, the run's step". Is it `inputs.step_s` or
   `inputs.grid.step_s`? **Held:** that check.
4. **Q4, the shape of `Pa1`'s `labels.schedules`.** TABLE.md:110 says `{"tx_a": <its schedule>}`, "the source
   entry on R". `inputs.json`'s change for `Pa1` (lines 1931–1976) holds `schedule`, a list of {label, time}, and
   `source_entry` {source, species}. Is `<its schedule>` that list, or an object that also holds the source
   entry? **Held:** `Pa1`'s echo check.
5. **Q5, `Pd4`'s C4 catch.** CRITERIA.md:354 names "C2 on `int_D_row@R@cell_0`, and C4's summed loss".
   CRITERIA.md:387–398 gives the catch rules for C2 (one step, R01 and sizing), E3, and C1, C0 and E2, but none
   for C4. Three things are open: (a) whether a C4 catch is any residual above C4's bound on the planted record,
   with no R01 or sizing condition; (b) whether `Pd4` is caught when either check fires, or only when both do;
   (c) how N01 (CRITERIA.md:404–412) reads a C4 check. **Held:** `Pd4`'s score.
6. **Q6, the tolerance of C0's scale check.** CRITERIA.md:62 checks "each scale against READOUTS.md §4's
   formula" and states no tolerance. A max-type scale (READOUTS.md:90–95) can be reproduced bit for bit from the
   published doubles, since rounding is monotone. The summed ones cannot, where the references sum in higher
   precision: a survival count's max_t Σ_q (READOUTS.md:93), Σ_c \|H_c\| (96), and `G_minus_G0`'s formula with
   logarithms (97). **Held:** the tolerance, carried as a parameter with no default.
7. **Q7, C0 on the invented files.** Ruled by reading 1, item 3: `invented_inputs.json`'s family block, and
   the sha256 of its bytes (§6, item 3).
8. **Q8, the sample notes.** Answered by the lead (29 November), for the author to confirm in the text: the two
   notes and their form are those of §16.
9. **Q9, the scale of an export's net.** Ruled by reading 1, item 6: X = `int_E@<e>`, the net counter the
   entry's own name carries. `int_E@<e>` itself is a counter, scaled by max_t \|y\| (READOUTS.md:90).
10. **Q10, the scope of the type rules.** TABLE.md:66–70 has JSON integers "outside `inputs`" only at `steps`,
    `blas_threads`, `step_index` and §3.1's integer-typed keys, and "`null` stands only where this file says so".
    The recorded keys `definition` (TABLE.md:56), `energy_check.other` (57), `checks` (58) and `restart.through`
    (59) hold the engine's own objects, whose integers and nulls would then refuse every honest entry. And
    `events[].generation` (54) is an integer whose path is not §3.1's `replacements[].generation`. Which keys does
    the rule cover? A related question: does a key outside the echo refuse? TABLE.md:80 says "with exactly these
    keys", and TABLE.md:6 says "Extra keys are allowed and ignored". **Held:** the type rule outside `t`, `series`,
    the time keys, `source` and the integer keys, and the extra-key rule for `inputs`.
11. **Q11, `energy_check`: a C0 refusal or a departing execution?** CRITERIA.md:70 lists `energy_check (§1)`
    among C0's checks, and CRITERIA.md:259–262 says a C0 refusal's numbers are not read. CRITERIA.md:221–223
    refuses "an honest run without X2, with another cap" as a departing execution, "its readouts still judged and
    a fail standing", and so does self-test 10 (CRITERIA.md:519). **Held:** that branch.
12. **Q12, a C2 failure where C3 only reports.** CRITERIA.md:256–257 fails a run on "a C2 entry whose readout's
    order is inside its window or unresolved". For `E@`, `F@`, `int_S@` and `int_J_I@`, "Their C2 stays judged"
    while the order is reported (CRITERIA.md:140–146), and route 2's C3 is reported (CRITERIA.md:127). If such a
    readout's C2 fails with its order resolved outside the window, item 2 does not fail the run as written, and
    item 4 (CRITERIA.md:266–267) does not make it inconclusive. What is that run's outcome? **Held.**
13. **Q13, constant entries in C2's compared times.** CRITERIA.md:86–87 compares "every output of a series". Yet
    CRITERIA.md:43–48 judges constant entries by C1 and stepped ones by C2 and C3, and e_ref is "its largest over
    the compared times" (CRITERIA.md:93–94), while a constant entry's accuracy is null (SPEC.md:396–397). Honest
    verdicts agree either way while C1 passes. Plant catches do not: `Pa1` moves g1's w2 releases into
    `cell_0-g0-tx_a-w2`, which rule 3 makes constant at every output (SPEC.md:267–269), and SPEC.md:384's sample
    plant entry names that series. Does a C2 catch count at an entry that the reference classes constant?
    The question reaches N01 too. Under the every-output reading, a constant entry is an entry where the honest
    run passes (\|0 − 0\| ≤ τ_h), so a plant whose stepped entries are all honest-inconclusive still has
    honest-passing entries, and N01 (CRITERIA.md:404–408) never makes it unscorable. Self-tests 14 and 15 show
    it. **Held:** the compared times of plant catches, and N01's test.
14. **Q14, `D rate0`'s reference entry.** Ruled by reading 1, item 1 (§6, item 5).
15. **Q15, the plants' quantity names and g(ts).** Ruled by reading 1, item 2 (§6, item 13; §14).
16. **Q16, C4 on a restart's part 2.** The identities of CRITERIA.md:157–166 read values at t = 0 (H(0), n(0),
    `n_R@<node>`(0), each moiety's total) and g0's n_f(t_e). Part 2's `t` starts at 9600 s (TABLE.md:52), so
    `A restart`'s and `Pa5`'s part 2 carry none of them. Should they come from part 1's rows, from the echo's
    declared starts, or should C4 not be formed on part 2? **Held.**
17. **Q17, a refused rung's rows.** CRITERIA.md:253–255 forms an entry where what it reads is "present and not
    refused", yet judges C1, C4 and E entries "at the rungs that ran". TABLE.md:45 keeps a refused run's rows, and
    CRITERIA.md:265 leaves "the run's formed entries judged, and a fail among them stands". Are an engine-refused
    rung's partial rows read for C1, C4 and E entries? **Held.**
18. **Q18, `int_D_row` at t = 0.** Rule 10 (SPEC.md:285–286) covers "every cumulative counter of LAWS.md §6".
    LAWS.md §6 (LAWS.md:151–159) lists each route's net loss but not the summed loss, which READOUTS.md:105 calls a
    counter. Is `int_D_row@<row>@<place>` constant at t = 0? Its value is +0.0 either way; the class decides C1
    against C2, and C0's class check of the reference. **Held:** that class.
19. **Q19, `D rate0` in (d)'s sub-controls.** CRITERIA.md:296 names R_s's readouts "in `D` and `D rate0`", while
    the two other rows (CRITERIA.md:297–298) name no run. Do `D rate0`'s entries of R, M and M2 count for those
    sub-controls, or for all three (CRITERIA.md:300–302)? Only the sub-controls' reported verdicts can differ.
    **Held.**
20. **Q20, to confirm.** (a) At the retry h is 0.25 s, so S_h = horizon / 0.25 s in e_round and ρ_R (CRITERIA.md
    defines h = 0.5 s at :16 and judges the retry at 0.25 s at :17–18). (b) E3's ρ_R takes S_h at every rung, as
    CRITERIA.md:197 writes it. (c) A one-way counter's generation counters take the one-way counters' p
    (CRITERIA.md:101–102), which matters only without a note. **Implemented as written.** Each result that rests
    on it carries a to-confirm note, and none is held.
21. **Q21, to confirm.** CRITERIA.md:484 says "Every plant margin is formed at the ceilings". The judge reads it
    as the sizing of §6.4. Plant scoring's τ_h (CRITERIA.md:389–392, 422–423) is then formed with the filed
    constants. **Implemented as written,** with a to-confirm note on every plant; none is held.
22. **Q22, files outside the read list.** Answered by the lead (29 November): neither file is opened. C1 is bit
    for bit with the sign of zero, and route 2 follows LAWS.md §9, both implemented here.
23. **Q23, "a plant whose honest run is refused"** (CRITERIA.md:403). Is that the honest run's verdict being
    refused (§4.1, item 3), or any rung that the plant's scoring reads being refused or missing, even where the
    honest run also fails? **Held.**
24. **Q24, to confirm: S for C4 on a restart's parts.** CRITERIA.md:150 takes S as "that rung's steps". The judge
    takes part 1's as 9600 s over h, its own span, and part 2's as the horizon over h, since its counters carry
    every rounding since t = 0. Part 2's C4 is held by Q16 in any case. **Implemented as written,** to confirm.
25. **Q25, to confirm: the energy readouts' tolerance.** CRITERIA.md:206–209 reports the energy readouts "with
    their gaps, tolerances as C2 would form them, and orders". The p table (CRITERIA.md:99–104) declares no p for
    a heat or for G, so the judge reports their gaps, d₁, d₂ and observed order q, but no τ and no window.
    **Implemented as written,** to confirm, or for the lead to name a p.
26. **Q26, to confirm: a name listed twice in a table folder's `SHA256SUMS`.** TABLE.md §1 says what a missing or
    malformed line does, but not a name listed twice. The judge leaves that table missing from the list, so it is
    refused for its hash; it is not a C0 refusal. **Implemented as written,** to confirm.

## 19. Self-tests (CRITERIA.md §8), and how to run the judge

Self-tests 1 to 15 run on invented data only, in this folder's `selftest.py`. Each states its outcome as
CRITERIA.md §8 does.
- **Added checks:** the classifier's counts (§5); the published lists against READOUTS.md §2 (§4); the
  constants note's refusals; and the sample notes' rules (§16).
- **The invented data:** `synth.py` builds it. It keeps the registered blocks' IDs and shapes and invents every
  number the tests read.
- **A self-test that rests on an open question** asserts that the judge reports it held, and is listed as held.
  It is completed when the question is ruled.

**Commands.** Run each from this folder with the venv's Python, one thread, in a memory scope:
- `python selftest.py [--out FILE]`: the self-tests;
- `python judge.py c0-references --spec ../spec --references ../references/out`: C0 on the references, the
  invented files first;
- `python judge.py sample --spec ../spec --sample DIR`: the format sample, structure-only, against the lead's
  pre-tag note;
- `python judge.py judge --spec ../spec --references ../references/out --tables DIR/table [--retry
  DIR/table-retry] [--invented]`: the judgement, or with `--invented` the rehearsal against the invented files.
