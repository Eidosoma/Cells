# The engine table: the contract

This is the contract between the builder, whose exporter writes the table, and the judge, whose reader
parses it. Both read only this folder. **The contract is what this file says.** A key the judge needs that
is not here is asked for through the lead and added by a dated amendment, never taken from the other
side's code. Extra keys are allowed and ignored.

## 1. Files

- **`table/table_A.json`, `table/table_C.json`, `table/table_D.json`,** and `table/SHA256SUMS`: one line per
  table file, its sha256, two spaces and its name. The retry's go in `table-retry/`, in the same form.
- **A table whose sha256 departs from its folder's `SHA256SUMS`, or is missing from it, is refused:** every
  run in it is refused. **An absent `SHA256SUMS`** leaves every table of its folder missing from it, so
  each is refused the same way. A malformed line leaves the table it should name missing from the list.
  **This refusal is not a C0 refusal** (the lead's ruling on R07): the refused tables' entries are still
  judged and reported, so a fail in them stands, and the refusal caps the verdict of every run they hold
  (CRITERIA.md §4.1). The lead's recorded hashes are the remedy. **This is stricter** than the rule it
  replaced, under which an absent `SHA256SUMS` refused nothing (the audit's F22).
- **The lead records each file's sha256 before any reference value is read.**
- **The exporter writes nothing that is formed across runs, rungs or a host form:** no difference, ratio,
  estimate, survival readout or route 2. The judge forms those. A sum within one row of one run (the summed
  loss) is the exporter's.

## 2. Top-level keys, all required

| Key | Type |
| --- | --- |
| `kind` | the string `cells.fr38_v3.engine_table@1` |
| `family` | `"A"`, `"C"` or `"D"` |
| `runs` | object: each run name of `inputs.json` to an object from its step's `repr` (`"2.0"`, `"1.0"`, `"0.5"`; in the retry `"1.0"`, `"0.5"`, `"0.25"`) to an entry. `A restart` and `Pa5` have the keys `"part 1"` and `"part 2"` in place of a step, each at 0.5 s (at 0.25 s in the retry's `A restart`) |
| `missing` | list of [run name, key] pairs for which no record was found |
| `units` | `{"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL"}` |

- A registered (run, key) in neither `runs` nor `missing` is missing.
- **A run name that `inputs.json` does not register** is refused, nothing of it is judged, and its family
  is at best inconclusive. **This is stricter** than the earlier rule, which refused the entry alone (the
  audit's F22 and R08). The one exception is a judge plant's name (`inputs.json`'s `judge_plants`: `Pc3`,
  `Pd2`, `Pd3`, `Pd4`, `Pd6`): an entry under it is ignored and recorded, and refuses nothing, since the
  judge forms those plants itself.
- Matching is by name, never by position or key order.

## 3. A run's entry: one shape for every run

Every entry holds all of these keys, whether it is a judged, support, retry or plant run. A completed
run's `refusal` is null. A refused run keeps the rows it has: `t` and `series` may be short or empty.

| Key | Type and meaning |
| --- | --- |
| `status` | `"completed"` or `"refused"` |
| `run`, `role` | strings: the run's name and role in `inputs.json` (`judged`, `reordered`, `twin`, `restart`, `plant`) |
| `step_s`, `steps` | number; integer. `steps` is recorded, and flagged where it departs from the horizon over the step |
| `t` | list of numbers: the rows' times, at every output of the run's grid, the first 0 (in `A restart`'s and `Pa5`'s part 2, 9600) |
| `series` | object: every series of §4 by name, each a list as long as `t` |
| `events` | list, in time order: in family A, `[{"kind": "replacement", "time_s", "slot", "template", "generation"}]` as the definition schedules it; `[]` elsewhere. C0 compares it with the registered replacements (CRITERIA.md §3.0) |
| `inputs` | the run's world, read back from **the definition the engine parsed and ran**, in the vocabulary of `inputs.json`'s family block, with `step_s` added. Not a copy of this folder's numbers |
| `definition` | the engine's own declaration, as run (recorded) |
| `energy_check` | null, or `{"id", "cap", "other"}` as run: `id` and `cap` are compared exactly with CRITERIA.md §1; `other` is recorded |
| `checks` | the engine's own ledgers and checks at the end, as the engine's own functions form them (recorded; read by E1 and E2) |
| `restart` | null, or on `A restart`'s and `Pa5`'s part 2 `{"time_s", "step_index", "through"}`: the checkpoint's time and step index, and how it was saved and loaded |
| `host_patch` | null, or on a patch plant `{"id", "target", "change"}`: the plant's name, the function it replaces, and its change in words |
| `refusal` | null, or `{"kind", "message", "time_s"}`: the message as the engine raised it, `kind` as §5, and `time_s` the time of the row that failed (null at parse) |
| `source` | `engine_revision`, `checkout_dirty` (boolean), `snapshot`, `snapshot_patch_sha256`, `python`, `numpy`, `scipy`, `jax`, `blas_threads` (integer), `machine`: all strings but those marked |
| `record`, `record_sha256` | the run's own record file, and 64 hexadecimal digits |

- **Numbers.** Every number in `t`, `series` and the time keys is a JSON real as Python's `json` writes a
  float (its `repr`): −0.0 is written `-0.0` and read back as −0.0, and an integral value keeps its point
  (`0.0`). Outside `inputs`, JSON integers appear only at `steps`, `blas_threads`, `step_index` and §3.1's
  integer-typed keys. **In `inputs`, §3.1 governs** (the lead's ruling on R04): the echo reproduces the
  declared block, so a real-typed echo key accepts any JSON number, and its integer-typed keys hold JSON
  integers. `null` stands only where this file says so. NaN and infinity do not occur.
- **C0 refuses an entry** whose `source` lacks a key, has another type at one, or has `checkout_dirty`
  true: the runs come from a clean frozen snapshot. The judge records all of `source` and flags entries that
  differ in `engine_revision` or `snapshot` from one another, or whose `snapshot_patch_sha256` is not the
  sha256 of an empty file.
- **`inputs`** follows §3.1. The checker confirms it against `definition`.

### 3.1 The echo, by role

`inputs` holds the run's world read back from the definition the engine parsed and ran, in the vocabulary
of `inputs.json`'s family block, with exactly these keys. Every other key of the family block is the
registration's own, not a declaration, and is not echoed.

| Echoed, as parsed declarations | Not echoed |
| --- | --- |
| `grid`: `horizon_s` (the run's end) and `output_every_s`; and `step_s`, the run's step | `control`, `potentials`, `residue_mu_RT` (the engine forms it), `grid`'s `outputs`, `rungs_s` and `retry_rungs_s` |
| `places.<id>`: `kind`, `volume_pL`; `patches.<id>`: `inside`, `outside`, `area_m2`, `permeability` | `samples`, `cohorts`, `restart` (the entry's own `restart` block carries the checkpoint) |
| `species.<id>`: `valence`, and `standard_mu_RT` and `moieties` where declared | `steady_start` (its values are echoed as starts and as the hold's `initial_copies`) |
| `starts.<place>.<row>.fmol`; `templates.<id>`: `slot`, `starts_fmol.<row>.fmol`, `rates.<route>.value` | every `from` (a start's source) and every `stated` (a rate's expression) |
| `pools.<id>`: `cell`, `machines_copies`; `chains.<id>`: every key, the release's included | `zero_rate_route` as such (`D rate0` echoes its route under `degradations`) |
| `degradations.<id>` and `outside_degradations.<id>`: `row`, `place` or `node`, `monomer`, `k_per_s.value`; `exports.<id>`: `row`, `chain`, `cell`, `patch`, `node`, `coupling`, `saturation_mM`, `k_E_per_s.value` | – |
| `replacements[]`: `time_s`, `slot`, `template`, `generation`; `labels`: `rows`, `declared`, `in_force`, `initial`, `producers`, and `schedules` where a source is hand-written; `windows.<w>`: `from_s`, `to_s` | – |

**Integer-typed keys,** by path, each a JSON integer: `species.<id>.valence`, `species.<id>.moieties.<m>`,
`pools.<id>.machines_copies`, `chains.<id>.template_copies`, `.residues`, `.stages`, `.draws.<row>`,
`.releases.<row>`, `.release.initial_copies`, `exports.<id>.coupling.<row>` and
`replacements[].generation`. Every other number is real-typed, where any JSON number is accepted and
compared by value. A start given in copies (`D`'s R, 59.6 copies) is echoed only as its fmol literal, a
real.

**Each role's echo,** against which C0 compares (CRITERIA.md §3.0). This table is the one place that lists
every designed difference between a run's echo and its family's block:

| Role | Its echo |
| --- | --- |
| `A`, `C`, `D` | The family block's echoed keys as they stand; `D` has no `deg_R_s` |
| `D rate0` | `D`'s, with `zero_rate_route.deg_R_s` under `degradations` |
| `A reordered` | `A`'s: the echo is keyed by ID, so the order of declaration does not appear |
| A twin | Its judged run's, with `labels` null and no `windows`: an unlabelled definition holds no label owner, and the windows live only inside its producer entries. The twin's exporter keeps each release's `label_at` as `"release"`, since the twin's definition keeps its release's label field (the builder's R03; the lead's ruling on R03) |
| `A restart` part 1, part 2 | `A`'s, with `grid.horizon_s` 9600.0 in part 1; part 2's is `A`'s, from its checkpoint |
| A plant | Its honest run's (`judged_as`), with its registered change of `inputs.json` and nothing else. `Pa1`: `labels.producers` `{"tx_b": ["w1", "w2"]}`, `labels.declared` the eight labels of its change, and `labels.schedules` `{"tx_a": <its schedule>}`, the source entry on R. `Pd1`: `degradations.deg_R_s.k_per_s.value` 2⁻⁴⁰. `Pa5`'s parts: `A restart`'s parts'. A patch plant's echo equals its honest run's: its change is in `host_patch` |

## 4. The series

**Every completed entry's `series` holds, for its family:**
- every series READOUTS.md §2 publishes, by its name;
- every row at every place, `n_<row>@<place>`, the unpublished ones included (K and Y; the rows no route
  moves), and in a labelled run every label of every labelled row at every **cell and finite node**,
  `label_<row>@<place>/<label>`. **A held bath is exempt** (the lead's ruling on R05): the engine keeps a
  share column there that never moves, `resyn` 1.0 and every other label exactly 0 at every output (the
  builder's R05). A label series written at a held bath is recorded only, and judged nowhere;
- in family A, `removed_<row>@cell_0/<label>` for every labelled row and label, and `removed_H@rel_a/<label>`
  for every label.

### 4.1 The series each role carries

| Role | Its series |
| --- | --- |
| `A`, `C`, `D`, `D rate0`, `A reordered` | Every series of §4 for its family (`D rate0` with its route's two series) |
| A twin | Every series of §4 but the labels and the removal records by label, which an unlabelled run has none of: their absence is no fault |
| `A restart` part 1, part 2 | Every series of §4, each over its part's outputs: 0 to 9600 s, and 9600 to 12,000 s |
| A plant | Its honest run's (`Pa5`'s parts, `A restart`'s parts') |

A series that its role lists and the entry lacks is a missing readout (CRITERIA.md §3.0). A series its
role does not list is recorded, and judged nowhere.

**How the engine-side quantities are formed:**
- **`int_D_row@<row>@<place>`** is the sum, at each row, of the net-loss counters of the row's loss routes
  at that place, in the order `inputs.json` declares them. A row with no route carries +0.0 at every
  output; the series is never omitted.
- **`int_E@<export>`,** the net transfer, is formed within each row as `int_E_fwd@<export>` −
  `int_E_bwd@<export>`: the engine holds the two one-way counters and no net one (the builder's B7).
- **`<counter>/g<k>`** is the generation's own counter **as the operator holds it**: during its life, the
  cumulative counter minus the operator's recorded birth value for that generation; after its death, the
  operator's recorded total for the departed generation; before its birth, +0.0. It is never formed by
  subtracting the cumulative counter's own value at the event. The operator holds birth values and
  departed totals for the chain's three counters, the release's two, each degradation's, and each one-way
  part of the export (B7). So `int_E_fwd@exp_a/g<k>` and `int_E_bwd@exp_a/g<k>` are its own, and
  `int_E@exp_a/g<k>` is formed within the row from them: during a life (fwd − fwd_birth) − (bwd −
  bwd_birth), and after death fwd_departed − bwd_departed.
- **`removed_*`** are the label owner's records, **`replaced_removed_*` and `replaced_supplied_*`**
  replacement@1's records, **`rem_*`** the operator's removal counters, and `G_rem@<chain>` its removed
  free energy, each as the engine records it.
- **`G_minus_G0`, `G_out` and `G_in`** follow LAWS.md §7, formed from the engine's rows and records.
- **The labels** are each row's amount times its share, at each output.
- A row at an event's time is the state before the event (LAWS.md §5).

## 5. The kinds of refusal

Set by the exporter from what the engine raised. Its README lists the mapping, and the checker confirms
it against each refused run's own record and log.

| Kind | What produced it |
| --- | --- |
| `domain` | The engine refused, by name, a value outside a declared domain, at parse or at run time: x_E or a loss's y above −1, a concentration above 1 M, a non-positive amount, or X2's refusal of a step at admission |
| `definition` | A declaration the engine could not read or does not support, at parse |
| `check` | The engine's own energy, material or charge check stopped a row: X2's per-row cap and whole-run conditions included |
| `harness` | Anything the engine did not raise: the exporter, the driver, memory, a crash |

A refusal at parse has no rows: `t` is [], `series` is {} and `time_s` is null.

## 6. The format sample

- **What it is:** the builder's own table code, run on invented worlds (CRITERIA.md §9), with every number
  replaced by a meaningless one of the same type. It covers a completed entry of each family, a labelled
  run, a twin, a reordered run, the restart's two parts, a plant of each kind (world data and patch), a
  refused entry of each kind, and the retry's folder.
- **Its sha256 for each file** is recorded by the lead in a dated note in this folder before the judge's
  tag. The builder lists every key and type, to the leaf, in a README beside it.
- **The judge parses it before its tag:** it recomputes the hashes, reads every file with the same code
  that will read the registered tables, in a structure-only mode (keys, nesting and types; no number, no
  echo, no registered list length), must find no fault, and reports the entry kinds and run names found
  and any key or type that departs. A check that fails stops the tag.
- **A departure** of the sample from this contract is the builder's to fix. If the contract itself must
  change, that is a dated amendment to this file, by the author, before the judge's tag.
- **What may never be taken from it:** a number, a list length, an order of keys or entries, or an equality
  between its numbers. No tolerance, scale or verdict may depend on it. A table whose sha256 is one of the
  sample's is refused in judgement.
- **At the registration tag** the lead regenerates the sample at the merged head and compares it, key by
  key and type by type. A difference returns to the author before the tag, never after.
