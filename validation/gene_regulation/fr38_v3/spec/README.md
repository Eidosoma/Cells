# FR-38's third registered comparison: the spec folder

This folder registers FR-38 v3 (D354): the three readout controls that the second comparison left
uncovered. Its code-blind references agent writes the references **afresh**, from this folder and the
sheet sections that `LAWS.md` names. The registration itself is `docs/FR38_THIRD_COMPARISON_PROTOCOL.md`,
which the references agent does not read.

**`inputs.json` governs every number.** The other files state the same values in tables for reading.
Where a table and `inputs.json` differ, `inputs.json` governs.

## Rules for the references agent

**Code-blind.**
- Do not read `src/`, `tests/`, any engine module, or any Python file under `validation/` outside your
  own folder.
- Do not read FR-38's earlier references (`validation/gene_regulation/references/` and
  `validation/gene_regulation/fr38_v2/references/`: code, README or files), its earlier rules, judges,
  records or diagnoses (the lead's ruling Q10).
- Do not read the protocol document, the plan, any decision text, or any run output.
- Read only this folder and the sheet sections `LAWS.md` names.

**Value-silent.** This folder states every input and no result. Compute every result yourself.

**Never:**
- run the engine;
- read an engine output;
- fit anything;
- round a reported value;
- report a value this folder does not ask for.

**Deterministic regeneration.**
- Your writer's files are bitwise the same under at least two `PYTHONHASHSEED` values besides your own,
  with every BLAS pinned to one thread (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`).
- Record the seeds checked and the platform (machine, operating system, Python and library versions,
  and numpy's long-double format) in `out/provenance.json`, and each output file's sha256 in
  `out/SHA256SUMS` in `sha256sum`'s format. Both are written after the check, which covers every
  `reference_*.json` file, the invented one included.
- Run times go in a sidecar, `out/run_times.json`, which the bitwise check excludes. Each file's
  `method.run_time_s` holds that path.
- Show the check before you report a head.

**Invented inputs first.**
- Your writer's own test writes `reference_invented_A.json`, `reference_invented_C.json` and
  `reference_invented_D.json`, in the same layout, for worlds of your own invention (SPEC.md §12).
- The judge reads those files first, before any engine run, and the builder's rehearsal runs their
  inputs.

**Questions.** Ask the lead in writing, and keep the answers with your references. An answer that
changes an input, a definition, a class or a band becomes a dated amendment to this folder, never a
silent change.

## Files

| File | What it holds |
| --- | --- |
| `inputs.json` | Every world's inputs, the run list and the plants' runs. It governs every number |
| `SPEC.md` | The units, the worlds in words and tables (§1 to §4), your runs (§5), what to compute (§6), the accuracy required (§7), the entry classes by structure (§8), your checks (§9), the plants' predicted effects (§10), the writer's file with its sample (§11) and the invented files (§12) |
| `LAWS.md` | The sheet sections to read, and the laws quoted: the export and its coupling, the loss routes, the membership classes at every place, the replacement, the counters and their birth values, G, route 2's host form and the analytic bounds |
| `READOUTS.md` | Every published quantity: its name, unit, definition and scale, and whether each family judges, reports or does not compare it |
| `CRITERIA.md` | The criteria, bands, engine constants, plants and verdicts, fixed before any reference exists |
| `TABLE.md` | The engine export contract: the table that the builder's exporter writes and the judge's reader parses |
| `ENGINE-CONSTANTS-2026-11-29.json` | The first note of CRITERIA.md §7's engine constants, filed on 29 November from the builder's derivation from the code, before the judge's tag. Kept unedited; the notes of 30 November supersede it |
| `ENGINE-CONSTANTS-2026-11-30.json`, `ENGINE-CONSTANTS-2026-11-30.md` | The second note, with its derivation beside it. It was filed on 30 November after the non-builder review checked the first note against `src/`; the review and this note both came after the judge's tag (D443, reading 6). κ_L is 6, on the review's finding D2; the other values are unchanged. It superseded the first note, and is kept unedited; the `-2` note of the same date supersedes it |
| `ENGINE-CONSTANTS-2026-11-30-2.json`, `ENGINE-CONSTANTS-2026-11-30-2.md` | The third note, with its derivation beside it. It was filed on 30 November after the non-builder review swept every path by which rounding is inherited from a stored state that feeds another row's flux (its finding D3 among them), and after a fresh agent checked that sweep independently. κ_A is 7, taken at the registration's domain bound, and κ_L is 8; the other values are unchanged. A second note on one date takes `-2`, and the judge's reader takes the latest note by date, then by suffix, from `fr38-v3-judge` dc7090f5 on. It supersedes the earlier notes before the registration tag |
| `CHANGES-2026-11-29.md` | The dated rounds of 29 and 30 November, in seven sections: the spec audit's findings and the builder's answers, folded in before the criteria tag; amendment 1 after it; and the second and third constants notes. Each change has its reason and its flags |
| `READING-1-2026-11-29.md` | The lead's reading 1, after the criteria tag: the references' layout questions, read as the text stands. It changes no band, criterion or plant. Amendment 1 supersedes its item 2 for the quantities that a plant's C2 check names |
| `AMENDMENT-1-2026-11-29.md` | Amendment 1, after the criteria tag: the judge's questions ruled, with the engine facts E1 to E3 relayed. It covers the execution keys and their dated note, `checks`, `Pd4`'s C4 catch, C0's scale tolerance, the sample notes, the type rule's scope, the plants' distances over stepped entries, a refused run's rows, the summed loss at t = 0, the restart's S and every readout's order p. It governs where it differs from the files above |
| `READING-2-2026-11-29.md` | The lead's reading 2: three readings of amendment 1 for the judge's code. They cover the missing-note stop, κ_A for reported readouts, and a refused entry that carries rows. It changes no band, criterion or plant |
| `READING-3-2026-11-29.md` | The lead's reading 3: a route-2 or survival-ratio plant's distance compares the host form on the planted and on the honest counters, never the exact target. It changes no band, criterion or plant |
| `READING-4-2026-11-29.md` | The lead's reading 4: the forms of an entry refused at parse (its `inputs`, `definition`, `execution`, `events`, `restart` and `energy_check`). It changes no band, criterion or plant |
| `READING-5-2026-11-30.md` | The lead's reading 5: an entry refused at parse is one of refusal kind `definition`; `refusal.time_s` follows the kind; and `checks` is null at a refused entry. It changes no band, criterion or plant |
| `READING-6-2026-11-30.md` | The lead's reading 6: CRITERIA.md §7's filed values are read from the latest constants note, so κ_L is 6 from 30 November. It gives the change's effects in both directions, and records that the review and the second note came after the judge's tag (D443) |
| `EXECUTION-KEYS-2026-11-29.json` | The execution keys' dated note (amendment 1, item 1): each family's execution keys and its working size W, filed from the builder's values before the registration tag |
| `FORMAT-SAMPLE-SHA256SUMS-2026-11-29` | The lead's note of the format sample's sha256s, in `sha256sum` form (TABLE.md §6; amendment 1, item 5), for the sample the judge parses before its tag |

## Where your work goes

- `validation/gene_regulation/fr38_v3/references/`: your code, a README stating your method and
  readings, your self-check, and `out/` with the writer's files.
- Nothing of yours imports, runs or reads the engine.

## How this folder changes

- **Before the criteria tag** (`fr38-v3-criteria-2026-11-29`), the author edits it in place.
- **After it,** every change is a dated amendment, `AMENDMENT-<n>-<date>.md`, that states what it
  changes, whether a verdict can depend on it, and what its author read. A later amendment governs an
  earlier file where they differ. Nothing changes after a registered run.
- **The engine constants** (CRITERIA.md §7) arrive by their own dated notes, `ENGINE-CONSTANTS-<date>.json`, and
  the latest governs (reading 6).
  - **A second note on one date** takes the suffix `-2`. The latest is taken by date, then by suffix.
  - **The first note** was filed before the judge's tag.
  - **The non-builder review** of it against `src/`, and the second and third notes that the review brought, came
    after that tag (D443, reading 6).
  - **The judge reads the latest note at judgement.** A suffixed note needs its reader at `fr38-v3-judge` dc7090f5
    or later, which neither judge tag yet holds.
