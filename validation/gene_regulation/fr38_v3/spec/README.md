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
- Your writer's own test writes `reference_invented.json`, in the same layout, for worlds of your own
  invention (SPEC.md §8).
- The judge reads that file first, before any engine run, and the builder's rehearsal runs its inputs.

**Questions.** Ask the lead in writing, and keep the answers with your references. An answer that
changes an input, a definition, a class or a band becomes a dated amendment to this folder, never a
silent change.

## Files

| File | What it holds |
| --- | --- |
| `inputs.json` | Every world's inputs, the run list and the plants' runs. It governs every number |
| `SPEC.md` | The units, the worlds in words and tables, what to compute, the accuracy required, the entry classes by structure, the plants' predicted effects, and the writer's file with its sample |
| `LAWS.md` | The sheet sections to read, and the laws quoted: the export and its coupling, the loss routes, the membership classes at every place, the replacement, the counters and their birth values, G, route 2's host form and the analytic bounds |
| `READOUTS.md` | Every published quantity: its name, unit, definition and scale, and whether each family judges, reports or does not compare it |
| `CRITERIA.md` | The criteria, bands, engine constants, plants and verdicts, fixed before any reference exists |
| `TABLE.md` | The engine export contract: the table that the builder's exporter writes and the judge's reader parses |

## Where your work goes

- `validation/gene_regulation/fr38_v3/references/`: your code, a README stating your method and
  readings, your self-check, and `out/` with the writer's files.
- Nothing of yours imports, runs or reads the engine.

## How this folder changes

- **Before the criteria tag** (`fr38-v3-criteria-2026-11-2x`), the author edits it in place.
- **After it,** every change is a dated amendment, `AMENDMENT-<n>-<date>.md`, that states what it
  changes, whether a verdict can depend on it, and what its author read. A later amendment governs an
  earlier file where they differ. Nothing changes after a registered run.
- **The engine constants** (CRITERIA.md §7) arrive by their own dated note, `ENGINE-CONSTANTS-<date>.json`,
  before the judge's tag.
