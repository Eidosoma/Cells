# Spatial replay v2: the package (`cells.experiment_package@3`)

Status: frozen — revision 1.7 (2026-12-07, D484; revision 1.6 of 2026-12-01, D456/D457/D458, with the promoted rows of `SURFACES.md` and `SHAPES.md`: `sheet_geometry@1`, `surface_quantity@1`, `shape_forms@1`, `quantity_members@1`, `junctions@1`; recorder 0.3.0 landed on `main` at `076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`; engine Milestone 0 landed on `main` at `7f0d364004bc`, tag `spatial-replay-m0-landed-2026-12-02`). Additive over revision 1.6 but for the five cases named under "What revision 1.7 holds that revision 1.6 passed over". Changes to the frozen core require a new dated decision and revision bump; camera presets are not part of this contract (they left the run's view on 2026-12-07 and return with the document of hints in a later revision).

On the lane's branch `spatial-replay-20` this text is the draft of revision 2.0, not promoted: the status line above
is the lead's and holds for main.

**Revision 2.0** is a breaking cut over revision 1.7. The four formats are `@3` and `schema_version` is `3.0.0` (the
lead's ruling on versions); a package of revision 1.6 or 1.7 (`@2`) is refused by its format and named as one of an
earlier revision. Revision 2.0 adds, each stated where its field stands:

- comparisons (`docs/spatial_replay_v2/COMPARISONS.md`, the lead's answers 13 to 18): the manifest's `parameters` and
  `comparisons`, and a run's `parameters` and `replicate` ("Parameters and comparisons");
- a field given by a rule (`docs/spatial_replay_v2/FIELDS.md`, answers 1 to 3): a view's `fields`, required and
  possibly empty, each epoch given by a rule (`field_rule@1`), and a quantity's `sampled_from` ("Fields given by a
  rule");
- storage (`FIELDS.md`, "Storage", answers 1, 4 and 6; `POPULATIONS.md`, answer 12): each chunk's least and most
  (`value_min`, `value_max`, `chunk.range`), no `index_maps.entity` on any track, and the layout of bricks (`bricks`,
  `brick`, `array_bricks@1`), which only a field's arrays give (its values and masks, each level's, and a grid's
  `present` mask), and only at the play level ("The array indexes");
- populations (`docs/spatial_replay_v2/POPULATIONS.md`, answers 7 to 12): a domain of the kind `population` whose
  epochs each give a table of members, a member's id `<population>:<number>` taken wherever an entity's is, a track
  and a shape that name a population, and `populations@1` ("Populations"); a large sheet stated through populations (a
  surface's `face_population`, a population of junctions that `joins` another); and summaries recorded over a
  population (a quantity's `summary`, `quantity.summary`) ("A large sheet" and "Summaries");
- a field given on a grid (`FIELDS.md`, answers 1, 4 and 6): `field_grid@1`, `field.grid`, its samples on a track of
  kind `field`, the grid's `present` mask, bricks of a field's arrays (`array_bricks@1`), the packager's levels
  (`field.level`) and the limits ("Fields given on a grid");
- an exchange between bodies and a field (`FIELDS.md`, answer 5 and the lead's answers on an exchange): a track of kind
  `exchange` (`field_exchange@1`, `field.exchange`) of entities or of a population's members, with the rule of what a
  row's slots hold ("An exchange between bodies and a field"); a large sheet's seams in the frame of the surface whose
  faces are the members joined, with their origin (`seam_origin`); and `value.finite` wherever a number of JSON is
  checked for being finite;
- large fields end to end: both validators hold a field's rows one saved row at a time, the reader's whole check is
  paced for a page, and the limit of a run's fields (4 GiB, promoted as measured: the lead, 10 December 2026) was
  measured up to it; a source whose arrays pass 1 GiB has more than one data file, each array whole in one ("Fields
  given on a grid", "The array indexes");
- how a package is first shown (`docs/spatial_replay_v2/PRESENTATION.md`, answers 19 to 22): a document of hints,
  `cells.presentation@3`, that the manifest's `presentation` names, dropped whole with the note
  `presentation.dropped` where its meaning is wrong ("How a package is first shown");
- body models: a view's body models (`body_model@1`, `body.model`, the registry of kinds of body in the name table;
  `docs/spatial_replay_v2/BODY_MODELS.md`), a taxon held by its value wherever one stands, and what models a part
  (`docs/spatial_replay_v2/MODELLED_PARTS.md`: a physical approximation's `pieces`, its numbers as it ran,
  `parameters`, its `label`, and what it `reads` and `sets`) ("Body models" and "Detail").

A vector field (`field_vector@1`) is not in this revision, and is refused by its name.
`docs/spatial_replay_v2/AMENDMENTS.md` lists what revision 2.0 changed in the specification, and "The record of
building", at the end of this text, where and when each part was built.

The contract a producer can write a package from: a run with a physical clock, its frames, entities, shapes, tracks
and events, saved so that the viewer can play it in 3D. It states what the two validators hold, field by field, and
names what they do not hold. The reasons are in the specification (`docs/spatial_replay_v2/SPECIFICATION.md`,
sections 5 to 12) and, for what revision 2.0 adds, in the documents each section names (`COMPARISONS.md`,
`FIELDS.md`, `POPULATIONS.md`, `PRESENTATION.md`, `BODY_MODELS.md`, `MODELLED_PARTS.md`), and are not repeated here.

**How it is frozen.** The engine's lead agrees each revision of this text and its names
(`docs/spatial_replay_v2/FOR_THE_LEAD.md`), and the status line above is the lead's own wording.
`docs/spatial_replay_v2/AMENDMENTS.md` lists what each revision added. A name that changes under a later decision
changes in the name table first ("Where each name is written").

**What revision 1.7 promoted** stays: surfaces of polygons with quantities on their faces and vertices
(`sheet_geometry@1`, `surface_quantity@1`), six more forms of a shape and a shape seen through (`shape_forms@1`), a
quantity's members (`quantity_members@1`), and junctions (`junctions@1`) (`docs/spatial_replay_v2/SURFACES.md`,
`SHAPES.md`). This text states each where its field stands. A run's view declares no camera preset: a package gives
its presets in its document of hints ("How a package is first shown").

**What holds it.**

- `src/cells/records/spatial_replay_validate.py` (the engine's module `cells.records.spatial_replay_validate`), the
  tools' validator: Python, standard library only. It reads a package at either level. `tools/check_replay_package.py`
  is its command line, with the same options and report. Its name table is the engine's
  `src/cells/records/spatial_replay_contract.py`, which `tools/lib/replay_contract.py` gives the tools.
- `checkPackage` in `src/spatial/package.js`, the reader's validator: JavaScript, with `src/spatial/check.js`,
  `src/spatial/arrays.js`, `src/spatial/comparisons.js`, `src/spatial/presentation.js`, the readers it verifies a run's
  fields and exchanges with (`src/spatial/grid_reader.js`, `src/spatial/exchange_reader.js`), and its copy of the name
  table, `src/spatial/contract.js`. It reads play packages only.
- `tests/spatial_replay.test.mjs`: on one table of breaches the two give the same code, and on the sound packages
  none; and on packages made wrong one value at a time (a node of a document of nine sound packages replaced by a
  list, an object, a number, a string, `null`, `true`, `1.5`, a 400-digit integer or, for a string, a key of every
  JavaScript object; every 29th such pair, in document order, and every 97th of the five packages revision 1.7
  added), neither stops, and the two give the same verdict and the same codes. Every pair of each package's documents
  was run once outside the suite, with no difference (48,514 packages for the first four). It imports nothing of the
  view, so that main's gate runs it in a tree that holds, of the viewer, only its parity lists;
  `tests/spatial_replay_view_parity.test.mjs` holds the reader to the view's own code (a hint's chart as the charts'
  reader holds it, a member's scale in the view's legend, a body's binding and the card of what models a part).
- `schema/spatial_replay/`: `registry.json`, the name table, and one JSON Schema (draft 2020-12) of each document,
  written by `tools/replay_schema.py`, which also writes this text's tables of track kinds, of shape kinds, of
  capabilities and of codes.

Where this text says "the validators", both hold the rule. Where one alone does, it names that one. "Where the two
validators differ" lists what is left between them.

## The two levels and the folder

A package is a folder with `experiment_package.json` at its top. Its `level` is `source` or `play`.

- **A source package** is what a run writes: each run's view, its native arrays (raw little-endian bytes, or members
  of an `.npz` file) and their index, `cells.source_arrays@3`.
- **A play package** is what `tools/pack_replay.py` makes of a source package: the same views, the arrays cut into
  binary resources with their index, `cells.visualizer.replay@3`, the length and digest in the manifest of every JSON
  document of each run, of each refused pick's file and of the document of hints, and a packaging report. A view
  differs from its source only where the packager made a field's levels: each entry of a field's track gains its
  `levels`, the view's `detail.recording_reduction` gains an entry with `stage: "packaging"` for each, and a run whose
  arrays it cut into bricks requires `array_bricks@1`.

The folder as the fixtures (`tools/make_replay_fixtures.py`) and the packager write it:

```
experiment_package.json             the manifest, cells.experiment_package@3 (both levels)
packaging_report.json               what the packager did (play level)
runs/<run-id>/view.json             the run's view, cells.run_view@3 (both levels)
runs/<run-id>/source_arrays.json    the run's array index, cells.source_arrays@3 (source level)
runs/<run-id>/replay.json           the run's array index, cells.visualizer.replay@3 (play level)
runs/<run-id>/data/...              the data files the index names
runs/<run-id>/events.json           the run's events, where its view names a file for them
runs/<run-id>/evidence.json         the document the view's provenance names
runs/<pick>/REFUSED.json            a refused pick's file, outside the folder of every run's view
presentation.json                   how the package is first shown, cells.presentation@3, where the manifest names it
```

The validators do not hold this layout. They read what a document names, wherever its path leads inside the package:
the manifest names each run's view and index, each refused pick's file and the document of hints; a view names its
events file and its provenance document; an index names its data files. At the play level they also read
`packaging_report.json` where it is there. A file that nothing names is not read. A field that a validator does not
know is passed over, with no note, except in an object that names every field it may give ("What a validator does not
hold"): there, the object's own code says it (in the document of hints, the note `presentation.dropped`).

## Forms

The tables below give each field's type as one of these forms.

| Form | What it is |
| --- | --- |
| words | A string with at least one character other than space, tab, line feed and carriage return (`[^ \t\n\r]`). |
| id | A string of the form `^(?=.{1,256}$)[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$`: letters and digits, joined by single dots, underscores or hyphens, at most 256 characters (the names' `id`; agreed by the lead on 11 December 2026). |
| entity id | Words, at most 256 characters (the names' `id`). An entity's id is not held to the id form; one past the limit is refused once as `entity.id`, its id not written, and enters neither the entities nor the lives (D1 of the lead's review of the combined head, 11 December 2026). |
| array id | A string of at most 256 characters (the names' `id`): a key of the index's `arrays`. An array's id is not held to the id form; one past the limit is refused once as `array.descriptor`, its id not written, before any of its chunks, maps or bytes is looked at (D1 of the lead's review of the combined head, 11 December 2026). |
| path | A string of the form `^(?!\.\.?(/\|$))(?!.*/\.\.?(/\|$))[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$`: relative, with forward slashes, no empty part, no `.` or `..` part, and only letters, digits, dot, dash and underscore (so no drive letter). It is resolved against the folder of the document that names it. |
| namespaced | A string of the form `^(?=.{1,256}$)[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$`: `<namespace>.<word>`, at most 256 characters (the names' `id`; the root of D1 of the lead's review of the combined head, 11 December 2026). |
| capability | A string of the form `^[a-z][a-z0-9_]*@[1-9][0-9]*$`: `<name>@<major>`. |
| number | A JSON number that is a finite 64-bit number; never `true` or `false`. A number too large for 64 bits (`1e400`, a 400-digit integer) is no number, however many digits it is written with (an integer of more than 4,300 digits, more than Python reads as an integer, among them: NB2 of the lead's review, 10 December 2026). Wherever a number is checked, it is refused as `value.finite`: a problem said of its place, or of a field that holds it, takes that code in place of its own ("The codes"). The one stated exception is the document of hints, which such a number drops (`presentation.dropped`: "How a package is first shown"). |
| time | A number, in seconds. |
| whole number | A number whose value is an integer no further from 0 than 2<sup>53</sup> − 1 (9,007,199,254,740,991), from 0 unless the table says otherwise. It is judged by its value: `1.0` and `1e0` are the whole number 1. |
| digest | A SHA-256 as 64 lower-case hexadecimal digits (`^[0-9a-f]{64}$`). |
| three numbers, four numbers | A list of exactly three (or four) numbers. |

**Every JSON document** of a package is UTF-8 JSON with no byte order mark and no `NaN`, `Infinity` or `-Infinity`
(else `json.invalid`), no larger than its cap (else `size.cap`; its size is checked before it is read), and holds no
path of a machine (`machine.path`): see "Rules that cross fields", rules 9 and 11, and for the document of hints its
cap of 256 KiB ("How a package is first shown"). A refused pick's file over its cap, or not JSON, is `refused.file`. A
document that is JSON but not of the kind its place wants (`null`, a list, a number) is said by that place's own code;
for the document of hints, that is the note `presentation.dropped`. Where a key appears twice in an object, the last
value is read. A document nests at most 64 deep (the name table's `limits.depth`; O28, the lead, 10 December 2026),
counting containers, an object or a list one deep and each inside another one deeper (`{}` and `[]` are 1 deep,
`[[1]]` 2, `{"a": [{}]}` 3; the deepest document the contract makes is 8 deep): one nested deeper is `json.invalid`
in both validators, each measuring the depth on the document's text, outside its strings, before it parses it, so that
no document, however deep, makes either stop without a report.

## The manifest (`experiment_package.json`)

One JSON object, at most 1 MiB. A run of the validators stops at the manifest where it cannot be read as a JSON
object, where its format or its level is not one of the contract's, or where `runs` is not a list of at least one
object (one entry that is not an object stops it too). The reader's validator stops at the level `source` too.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `format` | `cells.experiment_package@3` | required | The format and its major version. A format of the first replay path (`cells.experiment_package@1`) is named as such in the sentence, and so is one of an earlier revision of this contract (`cells.experiment_package@2`, revisions 1.6 and 1.7), which this reader no longer reads. | `manifest.format` |
| `schema_version` | `3.x.y` (`^3\.[0-9]+\.[0-9]+$`) | required | The schema's version within the major. | `manifest.version` |
| `level` | `source` or `play` | required | Which level the package is. The reader's validator refuses `source`: a viewer plays a play package. | `manifest.level` |
| `experiment` | object | required | The experiment, in its own words (below). | `manifest.field` |
| `example` | object | optional | Present where the package's numbers are invented: `says` (words) says so. Nothing else of it is read; every fixture writes `says` as `Invented numbers · no run of Cells' engine` and `made_by` as the tool that wrote it. A package that carries `example` uses no name of the engine's own namespace (rule 12). | `manifest.example` |
| `subjects` | list of objects | required | What the runs are of: each entry has `id` (id) and `label` (words), and may give `taxon`, held as an entity's is. The list may be empty. Other fields of an entry are not read. | `manifest.field`, `value.finite` |
| `parameters` | list of objects | required, may be empty | The parameters a run may give, each declared once ("Parameters and comparisons", below). | `manifest.field`, `run.parameters` |
| `runs` | list of objects | required | The runs, at least one (below). | `manifest.field` |
| `comparisons` | list of objects | required, may be empty | How the package's runs relate: each a comparison of cases, of a kind of the table ("Parameters and comparisons", below). | `manifest.field`, `comparison.field`, `comparison.case`, `comparison.change`, `comparison.sweep`, `comparison.pair` |
| `refused` | list of objects | optional | The picks an engine check refused (below). | `manifest.field` |
| `presentation` | object | optional | The document of hints on how the package is first shown: `file`, its path inside the package, and at the play level `documents`, that path with its exact bytes' length and SHA-256 ("How a package is first shown", below). | `manifest.field`, `path.form`, `document.missing`, `document.digest`, `value.finite` |
| `provenance` | object | required | Who and what made the package. No validator reads its fields; the reader shows its `source` where it has one of the recorder's three forms. The packager adds `packager` (`tool`, `version`) and `source_package` (`manifest_sha256`) at the play level. | `manifest.field` |
| `visibility` | `public` or `private` | required | Who may see the package. | `manifest.visibility` |
| `licence` | words | required | The licence the package is given under. | `manifest.licence` |
| `required_capabilities` | list of capabilities | required | What a reader must have to play the package: each one the contract defines, and each one every run's view requires too (rule 17). | `manifest.field`, `capability.form`, `capability.unknown`, `capability.scope` |
| `optional_capabilities` | list of capabilities | required | What a reader may lack: each of the capability form; one the contract does not define is a note. | `manifest.field`, `capability.form`, `capability.optional` |
| `created_utc` | a string of the form `^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$` | required | When the producer finished the source package. Only its form is held. | `manifest.field` |

**`experiment`**

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `id` | id | required | The experiment's id. | `manifest.field` |
| `title`, `question`, `description`, `status` | words | required | Its name, what it asks, what it does, and the owner's words for its standing. | `manifest.field` |
| `group` | id | optional | The id that gathers the packages of one experiment's sweeps. | `manifest.field` |
| `judgement` | object | required | `judged`: `true` or `false`. Where it is `true`, it also gives `answer` (words), `summary`, an object of `count` (a whole number from 0), `day` (words) and `tag` (words), and `source` (words), the reference to the evidence. Where it is `false`, `answer` is absent or `null`, and nothing else of it is read. | `manifest.judgement`, `value.finite` |

**A run's entry** (`runs[]`). Where its `run_id`, `case_id`, `label`, `view` or its index (`source_arrays` or
`replay`) is not as given, where it gives the other level's index too, or where its `run_id` is taken (`run.twice`),
the run is read no further: its view is not read, and its case counts it in no comparison and no opening.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `run_id` | id | required | The run's id: once across `runs` and `refused` together (rule 13). | `run.entry`, `run.twice` |
| `case_id` | id | required | The case the run is of. The runs and refused picks of one case are its repeats, and give the same parameters. | `run.entry` |
| `replicate` | a whole number from 0, never `true` or `false` | where its case has more than one run or refused pick; allowed on a case's one run | Which repeat it is: once within its case. | `run.parameters`, `value.finite` |
| `label` | words | required | The run's name. | `run.entry` |
| `view` | path | required | The run's view (`cells.run_view@3`), from the package's top. | `run.entry` |
| `source_arrays` | path | at the source level | The run's array index, `cells.source_arrays@3`. At the play level it is absent. | `run.entry` |
| `replay` | path | at the play level | The run's array index, `cells.visualizer.replay@3`. At the source level it is absent. | `run.entry` |
| `parameters` | object | required, may be empty | A value for each parameter its case sets, keyed by a parameter the manifest declares: a number (finite), words, or `true` or `false`. Flat: no value is a list or an object. | `run.parameters`, `value.finite` |
| `documents` | object | at the play level | Each JSON document of the run by its path from the package's top: its view, its index, its events file where the view names one, and the document its provenance names. Each is `{byte_length, sha256}` of the file's exact bytes (rule 8). A `sha256` that is not a string is `document.missing`; one that is not the bytes' digest, of the digest form or not, is `document.digest`. A document the view names by what is not a path is `path.form`. An entry for another path is not read. | `document.missing`, `document.digest`, `path.form`, `value.finite` |

Other fields of a run's entry are not read. What is wrong with its `parameters` or its `replicate` is said, and the run
is read on.

**A refused pick's entry** (`refused[]`): a pick an engine check refused. It is no run and has no view. Where its
`run_id`, `case_id` or `file` is not as given, its `run_id` is taken, its file lies in the folder of a run's view, or
another refused pick names its file, the pick is read no further: its file is not read, and its case counts it in no
comparison and no opening.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `run_id` | id | required | The pick's id: once across `runs` and `refused` together. | `refused.field`, `run.twice` |
| `case_id` | id | required | The case it was a pick of. | `refused.field` |
| `file` | path | required | Its file (below), from the package's top: outside the folder of every run's view, at any depth, and named by no other refused pick's entry. A view at the package's top has the top as its folder. | `refused.field` |
| `parameters` | object | required, may be empty | As a run's: the parameters of its case. A case that is a refused pick alone gives them here. | `run.parameters`, `value.finite` |
| `replicate` | a whole number from 0 | where its case has more than one run or refused pick | As a run's. | `run.parameters`, `value.finite` |
| `documents` | object | at the play level | `{<file>: {byte_length, sha256}}` of the file's exact bytes, held as a run's are. | `document.missing`, `document.digest`, `value.finite` |

A play manifest, invented numbers (from the fixture `gaps`, one run's entry):

```json
{
 "run_id": "masked",
 "case_id": "masked",
 "label": "Two samples masked",
 "view": "runs/masked/view.json",
 "parameters": {"planned_end_s": 1.0, "sample_interval_s": 0.125},
 "replay": "runs/masked/replay.json",
 "documents": {
  "runs/masked/view.json": {"byte_length": 2738, "sha256": "0eca10990bf32c71af04e854fd4bd093c6b300c68ffaae4f9f445b1c6a893531"},
  "runs/masked/replay.json": {"byte_length": 2525, "sha256": "e45054791508a03e547bb73b1d807fb6489ff6bf7120414073c698446e7ba653"},
  "runs/masked/evidence.json": {"byte_length": 465, "sha256": "7c45f83cfe5f032c19f14eba2aef52ad313dfbe10d04b5e3252f694cf335b20e"}
 }
}
```

## A refused pick's file

One JSON object, at most 8 MiB, at the path its entry gives. A file over the cap, or one that is not JSON, is said as
`refused.file` too; one that is not there, not a plain file, or reached through a link, as any file is
(`path.missing`, `path.kind`, `path.link`); and one that holds a path of a machine as `machine.path`.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `run_id` | id | required | The entry's `run_id`. | `refused.file` |
| `status` | `refused` | required | | `refused.file` |
| `reason` | words | required | Why the check refused it. | `refused.file` |

Invented numbers (the fixture `gaps`):

```json
{"run_id": "refused", "status": "refused", "reason": "An invented check refused this pick: its invented time step is longer than the check allows."}
```

## How a package is first shown (`cells.presentation@3`)

A package may say how it is best looked at first (`docs/spatial_replay_v2/PRESENTATION.md`, with the lead's answers
19 to 22), in one document of hints that the manifest's `presentation` names: `presentation.json` at the top, as the
recorder writes it. The document only points at what the package declares. No capability names it, and a reader that
leaves it unread misreads nothing recorded.

**What is wrong with its file is a problem, and fatal** (answer 19), as it is of every document: the manifest's
`presentation` that is no object naming its file by a string (`manifest.field`), a file that is not of the path form
(`path.form`), a file that is not there, not a plain file or reached through a link (`path.missing`, `path.kind`,
`path.link`), over its cap of 256 KiB (`size.cap`, provisional: answer 21), not JSON or nested more than 64 deep
(`json.invalid`, O28: a document nested too deep is a problem of its file, as one that cannot be parsed is, and not
the note), holding a path of a machine (`machine.path`), and at the play level a length and a SHA-256 the manifest
does not give or that its bytes do not have (`document.missing`, `document.digest`). No hint is read from such a file.

**What is wrong in its meaning is the note `presentation.dropped`,** and the document is dropped whole: the package
plays as if it had none, and stays sound. The two validators give the note for the same documents, one note for a
document, naming the first breach in this order: its format, its version, a field it does not name, `says`, the camera
presets, the opening (which names them), the charts, and last the hinted time against its run. The recorder refuses
each before anything is written (`RecordingRefused`), and a note of its own check fails it.

| Field | Type | What it means, and what drops the document |
| --- | --- | --- |
| `format` | `cells.presentation@3` | Required. Another format drops it. |
| `schema_version` | `3.x.y` | Required. A version not written `3.x.y` drops it (`"3.0"` among them). |
| `says` | words | Optional. The producer's sentence on why it opens so. |
| `opening` | object | Optional. What is shown first (below). |
| `charts` | list of objects | Optional. The charts shown first, in order (below). |
| `camera_presets` | list of objects | Optional. Places to look from (below). |

A field the document does not name, at any depth, drops it (the lane's choice; confirmed by the lead on 10 December
2026): among them a stretch of time, a trail's length, a scale's range, an opacity, a level of detail and a slice's
place, which stay out of the hints (the lead, 10 December 2026). A field of the wrong type drops it, `null` among them
(but in a chart and in the four additions to an opening, below), and so does a number too large for 64 bits: a stated
exception to `value.finite`, so that a bad hint never refuses a package that is otherwise sound (agreed by the lead,
10 December 2026).

**The opening**, every field optional, each id held in the manifest or the document where it names a run, a comparison
or a preset; a track, an entity, a field and a frame are looked up in each run shown, and one a run does not declare
is no breach:

| Field | What it means, and what drops the document |
| --- | --- |
| `run_ids` | One or two run ids, each once, each of a run or of a refused pick of the manifest. Not with `comparison_id`. |
| `comparison_id` | A comparison of the manifest, opened as the view opens one ("The opening, exactly"). |
| `time_s`, `side` | A finite number, and `at` or `before` (absent, `at`): where the playhead starts. It lies in a valid interval of the run it is held against, on the side `at` in `[start_s, end_s]` and on the side `before` in `(start_s, end_s]`; outside, or where the opening shows no run that is not refused, the document is dropped. Where that run's view, or its valid intervals, cannot be read, the time is not held: the view's own problems are said. |
| `camera_preset_id` | A preset of the document's `camera_presets`. |
| `centre_on` | An entity's id of the id form, or a member's id of a population (`<population>:<number>`, its number a `uint32`'s as a member's id writes it: NB1 of the lead's review, 10 December 2026): an entity whose id is words but not an id cannot be named here (the lane's choice; kept by the lead on 10 December 2026, O27: the id's form, the same for `centre_on`, a series' `entity_id`, `pairs.entities`, `trails_of` and `select`). |
| `colour_by` | `{track_id}`, with `member_id` where given, or `{field_id}`: one of the two, of ids. |
| `fields` | A list of the fields shown first, each once, each a field's id or `{field_id, drawn}`: `field_id` an id, `drawn` (optional; `null` is not given) a list of words, the ways it is drawn. How a field is drawn is the viewer's default but where `drawn` names its ways: `drawn` absent or empty is the viewer's default, a word given twice is taken once, and `{field_id}` alone is an entry (the lane's choice, kept as built: the lane's lead, 10 December 2026). |
| `exchange` | `{track_id}`, with `entity_id` where given (`null` is not given): what moved between bodies and a field, shown first, for every body or for the one named. `track_id` an id; `entity_id` an entity's id of the id form or a member's, as `centre_on` (the lane's choice, by the same rule as the lead's O27, agreed by the lead on 10 December 2026). |
| `trails_of` | An entity's id of the id form, or a member's: the trails shown first, of every body of that entity's type or every member of that member's population, its own standing out. |
| `select` | An entity's id of the id form, or a member's: the part whose card is open first. |

The last three, and `fields` as objects, are the four additions to an opening (`docs/spatial_replay_v2/PRESENTATION.md`,
"Added on 9 December 2026"), approved by the lead as specified on 10 December 2026. **The ways a field is drawn** are
words of the viewer's table, `slice`, `level`, `volume`: the view draws a slice and a level surface of every field, and
a volume only of a field with an epoch on a grid of more than one value along each axis (a rule is never drawn as a
volume). A word a reader does not know, and a way a field cannot take in a run, falls back to the viewer's default and
is said, as a chart's unknown kind is: no breach. The recorder refuses both. `centre_on`, `select` and `trails_of` may
name three parts.

**The run a hinted time is held against** is found from the manifest alone, as the reader opens: with `run_ids`, the
first named that is a run, or the second where the first is a refused pick; with `comparison_id`, that comparison's
arms; with neither, the default opening ("The opening, exactly", in `COMPARISONS.md`). The opening is worked out in
the engine's table as in the reader (`spatial_replay_contract.opening_of`, `opening_wrong`; `comparisons.js`,
`openingOf`; `presentation.js`, `openingWrong`), and the time is held against that run's view alone
(`hinted_time_wrong`, `hintedTimeWrong`).

**A chart** is in the one form the viewer's charts are asked for in (`docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md`,
section 8; answer 22): `chart_id`, required, an id once among the charts; `label`, optional, a string; `kind`, optional,
a string (`line`, `strip`, `rows`, `pair`; another is drawn as the viewer's default and is no breach, and the recorder
refuses it); and `series`, required, at least one, each `{track_id, entity_id, member_id, worked}`: `track_id`
required, an id; `entity_id` optional, an entity's id of the id form or a member's id (`<population>:<number>`, as
`centre_on`); `member_id` optional, an id; `worked` optional, `rate` or `turns` and no other. A `pair` has exactly two
series. A chart that gives a `scale`, even as `null`, drops the document (item 5). Of every other field of a chart and
of a series, `null` is a field not given. A reader opens the first 8 charts, of at most 8 series each, and lists the
others (item 8, provisional).

**A camera preset** (`SHAPES.md`, answer 4, moved here by answer 20): `{preset_id, label, frame_id, position, target,
up}`, each required, its id once among the presets, a label in words, the id of a frame (`world` or one a run shown
declares; one it does not declare is no breach there), and three numbers each for the position, the target and the up.
Its position and its target are not one place (`0.5 * target[k] - 0.5 * position[k] == 0` for every k); its up is a
unit vector (its norm within 1e-9 of 1); and its up does not lie along its line of sight (the sine of the angle between
them at most 1e-9, worked as `SHAPES.md` writes it). Each failure drops the document.

**What a run cannot give** is no breach: runs differ, and a hint is looked up in each run shown. A track, a field, an
entity or a frame it does not declare; a track that is not one number for each part (a phase, or a quantity on
entities with no components); a member its quantity does not list, a series that names no member of a quantity that
lists them, or one of a quantity that lists none; a part its track does not record; a series on a population's track
that names no member of it; something worked out of what is neither a cumulative quantity nor an unwrapped angle
(`turns` of an angle alone), or of a track kept at its samples only; and a kind that cannot draw what it is given (a
line or a pair a category, a strip a number, a pair a track of several parts that names none). Of the four additions:
a volume of a field the run gives that it cannot take; an exchange's track that is not of kind `exchange`, or that
records nothing of the entity named (not among its `entity_ids`, nor a member of its population); trails of a part with
no place in the world recorded for a trail (a position track in the world, or a pose that moves its frame in the world;
for a member, its own pose, or its population's position track, else its pose track; none of it an illustration, as
the view's trails find one); and a part to open the card of that the run does not declare (every part a run declares
has one). The reader says each for that run (`ReplayPackage.hint`). The recorder, which holds every run, refuses each
where a run that records the track, gives the field or declares the part cannot give it, and each id that no run
declares.

**What a reader checks, and when.** The reader reads the document after the manifest and before any run's view
(`openPackage`, which keeps it as `presentation`), and holds its file and its meaning but for its hinted time.
`hint()` opens the run a hinted time is held against and the runs shown, holds the time once (every call shares the
one answer), and says for each run shown what it cannot give. The whole check (`checkPackage`) asks `hint()` before it
reads the runs, so it gives the note of a time outside its run as the tools' validator does, which holds the time once
every run's view is read. A package whose manifest names no document opens on the default opening ("The opening,
exactly").

## Parameters and comparisons

A package says how its runs relate (`docs/spatial_replay_v2/COMPARISONS.md`, with the lead's answers 13 to 18), in its
manifest, which a reader has before it opens any run. No capability is needed (answer 17): `parameters` and
`comparisons` are fields of every manifest, each possibly empty. A comparison is the producer's statement, and a
reader shows it as that.

**A parameter** (`parameters[]`): what a run may give a value for.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `parameter_id` | id | required | Once among the manifest's parameters. | `run.parameters` |
| `label` | words | required | Its name. | `run.parameters` |
| `unit` | words | required | The unit of its values, as a quantity's is. A parameter that any run or refused pick gives words, or `true` or `false`, for has the unit `"1"`, as a quantity with no dimension does (answer 14 named `""` and `"1"`; the lane's choice, confirmed by the lead on 10 December 2026: `"1"`, any other refused). | `run.parameters` |

A run's and a refused pick's `parameters` are keyed by declared parameters, each value a number, words, or `true` or
`false`. A number is finite: a number of JSON too large for a 64-bit number is `value.finite`, as answer 14 names it
(and so is such a number wherever a number of JSON is checked: "The codes"). The runs and refused picks of one case
give the same parameters, value for value (numbers as 64-bit numbers), and where a case has more than one, each gives
its `replicate`, a whole number from 0 (never `true` or `false`), once within its case.

**A comparison** (`comparisons[]`). It names cases, not runs: the runs of a case are its repeats, and a refused pick
has a case too, so a control or a point of a sweep that a check refused keeps its place.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `comparison_id` | id | required | Once among the manifest's comparisons. | `comparison.field` |
| `kind` | `control`, `sweep` or `models` | required | From the table of kinds (`comparison_kinds` in the registry). It gives its kind's fields and no other kind's. | `comparison.field` |
| `label`, `says` | words | required | Its name, and what it compares, in the producer's words. | `comparison.field` |
| `cases` | list of ids | required | At least two cases, each once, each the case of a run or of a refused pick. | `comparison.case` |
| `same_world` | `true` or `false` | optional; absent, `false` | The cases' `world` frames are one frame: only then may the runs be drawn in one space (answer 16). | `comparison.field` |
| `aligned_at` | `{event_kind, n}` | optional | The times that correspond are those of the *n*-th exact event of that kind (`<namespace>.<word>`) in each run, from 0; every run of every case has at least *n* + 1 of them. Absent: equal time from each run's own origin. | `comparison.field` |
| `pairs` | object | optional | Where what corresponds has different ids in different cases: `tracks` and `entities`, each a list of objects that give an id (for `entities`, an entity's id of the id form or a member's id, `<population>:<number>`, taken by its form) for each of at least two of its cases. Each run of such a case declares the track (or the entity, or the member's population) it is given; paired tracks are of one kind, and paired quantities of one unit, word for word, and one role. Absent: equal ids correspond. | `comparison.pair` |

| Kind | Its fields | What it says | Code |
| --- | --- | --- | --- |
| `control` | `control` (one of `cases`); `changes`, a list | One case is the control of the others, and each other case has at least one change. | `comparison.field`, `comparison.case`, `comparison.change` |
| `sweep` | `parameter_ids`, one or two parameters, each once | Each case is a point: each of its runs and refused picks gives a number for each parameter (`true` and `false` are none), each parameter is declared, and no two cases give the same point. | `comparison.field`, `comparison.sweep` |
| `models` | `same` (words) | The cases are models of one thing, and `same` says what they were given alike. | `comparison.field` |

**A change** (`changes[]` of a control): what was done to one case and not to its control.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `case_id` | id | required | One of `cases`, not the control. | `comparison.change` |
| `says` | words | required | The change, in words. | `comparison.change` |
| `parameter_id` | id | optional | A declared parameter that has different values in the case and in its control. | `comparison.change` |
| `event_ids` | list of ids | optional | Events of every run of the case, and of no run of the control. | `comparison.change` |
| `track_ids` | list of ids | optional | Tracks of every run of the case. | `comparison.change` |

**A case that is a refused pick alone** (answer 15) has no run: it gives its value of a change's parameter, and its
point on a sweep, in its pick's `parameters`. `event_ids`, `track_ids`, `aligned_at` and `pairs` are held across the
runs of a case that are not refused, and across those only: a refused arm of a control, or a refused point of a
sweep, has no events and no tracks, and their absence is no breach. Nor is a run whose view or array index cannot be
read held to them: its own problems are said. What is held from the manifest alone, a reader holds as it opens a
package; what needs a run's view, its events or its tracks, the whole check holds (`checkPackage`), as the tools'
validator does.

**The opening, exactly** (the lane's choice; confirmed by the lead on 10 December 2026, O2: the opening exactly as
this text has it; `src/spatial/comparisons.js`), read from the
manifest alone; a document of hints may open the package otherwise ("How a package is first shown"). A package opens
on its first comparison: of a control, the control and then the first of `cases` that is not the control; of a sweep
or of two models, the first two of its `cases`, each once and each a case of the package. Of a package with no
comparison, its first two runs. The run of a case is the first of its repeats in `runs`; a case with no run, a
refused pick alone, opens as refused and shows no run. The default opening run is the first arm's run, or the second
arm's where the first shows none; where neither shows a run there is none, and no run is open. Where the first
comparison cannot be read as one (it is no object, its kind is not of the table, it names fewer than two cases of the
package, or a control's `control` is not one of them), the package has a problem, and the reader opens it on no run:
the page says what could not be read and offers the runs to choose. It is never opened on two runs as if no
comparison were stated.

Invented numbers (the fixture `comparisons`, the worked example of `COMPARISONS.md`: as-set has two repeats, and the
sweep's third point, drag-quadrupled, is a refused pick alone; its runs' files and documents left out):

```json
{
 "parameters": [
  {"parameter_id": "drag", "label": "Drag on the part", "unit": "pN nm s"},
  {"parameter_id": "model", "label": "The model of the part", "unit": "1"},
  {"parameter_id": "setting_held", "label": "The drive's setting held all through", "unit": "1"}
 ],
 "runs": [
  {"run_id": "as-set-0", "case_id": "as-set", "replicate": 0, "label": "As set up, first repeat", "parameters": {"drag": 0.25, "model": "no inertia", "setting_held": false}},
  {"run_id": "as-set-1", "case_id": "as-set", "replicate": 1, "label": "As set up, second repeat", "parameters": {"drag": 0.25, "model": "no inertia", "setting_held": false}},
  {"run_id": "drag-doubled", "case_id": "drag-doubled", "label": "Twice the drag", "parameters": {"drag": 0.5, "model": "no inertia", "setting_held": false}},
  {"run_id": "setting-held", "case_id": "setting-held", "label": "The setting never changed", "parameters": {"drag": 0.25, "model": "no inertia", "setting_held": true}},
  {"run_id": "with-inertia", "case_id": "with-inertia", "label": "Another model: with inertia", "parameters": {"drag": 0.25, "model": "with inertia", "setting_held": false}}
 ],
 "comparisons": [
  {"comparison_id": "held-against-changed", "kind": "control", "label": "The setting held, and the setting changed",
   "says": "The same shaft and the same drag. In one case the drive's setting is changed half way through.",
   "cases": ["setting-held", "as-set"], "control": "setting-held", "same_world": true,
   "changes": [{"case_id": "as-set", "says": "At 0.5 s the drive's setting goes from 8 to -4 pN nm.",
     "parameter_id": "setting_held", "event_ids": ["setting-changed"], "track_ids": ["setting"]}]},
  {"comparison_id": "across-drag", "kind": "sweep", "label": "Across the drag", "says": "The same schedule at three values of the drag.",
   "cases": ["as-set", "drag-doubled", "drag-quadrupled"], "parameter_ids": ["drag"],
   "aligned_at": {"event_kind": "example.setting_changed", "n": 0}},
  {"comparison_id": "two-models", "kind": "models", "label": "With no inertia, and with inertia", "says": "Two models of one shaft.",
   "cases": ["as-set", "with-inertia"], "same": "The same drag and the same schedule of the drive's setting.",
   "pairs": {"tracks": [{"as-set": "speed", "with-inertia": "spin"}]}}
 ],
 "refused": [
  {"run_id": "drag-quadrupled", "case_id": "drag-quadrupled", "file": "refused/drag-quadrupled.json", "parameters": {"drag": 1.0, "model": "no inertia", "setting_held": false}}
 ]
}
```

Read from the manifest alone, it opens on `held-against-changed`: setting-held, beside as-set's first repeat. The
fixture's own document of hints (`presentation.json`, left out here) opens it instead on `two-models`, at 0.5 s on
the side `before`.

**One package.** A comparison across two packages of one `experiment.group` stays words only (answer 18), so that a
validator still reads one package.

## A run's view (`cells.run_view@3`)

One JSON object, at most 8 MiB, at the path its run's entry gives. Every section is required, even where it is
empty. A run whose array index cannot be read is checked no further than its view's sections, `time`,
`completion`, `coordinates`, capabilities and `detail`.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `format` | `cells.run_view@3` | required | A format of the first replay path is named as such, and so is one of an earlier revision (`cells.run_view@2`). | `view.format` |
| `schema_version` | `3.x.y` | required | | `manifest.version` |
| `run_id` | id | required | The id of the run whose entry names this view. | `view.run` |
| `time` | object | required | `start_s` and `end_s`, times with `start_s` not after `end_s`, and `origin` (words): the range the run was to cover, and what its zero is. | `view.field`, `view.time` |
| `completion` | object | required | `status`: `complete`, `partial` or `failed`; `valid_intervals`: a list of `{start_s, end_s}`, each in order and inside `time`. A complete run has exactly one, of the whole `time`, as the same numbers; a partial run at least one; a failed run any number, none included. A partial and a failed run give `reason`, in words: why there is no more. Every segment of the run lies inside one of its valid intervals (rule 25). | `view.field`, `view.completion`, `segment.outside` |
| `coordinates` | object | required | `handedness`: `right`; `length_unit`: `m`, `mm`, `um` or `nm`; `quaternion_order`: `xyzw`. | `view.field`, `view.coordinates` |
| `frames` | list | required | The frames (below). `world` is the root and is never declared. | `view.field` |
| `entities` | list | required | The entities (below). | `view.field` |
| `relationships` | list | required | The relationships (below). | `view.field` |
| `representations` | list | required | The shapes (below). | `view.field` |
| `domains` | list | required | Where a curve's points, a surface's vertices and faces, or a population's members lie (below); empty where the run has none of these. | `view.field` |
| `fields` | list | required | The fields, each epoch given by a rule or on a grid (below); empty where the run has none. | `view.field` |
| `streams` | list | required | The sampling schedules (below). | `view.field` |
| `tracks` | list | required | The recorded values (below). | `view.field` |
| `events` | list, or path | required | The events (below), or the path of the events file, from the view's folder. | `view.field`, `path.form` |
| `provenance` | object | required | Its `reference`, where it is a string, is the path of a JSON document from the view's folder (below). Its other fields are not read. | `view.field`, `path.form` |
| `unavailable` | list | required | What the run did not model or record. Its entries are not read. | `view.field` |
| `detail` | object | required | The three declarations of detail (below). | `view.field`, `detail.field`, `detail.applies`, `detail.physical` |
| `body_models` | list | optional | The body models ("Body models", below). A view that lists any requires `body_model@1`. | `body.model`, `capability.undeclared` |
| `required_capabilities` | list of capabilities | required | What a reader must have to play this run: every track's capability (a quantity's by its `association`), and each that what the view gives needs (rule 17): `sheet_geometry@1` for a domain of the kind `surface`; `shape_forms@1` for a shape of one of the six forms or one that gives `see_through`; `quantity_members@1` for a quantity that gives `members`; `junctions@1` for a relationship of a junction's kinds, a quantity that gives `directed`, a `segment` and a population that `joins` another; `populations@1` for a domain of the kind `population` and a track or a shape that gives `population_id`; `field_rule@1` for a field with an epoch that gives `rule`, and `field_grid@1` for one with an epoch that gives `grid`; `array_bricks@1` where an array of its index gives `bricks`; `body_model@1` where it lists a body model; `lifetimes@1` where an entity, or a member of a held population, is born or retired within the run; `events@1` where the run has an event; `raw_binary@1` where its index holds an array; and every capability the manifest requires. | `view.field`, `capability.form`, `capability.unknown`, `capability.undeclared`, `capability.scope` |
| `optional_capabilities` | list of capabilities | required | As the manifest's. | `view.field`, `capability.form`, `capability.optional` |
| `laws`, `constants`, `unstated` | any | optional | Not read by a validator. | |

Invented numbers (the fixture `many-turns`):

```json
{"time": {"origin": "The first sample of the invented schedule", "start_s": 0.0, "end_s": 1.171875},
 "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": 1.171875}]},
 "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": "xyzw"}}
```

### Frames (`frames[]`)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `frame_id` | id, not `world` | required | Once among the view's frames. | `frame.id` |
| `parent_frame_id` | id | required | A declared frame or `world`; the parents reach `world` with no cycle. | `frame.parent` |
| `static` | object | one of three | A static transform: `position` (three numbers, in the parent) and `orientation` (four numbers, a unit quaternion x, y, z, w, rule 7). | `frame.transform`, `view.field`, `unit.norm` |
| `pose_track_id` | id | one of three | The `rigid_pose` track that drives the frame. The track lists this frame in its `frame_ids` and gives its poses in this frame's parent (rule 18). A track of another kind is refused (a heading is never a full pose), and so is a population's pose, which drives no frame ("Populations"). | `frame.transform`, `frame.track` |
| `phase_attachment` | object | one of three | The frame is turned by a phase (below). | `frame.transform`, `frame.track` |
| `origin` | object | required | An origin (below). | `origin.kind` |

A frame has exactly one of `static`, `pose_track_id` and `phase_attachment`.

**`phase_attachment`**

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `track_id` | id | required | A declared `phase` track of exactly one entity. | `frame.track` |
| `axis_in_mount` | three numbers | required | A unit vector (rule 7): the axis of the turn in the mount's frame. | `view.field`, `unit.norm` |
| `mount` | object | required | A static transform, as `static`. | `view.field`, `unit.norm` |
| `rest` | object | required | A static transform, as `static`. | `view.field`, `unit.norm` |

Invented numbers (the fixture `many-turns`):

```json
{"frame_id": "shaft-frame", "parent_frame_id": "body-frame",
 "phase_attachment": {"track_id": "shaft-phase", "axis_in_mount": [0.0, 0.0, 1.0],
  "mount": {"position": [10.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]},
  "rest": {"position": [1.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}},
 "origin": {"kind": "illustrative", "says": "The mount and its axis are drawn for context: the direction drawn is a convention of the picture."}}
```

**An origin** (of a track, a frame, a shape, an event, an epoch's rule, a population's seams and a body model) is an
object whose `kind` is one of `simulated`, `reconstructed`, `prescribed`, `empirical`, `observed` and `illustrative`
(`origin.kind`). Its other fields (the fixtures write `provider_ref` and `says`) are not read. Every track, frame,
shape and event has one, and so does every rule of a field, and every population whose tables give seams
(`seam_origin`).

### Entities (`entities[]`)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `id` | entity id | required | Once among the view's entities: an id is never used again, even after its entity is retired. | `entity.id` |
| `label` | words | required | | `entity.field` |
| `type` | namespaced | required | What the entity is. A type in the namespace `cells` is one the engine registered (rule 12). | `entity.field`, `name.reserved` |
| `instance_kind` | `individual`, `aggregate` or `context` | required | | `entity.field` |
| `lifetime` | object | required | `birth_s` and `death_s`, each present, each a time or `null` (the run's start, the run's end); where both are numbers, `birth_s` is before `death_s`. The entity is alive over `[birth_s, death_s)` (rule 5). | `entity.field`, `capability.undeclared` |
| `frame_id` | id | optional | A declared frame or `world`. | `entity.field` |
| `taxon` | whole number | optional | An identifier of the NCBI Taxonomy for the organism the entity is of: a whole number from 1 to the whole-number limit, judged by its value (`83333.0` is 83333), never `true` or `false`, words or a number with a fraction part (held so on an entity, on a subject and on a body model alike, in both validators). No validator looks it up. The recorder takes an exact `int` alone (D487). | `entity.field`, `value.finite` |

Invented numbers (the fixture `many-turns`):

```json
{"id": "shaft-0", "label": "Shaft", "type": "example.shaft", "instance_kind": "individual", "lifetime": {"birth_s": null, "death_s": null}, "frame_id": "shaft-frame"}
```

### Relationships (`relationships[]`)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `kind` | words | required | What the relationship is. Any words: the kinds are not held to a list, but for the two of a junction (below). | `relationship.field`, `capability.undeclared`, `junction.ends` |
| `from`, `to` | entity id | required | Declared entities. | `relationship.field` |
| `intervals` | list of objects | required | When it holds: each `start_s` (a time) and `end_s` (a time after `start_s`, or `null` or absent: the run's end). | `relationship.field` |

**A junction** (`junctions@1`) is an entity that joins two others. It is the `from` of two relationships: one of the
kind `junction_from`, to its first end, and one of the kind `junction_to`, to its second, so that which end is which
is never in doubt and a signed quantity of it keeps its sign.

- A view with a relationship of either kind requires `junctions@1`, whatever else the relationship gives
  (`capability.undeclared`, said once for the view).
- An entity that is the `from` of a relationship of either kind has exactly one of each; their two `to` are two
  different entities, neither of them the junction itself; and their `intervals` are the same list: as many, in the
  same order, each with the same `start_s` and the same `end_s` as 64-bit numbers, an end of `null` or absent the
  same as another (`junction.ends`). A junction any of whose relationships of these kinds is not sound is said by
  that relationship's own code, and is held no further.
- A quantity may say how it is signed only where every entity of its track is such a `from` ("`quantity`", below).

Invented numbers (the fixture `junctions`: the junction between two cells of a sheet):

```json
[{"kind": "junction_from", "from": "j-0-1", "to": "cell-0", "intervals": [{"start_s": 0.0, "end_s": null}]},
 {"kind": "junction_to", "from": "j-0-1", "to": "cell-1", "intervals": [{"start_s": 0.0, "end_s": null}]}]
```

### Shapes (`representations[]`)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `representation_id` | id | required | Once among the view's shapes. | `representation.field` |
| `entity_id` | entity id | required, or `population_id` | A declared entity, or a member of a population by its id ("Populations"). | `representation.field` |
| `population_id` | id | in place of `entity_id` | A declared population: the shape is drawn once for each member alive ("Populations"). | `population.shape`, `capability.undeclared` |
| `pose_track_id` | id | on a shape of a population, in place of `position_track_id` | A `rigid_pose` track of the shape's population whose poses are in the shape's frame: each member's shape stands at that member's pose ("Populations"). On a shape of an entity it is not read. | `population.shape` |
| `frame_id` | id | required | A declared frame or `world`: the frame the shape's dimensions are in. | `representation.field` |
| `kind` | a shape kind | required | One of the shape kinds below, with that kind's fields. | `representation.field` |
| `origin` | object | required | An origin. | `origin.kind` |

<!-- shape kinds: written by tools/replay_schema.py; do not edit by hand -->
| Kind | Capability | Its fields, each required | What follows | `see_through` |
| --- | --- | --- | --- | --- |
| `sphere` | none | `radius` (a number above 0) |  | `true` or `false`, optional (`shape_forms@1`) |
| `capsule` | none | `axis` (three numbers, a unit vector, rule 7), `length` (a number above 0), `radius` (a number above 0) |  | `true` or `false`, optional (`shape_forms@1`) |
| `marker` | none | none | exactly one of `position` (three numbers) and `position_track_id` | never |
| `axes` | none | `length` (a number above 0) |  | never |
| `heading_glyph` | none | `length` (a number above 0), `radius` (a number above 0), `direction_track_id` | exactly one of `position` (three numbers) and `position_track_id` | never |
| `polyline` | none | `curve_track_id` |  | never |
| `tube` | none | `radius` (a number above 0), `curve_track_id` |  | `true` or `false`, optional (`shape_forms@1`) |
| `surface` | none | `domain_id` |  | `true` or `false`, optional (`shape_forms@1`) |
| `ellipsoid` | `shape_forms@1` | `radii` (three numbers, each above 0) |  | `true` or `false`, optional (`shape_forms@1`) |
| `cylinder` | `shape_forms@1` | `axis` (three numbers, a unit vector, rule 7), `length` (a number above 0), `radius` (a number above 0) |  | `true` or `false`, optional (`shape_forms@1`) |
| `ring` | `shape_forms@1` | `axis` (three numbers, a unit vector, rule 7), `radius` (a number above 0), `tube_radius` (a number above 0) | its tube_radius less than its radius | `true` or `false`, optional (`shape_forms@1`) |
| `cone` | `shape_forms@1` | `axis` (three numbers, a unit vector, rule 7), `length` (a number above 0), `radius` (a number above 0) |  | `true` or `false`, optional (`shape_forms@1`) |
| `box` | `shape_forms@1` | `size` (three numbers, each above 0) |  | `true` or `false`, optional (`shape_forms@1`) |
| `helix` | `shape_forms@1` | `axis` (three numbers, a unit vector, rule 7), `radius` (a number above 0), `pitch` (a number above 0), `length` (a number above 0), `tube_radius` (a number above 0), `hand` (right or left), `start` (three numbers, a unit vector, rule 7) | its tube_radius less than its radius, and its start at a right angle to its axis within rule 7's bound | `true` or `false`, optional (`shape_forms@1`) |
| `segment` | `junctions@1` | `ends` (two places, each three numbers) | its two ends not one place; no `position` | never |
<!-- end of shape kinds -->

Each `radius` and `length` is a number above 0. A `position_track_id` names a declared `position` track, and a
`direction_track_id` a declared `direction` track, that records the shape's entity and is expressed in the shape's
frame. A `curve_track_id` names a declared `curve` track whose one entity is the shape's, in a domain whose frame is
the shape's frame. Any other kind of shape but a `segment` may give a `position`, three numbers in its frame, where it stands in place of the frame's origin (`representation.field`).

**The six forms** (`shape_forms@1`): `ellipsoid`, `cylinder`, `ring`, `cone`, `box` and `helix`. A view with a
shape of one of these kinds requires `shape_forms@1` (`capability.undeclared`). Each is given by its dimensions in
its shape's frame and is centred on the shape's position, as a capsule is.

- An `ellipsoid`'s `radii` and a `box`'s `size` are three numbers, each above 0, along the frame's x, y and z.
- A `cylinder` has flat ends; a disc is a short one. A `cone`'s `axis` runs from its base to its tip, its `radius` is
  its base's, its base is half its `length` behind the position and its tip half ahead.
- A `ring` lies in the plane across its `axis`; its `radius` is to the middle of its tube, and its `tube_radius` is
  less than its `radius`, as 64-bit numbers.
- A `helix` runs along its `axis` from half its `length` behind the position to half ahead, at its `radius` from the
  axis, rising by its `pitch` each turn, drawn as a tube of its `tube_radius`, which is less than its `radius`. Its
  `hand` is `right` or `left`: a right-handed helix turns as a right-handed screw going along its axis. Its `start`,
  a unit vector, is the way from the axis to the helix at its low end, so that every reader draws it the same way
  round. **`start` is at a right angle to `axis`:** the dot product of the two unit vectors is at most `1e-9` in
  size, the bound rule 7 gives a unit vector's norm in JSON. The products are added one term at a time (x, then y,
  then z), in both validators. It is held only where both are unit vectors, which rule 7 says of each first.
- Every `axis` and `start` is a unit vector (rule 7, `unit.norm`). A dimension of the wrong type or missing, and a
  rule across dimensions that does not hold, is `representation.field`.

A helix is a declared form, not a recorded curve: it names no track, and no quantity lies along it.

**`see_through`** (`shape_forms@1`). A shape that has an inside (the table's last column) may say `see_through`,
`true` or `false`: whether it is drawn so that what lies inside it can be seen. It changes the drawing only; what is
inside what is said by a relationship. A view with a shape that gives the field at all, whatever it gives, requires
`shape_forms@1` (`capability.undeclared`); a value that is not `true` or `false`, and the field on a shape with no
inside, is `representation.field`.

**A `surface`** draws a surface: its `domain_id` names a declared domain of the kind `surface`, of the shape's
entity, in the shape's frame (`representation.field`). It needs no capability of its own: its domain does.

**A `segment`** (`junctions@1`) is a straight line between its two `ends`, two places of three numbers each in its
frame, which are not one place: they differ in some coordinate as 64-bit numbers (`+0` and `-0` are one number). It
has no `position`. It is the seam of a junction whose two ends share no edge of a surface; its entity is not held to
be a junction. A view with a segment requires `junctions@1` (`capability.undeclared`).

Invented numbers (the fixture `many-turns`):

```json
{"representation_id": "shaft-shape", "entity_id": "shaft-0", "frame_id": "shaft-frame", "kind": "capsule", "axis": [0.0, 0.0, 1.0], "length": 6.0, "radius": 0.5, "origin": {"kind": "illustrative", "says": "Drawn for context. No state of a model is behind it."}}
```

Invented numbers (the fixture `forms`: a body seen through, and a helix on a frame that a recorded angle turns; and
the fixture `junctions`: the seam of a junction whose two cells share no edge):

```json
{"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "body-frame", "kind": "ellipsoid", "radii": [6.0, 4.0, 3.0], "see_through": true, "origin": {"kind": "illustrative", "says": "Drawn for context. No state of a model is behind it."}}
```

```json
{"representation_id": "filament-shape", "entity_id": "filament-0", "frame_id": "wheel-frame", "kind": "helix", "axis": [0.0, 0.0, 1.0], "radius": 0.5, "pitch": 1.0, "length": 4.0, "tube_radius": 0.125, "hand": "right", "start": [1.0, 0.0, 0.0], "position": [2.0, 0.0, 2.0], "origin": {"kind": "illustrative", "says": "Drawn for context. No state of a model is behind it."}}
```

```json
{"representation_id": "j-0-3-seam", "entity_id": "j-0-3", "frame_id": "world", "kind": "segment", "ends": [[1.0, 1.0, 0.5], [3.0, 3.0, 0.5]], "origin": {"kind": "illustrative", "says": "Drawn for context. No state of a model is behind it."}}
```

### Domains (`domains[]`) and their epochs

A domain says where the elements lie that a track's values are on: a curve's points (`material_curve`), a surface's
vertices and faces (`surface`), or the members of a population (`population`, "Populations", below). These are the
kinds the validators read.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `domain_id` | id | required | Once among the view's domains. | `domain.field` |
| `kind` | `material_curve`, `surface` or `population` | required | A view with a domain of the kind `surface` requires `sheet_geometry@1`, and one of the kind `population` `populations@1`. | `domain.field`, `capability.undeclared` |
| `entity_id` | entity id | required | A declared entity: the curve's, or the one the surface belongs to (a body, or a sheet as a whole), or the population as a whole. | `domain.field` |
| `frame_id` | id | required, but on a `population` | A declared frame or `world`: the frame of the curve's points, or of the surface's vertices. A population has no frame of its own, and on one the key is not read: each of its tracks states its frame. | `domain.field` |
| `flat` | `true` or `false` | optional, on a `surface` | `true`: every vertex of the surface has one height (below). On a `material_curve` or a `population` it is not read. | `domain.field`, `surface.vertices` |
| `epochs` | list of objects | required | The topology epochs, at least one, in time order: each begins where the one before ends, as the same number; only the last may end at `null` (the run's end); none starts before the run's `start_s` and none ends after its `end_s` (an epoch that ends at `null` and is the only one is not held to start before the run's end). | `domain.field` |

**An epoch** (`epochs[]`): `epoch_id` (id, once in its domain), `start_s` (a time), `end_s` (a time after `start_s`,
or `null`; the key is present), and what its kind counts. Within one epoch the number of the domain's elements and
what they mean stay fixed. Each breach is `domain.field`.

- **Of a `material_curve`:** `point_count` (a whole number of at least 2).
- **Of a `surface`:** `vertex_count` (a whole number of at least 3), `face_count` (a whole number of at least 1), and
  `arrays`, an object that names the epoch's static arrays (below). A count that is whole by its value is that number
  (`24.0` is 24).

Invented numbers (the fixture `curve`):

```json
{"domain_id": "curve-0-domain", "kind": "material_curve", "entity_id": "curve-0", "frame_id": "world",
 "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "point_count": 5}, {"epoch_id": "e1", "start_s": 0.5, "end_s": null, "point_count": 9}]}
```

**A surface's epoch** (`sheet_geometry@1`) is a set of polygons that share vertices: a sheet of cells, or the surface
of one body.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `vertex_count`, `face_count` | whole numbers | required | At least 3 vertices and at least 1 face. | `domain.field` |
| `arrays` | object | required | `face_offsets` and `face_vertices`, each an array id, always; `vertices`, an array id, where the surface does not move in this epoch. | `domain.field`, `surface.faces`, `surface.vertices`, `array.shared` |
| `vertex_ids` | list of words | optional | One id for each vertex, each once. Absent, a vertex is known by its place. | `domain.field` |
| `face_ids` | list of words | optional | One id for each face, each once. Absent, a face is known by its place. | `domain.field` |
| `face_entity_ids` | list of entity ids | optional | Where the faces are entities, as the cells of a sheet are: one declared entity for each face, each once, in the faces' order, each alive throughout the epoch, `[start_s, end_s)` (the last epoch's: to the run's end). | `surface.entities` |
| `face_population` | object | optional, never beside `face_entity_ids` | A large sheet's: `{domain_id, epoch_id}`, face *f* the member of row *f* of that epoch's table ("A large sheet", below). | `surface.entities` |

- **What joins what.** Face *f*'s vertices are `face_vertices` from `face_offsets[f]` up to `face_offsets[f + 1]`,
  each the place of a vertex among the epoch's. `face_offsets` is a static `uint32` array over `["face_bound"]` with
  `face_count + 1` rows, and `face_vertices` a static `uint32` array over `["face_vertex"]`; neither axis is mapped.
  Held by reading them, in this order: the offsets start at 0, go up by at least three for each face and end at the
  length of `face_vertices`; the epoch has no more vertices than `face_vertices` has places; each face's vertices
  are the epoch's own, none twice in one face; and every vertex is on a face (`surface.faces`). So no count stands
  that the data read does not back. Which way round a face's vertices go is not held.
- **Its vertices, exactly one way** (`surface.vertices`). Where the surface does not move in the epoch: `vertices`,
  a static `float64` array over `["vertex", "xyz"]` with `vertex_count` rows, its `xyz` axis mapped to
  `["x", "y", "z"]`, in the surface's frame. Where it moves: the entries of one track of the kind `surface` that
  name the epoch ("Tracks", below). An epoch with both, with neither, or with two such tracks is refused.
- **A static array is one chunk,** has no time bounds, and is named by nothing else (`surface.faces` or
  `surface.vertices` for its form, `chunk.time`, `array.shared`).
- **A face's id keeps its meaning.** Where two epochs of one surface both list `face_ids` and `face_entity_ids`, a
  face id that stands in both names the same entity in both (`surface.entities`). What is new has an id of its own.
- **A flat surface.** Where the domain says `flat: true`, the z of every vertex of every epoch's static array, and of
  every unmasked vertex of every row of the track that moves it, is one 64-bit number in the surface's frame (`+0`
  and `-0` are one) (`surface.vertices`). `flat: false`, or no `flat`, holds nothing.

Invented numbers (the fixture `junctions`: a flat sheet of four cells, each face an entity):

```json
{"domain_id": "sheet-0-surface", "kind": "surface", "entity_id": "sheet-0", "frame_id": "world", "flat": true,
 "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": null, "vertex_count": 9, "face_count": 4,
   "face_ids": ["f0", "f1", "f2", "f3"], "face_entity_ids": ["cell-0", "cell-1", "cell-2", "cell-3"],
   "arrays": {"face_offsets": "e0-face-offsets", "face_vertices": "e0-face-vertices", "vertices": "e0-vertices"}}]}
```

A division, a death, an exchange of neighbours or a new mesh is a new epoch, with new arrays and new ids for what is
new; nothing is interpolated across the change. A lifetime says when a cell is there and an event what happened, as
for any entity.

### Populations (`domains[]`, kind `population`)

Many like bodies, declared once (`docs/spatial_replay_v2/POPULATIONS.md`, with the lead's answers 7 to 9 and 12): a
domain of the kind `population`, whose epochs each give a table of its members as typed arrays. A member is an entity
on the `entity` axis of its population's tracks, and is not declared one by one: its id is derived from its table. A
run with a domain of this kind, or a track or a shape that names a population, requires `populations@1`
(`capability.undeclared`); one where a member is born or retired within the run requires `lifetimes@1` too (held where
the population is held).

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `domain_id` | id | required | The population's id, and the first part of every member's id. The id form has no colon. | `domain.field` |
| `kind` | `population` | required | | `domain.field` |
| `entity_id` | entity id | required | A declared entity of the instance kind `context`: the population as a whole. Never a member. | `domain.field` |
| `of` | object | required | What each member is: `type`, written `<namespace>.<word>` (a name of the engine's own only where it has registered it, as an entity's type: `name.reserved`), and `label`, words. A member is shown as the label and its number, "Body 17". | `domain.field`, `name.reserved` |
| `epochs` | list of objects | required | Held as any domain's (above). Each gives `member_count`, a whole number from 1 to 524,288 (2<sup>19</sup>, provisional: answer 12), and `arrays`, the epoch's table. | `domain.field` |
| `joins` | id | optional | A population of junctions: the population, another the view declares, whose members its junctions join ("A large sheet", below). It needs `junctions@1`. | `population.table`, `capability.undeclared` |
| `from_entity_id`, `to_entity_id` | entity id | optional, only with `joins` | One declared entity, not a member, that is the first end, or the second, of every junction of the population, in place of that end's column. The names are the lane's choice (answer 10), confirmed by the lead on 10 December 2026. | `population.table` |
| `seam_origin` | object | required where an epoch's table gives `seam`, and only there | The origin of the seams' places, an origin as a shape's is. | `population.table`, `origin.kind` |

**An epoch's table** (`arrays`): static arrays, each one chunk with `member_count` rows, no time bounds, no least and
most, and named by nothing else. Each is over `["entity"]`, its axis not mapped, but `seam`, which is over
`["entity", "end", "xyz"]` with two places of three numbers after its rows, its `end` axis not mapped and its `xyz`
axis mapped to `["x", "y", "z"]` (`population.table` for its form, `chunk.time`, `chunk.range`, `array.shared`). A
place along the axis is a row of the table, in its order, and the same place along every array of the epoch's
tracks.

| Array | dtype | Required | What it holds |
| --- | --- | --- | --- |
| `numbers` | `uint32` | required | Each member's number, strictly increasing. A number stands for one member for the whole run. |
| `birth_s`, with `born` | `float64`, `uint8` | optional, together | When each member was born; `born` 0 for one there at the run's start, whose `birth_s` is not used (it is still a finite number, as every array's value is). |
| `death_s`, with `retired` | `float64`, `uint8` | optional, together | When each was retired; `retired` 0 for one there at the run's end, whose `death_s` is not used (still finite). A member is alive over `[birth_s, death_s)`. |
| `parent`, with `has_parent` | `uint32`, `uint8` | optional, together | The number of the member each descends from; `has_parent` 0 for none. |
| `from`, `to` | `uint32`, `uint32` | each, in a population that joins, unless its end is a constant | Each junction's first end and second: numbers of the population it joins. |
| `seam`, with `has_seam` | `float64` over `[entity, end, xyz]` (two places of three numbers after its rows), `uint8` | optional, together, in a population that joins | A junction's seam, from one place to another, where its two ends share no edge; `has_seam` 0 where it has none, whose places are not used (they are still finite numbers). Its places are in the frame of the surface whose faces are the members of the population it joins (the surface's own frame), with the origin `seam_origin` states. |

Held of each table, in this order, each `population.table`: the columns it gives (`numbers`, each other with its
pair, the four of a junction only in a population that joins, no other), each of its form; every value of a `float64`
column finite, whatever its flag (`value.finite`, said as the column is read, and the table is held no further); its
numbers increase strictly; each flag is 0 or 1; a member both born and retired within the run is born strictly before
its death; a member's parent is not its own number; where both ends are columns, a junction's two ends are different
numbers; a seam whose `has_seam` is 1 does not have its two places at one place; and every member is alive at some
time in its epoch, `[start_s, end_s)` (a last epoch that ends at `null` holds the run's end too). Then across the
epochs, each `population.table`: a member that stands in two epochs' tables has the same birth, death and parent in
both, and, of a junction given by its columns, the same two ends; a member is listed in the table of every epoch it is
alive at some time in; and every parent is a number of some epoch's table. A population all of whose tables are read
and sound is **held**; only a held population gives its members' lives and numbers to the checks below.

**A member's id** is `<domain_id>:<number>`: the population's id, a colon, and the member's number written one way,
the decimal digits of its `uint32` value with no sign and no leading zero but the number zero's own (`bodies:17`,
never `bodies:017` or `bodies:+17`); more digits than a `uint32` has (ten) are no member's number, and are not read as
one (the lead's review, 10 December 2026). It is taken wherever an entity's id is: a track's `entity_ids`, a shape's
`entity_id`, a curve's or a surface's `entity_id`, a field's `entity_id`, a relationship's `from` and `to`, an event's
`entity_ids`, what a declaration of detail applies to, and the entities a comparison pairs. Held (`entity.id`): no
declared entity has an id of a member's form for a population the view declares; and an id of that form, wherever an
entity's is taken, writes its number the one way and, where its population is held, names a number that stands in
one of its tables. A comparison's pair takes a member's id by its form (`comparison.pair`), and its number is not held
there. A population's own entity, and a surface's `face_entity_ids`, are declared entities and take no member's id.

**A track of a population** gives `population_id` in place of `entity_ids`: exactly one of the two
(`population.track`).

- Its kind is `position`, `direction`, `rigid_pose`, `phase`, `quantity` on its entities, or `exchange` ("An exchange
  between bodies and a field", below): never a quantity on a domain's elements, a curve's or a surface's kinds, or a
  `field`.
- Each entry names its epoch of the population in `topology_epoch` (an exchange's, in `population_epoch`, its
  `topology_epoch` being its field's grid epoch), lies inside it, and has arrays with `member_count` places along
  `entity`, in the table's order. Its mask is over `[sample, entity]`.
- A `rigid_pose` gives `parent_frame_id`, the frame its poses are in, and no `frame_ids`: a population's pose drives no
  frame, and nothing is parented to a member's pose. A frame whose `pose_track_id` names such a track is refused
  (`frame.track`). This is rule 18's one exception (answer 9).
- A member outside its life has no state (rule 5): a sample of a population's track that is unmasked for a member
  outside its life, as its table gives it, is `lifetime.sample`.

**A shape of a population** gives `population_id` in place of `entity_id`, exactly one of the two, and is drawn once
for each member alive, with one set of dimensions for all (`population.shape`). Its kind is `marker`, `sphere`,
`capsule`, `heading_glyph`, or one of the six forms of `shape_forms@1`. It is placed by exactly one track of its
population in its frame, `position_track_id` (a `position`) or `pose_track_id` (a `rigid_pose`), never by a static
`position`. A `heading_glyph` follows a `direction_track_id`, a `direction` of the population in its frame; a form
that has an `axis` may. Its id, its frame, its kind's dimensions and `see_through` are held as any shape's
(`representation.field`); then how it is placed (`population.shape`); then its unit vectors (`unit.norm`), its
kind's rule across its dimensions (`representation.field`) and its origin (`origin.kind`). A `direction_track_id` on a
kind that has no `axis`, other than `heading_glyph`, is refused (`population.shape`).

**The followed few** are members named by their ids, as any entity: a pose track of their own that drives a frame
each, a shape on that frame, a quantity of their own. Nothing new is held of them.

**A large sheet** (`POPULATIONS.md`, "A large sheet", with the lead's answer 10, and answer 11 on
`SURFACES.md`): its cells are a population, and its junctions another that joins it. Declaring each cell and junction in
JSON (`face_entity_ids`, a junction's two relationships) stays for a small sheet: both forms pass, and a surface's epoch
gives its faces' entities one way at most.

- **Its faces.** A surface's epoch may give `face_population: {domain_id, epoch_id}` in place of `face_entity_ids`: face
  *f* is the member of row *f* of that epoch's table. Held (`surface.entities`): an object of those two ids and nothing
  more, never beside `face_entity_ids`; a population the view declares and one of its epochs; that epoch's
  `member_count` equal to the surface epoch's `face_count`, and its time holding the surface epoch's (the lead's check);
  each of its members alive throughout the surface's epoch, as a face's declared entity is (the lane's choice;
  confirmed by the lead on 10 December 2026); and a face
  id that two epochs both list names the same entity, a member where an epoch names a population.
- **Its junctions.** A population that says `joins` is of junctions between members of the population it names, another
  that the view declares. Each end of every junction is given exactly one way: by its column (`from`, `to`) in every
  epoch's table, or by one declared entity named once on the domain (`from_entity_id`, `to_entity_id`), never both and
  never neither. Held (`population.table`): a population that joins none gives none of these columns or fields; an end's
  number stands in a table of the population it joins; where both ends are columns, a row's two are different numbers
  (the lead's check); a seam's two places are not one place, compared as numbers; a junction that stands in two epochs
  has the same two ends in both. A population that joins another needs `junctions@1` (`capability.undeclared`), as a
  junction's relationships do.
- **Its seams.** A seam's places are in the frame of the surface whose faces are the members of the population its
  junctions join: the surface's own frame. Held (`population.table`): a population whose tables give `seam` states
  `seam_origin`, an origin (`origin.kind` for its form), and one whose tables give none states none, nor does a
  population that joins none; and some surface's epoch names the population it joins for its faces
  (`face_population`). The last is held once every surface's faces are held, whatever the order of the view's
  domains, and only where the population joined is sound and every surface's `face_population` is held: a wrong one
  is said of its surface, one fault, one code. Which population's tables are read decides what is held of them: an
  end against the population it joins only where both are held.
- **A quantity of junctions** lies on the junctions' rows: a track of the population that joins, which may say
  `directed` as a quantity of declared junctions may; a member of such a population is a junction where an entity's id
  is taken. A track of a population that joins none may not say it (`quantity.field`).
- **In any order.** A surface may be listed before the population its faces are, and a population of junctions before
  the one it joins: both validators hold them once every domain is read.

**Summaries** (`POPULATIONS.md`, "Summaries", with the lead's answer 11): a quantity of a
population's own entity whose `quantity` gives `summary`, what it summarises. It is read as the quantity it is.

| Field of `summary` | Type | Required | What it means |
| --- | --- | --- | --- |
| `population_id` | id | required | A population the view declares; the track is a quantity of that population's own entity alone, on its entities. |
| `statistic` | a statistic of the name table | required | `count`, `sum`, `mean`, `least`, `most`, `quantile` or `distribution` (`summary_statistics`). |
| `of_track_id` | id | all but a `count` | A quantity track of the population, one number for each member (no components, no members, no category): what the statistic is of. A count names none. |
| `q` | number | a `quantile`'s alone | From 0 to 1. |
| `where` | object | optional | The members it is over: `{"kind": "box", "frame_id", "low", "high"}`, those in a box of a frame the view declares (or world), its low below its high in each part; or `{"kind": "category", "track_id", "value"}`, those in one category of a categorical quantity of the population, a number its categories name. Each with its kind's fields and nothing more. |

- **A distribution's bins** are its quantity's members (`quantity_members@1`), each giving `low` and `high`, two numbers:
  the bin `[low, high)`, half open (answer 11), each low below its high, in order and not overlapping (no low below the
  high of the bin before it). A member that gives a bin's edge on a quantity that is no distribution is refused, so that
  no edge is passed over in silence (the lane's choice; confirmed by the lead on 10 December 2026). Any other
  statistic is one number.
- **Held** (`quantity.summary`): the declaration, as above. A number of a summary that is not finite (a `q`, a box's
  corner, a bin's edge) is `value.finite`, and nothing more is said of it.
- **Not held: the numbers.** A recorded summary is the run's statement (answer 11; "What the validators would hold"):
  neither validator works a count, a mean or a bin out again from the members' rows, though both may be in the package,
  and a summary whose numbers are not what its members give passes both. Its values are held as any quantity's: finite,
  masked where missing, each chunk's least and most. What working them out again would cost is in `POPULATIONS.md`
  ("Built").

Invented numbers (the fixture `populations`: eight bodies over two epochs, one of which divides at 0.5 s into two
new members, 13 and 15, whose parent is member 6):

```json
{"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies", "of": {"type": "example.body", "label": "Body"},
 "epochs": [{"epoch_id": "p0", "start_s": 0.0, "end_s": 0.5, "member_count": 6,
   "arrays": {"numbers": "bodies-p0-numbers", "birth_s": "bodies-p0-birth_s", "born": "bodies-p0-born", "death_s": "bodies-p0-death_s", "retired": "bodies-p0-retired", "parent": "bodies-p0-parent", "has_parent": "bodies-p0-has_parent"}},
  {"epoch_id": "p1", "start_s": 0.5, "end_s": null, "member_count": 8,
   "arrays": {"numbers": "bodies-p1-numbers", "birth_s": "bodies-p1-birth_s", "born": "bodies-p1-born", "death_s": "bodies-p1-death_s", "retired": "bodies-p1-retired", "parent": "bodies-p1-parent", "has_parent": "bodies-p1-has_parent"}}]}
```

Its first entry of a track of the population, and the one shape drawn for every member:

```json
{"segment_id": "s0", "topology_epoch": "p0", "arrays": {"value": "places-s0", "validity": "places-valid-s0"}, "interpolation": {"value": "linear", "max_gap_s": 0.125, "basis": "Invented: each body moves at a constant velocity between samples"}}
```

```json
{"representation_id": "body-arrows", "population_id": "bodies", "frame_id": "world", "kind": "heading_glyph",
 "length": 3.0, "radius": 0.5, "position_track_id": "places", "direction_track_id": "headings",
 "origin": {"kind": "illustrative", "says": "Drawn for the picture: each body's place and heading are recorded, and the arrow's size is the picture's."}}
```

The track that entry is of gives `"population_id": "bodies"` and no `entity_ids`, with its `frame_id`, its stream and
its origin as any position track.

### Fields given by a rule (`fields[]`)

A field is a quantity in space: a level of a medium, known at every place of its region and not only where an entity is
(`docs/spatial_replay_v2/FIELDS.md`, with the lead's answers 1 to 3). In each epoch its values are given one way: by a
rule, a few numbers, exact at any place (this section), or on a grid ("Fields given on a grid", below). A run with an
epoch that gives the key `rule` requires `field_rule@1` (`capability.undeclared`), whatever it gives.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `field_id` | id | required | Once among the view's fields. | `field.field` |
| `label` | words | required | Its name in the view. | `field.field` |
| `entity_id` | entity id | required | A declared entity: the medium the field is of. | `field.field` |
| `frame_id` | id | required | A declared frame, or `world`. A place of the field is in it, and a field in a frame that moves goes with it. | `field.field` |
| `quantity` | object | required | A quantity's object, held by the code that holds a quantity track's (`meaning`, `unit`, `role`, ...): one number at a place, in its unit. It gives no `components` (a vector field is `field_vector@1`'s, not designed, refused by that name), no `directed`, no `sampled_from`, no `summary`, and its role is not `categorical`; it lists `members` only where every epoch gives a grid ("Fields given on a grid"). | `quantity.field`, `field.field` |
| `epochs` | list | required | At least one, held as a domain's epochs are: each `{epoch_id, start_s, end_s}` with an id of its own, in time order inside the run with no gap and no overlap, a null `end_s` the run's end and the last's only. Each gives exactly one of `rule` and `grid` ("Fields given on a grid", below). | `field.epoch` |

**A rule** (an epoch's `rule`) is an object of `form`, the form's fields, `region` and `origin`. Lengths are in the run's
length unit, values in the quantity's unit. It gives its own form's fields and no other form's (`field.rule`).

| `form` | Its fields | The value at a place *p* of the field's frame |
| --- | --- | --- |
| `uniform` | `value` (a number) | `value` |
| `gradient` | `value` (a number), `at` (three numbers), `gradient` (three numbers, the unit over a length) | `(((value + gx*(px-ax)) + gy*(py-ay)) + gz*(pz-az))` |
| `step` | `below`, `above` (numbers), `at` (three numbers), `normal` (three numbers, a unit vector, rule 7) | `above` where `((nx*(px-ax) + ny*(py-ay)) + nz*(pz-az)) >= 0.0`; else `below` |

- **The arithmetic is stated** (answer 3). Each form is worked out in scalar 64-bit numbers, one operation at a time,
  strictly from the left as the brackets show: each difference, product and sum rounded on its own, no product and
  sum fused into one operation. A step's sum is compared with `>= 0.0`: a sum of `-0.0` is not below zero, and gives
  `above`. The engine's `field_value` (`src/cells/records/spatial_replay_contract.py`) and the reader's `valueAt`
  (`src/spatial/fields.js`) give the same 64 bits, which a test holds as bits.
- **Every number is finite**: a number of JSON that is not finite is `value.finite`, and nothing more is held of it.
  A `normal` whose norm is further from 1 than the bound of rule 7 is `unit.norm`.
- **`region`** is `{"kind": "everywhere"}` or `{"kind": "box", "low": [x, y, z], "high": [x, y, z]}`, `low` below
  `high` in every part, and gives no field of the other kind (`field.rule`). A box is closed: a place on its faces is
  in it. Outside its region a field has no value.
- **`origin`** is an origin, as a track's (`origin.kind`): a stated rule is usually `prescribed`.
- **In time.** At a time where one epoch ends and the next begins, the later epoch's rule holds; the limit from the
  left is the earlier's. Outside every epoch a field has no value.

**A quantity sampled from a field.** A quantity of an entity may say `sampled_from: {"field_id": ...}`: its values
are the field's value at the entity's place, as the run had it. It names a declared field of the same `unit`, word for
word, and is one number on each of its track's entities: not a category, a vector or a quantity of members
(`field.field`). It needs no capability. Whether its values are the field's is held by neither validator.

Invented numbers (the fixture `field-rule`, its run `rising`):

```json
{"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world",
 "quantity": {"meaning": "The level of the medium", "unit": "1", "role": "state"},
 "epochs": [
  {"epoch_id": "gradient", "start_s": 0.0, "end_s": 0.5,
   "rule": {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0], "gradient": [0.03125, 0.0, 0.0],
    "region": {"kind": "box", "low": [-64.0, -64.0, -16.0], "high": [64.0, 64.0, 16.0]},
    "origin": {"kind": "prescribed", "provider_ref": "fixture", "says": "Invented numbers, written as a stated setting would be."}}},
  {"epoch_id": "step", "start_s": 0.5, "end_s": null,
   "rule": {"form": "step", "below": 1.0, "above": 3.0, "at": [0.0, 0.0, 0.0], "normal": [0.6, -0.8, 0.0],
    "region": {"kind": "everywhere"},
    "origin": {"kind": "prescribed", "provider_ref": "fixture", "says": "Invented numbers, written as a stated setting would be."}}}]}
```

### Fields given on a grid (`fields[]`, and `tracks[]` of kind `field`)

(`docs/spatial_replay_v2/FIELDS.md`, "An epoch given on a grid", "The samples" and "Storage", with the lead's answers
1, 4 and 6.) An epoch of a field may give its values on a grid in place of a rule: `grid`, exactly one of the two
(`field.epoch`). A run requires `field_grid@1` wherever an epoch gives the key `grid`, or a track is of the kind
`field`, whatever it gives (`capability.undeclared`).

- **`grid`** is an object of these keys and no other (`field.grid`): `shape`, three whole numbers of at least 1, the
  values along x, y and z, fewer than 2<sup>32</sup> in all; `low`, three numbers, the corner of the first cell or the
  first node; `spacing`, three numbers above 0; `values_at`, `cell` or `node`; `between`, on nodes only and required
  there, `sample_only` (known at the nodes alone) or `linear` (straight between nodes, with `basis` in words, which no
  other grid gives); and `arrays`, optional, whose one key may be `present`: an array's id written in the id form (an
  array's id is held to no form elsewhere). A number of JSON that is not finite is `value.finite`, and nothing more of
  it is held.
- **`present`** is a static `uint8` array over `["z", "y", "x"]` of the grid's cells `[nz, ny, nx]`, with no map and
  no time bounds, in one chunk or cut into bricks (the one static array that may be: answer 1), holding 0 and 1: 1
  where the medium is (`field.grid`). Absent, the medium is everywhere on the grid.
- **A field's quantity** gives no `components`: a vector field is `field_vector@1`'s, proposed and not designed, and
  is refused by that name (`field.field`). It may list `members` where every epoch of the field gives a grid: a rule
  gives one number at a place (`field.field`).
- **A track of kind `field`** carries a field's samples: `field_id`, a declared field (`track.field`), and no other
  track of the same field (`track.field`: a field's samples are on one track); `entity_ids`, the field's one entity
  and nothing else (`track.field`); never `population_id` (`population.track`). Each entry names in `topology_epoch` an
  epoch of its field that gives a grid, and its segment lies inside that epoch (`track.epoch`). Its arrays (the table
  of track kinds), none of whose axes is mapped: `value`, float64 or float32, over `["sample", "z", "y", "x"]`, and
  `"member"` last where its field lists members, of the grid's cells and members (`track.array`); `validity`, uint8
  over `["sample", "z", "y", "x"]`.
  A value is read where its mask and the grid's `present` are both 1. Its policies are a quantity's: `linear`, `hold`,
  `sample_only`. Its rows are samples of its entity, the medium, where any value of them is read (`lifetime.sample`).
- **Each chunk's least and most** of a field's values, and of each level's, are over the values read, as "Each chunk's
  least and most" below has them (`chunk.range`).
- **Levels** are the packager's (answer 4): at the play level an entry may give `levels`, a list of `{factor, value,
  validity}`, the factors 2, 4, 8 and so on (`field.level`); a source package gives none (`field.level`). A level's
  arrays: its `value` has the dtype of level 0's and its axes; its `validity`, given at every level even where level 0
  gives no mask, is `uint8` over `["sample", "z", "y", "x"]`; each axis's cells divided by the factor and rounded up,
  with no map (`track.array`), each named once (`array.shared`); a level's mask that holds a value other than 0 and 1
  is `mask.values`. Both validators make each level again from level 0 and hold its values and its mask
  to it (`field.level`): of cells, a coarse cell's value is the mean of its fine cells, given only where every one of
  them is read: their numbers added in a 64-bit sum in C order (z, then y, then x), one member at a time, divided by
  their count, and rounded once to the dtype; at the grid's high edge a coarse cell holds only the fine cells that
  remain and is not masked for being partial (answer 4 names it and masking the partial cell; the lane's choice,
  agreed by the lead on 10 December 2026: the mean of the fine cells that remain, not masked). Of nodes, a coarse
  node is the fine node at the factor times its place. Remaking a level costs one pass over level 0's values for each
  level. The packager makes levels until the coarsest fits one brick, and states
  each in `detail.recording_reduction` with `stage: "packaging"` (neither validator holds either).
- **The limits** (`FIELDS.md`, "The limits proposed", answer 6, and "Built" for what was measured; provisional but for
  the limit of a run's fields, which the lead promoted at 4 GiB, approved as measured, on 10 December 2026): a grid
  has fewer than 2<sup>32</sup> values (both validators, `field.grid`); one brick of one row is at most 4 MiB (both
  validators, `chunk.brick`); a run's fields over all levels, with their present masks, are at most 4 GiB (both
  validators, `size.cap`; the packager writes no more); the reader holds at most
  256 MiB of a run's resources while a field is shown (the reader, by its budget). The working volume on the card is
  the view's, and is not built.

**When a field's rows are held** (`FIELDS.md`, "Built"). Both validators read a field's entry one
saved row at a time, and say what they hold of it once every row is read, so that what they hold does not grow with the
saved times: a value not finite, a mask over 1, the chunks' times; each chunk's least and most; the rows its medium is
sampled in; and each level made again from that row of level 0. A reader that plays a run before its whole check has
ended holds each chunk it draws to its resource's digest, to being finite and to its time bounds as it reads it (as
every array's), and draws a saved row of a field only once its whole check has held that row (the reader's
`RunView.fieldRowsHeld`); it never says a run sound before its check has ended, and refuses it from the moment its check
finds a row failing or says a problem. The reader's whole check reads each data file once: one that holds only fields'
rows with the rows it holds, for its digest and every check of them together, the rest first. It takes the rows in
their order, but those a page asks for first (`RunView.fieldRowsFirst`: a field, a time and a side, changed as the
playhead moves), and says what it holds of them in the same words and order whatever order it took them in. It keeps
the store's budget the page set, holding beyond it only the run's other data files and the files of the rows it is
reading, and unpins a row's files once no row left needs them, letting go of them but of those of a row asked for
first, which the page then reads held under its budget. A data file let go all the same is read again before it is
read on, and refuses the run if it is no longer as its index says.

**The value at a place and a time** (the reader's `RunView.field`, the engine's `grid_value` and `lerp` in the name
table: the same 64 bits, held by a test). Along each axis the place's fraction of the spacing from the low corner is
`t = (p - low) / spacing`, one subtraction and one division in 64 bits. Of cells, the one cell that holds the place is
`min(floor(t), n - 1)`: a grid of cells is closed at its high face, and a place with `t` below 0 or above `n` along any
axis has no value. Of nodes, a place with `t` below 0 or above `n - 1` has none; where `t` is whole it is that node,
whose value is its saved one; else, where `between` is `linear`, it lies between `floor(t)` and the next with the
fraction `f = t - floor(t)`, and where it is `sample_only` it has no value. The blend is `lerp(a, b, f) = a + f * (b -
a)`, along x, then y, then z, and only along the axes where the place lies between two nodes. A cell or node that the
value needs where `present` is 0 gives no value (not present), and one whose mask is 0 none (masked). Between two saved
times the track's policy holds: `linear` blends the two times' values at the place by the same `lerp` with
`u = (time - t0) / (t1 - t0)`, where the two are no further apart than its `max_gap_s` (else there is none); `hold`
keeps the earlier, whatever the gap; `sample_only` gives none. At a coarser level the
coarse cell is the one that holds the place by the level's own spacing, and a place outside the saved grid has none.

Invented numbers (the fixture `field-grid`, its run `solved`, at the play level, bricks of 4 cells; the view's part):

```json
{"field_id": "solved-level", "label": "The level that is solved", "entity_id": "medium", "frame_id": "world",
 "quantity": {"meaning": "The level of the first substance in the medium, the mean over each cell", "unit": "uM", "role": "state"},
 "epochs": [{"epoch_id": "g0", "start_s": 0.0, "end_s": null,
  "grid": {"shape": [10, 7, 5], "low": [-50.0, -35.0, -25.0], "spacing": [10.0, 10.0, 10.0], "values_at": "cell",
   "arrays": {"present": "solved-level-present"}}}]}
```

Its track, with the levels the packager made:

```json
{"track_id": "solved-level-samples", "kind": "field", "label": "The solved level, saved", "field_id": "solved-level",
 "entity_ids": ["medium"], "stream_id": "medium-steps",
 "segments": [{"segment_id": "s0", "topology_epoch": "g0",
  "arrays": {"value": "solved-level-s0", "validity": "solved-level-valid-s0"},
  "interpolation": {"value": "linear", "max_gap_s": 0.25, "basis": "Invented: each cell's level changes at a constant rate between saved times"},
  "levels": [{"factor": 2, "value": "solved-level-s0-l2", "validity": "solved-level-s0-l2-valid"},
             {"factor": 4, "value": "solved-level-s0-l4", "validity": "solved-level-s0-l4-valid"}]}],
 "origin": {"kind": "simulated", "provider_ref": "fixture", "says": "Invented numbers, written as a model's output would be."}}
```

### An exchange between bodies and a field (`tracks[]` of kind `exchange`)

A track of kind `exchange` records what moved between each of its bodies and the cells of a field's grid, row by row
(`docs/spatial_replay_v2/FIELDS.md`, "An exchange between bodies and a field", with the lead's answer 5 and the
answers on an exchange). A run requires `field_exchange@1` wherever a track is of that kind
(`capability.undeclared`).

- **Its own fields** (`field.exchange`): `field_id`, a field the view declares; and `amount`, an object of these three
  keys and no other: `meaning` and `unit`, in words, and `positive`, `from_field` or `to_field`, always given: which
  way an amount above 0 moved. An amount is signed, and is never interpolated.
- **Its bodies** are its `entity_ids`, declared entities; or, where it names a `population_id` in their place, the
  members of that population, as a population's track's are ("Populations", above). A body's row that is read (its
  mask is 1) lies in its life (`lifetime.sample`). A body that exchanges at more than one place of its own gives each
  place as an entity, a part of the body, and the exchange's entities are those.
- **Each entry** names in `topology_epoch` an epoch of its field given on a grid, a rule having no cells
  (`field.exchange`), and lies inside it (`track.epoch`). An exchange of a population's members names its population's
  epoch too, in `population_epoch`, and lies inside it, its arrays one place for each of that epoch's members in the
  table's order (`population.track`).
- **Its arrays** (the table of track kinds, above): `cell`, `uint32` over `["sample", "entity", "slot"]`, a cell's
  number `i + nx (j + ny k)` in the grid's C order (on a grid of nodes, a node's); `amount`, `float64` or `float32`
  over the same axes, with one more, `"member"`, last where its field's quantity lists members, the field's members in
  its order, while `cell` has none, the cells a body met being the same for every member; and `validity`, `uint8` over
  `["sample", "entity"]`, always given (`field.exchange`). An entry has at least one slot, as many in its `amount` as
  in its `cell`, and neither the `slot` axis nor the `member` axis is mapped (`track.array`). `cell` and `amount` are
  both `sample_only`.
- **What a row says:** what moved between each body and each cell since the row saved before it in its segment. A
  segment's first row covers no time, and its mask is 0 for every body (`field.exchange`).

**What a row's slots hold.** The number of slots is each entry's own, any number of 1 or more. A row's slots name
every cell the body exchanged with since the row saved before, so that a body that moved between two saved rows names
every cell it met on the way, which may be more than one step's stencil holds. Slots that name one cell add, signed:
the cell's amount for that body and row is their sum, and no slot replaces another. **Two bodies that name one cell in
one row:** each entity's slots give that entity's own signed share on the cell, and the cell's total for the row is
the sum over the entities that name it; no validator sums across entities, and the reader's answer for every body adds
them. **A slot not used** gives the amount exactly 0 and names a cell of the grid, any one, so that every `cell` of
every slot of every row is a cell of the grid, with no exception (`field.exchange`). **The mask is the body's row's:**
a row whose mask is 0 says nothing of that body, whatever its slots hold; its cells are still cells of the grid. Of the
two ways a slot could say nothing, then, a slot not used is the first (`amount = 0` with a cell in bounds), and the
second (masked by `validity = 0`) masks a whole row of one body, never one slot. A run that wants each exchange
interval's own bounds saves its exchange on a stream at that interval; the contract has no field for them.

- **No amount on a cell that is not there** (answer 5): an amount that is read (its body's row's mask is 1) and is not
  0, of any member, names a cell where the grid's `present` is 1 (`field.exchange`). A grid with no `present` is there
  everywhere.
- **Every amount is finite,** masked or not (`value.finite`). Each chunk of `amount` gives its least and its most over
  the amounts read, every slot and member of each body whose row's mask is 1, and neither where no amount of it is
  read, as in a chunk of a segment's first row alone (`chunk.range`); `cell` and `validity` give neither.
- **Its rows are read** only once its entry is held against its epochs and its arrays' shapes against them (rule 20),
  as a field's track's are.
- **The packager** carries an exchange as it carries any track, in chunks of rows and never in bricks, and writes each
  chunk's least and most of the amounts.
- **Neither validator holds** that an exchange's amounts add up to anything, that they come out of the field's values
  or go into them, or that a body is near the cells it names; nor that a quantity `sampled_from` a field equals the
  field's value at the body's place: it is the run's own sample.

**What the reader answers** (`src/spatial/exchange_reader.js`, through the run's view). A stretch `(from, to]` holds
the saved rows whose times lie in it: each says what moved since the row before, so the stretch sums what moved after
`from` up to `to`. `run.exchangeNeeds(track, from, to)` says which resources a stretch needs,
`run.prepareExchange(track, from, to, {budget, signal})` reads them and `run.releaseExchange(track)` lets them go;
`run.exchangeCells(track, from, to, {entity, member})` gives the cells on which one body, or every body, has an amount
read that is not 0 in the stretch, increasing, as a `Uint32Array`, each with its summed amount, signed as `positive`
says, in a `Float64Array`; `run.exchangeTotals(track, from, to, {entity, member})` gives each body's total over the
stretch, as a `Float64Array` beside its bodies: of entities, the track's `entity_ids`; of a population's members, the
numbers of the members with an amount read that is not 0, increasing, as a `Uint32Array`. No object is made for a cell
or a slot. A stretch over two grid epochs has no answer (`epochs`).

Invented numbers (the fixture `field-exchange`, its run `taken`: seven bodies of twelve slots, one crossing four blocks
of cells between two saved rows, one meeting three cells, one giving, one born and one retired within the run, and a
body of two parts that each exchange; and a field of two members at nodes, with an exchange of both). The bodies'
track, the view's part:

```json
{"track_id": "level-exchange", "kind": "exchange", "label": "What the bodies took from the level and gave to it",
 "field_id": "level", "entity_ids": ["body-0", "body-1", "body-2", "body-3", "body-4", "pair-front", "pair-back"],
 "stream_id": "bodies",
 "amount": {"meaning": "The amount of the first substance moved between a body and a cell", "unit": "amol", "positive": "from_field"},
 "segments": [{"segment_id": "s0", "topology_epoch": "g0",
  "arrays": {"cell": "level-exchange-cell-s0", "amount": "level-exchange-amount-s0", "validity": "level-exchange-valid-s0"},
  "interpolation": {"cell": "sample_only", "amount": "sample_only"}}],
 "origin": {"kind": "simulated", "provider_ref": "fixture", "says": "Invented numbers, written as a model's output would be."}}
```

Its run `crowd` holds a population's exchange: `population_id` in place of `entity_ids`, and each entry names its
population's epoch.

```json
{"track_id": "swarm-exchange", "kind": "exchange", "label": "What the swarm took from the level",
 "field_id": "crowd-level", "population_id": "swarm", "stream_id": "swarm-steps",
 "amount": {"meaning": "The amount of the first substance moved between a body and a cell", "unit": "amol", "positive": "from_field"},
 "segments": [{"segment_id": "s0", "topology_epoch": "g0", "population_epoch": "q0",
   "arrays": {"cell": "swarm-exchange-cell-s0", "amount": "swarm-exchange-amount-s0", "validity": "swarm-exchange-valid-s0"},
   "interpolation": {"cell": "sample_only", "amount": "sample_only"}},
  {"segment_id": "s1", "topology_epoch": "g0", "population_epoch": "q1",
   "arrays": {"cell": "swarm-exchange-cell-s1", "amount": "swarm-exchange-amount-s1", "validity": "swarm-exchange-valid-s1"},
   "interpolation": {"cell": "sample_only", "amount": "sample_only"}}],
 "origin": {"kind": "simulated", "provider_ref": "fixture", "says": "Invented numbers, written as a model's output would be."}}
```

### Streams (`streams[]`) and their segments

A stream is one sampling schedule, cut into segments.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `stream_id` | id | required | Once among the view's streams. | `stream.id` |
| `segments` | list of objects | required | At least one, in time order with no overlap (rule 16). | `stream.id`, `segment.order` |

Other fields of a stream (the fixtures write `label`) are not read.

**A segment** (`segments[]`)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `segment_id` | id | required | Once in its stream. | `stream.id` |
| `support` | object | required | `start_s` and `end_s` (times) and `end_inclusive` (`true` or `false`). `start_s` is the first number of the segment's times and `end_s` the last, as the same numbers (rule 1). It lies inside the run's `time` and inside one of its valid intervals (rule 25). | `view.field`, `segment.support`, `segment.outside` |
| `time` | array id | required | The segment's own times: a declared array of one axis, `float64`, with at least one row, strictly increasing, its chunks' time bounds its first and last times, named by nothing else (rules 1, 14, 15). | `segment.time`, `time.increasing`, `chunk.time`, `array.shared` |
| `terminal_sample_role` | `left_limit` or `null` | optional | `left_limit`: the segment's last sample is the state just before its time; its `support.end_inclusive` is then `false`. | `segment.role` |

Invented numbers (the fixture `driven-shaft`: the first of three segments, cut at a change of the torque):

```json
{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 2.0, "end_inclusive": false}, "time": "mechanics-time-s0", "terminal_sample_role": "left_limit"}
```

### Tracks (`tracks[]`)

What every track gives:

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `track_id` | id | required | Once among the view's tracks. | `track.id` |
| `kind` | a kind of track | required | One of the ten kinds below, with that kind's fields. Its capability is in the view's `required_capabilities` (rule 17). | `track.kind`, `capability.undeclared` |
| `entity_ids` | list of entity ids | required, or `population_id` | Declared entities (or members of a population, by their ids), at least one, each once. A track on a domain's elements has exactly one, the domain's: a curve, its material frames and a quantity on its points; a surface that moves and a quantity on its faces or vertices. A field's track has exactly one, its field's. | `track.entity`, `track.field` |
| `population_id` | id | in place of `entity_ids` | A declared population, whose members are the track's entities, epoch by epoch ("Populations"): a track of a position, a direction, a pose, a phase, a quantity on its entities, or an exchange. | `population.track`, `capability.undeclared` |
| `stream_id` | id | required | A declared stream. | `track.stream` |
| `segments` | list of objects | required | The track's entries: one for each segment of its stream in which it has data, each segment once. The list may be empty. | `track.field`, `track.segment` |
| `origin` | object | required | An origin. | `origin.kind` |

Other fields of a track (the fixtures write `label`) are not read.

**An entry** (`segments[]` of a track): a track's data in one segment of its stream.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `segment_id` | id | required | A segment of the track's stream. | `track.segment` |
| `arrays` | object | required | Each array of the track's kind, by its role (the table of kinds below), as an array id, and a mask as `validity` (rule 6), optional on every kind but an exchange, which always names one (`field.exchange`). No `time`: the stream's segment states its times. A curve's entry may also name `material`. | `track.array`, `track.field`, `array.shared`, `field.exchange` |
| `interpolation` | object | required | One policy for each array of the kind, by its role (`value`, or a pose's `position` and `orientation`, a curve's `points`, a material frame's `orientation`, a surface's `vertices`, an exchange's `cell` and `amount`), from those the kind allows. Where one of them is `linear`, `slerp` or `phase_linear`, `max_gap_s` (a number above 0) and `basis` (words) are given too. | `track.interpolation` |
| `topology_epoch` | id | a track on a domain's elements: a curve, its material frames, a quantity on its points; a surface, a quantity on its faces or vertices; a track of a population; a field's track; and an exchange | The epoch this entry lies in: of its domain (rule 20); of its population ("Populations"); for a field's track and an exchange (of a population's members too), of its field, an epoch given on a grid. | `track.epoch`, `population.track`, `field.exchange` |
| `population_epoch` | id | an exchange of a population's members | The epoch of its population this entry lies in, its arrays one place for each of that epoch's members ("An exchange between bodies and a field"). | `population.track` |
| `levels` | list of objects | never in a source package | A field's track may give the packager's coarser levels at the play level ("Fields given on a grid"). | `field.level` |
| `support` | | never | An entry has no support of its own. | `track.field` |

Invented numbers (the fixture `driven-shaft`: the speed is held from each sample to the next, and its left-limit
sample at a change of the torque is masked):

```json
{"segment_id": "s0", "arrays": {"value": "speed-s0", "validity": "speed-valid-s0"}, "interpolation": {"value": "hold", "basis": "Invented: the speed is the torque over the drag, the same from one change of the torque to the next"}}
```

**The kinds of track.** Each array has axis zero `sample`, with as many rows as its segment's times; the axes after
it, and the dtypes it may have, are these. An entity axis is not mapped: a place along it is the track's own
`entity_ids`, in order, which a track names once, or, on a track of a population, its entry's epoch's members in its
table's order (an index that gives `index_maps.entity` is refused, `array.descriptor`). A component axis `xyz` is
mapped to `["x", "y", "z"]`, and `xyzw` to `["x", "y", "z", "w"]`. A point axis is mapped to the ids of the curve's
points. A `vertex` and a `face` axis are not mapped: their epoch lists their ids, where it lists them, and each is
known by its place otherwise. A `member` axis, the last of a quantity that lists members (or of a field's values and
an exchange's amounts, where the field lists them), is as long as that list and is not mapped: the quantity lists its
members once. A grid's `z`, `y` and `x` axes and an exchange's `slot` axis are not mapped either (`track.array`). The
table is the validators' own (`TRACKS` in `src/cells/records/spatial_replay_validate.py`, which
`tools/check_replay_package.py` runs, and in `src/spatial/check.js`), and is not in the name table.

<!-- track kinds: written by tools/replay_schema.py; do not edit by hand -->
| Kind | Capability | Arrays: role, axes after `sample`, dtypes | Interpolations allowed |
| --- | --- | --- | --- |
| `phase` | `phase_attachment@1` | `value`: `[entity]`, `float64` | `phase_linear`, `hold`, `sample_only` |
| `quantity`, a number | `entity_quantity@1`; on a curve's points, `curve_quantity@1`; on a surface's faces, `surface_quantity@1`; on a surface's vertices, `surface_quantity@1` | `value`: `[entity]` (on a curve's points `[point]`; on a surface's faces `[face]`; on a surface's vertices `[vertex]`), `float64` or `float32` | `linear`, `hold`, `sample_only` |
| `quantity`, a number over its members | `entity_quantity@1` and `quantity_members@1`; on a curve's points, `curve_quantity@1` and `quantity_members@1`; on a surface's faces, `surface_quantity@1` and `quantity_members@1`; on a surface's vertices, `surface_quantity@1` and `quantity_members@1` | `value`: `[entity, member]` (on a curve's points `[point, member]`; on a surface's faces `[face, member]`; on a surface's vertices `[vertex, member]`), `float64` or `float32` | `linear`, `hold`, `sample_only` |
| `quantity`, a vector | `entity_quantity@1`; on a curve's points, `curve_quantity@1`; on a surface's faces, `surface_quantity@1`; on a surface's vertices, `surface_quantity@1` | `value`: `[entity, xyz]` (on a curve's points `[point, xyz]`; on a surface's faces `[face, xyz]`; on a surface's vertices `[vertex, xyz]`), `float64` | `linear`, `hold`, `sample_only` |
| `quantity`, a category | `entity_quantity@1`; on a curve's points, `curve_quantity@1`; on a surface's faces, `surface_quantity@1`; on a surface's vertices, `surface_quantity@1` | `value`: `[entity]` (on a curve's points `[point]`; on a surface's faces `[face]`; on a surface's vertices `[vertex]`), `uint8` or `int32` or `uint32` | `hold`, `sample_only` |
| `rigid_pose` | `rigid_pose@1` | `position`: `[entity, xyz]`, `float64`; `orientation`: `[entity, xyzw]`, `float64` | `position`: `linear`, `hold`, `sample_only`; `orientation`: `slerp`, `hold`, `sample_only` |
| `position` | `position@1` | `value`: `[entity, xyz]`, `float64` | `linear`, `hold`, `sample_only` |
| `direction` | `direction@1` | `value`: `[entity, xyz]`, `float64` | `slerp`, `hold`, `sample_only` |
| `curve` | `curve_geometry@1` | `points`: `[point, xyz]`, `float64`; and `material`, a static array (below) | `points`: `linear`, `hold`, `sample_only` |
| `material_frames` | `material_frames@1` | `orientation`: `[point, xyzw]`, `float64` | `orientation`: `slerp`, `hold`, `sample_only` |
| `surface` | `sheet_geometry@1` | `vertices`: `[vertex, xyz]`, `float64` | `vertices`: `linear`, `hold`, `sample_only` |
| `field` | `field_grid@1` | `value`: `[z, y, x]`, `float64` or `float32`; with a last axis `member` where its field lists members; `validity` over `[z, y, x]`; and at the play level its levels (below) | `linear`, `hold`, `sample_only` |
| `exchange` | `field_exchange@1` | `cell`: `[entity, slot]`, `uint32`; `amount`: `[entity, slot]`, `float64` or `float32`; `amount` with a last axis `member` where its field lists members; and `validity` over `[entity]`, always given | `cell`: `sample_only`; `amount`: `sample_only` |
<!-- end of track kinds -->

Every kind but a field and an exchange may name a mask, `validity`: `uint8` over `[sample, entity]`, or
`[sample, point]` for a curve, its material frames and a quantity on its points, `[sample, vertex]` for a surface and a
quantity on its vertices, and `[sample, face]` for a quantity on its faces. A field's track may name one over
`[sample, z, y, x]`; an exchange always names one, over `[sample, entity]` (`field.exchange`). A quantity that lists
members has one place in its mask for each
entity (or point, face or vertex), not for each member: an entity's members are given or missing together. No kind
allows `static`. A `float32` array is refused where the table gives `float64` alone (32-bit coordinates need a
stated error budget, which the contract does not give yet).

**Each kind's own fields.**

| Kind | Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- | --- |
| `phase` | `unit` | `rad` | required | | `track.field` |
| `phase` | `unwrapped` | `true` | required | | `track.field` |
| `phase` | `zero_definition` | words | required | Where the phase's zero is. | `track.field` |
| `phase` | `direction_words` | object | optional | `positive`, `negative`, `seen_from`, each words; or `null`. | `track.field` |
| `quantity` | `quantity` | object | required | What the values are (below). | `quantity.field` |
| `quantity` | `association` | `entity`, `material_point`, `face` or `vertex` | optional | Where the values lie; absent, `entity`. On a curve's points it needs `curve_quantity@1`, on a surface's faces or vertices `surface_quantity@1`, in place of `entity_quantity@1`. | `quantity.field`, `capability.undeclared` |
| `quantity` on a curve's points | `curve_track_id` | id | required | The curve track it lies on: of the same one entity, on the same stream; in each entry the curve's epoch and the curve's points in the same order (rule 20). | `track.field`, `track.epoch`, `curve.material` |
| `quantity` on a surface's faces or vertices | `domain_id` | id | required | The surface it lies on: a declared domain of the kind `surface`, of the track's one entity. Each entry names an epoch of it and holds that epoch's number of faces, or of vertices (rule 20). | `track.field`, `track.epoch` |
| `rigid_pose` | `parent_frame_id` | id | required | The frame the poses are in. | `track.field`, `frame.track` |
| `rigid_pose` | `frame_ids` | list of ids | required, but never on a track of a population | The frame each entity's pose drives, one for each entity in the same order, each once; each a declared frame that names this track as its `pose_track_id` (rule 18). A population's pose drives no frame (rule 18's exception). | `track.field`, `frame.track`, `population.track` |
| `position`, `direction` | `frame_id` | id | required | A declared frame or `world`: the frame the values are in. | `track.field` |
| `curve` | `domain_id` | id | required | A declared domain of the curve's own entity. | `track.field` |
| `curve` | `material` | object | required | `coordinate`: `reference_arc_length` (with `unit`, one of `m`, `mm`, `um`, `nm`), `normalized`, or `index`. | `track.field` |
| `material_frames` | `curve_track_id` | id | required | As a quantity's on a curve's points. | `track.field`, `track.epoch`, `curve.material` |
| `surface` | `domain_id` | id | required | The surface whose vertices it moves: a declared domain of the kind `surface`, of the track's one entity. Each entry names an epoch of it and holds that epoch's number of vertices, in the domain's frame; an epoch whose vertices it gives has no static `vertices` (rule 20). | `track.field`, `track.epoch`, `surface.vertices` |
| `field` | `field_id` | id | required | The field whose samples it holds: a declared field, of the track's one entity, whose samples no other track holds; each entry in an epoch of it given on a grid ("Fields given on a grid", above). | `track.field`, `track.epoch` |
| `exchange` | `field_id` | id | required | A declared field, with whose grid's cells its bodies exchange ("An exchange between bodies and a field", above). | `field.exchange` |
| `exchange` | `amount` | object | required | `meaning` and `unit` in words, and `positive`, `from_field` or `to_field`; no other key. | `field.exchange` |

**`quantity`** (of a `quantity` track)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `meaning` | words | required | What the values mean. | `quantity.field` |
| `unit` | words | required | Their unit, as words. | `quantity.field` |
| `role` | `state`, `rate`, `cumulative`, `categorical` or `diagnostic` | required | What kind of value it is. | `quantity.field` |
| `categories` | object | where `role` is `categorical` | A name (words) for each stored number, keyed by the number written whole with no leading zero (`0\|[1-9][0-9]*`), at least one. An unmasked stored number with no name is refused. | `quantity.field`, `quantity.category` |
| `components` | `["x", "y", "z"]` | for a vector | A vector of three components; never on a category. | `quantity.field` |
| `basis_frame_id` | id | where `components` is given | A declared frame or `world`: the frame the components are in. | `quantity.field` |
| `members` | list of objects | optional, on a quantity of numbers | The quantity's named members (`quantity_members@1`, below). Never on a vector or a category. | `quantity.field`, `capability.undeclared`, `track.array` |
| `directed` | `from_to`, `to_minus_from` or `from_minus_to` | optional, on a quantity of junctions | How the quantity is signed (`junctions@1`, below). Never on a vector or a category. | `quantity.field`, `capability.undeclared` |
| `summary` | object | optional, on a quantity of a population's own entity | What it summarises over the population ("Summaries", above). | `quantity.summary` |
| `sampled_from` | object | optional, on a quantity of one number on each of its track's entities | `{field_id}`: a declared field of the same `unit`, word for word, whose value at each entity's place its values are ("A quantity sampled from a field", above). | `field.field` |

Other fields of `quantity` are not read, but `sign`, words that say how its numbers are signed (the fixtures write
it): a body model's `beads` reads it ("Body models", below).

**A quantity's members** (`quantity_members@1`). A quantity of numbers may hold several named kinds of one thing:
an amount of each of many kinds, or a value at each of several sites. It lists them as `members`: a list of at least one
object, each a `member_id` (an id, once in the list) and a `label` (words). Its values then have one more axis, last,
named `member`, as long as the list and in its order: `[sample, entity, member]`, or over a curve's points or a
surface's faces or vertices in the entity's place. Unit, role, origin and interpolation are one for all members, and
so is each place of the mask.

- A view with a quantity that gives `members` at all, whatever it gives, requires `quantity_members@1`
  (`capability.undeclared`).
- A list that is not of this form, and `members` on a vector or a category, is `quantity.field`, and that track's
  rows are then not read.
- A value array without the `member` axis, of another length along it, or that maps it, is `track.array`.

**How a quantity of junctions is signed** (`junctions@1`). A quantity every one of whose entities is a junction may
say `directed`: `from_to`, a flow counted positive from the junction's first end to its second; `to_minus_from` or
`from_minus_to`, a difference between the two ends. A quantity that does not say has no direction.

- A view with a quantity that gives `directed` at all requires `junctions@1` (`capability.undeclared`).
- A word other than the three, and `directed` on a vector or a category, is `quantity.field`; a quantity with
  members may say it.
- Each declared entity of its track is the `from` of a relationship of the kind `junction_from` or `junction_to`, or
  a member, by its id, of a population that `joins` another; a track of a population says it only where its
  population joins another ("A large sheet", above). Otherwise it is `quantity.field`.

Invented numbers (the fixture `junctions`: the amount of each of three members in each of four cells, and the flow
through each of seven junctions; the two tracks' origins are left out here):

```json
{"track_id": "cell-amount", "kind": "quantity", "label": "Amounts in each cell", "entity_ids": ["cell-0", "cell-1", "cell-2", "cell-3"], "stream_id": "sheet",
 "quantity": {"meaning": "An invented amount of each of three members in each cell", "unit": "amol", "role": "state",
  "members": [{"member_id": "m0", "label": "First"}, {"member_id": "m1", "label": "Second"}, {"member_id": "m2", "label": "Third"}]},
 "segments": [{"segment_id": "s0", "arrays": {"value": "cell-amount-values"}, "interpolation": {"value": "linear", "max_gap_s": 0.25, "basis": "Invented: a constant rate between samples"}}]}
```

```json
{"track_id": "junction-flow", "kind": "quantity", "label": "The flow through each junction", "entity_ids": ["j-0-1", "j-0-2", "j-1-3", "j-2-3", "j-0-3", "j-bath", "j-node"], "stream_id": "sheet",
 "quantity": {"meaning": "The flow of m0 through each junction, from its first end to its second", "unit": "amol/s", "role": "rate", "directed": "from_to"},
 "segments": [{"segment_id": "s0", "arrays": {"value": "junction-flow-values"}, "interpolation": {"value": "hold", "basis": "Invented: set at each sample and held to the next"}}]}
```

The first track's array, `cell-amount-values`, is `float64` over `["sample", "entity", "member"]`, of the shape
`[5, 4, 3]`, neither its entity axis nor its member axis mapped: its places are the track's four cells and the
quantity's three members, in order. Its one chunk gives the least and the most of all its values together, every
member of every cell, `0.0` and `13.0` ("Each chunk's least and most", below).

**A surface that moves, and a quantity on its faces or vertices.** A track of the kind `surface` gives the surface's
vertices over time, in the epochs its entries name; what joins them is each epoch's own. A quantity whose
`association` is `face` or `vertex` gives one value (a number, a vector, a category, or a number for each member)
for each face, or each vertex, of the epoch its entry names. Their arrays' `vertex` and `face` axes are as long as
the epoch's `vertex_count` and `face_count` (`track.epoch`). A quantity of a sheet's cells is none of these: it is a
quantity of the entities that the sheet's faces are, with the association `entity`.

Invented numbers (the fixture `surface`: a body's surface that grows, in its first epoch):

```json
{"track_id": "body-0-vertices", "kind": "surface", "label": "The body's surface", "entity_ids": ["body-0"], "domain_id": "body-0-surface", "stream_id": "surface",
 "origin": {"kind": "simulated", "provider_ref": "fixture", "says": "Invented numbers, written as a model's output would be."},
 "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": {"vertices": "body-vertices-s0"}, "interpolation": {"vertices": "linear", "max_gap_s": 0.25, "basis": "Invented: each vertex moves at a constant velocity"}}]}
```

**A curve's material coordinates.** A curve whose `material.coordinate` is `reference_arc_length` or `normalized`
names in each entry, as `arrays.material`, a static array: `float64` over `["point"]`, its point axis mapped to the
ids of its points, in one chunk, with no time bounds on it, strictly increasing (and, where it is `normalized`, each
from 0 to 1, both included),
named by nothing else. A curve whose coordinate is `index` names none. The ids of its points are the epoch's points:
as many as the epoch's `point_count`, and each other array of the entry (`points`, its mask) lists the same ids in the
same order (`curve.material`, `track.epoch`, `track.array`, `chunk.time`, `array.shared`).

Invented numbers (the fixture `curve`, a centreline in its first epoch):

```json
{"track_id": "curve-0-centerline", "kind": "curve", "label": "Centerline", "entity_ids": ["curve-0"], "domain_id": "curve-0-domain", "stream_id": "shape",
 "material": {"coordinate": "reference_arc_length", "unit": "nm"},
 "origin": {"kind": "simulated", "provider_ref": "fixture", "says": "Invented numbers, written as a model's output would be."},
 "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": {"points": "centerline-s0", "material": "material-s0"}, "interpolation": {"points": "linear", "max_gap_s": 0.125, "basis": "Invented: each point moves at a constant velocity between samples"}}]}
```

The fixture's track has a second entry, for the second epoch; it is left out here.

### Events (`events`, in the view or in its events file)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `event_id` | id | required | Once among the run's events. | `event.field` |
| `kind` | namespaced | required | What happened. A kind in the namespace `cells` is one the engine registered (rule 12). | `event.field`, `name.reserved` |
| `label` | words | optional | | `event.field` |
| `timing` | object | required | `{kind: "exact", time_s, sequence}`: a time inside the run's `time` and a whole number from 0, the pair once among the run's events; or `{kind: "interval", earliest_s, latest_s}`: two times inside the run's `time`, in order (rule 4). | `event.timing` |
| `entity_ids` | list of entity ids | optional | Declared entities, or members of a population by their ids. Absent is none; `null` is refused. | `event.field`, `entity.id` |
| `continuity` | list of objects | optional | `{track_id, continuous}`: a declared track and `true` or `false`. A track with `continuous: false` is broken at the event's time (rule 3). Absent is none; `null` is refused. | `event.field`, `event.boundary`, `event.interval` |
| `origin` | object | required | An origin. | `origin.kind` |

Other fields of an event (the fixtures write `state_change` and `source_resolution_s`) are not read. A run with an
event requires `events@1` (`capability.undeclared`).

Invented numbers (the fixture `driven-shaft`):

```json
{"event_id": "torque-reversed", "kind": "example.torque_set", "label": "The torque is reversed",
 "timing": {"kind": "exact", "time_s": 2.0, "sequence": 0}, "entity_ids": ["shaft-0"],
 "origin": {"kind": "prescribed", "provider_ref": "fixture", "says": "Invented numbers, written as an experiment's schedule would be."},
 "state_change": {"from": 64.0, "to": -64.0},
 "continuity": [{"track_id": "shaft-phase", "continuous": true}, {"track_id": "shaft-speed", "continuous": false}, {"track_id": "shaft-torque", "continuous": false}, {"track_id": "shaft-work", "continuous": true}],
 "source_resolution_s": 0.015625}
```

**The events file.** Where a view's `events` is a path, it names one JSON object, at most 8 MiB: `run_id`, the run's
id, and `events`, a list of events as above (`events.file`; `path.form`, `path.missing`, `path.link`, `path.kind`,
`json.invalid`, `size.cap`, `machine.path`). At the play level it is one of the run's `documents`.

### Detail (`detail`)

Exactly three lists, each required and each possibly empty: `physical_approximation`, `recording_reduction` and
`rendering_representation` (`detail.field`). Each entry:

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `id` | id | required | Once among the three lists of the view. | `detail.field` |
| `applies_to` | `"run"`, or object | required | The run; or an object of one or more of `tracks`, `entities` and `representations` (no other), each a list of at least one string, each an id the view declares there; among `entities`, a member of a declared population by its id too. | `detail.field`, `detail.applies` |
| `says` | words | required | The declaration in words. | `detail.field` |
| `stage` | `source` or `packaging` | optional, `recording_reduction` only | Where the reduction was made; absent, the source. On another list's entry it is refused. The tools' validator refuses `packaging` in a source package. | `detail.field` |
| `label`, `pieces`, `parameters`, `reads`, `sets` | below | optional, `physical_approximation` only | What models a part (below): on another list's entry each is refused by name. | `detail.field` |

The named fields of each list, held to their type where they are given (any other field is passed over):

| List | Words | Lists of words | `true` or `false` |
| --- | --- | --- | --- |
| `physical_approximation` | `label`, `model`, `equations`, `validity`, `evidence` | `resolved`, `eliminated`, `assumptions` | |
| `recording_reduction` | `sampling`, `selection`, `precision`, `filtering`, `interpolation`, `checked_error` | | |
| `rendering_representation` | `primitive`, `tessellation`, `aggregation`, `magnification` | | `context_only` |

A view with a track whose origin is `simulated` or `reconstructed` declares at least one physical approximation
(`detail.physical`).

**What models a part** (`docs/spatial_replay_v2/MODELLED_PARTS.md`, with the lead's answers 1 to 10). An entry of
`physical_approximation` may name the pieces of code that compute what it applies
to, the numbers they ran with, a short name, and what it reads and what it sets. None needs a capability: a reader that
passes them over shows the entry's words and misreads nothing.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `label` | words | optional | A short name for the list of what a run models; absent, a reader shows the entry's `id` (answer 8). | `detail.field` |
| `pieces` | list of objects | optional; where given, not empty | Each `{id, role}` and nothing more. `id`: words joined by dots, each but the last `[a-z][a-z0-9_]*`, the last, the piece's own name, `[a-z][A-Za-z0-9_]*`, at least two words, then `@` and a whole number from 0 with no leading zero, ASCII alone (the name table's `piece_pattern`, answer 1); once in its entry. `role`: `model`, `kind`, `law` or `operator`, the four classes of the engine's manifest of declarations (answer 3). | `detail.field`, `name.reserved` |
| `parameters` | list of objects | optional; where given, not empty | Each `{parameter_id, value, source}` and nothing more: a parameter the manifest declares (`run.parameters`), once in its entry; its value a number (finite: `value.finite`), words, or `true` or `false`, as a run's parameter's is (`run.parameters`); its `source` words, where the number comes from, held to no list (answer 4). Where the run gives the same parameter, the two values are equal, the kind judged before the value: `true` is not 1 and `false` is not 0, and `1` and `1.0` are one number (answer 4). | `detail.field`, `run.parameters`, `value.finite` |
| `reads` | object | optional | What the component takes in: one or both of `tracks` and `fields`, each a list, not empty, of ids the view declares, each once (answer 9). | `detail.field` |
| `sets` | object | optional | What the component determines: one or both of `tracks`, ids the view declares, and `event_kinds`, kinds of event written `<namespace>.<word>`, each list not empty and each entry once; rule 12 holds for a kind in `cells` (answer 9). | `detail.field`, `name.reserved` |

- **No piece is looked up** (answer 2): both validators hold an id's form, and the recorder holds the same and no more;
  it imports no registry of the engine. A package that carries `example` names no piece in the namespace `cells`
  (rule 12's half for an example: `name.reserved`), and a piece of another package in `cells` is not held to a list.
- **`reads` or `sets`, where present, has at least one key;** an empty object and a key it does not have are refused.
  Nothing else is held: a component may read what it sets, and two entries may set one track (answer 9).
- **Two runs of a comparison of the kind `models`:** their entries of one `id` correspond, as entities and tracks of
  one id do, with no entry in the comparison's `pairs`; an entry one run alone has is that run's (answer 10).
- **The manifest's `provenance.source` is read by no validator** (answer 5): both hold only that the manifest's
  `provenance` is an object (`manifest.field`). A reader reads `provenance.source` where it has one of the recorder's
  three forms and passes over anything else.
- **A press on a part the viewer draws by a body model** (answer 7) answers with the entity its port binds; what the
  model draws that no port binds is the picture's own, and says so. It needs no field.

Invented numbers (the fixture `driven-shaft`, its run `drag-1`: the rule, its words of `model`, `equations`,
`resolved`, `eliminated`, `assumptions` and `validity` left out; the run-wide entry, the drive, is left out here):

```json
{"id": "speed-rule", "applies_to": {"tracks": ["shaft-speed", "shaft-work", "shaft-heat"]},
 "says": "The rule the invented numbers follow: a shaft with no inertia, whose speed follows the torque at once.",
 "pieces": [{"id": "example.model.driven_shaft@1", "role": "model"}, {"id": "example.law.linearDrag@2", "role": "law"}],
 "parameters": [{"parameter_id": "drag_pN_nm_s_per_rad", "value": 1.0, "source": "Invented: the arm's own setting, as its run's parameters give it"},
                {"parameter_id": "torque_pN_nm", "value": 64.0, "source": "Invented: the size of the torque the drive sets, as a measurement's reference would be given"}],
 "reads": {"tracks": ["shaft-torque"]}, "sets": {"tracks": ["shaft-speed", "shaft-heat"]}}
```

### Body models (`body_models`)

A view may list `body_models`, optional (`docs/spatial_replay_v2/BODY_MODELS.md`, with the lead's answers 1 to 6 and
the lead's ruling on a taxon): each entry says that one entity of
the run may be drawn with a viewer's model of a kind of body the registry names, and binds the run's frames and tracks to
that kind's ports. A view that lists any requires `body_model@1` (`capability.undeclared`). Every other breach is
`body.model`, but an origin of no kind of the contract (`origin.kind`) and a number too large for 64 bits
(`value.finite`).

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `body_model_id` | id | required | Once among the view's body models. |
| `entity_id` | entity id | required | A declared entity; no entity has two models. |
| `kind` | words | required | A kind the registry names (the name table's `body_kinds`; answer 6): the first is `rod_bacterium`. |
| `taxon` | whole number | optional | The organism whose published sizes the picture takes: an identifier of the NCBI Taxonomy, a whole number from 1 to 2<sup>53</sup> − 1, held by its value (83333.0 is 83333); never `true` or `false`, words or a fraction. No validator looks it up (answer 1); the recorder takes an exact `int` alone. |
| `origin` | origin | required | Of the kind `illustrative`, always: a model is never recorded geometry (answer 4). |
| `ports` | object | required | The kind's ports bound, of `pose`, `shape`, `turning` and `places`, and no other (answer 5: no `centreline`); every port the kind requires (every kind requires `shape`, answer 2; `rod_bacterium` `pose` too). |

**The ports.**

- **`pose`:** `{frame_id}`, the entity's own frame, which a track of kind `rigid_pose` moves.
- **`shape`:** `{representation_id, stands_for}`: a declared shape of the entity in that frame, of a form the kind
  accepts (a capsule for `rod_bacterium`), the one the model stands in place of; and the surface of the body that shape
  is, one the registry lists for the kind (`cell_membrane`, the inner membrane, or `outer_surface`, the outer envelope
  with the wall; answer 3). The entity's declared shape stays required: a viewer without the model draws it.
- **`turning`:** a list, not empty, of `{entity_id, frame_id, role, leaves, foot}` and, where recorded,
  `state_track_id`. `frame_id` names a frame whose parent is the body's frame and which has a phase attachment, bound
  once; `entity_id` is that frame's entity; `role` one the kind names (`flagellum`); `leaves` `+axis` or `-axis`, which
  way along its turning axis the part leaves the body; `foot` `mount` (the part stands at its frame's declared mount)
  or `placed` (the run does not record where it stands, and the viewer places its foot by the kind's rule), and
  `mount` is refused on a frame whose origin is `illustrative` (answer 6); `state_track_id` a quantity with categories
  that records the entity.
- **`places`:** a list, not empty, of `{track_id, place, display}`: a quantity that records the body (a place of the
  body) or a bound turning part (a place of the parts); a place the kind names, each of the body or of its parts; a
  display the place takes; and a quantity of one number of a role the display takes: `tint` a level or a category
  (`state`, `categorical`), `level` a level (`state`), `beads` a rate (`rate`) that is signed (its `sign` in words) or
  `directed` (one of its three words), and no category (answer 6).

**The registry of kinds,** in the name table (`body_kinds`, with `body_displays`; answer 6):

| Kind | Requires | Its shape | Its shape stands for | Its parts' roles | Its places (of, displays) |
| --- | --- | --- | --- | --- | --- |
| `rod_bacterium` | `pose`, `shape` | `capsule` | `cell_membrane`, `outer_surface` | `flagellum` | `envelope` (body: `tint`), `cytoplasm` (body: `level`), `filament` (parts: `tint`), `motor` (parts: `beads`) |

The first kind, `rod_bacterium`, is as the table gives it (its required ports, its shape's form and what it may stand
for, the role `flagellum`, its four places). The display each place takes is the one the viewer's library gives that
place (`src/bodies/rod_bacterium.js`).

**What a viewer holds, and no validator** (`BODY_MODELS.md`): that it has a model of the kind and a file for the taxon,
that the declared shape's size is one the organism can have, and that a part whose `foot` is `mount` stands on the
shape's surface. Where it has no model or no file it says so and draws the declared shapes. Where it draws the model it
says which sizes are the run's and which the file's, marks each part the run did not record as an illustration, keeps
the run's declared shapes one press away (answer 4), and **answers a press on a drawn part with the entity its port
binds; what the model draws that no port binds is the picture's own, and says so** (`MODELLED_PARTS.md`, answer 7).

Invented numbers (the fixture `moving-rod`, its run `rates-1`; two of its five parts written out):

```json
{"body_model_id": "rod-0-model", "entity_id": "rod-0", "kind": "rod_bacterium",
 "origin": {"kind": "illustrative", "says": "Invented numbers: the rod is drawn as a rod-shaped bacterium for context."},
 "ports": {"pose": {"frame_id": "rod-frame"},
  "shape": {"representation_id": "rod-shape", "stands_for": "cell_membrane"},
  "turning": [{"entity_id": "part-0", "frame_id": "part-0-frame", "role": "flagellum", "leaves": "+axis", "foot": "mount", "state_track_id": "part-state"},
              {"entity_id": "part-1", "frame_id": "part-1-frame", "role": "flagellum", "leaves": "+axis", "foot": "mount", "state_track_id": "part-state"}],
  "places": [{"track_id": "rod-level", "place": "envelope", "display": "tint"}, {"track_id": "part-state", "place": "filament", "display": "tint"}]}}
```

### The provenance's document

Where a view's `provenance.reference` is a string, it is the path, from the view's folder, of a JSON document, at
most 8 MiB, with no path of a machine (`path.form`, `path.missing`, `path.link`, `path.kind`, `json.invalid`,
`size.cap`, `machine.path`).
Nothing in it is read beyond that. The fixtures write `{run_id, validation, references}` there. At the play level it
is one of the run's `documents`.

## The array indexes (`cells.source_arrays@3`, `cells.visualizer.replay@3`)

One JSON object for each run, at most 8 MiB, at the path its run's entry gives: `source_arrays` at the source level,
`replay` at the play level. A run whose index cannot be read (not an object, not of its level's format, or with no
`arrays` and `resources` objects) is read no further than its view's own sections.

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `format` | `cells.source_arrays@3` at the source level, `cells.visualizer.replay@3` at the play level | required | A format of an earlier revision (`cells.source_arrays@2`, `cells.visualizer.replay@2`) is named as such. | `index.format` |
| `schema_version` | `3.x.y` | required | | `manifest.version` |
| `run_id` | id | required | The run's id. | `view.run` |
| `view` | path | at the play level | The run's view, from the index's folder: it names the same file as the run's entry does. | `index.field` |
| `arrays` | object | required | Each array's descriptor, keyed by its id (below). | `index.field` |
| `resources` | object | required | Each data file by its path from the index's folder: `{byte_length, sha256}`, a whole number and a digest of its exact bytes. Every entry is held, and every file it names is read and held to them, whether a chunk names it or not (rule 8). | `index.field`, `path.form`, `resource.entry` |

**An array's descriptor** (`arrays.<id>`)

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `array_id` | array id | required | Its own key. | `array.descriptor` |
| `dtype` | `float64`, `float32`, `uint8`, `uint32` or `int32` | required | | `array.descriptor` |
| `byte_order` | `little` | required | | `array.descriptor` |
| `order` | `C` | required | | `array.descriptor` |
| `shape` | list of whole numbers | required | At least one. | `array.descriptor` |
| `axes` | list of words | required | One name for each place of `shape`, each once. A sampled array's first axis is `sample`. | `array.descriptor`, `track.array` |
| `index_maps` | object | optional | For an axis of `axes`: a list of one id for each place along it, each in words, no two the same. A component axis is mapped to its components and a curve's points to their ids (rule 14). Never an entity axis: a place along it is the track's own `entity_ids`, in order. Never a `sample` axis (refused, `array.descriptor`: O29, the lead, 10 December 2026). An array whose map is not so is not read on. | `array.descriptor`, `track.array` |
| `chunks` | list of objects | required | The array's rows: they start at row 0 and follow on, each with at least one row, and hold the rows of `shape[0]` once each (below); an array cut into bricks takes them in runs ("Bricks", below). | `array.descriptor`, `chunk.rows` |
| `bricks` | three whole numbers | at the play level, only on an array of a field on a grid ("Bricks", below) | The cells of one brick along z, y and x, each from 1. Its presence needs `array_bricks@1` (rule 17), whatever it gives. | `chunk.brick`, `capability.undeclared` |

**A chunk at the source level**

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `source` | object | required | `{kind: "raw", resource, byte_offset, byte_length}`, the rows as little-endian bytes in C order; or `{kind: "npz_member", resource, member}`, the member `<member>.npy` of an `.npz` file, whose element type and shape are the descriptor's dtype and `[row_count, ...shape after the first]` (`npz.member`). `resource` is a path from the index's folder; `byte_offset` and `byte_length` are whole numbers; `member` is words. | `chunk.source`, `path.form`, `npz.member` |
| `resource` | | never | A source chunk gives its resource in `source`. | `chunk.source` |
| `row_start`, `row_count` | whole numbers | required | Its first row and its number of rows (at least one). | `chunk.rows` |
| `time_min_s`, `time_max_s` | times | see rule 1 | The times of its first and last rows. | `chunk.time` |
| `value_min`, `value_max` | numbers | on an array a scale is read from, where any of its values is read | The least and the most of its values that are read ("Each chunk's least and most", below). | `chunk.range` |
| `brick` | | never | A source package gives no bricks: the packager cuts them ("Bricks", below). | `chunk.brick` |

**A chunk at the play level**

| Field | Type | Required | What it means | Code |
| --- | --- | --- | --- | --- |
| `resource` | path | required | Its data file, from the index's folder. | `chunk.source`, `path.form`, `resource.entry` |
| `byte_offset`, `byte_length` | whole numbers | required | Where its rows lie in the file. `byte_length` is `row_count` times the bytes of one row (of an array cut into bricks, times its brick's cells: "Bricks"), and the chunk ends inside the file as `resources` gives its length, over bytes no other chunk names (rule 8). | `chunk.source`, `chunk.length`, `chunk.bounds` |
| `source` | | never | A play chunk has no source locator. | `chunk.source` |
| `row_start`, `row_count` | whole numbers | required | As at the source level. | `chunk.rows` |
| `time_min_s`, `time_max_s` | times | see rule 1 | As at the source level. | `chunk.time` |
| `value_min`, `value_max` | numbers | as at the source level | As at the source level, over the play chunk's own rows: the packager writes them for each chunk it cuts. | `chunk.range` |
| `brick` | three whole numbers | on each chunk of an array that gives `bricks` | The place of its brick along z, y and x ("Bricks", below). | `chunk.brick` |

A raw chunk at the source level is held to `byte_length` and its bounds as a play chunk is.

Invented numbers (the fixture `driven-shaft`: one array at both levels, and the other arm's chunk of the same array,
saved as an `.npz`):

```json
{"array_id": "speed-valid-s0", "dtype": "uint8", "byte_order": "little", "order": "C", "shape": [129, 1], "axes": ["sample", "entity"],
 "index_maps": {},
 "chunks": [{"source": {"kind": "raw", "resource": "data/native-0000.bin", "byte_offset": 3096, "byte_length": 129}, "row_start": 0, "row_count": 129, "time_min_s": 0.0, "time_max_s": 2.0}]}
```

```json
{"source": {"kind": "npz_member", "resource": "data/native-0000.npz", "member": "speed_valid_s0"}, "row_start": 0, "row_count": 129, "time_min_s": 0.0, "time_max_s": 2.0}
```

```json
{"array_id": "speed-valid-s0", "dtype": "uint8", "byte_order": "little", "order": "C", "shape": [129, 1], "axes": ["sample", "entity"],
 "index_maps": {},
 "chunks": [{"resource": "data/segment-0000-0000.bin", "row_start": 0, "row_count": 129, "byte_offset": 3096, "byte_length": 129, "time_min_s": 0.0, "time_max_s": 2.0}]}
```

The mask gives no least and most; the speed it masks does. Its play chunk, beside it in the same resource (the speed
is 64 in this segment, and its last row, masked, stores 0, which is not read):

```json
{"resource": "data/segment-0000-0000.bin", "row_start": 0, "row_count": 129, "byte_offset": 2064, "byte_length": 1032, "time_min_s": 0.0, "time_max_s": 2.0, "value_min": 64.0, "value_max": 64.0}
```

**Each chunk's least and most** (`docs/spatial_replay_v2/FIELDS.md`, "Storage", answer 4). A chunk of an array a
scale is read from gives `value_min` and `value_max`: the least and the most of its values that are read, a value
being read where its entry's mask is 1 (every value, where the entry names no mask) and, of a field's values, where
its grid's `present` mask is 1 too.

- **Both or neither.** A chunk none of whose values is read gives neither. No chunk gives one alone, and each is a
  number (`chunk.range`).
- **Compared as numbers**, so that `-0.0` and `0.0` are equal; the 64-bit number a key's JSON reads as is compared,
  with no tolerance (`chunk.range`).
- **With members,** the pair is over the whole chunk: every member of every entity (or element) read together, not a
  pair for each member.
- **A value that is not a number** never reaches it: a `float64` or `float32` array a place names holds only finite
  values, masked or not (`value.finite`, below), and an array with one is not read on, so no least or most is
  compared with its values; a NaN under a mask of 0 or of 1 is `value.finite` alone. The pair's own form (both or
  neither, each a number) is still held where the array is named.
- **Of 32-bit values,** the pair is of the 32-bit numbers read, as 64-bit numbers: a least or most written as the
  64-bit number they were rounded from is refused.
- **Which arrays give them.** A quantity's values that are numbers, with or without members, on entities (a
  population's members among them), a curve's points or a surface's faces or vertices (the `value` of a `quantity`
  track whose table entry above is `float64` or `float32`); a field's values on a grid, and each of its levels'
  values; and an exchange's amounts. Every other array a place names gives neither: a segment's times, a mask (an
  entry's, a level's or a grid's `present` mask), a phase, a quantity that is a category or a vector, a pose's
  position and orientation, a position, a direction, a curve's points and material coordinates, a material frame, a
  surface's vertices and its static arrays, a population's tables and an exchange's cells (`chunk.range`). The table
  "Which arrays give them" of `FIELDS.md` lists every one, with the lane's choices, which the lead confirmed on
  10 December 2026 (O9: those arrays give neither `value_min` nor `value_max`).
- **Where they are held.** That a chunk gives both or neither, as numbers, and none on an array that gives neither,
  wherever a place names the array; that they are the least and the most of its values read, where its rows are read
  (as a quantity's categories are held, rule 23). An array that nothing names is not held to them, as it is not to
  its time bounds (rule 1).
- **Who writes them.** The recorder at the source level and the packager at the play level, each from the values it
  writes; the fixtures' tool from its own. The recorder refuses a value that is not finite before it writes anything.
  The colour scale of a quantity of one number is read from them and from no resource. One member's own scale is not:
  the pair is the whole chunk's, so the reader reads the member's least and most from the arrays, at most 32 MiB of
  resources, and past that colours by its quantity's pair, which holds the member's values, and says so in the legend
  (`src/spatial/range.js`). The range's `count` is the number of values it read from the arrays, 0 where the index gave
  its ends.
- **The schema files** (`replay.schema.json`, `source_arrays.schema.json`) hold the pair's form, numbers both or
  neither, on every chunk of every array, named or not: a schema states one document's structure, and does not know
  which arrays a place names. The validators hold nothing of an array no place names.

**Bricks** (`FIELDS.md`, "Storage", answers 1, 4 and 6). At the play level an
array of a field on a grid may be cut into bricks along the grid's three axes: `bricks` on its descriptor, `[bz, by,
bx]`, the cells of one brick along z, y and x, each a whole number of at least 1; and `brick` on each chunk, `[kz, ky,
kx]`, the place of its brick. Only these give them (the name table's `bricked_roles`): a field track's `value` and
`validity`, each level's `value` and `validity`, and a grid's `present` mask; an array named in any other role, or one
whose axes are not `[sample,] z, y, x [, member]`, that gives them is refused (`chunk.brick`). A source package gives
none: the packager cuts them (`chunk.brick`). A run whose index has an array that gives `bricks` requires
`array_bricks@1` (rule 17), which the reader plays.

- **What `chunk.rows` holds of an array cut into bricks.** Its rows are the rows along the axes before the grid's: its
  samples, or one row (row 0, one row) for the static `present` mask. Its chunks take them in runs that follow on from
  row 0 and cover every row: each run is every brick once, in C order (z slowest, x fastest), and every chunk of a run
  gives the run's own `row_start` and `row_count`. A chunk whose rows do not follow on so is `chunk.rows`.
- **What `chunk.length` holds of it.** A chunk's bytes are its `row_count` times its brick's cells times the bytes of
  one cell (the dtype's, times the field's members): a brick at the grid's high edge holds only the cells there are,
  nothing padded. A chunk whose bytes are not so is `chunk.length`.
- **`chunk.brick`:** bricks that are not a whole number from 1 for each axis; a brick that is not three whole numbers
  within the grid's bricks, one given twice in a run, or one left out or out of order; and one brick of one row over
  4 MiB (the name table's `grid_limits.brick`, provisional).
- **Read through** the tools' validator's `unbricked` (an array read whole, such as a `present` mask) and
  `Index.rows_of` (a field's rows, one at a time), the reader's `brickPlace` and `unbricked`, and cut by the packager's
  `cut_bricks` (`tools/pack_fields.py`). Once its layout is held, an array cut into bricks is read as any
  array's values, in C order: its values, its mask, its least and most are held as written below.
- **The packager's grouping** of bricks into resources: each level by itself, and in it each saved time by itself, its
  bricks in C order, each value brick followed by its mask's, a new resource begun where the next would pass the
  target of about 4 MiB. A slice across z at one time fetches the resources that hold one layer of bricks.

**Choices of storage, each the lane's, confirmed as built by the lead on 10 December 2026** (O10; `FIELDS.md` and
`POPULATIONS.md` give their own answers):

- A map of an entity axis (`index_maps.entity`) is `array.descriptor`, the code of a descriptor's map, said once where
  the array is declared, whatever names it, and the array is not read on, as one whose map is wrong is not
  (`track.array` would reach only an array a track names and fits).
- The pair of an array no place names is not held, as its time bounds are not (rule 1); the schema files hold its form.
- A chunk none of whose values is read gives neither key, and one that gives them is refused (`chunk.range`), as the
  answer has it; a malformed pair is said where the array is named, and its values are not compared.
- A category gives no pair: its scale is its named numbers, and the reader gives them as its `codes`, with ends where
  the run saved any chunk of it.
- `array_bricks@1` is required by the key `bricks` wherever it stands, and a bricked array's chunks are in runs of
  rows, each run every brick once in C order ("Bricks").
- The recorder refuses a value that is not finite before it writes anything, masked or not.
- The fixtures' tool writes no map of an entity axis, whatever its caller hands in.

With members the pair is the whole chunk's, as answer 4 has it, and gives no member's own scale (agreed by the lead
on 9 December 2026, with a member's scale read from the arrays up to 32 MiB: "Who writes them", above).

**A data file** is read whole, no further than the length its entry in `resources` gives, and held to that length
(`resource.length`) and to its SHA-256 (`resource.digest`); an entry that gives a length over 1 GiB is not read
(`size.cap`); a source whose arrays pass 1 GiB has more than one data file, each array whole in one (the recorder
begins a further one where the next array would pass the cap, `data/arrays-0001.bin` and on). Every file `resources`
lists is read so, whether a chunk names it or not. A `float64` or `float32` array that a segment, a track or a
domain's epoch names holds only finite values (`value.finite`): a missing value is masked, never `NaN`. Neither
validator reads the values of an array that nothing names.

**A static array** has no `sample` axis and no time: a curve's material coordinates (`["point"]`); a surface's
epoch's `face_offsets` (`["face_bound"]`), `face_vertices` (`["face_vertex"]`) and `vertices` (`["vertex", "xyz"]`);
each column of a population's epoch's table (`["entity"]`; a seam's `["entity", "end", "xyz"]`); and a grid's
`present` mask (`["z", "y", "x"]`). None gives time bounds, at either level, and the packager carries each whole, cut
by no segment. Each is one chunk, but a `present` mask, which the packager may cut into bricks at the play level
("Bricks").

## The packaging report (`packaging_report.json`)

At the play level, where it is there, the validators read it as a JSON document, at most 8 MiB, with no path of a
machine (`json.invalid`, `size.cap`, `machine.path`; a link or a folder in its place, `path.link` or `path.kind`).
Nothing in it is read beyond that, and it may be absent. At the source level it is not read. `tools/pack_replay.py`
writes `packager` (`tool`, `version`), `source` (`experiment`, `manifest_sha256`), `target_bytes`, `runs` (for each run
its id, its segments, static arrays and bytes, and each array's dtype, shape and source locators, or that the packager
made it as a level), `omitted` and `converted`.

## Rules that cross fields

Each rule is held by both validators unless it says otherwise; each names its codes.

1. **Times are compared exactly, as 64-bit numbers.** No tolerance: `+0` and `-0` are one time, and the next 64-bit
   number after a time is another time. Held so: a segment's `support.start_s` and `support.end_s` against the first
   and last of its times (`segment.support`); a chunk's `time_min_s` and `time_max_s` against the times of its first
   and last rows (`chunk.time`); a complete run's valid interval against `time` (`view.completion`); an epoch's
   `start_s` against the `end_s` of the epoch before it, a domain's (`domain.field`) and a field's (`field.epoch`); an
   exact event's `time_s` against a segment's start or a held sample (`event.boundary`). Where two times differ, the
   sentence names both. Every chunk of an array that a segment or a track names gives both time bounds; the one chunk
   of a static array (a curve's material coordinates, a surface's epoch's arrays, a population's table) gives neither
   (`chunk.time`), and nor does a grid's `present` mask (`field.grid`); a chunk of an array that nothing names is not
   held to either.
2. **One boundary is one number** wherever rule 1 compares it. A lifetime's or a relationship interval's end that lies
   on a boundary is not compared with it.
3. **What breaks at an exact event.** For each `continuity` entry with `continuous: false`, the track's stream has a
   segment whose `support.start_s` is the event's `time_s`, or the track has an entry whose segment's times hold
   `time_s` and in which every array of the track's kind follows `hold` or `sample_only` (a pose's `position` and
   `orientation` both, an exchange's `cell` and `amount` both, a curve's `points`, every other kind's one array)
   (`event.boundary`). The times of a segment
   are those rule 15 lets be read. An event known only within an interval breaks no track (`event.interval`).
   `continuous: true` is not held.
4. **Event timing.** An exact event's `time_s` lies inside `[time.start_s, time.end_s]`, and its `sequence` is a whole
   number; no two exact events of the run have the same `time_s` and `sequence`. An interval event's `earliest_s` and
   `latest_s` lie inside the run's time, in order (`event.timing`).
5. **Lifetimes.** An entity is alive over `[birth_s, death_s)`. No unmasked sample of a track gives an entity a state
   at a time outside that (`lifetime.sample`). A segment's left-limit sample (its last, where
   `terminal_sample_role` is `left_limit`) is the state just before its time: an entity is alive there at its own
   death and not yet at its own birth. A row of a track on a domain's elements (a curve's points, a surface's
   vertices or faces) is a sample of the domain's entity where any of its elements is unmasked. A row of a field's
   track is a sample of its field's entity where any of its values is read, and a row of an exchange a sample of each
   body whose mask is 1 there. An entity with a `birth_s` or a `death_s` that is not `null` needs `lifetimes@1` in its
   view's `required_capabilities` (`capability.undeclared`). The entity of each face of a surface's epoch is alive
   throughout the epoch (`surface.entities`). A member of a population has the life its population's tables give it:
   held on the population's tracks and on its own, once the population is held; a member born or retired within the
   run needs `lifetimes@1` as an entity does.
6. **Masks.** An entry names its mask as `arrays.validity`, and each level of a field's track its own as `validity`.
   It is `uint8` over `[sample, entity]` (`[sample, point]` on a curve's points, `[sample, vertex]` or `[sample, face]`
   on a surface's, `[sample, z, y, x]` on a field's track, over its grid's cells or its level's), with as many rows as
   the segment's times and a place along its entity axis for each of the track's entities, in order (`track.array`;
   the axis is not mapped, rule 14), or, on a population's track, for each member of the entry's epoch
   (`population.track`). It has no `member` axis: the members of a quantity are given or missing together. It holds 0
   and 1 only (`mask.values`). An array, a mask too, belongs to one place: an array named by two places is refused
   (`array.shared`), so one mask serves one track in one segment. A grid's `present` mask is a static array of its own
   ("Fields given on a grid"; `field.grid`).
7. **Unit norms.** A unit vector or a unit quaternion lies within `1e-9` of norm 1 (`unit.norm`): in JSON, a static
   transform's and a mount's or rest's `orientation`, an `axis_in_mount`, a capsule's, a cylinder's, a ring's, a
   cone's and a helix's `axis`, a helix's `start`, and a step rule's `normal`; in `float64` arrays,
   every row of a pose's `orientation` and of a material frame's `orientation`, masked or not, and every unmasked row
   of a direction's `value`. The registry's bound for `float32` (`1e-5`) is used by no validator: no unit array may be
   `float32`.
8. **Digests.** At the play level, each run's entry gives `documents` for its view, its index, its events file where
   the view names one, and the document its provenance names, each by its path from the package's top
   (`document.missing`), and each file is those bytes (`document.digest`). A refused pick's entry does so for its file,
   and the manifest's `presentation` for the document of hints (`document.missing`, `document.digest`).
   At both levels, every entry of an index's `resources` is a path inside the package (`path.form`) with a whole
   length and a digest (`resource.entry`); every data file a chunk names is one of them (`resource.entry`), and a raw
   or play chunk ends inside its length (`chunk.bounds`; an `.npz` member is held by `npz.member` instead). No chunk
   shares bytes of its data file with another chunk, of its array or another's, and no two chunks name one member of
   one `.npz`: each chunk of such an overlap is `chunk.bounds`, said from the descriptors before any byte is read, and
   its array is not read on (F3, agreed by the lead on 10 December 2026; a play chunk's bytes are its span whatever
   else it gives). Every file
   `resources` lists, named by a chunk or not, is read no further than its length and is that length
   (`resource.length`) and that digest (`resource.digest`).
9. **Size caps**, held before a file is read: the manifest at most 1 MiB (1,048,576 bytes), the document of hints at
   most 256 KiB (262,144 bytes), every other JSON document at most 8 MiB (8,388,608 bytes) (`size.cap`; a refused
   pick's file, `refused.file`). A data file is read no further than the length its index gives (a longer file is
   `resource.length`), and an index that gives a data file a length over 1 GiB (1,073,741,824 bytes) is refused before
   the file is read (`size.cap`). A run's fields over all their levels, with their masks and their grids' `present`
   masks, are at most 4 GiB (4,294,967,296 bytes, the name table's `grid_limits.fields`, promoted as measured by the
   lead on 10 December 2026: `size.cap`), and
   one brick of one row at most 4 MiB (`chunk.brick`).
10. **Safe paths.** Every path a document names has the path form and stays inside the package (`path.form`). No file
    a document names, and no folder on the way to it, is a link (`path.link`); what it names is a plain file
    (`path.kind`); and it is there (`path.missing`): a path the system cannot reach (a part too long for it among
    them) and a file that cannot be read are files that are not there, in both validators (B4 of the lead's review,
    10 December 2026).
11. **No path of a machine** at either level, in any JSON document a validator reads: the manifest, each view, each
    index, each events file, each provenance document, each refused pick's file, the document of hints and the
    packaging report. Every string
    value and every key of an object, at any depth and in any list, is read for a root folder of a machine (`/home/`,
    `/mnt/`, `/Users/`, `/tmp/`, `/var/`, `/root/`, `/opt/`, `/srv/`, not preceded by an ASCII letter or digit, an
    underscore, a dot or a dash) or a drive letter (`C:\` or `C:/`, not preceded by an ASCII letter or digit)
    (`machine.path`). The pattern is the registry's `patterns.machine`, in ASCII classes in both validators.
12. **The engine's own names.** An entity type, the type of a population's members (`of.type`) or an event kind in the
    namespace `cells` is one the engine registered: `cells.rotor` (an entity type) and `cells.control_set` (an event
    kind). In a package whose manifest carries `example`, none is used, registered or not (`name.reserved`). A name
    that is not of the namespaced form is said by its own code only. A kind of event a physical approximation `sets`
    is held as an event's kind is. A piece a physical approximation names is held to its form alone and never looked
    up, whatever its namespace; in a package that carries `example`, none is in `cells` ("What models a part").
13. **A run id once**, across `runs` and `refused` together (`run.twice`).
14. **One array, one place.** An array is named by one place only: a segment's `time`, one role of one entry
    (including `validity` and `material`), one array of one level of a field's track, one role of one epoch of a
    domain (a surface's arrays, a population's table), or a grid's `present` mask (`array.shared`). Each array a track
    names fits its role: its dtype, its axes, its number of rows (its segment's times), its entity axis (as long as the
    track's entities, which are its places, in order; on a population's track, its epoch's members), its component
    axis, its point, vertex or face axis, its grid's axes, and its member and slot axes (`track.array`). Its
    descriptor's `array_id` is its key, and its chunks cover its rows once each, in order (`array.descriptor`,
    `chunk.rows`). A static array is one chunk (`track.array` for a curve's material coordinates; `surface.faces` and
    `surface.vertices` for a surface's epoch's; `population.table` for a population's table), and a grid's `present`
    mask is one chunk or cut into bricks (`field.grid`). Its map (`index_maps`) maps a component axis to its components
    and a curve's points to their ids, and no other axis: never an entity axis (`array.descriptor`, said where the
    array is declared, which is then not read on), nor a vertex, face, member, slot or grid axis (`track.array`); a
    level's arrays and a grid's `present` mask have no map (`track.array`, `field.grid`). A map of a `sample` axis is
    refused (`array.descriptor`, said where the array is declared, which is then not read on, as of an entity axis),
    so that this rule holds with no exception (O29, the lead, 10 December 2026). Each chunk of an array a scale is
    read from gives its least and most, and no chunk of another array a place names gives either ("Each chunk's
    least and most"; `chunk.range`).
    Only a field's arrays give `bricks`, and only at the play level ("Bricks"; `chunk.brick`).
15. **Times of a segment.** A segment's time array is declared, `float64`, of one axis with at least one row
    (`segment.time`) and finite (`value.finite`). It is read chunk by chunk, in order, and no further than the first
    thing wrong: a chunk's times increase strictly, and its first is after the `time_max_s` the chunk before it states
    (`time.increasing`); its `time_min_s` and `time_max_s` are its first and last times (`chunk.time`); the first
    chunk starts at the support's `start_s` and the last ends at its `end_s` (`segment.support`). Times with any of
    these wrong are not read on: no track's rows are held to them, and no sample in them breaks a track at an event.
16. **Segments in order.** A stream's segments are in time order with no overlap: each starts no earlier than the one
    before it ends, and not at that end where the one before includes it (`segment.order`). A segment whose last sample
    is a left limit excludes its right end (`segment.role`). A segment need not start where the one before it ends.
17. **Capabilities.** Each required capability, in the manifest and in each view, is one the contract defines; a
    reserved one is named as reserved (`capability.unknown`). An optional one that the contract does not define is a
    note (`capability.optional`). Each track's capability, by its kind (a quantity by its `association`), is in its
    view's `required_capabilities` (`capability.undeclared`). So is each of these, where the view has what needs it
    (`capability.undeclared`):
    - `sheet_geometry@1`: a domain of the kind `surface`;
    - `populations@1`: a domain of the kind `population`, or a track or a shape that gives `population_id`, whatever
      it gives;
    - `shape_forms@1`: a shape of the kind `ellipsoid`, `cylinder`, `ring`, `cone`, `box` or `helix`, or a shape that
      gives `see_through`;
    - `quantity_members@1`: a quantity that gives `members`;
    - `junctions@1`: a relationship of the kind `junction_from` or `junction_to`, a quantity that gives `directed`, a
      shape of the kind `segment`, or a population that gives `joins`;
    - `field_rule@1`: a field one of whose epochs gives the key `rule`, whatever it gives;
    - `field_grid@1`: a field one of whose epochs gives the key `grid`, whatever it gives;
    - `array_bricks@1`: an array of the run's index whose descriptor gives the key `bricks`, whatever it gives
      ("Bricks");
    - `body_model@1`: a view whose `body_models` lists at least one;
    - `lifetimes@1`: an entity that is born or retired, or a population with a member born or retired within the run
      (rule 5);
    - `events@1`: at least one event, in the view or in its events file;
    - `raw_binary@1`: at least one array in the run's index, at either level.

    Where a field needs a capability, its presence decides, whatever it holds: `see_through: false` needs
    `shape_forms@1` as `see_through: true` does. Every capability the manifest requires, every run's view requires
    too (`capability.scope`): a package requires only what every run requires. A run may require a capability it
    does not use. A refused pick has no view and is not held to it.
18. **Frames.** The frames form a tree rooted at `world` (`frame.parent`). A frame has one transform
    (`frame.transform`) and an origin (`origin.kind`). A frame driven by a pose and the pose track name each other,
    under one parent; a pose track lists only declared frames that it drives (`frame.track`). The one exception
    (answer 9):
    a pose track of a population gives its `parent_frame_id` and no `frame_ids`, and drives no frame
    (`population.track`; a frame that names it, `frame.track`); a shape of the population follows its tracks
    directly ("Populations"). A position or a direction track, and a vector quantity's
    `basis_frame_id`, name a declared frame or `world` (`track.field`, `quantity.field`).
19. **What a shape follows.** A shape's position track, direction track or curve track is of the right kind and records
    the shape's entity in the shape's frame, and a `surface` shape's domain is a surface of the shape's entity in the
    shape's frame (as "Shapes" says) (`representation.field`).
20. **Domains and epochs.** A track that names its domain (a curve; a surface that moves; a quantity on a surface's
    faces or vertices) names a declared one, of the track's one entity and of the kind its elements are of
    (`track.field`). Each of its entries names an epoch of that domain, lies inside that epoch's time (a segment that
    excludes its end may end where the epoch ends), and holds the epoch's number of points, or of vertices or faces
    (`track.epoch`). A material frame and a quantity on a curve's points lie on a declared curve track of the same
    entity and stream (`track.field`); in each segment the curve has points in, each names the curve's epoch
    (`track.epoch`) and lists the curve's point ids in the same order (`curve.material`). Each epoch of a surface gives
    its vertices exactly one way, a static array or the entries of one `surface` track (`surface.vertices`). An entry
    of a field's track names an epoch of its field given on a grid that holds its segment (`track.epoch`), and its
    arrays are of that grid's cells (`track.array`). An entry of a track of a population names an epoch of its
    population that holds its segment, and its arrays have that epoch's members along `entity` (`population.track`).
    An entry of an exchange is held to its grid epoch (`field.exchange`, `track.epoch`) and, of a population's
    members, to its population's epoch (`population.track`). No row of such an entry, nor of an entry on a domain's
    elements, is read until the entry is so held, every array of it fits its role and its policies are the
    contract's: an entry whose count is not its epoch's is said by the count's code alone. A level's arrays, a grid's
    `present` mask, a population's tables and a large sheet's are held to their counts before any of their values is
    read. An entry of a track on entities is read otherwise by the tools' validator ("Where the two validators
    differ").
21. **Completion.** Valid intervals lie inside the run's time, each in order; a complete run's one interval is its
    whole time; a partial run has at least one; a partial and a failed run give their reason in words
    (`view.completion`).
22. **Detail.** An entry's id stands once among the view's three lists; what it applies to is declared in the view; a
    view with a simulated or reconstructed track has a physical approximation (`detail.field`, `detail.applies`,
    `detail.physical`).
23. **Categories.** Every unmasked number a categorical array stores has a name in its quantity's `categories`
    (`quantity.category`).
24. **Run ids of the documents.** A view's `run_id` and an index's are the run's (`view.run`); an events file's is the
    run's (`events.file`); a refused pick's file's is its entry's (`refused.file`). A play index's `view` names the
    run's view (`index.field`).
25. **Segments inside the run.** Where the run's `time` and its `completion` can be read, every segment's support lies
    inside the run's time and inside one of its valid intervals: `start_s` and `end_s` both, as numbers, whichever of
    its ends the support includes (`segment.outside`). So a failed run with no valid interval holds no segment.
26. **Surfaces.** In each epoch of a surface, what joins what is backed by the arrays read: no count stands that the
    data does not back (`surface.faces`). Where its faces are entities, each face's entity is declared, stands once
    in the epoch and is alive throughout it, and a face id that two epochs both list names one entity in both
    (`surface.entities`). A surface that says it is flat has every vertex, static or sampled and unmasked, at one
    height (`surface.vertices`).
27. **Junctions.** An entity that is the `from` of a relationship of the kind `junction_from` or `junction_to` has
    exactly one of each, to two different entities that are not itself, over the same intervals (`junction.ends`). A
    quantity that says `directed` is of such entities only, or of the members of a population that joins another
    (`quantity.field`).

## The registry

`schema/spatial_replay/registry.json` is the whole name table, `names()` of the engine's module
`cells.records.spatial_replay_contract` (`src/cells/records/spatial_replay_contract.py`, which
`tools/lib/replay_contract.py` gives the tools); `src/spatial/contract.js` holds the same as `NAMES`, and a test holds
the three equal. Its entries:

- **Formats** (`formats`): `cells.experiment_package@3`, `cells.run_view@3`, `cells.source_arrays@3`,
  `cells.visualizer.replay@3`. The first replay path's (`first_path_formats`: `cells.experiment_package@1`,
  `cells.run_view@1`, `cells.visualizer.replay@1`) are read by no v2 validator, and named as such in the sentence of
  `manifest.format`, `view.format` and `index.format`. Those of revisions 1.6 and 1.7 (`earlier_formats`:
  `cells.experiment_package@2`, `cells.run_view@2`, `cells.source_arrays@2`, `cells.visualizer.replay@2`) are read by
  no validator of revision 2.0 either, and named as of an earlier revision in the sentence of `manifest.format`,
  `view.format` and `index.format`; the reader says of such a package that it no longer reads it.
- **`schema_version`**: `3.0.0`, as the fixtures and the packager write it; a validator reads any `3.x.y`.
- **Files**: `manifest_file` `experiment_package.json`; `report_file` `packaging_report.json`.
- **`levels`**: `source`, `play`. **`visibilities`**: `public`, `private`. **`completions`**: `complete`, `partial`,
  `failed`.
- **`origins`**: `simulated`, `reconstructed`, `prescribed`, `empirical`, `observed`, `illustrative`.
- **`instance_kinds`**: `individual`, `aggregate`, `context`.
- **`dtypes`**, each with the bytes of one element: `float64` 8, `float32` 4, `uint8` 1, `uint32` 4, `int32` 4.
- **`track_kinds`**: `phase`, `rigid_pose`, `position`, `direction`, `quantity`, `curve`, `material_frames`,
  `surface`, `field`, `exchange`, each with its capability in `track_capability` (the table of kinds above).
- **`interpolations`**: `sample_only`, `hold`, `linear`, `slerp`, `phase_linear`. Each kind allows its own (the
  table of kinds). A constant is a static array or a field, not a policy.
- **`quantity_roles`**: `state`, `rate`, `cumulative`, `categorical`, `diagnostic`. **`quantity_associations`**:
  `entity` (`entity_quantity@1`), `material_point` (`curve_quantity@1`), `face` and `vertex` (`surface_quantity@1`).
  **`quantity_field_capability`**: `members` (`quantity_members@1`), `directed` (`junctions@1`): what a quantity
  that gives the field requires.
- **`domain_kinds`**: `material_curve`, `surface`, `population`. **`domain_capability`**: `surface`
  (`sheet_geometry@1`), `population` (`populations@1`).
  **`material_coordinates`**: `reference_arc_length`, `normalized`, `index`.
- **`shape_capability`**: `ellipsoid`, `cylinder`, `ring`, `cone`, `box` and `helix` (`shape_forms@1`), `segment`
  (`junctions@1`): what a shape of the kind requires. **`see_through_capability`**: `shape_forms@1`.
- **`junction_kinds`**: `junction_from`, `junction_to`, in that order: the first end's, the second's.
  **`relationship_capability`**: each of the two (`junctions@1`). **`directions`**: `from_to`, `to_minus_from`,
  `from_minus_to`.
- **`event_timings`**: `exact`, `interval`. The validators test the two words themselves, not this list.
- **`length_units`**: `m`, `mm`, `um`, `nm`. **`quaternion_order`**: `xyzw`. **`component_axes`**: `xyz` is
  `x`, `y`, `z`; `xyzw` is `x`, `y`, `z`, `w`.
- **`lifetime_capability`**: `lifetimes@1`; **`events_capability`**: `events@1`; **`arrays_capability`**:
  `raw_binary@1` (rule 17).
- **`unit_norm_bound`**: `float64` `1e-9`, `json` `1e-9`, `float32` `1e-5` (rule 7).
- **`detail`**: the named fields of each list (the table under "Detail"); **`detail_stages`**: `source`, `packaging`;
  **`detail_applies`**: `tracks`, `entities`, `representations`; **`detail_physical_origins`**: `simulated`,
  `reconstructed`.
- **`limits`**: `manifest` 1,048,576, `json` 8,388,608, `resource` 1,073,741,824 bytes (rule 9); `whole`
  9,007,199,254,740,991, the largest whole number ("Forms"); `depth` 64, how deep a document nests at most ("Forms");
  `axes` 8, how many axes an array has at most (`array.descriptor`, said before any product of its shape is taken);
  `places` 16, how many paths of a machine are said of one document (those past them said in one last line, the 16
  those the reader walks first; every place of a number that is not finite is kept), these two agreed by the lead on 10
  December 2026; and `id` 256, how many characters an id has at most (the pattern's lookahead; an array's id and an
  entity's id by their length alone), agreed by the lead on 11 December 2026. Each is one line in the engine's table
  and the reader's copy.
- **`patterns`**: `id`, `namespaced`, `capability`, `path`, `sha256` and `words`, as "Forms" gives them; `version`
  (`schema_version`), `created` (`created_utc`), `category` (a category's number, `^(0|[1-9][0-9]*)$`) and `machine`
  (rule 11).
- **`source_kinds`**: `raw`, `npz_member`; **`byte_order`**: `little`; **`array_order`**: `C`.
- **`example_says`**: `Invented numbers · no run of Cells' engine`, the words every fixture writes in `example.says`.
  No validator compares `example.says` with it.
- **`engine_namespace`**: `cells`; **`cells_entity_types`**: `cells.rotor`; **`cells_event_kinds`**:
  `cells.control_set` (rule 12).
- **`comparison_kinds`**: `control` (its fields `control`, `changes`), `sweep`
  (`parameter_ids`) and `models` (`same`), each with what it says: the table of kinds under "Parameters and
  comparisons". A later kind is one more entry. **`no_unit`**: `1`, the unit of a parameter given words, or `true` or
  `false`. **`pair_kinds`**: `tracks`, `entities`. **`sweep_parameters`**: `1`, `2`, how many parameters a sweep is
  over.
- **`field_rule_capability`**: `field_rule@1`, what a field with an epoch that gives `rule`
  requires. **`field_ways`**: `rule`, `grid`, the keys by which an epoch gives a field's values, exactly one of them.
  **`rule_forms`**: `uniform` (its field `value`), `gradient` (`value`, `at`, `gradient`) and `step` (`below`,
  `above`, `at`, `normal`), each field with what it is (`number`, `triple`, or `unit`: three numbers that are a unit
  vector) and each form with its value at a place in words: the table under "Fields given by a rule". A later form is
  one more entry, and one branch of each evaluation. **`region_kinds`**: `everywhere` (no field) and `box` (`low`,
  `high`).
- **`range_keys`**: `value_min`, `value_max`, each chunk's least and most of an array a scale
  is read from. **`bricks_capability`**: `array_bricks@1`, what a run whose index has an array that gives `bricks`
  requires.
- **A field on a grid:** **`field_grid_capability`**: `field_grid@1`, what a field with an epoch that gives `grid`
  requires. **`field_vector_capability`**: `field_vector@1`, the name by which a field whose quantity gives
  `components` is refused (`field.field`). **`grid_keys`**: `shape`, `low`, `spacing`, `values_at`, `between`,
  `basis`, `arrays`, the keys a grid may give. **`grid_values_at`**: `cell`, `node`. **`grid_between`**:
  `sample_only`, `linear`. **`grid_axes`**: `z`, `y`, `x`, the axes of a grid's arrays after `sample`.
  **`grid_statics`**: `present`, the role of a grid's own static mask. **`bricked_roles`**: `value`, `validity`,
  `level value`, `level validity`, `present`, the roles whose arrays may give bricks ("Bricks"). **`level_factor`**:
  `2`, the first level's factor, each after it twice the one before. **`grid_limits`**: `values` 4,294,967,296 (a grid
  has fewer values), `brick` 4,194,304 bytes (one brick of one row), `fields` 4,294,967,296 bytes (a run's fields over
  all their levels, with their masks; promoted as measured, the lead, 10 December 2026), `held` 268,435,456 bytes
  (what the reader holds of a run's resources while a field is shown); `values`, `brick` and `held` provisional.
- **An exchange:** **`field_exchange_capability`**: `field_exchange@1`. **`exchange_amount_keys`**: `meaning`,
  `unit`, `positive`. **`exchange_positive`**: `from_field`, `to_field`. **`slot_axis`**: `slot`, the axis of an
  exchange's slots.
- **Populations:** **`populations_capability`**: `populations@1`. **`member_mark`**: `:`.
  **`member_number_pattern`** `^(0|[1-9][0-9]*)$` and **`member_number_limit`** 4,294,967,295: how a member's id
  writes its number. **`population_limit`**: 524,288, the most members an epoch's table holds (provisional).
  **`population_columns`**: each column of an epoch's table with its dtype (`numbers`, `parent`, `from` and `to`
  `uint32`; `birth_s`, `death_s` and `seam` `float64`; `born`, `retired`, `has_parent` and `has_seam` `uint8`).
  **`population_pairs`**: `birth_s` with `born`, `death_s` with `retired`, `parent` with `has_parent`.
  **`population_column_axes`**: `seam` over `entity`, `end`, `xyz` (every other column over `entity`).
  **`population_tracks`**: `position`, `direction`, `rigid_pose`, `phase`, `quantity`, `exchange`, the kinds of track
  that may name a population. **`population_shapes`**: `marker`, `sphere`, `capsule`, `heading_glyph` and the six
  forms, the kinds of shape that may.
- **A large sheet:** **`face_population_keys`**: `domain_id`, `epoch_id`. **`junction_fields`**: `joins`,
  `from_entity_id`, `to_entity_id`, `seam_origin`. **`junction_ends`**: `from` (`from_entity_id`), `to`
  (`to_entity_id`). **`junction_columns`**: `from`, `to`, `seam`, `has_seam`. **`seam_pair`**: `seam`, `has_seam`.
  **`seam_origin`**: `seam_origin`. **`seam_ends`**: `2`.
- **Summaries:** **`summary_keys`**: `population_id`, `statistic`, `of_track_id`, `q`, `where`.
  **`summary_statistics`**: `count`, `sum`, `mean`, `least`, `most`, `quantile`, `distribution`, each with whether it
  is of a track and what it says. **`summary_where`**: `box` (`frame_id`, `low`, `high`), `category` (`track_id`,
  `value`). **`bin_keys`**: `low`, `high`.
- **What models a part:** **`detail_physical_only`**: `label`, `pieces`, `parameters`, `reads`, `sets`, the fields
  only a physical approximation gives. **`piece_keys`**: `id`, `role`. **`piece_roles`**: `model`, `kind`, `law`,
  `operator`. **`piece_pattern`**: a piece's id ("What models a part"). **`detail_parameter_keys`**: `parameter_id`,
  `value`, `source`. **`reads_keys`**: `tracks`, `fields`. **`sets_keys`**: `tracks`, `event_kinds`.
- **Body models:** **`body_model_capability`**: `body_model@1`. **`body_model_keys`** and **`body_model_required`**:
  an entry's fields, and those it must give (all but `taxon`). **`body_origin`**: `illustrative`. **`body_ports`**:
  `pose`, `shape`, `turning`, `places`. **`body_port_keys`**: `pose` (`frame_id`), `shape` (`representation_id`,
  `stands_for`). **`turning_keys`** and **`turning_required`**: a turning part's fields, and those it must give (all
  but `state_track_id`). **`place_keys`**: `track_id`, `place`, `display`. **`leaves`**: `+axis`, `-axis`.
  **`feet`**: `mount`, `placed`. **`body_displays`**: `tint`, `beads`, `level`, each with the roles it takes and
  whether it needs a signed quantity. **`body_kinds`**: `rod_bacterium`, with what it requires, its shapes and
  surfaces, its roles and its places ("Body models").
- **`presentation`**: the document of hints ("How a package is first shown"): its `format` `cells.presentation@3`,
  its `file` `presentation.json`, its `limit` 262,144 bytes, its `keys`, and the keys and words of its opening, charts
  and camera presets (`opening_keys`, `opening_runs`, `sides`, `colour_keys`, `chart_keys`, `series_keys`,
  `chart_kinds`, `worked`, `pair_series`, `opened_charts`, `opened_series`, `preset_keys`), and of the four additions
  to an opening (`drawn`: `slice`, `level`, `volume`; `field_entry_keys`; `exchange_keys`).

### Capabilities

<!-- capabilities: written by tools/replay_schema.py; do not edit by hand -->
| Capability | A package that requires it holds |
| --- | --- |
| `raw_binary@1` | Arrays as little-endian binary resources with an index, each resource read whole and checked |
| `entity_quantity@1` | Scalar, categorical, or vector quantities on entities, on a stream |
| `events@1` | Exact events, and events located only within an interval |
| `phase_attachment@1` | An unwrapped phase track and a frame turned by it about a mounted axis |
| `rigid_pose@1` | Position and full orientation of a frame over time |
| `position@1` | Position of an entity over time, with no orientation |
| `direction@1` | A unit direction over time, drawn as a heading with no roll |
| `curve_geometry@1` | A centerline of fixed point count within a topology epoch |
| `material_frames@1` | An orientation at each point of a curve |
| `curve_quantity@1` | Quantities at the points of a curve |
| `sheet_geometry@1` | A surface of polygons with topology epochs, its vertices static or sampled |
| `surface_quantity@1` | Quantities on the faces or the vertices of a surface |
| `lifetimes@1` | Entities that are born or retired within the run |
| `shape_forms@1` | Six more forms of a shape (an ellipsoid, a cylinder, a ring, a cone, a box and a helix), and a shape drawn so that what lies inside it can be seen |
| `quantity_members@1` | Quantities of numbers over a named axis of members, each member with an id and a label, given or missing together |
| `junctions@1` | Junctions: entities that join two others, each end named by a relationship of its own kind, with how a quantity of them is signed, and a straight seam where the two ends share no edge |
| `field_rule@1` | A quantity in space, a field, given in an epoch by a rule of the contract's table (a uniform value, a gradient or a step), everywhere or in a box |
| `array_bricks@1` | Arrays cut into bricks along the axes of a grid, each chunk one brick of a run of rows, a brick at the grid's high edge holding only the cells there are |
| `field_grid@1` | A quantity in space, a field, given in an epoch on a regular grid of cells or of nodes, its samples on a track of kind field, with a static mask of where the medium is and coarser levels the packager makes |
| `field_exchange@1` | An exchange between bodies and a field given on a grid: for each body and each row, the cells it met since the row saved before and the amount that moved with each, signed |
| `populations@1` | Many like bodies as a population: a domain whose epochs each give a table of members in typed arrays, each member an entity whose id is the population's and its number, and tracks and shapes that name the population in place of its members |
| `body_model@1` | A view's body models: an entity that may be drawn with a viewer's model of a kind of body the registry names, its frames and tracks bound to the kind's ports, an illustration |
<!-- end of capabilities -->

**Reserved** (`reserved_capabilities`): none. A capability the contract does not define is refused by its name where
it is required (`capability.unknown`): `camera_presets@1` is such a one.

### Names the validators hold outside the name table

These are written in each validator's own code and are not in `registry.json`:

- The shape kinds and their fields (`SHAPES` in both validators, with the rule of each dimension in `DIMENSIONS` and
  `RULES` and each rule across dimensions in `ACROSS`), and the kinds of track with their arrays and interpolations
  (`TRACKS` in both): the tables above, which `tools/replay_schema.py` writes from the tools' validator's tables and
  checks.
- What each kind of domain counts and names (a class for each kind in both validators, named in `DOMAINS`): the
  epoch's fields `point_count`, `vertex_count`, `face_count`, `member_count`, `vertex_ids`, `face_ids`,
  `face_entity_ids`, `face_population` and `arrays`; a population's `of`, with its `type` and `label`; a surface's
  static roles `face_offsets`, `face_vertices` and `vertices` with their axes `face_bound`, `face_vertex` and `vertex`;
  and the axes `point`, `vertex`, `face` and `member` of a track's arrays.
- A helix's `hand`: `right`, `left`. The fields `members` (with `member_id` and `label`), `directed`, `see_through`
  and `flat`.
- The literals `world` (the root frame), `right` (the handedness), `rad` (a phase's unit), `left_limit` (the one
  terminal sample role), `refused` (a refused pick's status) and `run` (what `applies_to` may be in place of an
  object).
- The policies that need `max_gap_s` and `basis`: `linear`, `slerp`, `phase_linear` (`INTERPOLATED` in both).
- Of a field given by a rule: what its quantity does not give, `directed`, `sampled_from` and `summary` (`FIELD_NOT`
  in both), `components` (refused by the name table's `field_vector@1`), members beside a rule, and the role
  `categorical`; the fields of a field, `field_id`, `label`, `entity_id`, `frame_id`, `quantity` and `epochs`, of an
  epoch's rule, `form`, `region` and `origin`, and of a region, `kind`; a quantity's `sampled_from` with its
  `field_id`. The reasons an evaluation gives for no value, `outside_epochs`, `outside_region` and `grid`, are the
  evaluations' own (`field_value`, `valueAt`). Of a field given on a grid: the reasons for no value, `outside_grid`,
  `between_nodes`, `not_present` and `masked` (`grid_value`, `gridValue`), with the reader's `loading` where a value is
  not read yet, and the reader's own of a time, `unsaved`, `between_samples`, `gap`, `no_level` and `unread`; an
  entry's `levels`, each `{factor, value, validity}`, and an exchange's entry's `population_epoch`.
- Of storage: which arrays give each chunk's least and most (`gives_range`, `givesRange`: the `value` of a quantity
  whose table entry is `float64` or `float32`, a field's track's `value` and each of its levels' `value`, and an
  exchange's `amount`); the axis `entity`, which no map gives; the keys `bricks` of a descriptor and `brick` of a
  chunk; and the layout of bricks with its kinds of fault, `bricks`, `rows`, `outside`, `twice`, `missing` and `bytes`
  (`bricks_wrong`, `bricksWrong`).

## Where the two validators differ

- **Level.** The reader's validator reads play packages only, and refuses a source package as `manifest.level`. It
  never gives `npz.member`, and it does not refuse a recording reduction of the stage `packaging` (which a play
  package may hold).
- **Links and folders.** `path.link` and `path.kind` come, in the reader, from the resolver that reads the files: the
  folder resolver of the tools and tests (`tools/lib/package_folder.mjs`) gives them; the reader's resolvers for a
  page (`src/spatial/resolver.js`, over HTTP and over the files of a chosen folder) cannot see a link or a folder.
- **An integer of more than 4,300 digits.** The tools' validator's JSON reader refuses it (`json.invalid`, Python's
  limit on converting digits to an integer); the reader reads it as a number too large for 64 bits: `value.finite`
  where a number is held, and passed over in a field no validator reads. An integer past 2<sup>53</sup> is kept exact
  by the tools' validator and read as the nearest 64-bit number by the reader; the two can then judge an order of two
  such numbers differently. The mutation test makes neither.
- **The rows of a track on entities.** The tools' validator reads each array of an entry on entities as soon as it
  fits its role: its chunks' time bounds (`chunk.time`), a mask's values (`mask.values`) and its values
  (`value.finite`) are held even where another array of the entry does not fit, its policy is not the contract's, or
  its quantity's members cannot be had. The reader's validator reads an entry's rows only where every array fits, its
  policy is sound and its members can be had. Both refuse such a package; the tools' validator may say a code beside
  the reader's. This is main's behaviour for tracks on entities, which the lead kept, and kept for the promotion
  (O30, the lead, 10 December 2026: a later tidying is optional); an entry of a population's track, of a field's
  track, of an exchange or on a domain's elements is read by both only once it is whole and held (rule 20).
- **A document nested deeply** no longer divides them: both refuse a document nested more than 64 deep as
  `json.invalid`, measured on its text before it is parsed ("Forms"; O28, the lead, 10 December 2026: 64, the same
  in both, eight times the deepest document the contract makes and far below where either validator stopped). Before
  the cap neither capped a document's depth. Measured then on a play package of the fixture
  `gaps` with a list nested in a field no validator reads, in its manifest or in a view (Python 3.13.5, its limit on
  recursion 1,000; Node 24.17.0): the tools' validator reads a document nested 496 deep and stops from 497 deep, with
  Python's `RecursionError` and no report, as it searches the document for a path of a machine and for numbers that
  are not finite; its JSON reader alone reads 9,998 deep, so from 9,999 deep the document is `json.invalid` and the
  validator answers again. The reader's validator reads a manifest nested 2,022 deep and a view 2,021 deep, and throws
  (`RangeError`, its stack) one level deeper. The deepest document of every fixture, source and packed, and of
  Milestone 0's two recordings is 8 deep (a view, and a packaging report). The mutation test makes no such document.

Otherwise the two give one verdict and one set of codes: on the table of breaches, and on every package of the test
that makes the values of nine sound packages wrong one by one (`tests/spatial_replay.test.mjs`). Their sentences may
differ in their words, and the reader's validator says a problem once for each file and field.

**How the two are held together.** The table of breaches (`tests/spatial_replay.test.mjs`) holds both to one code on
each row, with at least one row for each code but one: `size.cap` of a run's fields over 4 GiB, which no package small
enough for the suite reaches. Its rows hold, among the rest, three arrays on a domain's elements (an array over no
elements, a mask of another number of places than its values, and a track on a domain, with a mask, of two entities:
`curve.material` or `track.epoch` for the first two, `track.field` for the third); rule 15 (where a segment's times
cannot be read, neither says anything of the rows of its tracks' arrays); and rule 20's count of an entry (a
population's mask one member wider than its epoch, a grid one cell shorter than its track's arrays, each with a 2 in the
mask and a wrong first time bound: each validator says the count's code alone). Outside the suite, both were run from
one tree over sweeps that made wrong in turn every value of the fixtures' play documents, every column of a population's
table, every brick, every chunk's first value of a field's arrays and every value of an exchange's arrays in their data
files; that added and took away keys of the indexes; and that gave arrays other shapes. No verdict and no set of codes
differed, and neither stopped ("The record of building" lists each sweep). Two things are held by rows and sound
variants alone, which no sweep makes: a summary narrowed to a category, and a sheet whose domains are listed the other
way round. A junction's ends across two epochs, and a face's id across two epochs read through members, are built in
both validators alike and exercised by nothing (`POPULATIONS.md`, "Built"). The engine's evaluation of a rule and the
reader's give the same 64 bits, which the suite holds as bits. Of every number of every fixture's play documents made a
number of JSON too large for 64 bits, every case a validator reads gives `value.finite`; those that do not are numbers
no validator reads (the packaging report's counts, an event's `state_change` values and its `source_resolution_s`), and
pass both alike. Where the number is read elsewhere too (an epoch's time that the run's completion holds, a chunk's
place that its least and most hold), the other place's code stands beside it, in both.

## What a validator does not hold

Everything below is asked of a package by the specification's sections 5 to 11 and is checked by neither validator.
A package that breaks it passes both.

**The package and the manifest (sections 5.1 to 5.7).**

- The canonical layout: where each document lies (`runs/<run-id>/...`), that a source package has no packaging
  report, and that a play package has no source index. A file that nothing names is not read.
- Any field the validators do not know, but in an object that names every field it may give: the document of hints
  ("How a package is first shown"), a view's `detail` (its three lists), a grid, a level of a field's track, an
  exchange's `amount`, a summary, a surface epoch's `face_population`, a population's table, and a body model with its
  ports. Anywhere else such a field is passed over, with no note. A view's `camera_presets` is such a field: a camera
  preset is the document of hints'. Some names are never passed over, whatever they hold, and need a capability where
  they stand (rule 17).
- That a package whose numbers are invented carries `example`.
- `licence` as an SPDX identifier (it is held as words); `example.made_by`, and `example.says` as the registry's
  words; the subjects' fields other than `id`, `label` and `taxon`; `judgement.summary.day` as a day (it is held as
  words); `provenance` beyond being
  an object.
- That repeats of one case differ in their seed alone, and what a parameter means beyond its label and its unit (a
  run's parameters and its replicate are held: "Parameters and comparisons").
- Of a comparison, which is the producer's statement: that a change named is the only difference between two cases;
  that two `world` frames are one where it says `same_world`; that two models were given the same inputs; that a
  control is a fair one. A comparison across two packages (words only).
- `created_utc` beyond its form; that a play package copies it from its source; that packaging one source with one
  packager revision gives the same bytes; the packager's revision in `provenance`. Each validator reads one package.
- A representation's `requires_capabilities` (not read), and the scope of an optional capability.
- That text is shown as text and that a link is offered only for an `https:` or `http:` address or a DOI: that is the
  viewer's, not a validator's.

**Identity, relationships and lifetimes (section 6).**

- An entity's optional scale, its population size and method for an aggregate, and that a context is identifiable as
  context.
- That nothing is alive outside the run's own time, beyond rule 25: samples are held to the lifetime alone.
- A relationship's kind as one of `part_of`, `located_in`, `attached_to`, `descends_from`, `connected_to` and
  `measured_from` (the two kinds of a junction are held: "Relationships"); its intervals in order, apart, and inside
  the run's time; a division's convention and its lineage.
- Of a junction: its times against its two ends' lifetimes; that no two junctions join one pair; whether its two ends
  share an edge of a surface; that a `segment` lies at its junction's ends, or that a segment's entity is a junction.
- Of a population (`POPULATIONS.md`): that a followed member's own track agrees with its row of
  the population's; that a parent was alive when its daughter was born, or that a member's parent is retired when it
  divides; that a population's `descends_from` relationships, where a run gives them, agree with its `parent` column;
  that an epoch is cut where its table changes much; and a member's number in a comparison's pair, which is taken by
  its form alone. Of a large sheet's junctions stated as a population: a junction's life against its two ends' lives;
  that each pair is named once; whether two cells a junction joins share an edge, and whether a seam lies at them. Of a
  summary recorded over a population: its numbers, which no validator works out again from the members' rows
  ("Summaries"). Of an exchange: that its amounts add up to anything, come out of the field's values or go into them,
  or lie near its bodies; that a slot not used is one (it is read as used where it gives an amount); and that a
  quantity `sampled_from` a field equals the field's value at the body's place (it is the run's own sample).

**Coordinates, poses and phase (section 7).**

- Which of a local and a world transform is authoritative where both are given.
- Frame composition, and the sign continuity of a pose's quaternions: the reader composes and interpolates; the
  validators hold each quaternion's norm only.
- That a lower precision converted to 64 bits is recorded as a recording reduction.
- That a phase is not reduced modulo 2π, that a conversion from turns is recorded, the direction and control events of
  a shaft, its reconstruction's metadata, and the `illustrative` mount of a model with an angle and no geometry.

**Geometry, material state and fields (section 8).**

- A curve's radius and its physical or visual status, beyond a tube's `radius` above 0.
- A domain's reference geometry and extent.
- A field's `attachment`, `geometry_configuration` and `validity` support (not read).
- Of a surface: which way round a face's vertices go (a reader draws both sides); that a face is flat, convex, or does
  not cross itself; that faces share edges consistently, or do not overlap; anything of the heights of a surface that
  does not say `flat: true`; that equal vertex ids in two epochs mean the same vertex, or equal face ids the same face
  where an epoch lists no face ids or no entities for its faces; that a change of epoch has an event; that a face's
  entity is related to the surface's own.
- Of the six forms: a helix's pitch against its tube (its coils may overlap); that a shape that says `see_through`
  has anything inside it; that a shape no run records is declared an illustration (an origin is held to its list of
  kinds only).
- Of a field given by a rule: that a rule's numbers are in its quantity's unit and lengths in
  the run's; that a field's entity is a medium, or its frame where the bodies are; that a quantity `sampled_from` a
  field holds the field's values at its entities' places (the engine's `field_value` gives a producer the rule's own);
  that a stream is cut where a field's epoch changes.

**Time, events and validity (section 9).**

- That a track continuous across a segment boundary holds the same value in the two boundary samples, even where an
  event says `continuous: true`; that where a producer saved one of the two, the other is masked.
- That a JSON number is written as the shortest text of its 64-bit number.
- That a left-limit segment is followed by a segment that starts where it ends.
- That `hold` is used only where a value holds throughout; `max_gap_s` and `basis` beyond their form.
- An event's affected tracks beyond those in `continuity`, its source resolution and its state change.
- The entries of `unavailable`.

**Quantities, evidence and detail (section 10).**

- A quantity's sign convention beyond `directed` on a quantity of junctions, its temperature where it is in `kBT`,
  and its validation status.
- That one `member_id` means the same on two tracks, and anything of a member beyond its id and its label.
- An origin's reconstruction metadata and the components it depends on (`provider_ref`, `says` and the like are not
  read).
- That a synthetic package says in a physical approximation that its numbers are invented; that a reduction is stated
  nowhere but `detail`; that the packager's entries are added and the source's left as they were.
- The evidence: the provenance's document is read only as JSON, under its cap, with no path of a machine.

**Binary storage (section 11).**

- That a chunk carries no `segment_id` and a descriptor no mask reference: such a field is passed over.
- The values, time bounds, and least and most of an array that nothing names (its descriptor and chunks are held, and
  the file its chunks lie in is read).
- That a chunk's least and most are written as the shortest text of their 64-bit numbers, or that a play chunk's pair
  lies within its source chunk's: each is held against its own values read.
- The size of a play resource, beyond the cap of a data file.

## Where the validators hold otherwise than the specification

Nothing is known to.

## What revision 2.0 changes from revision 1.7

Revision 2.0 breaks with revision 1.7. Its four formats are `@3` and its `schema_version` is `3.x.y`. A document of
revision 1.6 or 1.7 (`@2`, the name table's `earlier_formats`) is refused by its format (`manifest.format`,
`view.format`, `index.format`) and named as of an earlier revision, and nothing of it is read on; the reader says of
such a package that it no longer reads it. Each name revision 1.7 added (a shape's `see_through`, a quantity's
`members` and `directed`, a relationship's kinds `junction_from` and `junction_to`, a curve's material coordinates in
one chunk) is held at revision 2.0 as it was.

| What a package may carry | At revision 1.7 | At revision 2.0 |
| --- | --- | --- |
| Its formats and `schema_version` | `@2`, `2.x.y` | `@3`, `3.x.y`; an `@2` document refused by its format, and named (`manifest.format`, `view.format`, `index.format`; `manifest.version`) |
| The manifest's `parameters` and `comparisons`; a run's `parameters` and `replicate` | Not read | Required (the lists may be empty: `manifest.field`; a run's `parameters` an object: `run.parameters`), and held ("Parameters and comparisons": `run.parameters`, `comparison.field`, `comparison.case`, `comparison.change`, `comparison.sweep`, `comparison.pair`) |
| A view's `fields`; a quantity's `sampled_from` | Not read | `fields` required (`view.field`); a field given by a rule needs `field_rule@1`, one given on a grid `field_grid@1` ("Fields given by a rule", "Fields given on a grid": `field.field`, `field.epoch`, `field.rule`, `field.grid`, `field.level`); `sampled_from` names a declared field (`field.field`) |
| A chunk's `value_min` and `value_max` | Not read | Required on each chunk of an array a scale is read from where any of its values is read; refused on any other ("Each chunk's least and most": `chunk.range`) |
| An array's `index_maps.entity` | Held equal to its track's `entity_ids` (`track.entity`) | Refused (`array.descriptor`): a place along an entity axis is the track's own `entity_ids`, in order |
| An array's `index_maps.sample` | Held to its form, one id for each place, and passed over | Refused (`array.descriptor`, rule 14; O29) |
| A JSON document nested more than 64 deep | No cap | `json.invalid` ("Forms"; O28) |
| An array's `bricks` and its chunks' `brick` | Not read | Needs `array_bricks@1`; only a field's arrays, at the play level ("Bricks": `chunk.brick`, `chunk.rows`, `chunk.length`) |
| A domain of the kind `population`; a track's or a shape's `population_id`; a member's id | The domain refused (`domain.field`); the rest not read | Needs `populations@1` ("Populations": `population.table`, `population.track`, `population.shape`, `entity.id`) |
| A large sheet: a surface epoch's `face_population`, a population that `joins` | Not read | Held (`surface.entities`, `population.table`); one that joins needs `junctions@1` |
| A quantity's `summary` | Not read | Held ("Summaries": `quantity.summary`) |
| A track of the kind `field` or `exchange` | Refused (`track.kind`) | Needs `field_grid@1` or `field_exchange@1` ("Fields given on a grid", "An exchange between bodies and a field": `field.exchange`, `track.array`, `track.epoch`); a run's fields over 4 GiB are `size.cap` |
| A view's `body_models` | Not read | Needs `body_model@1` ("Body models": `body.model`) |
| A physical approximation's `label`, `pieces`, `parameters`, `reads`, `sets`; a taxon | Not read | Held ("What models a part": `detail.field`, `name.reserved`); a taxon, where given, a whole number from 1 (`manifest.field`, `entity.field`, `body.model`) |
| The manifest's `presentation` | Not read; a view's `camera_presets` passed over | The document of hints, read and held ("How a package is first shown": `document.missing`, `document.digest`, `presentation.dropped`); a view's `camera_presets` still passed over |
| A number of JSON too large for a 64-bit number | Said by its field's own code | `value.finite`, wherever a validator reads a number; in the document of hints, the note `presentation.dropped` |

Large fields change no rule of the contract: the tools' validator reads a field's rows one at a time and keeps its
data files under a budget, and the reader's whole check reads them a row at a time, in steps, and draws a field's row
only once its own checks pass. Each capability revision 2.0 defines (`field_rule@1`, `array_bricks@1`,
`field_grid@1`, `field_exchange@1`, `populations@1`, `body_model@1`), named as an optional capability, was a note at
revision 1.7 (`capability.optional`) and is none now.

### What revision 1.7 holds that revision 1.6 passed over

The status line at the head names these five cases; revision 2.0 holds each as revision 1.7 does. The engine's lead
agreed each before revision 1.7 was promoted (`docs/spatial_replay_v2/SURFACES.md`, answers 6 and 10; `SHAPES.md`),
so that no reader passes over a sign, a member, a seam or a see-through shape in silence.

| What a package may carry | At revision 1.6 | At revision 1.7 |
| --- | --- | --- |
| A shape's `see_through` | Not read | Needs `shape_forms@1` (`capability.undeclared`); with it, `true` or `false`, on a shape that has an inside (`representation.field`) |
| A quantity's `members` | Not read | Needs `quantity_members@1` (`capability.undeclared`); with it, a list of members, and one more axis of its values (`quantity.field`, `track.array`) |
| A quantity's `directed` | Not read | Needs `junctions@1` (`capability.undeclared`); with it, one of three words, on a quantity of junctions (`quantity.field`) |
| A relationship of the kind `junction_from` or `junction_to` | Read as any kind: words | Needs `junctions@1` (`capability.undeclared`); with it, exactly one of each from its junction, to two different entities, over the same intervals (`junction.ends`) |
| A curve's material coordinates in more than one chunk | Read | Refused (`track.array`): a static array is one chunk |

## The codes

The tools' validator (`src/cells/records/spatial_replay_validate.py`) prints them with
`python3 -I tools/check_replay_package.py --codes` (with `--json`, as an
object). Each problem's sentence names its file and its field; the words here say what each code means. A problem
makes a package unreadable; a note does not.

<!-- codes: written by tools/replay_schema.py; do not edit by hand -->
| Code | Kind | What it means |
| --- | --- | --- |
| `path.missing` | problem | A file the package names is not there. |
| `path.link` | problem | A file is a link: a package holds its files itself, and no link is followed. |
| `path.kind` | problem | What a path names is not a plain file. |
| `path.form` | problem | A path is not relative, or has a `..` part, an empty part or a character outside letters, digits, dot, dash and underscore. |
| `size.cap` | problem | A file is larger than this reader's cap for its kind, or its index gives a data file a length over the cap, and is not read; or a run's fields over all their levels, with their masks, are over 4 GiB. |
| `json.invalid` | problem | A document is not UTF-8 JSON, holds NaN or Infinity, or nests deeper than 64. |
| `machine.path` | problem | A package holds a path of a machine. |
| `manifest.format` | problem | The manifest's format is not cells.experiment_package@3; a file of the first replay path, or of an earlier revision of this contract (@2), is named as such. |
| `manifest.version` | problem | A document's schema_version is not 3.x.y. |
| `manifest.level` | problem | The manifest's level is neither source nor play. |
| `manifest.field` | problem | A required field of the manifest is missing or of the wrong type, or a subject's taxon is not a whole number from 1. |
| `manifest.judgement` | problem | experiment.judgement does not give `judged` as true or false, or gives an answer without a judgement, or a judgement without its answer, its summary (count, day and tag) and its source. |
| `manifest.visibility` | problem | The manifest's visibility is neither public nor private. |
| `manifest.licence` | problem | The manifest states no licence. |
| `manifest.example` | problem | The manifest's `example` does not say in words that its numbers are invented. |
| `capability.form` | problem | A capability, required or optional, is not written <name>@<major>: a name of lower-case letters, digits and underscores from a letter, and a whole major version from 1. |
| `capability.unknown` | problem | A required capability is not one this contract defines; a reserved one is named as reserved. |
| `capability.optional` | note | An optional capability is not one this contract defines: what needs it is left out. |
| `presentation.dropped` | note | The document of hints on how the package is first shown (cells.presentation@3) says something it may not: a format or version not the contract's, a field it does not name or of the wrong type, an id used twice, both run_ids and comparison_id, a run, a comparison or a preset that is not declared, a time outside the valid intervals of the run it is held against or with no such run, a camera preset that fails its tests, a chart with no series, a worked other than rate or turns, a pair of other than two series, or a scale. The document is dropped whole, and the package plays as if it had none. |
| `capability.undeclared` | problem | A run holds a track or a domain whose capability it does not require (a surface: sheet_geometry@1), a quantity that lists members (quantity_members@1), a relationship of a junction's kinds, a quantity that says how it is signed (directed) or a segment (junctions@1), a shape of a form that needs one or a shape that says see_through (shape_forms@1), a field with an epoch that gives a rule (field_rule@1) or a grid, or a track of kind field (field_grid@1), a track of kind exchange (field_exchange@1), an array whose descriptor gives bricks (array_bricks@1), a domain of the kind population or a track or a shape that names a population (populations@1), a population that joins another (junctions@1), a view that lists body models (body_model@1), an entity or a member of a population born or retired within it, an event or an array, and does not require lifetimes@1, events@1 or raw_binary@1 for it. |
| `capability.scope` | problem | The manifest requires a capability that one of its runs does not require: a package requires only what every run requires. |
| `run.entry` | problem | A run's entry in the manifest is missing a field, or names both or neither of source_arrays and replay for its level. |
| `run.twice` | problem | Two runs of the manifest, or a run and a refused pick, or two refused picks, have one id: a run id stands once across runs and refused. |
| `refused.field` | problem | A refused pick's entry is not a run id, a case id and a path inside the package; or its file lies in the folder of a run's view (a refused pick has no view); or two entries name one file. |
| `refused.file` | problem | A refused pick's file is not a JSON object under the cap with the entry's run id, the status refused and its reason in words. |
| `document.missing` | problem | A play manifest does not give the length and digest of one of a run's documents, of a refused pick's file or of the document of hints. |
| `document.digest` | problem | A document's bytes are not the length or the SHA-256 the play manifest gives. |
| `run.parameters` | problem | An entry of the manifest's parameters is not a parameter_id of its own with a label and a unit in words; or a run's or a refused pick's parameters are not an object whose every key is a declared parameter and every value a number, words, or true or false; or the runs and refused picks of one case do not give the same parameters; or a parameter that any of them gives words, or true or false, for has another unit than "1"; or a replicate is not a whole number from 0, is missing where its case has more than one run or pick, or stands twice in its case; or a physical approximation gives a parameter the manifest does not declare, or a value that is not a number, words, or true or false. |
| `comparison.field` | problem | A comparison is not an object with an id of its own, a kind of the table with that kind's fields and no other kind's, a label and what it says in words; or same_world is not true or false; or aligned_at is not an event kind and a whole number n from 0, or a run of one of its cases has no more than n exact events of that kind (a case that is a refused pick alone has no run, and is not held to it). |
| `comparison.case` | problem | A comparison does not name at least two cases, each once, each the case of a run or of a refused pick; or a control's control is not one of them. |
| `comparison.change` | problem | A change of a control is not an object that names one of its cases other than the control and says in words what was changed, with lists of ids where it gives event_ids or track_ids; or a case other than the control has no change; or a change's parameter is not declared, or does not have different values in the case and in its control (a case with no run gives its value in its refused pick's parameters); or a change's events are not events of every run of its case and of no run of the control, or its tracks not tracks of every run of its case (a refused pick has none, and that is no breach). |
| `comparison.sweep` | problem | A sweep's parameter is not declared; or a run or a refused pick of one of its cases gives no number for it (true and false are none); or two of its cases give the same point. |
| `comparison.pair` | problem | A comparison's pairs are not tracks and entities, each a list of objects that give an id for each of at least two of its cases; or a run of one of those cases does not declare the track or the entity it is given; or paired tracks are not of one kind, or paired quantities not of one unit, word for word, and one role. |
| `view.format` | problem | A run's view is not cells.run_view@3; a view of the first replay path, or of an earlier revision of this contract (@2), is named as such. |
| `view.run` | problem | A document's run_id is not the id of the run that names it. |
| `view.field` | problem | A required section or field of a view is missing or of the wrong type. |
| `view.time` | problem | The run's time range is not two finite numbers in order. |
| `view.completion` | problem | The run's completion is not complete, partial or failed with its valid intervals inside the run's time, or a partial run has no valid interval, or a partial or failed run gives no reason in words. |
| `view.coordinates` | problem | The coordinates are not right-handed with a known length unit and quaternions as x, y, z, w. |
| `frame.id` | problem | A frame's id is empty, used twice, or is `world`, which is the root and is never declared. |
| `frame.parent` | problem | A frame's parent is not a declared frame or `world`, or the frames form a cycle. |
| `frame.transform` | problem | A frame does not have exactly one of a static transform, a pose track and a phase attachment. |
| `frame.track` | problem | A frame is driven by a track that is not declared or is of the wrong kind (a heading is never a full pose), or a pose track and the frames it drives do not name each other under one parent; or it is driven by a population's pose track, which drives no frame. |
| `unit.norm` | problem | A unit vector or a unit quaternion, in a document or stored in an array, is further from norm 1 than the contract's bound (a masked direction is exempt). |
| `entity.id` | problem | An entity's id is empty or used twice, or is of a member's form for a population the view declares (its id and a colon), which no declared entity has; or a member's id, where an entity's id is taken, does not write its number the one way (the decimal digits of a uint32, with no sign and no leading zero but 0's own), or writes a number that stands in no table of its population. |
| `entity.field` | problem | An entity's type is not <namespace>.<word>, or its instance kind, lifetime or frame is not valid, or its taxon is not a whole number from 1. |
| `name.reserved` | problem | An entity type, an event kind or a kind of event a physical approximation sets is in the namespace `cells`, the engine's own, and is not a name the engine has registered; or it, or a piece a physical approximation names, is in a package whose numbers are invented, which never speaks for the engine. |
| `lifetime.sample` | problem | A track gives an entity an unmasked sample at a time outside its lifetime: there is no state outside a life. A member's lifetime is read from its population's table, on the population's tracks and on its own. |
| `relationship.field` | problem | A relationship names an entity that is not declared, or its intervals are not valid. |
| `junction.ends` | problem | An entity that has a relationship of the kind junction_from or junction_to (a junction) does not have exactly one of each, over the same intervals, to two different entities, neither of them itself. |
| `representation.field` | problem | A shape's id is used twice, or it names an entity or a frame that is not declared, or its kind or its dimensions are not valid or do not hold together (a ring's or a helix's tube thinner than its radius, a helix's start across its axis, a segment's two ends one place), or it says see_through other than as true or false or where it has no inside, or a position where its kind has none (a segment), or a track it follows is not one of the right kind that records its entity in its frame. |
| `origin.kind` | problem | An origin of a track, a frame, a shape or an event is missing, or is not one of simulated, reconstructed, prescribed, empirical, observed and illustrative. |
| `body.model` | problem | A view's body models are not a list of entries of body_model_id, entity_id, kind, ports, origin and taxon, each once; or an entry names an entity the view does not declare, or one another entry names, a kind the registry does not name, a port the kind does not have, or leaves out a port the kind requires; or a port binds what the registry does not allow (the pose's frame is not the entity's frame moved by a rigid pose; the shape is not one of the entity's in that frame of a form the kind accepts, or stands for a surface the kind does not list; a turning part's frame does not hang from the pose's frame by a phase, is bound twice, is not its entity's, or stands on a mount the run declares an illustration with foot mount; a role, a way it leaves, a foot, a place or a display is not the kind's; a quantity is not of the body or of a bound part, or not of a role the display takes, or beads on one that is not signed or directed, or a category); or its origin is not illustrative; or its taxon is not a whole number from 1. |
| `detail.field` | problem | A view's detail does not hold exactly its three lists, or an entry of them has no id of its own, no applies_to of the run or of named tracks, entities and shapes, or no words of what it says, or a named field of the wrong type; or a stage is given outside the recording reduction, or a source package states a reduction of the packaging; or a physical approximation's label, pieces, parameters, reads or sets is not of its form (revision 2.0, step 8), or one of them is given on another list, or a parameter's value is not its run's. |
| `detail.applies` | problem | A declaration of detail applies to a track, an entity or a shape the view does not declare. |
| `detail.physical` | problem | A view with a simulated or reconstructed track declares no physical approximation. |
| `stream.id` | problem | A stream's id is empty or used twice, or a segment's id is used twice in its stream. |
| `segment.time` | problem | A segment's time array is not declared, or is not one axis of 64-bit numbers. |
| `segment.support` | problem | A segment's support does not start at its first time and end at its last, as the same 64-bit numbers. |
| `segment.order` | problem | A stream's segments are not in time order, or two of them overlap. |
| `segment.role` | problem | A segment that ends in a left-limit sample includes its right end, or its role is not known. |
| `segment.outside` | problem | A segment's support does not lie inside the run's time and inside one of its valid intervals. |
| `time.increasing` | problem | A segment's times are not finite and strictly increasing. |
| `track.id` | problem | A track's id is empty or used twice. |
| `track.kind` | problem | A track's kind is not one of the contract's, or is one this reader does not read yet. |
| `track.stream` | problem | A track's stream is not declared. |
| `track.segment` | problem | A track gives an entry for a segment its stream does not have, or two entries for one segment. |
| `track.entity` | problem | A track names an entity that is not declared, or one twice. |
| `track.array` | problem | A track's array is not declared, or its dtype, shape, component axis or member axis (as long as its quantity's members, and not mapped) does not fit the track and its segment, or a static array it names (a curve's material coordinates) is not of its form in one chunk; or a field's array or a level's is not of its grid's cells (each axis of a level divided by its factor, rounded up) and its field's members; or an exchange's cells, amounts and mask are not [rows, bodies, slots] with a slot at least, the same with its field's members last, and [rows, bodies]. |
| `track.interpolation` | problem | A track's interpolation is not allowed for its kind, or gives no largest gap and basis where it interpolates. |
| `track.field` | problem | A required field of a track is missing or of the wrong type; or a field's track names no declared field, a field whose samples another track holds, or entities other than its field's one entity. |
| `array.shared` | problem | An array is named by two entries: an array belongs to one segment through the one entry that names it. |
| `mask.values` | problem | A validity mask holds a value other than 0 and 1. |
| `quantity.field` | problem | A quantity does not say what it means, its unit, whether it is a state, a rate, a total or a category, a category's names, or where it lies (entity, material_point, face or vertex); or a vector does not give its components as x, y, z and a declared frame (or world) they are in; or a quantity lists members other than as a list of at least one, each a member_id once and a label in words, or lists them on a vector or a category; or a quantity says how it is signed (directed) other than as from_to, to_minus_from or from_minus_to, or on a category or a vector, or on a track with an entity that is no junction (a declared entity with a junction's relationships, or a member of a population that joins another) or of a population that joins none. (A summary over a population is quantity.summary's.) |
| `quantity.category` | problem | A categorical quantity stores a number that has no name in its categories (a masked one is exempt). |
| `domain.field` | problem | A domain has no id of its own, a kind this reader does not read, an entity or a frame that is not declared, or topology epochs that are not in time order inside the run without gaps or overlap, each with an id, its start, its end (null: the run's end) and what its kind counts (a curve's points; a surface's vertices and faces, the ids of each where it lists them, and its arrays of what joins what; a population's members, from 1 to 524,288, and its table's arrays); or a surface says whether it is flat other than as true or false; or a population's entity is not a declared entity of the instance kind context, or it does not say what each member is (of: a type written <namespace>.<word> and a label in words). |
| `track.epoch` | problem | A segment of a track on a domain's elements (a curve's points; a surface's faces or vertices) names no epoch of its domain, lies outside its epoch's time, holds another number of elements than its epoch, or names another epoch than the track whose elements it shares does in that segment (or that track has none there); or a segment of a field's track names no epoch of its field given on a grid, or lies outside its epoch's time; or a segment of an exchange lies outside its grid epoch's time. |
| `curve.material` | problem | A curve's material coordinates are missing where its coordinate needs them (or given where it is the point's index), do not increase strictly (a normalized one: from 0 to 1), or an array over its points does not list the same point ids in the same order. |
| `surface.faces` | problem | A surface's epoch does not say what joins what as the contract does: face_offsets and face_vertices static uint32 arrays of their form, each one chunk, the offsets from 0, up by at least three for each face, to the length of face_vertices; no more vertices than face_vertices has places; each face's vertices the epoch's own, none twice in one face; and every vertex on a face. |
| `surface.vertices` | problem | A surface's epoch does not give its vertices exactly one way: a static float64 array over [vertex, xyz] in one chunk, with a row for each of its vertices, or the entries of one track of kind surface that name the epoch; or a surface that says it is flat has a vertex, static or sampled and not masked, at another height (z in its frame, as a 64-bit number) than the others. |
| `surface.entities` | problem | A surface's epoch does not name one declared entity for each face, each once (face_entity_ids), or one of them is not alive throughout the epoch; or a face id that two of its epochs both list names another entity in the later one, a member where an epoch names a population for its faces. Or a surface's epoch names the population its faces are the members of (face_population, a large sheet's) other than as an object of its domain_id and epoch_id, beside face_entity_ids, or names no population and epoch of it that the view declares; or that epoch has another number of members than the surface's epoch has faces, or its time does not hold the surface's epoch's; or one of its members is not alive throughout the surface's epoch. |
| `population.table` | problem | An epoch of a population does not give its table as the contract does: numbers, a static uint32 array of member_count rows in one chunk, strictly increasing; and each of the other columns with the one it pairs with (birth_s with born, death_s with retired, parent with has_parent), static arrays of the same rows and of their dtypes, their flags 0 and 1; a birth strictly before its death where a member is both born and retired within the run; a parent that is not the member's own number; every member alive at some time in its epoch. Or a member that stands in two epochs has another birth, death, parent or end in one; or a parent is no number of the population. Or, of a large sheet's junctions: a population gives the columns from, to, seam or has_seam, or from_entity_id or to_entity_id, and joins no other population; or it joins itself or one the view does not declare; or an end of its junctions is not given exactly one way, its column (a uint32 number of the population it joins) or its constant (one declared entity); or a junction has both its ends at one member, or an end at no number of the population it joins; or a seam (float64 over [entity, end, xyz], with has_seam) has its two places at one place. |
| `population.track` | problem | A track gives both entity_ids and population_id; or its population_id names no declared population; or a track of a population is of a kind other than a position, a direction, a pose, a phase or a quantity on its entities; or a pose of a population gives frame_ids, or no parent_frame_id (it drives no frame); or an entry of it names no epoch of the population, lies outside its epoch, or has arrays of another number of places along entity than its epoch's member_count. |
| `population.shape` | problem | A shape gives both entity_id and population_id; or its population_id names no declared population; or a shape of a population is of a kind that is not drawn for each member (a marker, a sphere, a capsule, a heading glyph, or one of the six forms), is not placed by exactly one of a position track and a pose track of that population in its frame, or follows a direction track that is not one of that population in its frame (a heading glyph follows one, and a form with an axis may). |
| `quantity.summary` | problem | A quantity's summary over a population is not an object of population_id, statistic, of_track_id, q and where; or it names no population the view declares; or its track is not a quantity of that population's own entity alone; or its statistic is none of count, sum, mean, least, most, quantile and distribution; or it names a quantity it is of where it is a count, or none, or one that is not a quantity of one number for each member of the population, where it is not; or it gives q (from 0 to 1) other than where it is a quantile; or its where is not a box of a declared frame, its low below its high in each part, or a number a categorical quantity of the population names; or it is a distribution whose bins, its quantity's members, do not each give low below high, in order and not overlapping, or another statistic that is not one number. Or a member of a quantity that is no distribution gives a bin's low or high. The numbers recorded are not worked out again. |
| `field.field` | problem | A field has no id of its own among the view's fields, no label in words, or an entity or a frame that is not declared; or its quantity gives what a field has not (a sign, sampled_from, or the role of a category), members beside an epoch given by a rule, or components (a vector field, field_vector@1, which is not designed); or a quantity's sampled_from does not name a declared field of the same unit, word for word, or stands on a quantity that is not one number on each of its track's entities. |
| `field.epoch` | problem | A field's epochs are not a list of at least one, in time order inside the run with no gap and no overlap, each with an id of its own, its start_s and its end_s (null: the run's end, the last only), as a domain's are; or an epoch does not give exactly one of rule and grid. |
| `field.grid` | problem | An epoch's grid gives a key a grid does not give, or no shape of three whole numbers from 1 with fewer than 2**32 values, no low corner of three numbers, no spacing of three numbers above 0, values at neither cells nor nodes, a between that is not sample_only or linear on nodes (or one on cells), no basis in words beside linear (or one elsewhere), or arrays other than present; or its present mask is not a static uint8 array over its z, y and x, in one chunk or cut into bricks, holding only 0 and 1. |
| `field.level` | problem | A field track's entry gives levels in a source package (they are the packager's); or its levels are not a list of {factor, value, validity} with the factors 2, 4, 8 and so on; or a level's values or mask are not what its level 0 makes: a cell's mean over its fine cells, given where every one is read, a node's own value. |
| `field.exchange` | problem | An exchange names no field by an id, or one that is not declared; its amount is not {meaning, unit, positive} with its meaning and its unit in words and positive one of from_field and to_field; an entry names an epoch of its field that is not given on a grid (a rule has no cells), or gives no mask; a segment's first row is not masked; a cell is not a cell of the grid, in any slot of any row; or an amount that is read and is not 0 is on a cell where the grid's present mask is 0. |
| `field.rule` | problem | An epoch's rule is not an object of a form of the table (uniform, gradient, step) with that form's fields, each a number or three numbers, and no field of another form; or its region is not everywhere, or a box with three numbers in its low and its high, its low below its high in every part, and no field of another kind. |
| `event.field` | problem | An event has no id of its own, or its kind is not <namespace>.<word>, or it names an entity or a track that is not declared. |
| `event.timing` | problem | An event's timing is not an exact time inside the run with a sequence of its own, or an interval in order inside the run. |
| `event.boundary` | problem | A track an exact event breaks has no segment boundary, and no held sample, at the event's time as the same 64-bit number. |
| `event.interval` | problem | An event known only within an interval is given a track to break: it cannot drive a switch. |
| `events.file` | problem | A run's events file is not an object with the run's id and a list of events. |
| `value.finite` | problem | An array of numbers holds a value that is not finite: a missing value is masked, never NaN; or a number of JSON that a validator reads (a parameter's value, a number of a field's rule or of its box, a time, a count, a place) is not finite, a literal too large for a 64-bit number: said in place of the field's own code, and nothing more of that field. |
| `index.format` | problem | A run's array index is not cells.source_arrays@3 at the source level or cells.visualizer.replay@3 at the play level; an index of an earlier revision of this contract (@2) is named as such. |
| `index.field` | problem | A required field of an array index is missing or of the wrong type, or a play index's view is not its run's view. |
| `array.descriptor` | problem | An array's descriptor does not give its own id, a known dtype, little-endian C order, a shape and as many named axes; or it maps an axis to a list that is not one id for each place, or maps an entity axis (index_maps.entity: a place along an entity axis is the track's own entity_ids, in order). |
| `chunk.rows` | problem | An array's chunks do not cover its rows once each, in order; of an array cut into bricks, its runs of rows do not follow on from row 0, or a chunk does not give its run's rows. |
| `chunk.range` | problem | A chunk of an array a scale is read from (a quantity's values that are numbers, with or without members; a field's values, and each level's; an exchange's amounts) does not give value_min and value_max as the least and the most of its values that are read (where the mask, and for a field the grid's present mask, is 1), compared as numbers, both or neither, and neither where no value of it is read; or a chunk of another array that a place names gives either. |
| `chunk.brick` | problem | An array gives bricks (or a chunk a brick) in a source package, or over axes that are not a grid's z, y and x, or where it is named as no field's values or mask, no level's and no grid's present mask; or its bricks are not a whole number from 1 for each axis, its chunks do not hold each brick of each run of rows once, in order, or one brick of one row is over 4 MiB. |
| `chunk.length` | problem | A chunk's bytes are not its rows times the bytes of one row; of an array cut into bricks, its rows times its brick's cells times the bytes of one cell. |
| `chunk.bounds` | problem | A chunk reaches past the end of its resource, or shares bytes of it with another chunk. |
| `chunk.source` | problem | A chunk's locator is not one of its level: a source chunk gives `source` (raw or npz_member), a play chunk gives resource, byte_offset and byte_length. |
| `chunk.time` | problem | A chunk's time bounds are not the times of its first and last rows, as the same 64-bit numbers; or a static array's chunk, which no time indexes, gives time bounds. |
| `resource.entry` | problem | An entry of the index's resources does not give a whole length and a SHA-256, or a data file a chunk names is not among them. |
| `resource.length` | problem | A data file is not the length its index gives. |
| `resource.digest` | problem | A data file's bytes do not have the SHA-256 its index gives. |
| `npz.member` | problem | A member of an .npz file is missing, or its dtype or shape is not the descriptor's. |
<!-- end of codes -->

`value.finite` is said wherever a validator checks a number of JSON for being finite (answer 14 for a parameter's
value). Each validator records, as it parses a document, where a number of JSON stands that is not finite (too large
for 64 bits, written whole or with an exponent), and a problem said of that place, or of a field that holds it, takes
the code `value.finite` in place of its own (`finite_said`, `finiteSaid`). A parameter's value, a number of a field's
rule or of its box, a time, a dimension or a count so written gives `value.finite`. The whole check does this; a
reader that only opens a package says such a field under its own code.

## Where each name is written

- The engine's module `cells.records.spatial_replay_contract` (`src/cells/records/spatial_replay_contract.py`) holds
  every name, pattern and limit once, for the tools' validator (`src/cells/records/spatial_replay_validate.py`) and
  the Python tools, which `tools/lib/replay_contract.py` and `tools/check_replay_package.py` give them.
  `src/spatial/contract.js` holds the reader's copy. `tests/spatial_replay.test.mjs` holds the two equal, and
  `registry.json` equal to the reader's.
- `tools/replay_schema.py --write` writes `schema/spatial_replay/` from the name table and from the tools' validator's
  tables (`TRACKS`, `SHAPES`, `DOMAINS`, `CODES`), and the tables of track kinds, of shape kinds, of capabilities and
  of codes in this text, between their marks;
  `--check` exits 1 and names each committed file, or table, that is not what it would write. The test runs
  `--check`.
- Each schema states what one document's structure can state: types, required fields, names and forms. What needs an
  array's values or another document is the validators'. A schema refuses a document only where the validators that
  read its level refuse it. Every document of every sound fixture, at both levels, fits its schema, and a table of
  breaches fails theirs (the same test).
- This text's table of codes is the tools' validator's, in its order and with its words, and its table of
  capabilities is the registry's: the test reads both tables and compares them, and parses every JSON example.

## The record of building

Revision 2.0 was built in steps on branches of the viewer's lane, each merged into its integration branch
`spatial-replay-20`. The text above says what each built; this record keeps where and when, the lead's agreements
with their dates, and how the two validators were held together outside the suite.

- **Revision 1.6** (1 December 2026; D456, D457, D458): the lead agreed the specification's sections 5 to 11 and its
  names at its revision 1.5, and revision 1.6 with this text, the same day. It settled three places where the
  validators held otherwise than the specification, each the way the validators already held it (a mask belongs to
  the one entry that names it, section 9.5; a marker always says where it is, 8.1; `static` is reserved, used by no
  kind of track, 9.2), and reserved `sheet_geometry@1`, refusing by its name a package or a run that required it.
- **Revision 1.7** (7 December 2026; on main since 8 December 2026 with recorder 0.3.0, D484: merge `076fda0bb`, tag
  `spatial-replay-recorder-0.3.0-landed-2026-12-08`): surfaces, the six forms and a see-through shape, a quantity's
  members and junctions; it defined `sheet_geometry@1`, and held five things revision 1.6 passed over (a shape's
  `see_through`, a quantity's `members` and `directed`, the relationship kinds `junction_from` and `junction_to`, and a
  curve's material coordinates in one chunk), each agreed by the lead before it was promoted (`SURFACES.md`, answers 6
  and 10; `SHAPES.md`). The recorder refused the first four from version 0.2.0. Every fixture of revision 1.6, and
  Milestone 0's committed package, was read as it was. Camera presets were taken out of the run's view on 7 December
  2026, before it was promoted (`SHAPES.md`).
- **8 December 2026, on main (D484):** the lead hardened the tools' validator against three arrays on a domain's
  elements that had stopped it (an array over no elements, a mask of another number of places than its values, and a
  track on a domain, with a mask, of two entities). The reader's validator refused each already, with the code the
  tools' validator now gives, and rows of the table of breaches hold both on each.
- **The ruling on versions** (the lead, 7 December 2026): revision 2.0 writes all five formats `@3` and
  `schema_version` `3.0.0`; no revision number stands in a package.
- **The cut** (the formats `@3`, `schema_version` 3.0.0, an `@2` document named as of an earlier revision):
  `spatial-replay-20`, 8 December 2026.
- **Step 2, comparisons** (the manifest's `parameters` and `comparisons`, a run's `parameters` and `replicate`; six
  codes, `run.parameters`, `comparison.field`, `comparison.case`, `comparison.change`, `comparison.sweep` and
  `comparison.pair`; `value.finite` for a parameter's number, answer 14): `spatial-replay-20`, 8 and 9 December 2026.
- **Step 3, a field given by a rule, and `sampled_from`** (`field_rule@1`, `field.field`, `field.epoch`,
  `field.rule`): `spatial-replay-20-field-rule`, 9 December 2026. Sweeps: every value of `field-rule`'s play documents,
  9,020 packages (6,806 unreadable); every third value of the eighteen fixtures', 65,212 of 195,620 (48,118); arrays of
  other lengths, masks and entities, 122; whole numbers written `n.0` and made 10<sup>12</sup>, 238. No difference.
- **Step 4, storage** (each chunk's least and most, no map of an entity axis, the layout of bricks, built for step 6
  to wire; the packager's version 0.3.0, the recorder's kept, promoted as 0.4.0): `spatial-replay-20-storage`,
  9 December 2026. Sweeps: every value of the junctions' play documents, 16,328 (12,365 unreadable), and on the tree
  before, of the driven shaft and the gaps, 22,001 and 10,020; every third value of the eighteen fixtures', 64,352 of
  193,038 (47,275); keys of every play index added and taken away, 1,854 (1,788); arrays of other shapes, 2,175, of
  which only the two differences of 8 December differed (gone since main's D490 was merged, below); on the tree
  before, whole numbers, 2,958. No other difference.
- **Step 5, first half, populations** (a domain of the kind `population` and its tables, a member's id, a track and a
  shape of a population, `populations@1`; answers 7 to 9 and 12): `spatial-replay-20-populations`, 9 December 2026.
  Sweeps: 13,325 (9,135 unreadable); every third value of nineteen fixtures, 68,794 of 206,363 (50,321); the tables'
  columns, 354 (235); members' ids planted, 18. No difference. The table of breaches gained 55 rows.
- **Step 5, second half, a large sheet and summaries** (`face_population`, a population that `joins`, its end columns
  and constant ends, seams; a quantity's `summary`, `quantity.summary`; answers 10 and 11):
  `spatial-replay-20-sheet-summaries`, 9 December 2026. Sweeps: 16,407 and 13,530 (11,424 and 9,517 unreadable); the
  tables' columns, 354 and 323 (235 and 180); every third value of twenty fixtures, 74,331 (54,254). No difference,
  once the tools' validator no longer stopped on a population whose id is a list.
- **Step 6, first half, a field given on a grid** (`field_grid@1`, `field.grid`, a track of kind `field`, `present`,
  bricks wired, the packager's levels, the limits; answers 1, 4 and 6): `spatial-replay-20-field-grid`,
  9 December 2026. Sweeps: 31,385 (27,976 unreadable); 2,934 (2,190); 3,002; 927; 207; 648; 364; and on an earlier
  tree 71,397 (52,064). No difference. Three faults these sweeps found were fixed and are held by rows: the tools'
  validator ran out of memory listing the bricks of a grid 10<sup>12</sup> cells long; it stopped on a field's
  `epochs` that were `true`; the reader's validator read the values of an array whose chunks were not located. The
  table of breaches gained 54 rows. `size.cap` of a run's fields was exercised once outside the suite, with the limit
  lowered to 2,048 and to 15,000 bytes: both validators said it alone, and the packager wrote nothing.
- **Main's D490 merged** at `4331d97c2` (and `8cd57e352`, D492), and carried to the tracks of populations, fields
  and exchanges: `spatial-replay-20`, 9 December 2026. The differences listed since 8 and 9 December 2026 (an array
  over one element more than its epoch has; two entries whose arrays are swapped) were gone. Sweeps: 2,799 (2,671
  unreadable); 31,385 (27,976); every third value of every fixture, 84,793 (63,580); 3,002, 927, 648 and 364. No
  difference. The lead read `f4e496df6..afebf8391` and found it clean.
- **Step 6, second half, an exchange between bodies and a field** (`field_exchange@1`, `field.exchange`, of entities
  or of a population's members; a large sheet's seams in the surface's own frame, `seam_origin`; `value.finite`
  wherever a number of JSON is checked): `spatial-replay-20-exchange`, 9 December 2026. Sweeps: 19,851 and 13,568
  (14,150 and 9,535 unreadable); 327; 1,008; the exchange's binary values, 3,900 (2,351); 3,090 (2,962); 927, 3,002,
  648 and 364; every third value of twenty-two fixtures, 91,423 (68,300); every number made too large for 64 bits,
  8,558 (1,738 of them numbers no validator reads). No difference. The lead read `afebf8391..d63ac6815` and found
  it clean.
- **Step 8, body models and what models a part** (`body_model@1`, `body.model`, the registry of kinds in the name
  table; a taxon held by its value; a physical approximation's `label`, `pieces`, `parameters`, `reads` and `sets`;
  answers 1 to 6 of 7 December 2026 on `BODY_MODELS.md`, the lead's ruling on a taxon, and answers 1 to 10 on
  `MODELLED_PARTS.md`): `spatial-replay-20-body-models`, 9 December 2026. The lead read `d63ac6815..95bac11f1` and
  approved step 8 the same day.
- **Large fields end to end (the scale round):** both validators hold a field's rows one saved row at a time; the
  reader's whole check is paced, and a field's row is drawn only once it is held (`RunView.fieldRowsHeld`); a source
  whose arrays pass 1 GiB has more than one data file; the fields' limit of 4 GiB was measured end to end, 3.98 GiB
  passing without running out of memory (`FIELDS.md`, "Built"): `spatial-replay-20-scale`, 9 and 10 December 2026,
  merged into `spatial-replay-20` at `288e692a3`.
- **Step 7, the document of hints** (`cells.presentation@3`, the manifest's `presentation`, `presentation.dropped`;
  answers 19 to 22): `spatial-replay-20-hints`, 10 December 2026, merged into `spatial-replay-20` at `e83dc9229`.
  Sweeps: the document's own values, 1,712 variants; every third value of `comparisons`, 9,994; every 97th of
  `bodies-in-medium`, 2,214; the round before's validators against the step's on five fixtures, 12,579. No
  difference.
- **The final pass** (`spatial-replay-20-final-pass`, 10 December 2026): both validators read a quantity's `directed`
  as one of its words where a body model's `beads` asks for a signed quantity (they had read it as `true`, which is
  never one of its words); the reader reads an absent frame's parent, and an absent population's `entity_id`, as
  `null`, as the tools' validator does; both take a member's id in a comparison's `pairs.entities` by its form; and
  this text was gathered to read as one revision, its dated notes moved here.

**The lead's agreements and rulings of 9 December 2026** on what the building chose, each now stated in the text
where it stands: one least and one most for a whole chunk, a member's scale read from the arrays up to 32 MiB; both
validators holding each level against level 0; the codes `field.grid`, `field.level` and `field.exchange`; no levels
and no bricks in a source package; `between` on nodes only; a field's samples on one track; the limits provisional
until the case at the limit is measured, and 4 GiB promoted only once measured end to end (`FIELDS.md`, "The limits
proposed"); `value.finite` wherever a number of JSON is checked for being finite; a seam's places in the surface's
own frame, and `seam_origin` required where a seam's columns are and only there; of an exchange, slots that name one
cell adding, signed, the rule of a slot not used, a field with members (the amount's last axis), a body's places as
its parts, an interval's bounds by a stream at that interval, `population_epoch` beside the grid epoch, a `cell`
naming a node on a grid of nodes, a stretch `(from, to]` with no answer across two grid epochs, each chunk's least and
most over every slot and member read, and two bodies on one cell each recording its own share; a recorded summary not
worked out again; a quantity `sampled_from` a field not held equal to it; a population's or a field's entry not read
once an array of it or its policy is unsound, and tracks on entities kept as main holds them; the limit of
2<sup>19</sup> members provisional; and, approving step 8, the first kind `rod_bacterium` with the display of each
place, the roles each display takes, "signed" for `beads` read from `sign` in words or `directed`, a taxon held by its
whole-number value in both validators on a body model, an entity and a subject (the recorder keeping an exact `int`),
the five fields of what models a part refused by name on the other two lists, and `body_model@1` in the reader's
list.

**The lead's answers of 10 December 2026** (`FOR_THE_LEAD.md`, "Revision 2.0 read, and every open choice
answered"), each now stated in the text where it stands: every choice the building had left marked open to the lead
(O1 to O30) answered, confirmed as built or as asked; the four additions to an opening approved as specified; 4 GiB
promoted as the limit of a run's fields, approved as measured; a document nested at most 64 deep, `json.invalid` in
both validators (O28); a map of a `sample` axis refused, `array.descriptor`, in both (O29); tracks on entities kept as
main holds them for the promotion (O30); and `worked` kept to `rate` and `turns`.

**The lead's independent review of 10 December 2026, and the searches beyond it.** Every kind of fault the review and
the two searches found (the second of the mends of the first) is bounded, each mended in both validators where both
have it, with a row of the engine's tests and of the parity file that fails before it:

- **Throws:** an exchange whose `entity_ids` are not its bodies' ids is `track.entity`, once, its rows not read (B1);
  a path the system cannot reach, or a file that may not be read, is a file that is not there (rule 10; B4, F9); a
  `.npy` or `.npz` member that cannot be read, a bad LZMA stream among them, is `npz.member` (B4); a member's number
  of more than ten digits is none (NB1); an integer of any length too large for 64 bits is `value.finite`, or drops the
  document of hints (NB2); a sentence of a row past a data file says so (F2); a list of problems is never spread into
  one call (F4); text of no width is refused (F7); a report as text writes a lone surrogate escaped (F15); a level's
  array named by a list or an object is `field.level` (A1); a segment's times are searched sorted, never held in a set,
  whatever their count (A4).
- **Work that a document's numbers ask for:** a run's bricks made one at a time, each held once in a set (B2, F1); a
  level's offsets stop at its grid (B3); an array has at most 8 axes, `array.descriptor` before any product of its
  shape (F2); a `.npz` member held to its descriptor's claim and a data file's limit before and while it is
  decompressed, and read only where it is stored or deflated, as NumPy writes one (F8, B3); a member's type and shape
  held to its descriptor's before any value is made (B4 of the second search); no chunk shares bytes of a data file
  with another: every chunk of an overlap is `chunk.bounds`, from the descriptors, before any byte is read, and its
  array not read on, whatever the order of the arrays, whatever a play chunk's kind, and two chunks that name one
  member of a `.npz` among them (F3, A2, B1, B2); and the bytes of a run's fields said from their descriptors
  (`size.cap`) before any mask or row of them is read (F3).
- **Walks that cost two counts' product:** each map's axis, each sweep's point, each event's sample and start (the
  starts at one least distance found as a run by bisect), a track's held entries, each problem's places not finite,
  each new problem against those before it, and each frame's chain are each looked up once (F12, F14, F10, B5, B6,
  F13, F11, F5), and each frame's stop quoted once (B7), every report as it was, sentence for sentence; a sentence of
  either validator's report says at most 2,000 characters, the rest as " ..." (the tools' as before, the reader's
  now as theirs, so that its report can be written), and the place and the file a problem names at most 1,024, a
  longer one cut to its first and last 448 with its length said between them, each bounded where its problem is made
  and counted alike in both (the root of D1 of the lead's review of the combined head, 11 December 2026); and an id
  has at most 256 characters, an array's and an entity's among them (agreed by the lead on 11 December 2026), so that
  no sentence said for each of many items quotes a long word they do not hold (found by the last sweep: a track named
  by a million characters, quoted for each of its 16,000 entries; and by that review: an array and an entity so
  named over 4,000 chunks or entries).
- **Places and what is kept:** a place in a document is carried as its parts and written only where it is said; at
  most 16 paths of a machine are said of a document, the 16 the reader walks first, those past them in one last line
  (F6, A3); every place of a number that is not finite is held against the fields said part by part, never written
  whole, found only where a problem is said of its document, and only such a document is kept (F6, C1); a segment's
  times are searched where they are kept (A5).

F2, F3, F6 and F8 were agreed by the lead on 10 December 2026, each as built (the limits `axes` 8 and `places` 16;
chunks that share bytes refused as `chunk.bounds`, and the fields' total held before a read; a `.npz` member held to
its claim and a data file's limit, stored or deflated). The limit `id` 256 is the lane's proposal, built, put to the
lead and not yet answered: one line to change.
Nothing the review or the two searches found is left unbounded. B5 and NB3 of the review are the recorder's (a member
born or retired at a cut written with its producer's mask; a carrier's part that is not a dict refused by name), and
NB4 the engine's words.
