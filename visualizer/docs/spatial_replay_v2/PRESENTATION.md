# Spatial replay v2: how a package is first shown, a proposal

From the visualizer lane, 7 December 2026. **A proposal then; part of the contract at revision 2.0.**

**Where it stands.** The engine's lead answered its four questions on 7 December 2026, each as proposed or with a
yes, and two of the answers add to it. Each answer stands under its question ("Questions for the lead, with the
answers"), what they add is listed ("What the answers add"), and each addition is written into the text where it
belongs, so that this document reads as what is agreed. The lead also gave the number: this proposal is for revision
2.0 of the contract, which takes its breaking changes in one cut. It is built as data (step 7, "Built, 10 December
2026", near the end), and is part of revision 2.0. The owner said on 7 December 2026 that no backward compatibility
is owed at this stage, so this proposal changes revision 1.6 where that is cleaner, and says where. It also moves
one thing the lead had agreed as built, camera presets (`SHAPES.md`, answer 4): the lead revised that answer and
agreed to the move (answer 20). So camera presets are in no revision before 2.0: they are not part of revision 1.7.
`NEXT_REVISION.md` places this proposal among the others.

**A second set of answers, 7 December 2026.** After the viewer's charts were built, the lead finalized answer 22 in
eight items on what a chart of a hint may say, and ruled on versions. Both are written in:

- **The chart's form is final** ("A chart", below): the one form the viewer's charts are asked for in, with what a
  hint may not give.
- **The format is `cells.presentation@3`, and `schema_version` is `3.0.0`.** Revision 2.0 is the breaking revision,
  and it writes all five formats of the family as `@3`. Answer 21 agreed the name as `@2`; the ruling moves it.

**How the answers are numbered.** The lead numbered them as `NEXT_REVISION.md` gathers the questions, 1 to 23. This
proposal's four questions are 19 to 22 there, and "answer 19" to "answer 22" in this text are the lead's on them. The
eight items of the second set are "answer 22, item 1" to "item 8". An answer on another document is named with its
document.

## What is missing, and why it is general

A package cannot say how it is best looked at first. Before this proposal the view opened every package the same way: the first two runs, the run's start, a camera fitted to the shapes, no colour by value, and the first quantity of one entity as the one chart (`src/lenses/spatial.js`); it still does, as the viewer's own opening, where a package has no hints or the address asks for it (`opening=viewer`). That suits a small run. It does not suit a run whose point is at a later time, in
one corner of a large scene, or in three tracks read together: the visitor has to find what the producer already
knows.

The need is the same for any producer. The specification names it and leaves it open: a package supplies "available
camera presets" (section 13.1), the layout has a folder `views/` for "optional presentation presets" that nothing
reads (section 5.2), and the three layers keep presentation apart from what was recorded (section 3.1).

The risk is as general. A package that could say how it is shown could also say what is seen: hide a failed arm,
fix a scale so that a difference vanishes, open on the one moment that flatters. So the proposal is as much about
the line as about the hints.

## The main choice

**Every hint is in one document of its own, and that document can only point.**

- **One document, `presentation.json`,** at the package's top, named by the manifest. No hint stands in a run's
  view, in an index or in an events file. Those hold what was recorded and declared, and nothing else.
- **A hint names what the package declares, or chooses among what the viewer offers anyway.** It gives no value, no
  unit, no label of a quantity, no range of a scale, no colour and no finish.
- **A reader may leave the document unread and loses nothing recorded.** There is no capability to require.
- **A breach of its meaning is a note, never a problem.** The document is then dropped whole, and the package plays
  as if it had none.

**Set aside:**

- **Hints as fields of the view,** where the things they name are. Then the line is a matter of each field's small
  print, and a reader that must not skip the view cannot skip the hints in it.
- **A required capability,** as camera presets had on the lane's branch until 7 December 2026 (`camera_presets@1`). A hint a reader must
  understand in order to play a run is no hint. The lead retired that capability (answer 20).
- **Dropping only the hint that is wrong.** A package would then open half as its producer meant, in a way no one
  chose. One rule is simpler to hold and to test: all of it or none.
- **The folder `views/`,** several documents to choose from. One opening is what is asked for. A second is a second
  entry of a list, when a producer needs one.

## How the line is kept

Seven rules, which the lead approved as they stand (answer 19). The first four are held by the validators and the
reader, the last three by the view.

1. **Apart.** Hints are in `presentation.json` and nowhere else. A validator refuses nothing in a view for the sake
   of a hint, and reads no hint from one.
2. **Pointing only.** Each item names a run, a comparison, a track, an entity, a field or a frame that the package
   declares, or gives a time of the run or a camera's place. The document's schema has no place for anything else.
3. **Never required.** No capability names it. A reader that does not know the manifest's field passes it over, as
   it does any field it does not know, and that is all a hint asks. This is said of readers of `@3`: a reader of
   revision 1.6 or 1.7 refuses the whole package by its format and never meets the field.
4. **Never fatal.** What is wrong in its meaning is a note, and the document is dropped whole.
5. **Applied once, and marked.** The view opens as hinted and says so ("Opened as the package suggests"), with one
   press to the viewer's own opening. Any change by the visitor stands, and a hint is never applied again.
6. **Last but one.** An address that states the view comes first, then the package's hints, then the viewer's own
   defaults.
7. **Nothing is hidden.** Every run, track, chart and colour choice stays offered. The marks that keep a picture
   honest cannot be turned off, moved or reworded from here: invented numbers, an illustration, a partial or failed
   run, a refused pick, the legend's notes, and what a run says it does not hold.

**The test of what is a hint:** can a reader ignore it without hiding or misreading anything recorded? A camera
preset passes, and belongs here. `see_through` does not: ignored, a shape hides the recorded shapes inside it. It
stays on its shape, under `shape_forms@1`, as the lead ruled (`SHAPES.md`, answer 2) and kept (answer 20).

## What a package would hold

### In the manifest

`presentation`, optional: an object with `file`, the document's path from the package's top, and at the play level
`documents`, `{<file>: {byte_length, sha256}}` of its exact bytes. This is the form a refused pick's entry has. The
document is the package's and not a run's, so its digest stands here and in no run's `documents`.

### The document (`cells.presentation@3`)

One JSON object, at most 256 KiB.

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `format` | `cells.presentation@3` | required | The fifth format of the family. With the other four it is `@3` in revision 2.0 (the lead's ruling on versions, `NEXT_REVISION.md`). |
| `schema_version` | `3.x.y` | required | `3.0.0` as revision 2.0 writes it. |
| `says` | words | optional | The producer's sentence on why it opens so. Shown as the package's words. |
| `opening` | object | optional | What is shown first (below). |
| `charts` | list of objects | optional | The charts shown first, in order (below). |
| `camera_presets` | list of objects | optional | Places to look from, as `SHAPES.md` built them: `{preset_id, label, frame_id, position, target, up}`, held to the same tests and tolerances ("A camera preset's tests", below). A preset is offered in each run shown that declares its frame. |

**`opening`**, every field optional:

| Field | Type | What it means |
| --- | --- | --- |
| `run_ids` | one or two run ids | The runs shown first. |
| `comparison_id` | id | In place of `run_ids`: a comparison of the manifest (`COMPARISONS.md`), opened as the view opens one. |
| `time_s`, `side` | a time; `at` or `before` | Where the playhead starts: inside a valid interval of the first run shown ("The run a hinted time is held against", below). `side` as section 9.3 has it; absent, `at`. |
| `camera_preset_id` | id | One of `camera_presets`. |
| `centre_on` | entity id | What is kept in the middle: an entity that has a frame, or a member of a population (`POPULATIONS.md`). |
| `colour_by` | object | `{track_id}`, with `member_id` for a quantity with members; or `{field_id}` (`FIELDS.md`). |
| `fields` | list of field ids, or of `{field_id, drawn}` | The fields shown first. How each is drawn is the viewer's default, but where an entry names its ways (`drawn`: "Added on 9 December 2026", below, approved by the lead on 10 December 2026, with `exchange`, `trails_of` and `select`). |

**A chart** (`charts[]`), in the one form the viewer's charts are asked for in, by an address as by a hint
(`VIEWER_AND_PACKAGER.md`, section 8; answer 22, as finalized in eight items):

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `chart_id` | id | required | Once among the document's charts. |
| `label` | words | optional | A heading for the chart. Never a label of a quantity: each series keeps its track's own. |
| `kind` | `line`, `strip`, `rows` or `pair` | optional | A word of the viewer's table of kinds of chart (item 2). Absent, the viewer's default for what is charted. |
| `series` | list of objects | required | At least one, in an order that is kept (below). The tracks named are charted together. |

**A series** (`series[]` of a chart):

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `track_id` | id | required | A track of the runs shown. |
| `entity_id` | entity id | optional; required on a population's track | One entity of the track. Absent, every entity of a track that lists its entities (item 4). |
| `member_id` | id | optional | One member of a quantity with members. It is carried in the form ahead of the viewer's reading of such quantities (item 7). |
| `worked` | `rate` or `turns` | optional | What the viewer works out of the saved samples, charted in their place (item 1). |

- **The four kinds** (item 2). `line` is numbers over time on one axis; `strip` a category over time; `rows`
  several quantities under one another, each on its own scale; `pair` one quantity against another. The recorder
  refuses a word that is not one of the four (`RecordingRefused`). A reader that meets a word it does not know
  draws the chart as its default for what is charted and says which word it did not know. So a kind added later
  falls back cleanly, and an unknown word is no breach.
- **A `pair` has exactly two series** (item 3). The first is across, the x-axis, and the second is up, the y-axis.
- **An absent `entity_id`** means every entity of the track, where the track lists its entities (`entity_ids`)
  (item 4). On a population's track (`population_id`, `POPULATIONS.md`) a series gives `entity_id`, a member's id.
  A series is never spread over the members of a population, of which there may be twenty thousand and more. *The
  lane's choice, agreed by the lead on 10 December 2026 (O21):* the answer names three ways, to require the
  `entity_id`, to refuse, or to cap. Here the recorder requires it and a reader refuses the series that lacks it
  (below). Nothing is capped.
- **`worked` is one of two words, and no other** (item 1): `rate`, the rate of change of a cumulative quantity or
  of an unwrapped angle, and `turns`, the turns a second of an unwrapped angle. Each is a difference between two
  saved samples that follow one another, over the time between them (`VIEWER_AND_PACKAGER.md`, section 8).
  - **It is always labelled as the viewer's:** the chart's head names it, and a note under the chart says that the
    viewer worked it out from saved samples, and how.
  - **Never across a gap.** Where either sample is missing, or a boundary between two segments lies between them,
    there is no value.
  - **Never of a track kept at its samples only** (`sample_only`), **and never of a category.** A track is such
    where any of its entries gives `sample_only` for its values: *the lane's choice, agreed by the lead on
    10 December 2026 (O22),* for a track whose entries differ.
- **No scale's range, as a hard rule** (item 5). The shared form has a chart's `scale`, two numbers a visitor sets.
  It is the address's and the visitor's, and a chart of this document never gives one.
- **No window of time and no lineup, for now** (item 6). The stretch of time shown and the lining up of two runs
  are the address's and the page's. This document has no field for either.

An id is looked up in each run shown. A run that does not declare it shows nothing for it, and that is no breach.

**Wrong in the document, or wrong against a run.** *The lane's choice, agreed by the lead on 10 December 2026 (O23):*
no answer had stated this split. It is of a chart, its kind and its series, and is written once, here, for each
such case alike. A hinted time is not under it: `opening.time_s` is held against a run's valid intervals and drops
the document, as answer 19 has it (below).

- **Wrong in the document itself,** seen with no run opened: a `worked` that is not one of the two words; a `pair`
  with a number of series other than two; a `scale` on a chart; a field of the wrong type. That is a breach of the
  document's meaning, and it is met as every such breach is: the note `presentation.dropped`, and the document
  dropped whole.
- **Wrong against a run,** seen only in that run's own declarations: a `worked` on a category, on a track kept at
  its samples only, or on a track that is neither a cumulative quantity nor an unwrapped angle; a population's
  track with no `entity_id`; a kind that cannot draw what it is given, as a `line` or a `pair` cannot draw a
  category. That is no breach, as a track a run does not declare is none: runs differ, and a hint is looked up in
  each. The reader leaves that series, or that chart, out for that run, says why where the chart would stand, and
  never draws it another way.
- **The recorder refuses both** before anything is written (`RecordingRefused`): it has all its runs before it,
  and it fails closed.

**The run a hinted time is held against.** `opening.time_s` lies inside a valid interval of one run, found from the
manifest alone:

- with `run_ids`, the first of them;
- with `comparison_id`, the first run that comparison opens on (`COMPARISONS.md`, "The opening, exactly");
- with neither, the default opening run (answer 19): the first run the viewer opens on with no hint, as the same
  section of `COMPARISONS.md` states it.

Where the opening shows no run that is not refused, there is no run to hold the time against, and the document is
dropped (answer 19). The answer says so of an opening that gives neither `run_ids` nor `comparison_id`. That a
`comparison_id` whose first two cases are both refused picks alone is treated the same way is *the lane's choice,
agreed by the lead on 10 December 2026 (O24),* as is the statement of the default opening itself (O2, confirmed the
same day).

**A camera preset's tests,** kept from `SHAPES.md` with their tolerances (answer 20):

- its `preset_id` stands once among the document's presets;
- `position` and `target` are three numbers each, and are not one place: they are one place where half the one less
  half the other is zero in every part;
- `up` is three numbers, a unit vector (rule 7), and does not lie along the line of sight: it does where the sine of
  the angle between them is at most 1e-9.

A preset's frame is looked up in each run shown, as every id of this document is. `SHAPES.md` held it to be `world`
or a frame the one view declared; this document is the package's and belongs to no one view.

### Where this meets two other proposals

- **The viewer's charts and their addresses** are built (`VIEWER_AND_PACKAGER.md`, section 8). This proposal says
  only which tracks a package wants charted first and together. Which kinds of chart there are, how two series
  share an axis, and how a chart is written into an address are the charts' own. One thing was asked of them: that
  "what is charted" has one form, which an address and a hint both use, so that one piece of code reads both. The
  lead agreed (answer 22), the charts were built with that one form (`src/charts/request.js`), and the lead then
  finalized it in eight items. "A chart", above, is that form as a hint may use it: a hint has `chart_id`, `label`,
  `kind` and `series`, and a series its four fields. Of what an address may say, a hint leaves out the scale, the
  window of time and the lineup.
- **`BODY_MODELS.md`** says how a package names a viewer's model for an entity and binds its tracks to it. Whether
  that is a hint by the test above is that proposal's to say. A hint of this document never chooses a model:
  `centre_on` and `colour_by` name entities and tracks, and apply to whatever draws them.

### A worked example

Invented numbers: the turning part of the producer's guide, with the comparison of `COMPARISONS.md`.

```json
{
 "format": "cells.presentation@3",
 "schema_version": "3.0.0",
 "says": "Opens just before the setting changes, with the speed beside the setting that drives it.",
 "opening": {
  "comparison_id": "held-against-changed",
  "time_s": 0.5,
  "side": "before",
  "camera_preset_id": "from-the-side",
  "centre_on": "part",
  "colour_by": {"track_id": "speed"}
 },
 "charts": [
  {"chart_id": "speed-and-setting", "label": "Speed, and the setting that drives it", "kind": "rows",
   "series": [{"track_id": "speed"}, {"track_id": "setting"}]},
  {"chart_id": "turns", "series": [{"track_id": "angle", "worked": "turns"}]}
 ],
 "camera_presets": [
  {"preset_id": "from-the-side", "label": "From the side", "frame_id": "world",
   "position": [40.0, 0.0, 6.0], "target": [0.0, 0.0, 6.0], "up": [0.0, 0.0, 1.0]}
 ]
}
```

What the second set of answers changed in it:

- **The first chart's kind is `rows`,** one of the four words. It was `lines`, which is no word of the table. It is
  not `line`: the speed is in rad/s and the setting in pN nm, and a line shares one axis only among quantities of
  one unit.
- **The second chart shows `worked`:** the turns a second of the part's angle, which the guide's run records as an
  unwrapped angle with a policy that joins its samples. It names no kind, so it is drawn as the viewer's default.
- **The format and the version** are `cells.presentation@3` and `3.0.0`.
- Each track of the guide's run records one entity, so no series names an `entity_id`.

And the manifest's line for it at the play level, with an invented length and digest:

```json
{"presentation": {"file": "presentation.json", "documents": {"presentation.json":
 {"byte_length": 787, "sha256": "5f1c2a9d04e7b36881c0d9a4f2e6b7135a0c9e8d7b6f4a3c2e1d0f9b8a7c6d5e"}}}}
```

## What the validators would hold

**As problems,** the rules every document of a package is under, since they are about the package's files and not
about a hint's meaning:

- the manifest's `presentation` is an object with a path inside the package (`manifest.field`, `path.form`), and the
  file is there, a plain file and no link (`path.missing`, `path.kind`, `path.link`);
- it is no larger than its cap (`size.cap`) and is JSON (`json.invalid`), nested at most 64 deep: a document of
  hints nested deeper is `json.invalid`, a problem of its file as one that cannot be parsed is, and not the note
  `presentation.dropped` (O28, the lead, 10 December 2026: 64, the same in both validators, each measuring the depth
  on the text before it parses it);
- it holds no path of a machine (`machine.path`, rule 11);
- at the play level the manifest gives its length and digest, and the file is those bytes (`document.missing`,
  `document.digest`, rule 8).

These stay problems, and fatal (answer 19): the file, its digest, its cap, its depth and a path of a machine.

**As a note,** under one new code, `presentation.dropped`: anything wrong in what the document says (answer 19). Its
format or version is not the contract's. A field is of the wrong type. An id is used twice. `opening` gives both
`run_ids` and `comparison_id`, or names a run, a comparison or a preset that is not declared. A time lies outside
the valid intervals of the run it is held against, or the opening shows no run that is not refused to hold it
against ("The run a hinted time is held against"). A preset fails one of its tests ("A camera preset's tests"): its
position and its target are one place, or its `up` is no unit vector or lies along the line of sight. A chart has no
series. A series gives a `worked` that is not `rate` or `turns` (answer 22, item 1). A chart of the kind `pair` has
a number of series other than two (item 3). A chart gives a `scale` (item 5). Both validators give the note for the
same documents, and the reader then drops the document.

**Not a breach:**

- **A track, an entity or a field that one of the runs shown does not declare.** Runs differ, and a hint is looked
  up in each.
- **A `kind` that is a word and not one of the four** (item 2). A reader draws the chart as its default and says
  which word it did not know. The recorder is stricter: it refuses the word.
- **What is wrong only against a run** ("Wrong in the document, or wrong against a run"): a `worked` on a category,
  on a track kept at its samples only, or on a track that is neither a cumulative quantity nor an unwrapped angle
  (item 1); a series on a population's track that names no `entity_id` (item 4); a kind that cannot draw what it is
  given. The reader leaves it out for that run and says why.

**Neither validator would hold:** that an opening shows what matters; that a preset has anything in sight; that two
tracks charted together belong together.

## What a producer would write

A sketch, written before any recorder wrote this; the recorder now does ("Built, 10 December 2026", near the end).

```python
rec.write(
    directory,
    ...,
    presentation={
        "says": "Opens just before the setting changes.",
        "opening": {"run_ids": ["as-set"], "time_s": 0.5, "side": "before", "centre_on": "part"},
        "charts": [{"chart_id": "speed-and-setting",
                    "series": [{"track_id": "speed"}, {"track_id": "setting"}]}],
    },
)
```

- **The recorder writes the document** with its format and version, and names it in the manifest.
- **It refuses what a reader would only note:** the recorder fails closed (answer 19). A producer who names a track
  that none of its runs declares has made a mistake, and is told before anything is written (`RecordingRefused`).
- **So with a camera preset** (answer 20). The recorder holds each preset to its tests and tolerances and refuses
  one that fails (`RecordingRefused`). The validators and the reader give the note for the same preset and drop the
  document.
- **So with a chart** (answer 22, items 1 to 5). The recorder refuses a `kind` that is not one of the four words, a
  `pair` that has not exactly two series, a `worked` that is not one of its two words or that is asked of a
  category, of a track kept at its samples only, or of a track that is neither cumulative nor an angle, a series on
  a population's track that names no `entity_id`, a kind that cannot draw what it is given, and a `scale`. It gives
  a chart no field for a window of time or for a lineup (item 6).
- **The packager copies the document byte for byte** and adds its length and digest to the manifest.

## What the reader keeps, and what it fetches

- **Fetched:** the one document, after the manifest and before any run's view. Nothing else is fetched for a hint
  that would not be fetched for the same choice made by hand.
- **Kept:** the document as read, and whether the view still stands as it opened.
- **The limits proposed, provisional:**
  - **256 KiB for the document,** which the lead took as provisional (answer 21). It holds ids, times and a few
    cameras. It is read before the first picture, so it is capped at a quarter of the manifest's megabyte.
    Milestone 0's whole opening is 74,594 bytes (`VIEWER_AND_PACKAGER.md`, section 6).
  - **At most 8 charts opened first, of at most 8 series each,** kept as a provisional cap on the time the opening
    takes (answer 22, item 8). A chart reads each of its tracks whole before it draws. What it waits for: the time
    to the first picture with 1, 8 and 64 series asked for, on a real package. Charts past the limit are listed and
    not opened.
  - **No limit on a series' length.** This document named one, of 200,000 samples, and it is dropped (item 8). A
    series of any length is charted: where the saved samples outnumber the plot's pixel columns, each column draws
    one line from the least to the greatest saved value in it, so no extreme is lost (`VIEWER_AND_PACKAGER.md`,
    section 8).

## How the view would draw it

- **It opens as hinted:** the runs or the comparison, the time and its side, the camera, the centre, the colour and
  the charts.
- **It says so.** The card carries "Opened as the package suggests", the producer's `says` as the package's words,
  and one press to the viewer's own opening.
- **Presets** are offered on the card by their labels, as built (`SHAPES.md`, "The view"). A move of the camera by
  the visitor leaves the preset, and the card says so.
- **A hinted chart** is a chart like any other. It can be closed or changed, and every track it does not name is
  still offered. Its scale is the range of the saved samples until the visitor sets one. What the viewer worked out
  for it (a rate, turns a second) is labelled as the viewer's, as on any chart.
- **A dropped document** is said in the package's information, with the note. The package opens as the viewer
  opens any.

## What the view must never draw

- **A hint in place of an honest mark.** Rule 7 above: none of them can be moved or silenced.
- **A hinted time as the state where the run has none.** A time outside the valid intervals drops the document. A
  time where one arm has no state shows that arm as having none.
- **A scale, a unit or a quantity's label from a hint.** The scale is read from the data, as today, for every run
  shown. For a chart's scale this is a hard rule (answer 22, item 5): a range is the visitor's to set, by hand or by
  an address, and never a package's.
- **A rate worked out where none can be.** Nothing is worked across a gap, of a track kept at its samples only, or
  of a category (item 1), whoever asks for it.
- **A series spread over a population.** A series that names a population's track and no member of it is left out
  and said (item 4).
- **Two series on one axis because a hint put them together,** where their units differ. How a chart treats two
  units is the viewer's rule and not the package's.
- **The producer's `says` as a finding.** It is shown as the package's sentence about its own opening.
- **A hint applied twice.** After the visitor's first change the package no longer steers.

## What it changes or removes in revision 1.6

- **Removed: the folder `views/`** of section 5.2 ("optional presentation presets"), which nothing reads. One file,
  `presentation.json`, takes its place (answer 21).
- **A fifth format of the family,** `cells.presentation@3`, and an optional `presentation` in the manifest
  (answer 21, which agreed the name as `@2`, and the lead's ruling on versions, which moved all five formats of the
  breaking revision to `@3`).
- **A second code that is a note.** Revision 1.6 has one, `capability.optional`.
- **Sections 13.1 and 13.2** read their camera presets from this document.
- **The view's opening** takes its hints before its own defaults.

**It changes on the lane's branch, and in an answer the lead gave** (neither is in revision 1.6). The lead revised
`SHAPES.md`, answer 4, and agreed to each of these (answer 20):

- `camera_presets` leaves the run's view for this document. Revision 1.7 was promoted without it, on 8 December
  2026, and it
  enters the contract with this document, in revision 2.0.
- The capability `camera_presets@1` is retired, and the code `camera.preset` with it. The tests the lead set for a
  preset stay, with their tolerances: the recorder refuses by them (`RecordingRefused`), and the validators and the
  reader give the note by them (`presentation.dropped`).
- `see_through` stays where it is, on its shape, under `shape_forms@1`.

## Names proposed

- The format `cells.presentation@3`; the file `presentation.json`; the manifest's `presentation`.
- `opening` with `run_ids`, `comparison_id`, `time_s`, `side`, `camera_preset_id`, `centre_on`, `colour_by` and
  `fields`; `charts` with `chart_id`, `label`, `kind` and `series`; a series with `track_id`, `entity_id`,
  `member_id` and `worked`; `camera_presets`.
- The kinds `line`, `strip`, `rows` and `pair`; the words `rate` and `turns` of `worked`.
- One code, a note: `presentation.dropped`.

## Questions for the lead, with the answers

The lead answered on 7 December 2026, on `NEXT_REVISION.md` at `dc8391c13`, as the owner relayed it. The answers are
numbered as that page gathers the questions: this proposal's questions 1 to 4 are its 19 to 22. Each answer stands
under its question in the lead's words.

1. Hints in one document of their own, with no capability, their breaches of meaning a note and the document then
   dropped whole?

   > Answer 19 (the lead, 7 December 2026): As proposed. The seven-rule separation, the drop-whole
   > `presentation.dropped` note for semantic breaches (while keeping file, digest, cap and machine-path checks
   > fatal), and a fail-closed recorder (`RecordingRefused`) are approved cleanly. Specify that if both `run_ids`
   > and `comparison_id` are absent, `opening.time_s` checks against the default opening run (and drops if no
   > non-refused run is open).

2. Camera presets moved there, out of the run's view, with `camera_presets@1` and `camera.preset` gone? This
   changes your answer 4 on `SHAPES.md`, which agreed them as built.

   > Answer 20 (the lead, 7 December 2026): Yes: I revise `SHAPES.md` answer 4 and agree to move `camera_presets`
   > into `presentation.json` (retiring `camera_presets@1` and `camera.preset`, keeping the geometric validity
   > checks and explicit tolerances as `RecordingRefused` in the recorder and `presentation.dropped` in validators
   > and readers, while keeping `see_through` on shapes under `shape_forms@1`).

3. The name `cells.presentation@2`, the file at the package's top in place of `views/`, and the cap of 256 KiB?

   > Answer 21 (the lead, 7 December 2026): As proposed. Format `cells.presentation@2`, top-level
   > `presentation.json` replacing `views/`, provisional 256 KiB cap.

   The lead's ruling on versions, later the same day, moved the name. From it, on the breaking revision 2.0:

   > - `cells.experiment_package@3`, `cells.run_view@3`, `cells.source_arrays@3`, `cells.visualizer.replay@3`, and
   >   `cells.presentation@3` (updating `PRESENTATION.md` question 21 from `@2` to `@3`).

   The ruling is in full in `FOR_THE_LEAD.md` and in `NEXT_REVISION.md`.

4. One form for "what is charted", shared by a hint and by an address, to be settled with the charts' proposal?

   > Answer 22 (the lead, 7 December 2026): As proposed. One shared chart-series specification across
   > `presentation.json` hints and viewer addresses, to be finalized with the charts proposal.

   The lead finalized it later the same day, in eight items, on the lane's branch at `d4be55668`. The eight were
   put from the charts' build (`VIEWER_AND_PACKAGER.md`, section 8, names them, and has held the charts level with
   the answers since 8 December 2026). Their wording as put is not in the repository, so each stands here under
   the lead's own title for it.

   > Answer 22, the eight chart-hint items (the lead, 7 December 2026):
   >
   > 1. **`worked` (`rate`, `turns`):** Agreed, restricted to that closed enum, always visibly labelled as
   >    viewer-derived, and never differentiating across gaps, `sample_only`, or categorical tracks.
   > 2. **Kind words (`line`, `strip`, `rows`, `pair`):** Agreed (the recorder refuses an unknown kind via
   >    `RecordingRefused`; the reader falls back cleanly on unknown future kinds).
   > 3. **Series order kept (`pair`):** Agreed: fix `series[0]` = x-axis and `series[1]` = y-axis, and require
   >    exactly 2 series for `pair`.
   > 4. **Absent `entity_id` means every entity of the track:** Agreed for explicit `entity_ids` tracks; for
   >    `populations@1` (`population_id` tracks, step 5), require an explicit `entity_id` (or refuse/cap) so an
   >    omitted `entity_id` cannot explode into 20,000+ series.
   > 5. **Scale ranges stay address/visitor-only, never in a hint:** Agreed (hard rule).
   > 6. **Time window and lineup omitted from hints for now:** Agreed.
   > 7. **Carry `member_id` in the series schema ahead of viewer member-quantity support:** Agreed.
   > 8. **Drop the 200,000-sample cap in `PRESENTATION.md`:** Agreed (the per-pixel-column min/max envelope is
   >    mathematically honest; keep the provisional <= 8 auto-opened charts / <= 8 series per chart
   >    opening-latency cap).

## What the answers add

All four are as proposed, the second with a yes. What follows is every addition and change the answers make. Each is
written into the text above, in the place named.

- **The seven rules, the note that drops the document whole, and a recorder that fails closed are approved**
  (answer 19). Nothing is added: "How the line is kept", "What the validators would hold" and "What a producer would
  write" now name the answer. The file, its digest, its cap and a path of a machine stay fatal.
- **The run a hinted time is held against** (answer 19): where `opening` gives neither `run_ids` nor
  `comparison_id`, `time_s` is held against the default opening run, and the document is dropped where no run that
  is not refused is open. In "The run a hinted time is held against" and in the note's list. What the default
  opening run is, is stated in `COMPARISONS.md` ("The opening, exactly"), and is the lane's choice, agreed by the
  lead on 10 December 2026 (O2). So is treating a `comparison_id` that opens on no run the same way (O24, agreed the
  same day).
- **Camera presets are this document's** (answer 20). The lead revised `SHAPES.md`, answer 4. `camera_presets@1` and
  `camera.preset` are retired. In "Where it stands", in the document's table and in "What it changes or removes in
  revision 1.6".
- **A preset's tests and tolerances are kept and written out** (answer 20): two places that are not one, and an
  `up` that is a unit vector and does not lie along the line of sight, by the tolerances the lead gave on
  `SHAPES.md`. The recorder refuses by them (`RecordingRefused`); the validators and the reader give
  `presentation.dropped`. In "A camera preset's tests", in the note's list and in "What a producer would write".
- **`see_through` stays on its shape, under `shape_forms@1`** (answer 20). In "How the line is kept".
- **The format, the file and the cap** (answer 21): `presentation.json` at the package's top in place of `views/`,
  and 256 KiB, provisional. Nothing is added. The format's name was agreed as `cells.presentation@2` and is now
  `cells.presentation@3`, by the ruling below.
- **One specification of a chart's series,** shared by this document's hints and the viewer's addresses (answer
  22). It is finalized, in the eight items below.

**What the second set adds:** the eight items of answer 22, and the ruling on versions.

- **`worked`** (item 1): a series may say `rate` or `turns` and no other word. It is always labelled as the
  viewer's, and nothing is worked across a gap, of a `sample_only` track or of a category. In "A series", in the
  note's list, in "What a producer would write" and in "What the view must never draw".
- **The four kind words** (item 2): `line`, `strip`, `rows`, `pair`. The recorder refuses another word; a reader
  draws its default and says so. In "A chart", under "Not a breach" and in "What a producer would write".
- **A `pair` has exactly two series,** the first across and the second up, and the order of a chart's series is
  kept (item 3). In "A chart" and in the note's list.
- **An absent `entity_id`** is every entity of a track that lists its entities, and a series on a population's
  track names its `entity_id` (item 4). In "A series", under "Not a breach" and in "What the view must never draw".
  `POPULATIONS.md` says the same where it speaks of charts.
- **No scale's range in a hint, as a hard rule** (item 5). In "A chart", in the note's list and in "What the view
  must never draw".
- **No window of time and no lineup in a hint, for now** (item 6). In "A chart" and in "Not in this proposal".
- **`member_id` is carried** in a series ahead of the viewer's reading of a quantity with members (item 7). In "A
  series". The form had it already.
- **The limit of 200,000 samples is dropped,** and the provisional caps of 8 charts opened first and 8 series a
  chart are kept (item 8). In "What the reader keeps, and what it fetches".
- **The format is `cells.presentation@3` and `schema_version` is `3.0.0`** (the ruling on versions). In "The
  document", in the worked example, in "What it changes or removes in revision 1.6" and in "Names proposed".

**The lane's choices, each agreed by the lead on 10 December 2026,** gathered:

- what the default opening run is (with `COMPARISONS.md`; O2);
- that a `comparison_id` which opens on no run that is not refused drops the document, as the default opening does
  (O24);
- that on a population's track the recorder requires the `entity_id` and a reader refuses the series that lacks it,
  of the three ways item 4 names (O21);
- that a track is kept at its samples only where any of its entries says `sample_only` (O22);
- the split, for a chart, between what is wrong in the document (the note, and the document dropped) and what is
  wrong only against a run (left out for that run, and said), with a chart's `scale` on the first side (O23).

**The worked example.** Its opening names a comparison, so its time is held against that comparison's first run.
Its one preset passes its tests: the two places are 40 apart, and `up` is at a right angle to the line of sight.
The second set changed its charts and its format, as said under it.

**What an answer asks of a text this document does not hold.**

- Answer 20 revises `SHAPES.md`, answer 4, and takes `camera_presets`, `camera_presets@1` and `camera.preset` out
  of what `SHAPES.md` describes as built. That document is not changed here.
- Answer 22's items are the charts' as much as this document's. `VIEWER_AND_PACKAGER.md`, section 8, said that
  `worked`, `scale`, the order of a pair's two series and the stretch of time were put to this proposal and not
  written into it. They are answered and written in here, and that section has since been brought level with it
  (8 December 2026). It now names this document as the form's text, and says of the charts as built what the eight
  items hold: `worked` and what it is never worked out of, a `pair` of exactly two series in their order, a series
  never spread over a population, and a scale's range, a stretch of time and a lineup that are the address's and
  the visitor's and never a hint's, with one reader that is told who asks.
- What a package of revision 2.0 writes as its version was put to the lead in `NEXT_REVISION.md` ("Still open with
  the lead, now answered"), and is answered there: `@3` and `3.0.0`.

## Added on 9 December 2026: four more things an opening may name

Proposed by the lane on 9 December 2026, and **approved by the lead as specified, all four, on 10 December 2026**
(`FOR_THE_LEAD.md`, "Revision 2.0 read, and every open choice answered"): "a `fields` entry as a field's id or
`{field_id, drawn}`, `drawn` over `slice`, `level` and `volume`, an unknown or unsupported way falling back to the
viewer's default with a note, and the recorder refusing a word that is not one of the three; `opening.exchange` as
`{track_id}` with an optional `entity_id`; `opening.trails_of`; `opening.select`. A stretch of time, a trail's length, a
scale's range, an opacity, a level of detail and a slice's place stay out of the hints." The lane built them before
promotion. Step 7 was built without them, each refused then as a field the document does not name; they are built since
("Built, the four additions", at this section's end).

Since the answers above, revision 2.0's view gained four things a visitor can turn on, and an opening can name none
of them: the way a field is drawn (a slice, a see-through volume, a level surface), what moved between bodies and a
field, every body's trail, and a part's card. A producer whose run is about bodies in a medium knows that its
package is best opened with the medium seen through, what the bodies took marked, their trails behind them and one
body's card open. Today the visitor has to find each by hand, which is what this proposal is there to spare.

Four additions to `opening`, each optional and each a hint as the others are: looked up in each run shown; shown
nothing for where a run does not declare what it names, which is no breach; and dropping the document whole only
where it is wrong in the document itself.

| Field | Type | What it means |
| --- | --- | --- |
| `fields` | a list whose entries are a field id, as above, or `{field_id, drawn}` | `drawn` is a list of words of the viewer's table of ways to draw a field: `slice`, `level`, `volume`. A word a reader does not know, and a way the field cannot take (a volume of a field given by a rule, or of one that lies on one layer), fall back to the viewer's default for that field, and the page says which word it left, as it does for a chart's `kind`. The recorder refuses a word that is not one of the three. |
| `exchange` | `{track_id}`, with `entity_id` optional | What moved between bodies and a field, shown first: a track of kind `exchange` (`FIELDS.md`), for every body, or for the one entity or member named. |
| `trails_of` | an entity id, or a member's id | The trails shown first: those of every body of that entity's type, or of every member of that member's population, with its own standing out. |
| `select` | an entity id, or a member's id | The part whose card is open first (`MODELLED_PARTS.md`). |

- **What they never give.** A stretch of time, a length of trail, a scale's range, an opacity, a level of detail,
  a place of a slice: those stay the viewer's defaults, the address's and the visitor's, as a chart's scale and
  window do (answer 22, items 5 and 6).
- **Wrong in the document itself:** a `drawn` that is not a list of words, an `exchange` that is not an object
  with a `track_id`, an id of the wrong form. The note `presentation.dropped`, and the document dropped whole.
- **Wrong against a run:** a field, a track or an entity the run does not declare; a `track_id` that is not an
  exchange there; an entity with no recorded place for a trail. That run shows nothing for it, and says why where
  it would stand.
- **`centre_on`, `select` and `trails_of` are three things** and may name three parts: the one kept in the
  middle, the one whose card is open, and the one whose kind's trails are drawn.

**The four questions, for the lead** (each answered yes, as asked, on 10 December 2026, above):

1. `fields` entries as `{field_id, drawn}`, with `drawn` a list of the words `slice`, `level` and `volume`, an
   unknown word or a way the field cannot take falling back to the viewer's default? This adds to the sentence
   above that how each field is drawn is the viewer's default.
2. `opening.exchange`, `{track_id}` with an optional `entity_id`?
3. `opening.trails_of`, an entity's or a member's id?
4. `opening.select`, an entity's or a member's id, opening that part's card?

**Built, the four additions, 10 December 2026** (on the lane's branch `spatial-replay-20-opening-data`, from
`spatial-replay-20` at `69bc979b2`).

- **The names,** in the engine's table and the reader's copy, held equal: the opening's fields `exchange`,
  `trails_of` and `select`; the ways to draw a field, `slice`, `level`, `volume`; a field entry's fields `field_id`
  and `drawn`; an exchange's `track_id` and `entity_id`. Nothing else enters: a stretch of time, a trail's length, a
  scale's range, an opacity, a level of detail or a slice's place is a field the document does not name, as before.
- **The ways the view offers, as the contract's table:** a slice and a level surface of every field (a level surface
  of a uniform epoch is none, and the view says why), and a volume only of a field with an epoch on a grid of more than
  one value along each axis. So a way a field cannot take is a volume: of a field given by a rule alone, or on a grid
  of one layer along an axis.
- **Wrong in the document** (both validators, `opening_wrong` and `openingWrong`, one function each; the note
  `presentation.dropped`, the document dropped whole and the package sound): a field entry that is neither an id nor an
  object of `field_id` and `drawn`, a `field_id` that is not an id, a `drawn` that is not a list of words (null is not
  given); a field given twice, by its id or in an object; an `exchange` that is not an object of `track_id` and
  `entity_id`, its track not an id, its entity not of an id's form or a member's; a `trails_of` or a `select` not of
  that form (the lead's O27, as `centre_on`). That the exchange's `entity_id` is held to the same form is the lane's
  choice, by the same rule (the lead's list names `centre_on`, a series' `entity_id`, `pairs.entities`, `trails_of`
  and `select`), and the lead agreed to it (`FOR_THE_LEAD.md`, "The promotion prepared by the lane", 10 December 2026).
- **No breach of the document** (the lane's choice, kept as built: the lane's lead, 10 December 2026): `drawn`
  absent or empty, which is the viewer's default; a word of `drawn` given twice, which is taken once; and
  `{field_id}` alone, a valid entry, the same as the field's id.
- **Wrong against a run** (no breach: the reader says it for that run, and the recorder refuses it): a field the run
  does not give (as before); a volume of a field the run gives that it cannot take; an exchange's track the run does
  not record, or not of kind `exchange`, or one that records nothing of the entity named (not among its `entity_ids`,
  nor a member of its population by its form); trails of an entity or a member the run does not declare, or with no
  place in the world recorded for a trail, found as the view's trails find one (a position track in the world, or a
  pose moving its frame in the world; a member's own pose, or its population's position track, else its pose track;
  none of it an illustration); and a part to open the card of that the run does not declare. A part with nothing to
  open a card on is none other: the view opens a card on every entity a run declares and on every member of a
  population it declares.
- **A word of `drawn` no reader knows** falls back to the viewer's default and is said, as a chart's unknown kind is;
  it drops nothing, and the recorder refuses it.
- **The recorder** takes the four in `presentation=` and refuses (`RecordingRefused`, before anything is written) a
  word of `drawn` not one of the three, and what is wrong against any run that gives the field, records the track or
  declares the part, and a track or a part no run records or declares: it fails closed.
- **The reader:** `pkg.hint()` gives, beside the opening's keys of before (its `fields` the ids of the fields shown
  first, of either form), where the document uses one of the four: `fields_drawn`, `[{field_id, drawn, said, left}]`
  for each field shown first (`drawn` the ways it names that the reader knows, in the table's order, or null where the
  default stands; `said` a sentence for each word it does not know; `left` each run shown that cannot take a way it
  names, `[{run_id, ways, says}]`); `exchange`, `{track_id, entity_id, left}` or null; `trails_of` and `select`, each
  `{entity_id, left}` or null; each `left` `[{run_id, says}]`, said in the opening's `left` too. A document that uses
  none of the four answers as before, key for key. Its functions, `addedLeft`, `drawnLeft`, `exchangeLeft`,
  `trailsLeft`, `selectLeft`, `fieldWays` and `hasPlace` (`src/spatial/presentation.js`), take a run's view, so that a
  page asks them of the runs it shows.
- **The fixtures:** `bodies-in-medium` (and its many bodies, `--medium-bodies`) opens on its own whole picture: its
  level seen through as a volume, what every body took, every body's trail with body-0's standing out, and body-0's card
  open (body-0 is the body the hint keeps in the middle). `comparisons` is wrong against its runs in three of the four:
  the speed as an exchange (as-set's is a quantity, with-inertia has none); the trails of the body, whose place no run
  records; the card of a part no run declares. It shows no field, since its runs give none and the view shows the first
  field a run shown gives; a field wrong against a run, seen through or a volume of a rule, is planted in copies in the
  tests. The producer's guide's example of bodies
  that take from a level on a grid gives the four, and records its bodies' places for their trails.
- **Held by tests:** the parity file's rows of what drops the document and what does not, in both validators; one
  rule in both languages, in the document and against every run of every fixture (the ways of every field, a place of
  every entity and of members 0 and 1 of every population, and an opening of each addition of each id); the reader's
  shape on the fixtures and on planted copies; a place for a trail held to the view's own rule
  (`tests/spatial_replay_view_parity.test.mjs`); and the recorder's refusals and its writing of the four, by test ids in
  the engine's test file.

**The view's side of the four, built on the lane's branch `spatial-replay-20-opening-view`** (`VIEWER_AND_PACKAGER.md`,
section 18.19). The page applies the four once, each in the viewer's one form, the form an address and the card's
controls give it, so that the address it then writes is the picture's own: the field shown first in the ways its
entry names (`field=<id>;drawn=<ways>`), or as the viewer's default where it names none; what moved, for every body
or the one named, over the viewer's own stretch (`exchange=<track>;whose=<entity>`); every body's trail of the named
one's kind, drawn the viewer's own way, the last stretch before the playhead (`trails=last@<entity>`); and the named
part's card, chosen as the page chooses any part, without a flight. A word of `drawn` no reader knows and a way a run
shown cannot take fall back to the viewer's default and are said where the field's line stands, in the reader's words
(`said`, `drawnLeft`); what a run shown cannot give of the exchange, the trails or the part is left out for that run
and said where it would stand (`exchangeLeft`, `trailsLeft`, `selectLeft`, asked of the runs actually shown). The
address wins word by word: its `field` (with or without ways), `exchange`, `trails` and `select` each keep the hint's
own from being applied, and the card says so. A dropped document applies none of the four; `opening=viewer` and the
card's press for the viewer's own opening show none of them. `centre_on`, `select` and `trails_of` may name three
parts. Applied once: none comes back after the visitor lets it go, through a seek, the arms built anew or a second arm
opened. A stretch of time, a trail's length, a scale's range, an opacity, a level of detail and a slice's place are
never taken from the hint. So `bodies-in-medium` opens with no word in the address on its whole picture (its level
seen through, what every body took, every body's trail with body-0's standing out, and body-0's card), the same
picture as the address that spells out the four opens, at 32 bodies and at 256.

## Built, 10 December 2026

**Built on the lane's branch `spatial-replay-20-hints`, made from the scale round's head `7bcd10453` with the
integration branch `spatial-replay-20` at `fb25a452f` merged into it: the document as data** (step 7 of revision
2.0). The view reads it since the view's last round of revision 2.0 (below, "The view's side").

- **The names,** in the engine's table (`src/cells/records/spatial_replay_contract.py`) and the reader's copy
  (`src/spatial/contract.js`, `presentation`), held equal by a test: the format `cells.presentation@3`, the file
  `presentation.json`, the cap of 256 KiB, the fields of the document, of an opening, of a chart, of a series and of a
  preset, the four kinds of chart, the two words of `worked`, the two sides, and the caps of 8 charts opened first and
  8 series each.
- **The manifest's `presentation` and the document's file,** in both validators, as every document is held
  (`manifest.field`, `path.form`, `path.missing`, `path.kind`, `size.cap`, `json.invalid`, `machine.path`, and at the
  play level `document.missing` and `document.digest`): problems, fatal (answer 19). No hint is read from a file any
  of them is said of. Since the lead's answer of 10 December 2026 (O28), a document nested more than 64 deep is
  `json.invalid` too, a problem of its file.
- **A breach of the document's meaning is the note `presentation.dropped`,** a code of its own (111 codes in all, two
  of them notes): the document is dropped whole and the package stays sound. One function in each language decides it
  (`presentation_wrong` and `presentation_held`; `presentationWrong` and `presentationHeld` in
  `src/spatial/presentation.js`), used by the tools' validator, the recorder, the reader's open, its hint and its
  whole check, and one note is said for a document, naming its first breach in this order: the format, the version,
  the fields it gives, `says`, the camera presets, the opening, the charts.
- **The opening, worked out in Python as the reader works it out:** "The opening, exactly" (`COMPARISONS.md`) as
  `cases_of`, `arms_of` and `opening_of`, beside `comparisons.js`, and an opening's runs as `opening_wrong`, beside
  `openingWrong`, standard library only, importing nothing of NumPy or JAX. A test holds the two equal on every fixture
  and on a sweep of manifests: runs, refused picks and comparisons taken away and reordered; a first comparison that is
  no object, a control missing or not among its cases, a case named twice; a refused pick alone in the first arm, the
  second and both; nought to three runs with no comparison; and the opening each run and each comparison names.
- **The run a hinted time is held against** is found from the manifest alone, and the time is held against that run's
  valid intervals, judged from its view alone (`hinted_time_wrong`), so that both validators judge it where each reads
  the view: on the side `at` a time in `[start_s, end_s]`, on the side `before` in `(start_s, end_s]`, as the reader
  holds an entity's life (`RunView.alive`).
- **A chart of a hint** is in the viewer's one form (`src/charts/request.js`, `readCharts` with a hint asking): an id of
  its own, no scale, at least one series of a track's id with an entity's, a member's and `worked` where given (null is
  not given), a label and a kind that are words where given, and a pair of exactly two series. A test holds both
  validators to `readCharts` on a table of chart forms, but for a field the form does not name, which `readCharts`
  passes over and the document refuses (below).
- **Camera presets** are the document's, with the tests and the tolerances `SHAPES.md` built: an id of its own, a label
  and a frame, a position, a target and an up of three numbers; the two places not one; the up a unit vector, not
  along the line of sight within 1e-9. A preset's frame is looked up in each run shown.
- **What one run cannot give** of the opening and of a chart is said by the reader for that run, and refused by the
  recorder (`series_left`, `opening_left`, `presentation_left`; `seriesLeft` and `openingLeft`): a track, a field or an
  entity it does not declare, a member its track does not list, a preset's frame it does not declare; something worked
  out of what is neither a cumulative quantity nor an unwrapped angle, or of a track kept at its samples only; a series
  on a population's track that names no member; and a kind that cannot draw what it is given.
- **The recorder** takes `presentation=`, a dictionary of `says`, `opening`, `charts` and `camera_presets`, writes
  `presentation.json` at the package's top with its format and version and names it in the manifest, and refuses,
  before anything is written (`RecordingRefused`), what a validator would drop and what the runs cannot give. A note
  `presentation.dropped` of its own check of what it wrote fails it too. A package with no hints is the bytes it was.
- **The packager** carries the document as its own bytes and gives its length and digest in the manifest's
  `presentation` (`documents`), as a refused pick's entry does. A source with no hints packs to the bytes it did.
- **The reader** (`src/spatial/package.js`): `openPackage` reads the document after the manifest and before any run's
  view, where the manifest names one, and keeps it as `pkg.presentation`. `await pkg.hint()` answers how the package is
  first shown: `{status: "none"}` where the manifest names no document (and the package opens as before:
  `pkg.opening` is unchanged); `{status: "unread"}` where its file had a problem; `{status: "dropped", note}`; or
  `{status: "read", says, opening, charts, presets}`. Its `opening` gives the arms, the run its time is held against,
  the time and its side, the preset and its object, what is centred, what is coloured by and the fields shown, with
  what each run shown cannot give of it (`left`). Each chart is in the document's order, in the one form, with
  whether its kind is known (a word it does not know is drawn as the viewer's default, and said), whether it is opened
  (past the first 8, or of more than 8 series, it is listed and not opened), and what each run shown cannot give of
  each series (`left`). It opens the run a time is held against, holds the time, and drops the document with its note
  where the time lies outside.
- **The fixtures:** `bodies-in-medium` opens at 1 s from above the medium, its first body in the middle and coloured
  by the level it met, the level shown, with two charts of the first body (the level it met, and what it holds);
  `comparisons` opens on its comparison `two-models` just before the setting changes, with a chart of the speed that
  only one of the two runs records, so that the reader has something to say of the other.
- **The folder `views/`** is gone from the specification's layout (section 5.2); nothing read it.
- **Milestone 0's driver** gives no hint: neither `MILESTONE_0.md` nor the driver says how its package is best opened.
  Its package is not recorded again.
- **The four additions of 9 December 2026** (above) were open with the lead then, and not built: each was refused as a
  field the document does not name. The lead approved them on 10 December 2026, and they are built since ("Built, the
  four additions", above).

**The lane's choices, each answered by the lead on 10 December 2026** (O25: 1 to 8 and 10 confirmed as built; the
ninth, yes, in the lead's words under it; the eleventh, O27, kept):

1. **A field the document does not name drops it,** at every level of it: the document is closed. So were the four
   additions while they were open (approved and built since). The viewer's `readCharts` passes over a chart's field it
   does not name.
2. **`run_ids` may name a refused pick,** whose arm shows its case refused, as a comparison's arm does; and the run a
   time is held against is the first named that is a run, or the second where the first is a refused pick, as the
   default opening run is found. The text above says "the first of them".
3. **An opening that shows no run that is not refused drops the document only where it gives a time,** since what the
   sentence holds is a time.
4. **The document's schema** (`schema/spatial_replay/presentation.schema.json`) states what a validator notes, not what
   it refuses: a document it refuses is dropped with the note, and its package stays sound.
5. **A chart of more than 8 series is listed and not opened,** as a chart past the first 8 is.
6. **What one run cannot give** adds to the list above what the charts' kinds refuse: a track that is not one number
   for each part, a member asked of a quantity that lists none, not listed or not named, a strip of a number, and a
   pair of every part of a track of several.
7. **The recorder refuses an id no run of the package declares, and what is wrong against any run that records it**:
   it fails closed (answer 19), where a validator lets runs differ.
8. **One note for a dropped document,** naming its first breach.
9. **A number of JSON too large for 64 bits in the document** is a breach of its meaning, a note, and not `value.finite`:
   the document is never fatal by what it says. The lead, 10 December 2026: a JSON number too large for a 64-bit
   float inside the document of hints drops the document (`presentation.dropped`): a stated exception to
   `value.finite`, so that a bad hint never refuses a package that is otherwise sound. The code already did so; the
   parity file's row "a hinted time too large for a 64-bit float (O25's ninth choice)" holds it in both validators,
   and the row "a hinted time of 4,301 digits (NB2)" holds it of an integer longer than Python reads as one, which the
   tools' validator had said `json.invalid` of, refusing the package (NB2 of the lead's review).
10. **The document's path** may be any path inside the package; the recorder and the fixtures write `presentation.json`
    at the top.
11. **An entity a hint names** (`centre_on`, a series' `entity_id`) is held to an id's form or a member's
    (`<population>:<number>`), as the viewer's charts read an entity: an entity whose id is words but not of an id's
    form cannot be named by a hint, and a document that names one is dropped. (Gathered in the final pass,
    10 December 2026.) The lead, the same day (O27): keep the id's form (an id, or `<population>:<number>`), the same
    for `centre_on`, a series' `entity_id`, `pairs.entities`, `trails_of` and `select`.

**The view's side, built on the lane's branch `spatial-replay-20-last-view`** (`VIEWER_AND_PACKAGER.md`, section 18.1). The page reads `pkg.hint()` before any arm is shown and opens a hinted package as it asks, once: the runs or the comparison, the time and its side, the camera's preset, the part kept in the middle, what colours the picture, the field shown (one at a time, the first a run shown gives) and the charts in their order on the workbench (those the reader opens), each in the viewer's one form and through the view's own choices. The card says "Opened as the package suggests", with what it applied, the producer's `says` as the package's words, what each run shown cannot give in the reader's own words (`openingLeft`, `seriesLeft`, asked of the runs actually shown), the charts listed and not opened, and one press to the viewer's own opening, which the address also asks for by `opening=viewer`. The address wins word by word: `compare`, `time` (with `side`), the camera's words, `colour`, `field` and `charts` each keep the hint's own from being applied; `centre_on` has no word of the address. The browser's back or forward to an entry of another package gives the view that entry's own words too. A dropped document is said with its note, one that could not be read with its problem, and either opens the package as the viewer opens any. Camera presets are offered on the card under "Look from", in each run shown that declares the preset's frame; a move of the camera by the visitor leaves the preset, and the card says so. The fixture `comparisons`, wrong against one of its runs, says so for that run. The four additions of 9 December are built in the view since (`VIEWER_AND_PACKAGER.md`, section 18.19; "The view's side of the four", in "Built, the four additions").

## Not in this proposal

A colour, a finish or a light (`SHAPES.md`, answer 2: they stay the viewer's); the ends of a colour scale, and the
range of a chart's scale (answer 22, item 5: a hard rule); a window of time for the charts and a lineup of the runs
(item 6: not for now); a playing speed, or a run packaged to loop (`DECISIONS.md`, decision 4: a later capability);
words written on the picture; several openings to choose from; a camera that moves along a path.
