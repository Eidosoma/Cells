# Spatial replay v2: how a package is first shown, a proposal

From the visualizer lane, 7 December 2026. **A proposal, not part of the frozen contract.**

**Where it stands.** Written for the next revision of the contract, whose number is the lead's to give. Nothing of
it is built. The owner said on 7 December 2026 that no backward compatibility is owed at this stage, so this
proposal changes revision 1.6 where that is cleaner, and says where. It also moves one thing the lead agreed as
built, camera presets (`SHAPES.md`, answer 4), and asks. `NEXT_REVISION.md` places it among the others.

## What is missing, and why it is general

A package cannot say how it is best looked at first. The view opens every package the same way: the first two runs,
the run's start, a camera fitted to the shapes, no colour by value, and the first quantity of one entity as the one
chart (`src/lenses/spatial.js`). That suits a small run. It does not suit a run whose point is at a later time, in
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
- **A required capability,** as camera presets have on the lane's branch (`camera_presets@1`). A hint a reader must
  understand in order to play a run is no hint.
- **Dropping only the hint that is wrong.** A package would then open half as its producer meant, in a way no one
  chose. One rule is simpler to hold and to test: all of it or none.
- **The folder `views/`,** several documents to choose from. One opening is what is asked for. A second is a second
  entry of a list, when a producer needs one.

## How the line is kept

Seven rules. The first four are held by the validators and the reader, the last three by the view.

1. **Apart.** Hints are in `presentation.json` and nowhere else. A validator refuses nothing in a view for the sake
   of a hint, and reads no hint from one.
2. **Pointing only.** Each item names a run, a comparison, a track, an entity, a field or a frame that the package
   declares, or gives a time of the run or a camera's place. The document's schema has no place for anything else.
3. **Never required.** No capability names it. A reader that does not know the manifest's field passes it over, as
   it does any field it does not know, and that is all a hint asks.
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
stays on its shape, with its capability, as the lead ruled (`SHAPES.md`, answer 2).

## What a package would hold

### In the manifest

`presentation`, optional: an object with `file`, the document's path from the package's top, and at the play level
`documents`, `{<file>: {byte_length, sha256}}` of its exact bytes. This is the form a refused pick's entry has. The
document is the package's and not a run's, so its digest stands here and in no run's `documents`.

### The document (`cells.presentation@2`)

One JSON object, at most 256 KiB.

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `format` | `cells.presentation@2` | required | |
| `schema_version` | `2.x.y` | required | |
| `says` | words | optional | The producer's sentence on why it opens so. Shown as the package's words. |
| `opening` | object | optional | What is shown first (below). |
| `charts` | list of objects | optional | The charts shown first, in order (below). |
| `camera_presets` | list of objects | optional | Places to look from, as `SHAPES.md` built them: `{preset_id, label, frame_id, position, target, up}`. A preset is offered in each run shown that declares its frame. |

**`opening`**, every field optional:

| Field | Type | What it means |
| --- | --- | --- |
| `run_ids` | one or two run ids | The runs shown first. |
| `comparison_id` | id | In place of `run_ids`: a comparison of the manifest (`COMPARISONS.md`), opened as the view opens one. |
| `time_s`, `side` | a time; `at` or `before` | Where the playhead starts: inside a valid interval of the first run shown. `side` as section 9.3 has it; absent, `at`. |
| `camera_preset_id` | id | One of `camera_presets`. |
| `centre_on` | entity id | What is kept in the middle: an entity that has a frame, or a member of a population (`POPULATIONS.md`). |
| `colour_by` | object | `{track_id}`, with `member_id` for a quantity with members; or `{field_id}` (`FIELDS.md`). |
| `fields` | list of field ids | The fields shown first. How each is drawn is the viewer's default. |

**A chart** (`charts[]`):

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `chart_id` | id | required | Once among the document's charts. |
| `label` | words | optional | A heading for the chart. Never a label of a quantity: each series keeps its track's own. |
| `kind` | words | optional | A word of the viewer's own table of kinds of chart. One it does not know is drawn as its default. |
| `series` | list of objects | required | At least one: each `{track_id}`, with `entity_id` for a track of several entities and `member_id` for a quantity with members. The tracks named are charted together. |

An id is looked up in each run shown. A run that does not declare it shows nothing for it, and that is no breach.

### Where this meets two other proposals

- **The viewer's charts and their addresses** are another builder's. This proposal says only which tracks a package
  wants charted first and together. Which kinds of chart there are, how two series share an axis, and how a chart is
  written into an address are that proposal's. One thing is asked of it: that "what is charted" has one form, which
  an address and a hint both use, so that one piece of code reads both. The `series` above is provisional until
  that form is settled, and so is the `kind`'s word in the example.
- **`BODY_MODELS.md`** says how a package names a viewer's model for an entity and binds its tracks to it. Whether
  that is a hint by the test above is that proposal's to say. A hint of this document never chooses a model:
  `centre_on` and `colour_by` name entities and tracks, and apply to whatever draws them.

### A worked example

Invented numbers: the turning part of the producer's guide, with the comparison of `COMPARISONS.md`.

```json
{
 "format": "cells.presentation@2",
 "schema_version": "2.0.0",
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
  {"chart_id": "speed-and-setting", "label": "Speed, and the setting that drives it", "kind": "lines",
   "series": [{"track_id": "speed"}, {"track_id": "setting"}]},
  {"chart_id": "angle", "series": [{"track_id": "angle"}]}
 ],
 "camera_presets": [
  {"preset_id": "from-the-side", "label": "From the side", "frame_id": "world",
   "position": [40.0, 0.0, 6.0], "target": [0.0, 0.0, 6.0], "up": [0.0, 0.0, 1.0]}
 ]
}
```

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
- it is no larger than its cap (`size.cap`) and is JSON (`json.invalid`);
- it holds no path of a machine (`machine.path`, rule 11);
- at the play level the manifest gives its length and digest, and the file is those bytes (`document.missing`,
  `document.digest`, rule 8).

**As a note,** under one new code, `presentation.dropped`: anything wrong in what the document says. Its format or
version is not the contract's. A field is of the wrong type. An id is used twice. `opening` gives both `run_ids`
and `comparison_id`, or names a run, a comparison or a preset that is not declared. A time lies outside the first
run's valid intervals. A preset fails the tests the lead set for it (`SHAPES.md`, answer 4): its position and its
target are one place, or its `up` lies along the line of sight. A chart has no series. Both validators give the
note for the same documents, and the reader then drops the document.

**Not a breach:** a track, an entity or a field that one of the runs shown does not declare. Runs differ, and a
hint is looked up in each.

**Neither validator would hold:** that an opening shows what matters; that a preset has anything in sight; that two
tracks charted together belong together.

## What a producer would write

A sketch. No recorder writes this yet.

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
- **It refuses what a reader would only note.** A producer who names a track that none of its runs declares has
  made a mistake, and is told before anything is written (`RecordingRefused`).
- **The packager copies the document byte for byte** and adds its length and digest to the manifest.

## What the reader keeps, and what it fetches

- **Fetched:** the one document, after the manifest and before any run's view. Nothing else is fetched for a hint
  that would not be fetched for the same choice made by hand.
- **Kept:** the document as read, and whether the view still stands as it opened.
- **The limits proposed, provisional:**
  - **256 KiB for the document.** It holds ids, times and a few cameras. It is read before the first picture, so it
    is capped at a quarter of the manifest's megabyte. Milestone 0's whole opening is 74,594 bytes
    (`VIEWER_AND_PACKAGER.md`, section 6).
  - **At most 8 charts opened first, of at most 8 series each.** A chart reads each of its tracks whole, up to
    200,000 samples (`src/lenses/spatial_chart.js`), before it draws. What it waits for: the time to the first
    picture with 1, 8 and 64 series asked for, on a real package. Charts past the limit are listed and not opened.

## How the view would draw it

- **It opens as hinted:** the runs or the comparison, the time and its side, the camera, the centre, the colour and
  the charts.
- **It says so.** The card carries "Opened as the package suggests", the producer's `says` as the package's words,
  and one press to the viewer's own opening.
- **Presets** are offered on the card by their labels, as built (`SHAPES.md`, "The view"). A move of the camera by
  the visitor leaves the preset, and the card says so.
- **A hinted chart** is a chart like any other. It can be closed or changed, and every track it does not name is
  still offered.
- **A dropped document** is said in the package's information, with the note. The package opens as the viewer
  opens any.

## What the view must never draw

- **A hint in place of an honest mark.** Rule 7 above: none of them can be moved or silenced.
- **A hinted time as the state where the run has none.** A time outside the valid intervals drops the document. A
  time where one arm has no state shows that arm as having none.
- **A scale, a unit or a quantity's label from a hint.** The scale is read from the data, as today, for every run
  shown.
- **Two series on one axis because a hint put them together,** where their units differ. How a chart treats two
  units is the viewer's rule and not the package's.
- **The producer's `says` as a finding.** It is shown as the package's sentence about its own opening.
- **A hint applied twice.** After the visitor's first change the package no longer steers.

## What it changes or removes in revision 1.6

- **Removed: the folder `views/`** of section 5.2 ("optional presentation presets"), which nothing reads. One file,
  `presentation.json`, takes its place.
- **A fifth format of the family,** `cells.presentation@2`, and an optional `presentation` in the manifest.
- **A second code that is a note.** Revision 1.6 has one, `capability.optional`.
- **Sections 13.1 and 13.2** read their camera presets from this document.
- **The view's opening** takes its hints before its own defaults.

**It changes on the lane's branch, and in an answer the lead gave** (neither is in revision 1.6):

- `camera_presets` leaves the run's view for this document.
- The capability `camera_presets@1` goes, and the code `camera.preset` with it. The tests the lead set for a preset
  stay, and give the note.
- `see_through` stays where it is.

## Names proposed

- The format `cells.presentation@2`; the file `presentation.json`; the manifest's `presentation`.
- `opening` with `run_ids`, `comparison_id`, `time_s`, `side`, `camera_preset_id`, `centre_on`, `colour_by` and
  `fields`; `charts` with `chart_id`, `label`, `kind` and `series`; `camera_presets`.
- One code, a note: `presentation.dropped`.

## Questions for the lead

1. Hints in one document of their own, with no capability, their breaches of meaning a note and the document then
   dropped whole?
2. Camera presets moved there, out of the run's view, with `camera_presets@1` and `camera.preset` gone? This
   changes your answer 4 on `SHAPES.md`, which agreed them as built.
3. The name `cells.presentation@2`, the file at the package's top in place of `views/`, and the cap of 256 KiB?
4. One form for "what is charted", shared by a hint and by an address, to be settled with the charts' proposal?

## Not in this proposal

A colour, a finish or a light (`SHAPES.md`, answer 2: they stay the viewer's); the ends of a colour scale; a
playing speed, or a run packaged to loop (`DECISIONS.md`, decision 4: a later capability); words written on the
picture; several openings to choose from; a camera that moves along a path.
