# Spatial replay v2: how a package's runs relate, a proposal

From the visualizer lane, 7 December 2026. **A proposal, not part of the frozen contract.**

**Where it stands.** Written for the next revision of the contract, whose number is the lead's to give. Nothing of
it is built. The owner said on 7 December 2026 that no backward compatibility is owed at this stage, so this
proposal changes revision 1.6 where that is cleaner, and says where. `NEXT_REVISION.md` places it among the others.

## What is missing, and why it is general

A package of revision 1.6 lists its runs, each with a `run_id`, a `case_id` and a label. It says nothing of how
they relate. The view shows the first two side by side (`src/lenses/spatial.js`), and the visitor chooses the rest.
What the runs differ in is written in a field no validator reads (`parameters`) or only in the labels.

Almost every experiment is a comparison, whatever it models:

- **A run and its control,** with one thing changed between them. Milestone 0's own package is one: a rotor in two
  arms that differ in their drag (`MILESTONE_0.md`).
- **Repeats** of one case, which differ in their seed.
- **A sweep** over a parameter, where each case is a point.
- **Two models of one thing,** run on the same inputs.

The specification asks for it and gives it no place: "case parameters and replicate/seed identity must be
discoverable" (section 5.3), and the first release is to compare two arms (section 13.3). The contract's own text
lists a run's parameters and its replicate identity among what no validator holds.

## The main choice

**A comparison is a statement in the manifest about cases, of a kind from a table.**

- **It names cases, not runs.** The runs of one case are its repeats: that is what a `case_id` is for (the lead's
  answer on names, `FOR_THE_LEAD.md`, question 3d). A refused pick has a `case_id` too, so a control or a point of
  a sweep that a check refused keeps its place and is shown there as refused.
- **What differs is data where it can be.** A run's `parameters` become a field the validators read. A change is
  given in words, always, and beside them as the parameter, the events and the tracks that differ, where there are
  such.
- **The kinds are a table:** `control`, `sweep` and `models`. A later kind is one more line.
- **It is in the manifest,** which a reader has before it opens any run, and needs no capability.

**Set aside:**

- **A field on each run that names its control.** It serves pairs and nothing else: a sweep and a set of repeats
  have no one partner.
- **Left to the viewer to work out** from the parameters (the runs that differ in one of them are a sweep). A
  relation the producer did not state would then be shown as the package's.
- **A document of its own.** A comparison is about the package, and the manifest is where a package speaks. It is
  small: the example below is under 2 kB.
- **Repeats as a kind of comparison.** They are already what a case's runs are. A second way to say it could
  disagree with the first.

## What a package would hold

### In the manifest

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `parameters` | list of objects | required, may be empty | The parameters a run may give: each `parameter_id` (id, once), `label` (words) and `unit` (words). |
| `comparisons` | list of objects | required, may be empty | The comparisons (below). |

**A run's entry** gains two fields, and a refused pick's entry the same two:

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `parameters` | object | required, may be empty | A value for each parameter the case sets: a number, words, or `true` or `false`, keyed by a declared `parameter_id`. The runs and refused picks of one case give the same. |
| `replicate` | whole number | where its case has more than one run or pick | Which repeat it is: once within its case. |

**A comparison** (`comparisons[]`):

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `comparison_id` | id | required | Once among the manifest's comparisons. |
| `kind` | `control`, `sweep` or `models` | required | From the table below. |
| `label`, `says` | words | required | Its name, and what it compares, in the producer's words. |
| `cases` | list of ids | required | At least two cases, each once, each the case of a run or of a refused pick. |
| `same_world` | `true` or `false` | optional; absent, `false` | The cases' `world` frames are one frame: one origin and the same axes. Only then may the runs be drawn in one space. |
| `aligned_at` | object | optional | `{event_kind, n}`: the times that correspond are those of the *n*-th exact event of that kind in each run (from 0). Absent, equal time from each run's own origin (section 13.3). |
| `pairs` | object | optional | Where what corresponds has different ids in different cases: `tracks` and `entities`, each a list of objects that give an id for each case. Absent, equal ids correspond. |

**What each kind adds:**

| Kind | Its fields | What it says |
| --- | --- | --- |
| `control` | `control` (one of `cases`); `changes`, a list | One case is the control of the others. Each other case has at least one change. |
| `sweep` | `parameter_ids`, one or two declared parameters | Each case is a point: its runs give a number for each parameter, and no two cases give the same point. |
| `models` | `same` (words) | The cases are models of one thing. `same` says what they were given alike. |

**A change** (`changes[]` of a control): what was done to one case and not to its control.

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `case_id` | id | required | The case it is said of: one of `cases`, not the control. |
| `says` | words | required | The change, in words. |
| `parameter_id` | id | optional | The parameter that differs. The two values are the cases' own. |
| `event_ids` | list of ids | optional | Events of the case's runs that its control does not have. |
| `track_ids` | list of ids | optional | Tracks that hold what was changed, such as a prescribed setting. |

### A worked example

Invented numbers, at the source level: the producer's guide's turning part, in four runs and one refused pick. The
case `as-set` has two repeats.

```json
{
 "parameters": [{"parameter_id": "drag", "label": "Drag on the part", "unit": "pN nm s"}],
 "runs": [
  {"run_id": "as-set-0", "case_id": "as-set", "replicate": 0, "label": "As set up, first repeat",
   "view": "runs/as-set-0/view.json", "source_arrays": "runs/as-set-0/source_arrays.json", "parameters": {"drag": 0.25}},
  {"run_id": "as-set-1", "case_id": "as-set", "replicate": 1, "label": "As set up, second repeat",
   "view": "runs/as-set-1/view.json", "source_arrays": "runs/as-set-1/source_arrays.json", "parameters": {"drag": 0.25}},
  {"run_id": "drag-doubled", "case_id": "drag-doubled", "label": "Twice the drag",
   "view": "runs/drag-doubled/view.json", "source_arrays": "runs/drag-doubled/source_arrays.json", "parameters": {"drag": 0.5}},
  {"run_id": "setting-held", "case_id": "setting-held", "label": "The setting never changed",
   "view": "runs/setting-held/view.json", "source_arrays": "runs/setting-held/source_arrays.json", "parameters": {"drag": 0.25}}
 ],
 "refused": [
  {"run_id": "drag-quadrupled", "case_id": "drag-quadrupled", "file": "refused/drag-quadrupled.json", "parameters": {"drag": 1.0}}
 ],
 "comparisons": [
  {"comparison_id": "held-against-changed", "kind": "control", "label": "The setting held, and the setting changed",
   "says": "The same part and the same drag. In one case the drive's setting is changed half way through.",
   "cases": ["setting-held", "as-set"], "control": "setting-held", "same_world": true,
   "changes": [{"case_id": "as-set", "says": "At 0.5 s the drive's setting goes from 8 to -4 pN nm.",
     "event_ids": ["setting-changed"], "track_ids": ["setting"]}]},
  {"comparison_id": "across-drag", "kind": "sweep", "label": "Across the drag",
   "says": "The same schedule at three values of the drag.",
   "cases": ["as-set", "drag-doubled", "drag-quadrupled"], "parameter_ids": ["drag"],
   "aligned_at": {"event_kind": "example.setting_changed", "n": 0}}
 ]
}
```

## What the validators would hold

Both validators, in the manifest and across the documents it names. Six codes are new.

- **`run.parameters`:** the manifest's `parameters` is a list of ids, each once, with a label and a unit; each key of
  a run's or a pick's `parameters` is one of them, and each value a number, words or `true` or `false`; the runs
  and picks of one case give the same; `replicate` is a whole number, there on each where a case has more than one,
  and once within its case.
- **`comparison.field`:** a comparison's id stands once; its kind is of the table, with that kind's fields; its label
  and its words are words; `same_world` is `true` or `false`; `aligned_at` names a kind of event of which every run
  of every case has at least *n* + 1 exact ones.
- **`comparison.case`:** it names at least two cases, each once, and each is the case of a run or of a refused
  pick; a control is one of them.
- **`comparison.change`:** each case but the control has a change; a change's parameter is declared and has
  different values in the case and in its control; its events are events of every run of the case and of no run of
  the control; its tracks are tracks of every run of the case.
- **`comparison.sweep`:** each parameter is declared; every run and pick of every case gives a number for it; no two
  cases give the same point.
- **`comparison.pair`:** each entry of `pairs` gives, for each case it names, a track (or an entity) that every run
  of that case declares; paired tracks are of one kind, and paired quantities of one unit, word for word, and one
  role.

**No capability.** A capability the manifest requires must be required by every run (rule 17), and a comparison is
in no run. These are fields of the manifest in the next revision. A reader that passes them over shows the runs by
the visitor's choice, as today, and misreads nothing recorded.

**Neither validator would hold:** that a change named is the only difference between two cases; that two `world`
frames are one, where a package says so; that two models were given the same inputs; that repeats differ in their
seed alone; that a control is a fair one. A comparison is the producer's statement, and the view shows it as that.

## What a producer would write

A sketch. No recorder writes this yet. `Run` already takes a run's parameters, and today writes them unread.

```python
rec.write(
    directory,
    ...,
    parameters=[{"parameter_id": "drag", "label": "Drag on the part", "unit": "pN nm s"}],
    runs=[
        run_of("as-set-0", case="as-set", replicate=0, drag=0.25),
        run_of("as-set-1", case="as-set", replicate=1, drag=0.25),
        run_of("drag-doubled", case="drag-doubled", drag=0.5),
    ],
    comparisons=[
        {"comparison_id": "across-drag", "kind": "sweep", "label": "Across the drag",
         "says": "The same schedule at two values of the drag.",
         "cases": ["as-set", "drag-doubled"], "parameter_ids": ["drag"]},
    ],
)
```

The recorder writes the comparisons as given, and the validator it runs holds them before the package is put in
place. It works nothing out: it finds no sweep and names no control.

## What the reader keeps, and what it fetches

- **Kept from the opening:** the manifest, whole, at most 1 MiB. The comparisons are in it, so the choice of what to
  open is made before any run's view is read. A run's entry at the play level is about 600 bytes (the contract's
  own example), so a manifest holds about 1,700 runs.
- **Fetched for the arms:** the views and the first resources of the runs shown in space, two as today.
- **Fetched for a chart across runs:** the view of each run charted, and the resources of the one track charted.
- **The limit proposed, provisional: a chart across at most 32 runs at once, and two arms in space.** A run that is
  charted costs its view, up to 8 MiB of JSON to read, and at least one resource. The only opening measured is
  Milestone 0's two arms: 17 files and 74,594 bytes, with the first picture in 1.4 s (`VIEWER_AND_PACKAGER.md`,
  section 6). What it waits for: the time and the memory to open 32 runs of a real package. A comparison with more
  runs than the limit shows 32 and says which, and the visitor chooses others.

## How the view would draw it

- **Opening pairs.** A package that declares comparisons opens on its first: the control and the first other case,
  or a sweep's first two points. The card lists the comparisons by their labels, and choosing one sets the arms.
  The visitor may still put any run beside any other.
- **What was changed** stands on the card in the package's words, with the parameter's two values and their unit.
  Events a change names are marked on the timeline of the arm that has them. Tracks it names are charted first.
- **Repeats.** In space, one repeat of a case at a time, with the others a press away. On a chart, every repeat as
  a line in the case's colour.
- **Differences charted.** For two tracks that correspond, of one unit: the later case less the control, drawn as a
  series of its own and labelled as worked out by the viewer. It has a point where both runs hold a saved sample at
  one time, after `aligned_at`. Where the times differ it has one where each track's own policy gives a value, and
  the point is marked as blended.
- **A sweep.** A chart of a chosen quantity against the parameter, at the playhead's time: one mark for each run,
  that run's own value under its own policy, and several marks at one place for repeats. With two parameters, a
  grid of marks coloured by the value.
- **An overlay in one space,** where the comparison says `same_world`: both arms about one origin, each in a tone
  of its own that the legend names, with lengths brought to one unit. A press picks from either.
- **When the coordinates are not shared:** side by side, as today, and the card says that the package does not say
  these runs share their coordinates.
- **Two models.** As a control's pair, with each run's model named from its own view, the package's `same` beside
  them, and `pairs` deciding what is charted against what.

## What the view must never draw

- **A refused case as an empty one.** It keeps its place in the list and on a sweep's axis, marked as refused, with
  its reason. Nothing of it is drawn as a run.
- **A partial or failed arm as a whole one.** Its timeline stays hatched where it has no state, a difference has no
  point there, and its mark on a sweep says what it is.
- **A difference across units, or between tracks that do not correspond.**
- **Time stretched to make two runs line up** (section 13.3). `aligned_at` shifts one run by a fixed offset, and
  the view states the offset.
- **Two runs in one space without `same_world`.** Two pictures laid over each other would claim a common frame.
- **A mean, a band or a spread of repeats as recorded.** Each is the viewer's, is labelled so, and has a point only
  where every repeat has a value.
- **A cause.** "What was changed" is the package's statement. The view repeats it and concludes nothing.
- **A verdict.** Whether an experiment was judged, and its answer, stay the manifest's two facts (section 5.3).

## What it changes or removes in revision 1.6

- **A run's `parameters` is read.** In 1.6 it is passed over. It becomes required, flat, and keyed by parameters the
  manifest declares. The fixtures' `parameters` (`planned_end_s`, `sample_interval_s`) are then declared or moved.
- **A `case_id` gains its meaning:** the runs and refused picks of one case are repeats and give the same
  parameters. In 1.6 it is an id that nothing reads.
- **The manifest gains `parameters` and `comparisons`,** both required and possibly empty.
- **A refused pick's entry gains `parameters` and `replicate`.**
- **Two lines leave "What a validator does not hold":** a run's case parameters and its replicate identity.
- **The view's opening** is the first comparison, and no longer the first two runs of the manifest.
- **It removes nothing.**

## Names proposed

- The manifest's `parameters` and `comparisons`; a run's `replicate`; the kinds `control`, `sweep` and `models`;
  `changes`, `same_world`, `aligned_at`, `pairs`, `same`.
- Codes: `run.parameters`, `comparison.field`, `comparison.case`, `comparison.change`, `comparison.sweep` and
  `comparison.pair`.

## Questions for the lead

1. A comparison names cases, and the runs and refused picks of one case are its repeats, with the same parameters
   and a `replicate` each?
2. A run's `parameters` read: declared once in the manifest with a label and a unit, and flat on each run?
3. The three kinds, and a change as words with, where it can be, a parameter, events and tracks?
4. An overlay in one space only where a comparison says `same_world`, and side by side otherwise?
5. No capability, since rule 17 gives one that only the manifest needs no place: fields of the manifest in the next
   revision?
6. A comparison across two packages of one `experiment.group` is said in words only, since a validator reads one
   package. Enough for now?

## Not in this proposal

A number recorded for each run in the manifest, such as a final value, so that a sweep of hundreds is charted
without opening them; a test or a statistic across repeats; a comparison with measured data, which waits for
observation layers (specification, section 4.2); more than two arms in space.
