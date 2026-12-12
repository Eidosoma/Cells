# Spatial replay v2: how a package's runs relate, a proposal

From the visualizer lane, 7 December 2026. **A proposal then; part of the contract at revision 2.0.**

**Where it stands.** The engine's lead answered its six questions on 7 December 2026, each as proposed, and four of
the answers add to it. Each answer stands under its question ("Questions for the lead, with the answers"), what they
add is listed ("What the answers add"), and each addition is written into the text where it belongs, so that this
document reads as what is agreed. The lead also gave the number: this proposal is for revision 2.0 of the contract,
which takes its breaking changes in one cut. A package of revision 2.0 writes its formats as `@3` and its
`schema_version` as `3.0.0` (the lead's ruling on versions, 7 December 2026; `NEXT_REVISION.md` has it in full).
Nothing of it was built then; it is built ("Built", below) and is part of revision 2.0. The owner said on 7 December
2026 that no backward compatibility is owed at this stage, so this proposal changes revision 1.6 where that is
cleaner, and says where. `NEXT_REVISION.md` places it among the others.

**How the answers are numbered.** The lead numbered them as `NEXT_REVISION.md` gathers the questions, 1 to 23. This
proposal's six questions are 13 to 18 there, and "answer 13" to "answer 18" in this text are the lead's on them. An
answer on another document is named with its document.

**Built, 8 December 2026, on the lane's branch of revision 2.0.** Step 2 of `NEXT_REVISION.md` is
built as this document holds it, with the answers' additions, on the lane's local integration branch
`spatial-replay-20` (promoted with the rest of revision 2.0). This document stays the proposal's record: its
text below is as it was agreed, and "Where it stands" above speaks of the day it was written. What is built:

- **The contract's data and both validators** (`src/cells/records/spatial_replay_validate.py`, `src/spatial/check.js`
  with `src/spatial/package.js`): the manifest's `parameters` and `comparisons`, a run's and a refused pick's
  `parameters` and `replicate`, the three kinds as a table in the name table (`comparison_kinds`), `changes`,
  `same_world`, `aligned_at`, `pairs` and `same`, and the six codes, with the same verdict and codes on every package
  (a table of breaches both read, and the sweeps of every fixture's values made wrong one at a time). What needs only
  the manifest is held as a reader opens a package; what needs a run's view or events, by the whole check.
- **The recorder** (version 0.4.0) takes them as "What a producer would write" shows, writes them as given, and
  refuses what a validator would refuse before anything is written. A producer that states no comparison writes both
  lists empty, with each run's parameters.
- **The packager and the reader** carry and keep them; the reader states the opening exactly as "The opening,
  exactly" has it (`src/spatial/comparisons.js`), and the view opens on it in place of the first two runs, the card
  saying what it opened on and an arm that is a refused pick alone said to be one.
- **The fixtures:** `comparisons`, the worked example below with a third comparison of two models and their speeds
  paired, in invented numbers; every other fixture declares the parameters its runs give. Milestone 0's driver
  states its own package's arms as a sweep over the drag: neither arm is called a control in the driver or in
  `MILESTONE_0.md`, so the kind the words support is a sweep: agreed by the lead on 9 December 2026.
- **The choices that were open to the lead** are built as this document makes them, each answered by the lead on
  10 December 2026: `"1"` as the unit of a parameter given words or `true` or `false` (O1: yes, `"1"`, any other
  refused); the opening, arm by arm and repeat by repeat (O2: yes, exactly as the contract's text has it); the codes
  of the checks no answer names (O3: yes, `run.parameters`, `comparison.sweep`, `comparison.field`,
  `comparison.change`). **More choices were made in the building, each the lane's, confirmed as built by the lead on
  10 December 2026 (O4):**
  - a comparison gives the fields of its own kind only, and another kind's field is `comparison.field`;
  - an entry of `pairs` names at least two cases;
  - a manifest whose `parameters` or `comparisons` is missing, or is not a list, is `manifest.field`, as any other
    required field of the manifest; the entries of `parameters` are held under `run.parameters`;
  - a run's or a refused pick's `parameters` that is missing or not an object is `run.parameters`, not `run.entry`,
    and the run is read on;
  - a number that is not finite is a number to a sweep: it is `value.finite` alone, and not `comparison.sweep` too (the
    lead, 9 December 2026: `value.finite` wherever a number of JSON is checked for being finite);
  - `aligned_at.event_kind` is held to the form of an event's kind, `<namespace>.<word>`;
  - the value a case gives a parameter, for a change or a sweep's point, is its first run's, or its refused pick's
    where it has no run (the case's runs and picks giving the same is held on its own);
  - a package whose first comparison cannot be read as one opens on its first two runs, and where neither arm of the
    first comparison is a run, the view opens no run and says so in words;
  - in the fixtures: the refused pick of `gaps` gives the parameters of its case, invented to fit its reason (a time
    step of 0.5 s); the fixture `comparisons` goes beyond the worked example with a parameter of words (`model`), one
    of `true` or `false` (`setting_held`, the parameter of the control's change) and a third comparison, two models;
  - Milestone 0's torque schedule, a list, left the run's parameters (see below): agreed by the lead on 9 December
    2026, and no longer open; and the packager kept its version, 0.2.0, since the bytes it wrote for a given source
    did not change (it is 0.3.0 since step 4).
- **Undecided, by this document's own words, and answered by the lead on 9 December 2026** ("What an answer asks of a
  text this document does not hold"): which code holds a number in JSON that is not finite or too large. It was built as
  answer 14 names it, `value.finite` for a parameter's number, every other such number keeping its field's own code;
  the lead answered `value.finite` wherever a number of JSON is checked for being finite, and step 6's second half
  built it so in both validators (`FIELDS.md`, "Built").
- **Not built, and left for the builder of the comparison's view:** all of "How the view would draw it" but the
  opening: the card's list of comparisons by their labels and the choice of one; what was changed on the card with the
  parameter's two values and their unit; a change's events marked on its arm's timeline and its tracks charted first;
  repeats a press away and a case's repeats as lines in its colour; differences charted; a sweep's chart of a quantity
  against its parameter; an overlay in one space where `same_world` says so, with lengths brought to one known unit;
  two models with `same` and `pairs`; and the limit of 32 runs on a chart. Nothing the view shows now contradicts
  "What the view must never draw": a refused arm is said and never drawn, runs stand side by side, and nothing is
  worked out of repeats. Where neither arm of the first comparison is a run, the view opens no run and says so; that
  builder may let the visitor choose runs there.

**Built, 9 December 2026: the view of a comparison,** on the same branch (`VIEWER_AND_PACKAGER.md`,
section 11, has what is built, the address's words and the costs measured). All of "How the view would draw it" is
built: the card's list of comparisons by label and kind, whose choice sets the arms by the opening's one rule (`armsOf`,
of which the opening is that rule applied to the first) and is carried by the address (`compare=`); what was changed,
with the parameter's two values and unit, its events marked on the timeline and its tracks charted first; a case's
repeats one at a time in space and every repeat a line in its case's tone on the card's chart; the difference of two
tracks that correspond, worked out by the viewer and said so, a point where both runs saved a sample and a blended point
marked where only one did, the fixed offset stated; a sweep's chart at the playhead, a refused point keeping its place
with its reason, and with two parameters a grid; an overlay in one space only where `same_world` says so (`space=one`),
each arm in its tone named in the legend, lengths brought to one known SI unit; two models named from their own views,
with `same` and `pairs`; no run opened where neither arm is a run, every run offered to choose from and each refused
pick said with its reason; and the limit of 32 runs on a chart, held and said. Each line of "What the view must never draw" is held by
a check with a planted fault, in the view's tests and in the browser check. **What is not built as written here, and
why:**

- **The difference is charted on the card only.** The workbench and the command line chart what the form of a chart
  holds (`PRESENTATION.md`, "A chart"), whose `worked` has two words; a third, for a difference of two runs, would be
  a change of that form, and the lead kept it closed (10 December 2026: `worked` stays closed to `rate` and `turns`
  for revision 2.0, and answer 22 is not opened again).
- **Repeats as lines in their case's tone: on the card's chart.** The workbench and the command line chart the runs
  shown in space, one repeat of each case, as before; the command line says so where an arm's case has repeats.
- **`pairs` decides what is charted against what on the card only,** for its chart and its difference. The workbench
  and the command line chart a track by its id in every run, so that two models' `speed` is charted in the first run
  and said not saved in the second, whose partner is `spin`. `pairs.entities` is read by nothing in the view: no chart
  or part of the view yet sets one run's entity beside another's.
- **Two arms in space** is held by there being two places in the view and no control that offers a third; the lens
  keeps the first two runs it is given, and says nothing of a third, which only code can ask for.
- **One timeline for both arms.** A change's events are marked on the one timeline the view has, named with the arm that
  has them, and not on a timeline of each arm. Its hatch, which was the first arm's alone, is now where any arm shown
  has no state, so that a changed case standing second is never shown whole.
- **Lengths in a unit outside the contract's table** fall back to side by side as written, but the reader refuses such a
  unit, so no package it opens reaches that: it is held by a test of the function alone.
- **A sweep of two parameters** is drawn as a grid of marks coloured by the value, on a scale of tones of the viewer's
  own; no fixture has such a sweep, so it is held by a test of the chart's core and by no browser row.
- **The first comparison that cannot be read.** "A package whose first comparison cannot be read as one opens on its
  first two runs" (above) was reached by no package both validators pass: each way of reaching it is a breach both
  refuse (a test writes each into the fixture). It is taken out. The reader still opens such a package, and it now opens
  on no run, with the reader's problems, and the visitor chooses runs: never two runs shown as if no comparison stood.
- **"Every list"** is read as every list of cases: a refused pick keeps its place, with its reason, in the comparison's
  words of its cases, in the card's words and on a sweep's axis. The lists of runs to show in space hold runs only, as a
  row of the browser check held before this: a refused pick is no run, and is not offered as one.
- **Choices the document does not make,** each the lane's, confirmed as built by the lead on 10 December 2026 (O5):
  of two models, the second arm less the first; in one space each arm is drawn in its tone and colour by value is not
  offered, nor a body model; side by side
  stays the default where `same_world` is true, and one space is the visitor's choice; the chosen comparison stays chosen
  when the visitor puts other runs in space, and the card then says that what it states is not drawn on them.

## What is missing, and why it is general

A package of revision 1.6 lists its runs, each with a `run_id`, a `case_id` and a label. It says nothing of how
they relate. The view shows the first two side by side (`src/lenses/spatial.js`), and the visitor chooses the rest.
What the runs differ in is written in a field no validator reads (`parameters`) or only in the labels.

Almost every experiment is a comparison, whatever it models:

- **A run and its control,** with one thing changed between them.
- **Repeats** of one case, which differ in their seed.
- **A sweep** over a parameter, where each case is a point. Milestone 0's own package is one, of two points: a
  rotor in two arms that differ in their drag, neither of them called the control (`MILESTONE_0.md`).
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
| `parameters` | list of objects | required, may be empty | The parameters a run may give: each `parameter_id` (id, once), `label` (words) and `unit` (words; below). |
| `comparisons` | list of objects | required, may be empty | The comparisons (below). |

Both fields are in every manifest of revision 2.0, empty where a package has nothing to say (answer 17).

**A parameter's `unit`.** The unit of its values, as words, as a quantity's is. A parameter with no unit gives
`"1"`, which the curve's fixture and the example of `POPULATIONS.md` write for a quantity with no dimension. That is
what a parameter whose values are words or `true` or `false` gives. *The lane's choice, agreed by the lead on
10 December 2026 (O1: yes, `"1"`, any other refused):* answer 14 asks that this be specified and names two
candidates, `""` and `"1"`. `"1"` leaves `unit` as words, which the
contract holds to at least one character that is not blank; `""` would need a form of its own.

**A run's entry** gains two fields, and a refused pick's entry the same two:

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `parameters` | object | required, may be empty | A value for each parameter the case sets: a number, which is finite (`value.finite`), words, or `true` or `false`, keyed by a declared `parameter_id`. The runs and refused picks of one case give the same. |
| `replicate` | whole number, from 0, never `true` or `false` | where its case has more than one run or pick; allowed on the one run of a case too (0, for example) | Which repeat it is: once within its case. |

**A comparison** (`comparisons[]`):

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `comparison_id` | id | required | Once among the manifest's comparisons. |
| `kind` | `control`, `sweep` or `models` | required | From the table below. |
| `label`, `says` | words | required | Its name, and what it compares, in the producer's words. |
| `cases` | list of ids | required | At least two cases, each once, each the case of a run or of a refused pick. A case groups its repeats across `runs` and `refused`, and a refused case stays in the lists and on a sweep (answer 13). |
| `same_world` | `true` or `false` | optional; absent, `false` | The cases' `world` frames are one frame: one origin and the same axes. Only then may the runs be drawn in one space (answer 16). |
| `aligned_at` | object | optional | `{event_kind, n}`: the times that correspond are those of the *n*-th exact event of that kind in each run (from 0). Absent, equal time from each run's own origin (section 13.3). It is held over runs: a refused pick has no events and is not held to it (answer 15). |
| `pairs` | object | optional | Where what corresponds has different ids in different cases: `tracks` and `entities`, each a list of objects that give an id for each case. Absent, equal ids correspond. |

**What each kind adds:**

| Kind | Its fields | What it says |
| --- | --- | --- |
| `control` | `control` (one of `cases`); `changes`, a list | One case is the control of the others. Each other case has at least one change. |
| `sweep` | `parameter_ids`, one or two declared parameters | Each case is a point: its runs and refused picks give a number for each parameter, and no two cases give the same point. `true` and `false` are no numbers here (answer 14). |
| `models` | `same` (words) | The cases are models of one thing. `same` says what they were given alike. |

**A change** (`changes[]` of a control): what was done to one case and not to its control.

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `case_id` | id | required | The case it is said of: one of `cases`, not the control. |
| `says` | words | required | The change, in words. |
| `parameter_id` | id | optional | The parameter that differs. The two values are the cases' own. |
| `event_ids` | list of ids | optional | Events of the case's runs that its control does not have. |
| `track_ids` | list of ids | optional | Tracks that hold what was changed, such as a prescribed setting. |

**A case that is a refused pick alone** has no run (answer 15). Its value of a change's parameter is read from its
entry in `refused`, from that entry's `parameters`. `event_ids`, `track_ids` and `aligned_at` are held across the
runs that are not refused, and across those only: a refused arm of a control, or a refused point of a sweep, has no
events and no tracks, and their absence is no breach.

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

The answers change nothing in the example, and two of them are shown by it.

- **`replicate`** (answer 13) stands on the two runs of `as-set`, where it must. The cases of one run give none
  here, and each may give one (0, for example).
- **A refused pick alone** (answer 15): the sweep's third point, `drag-quadrupled`, has no run. Its point on the
  sweep is read from its entry's `parameters`, and `aligned_at` is held over the runs of the other two cases only.

## What the validators would hold

Both validators, in the manifest and across the documents it names. Six codes are new.

- **`run.parameters`:** the manifest's `parameters` is a list of ids, each once, with a label and a unit; each key of
  a run's or a pick's `parameters` is one of them, and each value a number, words or `true` or `false`; a number is
  finite (`value.finite`, answer 14); a parameter that any run or pick gives words or `true` or `false` for has the
  unit `"1"` (the lane's choice, above, agreed by the lead on 10 December 2026); the runs and picks of one case give
  the same; `replicate` is a whole number from 0 and never `true` or `false`, there on each where a case has more
  than one run or pick, allowed where it has one, and once within its case (answer 13).
- **`comparison.field`:** a comparison's id stands once; its kind is of the table, with that kind's fields; its label
  and its words are words; `same_world` is `true` or `false`; `aligned_at` names a kind of event of which every run
  of every case has at least *n* + 1 exact ones. A case that is a refused pick alone has no run and is not held to
  it (answer 15).
- **`comparison.case`:** it names at least two cases, each once, and each is the case of a run or of a refused
  pick; a control is one of them.
- **`comparison.change`:** each case but the control has a change; a change's parameter is declared and has
  different values in the case and in its control, a case with no run giving its value in its refused pick's
  `parameters`; its events are events of every run of the case and of no run of the control; its tracks are tracks
  of every run of the case. Events and tracks are held across the runs that are not refused only: a case, or a
  control, that is a refused pick alone has none, and that is no breach (answer 15).
- **`comparison.sweep`:** each parameter is declared; every run and pick of every case gives a number for it, and
  `true` or `false` is refused as one (answer 14); no two cases give the same point.
- **`comparison.pair`:** each entry of `pairs` gives, for each case it names, a track (or an entity) that every run
  of that case declares; paired tracks are of one kind, and paired quantities of one unit, word for word, and one
  role.

**No capability** (answer 17). A capability the manifest requires must be required by every run (rule 17), and a
comparison is in no run. These are fields of the manifest in revision 2.0: `parameters` and `comparisons`, each
required and possibly empty. A reader that passes them over shows the runs by the visitor's choice, as today, and
misreads nothing recorded. That is said of a reader of `@3`. The manifest of revision 2.0 is a
`cells.experiment_package@3`, and a reader of revision 1.6 or 1.7 refuses it by its format (`manifest.format`), as
a reader of 2.0 refuses a manifest of `@2`: neither comes to a missing `parameters`.

**One package.** A comparison across two packages stays words only in revision 2.0, so that a validator still reads
one package (answer 18).

**The codes of the added checks.** Answer 14 names `value.finite` for a parameter's number. Where answers 13, 14 and
15 add a check and name no code, the code written above is the lane's choice, agreed by the lead on 10 December 2026
(O3): `run.parameters` for `replicate` and for a parameter's `unit`, `comparison.sweep` for `true` or `false` given
as a point, and `comparison.field` and `comparison.change` for what a refused pick is not held to.

**Neither validator would hold:** that a change named is the only difference between two cases; that two `world`
frames are one, where a package says so; that two models were given the same inputs; that repeats differ in their
seed alone; that a control is a fair one. A comparison is the producer's statement, and the view shows it as that.

## What a producer would write

A sketch, written before any recorder wrote this; the recorder now takes it as shown ("Built", above). `Run` then
took a run's parameters already, and wrote them unread.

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
- **The opening, exactly,** so that it can be read from the manifest alone. *The lane's choice, agreed by the lead on
  10 December 2026 (O2: the opening exactly as the contract's text has it):* answer 19 holds a hinted time against
  "the default opening run" (`PRESENTATION.md`), and both validators have to find the same one.
  - **The two arms.** Of a control: the control, then the first of `cases` that is not the control. Of a sweep or of
    two models: the first two of `cases`. Of a package with no comparison: the first two entries of `runs`, as
    today.
  - **The run of a case.** Of a case's repeats, the first in the manifest's `runs`. A case with no run, a refused
    pick alone, opens as refused and shows no run.
  - **The default opening run** is the first arm's run, or the second arm's where the first shows none. Where
    neither arm shows a run, no run that is not refused is open, and there is no default opening run.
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
- **An overlay in one space,** only where the comparison says `same_world: true` (answer 16): both arms about one
  origin, each in a tone of its own that the legend names. A press picks from either.
- **Lengths in an overlay.** Where the two runs give different length units, lengths are brought to one unit only
  between known SI units of length in the contract's table (`m`, `mm`, `um` and `nm` in revision 1.6). With any
  other unit the view falls back to side by side (answer 16).
- **When the coordinates are not shared:** side by side, as today, and the card says that the package does not say
  these runs share their coordinates.
- **Two models.** As a control's pair, with each run's model named from its own view, the package's `same` beside
  them, and `pairs` deciding what is charted against what.

## What the view must never draw

- **A refused case as an empty one.** It keeps its place in the list and on a sweep's axis, marked as refused, with
  its reason (answer 13). Nothing of it is drawn as a run.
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
- **The manifest gains `parameters` and `comparisons`,** both required and possibly empty, in revision 2.0
  (answer 17).
- **A refused pick's entry gains `parameters` and `replicate`.**
- **Two lines leave "What a validator does not hold":** a run's case parameters and its replicate identity.
- **The view's opening** is the first comparison, and no longer the first two runs of the manifest.
- **It removes nothing.**

## Names proposed

- The manifest's `parameters` and `comparisons`; a run's `replicate`; the kinds `control`, `sweep` and `models`;
  `changes`, `same_world`, `aligned_at`, `pairs`, `same`.
- Codes: `run.parameters`, `comparison.field`, `comparison.case`, `comparison.change`, `comparison.sweep` and
  `comparison.pair`.

## Questions for the lead, with the answers

The lead answered on 7 December 2026, on `NEXT_REVISION.md` at `dc8391c13`, as the owner relayed it. The answers are
numbered as that page gathers the questions: this proposal's questions 1 to 6 are its 13 to 18. Each answer stands
under its question in the lead's words.

1. A comparison names cases, and the runs and refused picks of one case are its repeats, with the same parameters
   and a `replicate` each?

   > Answer 13 (the lead, 7 December 2026): As proposed. Cases group repeats across runs and refused picks (keeping
   > refused cases visible in lists and sweeps). Require `replicate` to be a non-negative integer (not a bool),
   > mandatory when a case has more than one run or pick and permitted (for example 0) on a single-run case too.

2. A run's `parameters` read: declared once in the manifest with a label and a unit, and flat on each run?

   > Answer 14 (the lead, 7 December 2026): As proposed. Validate flat `run.parameters` against the manifest's
   > `parameters[]`. Specify clearly what `unit` holds for boolean and string parameters (`""` or `"1"`), require
   > finite numbers (`value.finite`), and reject booleans as numeric sweep values.

3. The three kinds, and a change as words with, where it can be, a parameter, events and tracks?

   > Answer 15 (the lead, 7 December 2026): As proposed (`control`, `sweep`, `models`; `changes[]` with required
   > `says` and optional `parameter_id`, `event_ids`, `track_ids`). Edge case to specify: when a case consists
   > solely of a refused pick (no runs), validate `parameter_id` on `refused.parameters` and apply `event_ids`,
   > `track_ids` and `aligned_at` across non-refused runs only (so a refused sweep point or arm does not trigger a
   > false validation failure on missing events).

4. An overlay in one space only where a comparison says `same_world`, and side by side otherwise?

   > Answer 16 (the lead, 7 December 2026): As proposed. Overlay in one space only when `same_world: true`, side by
   > side otherwise; convert lengths for overlay only across known SI length units in the contract's table (fall
   > back to side by side otherwise).

5. No capability, since rule 17 gives one that only the manifest needs no place: fields of the manifest in the next
   revision?

   > Answer 17 (the lead, 7 December 2026): As proposed. No capability: required (possibly empty) `parameters` and
   > `comparisons` fields in the 2.0 manifest.

6. A comparison across two packages of one `experiment.group` is said in words only, since a validator reads one
   package. Enough for now?

   > Answer 18 (the lead, 7 December 2026): As proposed. Cross-package comparisons stay words-only in 2.0 to
   > preserve single-package validation.

## What the answers add

All six are as proposed. What follows is every addition and change the answers make. Each is written into the text
above, in the place named.

- **`replicate` is a whole number from 0, never `true` or `false`** (answer 13): required where a case has more
  than one run or pick, and allowed on a case's one run. In the run's table and in `run.parameters`.
- **Refused cases stay in the lists and on a sweep** (answer 13). Nothing is added: the `cases` field and "What the
  view must never draw" said so, and now name the answer.
- **A parameter's `unit` where its values are words or `true` or `false`** (answer 14 asks that it be specified):
  `"1"`. Under the manifest's table and in `run.parameters`. The lane's choice, agreed by the lead on 10 December 2026
  (O1).
- **A parameter's number is finite,** under `value.finite` (answer 14). In the run's table and in `run.parameters`.
- **`true` and `false` are refused as a sweep's numbers** (answer 14). In the table of kinds and in
  `comparison.sweep`.
- **A case that is a refused pick alone** (answer 15): its value of a change's parameter is read from its entry in
  `refused`, and `event_ids`, `track_ids` and `aligned_at` are held across the runs that are not refused only. Under
  the table of a change, in `comparison.field` and `comparison.change`, and under the worked example, whose sweep
  already has such a point.
- **Lengths in an overlay** are converted only between known SI units of length in the contract's table, and
  otherwise the view falls back to side by side (answer 16). In "How the view would draw it".
- **`parameters` and `comparisons` are required, possibly empty, in the manifest of revision 2.0,** with no
  capability (answer 17). Under the manifest's table, in "No capability" and in "What it changes or removes in
  revision 1.6".
- **Across two packages: words only in revision 2.0** (answer 18). In "One package", under the validators' rules.
- **From answer 19, on `PRESENTATION.md`:** a hinted time is held against "the default opening run", so the opening
  is now stated exactly, from the manifest alone. In "The opening, exactly". The lane's choice, agreed by the lead on
  10 December 2026 (O2).
- **From the lead's ruling on versions,** later on 7 December 2026: a package of revision 2.0 writes its formats as
  `@3` and `schema_version` as `3.0.0`, so the manifest that holds `parameters` and `comparisons` is a
  `cells.experiment_package@3`. In "Where it stands" and in "No capability". No name of this proposal changes.

**The lane's choices, each answered by the lead on 10 December 2026,** gathered:

- `"1"` as the unit of a parameter that has none, and the check that holds it: a parameter that any run or pick
  gives words or `true` or `false` for has that unit (O1: yes, `"1"`, any other refused);
- what the opening is, arm by arm and repeat by repeat, and so what the default opening run is (O2: yes, the opening
  exactly as the contract's text has it);
- the codes of the checks for which an answer names none: `run.parameters`, `comparison.sweep`, `comparison.field`
  and `comparison.change`, as listed under the validators' rules (O3: yes).

**What the answers do not reach.** `pairs` is held as it was written, over the runs of each case it names. Answer
15 names `event_ids`, `track_ids` and `aligned_at` and not `pairs`. A refused pick declares no track and no entity,
so the rule as written asks nothing of a case with no run. That is said here and not added to the rule.

**What an answer asks of a text this document does not hold.** Answer 14 puts `value.finite` on a number written in
JSON. The contract's sentence for that code speaks of arrays, and a number in JSON that is too large for 64 bits is
refused today by its field's own code. The code is written here as the answer names it. The contract's text has to
say which of the two holds when revision 2.0 is written. (Answered by the lead on 9 December 2026: `value.finite`
wherever a number of JSON is checked for being finite; built in step 6's second half.)

## Not in this proposal

A number recorded for each run in the manifest, such as a final value, so that a sweep of hundreds is charted
without opening them; a test or a statistic across repeats; a comparison with measured data, which waits for
observation layers (specification, section 4.2); more than two arms in space.
