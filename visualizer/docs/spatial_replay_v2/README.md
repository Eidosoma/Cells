# Spatial replay v2

A saved experiment, played back in three dimensions: bodies that move and turn, shafts that rotate, curves that
bend, with the quantities the run recorded beside them. Everything that moves comes from what the run saved. This
folder holds the specification and what has been decided about it.

## Status, 10 December 2026

- **The contract is at revision 2.0, with recorder 0.4.0,** promoted over revision 1.7 (on main from 8 December
  2026, D484, with recorder 0.3.0). The points below say how it got there.
- **Revision 2.0 was built on the lane's integration branch `spatial-replay-20`, and is promoted as one.** Every
  part the lead's answers of 7, 9 and 10 December 2026 give it is built: the cut to the `@3` formats and
  `schema_version` 3.0.0; comparisons and a run's parameters (`COMPARISONS.md`); a field given by a rule and on a
  grid, and an exchange between bodies and a field (`FIELDS.md`); storage (each chunk's least and most, no map of an
  entity axis, bricks); populations, a large sheet stated through them, and summaries (`POPULATIONS.md`); body
  models and what models a part (`BODY_MODELS.md`, `MODELLED_PARTS.md`); large fields end to end, measured up to
  the limit of a run's fields, 4 GiB (`FIELDS.md`, "Built"); and the document of hints, `cells.presentation@3`
  (`PRESENTATION.md`). Each is held by both validators, written by the engine's recorder (version 0.4.0), carried
  by the packager and read by the reader, with fixtures and tests. The contract's text
  (`visualizer/schema/SPATIAL_REPLAY.md`) describes what revision 2.0 holds, and `AMENDMENTS.md` what each step put
  into the specification.
- **What the view draws of it:** a comparison's runs side by side; a field given by a rule and on a grid;
  populations, a large sheet and a summary; what each body took from a field, and every body's trail; each body by
  the model its package names, at the run's speed; the card of how a part is modelled; and a package opened as its
  hints ask, once (`VIEWER_AND_PACKAGER.md`, sections 11 to 18).
- **The engine's lead reviewed revision 2.0 step by step and lands it once,** engine and viewer together, so that
  `@3` names one format on main (the lead, 9 December 2026). On 10 December 2026 the lead answered every choice
  still open (`FOR_THE_LEAD.md`, "Revision 2.0 read, and every open choice answered"): among them 4 GiB promoted as
  the limit of a run's fields, as measured; a JSON document nested at most 64 deep, the same in both validators; and
  a map of a `sample` axis refused. The four additions to an opening proposed on 9 December 2026
  (`PRESENTATION.md`) were approved by the lead as specified on 10 December 2026, and are built as data before promotion (`PRESENTATION.md`, "Built, the four additions"), and by the view (`VIEWER_AND_PACKAGER.md`, section 18.19).
- **The contract was frozen at revision 1.6.** The engine's lead agreed revision 1.6 as written on 1 December
  2026. The lead's status line stands at the head of the contract's text (`visualizer/schema/SPATIAL_REPLAY.md`).
  A change to the frozen core needs a new dated decision and a new revision. Revision 1.7 is that change: the next
  point but two says what it is.
- **Milestone 0's engine files are on main.** The recorder, the Python validator and the rotor's driver, with
  their tests, landed through the engine gate on 2 December 2026 (commit `7f0d36400`, tag
  `spatial-replay-m0-landed-2026-12-02`; D458 in `docs/DECISIONS.md` on main). The lead recorded a validated
  source package of the rotor's run with the landing.
- **The viewer's side is on main since 3 December 2026** (merge `49bd9e5a8`; D465 in `docs/DECISIONS.md` on main):
  the fixtures, the packager, the reader with its own validator, and the view, with the viewer's tests and its whole
  browser check passing at the merged head. It goes on being built on the branch `visualizer`, which the lead merges
  from, so the branch is where its newest state is. `MILESTONE_0.md` says where each part stands.
- **Revision 1.7 promotes two proposals** that the lane had built on a local branch: more shapes (`SHAPES.md`) and
  surfaces, with a quantity's members and junctions (`SURFACES.md`). The lead had answered every question put on
  both, and ruled on 7 December 2026 that they are promoted as revision 1.7, with recorder 0.3.0 and without camera
  presets, which come in a later revision. It adds to revision 1.6: every fixture of revision 1.6, and Milestone
  0's package, is read as it was. `FOR_THE_LEAD.md` has the hand-over, and `AMENDMENTS.md` what the revision put
  into the text and the five things it holds that revision 1.6 passed over.
- **Revision 1.7 and recorder 0.3.0 are on main since 8 December 2026.** The lead landed the engine's side as the
  lane drafted it, through the engine gate, with one commit of his own that hardens the validator against three
  malformed arrays an independent review found (merge `076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`;
  D484 in `docs/DECISIONS.md` on main). The contract was frozen at revision 1.7 until revision 2.0, and the status
  line at the head of its text said so. The reader's validator agrees with the hardened one on the three, and rows
  of the table of breaches hold both there (`FOR_THE_LEAD.md`).
- **A producer's guide is written** (`PRODUCER_GUIDE.md`): how a finished run is recorded, checked, packed and
  played, with examples that a test runs.
- **The recorder's follow-up is on main, as version 0.2.0:** curves, a `visibility` that must be stated, and a
  source statement for a producer that ran no engine. The lane drafted it to the lead's three answers and the lead
  landed it as drafted on 2 December 2026 (merge `acad935e4`, tag `spatial-replay-recorder-0.2.0-landed-2026-12-02`;
  D461 in `docs/DECISIONS.md` on main). `FOR_THE_LEAD.md` says what it holds.
- **A replay's body may be drawn with one of the viewer's species models** (7 December 2026; `DECISIONS.md`,
  decision 15). The viewer's side is built on a branch of the lane: a library of body models, a first model, and
  a binding made by a stated convention, with the view's user choosing the model (`VIEWER_AND_PACKAGER.md`,
  section 9). What a package declares to name its own model (`BODY_MODELS.md`) is built in revision 2.0 (step 8),
  above, and the view binds by it where a run gives it.

## The documents

Read them in this order.

| Document | What it is |
| --- | --- |
| `SPECIFICATION.md` | The implementation specification: the contract, the viewer's behaviour, the milestones and the acceptance tests. Revision 2.0, as built |
| `DECISIONS.md` | The owner's decisions of 30 November to 7 December 2026, and the earlier decisions they change |
| `AMENDMENTS.md` | The record of what revisions 1.1 to 1.7 changed: thirteen fixes, each with its gap and where it now stands, what building settled, what the lead's answers changed, and what revision 1.7 promoted; and what each step of revision 2.0 put into the specification, with the lead's answers of 10 December 2026 |
| `FOR_THE_LEAD.md` | What the engine's lead was asked, and the answers: ten questions, five gaps in the engine with a proposed fix each, the seven points that stayed open after the first answers, the 23 questions on the next revision with the lead's answers of 7 December 2026, the lead's second set of that day (on body models, on the chart of a hint, and the ruling on how a package states its version), and revision 1.7 with recorder 0.3.0 as drafted for the lead, with the lead's four answers under its questions; and the lead's answers of 9 December 2026 on the building of revision 2.0: how it lands, a field on a grid, an exchange's slots, the smaller choices, what models a part, several bodies on one field, and step 8 as built; and the lead's answers of 10 December 2026: every choice still open answered, and the promotion the lane prepared |
| `history/FOR_THE_LEAD_heads_02_to_31.md` | The notes for the lead on heads 2 to 31, of 12 to 27 December 2026, all on main: moved out of `FOR_THE_LEAD.md` word for word |
| `PRODUCER_GUIDE.md` | How a producer records a finished run with the recorder, checks it, packs it and plays it: the choices that are the producer's, ten examples that a test runs as printed, and the steps of one run of many bodies in a medium |
| `MILESTONE_0.md` | The first milestone: the engine model it runs, its fixtures, its tests, what it does not claim, and where the build stands |
| `SURFACES.md` | The record of the capability after the first release: a surface of polygons with values on its faces, which a sheet of cells is, a quantity's members, and junctions. Proposed on 1 December 2026, answered by the engine's lead, and part of the contract since revision 1.7 |
| `SHAPES.md` | The record of more shapes: six more forms, a body of any shape as a surface, and seeing inside a shape. Proposed on 1 December 2026 and part of the contract since revision 1.7. It also says where camera presets went, with the checks kept for them |
| `BODY_MODELS.md` | A proposal for what a package would declare so that it names a body model of the viewer's and binds its tracks to that model's ports itself, with the further displays of a quantity on a model. Its six questions were answered by the engine's lead on 7 December 2026, each agreed, with the answers and what they tighten written into it; for revision 2.0, step 8, built as data on the lane's branch on 9 December 2026 ("Built"). Part of the contract at revision 2.0 |
| `MODELLED_PARTS.md` | A proposal: what models a part, named in the package (the pieces of code that compute it, its numbers as it ran, a short name, what a component reads and what it sets), with the view's card of a part. Proposed and answered by the engine's lead on 9 December 2026 (ten questions, all agreed); the card built on the lane's branch, and the fields built as data with step 8 the same day ("Built"). Part of the contract at revision 2.0 |
| `NEXT_REVISION.md` | The scope of the next two revisions on one page (7 December 2026): what is built, designed and only proposed, the order in which they land, and the 23 questions for the lead gathered. Answered by the engine's lead on 7 December 2026, who gave the numbering (what is built as revision 1.7, the rest as revision 2.0) and approved the order. The two questions it put back on how a package states its version are answered too, by a ruling: revision 1.7 keeps the `@2` formats and `schema_version` 2.0.0, revision 2.0 writes `@3` and 3.0.0, and no revision number stands in a package. A list of proposals then; revisions 1.7 and 2.0 of the contract since |
| `FIELDS.md` | A proposal: a quantity in space, given by a rule or sampled on a grid, and what bodies exchange with it. Answered by the engine's lead on 7 December 2026, with the answers written into it; for revision 2.0. A field given by a rule built on the lane's branch `spatial-replay-20-field-rule` on 9 December 2026 (step 3), and said so at its head. Its storage, each chunk's least and most and the layout of bricks, built on the branch `spatial-replay-20-storage` the same day (step 4: the contract's text, "The array indexes", says what is built). A field given on a grid and an exchange between bodies and a field built as data the same day (step 6), and large fields end to end, measured up to the limit, on 9 and 10 December 2026 (the scale round), each with its "Built" section. Part of the contract at revision 2.0 |
| `POPULATIONS.md` | A proposal: many like bodies in compact tables, and a large sheet's cells and junctions the same way. Answered by the engine's lead on 7 December 2026, with the answers written into it; for revision 2.0. The end of `index_maps.entity` built on the branch `spatial-replay-20-storage` on 9 December 2026 (step 4), and said so at its head. Populations as data, the first half of step 5, built on the branch `spatial-replay-20-populations` on 9 December 2026, and a large sheet and summaries as data, its second half, on `spatial-replay-20-sheet-summaries` the same day, with what each measured and the choices each made ("Built", at its head); all three drawn on the lane's branches the same day (`VIEWER_AND_PACKAGER.md`, section 13). Part of the contract at revision 2.0 |
| `COMPARISONS.md` | A proposal: what a package says about how its runs relate (a control, a sweep, two models of one thing). Answered by the engine's lead on 7 December 2026, with the answers written into it; for revision 2.0. Built on the lane's branch `spatial-replay-20` on 8 December 2026 (step 2), and said so at its head. Part of the contract at revision 2.0 |
| `PRESENTATION.md` | A proposal: hints on how a package is first shown (opening runs, charts, camera), which a reader may ignore. Answered by the engine's lead on 7 December 2026, with the answers written into it: the four of the first set, and the chart's form as the lead finalized it in eight items. Its format is `cells.presentation@3`; for revision 2.0. Built as data on the lane's branch `spatial-replay-20-hints` on 10 December 2026 (step 7, "Built, 10 December 2026"), with the four additions of 9 December 2026 approved by the lead on 10 December 2026 and built as data since ("Built, the four additions"). Part of the contract at revision 2.0 |
| `VIEWER_AND_PACKAGER.md` | How the reader, the packager and the view are to be built beside the first replay path: the options, and what was chosen; and what was built after it: in section 8 the charts, in section 9 the body models a replay's body may be drawn with, and in section 10 the path a body has taken |

## Which text holds

1. A decision in `DECISIONS.md`.
2. `SPECIFICATION.md`. It is the one text of the contract, and it has the decisions and the review's fixes written
   in.

- **What is agreed.** The engine's lead agreed sections 5 to 11 of the specification, and its names, on 1 December
  2026, at revision 1.5, and revision 1.6 as written the same day. The contract was frozen at revision 1.6. A later
  change is agreed with the lead again, by a new dated decision, and the specification's revision number is raised:
  revision 1.7, ruled on 7 December 2026 and landed on 8 December (D484 on main), is the first such, and the contract
  was frozen at it. Revision 2.0 is the next: built on the lane's branch, it holds since the lead landed it, with a
  dated decision of its own.
- **`AMENDMENTS.md` is a record,** not a second text. Where it and the specification differ, the specification is
  right.
- **`FOR_THE_LEAD.md`, `MILESTONE_0.md`, `VIEWER_AND_PACKAGER.md` and `PRODUCER_GUIDE.md`** are questions, plans and
  a guide. They decide nothing about the contract. Neither do the proposals (`SURFACES.md`, `SHAPES.md`,
  `BODY_MODELS.md`, `MODELLED_PARTS.md`, `FIELDS.md`, `POPULATIONS.md`, `COMPARISONS.md`, `PRESENTATION.md`,
  `NEXT_REVISION.md`): what they hold enters the contract through the specification and the contract's text.

## Who owns what

| | Owner |
| --- | --- |
| The source contract: what a run declares and saves | Agreed jointly by the engine's lead and the visualizer lane |
| Anything under `src/cells`: the recorder, the run view's writer | The engine's lead |
| The packager, the schema files, the fixtures, the reader and the view | The visualizer lane |
| A producer's own models, its runs and its source packages | That producer |

## Where the built contract lives

This folder is the design record. The contract a producer writes to is under `visualizer/schema/`: the readable
contract (`SPATIAL_REPLAY.md`), the JSON Schema files and the capability registry (`spatial_replay/`), beside the
first path's contracts (`RUN_VIEW.md`, `EXPERIMENT_PACKAGE.md`). The names are in one table for each language:
the engine's `src/cells/records/spatial_replay_contract.py`, which `visualizer/tools/lib/replay_contract.py` hands to
the lane's tools, and `visualizer/src/spatial/contract.js`. The conformance fixtures are written by
`visualizer/tools/make_replay_fixtures.py`.

## The names used here

| Name | Meaning |
| --- | --- |
| The first path | Today's replay of sheets of cells: `cells.run_view@1`, `cells.experiment_package@1`, `cells.visualizer.replay@1` |
| v2 | The contract of this folder: `cells.experiment_package@2`, `cells.run_view@2`, `cells.source_arrays@2`, `cells.visualizer.replay@2` at revisions 1.6 and 1.7; at revision 2.0 the same four at `@3` (`AMENDMENTS.md`) |
| Source package | What a run writes: its view, its arrays in their own files, its events and its evidence |
| Play package | What the packager makes of a source package for a browser: the same meaning, in binary resources with an index |
| Producer | Whoever writes a source package: the engine's own drivers, or a lane with models of its own |
| Capability | A named, versioned kind of content a package may require of its reader, such as `phase_attachment@1` |
