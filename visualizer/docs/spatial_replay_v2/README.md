# Spatial replay v2

A saved experiment, played back in three dimensions: bodies that move and turn, shafts that rotate, curves that
bend, with the quantities the run recorded beside them. Everything that moves comes from what the run saved. This
folder holds the specification and what has been decided about it.

## Status, 1 December 2026

- **The engine's lead has answered.** The ten questions, the five gaps and the seven points that stayed open are
  all answered (`FOR_THE_LEAD.md`). The lead agreed the source contract and the names.
- **The specification is at revision 1.6.** Revision 1.5 has those answers written in, and revision 1.6 what
  writing the contract's text against the validators found (`AMENDMENTS.md` records both). The lead agreed
  revision 1.5 and has not read revision 1.6 yet.
- **The visualizer lane's side is built on invented numbers** for every kind of the first release: fixtures, two
  validators, the packager, the reader and the view. `MILESTONE_0.md` says where each part stands.
- **Nothing is frozen yet.** The contract's text is written (`visualizer/schema/SPATIAL_REPLAY.md`, with the name
  registry and the schema files beside it) and is frozen when the lead has read it.
- **The engine's files are drafted, and none is on main.** The recorder, the validator's move and Milestone 0's
  driver are on a local branch for the lead to review and land after the freeze (`DECISIONS.md`, decision 9;
  `MILESTONE_0.md`). A trial run from a checkout plays in the viewer. No run is recorded as the milestone's.

## The documents

Read them in this order.

| Document | What it is |
| --- | --- |
| `SPECIFICATION.md` | The implementation specification, revision 1.6: the contract, the viewer's behaviour, the milestones and the acceptance tests |
| `DECISIONS.md` | The owner's decisions of 30 November and 1 December 2026, and the earlier decisions they change |
| `AMENDMENTS.md` | The record of what revisions 1.1 to 1.6 changed: thirteen fixes, each with its gap and where it now stands, what building settled, and what the lead's answers changed |
| `FOR_THE_LEAD.md` | What the engine's lead was asked, and the answers: ten questions, five gaps in the engine with a proposed fix each, and the seven points that stayed open after the first answers |
| `MILESTONE_0.md` | The first milestone: the engine model it runs, its fixtures, its tests, what it does not claim, and where the build stands |
| `SURFACES.md` | A proposal for the capability after the first release: a surface of polygons with values on its faces, which a sheet of cells is. Not part of the contract being frozen; put to the engine's lead |
| `SHAPES.md` | A proposal for more shapes: six more forms, a body of any shape as a surface, and seeing inside a shape. Not part of the contract being frozen; put to the owner and the engine's lead |
| `VIEWER_AND_PACKAGER.md` | How the reader, the packager and the view are to be built beside the first replay path: the options, and what was chosen |

## Which text holds

1. A decision in `DECISIONS.md`.
2. `SPECIFICATION.md`. It is the one text of the contract, and it has the decisions and the review's fixes written
   in.

- **What is agreed.** The engine's lead agreed sections 5 to 11 of the specification, and its names, on 1 December
  2026, at revision 1.5. Revision 1.6 is put to the lead with the contract's text. A later change is agreed with
  the lead again, and the specification's revision number is raised.
- **`AMENDMENTS.md` is a record,** not a second text. Where it and the specification differ, the specification is
  right.
- **`FOR_THE_LEAD.md`, `MILESTONE_0.md` and `VIEWER_AND_PACKAGER.md`** are questions and plans. They decide nothing
  about the contract.

## Who owns what

| | Owner |
| --- | --- |
| The source contract: what a run declares and saves | Agreed jointly by the engine's lead and the visualizer lane |
| Anything under `src/cells`: the recorder, the run view's writer | The engine's lead |
| The packager, the schema files, the fixtures, the reader and the view | The visualizer lane |
| A producer's own models, its runs and its source packages | That producer |

## Where the built contract will live

This folder is the design record. The contract a producer writes to (the readable contracts, the JSON Schema
files and the capability registry) is written under `visualizer/schema/` once the lead has answered, as the
specification's table of seams has it (§2), beside the first path's contracts (`RUN_VIEW.md`,
`EXPERIMENT_PACKAGE.md`). Until then the names are in one table for each language
(`visualizer/tools/lib/replay_contract.py`, `visualizer/src/spatial/contract.js`), and the conformance fixtures
are written by `visualizer/tools/make_replay_fixtures.py`.

## The names used here

| Name | Meaning |
| --- | --- |
| The first path | Today's replay of sheets of cells: `cells.run_view@1`, `cells.experiment_package@1`, `cells.visualizer.replay@1` |
| v2 | The contract of this folder: `cells.experiment_package@2`, `cells.run_view@2`, `cells.source_arrays@2`, `cells.visualizer.replay@2` |
| Source package | What a run writes: its view, its arrays in their own files, its events and its evidence |
| Play package | What the packager makes of a source package for a browser: the same meaning, in binary resources with an index |
| Producer | Whoever writes a source package: the engine's own drivers, or a lane with models of its own |
| Capability | A named, versioned kind of content a package may require of its reader, such as `phase_attachment@1` |
