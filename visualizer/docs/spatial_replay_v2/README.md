# Spatial replay v2

A saved experiment, played back in three dimensions: bodies that move and turn, shafts that rotate, curves that
bend, with the quantities the run recorded beside them. Everything that moves comes from what the run saved. This
folder holds the specification and what has been decided about it.

## Status, 30 November 2026

- **The build has started, on the visualizer lane's own files** (decision 8). A first slice works from end to end
  without a browser: a source package of one recorded angle, with invented numbers, is checked, packed and read
  back to a state at a time. No view draws it yet. `MILESTONE_0.md` says where each step stands.
- **Nothing is written under `src/cells`, and no engine run is recorded.** Both wait for the engine's lead.
- **The specification is at revision 1.2.** It was reviewed against main `f7e841628`; the review's thirteen fixes,
  and what the first slice settled, are written into its text (`AMENDMENTS.md` records them).
- **The owner's decisions** are in `DECISIONS.md`: the five points the review raised, and three that followed.
- **Ten of the fixes, and the names, await the engine lead's agreement.** The source contract is agreed jointly.
  The note for the lead is written, with ten questions and five gaps found in the engine (`FOR_THE_LEAD.md`). The
  owner passes it on on 1 December. There is no answer yet, and nothing is frozen.

## The documents

Read them in this order.

| Document | What it is |
| --- | --- |
| `SPECIFICATION.md` | The implementation specification, revision 1.2: the contract, the viewer's behaviour, the milestones and the acceptance tests |
| `DECISIONS.md` | The owner's decisions of 30 November 2026, and the earlier decisions they change |
| `AMENDMENTS.md` | The record of what revisions 1.1 and 1.2 changed: thirteen fixes, each with its gap and where it now stands, and what the first slice settled |
| `FOR_THE_LEAD.md` | What the engine's lead is asked: ten questions, and five gaps in the engine with a proposed fix each, with room for the answers |
| `MILESTONE_0.md` | The first milestone: the engine model it runs, its fixtures, its tests, what it does not claim, and where the build stands |
| `VIEWER_AND_PACKAGER.md` | How the reader, the packager and the view are to be built beside the first replay path: the options, and what was chosen |

## Which text holds

1. A decision in `DECISIONS.md`.
2. `SPECIFICATION.md`. It is the one text of the contract, and it has the decisions and the review's fixes written
   in.

- **What is not yet agreed.** Sections 5 to 11 of the specification, and its names, stand as the visualizer lane's
  proposal until the engine's lead agrees. When the lead's answers change the text, the specification is revised
  and its revision number raised.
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
