# Spatial replay v2

A saved experiment, played back in three dimensions: bodies that move and turn, shafts that rotate, curves that
bend, with the quantities the run recorded beside them. Everything that moves comes from what the run saved. This
folder holds the specification and what has been decided about it.

## Status, 30 November 2026

- **Nothing is built.** There is no code, no schema file and no fixture for v2.
- **The specification is written and reviewed** against main `f7e841628`.
- **The owner decided five points** the review raised (`DECISIONS.md`).
- **Thirteen amendments are proposed** and none is agreed yet (`AMENDMENTS.md`).
- **The engine's lead has not been asked yet.** The source contract is to be agreed jointly, and the note with the
  questions is ready (`FOR_THE_LEAD.md`).
- **Milestone 0 is planned, not started** (`MILESTONE_0.md`). It starts on the owner's word, after the lead's answers.

## The documents

Read them in this order.

| Document | What it is |
| --- | --- |
| `SPECIFICATION.md` | The implementation specification, revision 1.0: the contract, the viewer's behaviour, the milestones and the acceptance tests |
| `DECISIONS.md` | The owner's five decisions of 30 November 2026, and the earlier decisions they change |
| `AMENDMENTS.md` | Thirteen proposed changes to the specification, and the capability registry |
| `FOR_THE_LEAD.md` | What the engine's lead is asked to agree, with room for the answers |
| `MILESTONE_0.md` | The first milestone: the engine model it runs, its fixtures, its tests and what it does not claim |
| `VIEWER_AND_PACKAGER.md` | How the reader, the packager and the view could be built beside the first replay path: options, with a recommendation |

## Which text holds

1. A decision in `DECISIONS.md`.
2. An amendment in `AMENDMENTS.md`, once it is marked agreed. Until then it is a proposal and changes nothing.
3. `SPECIFICATION.md`, as written.

The specification's text is not edited to follow a decision or an amendment: it stays as it was reviewed, and the
other two documents say what has changed. `FOR_THE_LEAD.md`, `MILESTONE_0.md` and `VIEWER_AND_PACKAGER.md` are plans
and proposals; they decide nothing.

## Who owns what

| | Owner |
| --- | --- |
| The source contract: what a run declares and saves | Agreed jointly by the engine's lead and the visualizer lane |
| Anything under `src/cells`: the recorder, the run view's writer | The engine's lead |
| The packager, the schema files, the fixtures, the reader and the view | The visualizer lane |
| A producer's own models, its runs and its source packages | That producer |

## Where the built contract will live

This folder is the design record. The contract a producer writes to (the readable contracts, the JSON Schema
files, the capability registry and the conformance fixtures) is written in Milestone 0 under `visualizer/schema/`,
as the specification's table of seams has it (§2), beside the first path's contracts (`RUN_VIEW.md`,
`EXPERIMENT_PACKAGE.md`).

## The names used here

| Name | Meaning |
| --- | --- |
| The first path | Today's replay of sheets of cells: `cells.run_view@1`, `cells.experiment_package@1`, `cells.visualizer.replay@1` |
| v2 | The contract of this folder: `cells.experiment_package@2`, `cells.run_view@2`, `cells.source_arrays@2`, `cells.visualizer.replay@2` |
| Source package | What a run writes: its view, its arrays in their own files, its events and its evidence |
| Play package | What the packager makes of a source package for a browser: the same meaning, in binary resources with an index |
| Producer | Whoever writes a source package: the engine's own drivers, or a lane with models of its own |
| Capability | A named, versioned kind of content a package may require of its reader, such as `phase_attachment@1` |
