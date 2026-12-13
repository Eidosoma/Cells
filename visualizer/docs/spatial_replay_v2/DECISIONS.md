# Spatial replay v2: what the owner decided

30 November 2026. The visualizer lane reviewed `SPECIFICATION.md` against the code at main `f7e841628` and put
five recommendations to the owner, who accepted them ("as you suggest"). Each is given here with what it changes.
Three more followed the same day (6, 7 and 8), three more on 1 December (9, 10 and 11), and one on 7 December (15). Revision 1.1 of the specification has the decisions written in. Should
a decision and the specification ever differ, the decision holds (`README.md`, "Which text holds").

## 1. The first replay path stays, for sheets of cells

**The gap.** Release 1 of v2 has no geometry for a sheet of cells: no polygons and no links between cells
(specification §4.1, §8.1). That geometry is what `cells.run_view@1` states (`src/cells/records/run_view.py`) and
what the Experiments view draws (`visualizer/src/lenses/replay.js`). Read alone, "v2 only, future experiments only"
would leave a new tissue experiment with traces and no picture.

**Decided.**

- The first path (`cells.run_view@1`, `cells.visualizer.replay@1`) stays as it is. It goes on playing sheets: the
  published runs, and new ones.
- v2 gains sheet geometry as its first capability after Milestone 1.
- When v2 draws sheets, the first path is retired.

**What follows.**

- "The new loading path accepts v2 only" (§5.1) is kept: the v2 reader reads no v1 file. The two readers stand side
  by side in one viewer.
- The files of the first path (`src/replay/run.js`, `src/replay/source.js`, `src/lenses/replay.js`,
  `tools/adapt_run.py`) are not rewritten. The v2 reader, its packager and its view are new modules beside them
  (`VIEWER_AND_PACKAGER.md`). Revision 1.0's table of seams (§2) gave those files the v2 work; revision 1.1's
  table gives each a new module beside it.
- Two majors of the run view are then in use at once. Whether the spatial view keeps the name `cells.run_view@2` is
  a question for the engine's lead (`FOR_THE_LEAD.md`, question 3).

## 2. The engine side is the lead's, and the lead is asked

**The gap.** The specification asks for a Python interface for producers (§3.2) and for a general
`src/cells/records/run_view.py` (§2). Both are in `src/cells`: the engine lead's files, landed through the tier gate.
The specification gives the visualizer lane the viewer and the packager (§1.1, item 7), and names nobody for the
engine side.

**Decided.**

- The visualizer lane asks the lead for the joint agreement on the source contract. The note is `FOR_THE_LEAD.md`.
- Nothing under `src/cells` is written for v2 until the lead has said who writes it and where it lives.
- The names are put to the lead with it: the format names, and whether capability names and event kinds follow the
  engine's rule for IDs.

## 3. Milestone 0's real run is the rotor

**The gap.** Milestone 0 needs "one newly created small Cells physical fixture" (§16), and every milestone names the
engine models it runs (`AGENTS.md`). The engine's one source of motion that fits release 1 is the overdamped rotor
(FR-61, FR-62): an unwrapped angle, a signed speed, work, dissipation and a scheduled torque. No model in
`src/cells` gives a body's pose, a heading or a curve.

**Decided.**

- Milestone 0's real fixture is a run of the rotor. It exercises the phase attachment, quantities on an entity, the
  accounting read-outs and exact events.
- Poses, headings, positions, curves and material frames are implemented in release 1 as the specification asks,
  and are proven by small synthetic fixtures, marked as synthetic, until a producer supplies real runs of them.
- The fixture is a development run. It makes no claim, and it is not the registered experiment `rotary-load-v1`.

**What follows.** `MILESTONE_0.md` names the model and lists which capability is proven by which fixture. Nothing
the viewer shows of a synthetic fixture is said to be a result.

## 4. What v2 keeps of the first contract

**The gap.** The specification's manifest and run view (§5.3, §5.4) carry completion, validity and evidence, and
have no named place for several things the first contract carries and the viewer shows.

**Decided.**

| Carried by the first contract | In v2 |
| --- | --- |
| Whether an experiment was judged, and what the answer was: two separate facts | Release 1, in the manifest |
| The verdict's summary in a judged run's play package (its count, its day, its tag) | Release 1, in the manifest |
| Sweeps of one experiment gathered under one id (`experiment.group`), and refused picks | Release 1, in the manifest |
| Law owners, the definition's constants, and what a view does not state | Optional sections of the run view, with the first contract's meaning |
| Quantity layers, and runs packaged to loop | Later, each as a capability |

The fields are in the specification's §5.3 and §5.4 (fix A11 of `AMENDMENTS.md`).

## 5. Where play packages live

**The gap.** Raw 64-bit arrays are large: a curve of 200 points saved 10,000 times is 48 MB. The published page may
fetch only from its own site (`connect-src 'self'`, `visualizer/tools/lib/build_page.mjs`). No staging tool yet
refuses a package marked private: that refusal was the first contract's second round, which was not built.

**Decided.**

- A package marked private is played through the local server only. The public page offers no way to open a package
  from a folder or an address.
- The staging tools' refusal of a package that is private, or that states no licence, is built in Milestone 0,
  before any such package exists.
- The size budget of a public v2 package is set from the first real one, measured. Fixtures in git stay small.

The rules are in the specification's §13.1 and §14 (fix A13 of `AMENDMENTS.md`).

## 6. The fixes are written into the specification

**The gap.** The review left its thirteen fixes as proposals beside the specification, and the five gaps it met in
the engine as remarks. The specification's own text still said what the review had found wrong.

**Decided.**

- The fixes are written into the specification's own text. That is revision 1.1. `AMENDMENTS.md` keeps the record
  of what changed and where.
- The gaps in the engine are put to the engine's lead, each with a proposed fix (`FOR_THE_LEAD.md`).
- This is done in the documents only. No code is written yet.

**What follows.**

- The specification is the one text of the contract. Ten of the thirteen fixes touch the source contract, so they
  stand in the text as the visualizer lane's proposal until the lead agrees (decision 2).
- When the lead's answers change the text, the specification is revised and its revision number raised.

## 7. The four building choices are the visualizer lane's

`VIEWER_AND_PACKAGER.md` put four choices to the owner, who left them to the visualizer lane ("you decide"). The
lane took its own recommendation for each. They are the lane's choices, not the owner's decisions, and any of them
can be changed before the code for it is written.

| Choice | Chosen |
| --- | --- |
| Where the view opens | In the Experiments tab's place, as a view of its own (first chosen as an entry view there; an entry view needs an entry of the scene, which a package opened from a folder has not) |
| How two arms are drawn | Side by side in one picture |
| The motor in release 1 | Plain shapes; the drawn machine as an optional representation after it |
| The packager's language | Python, standard library only |

## 8. The build starts ahead of the lead's answers

**Decided** (30 November 2026, evening). The owner agreed to the points above and asked for the build to start. The
owner passes the note to the engine's lead the next morning.

- **Built now:** the visualizer lane's own files. The fixtures, the two validators, the packager, the reader, the
  view, the local server's route and the staging refusal.
- **Still waits for the lead:** anything under `src/cells` (the recorder), the driver of Milestone 0's run, the
  run itself, and the freezing of the contract (decision 2 stands).
- **What may still change.** The names and sections 5 to 11 can change with the lead's answers. So every name is
  kept in one table for each language, the JSON Schema files and the full table of breaches wait for the answers,
  and what is built before them is revised to them. Nothing is kept for compatibility.

## 9. The lead's answers are the contract's, and the visualizer lane decides its own side

**Decided** (1 December 2026). The engine's lead answered the ten questions and, the same day, the seven points
that stayed open after them (`FOR_THE_LEAD.md`). The owner passed both on and left the decisions on the viewer's
side of v2 to the visualizer lane.

- **Taken into the contract:** every answer, as revision 1.5 of the specification (`AMENDMENTS.md` lists them).
- **The engine's files.** The lead's way is that the lane drafts the recorder
  (`src/cells/records/spatial_replay.py`), the validator's move beside it and Milestone 0's driver
  (`validation/spatial_replay/m0_rotor.py`) in a worktree from main, and that the lead reviews and lands them.
  The owner agreed to that the same day. The lane drafts there in a worktree of its own, and what lands on main
  is the lead's to land (decision 2 stands in that).
- **The order.** The lane drafts the engine's files once revision 1.5 is built on its own side.
- **The freeze.** The contract is frozen when the lead has read its text under `visualizer/schema/`. The engine's
  files land after the freeze.

## 10. Surfaces are next, and the lane builds its side ahead of the lead's answers

**Decided** (1 December 2026). The owner read the proposal for surfaces (`SURFACES.md`) and approved it: one
capability for a sheet of cells and for values on one body's surface, as the capability after the first release.

- **Built now, on a branch of its own:** the visualizer lane's side, as for the first release (decision 8): the
  names, fixtures with invented numbers, both validators, the packager, the reader and the view.
- **Still the lead's:** the proposal's five questions, and with them the names. What is built is revised to the
  answers. Nothing of it enters the specification's text, the contract under `visualizer/schema/` or main before
  the lead has agreed.
- **The first release is not held up by it.** Its contract is frozen as it stands, at the lead's reading.

> 7 December 2026. The engine's lead promoted surfaces, with a quantity's members and junctions, as revision 1.7
> of the contract (`SURFACES.md`, "Promoted at revision 1.7").

## 11. More shapes follow surfaces, built the same way

**Decided** (1 December 2026). The owner agreed that the visualizer lane builds the proposal for more shapes
(`SHAPES.md`) on a branch, ahead of the lead's answers, as it builds surfaces (decision 10).

- **After surfaces,** since a body of any shape is a surface whose vertices do not move.
- **The same limits:** the lead's answers to its questions are awaited and what is built is revised to them;
  nothing of it enters the specification's text, the contract under `visualizer/schema/` or main before the lead
  has agreed.
- **What it takes in** (put to the owner later on 1 December 2026, who let it stand): camera presets, which are the
  proposal's fourth question, are built on the branch with the forms; a helix states where it starts round its
  axis, so that every viewer draws it the same way round; and `see_through` is for a shape that has an inside.

> 7 December 2026. The engine's lead promoted the forms and `see_through` as revision 1.7 of the contract, and
> moved camera presets out of the run's view, into a document of hints in a later revision. They were taken off the
> branch that day (`SHAPES.md`, "Camera presets: where they went").

## 12. A flat sheet is drawn as a thin slab, and the lane builds on the lead's surface answers

**Decided** (1 December 2026). The lane had said that a flat sheet of cells would read better as a thin slab once
the camera is tilted, and asked. The owner, on passing on the lead's answers about surfaces, said to go on as
suggested. The lane reads that as two things, and the owner let the reading stand when it was put back:

- **The slab:** a flat sheet is drawn with a thickness that is the picture's own, and the legend says so. A sheet
  that is not flat stays a skin.
- **The lead's answers** (`SURFACES.md`, "The lead's answers"): the lane builds what they add on its branch, as
  it built surfaces (decision 10), with the same limits.

## 13. The producer's guide is written now

2 December 2026. The lane proposed a guide for producers, with examples, ahead of Milestone 1, which is a
producer's own experiment. The owner asked for it now. It is `PRODUCER_GUIDE.md`. It decides nothing about the
contract: it shows how a run is recorded with the recorder as it stands, and marks which parts are frozen and on
main, which are frozen but written only by the lane's recorder, and which are proposals.

## 14. Milestone 0's real run is committed with the viewer's tests

2 December 2026. The lane proposed to make the rotor's real run a row of the browser check, and the lead said to go
ahead. How is the lane's to decide on its own side (decision 9): the source package the lead recorded with the
landing (D458) is committed byte for byte under `visualizer/tests/engine-packages/m0-free-rotor` (11 files, 73,689
bytes). It is the first output of a run that is committed with the viewer.

- **Why it is committed.** A test and a browser check run on a fresh checkout, with nothing of one machine. Read
  from where a lead keeps it, the run would be checked on one machine only.
- **The rules for a package committed there** (`visualizer/tests/engine-packages/README.md`): as the recorder wrote
  it and never edited; named by its manifest's own identity and by no path; public, with a stated licence; and
  small. A package marked private, or one that states no licence, is never committed.
- **It claims nothing more.** The run is for development and is not judged (`MILESTONE_0.md`, "What it does not
  claim"). Committing it makes the viewer's tests hold on real numbers. It is no result of the model.
- **Play packages are not committed.** Each test and check packs the source package into its own scratch folder.

## 15. A replay's body may be drawn with one of the viewer's species models

**The gap.** A producer records motion and quantities, not a picture: a package declares plain shapes. The viewer
already holds to-scale models of cells and machines. The run committed with the viewer's tests shows the first
half (`tests/engine-packages/m0-free-rotor`: a capsule and a marker, each declared an illustration), and the Scope
view and the Machines side hold the second, each size with its source (`schema/SPECIES.md`, `schema/MACHINES.md`).
Until now the spatial view drew what a package declares and nothing else, and its code said so: "It names no
species and no model."

**Decided** (7 December 2026).

- **(a) A body model.** The spatial view may draw an entity of a run with a body model from a library in the
  viewer, moved by what the run recorded (the body's pose, each turning part's phase and state) and to scale.
- **(b) What the run did not record is an illustration.** Everything of the model that the run did not record is
  marked so, by the rule the page already keeps (`schema/QUANTITY_LAYERS.md`, rule 11): on the picture, in the
  legend and in a part's panel. The run's own recorded shapes stay one press away, and they are how every package
  opens.
- **(c) Who chooses the model.** First the viewer's user chooses it, and the viewer binds it by a stated
  convention. At the contract's next revision the package itself names the model and declares the bindings, and
  the convention is removed. No backward compatibility is owed at this stage.
- **(d) Rich in what it shows.** The aim is replays that are rich in what they show. The model is also where
  recorded quantities are shown in place (a potential on the envelope, a flow at a machine), so its design must
  leave room for that.

**What follows.**

- **The library** is `src/bodies/`: one parent class, one level of inheritance, and one table of the models there
  are. A model declares its ports (what of a run can drive it) and builds itself in the body's own frame, in the
  run's length unit, at levels of detail chosen by its size on the screen (`VIEWER_AND_PACKAGER.md`, section 9).
- **The first model is the rod-shaped bacterium with flagella,** because the Scope view already draws one. It is
  that view's cell drawn whole by that view's own builders, and it names no species: it reads its sizes from the
  entry of whichever species holds a rod with flagella (`data/species/`), never from a number of its own.
- **The convention lives in one file** (`src/bodies/binding.js`) and is deleted when a package declares its
  bindings. What a package would declare is proposed in `BODY_MODELS.md`; nothing of it is in the contract, which
  stays frozen at revision 1.6.
- **"It names no species and no model" no longer holds as written.** What holds now: the view draws what a package
  declares unless its user chooses a model; a model is a kind of body and names no species; and a package's own
  words are still all the words the view says of the run.
- **A graphics card is assumed.** Every viewer of the page has a browser that draws on one, and nothing here is
  designed down to drawing in software.

## 16. An unlisted experiment, opened by its own address

**Decision (11 December 2026, the owner): an unlisted experiment.** Until private experiments stand behind a login,
an address `https://<the site>/experiments/<UUID>/` may play a package marked private where the owner has placed its
files in the folder of unlisted experiments on the server, outside the site's public folder and every release. The
page at that address plays that one package and no other, lists nothing, holds no analytics script, and asks not to
be indexed; the public page's refusal of a private manifest stands whole. It is an unlisted link, not a login:
whoever has the address can open the experiment and pass it on, and it is withdrawn by taking the folder away. A
login comes later (`visualizer/docs/HOSTING_AND_API.md`, section 11).

The same day the owner asked that the public site carry replay packages: they enter a release by a tracked list
(`visualizer/data/site/packages.json`), each marked public with a licence stated, sound by both validators, and
within a cap (`visualizer/docs/HOSTING_AND_API.md`, section 11).

## Earlier decisions these change

The owner's decisions of 19 November 2026 on the experiment package, and what the engine's lead settled on 20
November, are in `visualizer/docs/EXPERIMENT_PACKAGE.md` (sections 4 and 6).

| Earlier decision | What v2 does |
| --- | --- |
| 5, the arrays: base64 in JSON, parts under 1 MB; binary parts "when a run outgrows it"; a chunked store read by range "only on the site" | v2 packages use binary parts with an index from the start. Reading by range stays reserved. The first path keeps its own form and its 1 MB a run. |
| 7, who keeps the specification: the engine's lead | The source contract is agreed jointly (specification §1.1, item 7). The engine's files stay the lead's (decision 2 above). |
| The play level, left for a second round | That round was not built. The v2 play package takes its place for v2 runs; the first path keeps today's packaging. |
| `visibility` and `licence`, required, at the manifest's top | Kept. Revision 1.0 wrote `access.visibility` and `access.license`; revision 1.1 has the names of 20 November. They stay the lead's to settle (`FOR_THE_LEAD.md`, question 3). |
| 2, 3, 4 and 6: an experiment's words in the manifest; schema files, a validator and a conformance set; private and unlicensed packages refused at staging; older experiments left as they are | Carried into v2 unchanged. |
