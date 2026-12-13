# Spatial replay v2: body models, a proposal

From the visualizer lane, 7 December 2026. **A proposal then; part of the contract at revision 2.0.** The contract
stays frozen at revision 1.6: nothing here is in the specification's text, in `visualizer/schema/SPATIAL_REPLAY.md`,
in the fixtures' contract or under `src/cells/`. (So it was when this was written. Since 9 December 2026 it is in all
four, step 8 of revision 2.0: "Built", below.)

**Where it stands.** The owner decided on 7 December 2026 that a replay's body may be drawn with one of the
viewer's species models (`DECISIONS.md`, decision 15). The viewer's side of that is built on the lane's branch
(`VIEWER_AND_PACKAGER.md`, section 9): a library of body models, a first model, and a binding made by a stated
convention, with the viewer's user choosing the model. This document proposes what a package would declare, so that
it names its model and binds its tracks itself, and the convention stays only for a run that names none.

**Answered, 7 December 2026.** The engine's lead answered its six questions: each is agreed, and the answers tighten
the proposal. Each answer stands under its question ("Questions, with the answers"), what they add is listed ("What
the answers add"), and each tightening is written into the text where it belongs, so that this document reads as
what is agreed. "Answer 1" to "answer 6" in this text are the lead's on these six questions. The lead also placed
it: it is for revision 2.0 of the contract, the breaking one, whose packages write their formats as `@3` and
`schema_version` as `3.0.0`, and it lands after populations, step 5 of the order in `NEXT_REVISION.md`. What a
package would declare was not built then; it is built since and is part of revision 2.0.

**Built as data, 9 December 2026** (step 8 of revision 2.0, on the lane's branch): what a package
declares, both validators, the registry of kinds, the recorder, the packager and the reader ("Built", below). The view
binds by the entries, the convention only for runs that list none, and opens a package drawn by its model where it
holds the organism's file ("Built", below).

## Why

A package declares plain shapes: a sphere, a capsule, a marker, a tube. The viewer holds to-scale models of cells
and machines, each size with its source. Decision 15 lets the view draw an entity of a run with one of those
models, moved by what the run recorded.

Today the view has to work out for itself what of a run feeds what of a model. It does so by a convention, read
from declarations that were written to say something else: a frame with a pose, a frame that hangs from it by a
phase, a capsule. The convention works on a run that happens to be laid out as it expects. It cannot know what
the producer knows, and where it would have to guess it either refuses or makes a choice it must then flag
("What the convention could not know", below).

Nothing here changes the rule that holds the picture honest. A model is an illustration of everything the run
did not record, and the view marks it so on the picture, in the legend and in a part's panel
(`schema/QUANTITY_LAYERS.md`, rule 11). The run's own declared shapes stay in the package and stay one press away.

## What is proposed

1. **A view may list `body_models`.** Each entry says that one entity of the run may be drawn with a model of a
   named kind, and binds the run's frames and tracks to that kind's ports. A view that lists any requires the
   capability `body_model@1`. Every entry gives `origin`, and its `kind` is `illustrative`, always (answer 4).

2. **A model is named by its kind, and a species by its taxon** (answer 1).
   - **The kinds are in the contract's one name table** (answer 6), the machine-readable registry, so that the
     engine's table (`src/cells/records/spatial_replay_contract.py`) and the viewer's validators read one source.
     Each kind stands there with the ports it has, its surfaces, its roles, its places and the displays each place
     takes. The first kind is `rod_bacterium`.
   - **An entry may give `taxon`,** an identifier of the NCBI Taxonomy, for the organism whose published sizes the
     picture should take. It is an integer greater than zero, and never `true` or `false`. No validator looks it
     up.
   - **A viewer that lacks the model says so.** A viewer that holds a file for that taxon draws the model with that
     file's sizes. One that has no model of the kind, or holds no file for the taxon, says so and falls back to the
     declared shapes.
   - A package names no file of any viewer.

3. **The ports a kind has,** each bound by the entry:

   | Port | What feeds it | Bound by |
   | --- | --- | --- |
   | `pose` | The body's place and turn | `frame_id`: a frame of the run that a recorded pose moves |
   | `shape` | How the body lies in its frame, and its size | `representation_id`: a declared shape of the entity, and `stands_for`: which surface of the body that shape is (`cell_membrane`, `outer_surface`) |
   | `turning` | Each turning part: its phase and, where recorded, its state | A list, each with `entity_id`, `frame_id` (a frame with a phase attachment on the body's frame), `role` (what the part is: `flagellum`), `leaves` (`+axis` or `-axis`: which way along its turning axis the part leaves the body), `foot` (`mount`: the part stands on the body at its frame's declared mount; `placed`: the run does not record where the part stands, and the viewer places its foot by the kind's own rule), and `state_track_id` where a categorical state is recorded |
   | `places` | A recorded quantity shown in place | A list, each with `track_id`, `place` (a place the kind names: `envelope`, `filament`, `motor`, `cytoplasm`) and `display` (how it is shown: `tint`, `beads`, `level`) |

   - **These four, and no other, in `body_model@1`** (answer 5). A port `centreline`, for a filament recorded as a
     curve, is put off ("What the convention could not know", point 8).
   - **`stands_for` is a list the registry holds for each kind** (answer 3), so that a later kind of body names its
     own surfaces. For `rod_bacterium` the list is the two above, and the lead agreed that they are the right two:
     `cell_membrane` is the inner membrane, the capacitive and osmotic one, and `outer_surface` is the outer
     envelope, the hydrodynamic one, with the wall.
   - **`beads` is taken only by a quantity that is signed or directed, and is not a category** (answer 6). "What a
     validator would hold" says what is read for it.
   - **`foot: "mount"` stays refused on a frame the run declares an illustration** (answer 6).

4. **What a package still does not choose:** the model's sizes, its colours, its finish, its levels of detail,
   and anything in another file format. The viewer keeps those, from its own files and their sources, so that
   every replay of one kind of body reads the same way. A package that needs its own geometry declares shapes,
   as it does today.

5. **What stays as it is.** An entity that has a model still declares its shape: it is required, whatever the kind
   (answer 2). That keeps what a viewer without the model draws honest, and it keeps the run's own dimensions the
   ones that hold. Frames, poses, phases, quantities and events are unchanged. A model adds no state to a run.

6. **An entry is allowed on any run,** also on one whose shapes are all declared as recorded geometry (answer 4).
   The model is an illustration either way, and four things keep that plain:
   - the entry's own `origin.kind` is `illustrative`, on every entry;
   - each part of the body that the run did not record is marked an illustration;
   - the page says which sizes are the run's and which are the species file's;
   - the run's declared shapes stay one press away.

## An example, with invented numbers

The fixture `moving-rod` (`tools/make_replay_fixtures.py`) as it would declare its own model. Its numbers are
invented, and so is this entry. The rest of the view is as the fixture writes it today. The fixture itself names
no organism: the `taxon` below is put here to show the field, and is the one the viewer's own file of a rod with
flagella carries (`data/species/ecoli.json`, `schema/SPECIES.md`).

```json
{
  "required_capabilities": ["raw_binary@1", "rigid_pose@1", "phase_attachment@1", "entity_quantity@1", "events@1", "body_model@1"],
  "body_models": [
    {
      "body_model_id": "rod-0-model",
      "entity_id": "rod-0",
      "kind": "rod_bacterium",
      "taxon": 83333,
      "origin": { "kind": "illustrative", "says": "Invented numbers: the rod is drawn as a rod-shaped bacterium for context." },
      "ports": {
        "pose": { "frame_id": "rod-frame" },
        "shape": { "representation_id": "rod-shape", "stands_for": "cell_membrane" },
        "turning": [
          { "entity_id": "part-0", "frame_id": "part-0-frame", "role": "flagellum", "leaves": "+axis", "foot": "mount", "state_track_id": "part-state" },
          { "entity_id": "part-1", "frame_id": "part-1-frame", "role": "flagellum", "leaves": "+axis", "foot": "mount", "state_track_id": "part-state" }
        ],
        "places": [
          { "track_id": "rod-level", "place": "envelope", "display": "tint" },
          { "track_id": "part-state", "place": "filament", "display": "tint" }
        ]
      }
    }
  ]
}
```

(The fixture has five turning parts; two are written out. The fixture `schematic-mounts` is the same run with
its parts' frames declared as illustrations, off the rod: each of its entries would say `"foot": "placed"`.)

The answers change nothing in the example. Its entry already has what they require: an `origin` of the kind
`illustrative`, a `taxon` that is an integer above zero, the four ports and no other, `"foot": "mount"` on frames
that are not declared illustrations, and no `beads`.

## What a validator would hold

Both validators, with one code for each breach, as for every part of the contract:

- `body_model@1` is required by a view that lists `body_models`, and by its package.
- `entity_id` names an entity of the run; no entity has two models.
- `kind` is a kind of the registry, which is in the contract's one name table (answer 6). A port the kind does
  not have is refused: in `body_model@1` a kind has `pose`, `shape`, `turning` and `places`, and so `centreline`
  is refused (answer 5).
- `shape` is given by every entry, of whatever kind: an entity that has a model still declares its shape
  (answer 2). Any other port the kind requires is given too (`pose` for `rod_bacterium`).
- `pose.frame_id` names a frame of that entity whose pose track is a `rigid_pose`.
- `shape.representation_id` names a shape of that entity in that frame, of a form the kind accepts (a capsule
  for `rod_bacterium`); `stands_for` is one of the surfaces the registry lists for the kind (answer 3).
- Each `turning` entry: `frame_id` names a frame whose parent is the pose's frame and which has a phase
  attachment; `entity_id` is the entity of that frame; `role` is one the kind names; `leaves` is `+axis` or
  `-axis`; `foot` is `mount` or `placed`, and `mount` is refused on a frame whose origin is `illustrative`: a
  mount drawn for context is not where a part stands (kept, answer 6); `state_track_id`, where given, names a
  quantity with categories that records that entity. A frame is bound once.
- Each `places` entry: `track_id` names a quantity that records the body's entity (for a place of the body) or a
  bound turning part (for a place of the parts); `place` is one the kind names; `display` is one the place takes,
  and a display takes the quantity's role (a `tint` a level or a category of one number; `beads` a rate;
  `level` a level).
- A `places` entry whose display is `beads` names a quantity that is signed or directed, and is not a category
  (answer 6). What a validator reads for each half is under "What is read for `beads`", below.
- `origin.kind` is `illustrative` on every entry, also where every shape of the run is declared as recorded
  geometry (answer 4): a model is never declared as recorded geometry.
- `taxon`, where given, is an integer greater than zero, and `true` and `false` are refused (answer 1, whose test
  is `type(taxon) is int and taxon > 0`). A validator does not look it up.

**What is read for `beads`.**

- **Not a category:** the quantity gives no `categories`, and its role is not `categorical`. Both validators hold
  this of a quantity today.
- **Signed or directed:** the quantity states its sign convention in `sign`, in words, or says `directed`. The
  lane's choice for what "signed" is read from, approved by the lead on 9 December 2026. Two facts stand behind it. Revisions 1.6 and
  1.7 read no `sign` of a quantity: the fixtures write one, in words, and both validators pass it over. And
  revision 1.7 holds `directed` to quantities all of whose entities are junctions (`SURFACES.md`), which the body
  and its turning parts are not. So as things stand only `sign` can say it on a track that a `places` entry may
  name, and the contract would begin to read that field here.

**A taxon written with a fraction part,** as `83333.0`. The answer's test is by type, and refuses it. The
contract judges every other whole number by its value (`1.0` is the whole number 1), and a reader written in
JavaScript cannot tell `83333.0` from `83333` once the JSON is read. The lead ruled on it on 8 December 2026
("What the answers add"): the recorder refuses a taxon given to it as a number with a fraction part, and a
validator that reads a package takes a taxon by its value, so `83333.0` in a document is the whole number 83333.

A viewer, not a validator, holds what needs the viewer's own files: that it has a model of the kind and a file
for the taxon, that the declared shape's size is one the file's organism can have, and that a part whose `foot`
is `mount` stands on the declared shape's surface. Where it has no model of the kind, or no file for the taxon, it
says so and draws the declared shapes (answer 1). Where it draws the model, it says on the page which sizes are
the run's and which are the species file's, marks each part the run did not record as an illustration, and keeps
the run's declared shapes one press away (answer 4). **A part the viewer draws answers a press with the entity its port
binds, and what the model draws that no port binds is the picture's own and says so** (`MODELLED_PARTS.md`, answer
7). It needs no field.

## What the convention could not know

Found while building the first model on the convention (`src/bodies/binding.js`): ten things. Each is a field above.

1. **Which entity is the body.** The convention takes the one entity whose frame a recorded pose moves in the
   world. A run with two such entities is refused: nothing says which is meant. `entity_id` says.
2. **Which surface the declared shape stands for.** A rod's capsule could be the cell membrane or the cell's
   outside; for an envelope 30 nm thick on a rod 1,000 nm across the two differ by six parts in a hundred of its
   width. The convention takes it as the cell membrane, as the Scope view takes a species' own shape, and says
   so. `stands_for` says.
3. **Whether the body is of the size the species can have.** The convention draws any rod that is within a
   factor of two of the size the species' file draws, a bound of the viewer's own with no source. The species'
   file gives the published ranges only in words. With `taxon` declared by the producer, the question is the
   producer's, and the viewer's bound can go.
4. **Whether a turning part is a flagellum.** Every frame that hangs from the body's frame by a phase is taken
   as one. A turning part that is something else (a mark that shows a roll, a rotor with no thread) would be
   drawn with a thread 7,500 nm long. `role` says what each part is, and a part with no role keeps its declared
   shape.
5. **Which way a thread leaves the body.** A phase attachment gives an axis, and an axis has two ends. The
   convention takes the end that faces away from the rod at the mount. For a mount on the rod's own axis, or an
   axis that lies along the surface, that is a guess. `leaves` says.
6. **Which quantity belongs at which place.** The convention lets any quantity of one number recorded for the
   body tint the envelope, and any recorded for the turning parts tint the threads. A speed along a path is no
   property of an envelope. `places` says where a quantity is shown, and how.
7. **Which declared shapes the model stands in place of.** The convention hides every declared shape of a bound
   entity, including a mark the package drew to show how the body is rolled. With `shape` naming the one
   representation the model replaces, the others can stay.
8. **What a thread's form is.** A run that records only an angle says nothing of a thread's form: whether it
   trails, bends at a hook, joins a bundle or changes its winding when its motor reverses. The model draws a
   rigid helix along the turning axis and says that this is the picture's choice. A run that records a
   filament's centreline (`curve_geometry@1`) could bind it: a port `centreline`, with the curve track's id, in
   place of the helix. That is a further port of the kind, and the lead put it off (answer 5): `body_model@1`
   keeps to `pose`, `shape`, `turning` and `places`, and `centreline` is added when a producer that records a
   filament as a curve exists.
   Since 12 December 2026 (`VIEWER_AND_PACKAGER.md`, section 19, the owner's decision of that day) the model draws a
   thread's form and a bundle by rule, as the standard picture, with nothing new in a package: from each part's
   unwrapped angle it reads whether the motor turns, which way as seen from the thread's far end (by the axis and
   `leaves`) and when it stands still; from the body's recorded pose, which end of the rod is behind. A thread whose
   motor turns the way its species swims by takes its normal form and joins a bundle behind the body; one whose motor
   turns the other way leaves it and takes the reversed forms; one whose motor stands still stands still, and the
   threads relax. The forms, the hook, the bundle and the times of a change are the species' file's, with its sources,
   and are still the picture's own: the run records none of them, and the page says so. A species whose file gives no
   forms keeps the rigid helix, and the visitor may ask for it on any run ("Threads" on the card, `;threads=rigid` in
   the model's word of the address). A recorded state is still never read for the form (point 9).
9. **What a state's words mean.** A state is shown by a tone for each of its words, as the run writes them. The
   model does not know which word is which way round, and does not need to.
10. **Where a part stands on the body, when the run does not record it.** A run may record that a part turns,
    and by how much, without recording where on the body the part stands: its frames then hang on schematic
    mounts, off the body. The convention reads this from the frame's own origin. Where a turning part's frame is
    declared `illustrative`, the mount is taken as schematic, and the model puts that thread's foot at the point
    of the rod's surface nearest the declared mount, says so in the legend and in the part's panel, and leaves
    following and measuring to the run's own declarations (nothing is measured to a place the run declares an
    illustration). Where the frame has any other origin, the mount is a stated place: it is never moved, and a
    run whose stated mount stands off the rod is refused. Both halves are a reading of a field written to say
    something else, and "nearest" is a guess: the five mounts that the fixture `schematic-mounts` draws on a ring
    behind its rod say nothing of where five threads stand on it, and threads placed so can turn through one
    another's room. `foot` says which is meant,
    and a kind may then offer a rule of its own for `placed` (spread over the surface, or at one pole).

## Further displays

The built displays are `tint` (a place takes the colour of a quantity's value on the scale the view already makes), `level` and `beads` ("Built", below).
The library holds the displays in one table (`PLACE_DISPLAYS`, `src/bodies/body_model.js`), and a model's place
names its display, so each of these is one entry there and one method of the model that has the place:

- **`beads` at a machine: a flow.** A rate recorded for a turning part, or for the body, drawn as beads that
  cross the envelope at the part's mount, the way the Scope view draws a flux at a channel
  (`src/layers/cellflux.js`): the direction from the quantity's declared sign, the number of beads from its
  value on a stated scale, and the legend's statement of what one bead stands for. It is taken only by a
  quantity that is signed or directed and is not a category (answer 6). It needs the quantity's sign convention,
  which the specification asks a quantity to state (section 10.1) and which no validator reads yet ("What is read
  for `beads`", above), and a moving mark that is the run's, so it follows the playhead and stands still when the
  playhead does.
- **`level` in a compartment.** A level recorded for the body drawn as how full, or how strongly tinted, the
  cytoplasm is, inside an envelope that stays glass. It keeps the envelope free for a second quantity, which
  `tint` alone cannot: colour is one channel.
- **A value on each patch of the envelope.** Once surfaces are in the contract (`SURFACES.md`), a quantity on a
  surface's faces could lie on the model's envelope: the surface is then the binding's `shape`, and the model
  takes its colours face by face.
- **A machine closer in.** The Machines side draws the flagellar motor from its own file at three levels of
  detail, and its builder can be turned by any angle (`buildMachine`, `src/lenses/machine_parts.js`). At a
  turning part's foot its parts that turn are turned by the same recorded phase, and its other parts stand: built on
  the view's side (`VIEWER_AND_PACKAGER.md`, section 17.6), where a body's entry names its organism.

## Names proposed

- `body_model@1`: a view's `body_models` list, the kinds' registry and their ports. The registry of kinds is an
  entry of the contract's one name table (answer 6).
- The kind `rod_bacterium`, with the surfaces `cell_membrane` and `outer_surface`, the role `flagellum`, the
  places `envelope`, `filament`, `motor` and `cytoplasm`, and the displays `tint`, `beads` and `level`.

## Questions, with the answers

The lead answered on 7 December 2026, on the lane's branch at `d4be55668`, as the owner relayed it. Each answer
stands under its question in the lead's words.

1. A model named by a kind and a taxon, never by a viewer's file: agreed?

   > Answer 1 (the lead, 7 December 2026): **Model named by kind and optional NCBI taxon, never by a viewer
   > file:** Agreed. Keep taxon strictly `type(taxon) is int and taxon > 0` (reject bool; not looked up by
   > validators). A viewer lacking an asset for that kind/taxon says so and falls back to the declared shapes.

2. Is the declared shape still required for an entity that has a model? Proposed: yes, so that a viewer without
   the model has something to draw, and so that the body's size is the run's own statement.

   > Answer 2 (the lead, 7 December 2026): **Declared shape still required for an entity with a model:** Yes,
   > required. Keeps fallback geometry honest and keeps the run's own dimensions authoritative.

3. `stands_for`: are `cell_membrane` and `outer_surface` the two a producer can tell apart?

   > Answer 3 (the lead, 7 December 2026): **`stands_for` (`cell_membrane` and `outer_surface`):** Yes: those are
   > the right two for `rod_bacterium` (inner capacitive/osmotic membrane vs outer hydrodynamic/wall envelope).
   > Keep `stands_for` a per-kind registry enum so future body kinds declare their own valid surfaces cleanly.

4. Should a model's entry be allowed on a run whose shapes are all declared as recorded geometry? Proposed: yes;
   the model is an illustration either way, and the view says which sizes are the run's.

   > Answer 4 (the lead, 7 December 2026): **Model entry allowed on a run whose shapes are all recorded
   > geometry:** Yes. Enforce `origin.kind == "illustrative"` on every `body_models` entry, mark unrecorded
   > anatomical parts as illustration, state which dimensions come from the run vs the taxon file, and keep the
   > run's declared shapes one press away.

5. A `centreline` port for a recorded filament (point 8 above): wanted for the first revision, or later?

   > Answer 5 (the lead, 7 December 2026): **`centreline` port for a recorded filament (`curve_geometry@1`):**
   > Later (keep `body_model@1` tight to `pose`, `shape`, `turning`, and `places`; add `centreline` when a
   > curve-recorded filament producer exists).

6. Should the registry of kinds live in the contract (`registry.json`), or beside it as capabilities' names do
   today?

   > Answer 6 (the lead, 7 December 2026): **Where the registry of kinds lives:** In the contract's single
   > machine-readable name table / registry beside capabilities, shape kinds, and error codes, so Python
   > (`src/cells/records/spatial_replay_contract.py`) and viewer validators share one exact source of truth.
   > (Tightening note: for `places` display `beads`, require a signed/directed non-categorical quantity track;
   > keep `foot: "mount"` refused on illustrative frames.)

## What the answers add

All six are agreed. What follows is every tightening and addition the answers make. Each is written into the text
above, in the place named.

- **A taxon is an integer above zero, never `true` or `false`, and no validator looks it up** (answer 1). In "What
  is proposed", point 2, and in the validators' list.
- **A viewer that lacks the model says so and falls back to the declared shapes** (answer 1): where it has no model
  of the kind, and where it holds no file for the taxon. In point 2 and under the validators' list, where what a
  viewer holds is said.
- **A declared shape is required of every entity that has a model,** whatever the kind (answer 2). In point 5 and
  in the validators' list, which before named the requirement for `rod_bacterium` alone.
- **`stands_for` is a list the registry holds for each kind** (answer 3), and for `rod_bacterium` the two words
  stand, with what each is. Under the table of ports and in the validators' list.
- **`origin.kind` is `illustrative` on every entry,** also on a run whose shapes are all recorded geometry
  (answer 4). In points 1 and 6 and in the validators' list.
- **What the page says** (answer 4): each part the run did not record is marked an illustration, the page says
  which sizes are the run's and which are the species file's, and the declared shapes stay one press away. In point
  6 and under the validators' list.
- **No `centreline` port in `body_model@1`** (answer 5): the four ports and no other, and `centreline` when a
  producer that records a filament as a curve exists. Under the table of ports, in the validators' list, in point
  8 of "What the convention could not know" and in "Not in this proposal".
- **The registry of kinds is in the contract's one name table,** so that the engine's table and the viewer's
  validators read one source (answer 6). In point 2, in the validators' list and in "Names proposed".
- **`beads` only on a quantity that is signed or directed, and not a category** (answer 6). Under the table of
  ports, in the validators' list with "What is read for `beads`", and in "Further displays".
- **`foot: "mount"` stays refused on a frame declared an illustration** (answer 6). Nothing is added: the
  validators' list already had it, and now names the answer.

**The lane's choice, approved by the lead on 9 December 2026:** what a validator reads as "signed" for `beads`. It is the quantity's
`sign`, in words, since revision 1.7 holds `directed` to quantities of junctions and no revision reads `sign` yet
("What is read for `beads`").

**Put to the lead:** a taxon written with a fraction part, as `83333.0`. The answer's test refuses it by its type.
The contract judges every other whole number by its value, and a reader written in JavaScript cannot tell the two
spellings apart once the JSON is read. Is it refused by the tools' validator alone, by both from the document's
text, or taken as 83333 by both?

> Answer (the lead, 8 December 2026; D487 in `docs/DECISIONS.md` on main): Refuse float taxon literals such as
> `83333.0` in the Python recorder while accepting whole-number values in JSON/JS reader validation.

So the type's test of answer 1 is the recorder's, on what a producer hands it, and a validator judges a taxon in a
document as it judges every other whole number, by its value. **The lane's reading, approved by the lead on 9 December 2026:** the
tools' validator, which reads the same JSON as the reader, takes `83333.0` as 83333 too, so that the two
validators give one verdict on one package.

**One sentence corrected, by no answer.** "Further displays" said that the contract already asks for a quantity's
sign convention. The specification asks a quantity to state one (section 10.1); the contract's text lists it among
what no validator holds. The sentence now says so.

**What an answer asks of a text this document does not hold.**

- Answer 6 puts the registry of kinds into the name table: `src/cells/records/spatial_replay_contract.py`, the
  registry file under `visualizer/schema/` and the viewer's copy.
- Answer 6 names that table as the place "beside capabilities, shape kinds, and error codes". As the contract's
  text stands, the name table holds the capabilities, while the shape kinds and the codes are written in each
  validator's own code ("Names the validators hold outside the name table" there). The kinds of body go into the
  name table, as answered. Whether the shape kinds and the codes are to stand there too is not said here.
- Answer 4 asks the page to say which sizes are the run's and which the species file's, which is the view's
  (`VIEWER_AND_PACKAGER.md`, section 9).

None of those is changed here.

## Built

**Built as data, 9 December 2026, on the branch `spatial-replay-20-body-models` made from the lane's integration branch
`spatial-replay-20` at `090400216`: step 8 of revision 2.0.** What a package declares is in the
contract's text (`visualizer/schema/SPATIAL_REPLAY.md`, "Body models"), in the specification (sections 4, 6.1, 8.1 and
12.6) and in the name table; the view's drawing from it is built (the view's paragraphs in this section), and the convention binds only a run
that lists no `body_models`.

- **The contract.** A view's `body_models`, optional; a view that lists any requires `body_model@1`
  (`capability.undeclared`); every other breach is `body.model`, but an origin of no kind (`origin.kind`) and a number
  past 64 bits (`value.finite`). Both validators hold one verdict and the same codes on every row of the suite and on
  every value of the step's sweeps.
- **The registry of kinds** is in the contract's one name table (answer 6): `body_kinds`, each kind with the ports it
  requires, the forms its shape may take, the surfaces it may stand for, its parts' roles and its places, each place
  of the body or of its parts with the displays it takes; and `body_displays`, each display with the roles of a
  quantity it takes and whether it asks for a signed one. The engine's table (`spatial_replay_contract.py`), the
  registry file (`visualizer/schema/spatial_replay/registry.json`) and the reader's copy (`src/spatial/contract.js`)
  are held equal. The first kind is `rod_bacterium`, as the table of ports above has it (its required ports, its
  shape's form and what it may stand for, the role `flagellum`, its four places and the display each takes: approved by the lead on 9 December 2026);
  **the display each place takes** is the lane's choice, approved by the lead on 9 December 2026: `envelope` and `filament` a `tint`, `cytoplasm` a
  `level`, `motor` `beads`, as the viewer's library draws each place (`src/bodies/rod_bacterium.js`). A `tint` takes a
  level or a category (`state`, `categorical`); `level` a level; `beads` a rate that is signed (its `sign` in words)
  or `directed`, and no category (the roles each display takes, and "signed" read so: approved by the lead on 9 December 2026).
- **A taxon, held by its value** (the lead's ruling of 8 December 2026, and the brief of step 8): a whole number from
  1 to the whole-number limit, `83333.0` and `1e0` read as 83333 and 1 by both validators; `true`, `false`, words, a
  fraction, 0 and a negative number refused. It is held where it stands on a body model (`body.model`), and also on
  an entity (`entity.field`) and on a subject (`manifest.field`): the contract read neither before, and the recorder
  already held both to an exact `int` (D487). That the validators hold the two is **the lane's choice, approved by the lead on 9 December 2026**:
  a validator that passed them over would let a package say `"taxon": true` of an entity where the recorder refuses
  it. The recorder keeps `check_taxon`, an exact `int`, on all three.
- **The recorder** writes a view's `body_models` as the producer gives them, works out `body_model@1` itself, and
  refuses, with `RecordingRefused` and the validators' words, a body model they would refuse ("the body models of
  ... are not sound: ..."). The packager carries them unchanged into the play view.
- **The reader** keeps a body's model as the view's binding needs it: `run.bodyModel(entityId)` and
  `run.bodyModels()` (`src/spatial/modelled.js`). Each binding answers one of the convention's guesses ("What the
  convention could not know"): `entity` the one entity a recorded pose moves (1); `pose.frame` the frame a rigid pose
  moves from the world; `shape.representation` the first capsule of the entity in its frame, and so which declared
  shapes the model hides (7); `shape.standsFor` the cell membrane taken (2); `taxon` the factor of two (3);
  `turning[].role` every frame hung by a phase taken as a flagellum (4); `turning[].leaves` the end that faces away at
  the mount (5); `turning[].foot` the mount read from the frame's origin (10); `places[]` any quantity of the body on
  the envelope and any of the parts on the threads (6, `placeOf`); and `turning[].state` an eleventh, not in the ten:
  the first quantity with categories that records the part. A thread's form (8) and a state's words (9) are answered by
  no field. A test holds the moving rod's model to what the convention works out where both answer.
- **The fixtures.** `moving-rod` declares its rod's model with every part standing on its mount (`foot: "mount"`),
  and `schematic-mounts` with every part placed (`foot: "placed"`), its mounts being illustrations; each sentence of
  the validators' list above has a breach row in the suite. `bodies-in-medium` declares a model of each of its 32
  bodies.
- **A press on a part the viewer draws** answers with the entity its port binds, and what the model draws that no
  port binds says that it is the picture's own (`MODELLED_PARTS.md`, answer 7): in the list of what a viewer holds,
  above, and in the contract's text.
- **What the merge must do on the view's side.** The page refuses a run that requires a capability its own list
  (`DRAWS`, `src/lenses/spatial.js`) does not hold, so until the view adds `body_model@1` there it refuses
  `moving-rod`, `schematic-mounts` and `bodies-in-medium`, all of which now require it, and the view's own `rods-many`,
  which gives a model to its first rod alone.
  The reader's list (`SUPPORTED`) holds it (approved by the lead on 9 December 2026). It was added to the view's list at the merge of step 8, and the binding reads the declared model
  (`run.bodyModel`) before the convention since `spatial-replay-20-many-bodies-2`; the convention stays only for runs
  that list no entries. `bodies-in-medium` requires `field_exchange@1` too,
  which `DRAWS` does not hold yet (the view draws no exchange): the page opens it only once the view draws an
  exchange, or lists the capability as one it shows in words.

**The view's drawing from it, built 9 December 2026 (`spatial-replay-20-many-bodies-2`).** The binding reads each entry before anything else (`bindRun`, `src/bodies/binding.js`); the convention binds only a run that lists none, and the page says it guessed. One model draws every body of an arm, with one drawing per kind of part, each body and each turning part an instance. A part the model draws that no port binds answers a press with an id of its own, which says it is the picture's own. `body_model@1` in `DRAWS` is held by a row that fails if the binding goes back to guessing.

**Built in the view, 10 December 2026, on the branch `spatial-replay-20-many-bodies-3`.** A package whose entries name a kind the viewer has a model of and a taxon it holds a species file for opens drawn by that model, the legend saying which sizes are the run's and which the file's; one whose entries name no taxon, or one the viewer holds no file for, opens with its declared shapes and the card says why (answer 1), and `body=shapes` in the address asks for the declared shapes. The displays `level` and `beads` are drawn (`PLACE_DISPLAYS`, `src/bodies/body_model.js`): a level fills the cytoplasm along the cell's length to the value's share of its scale, inside an envelope left glass, and a value past the scale's ends is drawn as no level; beads cross the envelope at each motor, as many as the value's share of the scale's largest magnitude (eight at most), moving out where it is positive and in where it is negative as the playhead moves, which the legend says is the picture's own way of showing the sign, quoting the run's words for it; a quantity that states no sign is drawn with no beads. What the model draws that no port binds is outlined as it is pressed and says that it is the picture's own (answer 7). Not built then: the motor drawn as the Machines side draws it (built on `spatial-replay-20-motor`, in the paragraph below), and a place showing a quantity that lists members, which both validators refuse.

**The machine at a turning part's foot, built on the view's side, 10 December 2026, on the branch `spatial-replay-20-motor` made from `spatial-replay-20` at `fb25a452f`** (`VIEWER_AND_PACKAGER.md`, section 17.6). Nothing in the contract changes: the place `motor` and the ports bind as above. Where a body's entry names its organism (`taxon`) and the viewer's species file for that organism names a machine at a flagellum's foot whose own file the viewer reads and which holds, a body drawn whole and near has that machine at each thread's foot in place of the plain drum, from the Machines side's own builder at its level "Parts": every size the machine file's, unscaled, none the run's; the file's envelope, its swept forms, its arrow and its start of the filament not drawn; its hook straight along the turning axis. Its parts that the file names as the rotor turn with the thread by the part's recorded angle and nothing else, and its other parts stand still at the foot. A press on a part that turns answers with the turning part's own entity, which its port binds (the machine is that part's foot), and a press on a part that stands is the picture's own and names that part a press away (`MODELLED_PARTS.md`, answer 7); a `beads` display at `motor` stands on the machine as drawn. Where the run names no organism, the species file names no machine, or the machine's file cannot be read or does not hold, the drum stays and the view says which. Point 10's note holds for it too: the machine stands along the axis its part turns about, as the thread does, so on a mount whose axis leans from the surface it leans in the envelope, and the view says so.

## Not in this proposal

- A `centreline` port for a filament recorded as a curve. It is for later (answer 5).
- Trails of a path. They are the round after this one.
- A model for anything but one rigid body with turning parts: a body that bends, a sheet of cells, a tissue.
- A producer's own mesh or texture. The specification leaves external meshes to an optional capability
  (§8.1), and nothing here asks for one.
