# Spatial replay v2: body models, a proposal

From the visualizer lane, 7 December 2026. **A proposal, not part of the contract.** The contract stays frozen at
revision 1.6: nothing here is in the specification's text, in `visualizer/schema/SPATIAL_REPLAY.md`, in the
fixtures' contract or under `src/cells/`.

**Where it stands.** The owner decided on 7 December 2026 that a replay's body may be drawn with one of the
viewer's species models (`DECISIONS.md`, decision 15). The viewer's side of that is built on the lane's branch
(`VIEWER_AND_PACKAGER.md`, section 8): a library of body models, a first model, and a binding made by a stated
convention, with the viewer's user choosing the model. This document proposes what a package would declare at the
contract's next revision, so that it names its model and binds its tracks itself, and the convention is deleted.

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
   capability `body_model@1`.

2. **A model is named by its kind, and a species by its taxon.** The kinds are names of the contract's registry,
   as shape kinds and capabilities are, each with the ports it has. The first is `rod_bacterium`. An entry may
   give `taxon`, an identifier of the NCBI Taxonomy, for the organism whose published sizes the picture should
   take. A viewer that holds a file for that taxon draws the model with that file's sizes; one that holds none
   says so and draws the declared shapes. A package names no file of any viewer.

3. **The ports a kind has,** each bound by the entry:

   | Port | What feeds it | Bound by |
   | --- | --- | --- |
   | `pose` | The body's place and turn | `frame_id`: a frame of the run that a recorded pose moves |
   | `shape` | How the body lies in its frame, and its size | `representation_id`: a declared shape of the entity, and `stands_for`: which surface of the body that shape is (`cell_membrane`, `outer_surface`) |
   | `turning` | Each turning part: its phase and, where recorded, its state | A list, each with `entity_id`, `frame_id` (a frame with a phase attachment on the body's frame), `role` (what the part is: `flagellum`), `leaves` (`+axis` or `-axis`: which way along its turning axis the part leaves the body), `foot` (`mount`: the part stands on the body at its frame's declared mount; `placed`: the run does not record where the part stands, and the viewer places its foot by the kind's own rule), and `state_track_id` where a categorical state is recorded |
   | `places` | A recorded quantity shown in place | A list, each with `track_id`, `place` (a place the kind names: `envelope`, `filament`, `motor`, `cytoplasm`) and `display` (how it is shown: `tint`, `beads`, `level`) |

4. **What a package still does not choose:** the model's sizes, its colours, its finish, its levels of detail,
   and anything in another file format. The viewer keeps those, from its own files and their sources, so that
   every replay of one kind of body reads the same way. A package that needs its own geometry declares shapes,
   as it does today.

5. **What stays as it is.** The entity's declared shapes are still required where the contract requires them:
   a viewer that does not know the kind, or holds no file for the taxon, draws them. Frames, poses, phases,
   quantities and events are unchanged. A model adds no state to a run.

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

## What a validator would hold

Both validators, with one code for each breach, as for every part of the contract:

- `body_model@1` is required by a view that lists `body_models`, and by its package.
- `entity_id` names an entity of the run; no entity has two models.
- `kind` is a kind of the registry; a port the kind does not have is refused, and so is a missing port the kind
  requires (`pose` and `shape` for `rod_bacterium`).
- `pose.frame_id` names a frame of that entity whose pose track is a `rigid_pose`.
- `shape.representation_id` names a shape of that entity in that frame, of a form the kind accepts (a capsule
  for `rod_bacterium`); `stands_for` is one of the kind's surfaces.
- Each `turning` entry: `frame_id` names a frame whose parent is the pose's frame and which has a phase
  attachment; `entity_id` is the entity of that frame; `role` is one the kind names; `leaves` is `+axis` or
  `-axis`; `foot` is `mount` or `placed`, and `mount` is refused on a frame whose origin is `illustrative`: a
  mount drawn for context is not where a part stands; `state_track_id`, where given, names a quantity with
  categories that records that entity. A frame is bound once.
- Each `places` entry: `track_id` names a quantity that records the body's entity (for a place of the body) or a
  bound turning part (for a place of the parts); `place` is one the kind names; `display` is one the place takes,
  and a display takes the quantity's role (a `tint` a level or a category of one number; `beads` a rate with a
  sign; `level` a level).
- `origin.kind` is `illustrative`: a model is never declared as recorded geometry.
- `taxon`, where given, is a whole number greater than zero. A validator does not look it up.

A viewer, not a validator, holds what needs the viewer's own files: that it has a model of the kind and a file
for the taxon, that the declared shape's size is one the file's organism can have, and that a part whose `foot`
is `mount` stands on the declared shape's surface.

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
   place of the helix. That is a further port of the kind, proposed here and not designed.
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

The built display is `tint`: a place takes the colour of a quantity's value on the scale the view already makes.
The library holds the displays in one table (`PLACE_DISPLAYS`, `src/bodies/body_model.js`), and a model's place
names its display, so each of these is one entry there and one method of the model that has the place:

- **`beads` at a machine: a flow.** A rate recorded for a turning part, or for the body, drawn as beads that
  cross the envelope at the part's mount, the way the Scope view draws a flux at a channel
  (`src/layers/cellflux.js`): the direction from the quantity's declared sign, the number of beads from its
  value on a stated scale, and the legend's statement of what one bead stands for. It needs the quantity's sign
  convention, which the contract already asks for, and a moving mark that is the run's, so it follows the
  playhead and stands still when the playhead does.
- **`level` in a compartment.** A level recorded for the body drawn as how full, or how strongly tinted, the
  cytoplasm is, inside an envelope that stays glass. It keeps the envelope free for a second quantity, which
  `tint` alone cannot: colour is one channel.
- **A value on each patch of the envelope.** Once surfaces are in the contract (`SURFACES.md`), a quantity on a
  surface's faces could lie on the model's envelope: the surface is then the binding's `shape`, and the model
  takes its colours face by face.
- **A machine closer in.** The Machines side draws the flagellar motor from its own file at three levels of
  detail, and its builder can be turned by any angle (`buildMachine`, `src/lenses/machine_parts.js`). At a
  turning part's foot it would be turned by the same recorded phase. What it needs first is said in
  `VIEWER_AND_PACKAGER.md`, section 8.

## Names proposed

- `body_model@1`: a view's `body_models` list, the kinds' registry and their ports.
- The kind `rod_bacterium`, with the surfaces `cell_membrane` and `outer_surface`, the role `flagellum`, the
  places `envelope`, `filament`, `motor` and `cytoplasm`, and the displays `tint`, `beads` and `level`.

## Questions

1. A model named by a kind and a taxon, never by a viewer's file: agreed?
2. Is the declared shape still required for an entity that has a model? Proposed: yes, so that a viewer without
   the model has something to draw, and so that the body's size is the run's own statement.
3. `stands_for`: are `cell_membrane` and `outer_surface` the two a producer can tell apart?
4. Should a model's entry be allowed on a run whose shapes are all declared as recorded geometry? Proposed: yes;
   the model is an illustration either way, and the view says which sizes are the run's.
5. A `centreline` port for a recorded filament (point 8 above): wanted for the first revision, or later?
6. Should the registry of kinds live in the contract (`registry.json`), or beside it as capabilities' names do
   today?

## Not in this proposal

- Trails of a path. They are the round after this one.
- A model for anything but one rigid body with turning parts: a body that bends, a sheet of cells, a tissue.
- A producer's own mesh or texture. The specification leaves external meshes to an optional capability
  (§8.1), and nothing here asks for one.
