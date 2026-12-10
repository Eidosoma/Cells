# Spatial replay v2: more shapes

From the visualizer lane, 1 December 2026. **Promoted: part of the contract since revision 1.7** (7 December 2026),
but for camera presets, which left the run's view that day ("Camera presets: where they went", at the end).

The contract's own text is `visualizer/schema/SPATIAL_REPLAY.md`. This file is the record of the proposal, of what
the build settled and of the lead's answers. Where the two differ, the contract is right.

**Where it stands.** The owner agreed on 1 December 2026 that the visualizer lane builds it on a branch, after
surfaces, ahead of the lead's answers (`DECISIONS.md`, decision 11). Its contract side was built ("As built on the
lane's branch", below), and the lead agreed all five questions as built on 1 December 2026 ("The lead's answers").
It came after the freeze: revision 1.6 and Milestone 0 stayed as they were. On 7 December 2026 the lead ruled that
it is promoted as revision 1.7, with recorder 0.3.0, without camera presets (`FOR_THE_LEAD.md`, "The lead on the
next revision"), and landed it on main on 8 December 2026 (D484 in `docs/DECISIONS.md` on main). The six forms and
`see_through` are in the contract's text under `shape_forms@1`.

## Why

The first release draws a sphere, a capsule, a marker, frame axes, a heading, a polyline and a tube. Most models
have no geometry of their own: they turn an angle, or hold amounts. For those a package can only say "a capsule"
for whatever turns, and the picture is a capsule in empty space, however well it is lit.

A replay is understood from a picture of a body with its parts. The view can now draw one well. What is missing is
a way for a package to say what the picture is of.

Nothing here changes the rule that holds the picture honest. A shape that no run records is declared an
illustration, is drawn in the illustration's finish, and is named as one in the legend.

## What was proposed

1. **Six more forms,** each with its dimensions in its shape's frame, as a capsule has its own today:

   | Form | Dimensions |
   | --- | --- |
   | `ellipsoid` | three radii, along the frame's axes |
   | `cylinder` | an axis, a length and a radius; its ends are flat, and a disc is a short one |
   | `ring` | an axis, a radius and the radius of its tube |
   | `cone` | an axis, a length and the radius of its base |
   | `box` | three sizes, along the frame's axes |
   | `helix` | an axis, a radius, a pitch, a length, the radius of its tube, and its hand |

   A helix on a frame that a recorded angle turns is a picture of a filament where a model records only the
   turning. It is not a recorded curve, and it is not finished as one.

2. **A body of any shape** needs nothing new once surfaces are in (`SURFACES.md`): a surface whose vertices do not
   move, declared an illustration, is a mesh.

3. **Seeing inside.** A shape may say `see_through: true`. It is then drawn so that what lies inside it can be
   seen. This changes the drawing only. What is inside what is said by a relationship between the entities, never
   by the picture.

4. **What a package still does not choose:** colours, finishes, lights, and anything in another file format (a
   model, a texture). The viewer keeps those, so that every replay reads the same way.

## Names

- `shape_forms@1`: the six forms and `see_through`. A package that uses any of them requires it. Promoted at
  revision 1.7.
- `camera_presets@1` was proposed for the presets of question 4, and was built. It was retired on 7 December 2026,
  before it was promoted: the contract does not define it.

## Questions

As they were put, on 1 December 2026.

1. The six forms: is any missing, or one too many?
2. Is `see_through` the one word of appearance a package may say?
3. A helix as an illustration of a filament: is its finish and the legend's word enough to keep it from being read
   as a recorded curve?
4. Specification §13 lets a package declare a camera preset, and the contract has no field for one. Proposed: a
   view may list `camera_presets`, each with a label, the frame it is given in, a place, what it looks at, and
   which way is up.
5. Two things the build added: a helix states where it starts round its axis (`start`), so that every viewer
   draws it the same way round; and `see_through` is refused on a shape that has no inside. Agreed?

## As built on the lane's branch

1 December 2026. The contract's side was built on the local branch that holds surfaces: the names, both
validators, the schema files, one fixture and its tests. Then the view drew the forms ("The view", below). What
the build settled beyond the text above, and what revision 1.7 has:

- **Each form's fields,** in its shape's frame, the form centred on the shape's position as a capsule is:

  | Form | Fields | Held across them |
  | --- | --- | --- |
  | `ellipsoid` | `radii`, three numbers along the frame's x, y and z | |
  | `cylinder` | `axis`, `length`, `radius` | |
  | `ring` | `axis`, `radius` (to the middle of its tube), `tube_radius` | `tube_radius` less than `radius` |
  | `cone` | `axis` (from its base to its tip), `length`, `radius` (of its base) | |
  | `box` | `size`, three numbers along the frame's x, y and z | |
  | `helix` | `axis`, `radius`, `pitch`, `length`, `tube_radius`, `hand`, `start` | `tube_radius` less than `radius`; `start` at a right angle to `axis` |

  Every length is a number above 0. `axis` and `start` are unit vectors, held as a capsule's axis is. A cone's
  base is half its length behind the position and its tip half ahead; a helix runs from half its length behind
  to half ahead. `hand` is `right` or `left`: a right-handed helix turns as a right-handed screw going along its
  axis. `start` is the way from the axis to the helix at its low end.
- **`see_through`** is `true` or `false`, on a shape that has an inside: a sphere, a capsule, a tube, a surface
  and the six forms. On a marker, axes, a heading, a polyline or a segment it is refused.
- **`shape_forms@1` is required** by a view that uses any of the six kinds or gives `see_through` at all.
- **No code is new.** A form's wrong or missing field is said as a capsule's is (`representation.field`), and a
  form or a `see_through` with no `shape_forms@1` as any missing capability is (`capability.undeclared`).

**The tolerances, as the contract's text states them** (the lead's answer 5 asked for them when the forms were
promoted):

- **A helix's `start` is at a right angle to its `axis`** where the dot product of the two unit vectors is at most
  1e-9 in size: the bound rule 7 gives a unit vector's norm in JSON. The products are added one term at a time
  (x, then y, then z), so that the two validators add in the same order. It is held only once both are unit
  vectors (rule 7 says so of each first).
- **A ring's or a helix's `tube_radius` is less than its `radius`,** as 64-bit numbers, with no slack.

**Neither validator holds:** a helix's pitch against its tube (its coils may overlap); that a shape marked
`see_through` has anything inside it; that a shape no run records is declared an illustration (the origin is
held to its list of kinds only).

**How it is held.** A form is one line in a table in each validator, with its fields and at most one rule across
them, and a test holds the two tables equal. The fixture has one of each form, a ring and a helix on a frame that
a recorded angle turns, and a see-through form with another inside it. The recorder passes a declared form through
as it is.

**The view** (1 December 2026, later).

- **The six forms** are drawn from their declared dimensions, each a class of its own beside the older kinds,
  with what every kind has: detail fitted to its size on the screen, the recorded and the illustration finishes,
  colour by its entity's value, a press that picks it, and the form its turn sweeps out when its frame turns too
  fast to follow. A helix is a tube round its declared centreline. It is never finished as a recorded curve, and
  a quantity on a curve's points never colours it.
- **`see_through`** is drawn as glass in the shape's own finish, more opaque at its rim, so that what is inside
  shows. It casts no shadow. A press takes what can be chosen inside the shape, and the shape itself where
  nothing is; it never reaches through to what lies behind. The legend says that the picture tells nothing of
  what contains what: the run's relationships do.
- **An illustrated shape's panel** says that it is an illustration and what of it the run records. For the
  fixture's helix: that it is never a recorded curve, that the run records nothing of its form, and that only the
  angle of its frame is recorded, naming the track. This is the first of the lead's two points on the helix.
- **Not exact:** two see-through shapes side by side that overlap on the screen are not ordered exactly where
  they overlap, and a helix's engraved rings run at constant heights, not along its tube.

## The lead's answers

1 December 2026, on this file as pushed at `3a61b8a75`.

1. **The six forms:** agreed as built. None is missing and none is too many.
2. **`see_through`:** yes, the one word of appearance a package may say. Colours, finishes, lights and shaders
   stay the viewer's.
3. **A helix as an illustration of a filament:** enough, with two things kept explicit.
   - The inspector's readout of the entity says that the helix's geometry is an illustration, and that only its
     frame's angle or pose is recorded. Built with the drawing of the forms ("The view", above).
   - A helix carries no quantity on a curve's points. This holds by the contract's structure today: such a quantity
     names a track of kind `curve` (anything else is `track.field`), and a helix is a shape with no track. The view
     colours by such a quantity only a tube or a polyline of that curve track.
4. **Camera presets:** agreed as built. When they enter the contract's text, it states the exact tests both
   validators make: `position` and `target` are one place where half the one less half the other is zero in every
   part; `up` lies along the line of sight where the sine of the angle between them is at most 1e-9.

   > Revised, 7 December 2026. The lead revised this answer on the lane's own question (question 20 of its list
   > for the next revision): camera presets move out of the run's view into a document of hints, in a later
   > revision. `camera_presets@1` and the code `camera.preset` are retired. The checks of a preset's geometry and
   > their tolerances are kept for that document. `see_through` stays on shapes under `shape_forms@1`. The next
   > section says where everything went.
5. **A helix's `start`, and `see_through` only on a shape with an inside:** both agreed as built. When promoted,
   the text states the tolerance: the dot product of `start` and `axis` is at most 1e-9 in size, the bound a unit
   vector's norm has. Revision 1.7 states it (`visualizer/schema/SPATIAL_REPLAY.md`, "Shapes").

## Camera presets: where they went

7 December 2026.

**What the lead ruled.** Step 1 of the next revision, everything built on the lane's branch, is promoted as
revision 1.7 without camera presets. Presets are how a package is first shown, not what a run recorded, so they
belong with the other hints: in a document of their own, in a later revision, which a reader may ignore. There a
preset that breaks a rule drops the hints with a note, in validators and readers, and never makes a package
unreadable; the recorder refuses one before it writes anything.

**What revision 1.7 has of them: nothing.**

- A view's `camera_presets` is not a section of the contract. Both validators pass it over, as any field the
  contract does not name, whatever it holds. A test holds that on a sound package.
- `camera_presets@1` is not a capability of the contract. A package or a run that requires it is refused by its
  name (`capability.unknown`).
- The code `camera.preset` is gone: 91 codes in all.
- The recorder refuses a view that gives `camera_presets`, as a section the contract has not, before anything is
  written. Version 0.2.0 did the same.
- The viewer offers no preset. The card has no "Look from" control, and the camera's up is always the page's.

**The checks of a preset's geometry, kept for the document of hints.** As built and as the lead agreed them
(answer 4), a preset was `{preset_id, label, frame_id, position, target, up}`, and both validators held it in this
order, so that one fault gave one code:

1. `camera_presets` is a list. A view that listed any required the capability; an empty list required nothing.
2. Each preset is an object with a `preset_id` of the id form, once in the view.
3. `label` is words. `frame_id` is `world` or a declared frame. `position`, `target` and `up` are three numbers
   each, in that frame.
4. **`position` and `target` are not one place.** They are one place where half the one less half the other is
   zero in every part: `0.5 * target[k] - 0.5 * position[k] == 0` for k of x, y and z, as 64-bit numbers. Each is
   halved before the two are taken apart, so that two large numbers of opposite sign cannot overflow. Nothing
   more of such a preset was read.
5. **`up` is a unit vector:** its norm within 1e-9 of 1 (rule 7, said as `unit.norm`).
6. **`up` does not lie along the line of sight,** either way. With `d` the line taken as in step 4, `m` its largest
   part in size, `e = d / m` and `c` the cross product of `up` and `e`, it lies along the line where
   `|c| <= 1e-9 * |e|`: the sine of the angle between them is at most 1e-9, the bound of rule 7. The line is scaled
   by its largest part so that neither a long line overflows nor a short one vanishes. Each product and each sum is
   written out term by term, so that the two validators add in the same order.

The two tests, as the Python validator had them, with the name table's bound written out (the reader's validator
had the same in JavaScript):

```python
def one_place(position, target):
    return all(0.5 * float(target[k]) - 0.5 * float(position[k]) == 0 for k in range(3))


def along(up, position, target):
    d = [0.5 * float(target[k]) - 0.5 * float(position[k]) for k in range(3)]
    m = max(abs(d[0]), abs(d[1]), abs(d[2]))
    e, u = [d[0] / m, d[1] / m, d[2] / m], [float(v) for v in up]
    c = [u[1] * e[2] - u[2] * e[1], u[2] * e[0] - u[0] * e[2], u[0] * e[1] - u[1] * e[0]]
    bound = 1e-9  # the name table's unit_norm_bound for JSON
    return math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) <= bound * math.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2])
```

Neither validator held that a preset's target is in view, or that two presets' labels differ.

**How the view used one,** for whoever builds the hints. A preset given in a frame that moves went with the frame
as the playhead moved, read at the time of its own run. The camera flew to a preset chosen over 0.7 s, and stood
there at once where the page asked for reduced motion. Any move of the camera by the visitor left the preset: the
card said which one was left, and the camera's up turned back to the page's over 0.4 s. A preset whose frame had
no state at a time left the camera where it stood and said why. With two runs shown, each run's presets were
offered under its run's name, and the camera stood in that run's picture.

**Where the code and its tests are.** Everything stood, and passed, at commit `2574dc521`, the head of the lane's
branch before the removal; commit `fc8b46b2d` is the removal, whole, and `git show fc8b46b2d` gives every line.

| What | Where it stood at `2574dc521` |
| --- | --- |
| The checks, in Python | `check_presets`, `along` and `one_place` in `src/cells/records/spatial_replay_validate.py` |
| The checks, in JavaScript | The block on `camera_presets` in `checkView`, with `along` and `onePlace`, in `visualizer/src/spatial/check.js` |
| The schema of a preset | `preset_schema` in `visualizer/tools/replay_schema.py` |
| The fixture | The two presets of `forms` in `visualizer/tools/make_replay_fixtures.py`: one in the world, one in a frame that a recorded angle turns |
| The breaches, each with its code in both validators | Eight rows of the table of breaches in `visualizer/tests/spatial_replay.test.mjs`, from "camera presets and no camera_presets@1" to "camera presets that are not a list" |
| Where a preset puts the camera | `visualizer/src/lenses/spatial_presets.js` (`presetPose`, `presetsOf`, `moves`, `inPicture`) |
| The camera's flight, the ride with a frame, leaving a preset | `setPreset`, `aim`, `leavePreset` and `easeUp` in `visualizer/src/lenses/spatial.js`; `presetChoice` in `visualizer/src/lenses/spatial_card.js` |
| The view's test, by hand from the fixture's numbers | "a camera preset stands where its frame puts it at the playhead, rides with a frame that moves, and is left by a move of the camera" in `visualizer/tests/spatial_view.test.mjs` |
| The browser check's two rows | "the card offers the presets by their labels..." and "a drag leaves the preset..." in `visualizer/tools/check_spatial.mjs` |

**Where they are since 10 December 2026** (revision 2.0, step 7, on the lane's branch `spatial-replay-20-hints`, not
promoted; `PRESENTATION.md`, "Built, 10 December 2026"). A camera preset is the document of hints' and no view's: the
document's `camera_presets`, each `{preset_id, label, frame_id, position, target, up}`, held to the tests above in the
same order and with the same tolerances, its frame looked up in each run shown. A preset that fails one is no
problem: the validators and the reader give the note `presentation.dropped` and drop the document whole, and the
recorder refuses it (`RecordingRefused`). A view's `camera_presets` is still passed over, and the recorder still
refuses it in a view. The view offers them on the card again since the view's last round of revision 2.0, under "Look from", in each run shown that declares the preset's frame, and a hint's preset is where the camera opens (`VIEWER_AND_PACKAGER.md`, section 18).

| What | Where it stands now |
| --- | --- |
| The checks, in Python | `preset_wrong`, `one_place`, `along` and `unit_norm` in `src/cells/records/spatial_replay_contract.py` |
| The checks, in JavaScript | `presetWrong`, `onePlace` and `along` in `visualizer/src/spatial/presentation.js` |
| The schema of a preset | `presentation_schema` in `visualizer/tools/replay_schema.py` (`presentation.schema.json`) |
| The fixtures | `bodies-in-medium` (`above`, looking down on the medium) and `comparisons` (`side`, as `PRESENTATION.md`'s worked example) |
| The breaches | Rows of the table of what drops a document of hints (`DROPPED`) in `visualizer/tests/spatial_replay.test.mjs`, and of the recorder's refusals in `tests/unit/test_spatial_replay_recorder.py` |
| Where a preset puts the camera, and the card | The view's, in its next round: nothing draws a preset yet |

