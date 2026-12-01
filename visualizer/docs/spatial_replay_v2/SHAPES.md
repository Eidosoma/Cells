# Spatial replay v2: more shapes, a proposal

From the visualizer lane, 1 December 2026. **A proposal, not part of the contract that is being frozen.**

**Where it stands.** The owner agreed on 1 December 2026 that the visualizer lane builds it on a branch, after
surfaces, ahead of the lead's answers (`DECISIONS.md`, decision 11). Its contract side is built ("As built on the
lane's branch", below), and the lead agreed all five questions as built on 1 December 2026 ("The lead's answers",
at the end). It comes after the freeze: revision 1.6 and Milestone 0 stay as they are, and it enters the
contract's text when it is promoted, after Milestone 0 has landed.

## Why

The first release draws a sphere, a capsule, a marker, frame axes, a heading, a polyline and a tube. Most models
have no geometry of their own: they turn an angle, or hold amounts. For those a package can only say "a capsule"
for whatever turns, and the picture is a capsule in empty space, however well it is lit.

A replay is understood from a picture of a body with its parts. The view can now draw one well. What is missing is
a way for a package to say what the picture is of.

Nothing here changes the rule that holds the picture honest. A shape that no run records is declared an
illustration, is drawn in the illustration's finish, and is named as one in the legend.

## What is proposed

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

## Names proposed

- `shape_forms@1`: the six forms and `see_through`. A package that uses any of them requires it.
- `camera_presets@1`: the presets of question 4. A view that lists any requires it.

## Questions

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

1 December 2026. The contract's side is built on the local branch that holds surfaces: the names, both
validators, the schema files, one fixture and its tests. Since then the view draws the forms and uses the
presets ("The view", below). The contract's prose is not changed. What the build settled beyond the text above:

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
  and the six forms. On a marker, axes, a heading or a polyline it is refused.
- **`shape_forms@1` is required** by a view that uses any of the six kinds or gives `see_through` at all.
- **A camera preset** is `{preset_id, label, frame_id, position, target, up}`. Its id stands once in the view.
  Its frame is `world` or a declared frame, and a camera given in a frame that moves goes with it. `position`
  and `target` are three numbers each, in that frame, and are not one place. `up` is a unit vector that does not
  lie along the line from the one to the other. A view that lists any requires `camera_presets@1`; an empty list
  requires nothing.
- **One code is new,** `camera.preset`, 91 in all. A form's wrong or missing field is said as a capsule's is.

**Neither validator holds:** a helix's pitch against its tube (its coils may overlap); that a shape marked
`see_through` has anything inside it; that a shape no run records is declared an illustration (the origin is
held to its list of kinds only); that a preset's target is in view, or that labels differ.

**How it is held.** A form is one line in a table in each validator, with its fields and at most one rule across
them, and a test holds the two tables equal. The fixture has one of each form, a ring and a helix on a frame that
a recorded angle turns, a see-through form with another inside it, and two presets. The recorder passes a
declared form through as it is.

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
- **Camera presets** are offered on the card by their labels, beside the opening view, which stays the default.
  A preset in a frame that moves rides with it. Any move of the camera by the visitor leaves the preset, and the
  card says so. With two runs shown, each run's presets are offered under its name.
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
5. **A helix's `start`, and `see_through` only on a shape with an inside:** both agreed as built. When promoted,
   the text states the tolerance: the dot product of `start` and `axis` is at most 1e-9 in size, the bound a unit
   vector's norm has.
