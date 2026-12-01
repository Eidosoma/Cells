# Spatial replay v2: more shapes, a proposal

From the visualizer lane, 1 December 2026. **A proposal, not part of the contract that is being frozen.**

**Where it stands.** The owner agreed on 1 December 2026 that the visualizer lane builds it on a branch, after
surfaces, ahead of the lead's answers (`DECISIONS.md`, decision 11). The lead's answers to the questions at its end
are awaited. Nothing of it enters the contract's text or main before the lead has agreed.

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

## Questions

1. The six forms: is any missing, or one too many?
2. Is `see_through` the one word of appearance a package may say?
3. A helix as an illustration of a filament: is its finish and the legend's word enough to keep it from being read
   as a recorded curve?
4. Specification §13 lets a package declare a camera preset, and the contract has no field for one. Proposed: a
   view may list `camera_presets`, each with a label, the frame it is given in, a place, what it looks at, and
   which way is up.
