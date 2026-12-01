# Spatial replay v2: surfaces, a proposal

From the visualizer lane, 1 December 2026. **A proposal, not part of the contract that is being frozen.** The first
release draws bodies, shafts, headings and curves. This is the capability that comes after it (specification
§4.2, first row; `DECISIONS.md`, decision 1).

**Where it stands.** The owner read this draft and approved it on 1 December 2026 (`DECISIONS.md`, decision 10).
It is put to the engine's lead, whose answers to the questions at its end are awaited. The visualizer lane builds
its own side on a branch meanwhile. Nothing of it enters the contract's text or main before the lead has agreed.

## Why one capability

Two things ask for the same structure.

- **A sheet of cells.** The first replay path plays them: one polygon for each cell, values on the cells and on
  the junctions between them. v2 has to draw them before the first path can be retired.
- **Values on the surface of one body.** A model that solves a pattern on a membrane or a shell saves a value on
  each face of a mesh. The first release cannot show it: a curve has points, and a body has none.

Both are polygons that share vertices, with a value on each. So the capability is specified once, as a surface,
and a sheet of cells is a surface whose every face is an entity.

## What a surface is

A domain of kind `surface`, which specification §8.3 reserves, declared as a material curve's domain is.

- **It names** its frame and the one entity it belongs to: a body, or a sheet as a whole. Where its faces are
  entities too, as the cells of a sheet are, each epoch lists them (`face_entity_ids`, one for each face, in the
  faces' order), and each of them is alive throughout that epoch.
- **Topology epochs**, as a curve has them (§8.5). In one epoch the numbers of vertices and faces and what joins
  what are fixed. An epoch gives, as static arrays: each face's vertices (polygons differ in size, so one array of
  offsets and one of vertex indices), and the ids of its vertices and of its faces. What joins what is data a
  reader indexes with, so it is held as any other untrusted input: every index a vertex of the epoch, every face of
  at least three vertices, none of them twice.
- **Vertices** are positions in the surface's frame, in three numbers. A surface that does not move gives them
  once for each epoch, as a static array, which is all a sheet of cells needs today. A surface that moves gives
  them on a stream, as a track of kind `surface` (`vertices` over `[sample, vertex, xyz]`), with the temporal
  policies a curve's points have. An epoch has the one or the other, never both.
- **A flat sheet** has every vertex at one height and says so. Nothing else tells it from a curved one.

## Where values lie

- **On the faces or the vertices of a surface:** a quantity whose association is `face` or `vertex`, which §8.4
  already names. It names its surface and, in each segment, its epoch, exactly as a quantity on a curve's points
  does (§8.2), and is masked in the same way.
- **On the entities of a sheet:** nothing new. A cell's quantity is an entity's quantity, and the view colours
  the cell's face with it.
- **On what joins two entities** (a junction between two cells): proposed as an entity of its own, tied to each
  of its two ends by a typed relationship that says which end it is. Its values are then an entity's quantities
  too, and the view draws it as the seam between the two faces.

## What changes with time

- **Movement and growth with the same faces:** sampled vertices within one epoch.
- **Division, death, an exchange of neighbours, a new mesh:** a new epoch, with new arrays and new ids for what
  is new. Nothing is interpolated across the change (§8.5). An entity's lifetime says when a cell is there, and
  an event says what happened, as for any other entity (§6.2, §9.3).

## How it is drawn

- Each face as a flat polygon. It is cut into triangles for drawing only, and the run's rendering detail says so
  (§10.3). Which way round a face's vertices go is not held, and both of its sides are drawn. A thickness, where a sheet is drawn as a slab, is the picture's choice and is said to be.
- A value as the face's colour, on one scale for every run shown; a face with no value in one neutral tone that
  is no colour of the scale.
- A producer gives the geometry and says where it comes from (simulated, prescribed or illustrative). v2 lays
  nothing out itself: the first path's own layout for a run with no geometry is not carried over (specification
  §2).

## What the first path carries, and where it would go

| The first path has | In v2 |
| --- | --- |
| One polygon for each cell, static, in two dimensions | A surface with `face_entity_ids`, one epoch, static vertices |
| A cell's lifetime; replacement in a slot; division into new slots | Lifetimes and events as v2 has them; a new epoch where the polygons change |
| Values on cells | Entity quantities |
| Values on junctions, with a sender and a receiver | Quantities on a joining entity, as above |
| A membrane patch on its cell, and the outside it faces | Entities tied by relationships |
| Outside nodes as points or spheres | Entities with a marker or a sphere |
| A population of channels on a membrane | An entity counted as an aggregate, with its size |
| A record over every species | **Open:** see question 2 |
| The row at an event's time holds the state before it | The saved row is the earlier segment's last sample, and the later segment's first is masked (§17.4) |

## Names proposed

- `sheet_geometry@1`, the name already reserved: a surface of polygons with epochs, its vertices static or
  sampled.
- `surface_quantity@1`: quantities on a surface's faces or vertices.
- The domain kind `surface`, the track kind `surface`, and the associations `face` and `vertex`.

## Questions for the lead

1. One capability for a sheet of cells and for one body's surface, as proposed?
2. A record over every species: one track for each species, or a quantity with one more named axis? The second
   is a general addition to §10.1 and would serve any quantity with named members.
3. A junction as an entity of its own, tied to its two ends by relationships?
4. When: after Milestone 1 as decided, or earlier if a producer needs it sooner?
5. Is anything missing from the table above that the first path's retirement needs?

## Not in this proposal

Values inside a volume, a field on a grid, a network of tubes with its junctions, and a tube whose radius follows
a recorded value. Each is a later capability of its own (specification §4.2).
