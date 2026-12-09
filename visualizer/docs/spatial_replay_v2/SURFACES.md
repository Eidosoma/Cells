# Spatial replay v2: surfaces

From the visualizer lane, 1 December 2026. **Promoted: part of the contract since revision 1.7** (7 December
2026): surfaces, quantities on their faces and vertices, a quantity's members, junctions and a flat sheet. The
first release draws bodies, shafts, headings and curves. This is the capability that came after it (specification
§4.2, first row; `DECISIONS.md`, decision 1).

The contract's own text is `visualizer/schema/SPATIAL_REPLAY.md`. This file is the record of the proposal, of what
the build settled and of the lead's answers. Where the two differ, the contract is right.

**Where it stands.** The owner read this draft and approved it on 1 December 2026 (`DECISIONS.md`, decision 10).
The engine's lead answered its first five questions on 1 December 2026 and questions 6 to 11 on 2 December ("The
lead's answers", below). The visualizer lane built its own side on a branch meanwhile ("As built on the lane's
branch", below). On 7 December 2026 the lead ruled that it is promoted as revision 1.7, with recorder 0.3.0
(`FOR_THE_LEAD.md`, "The lead on the next revision"; "Promoted at revision 1.7", at the end of this file), and
landed it on main on 8 December 2026 (D484 in `docs/DECISIONS.md` on main).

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
| Values on junctions, with a sender and a receiver | Quantities on a joining entity, tied to its two ends by two relationships that say which end is which, so that a signed value keeps its sign (the lead's answers, 3 and 5) |
| A membrane patch on its cell, and the outside it faces | Entities tied by relationships |
| Outside nodes as points or spheres | Entities with a marker or a sphere |
| A population of channels on a membrane | An entity counted as an aggregate, with its size |
| A record over every species | One quantity with a named axis of members (the lead's answer 2) |
| A junction between two patches that share no edge of the mesh | The junction states the two ends of its seam (the lead's answer 5) |
| A bath held at its values, against an outside node that fills and empties | Told apart by the origin of its quantities: `prescribed` for a held bath, `simulated` for a finite node (the lead's answer 5) |
| Totals over the whole sheet: conserved amounts, energies, work, heat, a closure residual | Entity quantities on the sheet's own entity, of instance kind `context` (the lead's answer 5) |
| The row at an event's time holds the state before it | The saved row is the earlier segment's last sample, and the later segment's first is masked (§17.4) |

## Names

All are the contract's since revision 1.7.

- `sheet_geometry@1`, the name revision 1.6 reserved: a surface of polygons with epochs, its vertices static or
  sampled.
- `surface_quantity@1`: quantities on a surface's faces or vertices.
- The domain kind `surface`, the track kind `surface`, and the associations `face` and `vertex`.
- `quantity_members@1` and `junctions@1`, which the lead's answers added ("What the answers add", below).

## Questions for the lead

1. One capability for a sheet of cells and for one body's surface, as proposed?
2. A record over every species: one track for each species, or a quantity with one more named axis? The second
   is a general addition to §10.1 and would serve any quantity with named members.
3. A junction as an entity of its own, tied to its two ends by relationships?
4. When: after Milestone 1 as decided, or earlier if a producer needs it sooner?
5. Is anything missing from the table above that the first path's retirement needs?
6. Two rules the build added: every vertex of an epoch is on a face, and a static array is one chunk. The second
   also binds a curve's material coordinates, which are in the contract you are reading. Agreed?
7. A quantity's members: is one place in the mask for each entity enough (its members given or missing together),
   or must one member be able to be missing alone?
8. A junction's quantity says how it is signed with `directed`: `from_to` for a flow, `to_minus_from` or
   `from_minus_to` for a difference. Are those the three?
9. A junction whose two ends share no edge states its seam as a shape of kind `segment`, the two ends of a straight
   line in a frame. Is that the explicit seam you meant?
10. A view that uses a member list, a junction's two relationships, `directed` or a `segment` must require the
    capability, though revision 1.6 would pass each over. Agreed, for packages written after these are promoted?
11. A large sheet cannot be declared today. Each cell is an entity in the view's JSON, at 110 to 140 bytes, and
    each junction is an entity and two relationships, about 350 bytes; a view is capped at 8 MiB. So a sheet of
    100,000 cells does not fit, and with a junction on every shared edge the cap is reached at about 8,000
    cells. In the lane's bench (invented data, square cells) the view of 10,000 cells and 9,900 junctions is
    6.9 MB; with all 19,800 junctions it works out at about 10.5 MB, over the cap. (The question first said
    "near 10,000 cells", and the lead answered it so; the bench's own file gives the lower figure.) Should the cap rise for a view, or should the entities
    and relationships of a sheet be declared compactly, as tables in arrays?

## The lead's answers

1 December 2026, on questions 1 to 5.

1. **One capability for a sheet of cells and for one body's surface:** yes, as proposed.
2. **A record over every species:** a quantity with one more named axis, of members, as a general addition to
   specification §10.1. A track for each species would swell a view's JSON towards its cap where a run has a
   thousand species; a named axis also serves several channels or sites. A quantity of one number stays as it is.
3. **A junction as an entity of its own:** yes, provided its two relationships say which end is which without
   doubt, so that a signed flux, a current or a difference of potential never loses its sign.
4. **When:** after Milestone 1 as decided, and earlier only if a producer of a tissue or of a sheet's mechanics
   needs it sooner.
5. **Missing from the table:** three things, now in it. Which way a junction runs, with the ends of its seam
   stated where the two it joins share no edge of the mesh. A bath held at its values against an outside node
   that fills and empties. Totals over the whole sheet as quantities on the sheet's own entity.

2 December 2026, on questions 6 to 11 (D458 in `docs/DECISIONS.md` on main).

6. **Every vertex on a face, and a static array as one chunk:** agreed. No count stands that the data read does
   not back, and one chunk is what the recorder writes for a surface and for a curve's material coordinates.
7. **One place in the mask for all of an entity's members:** agreed. An entity's members share its life and its
   samples. A mask for each member can be added later, if an experiment needs one.
8. **`directed` with its three words:** agreed as built: a quantity that does not say it has no direction, and
   the field is refused on a category and on a vector and kept on a number and on a quantity with members.
9. **A `segment` for a junction whose two ends share no edge:** agreed. Two different places in a frame, and no
   `position`.
10. **The capability wherever the field's key stands:** agreed, so that a reader of revision 1.6 never passes
    over a sign, a member or a seam.
11. **A large sheet:** the cap on a view's JSON stays at 8 MiB. The cells and junctions of a large sheet are to
    be declared compactly, as typed arrays for each epoch: the entities of the sheet's faces, each junction's two
    ends as a pair of rows, a seam's two places where it has one, and a quantity of junctions lying on the
    junctions' rows as a quantity on faces lies on the faces'. Declaring each entity in JSON stays for small
    sheets and for entities that differ from one another. This is for after Milestone 1 and does not hold it up.

**What the answers of 2 December change.** Nothing that is built: questions 6 to 10 are agreed as built. The
compact tables of answer 11 are a new part of this proposal. They are not designed in detail and not built. They
are designed when surfaces are promoted into the contract, or sooner if a producer has a sheet near 10,000
cells.

> 7 December 2026. Surfaces are promoted at revision 1.7 without the compact tables: a sheet's cells and junctions
> are declared one by one in the view, under its cap of 8 MiB. The compact form is designed in the lane's proposal
> for populations, which the lead agreed for a later revision.

> 9 December 2026. The compact tables are designed (`POPULATIONS.md`, "A large sheet", with the lead's answers 10
> and 11) and built, on the lane's branch of revision 2.0 and not promoted: as data in step 5's second half, drawn
> in the view's side of step 5 (`POPULATIONS.md`, "Built"). A sheet's cells are a population that a surface's epoch
> names for its faces, and its junctions a population that joins it, each end a column or one declared entity, with
> a seam where it has one: in the frame of the surface (agreed by the lead on 9 December 2026), with the origin its
> population states (`seam_origin`, step 6's second half). Declaring each in JSON stays for a small sheet.

## What the answers add

Proposed by the lane on 1 December 2026, and each point is put to the lead with the next reading (questions 7
to 11). It was built on the lane's branch, and is in revision 1.7 since: both validators, the reader, the recorder,
fixtures and their tests
("What that build settled", after the list), and the view ("How the view shows it", after that).

- **Members** (`quantity_members@1`). A quantity whose values are numbers may list `members`, each with an id
  and a label. Its values then have one more axis, last, named `member`: `[sample, entity, member]`, or over a
  curve's points or a surface's faces or vertices in the entity's place. The track lists its members once, and no
  array lists them again. Unit, role, origin and policy are one for all members. A mask, where there is one, has
  one place for each entity, as today: an entity's members are given or missing together. The view offers the
  quantity with a choice of member.
- **Junctions** (`junctions@1`). A junction is an entity with two relationships of kinds the contract holds:
  `junction_from`, from the junction to its first end, and `junction_to`, to its second. It has exactly one of
  each, over the same times, to two different entities. A quantity of a junction may say how it is signed
  (`directed`): `from_to` for a flow counted positive from the first end to the second, `to_minus_from` or
  `from_minus_to` for a difference between the two ends. A quantity that does not say has no direction.
- **A junction's seam.** Where its two ends are faces of one sheet that share an edge, the view draws the
  junction on that edge. Where they share none, the junction has a shape of kind `segment`: the two ends of a
  straight line, in a frame.
- **A flat sheet** says `flat: true` on its surface. Every vertex of every epoch then has one height in the
  surface's frame, which is held by reading the vertices.
- **A held bath and a finite node** need nothing new: the origin of a quantity is already `prescribed` or
  `simulated`, and the view says which.
- **Totals over the sheet** need nothing new: they are entity quantities on the entity the surface belongs to,
  whose instance kind is `context`.
- **How a sheet is drawn.** A flat sheet is to be drawn as a thin slab (`DECISIONS.md`, decision 12). The
  thickness is the picture's own, and the legend says so. A sheet that is not flat stays a skin.
- **What a reader of revision 1.6 makes of these.** Revision 1.6 passes over a field it does not know, and holds
  a relationship's kind to no list. So one rule covers all of them: a view that uses any (`members`, a
  relationship of kind `junction_from` or `junction_to`, `directed`, a `segment`) requires the capability, and is
  refused where it does not, as a view that gives `see_through` is.

**What that build settled** (2 December 2026).

- **Presence decides.** A view needs the capability wherever the field's key stands, whatever its value, as
  `see_through` does.
- **A junction's ends** are held under one new code, `junction.ends`: exactly one relationship of each kind, their
  intervals the same list, two different ends, neither the junction itself. (It was the 92nd code on the branch,
  which then had one for camera presets; revision 1.7 has 91.)
- **`directed`** is held to its three words, and to quantities all of whose entities are junctions.
- **A `segment`** gives two places that are not one place, and no `position`. Its entity need not be a junction.
- **A flat sheet** has one height across all its epochs and samples, as the same 64-bit number, a masked vertex
  left out.
- **Members** ride in the reader's typed reads as the numbers of one entity, as a vector's components do, so
  reading them costs nothing new. A wrong member list is said of the quantity, and its values are then not read.
- **Neither validator holds:** that a segment lies at its junction's ends; whether two ends share an edge; a
  junction's times against its ends' lifetimes; two junctions between one pair; that one member id means the
  same on two tracks.

**How the view shows it** (2 December 2026).

- **A flat sheet** is a slab: each cell a prism with its top at the recorded vertices and a thickness of an
  eighth of the cells' size, the same for the whole sheet and every epoch, with walls on the sheet's rim. The
  legend says the thickness is the picture's own. A sheet that does not say it is flat, and one body's surface,
  stay skins. At 100,000 cells the slab costs about what the skin does to place, and draws twice the triangles.
- **A junction** between two cells that share an edge is a band on that edge, which can be pressed. One with a
  `segment` is the straight line it states. One with an end that has no shape is listed and not drawn.
- **A junction's sign.** A quantity that says `directed` is coloured on a scale centred on zero, and an arrow of
  one size on each junction shows the way it counts positive. The arrow does not change with the value. It is a
  small flat dart on the band's top and under its bottom, a ninth of a cell long, so that the band's colour is
  read first and the dart from either side of the sheet. A junction's panel names its two ends and says in words
  what a positive value means.
- **`directed` is refused on a category and on a vector,** where a sign along the junction has no one meaning; it
  is kept on a quantity with members.
- **Members.** "Colour by" offers such a quantity with a choice of member by its label; the scale is the chosen
  member's alone. The card, a part's panel and the chart name members, and a long list is cut with a way to see
  it all.
- **A sheet's totals** stand on the card under the sheet's own name. **A bath and a node,** which no shape
  draws, are in the list of parts, and their panels say of each value whether the run's setup holds it or the
  model worked it out.
- **The list of parts** of a large sheet shows a run's first 300 parts, and typing a name or an id searches all
  of them. On a package of 10,000 cells and 9,900 junctions, opening the list took about 5 s before and takes
  about 30 ms now (one bench, on synthetic data).
- **The legend's notes** are short lines, the ones that keep the picture honest first. Past five, the first
  four show and the rest open on a press.

## As built on the lane's branch

1 December 2026. The contract's side was built on a local branch that sat on the engine draft (which landed on
main on 2 December 2026): the names, both
validators, the reader, the packager, two fixtures (a sheet of cells in which one divides, and one body's surface
with values on it, at rest and moving) and their tests. Then the view drew a surface and the recorder
wrote one ("The view and the recorder", below). The contract's prose was not changed then: revision 1.7 has it.
What the build settled beyond the text above:

- **An epoch of a surface gives** `vertex_count` (at least 3), `face_count` (at least 1), and `arrays` with
  `face_offsets` and `face_vertices` (unsigned 32-bit: face *f*'s vertices are `face_vertices` from
  `face_offsets[f]` up to `face_offsets[f + 1]`), and, where the surface does not move, `vertices` (64-bit, three
  numbers for each vertex). It may list `vertex_ids` and `face_ids`, and `face_entity_ids` where its faces are
  entities.
- **An entry names its epoch as `topology_epoch`,** the field a curve's entry uses. One idea has one name.
- **What joins what is held by reading it:** the offsets start at 0, give each face at least three vertices and
  end at the length of `face_vertices`; every index is a vertex of the epoch; no face names a vertex twice.
- **Every vertex is on a face.** This rule is new. With it no reader ever sizes anything by a number a package
  only declares: a count is always backed by data that was read.
- **A static array is one chunk.** The packager never writes one in more. This holds for a surface's arrays and,
  newly, for a curve's material coordinates.
- **A count that is whole by value is that integer** (`24.0` is 24), as revision 1.6 says of every whole number.
- **Vertices are given exactly one way in each epoch:** a static array, or the entries of one track of kind
  `surface` that name the epoch.
- **Face entities** are declared, each once, and each alive throughout the epoch.
- **A face's id keeps its meaning from one epoch to the next.** Within one surface, a face id that stands in two
  epochs names the same entity in both, held where both epochs list their face ids and their faces' entities.
  The fixture's dividing sheet now gives the two daughters ids no earlier epoch used.
- **The face and vertex axes of a track's arrays are not mapped to ids:** the epoch lists them.
- **A shape of kind `surface`** names its domain, and is of the domain's entity in the domain's frame.
- **Three codes are new:** `surface.faces`, `surface.vertices` and `surface.entities`, 90 in all.
- **A quantity on faces or vertices** may be a number, a vector or a category, with a mask, as on a curve's
  points.

**Neither validator holds:** which way round a face's vertices go (a viewer draws both sides); that a face is
flat, convex, or does not cross itself; that faces share edges consistently; that a sheet's faces do not overlap;
that equal ids in two epochs mean the same vertex, or the same face where an epoch lists no face ids or no
entities for its faces;
that a change of epoch has an event; that a face's entity is related to the surface's owner. (When this was first
built nothing held a sheet to one height either. A surface that says `flat` is held to it since 2 December: "What
that build settled", above.)

**How it reads.** The reader gives a surface at a time as typed arrays (`run.surface`), and a quantity's values on
its faces or vertices the same way (`run.onSurface`). Measured once, on a loaded machine: on a saved sample a call
took a few microseconds from 6 faces to 100,000, and between two samples one to two milliseconds at 100,000, as
one pass over the values into a buffer made once. What joins what is checked once for each epoch, when it is
first read.

**How it is held.** A kind of domain is one class in each validator and one in the reader, behind a shared parent,
with one line in a registry each. The mutation test covers both fixtures, and has a pass of its own over whole
numbers (each written with a fraction part, and each made very large), because the first build crashed on those
and no test had tried them.

**The view and the recorder** (1 December 2026, later).

- **The view draws a surface:** each face flat between its recorded vertices, cut into triangles for drawing only
  and once for each epoch, both sides drawn. A sheet's faces have their seams drawn as thin lines, which are the
  picture's own. Nothing is blended across a change of epoch. A sheet is flat: no thickness is drawn.
- **Colour by value:** a value on faces colours each face; a number on vertices blends across a face, and a
  category on vertices does not; an entity's value colours its face of a sheet. An element with no value is drawn
  in the look of no value, never in a colour of the scale.
- **A press picks a face.** Where the face is an entity it is chosen as any entity is. Otherwise its panel gives
  its epoch, its place among the epoch's faces, and each value on it and at its corners. A face has no one
  recorded place, so nothing is measured from it.
- **Cost,** measured once on a loaded machine with 100,000 faces: a frame at rest takes under a millisecond to
  place, a moving surface 9 to 10 ms, and colouring by a face's value about 12 ms more. An epoch's drawing is
  built once, in 0.1 to 0.3 s.
- **The recorder writes** a domain's epochs with their arrays, and the tracks on a curve's points and a surface's
  faces and vertices, one array for each epoch. The producer makes the cut where an epoch ends and states which
  row its run saved there; the recorder refuses and names the time where either is missing, and never records a
  padded row as data.

## Not in this proposal

Values inside a volume, a field on a grid, a network of tubes with its junctions, and a tube whose radius follows
a recorded value. Each is a later capability of its own (specification §4.2).

## Promoted at revision 1.7

7 December 2026. The lead ruled that what the lane built is promoted as revision 1.7 of the contract, with
recorder 0.3.0. It is on main since 8 December 2026 (D484 in `docs/DECISIONS.md` on main:
merge `076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`). From this file that is:

| What | Its capability | New in the contract's text |
| --- | --- | --- |
| A surface of polygons in topology epochs, its vertices static or sampled; its faces entities where it says so; flat where it says so | `sheet_geometry@1`, which revision 1.6 reserved | A domain, a track and a shape of the kind `surface`; the codes `surface.faces`, `surface.vertices` and `surface.entities` |
| Quantities on a surface's faces or vertices | `surface_quantity@1` | The associations `face` and `vertex` |
| A quantity's members | `quantity_members@1` | `members` on a quantity, and one more axis of its values, `member` |
| Junctions | `junctions@1` | Two kinds of relationship that are held, `junction_from` and `junction_to`; `directed` on a quantity; a shape of the kind `segment`; the code `junction.ends` |

Four codes are new, 91 in all. The view's JSON keeps its cap of 8 MiB, and a large sheet waits for the compact
form (answer 11). (Built since as data, on the lane's branch of revision 2.0 and not promoted: `POPULATIONS.md`, "A large
sheet" and "Built", 9 December 2026. A sheet's cells are a population that a surface's epoch names for its faces, and
its junctions a population that joins it; declaring each in JSON stays for a small sheet.)

**What revision 1.7 holds that revision 1.6 passed over.** Revision 1.7 adds to revision 1.6, and a package that
revision 1.6 read is read as it was, with these exceptions, each as the lead agreed it:

- **The capability wherever the key stands** (answer 10). Revision 1.6 passed over a field it did not know and held
  a relationship's kind to no list. A view that gives `members` or `directed` on a quantity, or a relationship of
  the kind `junction_from` or `junction_to`, now requires its capability and is refused where it does not
  (`capability.undeclared`); with the capability it is held to this file's rules. A shape's `see_through` is the
  same (`SHAPES.md`).
- **A static array is one chunk** (answer 6). This binds a curve's material coordinates, which revision 1.6 has: a
  source package that gave them in two chunks passed revision 1.6 and is refused now (`track.array`).

The recorder never wrote such a package unasked. Version 0.2.0 refuses each of those names and writes every array
in one chunk. Version 0.1.0 wrote no curve and passed a declared field through; the package it wrote of Milestone
0's run has none of the names.
