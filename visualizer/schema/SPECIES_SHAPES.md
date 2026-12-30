# Species shapes: the kinds, their parameters and the parts of a cell

Status: **companion to `SPECIES.md`, 14 November 2026.** `SPECIES.md` fixes what a species
file holds. This note fixes what the viewer can build from it: the kinds of shape, what
each takes, and the parts a cell may hold. The user: "the cell chapes, organ shape and
body shape must bve configurable as well based on our different species as we add them".

The viewer holds no drawing that belongs to one species. Every cell, sheet, organ and
body is built from the parameters below. A kind, a parameter or a part that is not in
this note is a warning when the scene is built, so a strict build fails.

All sizes are in micrometres. Angles are in radians.

## A cell: `levels[cell].shape`

| Kind | Takes | What is drawn |
| --- | --- | --- |
| `sphere` | `across_um` | A round cell |
| `capsule` | `length_um`, `across_um`; `tip_um`, optional, the width of its narrow end | A rod with round ends, lying on its side. With `tip_um` it narrows evenly from its full width at one end to that width at the other, round all along: a club |
| `prism` | `sides` (3 to 12); `across_um` between opposite sides, or `radius_um` from the centre to a corner; `height_um`; `corner_um`, how round the upright edges are; `edge_um`, how round the edges of the outer face and the base are | A flat-sided cell, as one packed in a layer |

`corner_um` and `edge_um` may be left out; the viewer then rounds the edges a little.

A cell that keeps its width and then narrows into a short tip of its own length (a flask)
is not a kind yet: `tip_um` narrows the whole cell, so such a cell is given as a plain
`capsule` and its note says what the shape cannot show.

The viewer opens every cell with one flat cut and lays its contents out on the cut face.
Where the cut lies, how parts are spread and the "Schematic" enlargement are the viewer's
own, the same for every species. Every cell is drawn in both size modes. To scale, each
part is worked out in nanometres from the cell's own size and drawn as a shape where it
covers two pixels or more at the cell's stop on a wide screen, and as dots where it covers
less: in a cell 20 µm across every molecule is a dot, and in a bacterium its membranes,
membrane proteins and ribosomes are shapes and its ions and small molecules dots. Where the
file gives an `envelope` or `proteins`, the cell drawn to scale takes them; the crowd of
proteins and the free chromosome are then drawn only in a slab 10 nm deep under the cut, as
an electron tomogram shows a cell, at the density the file's numbers give. For such a cell
the view's card says in one short line what the mode shown draws, and the cell's own panel
("One cell", under "As drawn") says it in full for both modes, with the numbers and their
sources.

A cell of a species that has a tissue level is drawn as one cell of a layer, with its
neighbours round it, side against side (four for a four-sided `prism`, six for any other
cell), and a thin plate under the layer, as scenery. A cell of a species without one
stands alone.

The `molecules` level is the same for every species: a stretch of the cell's membrane,
seen close, with a channel in it. Where a species marks ion channels `absent`, the
close-up shows a pump, and says in the species' words that no channel has a place there.

## What a cell holds: `cell.parts`

| Part | Value | Drawn as |
| --- | --- | --- |
| `membranes` | 1 or 2 | The cell membrane; a second one is an outer shell, as scenery |
| `wall` | true or false | A wall outside the membrane, as scenery. In a cell with two membranes the wall lies between them, and the second membrane is the outermost shell. Each shell stands at one distance outside the cell membrane all round, at a rod's ends as along its sides |
| `nucleus` | true or false | A nucleus with its double envelope, its pores, a nucleolus and chromatin. It is a part of the map (planned; the user, 16 November 2026, `docs/CELL_STRUCTURES.md`) |
| `organelles` | a list from `er`, `golgi`, `mitochondria`, `chloroplasts`, `vacuole` | The organelles the cell holds. The first three are an animal cell's: left out, a cell with a nucleus has those three and a cell without one has none. `chloroplasts` and `vacuole` (one large central vacuole) are a plant cell's, and are named only where the file lists them. Both are scenery: a chloroplast is a lens against the inside of the membrane; the vacuole takes the cell's own shape and presses the other parts to the side. The vacuole is neutral glass. A chloroplast is green, as it is in life, where the cell is coloured by kind (the user, 16 November 2026: the one piece of scenery with a colour of its own), and neutral where colour shows status, since green there says "qualified" |
| `organelle_sizes` | keyed by organelle: `count`, `volume_fl`, `across_um`, `share`, `sources` | How many of an organelle the cell holds and how large each is, or what share of the cell's volume it fills (above 0, at most 1). Each a number or a range of two, with the keys of its sources; each number is also a fact of the species' card. `chloroplasts` are drawn from `count` and `across_um`, and the picture says how many of how many; the `vacuole` from `share`, in both size modes |
| `shelf` | a list of ids | What stands on the Machines view's shelf by this list alone, which the Cell view does not read: organelles the Cell view does not draw, and since 23 December 2026 a bacterium's cell structures. Each is drawn at a size its species' file gives as a fact, or that the catalogue's overlay or its held sizes hold (schema/MACHINE_CATALOGUE.md, "Organelles"). Since 20 November 2026 |
| `wall_nm` | a thickness in nanometres, or a range of two | How thick the wall is, for a cell with a wall. To scale the wall stands that far outside the cell membrane, all round; in the schematic picture it is enlarged |
| `envelope` | `membrane_nm`, `wall_nm`, `outer_nm`, `between_nm`, `wall_to_outer_nm`, each a number or a range of two; `sources`; `read` (`source` and `where`) | The envelope's widths, for the cell drawn to scale: the cell membrane's thickness, the wall's and the outer membrane's, the distance between the two membranes and from the wall to the outer membrane, each taken between the facing surfaces (from the outer face of the one to the inner face of the other). Where a paper does not say between which faces it measured, that reading is the viewer's, and the species' fact says so. A wall and an outer membrane are given only to a cell that has them. Where a number is an open paper's alone (D186), `read` says where in it the number stands. Each number is also a fact of the species' card. A cell without one is drawn with a textbook membrane 4.5 nm thick, the picture's choice |
| `proteins` | `count`, a number; `membrane`, how many of them stand in or on the membrane, optional; `membrane_from`, how that share was found; `sources` | How many protein molecules the cell holds, for its crowd drawn to scale: in the slab under the cut, the share of the count that the slab's share of the cell's volume holds, and of the membrane's share what the slab's ring of membrane holds. Each mark is neutral scenery, about 5 nm across (the picture's choice), and cannot be chosen. A cell without it draws no crowd, and its card says so. With `kinds`, optional, the marks give way to the cell's own proteins (below). A cell of two membranes also gives `outer`, how many stand in the outer one, on its inner face or outside it. `counted_in`, optional and with `kinds` alone, is the cell the copies stand for where that is another than the one drawn: `strain`, `medium`, `when`, `volume_um3`, `length_um`, `across_um`, `growth_per_hour`, `sources`; the slab then holds what a slab of its size holds of that cell. `totals`, optional, is what other studies count in a cell of this species, as one `source` sets them side by side: `studies`, how many, `least` and `most`, and `this`, whether the count above is `the most`, `the least` or `between` |
| `chromosome_kbp` | a length in thousands of base pairs | A chromosome lying free in the cell. Only for a cell without a nucleus. To scale it is a fine line, 0.34 nm a base pair (a textbook figure), drawn in the slab under the cut: the share of its length that the slab's share of the cell's volume holds |
| `ribosomes` | a count | Ribosomes, a part of the map (planned; the user, 16 November 2026). Where the count is given, the share of it that lies in the part of the cell kept below the picture's cut is drawn (300 of 500, say), and the panel says how many of how many; in a cell drawn to scale whose file names its proteins by kind, only those that the slab under the cut touches; where none is given, the number drawn is the picture's choice and the panel says so. Every cell has them |
| `ribosome` | `large` and `small`, each `{across_nm, centre_nm, axes}`; `across_nm`, `farthest_nm`, `between_nm`; `of`, `entry`, `beside` (a second entry's sizes), `measured`, `sources`; `note` | A ribosome's measured shape, for a cell whose ribosomes are drawn as shapes (a bacterium): each subunit the ellipsoid of the same spread as its polymer atoms (half-widths the square root of five times the atoms' variance along its own axes), its centre and axes in the particle's own frame (y from the large subunit's centre to the small one's); the whole and its farthest atoms beside it. Every value is the viewer's own measure from a PDB entry's coordinates by `tools/measure_particle.py` (kept in `data/measures/`), never a value of the database, and `measured` says so; `of` names whose ribosome it is, and a `note` says why a species draws another's. To scale it is drawn at its own size; in the schematic picture at the factor the layout states (`RIBOSOME_RULES`: by default the membrane proteins' own, with fewer drawn). Without it a ribosome is about 20 nm across, the picture's choice |
| `appendages` | a list, as `SPECIES.md` sets out | Threads and hairs that stand out from the cell (a flagellum, a pilus), as scenery; each may name the machine at its foot. A piece of scenery that the species' file describes can be chosen: its panel says that it is scenery and gives the file's numbers with their sources |

### The cell's proteins by kind: `cell.parts.proteins.kinds`

A species whose sources estimate how many copies of each protein its cell holds may give
them (the user, 24 December 2026). The cell drawn to scale is then filled, in the slab 10 nm
deep under the cut, with those kinds in place of the crowd's grey marks: each kind as many
as its copies put there, sized from its length, coloured by its job, with a key and a name
under the pointer. Any species whose file has them gets this picture; nothing in the viewer
names one. A species' build tool makes them from its tables; they are never typed by hand.

| Key | Value |
| --- | --- |
| `jobs` | A list of `{id, label}`, in the key's order: up to five, which take the five job colours in turn, and one with the id `other`, which is drawn pale. Each is the job of some row |
| `columns` | `name`, `copies`, `length`, `job`, `side`: what each item of a row is |
| `rows` | One row for each kind that is drawn, one to a line: its name; its copies in one cell, a number above zero; its length in residues; the id of its job; its side of the cell membrane, `outside`, `in`, `inside` or `not known` (the shelves' words, `SPECIES_PROTEINS.md`); in a cell of two membranes `in` is the inner one, and `between`, `on outer` (the outer one's inner face), `outer` (in it) and `outside` lie beyond it. A kind whose side is not known is placed inside, and the panel says so |
| `of` | How many kinds the species' table has |
| `no_estimate` | How many of them have no estimate: they are not drawn, and the page says how many |
| `ribosomal` | Optional, for a cell with a count of `ribosomes`: the ribosome's own proteins, which the ribosomes drawn hold and which are therefore not among the rows. `kinds`, how many; `estimated`, how many of them have an estimate; `copies`, those estimates together, and `median`; `counted`, the ribosomes that were counted, one number for each way of counting, and `counted_in`, in what; `sources`. The page sets the two beside each other, since they need not agree. Or, in place of `counted` and `counted_in`, `drawn`, which is `median`: the slab then holds as many ribosomes as the median says, for a cell whose count of `ribosomes` was made in another culture than its proteins' |
| `compared` | Optional: other studies' numbers beside these. A list of `source`, `who`, `cells` (how those were grown), `proteins` (how many both give), `median_fold` and `nine_in_ten_fold` (how many times the two shares differ, at the middle and for nine in ten), `r` (of their logarithms). The panel says them |
| `together` | Optional: the machines whose chains stand together as a published structure has them, where the slab holds more than 6,000 proteins. A list of `id`, `label`, `plural`, `piece` (what of the machine it is), `entry` (the Protein Data Bank's), `copies` (as many machines in one cell as the scarcest of its chains makes up), `chains` (each `[name, x, y, z]`: a name of `rows`, and the middle that the viewer's own measure of the entry gives that chain, in nanometres), `sources`; for one in the outer membrane also `up`, the direction out of the membrane in the same frame. The copies its chains take are not placed singly as well |
| `nucleoid` | Optional, for a cell with a free chromosome: which side of the chromosome's region they keep to, as its `sources` saw it. `outside` may name `ribosomes`, `inside` the ids of `together` |
| `sources` | Keys of the species' sources that the copies are from |

The reader refuses a file in which a row is short, has no name, has copies or a length that
is not above zero, a job that is not listed or a side that the cell does not have; in which
the rows, the ribosome's estimated kinds and those with no estimate do not add up to `of`;
or in which the copies differ from `count`, those in or on the membrane from `membrane`, or
those in, on or outside an outer membrane from `outer`, by more than one in a hundred (a table's copies are rounded).

A protein is drawn as a plain globule of the volume its length gives: 110 Da a residue and
1.21 Å³ a dalton, textbook figures. It stands alone, turned and placed by chance, but for the
machines of `together`; neither its own shape nor what it binds to is drawn. An estimate is of an average cell, and which
proteins stand in this slab is one draw in proportion to the copies. Every kind keeps to its own
side: those in the membrane or on its outer face stand in the slab's ring of membrane. None
meets another or a ribosome, and every graphics level draws the same proteins in the same
places (`src/lenses/parts/proteins.js`). Where the slab holds more than 6,000 of them
(E. coli's holds some 64,000), each is a plain ball, all of them drawn as one thing
(`proteins_many.js`, `proteins_crowd.js`): one ball is one protein, and none stands for
others. The chains of a machine that `together` names stand at the middles a published structure
gives them, first of all and as whole machines, whose middles lie in the slab; the balls of one
machine may overlap, for its chains are long. Where `nucleoid` says so, the ribosomes keep outside
the region that the chromosome fills, and are the denser beyond it, and the machines it names
inside. Those that find no room, standing singly, are left out and counted in the panel.

Colour says one thing at a time. The jobs are coloured while the cell wears its biology colours
at rest; under "Colour: Status", and while a flux, a run or a machine's closer view shows, the
proteins are one plain grey and the key is gone, since no status is claimed for any protein.

A capability is drawn where its structure is. Marked `absent` in `cell.capabilities`, it
is not drawn and the species' card lists it with its `why`. A present capability flagged
`left_out` in the species' file (`SPECIES.md`) is not drawn either, in both size modes, and
the species' card lists it under "Left out of the picture for now" with its reason. A capability that is present
but whose structure the cell does not hold (calcium stores without `er`, say) cannot be
drawn; the build remarks on it.

## A tissue: `levels[tissue].shape`

| Kind | Takes | What is drawn |
| --- | --- | --- |
| `cell sheet` | `rings`, how many rings of cells lie round the middle one (6 gives 127 cells packed in sixes, or 13 by 13 packed in squares); `beyond`, optional, a list of `[ring, strength]`: the layer goes on as plain cells that fade with distance, out to one ring past the farthest one named | A single layer of the species' own cells, packed side against side, each as wide and as tall as the cell, with uneven outlines (the picture's choice) and, seen in them, the nucleus and the organelles the species' cell holds, fewer and simpler |

The sheet stands for the one Cells simulates. It is packed as the cell's sides ask, so
that its cells stand side against side: in squares for a four-sided cell, in sixes for
any other. The sheets Cells has run are joined in sixes; where a sheet is drawn in
squares, that packing is the picture's choice, and the level's note says so.

## An organ or a body: `levels[organ].shape`, `levels[organism].shape`

Both are of the one kind `outline`: lines drawn from a shape file, as a placeholder for
a scale nothing simulates.

```json
{"kind": "outline", "ref": "planarian", "parts": ["nervous system"], "context": ["body"]}
```

| Field | Meaning |
| --- | --- |
| `ref` | The shape file `data/species/shapes/<ref>.json` |
| `parts` | The names or groups of the file's parts that are this level's own. Left out: all of them |
| `context` | Parts drawn faintly round them, to show where the level lies. Left out: none |

### The shape file

```json
{
  "format": "cells.visualizer.outline@1",
  "note": "What the outline is and what its sizes rest on.",
  "tissue_on": {"at_um": [790, 147.2, 0], "clearance_um": 3},
  "parts": [
    {"name": "body", "kind": "loft", "stations": [[0, 0, 0, 0, 0]], "strength": 0.5, "edge": 1, "fill": 0.07, "pick": 20}
  ]
}
```

- **The frame.** Points are `[x, y, z]`: x runs along the body from its front, y is up, z
  is across. `tissue_on.at_um` is the point of the body's surface on which the species'
  sheet of cells lies, and `clearance_um` the gap left under the sheet. The scales are
  nested there: zooming out from the sheet leads into the organ and then the body.
  Left and right are the animal's own: its left is at +z when it stands on its feet or lies
  on its belly, and at -z when it lies on its back.
- **`parts`** are drawn in the order given. Each has a `name`, may share a `group` with
  others, and has a `kind`:

| Kind | Takes | What is drawn |
| --- | --- | --- |
| `loft` | `stations`, each `[x, y, z, half_width, half_height]` along the part's middle line, with an optional sixth number (a thin flap that widens the edge) or a seventh and eighth (the direction across the part, where its middle line bends) | A body of oval section: its outline seen from above (`edge`), rings round it (`rings`), lines along it (`lines`, as turns round the section in units of π), and a faint fill (`fill`) |
| `lines` | `paths`, each `{"points": [[x, y, z]], "closed": false}` | Lines |
| `discs` | `at`, a list of points; `radius_um` | Small filled discs lying flat |

- **Strengths** run from 0 to 1: `strength` for a part's lines, `edge` for a loft's
  outline, `fill` for its fill, and `alone` for the part's lines at a level that names
  it among its own parts. A loft whose `strength`, `edge` and `alone` are 0 is not seen, only
  pressed (`pick`): the human's heart is drawn in lines, which cannot be pressed, and has one.
  `context` is `{"edge", "fill"}`: the strengths used when the
  part is another level's surroundings. Only a loft can be a level's surroundings.
- **A loft's middle line** may bend and rise: where a station gives no direction across
  the part, it is level and at right angles to the way the line runs there. So a limb or
  a vessel is a loft along its own path.
- **`rings`** is `{"from": 0.04, "to": 0.97, "step": 0.04, "points": 28}` in fractions of
  the part's length, or `{"every": 8, "first": 4, "points": 18}` in stations.
- **`pick`** is the number of sides of the unseen skin that makes the part clickable.

## How a level is framed (all optional)

A level of a species file may also give:

| Field | Meaning |
| --- | --- |
| `notes` | Sentences written beside the drawing: a list of strings, or of `{"text", "short", "at_um", "lift", "roomy"}`. `short` is the form on a narrow screen; `roomy` marks a note that is left out there. `at_um` is where they would stand, from the level's centre: they stand as near it as they can clear of the drawing and of the page's cards, one under the other (`lift` is no longer read) |
| `centre_um` | The middle of the level in the shape file's frame. Left out: the middle of its own parts |
| `view` | `{"frame_um": [width, height], "toward_um": [x, y, z], "azimuth", "polar"}`: the stretch the camera frames, where it looks from the centre, and from which side |
| `label_um` | Where the level's name is written, from its centre |
| `sheet_mark` | `{"note", "roomy"}`: the words beside the ring that marks the sheet at this level. They find their own place, with a line to the ring (`note_at_um` and `band` are no longer read) |
| `fade_in_um`, `fade_out_um` | The camera distances between which the level appears and gives way |
| `kept` | The cell level only: `{"celsius": 20}`, how warm the cell drawn is taken to be, which is the picture's choice. The paces of what is loose in the picture follow from it, by figures measured in animals' cells (`src/lenses/cell_living.js`). Left out, nothing goes about in the species' cell, for its paces are not known: a bacterium's, say |

Left out, each is worked out from the sizes of the shapes, so a species needs only its
shapes to be drawn: the camera frames the level's own parts, and one level gives way to
the next between their two stops. `sheet_mark` is the exception: no ring is drawn unless
the level asks for one.

The sheet's ring is to scale where the sheet can be seen, ten pixels across or more. Beside a
body thousands of times its size it could not be, so the ring is then drawn large enough to
find, and the note beside it must say that it is not to scale. In a window so large or so small
that the note does not hold for the ring as drawn, the page writes plain words of its own
(`ringSays`, `src/lenses/body_stops.js`).

A shape file that has a file of forms of the same name beside it, `data/species/bodies/<name>.json`,
is drawn as a figure with surfaces where a page carries its ready-made shapes
(`docs/FLUX_AND_LOOK.md`, section 13), and as the outline everywhere else. What is written beside a
figure stands in `data/species/bodies/words.mjs`.

## What follows from a species without code

- The species switch lists every species, in their `order`; the page opens on the one
  that says `default`. The switch stands in the bar while the bar holds it with any
  species' statement beside it, and at the head of the view's card otherwise.
- Beside the switch stands what Cells models of the species, in the words of its
  `modelled.state`; pressing it opens all the species file says. Under the picture of a
  species whose state is `proposed`, the page says that nothing of it is in the engine.
- The scale rail has a stop for each level the species lists, under the level's `label`.
  A species with no level beyond its cell shows its `no_further_levels` sentence under
  the rail and where those levels would be, and zooming out ends at its cell.
- A capability marked `absent` is not drawn, cannot be chosen and is not in the list of
  parts; the species' own panel lists it with its `why`. One that the species' file flags
  `left_out` is treated the same way, and its panel lists it as left out for now, with
  since when, its reason and its `note`. A capability of a level the
  species lacks is listed there with `no_further_levels` as its reason.
- A species whose atlas found nothing for most of the units is shown quietly in the
  protein atlas: those units are drawn faint, with no ring beside each.

## Adding a species

1. `data/species/<id>.json`, as `SPECIES.md` sets out: its levels with a shape each, the
   parts of its cell, and the capabilities that have no place in it.
2. For an organ or a body, `data/species/shapes/<name>.json`.
3. Optionally its side of the protein atlas, `data/proteins/atlases/<id>.json`
   (`SPECIES_ATLAS.md`). Without one the atlas shows the units and says the species has
   no atlas yet.

Then `python3 tools/extract_architecture.py --strict`. No code changes.
