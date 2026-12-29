# A machine's shape: `cells.visualizer.machine-shape@1`

A machine measured from a Protein Data Bank entry is drawn as ellipsoids at three levels
(Outline, Parts, Subunits), from the viewer's own measure (`tools/measure_particle.py`, kept in
`data/catalogue/measures/`). On 17 November 2026 the user agreed to a fourth, finer level,
**Shape**: a smooth, low-resolution surface for each chain, worked out by the viewer from the
same coordinates; a machine whose chains are too many to tell apart (a ribosome) is drawn as one
solid for each of its parts, the parts meeting at a shared face. This contract says what a shape
file holds, where it lives and is published, how its surfaces map to the parts and chains the
catalogue already names, what the page must say of it, and how a view draws it. A shape is an
illustration: no atom and no ribbon is drawn, and nothing of an entry is copied into the tree but
numbers the viewer worked out itself.

## Where the files are

- One file a measure, never one a chain: `data/catalogue/shapes/<name>.json`, committed, with the
  same name as the measure it is drawn in. That is a file in `data/catalogue/measures/` (for
  example `human.complex-i.json`, or `animals.ribosome.json`, which every animal species' ribosome
  draws); E. coli's ribosome's one record is the species files', `data/measures/ecoli.ribosome.json`.
  Each file is at most 250,000 bytes (the budget below), far under the 1 MB the user set for
  checked-in data.
- A shape file for every machine and unit the catalogue measures (22 since 19 November 2026, with the vault's; 21 since 18 November 2026; the
  list is under "How each file is made"). A unit of the law inventory (the sodium pump, SERCA)
  draws its measure's shape as a machine does.
- Named by its path, **`shapes/<species>.<machine>.json`**, which the catalogue gives (`size.surface.file`).
  Until 13 December 2026 each was published beside the page at that path, one published file a
  machine; with the bench's 104 shapes the page's files came to 552, past the 511 one version of an
  artifact holds (`tools/stage_publish.py`; 497 before them).
- **Published in packs** since then (`tools/lib/build_page.mjs`, `shapePacks`). The files stay one a
  measure in the tree, each its tool's, byte for byte; the export gathers them into packs (format
  `cells.visualizer.machine-shapes@1`:
  `{"format": …, "shapes": {"shapes/<name>.json": <that file as it is>, …}}`). The page carries the map
  from a shape's path to its pack (`catalogue.shape_packs`), and a view asks for the pack, once for all
  its machines, the first time one of them is drawn at Shape (`loadShape`, `pack`); a pack that does not
  hold the machine gives it no shape, and one that cannot be read is said so. The export writes the packs
  beside the page (`<page's name>.shapes/`), the local server answers them and no shape file one a
  machine, and a page for the disk carries the packs.
  - **Which shape stands in which pack is written down**, in `data/catalogue/shape_packs.json`
    (`cells.visualizer.shape_packing@1`): each pack's `path`, its `bytes` as published and its `shapes` in
    order. Until 29 December 2026 the export worked it out (one source and one group of the bench to a pack,
    cut under 400,000 bytes), and a new shape changed packs that had been published. A published pack is
    kept for a year by whoever fetched it, so its name, shapes and order stay as they are.
  - **A new shape** has no pack until it is given a place there: the export refuses it by name. A pack of
    its own costs a file, and there is room for none: with all runs the page and its files are 511 of the
    511 one version of an artifact holds (`tests/parts_together.test.mjs` counts them). In a standing pack
    it costs whoever holds that pack one more fetch.
  - **What they weigh.** 159 shapes in 61 packs. The 58 of the first 131 shapes hold one source and one
    group of the bench each, under 400,000 bytes. The 28 of 29 December 2026 are in three, cut by the
    benches that show them: `pack-bacteria` (3 shapes, 507,582 bytes; 133 KB as brotli serves it),
    `pack-human-planarian-fruitfly` (14; 1,452,072; 362 KB) and `pack-mouse-thalecress` (11 that only the
    mouse's or only the thale cress's bench shows; 1,332,178; 331 KB). Of all ways to cut them in three, this
    one brings the least of what other benches show. No pack may reach 1,500,000 bytes.
- A machine with no shape file is left as it is: the view offers its three ellipsoid levels and
  no Shape level.
- A repeat along an axis (`size.shape: "repeat"`, `schema/MACHINE_CATALOGUE.md`: the microtubule and the actin filament, 16
  December 2026) has no shape file and no Shape level: its units are drawn as ellipsoids by its measured screw.
- A ring with an opening (`size.shape: "ring"`, `schema/MACHINE_CATALOGUE.md`: the nuclear pore, 16 December 2026) has no
  shape file and no Shape level: it is drawn from its measure's three numbers alone, and one spoke of its model holds some
  617,000 atoms.

- **The protein atlas's units** (26 December 2026) are in one file of their own, `data/proteins/shapes/units.json`, by
  `tools/shape_units.py`, published as `proteins/units/shapes.json` and fetched the first time the units' picture is
  opened. Its format is `cells.visualizer.unit-shapes@1`: each shape in it is a `machine-shape@1` in its membrane's
  frame, y the way out of the cell and 0 the membrane's middle, with `stands` saying how it was stood (`by`,
  `lean_deg`), its `reach` in nm, the `other` membrane of a junction, and where UniProt's outside, crossing and inside
  residues lie (`told`).

## What a file holds

```json
{
 "format": "cells.visualizer.machine-shape@1",
 "tool": "tools/shape_particle.py",
 "definition": "each chain as the closed surface that holds its own volume (0.135 nm³ for each amino acid, 0.32 nm³ for each nucleotide) in a cloud where each residue is spread as a Gaussian 1 nm wide, on a grid 1 nm apart; of a surface in pieces, its largest and every piece of at least 5% of its volume are kept, smaller ones dropped (listed under dropped)",
 "illustration": "The viewer's own surface of the entry's coordinates, an illustration: ...",
 "parameters": {"width_nm": 1.0, "grid_nm": 1.0, "reach_widths": 3.0, "volume_nm3": {"protein": 0.135, "nucleic": 0.32}, "stands_for": {"protein": ["CA"], "nucleic": ["P", "C4'"]}, "by": "chains", "piece_share": 0.05},
 "entry": "6OQR", "title": "...", "method": "ELECTRON MICROSCOPY", "resolution_A": "3.1",
 "left_out": [],
 "frame": "the measuring tool's frame: origin at the centre of the whole's atoms; y from the part ring's centre to the part head's; ...",
 "unit_nm": 0.01,
 "counts": {"meshes": 22, "vertices": 4718, "triangles": 9348},
 "dropped": [],
 "meshes": [
  {"id": "chain-W", "chain": "W", "entity": "1", "description": "ATP synthase subunit delta", "part": "peripheral-stalk", "kind": "protein", "residues": 173, "vertices": [-297, 897, -143, ...], "triangles": [...]}
 ]
}
```

A machine drawn by its parts (the ribosome, `--ribosome`) holds one solid a part, and its two tones
beside the meshes:

```json
{
 "definition": "each part as one solid: the closed surface that holds its residues' own volume (...), protein and nucleic acid together, in a cloud where each residue is spread as a Gaussian 1.6 nm wide weighted by its volume, on a grid 1.6 nm apart; ...; for two tones, that solid divided where the nucleic acid's share of the cloud is the greater and where the protein's is (under tones, each inside the solid or on it)",
 "counts": {"meshes": 2, "vertices": 2422, "triangles": 4836, "tones": {"meshes": 4, "vertices": 3976, "triangles": 7900}},
 "meshes": [
  {"id": "part-small", "part": "small", "kind": "nucleoprotein", "outer": 1688, "residues": 3916, "vertices": [...], "triangles": [...]},
  {"id": "part-large", "part": "large", "kind": "nucleoprotein", "outer": 2396, "residues": 6022, "vertices": [...], "triangles": [...]}
 ],
 "tones": [
  {"id": "part-small-nucleic", "within": "part-small", "part": "small", "kind": "nucleic", "residues": 1508, "outer": 1306, "vertices": [...], "triangles": [...]},
  {"id": "part-small-protein", "within": "part-small", "part": "small", "kind": "protein", "residues": 2408, "outer": 714, "vertices": [...], "triangles": [...]},
  ...
 ]
}
```

- `assembly` stands after `entry` where the file is a biological assembly's (`1G4A`, assembly
  `1`); `left_out` lists the entities left out of the whole with `--exclude`.
- **`meshes`**, each one closed surface, together the machine as it is drawn:
  - `id`: `chain-<author chain id>` (as the catalogue names a chain, `chain-E-2` in an
    assembly), or `part-<part>` for a part's solid.
  - `chain`, `entity`, `description`: for a chain's surface. `part`: the catalogue's id of the
    part that holds it (`head`, `large`), or null where the measure names no part.
  - `kind`: `protein` or `nucleic` for a chain; for a part's solid, `nucleoprotein` where it holds
    both (else the one kind it holds).
  - `residues`: how many residues it is drawn from.
  - `outer` (a part's solid, and a tone): its first `outer` triangles lie on the machine's
    outside; the rest lie on a face it shares with a neighbouring part (or the other tone), hidden
    while the whole is drawn. A view shades a vertex on the outside by the outside's faces alone,
    so that a seam between neighbours is shaded as the one surface it is.
  - `vertices`: flat `[x, y, z, x, y, z, ...]`, integers; each times `unit_nm` is nanometres in
    the frame. `triangles`: flat indices into the vertices, three a triangle, counter-clockwise
    seen from outside. No normals are stored: the page works them out.
- **`tones`** (only where a part holds protein and nucleic acid): a second set, for two tones. Each
  is a closed surface `part-<part>-nucleic` or `part-<part>-protein`, `within` the part's solid it
  divides: where the part's nucleic acid's cloud is the greater, and where its protein's is. The
  two tones of a part fill its solid and lie inside it or on it; a view draws a part either as its
  solid or as its two tones, never both.
- `counts`: the meshes, vertices and triangles of `meshes`; under `tones`, those of the tones.
- **`dropped`**: what was left out of a surface in pieces (below): for each such surface its `id`
  (`surface`), how many `pieces`, the volume they held (`volume_nm3`, and as so many residues'
  volume, `residues_volume`), how many residues' standing atoms lay inside them
  (`residues_within`), and their `chains`. Empty where nothing was dropped.

## The frame and the units

A shape is in exactly the frame and the units of the machine's measure: the same origin and axes,
in nanometres, so that a surface sits where its ellipsoid sits. A view places a mesh as it places
that measure's bodies (their `centre_nm` and `axes` are in the same frame), and moves and scales
the whole machine as it moves and scales its ellipsoids. The file's `frame` says the frame in
words: the measuring tool's, from the same entry, `--exclude`, `--part`, `--frame-from` and
`--frame-to` as its measure. Since 18 November 2026 every file is made with `--measure`, which
reads those options from the measure's own record, so a shape cannot be made in another frame. A
measure that stands on the axis its like chains turn about (`--frame-turn`, 22 December 2026) is
read the same way: the shape tool works the axis out again from the entry.

## What a consumer may rely on

- Every mesh and every tone is closed: each edge is met by triangles turned both ways, as often
  one way as the other. Every triangle faces out. A few triangles may have no area (three
  vertices in a line); they keep the surface closed.
- A chain's surface holds its residues' own volume to within 2%, with what was dropped of it. A
  machine's parts hold the whole's residues' own volume between them to within 2%: each part is
  the share of the whole's solid where its cloud is the greater, so a part holds about, not
  exactly, its own residues' volume (E. coli's ribosome's small subunit 93%, its large one 105%).
- A surface's middle lies inside its measured ellipsoid. A thin chain's volume gathers where its
  residues pack, so its middle may stand well off the ellipsoid's centre: up to about a fifth of
  the chain's length for the ATP synthases' subunit b (5.2 nm of 28 nm in the human one).
- Neighbouring parts meet at one shared face: the vertices of the faces each has inside are the
  same places. A part's two tones fill it, each inside it or on it.
- **Pieces.** A chain may be thin between its domains, so that its surface falls into pieces. The
  largest piece is kept, and every piece that holds at least 5% of the surface's volume; smaller
  slivers are dropped and listed under `dropped`.
  - In E. coli's files that left out a sliver of RNA polymerase's β (about 1 residue's volume)
    and of σ70 (0.1), and two of SecE's (about 1 residue's volume together). σ70's piece of 7%
    (about 36 residues' volume, below the claw) is kept.
  - In the others:
    - the most dropped from one surface is 2.69 nm³ (the vault's half-vault b: 3 pieces, 19
      residues inside; the earlier 0.63 nm³ was the human mitochondrial ribosome's large subunit,
      2 residues inside);
    - the most from one file is 3.65 nm³ (the vault's two halves, 7 pieces; the IP3 receptor's four
      chains, a sliver each, drop 1.06 nm³);
    - the most residues inside a file's drops is 23, in the vault's two halves (the most in one
      chain's is 7, subunit b of the human ATP synthase, chain K, 0.49 nm³).
    - The vault (`human.vault`, since 19 November 2026) is the one file made of two solids that
      are half-vaults (each 39 chains, told apart by the side of the plane across the long axis on
      which a chain's centre lies) at 2.7 nm, the finest width in steps of 0.1 nm under the
      ceiling (9,268 triangles, 197,604 bytes; 2.6 nm gives 12,148). Its 78 chains at 3.7 nm
      (11,452 triangles, five slivers dropped, the largest 4.63 nm³) were also made and looked at:
      thin ends (its caps) fall below the surface's level at that width, and the chains read as a
      drum of spiky columns; the two halves read as a barrel in two colours meeting at its waist,
      and were kept. Its caps are open at either width.
  - A part's tones may be in pieces (a ribosome's proteins on its RNA).
  - Where a part's sliver is dropped against its neighbour, the neighbour keeps the few faces it
    had against it: a dent of a tenth of a nanometre (5 vertices, in the mitochondrial ribosome).
- **The budget**, held by `tests/machine_shapes.test.mjs`, has been this since 18 November 2026:
  - a file at most 250,000 bytes;
  - one chosen machine at most 12,000 triangles, drawn either way (its meshes, or its meshes with
    each part's tones in its solid's place). The tool refuses past either (`--most-triangles`,
    `--most-bytes`).
  - A chain's surface is a few dozen to a few hundred triangles, up to about 3,000 for the largest
    chains (the IP3 receptor's, 2,181 residues each, 2,764 triangles at most; the cytoplasmic
    dynein's heavy chains, 4,646 residues each, are made at a coarser width to keep within it:
    2,288 triangles at most).
  - The bench may draw 40 draws and 120,000 triangles in all, the heaviest chosen machine included
    (`CEILING` in `src/lenses/machines_layout.js`; raised from 40,000 on 16 December 2026, because the owner expects a visitor to have a graphics card and the page is a scientific tool; the frame-cost row of the browser check (a frame's update, labels and draw within 16.7 ms) is the guard that binds); a chosen machine at this level is one draw.
- Chains' surfaces may overlap one another where chains pack closely: each is drawn whole.

## How meshes map to the catalogue's ids

- A chain's surface `chain-<id>` is the body the catalogue names `machine:<kind>:chain-<id>`; its
  `part` names `machine:<kind>:<part>`. At the Shape level a part is chosen through any of its
  chains' surfaces, and a part's hue is its chains' hue, as at the Subunits level.
- A part's solid `part-<part>`, and each of its tones, is the body `machine:<kind>:<part>`; drawn
  in its two tones, the nucleic acid may wear its own colour.
- A unit of the law inventory has no kind. Its page id is its own (`unit.U39`), and its surfaces
  are `unit.U39:<part>` and `unit.U39:chain-<id>`.
- A ribosome is drawn by its parts (`large` and `small`): its fifty to ninety chains are too many
  to tell apart at this resolution. The other machines are drawn by their chains.
- Where the catalogue names no chains for a machine (the translocon), its chains' surfaces map by
  their `part` alone.
- Where the catalogue names no parts (complex I, the three human RNA polymerases), a surface's
  `part` is the measure's own name for its subunit (`NDUFS2`, `POLR2A`), and a view chooses it by
  its chain.
- **The rule for a ribosome** (two subunits, each one solid of all its residues, with two tones):
  - It is drawn the same way whether the measure is the two-subunit mode's (E. coli's 7K00, the
    animals' 8YOP) or the machine mode's with parts `large` and `small` (the human mitochondrial
    ribosome, 9S7C, made with `--by parts`).
  - The tones come from each residue's kind, not from the measure's parts, so the mitochondrial
    ribosome has its RNA and protein tones although its parts do not split them. Its proteins are
    the greater part of it, so in two tones it is mostly protein, its rRNA showing at the
    interface.
  - The frame differs: the mitochondrial ribosome's is the machine mode's, from the whole's centre
    to the subunits' line.
- **Where the rule does not reach,** what the measure leaves out of both subunits is drawn by no
  surface and listed nowhere in the shape file; the measure lists it under its `left_out`:
  - 7K00's tRNAs and messenger;
  - 9S7C's mitochondrial tRNA-Val, which sits in the large subunit's central protuberance, left
    out by its measure with the example messenger, tRNAs and nascent chain.
  If a measure is made again with such an entity placed (`--large`, `--small`, or a part that
  names it), `--measure` makes the shape follow it.
- A machine whose catalogue entry draws another species' measure (Syn3A's and M. pneumoniae's
  ribosomes are drawn at E. coli's, as their files say) has no shape file of its own; the view
  offers it E. coli's shape, and the panel says whose shape it is. The file's `entry` is the
  measure's; the organism comes from the catalogue's size for that entry (`of`), since an entry's
  title need not name it (7K00's says "the Bacterial Ribosome").

## What the panel says of a shape

At the Shape level the machine's panel says, in plain words, that the shape is the viewer's own
surface of the entry's coordinates (naming the entry, and the assembly where there is one), by the
file's `definition`, worked out by `tools/shape_particle.py`; that it is an illustration and not
the structure; and that the Protein Data Bank states no surface. The entry stands among the
machine's sources with its terms (CC0). Where the file lists slivers under `dropped`, the panel may
say how much was left out, and of which chains. Nothing says modelled or qualified of a machine.

## How each file is made

The definition is the same for every machine, and so is the setting: a chain's surface at 1 nm,
a part's solid at 1.6 nm (five large machines are coarser, below). These widths were weighed on 17 November 2026 against 0.8 and 1.4 nm for a chain and 1.2
and 2.0 nm for a part, on the ATP synthase and the ribosome, and the user chose them the same day:
they hold the budget without a pass that simplifies the surfaces. Later that day a part's one
solid, with its two tones, replaced its separate protein and nucleic-acid surfaces, which stood
apart so that a ribosome's subunits did not meet; and slivers came to be dropped.

How a part's solid is drawn: the whole machine's residues are spread in one cloud, each weighted
by its volume, and its level is the one at which the whole holds its own volume. Each part is the
share of that solid where its own cloud is greater than each other part's, and each tone the
share of its part where its kind's cloud is the greater. On the grid's tetrahedra each face lies
on one of these fields' zeros, clipped by the others; a vertex where several meet is worked out
once from the corners and the fields that make it, so neighbouring surfaces share it exactly.

**A coarser width where the setting breaks the budget.** On 18 November 2026 five machines were
too large for the budget at the setting. Each is made at the finest width that holds it, in steps
of 0.1 nm, with the grid as wide. The setting stays the default.
- The file says so: `parameters.width_nm` gives the width, `parameters.setting_width_nm` the
  setting's, and its `definition` adds "coarser than the setting's … nm, to hold the budget".
- Each next step finer broke the budget:

  | File | At the setting | Made at |
  | --- | --- | --- |
  | the human proteasome (46 chains) | 25,044 triangles | 1.5 nm; at 1.4, 12,428 |
  | complex I (45 chains) | 18,460 | 1.3 nm; at 1.2, 12,628 |
  | the IP3 receptor (four chains of 2,181 residues) | 13,092 | 1.1 nm |
  | the 80S ribosome | its tones 13,740, 397 KB | 2.0 nm; at 1.9, 254,650 bytes |
  | the mitochondrial ribosome | 331 KB | 1.8 nm; at 1.7, 287,326 bytes |
  | E. coli's GroEL-GroES (28 chains; 13 December 2026) | 15,828 | 1.2 nm; at 1.1, 13,376 |
  | E. coli's chemoreceptor core unit (20 chains; 13 December 2026) | 22,428 | 1.4 nm; at 1.3, 13,676 |
  | E. coli's FtsH in its HflK and HflC cage (48 chains; 13 December 2026) | 18,692 | 1.3 nm; at 1.2, 13,044 |
  | the human's TRiC (16 chains; 13 December 2026) | 13,720 | 1.1 nm |
  | the human's V-type ATPase (32 chains; 13 December 2026) | 16,400 | 1.2 nm; at 1.1, 13,280 |
  | the human's cytoplasmic dynein (12 chains; 13 December 2026) | 15,116 | 1.3 nm, for a chain's surface: at 1.1 its heavy chains (4,646 residues) took 3,692 and 4,240 triangles, at 1.2 one took 3,136 |
  | the human's dynactin (18 chains; 13 December 2026) | 13,184 | 1.1 nm |
  | the human's Mediator (27 chains; 13 December 2026) | 19,272 | 1.3 nm; at 1.2, 12,972 |
  | the human's spliceosome core (60 chains; 13 December 2026) | 33,320 | 1.7 nm; at 1.6, 12,676 |

The small Physarum proteins use widths of 0.32 to 0.48 nm. Their files report the finer width and keep the same triangle and file-size ceilings. The assembly IDs and widths are recorded in the Physarum bench and the shape regeneration table in `tests/machine_shapes.test.mjs`.

**Each call** reads the measure's parts, frame and left-out entities from its record
(`--measure`). E. coli's first six give the same bytes as the explicit calls they were first made with; its sixteen more
(13 December 2026, when every machine of its bench took a size) were made by this call from the start.
With `DATASETS` the folder of the downloads (each entry with its MANIFEST; the Protein Data Bank's
files are CC0), from the visualizer's folder, each file is:

```
python3 -I tools/shape_particle.py DATASETS/ENTRY --measure MEASURE [OPTIONS] --out data/catalogue/shapes/NAME
```

| `NAME` | `ENTRY` | `MEASURE` | `OPTIONS` | Triangles | Bytes |
| --- | --- | --- | --- | --- | --- |
| `ecoli.ribosome.json` | `ecoli/wwpdb-ribosome/7K00.cif.gz` | `data/measures/ecoli.ribosome.json` | | 4,836 / 7,900 in tones | 241,452 |
| `ecoli.atp-synthase.json` | `ecoli/wwpdb-atp-synthase/6OQR.cif.gz` | `data/catalogue/measures/ecoli.atp-synthase.json` | | 9,348 | 162,924 |
| `ecoli.rna-polymerase.json` | `ecoli/wwpdb-rna-polymerase/6P1K.cif.gz` | `data/catalogue/measures/ecoli.rna-polymerase.json` | | 6,112 | 111,280 |
| `ecoli.translocon.json` | `ecoli/wwpdb-translocon/9RBF.cif.gz` | `data/catalogue/measures/ecoli.translocon.json` | | 1,284 | 27,119 |
| `ecoli.hslv.json` | `ecoli/wwpdb-hslv/1G4A-assembly1.cif.gz` | `data/catalogue/measures/ecoli.hslv.json` | | 8,136 | 143,130 |
| `ecoli.lon.json` | `ecoli/wwpdb-lon/6U5Z.cif.gz` | `data/catalogue/measures/ecoli.lon.json` | | 5,512 | 99,640 |
| `ecoli.chaperonin.json` | `ecoli/wwpdb-chaperonin-g/8BKZ.cif.gz` | `data/catalogue/measures/ecoli.chaperonin.json` | `--width 1.2` | 10,680 | 187,485 |
| `ecoli.clpxp.json` | `ecoli/wwpdb-clpxp-g/8E91.cif.gz` | `data/catalogue/measures/ecoli.clpxp.json` |  | 9,476 | 166,933 |
| `ecoli.complex-i.json` | `ecoli/wwpdb-complex-i-g/7Z7S.cif.gz` | `data/catalogue/measures/ecoli.complex-i.json` |  | 7,236 | 128,932 |
| `ecoli.complex-ii.json` | `ecoli/wwpdb-complex-ii-g/2WDQ-assembly1.cif.gz` | `data/catalogue/measures/ecoli.complex-ii.json` |  | 1,852 | 33,062 |
| `ecoli.cytochrome-bo3.json` | `ecoli/wwpdb-cytochrome-bo3-g/7N9Z.cif.gz` | `data/catalogue/measures/ecoli.cytochrome-bo3.json` |  | 2,048 | 36,549 |
| `ecoli.bam-complex.json` | `ecoli/wwpdb-bam-complex-g/9H89.cif.gz` | `data/catalogue/measures/ecoli.bam-complex.json` |  | 2,992 | 53,857 |
| `ecoli.recbcd.json` | `ecoli/wwpdb-recbcd-g/7MR0.cif.gz` | `data/catalogue/measures/ecoli.recbcd.json` |  | 3,736 | 68,233 |
| `ecoli.signal-recognition-particle.json` | `ecoli/wwpdb-signal-recognition-particle-g/2XXA-assembly1.cif.gz` | `data/catalogue/measures/ecoli.signal-recognition-particle.json` |  | 1,472 | 27,195 |
| `ecoli.chemoreceptor-array.json` | `ecoli/wwpdb-chemoreceptor-array-g/8C5V.cif.gz` | `data/catalogue/measures/ecoli.chemoreceptor-array.json` | `--width 1.4` | 11,760 | 212,649 |
| `ecoli.dna-polymerase-iii.json` | `ecoli/wwpdb-dna-polymerase-iii-g/9OYH.cif.gz` | `data/catalogue/measures/ecoli.dna-polymerase-iii.json` |  | 5,384 | 96,021 |
| `ecoli.tat-translocase.json` | `ecoli/wwpdb-tat-translocase-g/9DZZ.cif.gz` | `data/catalogue/measures/ecoli.tat-translocase.json` |  | 2,248 | 39,311 |
| `ecoli.ftsh.json` | `ecoli/wwpdb-ftsh-g/7VHP.cif.gz` | `data/catalogue/measures/ecoli.ftsh.json` | `--width 1.3` | 11,288 | 195,125 |
| `ecoli.degradosome.json` | `ecoli/wwpdb-degradosome-m/2C0B-assembly1.cif.gz` | `data/catalogue/measures/ecoli.degradosome.json` |  | 3,620 | 65,780 |
| `mtuberculosis.uvrab.json` | `ecoli/wwpdb-uvrabc-m/9GA4.cif.gz` | `data/catalogue/measures/mtuberculosis.uvrab.json` |  | 4,420 | 80,587 |
| `ecoli.type-1-pilus.json` | `ecoli/wwpdb-type-1-pilus-m/6C53.cif.gz` | `data/catalogue/measures/ecoli.type-1-pilus.json` |  | 3,588 | 61,516 |
| `ecoli.porin.json` | `ecoli/wwpdb-porin-m/2OMF-assembly1.cif.gz` | `data/catalogue/measures/ecoli.porin.json` |  | 1,796 | 32,441 |
| `human.complex-ii.json` | `human/wwpdb-complex-ii-g/9KC4.cif.gz` | `data/catalogue/measures/human.complex-ii.json` |  | 1,944 | 34,687 |
| `human.complex-iii.json` | `human/wwpdb-complex-iii-g/5XTE.cif.gz` | `data/catalogue/measures/human.complex-iii.json` | | 8,648 | 150,666 |
| `human.complex-iv.json` | `human/wwpdb-complex-iv-g/9I7U.cif.gz` | `data/catalogue/measures/human.complex-iv.json` |  | 4,900 | 84,813 |
| `human.protein-translocon.json` | `human/wwpdb-protein-translocon-g/8DNV.cif.gz` | `data/catalogue/measures/human.protein-translocon.json` |  | 1,240 | 22,335 |
| `human.oligosaccharyltransferase.json` | `human/wwpdb-oligosaccharyltransferase-g/6S7O.cif.gz` | `data/catalogue/measures/human.oligosaccharyltransferase.json` |  | 4,416 | 79,062 |
| `human.signal-recognition-particle.json` | `human/wwpdb-signal-recognition-particle-g/7NFX.cif.gz` | `data/catalogue/measures/human.signal-recognition-particle.json` |  | 3,468 | 65,129 |
| `human.emc.json` | `human/wwpdb-emc-g/8J0N.cif.gz` | `data/catalogue/measures/human.emc.json` |  | 4,404 | 77,642 |
| `human.tom-complex.json` | `human/wwpdb-tom-complex-g/7VBY.cif.gz` | `data/catalogue/measures/human.tom-complex.json` | | 2,916 | 49,951 |
| `human.tim22.json` | `human/wwpdb-tim22-g/9WV1.cif.gz` | `data/catalogue/measures/human.tim22.json` |  | 4,080 | 69,106 |
| `human.cct.json` | `human/wwpdb-cct-g/9S72.cif.gz` | `data/catalogue/measures/human.cct.json` | `--width 1.1` | 11,384 | 204,086 |
| `human.v-atpase.json` | `human/wwpdb-v-atpase-g/6WM2.cif.gz` | `data/catalogue/measures/human.v-atpase.json` | `--width 1.2` | 11,232 | 195,809 |
| `human.cytoplasmic-dynein.json` | `human/wwpdb-cytoplasmic-dynein-g/9BLY.cif.gz` | `data/catalogue/measures/human.cytoplasmic-dynein.json` | `--width 1.3` | 6,648 | 123,320 |
| `human.dynactin.json` | `human/wwpdb-dynactin-g/9B7J.cif.gz` | `data/catalogue/measures/human.dynactin.json` | `--width 1.1` | 10,596 | 191,828 |
| `human.myosin-ii.json` | `human/wwpdb-myosin-ii-g/9Z4Q.cif.gz` | `data/catalogue/measures/human.myosin-ii.json` |  | 4,552 | 81,750 |
| `human.origin-recognition-complex.json` | `human/wwpdb-origin-recognition-complex-g/8S0D.cif.gz` | `data/catalogue/measures/human.origin-recognition-complex.json` |  | 3,628 | 65,557 |
| `human.cohesin.json` | `human/wwpdb-cohesin-g/6WG3.cif.gz` | `data/catalogue/measures/human.cohesin.json` |  | 4,472 | 82,328 |
| `human.condensin.json` | `human/wwpdb-condensin-g/9TSZ.cif.gz` | `data/catalogue/measures/human.condensin.json` |  | 5,936 | 107,402 |
| `human.rna-exosome.json` | `human/wwpdb-rna-exosome-g/6D6Q.cif.gz` | `data/catalogue/measures/human.rna-exosome.json` |  | 6,220 | 110,691 |
| `human.mediator.json` | `human/wwpdb-mediator-g/8TQW.cif.gz` | `data/catalogue/measures/human.mediator.json` | `--width 1.3` | 10,776 | 192,043 |
| `human.spliceosome.json` | `human/wwpdb-spliceosome-g/6FF7.cif.gz` | `data/catalogue/measures/human.spliceosome.json` | `--width 1.7` | 11,220 | 195,395 |
| `animals.nav1-2.json` | `planarian/wwpdb-units-m/6J8E.cif.gz` | `data/catalogue/measures/animals.nav1-2.json` | | 1,804 | 33,341 |
| `animals.nav1-3.json` | `planarian/wwpdb-units-m/7W77.cif.gz` | `data/catalogue/measures/animals.nav1-3.json` | | 2,048 | 37,191 |
| `animals.nav1-6.json` | `planarian/wwpdb-units-m/25II.cif.gz` | `data/catalogue/measures/animals.nav1-6.json` | | 2,108 | 39,029 |
| `animals.kv1-3.json` | `planarian/wwpdb-units-m/7SSX.cif.gz` | `data/catalogue/measures/animals.kv1-3.json` | | 3,536 | 64,169 |
| `animals.kv2-1.json` | `planarian/wwpdb-units-m/9O10.cif.gz` | `data/catalogue/measures/animals.kv2-1.json` | | 2,424 | 43,191 |
| `animals.kv3-1.json` | `planarian/wwpdb-units-m/7PHH.cif.gz` | `data/catalogue/measures/animals.kv3-1.json` | | 3,792 | 68,590 |
| `animals.hcn1.json` | `planarian/wwpdb-units-m/5U6O.cif.gz` | `data/catalogue/measures/animals.hcn1.json` | | 3,732 | 68,055 |
| `animals.hcn4.json` | `planarian/wwpdb-units-m/6GYN.cif.gz` | `data/catalogue/measures/animals.hcn4.json` | | 3,900 | 70,941 |
| `animals.cav1-2.json` | `planarian/wwpdb-units-m/8WE6.cif.gz` | `data/catalogue/measures/animals.cav1-2.json` | | 3,552 | 65,081 |
| `animals.cav1-3.json` | `planarian/wwpdb-units-m/7UHG.cif.gz` | `data/catalogue/measures/animals.cav1-3.json` | | 3,472 | 63,684 |
| `animals.cav2-1.json` | `planarian/wwpdb-units-m/8X90.cif.gz` | `data/catalogue/measures/animals.cav2-1.json` | | 3,736 | 68,750 |
| `animals.cav2-2.json` | `planarian/wwpdb-units-m/7MIY.cif.gz` | `data/catalogue/measures/animals.cav2-2.json` | | 3,608 | 66,170 |
| `animals.cav2-3.json` | `planarian/wwpdb-units-m/7XLQ.cif.gz` | `data/catalogue/measures/animals.cav2-3.json` | | 3,428 | 62,639 |
| `animals.cav3-1.json` | `planarian/wwpdb-units-m/6KZO.cif.gz` | `data/catalogue/measures/animals.cav3-1.json` | | 1,348 | 25,246 |
| `animals.cav3-3.json` | `planarian/wwpdb-units-m/7WLI.cif.gz` | `data/catalogue/measures/animals.cav3-3.json` | | 1,500 | 28,173 |
| `animals.pmca.json` | `planarian/wwpdb-units-m/6A69.cif.gz` | `data/catalogue/measures/animals.pmca.json` | | 1,856 | 34,184 |
| `animals.ncx.json` | `planarian/wwpdb-units-m/8SGJ.cif.gz` | `data/catalogue/measures/animals.ncx.json` | | 1,252 | 23,549 |
| `animals.kcc.json` | `planarian/wwpdb-units-m/6KKR.cif.gz` | `data/catalogue/measures/animals.kcc.json` | | 1,580 | 29,121 |
| `animals.cx50-channel.json` | `planarian/wwpdb-units-h/7JJP.cif.gz` | `data/catalogue/measures/animals.cx50-channel.json` | | 5,340 | 93,689 |
| `animals.kv4-2.json` | `planarian/wwpdb-units-h/7E8H.cif.gz` | `data/catalogue/measures/animals.kv4-2.json` | | 9,608 | 172,925 |
| `animals.bk.json` | `planarian/wwpdb-units-h/6V38.cif.gz` | `data/catalogue/measures/animals.bk.json` | | 5,448 | 99,770 |
| `animals.kir2-1.json` | `planarian/wwpdb-units-h/7ZDZ.cif.gz` | `data/catalogue/measures/animals.kir2-1.json` | | 3,004 | 54,299 |
| `animals.nkcc1.json` | `planarian/wwpdb-units-h/9C0H.cif.gz` | `data/catalogue/measures/animals.nkcc1.json` | | 2,612 | 48,089 |
| `ecoli.ftsz.json` | `ecoli/wwpdb-ftsz-m/9WSD.cif.gz` | `data/catalogue/measures/ecoli.ftsz.json` | | 1,980 | 35,293 |
| `human.proteasome.json` | `human/wwpdb-proteasome-g/7QYB.cif.gz` | `data/catalogue/measures/human.proteasome.json` | `--width 1.5` | 10,896 | 184,515 |
| `human.atp-synthase.json` | `human/wwpdb-atp-synthase-g/8H9T.cif.gz` | `data/catalogue/measures/human.atp-synthase.json` | | 11,280 | 197,004 |
| `human.rna-polymerase.json` | `human/wwpdb-rna-polymerase-g/6DRD.cif.gz` | `data/catalogue/measures/human.rna-polymerase.json` | | 6,392 | 112,840 |
| `human.rna-polymerase-i.json` | `human/wwpdb-rna-polymerase-i-g/7OBA.cif.gz` | `data/catalogue/measures/human.rna-polymerase-i.json` | | 7,924 | 142,201 |
| `human.rna-polymerase-iii.json` | `human/wwpdb-rna-polymerase-iii-g/7D59.cif.gz` | `data/catalogue/measures/human.rna-polymerase-iii.json` | | 9,592 | 170,765 |
| `human.complex-i.json` | `human/wwpdb-complex-i-g/9I4I.cif.gz` | `data/catalogue/measures/human.complex-i.json` | `--width 1.3` | 10,924 | 187,030 |
| `human.mitochondrial-ribosome.json` | `human/wwpdb-mitochondrial-ribosome-g/9S7C.cif.gz` | `data/catalogue/measures/human.mitochondrial-ribosome.json` | `--width 1.8 --by parts` | 4,672 / 8,256 in tones | 245,604 |
| `human.cmg-helicase.json` | `human/wwpdb-cmg-helicase-g/6XTX.cif.gz` | `data/catalogue/measures/human.cmg-helicase.json` | | 8,724 | 157,078 |
| `animals.ribosome.json` | `human/wwpdb-ribosome-80s-b/8YOP.cif.gz` | `data/catalogue/measures/animals.ribosome.json` | `--width 2.0` | 3,944 / 7,820 in tones | 220,669 |
| `animals.sodium-pump.json` | `human/wwpdb-sodium-pump/7E1Z.cif.gz` | `data/catalogue/measures/animals.sodium-pump.json` | | 2,192 | 39,905 |
| `animals.serca.json` | `human/wwpdb-serca/6LLE.cif.gz` | `data/catalogue/measures/animals.serca.json` | | 1,548 | 29,069 |
| `animals.ip3r.json` | `human/wwpdb-ip3r/6DQJ.cif.gz` | `data/catalogue/measures/animals.ip3r.json` | `--width 1.1` | 10,688 | 207,306 |
| `animals.kv1-2.json` | `human/wwpdb-kv-channel/3LUT-assembly1.cif.gz` | `data/catalogue/measures/animals.kv1-2.json` | | 5,704 | 102,250 |
| `animals.connexin-channel.json` | `human/wwpdb-gap-junction-cx43/7Z22.cif.gz` | `data/catalogue/measures/animals.connexin-channel.json` | | 5,352 | 94,064 |
| `animals.innexin-channel.json` | `planarian/wwpdb-innexin-channel/5H1R.cif.gz` | `data/catalogue/measures/animals.innexin-channel.json` | | 11,680 | 209,460 |
| `chlamydomonas.axonemal-dynein.json` | `planarian/wwpdb-axonemal-dynein-m/7KZM.cif.gz` | `data/catalogue/measures/chlamydomonas.axonemal-dynein.json` | `--width 1.5` | 11,860 | 212,931 |

| `ecoli.ftsh-cytosolic.json` | `mpneumoniae/wwpdb-relatives-h/7WI4.cif.gz` | `data/catalogue/measures/ecoli.ftsh-cytosolic.json` | | 4,612 | 83,284 |
| `fungi.yeast-tim23.json` | `human/wwpdb-relatives-h/8SCX.cif.gz` | `data/catalogue/measures/fungi.yeast-tim23.json` | | 1,180 | 21,196 |
| `animals.mouse-complex-i.json` | `mouse/wwpdb-complex-i-g/7PSA.cif.gz` | `data/catalogue/measures/animals.mouse-complex-i.json` | `--width 1.7` | 6,968 | 118,662 |
| `animals.mouse-complex-iii.json` | `mouse/wwpdb-complex-iii-g/7O3H.cif.gz` | `data/catalogue/measures/animals.mouse-complex-iii.json` | `--width 1.3` | 5,540 | 94,611 |
| `animals.mouse-complex-iv.json` | `mouse/wwpdb-complex-iv-g/8PW6.cif.gz` | `data/catalogue/measures/animals.mouse-complex-iv.json` | | 4,280 | 78,268 |
| `animals.mouse-v-atpase.json` | `mouse/wwpdb-v-atpase-g/9BRS.cif.gz` | `data/catalogue/measures/animals.mouse-v-atpase.json` | `--width 1.6` | 6,876 | 116,778 |
| `animals.fruitfly-rna-polymerase.json` | `fruitfly/wwpdb-rna-polymerase-g/9MU7.cif.gz` | `data/catalogue/measures/animals.fruitfly-rna-polymerase.json` | `--width 1.2` | 4,556 | 80,556 |
| `animals.fruitfly-complex-i.json` | `fruitfly/wwpdb-complex-i-g/8B9Z.cif.gz` | `data/catalogue/measures/animals.fruitfly-complex-i.json` | `--width 1.7` | 6,492 | 110,343 |
| `animals.fruitfly-tom-complex.json` | `fruitfly/wwpdb-tom-complex-g/9ETM.cif.gz` | `data/catalogue/measures/animals.fruitfly-tom-complex.json` | | 2,632 | 45,004 |
| `animals.fruitfly-cmg-helicase.json` | `fruitfly/wwpdb-cmg-helicase-g/6RAY.cif.gz` | `data/catalogue/measures/animals.fruitfly-cmg-helicase.json` | `--width 1.3` | 4,580 | 80,737 |
| `animals.fruitfly-origin-recognition-complex.json` | `fruitfly/wwpdb-origin-recognition-complex-g/7JK6.cif.gz` | `data/catalogue/measures/animals.fruitfly-origin-recognition-complex.json` | | 3,952 | 71,068 |
| `plants.thalecress-complex-i.json` | `thalecress/wwpdb-complex-i-g/8BPX.cif.gz` | `data/catalogue/measures/plants.thalecress-complex-i.json` | `--width 1.7` | 6,636 | 113,960 |
| `plants.thalecress-complex-iii.json` | `thalecress/wwpdb-complex-i-g/8BPX.cif.gz` | `data/catalogue/measures/plants.thalecress-complex-iii.json` | `--width 1.3` | 4,756 | 85,986 |
| `plants.thalecress-v-atpase.json` | `thalecress/wwpdb-v-atpase-g/36QU.cif.gz` | `data/catalogue/measures/plants.thalecress-v-atpase.json` | `--width 1.6` | 6,420 | 108,805 |
| `plants.thalecress-photosystem-i.json` | `thalecress/wwpdb-photosystem-i-g/8J6Z.cif.gz` | `data/catalogue/measures/plants.thalecress-photosystem-i.json` | `--width 1.2` | 4,872 | 83,844 |
| `plants.thalecress-photosystem-ii.json` | `thalecress/wwpdb-photosystem-ii-g/9I4T.cif.gz` | `data/catalogue/measures/plants.thalecress-photosystem-ii.json` | `--width 1.6` | 7,372 | 123,194 |
| `plants.thalecress-rubisco.json` | `thalecress/wwpdb-relatives-h/9L58.cif.gz` | `data/catalogue/measures/plants.thalecress-rubisco.json` | `--width 1.3` | 4,764 | 82,336 |
| `plants.spinach-chloroplast-atp-synthase.json` | `thalecress/wwpdb-relatives-h/6FKF.cif.gz` | `data/catalogue/measures/plants.spinach-chloroplast-atp-synthase.json` | `--width 1.3` | 6,972 | 118,807 |
| `plants.spinach-cytochrome-b6f.json` | `thalecress/wwpdb-relatives-h/9ES7.cif.gz` | `data/catalogue/measures/plants.spinach-cytochrome-b6f.json` | `--width 1.2` | 3,296 | 56,377 |
| `plants.thalecress-mitochondrial-ribosome.json` | `thalecress/wwpdb-mitochondrial-ribosome-g/6XYW.cif.gz` | `data/catalogue/measures/plants.thalecress-mitochondrial-ribosome.json` | `--width 2.3 --by parts` | 2,704 / 5,104 in tones | 143,605 |
| `plants.mustard-plastid-ribosome.json` | `thalecress/wwpdb-relatives-h/31VK.cif.gz` | `data/catalogue/measures/plants.mustard-plastid-ribosome.json` | `--width 2.0 --by parts` | 3,168 / 4,948 in tones | 149,424 |
| `human.nucleosome.json` | `human/wwpdb-nucleosome-g/5Y0C.cif.gz` | `data/catalogue/measures/human.nucleosome.json` | | 4,804 | 83,924 |
| `animals.mouse-nucleosome.json` | `mouse/wwpdb-nucleosome-g/5B1M.cif.gz` | `data/catalogue/measures/animals.mouse-nucleosome.json` | | 4,860 | 84,741 |
| `animals.fruitfly-nucleosome.json` | `fruitfly/wwpdb-nucleosome-g/2NQB.cif.gz` | `data/catalogue/measures/animals.fruitfly-nucleosome.json` | | 5,056 | 88,346 |
| `plants.thalecress-nucleosome.json` | `thalecress/wwpdb-nucleosome-g/9K40.cif.gz` | `data/catalogue/measures/plants.thalecress-nucleosome.json` | | 4,992 | 87,462 |
| `ecoli.drug-efflux-pump.json` | `ecoli/wwpdb-drug-efflux-pump-g/9TG4.cif.gz` | `data/catalogue/measures/ecoli.drug-efflux-pump.json` | `--width 0.65 --grid 1.1` | 10,824 | 196,553 |
| `ecoli.dna-gyrase.json` | `ecoli/wwpdb-dna-gyrase-g/9GBV.cif.gz` | `data/catalogue/measures/ecoli.dna-gyrase.json` | | 9,484 | 174,362 |
| `ecoli.cascade.json` | `ecoli/wwpdb-cascade-g/5H9F.cif.gz` | `data/catalogue/measures/ecoli.cascade.json` | | 7,724 | 136,513 |
| `human.dicer.json` | `human/wwpdb-dicer-g/21CB.cif.gz` | `data/catalogue/measures/human.dicer.json` | | 2,416 | 44,449 |
| `animals.mouse-dicer.json` | `mouse/wwpdb-dicer-g/7ZPK.cif.gz` | `data/catalogue/measures/animals.mouse-dicer.json` | | 2,788 | 50,701 |
| `animals.fruitfly-dicer.json` | `fruitfly/wwpdb-dicer-g/8DFV.cif.gz` | `data/catalogue/measures/animals.fruitfly-dicer.json` | | 3,228 | 59,727 |
| `human.p97.json` | `human/wwpdb-p97-g/31ON.cif.gz` | `data/catalogue/measures/human.p97.json` | | 8,792 | 159,095 |
| `animals.mouse-p97.json` | `mouse/wwpdb-p97-g/3CF2-assembly1.cif.gz` | `data/catalogue/measures/animals.mouse-p97.json` | | 6,104 | 110,530 |
| `plants.thalecress-p97.json` | `thalecress/wwpdb-p97-g/9M3Z.cif.gz` | `data/catalogue/measures/plants.thalecress-p97.json` | | 8,028 | 145,799 |
| `human.apoptosome.json` | `human/wwpdb-apoptosome-g/5JUY.cif.gz` | `data/catalogue/measures/human.apoptosome.json` | `--width 1.2` | 10,380 | 186,074 |
| `animals.fruitfly-apoptosome.json` | `fruitfly/wwpdb-apoptosome-g/3J9K.cif.gz` | `data/catalogue/measures/animals.fruitfly-apoptosome.json` | `--width 1.6` | 11,168 | 199,092 |
| `human.gamma-tubulin-ring.json` | `human/wwpdb-gamma-tubulin-ring-g/8RX1.cif.gz` | `data/catalogue/measures/human.gamma-tubulin-ring.json` | `--width 1.5` | 11,828 | 209,117 |
| `human.nicotinic-receptor.json` | `human/wwpdb-nicotinic-receptor-g/9DMG.cif.gz` | `data/catalogue/measures/human.nicotinic-receptor.json` | | 4,148 | 74,567 |
| `human.ryanodine-receptor.json` | `human/wwpdb-ryanodine-receptor-g/7UA5.cif.gz` | `data/catalogue/measures/human.ryanodine-receptor.json` | `--width 1.5` | 7,716 | 144,436 |
| `animals.mouse-ryanodine-receptor.json` | `mouse/wwpdb-ryanodine-receptor-g/9NMO.cif.gz` | `data/catalogue/measures/animals.mouse-ryanodine-receptor.json` | `--width 1.5` | 8,032 | 150,530 |
| `human.piezo.json` | `human/wwpdb-piezo-g/8YEZ.cif.gz` | `data/catalogue/measures/human.piezo.json` | | 6,540 | 122,065 |
| `animals.mouse-piezo.json` | `mouse/wwpdb-piezo-g/7WLT.cif.gz` | `data/catalogue/measures/animals.mouse-piezo.json` | | 6,504 | 121,831 |
| `human.g-protein-receptor.json` | `human/wwpdb-g-protein-receptor-g/8GGF.cif.gz` | `data/catalogue/measures/human.g-protein-receptor.json` | | 1,816 | 32,506 |
| `animals.mouse-g-protein-receptor.json` | `mouse/wwpdb-g-protein-receptor-g/9PWS.cif.gz` | `data/catalogue/measures/animals.mouse-g-protein-receptor.json` | `--width 0.8` | 6,332 | 116,699 |
| `animals.fruitfly-kinesin.json` | `fruitfly/wwpdb-kinesin-g/2Y5W.cif.gz` | `data/catalogue/measures/animals.fruitfly-kinesin.json` | | 1,128 | 20,851 |
| `animals.rat-kinesin.json` | `human/wwpdb-kinesin-m/3KIN.cif.gz` | `data/catalogue/measures/animals.rat-kinesin.json` | | 1,540 | 27,277 |
| `plants.thalecress-resistosome.json` | `thalecress/wwpdb-resistosome-g/6J5T.cif.gz` | `data/catalogue/measures/plants.thalecress-resistosome.json` | | 10,604 | 190,393 |
| `plants.poplar-cellulose-synthase.json` | `thalecress/wwpdb-cellulose-synthase-m/8G27.cif.gz` | `data/catalogue/measures/plants.poplar-cellulose-synthase.json` | | 3,124 | 57,310 |
| `plants.thalecress-ribosome.json` | `thalecress/wwpdb-ribosome-g/9H3G.cif.gz` | `data/catalogue/measures/plants.thalecress-ribosome.json` | `--width 1.9 --by parts` | 3,772 / 7,748 in tones | 215,680 |

The same call made twice gives the same bytes. `tests/machine_shapes.test.mjs` makes every file
again, two at a time, and compares them byte for byte, wherever the downloads are on the
machine. The largest call, the 80S ribosome, takes about 13 s and 650 MB.

## Drawn finer

Added on 23 December 2026, as code only: no finer file is in the tree, and the full set has not been made.

A finer file is a shape file made again on a finer grid: **the same surfaces at the same width, drawn smoother**. How
much of a machine is told apart is set by the width, which does not change, so it is no sharper picture and never said to
be one. It is drawn above Standard only (`docs/FLUX_AND_LOOK.md`, section 13), in the place of the machine's own file.

```
python3 -I tools/shape_particle.py DATASETS/ENTRY --measure MEASURE --finer data/catalogue/shapes/NAME [--grid NM] --out FOLDER/NAME
```

- The width, and chains or parts, are taken from the shape file. The grid is 0.5 nm unless `--grid` is given, and must be
  finer than the file's own.
- The budget is its own: 48,000 triangles for one chosen machine, and 1,250,000 bytes. A machine above it is refused;
  give it the finest grid, in steps of 0.1 nm, that holds it. By the triangles growing with the square of the grid, about
  26 of the 131 shapes need that; the rest should fit at 0.5 nm. This is an estimate, not a run.
- The tool refuses, and writes nothing, where the result is not the same shape: another entry, other surfaces, other
  residues, or a volume more than 2% off.
- The file is of the same format, with one field more. `finer` names the file it stands for (`of`), that file's grid
  (`grid_nm`) and triangles, and says in words what it is (`note`).

**Where they stand.** The files would come to more than a data set in this repository may hold, and the artifact has no
room for them, so they are the site's alone. `tools/stage_site.mjs --fine-shapes FOLDER` holds each to the tree's shape and to
the budget (`fineShapeFiles`, `tools/lib/build_page.mjs`) and publishes it as `shapes-fine/NAME`. The page finds it by the
files block that the staging writes (`fineShape`, `src/lenses/machine_shape.js`); a page whose block names none asks for
none. A finer file that cannot be read, or is not the same surfaces, is left out without a word: the machine's own shape is
there already.

One was made to try the tool: E. coli's translocon, 1,284 triangles at 1.0 nm and 4,892 at 0.5 nm, 95,323 bytes, in 5 s.

## Drawing a shape

`src/lenses/machine_shape.js` draws a shape file; a view calls it and owns nothing of the format.
- **`shapePath(species, kind, size)`** gives the path a machine's shape is published at.
  - It takes the catalogue entry's species, kind and size.
  - It uses the measure's file name where `size.from` names one, else `<species>.<kind>`.
- **`loadShape(path)`** reads the file through `loadBeside`. It resolves to
  `{ status, data, words }`:
  - `"found"`, with the data;
  - `"none"`, where no file is published for the machine;
  - `"failed"`, where one cannot be read or drawn.
  The `words` say so plainly; a machine whose status is not `"found"` keeps its ellipsoid levels
  only. A view learns that a machine has no shape only by asking: either a page for the disk carries
  its shapes inside it and not this one, or the host answers the fetch with a client error (404,
  or any 4xx).
- **`buildShape(data, { kind, id, perNm, colour, tones })`** builds the whole machine as **one mesh**
  (one draw), every surface in one buffer. The normals are worked out once, and each vertex has
  a colour. The call returns:
  - **`mesh`**: a `THREE.Mesh` with one material of this module's (vertex colours); a caller may
    pass its own `material`, which stays the caller's;
  - **`surfaces`**, the table of face ranges, one row a surface (in the mesh's order):
    - `first` and `last` (triangle numbers, `last` included), `firstVertex` and `vertexCount`;
    - `id`, and `part` and `chain` as page ids (`machine:<kind>:<part>`,
      `machine:<kind>:chain-<id>`, or null);
    - `partId`, `kind`, `entity`, `description`, `residues`, `within` (a tone's solid), and
      `shade`;
  - **`surfaceAt(faceIndex)`**: the row a raycast's `faceIndex` falls in, or null;
  - **`recolour(which, colour)`**: rewrites the colour of one surface's vertices (a row, its
    number or its id) to `colour`, or to the caller's function again when no colour is given; with
    no surface named, every surface. Nothing is rebuilt;
  - **`cost`**: `{ draws: 1, triangles, vertices }`;
  - **`dispose()`**: frees the geometry and this module's material, and takes the mesh from its
    parent.
- **The options of `buildShape`:**
  - `kind` is the catalogue's kind (`atp-synthase`), which makes the page ids.
  - `id`, given instead of `kind`, is a unit's own page id (`unit.U39`), which then makes them.
    It was added on 18 November 2026; nothing else of the interface changed.
  - `perNm` is the caller's units in a nanometre.
  - `colour(partId, kind, row)` returns a colour for a surface: a `THREE.Color` or anything
    `THREE.Color` takes. `shapeColours(palette, { hues })` is a default from the page's palette.
  - `tones: true` draws each part that has two tones as its tones instead of its solid.

The mesh is in the measure's frame. The Machines view draws a measured machine's ellipsoids at
`centre_nm / UNIT_NM` inside a group it stands on the tray; a shape built with
`perNm: 1 / UNIT_NM` and added to that same group sits exactly where they sit:

```js
import { shapePath, loadShape, buildShape, shapeColours } from "./machine_shape.js";

const found = await loadShape(shapePath(entry.species, entry.id, entry.size));
if (found.status !== "found") return found.words; // its ellipsoid levels only, and the panel says why
const shape = buildShape(found.data, { kind: entry.id, perNm: 1 / UNIT_NM, colour: shapeColours(stage.palette, { hues }) });
group.add(shape.mesh); // the group that holds the machine's ellipsoids, at standOffset(entry.shape)
// Choosing: the face a ray met gives the surface, and its part or chain.
const row = shape.surfaceAt(hit.faceIndex); // row.chain || row.part
shape.recolour(row, chosenColour); // lit; shape.recolour(row) puts it back
// Later: shape.dispose();
```

For a unit, `shapePath(null, null, size)` and `buildShape(data, { id: unit.id, ... })`.

At this level a chosen machine costs 1 draw and the triangles in the table above.
- The most are E. coli's chemoreceptor core unit's 11,760 (since 13 December 2026), the innexin channel's 11,680 and the human ATP synthase's 11,280.
- A ribosome is 3,944 to 4,836 triangles as its solids, and 7,820 to 8,256 in two tones.
- `tests/machine_shape_drawing.test.mjs` notes each machine's cost.
