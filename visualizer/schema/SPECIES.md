# Species: what changes when the viewer's species changes

Status: **fixed for the viewer, 14 November 2026**, so that the species' data and the
switch can be built side by side. The user, the same day: "for the visualization we must
be able to switch species that will change the different levels", and of the minimal cell
JCVI-syn3A: "we want a switch for syn3a as well ... then of course we will have to switch
off multi-cell, but start a proteint catalog for this one as well". And: "the cell
chapes, organ shape and body shape must bve configurable as well based on our different
species as we add them".

The viewer shows one species at a time, in every view that depends on a species. A
species file says which levels the species has, the shape drawn at each, which of Cells'
capabilities have a place in its cell, and what Cells models of it. The species' side of
the protein atlas (`SPECIES_ATLAS.md`) is a separate file with the same id.

**A species is added with files alone.** Its levels and its shapes are data: the viewer
builds every cell, organ and body from the parameters a species file gives, and holds no
drawing that belongs to one species.

This is the viewer's data. The engine has no species switch, and a species file never
says the engine models an organism unless the project's record says so.

## File

`data/species/<species id>.json`

```json
{
  "format": "cells.visualizer.species@1",
  "id": "syn3a",
  "label": "Syn3A",
  "organism": "JCVI-syn3A",
  "taxon": 2144189,
  "plain": "One or two sentences on the organism and why it is here.",
  "group": "Bacteria",
  "order": 30,
  "default": false,
  "made": "2026-11-14",
  "modelled": {
    "state": "proposed",
    "text": "What Cells models of this species, in one or two plain sentences."
  },
  "levels": [
    {"id": "molecules"},
    {"id": "cell", "label": "One cell", "shape": {"kind": "sphere", "across_um": 0.4}, "note": "A sentence shown at this level.", "sources": ["key"]}
  ],
  "no_further_levels": "A single-celled organism: it forms no tissue, organ or body.",
  "cell": {
    "facts": [
      {"label": "Diameter", "value": "about 400 nm", "sources": ["key"]}
    ],
    "parts": {"membranes": 1, "wall": false, "nucleus": false, "chromosome_kbp": 543, "ribosomes": 500},
    "capabilities": {
      "cap.calcium": {"place": "absent", "why": "It has no endoplasmic reticulum."},
      "cap.circuits": {"place": "present", "note": "At the chromosome: there is no nucleus."}
    }
  },
  "sources": {
    "key": {"text": "Authors (year) Title. Journal.", "doi": "10.0000/example", "licence": "CC BY 4.0", "class": "permissive", "accessed": "2026-11-14"}
  }
}
```

## Rules

- **`group`** (optional) is the heading the species stands under in the page's list of
  species, in a few words: `Animals`, `Bacteria`. Species with the same heading stand
  together, the headings in the order of their first species and the species in the order
  of `order`. A species without one stands under no heading. The headings come from the
  files alone: the viewer holds no list of them.
- **`levels`** run from small to large. Their ids come from the fixed list `molecules`,
  `cell`, `tissue`, `organ`, `organism`. A species lists only the levels it has;
  `molecules` and `cell` are required. A species without `tissue`, `organ` or `organism`
  gives `no_further_levels`, the sentence the view shows where those levels would be.
- **`shape`** gives the shape drawn at a level as a kind and its parameters, with sizes
  in micrometres. The kinds and what each takes are set out in `SPECIES_SHAPES.md`. For a
  cell they are at least:
  - `sphere`: `across_um`;
  - `capsule`: `length_um`, `across_um`;
  - `prism`: `sides`, `across_um` between opposite sides, `height_um`, and how round the
    corners are.

  A tissue is a sheet of the species' own cells. An organ and a body are outlines: a
  silhouette, a thickness and the inner features to draw, as named curves in the file or
  in a shape file beside it. A kind or a parameter the viewer does not know is a warning,
  so a strict build fails. The `molecules` level needs no shape.
- **`label`** on a level is its name in the view, such as "Brain" for an organ. Left out,
  the level's general name is used.
- **`default`** is true on exactly one species: the one the page opens on. **`order`**
  places the species in the switch, ascending.
- **`modelled.state`** is one word of the ladder every entry of the switch shares
  (`ENTRIES.md`, "What Cells models of an entry"); each word asks of the record all that the
  one before asks, and more, and is met by tracked files alone:
  - `generic`: Cells models a generic cell or tissue; this species lends it names or
    outlines. The text says which.
  - `proposed`: a tracked record proposes modelling this organism, or asks for it to be
    looked into; nothing of it is in the engine.
  - `planned`: a tracked record decides that it will be modelled; it is not started, and no
    design of it is a tracked file of main.
  - `designed`: its design note is a tracked file of main (`modelled.design`, its path); its
    code is not on main.
  - `modelled`: the project's record says a registered model of this organism exists
    (`modelled.model`, its id). The text cites the record. No species has this state today.

  A file may state a lower word than its record allows, never a higher one; a file that
  exists only on a development branch moves no word. **`modelled.record`** lists the
  citations behind the word, each `{"path", "where"}`: a tracked file of main, or one of the
  viewer's own prefixed `visualizer/`, with no other key (`ENTRIES.md`, "Citing the project's
  record"). It is required for every word above `generic`. The page writes the words as
  "Generic cell", "Proposed, not modelled", "Planned, not modelled", "Designed, not modelled"
  and "Modelled".
- **`cell.capabilities`** is keyed by the map's capability ids (`cap.…`). A capability
  that is left out has a place in this cell, unless the cell does not hold the structure
  it is drawn at, as `cell.parts` says: the nucleus (`nucleus`), the Golgi or the vesicles
  of trafficking (`golgi` among the `organelles`), the endoplasmic reticulum (`er`) or
  the mitochondria (`mitochondria`). It then has no place, and the page reads the reason
  from `cell.parts` ("It has no nucleus: its chromosome lies free in the cytoplasm"). What
  each structure needs and the reason given are one table, `data/parts/structures.json`, which
  the species reader and the Cell view both read.
  `absent` needs `why`; `present` may carry a
  `note` where the place differs from an animal cell's. A capability has a place when the
  organism has the structure or the process it concerns. That says nothing about whether
  Cells has a model of this organism; `modelled` says that.
- **A capability that the map keeps out of the picture.** The map's overlay may flag a
  capability with `left_out` (`data/architecture/overlay.json`; the same flag as on a
  unit of the protein atlas, `schema/SPECIES_ATLAS.md`): it is then no part of the scene,
  and the cell does not draw its structure, even as scenery. A species file may still
  name a place for it. That entry is read and held to this contract like any other, and
  is not carried into the scene; the builder says so in a remark. The file is not
  changed, so the place is there again when the flag is removed. The engine parts that
  implement the capability stay on the Engine view, which maps the code; the flag's
  `engine_note` is added to their text, so each says that it is not drawn elsewhere.
- **A capability that one species keeps out of its own picture.** A capability that is
  `present` may carry `left_out`, `{since, says, reason, why}`: `since` the day (as
  `2026-11-17`), `says` how the page names what is not drawn, `reason` a short one for the
  page, and `why` what was decided, by whom and when, in plain past tense (no quotation). The Cell view then does not
  draw that capability's structure in this species' cell, in either size mode, and does not
  count it, list it or let it be chosen there; the species' own panel lists it under "Left out
  of the picture for now", with the day, the reason and the capability's `note`. The place and
  its `note` stay in the file and in the scene, and the builder remarks on the flag; removing
  the flag draws it again as it was. The bacteria's molecular machines are so flagged (at
  the user's request, 17 November 2026).
- **`cell.parts`** says what the cell holds, from a fixed list the viewer can draw:
  how many membranes, a wall or none, a nucleus or none, the organelles it holds (an
  animal cell's `er`, `golgi` and `mitochondria`; a plant cell's `chloroplasts` and
  `vacuole` beside them), a chromosome and its length, a count of ribosomes.
  `organelle_sizes` gives, for an organelle the cell holds, how many there are (`count`),
  how large each is (`volume_fl`, `across_um`) or what share of the cell's volume it fills
  (`share`), each a number or a range of two with the keys of its sources; `wall_nm` gives
  a wall's thickness. Each is a fact of the card as well. `SPECIES_SHAPES.md` gives the
  list. A part the viewer does not know is a warning.
- **Other cell types** (optional): `cell_types` names the species' other cell types, each a
  file `data/cells/<species>.<id>.json` (`CELL_TYPES.md`), and `default_cell_type` the one the
  page opens on (left out: the species' own). Both stand at the top level of the file. A
  species with one cell type shows no control for choosing one.
- **Life stages** (optional): a top-level `stages` block names the species' stages, each stating only what differs from this file, and the spans between them (`SPECIES_STAGES.md`). A species without it is read as before.
- **A looping run belongs to a cell type**, not to the `cell` block: `cell.loop` gives way to
  the top-level `cell_type.loop` (`ENTRIES.md`, `CELL_TYPES.md`), and the reader refuses `loop`
  inside `cell`. `cell_type` is `{id, label, loop}`, each a text that is not empty; `loop` is
  the id of the species' own type's looping run among the packaged replays (the page's
  catalogue of runs). The scene is read through the entries reader (`tools/lib/entries.py`),
  which gives every species its `cell_types`, its own type first, and its `default_cell_type`. The Cell view finds the run there, fetches it with the records it
  reads, and shows flux from it, saying what the catalogue says it is; a type without one may
  show illustration (`schema/QUANTITY_LAYERS.md`, rules 7 and 11). A type that names a run
  never shows illustration in its place: while the run is on its way, or where the page does
  not carry it or cannot read it, nothing is drawn and the reason is given. The planarian's own
  type names `planarian-loop--planarian-b08af640`, a development run of the engine, not judged.
- **Appendages are a general part** (the user, 15 November 2026: "lets draw flagella, pili
  as a general feature, and with the optoin later to soom into the motor").
  `cell.parts.appendages` is a list, and each entry describes one kind of thread or hair
  that stands out from the cell, for any species:

  ```json
  {"kind": "flagellum", "label": "Flagella", "count": [4, 10], "length_um": [5, 10],
   "width_nm": 20, "where": "all over", "from": "inner membrane",
   "base": {"id": "flagellar-motor", "label": "Flagellar motor", "mark": "complex", "value": "flagellum"},
   "sources": ["a key of the species' sources"]}
  ```

  - `kind` is a word the viewer can draw: `flagellum` (a long, wavy thread), `pilus` (a
    short, straight hair); others are added as a species needs them.
  - `count`, `length_um` and `width_nm` are a number or a range, each with a source; `where`
    says where on the cell they stand (`all over`, `one pole`, `both poles`, `one side`),
    and `from` which of the cell's membranes they start at. The poles are the two ends of
    the cell's long way.
  - **Drawn as scenery.** Nothing in the engine stands behind an appendage, so it is drawn
    in the neutral glass of scenery, and its panel says so. Of a range the middle is
    drawn. Where the count is too large to draw, a part of it is drawn (at most 12
    flagella and 120 pili, on the part of the cell that the cut keeps) and the picture
    says how many of how many. A thread far longer than the cell is drawn whole: the cell
    stays framed as it is, the picture says how long the threads are, and the camera may
    go out until the whole of them shows.
  - **It can be chosen.** Its panel gives the file's numbers with their sources, and what
    was drawn.
  - **`base`** names the machine at the foot of the appendage (a flagellum's motor): its
    `id` and `label`, and the mark and value under which the species' own proteins list
    its parts (`schema/SPECIES_PROTEINS.md`, `highlights`). A base is drawn where the
    kind's drawing gives the thread a foot. Choosing the foot opens a panel that says what
    the machine is, with a door into the Protein atlas: the species' own proteins, with
    that mark's value picked out. **Where a machine file names this base**
    (`data/machines/<species id>.<base id>.json`, `schema/MACHINES.md`), the panel also
    offers "Look closer", which flies to the foot chosen and draws the machine from that
    file in the cell's place, and the scale rail has the machine's stop below one cell.
    The scene carries, in the species' entry, only each machine's `id`, `label`, `called`,
    `at` and `file`; the file is published beside the page and fetched when the visitor
    looks closer.
  - **A flagellum's forms, and how they follow its motor** (12 December 2026; the spatial
    replay's body model draws by them, `docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md`,
    section 19). A flagellum's entry may give five keys more, all together or none, each
    with its sources:
    - `hook`: `{length_nm, sources}`, the hook between the motor and the thread;
    - `forms`: a list, each `{id, label, hand, radius_um | across_um, pitch_um, sources}`:
      the helix's hand (`left` or `right`), its helical radius or its whole width across
      (one of the two, as the source states it) and its pitch;
    - `swims`: `{turning, seen_from, form, sources}`: the sense its motor turns while the
      cell swims (`counter-clockwise` or `clockwise`), seen from the thread's `far end`,
      and the form (an id of `forms`) its threads then take;
    - `reversed`: `{forms, sources}`: the forms a thread takes, in order, while its motor
      turns the other way;
    - `changes`: `{leave_s, dwell_s, join_s, from, basis, sources}`: how long a thread
      takes to leave its swimming form (and the bundle), how long it stays in each reversed
      form before the next, and how long it takes to come back; `from` is `foot` (a change
      runs from the foot to the tip); `basis` is `measured`, or `assumed` where a source
      gives the times as its own model's assumption, which the page then says.
    A file that gives none of them keeps the replay's rigid helix, and the page says why.
    The species reader refuses one key without the others, an id named that no form has,
    a swimming form among the reversed ones, and a source the species does not list.
- **A species may be held back from the picture.** Where the viewer cannot yet draw what
  a species' cell needs, its files are kept and checked like any other, and the map's
  overlay names it under `species_held` with since when, how the page names it and why.
  The scene then carries nothing of it but one line among what is left out; taking the
  entry away brings the species in. A species is never shown with parts it does not have
  in place of the ones it has. (Thale cress was held so on 15 November 2026, until a
  plant cell's chloroplasts and vacuole could be drawn; no species is held today.)
- **Every number has a basis.** A size or a count in `shape` or `parts` is either a fact
  with a source in `cell.facts`, or it is said in the level's `note` to be the picture's
  choice.
- **`cell.facts`** are what the species' card lists: a label, a value with its unit, and
  the keys of its sources.
- **`sources`** are keyed. Each has `text` and a `doi` or a `url`, and the day it was
  read. What may be taken from a source is set by its class, in the next rule.
- **Every source has a `class`, and the file holds no value from a source that is not
  permissive** (the project's rule, D173, 15 November 2026). `class` is one of
  `permissive` (CC BY, CC0, or a plain statement that no restriction is placed on use),
  `non-commercial` (a CC BY-NC licence of any kind) and `no stated terms`; `licence`
  states the terms the class rests on, or that none is stated. Only a permissive source
  may stand behind a number, a fact, a level or a capability's words: a fact's and a
  level's `sources` name permissive sources alone, and `capability_sources`, keyed by
  capability, names the permissive sources of a capability's text. A source of another
  class is a pointer: a fact names it in `see`, its `text` says what is to be read there
  and gives no value, and nothing is taken from it. This narrows the allowance above for
  numbers and short quotations. `tests/licence_classes.test.mjs` holds every record to it.
- The file holds no machine path and no host name.

## In the scene

The builder reads every file in `data/species/` and puts them, ordered, into the scene's
`species` list. A breach of this contract is a warning. The viewer keeps one species for
the whole page: the levels of the Cell view, the cell drawn, and the species'
side of the protein atlas all follow it.
