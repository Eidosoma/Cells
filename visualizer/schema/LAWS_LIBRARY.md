# The Laws library: the engine's declared pieces, as its declarations manifest gives them

Status: **format 2 (`cells.visualizer.laws@2`), 17 November 2026.** The Laws library reads what
the engine declares from the engine's declarations manifest alone. Format 1 read the engine's
code at fa19d80c and is replaced whole. The lead ruled on 17 November 2026 that the declarations
file is the whole truth of what the engine declares, and that what no active registry declares
comes off the wall.

## Navigating the library

The opening star atlas gives each family a pod. Each piece has a fixed position within its family, derived from its ID. A solid star marks a declared piece and an open ring marks a design note. Highlight a model to light its members in place. A family label then gives its highlighted and total counts. Selecting a family brings its stars and names into view. Its connection map aggregates explicit cross-family relationships and lists the declarations behind each arc. Following a listed relationship opens its piece trace. Search and the family selector reach every piece, including those whose labels overlap.

Select a piece and choose a relationship to draw its recorded neighbours. Following a link moves the camera along its arc and adds a stop to the breadcrumb. Travelled links stay amber. Selecting an earlier stop restores its neighbours. For example, Site occupant replacement requires Scheduled cell replacement, which reads membrane area. Fields and model references appear at the end of the declaring piece’s links. A read that names a current piece lands at that piece, and its reverse appears under Read by. The field inspector can lead to another operator when the Engine map explicitly lists the edge and its field at the same revision. An empty or unextracted declaration retains the explanation in its inspector. The positions, arc lengths and navigation pulse have display meaning only.

Compare models opens a matrix with one row per piece in the two models. It distinguishes direct declarations and membership through an inner model or host kind. Filter to shared or exclusive pieces, or select a row to trace its connections. The address preserves the model pair, family, traced piece and mapped Scope or Engine entrance. A shared flight includes its selected relationship in `lawRelation` and up to its most recent 40 links in `lawTrail`. The viewer checks each link against the loaded declarations before restoring it. The earlier model-and-family bridge layout is available at `?lens=laws&lawLayout=atlas` and the shelf layout at `?lens=laws&lawLayout=shelves`.

The permeating lumen's declaration names its read of projected membrane area and tension in prose. Its viewer overlay records the target ID for area elasticity and the exact read text. The extractor checks both IDs and the quoted read in the same manifest before emitting a `documented_reads` link. The original declaration is preserved under `declared`.

When the engine scopes both a fixed read and a provider's change, the Engine map and Laws trace label it as a shared-slot conflict. The world definition determines whether their slots overlap. Whole-field conflicts have their own label.

Scope entrances use an explicit `shown_as` edge from an inventory unit to the selected capability, followed by an exact declared law named by that unit. The atlas identifies the contributing unit in the piece inspector. The inventory mapping describes a catalogue relationship.

The original shelf and rack drawing is available with `?lens=laws&lawLayout=shelves`. Its rack slots, free codes and other marks are described below.

## Files

| File | Made by | Holds |
| --- | --- | --- |
| `data/engine/declarations.json` | The engine's own command, copied unchanged (`data/engine/README.md`) | The manifest, `cells.declarations@3`: the input, and the tests' oracle |
| `data/laws/pieces.json` | `tools/extract_laws.py` (generated: do not edit) | The manifest's pieces and models, each carried unchanged, with the viewer's layer |
| `data/laws/overlay.json` | Hand (`cells.visualizer.laws_overlay@2`) | The viewer's words: the families and shelves, the models' short names and Engine view boxes, the laws design notes name |
| `data/laws/law_port.json` | `tools/extract_law_port.py` (generated: do not edit) | The law-port inventory's table (`cells.visualizer.law_port@1`, below): what a unit of the Protein atlas says of a law no active model declares |
| `data/laws/claims.json` | `tools/extract_lean_claims.py` (generated: do not edit) | The Lean proofs project's claims (`cells.visualizer.lean_claims@1`, below), made from its own index, `lean/claims.json` |

```bash
python3 tools/extract_laws.py              # data/engine/declarations.json -> data/laws/pieces.json
python3 tools/extract_laws.py --out -      # to standard output
python3 -I tools/extract_lean_claims.py    # the checkout's lean/claims.json -> data/laws/claims.json
```

The manifest's format is the engine's page `docs/library/DECLARATIONS_FORMAT.md`: that page and
the manifest's `kind` are the contract. The tool reads nothing of the engine's source, imports
nothing of it and runs nothing of it. Making the list again from the same manifest and overlay
gives the same bytes (a test holds it).

**The reader refuses** (exit status 2, nothing written):
- a manifest whose `kind` is not `cells.declarations@3` (another major, or not a declarations
  manifest);
- a manifest whose tree was not clean (`dirty` not false);
- a manifest whose `revision` is not a full Git revision.

The view's `Library` (`src/lenses/laws_data.js`) refuses a list read from another major or from
a tree that was not clean as well.

## The stamp

```json
"stamp": {
  "generator": "visualizer/tools/extract_laws.py",
  "read": "Read from the engine's declarations at main 93fc8c2c",
  "manifest": { "path": "data/engine/declarations.json", "kind": "cells.declarations@3", "revision": "<40 hex digits>", "short": "93fc8c2c", "dirty": false, "origin": "git checkout" },
  "overlay_as_of": "2026-11-18",
  "boxes": "data/architecture/overlay.json: the Engine view's components, matched to each piece's module_path"
}
```

The manifest states no date, and the view writes none.

## A piece

```json
{ "id": "kv1p5_mh@1", "family": "channel", "where": "declared", "box": { "id": "laws.declarations", "label": "Laws as declared pieces" }, "declared": { "...": "the manifest's piece, unchanged" } }
```

- **`id`** is the piece's `declared_id`, the spelling its declaration uses. The page's id is
  `laws:<id>`. Either spelling names the piece (the format page's ID rule, D185): an address
  `laws:cells.kv1p5_mh@1` opens `kv1p5_mh@1`, and
  `laws:atp_driven_transporter_mass_action_positive@1` opens
  `cells.atp_driven_transporter_mass_action_positive@1`.
- **`family`** is the viewer's shelving: the first overlay family whose `match` the piece meets
  (its `piece`, its `interface`, an operator's `fields.parts`). A piece no family takes is
  refused.
- **`where`** is `declared` for every piece of the manifest, `design` for a law a design note
  names (below).
- **`box`** is the Engine view's box whose path globs match the piece's `module_path` (the map's
  own record, `data/architecture/overlay.json`), or null. It names the box and carries no level.
- **`declared`** is the manifest's piece, unchanged. Nothing else of the list says what a piece
  is.
- **`page`**, where the piece's page is in the engine's library at the manifest's revision: its
  path and its "In one sentence" line as written. The tool finds it by git in the engine's
  checkout at that revision, by the format page's rule ("The ID rule" and "Pages: `doc`" in
  `docs/library/DECLARATIONS_FORMAT.md`): `namespace.name@major` has its page at
  `docs/library/<namespace>/<section>/<name>@<major>.md`, the section `laws`, `kinds`, `operators`
  or `models` as the manifest's `piece` says, and a piece outside the `cells` package has none. A
  model's entry has its `page` the same way. `stamp.pages` says the revision they were read at, the
  manifest's, and how many pieces and models have one (at main 7b27e564: 25 pieces and no model).
  The tool refuses a checkout that does not hold the manifest's revision.
- **No `status`** is added to a piece. How a piece stands is said by one resolver from the
  engine's own files (below, "How a piece stands"). At main 80b91d5e the manifest states no level.
- **`standing`** (top level, only where the engine's standing file is in `data/engine/`) is that
  file, `cells.standing_manifest@1`, carried unchanged.

### A law a design note names

```json
{ "id": "fast_sodium_m3hj@1", "family": "design-channel", "where": "design", "box": null, "declared": null, "kind": "channel law",
  "named_in": [{ "path": "docs/HUMAN_CARDIAC_LAWS_DESIGN.md", "section": "2. The law set for a human ventricular myocyte", "line": 168 }] }
```

It is not declared, and it stands on a shelf apart, in glass. It is kept only while its note
still names it on that line at the manifest's revision (a test asks the main checkout where it
is there). A design note's law that the manifest declares is refused: it is a declared piece.

## A model

```json
{ "id": "resolved_pump_tissue@3", "short": "@3", "boxes": [{ "id": "models.pump_tissue", "label": "…" }], "declared": { "...": "the manifest's model, unchanged" } }
```

The view draws a model with rows as a rack, its rows grouped by role in the manifest's order:
- **the inner model:** channel laws by code, with its `next_code` as the empty socket marked
  "free"; its junction law; its cycle laws; its route laws; a fuel kind (a row whose `piece` is
  null, drawn as an empty socket with its ID and "no piece"); its kinds by definition key;
- **the composite:** its operators, in ID order, and the inner model whose pieces the manifest
  lets it declare, as a block;
- **a composition:** its inner model, as a block, then each operator by position.

A family with no rows is a closed case on the plinth. `short` and `boxes` are the viewer's.

### What declares a piece

From the models' rows alone: a row of its own (`direct`); the kind that hosts it, where that
kind is a row (`kind`); or the inner model a model holds, where the piece is of that inner
model's family (`inner`). Every model the piece's `models` names declares it in one of these
ways.

## The three meanings of null, and what the panel says

The panel says what the manifest states of a piece, in plain words, and no more. A piece key
that is null is said by its meaning (the format page, "The three meanings of null"):
- **not applicable** (the key does not apply to that kind of piece): nothing is said;
- **not extracted** (the pair (its `interface`, the key) is in `not_extracted`): "not yet
  extracted in the engine's declarations";
- **not stated** (otherwise): "not stated".

An empty list or object says "the declaration lists none". A nested null keeps the meaning the
format page gives its field: `rk4_step_s` null is "none: a law with no gate"; `stage_term`,
`loop_term`, `material_term`, `charge_bound`, `material_bound` and `step_method` null are "none"
("Each names the kernel that supplies it, or is null where the law has none"); `forms` null is
"none" too, since the page says of it only "or null", and a value of `forms` is said in the page's
words ("base", "registry"). The step terms and bounds are named as the page names them: "Stage term",
"Material term", "Bound on a charged row", "Bound on a neutral row", "Forms". `declared_host` null says the host is not stated
as a registered model, kind or operator; a null `module_path` says the module is outside the
`cells` package, and nothing is linked.

The panel says, of a declared piece:
- its ID (and the spelling it is declared with), interface, host, family and models;
- where it is declared: `module_path` and `line`;
- its kernels, each with its file;
- its provenance: the tag in the format page's words ("moved from an older family (moving is
  not calibrating)", "cited", "calibrated"), what it rests on, and a citation's source, place,
  licence and departures, with its works (each a link to its DOI or URL, opening outside the
  page);
- its test; its reads with mode and stage; what it changes, owns, writes, provides and controls;
  its ledgers and energy; its units and signs; an operator's requirements; a kind's laws;
- the rest under `fields`, by the format page's section for its interface, a cycle law's general
  form in words (below);
- its status, by the resolver below, and its page in the engine's library: where the tool found
  it, its file in short words, linked at the manifest's revision, and its "In one sentence" line
  under the card's opening words, said to be the engine's; else "no page yet: the engine's pages are
  written in batches" (or, for a piece outside the `cells` package, that it has none).

### A cycle law's general form

A cycle law's `fields.cycle` is said under the format page's name for it, "Its general form"
("Cycle laws": "`cycle`: its general form (seam A's cycle form), or null"), never as the raw key
or its JSON. Each key's meaning is the engine's own: the format page and the docstrings of the
cycle forms' module (`laws/cycles/forms.py`, "What a cycle form is").
- **The row** says its kinetics and how many modes, roles and parameters it has. A null form
  says "none".
- **The section "Its general form"** says, key by key:
  - `kinetics`: which of the five kinetic forms, in the module's words (factored, diagram, net
    flow, monomial, and serial loaded, which main gained with FR-78 on 7 December 2026);
  - `modes`: each mode by its ID, and each row's change per forward cycle, signed: an integer,
    a parameter's name, which a leading "-" negates, an exact integer affine expression of an
    integer parameter (`{parameter, scale, offset}`, which main gained with FR-82 on 8 December
    2026), or an exact integer linear combination of several integer parameters (`{terms,
    offset}`, `terms` a list of `[parameter, scale]`, forms.py's `Linear`, which main gained with
    FR-86 on 9 December 2026), said as the engine's library pages write it ("n_H − 1",
    "n_H − n_ATP") and signed as a whole ("+(n_H − 1)", "+(n_H − n_ATP)"; a linear count by its
    first term); a change under "Changes" says such a count the same way, unsigned;
  - `roles`: each role with the valence it requires of the species it binds, or any valence;
  - `rows`: each a role at the N or P end of its host;
  - the kinetics' own data (`saturation`, `diagram`, `flux_terms`, `monomial` or
    `serial_loaded`): what it is, never the data: a factored form's Hill factors per mode and
    their rows, a diagram's states, steps and Hill cycles, a net-flow form's terms, a monomial
    form's rates and read roles, and of a serial loaded form the parameter that holds its
    intermediate state's energy, how its drive is split across the chemical step, and the row
    that inhibits its attempt rate;
  - `ph_bands`: the row whose pH stays within a band, and the band's two parameters;
  - `temperature_K`: the domain, low to high, in K.
- **The section "Its general form: its parameters"** says each parameter with its unit and its
  declared range: inclusive bounds, above zero where it is positive, a whole number where it is
  an integer.
- **A key that is null says nothing,** and another kinetics' empty data says nothing.
- **A key the engine's documents do not explain** is shown under its own name with a plain
  value: `fuel_roles` today.
- **A form the card does not know** (a kinetics added later, or a key added to the form) still
  shows: the kinetics under its own name, as one these words do not know yet, and its data and
  any other key under their own names, a list or an object counted by its size, never poured.
- **Where the form carries the law** (the format page: "`moves` may be empty and the kernels
  null"), its empty moves say "none of its own: its general form carries them", and its null
  `kinetics` and `domain_valid` fields say nothing.

## Sources and links

Every source is the engine's own record or the viewer's own data; no third-party source is read.

- **The manifest's revision.** A file the manifest names (a piece's `module_path`, a kernel's, a
  model's, a page in `doc`, a design note's) links at `stamp.manifest.revision`, in the
  repository of the scene's `source_base_url`: the file is there by construction. Where the
  map's revision is another, the words beside the link say so ("line 47, as declared at main
  93fc8c2c"). The link names the file; the line is said in words.
- **Not linked.** No page is linked while the manifest gives none, and no file outside the
  package is linked.
- **The Engine view's boxes** are linked only where the page draws them, and no level of a box
  is said.

## What the view's marks may stand for

Each visual difference in the room stands for one thing the list says, and the legend names
each one that is drawn (`MARKS` in `src/lenses/laws.js`, a swatch for each in
`src/lenses/laws_styles.js`). Its counts are the manifest's.

- solid slate: declared by the engine; a glass outline, on a shelf apart: named in a design note,
  not declared;
- a column's height: the family's count; a rack: a model with rows; a card in it: a piece that is
  a row of the model, with its code, key or position written under it; a block across its head:
  the inner model it holds; an empty socket marked "free": the inner model's next free channel
  code; an empty socket with a name: a row with no piece of its own;
- a closed case on the plinth: a model family with no rows;
- forward and faint: what a search or a filter finds and does not; a faint bar: an empty place,
  in a test of size only;
- blue light: what is chosen, the slots that declare it and the routes between.

Nothing else differs. The glass, rails, planks, dividers, sockets and plinth are the room. No
mark is dashed, and no status token (`--st-*`) is used.

## The wall's layout

The overlay's shelves name a `band`; on a wide screen each band is a row of columns, and a shelf
marked `apart` stands a gap away from the shelves before it. On a tall screen the shelves break
into bands of at most six families, a shelf never split. A family with no piece is not drawn, and
a long family name is written smaller so that it fits its column. A shelf of one family is named
by its family alone. Today all six shelves stand on one band: the laws of the inner model, a model
family's own laws, the kinds, the composite's operators by their part of the step (split, event
and split, event, process, no part), a model family's own operators, and, apart, the laws named
in design notes. A model family's own laws and operators stand on shelves of their own because
they are not the inner model's laws nor the composite's operators, and a shelf's name stands
over every column on it (a test holds this).

## What the wall does not show

- **Historical model bookmarks** come from the v58 catalogue in `data/engine/viewer-ids.json`.
  A bookmark that resolves through the published ID moves to a current model opens that model.
  The other bookmarks open a historical entry with its catalogue revision.
- **Currently unlisted IDs** open a notice pointing back to the current registry.
- **A row with no piece of its own** (the fuel kind) is drawn as its socket; its address opens
  what the model says of it and the cycle laws that run on it.

## On the map's page

The page carries this file in its scene as `laws` (`tools/lib/build_page.mjs`), and the viewer
offers the Laws library only when it does. It carries the law-port table (below) as `law_port`.

- **The address.** `lens=laws` (or `#laws`) opens it. `select=laws:<id>` opens it on a piece, a
  model or a notice, from any view.
- **The doors.**
  - An Engine view box that holds the files of declared pieces: "Show its N declared pieces in
    the Laws library", which picks them out; the card says so, and its Close lets them go.
  - An Engine view box that a model's card names (`boxes`): "Explore <model ID> in the Laws atlas", one for
    each model. Since 22 December 2026 every active model names at least one box, so each is reached both ways.
  - An Engine view operator (`op.<id>`) the manifest declares: "Open <id> on the Laws library's wall".
  - A unit of the Protein atlas: for each law its panel names, "Open <id> on the Laws library's
    wall" where the manifest declares it. For those it does not, lines that open nothing: one for
    each mark the law-port table gives them, "<laws>: <the mark's words>" (below), and one for the
    laws the table has no row for: "No active model declares these laws of this unit: <ids>. The
    engine's declarations do not list them, and the Laws library does not show them." (in the
    singular for one).
- **The way back.** A piece's panel links its box, or an operator's own part, and a model's
  panel its boxes, where the page draws them.
- **The card** has the search field, the Family control and "Where it stands". `]` and Page Down
  step to the next piece in the wall's order, `[` and Page Up to the one before.
- **The room** is kept clear of the cards on the left on a wide window, and the names written on
  it come back with a lost context or a lost graphics process.

## The law-port table

On 17 November 2026 the project decided to port tested older laws to the active engine (D211).
Its first step was a read-only inventory of the law IDs behind the Protein atlas's units that no
active model declares (`cells.law_port_inventory@1`, a working record of the engine's lead, kept
at `/mnt/workspaces/Cells/law-port-20261117/inventory.json`). The page reads it through a table
of its own, made by a tool and never by hand:

```bash
python3 -I tools/extract_law_port.py --inventory PATH/inventory.json   # -> data/laws/law_port.json
```

```json
{
  "format": "cells.visualizer.law_port@1",
  "note": "…how it is made…",
  "inventory": { "kind": "cells.law_port_inventory@1 (working record, D211)", "made": "2026-11-17", "head": "<40 hex digits>" },
  "counts": { "rows": 54, "units": 38, "marks": { "port as is": 47, "fold into an owner's planned law": 5, "not a port": 2 }, "test_class": { "a": 52, "b": 2 } },
  "rows": [ { "law": "kv1p1_mh2@1", "has_id": true, "units": ["U05"], "mark": "port as is", "test_class": "a" }, … ]
}
```

- **A row** is the inventory's row: `law` its `law_id` (for the one row without an ID, what the
  inventory calls it, and `has_id` false), `units` its `atlas_units`, `mark` its `owner.mark`,
  `test_class` its `tests.test_class` (a: a passing test of the kernel against a reference; b:
  passing tests of the family only). Nothing else of the inventory is copied, and no path.
- **The tool refuses** (exit status 2, nothing written) an inventory whose `kind` is not
  `cells.law_port_inventory@1` (with or without words in brackets), and one whose rows do not
  hold 47, 5 and 2 laws of the three marks on 38 units, whose own counts of its marks differ from
  its rows, that lists a law twice, that gives a law to port as is a tests' class that does not
  pass ("tested" is said of it), or a law to fold to another than the cardiac lane.
- **The words** for each mark are in `src/lenses/law_port.js` (`PORT_PHRASES`) and nowhere else:
  one for "port as is", one for "fold into an owner's planned law", and for "not a port" one for
  each of its two laws (the mitochondrial passive permeability, the gap-junction flux). They are
  the lead's, given to the viewer on 17 November 2026, and a test holds them letter for letter.
  "Tested" in them is the inventory's word for a passing test of the old kernel, not a judgement
  of the engine; "declared" is not a level.
- **A row is matched** to a law a unit's panel names by the law ID as written, on a unit the row
  names. The row without an ID is matched, on each unit it names, to that unit's one law that is
  not an ID and begins with the same word (the function's name, `junction_flux()`). A law of a
  mark the source has no words for, or with no row, keeps the line for laws the declarations do
  not list: no mark is guessed. A law the manifest declares is a door, whatever the table says.

## How a piece stands

One resolver, `src/lenses/laws_standing.js` (`standingOf`), says how an engine piece or model
stands, from the engine's own files and nothing else, and every place of the library that shows a
standing calls it: a piece's card and a model's card (their Status row, the meaning of its word, the
standing file's revision, and its records), a piece's line of its models, and the List. No sentence
of standing is written by hand.

- **What it reads.** The manifest's `status` and `status_source` (`cells.declarations@3`: "a level
  copied from a record that states one for this piece, or null: not stated"; a model has neither),
  and the engine's standing file, `cells.standing_manifest@1`, written in the same step as the
  manifest (with the same `revision`, `dirty` and `origin`) and copied beside it into
  `data/engine/standing.json`, which `tools/extract_laws.py` carries whole as `standing`. Its top:
  `format`, `revision`, `dirty`, `origin`, `status_vocabulary` (each word it uses, with its meaning),
  and `pieces` and `models`, each a map from an ID to `{ status, status_source, scope, records? }`,
  `records` a list of `{ status, status_source, scope }`, one for each protocol or decision, which
  may disagree. A piece or a model with no entry is absent. Without the file every piece reads as
  before.
- **The words are the engine's.** A status is shown by the file's own word, as written
  (`judged_negative`), and its meaning is the file's own, from its `status_vocabulary`; a word the
  vocabulary does not hold is shown as written with "the file gives no meaning for this word". No
  meaning or colour is borrowed from the viewer's other legends, whose words may be spelled the
  same and mean something else.
- **Never a level without its source and its scope, and never joined to them by a word of the
  view's.** The Status row gives the engine's word by itself ("qualified"). First after the card's
  facts, under "How it stands, in the engine's words", the same word stands with its scope as the
  engine's own sentence, unaltered ("Scope, in the engine's words: Qualified under …", which often
  begins with the level and ends in a stop: neither is doubled), then its meaning in the file's
  words, then its record as a link. A level the declarations state with no scope from the standing
  file reads "qualified; its scope is not given: the standing file is absent" (or "has no entry for
  it", or "gives none for it"); a level with no source is "not shown", with why. A piece with no
  row reads "not stated: the engine's declarations give no level for it". Where the declarations and
  the standing file give different words, both are said.
- **Records apart.** Each record is a line of its own, in the file's order, in the same form as the
  summary: its word, its scope in the engine's words, its meaning and its record. A
  `judged_negative` is as plain as a `qualified`, and no verdict is made of them. They follow the
  summary, before the card's proofs.
- **The record is a short link.** A `status_source` is a path and a heading's anchor of up to 150
  characters. The link's words are the file and the decision's number ("DECISIONS.md, D463") or the
  heading's words, without a section number at their head, which an anchor writes with its dots lost
  ("CORE_LAWS_ROADMAP.md, status at a glance"), and cut after nine; the whole anchor is in its
  address only, at the standing file's own
  revision (the full hash), or at the declarations' revision for a level only they state. The path
  is split from the anchor wherever a record is linked: the path is the file that must be there at
  that revision. The card says the standing file's revision and whether it is the declarations';
  where they differ it says both, and a tree with changes beside it.
- **In the List** a row never shows a level word. A piece or a model whose level is stated has a
  sign beside it, whose words (its title, and what a screen reader says) set the word, its scope in
  the engine's words and its record apart, and the section's note says what the sign means. A
  piece's line of its models says of a model whose standing is stated only that its card gives it.
- **Only the engine's IDs.** It answers for the IDs the manifest writes a piece or a model with,
  exactly, and for nothing else: a drawn thing never gains a standing by sharing a name. Nothing
  here links a machine, a feature or a species to a piece.
- **The tool** refuses a standing file of another format or major, one whose revision is not whole
  or whose tree was not clean, and one whose `pieces` or `models` name an ID the manifest does not
  declare as such; it says a revision other than the manifest's, and a top-level key it does not
  read, and carries both.
- **Apart from the proofs.** The Lean project's claims stand in their own part of the card, and none
  of them is read for a level.

## The Lean project's claims

The Lean proofs project keeps, in `lean/`, formal proofs of properties of the engine's pieces,
indexed in `lean/claims.json` (its own schema, `lean/claims.schema.json`). A claim lists the pieces
it is about in `formal.about`, by the same IDs the manifest declares. The library shows that index
piece by piece and lists every claim. Its rule is four questions kept apart, never one badge.

- **Is it proved?** `formal.status` (proved, open).
- **Did the tested engine reproduce it?** `numerical.status` (checked, failed, open), each
  comparison with its own `engine_revision` and `record_revision`, and the result the Lean project
  recorded, `numerical.result`, in its own words.
- **What does biology say?** `biology.status` (open, mixed, not assessable, supported, disagrees),
  with what the index states of its evidence. Where it is open and the index records evidence for
  it, the words say how much ("open; 2 pieces of evidence recorded"): open is never said alone as
  if nothing were known, and never as support.
- **How does the engine's piece stand?** The engine's own record, said as the piece's status above
  ("Status"), and nothing of the Lean index. A claim proved whose numerical check failed shows both.
  Nothing of the index is shown as a level of the engine, nor as a chip or a swatch beside a status.

### The file

```bash
python3 -I tools/extract_lean_claims.py          # -> data/laws/claims.json
python3 -I tools/extract_lean_claims.py --out -  # to standard output
```

It is made from the checkout's `lean/` alone, and made again at each refresh of the engine's data,
in the same step as the manifest (`data/engine/README.md`): run the line above and commit the file.
Nothing edits it by hand. A test holds it to a make of `lean/` as Git holds it at the file's own
stamp (`--at`), never the live `lean/`, so a landing of the Lean project that moves `lean/` turns
nothing red here; it skips, and says so, where that revision is not in the checkout.
`python3 -I tools/extract_lean_claims.py --check` does the same and says whether `lean/` has moved
since, from which revision to which (exit status 0 either way). The page always says the revision
the claims are of, and never that they are the newest. The file does not read the engine's
declarations: which IDs are pieces of the manifest is decided by the page against the Laws library.

```json
{
 "format": "cells.visualizer.lean_claims@1",
 "stamp": { "generator": "…", "read": "Read from the Lean project's index at a9e8ef78",
            "index": { "path": "lean/claims.json", "version": 1, "revision": "<40 hex digits>", "short": "a9e8ef78", "dirty": false, "commit": "…" },
            "registry": { "path": "lean/registry.json", "revision": null, "dirty": null } },
 "categories": { "membrane-transport": "Membrane transport and osmosis", "…": "…" },
 "totals": { "claims": 183, "formal": { "proved": 183 }, "numerical": { "checked": 177, "failed": 6 }, "biology": { "…": 0 }, "naming_no_id": 16, "ids_named": 117 },
 "named": { "cells.operator.moving_slot_division@1": ["moving-slot-charge", "moving-slot-rotors"], "…": [] },
 "claims": [
  { "id": "moving-slot-rotors", "title": "…", "category": "tissue-and-conservation", "about": ["cells.operator.moving_slot_division@1"],
    "formal": "proved", "numerical": "failed",
    "comparisons": [{ "id": "d513-moving-slot-rotors", "kind": "engine", "engine_revision": "<40>", "record_revision": "<40>", "pieces": ["cells.operator.moving_slot_division@1"] }],
    "result": "<numerical.result, whole and as the index writes it>",
    "biology": { "status": "open", "observable": "…", "unit": "rotors", "evidence": [], "pairs": 0 },
    "page": "lean/claims/moving-slot-rotors.md" }
 ]
}
```

- **The revision read** (`stamp.index`) is that of the newest commit that changed `lean/`, whose
  `lean/` the tool checks is the checkout's own, with nothing uncommitted under it. So the same
  `lean/` gives the same bytes whatever is committed after it, and a claim's page links at a commit
  of main's history. The tool refuses (exit status 2, nothing written) a checkout with no
  `lean/claims.json`, an index of another version than 1, a `lean/` with changes not committed, a
  claim listed twice, a claim with no page, and a comparison a claim names that the index does not
  hold.
- **The registry's revision** (`stamp.registry`) is `lean/registry.json`'s own `revision` and
  `dirty` where it records them, and null where it does not: the list then says "not recorded". A
  refreshed registry says nothing of whether a comparison was run again: each comparison's own
  revisions are what is shown for it.
- **A claim** carries its ID, title and topic (the index's `category`), the IDs `formal.about`
  names as written, its three statuses as written, each comparison's kind, its two revisions (a
  reference comparison records no engine revision, and none is made up) and the laws and operators
  it ran, its recorded result (`result`: the index's `numerical.result` whole, character for
  character, Markdown and all, never stripped, shortened or put in other words; null where the
  index holds none, and at 6d9511ac all 183 hold one), what the index states of
  its biology (the quantity and its unit, its finding, each cited work with its DOI or address, its
  stated uncertainty and its assessment, and how many paired studies it has) and its page's path.
- **`named`** is the lookup from each ID that `formal.about` names to the claims that name it.
- **The totals** count each claim once, by its ID, as the Lean project counts them: a claim that
  names several pieces counts once in any total over pieces. The view's `problemsOf`
  (`src/lenses/laws_claims.js`) refuses a file whose totals are not its claims' own, so counted,
  and a claim with no `result` member, or one that is neither text nor null.
- **Its version** stays `cells.visualizer.lean_claims@1` while members are only added: each
  comparison's `pieces` (16 December 2026) and each claim's `result` (21 December 2026, finding 10
  of the review of 20 December) were added so, and nothing a reader of the earlier members reads
  changed. A member changed or taken away moves it to `@2`.

### The join

A claim is about a piece where `formal.about` names the piece's full ID (the manifest's `id`)
exactly: no other spelling, no alias, and never a comparison's list of the pieces it exercised:
taking part in a comparison is no finding about a piece, and which piece gave which value is
what the recorded result says, in the Lean project's words. An ID it names that the manifest does not list as a piece
(at main 80b91d5e: two `cells.species_reaction` laws, and an operator the manifest no longer lists) is named in
words, as one the engine's declarations do not list as a piece.

### What the page says

- **A declared piece's card** has a part of its own, "Proofs in the Lean project", first after its
  facts and apart from its status. Its opening line gives the commit the viewer read `lean/` at, the
  Lean inventory's revision (and whether it is the engine shown here), and how many claims
  name the piece directly, with their counts in Lean and of numerical checks, a count of none never
  said and a failed count never left out. Then one line a claim: its title (which opens the claim's
  own card), "Lean proof: … · Numerical check: … · Biology: …" in the index's words and in one
  weight, where it was tested, each comparison apart ("Tested, each comparison apart:
  d513-moving-slot-rotors: engine 80b91d5e, recorded at 2dcceb16; …; the engine shown here is main
  …", with no word on whether a result holds at another revision), and a link to its page in the Lean
  project at the commit the viewer read `lean/` at. A failed check says that the claim's check
  failed and gives its recorded result whole, in the Lean project's words, as a quotation: which
  piece gave which value is what those words say. No piece is said to have failed because it took
  part in a comparison, and the viewer decides no fault of its own from the record; a piece a
  comparison ran that the claim does not name has nothing of the claim on its card. Only a failed
  claim with no recorded result (none at 6d9511ac) says instead that its comparisons ran several
  pieces and do not say which failed. A piece no claim names says "No direct Lean claim listed";
  "open" is said only of a claim that is open. The last line opens the list of every claim.
- **Three revisions, said apart, and the commit read** (finding 10 of the review of 20 December):
  1. *The engine shown here*: the revision of the engine's declarations the library is made
     from ("main 98439e4b"), from the manifest, never a literal.
  2. *The Lean inventory*: `lean/registry.json`'s own `revision` and `dirty`, the engine revision
     the Lean project took its inventory of laws and operators and its source lines from ("engine
     5597ed22, its tree with no changes"), said to be not the engine shown here (or the same
     revision, where it is) and not when a check ran; "not recorded" where the registry states
     none.
  3. *Each numerical run*: each comparison's own `engine_revision` and `record_revision`, by its
     ID ("d513-ideal-flux-sensitivity: engine 80b91d5e, recorded at 2dcceb16"), one comparison at a
     time, never two merged into one, even where they share both revisions.

  Beside them, *the commit the viewer read `lean/` at* (`stamp.index`), the one every link the
  viewer makes for a claim is pinned to (an address the record's own words hold is as they write
  it), is said to be when the words were read, and that reading the index again runs no check.
- **The list of every claim** (`select=laws:claims`) gives the revisions read and the totals, then
  every claim, those that name no piece of the manifest first and the rest by the index's topics,
  each with its three answers and what it is about: its pieces, or "No piece of the manifest", with
  the IDs it names that are not pieces. It names the pieces no claim names. The List finds each
  claim by a word of its title, its ID, a piece's ID or name in words ("moving slot division"), or
  its answers ("failed numerically", "biology disagrees"); opening the List reads the claims, as a
  card does (in the page's text form, once a card has read them).
- **A claim's own card** (`select=laws:claim/<id>`) gives its three answers as facts, what it is
  about and the revisions above, apart; then its recorded result ("Its numerical result, in the
  Lean project's words"), whole and unchanged, Markdown and all, its paragraphs as the index breaks
  them, with the revisions of the comparisons it was recorded for, a link to the full claim (its
  page in the Lean project, `lean/claims/<id>.md`, at the commit the viewer read `lean/` at; every
  claim has one, and the tool refuses an index with a claim that has none) and each link its words
  hold, an address relative to that page read there at the same commit, a full address as written;
  then each comparison with its own revisions and the pieces it ran (where a failed check has no
  recorded result and ran several, that it does not say which failed), its biology as the index
  states it (its finding, each cited work with its stated uncertainty, its assessment and its DOI
  or address, and its pairs of studies by count), the pieces it names (each opening its card) and
  its page in the Lean project. Every claim's card shows its result, checked or failed.
- **The ways to the list:** the star atlas's card ("Every Lean claim"), the List, each piece's
  proofs, and the Engine map's part with the Lean totals ("List every Lean claim in the Laws
  library"), whose totals stay as `tools/extract_architecture.py` makes them.
- **When it is read.** The map's page does not carry the file: it is published beside the page at
  `laws/claims.json` and read once, the first time a card of the library asks for it (a piece, a
  claim or the list), never as the page opens. While it is read a card says so, and where it cannot
  be read a card says that, never that no claim is listed. A read that fails is not asked for again
  while the page is open (the page's reader has already asked twice more by then), so a card drawn
  again never asks in a loop. A page for the disk carries it inside, and the Laws library standing
  alone carries it in its scene.
