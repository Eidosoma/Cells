# The Machines catalogue: the molecular machines of each species

Status: **written for the viewer, 17 November 2026**, for the Machines tab. The tab and its
catalogue were asked for on 17 November 2026: a catalogue of molecular machines by species,
gathered as the proteins were, in a design of its own. Decided 17 November 2026 (D209, main
`7538b0cd`): the tab is the first milestone (M0) of the engine's path for machines, a catalogue
with drawing levels labelled illustration; no machine was in the engine then, and the drawing levels
are the viewer's, not simulation detail (since then the engine has gained laws of some machines'
cycles, or of their class, and declared machines: on 22 December 2026 an ATP synthase as an
aggregate cycle, on 23 December 2026 a bacterial flagellar motor as an overdamped ion rotary
motor, and on 25 December 2026 a quinol oxidase as an aggregate cycle; their panels name them).

The catalogue says, for each machine a species' record names: what it is and does, which group it
stands in (what it does), what names it, how many a cell has and how big it is where a source says,
the proteins its species' own data marks with it, where it sits in the cell, and what Cells models
of it, as the record says. It never says that Cells models a machine unless the record does.

`schema/MACHINES.md` is the contract of one machine drawn closer (the flagellar motor). A machine
of the catalogue with such a file is the same machine: it keeps its file's id, so its page id is the
same in both views (`machine:<id>`).

## Files

| File | Made by | Holds |
| --- | --- | --- |
| `data/catalogue/measures/*.json` | `tools/measure_particle.py`, run by the viewer | The tool's own output for an entry, as written |
| `data/catalogue/overlay.json` | Hand | The groups; the units of the law inventory left out, with why; the measures it reads and the entries they rest on; the kinds of machine (id, label, group, a plain line, the record lines of what Cells models of it); for each species, the kinds its records name and where each is named, counted and sized |
| `data/catalogue/gather.json`, `data/catalogue/dossiers/<species>.json` | Hand, and `tools/gather_machines.py` (`schema/MACHINE_DOSSIERS.md`) | The kinds looked for, and for each species with a dossier file its machines, their proteins by tier, counts per cell from open papers, the entry the gathering would measure each from, and `by_protein`; read here, never written |
| `data/catalogue/structures/<species>.json` | Curated RCSB PDB search results | An experimental structure bench linked through `overlay.structure_benches`, with the taxonomy search, related depositions, the reference assembly and source annotations for its polymer entities |
| `data/catalogue/catalogue.json` | `tools/build_catalogue.py` (generated: do not edit) | The catalogue's core, which the page carries: the groups, the kinds (each with the species that have it), the records, the sources, the units' sizes, and `benches`, an index of the species' benches |
| `data/catalogue/benches/<species>.json` | `tools/build_catalogue.py` (generated: do not edit) | One species' bench (`cells.visualizer.machine_bench@1`): an entry for each of its machines, with what its records give and their sources; `by_protein`, its proteins' machines; and `none_found`, the machines its dossier looked for by family and found no candidate for (each with its reference, its rows part by part, the dossier's sentence and its sources); published beside the page at `catalogue/<species>.json` |

```bash
python3 tools/build_catalogue.py            # writes data/catalogue/catalogue.json
python3 tools/build_catalogue.py --check    # fails if the file is not what the tool writes
```

One catalogue for all species, with species' entries: a kind (the ribosome, the ATP synthase)
recurs across species, and what it is and does, its group and what the record says Cells models of
it are the kind's, said once; what names it, its count, its size and its proteins are the species',
each entry with its own sources. The page carries the catalogue's core in its scene as `catalogue`
(as the Laws library's list); each species' bench is a file beside the page, read once when that
bench is first shown (by the view, its List, the text page, or the atlas's way back to a protein's
machines), through `loadBeside`, as the atlas reads its shelves. A page for the disk carries every
bench inside it. While a bench is read the card says so; one that cannot be read says why in plain
words, and the tab goes on with the units of the law inventory. While it is read the view is not
`ready`: the viewer waits on it before it chooses what an address or a door names, so that a
machine, a part, a chain or a unit is chosen at its level on the bench laid out, and flown to, as
on a bench in hand; a choice made meanwhile (a unit pressed, the List) is chosen again once the
bench is laid out, and the camera sent to it goes to its new place. Decided 18 November 2026: with
eight dossiers the whole catalogue was about 1.2 MB, too much for every page to carry. The membrane units of
the law inventory are not in the file: the page reads them from the scene's protein units, as
the Protein atlas does ("Cells' N units"), and lists a unit for a species where that species' atlas
found its family there or found it built from another (for the inventory's own species, a unit that
names gene products). A unit that is no protein assembly (a leak, a permeability, a lumped
conductance, or a law that names no protein) is no machine: the overlay's `units_left_out` names
each with its reason, and the catalogue never holds it. The atlas keeps all its units, and the
catalogue never says their count.

A model system can supply a `view.machine_bench` in place of the last selected species' bench.
Each structure bench card describes a representative biological assembly and links its related
PDB entries. The first record in `structures` provides the measured assembly and its selectable
surface. Its chains carry the deposited entity's source organism and UniProt accession where
the archive has them. The Protein atlas cross-links only species-matched accessions held on its shelf.

## Rules

- **A kind** has an `id` (lower case, hyphens), a `label`, a `group` of the overlay's groups, a
  `plain` line in its own words (a machine file's own, where the kind has one) and `records`: the
  lines of the project's record that say what Cells models of it. A kind with `machine_file` has a
  file `data/machines/<species>.<id>.json` whose `id` is the kind's: the tool stops otherwise.
- **A record line** names a record of `records` (a file of the engine with `path`, `where` with its
  line, and the full `revision` it is read at, or a file of the viewer). It says only what that
  record states: FR-13's status ("No machine model of its own yet (D209)", its row and
  section read at main `3073b34e3`; for a kind of which the engine declares a machine, "No three-layer
  machine model of its own yet (D209)", the record's `status_declared`), and that it names the machine among those with no model, or that it does
  not name it ("not on the engine's plan"; where the engine declares a machine of such a kind, that
  FR-13's own is not on that plan, that none in its three layers is built and that the declared one is not such a machine); the map's
  own status of a part of the Cell view (the ribosomes: `cap.ribosomes`, read from the scene at run
  time). A line of a kind's own gives its
  `status` and `says`, written as "Decided <date> (<decision>): ..." in plain past tense. Today one
  kind has one: the ATP synthase, "FR-13's own: planned first, not built", on D209, which says that
  D193's law has since come to main (20 November 2026, 64565faa, as FR-13's row records), that the
  machine the engine declares is another, and that the machine M1 is to build is not built.
- **A line on a declared machine** (since 22 December 2026) is a kind's where the engine declares a
  runnable machine of that kind: `{ "machine": <record>, "label", "says" }`. Its record names the
  machine (`machine`, its ID) in its file (`path`, `where` "MACHINE_ID, line N") at a full
  `revision`, with the Engine view's part that holds it (`map_part`). The tool copies beside the
  record, as `declared`, what the engine's machines manifest (`data/engine/machines.json`,
  `cells.machines_manifest@1`) says of it: its form, that it runs, its models, the pieces it binds
  with their roles, and its standing with its scope and its record. The page says how it stands from
  that, by the one resolver (`machineStanding`, `signWords`), and never from a word written here;
  FR-13's line for the kind then says that FR-13's own machine, in three layers with a level of
  detail that changes, is not built, and that the declared machine is not such a machine. Both
  follow from the record, so another machine needs a record and a line, and no code: the flagellar
  motor came so, on 23 December 2026, and the quinol oxidase, on 25 December. The tool
  refuses a line that gives a `status`, that names a machine the manifest does not list as runnable
  in that file, that does not say its ID and its form, or that says a level the engine states
  neither for the machine nor for a piece it binds (`machine_line_problem`); the page leaves out a
  line whose record has no such copy. `says` tells which of the bound pieces its builders run and
  which they refuse, what the machine leaves out, and what its reference preparations give. They are no
  bench species' own, or, where one is (E. coli's cytochrome bo3), the line says the count it gives and
  that the enzyme itself is not modelled: no species' own machine is said to be. The bench's own card says, from the same
  records (`engineWords`), that nothing drawn on it is a machine of the engine, and names each
  declared machine with its form, and the panel that tells of it where the bench holds its kind.
- **A line on laws** (since 16 December 2026) is a kind's where the engine holds the machine's
  cycle, or the cycle of its class, in laws: `{ "laws": [<record>, ...], "label", "says" }`.
  Each of its records names one law (`law`, its ID) in its file (`path`, `where` "LAW_ID, line N")
  at a full `revision`, and the line of the engine's own record that names the machine or its
  class (`names`: `scope` "machine" or "class", `path`, `where` ending in its line, and the `words`
  there: the law's docstring, its library page, or the decision that names it). A link is never
  made from the look of a law's name: where no record of the engine names the machine or its
  class, the kind has no line on laws. A line whose records name a class is labelled "A law of its
  class" or "Laws of its class", says the class in the record's own scope words, and says that the
  law claims no organism's or machine's numbers where the record says so. `says` names each law by
  its ID, that the laws hold the machine in aggregate, as a population's rate, and are not a model
  of the machine itself, and, for a law from a model of mitochondria, that it claims nothing of
  any organism's own (the line stands on every bench that has the kind, a bacterium's too). Where
  it gives a recorded fact (came to main on a date, reviewed independently, no registered
  comparison named, the step law's pass at its comparison's third registration after two that
  failed: D439, D459, D463), it says that fact with its decision's number, or the record that
  holds it where no decision does (FR-13's row for the mitochondria laws' commit), never by a
  level word.
- **How a law stands** (since 17 December 2026) is not written in the catalogue: a line on laws
  has no `status`. The page says it law by law from the engine's standing file
  (`cells.standing_manifest@1`, carried in the Laws library's list, `data/laws/pieces.json`, as
  `standing`) by the one resolver the Laws library calls (`src/lenses/laws_standing.js`,
  `standingOf`): for a law it states, the engine's word with its scope in the engine's words and
  its record, as the Laws library's List gives them (`signWords`), and, where the file gives
  records for it, how many, each standing apart on the law's card; for one it does not, the
  resolver's words for that ("not stated: the engine's declarations give no level for it"). The
  line's detail counts its laws and those the engine states a level for. The resolver answers for
  the engine's IDs only, so a drawn machine never gains a level by a name. Each law is a door to
  its card in the Laws library ("Explore <ID> in the Laws atlas"), where its standing, records and
  proofs stand whole. The tool refuses a line on laws that gives a `status`, and one whose label or
  `says` carries a word of the standing file's vocabulary (`status_vocabulary`) that the file
  does not state for any of its laws (`record_line_problem`, given the standing file). It refuses
  any word of that vocabulary at all in what a machine's own file says Cells models of it
  (`modelled.text`, `closer_view_problem`): that sentence stands under these lines as the panel's
  "Its closer view", and alone in the Cell view, with no scope or record beside it, so it names
  the laws and leaves how each stands to the law's card. The
  catalogue test holds every line on laws, as the page shows it, to the resolver's words and to
  the same vocabulary rule, with planted faults, and a standing file changed in a copy moves the
  line with it. Every record is pinned at main `088e53f8e`; the catalogue test reads each
  cited line there, and skips that reading alone in a copy that holds no history. The tool refuses a line whose
  records name no law, are read at no full revision, give no naming line, are labelled against
  their scope, or that does not say each law's ID (`record_line_problem`); the page leaves out a
  line whose laws it does not hold, and lists each law's file and naming line among its sources. Where a kind has one, FR-13's line says that no model of the
  machine itself is built (a kind it names) or that a model of the machine itself is not on the
  engine's plan (one it does not), never that the engine has no model of it. Six kinds have one:
  the ATP synthase (D193's `cells.cycle.proton_coupled_atp_synthesis_cycle@1`, named M1's law in
  D209, and FR-82's and FR-86's synthase laws, whose library pages name ATP synthases), the
  flagellar motor (laws of its class: `cells.cycle.ion_rotary_step@1`, whose page names the
  bacterial flagellar motor among the rotary motors in membranes, and
  `cells.cycle.ion_rotary_serial@1`; neither claims a motor's numbers), complexes I, III and IV
  (the mitochondria lane's laws, whose docstrings begin "Complex I/III/IV on the cycle kind"; not
  FR-82's `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`, a type-II enzyme that pumps no
  protons, which is no complex I) and cytochrome bo3 (a law of its class: FR-82's general
  quinol:oxygen terminal oxidase; the Gene Ontology's term that names bo3 is a ubiquinol
  oxidase's). The V-ATPase and the
  chloroplast's ATP synthase have none: whether a general law counts for them is not settled. No
  line says that a machine is modelled, designed, qualified or judged.
- **What names it** is a capability's note in the species' file, of which the entry keeps the one
  sentence that names it, with that capability's sources; or a file of the viewer
  (`docs/CELL_STRUCTURES.md`: every cell has ribosomes); or, since 16 December 2026, the species'
  own Protein atlas (`named.families`: the InterPro families its
  `data/proteins/<species>/shelves.json` files proteins under, each counted over its lines, each
  holding at least one): "Its own Protein atlas files 10 under Alpha tubulin (IPR002452) and 10
  under Beta tubulin (IPR002453), the families of α- and β-tubulin". By that rule the microtubule
  (α- and β-tubulin) and the actin filament (the actin family, IPR004000, which holds the
  actin-related proteins too) stand on the human's, the mouse's, the fruit fly's, the thale cress's
  and the planarian's benches; by each bench's rule for its other machines, they are candidates by family on the planarian's
  (read by family: its card counts them so) and named by its own records on the others (read from their own reviewed
  entries); E. coli's, Syn3A's and M. pneumoniae's atlases file neither family,
  and the structure benches (Physarum, Haloferax) carry no families in their atlases. The filaments
  stand in a group of their own, the cell's skeleton.
- **A count** is a fact of the species' file, whole, with its sources, and what it counts where
  that is not the machine itself ("one at the foot of each flagellum").
- **A size** is read, never written here: a fact of the species' file that gives it (the attachment
  organelle's length), or the size the species' file states for a part of its cell
  (`cell.parts.ribosome`: the viewer's own measure from a structure, with its definition, its tool
  and its entries). The catalogue holds no second number of a size. Where neither is there, the
  machine has no size in hand and is drawn as a card. A width that no source gives and that a shape
  needs (the attachment organelle's) is the picture's choice, and the panel says so.
- **A measured size** (`shape: measured`) is the viewer's own measure from a Protein Data Bank
  entry's coordinates, made with `tools/measure_particle.py` by its definition:
  each body the ellipsoid of the same spread as its polymer atoms, the farthest atoms beside it.
  It gives the whole's widths and each part's widths, centre and axes in the measure's frame. It
  names its entry, its organism, the definition and the tool, and it never reads as the database's
  value. Where the structure is another organism's (a bacterium's ribosome drawn at E. coli's
  measure), the species' file's own words say so (`whose`, its part's `note`), and the panel gives
  them as written. It is read from the species' file where that file states the part (`cell.parts.ribosome`),
  and only otherwise from the tool's own output that the overlay's `measures` names (kept under
  `data/catalogue/measures/` as the tool wrote it; transitional where a species' file will state
  it). The overlay's own `sources` hold the entries, each CC0 1.0.
- **Its parts and chains.** The tool's machine mode (`--machine`) gives the whole, the named parts
  the overlay asks for (`--part NAME=ENTITY,ENTITY`, by the entry's entity ids) in a frame from
  one part's centre to another's, and each chain; with `--frame-along PART` (16 December 2026) that part's
  longest axis is the frame's x and the frame's y runs from the one part to the other made square to it, so that the
  machine lies along the tray on that part with the rest standing on it, and the card says which part lies along the
  tray (`laid_along`; the axonemal dynein's arm on its strip of doublet). The shape tool reads the same option from the
  measure's frame, so that a shape sits in it. A measure with `"opens": "shape"` (29 December 2026: the nucleosomes and DNA
  gyrase) is drawn at its Shape when it is chosen, not at its parts: its DNA is wound round its proteins, and an ellipsoid of
  the DNA's spread would hide them; the tool refuses any other value. With `--frame-turn ENTITY` (22 December 2026) y is the axis that an entity's
  like chains turn about, a channel's pore: the first chain is laid on each of the others by least squares, and there is an axis
  only where every such turn's lies within 2° of their mean and leaves one line in place; `--frame-up` (or `--frame-down`) names
  the residues, or the entity, that lie towards its upper (or lower) end, by UniProt's topology or what the protein is, and is
  refused where they lie at neither. No size moves with the frame. The channels, the paired carriers, the V-type ATPases,
  complex III, cytochrome b6f, photosystem II and the TOM complex stand so: a channel with the outside of the cell up, the
  receptor in the reticulum with the reticulum's inside up, the energy machines with the head's side up (the matrix, the stroma).
  A structure whose chains give no such axis (a sodium or calcium channel of one long chain, a carrier of one chain) stands on
  its own axes, and may lie over. A measure's spec in the overlay names its entry
  (and one beside it), its parts with their labels (and a hue of the page's palette for a part a
  visitor should tell apart), whether its chains are drawn, and its outline: its parts, or the
  whole where it has none. A measured machine's levels are Outline (its outline's bodies in its
  group's colour), Parts (each named part, `machine:<kind>:<part>`) and Subunits (each chain,
  `machine:<kind>:chain-<id>`, in its part's hue), each where it has them; chosen, it goes to its
  first level past the outline. Each part and chain has its own panel with "Back to the machine".
  A part may also be named by chains (`NAME=chains:A,B`, for an entry of one kind of chain: a
  connexon of a gap-junction channel); it then keeps its chains' ids, and its chains wear its
  shade. Where every chain of a machine is in a named part, a part is drawn as its chains, in the
  part's one colour, and chosen and named as the part (its outline too, in the group's colour): a
  part's own ellipsoid is its size, given in its panel, not its picture, since the ellipsoid of the
  same spread of chains that lie apart (the ATP synthase's peripheral stalk, b2 and δ) is a slab
  that hides the rest. The levels a machine offers come from its measure, and nothing assumes
  three is the most.
- **Whose structure.** A measure names the organism its entry is of (`of`). Where the species shown
  is of another, the words say so and that none of the species' own is in hand: "a structure of
  Homo sapiens (one of Schmidtea mediterranea: none in hand)". The entry and its organism come before any
  size, on every bench, in the machine's panel and in each part's (23 December 2026). Where the species' file
  has words of its own on it (`whose`), they follow the size, in place of "none in hand". Until a dated search of the Protein
  Data Bank by organism is written down for a machine, that is all they say of the species' own.
  A measure that leaves something of its entry out says what, in its `note` (the human 80S: RACK1,
  which the tool does not count among the subunits' chains). Where entries were compared, the
  measure's `chosen` says which was taken and why, as a dated decision (the overlay's alone; the
  page does not show it).
- **A piece drawn for the whole, and another organism's structure** (13 December 2026). Where no entry holds a whole machine,
  an entry that holds a piece of it may be measured, and the piece is drawn at its own size. Its measure's `note` then
  begins by saying so ("a piece of the machine, not the whole", "one core signalling unit, not the array") and says
  what of the machine is not in the entry and is not drawn; the species' entry takes a `label` that names the piece
  ("DNA polymerase III (its clamp loader and clamp)"), and the measure's `chosen` says why that entry. On E. coli's
  bench: the chemoreceptor array's one core unit, DNA polymerase III's clamp loader with a clamp, the Tat translocase's
  TatB and TatC, FtsH's membrane part inside its HflK and HflC cage, the degradosome's RNase E catalytic core, and a piece
  of the type 1 pilus's rod. Where no entry holds the species' own proteins together, a relative's complex may stand for
  them, named in the label and by the measure's `of` (UvrA and UvrB, of Mycobacterium tuberculosis); the panel then says
  whose structure it is, as under "Whose structure". A size is never scaled, joined or worked out from several entries.
- **A relative's size for the planarian's machines** (the owner's decision of 13 December 2026; the overlay's `borrowed_sizes`,
  which the catalogue's core carries). A machine the planarian's proteins make a candidate for by family may be drawn at the
  size of the best-characterised relative's structure: the species' entry names that structure's measure (`size.measure`), as
  its ribosome and its vault did before. Its panel says whose structure it is, as under "Whose structure", and adds the
  overlay's sentence that the size is an approximation for this species, of which the Protein Data Bank holds no structure
  (the gathering's search by its taxon, 17 November 2026). Its proteins stay candidates by family: for a dossier by family the
  builder joins no chain or part of the measured structure to a protein of the species. `borrowed_sizes.before` keeps what
  held until then (only the ribosome, the vault and five units took a relative's size); the organelles' rule for a general
  figure is unchanged. The first eight are the machines the human's bench had measured already: the proteasome, the ATP
  synthase, RNA polymerases I, II and III, complex I, the mitochondrial ribosome and the CMG helicase. With the twenty the
  human's bench took the same day (below), 28 of its 30 machines by family are drawn so; the nuclear pore and the axonemal
  dynein stayed cards. Since 16 December 2026 the pore is drawn too, as a ring with an opening (below).
- **A relative's size, for the units and the other benches** (22 December 2026: the owner asked for the shapes still
  missing, and the viewer lane read that as the units and the other benches too and set these rules, which extend the decision above). Whose structure is drawn, in this order: (1) of the species' own machine; (2) of the same machine or protein in another
  organism; and for a unit of the law inventory alone, (3) of the nearest member of the same protein family, or (4) where the
  unit names a current and no one protein, of one well-studied channel that carries such a current. Experimental structures only.
  What none of these fits honestly stays a card and says why. The size's first words say whose structure stands there, before any
  number (`borrowedWords` in `src/lenses/machines_card.js`): the entry, the organism, and that it is an approximation for the
  species (`borrowed_sizes.species.<species>.says`, one sentence each); in cases 3 and 4, first that it is not a structure of what
  the unit names, then which protein stands there and why (the unit's `stand_in`, below). A borrowed structure joins none of its
  chains to the species' own proteins (`joined_to` in the builder), never makes a candidate by family a part, and says nothing of
  what Cells models. Where the gathering picked an entry of the species' own that is not measured (it holds a part, or too few of
  its proteins' residues), the size says so by its entry, and never that none is in hand. The builder refuses a relative's size for
  a machine that no protein of the species is named with: on the thale cress's bench the TOM complex, dynactin, axonemal dynein and
  myosin II stay cards for that, and cytoplasmic dynein because only its light chains are named (`no_size`).
- **Which entry, on the other benches** (22 December 2026). The species' own first: the mouse's complexes I (7PSA), III (7O3H) and IV
  (8PW6, out of a respirasome) and V-type ATPase (9BRS); the fruit fly's RNA polymerase II (9MU7), complex I (8B9Z), TOM complex
  (9ETM), CMG helicase (6RAY) and origin recognition complex (7JK6); the thale cress's mitochondrial ribosome (6XYW), complexes I
  and III (8BPX, one entry, each without the other), nuclear pore (9SOB, a model at 35 Å), V-type ATPase (36QU), photosystems I
  (8J6Z) and II (9I4T) and Rubisco (9L58). A dossier's rule on how much of its proteins an entry holds counts the proteins it names
  and their whole length, so it passes over whole machines whose proteins lose a leader or are the plastid's own (the thale
  cress's atlas holds none of those); these are measured, each with its reason (`chosen`). Then the nearest relative: spinach's
  chloroplast ATP synthase (6FKF) and cytochrome b6f (9ES7), white mustard's plastid ribosome (31VK), baker's yeast's TIM23 core
  (8SCX, on the human's bench too: no animal's is known), the alga's axonemal dynein; else the human's, already measured.
- **The two small bacteria** (22 December 2026): each machine at the measure of E. coli's, the reference their dossiers look by,
  but where that would show mostly proteins they are not found to have. So FtsH is drawn alone (7WI4, its part inside the cell),
  without the cage of HflK and HflC that E. coli's bench draws (7VHP); and the RNA degradosome stays a card (`no_size`), for its
  one piece in hand is of RNase E, for which neither has a candidate. *M. pneumoniae*'s own entries of its RNA polymerase (9SL7,
  9SL5) and its translocon (9SLF, 9SLC) hold models, for the translocon a predicted one by the entries' own record, set as rigid
  bodies into maps of whole cells: their shape is no measurement, so E. coli's stands, and the size says why
  (`size.own_not_taken`, which the builder refuses beside a size of the species' own).
- **A repeat along an axis** (`size.shape: "repeat"`, 16 December 2026): a filament, drawn as a
  stretch of its repeat. The tool's repeat mode (`tools/measure_particle.py --repeat UNIT NEXT
  [--along NEXT_ALONG]`) fits, by least squares on the alpha carbons the unit's chains share with
  the next unit's, the screw that carries one onto the other: its axis, its rise along it and its
  twist about it; where `--along` names the next unit along the filament while the screw goes round
  it (a microtubule's next protofilament), that step too. It gives the unit as the ellipsoid of the
  same spread as its atoms, in a frame whose y runs along the axis and whose x runs out to the unit,
  the filament's width (twice its farthest atom's distance from the axis) and opening (twice the
  nearest's), each beside the middle 98% of its atoms, and the entry's own helical record beside
  them. The overlay's measure names the unit (`unit`, the words the card uses) and the stretch drawn
  (`stretch.count`: units, or steps along); the size carries the count, how many steps the screw
  takes round the filament (`around`, where it closes in a whole number of turns: a microtubule's 13
  protofilaments) and the stretch's length, the count of the step, never written apart. The page
  lays the units by the screw (`repeatBodies`), the filament lying along the tray; a stretch whose
  stated length is not its count of steps, or whose unit or screw is missing, is no shape. It is
  drawn as a measured machine's chains are: its units among the bench's instanced outlines, at the
  detail the bench's other machines set (the units never count towards it, so a stretch never
  coarsens their outlines), and lit when chosen; no unit has a panel of its own, and it has no
  levels and no Shape level. Its card says it is a stretch of so many repeats of a filament that
  runs far longer. The microtubule: 7SJ7 (13 protofilaments of recombinant human tubulin), its unit
  a dimer of one α- and one β-tubulin (chains H and A), the next round the tube I and C (0.97 nm up,
  27.75° round), the next along B and K (8.16 nm, the step of the unit's centre); twelve repeats along each
  protofilament, 156 dimers, 97.9 nm, with the seam where the thirteenth protofilament meets the first. The actin
  filament: 8V2O (human smooth-muscle γ-actin), its unit a subunit (A), the next B (2.76 nm, 166.66°
  round); 36 subunits, 99.2 nm. Both are drawn at the human structures' measure on every bench that
  has them, said as another organism's, and an approximation for the species, on each other bench.
- **A ring with an opening** (`size.shape: "ring"`, 16 December 2026): a machine deposited as one unit of a ring, whose
  copies the entry's first assembly places round one axis (the nuclear pore's eight spokes). The tool's ring mode
  (`tools/measure_particle.py --ring`) finds the axis the assembly's operators turn about (they must turn about one axis and
  leave it in place) and gives, from the unit's polymer atoms, the ring's width across (twice the farthest atom's distance
  from the axis), its opening (twice the nearest's) and its height along the axis, each beside the middle 98% of the atoms;
  the copies are never built, and a place the entry lists twice is one copy. The overlay's measure names the models it is read from (`models`) and the one it is drawn at
  (`entry`): a ring is never drawn at a size worked out from several models. The size carries the drawn model's three
  numbers, each model's, and the range they span with the model at each end (`range`), and the panel gives the range
  first, as an indication from models, then each model, then what is drawn. The bench draws it as the closer view's own
  ring (`machine_parts.js`, `ringGeometry`), its axis upright, at its size; a ring with no opening narrower than itself
  is no shape (`shapeOf` gives none). It has no levels and no Shape level. The nuclear pore on the human's bench and, at
  the relative's size, on the planarian's: 7R5K (the pore of isolated nuclear envelopes, constricted: 149.9 nm across,
  41.1 open, 72.2 tall), 7R5J (the pore in cells, dilated: 159.7, 53.1, 76.5; the one drawn) and 5A9Q (an earlier model of
  its scaffold alone: 121.5, 73.4, 71.4); its catalogue entry, 9AAV (the basket alone), stays the gathering's pick,
  not measured.
- **The catalogue's folder** (`data/catalogue/`): 19,278,824 bytes on 16 December 2026, with the axonemal dynein's arm (18,995,181
  with the nuclear pore's ring, before it). Decided that day: it may grow
  past the earlier bound of about 20 MB for one committed set; what counts is that the bench is fast for the visitor, who
  fetches a bench's file when its bench opens and a shape pack when a machine in it is drawn, and nothing else of it.
- **The second round of 13 December 2026.** Twenty machines that were cards on the human's bench are measured from its
  dossier's own picks with its dossier's calls, each as its whole and its chains (complexes II, III and IV, TRiC, the V-type
  ATPase, Sec61, the oligosaccharyltransferase, the signal recognition particle, the EMC, the TOM and TIM22 complexes,
  cytoplasmic dynein, dynactin, myosin II, the origin recognition complex, cohesin, condensin, the RNA exosome, Mediator and
  the spliceosome); where the pick holds a piece (the gathering marks it as holding less than 70 per cent of its proteins'
  residues, or the dossier's call leaves chains of the entry out), the measure's `note` says so, and four take a label that
  names the piece (myosin II's heads, the spliceosome's core of one state, cohesin's and condensin's head ends). Eighteen more
  units of the law inventory take a size from an entry that holds the human protein the unit names, chosen by hand from
  a search by its UniProt accession (never a domain alone, and not always the best-resolved entry found;
  `unit_sizes.units`); `unit_sizes.no_size` says, for each unit that stays a card, why, and the unit's panel gives that
  sentence (sixteen until 22 December 2026, none since). E. coli's bench gains a tray, Dividing
  the cell (the group `dividing`), with a four-subunit piece of an FtsZ filament, said to be a piece.
- **Where its membrane lies.** A measure's spec may name its part in the membrane (`membrane`:
  the ATP synthase's ring), where its frame runs along the machine's axis (from the ring to the
  head). Chosen at its parts, the machine then stands in a thin, see-through slab, labelled an
  illustration: centred on that part, as thick as that part's farthest atoms reach along the axis
  (`membraneOf` in `src/lenses/machines_layout.js`; the panel gives the number), and across, the
  room of its tray round it. No entry holds a membrane: the slab says where the ring stands, not a
  membrane's measured thickness.
- **The dossiers.** A machine a species' dossier names is on that species' bench, after the
  overlay's own entries (E. coli 21, the human 32 beside its units). Since 13 December 2026 E. coli's bench holds 23:
  the rod of its type 1 pilus and its porins, which its species' file names and its dossier does not look for, are kinds of
  the overlay's own. Where the overlay lists the
  machine too, its entry stands as decided, and the dossier adds what the overlay does not say:
  - *What names it*: the overlay's (a capability of the species' file, a record of the viewer)
    is "Named by", the dossier's sentence on the Gene Ontology and UniProt "Also named by"; where
    the overlay names nothing, the dossier's is "Named by".
  - *Its proteins by tier*: the panel lists them in three lists, said as such: "Its parts, held by
    the structure" (`part`), "Its parts by UniProt's keyword, not held by the structure" (`part by
    keyword`) and "Named with it by the Gene Ontology alone" (`named`), each with its UniProt
    link; they feed the search. A set the species' own data marks stays its door into the atlas.
  - *Its count*: the species' file's fact where the overlay names one, else the dossier's: a fact
    of the species' file it points to, or an open paper's number with what it counts, in what
    cell, the paper and its section and paragraph.
  - *The gathering's pick*: where the dossier would measure it from another entry than its size
    is measured from, or where it has no size, the panel names that entry beside it.
  - *Its kind*: a kind only the dossiers name takes gather.json's label, group and plain line, and
    FR-13's line (it names the machine as absent where the overlay says so, `absent_as`; else it
    does not name it). The groups `dna`, `folding` and `traffic` are the overlay's since 17
    November 2026, each with a colour no other tray has.
  - *The way to and from the atlas*: a measured part names the genes the overlay groups in it
    (`genes`, from the dossier's rows), and carries their proteins; where the measured entry is the
    dossier's own, each chain carries the protein its entity is, by the dossier's reading of the
    entry. A chain's panel opens the Protein atlas on its protein (the door's `find`: the atlas's
    own search, then its own reveal). The catalogue carries `by_protein` per species, and a protein
    of the atlas offers the machines its dossier makes it a part of, or names it with.
  - *A machine that stays a card* says why in one line (`no_size`, a dated decision): the human's
    nuclear pore did from 17 November to 16 December 2026 (its entry an integrative model holding about a third of its
    proteins; since then a ring, above); five of the thale cress's do since 22 December 2026 (above).
- **The eight dossiers** (since 18 November 2026: E. coli, the human, the mouse, the fruit fly and the
  thale cress by their own reviewed entries; the planarian, Syn3A and M. pneumoniae by family).
  What the panel says of each, each said as what it is and with its source:
  - *A species by family.* Its proteins are candidates by their family (InterPro) for parts of the
    reference's machine, never the machine's parts: "Candidates by family, not its parts", and
    "What was looked for, part by part", with the answer for each part in the dossier schema's
    words (candidates; not in the table, which says what the table holds, not that the species
    lacks the protein; cannot tell; no family signature). Where the species' own data marks the
    machine's proteins, both sets side by side. The species' own records keep their place above
    the dossier's ("Named by", FR-13's line). Nothing of the species names the machine by its
    family route, so that line is "Looked for, by family", never "Named by": the panel writes it
    from the dossier's rows, part by part, with the dossier's own counts (the species' candidates,
    the parts they stand for, and the parts not in the table, that it cannot tell of, and with no
    family signature).
  - *Looked for, no candidate found.* A machine that only the family route names and for which it
    found no candidate is not on the bench: in no count, no tray and none of the List's groups. The
    bench's `none_found` lists it, and the card and the List give it under its own heading,
    "Looked for by family, no candidate found", with the dossier's caveat (this says what the
    species' table holds, not that the species lacks the machine), each with its reference
    machine; the card's search and the List's find it there, and its panel says what was looked
    for, part by part. A machine the species' own file or record names stays on the bench, whatever
    the family route found (Syn3A's ribosome, RNA polymerase, ATP synthase, translocon, FtsH and
    Lon; M. pneumoniae's attachment organelle). Since 18 November 2026: the planarian 30 machines
    and 1 apart, Syn3A 9 and 10, M. pneumoniae 11 and 9.
  - *A candidate by family on the bench* says so on its card's face, in words ("candidates for 22
    of 32 parts, by family"), and in the List beside its name; the card counts the machines the
    species' own records name and the candidates by family apart. No dash, outline or status
    colour marks it: those are the page's statuses.
  - *A protein's door from the atlas* says what its dossier makes it: "It is a part of the …", "It
    is a part, by UniProt's keyword, of the …", "It is named with the …", or "It is a candidate, by
    its family, for a part of Human's proteasome"; a tier these words do not know has no door.
  - *Plain words.* A dossier's sentence reaches a panel without a file's or a field's name: the
    tool rewrites the few that hold one (each rewrite exact) and stops on any other, and a source
    that is a file of the tree is named in words, the file standing in the panel's list of files.
  - *PaxDb's abundance*: parts per million of one whole-organism dataset, named, as that database
    gives them; no count of copies.
  - *UniProt's SUBUNIT sentences*, in quotation marks, as UniProt's: not a count of copies.
  - *Sub-assemblies* by the Gene Ontology's narrower terms, and UniProt's fractions (complex I).
  - *The pick*, with its entry's own title, and where it holds other complexes, that it does, and how
    many of its entities a measure would leave out; *a structure elsewhere*, named as another
    organism's, where the species has none of its own; *entries left out*, and why.
  - *A count per cell* as the paper writes it (its power of ten kept: "1064 × 10^4"), what it counts,
    in what cell, the paper and its place, and whom it cites; several conditions, each with its own,
    none picked. The viewer multiplies nothing.
  The group `light` ("Capturing light", from gather.json) has a tray of its own, in the chloroplast's
  green; copying and mending DNA took the Golgi's pink.
- **Forms the Complex Portal curates** (since 19 November 2026; rule and exceptions in `schema/MACHINE_DOSSIERS.md`, "Forms").
  The Complex Portal's entries that fit a kind stand beneath it as lines of its panel (`gathered.forms` of its entry), under the
  head "Forms the Complex Portal curates" with how many there are; the first four stand and the rest open by a press. Each line
  gives the entry's own name, its identifier (a link to its page at the Complex Portal), how many proteins it holds and how many of
  the machine's parts they are, its stoichiometry where it gives one, and its evidence in the portal's own term with one plain
  line (an inferred entry says "Inferred" first and names the species it is taken from). A form is never a machine: it makes no
  kind, no marker on a bench and no count of machines. Where its stoichiometry differs from a count the panel shows, both stand,
  each with its source; nothing is reconciled by the page. The portal stands among the sources (CC0 1.0, as its 2022 paper states;
  taken as enough by the decision of 18 November 2026), through the licence test as it stands. The human's, E. coli's, the mouse's and
  the fruit fly's benches carry forms; each bench's file grows by what the panel shows and no more.
- **The vault** (`vault`, the 54th kind, in the group `unknown`, "Particles whose job is not known", the tray colour the page's
  cytoplasm blue). It is a named exception to how a kind is identified (the Gene Ontology has no term for it and UniProt no
  keyword): its proteins stand on three footings, each said in its own words on the card and never mixed (by the record, named by
  a reviewed UniProt entry, by family alone; `schema/MACHINE_DOSSIERS.md`, "The vault"). It stands on the human's, the mouse's
  and the planarian's benches; where no signature is found in a species it is not on that bench, and the panel that names it
  there says what was looked for and that this is not an absence. Its size and shape are the viewer's own measure and surface of
  Protein Data Bank entry 9MXV, a human vault; the card gives the Complex Portal's, the preprint's and the viewer's sizes side by
  side. A bioRxiv preprint (not peer reviewed) on prokaryotic vaults is named in one passage of its card, each number with its
  place in the preprint; no prokaryotic vault stands on any bench, and nothing of the preprint's figures is drawn. Each protein
  of the vault leads to its line in the Protein atlas and back.
- **Organelles** (since 20 November 2026). A kind of a group that `stands: "shelf"` (the overlay's `organelles`, "Organelles") is an
  organelle and no machine: its species' entry goes to the bench's own list `organelles`, beside `entries`, never into a tray or a
  count of machines (the core's index gives `organelles: n` beside `machines`); its page id is `organelle:<kind>`.
  - *What names it*: `named: { part, words }`, a part its species' file's `cell.parts` holds (`nucleus`, or one of `organelles`);
    the tool stops otherwise.
  - *Its size*: a fact of the species' file, whole (`size: { fact, shape, ... }`), or the size the file states for that part of its
    cell (`size: { part, shape }`, `cell.parts.organelle_sizes`); the shape one of `sphere` (`across_um`; for a coated
    vesicle `coat_nm` with `inside_nm`, the coat's thickness and the width of the vesicle inside it) and `lens` (`across_um`), `stack`
    (`across_um`, a cisterna; `tall_um` and `cisternae` where the source gives them), `capsule` (`across_um`, `long_um`), `sheet`
    (`thick_nm`), `tubule` (`thick_nm`, a tubule's own width in a network of them), `helix` (`thick_nm`, `long_um`, a filament;
    `radius_um` with `pitch_um` where the source gives its turn) and `layers` (`layers`, from the inside out, each a `membrane`, a
    `wall` or a `gap` with its `label` and `thick_nm`; a gap may be `what_is_left_of` a width the source states once the layers it
    also states are taken from it, and is then said to be worked out here). Every number stands in the fact's words
    (the tool stops otherwise); a fact says the cell type and species the paper measured in its own words. A range is drawn at its
    middle and says so. `what` (words, no number) says what the number is where the model takes it as another measure (a sheet's
    bilayer separation drawn as its thickness), and where it is a limit, a smallest or a largest, or two papers' numbers joined.
    `between` ({ key: words }, no number) says what the two numbers of a key are where they are no source's range: E. coli's
    flagellum is drawn half-way between two papers' widths, which disagree. No size: `no_size`, a dated line of what was looked for, and a card on the shelf.
  - *Where a size comes from* (the viewer lane's rule for every shelf, 23 December 2026, after the owner asked for the shapes still
    missing and for the shelf to be as near to scale as it can be). Looked for in this order, and the first found is drawn:
    1. one measured in the species' own cells, the cell type named: a fact of its species' file;
    2. the same in a paper under a non-commercial licence: *a held size*, below. A number from a closed paper, or read only in an
       abstract, is not used at all;
    3. one measured in a close relative (another insect, another flowering plant, another slime mould, another haloarchaeon):
       `size: { relative, ... }`, an entry of the overlay's `relatives_sizes`, with the species measured in `of`
       (or a fact of the species' own file that states it, with `of` beside it: the planarian's rhabdite);
    4. a general figure from an open reference, for the widest group its words reach: `size: { figure, ... }`, an entry of the
       overlay's `general_figures`, or a fact of a species' file whose words say it is general (the human's); `of` names the group.
    New ones of the last two go into no species' file. Whose size it is, by the words of `of`, stands before the first number wherever
    a shelf's size is read (23 December 2026): in the panel and in the List's and the text page's line; and in few words
    ("Dictyostelium's", "a general figure") in a name's tooltip, in the one name a phone's bench has for the shelf, and on the
    rail's mark for what is chosen (a patch or a ribbon, whose width no source gives, is marked "as drawn" there). Each entry of
    the overlay holds the source's own words (`value`) and, for each species it serves, the words its panel begins with (`for`):
    what it is, that it is not a measurement of that species (`shelves.<species>.whose` names it), and when one of its own was
    looked for. The builder refuses an entry whose words do not say so, and the panel marks it "A
    relative's size" or "A general figure" beside its title. Until 23 December 2026 a figure that names no species stood on the
    human's shelf alone, and the others had cards.
  - *A card* stands on a shelf only where none of the four is found or where any size would mislead; it says what was looked for and
    when. Haloferax's possible storage granule is one: what it holds is unknown.
  - *A model named for one species* (`illustration`, on the entry): where the Cell view's own model does not suit the cell (a fly's or a
    plant's Golgi apparatus is separate stacks and no ribbon; a reticulum measured as tubules), the entry names a simple model.
  - *A length with no width*: `size.width_choice` says in words that the width drawn is the picture's choice (the rhabdite's:
    one paper gives another planarian's length and no width). The number drawn is then never given as a size, in the panel, the
    names on the shelf or the text page.
  - *What Cells models of it*: a record `{ map: <the map's part> }`, read from the scene at run time (its status, the map's own words
    in quotation marks, the files it rests on); the kind's `map_part` names that part, its door into the Cell view and the Cell view's
    door back ("Show it on the Machines shelf"). An organelle the Cell view draws as scenery (the chloroplast, the vacuole) has no
    record, and its panel says so.
  - *How it is drawn*: the Cell view's own model of it where there is one, built by the Cell view's builders
    (`src/lenses/machines_shelf.js`, `MODELS`; on a shelf whose models were in place before 23 December 2026 (the overlay's
    `shelves`, `whole`; the bench's `shelf_whole`), with every face, within 64 draws and 240,000 triangles; on any other with fewer, so that a bench with its shelf
    in view keeps the bench's own ceiling, `shelfCeiling`; above Standard, `docs/FLUX_AND_LOOK.md`, section 13, every shelf
    has every face and the ceilings are the levels', `src/lenses/machines_levels.js`: the nucleus, the reticulum, the Golgi, a mitochondrion, the chloroplast, and a centriole,
    one barrel of the centrosome the Cell view draws as scenery) and scaled so that the one measure its size sets (a width, a sheet's
    thickness, a cisterna's width, a barrel's width and length) is the source's; every other proportion is the Cell view's, and the
    panel says so. An illustration.
  - *A held size* (the owner's ruling of 20 November 2026: numbers from papers under non-commercial licences may be cited in the
    project's files and may set how a thing is drawn, and are not shown in the page). `size: { held, shape, across_um, fact?, fact_why? }`
    names an entry of `data/catalogue/held_sizes.json` (`cells.visualizer.held_sizes@1`: the paper's number as read, by whom and
    where, its source of class `non-commercial`, and the working, said as ours, to `drawn_um`). The tool checks the drawn size against
    it and writes into the bench only the size drawn, the held file's words for its basis and its path; the panel says "Drawn about
    … across, <words>, on a published measurement that the project's files cite and this page does not show", links the held file at
    the viewer's revision, and gives a permissive source's own measure where the entry names a `fact`, with why the picture differs.
    No file the page carries holds the held paper's numbers, name or source (`tests/licence_classes.test.mjs`). A held capsule (a
    centriole) gives its length too (`long_um`, the held file's `drawn_long_um`); any other shape's numbers stand in the held file
    under `drawn`, by the names above (a sheet's `thick_nm`).
  - *A simple model*: an organelle the Cell view has no model of is named by the species' file's `cell.parts.shelf`, a list the Cell
    view does not read, and stands as a simple model of its own (`SIMPLE`, asked for on 20 November 2026: no flat cards), at its
    size: a sphere of one or two membranes cut open over a darker lumen (a lysosome, a peroxisome, an autophagosome; an egg shape where the source gives a length and a width), a sphere with
    knobs for its coat (a COPI vesicle), a sphere in an open cage of ribs as deep as its coat is thick (a clathrin-coated vesicle), a sphere with short tubules (an endocytic vesicle), a body pointed at both ends (a
    rhabdite), a plain sphere (a lipid droplet). It claims no structure beyond its plain line and its source; the panel says which
    part is the source's size and which the picture's choice. Where one number does not set the whole, the model is made at the size
    itself (`AT_SIZE`, 23 December 2026): a separate Golgi stack at its width, its height and its cisternae; a patch of the network of
    tubules at their width, or of sheets at their thickness; a filament at its thickness, its length and its turn; an envelope at each
    layer's thickness; a nucleoid; a plant's vacuole. A thing too thin to press has a body round it that is met by a press and never
    drawn. A kind with none there stands as a plain sphere, or a capsule where its size gives a length.
  - *The small organelles' plank*: an organelle no longer than 1.5 µm at its longest (`SHELF.small`) stands on a plank of its own
    between the bench and the shelf, with a stop of its own; the loupe is offered beside the shelf's organelles only. Where
    every one is that small (M. pneumoniae's and Syn3A's one membrane) there is one plank, the shelf's, close behind the bench: its
    stop stands a little farther out than the bench's, and it has no stop of the small ones and no loupe.
  - *A bacterium's cell structures* (23 December 2026: the owner asked for the shelves of E. coli, M. pneumoniae and Syn3A; what stands
    on them is the viewer lane's choice). Their rows are organelles in the file's sense (`organelle:<kind>`, `cell.parts.shelf`) and in
    no word of the page: the overlay's `shelves.<species>` gives what the shelf is called (`label`, "Cell structures") and a line on
    what is on it and what is not (`plain`), which stand in the bench as `shelf_label` and `shelf_plain`. E. coli has its nucleoid,
    one flagellum and a patch of its envelope; M. pneumoniae and Syn3A a patch of their one membrane. Nothing stands twice: the
    flagellar motor, the type 1 pilus, the chemoreceptor array and M. pneumoniae's attachment organelle are the bench's, and the
    shelf's words say so. No nucleoid is drawn for the last two, whose DNA fills the cell. `cell_has` on a kind says what the Cell view
    draws of it on the whole cell, since the shelf's model is one of its own.
  - *A filament's helix from the species' file* (`size.form`): the form of the cell's thread by its id (`cell.parts.appendages`,
    `forms`; schema/SPECIES.md), whose radius, pitch, hand and sources are read there and written nowhere else. `hand` ("left" or
    "right") is said and drawn where a source's words give it.
  - *Where machines sit in it*: not stated. The catalogue states no `where` for a machine, so no organelle lists machines.
- **Its shape** (`size.surface`, `schema/MACHINE_SHAPES.md`). Where a shape file is published for a
  measured size (`data/catalogue/shapes/<the measure's file name>`, the species' own, or for a size
  a species' file draws at another's measure, the shape of that same entry: Syn3A's and M.
  pneumoniae's ribosomes take E. coli's; a unit's size the same, by its measure), the size names it: its file as published
  (`shapes/<name>.json`), whose it is, its entry and assembly, its definition and setting (a chain
  at 1.0 nm; a ribosome's subunits as solids at 1.6 nm; where a file was made coarser to hold its
  budget, both widths) and its triangles. Every measured machine and unit has one since 18
  November 2026: E. coli's six (and seventeen more since 13 December 2026: every machine of its bench), the human's nine (the vault's since 19 November 2026; twenty more since 13 December 2026), and the animals' 80S and five units (eighteen more since 13 December 2026, five since 22 December 2026) and the twenty-one
  that fill the other benches (the mouse's, the fruit fly's, the thale cress's and their relatives', and E. coli's FtsH alone, 22
  December 2026). The builder stops where
  the shape's entry is not the measured one, or a surface names a chain or part the size does not.
  The page asks for a shape file only where the size names one, through the pack it is published in (since 13 December
  2026: the page's `catalogue.shape_packs`, `schema/MACHINE_SHAPES.md`). On every bench, a chosen machine at
  Shape stays within the ceiling: the bench's cost plus its heaviest shape (the innexin channel's
  11,680 triangles; on E. coli's, the chemoreceptor core unit's 11,760) is held by the tests.
- **A label of the species' own.** Where a species' dossier names a machine by one term that adds a
  numeral to the kind's label, the species' entry takes it: the human's RNA polymerase is "RNA
  polymerase II" (the Gene Ontology's "RNA polymerase II, core complex"), beside I and III.
- **Parts are sub-assemblies, subunits are chains** (decided 17 November 2026). A measured
  machine's Parts are the handful of sub-assemblies a textbook names, each the set of genes the
  dossier's rows give it and in its own hue (the proteasome's core particle, base and lid, as the
  Gene Ontology's terms on the rows group them; the ATP synthase's head, stalks, ring and foot, as
  UniProt names its subunits); where the rows give none, the machine has no Parts: its whole, then
  its chains. The measure's `chosen` says what the grouping follows.
- **A unit of the law inventory with a size** (`unit_sizes`). A unit takes the size of a structure of its own protein, of any
  organism, or, where a species' atlas finds it built from another family, of a structure of that family (17 November 2026); the
  page picks by the atlas's finding (the inventory's own species counts as "found"). The sizes stand on the benches of
  `unit_sizes.species`, the animals' and the thale cress's; the units of the other species stay cards. Where the atlas names
  reference structures for a unit, the measure is of one of them or of the unit's own protein (`unit.U41`: human SERCA2, the
  unit's UniProt entry, where the atlas names rabbit SERCA1a).
  Since 22 December 2026 a unit with no structure of its own protein may be drawn at a relative's, its **stand-in**: the overlay's
  value is then `{ measure, stand_in: { for, not, stands, why } }`, where `for` is `family` (the nearest member of the protein's
  family; chosen by a search of the Protein Data Bank by the protein's sequence, 22 December 2026) or `current` (one channel that
  carries the current the unit names), `not` is what the structure is not of, `stands` what it is of, and `why` the reason. The
  builder refuses a stand-in that leaves one out. The panel begins "This is not a structure of <not>. What stands here is
  <stands>", its note and a chip say it again, and so does each part's panel. Sixteen units have one: Kv1.1, Kv1.4, Kv1.5 and
  Kv1.6 (Kv1.2, 3LUT), Kv2.2 (Kv2.1, 9O10), Kv3.2, Kv3.3 and Kv3.4 (Kv3.1, 7PHH), HCN2 (HCN4, 6GYN), the connexin 45 and
  connexin 40/37 channels (the sheep's connexin 50, 7JJP; the worm's innexin 6, 5H1R, where a species builds its junctions of
  innexins), and five that name a current: the native sodium current (NaV1.2, 6J8E), the A-type potassium current (Kv4.2 with its
  partners, 7E8H), the native L-type (CaV1.2, 8WE6) and high-voltage-activated (CaV2.2, 7MIY) calcium currents, and the
  calcium-activated potassium channel left open between BK and SK (BK, 6V38). Kir2.1 (7ZDZ) and the NKCC cotransporter (NKCC1,
  9C0H) took their own proteins' the same day.
  The builder resolves each into the same measured size as a kind's, under `unit_sizes.units.<unit>.<finding>`; a stand-in whose
  measure another unit carries is not written twice, but names that unit (`{ as, finding, stand_in }`), and the page
  (`Catalogue.unitSize`) reads that unit's size with the stand-in's own words.
- **A machine named by its own protein.** Where the species' file does not name a machine, a
  protein of the species' own catalogue (`data/proteins/<species>/proteins.tsv`) whose entry names
  it may (`named.protein`), with the catalogue's UniProt source.
- **Its proteins** are those of the species' own data that carry a mark with the machine's name
  (`complex` for E. coli, by the Gene Ontology; `complex` for Syn3A, by the genome record's product
  names; `where` for M. pneumoniae's attachment organelle, by UniProt), with the mark's own words on
  how it is given. They are not called subunits unless a source says so. No protein is matched by
  its name here.
- **Sources** are copied from the species' files with their terms (`text`, `doi`, `licence`,
  `class`, `accessed`). Whatever names, counts or sizes a machine rests on a permissive source
  (`tests/licence_classes.test.mjs`).
- **The file holds no clock time**, so the same inputs give the same bytes, and
  `tests/machine_catalogue.test.mjs` holds the file to what the tool writes.

A structure bench can also declare a microscopy shelf in its source JSON under `shelf`. Its label describes the collection, for example *Organelles* or *Cell structures*. Each row gives an id, label, species-specific description and source keys from that shelf. A sized row names its illustration and its dimensions with units and one basis: an evidence statement of its own (`text`), or, where none is found, a relative's size, a general figure or a held size as above. A row lacking a dimension records which one in `no_size` and appears as a card. Generated shelf items use the existing `organelle:<id>` selection and scale rail. Only the deposited assemblies count toward the bench’s PDB total.

## In the page

`src/lenses/machines.js`, the second tab, "Machines" (`lens=machines`).

- **The bench.** The machines of the species shown lie on a bench in trays, one for each group,
  the law inventory's membrane units in one wide tray behind the rows of the others. A group whose
  overlay entry says `stands: "behind"` (with `stands_why`, its dated reason) has its tray at the
  very back, behind the units' tray: the particles whose job is not known do, since 19 November
  2026, because the vault is the largest shape on a bench and, in the row before the units' tray,
  hid their small shapes at the opening view. A machine with a size is a
  simple shape at that size, every one at one scale (one unit of the scene is ten nanometres),
  with a scale bar of 100 nm on the bench; a machine with no size in hand is a card with its name,
  the same size for all. A tray is as wide as its shapes, its cards (three across) or its name (in
  one line or two) need; its cards lie at its back and its shapes stand in front of them. The
  opening view frames the shapes drawn to scale (the whole bench where there are none, or where
  the shapes spread over most of it, so that no tray is cut at the screen's edge). While a
  machine is chosen, every other machine, card and name on the bench is faint, and only its name
  is on the picture. The legend names each mark that is drawn and each group's colour.
- **Drawing levels.** Among the others a machine is an outline. A machine with a file of its own
  (`schema/MACHINES.md`) is drawn from it: its outline (level 1) on the bench, its parts (level 2)
  when it is chosen, its subunits (level 3) by the card's Detail, as its closer view draws them.
  A measured machine or unit is drawn from its measure the same way. Every level is an
  illustration.
- **The Shape level** (the fourth, after Subunits, on a machine whose size names a shape file).
  Chosen at it, the machine's file is read once (`machine_shape.js`, `loadShape`) and drawn as one
  mesh in the group that holds its ellipsoids, so that it sits where they sit; its ellipsoids stand
  until the file is read, and stay where it cannot be, the panel saying why. Each surface wears its
  part's hue (or the group's colour in two shades by part), its chains a little apart; a ribosome
  is its two subunits as solids (its RNA and protein in two tones read less well: patches of protein
  on the RNA). A press on a surface chooses its chain where the catalogue names the chains, else its
  part; the chain's panel gives its protein, its door into the atlas and a door to its part. The
  machine's panel says what the shape is: the viewer's own smooth surface of the entry's
  coordinates, by its definition, at its setting, an illustration, not the structure and not a
  measurement; the Protein Data Bank states no surface; the width a file was made at where it is
  coarser than the setting's; and, where the entry is of another organism than the species shown,
  that it is the shape of a structure of that organism, as its size is. A unit of the law
  inventory is drawn by its own page id (`unit.U39:chain-A`). The card's Detail stands in one row,
  and in two rows of two on a phone, where four whole words do not fit in one.
- **The ceiling at every level.** Every measured machine and unit, chosen at every level it has, stays
  within 40 draws and 120,000 triangles on its species' bench (held by the tests for each of them; raised from 40,000 on 16 December 2026, because the owner expects a visitor to have a graphics card and the page is a scientific tool; the frame-cost row of the browser check (a frame's update, labels and draw within 16.7 ms) is the guard that binds): a
  chosen machine's bodies are as smooth as before, and coarser where it has many (the mitochondrial
  ribosome's 89 chains), within about 12,000 triangles together, as the bench's outlines coarsen.
- **A chain named while a shape of parts is shown** (the ribosomes' shapes are their two subunits):
  the machine goes to its Subunits, and the card's Detail and the panel say so.
- **The choice told apart.** A part or a chain chosen in a machine is lit in the page's accent, as
  the chosen machine is: by its instance's colour at Parts and Subunits, by its surface's at Shape
  (`recolour`); choosing it does not rebuild the machine. The legend's line for the choice says so.
- **Light on a phone.** The outlines of every measured machine on the bench are one instanced
  mesh, the trays two, the cards two; a chosen measured machine's bodies are one more, picked by
  their instance, however many chains it has. The tests hold each bench to 40 draws and 120,000
  triangles (40,000 until 16 December 2026).
- **Its panel** gives what it is, what names it, how many and how big with their sources, its
  proteins, what Cells models of it (each record line), and its doors: the Protein atlas on its
  proteins where the species' own data can show the set, the place it sits in the Cell view (the
  ribosomes), or its closer view there ("Look closer in the cell"). A unit of the law inventory has the Protein
  atlas's own panel of it, for the species shown, and a door into the atlas; a unit with a size adds
  how big it is, whose structure it is measured from, and how it is drawn. Its parts and chains are
  chosen under its own id (`unit.U39:alpha`).
- **Addresses.** `lens=machines`, `select=machine:<id>` (the kind's id; with no lens it opens the
  catalogue). Under the Cell view the same id stays the closer view's: the view shown keeps an id
  it holds itself. A unit keeps its own id (`unit.U01`). A machine the species shown lacks says which
  species have it.
- **Elsewhere.** The Cell view's ribosomes, a machine's closer view and a unit of the atlas that the
  species has each offer "Show it in the Machines catalogue".
- **The shelf and travel between scales.** Behind a bench whose species has organelles stands a shelf at the bench's one scale, the
  small organelles on a plank of their own between the two. The page's rail gives the stops, largest first: the shelf, the small
  organelles and the bench by name, each with what the page's scale bar reads there, the powers of ten from 10 µm to 10 nm, and a
  mark for what is chosen at its own size. A stop is travelled to in the same time for each power of ten (`PER_POWER`), the camera's
  target moving in step with its distance from one stop to the next; with less motion the view changes at once. Every organelle is
  named at each stop, and a press on its name travels to it (since 20 November 2026, step D1: on every laptop window, with twelve
  organelles as with seven). At the bench's stop the planks are not drawn and every organelle has a short name above the bench
  ("↑ Nucleus", its size in its tooltip), in level rows as many to a row as the picture's free width holds, the top row below the
  page's bar; at the small organelles' stop each is named on its plank, the shelf's above them, and the bench is a marked tray; at
  the shelf's stop its organelles are named, the small ones named before it (each a way down to it), and the bench is a marked tray.
  Each name is measured as the page draws it and set where its box meets no other name of the stop; the names are laid out again
  when the window or the room the cards leave changes. A phone shows one name at each stop and the List for the rest. On a wide window the rail
  folds behind the page's button while a panel is open. The page's own scale bar shows on such a bench. A sized machine's panel
  offers a loupe: the machine beside an organelle at its true size, and in a framed lens magnified by a round factor, written on
  the frame. `scale=` in the address names a stop (`scale=shelf`, `scale=small`). A species with nothing for a shelf (the frog) has none, and no rail.
- **The list, the search and the text page.** The List gives the groups with their machines; the
  card's search finds a machine by its name, a gene or an identifier of its proteins; with no 3D the
  List and the panels stand alone.
- **Checks.** `tests/machine_catalogue.test.mjs` (the file, the words, the layout, the draw
  ceiling) and `tools/check_catalogue.mjs` (`catalogue-*` in `tools/check_all.mjs`).
