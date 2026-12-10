# Spatial replay v2: revisions 1.7 and 2.0, their scope on one page

From the visualizer lane, 7 December 2026. **A list of proposals then; revisions 1.7 and 2.0 of the contract
since.** The contract was frozen at revision 1.6 when this page was written; its step 1 is revision 1.7, on main
since 8 December 2026, and steps 2 to 8 are revision 2.0 (below).
The owner said on 7 December 2026 that the next revision is to make replays rich in what
they show, and that no backward compatibility is owed at this stage.

**Answered, 7 December 2026.** The engine's lead answered all 23 questions gathered below the same day, and gave the
numbering:

- **Revision 1.7, with recorder 0.3.0, now:** step 1 of the order below, which is what is already built, without
  camera presets. It is strictly additive over revision 1.6, with no rework of existing fixtures.
- **Revision 2.0:** steps 2 to 7, and body models, which are now answered too and land after step 5. It takes the
  clean breaking cut once, by the owner's direction of 7 December: no backward compatibility with 1.6 or 1.7 is
  owed once 2.0 cuts over.

**A second set of answers, 7 December 2026,** on the lane's branch at `d4be55668`: the six questions of
`BODY_MODELS.md`, the chart hints of `PRESENTATION.md` (answer 22, finalized in eight items), and a ruling on the
two questions this page put back ("Still open with the lead, now answered"). The ruling, in short:

- **Revision 1.7 keeps the `@2` formats and `"schema_version": "2.0.0"`.** What it adds is gated by its five
  required capabilities: `sheet_geometry@1`, `surface_quantity@1`, `quantity_members@1`, `junctions@1` and
  `shape_forms@1`.
- **Revision 2.0, the breaking one, writes all five formats as `@3` and `"schema_version": "3.0.0"`:**
  `cells.experiment_package@3`, `cells.run_view@3`, `cells.source_arrays@3`, `cells.visualizer.replay@3` and
  `cells.presentation@3`. A reader of one major version refuses a package of the other by its format.
- **No revision number of the contract stands in a package.** A package binds by its format, its `schema_version`
  and its capabilities.

**Revision 1.7 is promoted, and on main since 8 December 2026.** The lead landed step 1 that day as the lane drafted
it, with recorder 0.3.0 and one commit of his own that hardens the validator (D484 in `docs/DECISIONS.md` on main:
merge `076fda0bb`, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`). The contract was frozen at
revision 1.7 until revision 2.0. Steps 2 to 8 below were built on the lane's integration branch `spatial-replay-20`
(8 to 10 December 2026), each row saying where, and are promoted once, together, as revision 2.0, the lead having
answered every choice still open on 10 December 2026. The answers are in `FOR_THE_LEAD.md`, each in full, and under
its question in each proposal, with what it adds.

## Everything proposed

**Built** means built on the lane's local branch `spatial-surfaces`, ahead of the contract, when this page was
written: both validators, the reader, the packager, the lane's recorder, the view, fixtures and tests. All of that
is step 1, which is promoted since: its rows say so. In the rows of revision 2.0, **built as data** means held by
both validators, written by the engine's recorder (version `0.4.0`), carried by the packager and
read by the reader, with fixtures and tests; **drawn** means the view draws it too. **Designed** means a document with fields,
rules, codes and sizes, and nothing built. **Only proposed** means said in a document and not designed. **Answered**
means the lead has answered every question put on it; the numbers are those of the gathered list below.

| What | Document | State | What it changes or removes in revision 1.6 | What it needs from the lead |
| --- | --- | --- | --- | --- |
| Surfaces: a sheet of cells, one body's skin (`sheet_geometry@1`) | `SURFACES.md` | Built; answered; promoted at revision 1.7 (step 1), on main since 8 December 2026 | The reserved name is defined. A domain, a track and a shape of kind `surface`; three codes, `surface.faces`, `surface.vertices`, `surface.entities` | Nothing more: landed on 8 December 2026 (D484 on main) |
| Quantities on faces and vertices (`surface_quantity@1`) | `SURFACES.md` | Built; answered; promoted at revision 1.7 (step 1), on main since 8 December 2026 | The associations `face` and `vertex` | Nothing more: landed with step 1 |
| A quantity's members (`quantity_members@1`) | `SURFACES.md` | Built; answered; promoted at revision 1.7 (step 1), on main since 8 December 2026 | `members` on a quantity, and one more axis, `member` | Nothing more: landed with step 1 |
| Junctions (`junctions@1`) | `SURFACES.md` | Built; answered; promoted at revision 1.7 (step 1), on main since 8 December 2026 | Two kinds of relationship are held, where 1.6 holds a relationship's kind to no list; `directed`; a shape of kind `segment`; the code `junction.ends` | Nothing more: landed with step 1 |
| A flat sheet, drawn as a slab | `SURFACES.md`; `DECISIONS.md`, decision 12 | Built; answered; promoted at revision 1.7 (step 1), on main since 8 December 2026 | `flat` on a surface | Nothing more: landed with step 1 |
| Six more forms, and a see-through shape (`shape_forms@1`) | `SHAPES.md` | Built; all five questions agreed as built; promoted at revision 1.7 (step 1), on main since 8 December 2026 | Six kinds of shape; `see_through` | Nothing more: landed with step 1, and the contract's text states the tolerance that answer 5 on `SHAPES.md` asked for |
| Camera presets | `SHAPES.md`, and `PRESENTATION.md` | Built in the run's view; answered (20): they move to `presentation.json`, so they are in no revision before 2.0 (step 7). Built in the document on the lane's branch `spatial-replay-20-hints` on 10 December 2026, with the tests and the tolerances `SHAPES.md` built | On the lane's branch they were a section of the view, the capability `camera_presets@1` and the code `camera.preset`: all three went on 7 December 2026, before step 1 was promoted. The tests and their tolerances stay, as `RecordingRefused` in the recorder and `presentation.dropped` in the validators and the reader | Nothing more. The lane's branch dropped them before step 1 was opened for promotion |
| The recorder, version 0.3.0 (on the lane's branch it was `0.2.0+lane.1`) | `FOR_THE_LEAD.md`, "Revision 1.7 and recorder 0.3.0" | On main since 8 December 2026 (D484, tag `spatial-replay-recorder-0.3.0-landed-2026-12-08`): main's 0.2.0 with the rows of step 1, without camera presets | Recorder 0.2.0 refused each of the rows above by name; recorder 0.3.0 writes them | Nothing more: landed as drafted, with the validator hardened by the lead |
| A large sheet in compact tables (answer 11 on `SURFACES.md`) | `POPULATIONS.md` | Designed; answered (10); revision 2.0 (step 5, its second half): built as data on the lane's branch `spatial-replay-20-sheet-summaries` on 9 December 2026, for `spatial-replay-20`: a surface's `face_population`, a population of junctions that `joins` another with its end columns, constant ends and seams, the lead's two checks, in both validators, the recorder, the packager (unchanged) and the reader, with the fixture `junctions-compact`, the sheet of the fixture `junctions` stated through populations and read the same; drawn on the lane's branch `spatial-replay-20-sheet-view` on 9 December 2026 (`VIEWER_AND_PACKAGER.md`, section 13.1). A seam's places in the frame of the surface whose faces are the members joined, with their origin `seam_origin`, held in both validators since step 6's second half (`spatial-replay-20-exchange`, 9 December 2026) | With populations, below | The names `from_entity_id` and `to_entity_id`: agreed by the lead on 10 December 2026 (O19). A seam's frame, the surface's own, and `seam_origin`, required where a seam's columns are and only there, agreed by the lead on 9 December 2026 |
| A field given by a rule (`field_rule@1`) | `FIELDS.md` | Designed; answered (1 to 3); revision 2.0 (step 3); built on the lane's branch `spatial-replay-20-field-rule` on 9 December 2026, for `spatial-replay-20` | A section of the view, `fields`; `sampled_from` on a quantity | The choices the building made (`FIELDS.md`, "Built"), among them a closed box, what a field's quantity may not give, and where `sampled_from` may stand: confirmed as built by the lead on 10 December 2026 (O6). A form with an exponential waits for a declared error bound |
| A field sampled on a grid (`field_grid@1`, `array_bricks@1`) | `FIELDS.md` | Designed; answered (1, 4 and 6); revision 2.0 (steps 4 and 6). The scale round, on the lane's branch `spatial-replay-20-scale` on 9 December 2026: the packager streaming (the same bytes), both validators reading a field's rows one at a time (the same words), the recorder's further data files and the reader's check paced for a page, measured end to end up to the limit (3.98 GiB passes without running out of memory; the page's thread is held past a frame, at most 114 ms at once in Node, by opening a run, by a present mask of 64 MiB read whole and, at the Large case, by the reading of data files; 4 GiB promoted by the lead on 10 December 2026, approved as measured). Step 4, storage, built on the lane's branch `spatial-replay-20-storage` on 9 December 2026, for `spatial-replay-20`: each chunk's least and most on every array a scale is read from, written by the recorder and the packager and held by both validators (`chunk.range`), the reader's colour scale of a quantity of one number read from them alone, a member's still its own from the arrays; and the layout of bricks (`array_bricks@1`, `chunk.brick`), built and held for step 6 to call, no array of step 4 giving bricks. Step 6's first half, a field given on a grid as data, built on the lane's branch `spatial-replay-20-field-grid` on 9 December 2026, for `spatial-replay-20`: an epoch given on a grid (`field_grid@1`, `field.grid`), the track of kind `field`, the `present` mask, bricks wired (the reader plays `array_bricks@1`), the packager's levels held against level 0 by both validators (`field.level`), the limits, the recorder's `Field` on a grid, and the reader's call answering a grid as a rule; a vector field refused by the name `field_vector@1`. Step 6's drawing of a grid, built on the lane's branch `spatial-replay-20-grid-view` on 9 December 2026, for `spatial-replay-20`: a slice, a see-through volume and a level surface from the saved rows, read and awaited, the level read said and a coarser one the packager's mean, the scale's ends level 0's, and the field along a body's path (`VIEWER_AND_PACKAGER.md`, section 14) | A track of kind `field`; a third shape of mask (rule 6); chunks as bricks (rule 14); the least and the most on each chunk of every array a scale is read from, a quantity's too; "regular grids" leaves the reserved kinds of domain | Answered on 10 December 2026: the policy at a grid's high edge, the mean of the fine cells that remain, not masked (O11), and that the arrays the answer does not name give no least and no most (O9); the choices of step 4's building, among them the code of a leftover `index_maps.entity` (O10), and of step 6's first half, a level's mask given always, which arrays a level's mask is, and the packager's bricks (O13), confirmed as built. Answered on 9 December 2026: one least and one most a chunk, and a member's scale read from the arrays up to 32 MiB; the codes `field.grid`, `field.level` and `field.exchange`; a field's samples on one track; no levels and no bricks in a source package; `between` on nodes only; both validators holding a level against level 0; the limits, provisional until the case at the limit is measured (measured in step 6's second half and, end to end up to the limit, in the scale round: `FIELDS.md`, "Built"). From the scale round, the lead's two words, answered on 10 December 2026: 4 GiB is the promoted limit, approved as measured (a hold of the page's thread of at most 114 ms, the paced check never past 17 ms, meets the bar); and neither hold need go below a frame, and no worker is needed, before promotion |
| A vector field (`field_vector@1`) | `FIELDS.md` | Only proposed; its capability's name answered (2) | A last axis on a field's arrays | Nothing yet |
| An exchange between bodies and a field (`field_exchange@1`) | `FIELDS.md` | Designed; answered (5, and the slots' rule on 9 December 2026); revision 2.0 (step 6, its second half): built as data on the lane's branch `spatial-replay-20-exchange` on 9 December 2026, for `spatial-replay-20`: a track of kind `exchange` (`field_exchange@1`, `field.exchange`) of entities or of a population's members, with the rule of what a row's slots hold and of a slot not used, a field with members, in both validators, the recorder, the packager (unchanged) and the reader (a stretch's cells with their summed amounts, and each body's total, typed), with the fixture `field-exchange` and a ninth example of the producer's guide; drawn on the lane's branch `spatial-replay-20-many-bodies-1` on 9 December 2026 (marks on the cells over a stretch, every body's or one body's; `VIEWER_AND_PACKAGER.md`, section 16) | A track of kind `exchange` | Answered on 9 December 2026: several slots on one cell add, the rule of a slot not used, a field with members (the amount's last axis), a body's places as its parts, an interval's bounds by a stream at that interval. From the building, agreed by the lead on 9 December 2026: `population_epoch` beside the grid epoch; `seam_origin` required where a seam's columns are and only there; a `cell` naming a node on a grid of nodes; a stretch `(from, to]`, with no answer across two grid epochs; a chunk's least and most over every slot and member read. Confirmed as built by the lead on 10 December 2026 (O14): the recorder's arrays of a population's exchange by the pair of its epochs, and the other choices of `FIELDS.md` ("Built", the second half of step 6); and `value.finite` alone where such a number stands, nothing more said of that place or above it (O8) |
| Populations (`populations@1`) | `POPULATIONS.md` | Designed; answered (7 to 9, and 12); revision 2.0 (step 5; the end of `index_maps.entity` in step 4, built on the lane's branch `spatial-replay-20-storage` on 9 December 2026, for `spatial-replay-20`). The first half of step 5 built on the lane's branch `spatial-replay-20-populations` on 9 December 2026, for `spatial-replay-20`: a domain of kind `population` with its tables, a member's id where an entity's is taken, a track and a shape of a population, the exception to rule 18 and `populations@1`, in both validators (`population.table`, `population.track`, `population.shape`), the recorder, the packager (unchanged) and the reader, with the fixture `populations` and a sixth example of the producer's guide. The view draws them since the view's side of step 5, built on the lane's branches `spatial-replay-20-population-view` and `spatial-replay-20-sheet-view` on 9 December 2026 (`VIEWER_AND_PACKAGER.md`, section 13) | A domain of kind `population`; `population_id` on a track and on a shape; an exception to rule 18; `index_maps.entity` removed | The mark between the two parts of a member's id: settled as the colon, which no address of the viewer misreads (`POPULATIONS.md`, "Built"). The limit of 2<sup>19</sup> members stays provisional (the lead, 9 December 2026): measured on the lane's machine at 2,000, 20,000, 200,000 and 524,288 members, a resource of one row at the limit is 30.9 MB, past the 4 MiB a resource aims at ("Built"). From the building: the choices it made ("Built", in `POPULATIONS.md`), confirmed as built by the lead on 10 December 2026 (O16, O17) |
| Summaries recorded over a population | `POPULATIONS.md` | Designed; answered (11); revision 2.0 (step 5, its second half): built as data on the lane's branch `spatial-replay-20-sheet-summaries` on 9 December 2026, for `spatial-replay-20`: `summary` on a quantity of a population's own entity, the table of statistics, `where`, a distribution's half-open bins, a new code `quantity.summary`; the numbers recorded are not worked out again by a validator (the document's choice), and what working them out again would cost is measured (`POPULATIONS.md`, "Built"); the fixture `populations` gains a count, a mean and a distribution whose numbers are its members' own; drawn on the lane's branch `spatial-replay-20-sheet-view` on 9 December 2026 (`VIEWER_AND_PACKAGER.md`, section 13.1) | `summary` on a quantity | Answered on 9 December 2026: a validator does not work a recorded summary out again (it holds its form, its domain and that its numbers are finite). The lane's choices of the building (`POPULATIONS.md`, "Built"): confirmed by the lead on 10 December 2026 (O17, O18, O20) |
| Comparisons | `COMPARISONS.md` | Designed; answered (13 to 18); revision 2.0 (step 2); built on the lane's branch `spatial-replay-20` on 8 December 2026, with the cut to `@3` | The manifest's `parameters` and `comparisons`; a run's `parameters` read, and its `replicate`; a `case_id` gains its meaning | Answered on 10 December 2026: `"1"` as the unit of a parameter that has none, any other refused (O1); the opening exactly as the contract's text states it (O2); the codes no answer names (O3); the building's choices, confirmed as built (O4, O5). Answered on 9 December 2026: Milestone 0's arms a sweep, its torque schedule out of its parameters; `value.finite` wherever a number of JSON is checked (built in step 6's second half); the opening worked out in Python in the contract's module, pure standard library, for step 7 |
| Hints on how a package is first shown | `PRESENTATION.md` | Designed; answered (19 to 22, and answer 22 finalized in eight items); revision 2.0 (step 7). Built as data on the lane's branch `spatial-replay-20-hints` on 10 December 2026, for `spatial-replay-20`: the manifest's `presentation`, the document in both validators (its file a problem, its meaning the note `presentation.dropped`), the opening worked out in Python as in the reader, a hint's chart in the one form, the recorder, the packager, the reader's `hint`, two fixtures and a fifth schema (`PRESENTATION.md`, "Built, 10 December 2026"). The four additions of 9 December 2026, approved by the lead as specified on 10 December 2026, are built as data on the lane's branch `spatial-replay-20-opening-data` ("Built, the four additions") | A fifth format, `cells.presentation@3`, and its file; the folder `views/` removed; camera presets, from the row above | Answered on 10 December 2026: what the default opening run is (O2, O24), and how a wrong chart of a hint is met, dropped where it is wrong in the document, left out and said where it is wrong only against a run (O23), yes; the ten choices of step 7's building (`PRESENTATION.md`, "Built, 10 December 2026"), confirmed, the ninth in the lead's words (a number too large for 64 bits in the document drops it, a stated exception to `value.finite`); a hint's `centre_on` and a series' entity held to an id's form or a member's, kept (O27). The four additions to an opening of 9 December 2026: approved as specified (the lead, 10 December 2026), and folded in before promotion |
| Body models: a viewer's model named for an entity, with its tracks bound to it | `BODY_MODELS.md` | Designed, with the viewer's side built on a convention; answered (its own six questions); revision 2.0 (step 8): built as data on the lane's branch `spatial-replay-20-body-models` on 9 December 2026, for `spatial-replay-20`: a view's `body_models` and `body_model@1` (`body.model`), the registry of kinds in the name table, a taxon held by its value on a body model, an entity and a subject, in both validators, the recorder, the packager (unchanged) and the reader (each binding, and which of the convention's guesses it answers), with the fixtures `moving-rod` (`foot: "mount"`), `schematic-mounts` (`foot: "placed"`) and `bodies-in-medium` (32 bodies in one run that share one field on a grid); the view binds by the entries on the lane's branch `spatial-replay-20-many-bodies-2` (9 December 2026), the convention only for a run that lists none; on `spatial-replay-20-many-bodies-3` (10 December 2026) a package whose entries name an organism the viewer holds a file for opens drawn by its model, each body at its own level of detail, and `level` and `beads` drawn; on `spatial-replay-20-motor` (10 December 2026) the machine at a turning part's foot drawn from the viewer's own file where the run names the organism, pressed as the turning part, with the door to the Machines side from that part's card | A view's `body_models` and the capability `body_model@1`; a registry of kinds of body in the contract's one name table; `taxon` on an entity and on a subject read | Answered: a taxon is taken by its value by both validators, and refused as `83333.0` by the recorder alone (the lead, 8 December 2026). From the building (`BODY_MODELS.md`, "Built"), each approved by the lead on 9 December 2026: the registry's first kind `rod_bacterium` (its required ports, its shape's form and what it may stand for, the role `flagellum`, its four places and the display each takes); the roles each display takes; "signed" read from `sign` in words or `directed`; a taxon held by its whole-number value in both validators on a body model, an entity and a subject, the recorder keeping an exact `int`; `body_model@1` in the reader's supported list |
| What models a part: the pieces that compute it, its numbers as it ran, a short name, what it reads and sets | `MODELLED_PARTS.md` | Proposed on 9 December 2026 and answered the same day (1 to 10, all agreed, with one fix to a piece's id); revision 2.0 (step 8): the view's side that needs no field built on the lane's branch `spatial-replay-20-part-card`, and the fields built as data on `spatial-replay-20-body-models` on 9 December 2026, for `spatial-replay-20`: `label`, `pieces`, `parameters`, `reads` and `sets` on a physical approximation and refused on the other two lists, in both validators with no new code, the recorder (`physical_approximation`), the packager (unchanged) and the reader (the card's calls), with Milestone 0's driver naming its rotor's pieces and its drag (drafted for the lead's review; `m0-free-rotor-lane-5`, Milestone 0's folder now `m0-free-rotor`) and rows on `driven-shaft`, `comparisons` and `bodies-in-medium`; the view's side of the fields built on the lane's branch `spatial-replay-20-many-bodies-2` on 9 December 2026 (`VIEWER_AND_PACKAGER.md`, section 17.3) | Five optional fields on a physical approximation; none on the other two lists; `provenance.source` read by the reader alone | From the building (`MODELLED_PARTS.md`, "Built"): the five refused on the other two lists by name, where the proposal said "as any field of another list is", which was not so (approved by the lead on 9 December 2026); Milestone 0's driver as drafted, the model and the kind, the drag with its source, and no law (approved by the lead on 9 December 2026); the drive of `driven-shaft` given on the run-wide entry |

Each "confirmation" was of a choice the lane made where an answer left one open. Each was marked in its document as
the lane's choice, open to the lead, so that it could be confirmed or changed. The table names the main ones. The
final pass of 10 December 2026 gathered every mark still open, in every document, into one table of questions that
the lane's lead sent with the landing; a mark the lead had answered and a document still called open was turned to
the answer, with its date. The lead answered every one on 10 December 2026 (`FOR_THE_LEAD.md`, "Revision 2.0 read,
and every open choice answered"), and each mark now gives its answer, with its date. Each
proposal gathers all of its own at the end of "What the answers add": the code of each added check for which an
answer names none is among them, and so are the check that holds a parameter's unit (`COMPARISONS.md`) and the
dropping of a hinted time where a named comparison opens on no run (`PRESENTATION.md`).

**Beside the contract: the charts.** The viewer's charts, and the addresses that state them, are built
(`VIEWER_AND_PACKAGER.md`, section 8). They are the viewer's and change nothing in a package.

- **One form for what is charted** is read by one piece of code (`src/charts/request.js`), whoever asks: an
  address, the command line, the page, or a package's hint. `PRESENTATION.md` meets the charts there (its question
  4, answer 22), and the lead finalized that answer in eight items: what a hint's chart may say, and what stays the
  address's and the visitor's.
- **The address grammar is written.** None of its eight marks is the colon, which `POPULATIONS.md` gives to a
  member's id. Answer 7 asked that the mark be settled against that grammar; `POPULATIONS.md` settles it since: the
  colon stands ("Built").

**What changes something that is not in revision 1.6.** Three of the rows touch what was then the lane's branch,
and is revision 1.7 since 8 December 2026, or an answer the lead already gave. Each says so in its document, and the lead has answered each:

- **Camera presets** move out of the run's view. The lead revised `SHAPES.md`, answer 4, which had agreed them as
  built (answer 20).
- **"A static array is one chunk"** (`SURFACES.md`, answer 6) gains its one exception, for a grid's `present` mask
  (answer 1).
- **A large sheet** names populations in place of `face_entity_ids` and of a junction's two relationships, which
  stay for a small one. This is the compact form that answer 11 on `SURFACES.md` meant (answer 10).

## The order, approved

The lead approved the order of eight steps (answer 23). Step 1 was promoted first, on 8 December 2026, as revision
1.7 with recorder 0.3.0: its packages keep the `@2` formats and `schema_version` `2.0.0`. Steps 2 to 7 follow in this sequence as
revision 2.0, whose packages write the formats as `@3` and `schema_version` `3.0.0`.

1. **Revision 1.7, with recorder 0.3.0. What is built and answered:** the forms and the see-through shape; surfaces
   with their quantities; a quantity's members; junctions. Nothing below is needed for them. Camera presets are not
   in it: they move to the hints (step 7), so the lane's branch dropped them before it was opened for promotion.
   Landed on 8 December 2026 (D484 on main).
2. **Revision 2.0 starts here. Comparisons.** The manifest alone, and nothing else is needed.
3. **A field given by a rule.** JSON alone: storage does not change.
4. **Storage, once.** Bricks, each chunk's least and most, and the end of `index_maps.entity` all change section 11
   and both validators' reading of arrays. One change is cheaper than three.
5. **Populations,** which need step 4's index. Then **a large sheet,** which needs populations and surfaces, and
   **summaries,** which need a quantity's members for a distribution. Populations as data built on 9 December 2026
   on `spatial-replay-20-populations`; a large sheet and summaries as data on `spatial-replay-20-sheet-summaries` the
   same day; all three drawn the same day (`VIEWER_AND_PACKAGER.md`, section 13).
6. **A field on a grid,** which needs step 4's bricks. Then **an exchange,** which needs the grid, and populations
   where the bodies are many. Then a vector field. A field on a grid as data built on 9 December 2026 on
   `spatial-replay-20-field-grid`, and an exchange as data the same day on `spatial-replay-20-exchange`; both drawn
   (sections 14 and 16); large fields end to end, measured up to the limit, in the scale round
   (`spatial-replay-20-scale`, 9 and 10 December 2026). A vector field is only proposed, and refused by its name.
7. **Hints,** last of the contract's parts: they name runs, comparisons, tracks, fields and members, so those come
   first, and the charts' form with them. Camera presets enter the contract here, in `presentation.json`. Built as
   data on 10 December 2026 on `spatial-replay-20-hints`; the view opens a package by them since its last round
   (`VIEWER_AND_PACKAGER.md`, section 18.1). The four additions to an opening, approved by the lead on 10 December
   2026, are built as data on `spatial-replay-20-opening-data`.
8. **Body models** are slotted after step 5, where they bind to populations (answer 23). Their document arrived
   and the lead answered its six questions on 7 December 2026 (`BODY_MODELS.md`). They are for revision 2.0. What
   models a part (`MODELLED_PARTS.md`) enters with them. Both built as data on 9 December 2026 on
   `spatial-replay-20-body-models`, and approved by the lead as built the same day; the view binds each body by the
   entries its package gives and draws it by its model (sections 15 and 17).

All eight steps were built on the lane's integration branch `spatial-replay-20`. The lead reviewed revision 2.0 step
by step and lands it once, engine and viewer together (9 December 2026), every choice still open answered on
10 December 2026.

## A producer's call, before and after

One worked case in invented numbers: 2,000 like bodies in a medium whose level rises along x, and a control in a
level medium.

**Before,** with recorder 0.2.0 and revision 1.6:

```python
names = [f"body-{n:04d}" for n in range(2000)]
entities = [entity(name, f"Body {n}", "example.body") for n, name in enumerate(names)]
shapes = [{"representation_id": f"{name}-arrow", "entity_id": name, "frame_id": "world",
           "kind": "heading_glyph", "length": 3.0, "radius": 0.5, "origin": DRAWN,
           "position_track_id": "places", "direction_track_id": "headings"} for name in names]
of = {"entity_ids": names, "stream_id": "steps", "origin": INVENTED}
# The medium's level has no place in the package. Only what each body met can be recorded.
met_there = {"track_id": "level-met", "kind": "quantity", "label": "Level at the body's place",
             "quantity": {"meaning": "Level at the body's place", "unit": "uM", "role": "state"}, **of}
tracks = (
    rec.Track({"track_id": "places", "kind": "position", "frame_id": "world", **of}, {"value": where}, MOVES),
    rec.Track({"track_id": "headings", "kind": "direction", "frame_id": "world", **of}, {"value": heading}, TURNS),
    rec.Track(met_there, {"value": met}, MOVES),
)
no_field = {"what": "The medium's level away from the bodies", "reason": "The contract has no field."}
view = view_of(entities, shapes=shapes, unavailable=[no_field])
run = rec.Run("rising", "rising", "A rising level", view, streams, tracks, evidence=evidence,
              parameters={"rise": 0.001953125})   # written, and read by nothing
package(directory, "bodies-in-a-medium", "Bodies in a medium", QUESTION, [control, run])
```

It writes a view of about 0.8 MB, of which the 2,000 entities and 2,000 shapes are 0.76 MB, and each array's entry
in the index lists the 2,000 ids again, 28 kB a time. Which run is the control is in the labels alone.

**After,** in revision 2.0, as sketched before its recorder was built:

```python
bodies = rec.Domain(
    {"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies",
     "of": {"type": "example.body", "label": "Body"},
     "epochs": [{"epoch_id": "p0", "start_s": 0.0, "end_s": None, "member_count": 2000}]},
    {"p0": {"numbers": np.arange(2000, dtype=np.uint32)}},
)
arrows = {"representation_id": "body-arrows", "population_id": "bodies", "frame_id": "world",
          "kind": "heading_glyph", "length": 3.0, "radius": 0.5, "origin": DRAWN,
          "position_track_id": "places", "direction_track_id": "headings"}
level = rec.Field(
    {"field_id": "level", "label": "Level of the medium", "entity_id": "medium", "frame_id": "world",
     "quantity": {"meaning": "Level of the medium", "unit": "uM", "role": "state"}},
    rule={"r0": {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0],
                 "gradient": [0.001953125, 0.0, 0.0], "region": {"kind": "everywhere"}, "origin": SET}},
    epochs=[("r0", 0.0, None)],
)
of = {"population_id": "bodies", "stream_id": "steps", "origin": INVENTED}
met_there = {"track_id": "level-met", "kind": "quantity", "label": "Level at the body's place",
             "quantity": {"meaning": "Level at the body's place", "unit": "uM", "role": "state",
                          "sampled_from": {"field_id": "level"}}, **of}
in_world = {"frame_id": "world", **of}
tracks = (  # one array for each epoch of the population, by the epoch's id
    rec.Track({"track_id": "places", "kind": "position", **in_world}, {"value": {"p0": where}}, MOVES),
    rec.Track({"track_id": "headings", "kind": "direction", **in_world}, {"value": {"p0": heading}}, TURNS),
    rec.Track(met_there, {"value": {"p0": met}}, MOVES),
)
view = view_of([all_bodies, medium], shapes=[arrows])
run = rec.Run("rising", "rising", "A rising level", view, streams, tracks, evidence=evidence,
              domains=(bodies,), fields=(level,), parameters={"rise": 0.001953125})
rec.write(
    directory, ..., runs=[control, run],
    parameters=[{"parameter_id": "rise", "label": "Rise of the level along x", "unit": "uM/nm"}],
    comparisons=[{"comparison_id": "rising-against-level", "kind": "control",
                  "label": "A rising level, and a level one",
                  "says": "The same bodies and the same start. In one case the level rises along x.",
                  "cases": ["level", "rising"], "control": "level", "same_world": True,
                  "changes": [{"case_id": "rising", "says": "The level rises along x.", "parameter_id": "rise"}]}],
    presentation={"opening": {"comparison_id": "rising-against-level", "fields": ["level"],
                              "colour_by": {"track_id": "level-met"}}},
)
```

The view is then a few kilobytes, whatever the number of bodies, and the members' table is 8,000 bytes. The level is
known at every place and not only where a body was. The control is named, with what was changed, and the package
opens on the pair with the field shown.

## The questions for the lead, gathered

Each is put with its proposal, where "as proposed" is an answer. They stand here as they were put on 7 December
2026, before the lead gave the numbering; the lead's answers are numbered by this list.

**Fields** (`FIELDS.md`)

1. A field as a section of its own, given in each epoch by a rule or on a grid, in place of section 8.3's grid as a
   kind of domain with an association on a quantity?
2. Two capabilities under the one declaration, with a vector field and an exchange under names of their own?
3. A rule's forms kept to those two readers compute to the same 64-bit number: `uniform`, `gradient`, `step`?
4. Bricks, levels and each chunk's least and most; and the least and most on every array of numbers?
5. An exchange as a cell and an amount for each body and slot, counted since the row before?
6. A limit of 4 GiB for a run's fields until storage past plain binary resources is designed?

**Populations** (`POPULATIONS.md`)

7. A member as an entity whose declaration is a row, with its id derived as `<population>:<number>`?
8. Membership by epochs, with one epoch for the run as the simple case?
9. A pose track and a shape of a population with no frame for each member?
10. A large sheet as two populations: the compact form answer 11 meant?
11. A recorded summary as a quantity that says `summary`, and the viewer's own always labelled?
12. `index_maps.entity` removed for every track, and a limit of 2<sup>19</sup> members?

**Comparisons** (`COMPARISONS.md`)

13. A comparison names cases, and a case's runs and refused picks are its repeats?
14. A run's `parameters` read, declared once in the manifest?
15. The three kinds, and a change as words with a parameter, events and tracks where it can be?
16. An overlay in one space only where a comparison says `same_world`?
17. No capability: fields of the manifest in the next revision?
18. Across two packages, words only for now?

**Presentation** (`PRESENTATION.md`)

19. Hints in one document of their own, never required, their breaches a note and the document dropped whole?
20. Camera presets moved there, which changes answer 4 on `SHAPES.md`?
21. The name `cells.presentation@2`, the file in place of `views/`, and the cap of 256 KiB?
22. One form for "what is charted", shared by a hint and an address?

**The whole**

23. The order above: is it the lead's order too, and are the built rows promoted before the new ones are built?

`BODY_MODELS.md` puts its own questions.

**The answers.** The lead answered all 23 on 7 December 2026. Each answer is in `FOR_THE_LEAD.md`, in full, in the
section "The lead on the next revision, 7 December 2026", with the numbering of the two revisions. Each also stands
under its question in its proposal, followed by "What the answers add": `FIELDS.md` for 1 to 6, `POPULATIONS.md` for
7 to 12, `COMPARISONS.md` for 13 to 18 and `PRESENTATION.md` for 19 to 22. Answer 23 is the order above.

**Since then.** Question 21 names the format as it was put, `cells.presentation@2`; the ruling below makes it
`cells.presentation@3`. Answer 22 is finalized in eight items, which stand in `PRESENTATION.md` and in
`FOR_THE_LEAD.md`. The six questions of `BODY_MODELS.md` are answered under its own numbers, 1 to 6, in that
document and in `FOR_THE_LEAD.md` ("The lead's second set of answers, 7 December 2026").

## Still open with the lead, now answered

Two questions were put after the 23 answers, both about how a package says which contract it was written to. The
lead ruled on both on 7 December 2026. The ruling stands first, in full. The two questions follow as they were
put, with what the lane had found, each with what the ruling settles.

### The ruling

> The version numbering ruling (the lead, 7 December 2026):
>
> - **Contract revision 1.7 (step 1, additive):** keeps the `@2` format names and `"schema_version": "2.0.0"` (as
>   already built on `spatial-replay-recorder-030`), using the five promoted required capabilities
>   (`sheet_geometry@1`, `surface_quantity@1`, `quantity_members@1`, `junctions@1`, `shape_forms@1`) to gate 1.7
>   features.
> - **Breaking contract revision 2.0 (steps 2 to 7 and `BODY_MODELS.md`):** per section 5.1 ("where it is
>   incompatible with existing semantics, a new major version") and D346, bump all five document formats to `@3`
>   and `"schema_version": "3.0.0"`:
>   - `cells.experiment_package@3`, `cells.run_view@3`, `cells.source_arrays@3`, `cells.visualizer.replay@3`, and
>     `cells.presentation@3` (updating `PRESENTATION.md` question 21 from `@2` to `@3`).
>   - That gives immediate, explicit, mutual fail-closed refusal by format major version (`manifest.format` /
>     `view.format` / `index.format`) instead of cryptic missing-field errors.
> - **Tying packages to the prose contract revision number:** No. Keep prose revision numbers (1.6, 1.7, 2.0) out
>   of package JSON; packages bind strictly by `format` (`@major`), `schema_version` (major.minor.patch), and
>   capabilities.

What follows from it, on this page and in the proposals:

- **A package of revision 1.7 says of itself what a package of 1.6 says:** the four `@2` formats and `2.0.0`. What
  1.7 adds is gated by the five capabilities, and a reader of 1.6 refuses a package that requires any of them by
  that capability's name (`capability.unknown`). Every package written so far is the same package under both.
- **Five things are held by 1.7 that 1.6 passed over,** so "the same under both" does not hold to the letter for a
  package nobody has written. `see_through`, `members`, `directed` and a junction's two relationships need their
  capability wherever the key stands, and a curve's material coordinates are one static chunk. The lead kept all
  five as built (the hand-over's answer 1, in `FOR_THE_LEAD.md`).
- **A package of revision 2.0 says `@3` and `3.0.0`** in every document that carries a format. A reader of 2.0
  refuses a package of 1.6 or 1.7 by its format, and a reader of 1.6 or 1.7 refuses a package of 2.0 the same way:
  `manifest.format`, `view.format`, `index.format`. Neither reaches a missing field.
- **`schema_version` under `@3` is held as `3.x.y`** (`manifest.version`), as it is held as `2.x.y` under `@2`.
  The ruling gives the value, `3.0.0`, and the value forces the form: by section 5.1 the format gives the major
  version and `schema_version` a compatible minor or patch one.
- **Where the proposals said that an older reader passes a new field over,** that now holds among readers of `@3`
  only. An older reader never meets the field: it refuses the package by its format. Each proposal says so in its
  place.
- **Nothing in a package names 1.6, 1.7 or 2.0.** Those numbers stay in prose.

### The two questions, as they were put

**1. What do revision 1.7 and revision 2.0 write as `schema_version`, and do the format names move?** Answered:
`2.0.0` under `@2` for revision 1.7; `3.0.0` under `@3` for revision 2.0. What was put with it:

- The lead's first numbering gave revision 2.0 as "`schema_version` 2.0.0".
- Every package of revision 1.6 already writes `"schema_version": "2.0.0"`: it is `SCHEMA_VERSION` in
  `src/cells/records/spatial_replay_contract.py`, and the same in the registry and in the viewer's table of names. A
  reader accepts any `2.x.y` (`manifest.version`).
- The four formats are already named with `@2`: `cells.experiment_package@2`, `cells.run_view@2`,
  `cells.source_arrays@2` and `cells.visualizer.replay@2`. `PRESENTATION.md` proposed a fifth, then as
  `cells.presentation@2`.
- So a package of the breaking revision would have said of itself, word for word, what a package of revision 1.6
  says.
- A reader of revision 2.0 would still have refused a package of 1.6, but only by what it lacks: a view with no
  `fields`, and a manifest with no `parameters` and no `comparisons` (`FIELDS.md` and `COMPARISONS.md` make them
  required). Today a missing section of a view is said as `view.field`, and a missing field of the manifest as
  `manifest.field`. Neither says that the package is of an older revision.
- Section 5.1 of the specification says that the format gives the family and the major version, that
  `schema_version` gives a compatible minor or patch revision, that a mismatch of the major version is rejected, and
  that an extension which alters interpretation needs an explicit capability and, where it is incompatible with
  existing semantics, a new major version.

The question was what revision 1.7 and revision 2.0 write as `schema_version`, and whether the format names move, so
that a reader of 2.0 can refuse an older package in words. The ruling moves them for revision 2.0, by that same
section 5.1, and the refusal is then by the format's major version.

**2. Is a package tied to the contract's revision number at all, and should it be?** Answered: it is not, and it
is not to be. What was put with it:

What the lane found, reading the contract's text (`visualizer/schema/SPATIAL_REPLAY.md`), the specification, the
registry and the schema files, both validators, the recorder and the packager, as they stand at revision 1.6:

- **No field of any document of a package gives the contract's revision.** No rule reads one, and no code is given
  for one. The real run's package that is committed with the viewer's tests bears it out as written: its documents
  give `format`, `schema_version` (`2.0.0`), the recorder's version and `git_revision`, and nothing else of a
  version.
- **`git_revision`, and a producer's `revision`, name the code a run was made with,** not the contract.
- **A package is tied to its reader by three things only.**
  - `format`, in the manifest, each view and each index (`manifest.format`, `view.format`, `index.format`).
  - `schema_version`, in the same three kinds of document, held to the form `2.x.y` (`manifest.version`). An events
    file and a refused pick's file carry neither.
  - Capabilities, required and optional, in the manifest and in each view (rule 17: `capability.form`,
    `capability.unknown`, `capability.optional`, `capability.undeclared`, `capability.scope`).
- **The revision's number stands in prose only.** Among the places: the status line of the contract's text and the
  head of the specification; the comments at the head of the engine's modules, of the packager and of the fixtures'
  maker; and the sentences of the recorder's refusals ("which revision 1.6 of the contract does not have"), with the
  test that holds them. None of these is in a package.
- **The nearest thing in a package is its provenance.** The recorder writes its own module and version (`recorder`,
  version `0.2.0` today) into the manifest's `provenance` and into each run's evidence, and the packager adds its
  tool and version (`provenance.packager`) at the play level. These name the tools and not the contract. The
  contract's text says that the fields of the manifest's `provenance` are not read, and that the evidence is read
  only as JSON, for its size and for a path of a machine. Neither validator reads either version.
- **So revision 1.7 would be told from 1.6 by capabilities alone.** A package that requires none of the capabilities
  of step 1 is the same package under both. (That was put before the hand-over named the five things 1.7 holds
  that 1.6 passed over: "What follows from it", above.)

The question was whether that is as the lead means it, capabilities for an additive revision and for the breaking
one whatever question 1 settles, or whether a package should name the contract's revision in a field that a reader
holds. The ruling: it is as meant. The five capabilities gate revision 1.7, the format's major version marks
revision 2.0, and no field of a package names a revision of the contract.
