# Spatial replay v2: a quantity in space, a proposal

From the visualizer lane, 7 December 2026. **A proposal then; part of the contract at revision 2.0.**

**Where it stands.** The engine's lead answered its six questions on 7 December 2026, each as proposed, and four of
the answers add to it. Each answer stands under its question ("Questions for the lead, with the answers"), what they
add is listed ("What the answers add"), and each addition is written into the text where it belongs, so that this
document reads as what is agreed. The lead also gave the number: this proposal is for revision 2.0 of the contract,
which takes its breaking changes in one cut. A package of revision 2.0 writes its formats as `@3` and its
`schema_version` as `3.0.0` (the lead's ruling on versions, 7 December 2026; `NEXT_REVISION.md` has it in full).
Nothing of it was built then; it is built ("Built", below) and is part of revision 2.0. The owner said on 7 December
2026 that the revision is to make replays rich in what they show, and that no backward compatibility is owed at
this stage. So this proposal changes revision 1.6 where that is cleaner, and says where ("What it changes or
removes in revision 1.6"). `NEXT_REVISION.md` places it among the others.

**Built, 9 December 2026, on the lane's branch of revision 2.0: step 3, a field given by a rule.**
Step 3 of `NEXT_REVISION.md` is built as this document holds it, with answers 1 to 3 and what they add, on the branch
`spatial-replay-20-field-rule`, made from the lane's local integration branch `spatial-replay-20` and merged into
it (promoted with the rest of revision 2.0). This document stays the proposal's record: its text below is as it
was agreed, and "Where it stands" above speaks of the day it was written. What is built:

- **The contract's data and both validators** (`src/cells/records/spatial_replay_validate.py`, `src/spatial/check.js`
  with `src/spatial/package.js`): a view's `fields`, required and possibly empty; a field's id, label, entity, frame
  and `quantity`, the quantity held by the code that holds a quantity track's (`quantity_sound`, `quantitySound`,
  each factored out of the track's check); its epochs, held by the code that holds a domain's (`epochs_in_order`,
  `epochsInOrder`, factored out of the domain's check), each giving exactly one of `rule` and `grid`; a rule of the
  three forms, which the name table holds with their fields (`rule_forms`), its region (`region_kinds`) and its origin;
  every number of a rule and of its box finite (`value.finite`) and a step's normal a unit vector (`unit.norm`);
  `field_rule@1` by presence; and a quantity's `sampled_from`. The three codes "What the validators would hold" names
  for these are built: `field.field`, `field.epoch` and `field.rule`. The two give one verdict and the same codes on
  every package: 36 rows of the table of breaches that both read, one at least for each code a rule or `sampled_from`
  can give and for each addition the answers made, and the sweeps of every value of the new fixture made wrong, and of
  every third of every fixture's (`schema/SPATIAL_REPLAY.md`, "Where the two validators differ"). An epoch given on a
  `grid` is refused by name, as a later step's. That the factoring changed nothing of a track or a domain is held by
  what held them before, unchanged: every row of the table of breaches on a quantity's object and on a domain's epochs
  gives its own code from both validators, and the whole suite passes. The sweeps compare two validators factored
  alike, and could not see one change made in both.
- **One evaluation of a rule, in two languages:** `field_value`, beside the name table
  (`src/cells/records/spatial_replay_contract.py`), and `valueAt`, a new module of the reader
  (`src/spatial/fields.js`). Given a field, a place in its frame, a time and a side, each gives the value and how it
  was got (the epoch, the form, the origin), or that there is none and why (`outside_epochs`, `outside_region`). The
  arithmetic is the one under the table of forms, exactly. A test holds the two to the same 64 bits, compared as
  bits, on 422 plants: a step's sum of `-0.0` and the smallest numbers either side of zero, a gradient and a step whose
  three terms cancel, a box's faces and one step outside them, an epoch's first instant and its end on both sides, and
  400 rules made of awkward numbers. Four faults planted in the modules' own source are each caught by the plant named
  for it: the gradient's sums in another order, the step's sums in another order, and `>` for `>=`, in the reader's;
  `>` for `>=` in the engine's.
- **The recorder** (version 0.4.0) takes a field as "What a producer would write" shows (`Field`, with
  `Run(..., fields=...)`), writes it as given and `fields` empty in every view that has none, works out `field_rule@1`,
  refuses by name a field given on a grid and a time of 32 bits, and refuses what a validator would refuse of a field
  before anything is written. `rec.field_value` is the engine's evaluation, asked with the `Field` a producer built
  and a place as the run saved it, so that what a producer records as `sampled_from` can be the rule's own.
- **The packager and the reader.** The packager carries a view's `fields` as it carries the view, unchanged (its
  version stays 0.2.0: no byte it writes for a given source changes). The reader keeps the sound fields of a run it
  has opened (`RunView.fields`), JSON alone, nothing fetched, and offers the call: `RunView.field(id, place, time,
  side)`. It reads `field_rule@1`. A test holds the call, and each body's recorded level in the new fixture, to numbers
  written down by hand, the two compared as bits at every sample.
- **The fixture `field-rule`:** a medium whose level a rule gives, in invented numbers and neutral names, with three
  bodies that move in it and record the level they met, `sampled_from` the field, as the rule's own values at their
  places; two runs, a gradient in a box that steps across a plane at 0.5 s, and a level medium, stated as a `control`
  with the gradient's rise as the parameter changed. Every other fixture's views give `fields`, empty, and Milestone 0
  was recorded again with them (`visualizer/tests/engine-packages/m0-free-rotor-lane-3`).
- **The documents:** the contract's text (`schema/SPATIAL_REPLAY.md`, "Fields given by a rule"), the schema files and
  the registry, the specification (sections 5.6, 8.3, 8.4 and 12.6), `AMENDMENTS.md`, `NEXT_REVISION.md`'s row, and a
  fifth example of the producer's guide, run as printed by its test.

**The choices the building made, each the lane's, confirmed as built by the lead on 10 December 2026 (O6).** Where
the document marked a choice "open to the lead", it is built as the document makes it, and the mark is turned to the
lead's answer. These are new:

- **A box is closed:** a place on its faces is in it.
- **In time:** at a time where one epoch ends and the next begins the later epoch's rule holds, and on the side
  `before` (the limit from the left) the earlier's, as a domain's epoch is read. A null end is the run's end; the
  evaluation itself holds no time to the run, and the reader's call says that a time outside the run's has no value.
- **An epoch given on a `grid`** is refused under `field.epoch`, the code of "exactly one of `rule` and `grid`", as a
  later step's that is not read yet. `field_grid@1` is not reserved: a package that requires it is refused as an
  unknown capability.
- **What a field given by a rule's quantity does not give:** `components` (a vector field is `field_vector@1`'s, a
  later step; refused by that name, agreed by the lead on 9 December 2026), `members`, `directed`, `sampled_from`, and the role `categorical`: a rule gives one number at a place.
  Each is `field.field`; what is wrong with the object itself stays `quantity.field`.
- **`sampled_from`** is an object whose `field_id` names a field of the view with an id of its own, on a quantity of
  one number for each entity (on entities, not a category, a vector or a quantity of members), in the field's unit
  word for word. One that is not so, or not an object, is `field.field`.
- **A rule gives its own form's fields and no other form's, and a region its own kind's** (`field.rule`), as a
  comparison gives its own kind's fields (step 2).
- **A number of a rule that is not finite is `value.finite` alone:** no `unit.norm`, and no box held to its order, is
  said of it, as step 2 holds a parameter's number.
- **The order in which the validators hold a field**: its capability, its id, its label, entity and frame, its
  quantity, its epochs, then each epoch's rule and origin; and only where the run's index can be read, as domains
  are.
- **A rule's number written in JSON as the integer `-0`** is `-0.0`, as JavaScript reads it. Python's `json` reads it
  as the integer 0, so a Python reader that evaluates a package's rules reads its numbers as floats
  (`parse_int=float`); the recorder and the fixtures write `-0.0` as `-0.0`. The test of the 64 bits holds both
  readings.
- **The recorder's version was kept,** though every view it writes gains `fields`, as step 2 kept it when every
  manifest gained two lists; it is promoted as 0.4.0 (agreed by the lead, 10 December 2026).
- **The new fixture is swept outside the suite** (every value of its play documents), as step 2's was, and is not
  among the nine packages the suite itself sweeps.
- **`m0-free-rotor-lane-2` was left in place** beside the new recording while two tools of the view's builder still
  named it. It was removed on 9 December 2026, when the view of a comparison was merged and both tools moved to
  `m0-free-rotor-lane-3` (`visualizer/tests/engine-packages/README.md`).

**Not built, and left for later steps:** an epoch given on a grid, the track of kind `field`, bricks and each chunk's
least and most (steps 4 and 6), an exchange and a vector field (step 6), and all of "How the view would draw it". The
view opens a package that holds a field, shows its bodies and a quantity `sampled_from` the field as any quantity,
and draws no field. (Superseded below, "Built, 9 December 2026 ... the drawing of a field given by a rule": the drawing
of a rule is built. And the last sentence was wrong when it was written: the view did not open such a package, but
refused it by name, since `field_rule@1` was not among the capabilities it draws.)

**Built, 9 December 2026, on the lane's branch of revision 2.0: step 4, storage.** Step 4 of
`NEXT_REVISION.md` is built as "Storage" holds it, with answers 1, 4 and 6 (and answer 12 of `POPULATIONS.md`), on the
branch `spatial-replay-20-storage`, made from `spatial-replay-20` and merged into it. Each chunk of an array a
scale is read from gives `value_min` and `value_max`, the least and the most of its values read: the recorder writes
them (its version kept, promoted as 0.4.0), the packager writes them for each play chunk (version 0.3.0), and both
validators hold them (`chunk.range`). Of "Which arrays give them", a quantity's values that are numbers, with or
without members, give them, and every other array of this revision gives neither; the rows marked as the lane's choice
are confirmed by the lead (O9, 10 December 2026), and a field's values, a level's and an exchange's amounts waited
for step 6. The reader's
colour scale of a quantity of one number (`src/spatial/range.js`) is read from them and from no resource, however
large the run. A member's scale stays its own: with members the pair is the whole chunk's (answer 4), and members may
differ by orders of magnitude, so that a small one on its quantity's range would be one flat colour. The reader reads
one member's least and most from the arrays, as revision 1.7 read them, at most 32 MiB of resources; past that the
member is coloured on its quantity's pair, which holds the member's values, and the legend says so. One least and one
most for the whole chunk, and a member's own scale read from the arrays up to 32 MiB, were agreed by the lead on 9
December 2026.
`index_maps.entity` is removed for every track, and an index that still gives it is refused (`array.descriptor`);
Milestone 0 was recorded again without it (`visualizer/tests/engine-packages/m0-free-rotor-lane-4`; Milestone 0's
folder is now `m0-free-rotor`), and
`m0-free-rotor-lane-3` was removed when the view was merged with step 4. Bricks are built as a layout for step 6 to
call: its check in both validators (`bricks_wrong`, `bricksWrong`), its reading (`unbricked`, and the reader's
`brickPlace`) and the packager's cut (`cut_bricks`), held by calling them directly with planted faults. No array of
step 4 may give bricks, so both validators refuse `bricks` and `brick` by name as step 6's (`chunk.brick`), and
`array_bricks@1`, defined in the name table, is required by their presence.

**For the builder who draws a field.** The reader's one call is `run.field(fieldId, [x, y, z], time, side = "at")`.
It answers `{ status: "stated", value, unit, epoch_id, form, origin }`, or `{ status: "unavailable", why, reason }`,
`why` being `no_field`, `outside_run`, `outside_epochs`, `outside_region` or `malformed` (a place that is not three
finite numbers). It is synchronous and needs no `prepare`: no array is read and nothing is fetched. Its cost is a pass
over the field's epochs and at most a dozen operations on 64-bit numbers. The place is in the field's frame:
`run.frame(frame_id, time)` gives that frame in the world, through which a place in the world is brought into it. `run.fields` holds each sound field's declaration
by its id: its label, its quantity (its unit for the legend), its epochs and their rules. "No value" is data, not a
number: an `unavailable` answer, never 0. A quantity `sampled_from` a field is read with `run.sample` as any
quantity, and is masked where the rule gave no value at the body's place. A rule `everywhere` has no edge, and the
legend says so ("What the view must never draw"). The colour scale of a rule is not designed: the least and most of
"The colour scale" are a grid's chunks', and a rule has none; its own numbers (a uniform's value, a step's two, a
gradient's over its box) are what a scale could be read from.

**Built, 9 December 2026, on the branch `spatial-replay-20-field-view` made from the lane's integration branch: the
drawing of a field given by a rule.** "How the view would draw it" and "What the view must never draw"
are built for a field whose every epoch is a rule (`VIEWER_AND_PACKAGER.md`, section 12, has what is built, the
address's words and the costs measured). The field is offered on the card beside "Colour by" with its unit, and each
run's epoch at the playhead with its form, its numbers and its origin; it is drawn as a slice the visitor moves and
turns, coloured by the rule on the graphics card, and as a level surface (a gradient's plane, a step's plane as a jump,
none for a uniform field); a press probes the reader's own value; the timeline marks the epochs; a quantity sampled
from the field is charted as recorded, named with its field; and in a comparison both arms share one scale, and in one
space one arm's field is drawn at a time. The view's capability list now holds `field_rule@1`: until this, the view
refused a package that requires it, by name (the brief of this step said that the view opened such a package and drew
no field; the page did not open it). A field given on a grid was not drawn then: an epoch on a grid had the look of no value (superseded below, "Built, 9 December 2026 ... the drawing of a field given on a grid").

**The scale's ends for a rule, the lane's choice, confirmed as built by the lead on 10 December 2026 (O7).** "The
colour scale" takes a grid's ends from its
chunks' least and most; a rule has no chunks. A rule's ends are the least and the most it gives over the region in
sight, in every epoch of every run shown that states the field (in one space too, where one run's field is drawn), read
exactly by the reader's own call at the eight corners of each box: a box region's own box, drawn whole, and for a rule
that holds everywhere the scene in sight. They are not sampled: each operation of a form (a difference, a product by a
fixed number, a sum, each rounded on its own) is monotone in each coordinate, so the value of a gradient and the sum a
step compares are monotone along each axis of a box, and their least and most stand at two of its corners; a step's
two values are both met where its plane crosses the box, and the corners say so. Where a quantity sampled from the
field colours the bodies, its recorded range joins them, and the two share the one scale, so that a body's colour and
the slice beside it agree where the run recorded what the rule gives. The visitor may set the ends by hand, as a chart's
scale is set; a value past an end takes that end's colour, as on every scale of the view.

**The other choices the drawing made, each the lane's, confirmed as built by the lead on 10 December 2026 (O7):**

- **The scene in sight,** over which a rule that holds everywhere is drawn and its ends are read: the box of what the
  run's shapes pass through at the times the opening view looks at, with a quarter of the fitted extent about it on
  every side, and never past the room the opening view gives the run. A box region is drawn whole, however far it
  reaches past that scene; it is not cut to it.
- **Outside every epoch,** and outside the run, the slice is drawn over the scene in sight in the look of no value
  (never left out, so that the visitor sees that the field has no value then), and the card says so. Epochs have no gap
  between them, so that is before the first epoch or after the last.
- **The slice** is square across z at the middle of the field's boxes (or of the scene in sight) until the visitor moves
  it, across x, y or z, and turns it up to 80 degrees toward the next axis (x toward y, y toward z, z toward x). It is
  opaque, unlit, and outside filmic light and contact shade, so that its colours are the legend's; its edge is drawn in
  the page's ink. While a field is shown the stage has no filmic light or contact shade, as while colour carries a
  quantity.
- **A level surface's value** is the middle of the scale until the visitor chooses one. A step's plane is drawn at any
  value, as a jump: each face in its own value's colour (the face toward the normal's side the value `above`), hatched
  in the page's ink. A gradient of zero has no level surface, as a uniform field has none; the card says why for each.
- **One scale:** while a field is shown, "Colour by" offers only a quantity sampled from that field; choosing a field
  lets go of another quantity's colour, and the card says so.
- **A field in a frame of its own** is carried by the frame at each time; the scene in sight is brought into that frame
  at the run's start.
- **A field in a run that records no shape is not offered:** that view traces values on the card and draws nothing.
- **The probe's id** carries the place pressed, in the field's frame, each number as JavaScript writes it (which reads
  back as the same 64 bits); its panel gives the reader's value at the playhead.
- **The epochs on the timeline** are marks of the view's own beside the run's events, never counted or stepped to as
  events (a change to the page's shared timeline).
- **A quantity sampled from a field** is named "<its label>, sampled from <the field's label>" on a chart and in its
  title on the card.
- **What was not built then:** the view's own working out of the level along a body's path where a run recorded none (point 8
  of the step's brief, a "may"), and any volume; both are built for a field given on a grid (below, "Built ... the drawing of a field given on a
  grid"), and a rule is still never drawn as a volume.

**Built, 9 December 2026, on the lane's branch of revision 2.0: the first half of step 6, a field
given on a grid, as data.** Built as this document holds it, with answers 1, 4 and 6 and what they add, on the branch
`spatial-replay-20-field-grid`, made from the lane's integration branch `spatial-replay-20` at `a9270950a` and
merged into it. An exchange between bodies and a field (`field_exchange@1`) is the second half's; a vector field
(`field_vector@1`) is refused by its name; nothing was drawn by this half (the drawing is built below, "Built ... the drawing of a field given on a grid"). What is built:

- **The contract's data, in both validators** (`src/cells/records/spatial_replay_validate.py`, `src/spatial/check.js`
  with `src/spatial/grid_reader.js`), one verdict and the same codes on every package: an epoch given on a `grid`
  (`field.grid`, a new code), `field_grid@1` by presence, a track of kind `field` held to its grid epoch, the `present`
  mask, each chunk's least and most over a field's values read where its mask and `present` are both 1, and each level
  held against level 0 (`field.level`, a new code). 54 rows of the table of breaches both read, and one at the source
  level, one at least for each code a grid, a field's track, a brick or a level can give and for each addition the
  answers made, and the sweeps outside the suite of every value of the fixture's documents made wrong, of its whole
  numbers, of its keys, shapes, bricks and binary values (`schema/SPATIAL_REPLAY.md`, "Where the two validators
  differ"): no verdict differed, and three faults they found on the way are fixed and held by rows. Three rows of the
  suite moved: the test of the same bytes packs `field-grid` as the suite does; the row of an epoch with both a rule and
  a grid requires `field_grid@1`, so that its one code stays `field.epoch`; and the row of an epoch given on a grid,
  refused by name until now, holds its capability. Two rows left the schemas' list, since the schemas now let a grid and
  a field's members pass. The tools' validator holds a field's values in its pass over the view (`check_on_fields`); the
  reader's in its whole check (`gridCheck`), behind the same gates.
- **Bricks, wired.** A field track's values and mask, each level's and a grid's `present` may give `bricks` at the play
  level, the name table's `bricked_roles`; the layout's check of step 4 is called by both validators in place of the
  refusal by name, its `rows` fault said as `chunk.rows` and its `bytes` fault as `chunk.length`, every other as
  `chunk.brick`, and one brick of one row is at most 4 MiB. Once its layout is held an array cut into bricks is read as
  any array, in C order (`unbricked` in both). The reader plays `array_bricks@1`.
- **Levels are the packager's** (`tools/pack_fields.py`, beside `tools/pack_replay.py`): coarser copies of each entry
  until the coarsest fits one brick, the factors 2, 4, 8 and so on, each made from level 0, each stated in the play
  view's `detail.recording_reduction` with `stage: "packaging"`. A level of cells gives each coarse cell the mean of its
  fine cells where all are read, the partial cell at the high edge the mean of those that remain (the lane's choice,
  agreed by the lead on 10 December 2026, O11); a level of nodes keeps every factor-th node. Both validators make
  each level again and hold it: one pass over level 0's values for each level.
- **The recorder** (`Field` with `grid`, its samples' stream, values, mask, present mask, policy and origin) writes the
  grid, its present mask and its samples as one track of kind `field`, each chunk with its least and most; it narrows
  nothing, and refuses with words before anything is written what a validator would refuse. Its version was kept
  (promoted as 0.4.0). Six new rows of its tests' refusals, the row that refused a grid by name re-aimed at an epoch
  that gives both a rule and a grid, and one test of its own.
- **The reader's one call** `run.field(id, place, time, side)` answers a grid as a rule: the same form for a rule as
  before, and for a grid `{status: "saved" | "held" | "interpolated", value, unit, epoch_id, form: "grid", origin,
  values_at, cells, level, member_id, sampleTime, nextTime}`, `{status: "loading"}`, or no value and why (`unsaved`,
  `between_samples`, `gap`, `outside_grid`, `between_nodes`, `not_present`, `masked`, `no_level`, `unread`). Added for a
  grid: `run.fieldNeeds` (what a time and a box at a level need: its resources and their bytes), `run.prepareField`
  (read within a budget, 256 MiB unless said, as requests no seek cancels), `run.fieldBox` (a box or a slice at a time
  and a level as one `Float64Array` and a `Uint8Array` of what is given, copied run by run along x, no object made for
  a cell), `run.fieldRange` (the least and most at a level from the index alone) and `run.releaseField`. A field's track
  is kept with its field and not among `run.tracks`: no seek of the run's own touches it, and nothing is fetched until
  a field is asked for. The engine's `grid_value` and the reader's `gridValue` give the same 64 bits, held by a test
  with five planted faults.
- **The fixture `field-grid`**, in invented numbers: a level on a grid of 10 by 7 by 5 cells with a `present` mask that
  leaves a region out, packed by the suite with bricks of 4 cells so that every axis ends in a partial brick, with two
  levels, saved every 1/4 s on a stream slower than the bodies', changing in time, one value missing; two members at
  the nodes of a grid of 5 by 4 by 3 with `between: linear`; a run whose field is a rule until 0.5 s and a grid from
  then on; and bodies whose recorded level, `sampled_from` the field, is the grid's own at their places and times (the
  reader's to the bit, held by a test). The maker's `--grid` writes a larger one for measuring, never committed.
- **The documents:** the contract's text ("Fields given on a grid", and "Bricks" wired), the schema files and the
  registry, the specification, `AMENDMENTS.md`, `NEXT_REVISION.md`'s row, and an eighth example of the producer's
  guide, run as printed by its test.

**Measured, 9 December 2026, not estimated** (the maker's `--grid`, never committed: one run, a level of 32-bit values
with a `present` mask and no mask of samples, packed with bricks of 64 cells an axis; the reader in Node reading the
package's files, no network; on the lane's machine, four cores of it, nothing else on them). The saved times are 2 to
4, not the document's 100 to 500: what grows with them is given per saved time where it matters, and nothing is scaled
up as if it were measured. A slice is across z at the middle, at the first saved time; "prepare" is the fetch and the
digest of what it needs, "read" its values as one typed array.

| | 32 × 32 × 16 (Small) | 128 × 128 × 64 (Middling) | 128 × 128 × 128 | 256 × 256 × 256 |
| --- | --- | --- | --- | --- |
| Saved times | 4 | 3 | 3 | 2 |
| Level 0, a saved time | 64 KiB, no brick | 4 MiB, 4 bricks | 8 MiB, 8 bricks | 64 MiB, 64 bricks |
| Coarser levels | none | factor 2, 64 × 64 × 32: 640 KiB a time | factor 2, 64<sup>3</sup>: 1.25 MiB a time | factors 2 and 4: 10 MiB and 1.25 MiB a time |
| The present mask | 16 KiB | 1 MiB | 2 MiB | 16 MiB |
| The index | 2,469 bytes, 6 chunks | 6,352 bytes, 23 chunks | 9,910 bytes, 39 chunks | 50,087 bytes, 229 chunks |
| A slice at level 0: fetched | 2 resources, 80 KiB | 2, 5 MiB | 2, 6 MiB | 5, 32 MiB |
| prepared, read | 1 ms, 2 ms | 22 ms, 11 ms | 23 ms, 10 ms | 94 ms, 25 ms |
| A slice at the coarsest level: fetched | (level 0) | 1 resource, 640 KiB | 1, 1.25 MiB | 1, 1.25 MiB |
| The whole grid at level 0: fetched, prepared, read | 80 KiB, 1 ms, 6 ms | 5 MiB, 21 ms, 64 ms | 10 MiB, 29 ms, 126 ms | 80 MiB, 173 ms, 625 ms |
| The reader holds after it | 80 KiB | 5 MiB | 10 MiB | 80 MiB |
| The tools' validator, the whole package | 0.21 s | 3.7 s | 7.1 s | 49 s |
| The reader's whole check (its memory) | 0.02 s (66 MB) | 0.57 s (132 MB) | 1.0 s (197 MB) | 5.6 s (526 MB) |
| The packager | 0.30 s | 8.5 s | 16.6 s | 106 s |

The middling case is as "The sizes" counted it: 4 bricks and 1 at a saved time, one coarser level of 64 × 64 × 32, and a
slice across z at level 0 from 4 bricks (4 MiB), with 1 MiB of the present mask's bricks beside them. A slice's fetch is
the bricks it crosses, a whole layer of them: at 256 an axis, 16 bricks of 1 MiB and their present bricks. The tools'
validator is the slowest part: it reads every value in Python's standard library and makes each level again, about 25 s
a saved time at 256 an axis. The large case (512 × 512 × 256, 256 MiB a saved time) is not measured: the maker writes a
grid through lists of Python numbers, and the tools' validator would need some minutes a saved time; its numbers in "The
sizes" stay counted, not measured (measured since, with the recorder: "Built", the second half of step 6, below). Measured by a script of the lane's scratch, not committed, since the measuring tools
are the view's builder's.

**The choices the building made, each the lane's** (the document's own marks give the lead's answers).
**Answered by the lead on 9 December 2026** (`FOR_THE_LEAD.md`, "The lead on the building of revision 2.0"):

- `between` is required on a grid of nodes and refused on cells; a field's samples are on one track (`track.field` for
  a second); a vector field is refused by the name `field_vector@1`: agreed.
- `field.level` and `field.grid` are new codes (and `field.exchange`, step 6's second half): agreed. `field.level`
  holds levels in a source package, a list of levels that is not `{factor, value, validity}` with the factors 2, 4, 8
  and so on, and a level's values or mask not what level 0 makes. Both validators hold each level against level 0, in
  one pass over level 0 for each level: agreed ("catches silent corruption"), the lead asking that the runtime at the
  4 GiB limit be watched so that the reader's check stays responsive (measured: "Built ... second half", below).
- Levels and bricks are a play package's alone: a source that gives them is refused (`field.level`, `chunk.brick`);
  a source package writes level 0, unbricked: agreed.
- The limits (a grid under 2<sup>32</sup> values, a brick of at most 4 MiB, a run's fields of at most 4 GiB counting
  values, masks, levels and present masks): agreed as provisional until the case at the limit is measured. (The
  limit of a run's fields was promoted at 4 GiB, approved as measured, by the lead on 10 December 2026.)

**The lane's, confirmed as built by the lead on 10 December 2026** (O13: "Confirmed as built; the version becomes
`0.4.0` at promotion"):

- `basis` stands with `linear` alone.
- A field's quantity lists members only where every epoch is a grid.
- A level always gives its mask. Each level is made from level 0, not from the level before it; a level of nodes has
  each axis's nodes divided by the factor and rounded up, so a last node that the factor does not reach is left out.
- A `present` mask that is not cut into bricks is one chunk of its z rows; cut into bricks, it has one row. The limit
  of a brick is one brick of one row.
- The packager's bricks are 64 cells an axis at most (`--brick`), halved along the longest side until one is 4 MiB; its
  resources hold each level by itself, each saved time by itself, its bricks in C order, each value brick followed by
  its mask's. `size.cap` in both validators, and the packager refuses to write more. Its version stays 0.3.0: no byte
  it writes for a source without a grid changes.
- A place on a grid of cells's high face is in its last cell; where `t` is whole a node's value is its own; a value
  needs every cell or node its blend reads, and says not present before masked; between saved times each time's value
  at the place is found first, then blended in time. A coarser level's cell is the one that holds the place by the
  level's own spacing.
- The medium's lifetime holds a field's rows where any value of them is read.

**Not as the document said:** "Neither validator would hold" names "that a level's values are the means of the level
below it"; the brief of this step asked that both validators hold a level against level 0, and they do (agreed by the
lead on 9 December 2026). Given by no row:
`size.cap` for 4 GiB of a run's fields and the packager's refusal of it, which need a grid too large for the suite;
both were exercised once outside it with the limit lowered (`schema/SPATIAL_REPLAY.md`, "Where the two validators
differ").

**Built, 9 December 2026, on the branch `spatial-replay-20-grid-view` made from the lane's integration branch at `1be16510b`: the drawing of a field given on a grid.** "How the view would draw it" and "What the view must never draw" are built for a field with epochs on a grid, but a vector field (an exchange's marks since, section 16) (`VIEWER_AND_PACKAGER.md`, section 14, has what is built, the address's words and the costs measured). An epoch on a grid is drawn as a slice, a see-through volume (offered where its values lie on more than one layer along every axis) and a level surface marched to the first crossing, from its saved rows on the graphics card as 32-bit textures, each value read by its index: a `cell` value in its cell, a `sample_only` node's about its node, `linear` nodes blended by hand; between saved times by the track's policy within `max_gap_s`, a `sample_only` field kept on the screen with its saved time in the legend, and no value past the largest gap. The level read is chosen by the picture's size and the reader's budget, or by the visitor, and a coarser one is said to be the packager's mean, never the recording; the scale's ends are level 0's, from the chunks. The view asks the reader what a time needs, reads it and waits, as for shapes; a read that ends late is never painted; rows no longer needed are let go. A probe reads level 0, giving the coarser level's value, said so, while level 0 is read. A run whose field changes from a rule to a grid draws each in its time. The field along a body's path is charted as recorded where the run recorded it, and otherwise worked out by the viewer, said to be, within the budget. The view's capability list now holds `field_grid@1` and `array_bricks@1`. Each "never draw" is held by a check with a fault planted.

**Built, 9 December 2026, on the lane's branch of revision 2.0: the second half of step 6, an exchange
between bodies and a field, as data.** Built as this document holds it, with answer 5 and the lead's answers of 9
December 2026, on the branch `spatial-replay-20-exchange`, made from `spatial-replay-20` at `71496a519` and merged
into it. It is drawn on the branch `spatial-replay-20-many-bodies-1` (`VIEWER_AND_PACKAGER.md`, section 16). What is built:

- **The track of kind `exchange`, in both validators** (`src/cells/records/spatial_replay_validate.py`,
  `src/spatial/check.js` with `src/spatial/exchange_reader.js`), one verdict and the same codes on every package: its
  `field_id`, a declared field; its `amount`, `{meaning, unit, positive}`, `positive` always given, `from_field` or
  `to_field`; its arrays `cell` (`uint32`) and `amount` (`float64` or `float32`) over `[sample, entity, slot]` and a mask
  over `[sample, entity]`, always given; `sample_only`; each entry's `topology_epoch` an epoch of the field given on a
  grid (a field given by a rule is refused: it has no cells) and the entry inside it; every `cell` a cell of the grid; a
  segment's first row masked; no amount read and not 0 on a cell where `present` is 0; each chunk's least and most of
  the amounts read (`chunk.range`); the bodies' lives. The code is `field.exchange` (agreed by the lead on 9 December
  2026), and `field_exchange@1` is required by presence. The contract's text: `schema/SPATIAL_REPLAY.md`, "An exchange
  between bodies and a field".
- **What a row's slots hold, stated as the lead agreed it on 9 December 2026,** in the contract's text, the producer's
  guide and here: the number of slots is the track's own, any number of 1 or more; a row's slots name every cell the body
  exchanged with since the row saved before; slots that name one cell add, signed; and where two bodies name one cell
  in one row, each entity's slots give its own signed share, the cell's total for the row being the sum over the
  entities that name it (agreed by the lead on 9 December 2026, and held by nothing new: no validator sums across
  entities; the fixture's body-0 and body-1 name one cell in two rows, one taking and one giving, and the reader's
  answer for every body adds them, for one body gives its own). **A slot not used gives the amount
  exactly 0 and names a cell of the grid** (any one, in bounds), so that every `cell` of every slot is held in range with
  no exception, a masked row's too; **the mask is the body's row's, and a row whose mask is 0 says nothing of that
  body,** whatever its slots hold. The document gave an exchange no mask of its own shape; the mask is over `[sample,
  entity]`, one for each body's row, and the lead's two cases are both stated: a slot not used is the first (`amount =
  0` with a cell in bounds), and the second (`validity = 0`) masks a whole row of one body. Both validators hold what can
  be held of it: a cell out of range in any slot of any row, a masked one's too, is `field.exchange`, and so is an amount
  read and not 0 on a cell where the medium is not; a slot not used that gives an amount other than 0 on a cell where
  the medium is cannot be told from one that is used, and is read as used. A masked row whose slots hold an amount on a
  cell where the medium is not passes both, and the reader reads nothing of it (a test plants one).
- **A field with members** (agreed by the lead on 9 December 2026): where its field's quantity lists `members`, an
  exchange's `amount` has a last axis `member`, `[sample, entity, slot, member]`, the field's members in the field's
  order, and `cell` stays `[sample, entity, slot]`. Both validators hold it (`track.array`), the reader answers a
  member's amounts, and the fixture has a field of two members at nodes with an exchange of both.
- **A body that exchanges at more than one place of its own** gives each place as an entity, a part of the body, and
  an exchange's entities are those: the contract needs nothing new (agreed by the lead on 9 December 2026). The fixture
  has a body of two parts that each exchange.
- **Many bodies:** an exchange of a population's members names its `population_id` in place of `entity_ids`, and each
  entry names its population's epoch (`population_epoch`) beside its grid epoch, its arrays `[sample, member, slot]`,
  one place for each of that epoch's members in the table's order; a member's life and the mask are held as a
  population's track's are (`population.track`, `lifetime.sample`).
- **The recorder** (version kept, promoted as 0.4.0) takes an exchange among a run's tracks, `rec.Exchange(fields, cell,
  amount, validity)`, its arrays by grid epoch, and refuses with words, before anything is written, what a validator
  would refuse: an amount not `{meaning, unit, positive}`, a field not given or given by a rule, a segment across two
  epochs, arrays not of the shapes and dtypes above, a mask not of 0 and 1, a first row not masked, a cell out of range,
  an amount on a cell where the medium is not, a value not finite. It works out `field_exchange@1` and each chunk's least
  and most. An exchange of a population's members gives its arrays by the pair of a grid epoch's id and its
  population's epoch's, one place for each of that epoch's members; each entry names its population's epoch, and a mask
  that reads a member outside its life is refused. It refuses a seam with no `seam_origin` too, and a `seam_origin`
  with no seam. Its test gains ten rows of refusals and writes an exchange of entities and one of a population's
  members (about 0.2 s).
- **The packager** carries an exchange as any track, in chunks of rows and never bricks, and writes each chunk's least
  and most of the amounts: "Which arrays give them" names an exchange's amounts, and `cell` and the mask give neither.
  Its code and its version, 0.3.0, are unchanged.
- **The reader** answers an exchange for a drawing and a chart, with no object made for a cell or a slot: for a stretch
  `(from, to]`, the saved rows whose times lie in it, `run.exchangeCells` gives the cells one body or every body met,
  increasing (`Uint32Array`), each with its summed amount, signed as `positive` says (`Float64Array`), and
  `run.exchangeTotals` each body's total (`Float64Array`); `run.exchangeNeeds` and `run.prepareExchange` (with a budget
  and a signal) read what a stretch needs. Sums by cell are kept in an open-addressed table of typed arrays. A stretch
  over two grid epochs has no answer (`epochs`). What each costs at 2<sup>15</sup> bodies of 8 slots, 9 saved times on
  a grid of 64 an axis (the maker's `--bodies 32768`, packed: 34 MB of arrays; one thread of the lane's processors, three
  times, the machine shared with others' work, so the spread is theirs): reading the stretch of the whole run, 9
  resources, 0.19 to 0.48 s; every body's cells over it, 2,097,152 slots of 8 rows summed into 224,002 cells, 0.33 to
  0.66 s, and over half of it 0.15 to 0.29 s; one body's cells, 0.05 to 0.11 ms; every body's total, 40 to 87 ms; one
  body's, 0.08 to 0.16 ms; the reader's heap 18 MB beside 30 MB of arrays. Both validators check that package whole:
  the tools' in 8.5 s (160 MB), the reader's in 4.5 s (180 MB).
- **The fixture `field-exchange`,** by its maker, in invented numbers with the `example` mark: its run `taken`, the
  medium of `field-grid`'s run `solved` on a grid of its own size and seven bodies of twelve slots on a stream of their
  own: one that crosses four blocks of cells between two saved rows, more than one stencil holds; one that meets three
  cells, two slots on one of them, the rest not used; one that gives, beside the region `present` leaves out, its slots
  not used naming a cell where the medium is not; one born and one retired within the run; and a body of two parts that
  each exchange. A field of two members at nodes with an exchange of both. Its run `crowd`, a population of four
  members on a stream cut in two epochs, two born and retired at the cut, with their poses and their exchange. Nothing
  takes the amounts out of the field's values or puts them in. The maker's `--bodies N`, never committed, writes many
  bodies for measuring.
- **Rows:** 25 rows of the table of breaches both read, one at least for each code an exchange can give (an amount
  blended between rows among them: `track.interpolation`) and for each
  sentence of the slots' rule that a validator can hold (an exchange of no slot; a cell out of range in a masked row's
  slot; an amount on a cell where the medium is not, in a slot not used; a mask missing, and one of a value other than 0
  and 1; a first row not masked), and the reader's test of an exchange reads the fixture by hand. The two rows the
  merge round held only by a scratch probe enter the table: two entries of a curve's track whose arrays are swapped,
  and two of a population's.
- **What the views asked of the reader** (`VIEWER_AND_PACKAGER.md`, section 13.1), each added beside the calls as they
  stood, with none of their forms changed: `run.entitiesAt` on a population's pose track (`positions` and
  `orientations`, as an entity track's); `run.memberRows(memberId, trackId)` and `run.lifeOf(memberId)`; a member's id
  taken by `placeSource`, `keyOf` and `emptySeries`; and for a grid's drawing, in the spelling the view wrote down
  (`VIEWER_AND_PACKAGER.md` on the integration branch, "What the view still needs of the reader"):
  `run.fieldRows(fieldId, time, side)`, the saved rows about a time and the weight `u` between them, from the stream's
  times alone; `run.fieldRow(fieldId, segment, row, {level, box, member, into, none})`, one saved row written into the
  view's own `Float32Array`, the package's 32 bits themselves and `none` where no value is given, no 64-bit box made;
  a signal that cancels `prepareField`, whose late reads are not kept; `run.fieldLevels(fieldId)`; `total` beside
  `bytes` in `fieldNeeds`; `run.releaseField(fieldId, {keep})`, keeping exactly those and leaving the store's budget
  alone; `run.fieldTimes(fieldId)`; `run.fieldHeld(fieldId)`; and `store.delay`, a hook that slows the store's reads
  for a test. The maker's `--grid` packages now give one body with a shape, so that a viewer offers the field, and blend
  within the largest gap between their saved times.
- **A seam's frame** (`POPULATIONS.md`, "A large sheet"): the surface's own, agreed by the lead on 9 December 2026, with
  the origin a seam's numbers carry, `seam_origin` on the population that gives them, required where a seam's columns
  are and only there (agreed by the lead on 9 December 2026), held in both validators, the frame once every surface's faces are held, whatever the order of the domains; six
  rows of the table, among them a sound surface whose faces are another population.
- **`value.finite` wherever a number of JSON is checked** (agreed by the lead on 9 December 2026): both validators record
  where a number of JSON that is not finite stands as they parse a document, and a problem said of that place takes
  `value.finite`. No row of the table changed its code; four rows are new, a time, a count of members, a grid's
  spacing and a largest gap, each too large for 64 bits and each `value.finite` alone.
- **The lead's other answers of 9 December 2026** are written where the documents speak of them, each with its date: in
  the "Built" sections of `COMPARISONS.md`, this document and `POPULATIONS.md`, and in the contract's text. Not reading a
  population's or a field's entry once an array of it or its policy is unsound is agreed, tracks on entities keeping
  main's behaviour (`schema/SPATIAL_REPLAY.md`, "Where the two validators differ").
- **The documents:** the contract's text, the schema files and the registry, the specification (sections 8.4 and
  12.6), `AMENDMENTS.md`, `NEXT_REVISION.md`'s rows, `SURFACES.md`'s paragraph on the compact tables, and a ninth
  example of the producer's guide, bodies that take from a level on a grid, run as printed by its test.

**Measured: a quarter of the limit and the Large case** (the first half left both; the lead asked on 9 December 2026
that the runtime at the 4 GiB limit be watched so that the reader's check stays responsive). Written with the recorder
(the maker writes a grid through lists of Python numbers), packed by `pack_replay.py`, checked whole by both
validators, and a first slice across z opened by the reader; 32-bit values; on the lane's processors under a cap of
8 GiB; each package removed after; a script of the lane's scratch, not committed. The disk had 13 to 14 GB free.

| | The Large case, one saved time (512 × 512 × 256) | A quarter of the limit (256 an axis, 12 saved times in 4 segments) |
| --- | --- | --- |
| The recorder writes the source | 77 s, 336 MB | 189 s, 1.02 GB |
| The packager | 402 s, 5.0 GB at most | 1,191 s, 5.5 GB at most |
| The play package | 384 MB: level 0 268 MB, `present` 67 MB, levels 2, 4 and 8 38 MB and their masks 9.6 MB; 587 chunks; an index of 175 KB | 1.20 GB: level 0 1.01 GB, `present` 17 MB, levels 2 and 4 142 MB and their masks 35 MB; 1,298 chunks; an index of 492 KB |
| The tools' validator, the whole package | 215 s, 2.0 GB at most | 509 s, 3.3 GB at most |
| The reader's whole check | 23.2 s, the page answering nothing for 20.3 s of it at once; 1.0 GB held | 58.4 s, nothing for 52.4 s at once; 2.5 GB held |
| A slice across z at level 0: fetched; made ready; read | 17 resources, 134 MB; 0.60 s; 0.19 s | 5 resources, 34 MB; 0.15 s; 0.05 s |
| The same at the coarsest level | level 3: 1 resource, 0.66 MB; 5 ms; 2 ms | level 2: 1 resource, 1.3 MB; 9 ms; 3 ms |

- **The reader's whole check does not stay responsive.** It reads every resource without blocking, then holds a run's
  grids in one synchronous pass (`verifyGrids`): it joins each array's bricks whole, makes each level again from level 0
  and compares it, and holds two to two and a half times the package. The page answers nothing for nearly the whole of
  it: 20 s at 384 MB, 52 s at 1.2 GB; at 4 GiB, in proportion, about three minutes, and 9 to 11 GB held. What would
  make it responsive, not built: hold one saved time at a time (its level 0 joined from its bricks, its levels made
  again and compared, its least and most), its resources read just before within the reader's budget and let go after,
  yielding to the page between saved times and between bricks; or run the whole check in a worker that reports its
  progress. What it holds would then be one saved time and its levels (64 MiB at 256 an axis, 256 MiB in the Large
  case), not the run. Showing a slice needs none of this: it reads what it crosses.
- **The packager holds an entry's values whole,** about 80 bytes a value: it cuts each brick's values into a list of
  Python numbers (`cut_bricks`), beside a list of which values are read and its levels, all at once. An entry of three
  saved times of the Large case passed the cap of 8 GiB and was stopped; one of one saved time took 5.0 GB, entries of
  four saved times at 256 an axis 5.5 GB. A run near the limit packs under the cap only where its stream is cut into
  short segments, as the measurement cut it; one long segment would need tens of GB. Packing a saved time at a time,
  in typed arrays, would bound it; not built.
- **The tools' validator** holds about 2.4 MB a second, about half an hour at 4 GiB, and 3.3 GB at most at a quarter
  of it.
- **The case at the limit itself was not run.** Its source (about 3.5 GB) and its play package (about 4.3 GB) side by
  side, with 6 GB kept free, do not fit the 13 GB the disk had; in proportion it would take about 70 minutes to pack and
  half an hour for the tools' validator, and the reader's whole check would hold 9 to 11 GB. The figures for 4 GiB are
  in proportion to those above, not measured.
- **What it means for the limit,** for the lead: a slice reads only what it crosses (34 MB at 256 an axis, 134 MB in
  the Large case), so the 4 GiB a run's fields may hold is a limit the drawing can meet; the reader's whole check does
  not, today, above about a gigabyte. The limit can stay provisional at 4 GiB with the whole check reworked as above,
  or come down while it is not. Nothing is changed here.
- **The lead's answer, 9 December 2026:** the limit stays at 4 GiB, marked provisional, with the ceiling measured here
  documented: about 1 GiB passes end to end today ("The limits proposed", below). The lead's condition, as given:
  "Before promotion to @3, either complete and measure the post-step-8 streaming packager + off-thread per-row reader check up to 4 GiB, or set the promoted @3 limit to the largest size that actually passes end-to-end without OOM or UI lockup (no unverified 4 GiB ceiling at promotion)." No limit in the code changed.
- **The lead's ruling, 10 December 2026:** 4 GiB is the promoted limit, approved as measured end to end ("Measured,
  end to end", below); neither of the two holds of the page's thread near it need go below a frame, and no worker is
  needed, before promotion.
- **The timings' conditions:** the machine was shared with others' work throughout (a load of 17 to 24), so the
  seconds are indications; what stands is the share of the check the page waits through and what it holds. The
  quarter of the limit was packed, checked and opened with this round's sweeps running on three of the lane's four
  cores (its process on a core of its own from the packager's sixth minute); several short jobs of this round, a
  measurement of one thread and single tests among them, overlapped the Large case's packager. A first try at three
  saved times in one segment at 256 an axis ran beside the whole viewer suite, and its timings are void.

**What the engine's design expects that the contract does not give** (`docs/MOVING_FIELD_EXCHANGE_DESIGN.md` on main,
section 3.3 and Phase 3), for the lead, with the contract left as built:

- Its per-interval debits are `[sample, P, K_st]`, one stencil of 1, 8 or 27 cells to a row. That fits where the run
  saves its exchange at every exchange interval; saved less often, a row names every cell met since the row before, and
  the track's slots must hold them all.
- It latches each interval's own start (`field_interval_sample_time_s`); the contract's row says what moved since the
  row saved before, and keeps no other bounds. Agreed: a run that wants each interval's bounds saves its exchange on a
  stream at that interval.
- Its species come first (`[sample, S_g, ...]`, of a field's values and of its debits); the contract puts a field's
  members last, of its values and of an exchange's amounts, so an exporter of several species transposes: it puts the
  species' axis last (agreed by the lead on 9 December 2026).
- Its ports are `P` of a cell; in the contract each port is an entity, a part of the body (agreed).
- Its sampled concentration is a footprint's weighted mean at the interval's start, held over the interval; the
  contract's `sampled_from` reads as the field's value at the entity's place. No validator holds the two equal
  (agreed): the words of the quantity's meaning say which it is.
- An exporter writes a masked first row in each segment, and a mask of 1 elsewhere; the engine's arrays have no mask.
  An exporter masks each segment's first row (agreed by the lead on 9 December 2026).
- Its section 3.3 cites lines of this document (126, 204, 213, 222) that have moved; the sections it names stand.

**Agreed by the lead on 9 December 2026,** five of the choices this round made, each "open to the lead" until then:
`population_epoch` as the key of a population's epoch on an exchange's entry, beside its grid epoch; `seam_origin` as
the key of a seam's origin, required where a seam's columns are and only there; a `cell` on a grid of nodes naming a
node; a stretch `(from, to]` of the saved rows whose times lie in it, with no answer across two grid epochs; and a
chunk's least and most of an exchange's amounts over every slot and member of the bodies whose rows are read.

**The lane's, answered by the lead on 10 December 2026:** the recorder's arrays of a population's exchange by the
pair (grid epoch, population epoch); a body's life held on its rows read; a seam's frame said only where every
surface's faces are held (O14: confirmed as built); and the generic substitution of `value.finite` for any problem
said of a place, or an ancestor of a place, where a number of JSON that is not finite stands (O8: yes, `value.finite`
alone takes the place of the field's own code, and nothing more is said of that place or above it).

**Built, 9 December 2026, on the branch `spatial-replay-20-many-bodies-1` made from the lane's integration branch at `090400216`: an exchange drawn, and every body's trail.** `VIEWER_AND_PACKAGER.md`, section 16, has what is built, the address's words and what is owed. "What moved" on the run's card draws an exchange as marks on the cells (or nodes) the reader names for a stretch of time the visitor chooses (the whole run so far, or the last stretch before the playhead, of a length set on the card): each mark the reader's sum of the saved rows in the stretch on its cell, signed as the track's `positive` says, on a scale of the amount's own unit centred on zero whose ends say which way is taking and which is giving, as far each way as the largest sum of one cell over the whole run; for every body together or for one body, its own share, the card saying which; for a member of a field that lists members, the one chosen; one draw however many cells, and nothing asked of the reader or made where the stretch holds the same rows. Nothing is drawn between two saved rows or spread over the time between them, no mark stands on a cell the reader does not name, and nothing is taken from the field's values. It is drawn with the field under it or without, in a comparison's arms and in one space, read and awaited as a grid's rows are, a late read never painted. A body's card says what it took over the stretch (the reader's total, its unit and its way) and charts each saved row's own amount as marks. Every body of the chosen body's type, or every member of its population, has its trail drawn at once in one draw, by the rules of a part's path, of the last stretch (as long as the exchange's), so far or the whole run, coloured where one path can be, the chosen body's standing out. The view's capability list now holds `field_exchange@1`. Each "never draw" is held by a check with a fault planted. Not drawn yet: a population's shape placed by a pose track.

**Built, 9 December 2026, on the branch `spatial-replay-20-scale` made from the lane's integration branch at
`24a89781c`: a field end to end, measured up to the limit; and many bodies read without waste.** The
lead's condition for promotion ("The ceiling measured", below) asked for a streaming packager and a reader's check a row
at a time and off the page's thread, measured up to 4 GiB, or the limit set to what passes.

- **The packager streams** (`tools/pack_fields.py`). Each level's saved row is made from that row of level 0, read from
  the source as its bytes; its 64-bit sums and its counts are typed arrays, added in the order they were added before;
  each row is cut into bricks as bytes. No list holds a number for each value. **The bytes it writes are the bytes it
  wrote,** held file by file against the packager at `24a89781c` on 60 packs (and again at the round's last code commit, `35f4fcc41`: 60 packs, none differing): every fixture, and the field fixtures and
  seven awkward grids written by the recorder (signed zeros, tiny and huge numbers, float32 and float64, masks and
  present masks with holes, members, nodes, partial bricks along every axis, two segments) at bricks of 2, 3, 4 and the
  default. It uses the standard library alone. What it holds is one saved row and its levels, the source's data file it
  reads from (at most 1 GiB) and the tools' validator's own, as it checks the source before and the play package after:
  1.24 GB at 256 an axis and 12 saved times, where the source is one data file of 0.96 GB; 2.26 GB at 48 and at 51, where the source's data files are of 1 GiB and two were held at once where one replaced the other, in the tools' validator's reading (mended after these were measured: the check of the source at 48 saved times alone went from 2.19 GB to 1.34 GB, its report the same); and 1.64, 2.21 and 2.65 GB at 1, 3 and 10 saved times of the Large case. It grows with the source's data files up to their cap of 1 GiB, and not with the saved times past it.
- **The tools' validator reads a field's rows one at a time** (`src/cells/records/spatial_replay_validate.py`). The data
  files it has read are kept under 256 MiB, the last one read whatever its size, and what a file about to be read would
  put over it is let go first; one let go is read and held to its length and digest again where it is asked for again.
  A field's entry is read in two passes that say what it said
  before, in its order and its words: first each array read through (a value not finite, a mask over 1, its chunks'
  times), then each row's least and most gathered into its chunks, the rows its medium is sampled in, and each level
  made again and held, said once every row is read, so that a gate an entry fails anywhere still silences what its
  values would say. Its verdicts, codes, words and order are those of the validator at `24a89781c`, held problem for
  problem on 10,027 packages (every field chunk made wrong at two places, broken data files, the sources, and the JSON
  documents at a stride), twice. What it holds does not grow with the saved times: 604 MB, 618 MB and 621 MB at 12, 48 and 51 saved times at 256 an axis, and 1.44, 1.47 and 1.48 GB at 1, 3 and 10 of the Large case. **Its
  time,** profiled at 256 an axis: making each level again from level 0 is more than half of it; reading and placing
  bricks, each chunk's least and most and the digests make the rest. The waste found is mended (a generator over every
  value of a mask, a `sum()` over a generator for each line of a brick, a list of numbers for each level); what remains
  is pure Python's arithmetic. Measured before those mends (the largest of them, a level made again by offsets, took
  62.5 s to 58 s at 256 an axis and 3 saved times): about 21 s a saved row at 256 an axis where it had a processor to itself (259 s for 12 rows) and 30 s where it shared one (1,509 s for 51 rows), and 105 to 230 s a row at the Large case: about half an hour at the limit.
- **The recorder writes a run past 1 GiB into more than one data file** (*the lane's choice, confirmed as built by the
  lead on 10 December 2026, O15*: not in the brief, and needed to write the measured cases with the recorder
  itself). Each array stands whole in one file, `data/arrays.bin` first and `data/arrays-0001.bin` and on after, a
  further one begun where the next array would pass the cap of a data file (1 GiB, which both validators hold); an
  array over the cap is refused in words, and a producer cuts its stream so that each segment's array fits. A cut's
  row is saved in both segments, and counts twice towards the limit. Below the cap it writes the bytes it wrote
  (Milestone 0 recorded again: the same bytes but the engine's own run manifest's digest). It writes each array from
  its own buffer, with no copy.
- **The reader's whole check reads a field a saved row at a time, paced** (`src/spatial/grid_reader.js`,
  `RunView.verify`). A data file that holds only the rows of fields' tracks is let go once it is held to its length
  and digest, and its rows are read again one at a time; each row's buffers are made once and used again; a level is
  made a band of coarse rows a step, a coarse line a call; a grid's present mask is read brick by brick. The work is cut into steps; with a
  `slice` (milliseconds) a `Pacer` gives the thread back on a macrotask between them, and a `signal` stops it. In Node
  it stays one call that ends with its verdict (`checkPackage`). Its verdicts, codes, words and order are those of the
  reader at `24a89781c`, held problem for problem on 9,953 play packages, twice, and on the field fixtures again at
  `f39da8c4f` (8,591 packages old against new, the reader's 8,526 among them, with no difference) and at the round's
  last code commit, `35f4fcc41` (8,591 packages old against new, the reader's 8,526 among them, 364 variants of field-grid's values and 3,900 of field-exchange's, the two validators agreeing: no difference).
- **What a page shows while a check runs** (*the lane's choice, confirmed as built by the lead on 10 December 2026,
  O15*: the plainest that claims nothing unsound). A run is "being checked", never said sound, until its check ends
  (`run.check.state`: checking, sound or refused). A field's saved row is drawn only once the check has held it
  (`run.fieldRowsHeld(field, time, side)`): its chunks read and finite, its mask 0 and 1, its chunks' least and
  most, its levels made again and equal. Where a chunk holds several saved rows (this packager writes one a chunk),
  its least and most is judged at its last row, and its earlier rows are held before that; a wrong one refuses the
  run there. A run is refused from the moment its check finds a field's row failing, or says a problem elsewhere,
  whichever is first; from then no row of it is held. What is wrong is said in its words once that field's rows are
  all read (in the tools' validator's order) and in full once the check ends. A data file the check let go and reads
  again that is no longer as its index says is said where it is read again, as the tools' validator says it, and
  refuses the run. The reader's side is built and tested (a level's value planted wrong: refused at the row, before
  its words; each data file given changed from its second read on: refused, `resource.digest` said, no row held); the
  page's is the view's, built on 10 December 2026 (below, "The page's side").
- **The page's side, built on 10 December 2026** (the view's builder's last round, `VIEWER_AND_PACKAGER.md`, section 18.2). After the runs open, the page begins each run's whole check once the first picture is drawn, with a slice of 8 ms. A run is said "being checked", with the saved rows of its fields held so far, and never sound until its check has ended; then "checked whole by the reader... no problem was said". A field's saved row is drawn, probed or charted along a path only where `fieldRowsHeld` is true: meanwhile the field drawn last of rows the check held stands, said with the time it is of, or, where none was drawn, the slice has the look of loading, said "being checked", and the volume and the level surface draw nothing; nothing of the row is read for the card, and the bodies play meanwhile (`VIEWER_AND_PACKAGER.md`, section 18.9). A run is refused from the moment its check finds a row failing or says a problem: its picture is taken down and kept down, and the card says so, with the reader's codes and words as the reader says them. A visitor who leaves stops the checks (`signal`), and coming back begins them again; the arms changing stops the checks of the arms before; a check of arms let go paints nothing, and its rows count for nothing. While a check runs its store's budget is the page's: the reader pins what its check reads on in and lets go of it after (until the view's round on the reader's two new calls, `VIEWER_AND_PACKAGER.md`, section 18.15, the view held the budget at no limit itself while a check ran). Held by the browser check's rows on `field-grid` and on a variant with a level made wrong by the reader test's recipe at the saved row of 0.75 s, each "never draw" with a fault planted.
- **Read by the view** (the view's last round of revision 2.0, 10 December 2026, `VIEWER_AND_PACKAGER.md`, section 18.3): the scene places every body and every turning part from one `framesAt` a placing, into its own buffers, where it asked for each body's frame and each part's phase: at 32 bodies by their models a frame asks one read in place of 32 frames and 160 phases (the reader's answers made, 193 a frame in place of 578; about 0.43 MB allocated a placing in place of 1.34 MB), at 256 one in place of 256 and 1,280 (1,500 answers in place of 4,610; about 2.8 MB in place of 9.8 MB). What it places is byte for byte what it placed before, held at twelve placings (nine times, three on both sides) at 32 and 256 bodies, and every frame it places is the reader's `frame()` bit for bit, held with faults planted. A picture of a run's own shapes on its bodies alone reads them typed too since the view's round on the reader's two new calls (`VIEWER_AND_PACKAGER.md`, section 18.16): one `framesAt` a placing, given the frames the scene places as a list made once, which reads the pose track and no phase track. `phasesAt` is not read by the view yet: the lens's sharpness, which reads each turning part's angle at most twice a frame (none for a part of a body a few pixels on the screen or wholly off it, since the view's polish round: `VIEWER_AND_PACKAGER.md`, section 18.11), needs each reading's segment and next saved time. A body's chart of its rows of an exchange reads `rows_read`: a masked row is no mark, and a row that moved nothing a mark at 0.
- **What holds the thread** (measured in Node, below; a browser was not measured). The check's holds between its
  yields, as the thread's own processor time, do not grow with the size: about 7 ms at the median, about 10 ms at the
  99th percentile and 12 to 17 ms at most, at every size, none of 420 to 3,952 holds a run over a frame of 16.7 ms (at
  `bde02a304`, one run a case, on processors 10 to 51% busy, the check's own process among them). Measured before, one band of a level
  now and then held the thread 70 to 167 ms: a level's plane was made in one call whose long loops the engine entered
  part way and left by a deoptimisation nearly every call; it is now made a coarse line a call (`levelLine`), with the
  same arithmetic in the same order (bit for bit on 400 random rows). The collector is not what holds it
  (`node --trace-gc`: each full collection 2 to 10 ms, of a heap of about 6 MB; the buffers are outside it). **What a
  hold leaves out does pass a frame,** as the event loop's stalls show, each with the thread's own time in it: chiefly
  the thread's work in reading each data file (in Node the folder resolver's copy of it and the digest's copy, 6 to
  11 ms a file of 4 MiB, measured alone), which comes on top of a hold. At the Large case 1, 4 and 14 stalls a run, at
  1, 3 and 10 saved times, held the thread 17 to 40 ms of its own time, beside the two below; none did at 256 an axis.
  Two holds grow with the size. Opening a run, before any check, holds the thread while its index is read, parsed and
  held, as it did before this round: 22 to 34 ms at 1 to 12 saved times, 72 to 76 ms at the cases near the limit (an
  index of 1.6 MB, 4,219 to 4,496 chunks); a page opens a run whether it checks it or not. And the packager writes a
  grid's present mask whole in one resource (16 MiB at 256 an axis, 64 MiB at the Large case), and the digest of a
  resource copies it on the thread that asks (WebCrypto copies what it digests; in Node the folder resolver copies it
  once more): up to 25 ms at 256 an axis, and 111 to 114 ms at the Large case, about 50 ms of it the folder resolver's
  copy, which a page's fetch does not make, and 64 to 74 ms the digest's (measured alone). A page's first slice reads
  the same resource, check or no check. *Not mended this round, the lane's proposals:* the packager
  writing a present mask in resources of the target size (4 MiB), which changes a play package's bytes; a run's index
  read in steps when it is opened; or the check, and the opening, run in a worker, which would take every hold here
  off the page. *The lead, 10 December 2026:* neither hold need go below a frame, and no worker is needed, before
  promotion.
- **Many bodies read without waste** (`RunView.framesAt`, `RunView.phasesAt`): every frame of a run in the world at one
  time, each composed once and each parent's world used by its children, written into the caller's own typed arrays
  (or the run's, used again at every call), the same 64 bits as `frame()` gives (held bit for bit on every fixture
  with frames, at 33 times on both sides); every phase track's every entity at once, as `sample()` reads it. No object
  is made for a frame or an entity: at each call each pose track and each phase track is read once, its answer an
  object with typed views over the stored chunks or the track's own buffers. `sample`, `pose` and `valuesAt` keep their
  forms, and still make at each call their answer (`sample` and `pose` one object more, the rest of what they read),
  `valuesAt` one function (its reader of a row), and for each role a view of its numbers in the stored chunk (a new
  array where two rows are blended); what they made besides is taken away: a track's roles and an entry's held roles
  are made once, and a mask's flag and a chunk's times are read with nothing made for them. An exchange's totals give, beside each body's total,
  the rows of the stretch it was read in (`read`; `rows_read` for one), so that a row masked is told from a row that
  moved nothing.

**Measured, end to end, 9 December 2026** (`scale/` of the lane's scratch; each package written by the recorder,
packed, checked whole by both validators and opened; every package kept). A field of 32-bit values with a present mask
and no mask of its own, on a grid of 256 an axis and on the Large case's 512 × 512 × 256, its stream cut so that each
array is at most 1 GiB. Each tool's time is its processor time, with its wall time beside it; the lane's eight processors were shared throughout with the view builder's and the lane's other work, so a tool's wall time is marked void where it got under 90% of a processor. The tools ran from a tree frozen for the measurements: the recorder and the packager as they stand at the head, and the tools' validator as it stood before its waste was mended (`f7eb891bc`: a level made again by offsets, a mask's values and a level's held at C speed, a brick's lines placed by their own offsets) and before a data file was let go before the next is read (`3723169ea`); the packager checks with that validator too. The
recorder's memory holds the producer's own arrays (the run handed in whole). The reader's figures are Node's, with a
slice of 8 ms: the check's at the branch's head (`holds.mjs`), the first slice and the play-through one commit before
it, which changed only the check (`reader_scale.mjs`); a reader's wall times are on processors others were using.

| Case | Rows (saved times) | Play package (its fields' arrays) | Recorder | Packager (checks the source and what it made) | Tools' validator |
| --- | --- | --- | --- | --- | --- |
| 512×512×256 | 1 (1) | 384 MB (383 MB) | 13 s (13 s wall); 1.42 GB | 165 s (165 s wall); 1.64 GB | 105 s (106 s wall); 1.44 GB |
| 512×512×256 | 3 (3) | 1.02 GB (1.02 GB) | 45 s (45 s wall); 2.67 GB | 560 s (574 s wall); 2.21 GB | 697 s (842 s wall, void: 82% of a processor); 1.47 GB |
| 512×512×256 | 12 (10) | 3.86 GB (3.86 GB) | 297 s (584 s wall, void: 50% of a processor); 5.56 GB | 3,210 s (4,816 s wall, void: 66% of a processor); 2.65 GB | 1,809 s (1,891 s wall); 1.48 GB |
| 512×512×256 | 15 (12) | none | 301 s (335 s wall, void: 89% of a processor); 6.37 GB | refused, as it should be, after checking the source (208 s): its fields over all levels would be 4,811,259,904 bytes, over the limit of 4,294,967,296; nothing written | not run |
| 256×256×256 | 12 (12) | 964 MB (964 MB) | 28 s (28 s wall); 1.97 GB | 400 s (402 s wall); 1.24 GB | 259 s (259 s wall); 604 MB |
| 256×256×256 | 51 (48) | 4.04 GB (4.04 GB) | 193 s (220 s wall, void: 87% of a processor); 5.69 GB | 3,039 s (5,568 s wall, void: 54% of a processor); 2.26 GB | 1,509 s (1,578 s wall); 618 MB |
| 256×256×256 | 54 (51) | 4.28 GB (4.28 GB) | 252 s (281 s wall, void: 89% of a processor); 5.90 GB | 2,147 s (2,219 s wall); 2.26 GB | 1,582 s (1,585 s wall); 621 MB |

| Case | The whole check: the thread's time (wall) | Its holds between yields, the thread's time: median, 99th percentile, most (over a frame, of all) | Opening the run: the thread's time in its longest stall (wall) | A data file read whole (the present mask's): the same | The check's memory at most | First slice at level 0: resources, bytes; made ready, read | At the coarsest level | Played through every saved time: at most made ready, read | Processors' share busy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512×512×256, 1 row | 6 s (9 s) | 6.8, 10, 14.1 ms (0 of 420) | 22 ms (25 ms) | 114 ms (118 ms) | 907 MB | 17, 134 MB; 525 ms, 110 ms | level 3: 1, 655 kB; 3 ms, 2 ms | 1 in 0.5 s; 388 ms, 98 ms | cpu14 30% cpu15 12% cpu30 10% cpu31 51% |
| 512×512×256, 3 rows | 14 s (25 s) | 6.8, 10.4, 14.5 ms (0 of 1040) | 34 ms (35 ms) | 112 ms (115 ms) | 972 MB | 17, 134 MB; 423 ms, 94 ms | level 3: 1, 655 kB; 3 ms, 2 ms | 3 in 0.9 s; 456 ms, 98 ms | cpu14 35% cpu15 33% cpu30 18% cpu31 13% |
| 512×512×256, 12 rows | 54 s (94 s) | 6.7, 9.9, 16.7 ms (0 of 3952) | 76 ms (82 ms) | 111 ms (113 ms) | 1.01 GB | 17, 134 MB; 405 ms, 98 ms | level 3: 1, 655 kB; 3 ms, 2 ms | 10 in 2.1 s; 474 ms, 150 ms | cpu14 20% cpu15 27% cpu30 30% cpu31 23% |
| 512×512×256, 15 rows | no play package | | | | | | | | |
| 256×256×256, 12 rows | 12 s (21 s) | 6.6, 10.2, 12 ms (0 of 812) | 30 ms (34 ms) | under a frame | 390 MB | 5, 34 MB; 98 ms, 42 ms | level 2: 1, 1 MB; 12 ms, 2 ms | 12 in 0.7 s; 44 ms, 34 ms | cpu14 33% cpu15 20% cpu30 38% cpu31 13% |
| 256×256×256, 51 rows | 53 s (91 s) | 6.7, 10.2, 14.4 ms (0 of 3610) | 72 ms (80 ms) | under a frame | 414 MB | 5, 34 MB; 98 ms, 30 ms | level 2: 1, 1 MB; 12 ms, 2 ms | 48 in 2.4 s; 58 ms, 36 ms | cpu14 25% cpu15 26% cpu30 32% cpu31 25% |
| 256×256×256, 54 rows | 56 s (97 s) | 6.6, 10, 13.9 ms (0 of 3823) | 75 ms (79 ms) | 25 ms (26 ms) | 405 MB | 5, 34 MB; 98 ms, 31 ms | level 2: 1, 1 MB; 8 ms, 3 ms | 51 in 2.7 s; 64 ms, 40 ms | cpu14 37% cpu15 22% cpu30 25% cpu31 22% |

**The largest that passes end to end.** **Without running out of memory: every size up to the limit.** The largest measured, 256 an axis at 51 saved times (54 rows; a play package of 4.28 GB whose fields are 4,277,666,224 bytes, 3.98 GiB of the 4 GiB), was recorded, packed in 2.26 GB at most, and checked whole by the tools' validator in 621 MB and by the reader's whole check in 405 MB; the recorder held 5.90 GB, the producer's arrays handed in whole, all under a cap of 8 GiB. The Large case at 12 saved times (15 rows, 4,811,259,904 bytes of fields) is over the limit, and the packager refused it, writing nothing. **Without the page held more than a frame: none, as measured.** The reader's whole check, paced, held the thread no longer than a frame between its yields at any size (at most 12 to 17 ms of its own time); at the Large case, with the reading of its data files, it was held 17 to 40 ms a few times a run. Opening a run, before any check, held it 22 to 34 ms at the smallest cases and 72 to 76 ms near the limit, and a present mask read whole held it up to 25 ms at 256 an axis and 111 to 114 ms at the Large case; both are the reader's as it stood before this round, and both grow with the size. Nothing locks the page: no stall measured passed 114 ms of the thread's own time. These are Node's figures, one run a case at `bde02a304`; a browser was not measured. In the lead's words, without out-of-memory or the page locked up, the ceiling measured is the limit itself.
The lead approved it on 10 December 2026: 4 GiB is the promoted limit.

**The reader's loose ends, 10 December 2026** (on the branch `spatial-replay-20-polish-data`, after the view's round
that runs each run's check paced on the page: `VIEWER_AND_PACKAGER.md`, section 18). Nothing of the contract changed: no
field, no code, no verdict, and the problems are said in the same words and order (the sweeps of the reader, old
against new, at no difference). What changed, in the reader alone:

- **The rows a page looks at are held first.** `RunView.fieldRowsFirst([{ fieldId, time, side }, ...])` names them,
  before the check or while it runs (as the playhead moves); the check takes those rows next, then goes on in its
  order, and gives the page a step after each row so that it may draw it and move its asking. Each row's facts are kept,
  and what is said of a field is said once its rows are all read, from those facts in the order of the rows, so the
  order rows are taken in changes no word; a chunk's least and most is held once the last of its rows is added. On a
  field of 128 an axis and 12 saved times, in Node, paced: the row looked at was held 3.5 s after the check began, six
  rows after its first, and is now its first, 0.4 s after; the check took 4.4 s, now 2.7 s. Asking never throws: a time
  whose field's saved times are not as the index says is left out of the rows asked for, and `fieldRowsHeld` gives
  false there; before, both threw the times' problem (`chunk.time`, `segment.support`) and stopped the check, in 5 of
  `field-grid`'s play variants, found by the sweep that follows. Swept, problem for problem in order: the reader asking
  for rows first as a page would (every grid field's rows at the run's end before its check, another time at its
  pauses) against the plain reader, on `field-grid`'s 4,965 variants (4,930 read by the reader), `field-exchange`'s
  2,605 (2,576) and `bodies-in-medium`'s 1,438 (1,429); and the tools' validator against the asking reader on the
  grid's 364 values and the exchange's 3,900: no difference.
- **Each data file is read once by the check,** and the row asked for first once for the check and the picture
  together: a file of fields' rows is read with its rows (its digest and every check of its rows at once), the others
  first; a row's files are unpinned once no row left needs them, and stay while the store is within its budget (since 2
  January 2027: before, they were let go at once); past it they are let go, but those of a row asked for first, which
  the page then reads held (its budget lets go of them in turn). Counted by the resolver's own calls, after one read of
  the field's saved times made first, the same way for both readers (by the measuring script, not the check):
  `field-grid`'s run `solved`, 28 data files, 67 fetches in its check (2 files once, 15 twice, 5 three times, 5 four
  times) and 1 for the picture, now 27 and none; the field of 128 an axis, 39 data files, 98 fetches of 335.5 MB and 2
  for the picture (8.4 MB), now 38 of 118.5 MB and none. With no such read first, the test's count: each of
  `field-grid`'s 28 data files fetched once by the check, and none for the picture. A data file's problem is said where
  the check has always said it, among the others in the index's order.
- **The store's budget is the page's** throughout: the check no longer sets it to no limit. It holds beyond it only
  the run's data files that are not fields' rows, the files of the rows it is reading and, where the page lets it ask
  for several at once (`atOnce`), at most 16 MiB of those that come next, each pinned
  (`ArrayStore.pin`) so that the page's own reads never evict them; when it ends, is stopped or fails it unpins them,
  and lets go of what it alone fetched while the store holds more than its budget.
- **A data file let go all the same is read again,** before the arrays in it are read on: the same bytes, checked as
  before; others, `resource.digest`, the run refused. Before, an array whose file was let go was taken for one that could
  not be read, and silently not held.
- **The check's longest hold is its own, counted whole.** The stretch before each fetch it waits on, and the last
  after its last step, were not counted, and the arrays that are not a field's were held in one stretch: measured from
  outside (an event-loop probe, Node, a slice of 8 ms), `bodies-in-medium` of 32 bodies held 11.1 ms at once where the
  check said 0.7, and of 256 bodies 52.2 ms where it said 13.6. Each track's entry is now a step, a chunk's least and
  most a plane a step, and every stretch is counted: 8.5 ms against 8.3, 16.0 against 15.8, and on the field of 128 an
  axis 15.0 against 14.5 (a chunk's first view, its values held finite, is now the longest step). So of the 57 ms the
  view measured of a page's longest task at 128 an axis, the reader's own is at most what it now says (about 15 ms in
  Node); the rest is the page's own work in the same task, at the check's pauses (its card written, and the picture
  placed again as rows are held: `spatial_checks.js`), which this round did not measure in a browser. The field of 256
  an axis (the view's 85 ms) was not measured in this round at all. `onProgress`'s `done` is the check's own work, in
  its own units, not cells.
- **`framesAt` for the frames a caller wants** (`frames`, a list of ids or a mask, made once): only those and what they
  hang from are read and composed, bit for bit `frame()`. A picture of 32 bodies on their own shapes: every frame typed
  read the pose track once and 160 phase tracks (224 `lives`); the 32 bodies' frames alone, the pose track once and no
  phase track (64 `lives`); each body's `frame()` alone, 64 `frame`, 32 `pose`. At 256 bodies: 1,280 phase tracks and
  1,792 `lives` against none and 512.

## What is missing, and why it is general

Revision 1.6 records values on things: on an entity, on a curve's points and, in the lane's proposals, on a
surface's faces and vertices. It cannot say what a quantity is at a place where no thing is.

Three kinds of run need that, whatever they model:

- **A setting that is stated.** A bath held at one level, or a level that rises along a direction, is a few numbers
  in the run's setup. Today a package can say it only in words.
- **A medium that a model solves.** A model that solves a quantity on a grid saves a block of numbers at each saved
  time. Section 4.2 of the specification reserves this ("Regular-grid fields"), with no reader.
- **A body that moves through a medium it changes.** What the body took, and from where, is recorded by the model
  step by step. A picture of the wake has to come from that record.

The first replay path has a small instance of the first kind: a bath held at its values (`SURFACES.md`, "What the
first path carries"). That one stays a quantity of an entity. A field is for a quantity that has a place.

## The main choice

**One declaration, two ways to give the values, two capabilities.**

A field is a quantity in space: what it means and its unit, the frame it is given in, the entity it belongs to (the
medium), and epochs. In each epoch its values are given exactly one way:

- **by a rule** the epoch states, in a few numbers, exact at any place; or
- **by samples on a grid** the epoch declares, on a stream, as a track of a new kind, `field`.

This is the sentence surfaces have for their vertices ("a static array, or the entries of one track of kind
`surface`", `SURFACES.md`), said of values.

**Why two capabilities.** The two ask different things of a reader. A rule needs no array, no fetch and no memory: a
reader that draws nothing in space can still evaluate it for a chart. A grid needs bricks fetched for a time and a
region, levels, and a budget. A package that states a uniform bath must not be refused by a reader that cannot fetch
a volume. So `field_rule@1` and `field_grid@1`, and by presence: a view requires each wherever an epoch gives a rule
or a grid.

**Why one declaration.** Everything else is the same and is written once: the `quantity` object, the frame, the
medium, the reader's one call (the value at a place and a time, and how it was got), and all of the drawing. A field
has one id, so that a colour choice, a chart, an exchange and a comparison each name a field one way.

**Set aside:**

- **A grid as a kind of domain, with an association on a quantity,** the pattern of surfaces and the seam section 8.3
  reserves ("regular grids"). It fits the sampled form alone. A rule has no array and no stream, so it cannot be a
  track; fields would then be two things in two sections, named two ways. It was put to the lead as question 1,
  since it leaves a pattern the lead agreed for surfaces. The lead agreed, and retired section 8.3's reserved kind
  (answer 1).
- **A rule's numbers on a stream,** as a held control is recorded (section 17.4). Every time rule is then reused, but
  the commonest field, one constant bath, would cost a stream, two arrays and a resource to say one number, and a
  validator would open arrays to read a rule.
- **A formula as text.** A formula is code by another name (section 3.1: a package holds no executable code). Forms
  come from a table.
- **One capability for both.** A reader would then have to hold volumes to be allowed to read a constant.

## What a package would hold

### A field (`fields[]`, a new section of the view)

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `field_id` | id | required | Once among the view's fields. |
| `label` | words | required | Its name in the view. |
| `entity_id` | entity id | required | A declared entity: the medium the field is of. Its totals are that entity's quantities. |
| `frame_id` | id | required | A declared frame or `world`. Places, the grid's axes and a vector's rule numbers are in it. A field in a frame that moves goes with it. |
| `quantity` | object | required | The `quantity` object of a quantity track, held by the same code: `meaning`, `unit`, `role`, and `members` where it has them. |
| `epochs` | list | required | At least one, held as a domain's epochs are (rule 1: each begins where the one before ends, as the same number). Each has `epoch_id`, `start_s`, `end_s` and exactly one of `rule` and `grid`. |

### An epoch given by a rule

`rule` is an object: `form`, the form's own fields, `region` and `origin`. Lengths are in the run's length unit and
values in the quantity's unit.

| `form` | Its fields | The value at a place *p* |
| --- | --- | --- |
| `uniform` | `value` (a number) | `value` |
| `gradient` | `value` (a number), `at` (three numbers), `gradient` (three numbers, the unit over a length) | `(((value + gx*(px-ax)) + gy*(py-ay)) + gz*(pz-az))` |
| `step` | `below`, `above` (numbers), `at` (three numbers), `normal` (three numbers, a unit vector, rule 7) | `above` where `((nx*(px-ax) + ny*(py-ay)) + nz*(pz-az)) >= 0.0`; else `below` |

- **The arithmetic is stated** (answer 3). Each form is worked out in scalar 64-bit arithmetic, one operation at a
  time, strictly from the left as the brackets show: each difference, each product and each sum is rounded on its
  own. No product and sum are fused into one operation, and no other contraction is made. The gradient's brackets
  are the answer's own. The step's sum is added in the order this proposal gave it, from the left, and is compared
  with `>= 0.0`: a sum of `-0.0` is not below zero, so it gives `above`.
- **Every number of a rule is finite** (`value.finite`, answer 3): `value`, `below`, `above`, each part of `at`, of
  `gradient` and of `normal`, and each part of a box's `low` and `high`.
- **The test a form passes to be in the table:** a setting commonly has it, and two readers compute it to the same
  64-bit number. The three use only subtraction, addition, multiplication and comparison in a stated order, so they
  do. A form that needs an exponential or another transcendental function (a decaying profile, a spreading release)
  does not pass: two readers differ in its last digit. Such a form is deferred until an explicit error bound is
  declared (answer 3), as 32-bit coordinates wait for theirs.
- **`region`** is `{"kind": "everywhere"}` or `{"kind": "box", "low": [x, y, z], "high": [x, y, z]}` with `low` below
  `high` in every part. Outside its region a field has no value.
- **`origin`** is an origin, as a track has one: a rule is usually `prescribed`.
- **Change at stated times** is a new epoch. Within an epoch a rule's numbers do not change.

### An epoch given on a grid

`grid` is an object:

| Field | Type | What it means |
| --- | --- | --- |
| `shape` | three whole numbers, each at least 1 | The number of values along the frame's x, y and z. Fewer than 2<sup>32</sup> in all. |
| `low` | three numbers | The grid's low corner: the corner of its first cell, or its first node. |
| `spacing` | three numbers above 0 | The size of a cell, or the distance between nodes, along each axis. |
| `values_at` | `cell` or `node` | A value for each cell, which is the cell's; or a value at each node. |
| `between` | `sample_only` or `linear` | For `node` only. `sample_only`: known at the nodes and nowhere else. `linear`: straight between the eight nodes of a cell, with `basis` in words, as a policy in time gives its basis. |
| `arrays.present` | array id, optional | A static mask, `uint8` over `[z, y, x]`: 1 where the medium is. Absent, it is everywhere on the grid. It may give `bricks` ("Storage", below): the one exception to "a static array is one chunk", which the lead granted (answer 1). |

- **Where a value lies.** Cell *(i, j, k)* reaches from `low + (i, j, k)·spacing` to one spacing further. Node
  *(i, j, k)* is at `low + (i, j, k)·spacing`. A grid of cells covers `shape·spacing`; a grid of nodes covers
  `(shape − 1)·spacing`, and an axis with one node has no extent: the field is then given on a plane or along a line.
- **A grid at an angle** is a grid in a frame that is turned. A grid has no rotation of its own.
- **A cell's number,** where one is needed, is `i + nx·(j + ny·k)`.

### The samples: a track of kind `field`

It carries values only; what they mean is the field's `quantity`, as a `surface` track carries vertices only.

| | |
| --- | --- |
| Its own fields | `field_id`. `entity_ids` is the field's one entity and nothing else, `[entity_id]` of the field's own declaration: the medium. A field's track never gives `population_id` (answer 1). Its `stream_id` is any stream: a field is usually saved less often than the bodies, on a stream of its own (the fixture `two-clocks` shows two rates). |
| Arrays | `value`: `[z, y, x]` after `sample`, `float32` or `float64`, x last and fastest, so a brick goes to the card as it lies. With members, `[z, y, x, member]`. |
| Mask | `validity`: `uint8` over `[sample, z, y, x]`. A value is read where it and `present` are both 1. |
| Policies in time | `linear`, `hold`, `sample_only`, with `max_gap_s` and `basis` as any track. |
| Each entry | `topology_epoch`, an epoch of the field that gives a `grid`; the entry lies inside it (rule 20, as a curve's). |
| Each entry, play level | `levels`: a list of coarser copies, each `{factor, value, validity}`, `factor` 2, 4, 8 and so on. |

- **Levels are the packager's** (answer 4). A level of `cell` values gives each coarse cell the mean of its fine
  cells, and gives it only where all of them are given. A level of `node` values keeps every second node, so its
  values are saved values. Each is stated in `detail.recording_reduction` with `stage: "packaging"`. A source package
  has none.
- **A grid that the factor does not divide.** Along each axis a level has the level 0 number of values divided by
  `factor`, rounded up. Where the factor does not divide the number of cells along an axis, the last coarse cell on
  that axis holds only the fine cells that remain. Its value is the mean of those, given only where all of those are
  given. It is not masked for being partial, and it reaches to the grid's high edge and no further, so it is smaller
  than its neighbours, as a brick at the high edge is. *The lane's choice, agreed by the lead on 10 December 2026
  (O11: the mean of the fine cells that remain, not masked):* answer 4 asks that the policy be stated and names two,
  this one and masking the partial edge cell.
- **Precision.** `float32` is enough to look at a field: seven digits, more than a colour scale shows. It is not
  enough, and `float64` is kept, where:
  - a difference that matters is under one part in ten million of the value it rides on, as a faint wake on a high
    level is (or the producer records the difference from a stated level as a quantity of its own);
  - values are to be added up over many cells, since a sum of 32-bit values loses digits. A total is better
    recorded as the medium's own quantity than worked out by a reader (section 17.4);
  - the run computed in 64 bits and the package claims the saved numbers. Narrowing them is then a recording
    reduction with its checked error (section 10.3), made by the packager, never by the recorder.
- **A vector field** is the stated extension, `field_vector@1`: the field's `quantity` gives `components` and
  `basis_frame_id` as a vector quantity does, a rule's values are three numbers, and the arrays gain a last axis
  `xyz`. Nothing else changes.

### Storage: bricks, and each chunk's least and most

- **`bricks`** on an array's descriptor: `[bz, by, bx]`, the cells of one brick along each axis. Each chunk then
  gives `brick: [kz, ky, kx]` beside its rows, and the chunks hold each brick of each row once. A brick at the
  grid's high edge holds only the cells there are: nothing is padded. An array that gives `bricks` needs
  `array_bricks@1`.
- **`value_min` and `value_max`** on each chunk of every array of numbers that a scale is read from (answer 4): the
  least and the most of the chunk's values that are read. A value is read where its mask, and for a field the grid's
  `present` too, is 1.
  - **Both or neither.** A chunk with no read value gives neither key. No chunk gives one of them alone.
  - **Held as numbers.** The recorder and the packager write them and the validators hold them (`chunk.range`),
    comparing as numbers: `-0.0` and `0.0` are equal.
  - **With members,** they are over the whole chunk: the read entries of every member together, not a pair for each
    member.
  - **What they serve.** The colour scale of a quantity of one number is read from the index and from no
    resource, however large the run (`src/spatial/range.js`; before step 4 the reader's pass read at most 32 MiB and
    then said it could not). One member's own scale is still read from the arrays, at most 32 MiB, since the pair is
    the whole chunk's; past that it is its quantity's pair. A pass that looks for a level skips the bricks that cannot
    hold it.

**Which arrays give them.** Every array a package names is in one row. A chunk of an array that gives them has both
(or neither, where it has no read value). A chunk of an array that omits them has neither.

| Array | Least and most | By |
| --- | --- | --- |
| A field's `value`, and each level's `value` | gives | Answer 4: field values |
| A quantity's `value` that is a number, with or without members: on entities, on a population's members, on a curve's points, on a surface's faces or vertices | gives | Answer 4: scalar and member quantity values |
| An exchange's `amount` | gives | Answer 4 |
| A mask: `validity` of any track, a level's `validity`, a grid's `present` | omits | Answer 4: masks |
| A table of ids or of indices: an exchange's `cell`; a population table's `numbers`, `parent`, `from` and `to` (`POPULATIONS.md`) | omits | Answer 4 |
| A pose's `position` and `orientation` | omits | Answer 4: geometric arrays that are no scale |
| The other arrays of geometry: a `value` of a position or of a direction, a curve's `points` and `material`, a material frame's `orientation`, a surface's `vertices`, `face_offsets` and `face_vertices`, a junction's `seam` | omits | The lane's choice, read from the answer's "etc.", agreed by the lead on 10 December 2026 (O9) |
| A population table's flags (`born`, `retired`, `has_parent`, `has_seam`) and its times (`birth_s`, `death_s`) | omits | The lane's choice, agreed by the lead on 10 December 2026 (O9): the flags are masks, and no scale is read from a life |
| A quantity's `value` that is a vector or a category; a phase's `value`; a segment's `time`, which has `time_min_s` and `time_max_s` | omits | The lane's choice, agreed by the lead on 10 December 2026 (O9): the answer names none of them. The view offers no scale of three numbers, and a category's scale is its named numbers |
| A vector field's `value` | settled with `field_vector@1`, when it is designed | |

### An exchange between bodies and a field (`field_exchange@1`)

A track of kind `exchange` records what moved between each of its entities and the cells of a field's grid.

| | |
| --- | --- |
| Its own fields | `field_id`; `amount`: `{meaning, unit, positive}`, `positive` being `from_field` or `to_field`. |
| Arrays | `cell`: `uint32` over `[entity, slot]`, a cell's number; `amount`: `float64` or `float32` over `[entity, slot]`, with a last axis `member` where the field lists members (agreed by the lead on 9 December 2026). A mask over `[entity]`, the body's row's, always given (each after `sample`). |
| What a row says | What moved since the row before it in its segment. A segment's first row covers no time and is masked. |
| Policy | `sample_only`. An amount over an interval is never interpolated. |
| Each entry | `topology_epoch`, a grid epoch of the field. Every `cell` is a cell of it. |

A slot that is not used gives the amount exactly 0 and names a cell of the grid, any one, so that every cell of every
slot is a cell of the grid; a row whose mask is 0 says nothing of that body, whatever its slots hold (the rule the lead
asked be stated, 9 December 2026). A field given by a rule has no cells: what a body took from it is a quantity of the
body.

- **The amount is signed, and `positive` says which way** (answer 5): `from_field` or `to_field`, always given.
- **Several slots on one cell add.** Where two or more slots of one body, in one row, name the same cell with amounts
  that are not 0, each is a part of what moved between that body and that cell since the row before. The parts add:
  the cell's amount for that body and row is their sum, signed, and the view shows the sum. No slot replaces
  another. Agreed by the lead on 9 December 2026, with the rule of a slot not used (above), which the lead asked be
  stated.
- **Two bodies that name one cell in one row:** each entity's slots give that entity's own signed share on the cell,
  and the cell's total for the row is the sum over the entities that name it. Several slots on one cell are one
  entity's; this is several entities. Agreed by the lead on 9 December 2026; no validator sums across entities.
- **No amount on a cell that is not there** (answer 5). An amount that is read (its row's mask is 1) and is not 0
  names a cell where the grid's `present` is 1. A grid with no `present` is there everywhere.
- **A field with members:** an exchange's `amount` has a last axis `member`, the field's members in its order, and
  `cell` none, the cells a body met being the same for every member (agreed by the lead on 9 December 2026).
- **A body that exchanges at more than one place of its own** gives each place as an entity, a part of the body, and an
  exchange's entities are those (agreed by the lead on 9 December 2026).
- **A run that wants each exchange interval's own bounds** saves its exchange on a stream at that interval: the
  contract needs nothing more (agreed by the lead on 9 December 2026).

### The field as a body met it

A quantity of an entity may say `sampled_from: {"field_id": ...}`: the field's value at the entity's place, as the
run had it at each of its own steps. The view shows it with the field. It serves a field given either way, and needs
no capability of its own: a reader that passes it over shows the quantity as any other and misreads nothing. That is
said of a reader of `@3`: an older reader refuses the package by its format and never meets the field.

### A worked example

Invented numbers. A medium with one level that rises along x by rule, and one level a model solved on a grid of
128 by 128 by 64 cells. The view's part:

```json
{
 "fields": [
  {"field_id": "set-level", "label": "The level that is set", "entity_id": "medium", "frame_id": "world",
   "quantity": {"meaning": "Level of the first substance in the medium", "unit": "uM", "role": "state"},
   "epochs": [
    {"epoch_id": "r0", "start_s": 0.0, "end_s": null,
     "rule": {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0], "gradient": [0.001953125, 0.0, 0.0],
      "region": {"kind": "box", "low": [-640.0, -640.0, -320.0], "high": [640.0, 640.0, 320.0]},
      "origin": {"kind": "prescribed", "says": "Invented numbers, as an experiment's setup would hold them."}}}]},
  {"field_id": "solved-level", "label": "The level that is solved", "entity_id": "medium", "frame_id": "world",
   "quantity": {"meaning": "Level of the second substance, the mean over each cell", "unit": "uM", "role": "state"},
   "epochs": [
    {"epoch_id": "g0", "start_s": 0.0, "end_s": null,
     "grid": {"shape": [128, 128, 64], "low": [-640.0, -640.0, -320.0], "spacing": [10.0, 10.0, 10.0],
      "values_at": "cell"}}]}
 ],
 "tracks": [
  {"track_id": "solved-level-samples", "kind": "field", "field_id": "solved-level", "entity_ids": ["medium"],
   "stream_id": "medium-steps",
   "origin": {"kind": "simulated", "says": "Invented numbers, written as a model's output would be."},
   "segments": [
    {"segment_id": "s0", "topology_epoch": "g0", "arrays": {"value": "solved-level-s0"},
     "interpolation": {"value": "linear", "max_gap_s": 0.25, "basis": "Invented: each cell changes at a constant rate between samples"},
     "levels": [{"factor": 2, "value": "solved-level-s0-l1"}]}]},
  {"track_id": "body-uptake", "kind": "exchange", "field_id": "solved-level", "entity_ids": ["body"],
   "stream_id": "body-steps",
   "amount": {"meaning": "Amount of the second substance moved", "unit": "amol", "positive": "from_field"},
   "origin": {"kind": "simulated", "says": "Invented numbers, written as a model's output would be."},
   "segments": [
    {"segment_id": "s0", "topology_epoch": "g0",
     "arrays": {"cell": "body-uptake-cell-s0", "amount": "body-uptake-amount-s0", "validity": "body-uptake-valid-s0"},
     "interpolation": {"cell": "sample_only", "amount": "sample_only"}}]}
 ]
}
```

One brick of it in the play index: the second brick along x and along y, at the first saved time.

```json
{"array_id": "solved-level-s0", "dtype": "float32", "byte_order": "little", "order": "C",
 "shape": [200, 64, 128, 128], "axes": ["sample", "z", "y", "x"], "bricks": [64, 64, 64],
 "chunks": [
  {"resource": "data/field-0000-0003.bin", "row_start": 0, "row_count": 1, "brick": [0, 1, 1],
   "byte_offset": 0, "byte_length": 1048576, "time_min_s": 0.0, "time_max_s": 0.0,
   "value_min": 0.8125, "value_max": 2.0}]}
```

The array has 800 such chunks; one is shown.

The answers change nothing in the example. It already shows what two of them now require: the field's track names
the field's one entity and no population (answer 1), and the chunk gives its least and most (answer 4).

## What the validators would hold

Both validators, each rule under a code. Seven codes are new.

- **`field.field`:** a field's id stands once; its entity and its frame are declared; its `quantity` is a quantity
  (the breaches of the object itself stay `quantity.field`). A quantity's `sampled_from` names a declared field of
  the same unit, word for word.
- **`field.epoch`:** the epochs are in time order inside the run with no gap, as a domain's; each gives exactly one of
  `rule` and `grid`.
- **`field.rule`:** the form is one of the table, with its fields and no rule broken across them (a `normal` of unit
  norm is `unit.norm`); the region is of a known kind, a box with `low` below `high`; the origin is `origin.kind`.
  Every number of the rule and of its box is finite (`value.finite`, answer 3).
- **`field.grid`:** the shape, the corner and the spacing; fewer than 2<sup>32</sup> values; `between` only on nodes,
  with its basis; `present` a static `uint8` array of the grid's shape that holds 0 and 1.
- **A track of kind `field`** is held as a track is. Its field is declared, and its `entity_ids` is the field's one
  entity and nothing else (`track.field`, answer 1). It gives no `population_id`: `field` is not among the kinds a
  population's track may have (`population.track`, `POPULATIONS.md`). Each entry names a grid epoch and lies in it
  (`track.epoch`). Its arrays have the grid's shape (`track.array`), finite values (`value.finite`) and a mask of 0
  and 1 (`mask.values`). Each level's shape is the level 0 shape with each axis divided by `factor`, rounding up
  (`track.array`).
- **`chunk.brick`:** an array's bricks are whole numbers of at least 1; its chunks hold each brick of each row once,
  in order, each with the bytes of the cells it has.
- **`chunk.range`** (answer 4): on an array that gives them ("Which arrays give them"), each chunk with a read value
  gives both `value_min` and `value_max`, and they are the least and the most of its read values, compared as
  numbers, so that `-0.0` and `0.0` are equal. A chunk with no read value gives neither. On a quantity with members
  they are over the read entries of all its members together. A chunk of an array that omits them gives neither.
- **`field.exchange`:** an exchange's field is declared; each entry names a grid epoch; every cell number is a cell
  of it; each segment's first row is masked; `positive` is one of its two words. An amount that is read and is not 0
  names a cell where `present` is 1 (answer 5).
- **Capabilities** (`capability.undeclared`): `field_rule@1` where any epoch gives `rule`, `field_grid@1` where any
  gives `grid`, `array_bricks@1` where any array gives `bricks`, `field_vector@1` where a field's quantity gives
  `components`, `field_exchange@1` where a track of kind `exchange` stands. Five capabilities, each apart
  (answer 2).

**The codes of the added checks.** Where an answer adds a check and names no code, the code written above is the
lane's choice, agreed by the lead on 10 December 2026 (O12): `track.field` for a field track's one entity, and
`population.track` for a `population_id` on it. Answers 3, 4 and 5 name their own (`value.finite`, `chunk.range`,
`field.exchange`).

**Neither validator would hold:** that a rule's numbers are in the quantity's unit; that a level's values are the
means of the level below it (the packager's own test holds that, and the policy at a high edge with it); that an
exchange's amounts add up to anything; that a `sampled_from` quantity agrees with the field (agreed by the lead on 9
December 2026: it is the run's own sample); that a grid lies where
the bodies are.

**The two validators on a large field.** The tools' validator reads every value in Python's standard library, and
the reader's holds a whole run while it checks it. Neither has been timed on an array of this kind. The fixtures
stay small, as they are today, and the limit below is set with that in mind.

## What a producer would write

A sketch of the recorder's interface, written before any recorder wrote this; the recorder now does ("Built",
above).

```python
level_set = rec.Field(
    {"field_id": "set-level", "label": "The level that is set", "entity_id": "medium",
     "frame_id": "world", "quantity": {"meaning": "...", "unit": "uM", "role": "state"}},
    rule={"r0": {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0],
                 "gradient": [0.001953125, 0.0, 0.0], "region": BOX, "origin": SET}},
    epochs=[("r0", 0.0, None)],
)
level_solved = rec.Field(
    {"field_id": "solved-level", "label": "The level that is solved", "entity_id": "medium",
     "frame_id": "world", "quantity": {"meaning": "...", "unit": "uM", "role": "state"}},
    grid={"g0": {"shape": [128, 128, 64], "low": [-640.0, -640.0, -320.0],
                 "spacing": [10.0, 10.0, 10.0], "values_at": "cell"}},
    epochs=[("g0", 0.0, None)],
    stream_id="medium-steps",
    values={"g0": solved},            # float32 or float64 [time, z, y, x], as the run saved it
    policy={"value": "linear", **LINEAR},
    origin=INVENTED,
)
uptake = rec.Exchange("body-uptake", level_solved, ["body"], "body-steps",
                      cell={"g0": cells}, amount={"g0": amounts},   # [time, body, slot]
                      meaning={"meaning": "...", "unit": "amol", "positive": "from_field"},
                      origin=INVENTED)
run = rec.Run(..., fields=(level_set, level_solved), tracks=(..., uptake))
```

- **The producer gives** the field's words, its rule or its grid, and the values whole, as it gives a track's.
- **The recorder adds** the track of kind `field`, the cuts, each chunk's least and most (on every array that gives
  them, a quantity's and an exchange's too), and the capabilities. It writes no levels and cuts no bricks: those are
  the packager's, at the play level.
- **It refuses** a 32-bit time, a value or a rule's number that is not finite, an array whose shape is not the
  grid's, an amount that is not 0 on a cell that is not there, and a grid of 2<sup>32</sup> values or more. It never
  narrows 64 bits to 32.
- **A field too large to hand over whole** waits, as every long run does, for recording while a run executes, which
  section 3.2 reserves.

## What the reader keeps, and what it fetches

**Kept from the opening:** the `fields` section and the descriptors of its arrays, which are JSON. Nothing of a
field's values is fetched until the field is shown or probed.

**Fetched when a field is shown:** first its coarsest level at the playhead's time, which is one brick. Then the
bricks the picture needs, at the finest level that fits the working volume (below): those the slice crosses, or
those in the box in sight. A field that blends in time needs them at two saved times. While playing, the next saved
times are read ahead at the level shown. Bricks are resources in the run's one store and are let go as its other
resources are, least lately used first and never one the picture shows.

**One call answers for both ways of giving a field:** the value at a place and a time, on the playhead's side, with
how it was got: stated by rule, saved, blended in time or in space, or not available and why (outside the region, not
present, masked, outside the stream's support, not read yet). The slice and the volume are filled by the same code
over typed arrays.

### The sizes, for three cases

Invented cases, cell values at 32 bits, bricks of 64 cells an axis (1 MiB), resources of 4 MiB.

| | Small | Middling | Large |
| --- | --- | --- | --- |
| Grid, cells | 32 × 32 × 16: 16,384 | 128 × 128 × 64: 1,048,576 | 512 × 512 × 256: 67,108,864 |
| Saved times | 100 | 200 | 500 |
| One saved time | 64 KiB | 4 MiB | 256 MiB |
| Level 0, the whole run | 6.25 MiB | 800 MiB | 125 GiB |
| Coarser levels | none: it is one brick | one, of 64 × 64 × 32 | three, down to 64 × 64 × 32 |
| All levels | 6.25 MiB | 900 MiB | 142.8 GiB |
| Bricks at one saved time | 1 | 4 and 1 | 256, 32, 4 and 1 |
| Chunk descriptors | 2 | 825 | 146,063 |
| Their JSON, at about 200 bytes each | under 1 kB | about 165 kB | about 29 MB |
| The static mask | 16 KiB | 1 MiB | 64 MiB |
| A slice across z at level 0 | 1,024 values from 1 brick | 16,384 values from 4 bricks (4 MiB) | 262,144 values from 64 bricks (64 MiB) |
| Played through in 30 s, coarsest level | 0.2 MiB a second | 3.3 MiB a second | 8.3 MiB a second |
| The same at level 0 | 0.2 MiB a second | 27 MiB a second | 4.2 GiB a second |

The 200 bytes are counted on the example chunk above, written as JSON: 190 to 230 as its numbers grow longer.
Revision 1.6's own example of a play chunk is 142 to 155. Measured since (the scale round): an index of 4,496 chunks (256 an axis, 54 rows) is 1,599,649 bytes, one of 4,250 chunks (51 rows) 1,627,687 bytes, and one of 4,219 chunks (the Large case, 12 rows) 1,555,742 bytes: about 360 to 380 bytes a chunk, and at the limit an index is about a fifth of its cap of 8 MiB.

- **Small** fits the reader's present budget of 64 MiB whole, needs no brick and no level, and plays at full detail.
- **Middling** is where bricks and levels earn their place. It plays at its coarser level and sharpens when the
  playhead rests. Sixteen of its saved times fit the present budget at level 0.
- **Large** is where plain binary resources stop being enough, in three ways:
  1. **The index.** Its 146,063 chunk descriptors are about 29 MB of JSON, more than three times the cap of 8 MiB
     that the lead kept for a view and that an index has too.
  2. **No compression.** 143 GiB are stored and served as they are. How far a field of this kind would shrink is not
     known: it has to be measured on a real one.
  3. **Checking.** Every value is read by a validator, and the reader's holds a run whole to do it.

  What comes after is named and not designed here: the chunk table as typed arrays, as the lead's answer 11 on
  `SURFACES.md` moves a large sheet's tables out of JSON; a chunked, compressed store, which section 4.2 reserves
  ("Alternate storage"); and reads by range, which section 11.3 reserves.

### The limits proposed, provisional but for the 4 GiB of a run's fields, promoted

| Limit | Why | The measurement it waits for |
| --- | --- | --- |
| A grid has fewer than 2<sup>32</sup> values | A cell's number fits the 32-bit whole numbers of an exchange and of the card | None: it is a matter of form |
| A brick is at most 4 MiB | A brick is fetched whole and checked whole; 4 MiB is the size a play resource aims at | A seek that needs a fetch has never been timed (`VIEWER_AND_PACKAGER.md`, section 6): time one of 1 MiB and one of 4 MiB, with its digest |
| All levels of a run's fields are at most 4 GiB together (promoted, approved as measured, by the lead on 10 December 2026; measured end to end up to it on 9 December 2026: 3.98 GiB passes without running out of memory, the page's thread held at most 114 ms at once, below) | About 4,100 bricks: their descriptors are a tenth of the index's cap, and a validator reads them all | Measured on 9 December 2026 (the scale round): the tools' validator about half an hour at the limit, in 0.6 GB |
| The reader holds at most 256 MiB of a run's bricks while a field is shown | Four times today's budget: two saved times at the larger working volume are 128 MiB, and as much again is read ahead while playing | The page's memory on a device that is not the lane's own |
| The working volume on the card is 128 values an axis, and 256 where the device takes it | 8 MiB, or 64 MiB, for each saved time shown. 256 an axis is the least every WebGL2 device must take | The frame's time for a slice and for a volume at both sizes, on the lane's card and on a laptop's |

The middling case passes every limit. The large case does not, by design: it waits for the storage named above.

The lead took the limit of 4 GiB across all levels of a run's fields as proposed (answer 6): provisional, until
compressed or typed-array chunk storage is designed and benchmarked. On 10 December 2026 the lead approved 4 GiB as
the promoted limit, as measured end to end ("The ceiling measured again", below).

**The ceiling measured, 9 December 2026** ("Built", the second half of step 6, "Measured: a quarter of the limit and the
Large case"). Two play packages were recorded, packed, checked whole by both validators and opened: 384 MB (the Large
case, one saved time at 512 × 512 × 256) and 1.20 GB (a quarter of the limit, 256 an axis, 12 saved times). The
reader's whole check held the page, answering nothing, for 20 s and 52 s, and held 1.0 GB and 2.5 GB; the packager held
an entry's values whole, 5.0 GB and 5.5 GB at most under a cap of 8 GiB, and an entry of three saved times of the Large
case passed the cap and was stopped. So about 1 GiB passes end to end today, with the page blocked for the whole check;
the 4 GiB limit itself was not run. The lead's ruling the same day: keep 4 GiB, marked provisional, with this ceiling
documented here; and "Before promotion to @3, either complete and measure the post-step-8 streaming packager + off-thread per-row reader check up to 4 GiB, or set the promoted @3 limit to the largest size that actually passes end-to-end without OOM or UI lockup (no unverified 4 GiB ceiling at promotion)." No limit in the code changed.

**The ceiling measured again, 9 December 2026, the scale round** ("Built", the scale round, "Measured, end to end"). Recorded, packed, checked whole by both validators and opened: 256 an axis at 12, 48 and 51 saved times (play packages of 964 MB, 4.04 GB and 4.28 GB) and the Large case at 1, 3 and 10 (384 MB, 1.02 GB and 3.86 GB); the Large case at 12 is over the limit, and the packager refused it. Nothing ran out of memory under a cap of 8 GiB: at the limit the packager held 2.26 GB, the tools' validator 621 MB, the reader's whole check 405 MB, and the recorder 5.90 GB with the producer's arrays. The reader's whole check, paced, held the thread no longer than a frame between its yields at any size, and 17 to 40 ms a few times a run at the Large case with the reading of its data files; opening a run held it 22 to 76 ms, growing with its index, and reading a present mask whole, one resource of 16 or 64 MiB, up to 25 and 114 ms (in Node, one run a case). So by the lead's words ("without OOM or UI lockup") the measured ceiling is the limit itself, 3.98 GiB measured; by a frame never missed, no size passes, because of the opening at every size, and the present mask and the reading of data files at the Large case.
The limit in the code is unchanged; the lead promoted it, approved as measured, on 10 December 2026: neither hold
need go below a frame, and no worker is needed, before promotion.

## How the view would draw it

A field is offered by its label beside "colour by". Each way of drawing it is one class with the three calls every
kind of shape has (build, place at a state, release), entered in a table.

| Drawn as | Held on the card | Work for each fragment | Triangles |
| --- | --- | --- | --- |
| **A slice,** a plane across the grid that can be moved | The slice's values: 64 KiB for 128 by 128, 1 MiB for 512 by 512, and a colour table of 1 KiB | 1 lookup and 1 in the colour table. Twice that where two saved times are blended. Four times where `between` is `linear` | 2 |
| **A see-through volume** | The working volume: 8 MiB at 128 an axis, 64 MiB at 256, twice where two saved times are blended | A lookup and a colour lookup at each step along the line of sight, as built 1.5 times the box's diagonal in the level's cells, at most 2,048 (333 steps at 128 and 665 at 256 at level 0). Eight times where `between` is `linear` | 12, the box |
| **A level surface,** where the field equals a chosen value | The working volume, or a mesh | Along the line of sight as the volume, up to the first crossing. As a mesh: built on the processor for each saved time, of the order of 2*n*² triangles for one sheet across *n*³ values (about 33,000 at 128), an estimate | The mesh's |
| **A probe,** a press on a slice or a level surface | Nothing | None: the reader's own numbers | 0 |
| **A value along a body's path,** a chart | Nothing | None | 0 |

- **Blending is done in the shader,** by hand, on every device. A card blends 32-bit values itself only with an
  extension that not every device has, and one code path draws the same picture everywhere.
- **The colour scale** has the field's unit and is one for every run shown. Its ends are the least and the most over
  the chunks' `value_min` and `value_max` at level 0. A place with no value has the look of no value.
- **A probe** gives the value with its unit, the place in the field's frame, the cell or node, the saved time or the
  blend, the level it was read at, and the origin. A press on a see-through volume names no depth, so nothing is
  probed there. A probe reads level 0; while that brick is on its way it gives the coarser value and says so.
- **A value along a body's path.** Where the run recorded it (`sampled_from`), that is charted, as recorded. Where it
  did not, the view may work it out from the field and the body's saved places, at the field's saved times. It says
  that the chart is the viewer's own working out, and it does not read more for it than the reader's budget holds.
- **An exchange** is drawn as marks on the cells a body took from or gave to, over a stretch of time the visitor
  chooses, each from its recorded amount. Slots of one body that name one cell in one row are shown as their sum
  ("Several slots on one cell add", above).
- **A field of cell values** shows its cells: each in one colour on a slice, and a level surface along cell faces.
- **A field on one layer** is drawn as a slice and is not offered as a volume.

## What the view must never draw

- **Nothing between cells or nodes** that the grid does not declare: no blending of `cell` values, none of
  `sample_only` nodes, and no smooth level surface through either.
- **Nothing between saved times** but by the track's policy and within its `max_gap_s`. A `sample_only` field that
  stays on the screen between its saved times carries the time it was saved at.
- **No wake that was not recorded.** The field is drawn from its samples alone. An exchange is never taken out of
  the field's values to show a trail between two saved times: other things move the field too, and that would be a
  simulation.
- **A coarser level never passes for the recorded one.** The legend says which level is shown and that it is the
  packager's mean.
- **A volume's fog is no amount.** How opaque a value is drawn is the picture's own, and the legend says so.
- **Nothing outside a region or where a mask is 0,** and no rule drawn past its box. A rule that holds everywhere is
  drawn over the scene in sight, and the legend says it has no edge.
- **No arrows that follow a vector field between its values** (a stream line) unless `between` is `linear`, and
  then as the picture's own.

## What it changes or removes in revision 1.6

- **A view gains `fields`,** required and possibly empty, as every section is. A view of revision 1.6 has none, and
  is not read by revision 2.0's validators. They refuse it by its format before they look for a section: a view of
  revision 2.0 is `cells.run_view@3`, and one of revision 1.6 or 1.7 is `cells.run_view@2` (`view.format`).
- **The indexes are `@3` too.** A chunk's least and most stand in both, `cells.source_arrays@3` and
  `cells.visualizer.replay@3`. Bricks and a level's arrays stand in the play index alone, since the packager cuts
  them. `schema_version` is `3.0.0` in every document that carries one.
- **Two kinds of track,** `field` and `exchange`, enter the table of kinds.
- **Rule 6 (masks)** gains a third shape: `[sample, z, y, x]` for a field. The mask of an exchange is `[sample,
  entity]`, as today.
- **Rule 14 (one array, one place)** gains three places that name an array: a level's `value`, a level's `validity`
  and a grid epoch's `arrays.present`. Its chunks change for an array that gives `bricks`: they hold each brick of
  each row once.
- **A quantity gains `sampled_from`,** a field 1.6 has not and no capability asks for.
- **A chunk gains `value_min` and `value_max`,** required on every chunk of every array a scale is read from: a
  field's values, a quantity's numbers with or without members, and an exchange's amounts (answer 4; "Which arrays
  give them" has every array). This reaches past fields: the chunks of every quantity of numbers in a package gain
  them, so that the reader's colour scale of a quantity of one number (`src/spatial/range.js`), whose pass read at
  most 32 MiB and then said it could not, reads the index and no resource. One member's own scale is still read from
  the arrays, at most 32 MiB, and past that it is its quantity's pair.
- **Section 8.3's reserved kind "regular grids"** is not taken up as a kind of domain. It is retired (answer 1).
- **Section 11.2's "Large static spatial tiling is reserved"** is taken up, by bricks.
- **The reader's budget** of 64 MiB a run rises while a field is shown.
- **It removes nothing else.** A quantity of an entity, of a curve's points and of a surface keeps its declaration
  and its arrays. Only the chunks of its numbers change, by their least and most.

**It changes one answer the lead gave,** which was on the lane's branch and not in revision 1.6 when this was
written, and is in revision 1.7 since 8 December 2026: "a static array is
one chunk" (`SURFACES.md`, answer 6) gains its one exception, a grid's `present` mask, which may give `bricks`. The
lead granted the exception (answer 1). `SURFACES.md` does not say so yet.

## Names proposed

- Capabilities: `field_rule@1`, `field_grid@1`, `array_bricks@1`, `field_vector@1`, `field_exchange@1`.
- The view's section `fields`; the track kinds `field` and `exchange`; the forms `uniform`, `gradient` and `step`;
  the region kinds `everywhere` and `box`; `values_at` with `cell` and `node`; `between`; `sampled_from`.
- Codes: `field.field`, `field.epoch`, `field.rule`, `field.grid`, `field.exchange`, `chunk.brick`, `chunk.range`.

## Questions for the lead, with the answers

The lead answered on 7 December 2026, on `NEXT_REVISION.md` at `dc8391c13`, as the owner relayed it. The answers are
numbered as that page gathers the questions, and this proposal's six are its 1 to 6. Each stands under its question
in the lead's words.

1. A field as a section of its own, whose epochs give it by a rule or on a grid, with its samples on a track of kind
   `field`: in place of section 8.3's grid as a kind of domain with an association on a quantity, which is the
   pattern you agreed for surfaces?

   > Answer 1 (the lead, 7 December 2026): As proposed. A top-level `fields[]` section whose epochs give `rule` or
   > `grid`, with grid samples on track kind `field`, retiring section 8.3's reserved "regular grids" domain and
   > granting `SURFACES.md` answer 6 its one exception (the `present` mask may use bricks). Require field tracks to
   > target a single medium entity (`entity_ids: [field.entity_id]`, never `population_id`).

2. Two capabilities under the one declaration, with a vector field and an exchange each under a name of its own?

   > Answer 2 (the lead, 7 December 2026): As proposed. Separate capabilities `field_rule@1`, `field_grid@1`,
   > `array_bricks@1`, `field_vector@1` and `field_exchange@1`.

3. The rule's forms kept to those two readers compute to the same 64-bit number: `uniform`, `gradient` and `step`
   now, and a form with an exponential when its bound is stated?

   > Answer 3 (the lead, 7 December 2026): As proposed, with two IEEE-754 precision clarifications:
   >
   > - Specify strict left-associated scalar arithmetic with no FMA contraction for `gradient`
   >   (`(((value + gx*(px-ax)) + gy*(py-ay)) + gz*(pz-az))`) and `step` (`... >= 0.0`, so `-0.0` maps to above),
   >   plus `value.finite` on all rule and box coordinates and values.
   > - Defer exponential and transcendental forms until an explicit error bound is declared.

4. Bricks, levels and each chunk's least and most, as changes to section 11 and to rule 14. Should every array of
   numbers give its least and most, so that one code reads every scale?

   > Answer 4 (the lead, 7 December 2026): As proposed on bricks, packager-only levels, and
   > `value_min`/`value_max`. Yes: require `value_min`/`value_max` on every chunk of every numeric scale array
   > (field values, scalar and member quantity values, and `exchange.amount`) so `range.js` works past 32 MiB
   > without reading resources; omit them on masks (`uint8`), integer id and index tables (`cell`, `numbers`,
   > `parent`, `from`/`to`), and non-scale geometric arrays (`rigid_pose`, etc.). Also:
   >
   > - Compare `chunk.range` numerically (`-0.0 == 0.0`), omit both keys when a chunk has zero read values, and
   >   document that on member quantities `value_min`/`value_max` is chunk-wide over read entries.
   > - State the packager's high-edge policy for `values_at: "cell"` coarsening when a grid dimension is not
   >   divisible by the factor (average the remaining fine cells, or mask the partial edge cell).

5. An exchange as a cell and an amount for each body and slot, counted since the row before?

   > Answer 5 (the lead, 7 December 2026): As proposed. Keep the signed `amount` with explicit `positive`
   > (`from_field` | `to_field`). State explicitly whether multiple nonzero slots for one (sample, entity) targeting
   > the same cell sum cleanly on display, and under `field.exchange` refuse any unmasked nonzero amount indexing a
   > cell where `present == 0`.

6. The limit of 4 GiB for a run's fields, until storage past plain binary resources is designed?

   > Answer 6 (the lead, 7 December 2026): As proposed (a provisional 4 GiB cap across all levels of a run's fields
   > until compressed or typed-array chunk storage is designed and benchmarked).

## What the answers add

All six are as proposed. What follows is every addition and change the answers make. Each is written into the text
above, in the place named.

- **A field's track names one entity** (answer 1): `entity_ids` is the field's one entity and nothing else, and the
  track never gives `population_id`. In "The samples: a track of kind `field`" and in the validators' rule for the
  track.
- **The grid's `present` mask may give `bricks`,** as the one exception to "a static array is one chunk" (answer 1).
  In the grid's table.
- **Section 8.3's reserved "regular grids" is retired** (answer 1). In "The main choice" and in "What it changes or
  removes in revision 1.6".
- **The arithmetic of `gradient` and `step` is stated** (answer 3): strictly from the left, one operation at a time,
  with no fused multiply-add; the gradient's brackets as the answer gives them; the step compared with `>= 0.0`, so
  that `-0.0` gives `above`. In the table of forms and under it.
- **Every number of a rule and of its box is finite,** under `value.finite` (answer 3). Under the table of forms and
  in `field.rule`.
- **A form with an exponential or another transcendental function is deferred** until an explicit error bound is
  declared (answer 3). Under the table of forms and in "Not in this proposal".
- **The least and the most on every array a scale is read from,** and on no other (answer 4): one table of every
  array, "Which arrays give them". The answer names a field's values, a quantity's numbers with or without members,
  and an exchange's amounts as giving them; masks, tables of ids and of indices, and a pose's arrays as omitting
  them. The rows it does not name are the lane's choices, marked so, and agreed by the lead on 10 December 2026 (O9).
- **`chunk.range` compares as numbers** (`-0.0` equals `0.0`), **both keys are left out** where a chunk has no read
  value, and **with members** the pair is over the whole chunk's read entries (answer 4). In "Storage" and in
  `chunk.range`.
- **The packager's policy at a grid's high edge** (answer 4): where the factor does not divide an axis, the last
  coarse cell is the mean of the fine cells that remain. In "A grid that the factor does not divide". The lane's
  choice, agreed by the lead on 10 December 2026 (O11).
- **The amount stays signed, with `positive` stated** (answer 5). In the exchange's section.
- **Several slots of one body on one cell add,** and the view shows their sum (answer 5 asks that it be stated). In
  the exchange's section and in "How the view would draw it". Agreed by the lead on 9 December 2026.
- **No amount that is read and is not 0 on a cell where `present` is 0,** under `field.exchange` (answer 5). In the
  exchange's section and in `field.exchange`.
- **The limit of 4 GiB is provisional** until compressed or typed-array chunk storage is designed and benchmarked
  (answer 6). Under the table of limits. (Promoted, approved as measured end to end, by the lead on 10 December
  2026.)

**The lane's choices, each answered by the lead,** gathered (that several slots of one body on one cell add was
agreed by the lead on 9 December 2026; the rest on 10 December 2026):

- the policy at a grid's high edge: the mean of the fine cells that remain (O11: yes, not masked);
- that several slots of one body on one cell add (agreed by the lead on 9 December 2026);
- which of the arrays answer 4 does not name give a least and a most. None does: the other arrays of geometry, a
  population table's flags and times, a quantity's values that are a vector or a category, a phase's values, and a
  segment's times. A vector field's values are settled when `field_vector@1` is designed (O9: yes, those arrays give
  neither `value_min` nor `value_max`);
- the codes of the two checks answer 1 adds: `track.field` and `population.track` (O12: yes).

**From the lead's ruling on versions,** later on 7 December 2026: a package of revision 2.0 writes its formats as
`@3` and `schema_version` as `3.0.0`, and a reader of one major version refuses a package of the other by its
format. Three places say so: "Where it stands", the sentence on a reader that passes `sampled_from` over, and the
first two points of "What it changes or removes in revision 1.6". No name of this proposal changes.

**One wording corrected, by no answer.** A level's shape was said to be the level 0 shape "halved `factor` times".
It is each axis divided by `factor`, rounded up, which is what the sizes in this document were always counted
with.

**What an answer asks of a text this document does not hold.**

- Answer 1 revises `SURFACES.md`, answer 6 (the exception for `present`), and section 8.3 of the specification (the
  reserved kind).
- Answer 3 puts `value.finite` on numbers written in JSON. The contract's sentence for that code speaks of arrays,
  and a number in JSON that is too large for 64 bits is refused today by its field's own code. The code is written
  here as the answer names it. The contract's text has to say which of the two holds when revision 2.0 is written.
  (Answered by the lead on 9 December 2026: `value.finite` wherever a number of JSON is checked for being finite; built
  in step 6's second half.)
- Answer 4 makes the least and the most of a quantity with members one pair for the whole chunk. `SURFACES.md` has
  the view colour by one chosen member on that member's own scale, which such a pair does not give: it bounds the
  member's scale and is not it. Nothing is settled here on how the view then reads one member's scale. (Step 4
  keeps the view's reading as it was: one member's own least and most from the arrays, at most 32 MiB, and past that
  its quantity's pair, which the legend says; "Built, 9 December 2026 ... step 4, storage", above.)

## Not in this proposal

A field on a mesh that is not a regular grid; a tensor; a field whose grid moves with material; a rule that changes
smoothly in time; a sum of rules; a rule's form with an exponential or another transcendental function, which is
deferred until an explicit error bound is declared (answer 3); compression, a chunk table in arrays and reads by
range; a field read from an image. Each is a later capability of its own (specification, section 4.2).
