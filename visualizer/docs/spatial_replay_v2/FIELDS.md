# Spatial replay v2: a quantity in space, a proposal

From the visualizer lane, 7 December 2026. **A proposal, not part of the frozen contract.**

**Where it stands.** Written for the next revision of the contract, whose number is the lead's to give. Nothing of
it is built. The owner said on 7 December 2026 that the next revision is to make replays rich in what they show, and
that no backward compatibility is owed at this stage. So this proposal changes revision 1.6 where that is cleaner,
and says where ("What it changes or removes in revision 1.6"). `NEXT_REVISION.md` places it among the others.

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
  track; fields would then be two things in two sections, named two ways. Put to the lead as question 1, since it
  leaves a pattern the lead agreed for surfaces.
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
| `gradient` | `value` (a number), `at` (three numbers), `gradient` (three numbers, the unit over a length) | `value + gx·(px − ax) + gy·(py − ay) + gz·(pz − az)`, added in that order |
| `step` | `below`, `above` (numbers), `at` (three numbers), `normal` (three numbers, a unit vector, rule 7) | `above` where `nx·(px − ax) + ny·(py − ay) + nz·(pz − az)`, added in that order, is 0 or more; else `below` |

- **The test a form passes to be in the table:** a setting commonly has it, and two readers compute it to the same
  64-bit number. The three use only addition, multiplication and comparison in a stated order, so they do. A form
  that needs an exponential (a decaying profile, a spreading release) does not pass yet: two readers differ in its
  last digit, and it waits for a stated bound, as 32-bit coordinates wait for theirs.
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
| `arrays.present` | array id, optional | A static mask, `uint8` over `[z, y, x]`: 1 where the medium is. Absent, it is everywhere on the grid. |

- **Where a value lies.** Cell *(i, j, k)* reaches from `low + (i, j, k)·spacing` to one spacing further. Node
  *(i, j, k)* is at `low + (i, j, k)·spacing`. A grid of cells covers `shape·spacing`; a grid of nodes covers
  `(shape − 1)·spacing`, and an axis with one node has no extent: the field is then given on a plane or along a line.
- **A grid at an angle** is a grid in a frame that is turned. A grid has no rotation of its own.
- **A cell's number,** where one is needed, is `i + nx·(j + ny·k)`.

### The samples: a track of kind `field`

It carries values only; what they mean is the field's `quantity`, as a `surface` track carries vertices only.

| | |
| --- | --- |
| Its own fields | `field_id`. `entity_ids` is the field's one entity. Its `stream_id` is any stream: a field is usually saved less often than the bodies, on a stream of its own (the fixture `two-clocks` shows two rates). |
| Arrays | `value`: `[z, y, x]` after `sample`, `float32` or `float64`, x last and fastest, so a brick goes to the card as it lies. With members, `[z, y, x, member]`. |
| Mask | `validity`: `uint8` over `[sample, z, y, x]`. A value is read where it and `present` are both 1. |
| Policies in time | `linear`, `hold`, `sample_only`, with `max_gap_s` and `basis` as any track. |
| Each entry | `topology_epoch`, an epoch of the field that gives a `grid`; the entry lies inside it (rule 20, as a curve's). |
| Each entry, play level | `levels`: a list of coarser copies, each `{factor, value, validity}`, `factor` 2, 4, 8 and so on. |

- **Levels are the packager's.** A level of `cell` values gives each coarse cell the mean of its fine cells, and
  gives it only where all of them are given. A level of `node` values keeps every second node, so its values are
  saved values. Each is stated in `detail.recording_reduction` with `stage: "packaging"`. A source package has none.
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
- **`value_min` and `value_max`** on each chunk of a field's values: the least and the most of its values that are
  read, absent where none is. The recorder and the packager write them and the validators hold them, as they hold
  `time_min_s`. A colour scale is then read from the index and not from the field, and a pass that looks for a level
  skips the bricks that cannot hold it.

### An exchange between bodies and a field (`field_exchange@1`)

A track of kind `exchange` records what moved between each of its entities and the cells of a field's grid.

| | |
| --- | --- |
| Its own fields | `field_id`; `amount`: `{meaning, unit, positive}`, `positive` being `from_field` or `to_field`. |
| Arrays | `cell`: `uint32` over `[entity, slot]`, a cell's number; `amount`: `float64` or `float32` over `[entity, slot]`. |
| What a row says | What moved since the row before it in its segment. A segment's first row covers no time and is masked. |
| Policy | `sample_only`. An amount over an interval is never interpolated. |
| Each entry | `topology_epoch`, a grid epoch of the field. Every `cell` is a cell of it. |

A slot that is not used gives the amount 0, which is true of whatever cell it names. A field given by a rule has no
cells: what a body took from it is a quantity of the body.

### The field as a body met it

A quantity of an entity may say `sampled_from: {"field_id": ...}`: the field's value at the entity's place, as the
run had it at each of its own steps. The view shows it with the field. It serves a field given either way, and needs
no capability of its own: a reader that passes it over shows the quantity as any other and misreads nothing.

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

## What the validators would hold

Both validators, each rule under a code. Seven codes are new.

- **`field.field`:** a field's id stands once; its entity and its frame are declared; its `quantity` is a quantity
  (the breaches of the object itself stay `quantity.field`). A quantity's `sampled_from` names a declared field of
  the same unit, word for word.
- **`field.epoch`:** the epochs are in time order inside the run with no gap, as a domain's; each gives exactly one of
  `rule` and `grid`.
- **`field.rule`:** the form is one of the table, with its fields and no rule broken across them (a `normal` of unit
  norm is `unit.norm`); the region is of a known kind, a box with `low` below `high`; the origin is `origin.kind`.
- **`field.grid`:** the shape, the corner and the spacing; fewer than 2<sup>32</sup> values; `between` only on nodes,
  with its basis; `present` a static `uint8` array of the grid's shape that holds 0 and 1.
- **A track of kind `field`** is held as a track is. Its field is declared, and its one entity is the field's
  (`track.field`). Each entry names a grid epoch and lies in it (`track.epoch`). Its arrays have the grid's shape
  (`track.array`), finite values (`value.finite`) and a mask of 0 and 1 (`mask.values`). Each level's shape is the
  level 0 shape halved `factor` times, rounding up (`track.array`).
- **`chunk.brick`:** an array's bricks are whole numbers of at least 1; its chunks hold each brick of each row once,
  in order, each with the bytes of the cells it has.
- **`chunk.range`:** a chunk's `value_min` and `value_max` are the least and the most of its read values, as the same
  numbers.
- **`field.exchange`:** an exchange's field is declared; each entry names a grid epoch; every cell number is a cell
  of it; each segment's first row is masked; `positive` is one of its two words.
- **Capabilities** (`capability.undeclared`): `field_rule@1` where any epoch gives `rule`, `field_grid@1` where any
  gives `grid`, `array_bricks@1` where any array gives `bricks`, `field_vector@1` where a field's quantity gives
  `components`, `field_exchange@1` where a track of kind `exchange` stands.

**Neither validator would hold:** that a rule's numbers are in the quantity's unit; that a level's values are the
means of the level below it (the packager's own test holds that); that an exchange's amounts add up to anything; that
a `sampled_from` quantity agrees with the field; that a grid lies where the bodies are.

**The two validators on a large field.** The tools' validator reads every value in Python's standard library, and
the reader's holds a whole run while it checks it. Neither has been timed on an array of this kind. The fixtures
stay small, as they are today, and the limit below is set with that in mind.

## What a producer would write

A sketch of the recorder's interface. No recorder writes this yet.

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
- **The recorder adds** the track of kind `field`, the cuts, each chunk's least and most, and the capabilities. It
  writes no levels and cuts no bricks: those are the packager's, at the play level.
- **It refuses** a 32-bit time, a value that is not finite, an array whose shape is not the grid's, and a grid of
  2<sup>32</sup> values or more. It never narrows 64 bits to 32.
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
Revision 1.6's own example of a play chunk is 142 to 155. No real index has been measured.

- **Small** fits the reader's present budget of 64 MiB whole, needs no brick and no level, and plays at full detail.
- **Middling** is where bricks and levels earn their place. It plays at its coarser level and sharpens when the
  playhead rests. Sixteen of its saved times fit the present budget at level 0.
- **Large** is where plain binary resources stop being enough, in three ways:
  1. **The index.** Its 146,063 chunk descriptors are about 29 MB of JSON, more than three times the cap of 8 MiB
     that the lead kept for a view and that an index has too.
  2. **No compression.** 143 GiB are stored and served as they are. How far a field of this kind would shrink is not
     known: it has to be measured on a real one.
  3. **Checking.** Every value is read by a validator, and the reader's holds a run whole to do it.

  What comes after is named and not designed here: the chunk table as typed arrays, as the lead's answer 11 moves a
  large sheet's tables out of JSON; a chunked, compressed store, which section 4.2 reserves ("Alternate storage");
  and reads by range, which section 11.3 reserves.

### The limits proposed, all provisional

| Limit | Why | The measurement it waits for |
| --- | --- | --- |
| A grid has fewer than 2<sup>32</sup> values | A cell's number fits the 32-bit whole numbers of an exchange and of the card | None: it is a matter of form |
| A brick is at most 4 MiB | A brick is fetched whole and checked whole; 4 MiB is the size a play resource aims at | A seek that needs a fetch has never been timed (`VIEWER_AND_PACKAGER.md`, section 6): time one of 1 MiB and one of 4 MiB, with its digest |
| All levels of a run's fields are at most 4 GiB together | About 4,100 bricks: their descriptors are a tenth of the index's cap, and a validator reads them all | The tools' validator timed over 1 GiB of 32-bit values |
| The reader holds at most 256 MiB of a run's bricks while a field is shown | Four times today's budget: two saved times at the larger working volume are 128 MiB, and as much again is read ahead while playing | The page's memory on a device that is not the lane's own |
| The working volume on the card is 128 values an axis, and 256 where the device takes it | 8 MiB, or 64 MiB, for each saved time shown. 256 an axis is the least every WebGL2 device must take | The frame's time for a slice and for a volume at both sizes, on the lane's card and on a laptop's |

The middling case passes every limit. The large case does not, by design: it waits for the storage named above.

## How the view would draw it

A field is offered by its label beside "colour by". Each way of drawing it is one class with the three calls every
kind of shape has (build, place at a state, release), entered in a table.

| Drawn as | Held on the card | Work for each fragment | Triangles |
| --- | --- | --- | --- |
| **A slice,** a plane across the grid that can be moved | The slice's values: 64 KiB for 128 by 128, 1 MiB for 512 by 512, and a colour table of 1 KiB | 1 lookup and 1 in the colour table. Twice that where two saved times are blended. Four times where `between` is `linear` | 2 |
| **A see-through volume** | The working volume: 8 MiB at 128 an axis, 64 MiB at 256, twice where two saved times are blended | A lookup and a colour lookup at each step along the line of sight, at most 222 steps at 128 and 444 at 256 (the box's diagonal in cells). Eight times where `between` is `linear` | 12, the box |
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
  chooses, each from its recorded amount.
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
  is not read by the next revision's validators.
- **Two kinds of track,** `field` and `exchange`, enter the table of kinds.
- **Rule 6 (masks)** gains a third shape: `[sample, z, y, x]` for a field. The mask of an exchange is `[sample,
  entity]`, as today.
- **Rule 14 (one array, one place)** gains three places that name an array: a level's `value`, a level's `validity`
  and a grid epoch's `arrays.present`. Its chunks change for an array that gives `bricks`: they hold each brick of
  each row once.
- **A quantity gains `sampled_from`,** a field 1.6 passes over and no capability asks for.
- **A chunk gains `value_min` and `value_max`,** required on a field's values. Question 4 asks whether every array of
  numbers should give them: the reader's range pass (`src/spatial/range.js`) reads at most 32 MiB today and then
  says it cannot.
- **Section 8.3's reserved kind "regular grids"** is not taken up as a kind of domain. Proposed: it leaves the list.
- **Section 11.2's "Large static spatial tiling is reserved"** is taken up, by bricks.
- **The reader's budget** of 64 MiB a run rises while a field is shown.
- **It removes nothing else.** A quantity of an entity, of a curve's points and of a surface stays as it is.

**It changes one answer the lead gave,** which is on the lane's branch and not in revision 1.6: "a static array is
one chunk" (`SURFACES.md`, answer 6) gains its one exception, a grid's `present` mask, which may give `bricks`.

## Names proposed

- Capabilities: `field_rule@1`, `field_grid@1`, `array_bricks@1`, `field_vector@1`, `field_exchange@1`.
- The view's section `fields`; the track kinds `field` and `exchange`; the forms `uniform`, `gradient` and `step`;
  the region kinds `everywhere` and `box`; `values_at` with `cell` and `node`; `between`; `sampled_from`.
- Codes: `field.field`, `field.epoch`, `field.rule`, `field.grid`, `field.exchange`, `chunk.brick`, `chunk.range`.

## Questions for the lead

1. A field as a section of its own, whose epochs give it by a rule or on a grid, with its samples on a track of kind
   `field`: in place of section 8.3's grid as a kind of domain with an association on a quantity, which is the
   pattern you agreed for surfaces?
2. Two capabilities under the one declaration, with a vector field and an exchange each under a name of its own?
3. The rule's forms kept to those two readers compute to the same 64-bit number: `uniform`, `gradient` and `step`
   now, and a form with an exponential when its bound is stated?
4. Bricks, levels and each chunk's least and most, as changes to section 11 and to rule 14. Should every array of
   numbers give its least and most, so that one code reads every scale?
5. An exchange as a cell and an amount for each body and slot, counted since the row before?
6. The limit of 4 GiB for a run's fields, until storage past plain binary resources is designed?

## Not in this proposal

A field on a mesh that is not a regular grid; a tensor; a field whose grid moves with material; a rule that changes
smoothly in time; a sum of rules; compression, a chunk table in arrays and reads by range; a field read from an
image. Each is a later capability of its own (specification, section 4.2).
