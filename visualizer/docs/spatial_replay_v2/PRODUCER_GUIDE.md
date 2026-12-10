# Spatial replay v2: a producer's guide

How to record a finished run so that it plays in three dimensions. A producer is whoever writes a source
package: one of the engine's own drivers, or a lane with models of its own.

This is a guide, not the contract. The contract is `visualizer/schema/SPATIAL_REPLAY.md`. On main it is at
revision 1.7. On the lane's branch `spatial-replay-20` it holds a draft of revision 2.0, not promoted, and this
guide's examples are written for that draft. Where the two differ the contract is right. Section 17 of
`SPECIFICATION.md` says what a producer is asked to capture from a run. This guide says how to hand it over.

## Where each part stands

10 December 2026.

| What you record | The contract | The recorder that writes it |
| --- | --- | --- |
| A turning part (a phase), a quantity of an entity, a body's pose, a position, a heading, events | Since revision 1.6 | Since version 0.1.0 |
| A curve, its material frames, a quantity at a curve's points | Since revision 1.6 | Since version 0.2.0 |
| A surface (a sheet of cells, one body's skin), a quantity on its faces or vertices, a quantity's members, junctions, six more forms, a see-through shape | Since revision 1.7, which promoted them on 7 December 2026 (`SURFACES.md`, `SHAPES.md`) | Since version 0.3.0. Version 0.2.0 refuses each of them by name |
| The formats `@3` and `schema_version` `3.0.0`; the parameters a run gives, declared in the package, a run's repeat number, and how the runs relate (comparisons) | In the draft of revision 2.0 on the lane's branch `spatial-replay-20`, not promoted (`COMPARISONS.md`; `NEXT_REVISION.md`) | Version 0.3.0+lane.1 on that branch. On main, version 0.3.0 writes `@2` and `2.0.0`, and writes a run's parameters unread |
| A field given by a rule: a level of a medium stated as a uniform value, a gradient or a step, in a region, changing at stated times; and a quantity of a body `sampled_from` it | In the same draft, its step 3, not promoted (`FIELDS.md`) | Version 0.3.0+lane.1 on that branch, since step 3. A field given on a grid is the ninth row's |
| Nothing new to hand in. Each chunk of a quantity of numbers states its least and its most, and no array lists a track's entities again (step 4, storage) | In the same draft, its step 4, not promoted (`FIELDS.md`, "Storage") | Version 0.3.0+lane.1 on that branch, since step 4: it works both out itself. It refuses a value that is not finite, masked or not |
| Many like bodies as a population: a table of members for each epoch, a track and a shape of the population, a member named `<population>:<number>` wherever an entity is | In the same draft, the first half of its step 5, not promoted (`POPULATIONS.md`) | Version 0.3.0+lane.1 on that branch, since step 5 |
| A large sheet stated as tables (its cells a population the surface names for its faces, its junctions a population that joins them), and a summary recorded over a population | In the same draft, the second half of its step 5, not promoted (`POPULATIONS.md`) | Version 0.3.0+lane.1 on that branch, since step 5's second half |
| A field given on a grid: a level a model solved, a value for each cell or at each node, saved on a stream, with a mask of where the medium is (the packager makes its coarser levels and bricks) | In the same draft, the first half of its step 6, not promoted (`FIELDS.md`) | Version 0.3.0+lane.1 on that branch, since step 6's first half |
| An exchange between bodies and a field given on a grid: for each body and row, the cells it met since the row before and what moved with each | In the same draft, the second half of its step 6, not promoted (`FIELDS.md`) | Version 0.3.0+lane.1 on that branch, since step 6's second half |
| A body drawn by a viewer's model, its frames and tracks bound to the model's ports; what models a part: the pieces that compute it, its numbers as it ran, a short name, what it reads and what it sets; a taxon | In the same draft, its step 8, not promoted (`BODY_MODELS.md`, `MODELLED_PARTS.md`) | Version 0.3.0+lane.1 on that branch, since step 8 |
| How a package is best first shown: the runs or the comparison it opens on, the time and its side, a camera preset, what is kept in the middle, what is coloured by, the fields shown first and how each is drawn, an exchange, the trails of a part's kind, a part's card, and the charts shown first, in a document of hints beside the manifest (`presentation.json`) | In the same draft, its step 7, not promoted (`PRESENTATION.md`; the four additions to an opening approved by the lead on 10 December 2026). Camera presets are here, and in no run's view | Version 0.3.0+lane.1 on that branch, since step 7: `presentation=` on `rec.write`. Main's 0.3.0 does not take it |
| A run past 1 GiB: its arrays in more than one data file (`data/arrays.bin`, then `data/arrays-0001.bin` and on), each array whole in one and at most 1 GiB | In the same draft, the scale round, not promoted; more than one data file is the lane's choice, open to the lead (`FIELDS.md`, "Built", the scale round) | Version 0.3.0+lane.1 on that branch, since the scale round |

Each section below says which row it needs. The examples are printed as the lane's branch's recorder writes them:
the shared part passes `parameters`, `comparisons` and `presentation` to `rec.write`, which main's 0.3.0 does not
take, so each example as printed needs that branch. The recorder states its version in every package it writes
(`provenance.recorder`), and `rec.RECORDER` gives it.

**Camera presets are not in a run's view.** They left it on 7 December 2026. On the lane's branch they are in the
document of hints (the twelfth row): a package gives them in `presentation=`, and `PRESENTATION.md` says how
(`SHAPES.md` says why they moved). The recorder refuses a view that gives `camera_presets`.

Where the tools are:

- **The recorder** (`src/cells/records/spatial_replay.py`) and the Python validator beside it are the engine's.
  Version 0.3.0 is on main since 8 December 2026 (D484 in `docs/DECISIONS.md`; tag
  `spatial-replay-recorder-0.3.0-landed-2026-12-08`), and writes `@2`. Version 0.2.0 was there from 2 December. On
  the lane's branch `spatial-replay-20` the recorder is version 0.3.0+lane.1, and writes `@3`.
- **The packager, the reader and the view** (`visualizer/`) are on main since 3 December 2026, at revision 1.7, as
  of the lead's last merge of the branch `visualizer`. Their side of revision 2.0 is built on the lane's branch
  `spatial-replay-20`, with the recorder's, so a checkout of that branch has everything every row of the table
  needs. The reader answers a document of hints (`pkg.hint()`), and the view opens a hinted package as it asks, once, the address winning word by word (`PRESENTATION.md`, "Built, 10 December 2026", and `VIEWER_AND_PACKAGER.md`, section 18).

## What the recorder does

You call it after a run has ended, with the run's arrays on the host. It reads nothing back into a run. It needs
NumPy and the standard library, and loads no model of the engine and no JAX, so a producer whose models are not
pieces of Cells can call it too, with the checkout's `src` on its path.

- **You give** the arrays as the run saved them, and the contract's own declarations as plain dictionaries:
  entities, frames, shapes, the fields of each track, events.
- **It adds what is mechanical.** It cuts each array into segments, writes the files, lists every array with its
  place, gives each data file its length and its digest, gives each chunk a scale is read from its least and its
  most, works out which capabilities the run needs, and records its own version.
- **It never converts a number, fills in a missing one or guesses a field.** What it cannot write as given, it
  refuses.
- **It checks before it leaves anything.** The package is built beside its destination and checked by the
  contract's validator. One that fails is removed.

Six classes carry what you hand in, and one function writes the package:

| | What it carries |
| --- | --- |
| `Stream` | One list of saved times, and the times it is cut at |
| `Track` | One thing recorded over a stream: its declared fields, its arrays, what holds between samples, and which row a cut's saved value is |
| `Run` | One run: its case, its view, its streams, tracks and events, its evidence, its parameters and its domains; on the lane's branch also its repeat's number and its fields |
| `Domain` | A curve's points, where their number can change; and, since version 0.3.0, a surface's faces and vertices, with the arrays that say what joins what; and, on the lane's branch since step 5, a population of like bodies with its tables of members |
| `Field` | On the lane's branch of revision 2.0: a field, its declaration and its epochs, each given by a rule (since step 3) or on a grid with its samples: their stream, values, masks, policy and origin (since step 6). `rec.field_value` gives a rule's value at a place and a time; an epoch on a grid gives none |
| `Exchange` | On the lane's branch, since step 6's second half: what moved between bodies and a field given on a grid. Its declaration and, for each epoch on the grid, the cells each body met, the amounts and the mask. It goes among the run's tracks |
| `write(...)` | Writes one package of one or several runs, and returns the validator's report |

`rec.physical_approximation(...)` makes one entry of a view's `detail` that says what models a part: the pieces that
compute it, its numbers as it ran, a short name, and what it reads and sets (on the lane's branch, step 8: "A body
drawn by a model, and what models its parts").

## What every package states

The examples in this guide share one part, below. Each example is this part followed by its own block. To run
one, put the two in one file. A test runs them as they are printed here (`visualizer/tests/spatial_replay.test.mjs`),
and another runs the two commands of "Chart it, with no browser" (`visualizer/tests/spatial_charts.test.mjs`). Both
run only where `CELLS_ENGINE_PYTHON` names the engine's Python.

```python
"""What every example shares: the things any package states, whatever it records."""

import sys

import numpy as np

from cells.records import spatial_replay as rec

# How a number was got. Every track, frame, shape and event states one of these.
INVENTED = {"kind": "simulated", "says": "Invented numbers, as a model's output would be."}
SET = {"kind": "prescribed", "says": "Invented numbers, as an experiment's schedule would be."}
DRAWN = {"kind": "illustrative", "says": "Drawn for the picture: no state of a model is behind it."}

TIMES = np.linspace(0.0, 1.0, 5)  # float64 seconds, as the run saved them
LINEAR = {"max_gap_s": 0.25, "basis": "A constant rate between samples"}
ALWAYS = {"birth_s": None, "death_s": None}  # there for the whole run


def entity(name, label, kind, counted="individual", **more):
    """One thing the run is about. `kind` is a name of your own, never one under `cells.`."""
    lasting = {"instance_kind": counted, "lifetime": ALWAYS}
    return {"id": name, "label": label, "type": kind, **lasting, **more}


def view_of(entities, *, frames=(), shapes=(), unavailable=(), **more):
    """A run's view, from 0 to 1 s. The recorder adds the streams, the tracks and the events."""
    return {
        "time": {"origin": "The run's first saved time", "start_s": 0.0, "end_s": 1.0},
        "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": 1.0}]},
        "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": "xyzw"},
        "frames": list(frames),
        "entities": list(entities),
        "relationships": [],
        "representations": list(shapes),
        "provenance": {"model": "example.model@1"},  # your model's own name and version
        # What a reader might look for and the run does not hold: [{"what": ..., "reason": ...}].
        "unavailable": list(unavailable),
        # What stands between the model and the picture, in three lists of plain statements.
        "detail": {
            "physical_approximation": [
                {"id": "invented", "applies_to": "run", "says": "Invented numbers: no model ran."}
            ],
            "recording_reduction": [],
            "rendering_representation": [],
        },
        **more,
    }


def package(directory, name, title, question, runs, parameters=(), comparisons=(), presentation=None):
    """Write the package at `directory`, which must not be there yet, and say how it went."""
    report = rec.write(
        directory,
        experiment={
            "id": name,
            "title": title,
            "question": question,
            "description": "One of the producer guide's examples.",
            "status": "An example with invented numbers: not a run of any model",
            "judgement": {"judged": False},
        },
        subjects=[{"id": name, "label": title}],
        runs=runs,
        provenance={"says": "Written by an example of the producer guide."},
        created_utc="2026-12-02T00:00:00Z",  # yours to state: the recorder reads no clock
        licence="MIT",
        visibility="private",  # public or private: there is no default
        # Whose code made the numbers. A run of the engine gives rec.engine_source() here.
        source=rec.producer_source("producer-guide-examples", "1", clean=True),
        # Only for invented numbers. A real run leaves `example` out.
        example={"says": "Invented numbers · no run of Cells' engine",
                 "made_by": "The producer guide"},
        # The parameters a run may give, each declared once, and how the runs relate: both
        # written as given, and empty where there are none.
        parameters=parameters,
        comparisons=comparisons,
        # How the package is best first shown, where you say so (revision 2.0, step 7).
        presentation=presentation,
    )
    print(report["folder"], "passes:", report["problems"] == [], "· level", report["level"])
```

What is yours to state here:

- **Entities.** An entity is one thing the run is about. Its `type` is a name in a namespace of your own. Names
  under `cells.` are the engine's. `instance_kind` is `individual`, `aggregate` (many, counted as one) or `context`
  (a setting, such as a bath or a whole sheet).
- **An origin on everything.** Every track, frame, shape and event says how it was got: `simulated`,
  `reconstructed`, `prescribed`, `empirical`, `observed` or `illustrative`. The view draws an illustration
  differently from a recorded shape, and says so in its legend.
- **What the run does not hold.** `unavailable` lists what a reader might look for and will not find, each with
  its reason. Say it here and never fill it in.
- **`detail`.** Three lists of plain statements: what the model leaves out (`physical_approximation`), what the
  recording dropped (`recording_reduction`), and what the picture adds (`rendering_representation`). Section 10.3
  of the specification has the fields.
- **Where it came from.** The package's `provenance`, the view's `provenance` and each run's `evidence` are yours,
  in your own words: your model's name and revision, your parameters, your solver. Name things by identity,
  never by a path: a path of a machine anywhere in a package is refused.
- **`source`** says whose code made the numbers, in one of three ways:
  - **A run of the engine from a frozen snapshot** passes `source=rec.engine_source()`, which names the snapshot
    by its identity.
  - **A run of the engine from a checkout** leaves `source` out. The package then says that the engine's source
    was not named by a snapshot and that the run is for development only.
  - **A producer that ran no engine** passes `source=rec.producer_source(name, revision, clean=...)`: its code's
    name, the revision it ran at, and whether it ran from exactly that revision. It may add the SHA-256 of its
    patch (`patch_sha256`) and a sentence of its own (`says`). Never a path.

  A run of the engine that also uses modules from outside the checkout names the engine's source, and gives those
  modules' identities in `provenance`.
- **`visibility` and `licence`.** The recorder asks for both and has no default for either. `visibility` is
  `public` or `private`. The staging tools refuse to publish a private package, or one with no licence.
- **`created_utc`** is yours to give. The recorder reads no clock, so the same input gives the same bytes.
- **`example`** is only for invented numbers, as here. A real run leaves it out.

## The choices that are yours

### Where a stream is cut

A stream is one list of saved times: 64-bit floats, in seconds, strictly increasing, never converted. Tracks
saved together share a stream.

Cut a stream wherever something on it jumps: a control changes, a part switches, a curve gains a point. A cut is
one of the stream's own times, as the same 64-bit number, and never its first or its last. The stretch between
two cuts is a segment. The view never interpolates across a cut.

### Which row the run saved at a cut

At a cut the package holds two rows at one time: the last of the earlier segment, and the first of the later.
Your run saved one. `at_boundary` says which:

| `at_boundary` | The saved row is | The other row |
| --- | --- | --- |
| `same` | Both: the value is continuous there | The same value |
| `after` | The later segment's first: the value just after the change | Marked missing. The view shows no value just before the change |
| `before` | The earlier segment's last: the value just before the change | Marked missing |

The engine saves the value of the step that starts at a change, so a quantity that jumps there is `after`. Left
out, `at_boundary` is `same`. Do not use `same` for a value that jumps: the view would show the new value as if
it had held just before the change.

### What is missing

A value the run does not have is marked missing and never filled in. Give a mask beside the values,
`"validity"`, of 0 and 1, one place for each time and entity. The number stored under a 0 means nothing, but it is
a finite number, such as 0, never NaN or an infinity, which the recorder refuses wherever they stand. The view draws a
missing value as missing and never draws through it, and no colour scale counts it.

### What holds between two samples

Each track says what a reader may do between two saved samples:

| Policy | Between two samples |
| --- | --- |
| `sample_only` | Nothing: the value is known only at the saved times |
| `hold` | The earlier sample's value |
| `linear` | A straight line |
| `slerp` | The shortest turn, for an orientation or a heading |
| `phase_linear` | A straight line in the unwrapped angle |

A policy that interpolates (`linear`, `slerp`, `phase_linear`) also gives `max_gap_s`, the longest gap it holds
over, and `basis`, why it holds. Past that gap the view shows no value.

### What is recorded and what is drawn

A shape is placed in a frame. A frame is fixed (`static`), follows a recorded pose (`pose_track_id`) or turns by a
recorded angle (`phase_attachment`). So a part moves only as a track says it does. Sizes and places the model does
not have are stated as `illustrative`. Do not infer a roll from an axis, a twist from a curve's tangent, or whole
turns from sparse wrapped angles: section 17.3 of the specification lists what must not be inferred.

## Tracks on entities

*Needs the first row.*

Each track has `track_id`, `kind`, `entity_ids`, `stream_id` and `origin`, and may have a `label`. Its arrays have
one row for each time of its stream and one column for each of its entities.

| `kind` | Other fields | Arrays | Policies |
| --- | --- | --- | --- |
| `phase` | `unit` (`rad`), `unwrapped`, `zero_definition` | `value`: float64 `[time, entity]` | `phase_linear`, `hold`, `sample_only` |
| `quantity` | `quantity`: `meaning`, `unit`, `role` (`state`, `rate`, `cumulative`, `categorical`, `diagnostic`) | `value`: float64 or float32 `[time, entity]` | `linear`, `hold`, `sample_only` |
| `quantity`, a vector | `quantity.components` (`x`, `y`, `z`) and `quantity.basis_frame_id` | `value`: float64 `[time, entity, 3]` | `linear`, `hold`, `sample_only` |
| `quantity`, a category | `quantity.role` `categorical`, and `quantity.categories`, a word for each number | `value`: uint8, int32 or uint32 `[time, entity]` | `hold`, `sample_only` |
| `rigid_pose` | `frame_ids`, `parent_frame_id` | `position`: float64 `[time, entity, 3]`; `orientation`: float64 `[time, entity, 4]`, unit quaternions, x y z w | `linear` and `slerp`, `hold`, `sample_only` |
| `position` | `frame_id` | `value`: float64 `[time, entity, 3]` | `linear`, `hold`, `sample_only` |
| `direction` | `frame_id` | `value`: float64 `[time, entity, 3]`, unit vectors | `slerp`, `hold`, `sample_only` |

An array of another type or shape is refused. Nothing is converted, so a 32-bit time or angle is refused too.

## A first package: a turning part

*Needs the first row; its parameters and its comparison need the fourth, and its document of hints the twelfth.*

A part turns as a drive pushes it. Half way through, the drive's setting changes, and the speed jumps. The run is
recorded twice, as set up and with twice the drag, so that the view shows the two side by side.

```python
# A turning part, recorded twice: as set up, and with twice the drag.
CHANGE = TIMES[2]  # 0.5 s: the drive's setting changes here


def run_of(run_id, label, drag):
    # What the run saved, one row for each time: [time, entity]. The row saved at the change is
    # the later side's: the speed there is already the new one.
    setting = np.where(TIMES < CHANGE, 8.0, -4.0)[:, None]
    speed = setting / drag
    angle = np.concatenate([[0.0], np.cumsum(speed[:-1, 0] * np.diff(TIMES))])[:, None]

    # The part's frame turns about z by the recorded angle. Where it stands is drawn, and says so.
    identity = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
    attached = {"track_id": "angle", "axis_in_mount": [0.0, 0.0, 1.0]}
    frame = {
        "frame_id": "part-frame",
        "parent_frame_id": "world",
        "phase_attachment": {**attached, "mount": identity, "rest": identity},
        "origin": DRAWN,
    }
    drawn = {"entity_id": "part", "frame_id": "part-frame", "origin": DRAWN}
    shapes = [
        {"representation_id": "part-body", "kind": "capsule", "axis": [0.0, 0.0, 1.0],
         "length": 12.0, "radius": 1.5, **drawn},
        # A mark off the axis, so that the turn can be seen.
        {"representation_id": "part-mark", "kind": "marker", "position": [4.0, 0.0, 0.0], **drawn},
    ]
    missing = {
        "what": "The part's place and axis in space",
        "reason": "The model turns the part in one dimension; the picture's frame is drawn.",
    }
    part = entity("part", "The turning part", "example.part", frame_id="part-frame")
    view = view_of([part], frames=[frame], shapes=shapes, unavailable=[missing])

    def quantity(track_id, label, unit, role, stream_id, origin):
        meaning = {"meaning": label, "unit": unit, "role": role}
        on = {"entity_ids": ["part"], "stream_id": stream_id, "origin": origin}
        return {"track_id": track_id, "kind": "quantity", "label": label, "quantity": meaning, **on}

    held = {"value": "hold", "basis": "Constant from one change to the next"}
    tracks = (
        rec.Track(
            {
                "track_id": "angle",
                "kind": "phase",
                "label": "Angle of the part",
                "entity_ids": ["part"],
                "unit": "rad",
                "unwrapped": True,
                "zero_definition": "The part's angle at the run's first saved time",
                "stream_id": "mechanics",
                "origin": INVENTED,
            },
            {"value": angle},
            {"value": "phase_linear", **LINEAR},
            "same",  # continuous at the change: the one saved row serves both sides
        ),
        rec.Track(
            quantity("speed", "Angular speed", "rad/s", "rate", "mechanics", INVENTED),
            {"value": speed},
            held,
            "after",  # it jumps: the saved row is the later side's; the earlier side's is unknown
        ),
        rec.Track(
            quantity("setting", "The drive's setting", "pN nm", "state", "control", SET),
            {"value": setting[[0, 2, 4]]},
            held,
        ),
    )
    changed = {
        "event_id": "setting-changed",
        "kind": "example.setting_changed",
        "label": "The setting changes",
        "timing": {"kind": "exact", "time_s": CHANGE, "sequence": 0},
        "entity_ids": ["part"],
        "origin": SET,
        "state_change": {"control": "setting", "from": 8.0, "to": -4.0},
        "continuity": [
            {"track_id": "angle", "continuous": True},
            {"track_id": "speed", "continuous": False},
        ],
    }
    streams = (
        rec.Stream("mechanics", "Every saved step", TIMES, (CHANGE,)),  # cut at the change
        rec.Stream("control", "The setting, at each change", TIMES[[0, 2, 4]]),
    )
    evidence = {"made_by": "The producer guide", "model": "example.model@1"}
    parameters = {"drag": drag}  # a value for each parameter the package declares, below
    return rec.Run(run_id, run_id, label, view, streams, tracks, (changed,), evidence, parameters)


package(
    sys.argv[1],
    "turning-part-example",
    "A turning part",
    "Does twice the drag halve the speed?",
    [run_of("as-set", "As set up", 0.25), run_of("drag-doubled", "Twice the drag", 0.5)],
    parameters=[{"parameter_id": "drag", "label": "Drag on the part", "unit": "pN nm s"}],
    # How the two runs relate: a sweep over the drag, each case one point. The recorder writes it
    # as given, and works nothing out.
    comparisons=[
        {"comparison_id": "across-drag", "kind": "sweep", "label": "Across the drag",
         "says": "The same schedule at two values of the drag.",
         "cases": ["as-set", "drag-doubled"], "parameter_ids": ["drag"]},
    ],
    # How it is best first shown: just before the change, from the side, with the speed beside
    # the setting that drives it and the part's turns a second. Each hint points at what the
    # package declares, and the recorder refuses one that does not.
    presentation={
        "says": "Opens just before the setting changes, with the speed beside its setting.",
        "opening": {"run_ids": ["as-set"], "time_s": 0.5, "side": "before",
                    "camera_preset_id": "from-the-side", "centre_on": "part"},
        "charts": [
            {"chart_id": "speed-and-setting", "kind": "rows",
             "series": [{"track_id": "speed"}, {"track_id": "setting"}]},
            {"chart_id": "turns", "series": [{"track_id": "angle", "worked": "turns"}]},
        ],
        "camera_presets": [
            {"preset_id": "from-the-side", "label": "From the side", "frame_id": "world",
             "position": [40.0, 0.0, 6.0], "target": [0.0, 0.0, 6.0], "up": [0.0, 0.0, 1.0]},
        ],
    },
)
```

What this shows:

- **A phase** is an angle that is never wrapped: after three turns it reads 6π. The part's frame is attached to
  it (`phase_attachment`), so everything drawn in that frame turns with the recorded angle.
- **What is drawn says so.** The model has an angle and no geometry. The capsule, the mark and the frame's place
  are `illustrative`, and `unavailable` says why.
- **Two streams.** The mechanics are saved at every step. The setting is saved where it changes and at the end,
  and held between. A control on a schedule is `prescribed`.
- **The event** at the change is exact: it names the time as the same 64-bit number the stream holds, and says
  which tracks are continuous there and which are not.
- **Parameters and a comparison** (on the lane's branch of revision 2.0, a draft not promoted). The package
  declares each parameter its runs give, once, with a label and a unit (`"1"` where a value is words, or `true` or
  `false`), and each run gives a value for it. A run's `case_id` names its case: the runs of one case are its
  repeats, and each then gives its number (`rec.Run(..., replicate=0)`). A comparison names cases, not runs, and is
  of one of three kinds: a `control` (one case is the control, and each other case has its `changes`), a `sweep`
  (each case a point of one or two parameters), or `models` (the cases are models of one thing, and `same` says
  what they were given alike). The view opens on the package's first comparison. A package that states none gives
  both lists empty (`COMPARISONS.md` holds every field and rule).
- **How it is best first shown** (on the lane's branch of revision 2.0, step 7, a draft not promoted). A package may
  say which runs it opens on (or which comparison), the time and its side, a camera preset, what is kept in the
  middle, what is coloured by, the fields shown and the charts shown first, in `presentation=`. The recorder writes it
  as `presentation.json` beside the manifest, with its format, and names it there. A hint only points: it gives no
  value, unit, label of a quantity or range of a scale. The recorder refuses, before anything is written, what a
  reader would drop the document for: among them a time outside its run's valid intervals, a preset whose position
  is its target or whose up is no unit vector or lies along its line of sight, a chart's `scale`, a `pair` of other
  than two series, and a `worked` other than `rate` or `turns`. A reader that meets such a document drops it whole,
  with a note, and plays the package as if it had none. The recorder also refuses what a run cannot give, which a
  reader only says for that run and keeps the document: an id no run declares, a rate of what is neither a
  cumulative quantity nor a phase, turns of what is not a phase, and anything worked out of a track kept at its
  samples only. The reader answers the document (`pkg.hint()`), and the view opens as it suggests where the address says nothing else; `opening=viewer` asks for the viewer's own opening, which is as the comparison says, above (`PRESENTATION.md` holds every field and rule).

### Record it, check it, pack it, play it

From the top of a checkout of the lane's branch `spatial-replay-20`, with the shared part and this example saved as
`turning_part.py`. `python` is the engine's Python, the one with NumPy. A checkout of main, or of the branch
`visualizer`, has recorder 0.3.0, whose `write` takes no `parameters`, `comparisons` or `presentation`: the example
stops there.

```sh
PYTHONPATH=src python turning_part.py out/source/turning-part
python3 -I src/cells/records/spatial_replay_validate.py out/source/turning-part
python3 -I visualizer/tools/pack_replay.py out/source/turning-part visualizer/out/packages/turning-part
cd visualizer && node tools/serve.mjs --packages out/packages
```

The first three lines need nothing but the checkout. The fourth needs one thing more, said under it.

1. **Record.** The first line writes the source package and prints `turning-part passes: True · level source`.
   The folder must not be there yet: the recorder writes over nothing.
2. **Check.** The validator is run by the recorder already. Run it by hand on a package you were given. It
   prints one line for each run, or every problem it found, each with a code. `--codes` lists the codes.
3. **Pack.** The packager makes a play package: the same meaning, in resources a browser can seek. It computes
   nothing and fills in nothing.
4. **Play.** The server prints its address. Open it and choose the package on the Experiments tab, or go
   straight to `?lens=experiments&package=turning-part`.
   - **It needs the viewer's packages, once:** `npm ci` in `visualizer/`.
   - **It does not need the first replay path's run files** under `visualizer/out/runs`. They are made from the
     engine's saved experiments and never committed, so a fresh checkout has none. The page offers its
     Experiments tab wherever its server has packages. Without those files the tab lists the packages and no
     other experiment.

What a source package holds, for each run: `view.json` (what the run is), `source_arrays.json` (where each array
lies, and for a quantity of numbers, a field's values on a grid and an exchange's amounts the least and the most of
each chunk's values that are read, which the viewer's colour scales are read from), `data/arrays.bin` (the numbers;
a run past 1 GiB has more, `data/arrays-0001.bin` and on, each array whole in one), `events.json` where the run has
events, and `evidence.json`. The manifest, `experiment_package.json`, is at the top, with `presentation.json` beside
it where you gave `presentation=`.

### Chart it, with no browser

From `visualizer/`, on the play package the third line above wrote. It needs Node and nothing else.

```sh
node tools/chart_replay.mjs out/packages/turning-part --list
node tools/chart_replay.mjs out/packages/turning-part --charts 'line(speed);line(angle~turns);line(setting)' --out out/charts/turning-part.svg --csv out/charts/turning-part.csv
```

1. **List.** The first line prints what the package's runs offer to chart, each with what to write for it:
   `line(speed)  Angular speed (rad/s), held`, and for the angle also
   `worked out by the viewer: line(angle~rate), line(angle~turns)`.
2. **Chart.** The second writes three charts under one time axis, both runs in each, and prints
   `wrote out/charts/turning-part.svg: 3 charts of as-set and drag-doubled, 960 by 663 pixels` and
   `wrote out/charts/turning-part.csv: 31 lines`.
   - **It is the picture the page draws.** The same code draws both, so the file is, byte for byte, what
     "Save all" on the page's workbench hands on for the same charts at the same width.
   - **The charts are written as the page's address writes them,** between single quotes, since a shell reads
     brackets and semicolons as its own. The page takes the same text:
     `?lens=experiments&package=turning-part&charts=line(speed);line(angle~turns);line(setting)`.
     `VIEWER_AND_PACKAGER.md`, section 8, has the grammar.
   - **Nothing is made up.** A held value is drawn as steps, a value whose policy joins its samples as those
     samples joined, and a value you keep at its saved samples only as a mark at each sample. The speed
     has no saved value just before the change, and its line stops there. The turns a second are worked out by
     the viewer from the saved angle, and the chart and the CSV say so.
   - **What the viewer works out depends on what you declare.** A rate is worked out of a cumulative quantity
     and of an unwrapped angle, and turns a second of the angle. Of a track you keep at its saved samples only
     (`sample_only`) nothing is worked out: it has no value between two samples, the list offers no rate of it,
     and a chart that asks for one says why.
   - **It reads the package as the page does,** through the same reader, and refuses what the page refuses. It
     ends with 2 and the reason where what is asked for cannot be drawn, and with 1 where the package cannot be
     read.
   - `--runs`, `--lineup`, `--size` and `--theme` choose the runs, line two up at an event, and set the sheet's
     width, a plot's height and the page's light or dark theme. The tool's first lines say how.

## A body that moves, and a heading

*Needs the first row.*

```python
# A body that moves and turns, a part fixed on it, and a particle with a heading.
# The body's place [time, entity, xyz] and its turn, a unit quaternion [time, entity, xyzw]:
# it moves along x and makes a quarter turn about z.
place = np.stack([8.0 * TIMES, 0.0 * TIMES, 0.0 * TIMES], axis=-1)[:, None, :]
half = np.pi / 4 * TIMES
turn = np.stack([0.0 * half, 0.0 * half, np.sin(half), np.cos(half)], axis=-1)[:, None, :]

# The particle's place, and the way it heads, a unit vector. At the last time it rests and has
# no heading: that row is marked missing, and whatever number is stored there means nothing.
where = np.stack([4.0 * TIMES, 6.0 + 0.0 * TIMES, 0.0 * TIMES], axis=-1)[:, None, :]
heading = np.tile([1.0, 0.0, 0.0], (5, 1, 1))
known = np.array([[1], [1], [1], [1], [0]], dtype=np.uint8)  # [time, entity]: 1 given, 0 missing

frames = [
    # The body's frame is wherever its recorded pose puts it.
    {"frame_id": "body-frame", "parent_frame_id": "world", "pose_track_id": "body-pose",
     "origin": INVENTED},
    # A part fixed on the body stands in a frame with a constant place in the body's.
    {"frame_id": "part-frame", "parent_frame_id": "body-frame", "origin": DRAWN,
     "static": {"position": [0.0, 3.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}},
]
shapes = [
    {"representation_id": "body-shape", "entity_id": "body", "frame_id": "body-frame",
     "kind": "capsule", "axis": [1.0, 0.0, 0.0], "length": 10.0, "radius": 2.0, "origin": DRAWN},
    {"representation_id": "part-shape", "entity_id": "part", "frame_id": "part-frame",
     "kind": "sphere", "radius": 1.0, "origin": DRAWN},
    # An arrow at the particle's recorded place, along its recorded heading.
    {"representation_id": "particle-arrow", "entity_id": "particle", "frame_id": "world",
     "kind": "heading_glyph", "length": 3.0, "radius": 0.5, "origin": DRAWN,
     "position_track_id": "particle-place", "direction_track_id": "particle-heading"},
]
entities = [
    entity("body", "The body", "example.body", frame_id="body-frame"),
    entity("part", "A part fixed on the body", "example.part", frame_id="part-frame"),
    entity("particle", "A particle", "example.particle"),
]
resting = {"what": "The particle's heading while it rests", "reason": "At rest it has none."}
moving = {"stream_id": "motion", "origin": INVENTED}
tracks = (
    rec.Track(
        {"track_id": "body-pose", "kind": "rigid_pose", "label": "The body's pose", **moving,
         "entity_ids": ["body"], "frame_ids": ["body-frame"], "parent_frame_id": "world"},
        {"position": place, "orientation": turn},
        {"position": "linear", "orientation": "slerp", **LINEAR},
    ),
    rec.Track(
        {"track_id": "particle-place", "kind": "position", "label": "The particle's place",
         "entity_ids": ["particle"], "frame_id": "world", **moving},
        {"value": where},
        {"value": "linear", **LINEAR},
    ),
    rec.Track(
        {"track_id": "particle-heading", "kind": "direction", "label": "The particle's heading",
         "entity_ids": ["particle"], "frame_id": "world", **moving},
        {"value": heading, "validity": known},  # your own mask goes in beside the values
        {"value": "slerp", **LINEAR},
    ),
)
run = rec.Run(
    "moving",
    "moving",
    "A body and a particle",
    view_of(entities, frames=frames, shapes=shapes, unavailable=[resting]),
    (rec.Stream("motion", "Every saved step", TIMES),),
    tracks,
    evidence={"made_by": "The producer guide"},
)
package(sys.argv[1], "moving-body-example", "A moving body", "Is a pose played as saved?", [run])
```

- **A pose** is a place and a turn. A frame that follows it carries everything drawn in it, and a frame fixed in
  that frame rides along.
- **A position and a heading are separate tracks.** A model that knows where a particle is and which way it
  points, and not how it is turned about that line, records these two and no pose. The arrow drawn for it shows
  the heading and claims no roll.
- **The mask** marks the heading missing while the particle rests. The number stored under a 0 means nothing,
  and the view draws no arrow there.

## A curve

*Needs the second row: the recorder since version 0.2.0.*

```python
# A filament that bends and gains a point half way through, with a tension at each point.
GROWS = TIMES[2]  # 0.5 s: from here the filament has four points, not three
EARLY, LATE = TIMES[:3], TIMES[2:]  # each epoch's own times; both have a row at 0.5 s


def line(times, count):
    """`count` points 2 nm apart along x, bending upward with time: [time, point, xyz]."""
    x = 2.0 * np.arange(count)
    points = np.zeros((len(times), count, 3))
    points[:, :, 0], points[:, :, 2] = x, times[:, None] * (x / 4.0) ** 2
    return points


# The curve's domain. While the number of points is fixed the filament is in one epoch. Each
# epoch names its points, and a point that is the same material keeps its id in the next.
domain = rec.Domain(
    {
        "domain_id": "filament-curve",
        "kind": "material_curve",
        "entity_id": "filament",
        "frame_id": "world",
        "epochs": [
            {"epoch_id": "three", "start_s": 0.0, "end_s": GROWS, "point_count": 3},
            {"epoch_id": "four", "start_s": GROWS, "end_s": None, "point_count": 4},
        ],
    },
    ids={"three": {"point": ["p0", "p1", "p2"]}, "four": {"point": ["p0", "p1", "p2", "p3"]}},
)
on_curve = {"entity_ids": ["filament"], "stream_id": "shape", "origin": INVENTED}
tracks = (
    rec.Track(
        {"track_id": "filament-line", "kind": "curve", "label": "The filament's centreline",
         "domain_id": "filament-curve", **on_curve,
         "material": {"coordinate": "reference_arc_length", "unit": "nm"}},
        {
            # One array for each epoch, by the epoch's id: [time, point, xyz].
            "points": {"three": line(EARLY, 3), "four": line(LATE, 4)},
            # Where each point lies along the material, once for each epoch: [point].
            "material": {"three": 2.0 * np.arange(3), "four": 2.0 * np.arange(4)},
        },
        {"points": "linear", **LINEAR},
        "same",  # at 0.5 s the run holds the line both ways, with three points and with four
    ),
    rec.Track(
        {"track_id": "filament-tension", "kind": "quantity", "label": "Tension at each point",
         "association": "material_point", "curve_track_id": "filament-line", **on_curve,
         "quantity": {"meaning": "Tension at each point", "unit": "pN", "role": "state"}},
        # The row saved at 0.5 s is of the four points. The three points' row there is not
        # known: it is left out here (two rows, not three), and the recorder writes it as missing.
        {"value": {"three": 1.0 + EARLY[:2, None] * np.arange(3.0),
                   "four": 1.0 + LATE[:, None] * np.arange(4.0)}},
        {"value": "linear", **LINEAR},
        "after",
    ),
)
tube = {"representation_id": "filament-tube", "entity_id": "filament", "frame_id": "world",
        "kind": "tube", "curve_track_id": "filament-line", "radius": 0.4, "origin": DRAWN}
grew = {
    "event_id": "filament-grew",
    "kind": "example.point_added",
    "label": "A point is added",
    "timing": {"kind": "exact", "time_s": GROWS, "sequence": 0},
    "entity_ids": ["filament"],
    "origin": INVENTED,
    "continuity": [{"track_id": "filament-tension", "continuous": False}],
}
run = rec.Run(
    "growing",
    "growing",
    "A filament that grows",
    view_of([entity("filament", "The filament", "example.filament")], shapes=[tube]),
    # The stream is cut where the epoch changes: a stretch between cuts lies inside one epoch.
    (rec.Stream("shape", "Every saved step", TIMES, (GROWS,)),),
    tracks,
    (grew,),
    evidence={"made_by": "The producer guide"},
    domains=(domain,),
)
package(sys.argv[1], "growing-filament-example", "A growing filament",
        "Is a curve played through a change in its number of points?", [run])
```

- **A domain** holds the curve's points. Their number is fixed within an epoch. When it changes, a new epoch
  starts, and the stream is cut there.
- **Arrays come one for each epoch,** by the epoch's id, since each has its own number of points.
- **At a change of epoch `at_boundary` must be stated.** Each side has its own row there, with its own number of
  points, so there is no safe default. The row that is marked missing may be left out of the array you hand in.
- **Material coordinates** say where each point lies along the material, so that a value stays with its material
  as the curve moves.
- **Material frames** (`material_frames`, an orientation at each point) are recorded where the model has them. A
  twist is never worked out from the curve's tangent.

## A sheet of cells, with members and junctions

*Needs the third row: revision 1.7, and the recorder since version 0.3.0. Version 0.2.0 refuses each by name.*

```python
# Two cells of a flat sheet, joined to each other and to a bath.
# The sheet: six vertices and two faces, each face a cell. A face is a run of vertex numbers
# in face_vertices, and face_offsets says where each run starts and the last one ends.
sheet = rec.Domain(
    {
        "domain_id": "sheet-surface",
        "kind": "surface",
        "entity_id": "sheet",
        "frame_id": "world",
        "flat": True,  # every vertex at one height: the view may draw the sheet as a slab
        "epochs": [
            {"epoch_id": "whole", "start_s": 0.0, "end_s": None, "vertex_count": 6,
             "face_count": 2, "face_entity_ids": ["cell-a", "cell-b"]},  # each face is this entity
        ],
    },
    {
        "whole": {
            "face_offsets": np.array([0, 4, 8], dtype=np.uint32),
            "face_vertices": np.array([0, 1, 2, 3, 1, 4, 5, 2], dtype=np.uint32),
            # The sheet does not move, so its vertices are given once, here: [vertex, xyz].
            "vertices": np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
                                  [20, 0, 0], [20, 10, 0]], dtype=np.float64),
        }
    },
)

# An amount of each of three members in each cell: [time, cell, member].
members = [
    {"member_id": "m-one", "label": "The first kind"},
    {"member_id": "m-two", "label": "The second kind"},
    {"member_id": "m-three", "label": "The third kind"},
]
start = np.array([[4.0, 2.0, 1.0], [1.0, 2.0, 4.0]])  # [cell, member]
rate = np.array([[-2.0, 0.0, 1.0], [2.0, 0.0, -1.0]])
amount = start[None, :, :] + TIMES[:, None, None] * rate

# The flow through each junction, counted positive from its first end to its second, and the
# sheet's total: both [time, entity].
flow = np.stack([2.0 - 4.0 * TIMES, 1.0 + 0.0 * TIMES], axis=-1)
total = amount.sum(axis=(1, 2))[:, None]


def quantity(track_id, label, entity_ids, unit, role, origin=INVENTED, **more):
    meaning = {"meaning": label, "unit": unit, "role": role, **more}
    on = {"entity_ids": entity_ids, "stream_id": "state", "origin": origin}
    return {"track_id": track_id, "kind": "quantity", "label": label, "quantity": meaning, **on}


def junction(name, first, second):
    """A junction's two ends: one relationship of each kind, over the same times."""
    whole_run = [{"start_s": 0.0, "end_s": None}]
    return [
        {"kind": "junction_from", "from": name, "to": first, "intervals": whole_run},
        {"kind": "junction_to", "from": name, "to": second, "intervals": whole_run},
    ]


entities = [
    entity("sheet", "The sheet", "example.sheet", "context"),
    entity("cell-a", "Cell A", "example.cell"),
    entity("cell-b", "Cell B", "example.cell"),
    entity("bath", "The bath", "example.bath", "context"),
    entity("a-to-b", "Junction from A to B", "example.junction"),
    entity("bath-to-a", "Junction from the bath to A", "example.junction"),
]
shapes = [
    {"representation_id": "sheet-faces", "entity_id": "sheet", "frame_id": "world",
     "kind": "surface", "domain_id": "sheet-surface", "origin": INVENTED},
    # The bath has no face, so its junction lies on no edge: the run says where it is drawn.
    {"representation_id": "bath-seam", "entity_id": "bath-to-a", "frame_id": "world",
     "kind": "segment", "ends": [[-6.0, 5.0, 0.0], [0.0, 5.0, 0.0]], "origin": DRAWN},
]
held = {"kind": "prescribed", "says": "Invented numbers, as an experiment's setup would hold them."}
tracks = (
    rec.Track(
        quantity("amount", "Amount in each cell", ["cell-a", "cell-b"], "amol", "state",
                 members=members),
        {"value": amount},
        {"value": "linear", **LINEAR},
    ),
    rec.Track(
        quantity("flow", "Flow through each junction", ["a-to-b", "bath-to-a"], "amol/s", "rate",
                 directed="from_to"),
        {"value": flow},
        {"value": "linear", **LINEAR},
    ),
    rec.Track(
        quantity("bath-level", "Level the bath is held at", ["bath"], "amol", "state", held),
        {"value": np.full((5, 1), 8.0)},
        {"value": "hold", "basis": "Held by the setup"},
    ),
    rec.Track(
        quantity("sheet-total", "Total amount in the sheet", ["sheet"], "amol", "state"),
        {"value": total},
        {"value": "linear", **LINEAR},
    ),
)
view = view_of(entities, shapes=shapes)
view["relationships"] = [*junction("a-to-b", "cell-a", "cell-b"),
                         *junction("bath-to-a", "bath", "cell-a")]
run = rec.Run(
    "joined",
    "joined",
    "Two cells and a bath",
    view,
    (rec.Stream("state", "Every saved step", TIMES),),
    tracks,
    evidence={"made_by": "The producer guide"},
    domains=(sheet,),
)
package(sys.argv[1], "joined-cells-example", "Two joined cells",
        "Does a flow keep its direction and a quantity its members?", [run])
```

- **A surface** is vertices and faces. A sheet of cells says which entity each face is (`face_entity_ids`), so a
  cell's values are ordinary quantities of that entity. A surface that moves gives its vertices as a track of
  kind `surface` in place of the static array.
- **`flat`** says every vertex has one height. The view then draws the sheet as a thin slab, whose thickness is
  the picture's own.
- **Members.** One quantity can hold many named kinds: its array has one more axis, last. The view offers each
  member by its label.
- **A junction** is an entity with two relationships, `junction_from` to its first end and `junction_to` to its
  second. A quantity of junctions that says `directed` keeps its sign: `from_to` for a flow counted positive from
  the first end to the second, `to_minus_from` or `from_minus_to` for a difference between the ends.
- **Where a junction is drawn.** Between two cells that share an edge, on that edge. Otherwise the run gives a
  `segment`, two places in a frame.
- **A bath and a sheet's totals** need nothing new. The bath is a `context` entity whose level is `prescribed`.
  The total is a quantity of the sheet's own entity.
- **How large.** Each cell and junction declared one by one is in the view's JSON, which is capped at 8 MiB. That
  is reached at about 8,000 cells with a junction on every shared edge. A larger sheet is stated as tables, its cells
  a population and its junctions another ("A sheet stated as tables, and a summary", below).

## More shapes, and seeing inside

Since revision 1.6 a shape is a `capsule`, a `sphere`, a `marker`, `axes`, a `heading_glyph`, a `polyline` or a
`tube`.

*The rest needs the third row.* The contract's table of shape kinds has each form's fields
(`visualizer/schema/SPATIAL_REPLAY.md`, "Shapes"), and `SHAPES.md` the reasons.

| What | How it is declared |
| --- | --- |
| Six more forms | A shape of kind `ellipsoid`, `cylinder`, `ring`, `cone`, `box` or `helix`, each with its dimensions in its frame |
| Seeing inside | `see_through: true` on a shape that has an inside. The view draws it as glass; it does not yet draw a population's shape see-through, and says so |
| A body of any shape | A `surface` of its own, as the sheet above, without `face_entity_ids` |

A helix is a declared form. It is never a recorded curve, and it carries no quantity along it.

A view that uses any of the six forms, or says `see_through` at all, requires `shape_forms@1`; the recorder works
that out where the view gives no capabilities, as it does for a surface (`sheet_geometry@1`), a quantity on its
faces or vertices (`surface_quantity@1`), members (`quantity_members@1`) and junctions (`junctions@1`).

## A level of a medium, given by a rule

*Needs the fifth row: revision 2.0's step 3, on the lane's branch, and its recorder. Main's recorder, 0.3.0, has no
`Field`.*

A field is a quantity in space: a level of a medium, known at every place and not only where a body is. Here the
run states it by a rule, in a few numbers: a level that rises along x inside a box, then, half way through, a step
across a plane. Two bodies move through it, and each records the level it met, as the rule gives it at its place.

```python
# A medium whose level a rule states, and two bodies that move through it.
# Until 0.5 s the level rises along x inside a box, 2 at the origin and 1/4 more each nm; from
# 0.5 s it steps across the plane x = 1: 3 on the plane and past it along +x, 1 before it.
box = {"kind": "box", "low": [-4.0, -4.0, -4.0], "high": [4.0, 4.0, 4.0]}
rising = {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0], "gradient": [0.25, 0.0, 0.0],
          "region": box, "origin": SET}
stepped = {"form": "step", "below": 1.0, "above": 3.0, "at": [1.0, 0.0, 0.0],
           "normal": [1.0, 0.0, 0.0], "region": {"kind": "everywhere"}, "origin": SET}
level = rec.Field(
    {"field_id": "level", "label": "The level of the medium", "entity_id": "medium",
     "frame_id": "world",
     "quantity": {"meaning": "The level of the medium", "unit": "1", "role": "state"}},
    rule={"rising": rising, "stepped": stepped},
    epochs=[("rising", 0.0, 0.5), ("stepped", 0.5, None)],  # None: to the run's end
)

# Where the bodies are [time, body, xyz]: the first crosses the box along x, the second leaves it.
where = np.zeros((5, 2, 3))
where[:, 0, 0] = -2.0 + 8.0 * TIMES
where[:, 1, 0] = 3.0 + 8.0 * TIMES

# The level each body met, as the rule gives it at its place: the engine's own evaluation of the
# rule, the same to the last bit as the viewer's. Where the rule gives none, outside its box, the
# sample is marked missing and never filled in.
found = [[rec.field_value(level, place, t) for place in row] for t, row in zip(TIMES, where)]
met = np.array([[f["value"] if f["status"] == "stated" else 0.0 for f in row] for row in found])
valid = np.array([[f["status"] == "stated" for f in row] for row in found], dtype=np.uint8)

on = {"entity_ids": ["body-a", "body-b"], "stream_id": "steps", "origin": INVENTED}
met_there = {"meaning": "The level of the medium at the body's place", "unit": "1",
             "role": "state", "sampled_from": {"field_id": "level"}}
tracks = (
    rec.Track({"track_id": "places", "kind": "position", "frame_id": "world", **on},
              {"value": where}, {"value": "linear", **LINEAR}),
    # The level met jumps when the rule changes and where a body crosses the step, so it is read
    # at its samples only; the row saved at 0.5 s is the new rule's (`after`).
    rec.Track({"track_id": "level-met", "kind": "quantity", "label": "The level each body met",
               "quantity": met_there, **on},
              {"value": met, "validity": valid}, {"value": "sample_only"}, "after"),
)
entities = [
    entity("medium", "The medium", "example.medium", "context"),
    entity("body-a", "Body A", "example.body"),
    entity("body-b", "Body B", "example.body"),
]
marks = [{"representation_id": f"{name}-mark", "entity_id": name, "frame_id": "world",
          "kind": "marker", "position_track_id": "places", "origin": DRAWN}
         for name in ("body-a", "body-b")]
run = rec.Run(
    "rising",
    "rising",
    "A level that rises, then steps",
    view_of(entities, shapes=marks),
    (rec.Stream("steps", "Every saved step", TIMES, (0.5,)),),  # cut where the rule changes
    tracks,
    evidence={"made_by": "The producer guide"},
    fields=(level,),
)
package(sys.argv[1], "medium-by-rule-example", "A level a rule states",
        "Does each body record the level of the medium it met, as the rule gives it?", [run])
```

- **A field** names its entity, the medium it is a level of, and the frame its places are in. Its `quantity` is a
  quantity's own object, one number at a place in its unit: no components, no sign, no category, and no members
  while any epoch is given by a rule (a field given on a grid in every epoch may list members: the next example).
- **A rule** is one of three forms: `uniform` (a `value`), `gradient` (a `value` at a place `at`, and how much it
  rises along each axis, `gradient`) and `step` (`below` and `above`, either side of the plane through `at` across a
  unit `normal`; on the plane, `above`). Its `region` is `everywhere` or a `box` from `low` to `high`, its faces in
  it. Outside its region the field has no value. Every number is finite.
- **It changes at stated times**, as a new epoch: the epochs follow each other with no gap, as a domain's do, and a
  rule does not change within one. A field that a model solved on a grid is the next example.
- **`sampled_from`** says that a quantity of a body is the field's value at its place, as the run had it. The
  validators hold that it names a field of the run in the same unit; whether the values agree with the rule they
  leave to you. `rec.field_value` is the engine's own evaluation, the one the viewer's gives to the same 64 bits:
  ask it, as here, and what you record is the rule's own.
- **The capability** `field_rule@1` is worked out where a run has a field given by a rule.

## A level of a medium, solved on a grid

*Needs the ninth row: revision 2.0's step 6, on the lane's branch, and its recorder: a `Field` that gives a grid.*

Where a model solves a field, the run saves its values on a grid: a value for each cell (or at each node), at each
saved time, on a stream of its own, usually slower than the bodies'. Here a level is solved on a small grid of cells,
saved every half second, and the medium is not in one row of the cells: the grid's present mask says so.

```python
# A medium whose level a model solved on a grid of 4 by 3 by 2 cells of 1 nm, from the origin,
# saved every half second. The medium is not in the cells along y = 2 (from 2 to 3 nm).
shape = [4, 3, 2]  # the cells along x, y and z; the arrays hold them as [z, y, x]
grid = {"shape": shape, "low": [0.0, 0.0, 0.0], "spacing": [1.0, 1.0, 1.0], "values_at": "cell"}
present = np.ones((2, 3, 4), dtype=np.uint8)
present[:, 2, :] = 0
SLOW = TIMES[::2]  # 0, 0.5 and 1 s: the medium's own stream
k, j, i = np.meshgrid(range(2), range(3), range(4), indexing="ij")
# The values as the run saved them, [time, z, y, x], 64 bits (32 bits pass as 32 bits too).
solved = np.array([1.0 + i + 0.5 * j + 0.25 * k + t for t in SLOW])
level = rec.Field(
    {"field_id": "level", "label": "The level that is solved", "entity_id": "medium",
     "frame_id": "world",
     "quantity": {"meaning": "The level of the medium, the mean over each cell", "unit": "1",
                  "role": "state"}},
    grid={"g0": grid},
    epochs=[("g0", 0.0, None)],  # None: to the run's end
    stream_id="medium-steps",
    values={"g0": solved},
    present={"g0": present},
    policy={"value": "linear", "max_gap_s": 0.5,
            "basis": "Invented: each cell's level changes at a constant rate between saved times"},
    origin=INVENTED,
)
run = rec.Run(
    "solved",
    "solved",
    "A level solved on a grid",
    view_of([entity("medium", "The medium", "example.medium", "context")]),
    (rec.Stream("medium-steps", "The medium, every half second", SLOW),),
    (),  # the field's samples are written as its own track
    evidence={"made_by": "The producer guide"},
    fields=(level,),
)
package(sys.argv[1], "medium-on-grid-example", "A level solved on a grid",
        "Does a package save a medium's level on a grid, with where the medium is?", [run])
```

- **A grid** gives its `shape` along x, y and z, its `low` corner, its `spacing`, and whether a value is a cell's or a
  node's (`values_at`); a grid of nodes also says what holds between them (`between`: `linear`, with its `basis`, or
  `sample_only`). It has fewer than 2<sup>32</sup> values.
- **Its values** are handed in whole for each epoch given on a grid, `[time, z, y, x]` (x last and fastest), with the
  field's members last where its quantity lists them, as the run saved them: 64 bits stay 64 bits and 32 bits stay 32
  bits. Their rows are the stream's times in the epoch. A missing value is masked (`validity`, 0 and 1), never NaN.
- **`present`** is a static mask `[z, y, x]` of 0 and 1: 1 where the medium is. Where it is 0 the field has no value,
  at any time.
- **The recorder writes** the grid in the view, the present mask as a static array, and the samples as one track of
  kind `field` with each chunk's least and most over the values read, and works out `field_grid@1`. A field may be
  given by a rule in one epoch and on a grid in the next: the stream is then cut where it changes.
- **It writes no level and cuts no brick.** Coarser copies for a picture at a distance, and bricks a browser can fetch
  one at a time, are the packager's (`pack_replay.py`), which states each level as a reduction of its own.
- **A vector field** (`components`) is not designed yet: the recorder refuses it by its name, `field_vector@1`.

**How large a field may be** (the scale round, measured 9 December 2026: `FIELDS.md`, "Built", the scale round). A
run's fields over all the packager's levels, with their present masks, are at most 4 GiB (provisional): the packager
refuses more, before it writes anything. One array of the source is at most 1 GiB, a data file's cap: cut the stream
into segments short enough that each segment's array fits (16 saved rows of 256 by 256 by 256 32-bit values are
1 GiB, so a cut every 15 saved times; at 512 by 512 by 256, 256 MiB a row, a cut every 3), and the recorder writes as
many data files as the run needs. A cut's saved time stands in both segments, and counts twice towards the limit.
Measured at the limit (256 by 256 by 256, 51 saved times in four segments, 3.98 GiB of fields): packed in about 36 minutes of processor time and 2.3 GB at most, checked by the tools' validator in about 26 minutes and 0.6 GB, and by the reader's whole check in about a minute and 0.4 GB. A producer that hands the recorder its run whole holds the run (5.9 GB at the limit). The packager writes a grid's present mask whole in one resource (64 MiB at 512 by 512 by 256), which a page reads and digests at once.

## Bodies that take from a level on a grid

*Needs the tenth row: revision 2.0's step 6, its second half, on the lane's branch, and its recorder: an `Exchange`
among a run's tracks.*

Where bodies take from a field or give to it, the run saves what moved: for each body and each saved row, the cells it
met since the row saved before, and the amount that moved with each. Here two bodies meet the level solved on the grid
of the example above, saved with the medium every half second.

```python
# Two bodies and the level solved on a grid of 4 by 3 by 2 cells of 1 nm (as above), what moved
# saved every half second with the medium. A cell's number is i + 4 (j + 3 k). Each row says what
# moved since the row before; the first covers no time and is masked. Body A takes 0.5 from the
# cell 0 and 0.25 from the cell 1 each row; body B gives 0.25 to the cell 5 each row, and its
# second slot is not used: the amount 0, on a cell of the grid (any one: here 0).
grid = {"shape": [4, 3, 2], "low": [0.0, 0.0, 0.0], "spacing": [1.0, 1.0, 1.0], "values_at": "cell"}
SLOW = TIMES[::2]  # 0, 0.5 and 1 s
k, j, i = np.meshgrid(range(2), range(3), range(4), indexing="ij")
level = rec.Field(
    {"field_id": "level", "label": "The level that is solved", "entity_id": "medium",
     "frame_id": "world",
     "quantity": {"meaning": "The level of the medium, the mean over each cell", "unit": "1",
                  "role": "state"}},
    grid={"g0": grid},
    epochs=[("g0", 0.0, None)],
    stream_id="medium-steps",
    values={"g0": np.array([1.0 + i + 0.5 * j + 0.25 * k + t for t in SLOW])},
    policy={"value": "linear", "max_gap_s": 0.5,
            "basis": "Invented: each cell's level changes at a constant rate between saved times"},
    origin=INVENTED,
)
# [time, body, slot]: a cell's number and what moved with it; the mask is each body's row's.
cell = np.array([[[0, 0], [0, 0]], [[0, 1], [5, 0]], [[0, 1], [5, 0]]], dtype=np.uint32)
amount = np.array([[[0.0, 0.0], [0.0, 0.0]], [[0.5, 0.25], [-0.25, 0.0]],
                   [[0.5, 0.25], [-0.25, 0.0]]])
mask = np.array([[0, 0], [1, 1], [1, 1]], dtype=np.uint8)
uptake = rec.Exchange(
    {"track_id": "uptake", "kind": "exchange", "label": "What the bodies took from the level",
     "field_id": "level", "entity_ids": ["body-a", "body-b"], "stream_id": "medium-steps",
     "amount": {"meaning": "The amount moved between a body and a cell", "unit": "amol",
                "positive": "from_field"},
     "origin": INVENTED},
    cell={"g0": cell},
    amount={"g0": amount},
    validity={"g0": mask},
)
# Where the bodies are [time, body, xyz]: A moves along x over the cells 0 and 1, B rests over
# the cell 5.
where = np.array([[[0.5 + t, 0.5, 0.5], [1.5, 1.5, 0.5]] for t in SLOW])
places = rec.Track(
    {"track_id": "places", "kind": "position", "frame_id": "world",
     "entity_ids": ["body-a", "body-b"], "stream_id": "medium-steps", "origin": INVENTED},
    {"value": where},
    {"value": "linear", "max_gap_s": 0.5, "basis": "Invented: a constant speed between times"},
)
run = rec.Run(
    "taken",
    "taken",
    "Bodies that take from a level on a grid",
    view_of([entity("medium", "The medium", "example.medium", "context"),
             entity("body-a", "Body A", "example.body", "individual"),
             entity("body-b", "Body B", "example.body", "individual")]),
    (rec.Stream("medium-steps", "The medium and the bodies, every half second", SLOW),),
    (uptake, places),
    evidence={"made_by": "The producer guide"},
    fields=(level,),
)
# How it is best first shown: the level seen through, what every body took, the bodies' trails
# with A's standing out, and A's card open.
package(sys.argv[1], "exchange-example", "Bodies that take from a level on a grid",
        "Does a package say what moved between each body and each cell of a grid?", [run],
        presentation={"opening": {"fields": [{"field_id": "level", "drawn": ["volume"]}],
                                  "exchange": {"track_id": "uptake"},
                                  "trails_of": "body-a", "select": "body-a"}})
```

- **An exchange** names its field (given on a grid in the epochs it has rows in: a rule has no cells) and says what
  its amount is: its `meaning`, its `unit`, and which way it is positive, `from_field` or `to_field`, always given.
- **Its arrays** are handed in for each grid epoch, `[time, body, slot]`: `cell`, a cell's number (uint32), and
  `amount`, what moved with it, as the run saved it (64 bits stay 64). A field whose quantity lists members has its
  amounts carry them last, `[time, body, slot, member]`, and its cells none. The mask, `validity`, is each body's row's.
- **What a row's slots hold** (agreed by the lead on 9 December 2026): the number of slots is the track's own, any
  number of 1 or more; a row's slots name every cell the body exchanged with since the row saved before; slots that
  name one cell add, signed; two bodies that name one cell in one row each give their own share, and the cell's total
  is their sum. A slot not used gives the amount exactly 0 and names a cell of the grid (any one), so that
  every cell of every slot is a cell of the grid; a row whose mask is 0 says nothing of that body, whatever its slots
  hold. A run that wants each exchange interval's own bounds saves its exchange on a stream at that interval.
- **The recorder refuses** a segment's first row that is not masked (it covers no time), a cell that is not one of
  the grid's, and an amount read
  and not 0 on a cell where the grid's present mask is 0; it writes each chunk's least and most of the amounts read
  and works out `field_exchange@1`. A body that exchanges at more than one place of its own gives each place as an
  entity (a part of the body), and the exchange names those.
- **How it opens** (the four additions to an opening, approved by the lead on 10 December 2026; `PRESENTATION.md`): a
  field shown first may name how it is drawn, `{"field_id", "drawn"}`, `drawn` among `slice`, `level` and `volume`; an
  opening may name an exchange shown first (`{"track_id"}`, with `entity_id` for one body), the part whose kind's trails
  are drawn (`trails_of`, its own standing out) and the part whose card is open (`select`). The recorder refuses a word
  of `drawn` that is not one of the three, a volume of a field with no epoch on a grid of more than one value along each
  axis, a track that is not an exchange, and a part a run declares with no place in the world for a trail.
- **A population's members** ("Many like bodies, as a population", below) exchange as entities do: the exchange
  gives `population_id` in place of `entity_ids`,
  and its arrays by the pair of a grid epoch's id and its population's epoch's, `{("g0", "e0"): ...}`, one place for
  each of that epoch's members in its table's order. The recorder refuses a mask that reads a member outside its life.

## Many like bodies, as a population

*Needs the seventh row: revision 2.0's step 5, on the lane's branch, and its recorder. Main's recorder, 0.3.0,
refuses a domain of the kind `population`.*

Two thousand bodies that are alike are not two thousand entities and two thousand shapes. They are one population:
one declaration, a table of members for each epoch, and one shape drawn for every member alive. A member is still an
entity, named `<population>:<number>`, and one followed more closely is named so.

```python
# Two thousand like bodies as one population, one declaration and one shape for all of them.
# Body n moves along x from n/2 nm, 2 nm a second, heading +x. Body 3 is born at 0.25 s. Body 7
# divides at 0.5 s into two new bodies, 2000 and 2001, which move apart along y from where it was.
count = 2000
numbers = np.arange(count, dtype=np.uint32)
first = {"numbers": numbers,
         "birth_s": np.where(numbers == 3, 0.25, 0.0), "born": (numbers == 3).astype(np.uint8),
         "death_s": np.where(numbers == 7, 0.5, 0.0), "retired": (numbers == 7).astype(np.uint8)}
# From 0.5 s: every body but 7, and its two daughters, born then with 7 as their parent.
later = np.concatenate([numbers[numbers != 7], [2000, 2001]]).astype(np.uint32)
daughter = later >= 2000
second = {"numbers": later,
          "birth_s": np.where(later == 3, 0.25, np.where(daughter, 0.5, 0.0)),
          "born": ((later == 3) | daughter).astype(np.uint8),
          "parent": np.where(daughter, 7, 0).astype(np.uint32), "has_parent": daughter.astype(np.uint8)}
bodies = rec.Domain(
    {"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies",
     "of": {"type": "example.body", "label": "Body"},
     "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "member_count": count},
                {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "member_count": count + 1}]},
    {"e0": first, "e1": second},  # each epoch's table, by the epoch's id
)


def where(members, times):
    """Each member's place at each time [time, member, xyz], in its table's order."""
    out = np.zeros((len(times), len(members), 3))
    out[:, :, 0] = members[None, :] / 2.0 + 2.0 * times[:, None]
    for number, way in ((2000, 1.0), (2001, -1.0)):
        for k in np.flatnonzero(members == number):  # a daughter, in the epoch that lists it
            out[:, k] = [[4.5, way * 2.0 * (t - 0.5), 0.0] for t in times]
    return out


def heading(members, times):
    """Each member's heading: +x, and a daughter +y or -y."""
    out = np.zeros((len(times), len(members), 3))
    out[:, :, 0] = 1.0
    for number, way in ((2000, 1.0), (2001, -1.0)):
        out[:, np.flatnonzero(members == number)] = [0.0, way, 0.0]
    return out


# Each array comes one for each epoch, by its id, with a row for each of the stream's times in it:
# the epochs meet at 0.5 s, where the stream is cut, and each has its own row there (`same`). The
# recorder masks each member where it is not alive, from its table.
early, late = TIMES[TIMES <= 0.5], TIMES[TIMES >= 0.5]
of = {"population_id": "bodies", "frame_id": "world", "stream_id": "steps", "origin": INVENTED}
tracks = (
    rec.Track({"track_id": "places", "kind": "position", **of},
              {"value": {"e0": where(numbers, early), "e1": where(later, late)}},
              {"value": "linear", **LINEAR}, "same"),
    rec.Track({"track_id": "headings", "kind": "direction", **of},
              {"value": {"e0": heading(numbers, early), "e1": heading(later, late)}},
              {"value": "slerp", **LINEAR}, "same"),
    # One member followed with a quantity of its own, named by its id; masked before its birth.
    rec.Track({"track_id": "pull", "kind": "quantity", "entity_ids": ["bodies:2000"],
               "quantity": {"meaning": "A pull on the body", "unit": "pN", "role": "state"},
               "stream_id": "steps", "origin": INVENTED},
              {"value": (1.0 + TIMES)[:, None]}, {"value": "linear", **LINEAR}),
)
arrows = {"representation_id": "body-arrows", "population_id": "bodies", "frame_id": "world",
          "kind": "heading_glyph", "length": 2.0, "radius": 0.25, "origin": DRAWN,
          "position_track_id": "places", "direction_track_id": "headings"}
run = rec.Run(
    "many",
    "many",
    "Two thousand bodies, one of which divides",
    view_of([entity("all-bodies", "The bodies", "example.bodies", "context")], shapes=[arrows]),
    (rec.Stream("steps", "Every saved step", TIMES, (0.5,)),),  # cut where the epochs meet
    tracks,
    evidence={"made_by": "The producer guide"},
    domains=(bodies,),
)
package(sys.argv[1], "many-bodies-example", "Many like bodies",
        "Do two thousand like bodies play from one table, with their births and a division?", [run])
```

- **A population** is a `Domain` of the kind `population`. Its `entity_id` is the bodies as a whole, an entity of
  the instance kind `context`; `of` says what each member is (a member is shown as the label and its number, "Body
  2000"). It has no frame of its own: each of its tracks names the frame its values are in.
- **Its table**, for each epoch: `numbers`, a uint32 for each member, strictly increasing, a member's number for
  the whole run and never used again; and, as you need them, `birth_s` with `born`, `death_s` with `retired`,
  `parent` with `has_parent`, each pair together. A flag of 0 says the member is there at the run's start, there at
  its end, or has no parent. An epoch lists every member alive at some time in it, and a member in two epochs has
  the same life in both. At most 524,288 members an epoch, for now.
- **A new epoch** where the table changes too much to keep the gone in it: each costs a cut of the stream, so make
  them where many are born or retired, not at every birth.
- **A track of the population** gives `population_id` in place of `entity_ids`, and one array for each epoch, its
  places the table's rows in order. The recorder masks a member outside its life. A mask of your own that gives a
  member a value outside its life is refused.
- **A member is an entity**, named `<population>:<number>`, in canonical decimal (`bodies:2000`, never
  `bodies:02000`), wherever an entity's id goes: a track of its own, a frame of its own driven by its own pose, a
  shape, a relationship, an event. A pose of the population drives no frame.
- **The capabilities** `populations@1`, and `lifetimes@1` where a member is born or retired within the run, are
  worked out.
- **A large sheet and a summary** are the next section's.

## A sheet stated as tables, and a summary

*Needs the eighth row: revision 2.0's step 5, its second half, on the lane's branch, and its recorder.*

A sheet of a few cells declares each cell and each junction in the view, as the fourth example does. A sheet of many
states them as tables: its cells a population that the surface names for its faces, and its junctions a population that
joins the cells, each junction's two ends numbers of cells. A number worked out over the members, such as their mean,
is recorded as a summary.

```python
# A sheet of four square cells, two by two, stated as tables: its cells a population that the
# surface names for its faces, its junctions (walls) a population that joins the cells, and the
# mean of the cells' amounts recorded over them.
corners = [(float(x), float(y), 0.0) for y in range(3) for x in range(3)]  # a 3 by 3 grid
faces = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]  # cell n's corners
surface = rec.Domain(
    {"domain_id": "sheet-surface", "kind": "surface", "entity_id": "sheet", "frame_id": "world",
     "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": 9,
                 "face_count": 4, "face_population": {"domain_id": "cells", "epoch_id": "c0"}}]},
    {"e0": {"face_offsets": np.arange(0, 17, 4, dtype=np.uint32),  # face f is row f of the table
            "face_vertices": np.array(faces, dtype=np.uint32).reshape(-1),
            "vertices": np.array(corners)}},
)
cells = rec.Domain(
    {"domain_id": "cells", "kind": "population", "entity_id": "sheet",
     "of": {"type": "example.cell", "label": "Cell"},
     "epochs": [{"epoch_id": "c0", "start_s": 0.0, "end_s": None, "member_count": 4}]},
    {"c0": {"numbers": np.arange(4, dtype=np.uint32)}},
)
# The four walls across the shared edges, each from one cell to another: 0 to 1 and 2 to 3 along
# x, 0 to 2 and 1 to 3 along y.
walls = rec.Domain(
    {"domain_id": "walls", "kind": "population", "entity_id": "sheet", "joins": "cells",
     "of": {"type": "example.wall", "label": "Wall"},
     "epochs": [{"epoch_id": "w0", "start_s": 0.0, "end_s": None, "member_count": 4}]},
    {"w0": {"numbers": np.arange(4, dtype=np.uint32),
            "from": np.array([0, 2, 0, 1], dtype=np.uint32),
            "to": np.array([1, 3, 2, 3], dtype=np.uint32)}},
)
on = {"stream_id": "steps", "origin": INVENTED}
amount = np.array([[n + t for n in range(4)] for t in TIMES])  # cell n holds n + t
tracks = (
    rec.Track({"track_id": "amounts", "kind": "quantity", "population_id": "cells",
               "quantity": {"meaning": "An amount in each cell", "unit": "amol", "role": "state"},
               **on},
              {"value": {"c0": amount}}, {"value": "linear", **LINEAR}),
    rec.Track({"track_id": "flows", "kind": "quantity", "population_id": "walls",
               "quantity": {"meaning": "The flow through each wall, from its first cell to its second",
                            "unit": "amol/s", "role": "rate", "directed": "from_to"}, **on},
              {"value": {"w0": np.ones((5, 4))}}, {"value": "linear", **LINEAR}),
    # The mean amount, recorded over the cells: a quantity of the sheet, (0 + 1 + 2 + 3) / 4 + t.
    rec.Track({"track_id": "mean-amount", "kind": "quantity", "entity_ids": ["sheet"],
               "quantity": {"meaning": "The cells' mean amount", "unit": "amol", "role": "state",
                            "summary": {"population_id": "cells", "statistic": "mean",
                                        "of_track_id": "amounts"}}, **on},
              {"value": (1.5 + TIMES)[:, None]}, {"value": "linear", **LINEAR}),
)
drawn = {"representation_id": "sheet-faces", "entity_id": "sheet", "frame_id": "world",
         "kind": "surface", "domain_id": "sheet-surface", "origin": DRAWN}
run = rec.Run(
    "tabled",
    "tabled",
    "Four cells stated as tables",
    view_of([entity("sheet", "The sheet", "example.sheet", "context")], shapes=[drawn]),
    (rec.Stream("steps", "Every saved step", TIMES, ()),),
    tracks,
    evidence={"made_by": "The producer guide"},
    domains=(surface, cells, walls),
)
package(sys.argv[1], "sheet-tables-example", "A sheet stated as tables",
        "Do four cells and their walls play from tables, with a mean recorded over the cells?", [run])
```

- **A surface's faces as a population.** An epoch gives `face_population: {domain_id, epoch_id}` in place of
  `face_entity_ids`: face *f* is the member of row *f* of that epoch's table. That epoch has as many members as the
  surface's epoch has faces, its time holds the surface epoch's, and each of its members is alive throughout it.
- **Junctions as a population.** A population that says `joins` is of junctions between members of the population it
  names. Each end of every junction is given one way: a column of members' numbers (`from`, `to`) or one declared
  entity on the domain (`from_entity_id`, `to_entity_id`, such as a bath that every junction of the population ends
  at). Where both ends are columns, a junction's two are different members. Where two cells share no edge, `seam` with
  `has_seam` gives the junction's two places, in the frame of the surface whose faces are the cells, and the population
  states once where those places come from, `seam_origin`, an origin as a track's is (the recorder refuses a seam
  without it). A quantity of the junctions may say how it is signed (`directed`).
- **Small sheets** may still declare each cell and junction in the view, as the fourth example does; one epoch of a
  surface gives its faces' entities one way.
- **A summary** is a quantity of the population's own entity whose `quantity` says what it summarises: a statistic
  (`count`, `sum`, `mean`, `least`, `most`, `quantile` with `q`, `distribution`), the population's quantity it is of
  (all but a count), and, if it is narrower, `where`: a box of a frame or one category of a categorical quantity of
  the population. A distribution's bins are its quantity's members, each giving `low` and `high`, half open, in order.
  The validators hold what a summary says it is, and never work its numbers out again: they are yours to state.
- **The capabilities** `populations@1`, `sheet_geometry@1` and `junctions@1` (where a population joins another) are
  worked out.

## A body drawn by a model, and what models its parts

*Needs the eleventh row: revision 2.0's step 8, on the lane's branch, and its recorder.*

A run may say that one of its bodies can be drawn with a viewer's model of a kind of body, and bind its own frames
and tracks to that model's ports: which frame the body's pose moves, which declared shape the model stands in place
of, which turning parts it has, and which quantity is shown where. It may also say what models a part: the pieces of
code that compute it, the numbers they ran with, and what a component reads and what it sets. Here a rod with two
turning parts, one at each end.

```python
# A rod that moves along x with a turning part at each end, drawn by a viewer's model of a
# rod-shaped bacterium, and what models the parts.
S = float(np.sqrt(0.5))
STILL = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
place = np.stack([8.0 * TIMES, 0.0 * TIMES, 0.0 * TIMES], axis=-1)[:, None, :]
turn = np.tile([0.0, 0.0, 0.0, 1.0], (5, 1, 1))
parts = ["part-0", "part-1"]
# Each part's mount on the rod: at its rear end and at its front, the turn taking +z onto the
# way out of the rod. The model states where each part stands, so the mounts are not drawn.
mounts = [([-7.0, 0.0, 0.0], [0.0, -S, 0.0, S]), ([7.0, 0.0, 0.0], [0.0, S, 0.0, S])]
frames = [{"frame_id": "rod-frame", "parent_frame_id": "world", "pose_track_id": "rod-pose",
           "origin": INVENTED}]
for part, (at, way) in zip(parts, mounts):
    hung = {"track_id": f"{part}-angle", "axis_in_mount": [0.0, 0.0, 1.0],
            "mount": {"position": at, "orientation": way}, "rest": STILL}
    frames.append({"frame_id": f"{part}-frame", "parent_frame_id": "rod-frame",
                   "phase_attachment": hung, "origin": INVENTED})
shapes = [{"representation_id": "rod-shape", "entity_id": "rod", "frame_id": "rod-frame",
           "kind": "capsule", "axis": [1.0, 0.0, 0.0], "length": 10.0, "radius": 2.0,
           "origin": DRAWN}]
entities = [entity("rod", "The rod", "example.rod", frame_id="rod-frame")]
entities += [entity(p, f"Turning part {k}", "example.turning_part", frame_id=f"{p}-frame")
             for k, p in enumerate(parts)]

# The model: a kind of the contract's registry, the rod's frame and shape, each turning part
# with its role, the way it leaves the rod along its axis, where its foot stands (`mount`: on
# its declared mount; `placed`: where the run does not record it) and its state; and which
# quantity is shown at which place. A model is always an illustration. `taxon` may name the
# organism whose sizes the picture takes, as an NCBI Taxonomy identifier (a whole number).
model = {
    "body_model_id": "rod-model", "entity_id": "rod", "kind": "rod_bacterium",
    "origin": {"kind": "illustrative", "says": "The rod drawn as a rod-shaped bacterium."},
    "ports": {
        "pose": {"frame_id": "rod-frame"},
        "shape": {"representation_id": "rod-shape", "stands_for": "cell_membrane"},
        "turning": [{"entity_id": p, "frame_id": f"{p}-frame", "role": "flagellum",
                     "leaves": "+axis", "foot": "mount", "state_track_id": "turning-way"}
                    for p in parts],
        "places": [{"track_id": "level", "place": "cytoplasm", "display": "level"},
                   {"track_id": "turning-way", "place": "filament", "display": "tint"},
                   {"track_id": "part-speed", "place": "motor", "display": "beads"}],
    },
}

# What models the parts: the pieces of code that compute them, each by its id and its role
# (never a link), the numbers they ran with and where each comes from, a short name, and what
# the component reads and what it sets.
DRAG = 0.25
turning = rec.physical_approximation(
    "parts-turning", {"entities": parts},
    "Each part turns at a set speed against a linear drag, the way its state says.",
    label="The turning parts",
    pieces=[("example.model.turning_parts@1", "model"), ("example.law.linearDrag@2", "law")],
    parameters=[("drag", DRAG, "Invented: the run's own setting, as its parameters give it")],
    reads={"tracks": ["turning-way"]},
    sets={"tracks": ["part-0-angle", "part-1-angle", "part-speed"]},
    model="A stated rule, not a solved model",
)
detail = {
    "physical_approximation": [
        rec.physical_approximation("invented", "run", "Invented numbers: no model ran."), turning],
    "recording_reduction": [],
    "rendering_representation": [],
}
view = view_of(entities, frames=frames, shapes=shapes, detail=detail, body_models=[model])

speed = np.array([[2.0, 4.0]]) * np.pi * np.ones((5, 1))  # rad/s, [time, entity]
moving = {"stream_id": "motion", "origin": INVENTED}
both = {"entity_ids": parts, **moving}
ways = {"0": "counter-clockwise", "1": "clockwise"}  # a word for each number
tracks = [
    rec.Track(
        {"track_id": "rod-pose", "kind": "rigid_pose", "label": "The rod's pose", **moving,
         "entity_ids": ["rod"], "frame_ids": ["rod-frame"], "parent_frame_id": "world"},
        {"position": place, "orientation": turn},
        {"position": "linear", "orientation": "slerp", **LINEAR},
    ),
    rec.Track(
        {"track_id": "level", "kind": "quantity", "label": "The level inside the rod",
         "quantity": {"meaning": "A level inside the rod", "unit": "uM", "role": "state"},
         "entity_ids": ["rod"], **moving},
        {"value": (1.0 + TIMES)[:, None]},
        {"value": "linear", **LINEAR},
    ),
    rec.Track(
        {"track_id": "part-speed", "kind": "quantity", "label": "Each part's speed",
         "quantity": {"meaning": "How fast a part turns", "unit": "rad/s", "role": "rate",
                      "sign": "Positive counter-clockwise, seen from where its axis points"},
         **both},
        {"value": speed},
        {"value": "hold", "basis": "Constant from one step to the next"},
    ),
    rec.Track(
        {"track_id": "turning-way", "kind": "quantity", "label": "The way each part turns",
         "quantity": {"meaning": "Which way a part turns", "unit": "1", "role": "categorical",
                      "categories": ways},
         **both},
        {"value": np.zeros((5, 2), dtype=np.uint8)},
        {"value": "hold", "basis": "Constant from one step to the next"},
    ),
]
for k, part in enumerate(parts):
    tracks.append(rec.Track(
        {"track_id": f"{part}-angle", "kind": "phase", "label": f"Angle of part {k}",
         "entity_ids": [part], "unit": "rad", "unwrapped": True,
         "zero_definition": "The part's angle at the run's first saved time", **moving},
        {"value": (speed[:, k] * TIMES)[:, None]},
        {"value": "phase_linear", **LINEAR},
    ))
run = rec.Run("swimming", "swimming", "A rod and its two parts", view,
              (rec.Stream("motion", "Every saved step", TIMES),), tuple(tracks),
              evidence={"made_by": "The producer guide"}, parameters={"drag": DRAG})
package(sys.argv[1], "rod-model-example", "A rod drawn by a model",
        "Which parts of the picture are the run's?", [run],
        parameters=[{"parameter_id": "drag", "label": "Drag on a part", "unit": "pN nm s/rad"}])
```

- **A body model** names a kind of the contract's registry (`rod_bacterium` is the first) and binds the run's own
  frames and tracks to its ports. It is an illustration, always: the rod's declared capsule stays, and a viewer with
  no model of the kind draws that. Where a viewer draws the model it says which sizes are the run's, marks each part
  the run did not record as an illustration, and answers a press on a part it draws with the entity its port binds.
- **`foot`** is `mount` where the run states where a part stands, as here, and `placed` where its mounts are drawn
  for the picture: a mount whose frame is an illustration cannot be stood on.
- **A place takes the quantities its display can show:** a level in the cytoplasm, a state or a level as a tint on
  the filaments, a signed rate as beads at the motors. The contract's "Body models" has the registry's table
  (`visualizer/schema/SPATIAL_REPLAY.md`), and `BODY_MODELS.md` the reasons.
- **What models a part** names its pieces by id and role (`model`, `kind`, `law` or `operator`), never by a link:
  a viewer looks each up in its own library, and no validator does. Each number it ran with is a parameter the
  package declares; where the run gives it too, the two are equal, and of one kind (`true` is not 1). `reads` names
  the run's own tracks and fields, and `sets` its tracks and kinds of event. An example names no piece under
  `cells.`.
- **The capability** `body_model@1` is worked out. What models a part needs none.

## Many bodies in a medium, in one run: the steps

*Needs the ninth to twelfth rows: a field on a grid, an exchange, body models and the hints.*

The fixture `bodies-in-medium` (`visualizer/tools/make_replay_fixtures.py`, `bodies_in_medium`) is one run of 32
bodies in one shared medium, in invented numbers: each body moves, turns five parts, sets its drive, and takes from
the medium, whose level falls where it is taken. It opens at 1 s, from above, on the first body. A producer's own run
of that kind is recorded in these steps, each shown by the section named.

1. **Streams at their own rates.** One stream for the bodies (every 1/16 s), one for the medium (every 1/4 s) and
   one for the drives' settings (at each change). A track names its stream. "A first package: a turning part" shows
   a stream, and "The choices that are yours" where one is cut.
2. **Entities, and their parts.** The medium is one entity of kind `context`; each body an `individual` with a
   frame of its own; each turning part an entity whose frame hangs from its body's by a phase
   (`phase_attachment`), at the part's mount. The view's `relationships` say which body each part is `part_of`.
   "What every package states" shows entities, "A first package: a turning part" a frame hung by a phase, and "A body
   drawn by a model, and what models its parts" parts at their mounts on a moving body.
3. **One track of each kind for all the bodies.** One pose track moves every body's frame; one quantity track holds
   what each body has; one categorical track holds each drive's setting, and one each part's state; each part's
   angle is a phase track of its own. "A body that moves, and a heading" shows a pose, and "Tracks on entities" a
   quantity of several entities.
4. **A body model for each body.** Each names the kind `rod_bacterium`, binds the body's frame, its declared capsule
   and its five parts, and shows the level it met on its envelope and its parts' state on their filaments. A
   `taxon` is given only where the picture takes an organism's sizes; the fixture names none. "A body drawn by a
   model, and what models its parts".
5. **The medium as a field on a grid.** The level the run solved, saved on the medium's stream, one value a cell, as
   the run saved it. "A level of a medium, solved on a grid".
6. **What each body met.** A quantity track of every body's level at its place, `sampled_from` the field: the
   run's own samples, never worked out again. "A level of a medium, given by a rule" shows `sampled_from`; it is
   written the same way of a field given on a grid.
7. **What each body took: an exchange.** For each body and row, the cells it took from since the row before and the
   amount with each, on the bodies' stream; the first row masked. "Bodies that take from a level on a grid".
8. **Events.** Each change of drive is an exact event of the producer's own kind, naming every body that changes
   then, and breaking the setting's and the parts' state's tracks there. "A first package: a turning part" shows an
   exact event at a change.
9. **What models each part.** A physical approximation for each component: how the bodies move, how a body answers
   the level it met, how the parts turn, and what the bodies take, each with its pieces, its numbers as it ran, a
   short name, and what it reads and sets. "A body drawn by a model, and what models its parts".
10. **The hint.** How the run is best first shown: the time, a camera preset from above, the body kept in the
    middle, what colours the bodies, the field shown and how (its level seen through as a volume), what every body
    took (the exchange), every body's trail with the first body's standing out, the first body's card open, and two
    charts of the first body. "A first package: a turning part" shows a document of hints, passed to the shared part's
    `presentation=`, and "Bodies that take from a level on a grid" the four additions to an opening.
11. **Record, check, pack and play** as "Record it, check it, pack it, play it" says. The recorder works out the
    capabilities a run needs where its view gives none. The fixture's run requires `raw_binary@1`, `rigid_pose@1`,
    `phase_attachment@1`, `entity_quantity@1`, `events@1`, `field_grid@1`, `field_exchange@1` and `body_model@1`.

Thousands of like bodies may be given as a population instead ("Many like bodies, as a population"). The fixture
states its 32 bodies as entities, each with a body model of its own.

## When the recorder refuses

Two errors, and neither leaves anything behind.

**`RecordingRefused`** comes before anything is written: a declaration or an array the recorder cannot write as
given. Its words name the track and what was wanted:

```text
the stream 'mechanics''s times are one axis of float64 numbers
the cut at 0.4 is not one of the stream's own times: one boundary is one float64 number
the value of the track 'angle': float32 [5, 1] handed in, and float64 [5, 1] wanted, never converted
the array 'particle-heading-value-s0' holds a value that is not finite
moving-body is there already: nothing is written over
the view of 'joined' gives ['camera_presets']: the recorder writes them, or the contract has no such section
the domain 'filament-curve' gives flat, which revision 1.7 of the contract does not have and its reader
would pass over in silence: it is not written
```

**`PackageInvalid`** comes after: the package was written beside its destination and the validator refused it.
The error holds every problem, each with a code and a sentence that names the file and the field, and the
half-made package is removed:

```text
[machine.path] runs/moving/evidence.json holds a path of a machine at made_by.
[unit.norm] runs/moving/view.json: the array 'particle-heading-value-s0' of the track 'particle-heading' holds
at row 0 for 'particle' a direction of norm 2.0, further from 1 than 1e-09.
```

## Before you hand a package on

- Every time is the 64-bit number the run saved, in seconds.
- Each stream is cut wherever something on it jumps, and each track that jumps there says `after` or `before`.
- No missing value is filled in. Each has a 0 in its mask, and a finite number under it, never NaN.
- Every track, frame, shape and event states its origin, and nothing drawn for the picture is called simulated.
- `unavailable` says what a reader will look for and not find.
- `provenance` and `evidence` name your model, its revision and its parameters, with no path.
- `visibility` and `licence` are stated, and `source` says whose code ran.
- The package plays: you packed it, opened it, and looked at it at a cut and at a missing value.

## Where to read more

| For | Read |
| --- | --- |
| Every field, and what the validators hold of it | `visualizer/schema/SPATIAL_REPLAY.md` |
| Why the contract is as it is | `SPECIFICATION.md`, sections 5 to 12 |
| What a producer is asked to capture | `SPECIFICATION.md`, section 17 |
| A real run of the engine, recorded | `validation/spatial_replay/m0_rotor.py` on main |
| The recorder's own account of itself | The head of `src/cells/records/spatial_replay.py` |
| Fixtures of every kind the contract has, with invented numbers | `visualizer/tools/make_replay_fixtures.py` |
| Surfaces, members and junctions: how they came to be as they are | `SURFACES.md` |
| More shapes: the same, and why camera presets left the run's view | `SHAPES.md` |
| How a package is first shown: the document of hints, with its camera presets | `PRESENTATION.md` |
| Parameters, and how a package's runs relate | `COMPARISONS.md` |
| A field, by a rule or on a grid, an exchange, and the scale round | `FIELDS.md` |
| Many like bodies, a large sheet and summaries | `POPULATIONS.md` |
| What revision 2.0 holds, step by step | `NEXT_REVISION.md` |
| Body models, and what models a part: the same, with the registry of kinds | `BODY_MODELS.md`, `MODELLED_PARTS.md` |
