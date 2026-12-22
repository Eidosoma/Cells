"""The spatial replay recorder and the contract's validator (src/cells/records/spatial_replay*.py).

Host only: no world runs and no JAX is imported here (Milestone 0's run is held by
test_spatial_replay_m0.py). The package below is a toy with invented numbers, and says so. Each
claim is tested once, with a planted error it must catch (D187):
1. The cutting, against rows and masks written down by hand for a track continuous at a cut
   (`same`), one whose saved row is the later segment's first (`after`) and one whose saved row
   is the earlier segment's last (`before`), read back from the package's own bytes. Planted:
   the `after` track recorded as `before`, which the validator passes and the rows tell apart.
2. Refusals before anything is written: a cut off the stream's times (one ulp away), a cut at
   its first time, a 32-bit array where the contract asks 64 bits (never converted), an array of
   the wrong shape, a destination that is there, another recording's folder beside it, a
   visibility left unsaid (it has no default, so a private run is never published by it); on a
   curve, its points fewer or more than their epoch's count, a curve that does not state its
   at_boundary at a change of epoch (each side gives its own row there, so there is no default),
   and a stream not cut where an epoch of the curve's domain starts; and by name, what revision
   1.7 does not have: a domain of another kind, a quantity on anything but entities, a curve's
   points or a surface's faces or vertices, a view section the contract has not, and a curve said
   to be flat (a surface may say it). On what revision 1.7 added: a quantity on faces whose
   domain the run lacks, a surface's static vertices fewer than their epoch's count, and a member
   count that does not fit (claim 11).
3. Nothing is left behind when finalization fails: a path of a machine in the evidence is
   refused by the validator, and the package, its building folder and the folders made above it
   are gone, while a file that was there stays.
4. A snapshot is named by identity (git_revision, clean, patch_sha256, snapshot_manifest_sha256,
   snapshot_name) and never by its host path; a checkout says in words that it used none.
   Planted: an identity that carries `repository`, and one that calls a dirty patch clean. A
   producer that ran no Cells engine states its own source (producer_source), written as it is
   stated, in its order, in the manifest and the evidence, with no words of development, and the
   checkout's words, written here by hand, are the engine's, unchanged. Planted, each refused
   with nothing written: a path of a machine as a revision and in the words of a statement built
   by hand, a clean run with a patch, a clean that is not true or false, and a statement of none
   of the three forms.
5. The same input gives the same bytes; the validator passes what the recorder wrote and refuses
   a planted breach of it (one byte of its data). The recorder's version, 0.4.0, is one
   word of provenance in the manifest and the evidence and nowhere else: the toy, on entities
   alone, written with 0.3.0 in its place differs from it in that word only.
6. The recorder imports no model, kind, operator, registry or execution code and no JAX, and the
   validator, its table and its NPY reader the standard library alone: by an AST scan of full
   module names (planted: `import jax`, `from cells.models import x`, `from cells.records import
   io`), and in a fresh `python -I` process, where the validator loads neither NumPy nor JAX.
7. A curve over two epochs (three points, then four), with its material coordinates, material
   frames and a value at each point: each entry names its segment's epoch, every array over the
   points lists that epoch's ids, the coordinates are static, one for each entry, and at the
   change of epoch each side's row is masked or kept as its `at_boundary` says (`after`, `same`,
   `before`), against rows written down by hand and read back from the package's own bytes, with
   the capabilities its run requires; and cut again inside its second epoch, with the producer's
   own mask on the value (a point missing at the last time), two segments from one epoch's array,
   each with its own coordinates and its masks, each array handed in without the row at the
   change that its `after` or `before` masks, which the recorder writes as it writes every masked
   row (0, and the identity for a material frame).

What revision 1.7 of the contract added, which the recorder writes since 0.3.0:
8. A shape the producer declares passes through as declared: a cylinder with shape_forms@1 is
   written and passes. Planted: the same package without the capability, which is refused.
9. A sheet of cells whose faces are entities, one dividing, its vertices static and the sheet
   said to be flat: each epoch's static arrays one chunk of the validator's dtype and axes, as
   written down by hand; and a body that moves, its vertices a track over two epochs, with a value
   on its faces and one on its vertices in its second epoch only, their face and vertex axes not
   mapped. Planted: a face of two vertices, which the validator refuses, leaving nothing behind.
10. Each run's capabilities, worked out where its view gives none, are the ones written down by
   hand: from a curve's, its frames' and a surface's kinds, from where a quantity lies, from a
   domain alone, a shape's form and see_through, lives and an event; the manifest's, those every
   run requires.
11. A quantity with members (quantity_members@1) is written [rows, entity, member], its member
   axis not mapped, read back by hand, and so on a surface's faces epoch by epoch; junctions
   (junctions@1) pass as declared, their relationships, a quantity signed from_to and a segment;
   each capability is worked out from each of the four that need one alone (members, the
   relationships, the sign, the segment) and from none of them, and a member count that does not
   fit is refused with nothing written (a row of claim 2).

What revision 2.0's step 2 adds (COMPARISONS.md), written since 0.4.0:
12. A package's parameters and its comparisons are written as given: with no comparison stated,
   both lists are written and each run gives its parameters (an empty object where it gives none);
   two repeats with their numbers and a third case, with a sweep over a declared parameter,
   written as given. Planted: the third case at the first's value, which gives the sweep one point
   twice, refused with nothing written. Four rows of claim 2 refuse what a validator would refuse:
   an undeclared parameter, a replicate that is true, a comparison of a case no run has, and a
   sweep over a parameter a run gives words for.

What revision 2.0's step 3 adds (FIELDS.md), written since 0.4.0:
13. A field given by a rule is written as given, its epochs in order, each with its rule, the run
   requiring field_rule@1, and a quantity sampled_from it passes as declared (its row at a change
   of the rule masked as its at_boundary says); a run with no field writes the section, empty. The
   engine's one evaluation of a rule (field_value) gives, as bits, the values written down by hand:
   what a body met on its path, the limit from the left at the change, a step's sum of -0.0 above
   its plane and the smallest number below 0 below it, a gradient's terms added strictly from the
   left, a uniform -0.0, a box's face in it and one step past it out, and an epoch's first instant
   and end on both sides. Five rows of claim 2 refuse, with nothing written: an epoch that gives
   both a rule and a grid (a grid refused by name until step 6) and a time of 32 bits; and what a
   validator would refuse, a rule's number that is not finite, a box whose low is not below its
   high, and a quantity sampled_from a field the run has not. Revision 2.0, step 6: a field given
   on a grid is written with its samples as given (one test), and six rows of claim 2 refuse a
   grid of the wrong form, a vector field, a present mask that is not the grid's, values of 16
   bits, a mask that is not 0 and 1, and samples on a segment across the change of epochs.

What revision 2.0's step 4 adds (FIELDS.md, "Storage"; POPULATIONS.md, answer 12), written since
0.4.0:
14. Each chunk of an array a scale is read from gives the least and the most of its values read,
   written down by hand: the toy's speed, level and setting, each segment's own, a masked row left
   out; with members, one pair over the whole chunk; no other array gives either, and no array maps
   an entity axis. Planted, each refused by the validator (chunk.range): a least one step of a
   64-bit number above the true one, and a least and a most on a mask. A row of claim 2 refuses a
   value that is not finite, with nothing written.

What revision 2.0's step 5 adds (POPULATIONS.md), written since 0.4.0:
15. A population is one declaration, its tables as handed in and named by the recorder, and one
   shape for every member; each of its tracks one array for each epoch, each entry naming its
   epoch, masked where a member is not alive, read from its table (a segment's last row before a
   cut on the side before), against masks written down by hand; a followed member's own track
   masked until its birth; populations@1 and lifetimes@1 worked out. Planted: a mask of the
   producer's that gives a member a value before its birth, refused with nothing written. Rows of
   claim 2 refuse what a validator would refuse: a number used twice in a table, a member its own
   parent, an epoch of more members than the limit, a pose of a population that gives frames; a
   junction's end given no way, both its ends at one member, an end no number of the population
   it joins, a surface's epoch of more faces than its population's members, and one that names
   its faces both ways; a summary with no statistic, of no quantity, or whose bins overlap. Three
   summaries are written as given (a count in a box, a mean, a distribution). A large sheet
   (revision 2.0, step 5, its second half) is written through its populations: a surface's epochs
   naming the
   cells' population for their faces, a population of junctions joining it by its columns, and
   junctions@1 worked out.

Its reason: the recorder's and the moved validator's claims, held without a run (FOR_THE_LEAD.md,
questions 2 and 9, Open 7). Its seconds: 2.88 s cold on one CPU under
``scripts/test_tiers.py measure`` (pytest 2.02 s; 10 passed, JAX compilation cache disabled),
placed in tier 1: the lead's measure, at landing, of the ten tests that landed with Milestone 0.
The tests of what revision 1.7 added (claims 8 to 11, with their rows) take 0.02 to 0.03 s each
and a row under 0.005 s, and none compiles or runs a world: the whole file, 26 tests, 2.3 s by
pytest's own count on a shared, loaded machine (7 December 2026). Claim 12 and its four rows add
five ids, 0.03 s for the test and under 0.005 s a row, and none compiles or runs a world: the
whole file, 31 tests, 1.1 s by pytest's own count (8 December 2026). Claim 13 and its five rows
add six ids, the test and each row under 0.01 s, and none compiles or runs a world: the whole
file, 37 tests (9 December 2026). Claim 14 and its row add two ids, the test 0.03 s and the row
under 0.01 s, and neither compiles or runs a world: the whole file, 39 tests, 1.2 s by pytest's own
count (9 December 2026). Claim 15 and its six rows add seven ids, the test 0.02 s and each row
under 0.01 s, and none compiles or runs a world: the whole file, 46 tests (9 December 2026).
The four additions to an opening (approved by the lead on 10 December 2026) add nine ids: a test
of their writing (0.03 s), and twelve rows of refusal in place of the four that refused them as
fields the document does not name (each under 0.005 s); none compiles or runs a world
(10 December 2026). Claim 16 (continuum replay v2 @3 / 0.4.0 pure-host exporter, conservation,
hints, and B1-B5 regressions) adds four ids (< 0.9 s total cold 1-core, 0 JAX imports/compilations;
12 December 2026).
"""

import ast
import hashlib
import json
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from cells.records import continuum_replay as crep
from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V

ROOT = Path(__file__).resolve().parents[2]
CREATED = "2026-12-01T00:00:00Z"
EXAMPLE = {"says": C.EXAMPLE_SAYS, "made_by": "tests/unit/test_spatial_replay_recorder.py"}
INVENTED = {"kind": "simulated", "says": "Invented numbers, as a model's output would be."}
SET = {"kind": "prescribed", "says": "Invented numbers, as a schedule would be."}

# The toy's one stream: five samples a quarter second apart, cut at 0.5 s (row 2).
TIMES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
ANGLE = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])  # continuous: `same`
SPEED = np.array([[4.0, 8.0], [4.0, 8.0], [-2.0, -4.0], [-2.0, -4.0], [-2.0, -4.0]])  # `after`
LEVEL = np.array([[1.0], [1.0], [1.0], [5.0], [5.0]])  # `before`


def toy(*, speed_at="after", evidence=None, angle=ANGLE, cut_at=0.5):
    """The toy run: a phase, a jumping speed on two entities, a level, and a held setting."""
    ids = ["e0", "e1"]
    held = {"value": "hold", "basis": "Invented: constant between the cut and the ends"}
    linear = {"value": "phase_linear", "max_gap_s": 0.25, "basis": "Invented: constant rate"}

    def quantity(track_id, entity_ids, role, stream_id="mech"):
        meaning = {"meaning": f"The toy's {track_id}", "unit": "1/s", "role": role}
        return {
            "track_id": track_id,
            "kind": "quantity",
            "entity_ids": entity_ids,
            "stream_id": stream_id,
            "quantity": meaning,
            "origin": INVENTED if stream_id == "mech" else SET,
        }

    tracks = (
        rec.Track(
            {
                "track_id": "angle",
                "kind": "phase",
                "entity_ids": ["e0"],
                "unit": "rad",
                "unwrapped": True,
                "stream_id": "mech",
                "zero_definition": "The toy's angle at its first sample",
                "origin": INVENTED,
            },
            {"value": angle},
            linear,
        ),
        rec.Track(quantity("speed", ids, "rate"), {"value": SPEED}, held, speed_at),
        rec.Track(quantity("level", ["e0"], "state"), {"value": LEVEL}, held, "before"),
        rec.Track(
            quantity("setting", ["e0"], "state", "set"), {"value": SPEED[[0, 2, 4], :1]}, held
        ),
    )
    breaks = [{"track_id": "speed", "continuous": False}, {"track_id": "angle", "continuous": True}]
    event = {
        "event_id": "cut",
        "kind": "example.setting_changed",
        "timing": {"kind": "exact", "time_s": TIMES[2], "sequence": 0},
        "entity_ids": ["e0"],
        "origin": SET,
        "state_change": {"control": "setting", "from": 4.0, "to": -2.0},
        "continuity": breaks,
    }
    entity = {"label": "A toy", "type": "example.toy", "instance_kind": "individual"}
    always = {"birth_s": None, "death_s": None}
    view = {
        "time": {"origin": "The toy's first sample", "start_s": 0.0, "end_s": 1.0},
        "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": 1.0}]},
        "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": "xyzw"},
        "frames": [],
        "entities": [{"id": name, **entity, "lifetime": always} for name in ids],
        "relationships": [],
        "representations": [],
        "unavailable": [],
        "detail": {
            "physical_approximation": [
                {"id": "invented", "applies_to": "run", "says": "Invented numbers: no model."}
            ],
            "recording_reduction": [],
            "rendering_representation": [],
        },
    }
    streams = (
        rec.Stream("mech", "The toy, every sample", TIMES, (cut_at,)),
        rec.Stream("set", "The toy's setting", TIMES[[0, 2, 4]]),
    )
    return rec.Run(
        "toy",
        "toy",
        "A toy",
        view,
        streams,
        tracks,
        (event,),
        evidence or {"made_by": "a test"},
        {"cut_s": 0.5},
    )


def modelled(**fields):
    """The toy with a physical approximation that names its pieces, its numbers as it ran and what
    it reads and sets (revision 2.0, step 8; MODELLED_PARTS.md), as `fields` change it."""
    run = toy()
    given = {
        "pieces": [("example.model.toyRule@1", "model")],
        "parameters": [("cut_s", 0.5, "Invented: the toy's own cut")],
        "label": "The toy's rule",
        "reads": {"tracks": ["setting"]},
        "sets": {"tracks": ["speed"], "event_kinds": ["example.setting_changed"]},
    }
    given.update(fields)
    says = "Invented: the speed follows the setting."
    entry = rec.physical_approximation("toy-rule", {"tracks": ["speed"]}, says, **given)
    detail = dict(run.view["detail"])
    detail["physical_approximation"] = [*detail["physical_approximation"], entry]
    return replace(run, view={**run.view, "detail": detail})


def with_model(**model):
    """The toy with a body model of e0 (revision 2.0, step 8; BODY_MODELS.md), as `model` gives
    it."""
    run = toy()
    entry = {"body_model_id": "toy-model", "entity_id": "e0", "kind": "rod_bacterium"}
    entry |= {"origin": {"kind": "illustrative", "says": "Drawn for context."}, "ports": {}}
    return replace(run, view={**run.view, "body_models": [entry | model]})


# ------------------------------------------------------------------ runs on domains (7, 9, 10)

DRAWN = {"kind": "illustrative", "says": "Drawn for context: no state is behind it."}
LINEAR = {"max_gap_s": 0.25, "basis": "Invented: a constant rate between samples"}
E0, E1 = TIMES[:3], TIMES[2:]  # The rows of an epoch until 0.5 s (its end included), and from it.
CELLS = ["c0", "c1", "c2", "c3"]


def u32(*values):
    return np.array(values, dtype=np.uint32)


def on(track_id, kind, values, policy, at=None, **fields):
    """A track of invented numbers on the stream `shape` (`at`: its at_boundary, None not given)."""
    fields = {
        "track_id": track_id,
        "kind": kind,
        "stream_id": "shape",
        "origin": INVENTED,
        **fields,
    }
    return rec.Track(fields, values, policy, at)


def on_domains(run_id, entities, domains, tracks, *, cuts=(0.5,), events=(), **sections):
    """A run on domains: the toy's view with its own `entities` ((id, type, birth, death)) and
    `sections`, and one stream, `shape`, of the toy's five times cut at `cuts`."""
    view = {
        **toy().view,
        "entities": [
            {
                "id": name,
                "label": f"Invented {name}",
                "type": kind,
                "instance_kind": "individual",
                "lifetime": {"birth_s": birth, "death_s": death},
            }
            for name, kind, birth, death in entities
        ],
        **sections,
    }
    streams = (rec.Stream("shape", "Every sample", TIMES, cuts),)
    evidence = {"made_by": "a test"}
    return rec.Run(run_id, run_id, run_id, view, streams, tracks, events, evidence, None, domains)


def filament(
    *,
    cuts=(0.5,),
    points_in_e1=4,
    masked=False,
    line_at="after",
    frames_at="same",
    value_at="before",
    short=False,
):
    """A filament of three points, a0 to a2, until 0.5 s (epoch e0), and of four, b0 to b3, from it
    (e1). Point i of e0 is at (i, t, 0), 1 nm from the next along it; point j of e1 at (j/2, 0, t),
    0.5 nm from the next. Its material frames are a half turn about x in e0 and about z in e1, and
    its value at each point is i + 10t in e0 and j + 10t in e1. Each epoch gives a row at 0.5 s:
    by default the centerline's saved row is e1's (`after`), the material frames hold both
    (`same`), and the value's saved row is e0's (`before`). `masked`: the producer's own mask on
    the value, b2 missing at 1 s. `short`: each array handed in without the row at 0.5 s that its
    `at_boundary` masks."""
    i, j = np.arange(3.0), np.arange(points_in_e1) / 2.0
    zero0, zero1 = np.zeros((3, 3)), np.zeros((3, points_in_e1))

    def without(arrays, at):
        """`arrays` by epoch, without the row at 0.5 s that `at` masks, where they are `short`."""
        if not short or at == "same":
            return arrays
        return (
            {**arrays, "e0": arrays["e0"][:-1]}
            if at == "after"
            else {**arrays, "e1": arrays["e1"][1:]}
        )

    line = {
        "e0": np.stack([i + zero0, E0[:, None] + zero0, zero0], axis=-1),
        "e1": np.stack([j + zero1, zero1, E1[:, None] + zero1], axis=-1),
    }
    material = {"e0": np.arange(3.0), "e1": np.arange(4) / 2.0}
    frames = {
        "e0": np.tile([1.0, 0.0, 0.0, 0.0], (3, 3, 1)),
        "e1": np.tile([0.0, 0.0, 1.0, 0.0], (3, points_in_e1, 1)),
    }
    value = {
        "e0": np.arange(3.0) + 10.0 * E0[:, None],
        "e1": np.arange(points_in_e1) + 10.0 * E1[:, None],
    }
    line, frames, value = (
        without(line, line_at),
        without(frames, frames_at),
        without(value, value_at),
    )
    domain = rec.Domain(
        {
            "domain_id": "f0-domain",
            "kind": "material_curve",
            "entity_id": "f0",
            "frame_id": "world",
            "epochs": [
                {"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "point_count": 3},
                {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "point_count": 4},
            ],
        },
        ids={"e0": {"point": ["a0", "a1", "a2"]}, "e1": {"point": ["b0", "b1", "b2", "b3"]}},
    )
    follows = {"entity_ids": ["f0"], "curve_track_id": "f0-line"}
    meaning = {"meaning": "An invented value at each point", "unit": "pN", "role": "state"}
    missing = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 1]], dtype=np.uint8)  # b2 at 1 s
    missing = missing[1:] if short and value_at == "before" else missing  # As the value's e1.
    tracks = (
        on(
            "f0-line",
            "curve",
            {"points": line, "material": material},
            {"points": "linear", **LINEAR},
            line_at,
            entity_ids=["f0"],
            domain_id="f0-domain",
            material={"coordinate": "reference_arc_length", "unit": "nm"},
        ),
        on(
            "f0-frames",
            "material_frames",
            {"orientation": frames},
            {"orientation": "hold"},
            frames_at,
            **follows,
        ),
        on(
            "f0-tension",
            "quantity",
            {"value": value, "validity": {"e1": missing}} if masked else {"value": value},
            {"value": "linear", **LINEAR},
            value_at,
            association="material_point",
            quantity=meaning,
            **follows,
        ),
    )
    shape = {"entity_id": "f0", "frame_id": "world", "curve_track_id": "f0-line"}
    shapes = [
        {"representation_id": "f0-drawn", "kind": "polyline", **shape, "origin": INVENTED},
        {"representation_id": "f0-tube", "kind": "tube", **shape, "radius": 0.25, "origin": DRAWN},
    ]
    entities = [("f0", "example.filament", None, None)]
    return on_domains("filament", entities, (domain,), tracks, cuts=cuts, representations=shapes)


def amended(run, *, track=None, domain=None, **view):
    """`run` with `view`'s sections given, `track` (an index and its new fields) or its one
    domain's fields changed: a planted declaration revision 1.7 does not have, or one it has."""
    tracks, domains = run.tracks, run.domains
    if track is not None:
        k, fields = track
        tracks = tuple(
            replace(t, fields={**t.fields, **fields}) if n == k else t for n, t in enumerate(tracks)
        )
    if domain is not None:
        domains = (replace(domains[0], fields={**domains[0].fields, **domain}),)
    return replace(run, view={**run.view, **view}, tracks=tracks, domains=domains)


# The filament's tube drawn see-through (shape_forms@1).
SEE_THROUGH = [{**filament().view["representations"][1], "see_through": True}]
ALWAYS = [{"start_s": 0.0, "end_s": None}]


def sheet(*, offsets=(0, 4, 8), vertices=6):
    """A sheet of two square cells side by side, c0 and c1, its faces; at 0.5 s c1 divides across
    its middle into c2 (below) and c3 (above). In e0, until 0.5 s, v0 to v5 lie at (0, 0), (1, 0),
    (1, 1), (0, 1), (2, 0) and (2, 1); c0 is (v0, v1, v2, v3) and c1 (v1, v4, v5, v2). In e1, from
    0.5 s, v6 at (1, 0.5) and v7 at (2, 0.5) besides; c0 as before, c2 (v1, v4, v7, v6) and c3 (v6,
    v7, v5, v2). The sheet does not move: each epoch's vertices are static, all at one height, and
    it says it is flat. Each cell's area, 1, and 0.5 for each half, is a quantity of the cells,
    masked where a cell is not alive, its row saved at 0.5 s after the division (`after`)."""
    corners = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0], [1, 0.5, 0]]
    corners = np.array([*corners, [2, 0.5, 0]], dtype=np.float64)
    arrays = {
        "e0": {
            "face_offsets": u32(*offsets),
            "face_vertices": u32(0, 1, 2, 3, 1, 4, 5, 2),
            "vertices": corners[:vertices],
        },
        "e1": {
            "face_offsets": u32(0, 4, 8, 12),
            "face_vertices": u32(0, 1, 2, 3, 1, 4, 7, 6, 6, 7, 5, 2),
            "vertices": corners,
        },
    }
    epochs = [
        {"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "vertex_count": 6, "face_count": 2},
        {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "vertex_count": 8, "face_count": 3},
    ]
    epochs[0]["face_entity_ids"], epochs[1]["face_entity_ids"] = ["c0", "c1"], ["c0", "c2", "c3"]
    surface = {"domain_id": "sheet-surface", "kind": "surface", "entity_id": "sheet", "flat": True}
    domain = rec.Domain({**surface, "frame_id": "world", "epochs": epochs}, arrays)
    alive = np.array([[1, 1, 0, 0]] * 2 + [[1, 0, 1, 1]] * 3, dtype=np.uint8)
    area = {"value": alive * np.array([1.0, 1.0, 0.5, 0.5]), "validity": alive}
    meaning = {"meaning": "An invented area of each cell", "unit": "nm2", "role": "state"}
    held = {"value": "hold", "basis": "Invented: an area is set at each sample"}
    track = on("cell-area", "quantity", area, held, "after", entity_ids=CELLS, quantity=meaning)
    divided = {
        "event_id": "c1-divided",
        "kind": "example.cell_divided",
        "timing": {"kind": "exact", "time_s": 0.5, "sequence": 0},
        "entity_ids": ["c1", "c2", "c3"],
        "origin": INVENTED,
        "continuity": [{"track_id": "cell-area", "continuous": False}],
    }
    entities = [("sheet", "example.sheet", None, None), ("c0", "example.cell", None, None)]
    entities += [("c1", "example.cell", None, 0.5)]
    entities += [(cell, "example.cell", 0.5, None) for cell in ("c2", "c3")]
    faces = {
        "representation_id": "sheet-faces",
        "entity_id": "sheet",
        "frame_id": "world",
        "kind": "surface",
        "domain_id": "sheet-surface",
        "origin": INVENTED,
    }
    sections = {"events": (divided,), "representations": [faces]}
    return on_domains("sheet", entities, (domain,), (track,), **sections)


def body():
    """A body whose surface is a unit square of two triangles until 0.5 s (e0) and a fan of four
    round its middle from it (e1), growing: each vertex at its place p times 1 + t. In e0 v0 to v3
    lie at (0, 0), (1, 0), (1, 1), (0, 1), and its faces are (v0, v1, v2) and (v0, v2, v3); in e1
    v4 at (0.5, 0.5) besides, and its faces (v4, v0, v1), (v4, v1, v2), (v4, v2, v3), (v4, v3, v0).
    The moving vertices give both rows at 0.5 s (`same`); the value on face f, f + 10t, saves the
    later (`after`); the value on vertex j, j + 10t, is recorded from 0.5 s only (e1), its saved
    row there e1's (`after`)."""
    places = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0]])
    mesh = {"e0": (1 + E0[:, None, None]) * places[:4], "e1": (1 + E1[:, None, None]) * places}
    faces = {"e0": np.arange(2.0) + 10.0 * E0[:, None], "e1": np.arange(4.0) + 10.0 * E1[:, None]}
    vertex = {"e1": np.arange(5.0) + 10.0 * E1[:, None]}
    arrays = {
        "e0": {"face_offsets": u32(0, 3, 6), "face_vertices": u32(0, 1, 2, 0, 2, 3)},
        "e1": {
            "face_offsets": u32(0, 3, 6, 9, 12),
            "face_vertices": u32(4, 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0),
        },
    }
    epochs = [
        {"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "vertex_count": 4, "face_count": 2},
        {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "vertex_count": 5, "face_count": 4},
    ]
    surface = {"domain_id": "b0-surface", "kind": "surface", "entity_id": "b0", "frame_id": "world"}
    domain = rec.Domain({**surface, "epochs": epochs}, arrays)
    lies = {"entity_ids": ["b0"], "domain_id": "b0-surface"}

    def meaning(where):
        return {"meaning": f"An invented value on each {where}", "unit": "1", "role": "state"}

    tracks = (
        on(
            "b0-mesh",
            "surface",
            {"vertices": mesh},
            {"vertices": "linear", **LINEAR},
            "same",
            **lies,
        ),
        on(
            "b0-face",
            "quantity",
            {"value": faces},
            {"value": "linear", **LINEAR},
            "after",
            association="face",
            quantity=meaning("face"),
            **lies,
        ),
        on(
            "b0-vertex",
            "quantity",
            {"value": vertex},
            {"value": "hold"},
            "after",  # Its saved row at 0.5 s is e1's first, which it gives.
            association="vertex",
            quantity=meaning("vertex"),
            **lies,
        ),
    )
    drawn = {"entity_id": "b0", "frame_id": "world"}
    shapes = [
        {"representation_id": "b0-faces", "kind": "surface", "domain_id": "b0-surface", **drawn},
        {"representation_id": "b0-core", "kind": "cylinder", "axis": [0.0, 0.0, 1.0], **drawn},
    ]
    shapes[0]["origin"] = INVENTED
    shapes[1].update(length=0.5, radius=0.25, origin=DRAWN)
    entities = [("b0", "example.body", None, None)]
    return on_domains("body", entities, (domain,), tracks, representations=shapes)


MEMBERS = [
    {"member_id": f"m{k}", "label": label} for k, label in enumerate(("First", "Second", "Third"))
]
SEAM = {
    "representation_id": "j1-seam",
    "entity_id": "j1",
    "frame_id": "world",
    "kind": "segment",
    "ends": [[-1.0, 0.5, 0.0], [0.5, 0.5, 0.0]],
    "origin": DRAWN,
}


def joined(*, members=3, keep=("members", "relationships", "directed", "segment")):
    """Two cells, c0 and c1, joined by the junction j0 (from c0 to c1), and a bath b0 joined to c0
    by j1 (from b0 to c0): each junction an entity with its two relationships, junction_from to its
    first end and junction_to to its second. On the stream `shape` (cut at 0.5 s), member m of
    cell k holds k + m/4 + t, linear, its row at 0.5 s the same in both segments; the flow through
    the n-th junction, from its first end to its second (directed from_to), is n + 1, held; the
    seam of j1 is a segment from (-1, 0.5, 0) to (0.5, 0.5, 0). `members`: how many members the
    amount's array is handed in with (three are listed). `keep`: which of the members, the
    junctions' relationships, the sign and the segment the run gives."""
    t, k, m = TIMES[:, None, None], np.arange(2.0)[None, :, None], np.arange(members)[None, None, :]
    quantity = {"meaning": "An invented amount of each member", "unit": "amol", "role": "state"}
    if "members" in keep:
        amount = {"value": k + m / 4 + t}
        quantity["members"] = MEMBERS
    else:
        amount = {"value": np.arange(2.0) + TIMES[:, None]}
    flow = {"meaning": "An invented flow through each junction", "unit": "amol/s", "role": "rate"}
    if "directed" in keep:
        flow["directed"] = "from_to"
    held = {"value": "hold", "basis": "Invented: set at each sample"}
    tracks = (
        on(
            "amount",
            "quantity",
            amount,
            {"value": "linear", **LINEAR},
            entity_ids=["c0", "c1"],
            quantity=quantity,
        ),
        on(
            "flow",
            "quantity",
            {"value": np.tile([1.0, 2.0], (5, 1))},
            held,
            entity_ids=["j0", "j1"],
            quantity=flow,
        ),
    )
    ends = (("j0", "c0", "c1"), ("j1", "b0", "c0"))
    relationships = [
        {"kind": kind, "from": junction, "to": end, "intervals": ALWAYS}
        for junction, first, second in ends
        for kind, end in (("junction_from", first), ("junction_to", second))
    ]
    sections = {
        "relationships": relationships if "relationships" in keep else [],
        "representations": [SEAM] if "segment" in keep else [],
    }
    entities = [("c0", "example.cell", None, None), ("c1", "example.cell", None, None)]
    entities += [("b0", "example.bath", None, None)]
    entities += [(name, "example.junction", None, None) for name in ("j0", "j1")]
    return on_domains("joined", entities, (), tracks, **sections)


CUT = {"parameter_id": "cut_s", "label": "Where the toy's stream is cut", "unit": "s"}
GAIN = {"parameter_id": "gain", "label": "The toy's gain", "unit": "1"}
SWEEP = {
    "comparison_id": "across",
    "kind": "sweep",
    "label": "Across the cut",
    "says": "The toy at two values.",
    "cases": ["toy", "b"],
    "parameter_ids": ["cut_s"],
}

# How the toy is best first shown (revision 2.0, step 7; PRESENTATION.md): just before its cut,
# from the side, its first part kept in the middle and coloured by its level, with its first
# part's speed and its angle's turns a second charted.
SIDE = {"preset_id": "side", "label": "From the side", "frame_id": "world"}
SIDE |= {"position": [4.0, 0.0, 0.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]}
HINTS = {
    "says": "Opens just before the cut, on the speed of the first part.",
    "opening": {
        "run_ids": ["toy"],
        "time_s": 0.5,
        "side": "before",
        "camera_preset_id": "side",
        "centre_on": "e0",
        "colour_by": {"track_id": "level"},
    },
    "charts": [
        {"chart_id": "speed", "kind": "line", "series": [{"track_id": "speed", "entity_id": "e0"}]},
        {"chart_id": "turns", "series": [{"track_id": "angle", "worked": "turns"}]},
    ],
    "camera_presets": [SIDE],
}


# The four additions to an opening (approved 10 December 2026), planted against a run: a volume of
# the level on a grid of one layer along z (exchanged), and an exchange of an entity none of its
# bodies.
VOLUME = {"field_id": "level", "drawn": ["volume"]}
TAKEN_BY_MEDIUM = {"track_id": "uptake", "entity_id": "medium"}


def hints(*changes):
    """HINTS with each change made: (place, value), the place a tuple of keys and indices."""
    out = json.loads(json.dumps(HINTS))
    for place, value in changes:
        here = out
        for key in place[:-1]:
            here = here[key]
        here[place[-1]] = value
    return out


# ------------------------------------------------------------------ a field given by a rule (13)

MEDIUM = {"id": "medium", "label": "A medium", "type": "example.medium", "instance_kind": "context"}
MEDIUM["lifetime"] = {"birth_s": None, "death_s": None}
BOX = {"kind": "box", "low": [-4.0, -4.0, -4.0], "high": [4.0, 4.0, 4.0]}
RISING = {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0], "gradient": [0.5, 0.0, 0.0]}
STEP = {
    "form": "step",
    "below": 1.0,
    "above": 3.0,
    "at": [1.0, 0.0, 0.0],
    "normal": [1.0, 0.0, 0.0],
}
STEP |= {"region": {"kind": "everywhere"}, "origin": SET}
# What e0 meets on its path (4 t - 2, 0, 0), by hand: 2 + (4 t - 2) / 2 in the box until 0.5 s; then
# 1 below the step's plane x = 1 and 3 on it and above (a sum of 0.0 is not below it).
MET = np.array([[1.0], [1.5], [1.0], [3.0], [3.0]])
LEVELS = {"meaning": "The medium's level", "unit": "1", "role": "state"}
HOLD = {"value": "hold"}


def medium(*, rising=RISING, box=BOX, sampled="level", grid=None, epochs=None, samples=None):
    """The toy with a medium whose level a rule gives (revision 2.0, step 3): a gradient in a box
    until 0.5 s, 2 at the origin and rising 1/2 a nm along x; then a step across x = 1, 1 below
    and 3 above, everywhere. e0 records the level it met (`met`, sampled_from the field), its row
    saved at 0.5 s the later epoch's (`after`). With `grid` (revision 2.0, step 6), the epochs it
    names are given on a grid in place of a rule, with `samples` (Field's stream_id, values,
    validity, present, policy and origin)."""
    base = toy()
    rules = {"rising": {**rising, "region": box, "origin": SET}, "step": STEP}
    level = rec.Field(
        {"field_id": "level", "label": "The level", "entity_id": "medium", "frame_id": "world"}
        | {"quantity": LEVELS},
        rule={key: rule for key, rule in rules.items() if key not in (grid or {})},
        epochs=epochs or (("rising", 0.0, 0.5), ("step", 0.5, None)),
        grid=grid,
        **(samples or {}),
    )
    said = {**LEVELS, "meaning": "The level where e0 is", "sampled_from": {"field_id": sampled}}
    declared = {"track_id": "met", "kind": "quantity", "entity_ids": ["e0"], "stream_id": "mech"}
    met = rec.Track(
        {**declared, "quantity": said, "origin": INVENTED}, {"value": MET}, HOLD, "after"
    )
    view = {**base.view, "entities": [*base.view["entities"], MEDIUM]}
    return replace(base, view=view, tracks=(*base.tracks, met), fields=(level,))


# A field given on a grid (revision 2.0, step 6): the medium's level a rule until 0.5 s, then on a
# grid of 3 by 2 by 1 cells from the origin, cells of 1 nm, saved on the stream mech at 0.5, 0.75
# and 1 s: 32-bit values, the cell (2, 1, 0) not where the medium is, the cell (0, 0, 0) missing
# at 0.75 s.
GRID = {"shape": [3, 2, 1], "low": [0.0, 0.0, 0.0], "spacing": [1.0, 1.0, 1.0], "values_at": "cell"}
SAMPLES = np.arange(18, dtype=np.float32).reshape(3, 1, 2, 3) / np.float32(4)
VALID = np.ones((3, 1, 2, 3), np.uint8)
VALID[1, 0, 0, 0] = 0
PRESENT = np.ones((1, 2, 3), np.uint8)
PRESENT[0, 1, 2] = 0
LINEAR_GRID = {"value": "linear", "max_gap_s": 0.25, "basis": "Invented: a constant rate"}


def grid_medium(*, grid=GRID, values=SAMPLES, validity=VALID, present=PRESENT, cut=0.5,
                components=False):
    """The medium, its level given on a grid from 0.5 s (GRID, SAMPLES), its samples on mech."""
    samples = {"stream_id": "mech", "values": {"step": values}, "validity": {"step": validity}}
    samples |= {"present": {"step": present}, "policy": LINEAR_GRID, "origin": INVENTED}
    run = medium(grid={"step": grid}, samples=samples)
    if components:
        quantity = {**LEVELS, "components": ["x", "y", "z"], "basis_frame_id": "world"}
        fields = (replace(run.fields[0], fields={**run.fields[0].fields, "quantity": quantity}),)
        run = replace(run, fields=fields)
    if cut != 0.5:
        streams = (replace(run.streams[0], boundaries=(cut,)), *run.streams[1:])
        run = replace(run, streams=streams)
    return run


# An exchange between bodies and a field (revision 2.0, step 6): e0 and e1 with the level on the
# grid from 0.5 s, on mech's segment s1 (0.5, 0.75 and 1 s), two slots each. Its first row is
# masked. At 0.75 s e0 takes 0.5 from the cell 0 and 0.25 from the cell 1, and e1 gives 0.25 to the
# cell 3, its slot not used naming the cell 5, where the medium is not, with 0; at 1 s e0 takes 0.5
# from the cell 0 in each of its slots, and e1 is masked.
X_CELLS = np.array([[[0, 0], [0, 0]], [[0, 1], [3, 5]], [[0, 0], [0, 0]]], np.uint32)
X_AMOUNTS = np.array(
    [[[0.0, 0.0], [0.0, 0.0]], [[0.5, 0.25], [-0.25, 0.0]], [[0.5, 0.5], [0.0, 0.0]]]
)
X_MASK = np.uint8([[0, 0], [1, 1], [1, 0]])
TAKEN = {"meaning": "What moved between a body and a cell", "unit": "amol"}
TAKEN |= {"positive": "from_field"}


def exchanged(*, cells=X_CELLS, amounts=X_AMOUNTS, mask=X_MASK, fields=None):
    """The medium on a grid (grid_medium) with an exchange of e0 and e1 with its level."""
    run = grid_medium()
    declared = {"track_id": "uptake", "kind": "exchange", "label": "What e0 and e1 took"}
    declared |= {"field_id": "level", "entity_ids": ["e0", "e1"], "stream_id": "mech"}
    declared |= {"amount": TAKEN, "origin": INVENTED, **(fields or {})}
    exchange = rec.Exchange(declared, {"step": cells}, {"step": amounts}, {"step": mask})
    return replace(run, tracks=(*run.tracks, exchange))


def carried(run, part, k, **changes):
    """The run with its carrier run.<part>[k] changed (NB3's rows of the refusals)."""
    items = list(getattr(run, part))
    items[k] = replace(items[k], **changes)
    return replace(run, **{part: tuple(items)})


def crowd_exchanged(*, mask=X_MASK):
    """The medium on a grid with an exchange of a population's members: the population `crowd`,
    one epoch over the run, its members 0 and 1, 1 retired at 0.875 s, with the cells and amounts
    of e0's and e1's above, by the pair of the grid's epoch and the population's (step, p0)."""
    run = grid_medium()
    declared = {"domain_id": "crowd", "kind": "population", "entity_id": "crowd-all"}
    declared |= {"of": {"type": "example.body", "label": "Body"}}
    declared["epochs"] = [{"epoch_id": "p0", "start_s": 0.0, "end_s": None, "member_count": 2}]
    table = {"numbers": u32(0, 1), "death_s": np.array([0.0, 0.875]), "retired": np.uint8([0, 1])}
    crowd = rec.Domain(declared, {"p0": table})
    track = {"track_id": "uptake", "kind": "exchange", "label": "What the crowd took"}
    track |= {"field_id": "level", "population_id": "crowd", "stream_id": "mech"}
    track |= {"amount": TAKEN, "origin": INVENTED}
    key = ("step", "p0")
    exchange = rec.Exchange(track, {key: X_CELLS}, {key: X_AMOUNTS}, {key: mask})
    everyone = {"id": "crowd-all", "label": "The crowd", "type": "example.bodies"}
    everyone |= {"instance_kind": "context", "lifetime": {"birth_s": None, "death_s": None}}
    view = {**run.view, "entities": [*run.view["entities"], everyone]}
    return replace(run, view=view, domains=(crowd,), tracks=(*run.tracks, exchange))


# ------------------------------------------------------------------ a population (15)

SWARM_E0 = {"numbers": u32(1, 3, 5), "birth_s": np.array([0.0, 0.0, 0.25])}
SWARM_E0 |= {"born": np.uint8([0, 0, 1]), "death_s": np.array([0.75, 0.5, 0.0])}
SWARM_E0 |= {"retired": np.uint8([1, 1, 0])}
SWARM_E1 = {"numbers": u32(1, 5, 7, 8), "birth_s": np.array([0.0, 0.25, 0.5, 0.5])}
SWARM_E1 |= {"born": np.uint8([0, 1, 1, 1]), "death_s": np.array([0.75, 0.0, 0.0, 0.0])}
SWARM_E1 |= {"retired": np.uint8([1, 0, 0, 0]), "parent": u32(0, 0, 3, 3)}
SWARM_E1 |= {"has_parent": np.uint8([0, 0, 1, 1])}
SWARM_E0 |= {"parent": u32(0, 0, 0), "has_parent": np.uint8([0, 0, 0])}


def swarm(*, tables=None, fields=None, track=None, validity=None, extra=(), count=3):
    """A population of five bodies over two epochs, by hand (revision 2.0, step 5): e0, until 0.5 s,
    lists 1, 3 and 5; e1, from 0.5 s, lists 1, 5, 7 and 8. Member 5 is born at 0.25 s; member 3
    divides at 0.5 s (retired then) into 7 and 8, born then with the parent 3; member 1 is retired
    at 0.75 s. Its one track, `places`, gives member n at (n, 4t, 0) in each epoch's rows (at the
    change each side its own row: `same`); and member 7, followed, has a size of its own, 1 + t."""
    declared = {"domain_id": "swarm", "kind": "population", "entity_id": "all"}
    declared["epochs"] = [
        {"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "member_count": count},
        {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "member_count": 4},
    ]
    declared |= {"of": {"type": "example.body", "label": "Body"}, **(fields or {})}
    domain = rec.Domain(declared, tables or {"e0": dict(SWARM_E0), "e1": dict(SWARM_E1)})

    def where(numbers, times):
        return np.array([[[float(n), 4.0 * t, 0.0] for n in numbers] for t in times])

    values = {"value": {"e0": where((1, 3, 5), E0), "e1": where((1, 5, 7, 8), E1)}}
    if validity is not None:
        values["validity"] = validity
    places = {"population_id": "swarm", "frame_id": "world", **(track or {})}
    tracks = (
        on("places", "position", values, {"value": "linear", **LINEAR}, "same", **places),
        on(
            "size",
            "quantity",
            {"value": (1.0 + TIMES)[:, None]},
            {"value": "linear", **LINEAR},
            entity_ids=["swarm:7"],
            quantity={"meaning": "A size", "unit": "nm", "role": "state"},
        ),
        *extra,
    )
    arrow = {"representation_id": "swarm-marks", "population_id": "swarm", "frame_id": "world"}
    arrow |= {"kind": "marker", "position_track_id": "places", "origin": DRAWN}
    run = on_domains("swarm", [], (domain,), tracks, representations=[arrow])
    everyone = {"id": "all", "label": "The bodies", "type": "example.bodies"}
    everyone |= {"instance_kind": "context", "lifetime": {"birth_s": None, "death_s": None}}
    return replace(run, view={**run.view, "entities": [everyone]})


OTHER_FACES = {"domain_id": "cells", "epoch_id": "p1"}  # an epoch of three cells, for two faces
OVERLAPPING = ((0.0, 2.0), (1.5, 3.0))  # two bins, the second's low below the first's high
SIZES = on(
    "sizes",
    "quantity",
    {"value": {"e0": np.full((3, 3), 2.0), "e1": np.full((3, 4), 3.0)}},
    {"value": "linear", **LINEAR},
    "same",
    population_id="swarm",
    quantity={"meaning": "A size", "unit": "nm", "role": "state"},
)


def summarised(statistic, *, bins=None, **summary):
    """A summary recorded over the swarm (revision 2.0, step 5): a quantity of its own entity, all,
    `statistic` of its sizes (SIZES) where it is of a quantity; a distribution's bins its members.
    Its numbers are invented: no validator works one out again."""
    summary = {"population_id": "swarm", "statistic": statistic, **summary}
    if statistic != "count":
        summary.setdefault("of_track_id", "sizes")
    quantity = {"meaning": f"The {statistic} of the bodies", "unit": "1", "role": "state"}
    values = TIMES[:, None]
    if bins is not None:
        quantity["members"] = [
            {"member_id": f"b{k}", "label": f"Bin {k}", "low": low, "high": high}
            for k, (low, high) in enumerate(bins)
        ]
        values = np.ones((len(TIMES), 1, len(bins)))
    quantity["summary"] = summary
    return on(statistic, "quantity", {"value": values}, HOLD, entity_ids=["all"], quantity=quantity)


def cells_sheet(*, faces=None, walls=None, cells=None):
    """The sheet above, its cells stated as a table (a large sheet's compact form, revision 2.0,
    step 5): the population `cells` (c0 to c3 its members 0 to 3: 1 retired at 0.5 s, 2 and 3
    born then with the parent 1), each surface epoch naming its epoch of it for its faces; and one
    junction between cells 0 and 1, the population `walls`, which joins `cells`. The cells' area
    is a track of the population."""
    base = sheet()
    surface, arrays = base.domains[0].fields, base.domains[0].arrays
    epochs = [dict(epoch) for epoch in surface["epochs"]]
    for epoch, named in zip(epochs, ("p0", "p1"), strict=True):
        del epoch["face_entity_ids"]
        epoch["face_population"] = {"domain_id": "cells", "epoch_id": named}
    for k, given in (faces or {}).items():
        epochs[k] |= given
    tables = {
        "p0": {"numbers": u32(0, 1), "death_s": np.array([0.0, 0.5])},
        "p1": {"numbers": u32(0, 2, 3), "birth_s": np.array([0.0, 0.5, 0.5])},
    }
    tables["p0"] |= {"retired": np.uint8([0, 1])}
    tables["p1"] |= {"born": np.uint8([0, 1, 1]), "parent": u32(0, 1, 1)}
    tables["p1"] |= {"has_parent": np.uint8([0, 1, 1])}
    tables["p1"] |= {"death_s": np.zeros(3), "retired": np.uint8([0, 0, 0])}
    tables["p0"] |= {"birth_s": np.zeros(2), "born": np.uint8([0, 0])}
    tables["p0"] |= {"parent": u32(0, 0), "has_parent": np.uint8([0, 0])}
    of = {"kind": "population", "entity_id": "sheet"}
    of |= {"of": {"type": "example.cell", "label": "Cell"}}
    stated = [
        {"epoch_id": "p0", "start_s": 0.0, "end_s": 0.5, "member_count": 2},
        {"epoch_id": "p1", "start_s": 0.5, "end_s": None, "member_count": 3},
    ]
    population = rec.Domain({"domain_id": "cells", **of, "epochs": stated}, cells or tables)
    joined = {"domain_id": "walls", **of, "of": {"type": "example.wall", "label": "Wall"}}
    joined |= {"joins": "cells", "epochs": [{"epoch_id": "w0", "start_s": 0.0, "end_s": None}]}
    joined["epochs"][0]["member_count"] = 1
    wall = rec.Domain(joined, walls or {"w0": {"numbers": u32(0), "from": u32(0), "to": u32(1)}})
    area = {"e0": np.ones((3, 2)), "e1": np.array([[1.0, 0.5, 0.5]] * 3)}
    meaning = {"meaning": "An invented area of each cell", "unit": "nm2", "role": "state"}
    held = {"value": "hold", "basis": "Invented: an area is set at each sample"}
    on_cells = {"population_id": "cells", "quantity": meaning}
    values = {"value": {"p0": area["e0"], "p1": area["e1"]}}
    track = on("cell-area", "quantity", values, held, "same", **on_cells)
    surface = rec.Domain({**surface, "epochs": epochs}, arrays)
    sections = {"representations": base.view["representations"]}
    run = on_domains("sheet", [], (surface, population, wall), (track,), **sections)
    sheet_entity = {"id": "sheet", "label": "A sheet", "type": "example.sheet"}
    sheet_entity |= {"instance_kind": "context", "lifetime": {"birth_s": None, "death_s": None}}
    return replace(run, view={**run.view, "entities": [sheet_entity]})


def write(folder, run=None, *, leave_out=(), **changes):
    words = {
        "id": "toy",
        "title": "A toy",
        "question": "Is a toy cut right?",
        "description": "A toy.",
    }
    words.update(status="A test's toy: invented numbers", judgement={"judged": False})
    arguments = dict(
        experiment=words,
        subjects=[{"id": "toy", "label": "A toy"}],
        runs=[run or toy()],
        provenance={"says": "Written by a test."},
        created_utc=CREATED,
        licence="MIT",
        visibility="public",
        example=EXAMPLE,
        parameters=[CUT],  # the toy's one parameter, declared (revision 2.0, step 2)
    )
    arguments.update(changes)
    for name in leave_out:
        del arguments[name]
    return rec.write(folder, **arguments)


def stored(folder, array_id, run="toy"):
    """An array as the package's own bytes give it, read with NumPy at the index's offsets (not
    through the recorder or the validator)."""
    index = json.loads((folder / "runs" / run / "source_arrays.json").read_bytes())
    d = index["arrays"][array_id]
    source = d["chunks"][0]["source"]
    raw = (folder / "runs" / run / source["resource"]).read_bytes()
    dtype = np.dtype(rec.NUMPY_DTYPES[d["dtype"]])
    count = source["byte_length"] // dtype.itemsize
    return np.frombuffer(raw, dtype, count, source["byte_offset"]).reshape(d["shape"])


def entries(folder, run="toy"):
    view = json.loads((folder / "runs" / run / "view.json").read_bytes())
    return {track["track_id"]: track["segments"] for track in view["tracks"]}, view


# ------------------------------------------------------------------ 1. the cutting


def test_the_cutting_gives_the_rows_and_masks_written_by_hand(tmp_path):
    assert rec.cut(TIMES, (0.5,)) == [(0, 2), (2, 4)]
    report = write(tmp_path / "toy")
    assert report["problems"] == [] and report["level"] == "source"
    folder = tmp_path / "toy"
    tracks, view = entries(folder)
    stream = view["streams"][0]
    assert [s["segment_id"] for s in stream["segments"]] == ["s0", "s1"]
    assert [s["support"] for s in stream["segments"]] == [
        {"start_s": 0.0, "end_s": 0.5, "end_inclusive": False},
        {"start_s": 0.5, "end_s": 1.0, "end_inclusive": True},
    ]
    assert stream["segments"][0]["terminal_sample_role"] == "left_limit"
    assert "terminal_sample_role" not in stream["segments"][1]
    assert stored(folder, "mech-time-s0").tolist() == [0.0, 0.25, 0.5]
    assert stored(folder, "mech-time-s1").tolist() == [0.5, 0.75, 1.0]
    wanted = {
        # same: the saved row in both segments, no mask.
        "angle": [([[0.0], [1.0], [2.0]], None), ([[2.0], [3.0], [4.0]], None)],
        # after: the earlier segment's last row masked, storing 0; the later's first is saved.
        "speed": [
            ([[4.0, 8.0], [4.0, 8.0], [0.0, 0.0]], [[1, 1], [1, 1], [0, 0]]),
            ([[-2.0, -4.0], [-2.0, -4.0], [-2.0, -4.0]], None),
        ],
        # before: the later segment's first row masked, storing 0; the earlier's last is saved.
        "level": [([[1.0], [1.0], [1.0]], None), ([[0.0], [5.0], [5.0]], [[0], [1], [1]])],
    }
    for name, segments in wanted.items():
        for entry, (rows, mask) in zip(tracks[name], segments, strict=True):
            assert stored(folder, entry["arrays"]["value"]).tolist() == rows, name
            found = entry["arrays"].get("validity")
            assert (stored(folder, found).tolist() if found else None) == mask, name
    assert tracks["setting"][0]["arrays"] == {"value": "setting-value-s0"}  # Unbroken stream.
    # Planted: the speed recorded as `before`. The validator passes it (both are sound), and the
    # rows written by hand tell it from `after`.
    planted = tmp_path / "planted"
    assert write(planted, toy(speed_at="before"))["problems"] == []
    first = entries(planted)[0]["speed"][0]["arrays"]
    assert stored(planted, first["value"]).tolist() != wanted["speed"][0][0]
    assert "validity" not in first


# ------------------------------------------------------------------ 2. refusals


@pytest.mark.parametrize(
    "plant, says",
    [
        (dict(run=toy(cut_at=float(np.nextafter(0.5, 1.0)))), "not one of the stream's own times"),
        (dict(run=toy(cut_at=0.0)), "strictly inside"),
        (dict(run=toy(angle=ANGLE.astype(np.float32))), "never converted"),
        (dict(run=toy(angle=ANGLE[:, 0])), "never converted"),
        # On a curve: a declared count the arrays handed in do not have.
        (dict(run=filament(points_in_e1=5)), "epoch 'e1': float64 .* point_count of 4"),
        # A change of epoch with no at_boundary stated: there each side gives its own row.
        (dict(run=filament(line_at=None)), "'f0-line' has values beside a change of epoch .* 0.5"),
        # An epoch that starts inside a segment: the stream is not cut where it changes.
        (dict(run=filament(cuts=())), "the stream 'shape' is not cut at 0.5, where an epoch of"),
        # By name, what revision 2.0 does not have: another kind of domain, a quantity on edges, a
        # section the contract has not, a curve said to be flat (a surface may say it).
        (
            dict(run=amended(filament(), domain={"kind": "volume"})),
            "the domain 'f0-domain' is of the kind 'volume', which revision 2.0",
        ),
        (
            dict(run=amended(toy(), track=(1, {"association": "edge"}))),
            "the quantity track 'speed' lies on 'edge', which revision 2.0",
        ),
        (dict(run=amended(toy(), camera_presets=[])), r"gives \['camera_presets'\]: the recorder"),
        (
            dict(run=amended(filament(), domain={"flat": True})),
            "the domain 'f0-domain' gives flat, which revision 2.0",
        ),
        # On a surface's faces, in a domain the run does not have.
        (
            dict(
                run=amended(toy(), track=(1, {"association": "face", "domain_id": "toy-surface"}))
            ),
            "in the domain 'toy-surface', which the run does not have",
        ),
        # A surface's static vertices fewer than its epoch's count.
        (dict(run=sheet(vertices=5)), "the surface 'sheet-surface': float64 .* vertex_count of 6"),
        # Three members listed, and an array of two handed in.
        (dict(run=joined(members=2)), r"float64 \[5, 2, 2\] .* its quantity lists 3 members"),
        # Revision 2.0, step 2: what a validator would refuse of a package's parameters and its
        # comparisons. A parameter the package does not declare; a replicate that is true; a
        # comparison of a case no run has; a sweep over a parameter one run gives words for.
        (dict(parameters=[]), "the run 'toy' gives the parameter 'cut_s', which the manifest does"),
        (dict(run=replace(toy(), replicate=True)), "gives the replicate True: a whole number"),
        (dict(comparisons=[SWEEP | {"cases": ["toy", "nowhere"]}]), "names the case 'nowhere'"),
        (
            dict(
                runs=[toy(), replace(toy(), run_id="b", case_id="b", parameters={"cut_s": "half"})],
                parameters=[CUT | {"unit": "1"}],
                comparisons=[SWEEP | {"cases": ["toy", "b"]}],
            ),
            "gives no number for 'cut_s'",
        ),
        # Revision 2.0, step 3: an epoch with both a rule and a grid (until step 6, a grid was
        # refused by name here) and a time of 32 bits; and what a validator would refuse of a
        # field: a rule's number that is not finite, a box whose low is not below its high, a
        # quantity sampled_from a field the run has not.
        (
            dict(run=replace(medium(), fields=(replace(medium().fields[0], grid={"step": GRID}),))),
            "gives both of a rule",
        ),
        (
            dict(run=medium(epochs=(("rising", np.float32(0.0), 0.5), ("step", 0.5, None)))),
            "gives a time as a float32 number",
        ),
        (dict(run=medium(rising=RISING | {"value": float("inf")})), "inf is not a number of JSON"),
        (
            dict(run=medium(box=BOX | {"low": [4.0, -4.0, -4.0]})),
            "has a box whose low is not below its high",
        ),
        (dict(run=medium(sampled="nowhere")), "which names no declared field"),
        # Revision 2.0, step 6: what a validator would refuse of a field given on a grid, before
        # anything is written: a grid of the wrong form, a vector field, a present mask that is
        # not the grid's, values not of the grid's cells or of 16 bits, a mask that is not 0 and
        # 1, and samples on a segment across the change from the rule to the grid.
        (
            dict(run=grid_medium(grid=GRID | {"spacing": [1.0, 0.0, 1.0]})),
            "spacing that is not above 0",
        ),
        (dict(run=grid_medium(components=True)), "field_vector@1"),
        (
            dict(run=grid_medium(present=np.ones((1, 2, 2), np.uint8))),
            "the present mask of the epoch",
        ),
        (dict(run=grid_medium(values=SAMPLES.astype(np.float16))), "never converted"),
        (dict(run=grid_medium(validity=VALID * 2)), "holds other than 0 and 1"),
        (dict(run=grid_medium(cut=0.25)), "lies across a change of the epochs"),
        # Revision 2.0, step 6: what a validator would refuse of an exchange, before anything is
        # written: its amount's way, a field the run does not give, a cell not of the grid, an
        # amount read on a cell where the medium is not, a first row not masked, a mask that is not
        # 0 and 1, amounts of 16 bits; an exchange that names both entities and a population; one
        # of a population's members whose mask reads member 1 at 1 s, after its death at 0.875 s;
        # and a large sheet's seam with no origin.
        (
            dict(run=exchanged(fields={"amount": {**TAKEN, "positive": "both"}})),
            "positive from_field",
        ),
        (dict(run=exchanged(fields={"field_id": "nowhere"})), "which the run does not give"),
        (dict(run=exchanged(cells=np.where(X_CELLS == 5, 6, X_CELLS).astype(np.uint32))), "6"),
        (dict(run=exchanged(amounts=np.where(X_CELLS == 5, 0.5, X_AMOUNTS))), "present mask is 0"),
        (dict(run=exchanged(mask=np.uint8([[1, 0], [1, 1], [1, 0]]))), "is not masked"),
        (dict(run=exchanged(mask=X_MASK * 2)), "holds other than 0 and 1"),
        (dict(run=exchanged(amounts=X_AMOUNTS.astype(np.float16))), "never converted"),
        (dict(run=exchanged(fields={"population_id": "swarm"})), "entity_ids and population_id"),
        # Revision 2.0, step 8: a body model a validator would refuse (one with no pose and no
        # shape), a body model's taxon written as a number with a fraction part (D487), and a
        # physical approximation whose number as it ran is not its run's, whose piece has no
        # version, and which reads a track the view does not declare.
        (dict(run=with_model()), "the body models of 'toy' are not sound"),
        (dict(run=with_model(taxon=83333.0)), "must be a positive integer"),
        (dict(run=modelled(parameters=[("cut_s", 0.25, "Invented")])), "and its run gives 0.5"),
        (dict(run=modelled(pieces=[("example.model.toyRule", "model")])), "whose id"),
        (dict(run=modelled(reads={"tracks": ["pressure"]})), "which the view does not declare"),
        (dict(run=crowd_exchanged(mask=np.uint8([[0, 0], [1, 1], [1, 1]]))), "outside its life"),
        (
            dict(run=cells_sheet(walls={"w0": {"numbers": u32(0), "from": u32(0), "to": u32(1)}
                                        | {"seam": np.zeros((1, 2, 3)) + [[[0.0], [1.0]]],
                                           "has_seam": np.uint8([1])}})),
            "seams and no seam_origin",
        ),
        # Revision 2.0, step 4: a value that is not finite, masked or not (a missing value is
        # masked, never NaN; and a least or a most that is not a number has no JSON).
        (dict(run=toy(angle=np.where(TIMES[:, None] == 0.25, np.nan, ANGLE))), "not finite"),
        # Revision 2.0, step 5: what a validator would refuse of a population: a number used twice
        # in a table, a member its own parent, an epoch of more members than the limit, a pose of
        # a population that gives frames; and by name, a large sheet's and a summary, a later
        # round's of revision 2.0.
        (
            dict(run=swarm(tables={"e0": SWARM_E0 | {"numbers": u32(1, 3, 3)}, "e1": SWARM_E1})),
            "its numbers do not increase strictly",
        ),
        (
            dict(run=swarm(tables={"e0": SWARM_E0, "e1": SWARM_E1 | {"parent": u32(0, 0, 7, 3)}})),
            "the member 7 is its own parent",
        ),
        (dict(run=swarm(count=C.POPULATION_LIMIT + 1)), "a member_count from 1 to 524,288"),
        (
            dict(
                run=swarm(
                    extra=(
                        on(
                            "poses",
                            "rigid_pose",
                            {},
                            {},
                            population_id="swarm",
                            parent_frame_id="world",
                            frame_ids=["f0"],
                        ),
                    )
                )
            ),
            "it drives no frame",
        ),
        # A large sheet: each end of its junctions one way, two members, of the population it
        # joins; and its faces' population of as many members as faces, named one way.
        (dict(run=swarm(fields={"joins": "swarm"})), "neither by its column nor by from_entity_id"),
        (
            dict(run=cells_sheet(walls={"w0": {"numbers": u32(0), "from": u32(1), "to": u32(1)}})),
            "has both its ends at the member 1",
        ),
        (
            dict(run=cells_sheet(walls={"w0": {"numbers": u32(0), "from": u32(0), "to": u32(9)}})),
            "end to is 9, which is no number of the population 'cells'",
        ),
        (
            dict(run=cells_sheet(faces={0: {"face_population": OTHER_FACES}})),
            "has 2 faces, and the epoch it names has 3 members",
        ),
        (
            dict(run=cells_sheet(faces={1: {"face_entity_ids": ["c0", "c2", "c3"]}})),
            "in place of face_entity_ids",
        ),
        (
            dict(
                run=swarm(
                    extra=(
                        on(
                            "count",
                            "quantity",
                            {"value": TIMES[:, None]},
                            HOLD,
                            entity_ids=["all"],
                            quantity={**LEVELS, "summary": {"population_id": "swarm"}},
                        ),
                    )
                )
            ),
            "gives the statistic None, none of count",
        ),
        (dict(run=swarm(extra=(summarised("mean", of_track_id="nowhere"),))), "is of 'nowhere'"),
        (
            dict(run=swarm(extra=(SIZES, summarised("distribution", bins=OVERLAPPING)))),
            "each bin's low below its high, the bins in order and not overlapping",
        ),
        # Revision 2.0, step 7: what a validator would drop of a document of hints, each sentence of
        # the note presentation.dropped, and what is wrong against a run, which the recorder refuses
        # too.
        (dict(presentation=[HINTS]), "a dictionary of says, opening, charts and camera_presets"),
        (dict(presentation=HINTS | {"format": "x"}), r"gives \['format'\]: the recorder's"),
        (dict(presentation=HINTS | {"window": [0, 1]}), "it gives 'window', which the document"),
        (dict(presentation=hints((("says",), 5))), "its says is not words"),
        (dict(presentation=hints((("charts", 1, "chart_id"), "speed"))), "which a chart before it"),
        (dict(presentation=hints((("camera_presets",), [SIDE, SIDE]))), "has no id of its own"),
        (dict(presentation=hints((("opening", "comparison_id"), "across"))), "both run_ids and"),
        (dict(presentation=hints((("opening", "run_ids"), ["nowhere"]))), "the run 'nowhere'"),
        (dict(presentation=hints((("opening", "camera_preset_id"), "top"))), "the preset 'top'"),
        (dict(presentation=hints((("opening", "time_s"), 2.0))), "no valid interval of the run"),
        (dict(presentation=hints((("camera_presets", 0, "target"), [4, 0, 0]))), "one place"),
        (dict(presentation=hints((("camera_presets", 0, "up"), [0, 0, 2]))), "not a unit vector"),
        (dict(presentation=hints((("camera_presets", 0, "up"), [1, 0, 0]))), "line of sight"),
        (dict(presentation=hints((("charts", 1, "series"), []))), "charts nothing"),
        (dict(presentation=hints((("charts", 1, "series", 0, "worked"), "mean"))), "one of rate"),
        (dict(presentation=hints((("charts", 0, "kind"), "pair"))), "is a pair of 1 series"),
        (dict(presentation=hints((("charts", 0, "scale"), [0, 8]))), "gives a scale"),
        (dict(presentation=hints((("opening", "side"), "after"))), "side is 'after'"),
        (
            dict(presentation=hints((("charts", 0, "series", 0, "track_id"), "pressure"))),
            "no run records the track 'pressure'",
        ),
        (
            dict(presentation=hints((("charts", 1, "series", 0, "track_id"), "level"))),
            "turns is worked out of an unwrapped angle alone",
        ),
        (dict(presentation=hints((("charts", 0, "kind"), "strip"))), "a strip draws a category"),
        (dict(presentation=hints((("charts", 0, "kind"), "bars"))), "of the kind 'bars', not one"),
        (
            dict(presentation=hints((("charts", 0, "series", 0, "member_id"), "m"))),
            "lists no members, and the series names one",
        ),
        (dict(presentation=hints((("opening", "centre_on"), "e9"))), "'e9', which no run declares"),
        (dict(presentation=hints((("opening", "fields"), ["medium"]))), "the field 'medium'"),
        (
            dict(presentation=hints((("camera_presets", 0, "frame_id"), "rig"))),
            "is in the frame 'rig', which no run declares",
        ),
        # The four additions to an opening (approved by the lead on 10 December 2026): wrong in the
        # document, a word of drawn not one of the three, and what is wrong against a run.
        (
            dict(presentation=hints((("opening", "fields"), [VOLUME | {"drawn": "slice"}]))),
            "the opening's field at 0 is not",
        ),
        (dict(presentation=hints((("opening", "exchange"), "speed"))), "the opening's exchange is"),
        (dict(presentation=hints((("opening", "trails_of"), "e 0"))), "trails_of is not an entity"),
        (dict(presentation=hints((("opening", "select"), 7))), "select is not an entity's id"),
        (
            dict(presentation=hints((("opening", "fields"), [{"field_id": "f", "drawn": ["x"]}]))),
            "as 'x', not one of slice, level, volume",
        ),
        (
            dict(run=exchanged(), presentation={"opening": {"fields": [VOLUME]}}),
            "the field 'level' cannot be drawn as volume in the run",
        ),
        (
            dict(presentation=hints((("opening", "exchange"), {"track_id": "speed"}))),
            "the track 'speed' is not an exchange",
        ),
        (
            dict(presentation=hints((("opening", "exchange"), {"track_id": "x"}))),
            "the opening's exchange 'x' is no run's track",
        ),
        (
            dict(run=exchanged(), presentation={"opening": {"exchange": TAKEN_BY_MEDIUM}}),
            "the exchange 'uptake' records nothing of 'medium'",
        ),
        (
            dict(presentation=hints((("opening", "trails_of"), "e0"))),
            "records no place of 'e0' in the world",
        ),
        (dict(presentation=hints((("opening", "trails_of"), "e9"))), "names 'e9', which no run"),
        (dict(presentation=hints((("opening", "select"), "e9"))), "select names 'e9', which no"),
        # NB3 of the lead's review of 10 December 2026, at the end so that no row before it is
        # numbered again: a field's grids that are a list (an empty one was taken as none), samples
        # of no epoch of it on a grid (passed over in silence), and a carrier's part that is not a
        # dict, a run's part not its carrier (TypeError or AttributeError out of the recorder
        # before): each refused by name.
        (dict(run=carried(grid_medium(), "fields", 0, grid=[])), "Field.grid of fields"),
        (
            dict(run=carried(grid_medium(), "fields", 0, values={"step": SAMPLES, "x": SAMPLES})),
            r"of no epoch of it given on a grid: \['x'\]",
        ),
        (dict(run=carried(grid_medium(), "fields", 0, present=None)), "Field.present of fields"),
        (dict(run=carried(grid_medium(), "fields", 0, track=None)), "Field.track of fields"),
        (dict(run=carried(exchanged(), "tracks", -1, cell=None)), "Exchange.cell of tracks"),
        (dict(run=carried(crowd_exchanged(), "domains", 0, arrays={"p0": None})), r"\['p0'\]"),
        (dict(run=replace(toy(), tracks=(*toy().tracks, {}))), r"tracks\[\d\] as dict, not a"),
        (dict(run=replace(toy(), streams=(None,))), r"streams\[0\] as NoneType, not a Stream"),
    ],
)
def test_a_malformed_declaration_is_refused_with_nothing_written(tmp_path, plant, says):
    with pytest.raises(rec.RecordingRefused, match=says):
        write(tmp_path / "toy", **plant)
    assert list(tmp_path.iterdir()) == []


def test_nothing_is_written_over(tmp_path):
    (tmp_path / "toy").mkdir()
    (tmp_path / ".other.recording").mkdir()
    (tmp_path / ".other.recording" / "theirs.txt").write_text("another recording's\n")
    with pytest.raises(rec.RecordingRefused, match="there already"):
        write(tmp_path / "toy")
    with pytest.raises(rec.RecordingRefused, match="another recording's"):
        write(tmp_path / "other")
    # Nor is a package written whose visibility is not said: it has no default.
    with pytest.raises(TypeError, match="visibility"):
        write(tmp_path / "unsaid", leave_out=("visibility",))
    # Optional taxon identifiers admit positive ints (and NumPy int scalars) and refuse floats
    # such as 83333.0, booleans, non-positives, and strings before anything is written (D487).
    for bad_taxon in (83333.0, np.float64(83333.0), True, False, 0, -1, "83333"):
        with pytest.raises(rec.RecordingRefused, match="taxon"):
            write(tmp_path / "bad-taxon", subjects=[{"id": "t", "label": "T", "taxon": bad_taxon}])
    bad_entity_run = amended(
        toy(), entities=[{**toy().view["entities"][0], "taxon": 83333.0}, toy().view["entities"][1]]
    )
    with pytest.raises(rec.RecordingRefused, match="taxon"):
        write(tmp_path / "bad-entity-taxon", bad_entity_run)
    assert (tmp_path / ".other.recording" / "theirs.txt").read_text() == "another recording's\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".other.recording", "toy"]
    for idx, good_taxon in enumerate((83333, np.int64(83333))):
        ok_dir = tmp_path / f"ok-taxon-{idx}"
        subj = [{"id": "t", "label": "T", "taxon": good_taxon}]
        assert write(ok_dir, subjects=subj)["problems"] == []
        saved_manifest = json.loads((ok_dir / C.MANIFEST_FILE).read_bytes())
        assert saved_manifest["subjects"][0]["taxon"] == 83333
        assert type(saved_manifest["subjects"][0]["taxon"]) is int


# ------------------------------------------------------------------ 3. nothing left behind


def test_a_package_the_validator_refuses_leaves_nothing_behind(tmp_path):
    (tmp_path / "kept.txt").write_text("there before\n")
    destination = tmp_path / "made" / "deeper" / "toy"
    with pytest.raises(rec.PackageInvalid) as refused:
        write(destination, toy(evidence={"made_at": "/srv/runs/abc"}))
    assert {item["code"] for item in refused.value.problems} == {"machine.path"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.txt"]
    assert (tmp_path / "kept.txt").read_text() == "there before\n"


# ------------------------------------------------------------------ 4. a snapshot by identity


def test_a_snapshot_is_named_by_identity_never_by_its_path(tmp_path):
    empty = hashlib.sha256(b"").hexdigest()
    assert rec.engine_source(tmp_path) is None  # A checkout: no SNAPSHOT.json.
    assert rec.source_statement(None) == {"frozen_snapshot": False, "says": rec.NO_SNAPSHOT}
    root = tmp_path / "m0-source"
    root.mkdir()
    snapshot = {"repository": "/srv/runs/abc", "git_revision": "a" * 40, "patch_sha256": empty}
    raw = json.dumps({**snapshot, "selected_status_porcelain_v1_z": ""}).encode()
    (root / "SNAPSHOT.json").write_bytes(raw)
    identity = rec.engine_source(root)
    assert identity == {
        "git_revision": "a" * 40,
        "clean": True,
        "patch_sha256": empty,
        "snapshot_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "snapshot_name": "m0-source",
    }
    # An untracked file frozen with the snapshot adds nothing to its patch: it is not clean.
    status = "?? src/cells/new.py\0"
    (root / "SNAPSHOT.json").write_text(
        json.dumps({**snapshot, "selected_status_porcelain_v1_z": status})
    )
    assert rec.engine_source(root)["clean"] is False
    report = write(tmp_path / "toy", source=identity)
    assert report["problems"] == []
    evidence = json.loads((tmp_path / "toy" / "runs" / "toy" / "evidence.json").read_bytes())
    assert evidence["source"] == {"frozen_snapshot": True, **identity}
    assert "/srv/" not in (tmp_path / "toy" / C.MANIFEST_FILE).read_text()
    # Planted: the host path carried along, and a dirty patch called clean.
    for wrong in (
        {**identity, "repository": "/srv/runs/abc"},
        {**identity, "patch_sha256": "b" * 64},
    ):
        with pytest.raises(rec.RecordingRefused, match="named by"):
            rec.source_statement(wrong)


def test_a_producer_that_ran_no_engine_states_its_own_source(tmp_path):
    # The words of a checkout, written here by hand: the engine's own, and unchanged.
    assert rec.source_statement(None) == {
        "frozen_snapshot": False,
        "says": (
            "Made from a checkout, not from a frozen snapshot: the engine's source is not named by "
            "a snapshot's identity, and the run is for development only."
        ),
    }
    patch = "c" * 64
    said = "One local change to how it writes its output"
    source = rec.producer_source(
        "An example simulator", "v2.3.1", clean=False, patch_sha256=patch, says=said
    )
    wanted = [
        ("engine", False),
        ("name", "An example simulator"),
        ("revision", "v2.3.1"),
        ("clean", False),
        ("patch_sha256", patch),
        ("says", said),
    ]
    assert list(source.items()) == wanted
    assert write(tmp_path / "toy", source=source)["problems"] == []
    folder = tmp_path / "toy"
    manifest = json.loads((folder / C.MANIFEST_FILE).read_bytes())
    evidence = json.loads((folder / "runs" / "toy" / "evidence.json").read_bytes())
    # Written as it is stated, in its order, in the manifest and in each run's evidence.
    assert list(manifest["provenance"]["source"].items()) == wanted
    assert list(evidence["source"].items()) == wanted
    assert b"development" not in (folder / C.MANIFEST_FILE).read_bytes()
    # Clean, with neither a patch nor words: the four fields alone.
    clean = {"engine": False, "name": "A", "revision": "1.0", "clean": True}
    assert rec.producer_source("A", "1.0", clean=True) == clean
    # Planted, each refused before anything is written: a path of a machine as the revision and
    # in the words of a statement built by hand, a clean run with a patch, a clean that is not
    # true or false, and statements of none of the three forms.
    for wrong, says in (
        (dict(revision="/srv/runs/abc", clean=True), "a path of a machine at revision"),
        (dict(revision="1.0", clean=True, patch_sha256=patch), "names its source by"),
        (dict(revision="1.0", clean=1), "names its source by"),
    ):
        with pytest.raises(rec.RecordingRefused, match=says):
            rec.producer_source("A", **wrong)
    with pytest.raises(rec.RecordingRefused, match="a path of a machine at says"):
        write(tmp_path / "planted", source={**source, "says": "Kept in /srv/runs/abc"})
    unsaid = {key: value for key, value in clean.items() if key != "engine"}
    for other in ("v2.3.1", {**clean, "engine": True}, unsaid, {"name": "A"}):
        with pytest.raises(rec.RecordingRefused, match="one of three: None .* producer_source"):
            write(tmp_path / "planted", source=other)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["toy"]


# ------------------------------------------------------------------ 5. same bytes; the validator


def files_of(folder):
    return {
        str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()
    }


def test_the_same_input_gives_the_same_bytes_and_the_validator_holds_them(tmp_path, monkeypatch):
    write(tmp_path / "a")
    write(tmp_path / "b")
    made = files_of(tmp_path / "a")
    assert made == files_of(tmp_path / "b")
    assert sorted(made) == [
        "experiment_package.json",
        "runs/toy/data/arrays.bin",
        "runs/toy/events.json",
        "runs/toy/evidence.json",
        "runs/toy/source_arrays.json",
        "runs/toy/view.json",
    ]
    # The recorder's version is one word of provenance, in the manifest and in the evidence, and
    # in nothing else. 0.3.0 writes what revision 1.7 added; a run on entities alone, as this toy,
    # is written as 0.2.0 wrote it but for that word (held against 0.2.0's own recorder when it was
    # raised, on runs on entities and on a curve, as 0.2.0 was against 0.1.0's). 0.4.0, of
    # revision 2.0, writes the formats @3 and the schema version 3.0.0 where 0.3.0 wrote @2 and
    # 2.0.0 (held against 0.3.0's own recorder, as the lane's record says).
    recorder = {"module": "cells.records.spatial_replay", "version": "0.4.0"}
    manifest = json.loads(made["experiment_package.json"])
    assert manifest["provenance"]["recorder"] == recorder
    assert json.loads(made["runs/toy/evidence.json"])["recorder"] == recorder
    monkeypatch.setattr(rec, "RECORDER", {**recorder, "version": "0.3.0"})
    write(tmp_path / "older")
    older = files_of(tmp_path / "older")
    changed = sorted(name for name in made if older[name] != made[name])
    assert changed == ["experiment_package.json", "runs/toy/evidence.json"]
    assert all(older[name] == made[name].replace(b'"0.4.0"', b'"0.3.0"') for name in changed)
    data = tmp_path / "a" / "runs" / "toy" / "data" / "arrays.bin"
    raw = bytearray(data.read_bytes())
    raw[-1] ^= 1  # Planted: one bit of the data file.
    data.write_bytes(bytes(raw))
    assert {item["code"] for item in V.check(tmp_path / "a")["problems"]} == {"resource.digest"}


# ------------------------------------------------------------------ 6. imports

SIBLINGS = {"cells.records.spatial_replay_contract", "cells.records.spatial_replay_npy"}
STANDARD = set(sys.stdlib_module_names) | {"__future__"}


def imported(source):
    """Every module a module's text imports, by its full name: `from a.b import c` gives a.b.c
    where a.b is a package of Cells (a folder under src), else a.b."""
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            module = "." if node.level else node.module
            package = (ROOT / "src" / module.replace(".", "/")).is_dir()
            out |= {f"{module}.{alias.name}" for alias in node.names} if package else {module}
    return out


def outside(source, allowed):
    return {name for name in imported(source) if name.split(".")[0] not in STANDARD} - allowed


def test_the_recorder_and_the_validator_import_no_engine_code():
    here = ROOT / "src" / "cells" / "records"
    recorder = (here / "spatial_replay.py").read_text()
    allowed = {"numpy", "cells.records.spatial_replay_validate", *SIBLINGS}
    assert outside(recorder, allowed) == set()
    continuum = (here / "continuum_replay.py").read_text()
    allowed_continuum = allowed | {"cells.records.spatial_replay"}
    assert outside(continuum, allowed_continuum) == set()
    for name in ("spatial_replay_validate", "spatial_replay_contract", "spatial_replay_npy"):
        assert outside((here / f"{name}.py").read_text(), SIBLINGS) == set(), name
    for plant in ("import jax", "from cells.models import x", "from cells.records import io"):
        assert outside(recorder + f"\n{plant}\n", allowed), plant
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        "import cells.records.spatial_replay_validate\n"
        "first = sorted(m for m in ('numpy', 'jax') if m in sys.modules)\n"
        "import cells.records.spatial_replay\n"
        "import cells.records.continuum_replay\n"
        "engine = sorted(m for m in sys.modules if m.startswith('cells.') and not m.startswith("
        "('cells.records', 'cells.execution.blas_threads')) and m != 'cells.execution')\n"
        "print(first, 'jax' in sys.modules, engine)\n"
    )
    done = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[] False []"


# ------------------------------------------------------------------ 7. a curve, epoch by epoch


def descriptors(folder, run):
    return json.loads((folder / "runs" / run / "source_arrays.json").read_bytes())["arrays"]


def test_a_curve_is_written_on_its_points_epoch_by_epoch(tmp_path):
    folder = tmp_path / "filament"
    assert write(folder, filament())["problems"] == []
    tracks, view = entries(folder, "filament")
    index = descriptors(folder, "filament")
    # The capabilities its run requires, from its three tracks and its arrays (it has no event).
    curves = ["curve_geometry@1", "curve_quantity@1", "material_frames@1", "raw_binary@1"]
    assert view["required_capabilities"] == curves
    assert json.loads((folder / C.MANIFEST_FILE).read_bytes())["required_capabilities"] == curves
    # The domain as declared, its epochs with no arrays of their own (a curve's are its track's).
    assert [epoch.get("arrays") for epoch in view["domains"][0]["epochs"]] == [None, None]
    # Each entry names the epoch its segment lies in: s0 in e0, s1 in e1.
    epochs = {
        name: [(e["segment_id"], e["topology_epoch"]) for e in found]
        for name, found in tracks.items()
    }
    assert epochs == {
        name: [("s0", "e0"), ("s1", "e1")] for name in ("f0-line", "f0-frames", "f0-tension")
    }
    line0, line1 = (entry["arrays"] for entry in tracks["f0-line"])
    frames0, frames1 = (entry["arrays"] for entry in tracks["f0-frames"])
    value0, value1 = (entry["arrays"] for entry in tracks["f0-tension"])
    # Every array over the points lists their ids, epoch by epoch; the material coordinates are
    # static (no time bounds), one for each entry.
    xyz, xyzw = ["x", "y", "z"], ["x", "y", "z", "w"]
    a, b = ["a0", "a1", "a2"], ["b0", "b1", "b2", "b3"]
    assert index[line0["points"]]["index_maps"] == {"point": a, "xyz": xyz}
    assert index[line0["validity"]]["index_maps"] == {"point": a}
    assert index[frames1["orientation"]]["index_maps"] == {"point": b, "xyzw": xyzw}
    assert index[value1["value"]]["index_maps"] == {"point": b}
    for found in (line0, line1):
        d = index[found["material"]]
        assert (d["axes"], d["index_maps"], sorted(d["chunks"][0])) == (
            ["point"],
            {"point": a if found is line0 else b},
            ["row_count", "row_start", "source"],
        )
    assert stored(folder, line0["material"], "filament").tolist() == [0.0, 1.0, 2.0]
    assert stored(folder, line1["material"], "filament").tolist() == [0.0, 0.5, 1.0, 1.5]
    # The centerline (`after`): e0's row at 0.5 s is masked and stores 0; e1's is the saved one.
    assert stored(folder, line0["points"], "filament").tolist() == [
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 0.25, 0], [1, 0.25, 0], [2, 0.25, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ]
    assert stored(folder, line0["validity"], "filament").tolist() == [[1] * 3, [1] * 3, [0] * 3]
    assert stored(folder, line1["points"], "filament").tolist() == [
        [[0, 0, 0.5], [0.5, 0, 0.5], [1, 0, 0.5], [1.5, 0, 0.5]],
        [[0, 0, 0.75], [0.5, 0, 0.75], [1, 0, 0.75], [1.5, 0, 0.75]],
        [[0, 0, 1], [0.5, 0, 1], [1, 0, 1], [1.5, 0, 1]],
    ]
    assert "validity" not in line1
    # The material frames (`same`): each epoch's own row at 0.5 s, both kept.
    assert stored(folder, frames0["orientation"], "filament")[-1].tolist() == [[1, 0, 0, 0]] * 3
    assert stored(folder, frames1["orientation"], "filament")[0].tolist() == [[0, 0, 1, 0]] * 4
    assert "validity" not in frames0 and "validity" not in frames1
    # The value at each point (`before`): e1's first row is masked and stores 0.
    assert stored(folder, value0["value"], "filament").tolist() == [
        [0, 1, 2],
        [2.5, 3.5, 4.5],
        [5, 6, 7],
    ]
    assert "validity" not in value0
    assert stored(folder, value1["value"], "filament").tolist() == [
        [0, 0, 0, 0],
        [7.5, 8.5, 9.5, 10.5],
        [10, 11, 12, 13],
    ]
    assert stored(folder, value1["validity"], "filament").tolist() == [[0] * 4, [1] * 4, [1] * 4]
    # Cut at 0.75 s too, inside e1, with the producer's own mask on the value (b2 at 1 s): e1 now
    # holds two segments, read from its one array, each with its own material coordinates. Each
    # array is handed in without the row at 0.5 s its at_boundary masks, the frames now `after`.
    folder = tmp_path / "filament-cut"
    cut = filament(cuts=(0.5, 0.75), masked=True, short=True, frames_at="after")
    assert write(folder, cut)["problems"] == []
    tracks = entries(folder, "filament")[0]
    lies = [(e["segment_id"], e["topology_epoch"]) for e in tracks["f0-line"]]
    assert lies == [("s0", "e0"), ("s1", "e1"), ("s2", "e1")]
    line0, line1, line2 = (entry["arrays"] for entry in tracks["f0-line"])
    frames0, frames1, _ = (entry["arrays"] for entry in tracks["f0-frames"])
    _, value1, value2 = (entry["arrays"] for entry in tracks["f0-tension"])
    # e0's centerline and frames came in two rows short of 0.5 s: the recorder wrote the masked
    # row, storing 0 and the identity as it stores every masked row; e1's first rows are saved.
    assert stored(folder, line0["points"], "filament").tolist() == [
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 0.25, 0], [1, 0.25, 0], [2, 0.25, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ]
    assert stored(folder, frames0["orientation"], "filament").tolist() == [
        [[1, 0, 0, 0]] * 3,
        [[1, 0, 0, 0]] * 3,
        [[0, 0, 0, 1]] * 3,
    ]
    for found in (line0, frames0):
        assert stored(folder, found["validity"], "filament").tolist() == [[1] * 3, [1] * 3, [0] * 3]
    assert stored(folder, frames1["orientation"], "filament")[0].tolist() == [[0, 0, 1, 0]] * 4
    assert line1["material"] != line2["material"]
    for found in (line1, line2):
        assert stored(folder, found["material"], "filament").tolist() == [0.0, 0.5, 1.0, 1.5]
    # The centerline (`after`): s1, from 0.5 s to 0.75 s, ends in a masked row; s2 needs no mask.
    assert stored(folder, line1["points"], "filament").tolist() == [
        [[0, 0, 0.5], [0.5, 0, 0.5], [1, 0, 0.5], [1.5, 0, 0.5]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ]
    assert stored(folder, line2["points"], "filament")[0].tolist() == [
        [0, 0, 0.75],
        [0.5, 0, 0.75],
        [1, 0, 0.75],
        [1.5, 0, 0.75],
    ]
    assert "validity" not in line2
    # The value (`before`): s1 and s2 each start in a masked row, and s2 keeps b2's at 1 s.
    assert stored(folder, value1["value"], "filament").tolist() == [[0] * 4, [7.5, 8.5, 9.5, 10.5]]
    assert stored(folder, value2["value"], "filament").tolist() == [[0] * 4, [10, 11, 12, 13]]
    assert stored(folder, value1["validity"], "filament").tolist() == [[0] * 4, [1] * 4]
    assert stored(folder, value2["validity"], "filament").tolist() == [[0] * 4, [1, 1, 0, 1]]


# ------------------------------------------------------------------ 8. a shape as declared


def test_a_declared_form_passes_through_with_its_capability(tmp_path):
    cylinder = {
        "representation_id": "toy-shape",
        "entity_id": "e0",
        "frame_id": "world",
        "kind": "cylinder",
        "axis": [0.0, 0.0, 1.0],
        "length": 2.0,
        "radius": 0.5,
        "origin": {"kind": "illustrative", "says": "Drawn for context: no state is behind it."},
    }
    needed = ["entity_quantity@1", "events@1", "phase_attachment@1", "raw_binary@1"]

    def run(capabilities):
        base = toy()
        view = {**base.view, "representations": [cylinder], "required_capabilities": capabilities}
        return rec.Run(**{**vars(base), "view": view})

    assert write(tmp_path / "toy", run([*needed, "shape_forms@1"]))["problems"] == []
    assert entries(tmp_path / "toy")[1]["representations"] == [cylinder]
    with pytest.raises(rec.PackageInvalid) as refused:
        write(tmp_path / "planted", run(needed))
    assert {item["code"] for item in refused.value.problems} == {"capability.undeclared"}


# ------------------------------------------------------------------ 9. surfaces, static and moving


def test_a_sheet_and_a_moving_surface_are_written_with_their_epochs_arrays(tmp_path):
    folder = tmp_path / "sheet"
    assert write(folder, sheet())["problems"] == []
    tracks, view = entries(folder, "sheet")
    index = descriptors(folder, "sheet")
    assert view["domains"][0]["flat"] is True  # Said as it is declared.
    e0, e1 = view["domains"][0]["epochs"]
    named = {
        role: f"sheet-surface-e0-{role}" for role in ("face_offsets", "face_vertices", "vertices")
    }
    assert e0["arrays"] == named and e1["face_entity_ids"] == ["c0", "c2", "c3"]
    # Each static array is one chunk with no time bounds, of the validator's dtype and axes.
    for role, (dtype, axes, maps) in {
        "face_offsets": ("uint32", ["face_bound"], {}),
        "face_vertices": ("uint32", ["face_vertex"], {}),
        "vertices": ("float64", ["vertex", "xyz"], {"xyz": ["x", "y", "z"]}),
    }.items():
        d = index[e1["arrays"][role]]
        assert (d["dtype"], d["axes"], d["index_maps"], len(d["chunks"])) == (dtype, axes, maps, 1)
        assert sorted(d["chunks"][0]) == ["row_count", "row_start", "source"]
    faces = {epoch["epoch_id"]: epoch["arrays"] for epoch in (e0, e1)}
    assert stored(folder, faces["e0"]["face_offsets"], "sheet").tolist() == [0, 4, 8]
    assert stored(folder, faces["e1"]["face_offsets"], "sheet").tolist() == [0, 4, 8, 12]
    assert stored(folder, faces["e1"]["face_vertices"], "sheet").tolist() == [
        *[0, 1, 2, 3],
        *[1, 4, 7, 6],
        *[6, 7, 5, 2],
    ]
    assert stored(folder, faces["e1"]["vertices"], "sheet")[6:].tolist() == [
        [1, 0.5, 0],
        [2, 0.5, 0],
    ]
    # The cells' area is an entity's quantity: no epoch, its row at 0.5 s the one after the
    # division (`after`), and each cell masked where it is not alive.
    s0, s1 = tracks["cell-area"]
    assert "topology_epoch" not in s0 and "topology_epoch" not in s1
    assert stored(folder, s0["arrays"]["value"], "sheet").tolist() == [
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 0, 0],
    ]
    assert stored(folder, s1["arrays"]["validity"], "sheet").tolist() == [[1, 0, 1, 1]] * 3
    # A body that moves: its vertices are a track; what joins them is each epoch's own.
    folder = tmp_path / "body"
    assert write(folder, body())["problems"] == []
    tracks, view = entries(folder, "body")
    index = descriptors(folder, "body")
    assert [sorted(epoch["arrays"]) for epoch in view["domains"][0]["epochs"]] == [
        ["face_offsets", "face_vertices"]
    ] * 2
    mesh0, mesh1 = tracks["b0-mesh"]
    assert (mesh0["topology_epoch"], mesh1["topology_epoch"]) == ("e0", "e1")
    # Both rows at 0.5 s (`same`): the square at 1.5 times its size, and the fan with its middle.
    square = [[0, 0, 0], [1.5, 0, 0], [1.5, 1.5, 0], [0, 1.5, 0]]
    assert stored(folder, mesh0["arrays"]["vertices"], "body")[-1].tolist() == square
    assert stored(folder, mesh1["arrays"]["vertices"], "body")[0].tolist() == [
        *square,
        [0.75, 0.75, 0],
    ]
    # Faces and vertices are known by their places: their axes are not mapped.
    face0, face1 = tracks["b0-face"]
    assert index[face0["arrays"]["value"]]["index_maps"] == {}
    assert index[face0["arrays"]["validity"]]["axes"] == ["sample", "face"]
    assert stored(folder, face0["arrays"]["value"], "body").tolist() == [[0, 1], [2.5, 3.5], [0, 0]]
    assert stored(folder, face0["arrays"]["validity"], "body").tolist() == [[1, 1], [1, 1], [0, 0]]
    assert stored(folder, face1["arrays"]["value"], "body")[0].tolist() == [5, 6, 7, 8]
    # The value on the vertices has values in e1 only: one entry, for s1.
    (vertex,) = tracks["b0-vertex"]
    assert (vertex["segment_id"], vertex["topology_epoch"]) == ("s1", "e1")
    assert stored(folder, vertex["arrays"]["value"], "body")[1].tolist() == [
        7.5,
        8.5,
        9.5,
        10.5,
        11.5,
    ]
    # Planted: a face of two vertices. The validator refuses it, and nothing is left behind.
    with pytest.raises(rec.PackageInvalid) as refused:
        write(tmp_path / "planted", sheet(offsets=(0, 2, 8)))
    assert {item["code"] for item in refused.value.problems} == {"surface.faces"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["body", "sheet"]
    # Malformed untrusted packages on domain tracks must report structured problems, never crash:
    # (a) categorical surface quantity with validity shape[1] != value shape[1] (shorter, empty, wider),
    # (b) domain track naming >1 valid entity_ids with a validity mask,
    # (c) material_frames with zero element count (shape [T, 0, 4]).
    cat_base = body()
    cat_fields = {
        **cat_base.tracks[1].fields,
        "track_id": "b0-cat",
        "quantity": {
            **cat_base.tracks[1].fields["quantity"],
            "role": "categorical",
            "categories": {"0": "A", "1": "B"},
        },
    }
    cat_vals = {
        "e0": np.array([[0, 1], [1, 0]], dtype=np.uint8),
        "e1": np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]], dtype=np.uint8),
    }
    cat_interp = {"value": "hold"}
    cat_run = rec.Run(
        **{
            **vars(cat_base),
            "tracks": (
                cat_base.tracks[0],
                rec.Track(cat_fields, {"value": cat_vals}, cat_interp, "after"),
                cat_base.tracks[2],
            ),
        }
    )
    for bad_width in (0, 1, 3):
        mut = tmp_path / f"cat-bad-{bad_width}"
        assert write(mut, cat_run)["problems"] == []
        sa_path = mut / "runs" / "body" / "source_arrays.json"
        bin_path = mut / "runs" / "body" / "data" / "arrays.bin"
        sa = json.loads(sa_path.read_bytes())
        raw_bin = bin_path.read_bytes()
        offset = len(raw_bin)
        raw_bin += bytes([1] * (3 * bad_width))
        bin_path.write_bytes(raw_bin)
        d = sa["arrays"]["b0-cat-validity-s0"]
        res = sa["resources"][d["chunks"][0]["source"]["resource"]]
        res["byte_length"] = len(raw_bin)
        res["sha256"] = hashlib.sha256(raw_bin).hexdigest()
        d["shape"] = [3, bad_width]
        d["chunks"][0]["source"]["byte_offset"] = offset
        d["chunks"][0]["source"]["byte_length"] = 3 * bad_width
        sa_path.write_bytes(json.dumps(sa).encode())
        codes = {item["code"] for item in V.check(mut)["problems"]}
        assert "track.epoch" in codes and "resource.digest" not in codes
    mut_multi = tmp_path / "domain-two-entities"
    assert write(mut_multi, body())["problems"] == []
    view_path = mut_multi / "runs" / "body" / "view.json"
    view_data = json.loads(view_path.read_bytes())
    view_data["entities"].append({**view_data["entities"][0], "id": "b1", "label": "Second"})
    for tr in view_data["tracks"]:
        if tr["track_id"] == "b0-face":
            tr["entity_ids"] = ["b0", "b1"]
    view_path.write_bytes(json.dumps(view_data).encode())
    assert "track.field" in {item["code"] for item in V.check(mut_multi)["problems"]}
    mut_zero = tmp_path / "frames-zero-points"
    assert write(mut_zero, filament())["problems"] == []
    sa_path = mut_zero / "runs" / "filament" / "source_arrays.json"
    sa = json.loads(sa_path.read_bytes())
    fd = sa["arrays"]["f0-frames-orientation-s0"]
    fd["shape"] = [3, 0, 4]
    fd["index_maps"]["point"] = []
    fd["chunks"][0]["source"]["byte_length"] = 0
    sa_path.write_bytes(json.dumps(sa).encode())
    assert "curve.material" in {item["code"] for item in V.check(mut_zero)["problems"]}
    # Domain-track entries whose element count differs from their epoch's (e.g. 4 points where e0
    # has 3) must not have their rows or material coordinates read (no spurious unit.norm or extra
    # curve.material alongside the count mismatch; FOR_THE_LEAD.md 1.7 Q5 / D487).
    mut_over_frames = tmp_path / "frames-over-points"
    assert write(mut_over_frames, filament())["problems"] == []
    sa_path = mut_over_frames / "runs" / "filament" / "source_arrays.json"
    bin_path = mut_over_frames / "runs" / "filament" / "data" / "arrays.bin"
    sa = json.loads(sa_path.read_bytes())
    raw_bin = bin_path.read_bytes()
    extra_frames = np.tile([2.0, 2.0, 2.0, 2.0], (3, 4, 1)).astype("<f8").tobytes()
    offset = len(raw_bin)
    raw_bin += extra_frames
    bin_path.write_bytes(raw_bin)
    fd = sa["arrays"]["f0-frames-orientation-s0"]
    res = sa["resources"][fd["chunks"][0]["source"]["resource"]]
    res["byte_length"], res["sha256"] = len(raw_bin), hashlib.sha256(raw_bin).hexdigest()
    fd["shape"] = [3, 4, 4]
    fd["index_maps"]["point"] = ["a0", "a1", "a2", "a3"]
    fd["chunks"][0]["source"]["byte_offset"] = offset
    fd["chunks"][0]["source"]["byte_length"] = len(extra_frames)
    sa_path.write_bytes(json.dumps(sa).encode())
    assert {item["code"] for item in V.check(mut_over_frames)["problems"]} == {"curve.material"}
    mut_over_mat = tmp_path / "material-over-points"
    assert write(mut_over_mat, filament())["problems"] == []
    sa_path = mut_over_mat / "runs" / "filament" / "source_arrays.json"
    bin_path = mut_over_mat / "runs" / "filament" / "data" / "arrays.bin"
    sa = json.loads(sa_path.read_bytes())
    raw_bin = bin_path.read_bytes()
    extra_mat = np.array([0.0, 1.0, 2.0, 0.5], dtype="<f8").tobytes()  # decreasing 4th element
    offset = len(raw_bin)
    raw_bin += extra_mat
    bin_path.write_bytes(raw_bin)
    md = sa["arrays"]["f0-line-material-s0"]
    res = sa["resources"][md["chunks"][0]["source"]["resource"]]
    res["byte_length"], res["sha256"] = len(raw_bin), hashlib.sha256(raw_bin).hexdigest()
    md["shape"] = [4]
    md["index_maps"]["point"] = ["a0", "a1", "a2", "a3"]
    md["chunks"][0]["row_count"] = 4
    md["chunks"][0]["source"]["byte_offset"] = offset
    md["chunks"][0]["source"]["byte_length"] = len(extra_mat)
    sa_path.write_bytes(json.dumps(sa).encode())
    assert {item["code"] for item in V.check(mut_over_mat)["problems"]} == {"track.epoch"}


# ------------------------------------------------------------------ 10. capabilities


def test_each_capability_is_worked_out_from_what_a_run_holds(tmp_path):
    folder = tmp_path / "three"
    runs = [amended(filament(), representations=SEE_THROUGH), sheet(), body()]
    assert write(folder, runs=runs)["problems"] == []
    wanted = {
        # A curve's kind and its material frames'; a quantity on its points; a tube seen through.
        "filament": [
            "curve_geometry@1",
            "curve_quantity@1",
            "material_frames@1",
            "raw_binary@1",
            "shape_forms@1",
        ],
        # A surface's kind alone (no track lies on it); a cell's quantity; a division's lives
        # and event.
        "sheet": [
            "entity_quantity@1",
            "events@1",
            "lifetimes@1",
            "raw_binary@1",
            "sheet_geometry@1",
        ],
        # A moving surface; quantities on faces and on vertices; a cylinder.
        "body": [
            "raw_binary@1",
            "shape_forms@1",
            "sheet_geometry@1",
            "surface_quantity@1",
        ],
    }
    for run, capabilities in wanted.items():
        assert entries(folder, run)[1]["required_capabilities"] == capabilities, run
    assert entries(folder, "filament")[1]["representations"] == SEE_THROUGH  # As declared.
    manifest = json.loads((folder / C.MANIFEST_FILE).read_bytes())
    assert manifest["required_capabilities"] == ["raw_binary@1"]  # What every run requires.
    # Cross-language contract registry parity (0.001 s, host-only): catches drift between
    # src/cells/records/spatial_replay_contract.py and visualizer/schema/spatial_replay/registry.json.
    registry = ROOT / "visualizer" / "schema" / "spatial_replay" / "registry.json"
    if registry.is_file():
        published = json.loads(registry.read_text(encoding="utf-8"))
        engine_names = json.loads(json.dumps(C.names()))
        assert published == engine_names
        first_cap = next(iter(published["capabilities"]))
        planted = {
            **published,
            "capabilities": {k: v for k, v in published["capabilities"].items() if k != first_cap},
        }
        assert planted != engine_names


# ------------------------------------------------------------------ 11. members and junctions


def index_of(folder, run, array_id):
    d = descriptors(folder, run)[array_id]
    return d["axes"], d["shape"], d["index_maps"]


def test_members_and_junctions_are_written_and_their_capabilities_worked_out(tmp_path):
    folder = tmp_path / "joined"
    assert write(folder, joined())["problems"] == []
    tracks, view = entries(folder, "joined")
    index = descriptors(folder, "joined")
    # The members' axis: last, as long as the list, not mapped; no mask (nothing is missing). No
    # entity axis is mapped either (revision 2.0, step 4): its places are the track's entity_ids.
    s0, s1 = (entry["arrays"] for entry in tracks["amount"])
    d = index[s0["value"]]
    assert (d["axes"], d["shape"], d["index_maps"]) == (
        ["sample", "entity", "member"],
        [3, 2, 3],
        {},
    )
    assert "validity" not in s0 and "validity" not in s1
    # By hand: member m of cell k holds k + m/4 + t; the row at 0.5 s is in both segments.
    assert stored(folder, s0["value"], "joined")[1].tolist() == [
        [0.25, 0.5, 0.75],
        [1.25, 1.5, 1.75],
    ]
    assert stored(folder, s1["value"], "joined")[0].tolist() == [[0.5, 0.75, 1.0], [1.5, 1.75, 2.0]]
    # The junctions as declared: their relationships, the signed flow, the segment.
    assert view["relationships"][:2] == [
        {"kind": "junction_from", "from": "j0", "to": "c0", "intervals": ALWAYS},
        {"kind": "junction_to", "from": "j0", "to": "c1", "intervals": ALWAYS},
    ]
    assert view["representations"] == [SEAM]
    flow = [field for field in view["tracks"] if field["track_id"] == "flow"][0]
    assert flow["quantity"]["directed"] == "from_to"
    assert (
        stored(folder, tracks["flow"][1]["arrays"]["value"], "joined").tolist() == [[1.0, 2.0]] * 3
    )
    assert view["required_capabilities"] == [
        "entity_quantity@1",
        "junctions@1",
        "quantity_members@1",
        "raw_binary@1",
    ]
    # Each capability from each of the four alone, worked out from the run's files (a sign alone,
    # on junctions none of whose relationships is given, the validator refuses after).
    base = ["entity_quantity@1", "raw_binary@1"]
    for keep, more in (
        ((), []),
        (("members",), ["quantity_members@1"]),
        (("relationships",), ["junctions@1"]),
        (("directed",), ["junctions@1"]),
        (("segment",), ["junctions@1"]),
    ):
        assert rec.run_files(joined(keep=keep))[2] == sorted(base + more), keep
    # Members on a surface's faces, epoch by epoch: the body's value on face f, f + 10t, given as
    # two members, f + 10t and its negative, [rows, face, member].
    base = body()
    two = {
        **base.tracks[1].fields,
        "quantity": {**base.tracks[1].fields["quantity"], "members": MEMBERS[:2]},
    }
    value = {e: np.stack([v, -v], axis=-1) for e, v in base.tracks[1].values["value"].items()}
    tracks = (
        base.tracks[0],
        rec.Track(two, {"value": value}, base.tracks[1].interpolation, "after"),
        base.tracks[2],
    )
    folder = tmp_path / "body"
    assert write(folder, rec.Run(**{**vars(base), "tracks": tracks}))["problems"] == []
    face0, face1 = (entry["arrays"] for entry in entries(folder, "body")[0]["b0-face"])
    assert index_of(folder, "body", face1["value"]) == (["sample", "face", "member"], [3, 4, 2], {})
    assert stored(folder, face1["value"], "body")[0].tolist() == [
        [5, -5],
        [6, -6],
        [7, -7],
        [8, -8],
    ]
    assert stored(folder, face0["validity"], "body").tolist() == [[1, 1], [1, 1], [0, 0]]
    assert "quantity_members@1" in entries(folder, "body")[1]["required_capabilities"]


# ------------------------------------------------------------------ 12. parameters and comparisons


def test_parameters_and_comparisons_are_written_as_given(tmp_path):
    def manifest_of(name):
        return json.loads((tmp_path / name / "experiment_package.json").read_bytes())

    # A producer that states no comparison: both lists are written, the comparisons empty, and
    # each run gives its parameters; a run that gives none an empty object.
    assert write(tmp_path / "plain")["problems"] == []
    manifest = manifest_of("plain")
    assert [manifest["parameters"], manifest["comparisons"]] == [[CUT], []]
    assert [manifest["runs"][0]["parameters"], "replicate" in manifest["runs"][0]] == [
        {"cut_s": 0.5},
        False,
    ]
    assert write(tmp_path / "bare", filament(), parameters=[])["problems"] == []
    assert manifest_of("bare")["runs"][0]["parameters"] == {}
    # Two repeats of one case and a third case at twice the gain, with a sweep over the gain:
    # written as given, each repeat with its number, and nothing worked out.
    given = {"cut_s": 0.5, "gain": 1.0}
    runs = [replace(toy(), run_id=f"toy-{k}", replicate=k, parameters=given) for k in (0, 1)]
    doubled = {"run_id": "b", "case_id": "b", "parameters": given | {"gain": 2.0}}
    sweep = SWEEP | {"label": "Across the gain", "parameter_ids": ["gain"]}
    arguments = dict(parameters=[CUT, GAIN], comparisons=[sweep])
    report = write(tmp_path / "sweep", runs=[*runs, replace(toy(), **doubled)], **arguments)
    assert report["problems"] == []
    manifest = manifest_of("sweep")
    assert [manifest["parameters"], manifest["comparisons"]] == [[CUT, GAIN], [sweep]]
    assert [
        (e["run_id"], e.get("replicate"), e["parameters"]["gain"]) for e in manifest["runs"]
    ] == [
        ("toy-0", 0, 1.0),
        ("toy-1", 1, 1.0),
        ("b", None, 2.0),
    ]
    # Planted: the third case at the gain of the first, which gives the sweep one point twice.
    # Refused before anything is written.
    same = replace(toy(), **doubled | {"parameters": given})
    with pytest.raises(rec.RecordingRefused, match="gives the same point as another"):
        write(tmp_path / "twice", runs=[*runs, same], **arguments)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bare", "plain", "sweep"]
    # What models a part (revision 2.0, step 8; about 0.1 s more): a physical approximation given
    # as arguments, its pieces and its numbers as it ran as tuples, written as the contract has it.
    assert write(tmp_path / "modelled", modelled())["problems"] == []
    view = json.loads((tmp_path / "modelled" / "runs" / "toy" / "view.json").read_bytes())
    entry = view["detail"]["physical_approximation"][1]
    assert [entry["label"], entry["pieces"], entry["parameters"], entry["reads"]] == [
        "The toy's rule",
        [{"id": "example.model.toyRule@1", "role": "model"}],
        [{"parameter_id": "cut_s", "value": 0.5, "source": "Invented: the toy's own cut"}],
        {"tracks": ["setting"]},
    ]


def test_a_document_of_hints_is_written_beside_the_manifest_that_names_it(tmp_path):
    # Revision 2.0, step 7 (about 0.1 s): the producer's hints, written as presentation.json with
    # the format and the version the recorder adds, named in the manifest, and passed by the
    # validator with no note. Its refusals are rows of the table of refusals above.
    report = write(tmp_path / "hinted", presentation=HINTS)
    assert [report["problems"], report["notes"]] == [[], []]
    written = json.loads((tmp_path / "hinted" / C.PRESENTATION_FILE).read_bytes())
    head = {"format": C.PRESENTATION_FORMAT, "schema_version": C.SCHEMA_VERSION}
    assert written == head | HINTS
    manifest = json.loads((tmp_path / "hinted" / C.MANIFEST_FILE).read_bytes())
    assert manifest["presentation"] == {"file": C.PRESENTATION_FILE}
    # The opening, from the manifest alone, as the reader works it out: the run named; with none
    # named, the first two runs, and the first that is not a refused pick holds the time.
    runs = manifest["runs"]
    assert C.presentation_wrong(written, manifest, runs, [])[1]["run_id"] == "toy"
    assert C.opening_of(manifest, runs, [])["arms"] == [
        {"case_id": "toy", "run_id": "toy", "refused": False}
    ]
    # A package with no hints is the bytes it was: no file, and no field in the manifest.
    write(tmp_path / "plain")
    assert not (tmp_path / "plain" / C.PRESENTATION_FILE).exists()
    assert "presentation" not in json.loads((tmp_path / "plain" / C.MANIFEST_FILE).read_bytes())


def test_the_four_additions_to_an_opening_are_written_as_given(tmp_path):
    # The four additions the lead approved on 10 December 2026 (about 0.03 s: two runs written). The
    # level on its grid (one layer along z) drawn as a slice and a level surface, the exchange of
    # e0, and e0's card open; and in a population, the trails of member 1, whose population's
    # places are recorded, with its card. Each is written as given, and the validator passes the
    # document with no note; what one run cannot give of them is no breach there (added_left).
    opening = {"fields": [{"field_id": "level", "drawn": ["slice", "level"]}]}
    opening |= {"exchange": {"track_id": "uptake", "entity_id": "e0"}, "select": "e0"}
    crowd = {"trails_of": "swarm:1", "select": "swarm:1"}
    views = {}
    for run, given in ((exchanged(), opening), (swarm(), crowd)):
        report = write(tmp_path / run.run_id, run, presentation={"opening": given})
        assert [report["problems"], report["notes"]] == [[], []], run.run_id
        written = json.loads((tmp_path / run.run_id / C.PRESENTATION_FILE).read_bytes())
        assert written["opening"] == given
        views[run.run_id] = entries(tmp_path / run.run_id, run.run_id)[1]
        assert C.added_left(given, views[run.run_id]) == []
    assert [C.field_ways(views["toy"], "level"), C.field_ways(views["swarm"], "level")] == [
        ["slice", "level"],
        None,
    ]


def test_a_document_nests_at_most_64_deep(tmp_path):
    # O28, the lead's cap of 10 December 2026 (about 0.05 s: one toy written, and its manifest and
    # its view each given a list nested to five depths, read again). A document 64 deep is read as
    # one 2 deep is; 65 deep, and far past where the validator stopped before (3,000 and 20,000),
    # it is json.invalid, said, and nothing throws. Depth counts containers, the document's own
    # object among them: {} and [] are 1 deep, [[1]] 2. Brackets in a string count for nothing.
    assert [C.nests_past("[" * n + "]" * n) for n in (64, 65)] == [False, True]
    assert not C.nests_past('[' * 63 + '"[[\\"[{"' + ']' * 63)
    assert C.nests_past('{"a": "\\\\", "b": ' + "[" * 64 + "]" * 64 + "}")
    write(tmp_path / "toy")
    found = {}
    for document in (C.MANIFEST_FILE, "runs/toy/view.json"):
        for depth in (2, 64, 65, 3000, 20000):
            folder = tmp_path / f"{len(found):02d}"
            folder.mkdir()
            for path in (tmp_path / "toy").rglob("*"):
                if path.is_file():
                    target = folder / path.relative_to(tmp_path / "toy")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(path.read_bytes())
            text = (folder / document).read_text()
            deep = "[" * (depth - 1) + "]" * (depth - 1)
            (folder / document).write_text(text.replace("{", '{"deep": ' + deep + ", ", 1))
            report = V.check(folder)
            codes = {item["code"] for item in report["problems"]}
            found[(document, depth)] = codes, any(document in i["says"] for i in report["problems"])
    for document in (C.MANIFEST_FILE, "runs/toy/view.json"):
        assert found[(document, 64)] == found[(document, 2)], document
        for depth in (65, 3000, 20000):
            codes, named = found[(document, depth)]
            assert "json.invalid" in codes and named, (document, depth, codes)


def test_an_exchange_whose_entities_are_not_held_is_said_and_not_read(tmp_path):
    # B1 of the lead's review of 10 December 2026 (about 0.1 s: one exchange written, read again
    # eight times): an exchange track whose entity_ids is missing, null, a number, true, words, an
    # object, or names no declared entity is track.entity, and its rows are not read; before, the
    # validator threw (KeyError, TypeError) where it counted the bodies of such a track. Its arrays
    # are given no place along their entity axis, so that they fit a track of no entities and its
    # entries reach the reading of its rows, as the review's reproducers have them.
    write(tmp_path / "taken", exchanged())
    view_path = tmp_path / "taken" / "runs" / "toy" / "view.json"
    index_path = view_path.parent / "source_arrays.json"
    index = json.loads(index_path.read_bytes())
    tracks = json.loads(view_path.read_bytes())["tracks"]
    for segment in next(t for t in tracks if t["kind"] == "exchange")["segments"]:
        for key in segment["arrays"].values():
            index["arrays"][key]["shape"][1] = 0
            for chunk in index["arrays"][key]["chunks"]:
                chunk["source"]["byte_length"] = 0
    index_path.write_text(json.dumps(index, indent=1) + "\n")
    text = view_path.read_text()
    for given in ("missing", None, 5, True, "", "ab", {}, ["nobody"]):
        view = json.loads(text)
        track = next(t for t in view["tracks"] if t["kind"] == "exchange")
        if given == "missing":
            del track["entity_ids"]
        else:
            track["entity_ids"] = given
        view_path.write_text(json.dumps(view, indent=1) + "\n")
        codes = {item["code"] for item in V.check(tmp_path / "taken")["problems"]}
        assert codes == {"track.entity"}, (given, codes)


def bounded(code, seconds=10.0, memory=2 << 30, cpu_seconds=None):
    """Run Python `code` in a child process held to `seconds` wall time, `memory` bytes of address
    space, and optional `cpu_seconds` of CPU time: its stdout, or None where it ran past a bound."""
    import math
    import resource

    cpu_limit = None if cpu_seconds is None else int(math.ceil(cpu_seconds))

    def limit():
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        if cpu_limit is not None:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))

    env = {"PYTHONPATH": str(Path(C.__file__).resolve().parents[2])}
    try:
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=seconds,
            preexec_fn=limit, env=env,
        )
    except subprocess.TimeoutExpired:
        return None
    return done.stdout if done.returncode == 0 else None


def test_the_bricks_of_an_array_of_no_rows_are_not_all_made(tmp_path):
    # B2 of the lead's review of 10 December 2026 (about 0.1 s: one child process): an array of no
    # rows cut into bricks of one cell over a grid of 2000 cells an axis. Its layout is held with
    # no brick made (a run's bricks are made as it is read): sound with no chunk, and with one,
    # "rows". Before, bricks_wrong built every brick of the grid, eight billion lists, and the
    # child ran past its 2 GiB or its 10 s.
    code = (
        "from cells.records import spatial_replay_validate as V\n"
        "print(V.bricks_wrong(0, [2000] * 3, [1] * 3, 4, []))\n"
        "print(V.bricks_wrong(0, [2000] * 3, [1] * 3, 4, [{'row_start': 0}])[0])\n"
    )
    assert bounded(code) == "None\nrows\n"
    # F1 of the search the review asked for (about 0.7 s more): a sound run of 60,000 bricks, each
    # held once against the bricks before it in a set (a list scanned for each ran past 30 s).
    code = (
        "from cells.records import spatial_replay_validate as V\n"
        "chunks = [{'row_start': 0, 'row_count': 1, 'brick': [0, 0, i], 'byte_length': 4}\n"
        "          for i in range(60000)]\n"
        "print(V.bricks_wrong(1, [1, 1, 60000], [1, 1, 1], 4, chunks))\n"
    )
    assert bounded(code) == "None\n"


def checked_in_child(folder, memory=2 << 30, seconds=10.0):
    """V.check of `folder` in a bounded child: its codes, or None where it ran past the bound."""
    code = (
        "from cells.records import spatial_replay_validate as V\n"
        f"report = V.check({str(folder)!r})\n"
        "print(sorted({item['code'] for item in report['problems']}), len(report['problems']))\n"
    )
    return bounded(code, seconds=seconds, memory=memory)


# The seconds each walk's part is given in the child of the walks' test.
WALKS_LIMIT = 2.0


def walked_in_child(folders, seconds=WALKS_LIMIT, memory=2 << 30):
    """V.check of each of `folders` in one bounded child, each held to `seconds` of its own (a
    signal, raising what the validator's handlers do not catch): for each, its codes, how many
    problems, and the last words of the last; or "late", or "memory"."""
    code = (
        "import signal\n"
        "from cells.records import spatial_replay_validate as V\n"
        "class Late(BaseException):\n"
        "    pass\n"
        "def late(*_):\n"
        "    raise Late\n"
        "signal.signal(signal.SIGALRM, late)\n"
        f"for folder in {[str(folder) for folder in folders]!r}:\n"
        f"    signal.setitimer(signal.ITIMER_REAL, {seconds})\n"
        "    try:\n"
        "        problems = V.check(folder)['problems']\n"
        "        said = sorted({item['code'] for item in problems}), len(problems)\n"
        "        said = (*said, problems[-1]['says'][-24:] if problems else '')\n"
        "    except Late:\n"
        "        said = 'late'\n"
        "    except MemoryError:\n"
        "        said = 'memory'\n"
        "    signal.setitimer(signal.ITIMER_REAL, 0)\n"
        "    print(said)\n"
    )
    said = bounded(code, seconds=seconds * len(folders) + 10, memory=memory)
    return None if said is None else said.splitlines()


def test_walks_cost_their_counts_not_their_products(tmp_path):
    # The searches the lead's review asked for, 10 December 2026: walks that cost the product of
    # two counts a document sets, within its caps. Every part is a toy checked in one child, each
    # given WALKS_LIMIT (2 s) of its own, which before its mend it runs past (6 s or more, measured
    # at these sizes on one core), or runs out of the child's 2 GiB, or says other words; each
    # says what it said before. Two parts that hold memory have a child of their own.
    walks = {}
    # F14: a sweep over 3,000 cases, each its own run whose documents are not there; each case's
    # point is held once in a set (each against every earlier point).
    write(tmp_path / "sweep")
    path = tmp_path / "sweep" / C.MANIFEST_FILE
    manifest = json.loads(path.read_bytes())
    first = manifest["runs"][0]
    manifest["parameters"] = [{"parameter_id": "p", "label": "p", "unit": "1"}]
    manifest["runs"] = [
        dict(first, run_id=f"r{k}", case_id=f"c{k}", parameters={"p": k},
             view=f"runs/r{k}/view.json", source_arrays=f"runs/r{k}/source_arrays.json")
        for k in range(3000)
    ]
    sweep = {"comparison_id": "s", "kind": "sweep", "label": "s", "says": "s"}
    sweep["parameter_ids"] = ["p"]
    manifest["comparisons"] = [{**sweep, "cases": [f"c{k}" for k in range(3000)]}]
    path.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    walks["sweep"] = "(['path.missing'], 6000, 'rrays.json is not there.')"
    # F10: the toy's stream `set` of 25,000 times with `setting` held on it, and 1,250 exact
    # events, each breaking `setting` at one of its samples; each stream's times and starts made
    # once (each time of the segment scanned for each event).
    run = toy()
    times = np.linspace(0.0, 1.0, 25000)
    streams = (run.streams[0], rec.Stream("set", "The toy's setting", times))
    setting = {"value": np.ones((25000, 1))}
    tracks = tuple(
        replace(t, values=setting) if t.fields["track_id"] == "setting" else t for t in run.tracks
    )
    change = {"control": "setting", "from": 1.0, "to": 1.0}
    breaks = [{"track_id": "setting", "continuous": False}]
    events = tuple(
        dict(run.events[0], event_id=f"e{k}", state_change=change, continuity=breaks,
             timing={"kind": "exact", "time_s": float(times[20 * k - 10]), "sequence": 0})
        for k in range(1, 1251)
    )
    write(tmp_path / "events", replace(run, streams=streams, tracks=tracks, events=events))
    walks["events"] = "([], 0, '')"
    # B6 of the bounds round's search: 6,000 more entries of `setting` naming no segment, and an
    # event that breaks it 6,000 times where it has no sample; a track's held entries made once
    # (each break walked every entry).
    write(tmp_path / "entries")
    view_path = next((tmp_path / "entries" / "runs").glob("*/view.json"))
    view = json.loads(view_path.read_bytes())
    setting = next(track for track in view["tracks"] if track["track_id"] == "setting")
    setting["segments"] += [{"segment_id": "zz"}] * 6000
    view_path.write_text(json.dumps(view) + "\n")
    events_path = next((tmp_path / "entries" / "runs").glob("*/events.json"))
    said = json.loads(events_path.read_bytes())
    said["events"][0]["continuity"] = [{"track_id": "setting", "continuous": False}] * 6000
    said["events"][0]["timing"] = {"kind": "exact", "time_s": 0.123456789, "sequence": 0}
    events_path.write_text(json.dumps(said) + "\n")
    walks["entries"] = "(['event.boundary', 'track.segment'], 12000, ' boundary is one number.')"
    # The limit of an id (C.ID_LIMIT, agreed by the lead on 11 December 2026; found by the bounds
    # round's final sweep): `setting` named by a million characters, with those
    # 6,000 entries, is track.id once (each entry's sentence quoted the id).
    write(tmp_path / "long")
    long_view = next((tmp_path / "long" / "runs").glob("*/view.json"))
    setting["track_id"] = "s" * 1_000_000
    long_view.write_text(json.dumps(view) + "\n")
    long_view.with_name("events.json").write_text(json.dumps({**said, "events": []}) + "\n")
    walks["long"] = "(['track.id'], 1, '3] has no id of its own.')"
    # B5 of the bounds round's search: 3,000 more segments of the first stream, each only a
    # support at a tiny start, and an event at 1e299 that breaks a track on it 3,000 times, every
    # distance 1e299; the starts at the least distance found as one run on each side by bisect
    # (each break walked every start).
    write(tmp_path / "ties")
    view_path = next((tmp_path / "ties" / "runs").glob("*/view.json"))
    view = json.loads(view_path.read_bytes())
    view["time"]["end_s"] = 1e300
    view["completion"]["valid_intervals"] = [{"start_s": 0.0, "end_s": 1e300}]
    stream = view["streams"][0]
    stream["segments"] += [
        {"segment_id": f"j{k}", "support": {"start_s": (k + 1) * 1e-6}} for k in range(3000)
    ]
    track = next(t for t in view["tracks"] if t.get("stream_id") == stream["stream_id"])
    view_path.write_text(json.dumps(view) + "\n")
    events_path = next((tmp_path / "ties" / "runs").glob("*/events.json"))
    said = json.loads(events_path.read_bytes())
    said["events"][0]["continuity"] = [{"track_id": track["track_id"], "continuous": False}] * 3000
    said["events"][0]["timing"] = {"kind": "exact", "time_s": 1e299, "sequence": 0}
    events_path.write_text(json.dumps(said) + "\n")
    walks["ties"] = "(['event.boundary', 'view.field'], 6000, ' boundary is one number.')"
    # F13: an index of 5,500 arrays that are no descriptors and, under another key, 5,500 numbers
    # too large for 64 bits; each problem held against the places not finite of its document part
    # by part (each against each place).
    write(tmp_path / "finite")
    index_path = next((tmp_path / "finite" / "runs").glob("*/source_arrays.json"))
    index = json.loads(index_path.read_bytes())
    index["arrays"].update({f"j{k}": 0 for k in range(5500)})
    text = json.dumps(index, separators=(",", ":"))
    index_path.write_text(text[:-1] + ',"zz":[' + ",".join(["1e400"] * 5500) + "]}\n")
    walks["finite"] = "(['array.descriptor'], 5500, 'd axes, with its chunks.')"
    # F5: a chain of 7,000 frames, each the child of the one before; one walk up the chain settles
    # every frame on it (each frame walked the whole chain). Sound.
    write(tmp_path / "frames")
    view_path = next((tmp_path / "frames" / "runs").glob("*/view.json"))
    view = json.loads(view_path.read_bytes())
    still = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
    chain = [
        {"frame_id": f"f{k}", "parent_frame_id": f"f{k - 1}" if k else "world", "static": still,
         "origin": INVENTED}
        for k in range(7000)
    ]
    view_path.write_text(json.dumps({**view, "frames": chain}, separators=(",", ":")) + "\n")
    walks["frames"] = "([], 0, '')"
    # B7 of the bounds round's search: a chain of 1,500 frames whose first names a parent of 3 MB
    # that is not declared; the stop is quoted once, as far as a sentence is said, in the words each
    # frame's sentence had (each frame quoted it whole).
    write(tmp_path / "stop")
    stopped = [dict(frame) for frame in chain[:1500]]
    stopped[0]["parent_frame_id"] = "p" * 3_000_000
    stop_path = tmp_path / "stop" / view_path.relative_to(tmp_path / "frames")
    stop_path.write_text(json.dumps({**view, "frames": stopped}, separators=(",", ":")) + "\n")
    walks["stop"] = "(['frame.parent'], 1500, 'pppppppppppppppppppp ...')"
    # F6, agreed by the lead: a view given a key of 500,000 characters over 3,000 paths of a
    # machine, and another over 3,000 numbers too large for 64 bits. Places are carried as their
    # parts, and at most C.PLACES_LIMIT paths of a machine are written: 16 said and one last line
    # (each place written whole ran past the child's 2 GiB).
    write(tmp_path / "places")
    view_path = next((tmp_path / "places" / "runs").glob("*/view.json"))
    text = view_path.read_text().rstrip()
    long = "x" * 500_000
    paths = ",".join(['"/home/u"'] * 3000)
    numbers = ",".join(["1e400"] * 3000)
    view_path.write_text(f'{text[:-1]},"a{long}":[{paths}],"b{long}":[{numbers}]}}\n')
    walks["places"] = "(['machine.path'], 17, 'd each (at most 16 are).')"
    # The 16 said are those the reader says, an object's array indexes first (A3 of the bounds
    # round's search): "/home/x" holding a number not finite, written before keys 0 to 15 that each
    # hold a path, is said in the last line, and so is not value.finite (each validator said its
    # own first 16, and the tools' value.finite was said by the tools alone).
    write(tmp_path / "order")
    view_path = next((tmp_path / "order" / "runs").glob("*/view.json"))
    text = view_path.read_text().rstrip()
    paths = ",".join(f'"{k}":"/home/y"' for k in range(16))
    view_path.write_text(f'{text[:-1]},"z":{{"/home/x":1e400,{paths}}}}}\n')
    walks["order"] = "(['machine.path'], 17, 'd each (at most 16 are).')"
    # And every place of a number not finite is kept, as its parts, and held against the fields
    # said part by part (finite_under): 20 arrays that are each a list of one such number, and one
    # of 3,000 under a key of 500,000 characters, each value.finite where it is declared (at
    # most C.PLACES_LIMIT kept left the rest their own code; each written whole, past 2 GiB).
    write(tmp_path / "over")
    index_path = next((tmp_path / "over" / "runs").glob("*/source_arrays.json"))
    index = json.loads(index_path.read_bytes())
    index["arrays"].update({f"j{k}": "@" for k in range(20)}, **{f"k{long}": "@@"})
    text = json.dumps(index, separators=(",", ":")).replace('"@@"', f"[{numbers}]")
    index_path.write_text(text.replace('"@"', "[1e400]") + "\n")
    walks["over"] = "(['value.finite'], 21, ' where a number is read.')"
    said = walked_in_child([tmp_path / name for name in walks])
    assert said == list(walks.values()), said
    # A5 of the bounds round's search (one child of 104 MiB): a segment's times searched where
    # they are kept, in their increasing order, with no set made of them: 1,000,000 times and one
    # event at one of them, sound (a set of every time: past the child's memory).
    times = np.linspace(0.0, 1.0, 1_000_000)
    streams = (run.streams[0], rec.Stream("set", "The toy's setting", times))
    setting = {"value": np.ones((1_000_000, 1))}
    tracks = tuple(
        replace(t, values=setting) if t.fields["track_id"] == "setting" else t for t in run.tracks
    )
    timing = {"kind": "exact", "time_s": float(times[500_000]), "sequence": 0}
    events = (dict(events[0], timing=timing),)
    write(tmp_path / "many", replace(run, streams=streams, tracks=tracks, events=events))
    assert checked_in_child(tmp_path / "many", memory=104 << 20) == "[] 0\n"
    # C1 of the bounds round's search (one child of 144 MiB): only a document that holds a number
    # not finite is kept, and its places are found where a problem is said of it: the view given a
    # million of them under a key read by nothing, sound (every place kept for the whole check: past
    # the child's memory).
    write(tmp_path / "kept")
    path = next((tmp_path / "kept" / "runs").glob("*/view.json"))
    many = ",".join(["1e400"] * 1_000_000)
    path.write_text(f'{path.read_text().rstrip()[:-1]},"zz":[{many}]}}\n')
    assert checked_in_child(tmp_path / "kept", memory=144 << 20) == "[] 0\n"


def test_an_id_past_the_limit_is_refused_once_and_written_nowhere(tmp_path):
    # D1 of the lead's review of the combined head, 11 December 2026 (about 1.1 s, one child of
    # 512 MiB, each toy given 2 s of its own): an array's id and an entity's id are held to
    # C.ID_LIMIT characters too, each of its own looser words, and past it are refused once,
    # neither written into the place or the sentence of the problems of its children. An array
    # whose id is a megabyte and whose 1,000 chunks locate nothing is array.descriptor once (each
    # chunk's place held the id: past the child's memory); an entity whose id is a megabyte and
    # whose track's 1,000 entries each sample it outside its life is entity.id once, and enters
    # neither the entities nor the lives, so its track names no declared entity (each entry's
    # place held the id: past the child's memory). D3 of the lead's check of af190ff14, 11
    # December 2026: nor does it stand among the entities a track is held against, so a track on
    # it is track.entity once, which quotes no entity, and its rows are not read: a direction
    # track on it whose 1,000 rows are each not of unit length (each row's sentence quoted the id:
    # past 2 s at af190ff14), and the quantity track above (entity.id alone before). Each entry of
    # a track that names no declared entity is held to a track of none, as before: track.array,
    # quoting its array and the track, each of the 1,000.
    write(tmp_path / "array")
    index_path = next((tmp_path / "array" / "runs").glob("*/source_arrays.json"))
    index = json.loads(index_path.read_bytes())
    key = "a" * 1_000_000
    index["arrays"][key] = {
        "array_id": key, "dtype": "uint8", "byte_order": "little", "order": "C", "shape": [1000],
        "axes": ["x"], "index_maps": {},
        "chunks": [{"row_start": k, "row_count": 1} for k in range(1000)],
    }
    index_path.write_text(json.dumps(index, separators=(",", ":")) + "\n")
    long_entity_toy(tmp_path / "entity", "quantity")
    long_entity_toy(tmp_path / "direction", "direction")
    folders = [tmp_path / "array", tmp_path / "entity", tmp_path / "direction"]
    said = walked_in_child(folders, memory=512 << 20)
    last = "': an id has at most 256.')"
    entity = f"(['entity.id', 'track.array', 'track.entity'], 1002, {last}"
    assert said == [f"(['array.descriptor'], 1, {last}", entity, entity], said


def long_entity_toy(folder, kind):
    """A toy whose view declares an entity of an id of a megabyte, and a track of `kind` on it over
    a stream of 1,000 one-row segments: a quantity sampled outside the entity's life, or a
    direction whose every row is [2, 0, 0], not of unit length (D1d of the lead's review of the
    combined head, and D3 of its check of af190ff14)."""
    write(folder)
    run = next((folder / "runs").glob("*"))
    names = ("view.json", "source_arrays.json")
    view, index = (json.loads((run / name).read_bytes()) for name in names)
    named = "e" * 1_000_000
    direction = kind == "direction"
    life = {"birth_s": None, "death_s": None} if direction else {"birth_s": 0.9, "death_s": 1.0}
    view["entities"].append(
        {"id": named, "label": "Big", "type": "example.body", "instance_kind": "individual",
         "lifetime": life}
    )
    needs = ["direction@1"] if direction else ["lifetimes@1"]
    required = view["required_capabilities"]
    required += [name for name in needs if name not in required]
    if direction:
        value = ([1, 1, 3], ["sample", "entity", "xyz"], (2.0, 0.0, 0.0))
    else:
        value = ([1, 1], ["sample", "entity"], (1.0,))
    data, segments, entries = bytearray(), [], []
    for k in range(1000):
        time = k * 1e-4
        made = ((f"et{k}", ([1], ["sample"], (time,))), (f"ev{k}", value))
        for name, (shape, axes, numbers) in made:
            source = {"kind": "raw", "resource": "data/e.bin", "byte_offset": len(data)}
            source["byte_length"] = 8 * len(numbers)
            data += struct.pack(f"<{len(numbers)}d", *numbers)
            chunk = {"source": source, "row_start": 0, "row_count": 1}
            chunk.update(time_min_s=time, time_max_s=time)
            if name.startswith("ev") and not direction:
                chunk.update(value_min=1.0, value_max=1.0)
            maps = {"xyz": ["x", "y", "z"]} if "xyz" in axes else {}
            index["arrays"][name] = {
                "array_id": name, "dtype": "float64", "byte_order": "little", "order": "C",
                "shape": shape, "axes": axes, "index_maps": maps, "chunks": [chunk],
            }
        support = {"start_s": time, "end_s": time, "end_inclusive": True}
        segments.append({"segment_id": f"es{k}", "support": support, "time": f"et{k}"})
        entry = {"segment_id": f"es{k}", "arrays": {"value": f"ev{k}"}}
        entries.append({**entry, "interpolation": {"value": "hold"}})
    (run / "data" / "e.bin").write_bytes(bytes(data))
    digest = hashlib.sha256(data).hexdigest()
    index["resources"]["data/e.bin"] = {"byte_length": len(data), "sha256": digest}
    view["streams"].append({"stream_id": "es", "segments": segments})
    track = {"track_id": "et", "kind": kind, "label": "E", "stream_id": "es",
             "entity_ids": [named], "origin": INVENTED, "segments": entries}
    if direction:
        track["frame_id"] = "world"
    else:
        track["quantity"] = {"meaning": "m", "unit": "1", "role": "state"}
    view["tracks"].append(track)
    for name, document in (("view.json", view), ("source_arrays.json", index)):
        (run / name).write_text(json.dumps(document, separators=(",", ":")) + "\n")


def test_what_a_problem_holds_is_bounded_where_it_is_made(tmp_path):
    # The root of D1 of the lead's review of the combined head, 11 December 2026 (about 0.1 s): a
    # word of a document written whole into each of many problems has cost its length times their
    # count four times. What a problem holds is now bounded where it is made: its sentence cut at
    # SENTENCE_LIMIT (as it was), its place and its file at PLACE_LIMIT, cut to their ends with
    # their length said (bounded_place, which leaves a place so cut as it is); and a namespaced
    # word is held to C.ID_LIMIT. A key of a megabyte of dots that is a path of a machine: its
    # place 920 characters (a megabyte before, and after a cut of each long part alone); an
    # event's kind of 301 characters: event.field (taken before).
    write(tmp_path / "toy")
    view_path = next((tmp_path / "toy" / "runs").glob("*/view.json"))
    text = view_path.read_text().rstrip()
    view_path.write_text(f'{text[:-1]},"/home/{"x." * 500_000}":1}}\n')
    events_path = next((tmp_path / "toy" / "runs").glob("*/events.json"))
    events = json.loads(events_path.read_bytes())
    events["events"][0]["kind"] = "a" * 150 + "." + "b" * 150
    events_path.write_text(json.dumps(events) + "\n")
    problems = V.check(tmp_path / "toy")["problems"]
    places = {item["code"]: item["field"] for item in problems}
    assert set(places) == {"machine.path", "event.field"}, problems
    place = places["machine.path"]
    assert place == f"/home/{'x.' * 221}…(1,000,006 characters)…{'x.' * 224}", place[:500]
    assert V.bounded_place(place) == place


def test_chunks_that_share_bytes_are_refused_before_any_is_read(tmp_path):
    # F3 of the search, agreed by the lead on 10 December 2026 (about 0.2 s, two children): no
    # chunk shares bytes of a data file with another, of its array or another's (neither the
    # recorder nor the packager writes such, and chunks over the same bytes declared 8.4 GB from
    # 2.3 MB on disk). A planted twin of the toy's first time array, first in the index: both
    # chunks are chunk.bounds, from the descriptors, and neither array is read, whichever comes
    # first (A2 of the bounds round's search).
    write(tmp_path / "toy")
    index_path = next((tmp_path / "toy" / "runs").glob("*/source_arrays.json"))
    index = json.loads(index_path.read_bytes())
    twin = {**index["arrays"]["mech-time-s0"], "array_id": "twin"}
    index["arrays"] = {"twin": twin, **index["arrays"]}
    index_path.write_text(json.dumps(index) + "\n")
    code = (
        "from cells.records import spatial_replay_validate as V\n"
        "read = V.Index.read\n"
        "def held(index, key):\n"
        "    assert key not in ('twin', 'mech-time-s0'), key\n"
        "    return read(index, key)\n"
        "V.Index.read = held\n"
        f"report = V.check({str(tmp_path / 'toy')!r})\n"
        "said = [item['field'] for item in report['problems'] if item['code'] == 'chunk.bounds']\n"
        "print(sorted(said))\n"
    )
    assert bounded(code) == "['arrays.mech-time-s0.chunks[0]', 'arrays.twin.chunks[0]']\n"
    # Two chunks that name one member of a .npz are over the same bytes, chunk.bounds both, and
    # neither array read (B2 of the bounds round's search: 16 chunks of one member declared 4 GiB
    # from 261 KB).
    np.savez(index_path.parent / "data" / "m.npz", m=np.zeros(3))
    data = (index_path.parent / "data" / "m.npz").read_bytes()
    index = json.loads(index_path.read_bytes())
    index["arrays"].pop("twin")
    index["resources"]["data/m.npz"] = {
        "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()
    }
    member = {"source": {"kind": "npz_member", "resource": "data/m.npz", "member": "m"}}
    for key in ("n1", "n2"):
        index["arrays"][key] = {
            "array_id": key, "dtype": "float64", "byte_order": "little", "order": "C",
            "shape": [3], "axes": ["x"], "index_maps": {},
            "chunks": [{**member, "row_start": 0, "row_count": 3}],
        }
    index_path.write_text(json.dumps(index) + "\n")
    named = code.replace("('twin', 'mech-time-s0')", "('n1', 'n2')")
    assert bounded(named) == "['arrays.n1.chunks[0]', 'arrays.n2.chunks[0]']\n"
    # And the bytes a run's fields declare are held from their descriptors before any mask or row of
    # them is read (one child, about 0.3 s): the limit made 10 bytes, and reading a present mask or
    # a field's row made to raise, the medium on a grid is size.cap and nothing of it is read.
    write(tmp_path / "medium", grid_medium())
    code = (
        "from cells.records import spatial_replay_contract as C, spatial_replay_validate as V\n"
        "def read(*args, **kwargs):\n"
        "    raise AssertionError('a mask or a row of a field was read')\n"
        "C.FIELDS_LIMIT = 10\n"
        "V.check_present = V.field_rows_held = read\n"
        f"report = V.check({str(tmp_path / 'medium')!r})\n"
        "print(sorted({item['code'] for item in report['problems']}))\n"
    )
    assert bounded(code) == "['size.cap']\n"
    # A level whose value or validity is a list or an object is field.level, as the reader says,
    # and nothing throws (A1 of this round's search: the declared bytes took it into a set).
    view_path = next((tmp_path / "medium" / "runs").glob("*/view.json"))
    view = json.loads(view_path.read_bytes())
    entry = next(track for track in view["tracks"] if track["kind"] == "field")["segments"][0]
    entry["levels"] = [{"value": ["x"], "validity": {"a": 1}}]
    view_path.write_text(json.dumps(view) + "\n")
    codes = {item["code"] for item in V.check(tmp_path / "medium")["problems"]}
    assert "field.level" in codes, codes


def test_many_maps_over_many_axes_cost_their_maps(tmp_path):
    # F2 of the search, agreed by the lead on 10 December 2026 (about 0.4 s, one child of 2 s CPU /
    # 10 s wall): an array has at most C.AXES_LIMIT axes, refused as array.descriptor before its
    # maps are read or any product of its shape is taken; and so F12 (each map's axis looked up in
    # a list for each map, past 10 s at 30,000 axes before c405b9faf) can no longer be met: an
    # array whose maps are read has at most 8 axes. An array of 60,000 axes of 2**53 - 1, refused
    # at once (the bigint product of its shape took 7.2 s before F2, at 202609310).
    write(tmp_path / "toy")
    index_path = next((tmp_path / "toy" / "runs").glob("*/source_arrays.json"))
    index = json.loads(index_path.read_bytes())
    # Its one byte in a data file of its own, so that it shares no byte with another chunk (F3).
    (index_path.parent / "data" / "tall.bin").write_bytes(b"\x00")
    digest = hashlib.sha256(b"\x00").hexdigest()
    index["resources"]["data/tall.bin"] = {"byte_length": 1, "sha256": digest}
    source = {"kind": "raw", "resource": "data/tall.bin", "byte_offset": 0, "byte_length": 1}
    code = (
        "from cells.records import spatial_replay_validate as V\n"
        f"report = V.check({str(tmp_path / 'toy')!r})\n"
        "print(report['readable'], sorted({item['code'] for item in report['problems']}))\n"
    )
    # And one of 300 axes is array.descriptor the same, where its row's bytes had more digits than
    # str() writes; and one of 8 axes of 2**53 - 1 is chunk.length, its row said past a data file
    # (the sentence raised ValueError out of the validator before adb46070a).
    for count in (60000, 300, C.AXES_LIMIT):
        axes = ["s"] + [f"a{k}" for k in range(1, count)]
        index["arrays"]["tall"] = {
            "array_id": "tall", "dtype": "uint8", "byte_order": "little", "order": "C",
            "shape": [1] + [2**53 - 1] * (count - 1), "axes": axes,
            "index_maps": {},
            "chunks": [{"source": source, "row_start": 0, "row_count": 1}],
        }
        index_path.write_text(json.dumps(index) + "\n")
        if count > 300:
            got = bounded(code, seconds=10.0, cpu_seconds=2)
            assert got == "False ['array.descriptor']\n", count
            continue
        problems = V.check(tmp_path / "toy")["problems"]
        codes = {item["code"] for item in problems}
        if count > C.AXES_LIMIT:
            assert codes == {"array.descriptor"}, count
            continue
        assert codes == {"chunk.length"}, problems
        assert "rows of more than 1,073,741,824 bytes" in problems[0]["says"]


def test_a_level_far_past_its_grid_costs_its_cells_and_makes_the_same_means(tmp_path):
    # B3 of the lead's review of 10 December 2026 (about 0.2 s: one child process, and 16 levels of
    # a small grid): a level of the factor 4096 of a grid of one cell, which a valid package may
    # give, is made at once (before, level_row walked 4096**3 offsets and the child ran past its
    # 10 s); and each level is what a reference written here makes, bit for bit: each coarse cell's
    # own fine cells in C order, in a 64-bit sum, one member at a time, divided by their count and
    # rounded once to the dtype, on a grid of 3 by 5 by 7 cells whose high edges leave partial
    # coarse cells, at factors 2 to 16 (past the grid), with 1 and 3 members, in 32 and 64 bits.
    import itertools
    import math
    from array import array as typed

    code = (
        "from array import array\n"
        "from cells.records import spatial_replay_validate as V\n"
        "made, kept = V.level_row(array('d', [2.5]), None, [1, 1, 1], 1, 4096, 'cell', 'float64')\n"
        "print(list(made), list(kept))\n"
    )
    assert bounded(code) == "[2.5] [1]\n"
    nz, ny, nx = 3, 5, 7
    for per, (letter, dtype), factor in itertools.product(
        (1, 3), (("d", "float64"), ("f", "float32")), (2, 4, 8, 16)
    ):
        size = nz * ny * nx * per
        values = typed(letter, [math.sin(k * 0.37) * 10 ** (k % 5) for k in range(size)])
        made, valid = V.level_row(values, None, [nz, ny, nx], per, factor, "cell", dtype)
        want = []
        for big in itertools.product(*(range(-(-n // factor)) for n in (nz, ny, nx))):
            sides = zip(big, (nz, ny, nx))
            spans = [range(b * factor, min((b + 1) * factor, n)) for b, n in sides]
            fine = [(z * ny + y) * nx + x for z, y, x in itertools.product(*spans)]
            for m in range(per):
                total = 0.0
                for cell in fine:
                    total += float(values[cell * per + m])
                want.append(total / len(fine))
        assert (list(made), valid) == (list(typed(letter, want)), b"\x01" * (len(want) // per))


def test_a_path_or_a_member_that_cannot_be_read_is_said_and_nothing_throws(tmp_path):
    # B4 of the lead's review of 10 December 2026 (about 0.05 s: one toy written and read again):
    # bytes that are not a .npy, each kind the review planted (cut short in four places, a header
    # that is not a literal, not a dict, a shape that is not whole numbers), raise ValueError and
    # nothing else (before: IndexError, struct.error, SyntaxError, AttributeError, TypeError); an
    # encrypted member's RuntimeError is among what the validator catches of a zip; and a path
    # with a part of 300 characters, which the system cannot reach, is path.missing, as the reader
    # says it (before: OSError, out of the validator).
    import io
    import zipfile

    from cells.records.spatial_replay_npy import read_npy

    def npy(header):
        text = header.encode("latin1")
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text

    planted = [
        b"\x93NUMPY", b"\x93NUMPY\x01\x00", b"\x93NUMPY\x02\x00\x00", b"\x93NUMPY\x01\x00\x10\x00",
        npy("{'descr': '<f8', "), npy("123"), npy("{'descr': '<f8', 'shape': 5}"),
        npy("{'descr': '<f8', 'shape': ('a',)}"), npy("{'descr': '<f8', 'shape': (-1,)}"),
    ]
    for raw in planted:
        with pytest.raises(ValueError):
            read_npy(raw)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        header = "{'descr': '<f8', 'fortran_order': False, 'shape': (0,)}"
        archive.writestr("member.npy", npy(header))
    raw = bytearray(stream.getvalue())
    raw[6] |= 1  # the local header's flag: encrypted
    raw[raw.rindex(b"PK\x01\x02") + 8] |= 1  # and the central directory's
    with pytest.raises(V.UNREADABLE_ZIP), zipfile.ZipFile(io.BytesIO(bytes(raw))) as archive:
        archive.read("member.npy")
    # A member whose LZMA stream is bad: LZMAError, which no catch held (found by the search the
    # review asked for, 10 December 2026; a bad bzip2 stream is OSError, a bad deflate zlib.error).
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_LZMA) as archive:
        archive.writestr("member.npy", npy(header) + bytes(512))
    raw = bytearray(stream.getvalue())
    raw[48:80] = bytes(byte ^ 0x5A for byte in raw[48:80])  # past the local header (30 + 10)
    with pytest.raises(V.UNREADABLE_ZIP), zipfile.ZipFile(io.BytesIO(bytes(raw))) as archive:
        read_npy(archive.read("member.npy"))
    # Text of no width over 10**12 elements (F7 of the search; about 0.1 s more, one child): no
    # bytes held its shape, and a list of them was built (past the child's 2 GiB or 10 s); refused.
    code = (
        "import struct\n"
        "from cells.records.spatial_replay_npy import read_npy\n"
        "text = \"{'descr': '<U0', 'fortran_order': False, 'shape': (1000000000000,)}\".encode()\n"
        "raw = b'\\x93NUMPY\\x01\\x00' + struct.pack('<H', len(text)) + text\n"
        "try:\n"
        "    read_npy(raw)\n"
        "except ValueError:\n"
        "    print('refused')\n"
    )
    assert bounded(code) == "refused\n"
    # F8 of the search, agreed by the lead (about 0.1 s more, one child): a member is held to the
    # least of its descriptor's claim and a data file's limit (here made 4,096 bytes) by the size
    # its archive's directory states, before it is decompressed; one over its claim as it was said.
    code = (
        "import io, zipfile\n"
        "from cells.records import spatial_replay_contract as C, spatial_replay_validate as V\n"
        "C.RESOURCE_LIMIT = 4096\n"
        "stream = io.BytesIO()\n"
        "with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:\n"
        "    archive.writestr('m.npy', bytes(8192))\n"
        "with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:\n"
        "    for claim in (10**9, 100):\n"
        "        try:\n"
        "            V.member_bytes(archive, archive.getinfo('m.npy'), claim)\n"
        "        except ValueError as error:\n"
        "            print(error)\n"
        # A member of bzip2 is refused before it is read (B3 of this round's search: zipfile
        # decompresses its reads whole, past any limit).
        "stream = io.BytesIO()\n"
        "with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_BZIP2) as archive:\n"
        "    archive.writestr('m.npy', bytes(100))\n"
        "with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive:\n"
        "    try:\n"
        "        V.member_bytes(archive, archive.getinfo('m.npy'), 10**9)\n"
        "    except ValueError as error:\n"
        "        print(error)\n"
    )
    said = "the member is 8,192 bytes, more than a data file's 4,096\n"
    said += "the member is larger than its descriptor says\n"
    said += "the member is compressed by method 12, not stored or deflated as NumPy writes a .npz\n"
    assert bounded(code) == said
    # A member's type and shape are held to its descriptor's before any value is made (B4 of the
    # bounds round's search; about 0.4 s, one child of 3 s): 4 million elements of text, where the
    # descriptor asks for 64-bit numbers (the toy's first time array, of half as many rows),
    # npz.member at once (each element made first: 25 s at 16 million, 6 s at 4 million).
    write(tmp_path / "text")
    index_path = next((tmp_path / "text" / "runs").glob("*/source_arrays.json"))
    np.savez_compressed(index_path.parent / "data" / "t.npz", t=np.zeros(1 << 22, dtype="<U1"))
    data = (index_path.parent / "data" / "t.npz").read_bytes()
    index = json.loads(index_path.read_bytes())
    index["resources"]["data/t.npz"] = {
        "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()
    }
    rows, member = (1 << 21) + 16, {"kind": "npz_member", "resource": "data/t.npz", "member": "t"}
    time = index["arrays"]["mech-time-s0"]
    time["shape"] = [rows]
    time["chunks"] = [{**time["chunks"][0], "source": member, "row_count": rows}]
    index_path.write_text(json.dumps(index) + "\n")
    assert "npz.member" in checked_in_child(tmp_path / "text", seconds=3.0)
    write(tmp_path / "toy")
    manifest_path = tmp_path / "toy" / C.MANIFEST_FILE
    manifest = json.loads(manifest_path.read_bytes())
    manifest["runs"][0]["view"] = "runs/" + "a" * 300 + "/view.json"
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    codes = {item["code"] for item in V.check(tmp_path / "toy")["problems"]}
    assert "path.missing" in codes, codes
    # Words with a lone surrogate (JSON's "\ud800") in the report as text (F15 of the search; about
    # 0.3 s more, one child): written escaped, where the print raised UnicodeEncodeError.
    write(tmp_path / "words")
    manifest_path = tmp_path / "words" / C.MANIFEST_FILE
    manifest = json.loads(manifest_path.read_bytes())
    manifest["licence"] = "MIT\ud800"
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    code = (
        "from cells.records import spatial_replay_validate as V\n"
        f"V.main([{str(tmp_path / 'words')!r}])\n"
        "print('written')\n"
    )
    assert (bounded(code) or "").endswith("written\n")


def test_a_member_born_or_retired_at_a_cut_is_written_with_its_own_mask(tmp_path):
    # B5 of the lead's review of 10 December 2026 (about 0.1 s: three runs written): a population
    # of two members, the second born at the cut of 0.5 s (and in the mirror, retired there); its
    # track saved after the cut (and before it), with the producer's own mask honest at every saved
    # row. The row at 0.5 s is the later segment's (after), or the earlier's (before), so the other
    # segment masks it, and the member alive there gives no value outside its life: written, where
    # the recorder refused it, holding the producer's mask uncut against the earlier segment's life.
    # The same of a member followed by name (entity_ids, its id).
    times = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    declared = {"domain_id": "pop", "kind": "population", "entity_id": "all"}
    declared |= {"of": {"type": "example.body", "label": "Body"}}
    declared["epochs"] = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "member_count": 2}]
    born = {"numbers": u32(0, 1), "birth_s": np.array([0.0, 0.5]), "born": np.uint8([0, 1])}
    gone = {"numbers": u32(0, 1), "death_s": np.array([0.0, 0.5]), "retired": np.uint8([0, 1])}
    values = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 10.0], [4.0, 11.0], [5.0, 12.0]])
    after = np.uint8([[1, 0], [1, 0], [1, 1], [1, 1], [1, 1]])
    before = np.uint8([[1, 1], [1, 1], [1, 1], [1, 0], [1, 0]])
    everyone = {"id": "all", "label": "All", "type": "example.bodies", "instance_kind": "context"}
    everyone["lifetime"] = {"birth_s": None, "death_s": None}
    view = {**toy().view, "entities": [everyone]}
    speed = {"meaning": "speed", "unit": "1/s", "role": "rate"}
    for name, table, mask, at, on in (
        ("born-after", born, after, "after", {"population_id": "pop"}),
        ("retired-before", gone, before, "before", {"population_id": "pop"}),
        ("followed-after", born, after[:, 1:], "after", {"entity_ids": ["pop:1"]}),
    ):
        given = values if "population_id" in on else values[:, 1:]
        if "population_id" in on:
            given, mask = {"e0": given}, {"e0": mask}
        track = rec.Track(
            {"track_id": "speed", "kind": "quantity", "stream_id": "s", "quantity": speed}
            | on | {"origin": INVENTED},
            {"value": given, "validity": mask}, {"value": "hold"}, at_boundary=at,
        )
        stream = rec.Stream("s", "Its times", times, (0.5,))
        domain = rec.Domain(declared, {"e0": table})
        made = {"made_by": "t"}
        run = rec.Run(name, name, name, view, (stream,), (track,), (), made, {}, (domain,))
        assert write(tmp_path / name, run)["problems"] == [], name


def test_a_member_number_is_read_within_a_uint32s_digits(tmp_path):
    # Found by the search the lead's review of 10 December 2026 asked for (about 0.05 s: one run
    # written and read again): a member's id of 5,000 digits, whose number int() refuses past 4,300
    # digits with ValueError (before: out of the validator), is entity.id, as the reader says it
    # (memberNumber reads no more than a uint32's 10 digits).
    numbers = ["0", "4294967295", "4294967296", "01", "1" * 11, "1" * 5000]
    assert [C.member_number(n) for n in numbers] == [0, 4294967295, None, None, None, None]
    # NB1 of the review: the id form a hint and a comparison's pairs take holds its number so too.
    assert [C.is_entity_id(f"pop:{n}") for n in numbers] == [True, True] + [False] * 4
    declared = {"domain_id": "pop", "kind": "population", "entity_id": "all"}
    declared |= {"of": {"type": "example.body", "label": "Body"}}
    declared["epochs"] = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "member_count": 2}]
    everyone = {"id": "all", "label": "All", "type": "example.bodies", "instance_kind": "context"}
    everyone["lifetime"] = {"birth_s": None, "death_s": None}
    track = rec.Track(
        {"track_id": "speed", "kind": "quantity", "stream_id": "s", "entity_ids": ["pop:1"]}
        | {"quantity": {"meaning": "speed", "unit": "1/s", "role": "rate"}, "origin": INVENTED},
        {"value": np.array([[1.0], [2.0]])}, {"value": "hold"},
    )
    stream = rec.Stream("s", "Its times", np.array([0.0, 1.0]), ())
    domain = rec.Domain(declared, {"e0": {"numbers": u32(0, 1)}})
    view = {**toy().view, "entities": [everyone]}
    run = rec.Run("r", "r", "r", view, (stream,), (track,), (), {"made_by": "t"}, {}, (domain,))
    assert write(tmp_path / "pop", run)["problems"] == []
    manifest = json.loads((tmp_path / "pop" / C.MANIFEST_FILE).read_bytes())
    view_path = tmp_path / "pop" / manifest["runs"][0]["view"]
    planted = json.loads(view_path.read_bytes())
    planted["tracks"][0]["entity_ids"] = ["pop:" + "1" * 5000]
    view_path.write_text(json.dumps(planted, indent=1) + "\n")
    codes = {item["code"] for item in V.check(tmp_path / "pop")["problems"]}
    assert codes == {"entity.id"}, codes


def test_an_integer_too_long_to_read_is_a_number_that_is_not_finite(tmp_path):
    # NB2 of the lead's review of 10 December 2026 (about 0.1 s: one toy written, read twice): an
    # integer of 4,301 digits, more than Python's int() reads, is -inf or inf as JSON.parse gives
    # the reader Infinity: value.finite where a number is read (before: json.invalid here, and
    # value.finite in the reader); in the hints, it drops their document, as a number too large for
    # 64 bits does (before: json.invalid, and the package refused).
    long = "1" + "0" * 4300
    read = [V.long_integer("12"), V.long_integer(long), V.long_integer("-" + long)]
    assert read == [12, float("inf"), float("-inf")]
    root = tmp_path / "toy"
    write(root, presentation=HINTS)
    hints = (root / C.PRESENTATION_FILE).read_text()
    assert '"time_s": 0.5' in hints
    (root / C.PRESENTATION_FILE).write_text(hints.replace('"time_s": 0.5', f'"time_s": {long}'))
    report = V.check(root)
    notes = [note["code"] for note in report["notes"]]
    assert [report["problems"], notes] == [[], ["presentation.dropped"]]
    # Where a number is read, what one of 401 digits (too large for 64 bits, read alike by both
    # validators) gives: value.finite at its place, and what is said of another field.
    view_path = root / json.loads((root / C.MANIFEST_FILE).read_bytes())["runs"][0]["view"]
    view = view_path.read_text()
    assert '"end_s": 1.0' in view
    said = []
    for written in ("1" + "0" * 400, long):
        view_path.write_text(view.replace('"end_s": 1.0', f'"end_s": {written}', 1))
        said.append(sorted(item["code"] for item in V.check(root)["problems"]))
    assert said[0] == said[1] and "value.finite" in said[1], said


def test_a_map_of_a_sample_axis_is_refused(tmp_path):
    # O29, the lead's ruling of 10 December 2026 (about 0.01 s: one toy written and read again):
    # rule 14 maps a component axis and a curve's points, and no other. A map of an array's sample
    # axis, one id for each of its places, which the validator passed over, is array.descriptor,
    # said where the array is declared.
    write(tmp_path / "toy")
    path = tmp_path / "toy" / "runs" / "toy" / "source_arrays.json"
    index = json.loads(path.read_bytes())
    key, d = next((k, d) for k, d in index["arrays"].items() if d["axes"][:1] == ["sample"])
    d["index_maps"]["sample"] = [f"row-{k}" for k in range(d["shape"][0])]
    path.write_text(json.dumps(index, indent=1) + "\n")
    said = [i for i in V.check(tmp_path / "toy")["problems"] if i["code"] == "array.descriptor"]
    assert [i["field"] for i in said] == [f"arrays.{key}.index_maps.sample"], said
    assert "maps its sample axis" in said[0]["says"]


# ------------------------------------------------------------------ 13. a field given by a rule


def bits(value):
    """A 64-bit number's bits, as 16 hexadecimal digits, the sign first: -0.0 is not 0.0."""
    return struct.pack(">d", value).hex()


def test_a_field_given_by_a_rule_is_written_as_given_and_evaluated_to_the_bit(tmp_path):
    # The rule's value at e0's place, from the engine's one evaluation (field_value), is what was
    # written down by hand (MET), as bits; at 0.5 s the later epoch's, and its limit from the left
    # the gradient's, 2 + 0 / 2.
    folder = tmp_path / "medium"
    assert write(folder, medium())["problems"] == []
    tracks, view = entries(folder)
    [field] = view["fields"]
    # Asked of the field as written, and of the Field carrier the producer handed in, at a place
    # given as a list and as the run's own float64 array, alike; a place of 32 bits is refused.
    carrier = medium().fields[0]
    for t, wanted in zip(TIMES, MET[:, 0], strict=True):
        place = np.array([4.0 * t - 2.0, 0.0, 0.0])
        for given, where in ((field, place.tolist()), (carrier, place)):
            found = rec.field_value(given, where, t)
            assert (found["status"], bits(found["value"])) == ("stated", bits(wanted)), t
    with pytest.raises(ValueError, match="float32 \\[3\\]"):
        rec.field_value(carrier, place.astype(np.float32), 0.0)
    # NB3 of the lead's review: a carrier whose grids are an empty list is refused, not taken as
    # giving none.
    with pytest.raises(rec.RecordingRefused, match="gives its grids"):
        rec.field_value(replace(carrier, grid=[]), place, 0.0)
    before = rec.field_value(field, [0.0, 0.0, 0.0], 0.5, "before")
    assert [before["epoch_id"], before["form"], bits(before["value"])] == [
        "rising",
        "gradient",
        bits(2.0),
    ]
    # Written as given: its declaration, its epochs in order, each with its rule; the run requires
    # field_rule@1; the quantity sampled from it passes as declared, its row at 0.5 s masked.
    rising = {**RISING, "region": BOX, "origin": SET}
    assert field["epochs"] == [
        {"epoch_id": "rising", "start_s": 0.0, "end_s": 0.5, "rule": rising},
        {"epoch_id": "step", "start_s": 0.5, "end_s": None, "rule": STEP},
    ]
    assert [field["field_id"], field["entity_id"], field["quantity"]] == ["level", "medium", LEVELS]
    assert "field_rule@1" in view["required_capabilities"]
    s0, s1 = (entry["arrays"] for entry in tracks["met"])
    assert [stored(folder, s0["value"]).tolist(), stored(folder, s0["validity"]).tolist()] == [
        [[1.0], [1.5], [0.0]],
        [[1], [1], [0]],
    ]
    assert stored(folder, s1["value"]).tolist() == [[1.0], [3.0], [3.0]]
    # A run with no field writes the section all the same, empty.
    assert (
        write(tmp_path / "toy")["problems"] == [] and entries(tmp_path / "toy")[1]["fields"] == []
    )

    # The arithmetic as stated, by hand, as bits. A step's sum of -0.0 is not below its plane, and
    # the smallest number below 0 is; a box holds its faces and not one step past them; the
    # gradient's terms add strictly from the left: ((1 + 1e16) - 1e16) + 1 is 1, never 2 or 0.
    def at(rule, place, time=0.0, side="at", end=None):
        one = {"epochs": [{"epoch_id": "e", "start_s": 0.0, "end_s": end, "rule": rule}]}
        return rec.field_value(one, place, time, side)

    everywhere, step = {"kind": "everywhere"}, STEP | {"at": [0.0, 0.0, 0.0]}
    assert bits(at(step, [-0.0, -0.0, -0.0])["value"]) == "4008000000000000"  # 3.0
    assert bits(at(step, [-5e-324, 0.0, 0.0])["value"]) == "3ff0000000000000"  # 1.0
    cancel = {"form": "gradient", "value": 1.0, "at": [0, 0, 0], "gradient": [1, 1, 1]}
    cancel |= {"region": everywhere}
    assert bits(at(cancel, [1e16, -1e16, 1.0])["value"]) == "3ff0000000000000"  # 1.0
    negative = {"form": "uniform", "value": -0.0, "region": everywhere}
    assert bits(at(negative, [0.0, 0.0, 0.0])["value"]) == "8000000000000000"  # -0.0
    boxed = negative | {"region": BOX}
    face, past = [4.0, -4.0, 0.0], [float(np.nextafter(4.0, 5.0)), 0.0, 0.0]
    assert [at(boxed, face)["status"], at(boxed, past)["why"]] == ["stated", "outside_region"]
    # An epoch holds its first instant and not its end; on the side `before`, its end and not its
    # first instant.
    asked = ((0.0, "at"), (0.5, "at"), (0.5, "before"), (0.0, "before"))
    held = [at(negative, [0, 0, 0], time, side, 0.5)["status"] for time, side in asked]
    assert held == ["stated", "unavailable", "stated", "unavailable"]


def test_a_field_given_on_a_grid_is_written_with_its_samples_as_given(tmp_path):
    # Its seconds: about 0.1 (one toy written and checked). Its reason: the recorder's grid, which
    # no other test of the engine's reaches. The grid epoch is written as given, with its present
    # mask named; its samples one track of kind field, its one entry the segment from 0.5 s, its
    # values the producer's 32 bits as given, its mask, and its chunk's least and most over the
    # values read where the mask and present are both 1 (0 to 4 by hand: every value of k/4 for k
    # from 0 to 17 but 5/4, 11/4 and 17/4, the cell not present, and 3/2, the cell missing at
    # 0.75 s).
    folder = tmp_path / "medium"
    assert write(folder, grid_medium())["problems"] == []
    tracks, view = entries(folder)
    [field] = view["fields"]
    assert field["epochs"][1] == {
        "epoch_id": "step", "start_s": 0.5, "end_s": None,
        "grid": {**GRID, "arrays": {"present": "level-present-step"}},
    }
    assert {"field_grid@1", "field_rule@1"} <= set(view["required_capabilities"])
    [entry] = tracks["level-samples"]
    assert [entry["segment_id"], entry["topology_epoch"]] == ["s1", "step"]
    values = stored(folder, entry["arrays"]["value"])
    mask = stored(folder, entry["arrays"]["validity"])
    assert [values.dtype.name, values.tobytes() == SAMPLES.tobytes()] == ["float32", True]
    assert mask.tolist() == VALID.tolist()
    assert stored(folder, "level-present-step").tolist() == PRESENT.tolist()
    index = json.loads((folder / "runs" / "toy" / "source_arrays.json").read_text())
    [chunk] = index["arrays"][entry["arrays"]["value"]]["chunks"]
    assert [chunk["value_min"], chunk["value_max"]] == [0.0, 4.0]


def test_a_run_past_the_cap_of_a_data_file_is_written_into_more_than_one(tmp_path, monkeypatch):
    # Its seconds: about 0.2 (two toys written, one checked). Its reason: the recorder's further
    # data files (the scale round), which no package small enough for a test reaches at the real
    # cap of 1 GiB: the cap is set here to 256 bytes, in the contract's module that both the
    # recorder and the validator read. Each array stands whole in one file, data/arrays.bin first,
    # a further one begun where the next array would pass the cap, and the validator reads every
    # file to its length and digest; an array over the cap is refused, with nothing written.
    monkeypatch.setattr(rec.C, "RESOURCE_LIMIT", 256)
    folder = tmp_path / "medium"
    assert write(folder, grid_medium())["problems"] == []
    index = json.loads((folder / "runs" / "toy" / "source_arrays.json").read_text())
    names = sorted(index["resources"])
    files = {d["chunks"][0]["source"]["resource"] for d in index["arrays"].values()}
    assert "data/arrays.bin" in names and len(names) > 1 and files == set(names)
    assert names[:-1] == [f"data/arrays-{n:04d}.bin" for n in range(1, len(names))]
    assert all(entry["byte_length"] <= 256 for entry in index["resources"].values())
    tracks, _ = entries(folder)
    [entry] = tracks["level-samples"]
    assert stored(folder, entry["arrays"]["value"]).tobytes() == SAMPLES.tobytes()
    monkeypatch.setattr(rec.C, "RESOURCE_LIMIT", 64)
    with pytest.raises(rec.RecordingRefused, match="over the 64 one data file may hold"):
        write(tmp_path / "too-large", grid_medium())
    assert not (tmp_path / "too-large").exists()


def test_an_exchange_is_written_with_its_cells_and_amounts_as_given(tmp_path):
    # Its seconds: about 0.1 (one toy written and checked). Its reason: the recorder's exchange
    # (revision 2.0, step 6), which no other test of the engine's reaches. Its one entry is the
    # segment from 0.5 s in the grid's epoch, its arrays as given, field_exchange@1 worked out, and
    # its amounts' chunk gives the least and the most of the bodies' rows read: -0.25 to 0.5 by
    # hand (e0's 0.5, 0.25, 0.5 and 0.5, e1's -0.25 and its slot not used, 0).
    folder = tmp_path / "exchange"
    assert write(folder, exchanged())["problems"] == []
    tracks, view = entries(folder)
    [entry] = tracks["uptake"]
    assert [entry["segment_id"], entry["topology_epoch"]] == ["s1", "step"]
    assert "field_exchange@1" in view["required_capabilities"]
    assert stored(folder, entry["arrays"]["cell"]).tolist() == X_CELLS.tolist()
    assert stored(folder, entry["arrays"]["amount"]).tolist() == X_AMOUNTS.tolist()
    assert stored(folder, entry["arrays"]["validity"]).tolist() == X_MASK.tolist()
    index = json.loads((folder / "runs" / "toy" / "source_arrays.json").read_text())
    [chunk] = index["arrays"][entry["arrays"]["amount"]]["chunks"]
    assert [chunk["value_min"], chunk["value_max"]] == [-0.25, 0.5]
    # The same rows as a population's members' (about 0.1 s more): its entry names the epoch of
    # its population too, and populations@1 and lifetimes@1 are worked out (member 1 retired).
    folder = tmp_path / "crowd"
    assert write(folder, crowd_exchanged())["problems"] == []
    tracks, view = entries(folder)
    [entry] = tracks["uptake"]
    assert [entry["topology_epoch"], entry["population_epoch"]] == ["step", "p0"]
    assert {"populations@1", "lifetimes@1"} <= set(view["required_capabilities"])
    assert stored(folder, entry["arrays"]["cell"]).tolist() == X_CELLS.tolist()
    assert stored(folder, entry["arrays"]["amount"]).tolist() == X_AMOUNTS.tolist()


# ------------------------------------------------------------------ 14. storage (step 4)


def test_each_chunk_gives_the_least_and_most_of_its_values_read_and_no_entity_map(tmp_path):
    folder = tmp_path / "toy"
    assert write(folder)["problems"] == []
    index = descriptors(folder, "toy")
    ranges = {key: [d["chunks"][0].get(name) for name in C.RANGE_KEYS] for key, d in index.items()}
    # By hand: the speed of e0 and e1 is 4 and 8, then -2 and -4; its row at 0.5 s in s0 is masked
    # (`after`), so s0's values read are 4, 8, 4, 8. The level is 1, then 5, its row at 0.5 s in
    # s1 masked (`before`). The setting, on a stream that is not cut: 4, -2, -2.
    assert {key: found for key, found in ranges.items() if found != [None, None]} == {
        "speed-value-s0": [4.0, 8.0],
        "speed-value-s1": [-4.0, -2.0],
        "level-value-s0": [1.0, 1.0],
        "level-value-s1": [5.0, 5.0],
        "setting-value-s0": [-2.0, 4.0],
    }
    # Every other array gives neither key (a phase, the times, the masks), and no array maps an
    # entity axis: its places are the track's own entity_ids.
    assert all("entity" not in d["index_maps"] for d in index.values())
    assert sorted(index["speed-validity-s0"]["chunks"][0]) == [
        "row_count",
        "row_start",
        "source",
        "time_max_s",
        "time_min_s",
    ]
    # With members, one pair over the whole chunk: member m of cell k is k + m/4 + t, so s0 (t to
    # 0.5) runs from 0 to 1 + 2/4 + 0.5, and s1 (from 0.5) from 0.5 to 2.5.
    joined_folder = tmp_path / "joined"
    assert write(joined_folder, joined())["problems"] == []
    chunk = {key: d["chunks"][0] for key, d in descriptors(joined_folder, "joined").items()}
    found = [[chunk[f"amount-value-s{g}"][name] for name in C.RANGE_KEYS] for g in (0, 1)]
    assert found == [[0.0, 2.0], [0.5, 2.5]]
    # Planted, in a copy: a least one step of a 64-bit number above the true one, and a least and
    # a most on a mask. The validator refuses each (chunk.range).
    plants = (("speed-value-s0", [np.nextafter(4.0, 5.0), 8.0]), ("speed-validity-s0", [0, 1]))
    for array_id, scale in plants:
        planted = tmp_path / f"planted-{array_id}"
        assert write(planted)["problems"] == []
        file = planted / "runs" / "toy" / "source_arrays.json"
        data = json.loads(file.read_bytes())
        data["arrays"][array_id]["chunks"][0].update(zip(C.RANGE_KEYS, map(float, scale)))
        file.write_bytes(json.dumps(data).encode())
        assert {item["code"] for item in V.check(planted)["problems"]} == {"chunk.range"}, array_id


# ------------------------------------------------------------------ 15. a population


def test_a_population_is_written_as_one_table_and_masked_outside_each_life(tmp_path):
    folder = tmp_path / "swarm"
    report = write(folder, swarm(), parameters=[])
    assert report["problems"] == []
    tracks, view = entries(folder, "swarm")
    # One declaration and one shape for every member: the domain, its tables named by the
    # recorder and stored as handed in, and the capabilities worked out from it.
    assert [domain["domain_id"] for domain in view["domains"]] == ["swarm"]
    assert [shape["representation_id"] for shape in view["representations"]] == ["swarm-marks"]
    named = view["domains"][0]["epochs"][1]["arrays"]
    lives = [role for role in C.POPULATION_COLUMNS if role not in C.JUNCTION_COLUMNS]
    assert named == {role: f"swarm-e1-{role}" for role in lives}
    assert stored(folder, "swarm-e1-numbers", "swarm").tolist() == [1, 5, 7, 8]
    assert stored(folder, "swarm-e1-parent", "swarm").tolist() == [0, 0, 3, 3]
    assert {"populations@1", "lifetimes@1"} <= set(view["required_capabilities"])
    # The track's entries, by hand: each in its epoch; masked where a member is not alive, the
    # last row of s0 on the side before 0.5 s (3 is still alive there, and 5 is), the values as
    # handed in.
    places = tracks["places"]
    assert [entry["topology_epoch"] for entry in places] == ["e0", "e1"]
    masks = [stored(folder, entry["arrays"]["validity"], "swarm").tolist() for entry in places]
    assert masks == [[[1, 1, 0], [1, 1, 1], [1, 1, 1]], [[1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1]]]
    s1 = stored(folder, places[1]["arrays"]["value"], "swarm")
    assert s1[:, :, 0].tolist() == [[1.0, 5.0, 7.0, 8.0]] * 3
    # The followed member 7's own track, masked until its birth at 0.5 s (s0's last row is just
    # before it), and not after.
    size = stored(folder, tracks["size"][0]["arrays"]["validity"], "swarm").tolist()
    assert size == [[0], [0], [0]] and "validity" not in tracks["size"][1]["arrays"]
    # Planted: a mask of the producer's that gives member 5 a value before its birth.
    given = {"e0": np.ones((3, 3), dtype=np.uint8), "e1": np.ones((3, 4), dtype=np.uint8)}
    with pytest.raises(rec.RecordingRefused, match="outside its life"):
        write(tmp_path / "planted", swarm(validity=given), parameters=[])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["swarm"]


def test_a_summary_is_written_as_the_quantity_it_is(tmp_path):
    # A count of the bodies in a box, the mean of their sizes and a distribution of them, each a
    # quantity of the population's own entity that says what it summarises, written as given.
    box = {"kind": "box", "frame_id": "world", "low": [0.0, 0.0, -1.0], "high": [4.0, 4.0, 1.0]}
    bins = ((1.0, 2.0), (2.0, 4.0))
    given = (summarised("count", where=box), summarised("mean"))
    given += (summarised("distribution", bins=bins),)
    report = write(tmp_path / "swarm", swarm(extra=(SIZES, *given)), parameters=[])
    assert report["problems"] == []
    tracks, view = entries(tmp_path / "swarm", "swarm")
    stated = [t for t in view["tracks"] if "summary" in t.get("quantity", {})]
    said = {t["track_id"]: t["quantity"]["summary"] for t in stated}
    assert said["count"] == {"population_id": "swarm", "statistic": "count", "where": box}
    assert said["mean"]["of_track_id"] == "sizes"
    assert said["distribution"]["statistic"] == "distribution"
    binned = next(t for t in view["tracks"] if t["track_id"] == "distribution")
    lows = [member["low"] for member in binned["quantity"]["members"]]
    assert lows == [1.0, 2.0] and "quantity_members@1" in view["required_capabilities"]


def test_a_large_sheet_is_written_through_its_populations(tmp_path):
    folder = tmp_path / "sheet"
    report = write(folder, cells_sheet(), parameters=[])
    assert report["problems"] == []
    tracks, view = entries(folder, "sheet")
    # The surface's faces are the cells' members, epoch by epoch; the wall joins two of them by
    # its columns; and the capabilities of a surface, a population and junctions are worked out.
    surface, cells, walls = view["domains"]
    named = [epoch["face_population"] for epoch in surface["epochs"]]
    assert named == [{"domain_id": "cells", "epoch_id": e} for e in ("p0", "p1")]
    assert "face_entity_ids" not in surface["epochs"][0] and walls["joins"] == "cells"
    columns = walls["epochs"][0]["arrays"]
    assert columns == {role: f"walls-w0-{role}" for role in ("numbers", "from", "to")}
    ends = [stored(folder, columns[end], "sheet").tolist() for end in ("from", "to")]
    assert ends == [[0], [1]]
    needed = {"sheet_geometry@1", "populations@1", "junctions@1", "lifetimes@1"}
    assert needed <= set(view["required_capabilities"])
    # The cells' area: masked where a cell is not alive (1 on the last row of p0 is, just before
    # its retirement; 2 and 3 from their birth).
    masks = [entry["arrays"].get("validity") for entry in tracks["cell-area"]]
    assert masks == [None, None] and cells["epochs"][1]["member_count"] == 3


# ------------------------------------------------------------------ 16. continuum replay (@3)


class _SynthContinuumState(NamedTuple):
    field_step_count: np.ndarray
    field_amount_fmol: np.ndarray
    field_sampled_concentration_mM: np.ndarray
    field_anchored_voxels: np.ndarray
    field_last_interval_slot_debit_fmol: np.ndarray
    amount: np.ndarray
    rotor_angle_rad: np.ndarray


class _SynthIncrementContinuumState(NamedTuple):
    field_step_count: np.ndarray
    field_amount_increment_fmol: np.ndarray
    field_sampled_concentration_mM: np.ndarray
    field_anchored_voxels: np.ndarray
    field_last_interval_slot_debit_fmol: np.ndarray
    amount: np.ndarray
    rotor_angle_rad: np.ndarray


class _SynthPhase1IncrementState(NamedTuple):
    field_step_count: np.ndarray
    field_amount_increment_fmol: np.ndarray
    field_sampled_concentration_mM: np.ndarray
    field_anchored_voxels: np.ndarray
    field_anchored_weights: np.ndarray
    field_stage_in_amount_fmol: np.ndarray
    field_last_interval_uptake_fmol: np.ndarray
    amount: np.ndarray
    rotor_angle_rad: np.ndarray


def _continuum_spec(*, k_exch=2, swap_ports=False, rotor_controls=None):
    """Minimal pure-dict 3D continuum spec (3x2x2 grid, 2 cells, 2 ports, 2 rotors; zero JAX)."""
    mems = (
        [
            {"id": "mem_0", "inside": "cell_1", "outside": "port_0"},
            {"id": "mem_1", "inside": "cell_0", "outside": "port_1"},
        ]
        if swap_ports
        else [
            {"id": "mem_0", "inside": "cell_0", "outside": "port_0"},
            {"id": "mem_1", "inside": "cell_1", "outside": "port_1"},
        ]
    )
    bounds = {
        fk: {"kind": "neumann"} for fk in ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")
    }
    return {
        "model": {
            "id": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "species": [{"id": "Sugar"}, {"id": "Water"}, {"id": "ATP"}],
            "cells": [
                {
                    "id": f"cell_{i}",
                    "volume_pL": 1e-3,
                    "initial_amount_fmol": {"Sugar": 1e-3, "Water": 55.0, "ATP": 4e-3},
                }
                for i in range(2)
            ],
            "membranes": mems,
            "transporters": {
                "populations": [
                    {"id": f"mot_{i}", "host": f"mem_{i}", "law": "cells.cycle.ion_rotary_serial@1"}
                    for i in range(2)
                ],
                "rotors": [
                    {"id": f"rot_{i}", "host": f"mem_{i}", "turned_by": f"mot_{i}"}
                    for i in range(2)
                ],
            },
            "operators": [
                {
                    "law": "cells.operator.continuum_field_exchange@1",
                    "overlap_mode": "volume_partitioned",
                    "grid": {
                        "shape": [3, 2, 2],
                        "low_m": [0.0, 0.0, 0.0],
                        "spacing_m": [1e-6, 1e-6, 1e-6],
                        "boundaries": bounds,
                    },
                    "species": [{"id": "Sugar"}, {"id": "Water"}],
                    "ports": [
                        {
                            "id": "p_0",
                            "outside_node": "port_0",
                            "exchange_interval_steps": k_exch,
                            "initial_position_m": [0.5e-6, 0.5e-6, 0.5e-6],
                        },
                        {
                            "id": "p_1",
                            "outside_node": "port_1",
                            "exchange_interval_steps": k_exch,
                            "initial_position_m": [2.5e-6, 1.5e-6, 1.5e-6],
                        },
                    ],
                }
            ],
        },
        "experiment": {
            "end_time": 2e-4,
            "rotor_controls": rotor_controls
            if rotor_controls is not None
            else [
                {"rotor_id": f"rot_{i}", "direction": [{"time": 0.0, "direction": 1}]}
                for i in range(2)
            ],
        },
        "execution": {
            "dt": 5e-5,
            "solver": "cells.solver.imex_ars222_face_electromigration@1",
            "precision": "float64",
            "backend": "cpu",
            "jit": False,
        },
    }


def _continuum_metadata():
    return crep.ContinuumPackageMetadata(
        experiment={
            "id": "synthetic-continuum",
            "title": "Synthetic pure-host continuum test",
            "question": "Does ContinuumReplayRecorder preserve conservation and @3 contracts?",
            "description": "Synthetic pure-NumPy 3D continuum history with invented numbers.",
            "status": "Synthetic unit test fixture: not judged",
            "judgement": {"judged": False},
        },
        subjects=[{"id": "synth-cells", "label": "Two synthetic cells", "taxon": 83333}],
        provenance={"says": "Written by tests/unit/test_spatial_replay_recorder.py."},
        visibility="public",
        licence="MIT",
        created_utc=CREATED,
        source=rec.producer_source("Synthetic continuum test", "1.0", clean=True),
    )


def _continuum_state(step, *, grid_amt=None, sampled=None, voxels=None, debits=None, angle=None):
    base_grid = np.empty((2, 2, 2, 3), dtype=np.float64)
    base_grid[0] = 4e-3 + 1e-4 * step
    base_grid[1] = 55.0
    return _SynthContinuumState(
        field_step_count=np.int64(step),
        field_amount_fmol=base_grid if grid_amt is None else np.asarray(grid_amt, np.float64),
        field_sampled_concentration_mM=(
            np.array([[4.125 + 0.25 * step, 4.375 + 0.25 * step], [55000.0, 55000.0]])
            if sampled is None
            else np.asarray(sampled, np.float64)
        ),
        field_anchored_voxels=(
            np.array([[0, 1], [10, 11]], dtype=np.int64)
            if voxels is None
            else np.asarray(voxels, np.int64)
        ),
        field_last_interval_slot_debit_fmol=(
            np.zeros((2, 2, 2), dtype=np.float64)
            if debits is None
            else np.asarray(debits, np.float64)
        ),
        amount=np.array([[1e-3, 1e-3], [55.0, 55.0], [4e-3 + 1e-4 * step, 4e-3]]),
        rotor_angle_rad=(
            np.array([0.25 * step, 0.125 * step], dtype=np.float64)
            if angle is None
            else np.asarray(angle, np.float64)
        ),
    )


def _continuum_segment(end_time, state, *, propulsion=None, observations=None):
    return SimpleNamespace(
        end_time=end_time,
        end_step=int(state.field_step_count),
        checkpoint=SimpleNamespace(state=state),
        propulsion=propulsion,
        observations=observations,
        field_readout=None,
        port_positions=None,
    )


def test_continuum_replay_pure_host_package_conservation_and_hints(tmp_path):
    """Pure-host 3D continuum export: @3 schema/capabilities, bit-for-bit exchange & sampled_from,
    rod_bacterium + phase_attachment@1 + events@1, presentation@3 hints, and check_replay_package.
    """
    spec = _continuum_spec(k_exch=2)
    geoms = {
        f"cell_{i}": crep.BodyGeometrySpec(
            cell_id=f"cell_{i}",
            shape_kind="capsule",
            radius_m=0.35e-6,
            length_m=1.1e-6,
            axis=(1.0, 0.0, 0.0),
            body_model_kind="rod_bacterium",
            taxon=83333,
            stands_for="cell_membrane",
            envelope_track_species="Sugar",
            cytoplasm_track_species="ATP",
        )
        for i in range(2)
    }
    opts = crep.ContinuumReplayOptions(
        run_id="synth-run",
        run_label="Synthetic pure-host continuum run",
        include_intracellular_species=("ATP",),
        primary_field_species="Sugar",
        focal_cell_id="cell_0",
        body_geometry=geoms,
    )
    rot_i = {"cell_0": np.eye(3), "cell_1": np.eye(3)}
    voxels_1 = np.array([[0, 1], [10, 11]], dtype=np.int64)
    voxels_2 = np.array([[1, 2], [9, 10]], dtype=np.int64)
    debits_1 = np.array(
        [[[0.125, -0.0625], [0.25, 0.03125]], [[0.0, 0.0], [-0.015625, 0.015625]]],
        dtype=np.float64,
    )
    debits_2 = np.array(
        [[[-0.25, 0.5], [0.0625, -0.125]], [[0.03125, -0.03125], [0.0, 0.0]]],
        dtype=np.float64,
    )
    # Intentionally distinct from grid_amt / v_vox (4.0, 4.2, 4.4 mM) to prove zero recomputation.
    samp_0 = np.array([[7.25, 8.5], [55000.0, 55000.0]], dtype=np.float64)
    samp_1 = np.array([[6.75, 9.125], [55000.0, 55000.0]], dtype=np.float64)
    samp_2 = np.array([[5.875, 9.625], [55000.0, 55000.0]], dtype=np.float64)
    s0 = _continuum_state(0, sampled=samp_0, voxels=voxels_1)
    s2 = _continuum_state(2, sampled=samp_1, voxels=voxels_1, debits=debits_1)
    s4 = _continuum_state(4, sampled=samp_2, voxels=voxels_2, debits=debits_2)

    pkg = tmp_path / "continuum-pkg"
    with crep.ContinuumReplayRecorder(pkg, spec, metadata=_continuum_metadata(), options=opts) as r:
        r.record_initial(
            0.0,
            s0,
            context=crep.LiveStepContext(
                cell_orientations_so3=rot_i, rotor_speeds_rad_s={"rot_0": 12.0, "rot_1": 8.0}
            ),
        )
        r.record_live_segment(
            _continuum_segment(1e-4, s2),
            context=crep.LiveStepContext(
                port_positions_m={"p_0": [0.7e-6, 0.5e-6, 0.5e-6]},
                cell_orientations_so3=rot_i,
                rotor_speeds_rad_s={"rot_0": 12.0, "rot_1": 8.0},
            ),
        )
        r.record_live_control_event(
            1e-4,
            control_snapshot=SimpleNamespace(
                directions={"rot_0": -1, "rot_1": 1},
                torque={"rot_0": 0.0, "rot_1": 0.0},
                locked={"rot_0": 0, "rot_1": 0},
            ),
            cell_orientations_so3=rot_i,
            rotor_speeds_rad_s={"rot_0": -12.0, "rot_1": 8.0},
        )
        r.record_live_segment(
            _continuum_segment(2e-4, s4),
            context=crep.LiveStepContext(
                port_positions_m={"p_0": [0.9e-6, 0.5e-6, 0.5e-6]},
                cell_orientations_so3=rot_i,
                rotor_speeds_rad_s={"rot_0": -12.0, "rot_1": 8.0},
            ),
        )
        report = r.finalize()

    assert [report["readable"], report["problems"], report["notes"]] == [True, [], []]
    checked = V.check(pkg)
    assert [checked["readable"], checked["problems"], checked["notes"]] == [True, [], []]
    cli = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "visualizer/tools/check_replay_package.py"),
            str(pkg),
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0, cli.stderr
    cli_report = json.loads(cli.stdout)
    assert [cli_report["readable"], cli_report["problems"], cli_report["notes"]] == [True, [], []]

    manifest = json.loads((pkg / C.MANIFEST_FILE).read_bytes())
    assert manifest["format"] == C.PACKAGE_FORMAT
    assert manifest["schema_version"] == C.SCHEMA_VERSION
    assert manifest["level"] == "source"
    assert manifest["provenance"]["recorder"] == {
        "module": "cells.records.continuum_replay",
        "version": "0.4.0",
    }

    tracks, view = entries(pkg, "synth-run")
    needed = {
        "field_grid@1",
        "field_exchange@1",
        "body_model@1",
        "phase_attachment@1",
        "events@1",
        "raw_binary@1",
    }
    assert needed <= set(view["required_capabilities"])
    assert [bm["kind"] for bm in view["body_models"]] == ["rod_bacterium", "rod_bacterium"]
    assert any("phase_attachment" in frame for frame in view["frames"])

    # Bit-for-bit exchange cells and debits (row 0 masked, rows 1..2 exact synthetic debits).
    for si, sp in enumerate(("Sugar", "Water")):
        ex_arr = tracks[f"exchange-{sp}"][0]["arrays"]
        assert stored(pkg, ex_arr["validity"], "synth-run").tolist() == [[0, 0], [1, 1], [1, 1]]
        got_cells = stored(pkg, ex_arr["cell"], "synth-run")
        got_amts = stored(pkg, ex_arr["amount"], "synth-run")
        assert got_cells[1].tobytes() == voxels_1.astype(np.uint32).tobytes()
        assert got_cells[2].tobytes() == voxels_2.astype(np.uint32).tobytes()
        assert got_amts[0].tolist() == [[0.0, 0.0], [0.0, 0.0]]
        assert got_amts[1].tobytes() == debits_1[si].tobytes()
        assert got_amts[2].tobytes() == debits_2[si].tobytes()

    # sampled_from matches raw recorded samples bit-for-bit without recomputation from the grid.
    samp_track = next(t for t in view["tracks"] if t["track_id"] == "sampled-conc-Sugar")
    assert samp_track["quantity"]["sampled_from"] == {"field_id": "field-conc-Sugar"}
    s0_vals = stored(pkg, tracks["sampled-conc-Sugar"][0]["arrays"]["value"], "synth-run")
    s1_vals = stored(pkg, tracks["sampled-conc-Sugar"][1]["arrays"]["value"], "synth-run")
    assert s0_vals.tobytes() == np.stack([samp_0[0], samp_1[0]], axis=0).tobytes()
    assert s1_vals.tobytes() == np.stack([samp_1[0], samp_2[0]], axis=0).tobytes()

    # presentation.json @3 opening hints (fields, exchange, trails_of, select) + charts.
    pres = json.loads((pkg / C.PRESENTATION_FILE).read_bytes())
    assert pres["format"] == C.PRESENTATION_FORMAT
    opening = pres["opening"]
    assert opening["fields"] == [{"field_id": "field-conc-Sugar", "drawn": ["volume"]}]
    assert opening["exchange"] == {"track_id": "exchange-Sugar"}
    assert opening["trails_of"] == "cell_0"
    assert opening["select"] == "cell_0"
    assert len(pres["charts"]) >= 2

    # wave2_coupled_swimmers.py imports engine modules (loading JAX), so verify syntax via AST only.
    driver_src = (ROOT / "validation/spatial_replay/wave2_coupled_swimmers.py").read_text()
    assert "cells.records.continuum_replay" in imported(driver_src)


def test_continuum_replay_refuses_skipped_exchange_boundary_and_mid_interval_start(tmp_path):
    """B1 / Lean Finding 1: skipping an exchange boundary (steps 0,2,3,4 -> 8 skipping 6) or
    starting mid-interval (step 1) must fail closed and delete staging."""
    spec = _continuum_spec(k_exch=2)
    meta = _continuum_metadata()
    dt = 5e-5

    # Case 1: steps 0, 2, 3, 4 succeed, then jumping to step 8 (skipping boundary 6) fails closed.
    pkg_skip = tmp_path / "skip-6"
    reached = []
    with pytest.raises(crep.RecordingRefused, match="skipped exchange-interval boundary"):
        with crep.ContinuumReplayRecorder(pkg_skip, spec, metadata=meta) as r:
            r.record_initial(0.0, _continuum_state(0))
            for step in (2, 3, 4, 8):
                r.record_live_segment(_continuum_segment(step * dt, _continuum_state(step)))
                reached.append(step)
    assert reached == [2, 3, 4]
    assert list(tmp_path.iterdir()) == []

    # Case 2: mid-interval record_initial (step 1 when k_exch == 2) fails closed.
    pkg_mid = tmp_path / "mid-init"
    with pytest.raises(crep.RecordingRefused, match="exchange-interval boundary"):
        with crep.ContinuumReplayRecorder(pkg_mid, spec, metadata=meta) as r:
            r.record_initial(dt, _continuum_state(1))
    assert list(tmp_path.iterdir()) == []


def test_continuum_replay_partial_exchange_stride_flush_timestamp_and_parity(tmp_path):
    """B2 / Lean Finding 2: finalizing mid-stride stamps the last exchange boundary time (NEVER
    the trailing mid-interval bodies time) and matches dense cumulative exchange bit-for-bit."""
    spec = _continuum_spec(k_exch=2)
    meta = _continuum_metadata()
    dt = 5e-5
    d2 = np.array([[[0.5, -0.25], [0.125, 0.0625]], [[0.0, 0.0], [0.25, -0.125]]], np.float64)
    d4 = np.array([[[0.25, 0.125], [-0.0625, 0.5]], [[0.0625, 0.0], [0.0, 0.125]]], np.float64)
    d6 = np.array([[[-0.125, 0.25], [0.25, -0.25]], [[0.0, -0.0625], [0.125, 0.0]]], np.float64)
    vox_a = np.array([[0, 1], [10, 11]], dtype=np.int64)
    vox_b = np.array([[1, 2], [9, 10]], dtype=np.int64)

    def _record(folder, steps_and_states, stride):
        opts = crep.ContinuumReplayOptions(exchange_stride_intervals=stride)
        with crep.ContinuumReplayRecorder(folder, spec, metadata=meta, options=opts) as r:
            t0, st0 = steps_and_states[0]
            r.record_initial(t0, st0)
            for t_s, st in steps_and_states[1:]:
                r.record_live_segment(_continuum_segment(t_s, st))
            rep = r.finalize()
        assert [rep["readable"], rep["problems"], rep["notes"]] == [True, [], []]

    def _cumulative_by_port_voxel(folder, species):
        tracks, _ = entries(folder, "run-0")
        arrs = tracks[f"exchange-{species}"][0]["arrays"]
        cells = stored(folder, arrs["cell"], "run-0")
        amts = stored(folder, arrs["amount"], "run-0")
        valid = stored(folder, arrs["validity"], "run-0")
        totals = [{}, {}]
        for row in range(cells.shape[0]):
            for p in range(cells.shape[1]):
                if not valid[row, p]:
                    continue
                for k in range(cells.shape[2]):
                    v = int(cells[row, p, k])
                    totals[p][v] = totals[p].get(v, 0.0) + float(amts[row, p, k])
        return [{v: val for v, val in sorted(d.items()) if val != 0.0} for d in totals]

    # Single completed interval + trailing mid-interval body step: steps 0, 2, 3 (stride=2).
    short_seq = [
        (0.0, _continuum_state(0, voxels=vox_a)),
        (2 * dt, _continuum_state(2, voxels=vox_a, debits=d2)),
        (3 * dt, _continuum_state(3, voxels=vox_a, debits=d2)),
    ]
    _record(tmp_path / "short-dense", short_seq, stride=1)
    _record(tmp_path / "short-strided", short_seq, stride=2)
    assert stored(tmp_path / "short-strided", "bodies-time-s0", "run-0").tolist() == [
        0.0,
        2 * dt,
        3 * dt,
    ]
    assert stored(tmp_path / "short-strided", "field-time-s0", "run-0").tolist() == [0.0, 2 * dt]
    assert stored(tmp_path / "short-strided", "exchange-time-s0", "run-0").tolist() == [0.0, 2 * dt]
    for sp in ("Sugar", "Water"):
        got = _cumulative_by_port_voxel(tmp_path / "short-strided", sp)
        ref = _cumulative_by_port_voxel(tmp_path / "short-dense", sp)
        assert [
            {v: bits(val) for v, val in d.items()} for d in got
        ] == [{v: bits(val) for v, val in d.items()} for d in ref]

    # Full 2-interval stride + trailing 1-interval partial stride + mid-interval step: 0,2,4,6,7.
    long_seq = [
        (0.0, _continuum_state(0, voxels=vox_a)),
        (2 * dt, _continuum_state(2, voxels=vox_a, debits=d2)),
        (4 * dt, _continuum_state(4, voxels=vox_b, debits=d4)),
        (6 * dt, _continuum_state(6, voxels=vox_a, debits=d6)),
        (7 * dt, _continuum_state(7, voxels=vox_a, debits=d6)),
    ]
    _record(tmp_path / "long-dense", long_seq, stride=1)
    _record(tmp_path / "long-strided", long_seq, stride=2)
    assert stored(tmp_path / "long-strided", "exchange-time-s0", "run-0").tolist() == [
        0.0,
        4 * dt,
        6 * dt,
    ]
    for sp in ("Sugar", "Water"):
        got = _cumulative_by_port_voxel(tmp_path / "long-strided", sp)
        ref = _cumulative_by_port_voxel(tmp_path / "long-dense", sp)
        assert [
            {v: bits(val) for v, val in d.items()} for d in got
        ] == [{v: bits(val) for v, val in d.items()} for d in ref]


def test_continuum_replay_b3_b4_b5_regressions(tmp_path):
    """Regressions for B3 (swapped port ownership propulsion rotation), B4 (offline scheduled
    rotor control switch preserving right-limit rotor_speed), and B5 (up-front option checks)."""
    meta = _continuum_metadata()
    dt = 5e-5

    # B3: p_0 -> cell_1 (+90 deg about z), p_1 -> cell_0 (identity); body v = [1, 0, 0] um/s.
    spec_b3 = _continuum_spec(k_exch=2, swap_ports=True)
    rot_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    orients = {"cell_0": np.eye(3), "cell_1": rot_z90}
    prop = {
        cid: SimpleNamespace(
            linear_velocity_m_per_s=np.array([1e-6, 0.0, 0.0], dtype=np.float64),
            frame="body",
            total_viscous_power_pJ_s=0.5,
            rotor_ids=(),
            rotor_speed_rad_s=None,
        )
        for cid in ("cell_0", "cell_1")
    }
    b3_dir = tmp_path / "b3"
    with crep.ContinuumReplayRecorder(b3_dir, spec_b3, metadata=meta) as r:
        r.record_initial(
            0.0,
            _continuum_state(0),
            context=crep.LiveStepContext(cell_orientations_so3=orients, propulsion=prop),
        )
        r.record_live_segment(
            _continuum_segment(2 * dt, _continuum_state(2), propulsion=prop),
            context=crep.LiveStepContext(cell_orientations_so3=orients, propulsion=prop),
        )
        assert r.finalize()["problems"] == []
    vel = stored(b3_dir, "body-velocity-value-s0", "run-0")
    assert np.allclose(vel[:, 0], [1.0, 0.0, 0.0], atol=1e-15, rtol=0.0)
    assert np.allclose(vel[:, 1], [0.0, 1.0, 0.0], atol=1e-15, rtol=0.0)

    # B4: offline record_window at scheduled rotor switch preserves observed right-limit speed.
    spec_b4 = _continuum_spec(
        k_exch=2,
        rotor_controls=[
            {
                "rotor_id": "rot_0",
                "direction": [{"time": 0.0, "direction": 1}, {"time": 2 * dt, "direction": -1}],
            },
            {"rotor_id": "rot_1", "direction": [{"time": 0.0, "direction": 1}]},
        ],
    )
    states = [_continuum_state(step) for step in (0, 2, 4)]
    history = _SynthContinuumState(
        *(np.stack([getattr(st, f) for st in states], axis=0) for f in _SynthContinuumState._fields)
    )
    win_times = np.array([0.0, 2 * dt, 4 * dt], dtype=np.float64)
    obs = SimpleNamespace(
        times=win_times,
        rotor_speed_rad_s=np.array([[10.0, 5.0], [-10.0, 5.0], [-10.0, 5.0]], dtype=np.float64),
    )
    win = SimpleNamespace(times=win_times, history=history, observations=obs, start_step=0)
    b4_dir = tmp_path / "b4"
    assert crep.export_continuum_replay(b4_dir, spec_b4, win, metadata=meta)["problems"] == []
    tracks_b4, _ = entries(b4_dir, "run-0")
    rs_s0, rs_s1 = (entry["arrays"] for entry in tracks_b4["rotor-speed"])
    assert stored(b4_dir, rs_s0["value"], "run-0").tolist() == [[10.0, 5.0], [0.0, 0.0]]
    assert stored(b4_dir, rs_s0["validity"], "run-0").tolist() == [[1, 1], [0, 0]]
    assert stored(b4_dir, rs_s1["value"], "run-0").tolist() == [[-10.0, 5.0], [-10.0, 5.0]]
    assert "validity" not in rs_s1

    # B5: unvalidated primary_field_species / focal_cell_id refused up front before staging.
    spec_b5 = _continuum_spec(k_exch=2)
    b5_root = tmp_path / "b5"
    b5_root.mkdir()
    for bad_opts, match in (
        (crep.ContinuumReplayOptions(primary_field_species="pH"), "primary_field_species='pH'"),
        (
            crep.ContinuumReplayOptions(primary_field_species="Sugra"),
            "primary_field_species='Sugra'",
        ),
        (crep.ContinuumReplayOptions(focal_cell_id="cell_999"), "focal_cell_id='cell_999'"),
        (crep.ContinuumReplayOptions(focal_cell_id=""), "focal_cell_id"),
    ):
        with pytest.raises(crep.RecordingRefused, match=match):
            crep.ContinuumReplayRecorder(b5_root / "bad", spec_b5, metadata=meta, options=bad_opts)
    assert list(b5_root.iterdir()) == []


@pytest.mark.parametrize(
    "case",
    ("implicit_baselines", "explicit_and_phase1_disjoint"),
)
def test_continuum_replay_increment_storage_parity_debits_and_refusals(tmp_path, case):
    """FR-84 Phase 2d / Lean Finding 1a: pure-host increment-mode display reconstruction across
    explicit and implicit baselines, exact sub-ULP debit preservation, Phase 1 weight recovery,
    and up-front refusals (zero JAX)."""
    meta = _continuum_metadata()
    dt = 5e-5
    v_vox = 1e-3  # 1 um^3 in pL
    nz, ny, nx = 2, 2, 3

    if case == "implicit_baselines":
        # Exercise all 4 implicit initial forms:
        # uniform, gaussian_pulse, linear_gradient, and explicit_array.
        explicit_arr = np.linspace(2.0, 4.2, nx * ny * nz, dtype=np.float64)
        spec_inc = _continuum_spec(k_exch=2)
        spec_inc["model"]["species"].extend([{"id": "Grad"}, {"id": "Expl"}])
        for cell in spec_inc["model"]["cells"]:
            cell["initial_amount_fmol"]["Grad"] = 1e-3
            cell["initial_amount_fmol"]["Expl"] = 1e-3
        op = spec_inc["model"]["operators"][0]
        op["grid"]["storage_mode"] = "increment"
        op["species"] = [
            {"id": "Sugar", "initial": {"form": "uniform", "concentration_mM": 4.0}},
            {
                "id": "Water",
                "initial": {
                    "form": "gaussian_pulse",
                    "baseline_mM": 55000.0,
                    "pulses": [
                        {"amplitude_mM": 1.0, "center_m": [1.5e-6, 1.0e-6, 1.0e-6], "sigma_m": 1e-6}
                    ],
                },
            },
            {
                "id": "Grad",
                "initial": {
                    "form": "linear_gradient",
                    "base_mM": 10.0,
                    "gradient_mM_per_m": [1e6, 2e6, 4e6],
                    "origin_m": [0.5e-6, 0.0, 0.0],
                },
            },
            {
                "id": "Expl",
                "initial": {
                    "form": "explicit_array",
                    "concentration_mM": explicit_arr.reshape((nz, ny, nx)).tolist(),
                },
            },
        ]
        # Exact analytical implicit baselines (mM * v_vox):
        # Sugar: 4.0, Water: 55000.0, Grad at box center (1.5, 1.0, 1.0) um:
        #   10 + 1*(1.5-0.5) + 2*1.0 + 4*1.0 = 17.0, Expl: mean(explicit_arr) = 3.1.
        expected_base = (
            np.array([4.0, 55000.0, 17.0, float(np.mean(explicit_arr))], dtype=np.float64) * v_vox
        )
        tiny_transfer = 2.0**-50  # strictly sub-ULP on 55.0 fmol (ulp(55.0) = 2^-47)
        d0 = np.zeros((4, nz, ny, nx), dtype=np.float64)
        d0[0] = 0.25 * v_vox
        d0[2] = -0.5 * v_vox
        d0[3] = (explicit_arr.reshape((nz, ny, nx)) - float(np.mean(explicit_arr))) * v_vox
        d2 = d0.copy()
        d2[0, 0, 0, 0] -= 0.125 * v_vox
        d2[1, 0, 0, 0] += tiny_transfer  # sub-ULP on 55.0 fmol bulk display grid
        tot0 = expected_base[:, None, None, None] + d0
        tot2 = expected_base[:, None, None, None] + d2
        assert tot2[1, 0, 0, 0] == tot0[1, 0, 0, 0]
        debits_2 = np.zeros((4, 2, 2), dtype=np.float64)
        debits_2[0, 0, 0] = 0.125 * v_vox
        debits_2[1, 0, 0] = -tiny_transfer
        samp = np.array(
            [[4.25, 4.25], [55000.0, 55000.0], [16.5, 16.5], [3.1, 3.1]], dtype=np.float64
        )
        vox = np.array([[0, 1], [10, 11]], dtype=np.int64)
        amt_c = np.array(
            [[1e-3, 1e-3], [55.0, 55.0], [4e-3, 4e-3], [1e-3, 1e-3], [1e-3, 1e-3]],
            dtype=np.float64,
        )
        ang0 = np.array([0.0, 0.0], dtype=np.float64)
        ang2 = np.array([0.5, 0.25], dtype=np.float64)
        s0_inc = _SynthIncrementContinuumState(
            np.int64(0), d0, samp, vox, np.zeros_like(debits_2), amt_c, ang0
        )
        s2_inc = _SynthIncrementContinuumState(
            np.int64(2), d2, samp, vox, debits_2, amt_c, ang2
        )

        spec_tot = _continuum_spec(k_exch=2)
        spec_tot["model"]["species"] = list(spec_inc["model"]["species"])
        spec_tot["model"]["cells"] = [dict(c) for c in spec_inc["model"]["cells"]]
        spec_tot["model"]["operators"][0]["species"] = [
            {"id": s} for s in ("Sugar", "Water", "Grad", "Expl")
        ]
        s0_tot = _SynthContinuumState(
            np.int64(0), tot0, samp, vox, np.zeros_like(debits_2), amt_c, ang0
        )
        s2_tot = _SynthContinuumState(
            np.int64(2), tot2, samp, vox, debits_2, amt_c, ang2
        )

        pkg_inc, pkg_tot = tmp_path / "inc-implicit", tmp_path / "tot-implicit"
        for pkg, sp, st0, st2 in (
            (pkg_inc, spec_inc, s0_inc, s2_inc),
            (pkg_tot, spec_tot, s0_tot, s2_tot),
        ):
            with crep.ContinuumReplayRecorder(pkg, sp, metadata=meta) as r:
                r.record_initial(0.0, st0)
                r.record_live_segment(_continuum_segment(2 * dt, st2))
                rep = r.finalize()
            assert [rep["readable"], rep["problems"], rep["notes"]] == [True, [], []]

        # Display concentration grids match total mode bit-for-bit across all 4 species.
        for sp_id in ("Sugar", "Water", "Grad", "Expl"):
            aid = f"field-conc-{sp_id}-samples-value-s0"
            got_bytes = stored(pkg_inc, aid, "run-0").tobytes()
            ref_bytes = stored(pkg_tot, aid, "run-0").tobytes()
            assert got_bytes == ref_bytes
        # Sub-ULP debit on 55,000 mM Water is preserved bit-for-bit (never from display totals).
        tracks_inc, _ = entries(pkg_inc, "run-0")
        ex_w = stored(pkg_inc, tracks_inc["exchange-Water"][0]["arrays"]["amount"], "run-0")
        assert bits(float(ex_w[1, 0, 0])) == bits(-tiny_transfer)
        return

    # Case 2: explicit baseline_concentration_mM (including 0.0), Phase 1 disjoint increment
    # reconstruction without field_last_interval_slot_debit_fmol, and up-front/runtime refusals.
    spec_p1 = _continuum_spec(k_exch=2)
    op = spec_p1["model"]["operators"][0]
    op["overlap_mode"] = "disjoint_only"
    op["grid"]["storage_mode"] = "increment"
    op["species"] = [
        {
            "id": "Sugar",
            "initial": {"form": "uniform", "concentration_mM": 4.0},
            "baseline_concentration_mM": 0.0,
        },
        {
            "id": "Water",
            "initial": {"form": "uniform", "concentration_mM": 55000.0},
            "baseline_concentration_mM": 50000.0,
        },
    ]
    base_p1 = np.array([0.0, 50000.0 * v_vox], dtype=np.float64)
    d0 = np.stack(
        [np.full((nz, ny, nx), 4.0 * v_vox), np.full((nz, ny, nx), 5000.0 * v_vox)], axis=0
    )
    d2 = d0.copy()
    d2[0, 0, 0, 0] -= 0.0625 * v_vox
    d2[0, 0, 0, 1] -= 0.0625 * v_vox
    vox = np.array([[0, 1], [10, 11]], dtype=np.int64)
    w = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    stage_in = np.array([[4.0 * v_vox, 4.0 * v_vox], [55.0, 55.0]], dtype=np.float64)
    uptake = np.array([[0.125 * v_vox, 0.0], [0.0, 0.0]], dtype=np.float64)
    samp = np.array([[4.0, 4.0], [55000.0, 55000.0]], dtype=np.float64)
    amt_c = np.array([[1e-3, 1e-3], [55.0, 55.0], [4e-3, 4e-3]], dtype=np.float64)
    s0_p1 = _SynthPhase1IncrementState(
        np.int64(0), d0, samp, vox, w, stage_in, np.zeros_like(uptake), amt_c, np.zeros(2)
    )
    s2_p1 = _SynthPhase1IncrementState(
        np.int64(2), d2, samp, vox, w, stage_in, uptake, amt_c, np.array([0.5, 0.25])
    )
    pkg_p1 = tmp_path / "inc-phase1"
    with crep.ContinuumReplayRecorder(pkg_p1, spec_p1, metadata=meta) as r:
        r.record_initial(0.0, s0_p1)
        r.record_live_segment(_continuum_segment(2 * dt, s2_p1))
        rep = r.finalize()
    assert [rep["readable"], rep["problems"], rep["notes"]] == [True, [], []]
    got_sugar = stored(pkg_p1, "field-conc-Sugar-samples-value-s0", "run-0")
    got_water = stored(pkg_p1, "field-conc-Water-samples-value-s0", "run-0")
    assert np.array_equal(got_sugar[0], (base_p1[0] + d0[0]) / v_vox)
    assert np.array_equal(got_water[0], (base_p1[1] + d0[1]) / v_vox)
    tracks_p1, _ = entries(pkg_p1, "run-0")
    ex_s = stored(pkg_p1, tracks_p1["exchange-Sugar"][0]["arrays"]["amount"], "run-0")
    assert np.allclose(ex_s[1, 0], [0.0625 * v_vox, 0.0625 * v_vox], atol=0.0, rtol=0.0)

    # Up-front refusals (leave staging parent empty) & runtime increment-state refusals.
    ref_root = tmp_path / "refusals"
    ref_root.mkdir()
    bad_mode = _continuum_spec(k_exch=2)
    bad_mode["model"]["operators"][0]["grid"]["storage_mode"] = "bogus"
    with pytest.raises(crep.RecordingRefused, match="unsupported grid.storage_mode"):
        crep.ContinuumReplayRecorder(ref_root / "bad-mode", bad_mode, metadata=meta)
    bad_tot_base = _continuum_spec(k_exch=2)
    bad_tot_base["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 1.0
    with pytest.raises(crep.RecordingRefused, match="baseline_concentration_mM"):
        crep.ContinuumReplayRecorder(ref_root / "bad-base", bad_tot_base, metadata=meta)
    assert list(ref_root.iterdir()) == []

    # Mismatched total state on increment spec and d <= -baseline must fail closed.
    with pytest.raises(crep.RecordingRefused, match="field_amount_increment_fmol"):
        with crep.ContinuumReplayRecorder(ref_root / "mismatch", spec_p1, metadata=meta) as r:
            r.record_initial(0.0, _continuum_state(0))
    d_bad = d0.copy()
    d_bad[1, 0, 0, 0] = -base_p1[1]
    with pytest.raises(crep.RecordingRefused, match="positivity"):
        with crep.ContinuumReplayRecorder(ref_root / "nonpos", spec_p1, metadata=meta) as r:
            r.record_initial(0.0, s0_p1._replace(field_amount_increment_fmol=d_bad))
    assert list(ref_root.iterdir()) == []


def test_continuum_replay_live_growth_volume_and_fallback_pH(tmp_path):
    """Finding 6 regression: ContinuumReplayRecorder uses live cell volumes
    (growth_volume_increment_pL / volume_increment_pL) for both intracellular concentrations and
    fallback cell pH, handles dormant division slots without dividing by zero, and refuses
    non-positive active cell volumes."""
    import copy
    import math

    kb_mM = 0.1  # pK_b = 4.0 at standard_concentration_mM = 1000.0
    bounds = {fk: {"kind": "neumann"} for fk in ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")}
    spec = {
        "model": {
            "id": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "standard_concentration_mM": 1000.0,
            "species": [
                {"id": "S"},
                {"id": "H", "standard_mu_RT": 0.0},
                {"id": "B", "standard_mu_RT": 0.0, "protonated_standard_mu_RT": -4.0 * math.log(10.0)},
            ],
            "stage_reads": [
                {
                    "read_id": "cells.kind.rapid_proton_buffer@1",
                    "proton_row": "H",
                    "buffers": {"cell_0": ["B"]},
                }
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": 0.002,
                    "initial_amount_fmol": {"S": 0.004, "H": 0.0012, "B": 0.002},
                }
            ],
            "membranes": [{"id": "mem_0", "inside": "cell_0", "outside": "port_0"}],
            "operators": [
                {
                    "law": "cells.operator.continuum_field_exchange@1",
                    "overlap_mode": "disjoint_only",
                    "grid": {
                        "shape": [2, 2, 2],
                        "low_m": [0.0, 0.0, 0.0],
                        "spacing_m": [5e-6, 5e-6, 5e-6],
                        "boundaries": bounds,
                    },
                    "species": [{"id": "S"}],
                    "ports": [
                        {
                            "id": "p_0",
                            "outside_node": "port_0",
                            "exchange_interval_steps": 1,
                            "initial_position_m": [2.5e-6, 2.5e-6, 2.5e-6],
                        }
                    ],
                }
            ],
        },
        "experiment": {"end_time": 2e-3},
        "execution": {
            "dt": 1e-3,
            "solver": "cells.solver.imex_ars222_face_electromigration@1",
            "precision": "float64",
            "backend": "cpu",
            "jit": False,
        },
    }
    v_vox = 0.125  # 5 um cube -> 0.125 pL
    grid_amt = np.full((1, 2, 2, 2), 2.0 * v_vox, dtype=np.float64)

    def _grow_state(step_k, dv_pL, *, attr="growth_volume_increment_pL"):
        kw = {
            "field_step_count": np.array([step_k], dtype=np.int64),
            "field_amount_fmol": grid_amt,
            "field_sampled_concentration_mM": np.array([[2.0]], dtype=np.float64),
            "field_anchored_voxels": np.array([[0]], dtype=np.int64),
            "field_anchored_weights": np.array([[1.0]], dtype=np.float64),
            "field_stage_in_amount_fmol": np.array([[2.0 * v_vox]], dtype=np.float64),
            "field_last_interval_uptake_fmol": np.zeros((1, 1), dtype=np.float64),
            "amount_increment": np.zeros((3, 1), dtype=np.float64),
            attr: np.array([dv_pL], dtype=np.float64),
        }
        return SimpleNamespace(**kw)

    opts = crep.ContinuumReplayOptions(
        run_id="growth-live-vol",
        run_label="Live growth volume replay",
        include_intracellular_species=("S",),
        primary_field_species="S",
    )
    meta = _continuum_metadata()
    for attr in ("growth_volume_increment_pL", "volume_increment_pL"):
        pkg = tmp_path / f"pkg-{attr}"
        states = [_grow_state(k, 0.001 * k, attr=attr) for k in (0, 1, 2)]
        with crep.ContinuumReplayRecorder(pkg, spec, metadata=meta, options=opts) as r:
            r.record_initial(0.0, states[0])
            for k in (1, 2):
                r.record_live_segment(
                    SimpleNamespace(
                        end_time=k * 1e-3,
                        end_step=k,
                        checkpoint=SimpleNamespace(state=states[k]),
                        propulsion=None,
                        observations=None,
                        field_readout=None,
                        port_positions=None,
                    )
                )
            rep = r.finalize()
        assert [rep["readable"], rep["problems"], rep["notes"]] == [True, [], []]
        checked = V.check(pkg)
        assert [checked["readable"], checked["problems"], checked["notes"]] == [True, [], []]

        tracks, _ = entries(pkg, "growth-live-vol")
        got_s = stored(pkg, tracks["cell-conc-S"][0]["arrays"]["value"], "growth-live-vol").ravel()
        assert np.allclose(got_s, [2.0, 4.0 / 3.0, 1.0], rtol=1e-12, atol=0.0)
        got_ph = stored(pkg, tracks["cell-pH"][0]["arrays"]["value"], "growth-live-vol").ravel()
        expected_ph = []
        for vol in (0.002, 0.003, 0.004):
            h_tot = 0.0012 / vol
            b_tot = 0.002 / vol
            b_coef = kb_mM + b_tot - h_tot
            h_free = 0.5 * (-b_coef + math.sqrt(b_coef * b_coef + 4.0 * kb_mM * h_tot))
            expected_ph.append(-math.log10(h_free / 1000.0))
        assert np.allclose(got_ph, expected_ph, rtol=1e-12, atol=0.0)
        assert got_ph[0] < got_ph[1] < got_ph[2]

    # Dormant cell with zero live volume must not divide by zero; non-positive active cell is refused.
    spec_2c = copy.deepcopy(spec)
    spec_2c["model"]["cells"].append(
        {"id": "cell_1", "volume_pL": 0.002, "initial_amount_fmol": {"S": 0.0, "H": 0.0, "B": 0.0}}
    )
    spec_2c["model"]["stage_reads"][0]["buffers"]["cell_1"] = ["B"]
    pkg_dorm = tmp_path / "pkg-dormant"
    with crep.ContinuumReplayRecorder(pkg_dorm, spec_2c, metadata=meta, options=opts) as r:
        st_dorm = SimpleNamespace(
            field_step_count=np.array([0], dtype=np.int64),
            field_amount_fmol=grid_amt,
            field_sampled_concentration_mM=np.array([[2.0]], dtype=np.float64),
            field_anchored_voxels=np.array([[0]], dtype=np.int64),
            field_anchored_weights=np.array([[1.0]], dtype=np.float64),
            field_stage_in_amount_fmol=np.array([[2.0 * v_vox]], dtype=np.float64),
            field_last_interval_uptake_fmol=np.zeros((1, 1), dtype=np.float64),
            amount_increment=np.zeros((3, 2), dtype=np.float64),
            growth_volume_increment_pL=np.array([0.002, -0.002], dtype=np.float64),
            division_active_cell_mask=np.array([1, 0], dtype=np.int64),
        )
        r.record_initial(0.0, st_dorm)
        rep_d = r.finalize()
    assert [rep_d["readable"], rep_d["problems"], rep_d["notes"]] == [True, [], []]
    tracks_d, _ = entries(pkg_dorm, "growth-live-vol")
    got_sd = stored(pkg_dorm, tracks_d["cell-conc-S"][0]["arrays"]["value"], "growth-live-vol")[0]
    assert np.allclose(got_sd, [1.0, 0.0], rtol=1e-12, atol=0.0)

    with pytest.raises(crep.RecordingRefused, match="non-positive active cell volumes"):
        with crep.ContinuumReplayRecorder(tmp_path / "pkg-bad-vol", spec, metadata=meta, options=opts) as r:
            r.record_initial(0.0, _grow_state(0, -0.002))


def test_continuum_replay_buffered_division_lifetimes_and_dormant_ports(tmp_path):
    """Findings 6 & 7 regression: buffered dividing continuum replay in both 'total' and
    'increment' storage modes exports canonical entity lifetimes and track validity masks directly
    from division_active_cell_mask (preserving the pre-event sample convention and left-limit
    boundary masking), skips free-proton positivity checks on inactive dormant ports while keeping
    active-port <= 0 fail-closed, leaves non-dividing packages unchanged, and passes both the
    Python validator and the Node JS spatial replay reader with alive('cell_1', t) exact."""
    import copy
    import json
    import math
    import shutil
    import subprocess
    from typing import NamedTuple

    h_free_target = 10.0 ** (-6.5) * 1000.0  # ~0.000316228 mM (pH 6.5)
    ph_expected = -math.log10(h_free_target / 1000.0)
    v_vox = 0.125  # 5 um cube -> 0.125 pL
    bounds = {
        fk: {"kind": "neumann"} for fk in ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")
    }
    base_conc = np.array([2.0, 1.0, 2.0], dtype=np.float64)  # [S, H, B] mM

    def _make_spec(storage_mode: str, *, dividing: bool = True) -> dict:
        grid_cfg = {
            "shape": [2, 2, 2],
            "low_m": [0.0, 0.0, 0.0],
            "spacing_m": [5e-6, 5e-6, 5e-6],
            "boundaries": bounds,
            "storage_mode": storage_mode,
        }
        grid_species = [
            {"id": sid, **({"baseline_concentration_mM": val} if storage_mode == "increment" else {})}
            for sid, val in (("S", 2.0), ("H", 1.0), ("B", 2.0))
        ]
        operators = [
            {
                "law": "cells.operator.continuum_field_exchange@1",
                "overlap_mode": "disjoint_only",
                "electrolyte": {"kind": "grounded_electrolyte"},
                "grid": grid_cfg,
                "species": grid_species,
                "ports": [
                    {
                        "id": "p_0",
                        "outside_node": "port_0",
                        "exchange_interval_steps": 1,
                        "initial_position_m": [2.5e-6, 2.5e-6, 2.5e-6],
                    },
                    {
                        "id": "p_1",
                        "outside_node": "port_1",
                        "exchange_interval_steps": 1,
                        "initial_position_m": [7.5e-6, 7.5e-6, 2.5e-6],
                    },
                ],
            }
        ]
        exp_cfg: dict = {"end_time": 4e-3}
        if dividing:
            operators.append(
                {
                    "law": "cells.operator.moving_slot_division@1",
                    "dormant_cells": ["cell_1"],
                }
            )
            exp_cfg["moving_slot_division_events"] = [
                {
                    "time": 2e-3,
                    "mother": "cell_0",
                    "daughter": "cell_1",
                    "volume_fraction": 0.5,
                    "area_fraction": 0.5,
                }
            ]
        return {
            "model": {
                "id": "cells.model.resolved_pump_composite@1",
                "inner_model": "cells.model.resolved_pump_tissue@3",
                "standard_concentration_mM": 1000.0,
                "species": [
                    {"id": "S"},
                    {"id": "H", "standard_mu_RT": 0.0},
                    {
                        "id": "B",
                        "standard_mu_RT": 0.0,
                        "protonated_standard_mu_RT": -6.5 * math.log(10.0),
                    },
                ],
                "stage_reads": [
                    {
                        "read_id": "cells.kind.rapid_proton_buffer@1",
                        "proton_row": "H",
                        "buffers": {
                            "cell_0": ["B"],
                            "cell_1": ["B"],
                            "port_0": ["B"],
                            "port_1": ["B"],
                        },
                    }
                ],
                "cells": [
                    {
                        "id": "cell_0",
                        "volume_pL": 0.002,
                        "initial_amount_fmol": {"S": 0.004, "H": 0.002, "B": 0.004},
                    },
                    {
                        "id": "cell_1",
                        "volume_pL": 0.002,
                        "initial_amount_fmol": {"S": 0.004, "H": 0.002, "B": 0.004},
                    },
                ],
                "extracellular": [
                    {"id": "port_0", "volume_pL": v_vox},
                    {"id": "port_1", "volume_pL": v_vox},
                ],
                "membranes": [
                    {"id": "mem_0", "inside": "cell_0", "outside": "port_0"},
                    {"id": "mem_1", "inside": "cell_1", "outside": "port_1"},
                ],
                "operators": operators,
            },
            "experiment": exp_cfg,
            "execution": {
                "dt": 1e-3,
                "solver": "cells.solver.imex_ars222_face_electromigration@1",
                "precision": "float64",
                "backend": "cpu",
                "jit": False,
            },
        }

    def _row_state(
        step_k: int,
        storage_mode: str,
        *,
        div_mask: tuple[int, int] | None,
        h_sampled: tuple[float, float],
    ):
        grid_tot = np.broadcast_to(base_conc[:, None, None, None] * v_vox, (3, 2, 2, 2)).copy()
        sampled = np.array(
            [[2.0, 2.0 if h_sampled[1] > 0.0 else 0.0], list(h_sampled), [2.0, 2.0]],
            dtype=np.float64,
        )
        debit = np.zeros((3, 2, 1), dtype=np.float64)
        if step_k > 0:
            debit[0, 0, 0] = 1e-4
            if div_mask is None or div_mask[1] > 0:
                debit[0, 1, 0] = 1e-4
        kw = {
            "field_step_count": np.array([step_k], dtype=np.int64),
            "field_sampled_concentration_mM": sampled,
            "field_anchored_voxels": np.array([[0], [3]], dtype=np.int64),
            "field_anchored_weights": np.array([[1.0], [1.0]], dtype=np.float64),
            "field_stage_in_amount_fmol": np.full((3, 2), 2.0 * v_vox, dtype=np.float64),
            "field_last_interval_uptake_fmol": debit[:, :, 0],
            "field_last_interval_slot_debit_fmol": debit,
            "amount_increment": np.zeros((3, 2), dtype=np.float64),
        }
        if storage_mode == "increment":
            kw["field_amount_increment_fmol"] = np.zeros_like(grid_tot)
        else:
            kw["field_amount_fmol"] = grid_tot
        if div_mask is not None:
            kw["division_active_cell_mask"] = np.array(div_mask, dtype=np.int64)
        return kw

    meta = _continuum_metadata()
    masks = [(1, 0), (1, 0), (1, 0), (1, 1), (1, 1)]  # pre-event sample at t=2ms, birth at t=3ms
    times = np.array([k * 1e-3 for k in range(5)], dtype=np.float64)
    node_bin = shutil.which("node")
    assert node_bin is not None
    repo_root = Path(__file__).resolve().parents[2]
    pkg_js_uri = (repo_root / "visualizer/src/spatial/package.js").as_uri()
    folder_mjs_uri = (repo_root / "visualizer/tools/lib/package_folder.mjs").as_uri()

    for storage_mode in ("total", "increment"):
        spec = _make_spec(storage_mode, dividing=True)
        run_id = f"div-{storage_mode}"
        opts = crep.ContinuumReplayOptions(
            run_id=run_id,
            run_label=f"Buffered dividing replay ({storage_mode})",
            include_intracellular_species=("S",),
            primary_field_species="pH",
        )
        pkg_dir = tmp_path / f"pkg-{storage_mode}"

        if storage_mode == "total":
            # Offline record_window path
            row_dicts = [
                _row_state(
                    k,
                    storage_mode,
                    div_mask=masks[k],
                    h_sampled=(h_free_target, h_free_target if masks[k][1] else 0.0),
                )
                for k in range(5)
            ]
            fields = tuple(row_dicts[0].keys())
            Hist = NamedTuple("Hist", [(f, np.ndarray) for f in fields])
            hist = Hist(*(np.stack([rd[f] for rd in row_dicts], axis=0) for f in fields))
            win = SimpleNamespace(times=times, history=hist, observations=None, start_step=0)
            rep = crep.export_continuum_replay(pkg_dir, spec, win, metadata=meta, options=opts)
        else:
            # Live segment path with dormant NaN readout + interior stream cut at birth (t=3ms)
            with crep.ContinuumReplayRecorder(pkg_dir, spec, metadata=meta, options=opts) as r:
                s0 = SimpleNamespace(
                    **_row_state(
                        0, storage_mode, div_mask=masks[0], h_sampled=(h_free_target, 0.0)
                    )
                )
                r.record_initial(
                    0.0,
                    s0,
                    field_readout=SimpleNamespace(
                        sampled_pH=np.array([ph_expected, np.nan]),
                        live_cell_pH=np.array([ph_expected, np.nan]),
                    ),
                )
                for k in range(1, 5):
                    sk = SimpleNamespace(
                        **_row_state(
                            k,
                            storage_mode,
                            div_mask=masks[k],
                            h_sampled=(h_free_target, h_free_target if masks[k][1] else 0.0),
                        )
                    )
                    ctx = None
                    if k == 3:
                        # Stage a discrete port position update at t=3ms to exercise left_limit
                        ctx = crep.LiveStepContext(
                            boundary_event=SimpleNamespace(
                                positions_m={
                                    "p_0": [2.5e-6, 2.5e-6, 2.5e-6],
                                    "p_1": [7.5e-6, 7.0e-6, 2.5e-6],
                                },
                                wrap_increments={},
                                reflection_increments={},
                                clamped_axes={},
                            )
                        )
                    r.record_live_segment(
                        SimpleNamespace(
                            end_time=float(times[k]),
                            end_step=k,
                            checkpoint=SimpleNamespace(state=sk),
                            propulsion=None,
                            observations=None,
                            field_readout=SimpleNamespace(
                                sampled_pH=np.array(
                                    [ph_expected, ph_expected if masks[k][1] else np.nan]
                                ),
                                live_cell_pH=np.array(
                                    [ph_expected, ph_expected if masks[k][1] else np.nan]
                                ),
                            ),
                            port_positions=None,
                            divisions=(),
                        ),
                        context=ctx,
                    )
                rep = r.finalize()

        assert [rep["readable"], rep["problems"], rep["notes"]] == [True, [], []]
        checked = V.check(pkg_dir)
        assert [checked["readable"], checked["problems"], checked["notes"]] == [True, [], []]

        tracks_map, view = entries(pkg_dir, run_id)
        assert C.LIFETIME_CAPABILITY in view["required_capabilities"]
        ents = {e["id"]: e for e in view["entities"]}
        assert ents["cell_0"]["lifetime"] == {"birth_s": None, "death_s": None}
        assert ents["cell_1"]["lifetime"] == {"birth_s": 0.003, "death_s": None}
        desc = [rel for rel in view["relationships"] if rel["kind"] == "descends_from"]
        assert desc == [
            {
                "kind": "descends_from",
                "from": "cell_1",
                "to": "cell_0",
                "intervals": [{"start_s": 0.003, "end_s": None}],
            }
        ]
        ev_doc = json.loads((pkg_dir / "runs" / run_id / "events.json").read_text())
        div_evs = [ev for ev in ev_doc["events"] if ev["kind"].endswith("cell_divided")]
        assert len(div_evs) == 1
        assert div_evs[0]["timing"]["time_s"] == 0.003
        assert div_evs[0]["state_change"]["scheduled_time_s"] == 0.002

        if storage_mode == "total":
            pos_val = stored(pkg_dir, tracks_map["cell-position"][0]["arrays"]["validity"], run_id)
            assert pos_val.tolist() == [[1, 0], [1, 0], [1, 0], [1, 1], [1, 1]]
            sph_arr = stored(pkg_dir, tracks_map["sampled-pH"][0]["arrays"]["value"], run_id)
            sph_val = stored(pkg_dir, tracks_map["sampled-pH"][0]["arrays"]["validity"], run_id)
            assert sph_val.tolist() == [[1, 0], [1, 0], [1, 0], [1, 1], [1, 1]]
            assert np.all(np.isfinite(sph_arr))
            assert np.allclose(sph_arr[:3, 1], 0.0)
            assert np.allclose(sph_arr[3:, 1], ph_expected, rtol=1e-12, atol=0.0)
        else:
            # Stream cut at 3ms: s0 ends in a left_limit sample where cell_1 MUST be masked,
            # while s1 has both cells alive throughout so no redundant validity array is written.
            s0_pos, s1_pos = tracks_map["cell-position"]
            assert stored(pkg_dir, s0_pos["arrays"]["validity"], run_id).tolist() == [
                [1, 0],
                [1, 0],
                [1, 0],
                [0, 0],
            ]
            assert "validity" not in s1_pos["arrays"]
            s0_sph, s1_sph = tracks_map["sampled-pH"]
            assert stored(pkg_dir, s0_sph["arrays"]["validity"], run_id).tolist() == [
                [1, 0],
                [1, 0],
                [1, 0],
                [1, 0],
            ]
            assert "validity" not in s1_sph["arrays"]

        exch_val = stored(pkg_dir, tracks_map["exchange-S"][0]["arrays"]["validity"], run_id)
        assert exch_val.tolist() == [[0, 0], [1, 0], [1, 0], [1, 1], [1, 1]]

        # Pack source -> play and verify end-to-end in Python + Node JS spatial replay reader
        play_dir = tmp_path / f"play-{storage_mode}"
        pack_py = repo_root / "visualizer/tools/pack_replay.py"
        subprocess.run(
            [sys.executable, str(pack_py), str(pkg_dir), str(play_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        play_checked = V.check(play_dir)
        assert [play_checked["readable"], play_checked["problems"], play_checked["notes"]] == [
            True,
            [],
            [],
        ]
        js_script = f"""
import {{ checkPackage, openPackage }} from {json.dumps(pkg_js_uri)};
import {{ folderResolver }} from {json.dumps(folder_mjs_uri)};
const folder = {json.dumps(str(play_dir))};
const report = await checkPackage(folderResolver(folder));
const pkg = await openPackage(folderResolver(folder));
const run = await pkg.openRun({json.dumps(run_id)});
const ts = [0, 0.001, 0.002, 0.003, 0.004];
for (const t of ts) await run.prepare(t);
const alive0 = ts.map((t) => run.alive("cell_0", t));
const alive1 = ts.map((t) => run.alive("cell_1", t));
const alive1Before = run.alive("cell_1", 0.003, "before");
const counts = ts.map((t) => Number(run.alive("cell_0", t)) + Number(run.alive("cell_1", t)));
const pos0 = Array.from(run.entitiesAt("cell-position", 0).valid);
const pos3 = Array.from(run.entitiesAt("cell-position", 0.003).valid);
const ph0 = Array.from(run.entitiesAt("sampled-pH", 0).valid);
const ph3 = Array.from(run.entitiesAt("sampled-pH", 0.003).valid);
console.log(JSON.stringify({{
  problems: report.problems,
  notes: report.notes,
  alive0, alive1, alive1Before, counts, pos0, pos3, ph0, ph3,
}}));
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_script],
            check=True,
            capture_output=True,
            text=True,
        )
        js_res = json.loads(proc.stdout)
        assert js_res["problems"] == [] and js_res["notes"] == []
        assert js_res["alive0"] == [True, True, True, True, True]
        assert js_res["alive1"] == [False, False, False, True, True]
        assert js_res["alive1Before"] is False
        assert js_res["counts"] == [1, 1, 1, 2, 2]
        assert js_res["pos0"] == [1, 0] and js_res["pos3"] == [1, 1]
        assert js_res["ph0"] == [1, 0] and js_res["ph3"] == [1, 1]

        # Fail-closed negative controls: active port <= 0 MUST still be refused in both modes
        bad_act0 = SimpleNamespace(
            **_row_state(0, storage_mode, div_mask=(1, 0), h_sampled=(0.0, 0.0))
        )
        with pytest.raises(
            crep.RecordingRefused, match="non-positive sampled free proton concentration"
        ):
            with crep.ContinuumReplayRecorder(
                tmp_path / f"bad-act0-{storage_mode}", spec, metadata=meta, options=opts
            ) as r:
                r.record_initial(0.0, bad_act0)

        bad_act1 = SimpleNamespace(
            **_row_state(0, storage_mode, div_mask=(1, 1), h_sampled=(h_free_target, -1e-6))
        )
        with pytest.raises(
            crep.RecordingRefused, match="non-positive sampled free proton concentration"
        ):
            with crep.ContinuumReplayRecorder(
                tmp_path / f"bad-act1-{storage_mode}", spec, metadata=meta, options=opts
            ) as r:
                r.record_initial(0.0, bad_act1)

    # Without division_active_cell_mask, all ports default to active: <= 0 fails, positive passes
    # without lifetimes@1 or extra validity arrays.
    spec_plain = copy.deepcopy(_make_spec("total", dividing=False))
    opts_plain = crep.ContinuumReplayOptions(
        run_id="non-dividing",
        run_label="Non-dividing buffered replay",
        include_intracellular_species=("S",),
        primary_field_species="pH",
    )
    with pytest.raises(
        crep.RecordingRefused, match="non-positive sampled free proton concentration"
    ):
        with crep.ContinuumReplayRecorder(
            tmp_path / "bad-plain", spec_plain, metadata=meta, options=opts_plain
        ) as r:
            r.record_initial(
                0.0,
                SimpleNamespace(
                    **_row_state(0, "total", div_mask=None, h_sampled=(h_free_target, 0.0))
                ),
            )
    pkg_plain = tmp_path / "pkg-plain"
    with crep.ContinuumReplayRecorder(pkg_plain, spec_plain, metadata=meta, options=opts_plain) as r:
        r.record_initial(
            0.0,
            SimpleNamespace(
                **_row_state(0, "total", div_mask=None, h_sampled=(h_free_target, h_free_target))
            ),
        )
        rep_plain = r.finalize()
    assert [rep_plain["readable"], rep_plain["problems"], rep_plain["notes"]] == [True, [], []]
    tracks_plain, view_plain = entries(pkg_plain, "non-dividing")
    assert C.LIFETIME_CAPABILITY not in view_plain["required_capabilities"]
    assert "validity" not in tracks_plain["cell-position"][0]["arrays"]
    assert "validity" not in tracks_plain["sampled-pH"][0]["arrays"]


def test_phase1_box_slot_debit_reconstruction_at_rho_8(tmp_path):
    """Change 3: Phase 1 slot-debit reconstruction for a 2 um box contact on a 1 um mesh (rho=8)
    matches continuum_grid.unstage_ports to 0 ULP across both uptake and secretion gradients, and
    ContinuumReplayRecorder exports exact per-voxel debits when parsing footprint.law == 'box'."""
    from types import SimpleNamespace

    from cells.numerics import continuum_grid as cg
    from cells.records import continuum_replay as crep
    from cells.records import spatial_replay as srec

    shape = (6, 4, 4)
    nx, ny, nz = shape
    dx = np.full(3, 1e-6, dtype=np.float64)
    low = np.zeros(3, dtype=np.float64)
    per = np.zeros(3, dtype=bool)
    v_vox = 1e-3  # 1 um^3 in pL
    v_contact = 8e-3  # 2 um^3 in pL
    rho = np.array([v_contact / v_vox], dtype=np.float64)

    xs = np.linspace(0.5, 4.5, nx)
    ys = np.linspace(1.0, 2.5, ny)
    zs = np.linspace(1.0, 2.0, nz)
    c_grid = (xs[None, None, :] * ys[None, :, None] * zs[:, None, None]).astype(np.float64)
    grid_prev = (c_grid * v_vox)[None, ...]  # [1, Nz, Ny, Nx]

    pos = np.array([[2.5e-6, 2.0e-6, 2.0e-6]], dtype=np.float64)
    idx, w = cg.compute_stencils(
        pos,
        low,
        dx,
        shape,
        per,
        np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
        np.ones(1),
        27,
        box_sizes_m=np.full((1, 3), 2e-6),
        box_span_xyz=(3, 3, 3),
        xp=np,
    )
    n_in = cg.sample_ports(grid_prev, idx, w, volume_ratios=rho, xp=np)

    # Verify both uptake (dS > 0) and secretion (dS < 0) match unstage_ports to 0 ULP!
    for frac in (0.4, 2.2):
        n_out = n_in * frac
        ds = n_in - n_out
        g_after, _, _, _, ok = cg.unstage_ports(
            grid_prev, idx, w, n_in, n_out, v_vox, 310.0, volume_ratios=rho, xp=np
        )
        assert bool(ok)
        sd_rho = crep._reconstruct_phase1_slot_debit(
            grid_prev, idx, w, n_in, ds, volume_ratios=rho
        )
        sd_auto = crep._reconstruct_phase1_slot_debit(grid_prev, idx, w, n_in, ds)
        assert np.allclose(sd_rho, sd_auto, rtol=1e-14, atol=1e-15)
        assert np.allclose(np.sum(sd_rho, axis=2), ds, rtol=1e-14, atol=1e-15)
        # Reconstruct exact voxel grid delta from sd_rho and compare to unstage_ports
        g_check = grid_prev.copy().reshape((1, -1))
        np.add.at(g_check, (np.zeros((1, 1, 1), dtype=np.int64), idx[None, :, :]), -sd_rho)
        assert np.array_equal(g_check.reshape(grid_prev.shape), g_after)

    # End-to-end host-only ContinuumReplayRecorder check on Phase 1 box spec (rho=8)
    n_out_up = n_in * 0.6
    ds_up = n_in - n_out_up
    g_next, _, _, _, ok_up = cg.unstage_ports(
        grid_prev, idx, w, n_in, n_out_up, v_vox, 310.0, volume_ratios=rho, xp=np
    )
    assert bool(ok_up)
    sd_expected = crep._reconstruct_phase1_slot_debit(
        grid_prev, idx, w, n_in, ds_up, volume_ratios=rho
    )
    spec_box = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "species": [{"id": "S", "valence": 0, "standard_mu_RT": 0.0}],
            "cells": [{"id": "cell_0", "volume_pL": 0.001, "initial_amount_fmol": {"S": 0.001}}],
            "extracellular": [
                {
                    "id": "port_0",
                    "volume_pL": v_contact,
                    "initial_amount_fmol": {"S": float(n_in[0, 0])},
                    "reservoir": False,
                }
            ],
            "membranes": [{"id": "mem_0", "inside": "cell_0", "outside": "port_0"}],
            "operators": [
                {
                    "law": "cells.operator.continuum_field_exchange@1",
                    "overlap_mode": "disjoint_only",
                    "grid": {
                        "shape": list(shape),
                        "low_m": [0.0, 0.0, 0.0],
                        "spacing_m": [1e-6, 1e-6, 1e-6],
                        "boundaries": {
                            k: {"kind": "neumann"}
                            for k in ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")
                        },
                    },
                    "species": [{"id": "S", "diffusivity_m2_per_s": 0.0}],
                    "ports": [
                        {
                            "id": "p0",
                            "outside_node": "port_0",
                            "footprint": {"law": "box", "size_m": 2e-6},
                            "exchange_interval_steps": 1,
                            "initial_position_m": [2.5e-6, 2.0e-6, 2.0e-6],
                        }
                    ],
                }
            ],
        },
        "experiment": {"end_time": 1e-3, "continuum_field_trajectories": {}},
        "execution": {"dt": 1e-3, "solver": "imex", "precision": "float64", "backend": "cpu", "jit": False},
    }
    meta = crep.ContinuumPackageMetadata(
        experiment={
            "id": "box-rho8-phase1",
            "title": "Box rho=8 Phase 1 slot debit",
            "question": "Does Phase 1 slot debit reconstruct box contacts at rho=8?",
            "description": "Host-only Phase 1 box contact slot debit check.",
            "status": "Synthetic unit test fixture: not judged",
            "judgement": {"judged": False},
        },
        subjects=[{"id": "cell_0", "label": "Cell 0", "taxon": 83333}],
        provenance={"says": "Written by tests/unit/test_spatial_replay_recorder.py."},
        visibility="public",
        licence="MIT",
        created_utc="2026-12-22T00:00:00Z",
        source=srec.producer_source("Box rho=8 test", "1.0", clean=True),
    )
    opts = crep.ContinuumReplayOptions(
        run_id="box-rho8",
        run_label="Box rho=8",
        include_exchange=True,
        include_intracellular_species=("S",),
        primary_field_species="S",
    )
    st0 = SimpleNamespace(
        field_amount_fmol=grid_prev,
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_stage_in_amount_fmol=n_in,
        field_sampled_concentration_mM=n_in / v_contact,
        field_last_interval_uptake_fmol=np.zeros_like(ds_up),
        field_step_count=np.array([0], dtype=np.int64),
        amount_increment=np.zeros((1, 1), dtype=np.float64),
    )
    st1 = SimpleNamespace(
        field_amount_fmol=g_next,
        field_anchored_voxels=idx,
        field_anchored_weights=w,
        field_stage_in_amount_fmol=n_in,
        field_sampled_concentration_mM=n_in / v_contact,
        field_last_interval_uptake_fmol=ds_up,
        field_step_count=np.array([1], dtype=np.int64),
        amount_increment=np.array([[float(ds_up[0, 0])]], dtype=np.float64),
    )
    pkg = tmp_path / "box-rho8-pkg"
    with crep.ContinuumReplayRecorder(pkg, spec_box, metadata=meta, options=opts) as rec:
        rec.record_initial(0.0, st0)
        rec.record_live_segment(
            SimpleNamespace(
                end_time=1e-3,
                end_step=1,
                checkpoint=SimpleNamespace(state=st1),
                propulsion=None,
                observations=None,
                field_readout=None,
                port_positions=None,
            )
        )
        rep = rec.finalize()
    assert [rep["readable"], rep["problems"], rep["notes"]] == [True, [], []]
    assert V.check(pkg)["problems"] == []
    tracks, _ = entries(pkg, "box-rho8")
    exch_amt = stored(pkg, tracks["exchange-S"][0]["arrays"]["amount"], "box-rho8")
    assert np.allclose(exch_amt[-1, 0], sd_expected[0, 0], rtol=1e-14, atol=1e-15)
    assert np.isclose(float(np.sum(exch_amt[-1, 0])), float(ds_up[0, 0]), rtol=1e-14, atol=1e-15)

    # Nit 4: malformed non-positive box size_m fails closed in _extract_spec_info
    import copy

    for bad_sz in (0.0, [-1e-6, 2e-6, 2e-6]):
        bad_spec = copy.deepcopy(spec_box)
        bad_spec["model"]["operators"][0]["ports"][0]["footprint"] = {"law": "box", "size_m": bad_sz}
        with pytest.raises(crep.RecordingRefused, match="must be strictly positive"):
            crep._extract_spec_info(bad_spec)


def test_continuum_replay_recorder_midstep_substep_cadence(tmp_path):
    """Change 1: ContinuumReplayRecorder records mid-step motor-split samples on `bodies` while
    keeping `field`/`exchange` strictly on original exchange dates, refuses starting from a
    mid-step state, and refuses crossing an exchange boundary into a mid-step (both K_exch=1, 2)."""
    from types import SimpleNamespace
    from typing import NamedTuple

    dt = 195.3125e-6
    dt_q = 48.828125e-6
    v_vox = 0.125
    meta = _continuum_metadata()

    def _spec_for(k_exch: int):
        return {
            "model": {
                "id": "cells.model.resolved_pump_composite@1",
                "inner_model": "cells.model.resolved_pump_tissue@3",
                "standard_concentration_mM": 1000.0,
                "species": [{"id": "S"}],
                "cells": [{"id": "cell_0", "volume_pL": 0.002, "initial_amount_fmol": {"S": 0.004}}],
                "extracellular": [{"id": "port_0", "volume_pL": v_vox}],
                "membranes": [{"id": "mem_0", "inside": "cell_0", "outside": "port_0"}],
                "operators": [
                    {
                        "law": "cells.operator.continuum_field_exchange@1",
                        "grid": {
                            "shape": [2, 2, 2],
                            "low_m": [0.0, 0.0, 0.0],
                            "spacing_m": [5e-6, 5e-6, 5e-6],
                            "storage_mode": "total",
                        },
                        "species": [{"id": "S"}],
                        "ports": [
                            {
                                "id": "p_0",
                                "outside_node": "port_0",
                                "exchange_interval_steps": k_exch,
                                "initial_position_m": [2.5e-6, 2.5e-6, 2.5e-6],
                            }
                        ],
                    }
                ],
            },
            "experiment": {"end_time": 2.0 * dt},
            "execution": {
                "dt": dt,
                "solver": "cells.solver.imex_ars222_face_electromigration@1",
                "precision": "float64",
                "backend": "cpu",
                "jit": False,
            },
        }

    def _mk_row(step_k: int, elapsed_s: float):
        debit = np.array([[[1e-4 if (step_k > 0 and elapsed_s == 0.0) else 0.0]]], dtype=np.float64)
        return {
            "field_step_count": np.array([step_k], dtype=np.int64),
            "field_substep_elapsed_s": np.array([elapsed_s], dtype=np.float64),
            "field_amount_fmol": np.full((1, 2, 2, 2), 2.0 * v_vox, dtype=np.float64),
            "field_sampled_concentration_mM": np.array([[2.0]], dtype=np.float64),
            "field_anchored_voxels": np.array([[0]], dtype=np.int64),
            "field_anchored_weights": np.array([[1.0]], dtype=np.float64),
            "field_stage_in_amount_fmol": np.array([[2.0 * v_vox]], dtype=np.float64),
            "field_last_interval_uptake_fmol": debit[:, :, 0],
            "field_last_interval_slot_debit_fmol": debit,
            "amount_increment": np.zeros((1, 1), dtype=np.float64),
        }

    # Exact split-step sequence spanning [0, 2*dt] with 48.83 us sub-steps:
    seq = [
        (0.0, 0, 0.0),
        (dt_q, 0, dt_q),
        (2.0 * dt_q, 0, 2.0 * dt_q),
        (dt, 1, 0.0),
        (dt + dt_q, 1, dt_q),
        (2.0 * dt, 2, 0.0),
    ]

    for k_exch in (1, 2):
        spec = _spec_for(k_exch)
        opts = crep.ContinuumReplayOptions(
            run_id=f"midstep-k{k_exch}",
            run_label=f"Mid-step K_exch={k_exch}",
            include_intracellular_species=("S",),
            primary_field_species="S",
        )

        # 1. Refuses starting from a mid-step checkpoint (elapsed > 0).
        with pytest.raises(crep.RecordingRefused, match="exchange-interval boundary"):
            with crep.ContinuumReplayRecorder(
                tmp_path / f"bad-init-k{k_exch}", spec, metadata=meta, options=opts
            ) as r_bad:
                r_bad.record_initial(dt_q, SimpleNamespace(**_mk_row(0, dt_q)))

        # 2. Live segment path: bodies records all 6 times; field/exchange stay on original dates.
        pkg_live = tmp_path / f"pkg-live-k{k_exch}"
        with crep.ContinuumReplayRecorder(pkg_live, spec, metadata=meta, options=opts) as r_live:
            r_live.record_initial(0.0, SimpleNamespace(**_mk_row(0, 0.0)))
            for seg_idx, (t_end, sk, el) in enumerate(seq[1:], start=1):
                r_live.record_live_segment(
                    SimpleNamespace(
                        end_time=t_end,
                        end_step=seg_idx,
                        checkpoint=SimpleNamespace(state=SimpleNamespace(**_mk_row(sk, el))),
                        propulsion=None,
                        observations=None,
                        field_readout=None,
                        port_positions=None,
                    )
                )
            rep_live = r_live.finalize()
        assert [rep_live["readable"], rep_live["problems"], rep_live["notes"]] == [True, [], []]
        assert V.check(pkg_live)["problems"] == []
        _, view_live = entries(pkg_live, f"midstep-k{k_exch}")
        s_map_live = {s["stream_id"]: s for s in view_live["streams"]}
        expected_body_t = [t for t, _, _ in seq]
        expected_field_t = [0.0, dt, 2.0 * dt] if k_exch == 1 else [0.0, 2.0 * dt]
        assert stored(pkg_live, "bodies-time-s0", f"midstep-k{k_exch}").tolist() == expected_body_t
        assert stored(pkg_live, "field-time-s0", f"midstep-k{k_exch}").tolist() == expected_field_t
        assert len(s_map_live["bodies"]["segments"]) == 1
        assert len(s_map_live["field"]["segments"]) == 1

        # 3. Offline record_window path produces identical cadence and passes V.check!
        pkg_win = tmp_path / f"pkg-win-k{k_exch}"
        rows = [_mk_row(sk, el) for _, sk, el in seq]
        fields = tuple(rows[0].keys())
        Hist = NamedTuple("Hist", [(f, np.ndarray) for f in fields])
        hist = Hist(*(np.stack([rd[f] for rd in rows], axis=0) for f in fields))
        win = SimpleNamespace(
            times=np.asarray(expected_body_t, dtype=np.float64),
            history=hist,
            observations=None,
            start_step=0,
        )
        rep_win = crep.export_continuum_replay(pkg_win, spec, win, metadata=meta, options=opts)
        assert [rep_win["readable"], rep_win["problems"], rep_win["notes"]] == [True, [], []]
        assert V.check(pkg_win)["problems"] == []
        assert stored(pkg_win, "bodies-time-s0", f"midstep-k{k_exch}").tolist() == expected_body_t
        assert stored(pkg_win, "field-time-s0", f"midstep-k{k_exch}").tolist() == expected_field_t

        # 4. Crossing an exchange boundary into a mid-step (delta == k_exch and elapsed > 0) refused!
        with pytest.raises(crep.RecordingRefused, match="exchange-interval boundary"):
            with crep.ContinuumReplayRecorder(
                tmp_path / f"bad-live-skip-k{k_exch}", spec, metadata=meta, options=opts
            ) as r_skip:
                r_skip.record_initial(0.0, SimpleNamespace(**_mk_row(0, 0.0)))
                r_skip.record_live_segment(
                    SimpleNamespace(
                        end_time=float(k_exch) * dt + dt_q,
                        end_step=1,
                        checkpoint=SimpleNamespace(state=SimpleNamespace(**_mk_row(k_exch, dt_q))),
                        propulsion=None,
                        observations=None,
                        field_readout=None,
                        port_positions=None,
                    )
                )

        bad_rows = [_mk_row(0, 0.0), _mk_row(k_exch, dt_q)]
        bad_hist = Hist(*(np.stack([rd[f] for rd in bad_rows], axis=0) for f in fields))
        bad_win = SimpleNamespace(
            times=np.asarray([0.0, float(k_exch) * dt + dt_q], dtype=np.float64),
            history=bad_hist,
            observations=None,
            start_step=0,
        )
        with pytest.raises(crep.RecordingRefused, match="exchange-interval boundary"):
            crep.export_continuum_replay(
                tmp_path / f"bad-win-skip-k{k_exch}", spec, bad_win, metadata=meta, options=opts
            )


