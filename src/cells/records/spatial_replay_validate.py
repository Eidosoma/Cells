#!/usr/bin/env python3
"""Check a spatial replay package, v2, at either level, before a packager or a viewer reads it.

    python3 -I src/cells/records/spatial_replay_validate.py FOLDER [FOLDER ...] [--json]
    python3 -I src/cells/records/spatial_replay_validate.py --codes

FOLDER holds experiment_package.json (cells.experiment_package@3) at its top: a source package, as a run writes it,
or a play package, as visualizer/tools/pack_replay.py makes it.

Exit status 0: every package can be read; 1: one cannot, with every problem found, each a code and one sentence that
names the file and the field; 2: a wrong call. --json gives the report as JSON (of several folders: a list, in the
order they were named). --codes prints every code with its kind and what it means.

What it keeps to:
  * It reads and never writes. Nothing of a package is imported or run.
  * A package is untrusted input (specification, section 5.7): every file is capped in size before it is read, no
    link is followed, and no path leads outside the folder.
  * Times are compared as 64-bit numbers with no tolerance (section 9.1), and where two differ both places are named.
  * It judges no science: it says whether a package can be read, never whether a run is right.

Contract specification: visualizer/docs/spatial_replay_v2/SPECIFICATION.md and the contract's
text, visualizer/schema/SPATIAL_REPLAY.md (revision 2.0, over revision 1.7: revision 1.6, agreed 1
December 2026, with the rows promoted on 7 December 2026); canonical validator under
``src/cells/records/``. This
reader holds the documents and the tracks built so far: the manifest, a run's view (time, frames, entities and their
lifetimes, relationships and the junctions they make, shapes of fifteen kinds, streams, phase tracks, quantities on
entities with their masks (numbers, numbers over named members, vectors and categories, and how a quantity of
junctions is signed), poses, positions, directions, curves in their domains and topology epochs with their material
frames and the quantities on their points, surfaces of polygons in their epochs with the quantities on their faces and
vertices, and events), its array index and its data. A track of a kind it does not read yet is a problem, never passed
in silence. Each kind of domain is a class (Domain, and one class for each kind, named in DOMAINS); each kind of shape
is an entry of a table (SHAPES, its dimensions by their rules). Standard library only. Revision 1.7 added to revision
1.6: surfaces (sheet_geometry@1, surface_quantity@1), the six forms and see_through of shape_forms@1, a quantity's
members (quantity_members@1) and junctions (junctions@1). Revision 2.0 writes the formats as @3
and the schema version as 3.0.0: a document of revision 1.6 or 1.7 (@2) is refused by its
format, and named as of an earlier revision. It adds the manifest's parameters and comparisons,
and a run's parameters and replicate (visualizer/docs/spatial_replay_v2/COMPARISONS.md), held
from the manifest alone (check_comparisons) and across the views of the runs they name
(check_comparison_runs); a field given by a rule or on a grid, a view's `fields`, a quantity's
sampled_from and an exchange between bodies and a field (FIELDS.md: check_fields,
check_sampled); storage: each chunk's least and most of an array a scale is read from
(chunk.range), no map of an entity axis or of a sample axis (array.descriptor), and arrays cut
into bricks (array_bricks@1, bricks_wrong); populations, a large sheet stated through them, and
summaries (POPULATIONS.md); body models and what models a part (BODY_MODELS.md,
MODELLED_PARTS.md); a document of hints on how a package is first shown (PRESENTATION.md:
presentation_held, the note presentation.dropped); and a document nests at most 64 deep
(json.invalid past it).
"""

from __future__ import annotations

import argparse
import bisect
import io
import itertools
import json
import math
import operator
import re
import stat
import struct
import sys
import zipfile
import zlib
from array import array
from pathlib import Path

if not __package__:  # Run as a file, not as cells.records.spatial_replay_validate: the package is beside it.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cells.records import spatial_replay_contract as C  # noqa: E402
from cells.records.spatial_replay_npy import read_npy  # noqa: E402

try:
    from lzma import LZMAError
except ImportError:  # a Python with no lzma reads no LZMA member: zipfile says RuntimeError
    LZMAError = RuntimeError

# What reading a member of a .npz of untrusted bytes may raise (B4 of the lead's review): a member
# not there (KeyError), bytes that are not a .npy (ValueError, from read_npy), a zip that is not
# one, ends or is bad (BadZipFile, EOFError, zlib.error, struct.error, OSError; a bzip2 stream
# OSError, an LZMA stream LZMAError), an encrypted member (RuntimeError) and a compression zipfile
# does not read (NotImplementedError).
UNREADABLE_ZIP = (
    KeyError, ValueError, OSError, EOFError, RuntimeError, NotImplementedError, struct.error,
    zlib.error, zipfile.BadZipFile, LZMAError,
)


def member_bytes(archive, info, claim):
    """A .npz member's bytes, held to the least of its descriptor's claim and a data file's limit
    (C.RESOURCE_LIMIT) before and while it is decompressed: by the size the archive's directory
    states, and by reading no more than one byte past the limit, since a directory can lie (F8 of
    the search, agreed by the lead on 10 December 2026: a .npz of 4.2 MB held 4 GiB of zeros, and
    MemoryError went out of the validator). ValueError past it: npz.member."""
    if info.file_size > claim:
        raise ValueError("the member is larger than its descriptor says")  # as it was said
    # Stored or deflated, as NumPy writes a .npz: zipfile decompresses each read of a bzip2 or
    # LZMA member whole, so no limit holds it while it is decompressed (B3 of this round's
    # search: a .npz of 1,728 bytes whose directory said 1,000 ran past 4 GiB).
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        said = f"the member is compressed by method {info.compress_type}"
        raise ValueError(f"{said}, not stored or deflated as NumPy writes a .npz")
    limit = min(claim, C.RESOURCE_LIMIT)
    if info.file_size > limit:
        said = f"the member is {info.file_size:,} bytes, more than a data file's {limit:,}"
        raise ValueError(said)
    with archive.open(info) as stream:
        body = stream.read(limit + 1)
    if len(body) > limit:
        raise ValueError(f"the member holds more than {limit:,} bytes")
    return body


SENTENCE_LIMIT = 2_000
# The place and the file a problem names are said in at most PLACE_LIMIT characters: a longer one
# is cut to its first and last PLACE_ENDS with its length said between them (bounded_place). The
# reader's validator holds the same (contract.js, PLACE_LIMIT).
PLACE_LIMIT = 4 * C.ID_LIMIT
PLACE_ENDS = 448
# A path of a machine: a home, a mount or another root folder of one, or a drive letter (ASCII classes: the reader's
# validator matches the same strings).
MACHINE = re.compile(C.MACHINE_PATTERN, re.ASCII)
# The dimensions of shapes, in three tables that the reader's validator holds the same, so that a later form is one
# entry of SHAPES here and there, and one of the name table's shape_capability.
#   RULES: what each rule asks of a value: a number above 0, three numbers each above 0, three numbers that are a unit
#     vector (their norm is held after, by rule 7, as unit.norm), one of two words, or two places of three numbers.
#   DIMENSIONS: the one rule of each dimension, by its name.
#   SHAPES: each kind's dimensions (each required, in its shape's frame), whether it has an inside (and so may say
#     `see_through`), its one rule across its dimensions (ACROSS), or None, and whether it may say where it stands
#     (`position`). A rule across dimensions is held once its unit vectors are units.
# A marker and a heading glyph also stand at a static position or follow a position track, and a heading glyph follows a
# direction track: it is drawn along the heading, its roll unknown (section 7.3). A polyline and a tube follow a curve
# track: the recorded centerline, the tube of a radius about it (section 8.2). A surface draws a domain of the kind
# surface: its faces, as its epoch in force gives them (SHAPE_DOMAINS). A segment is a straight line between its two
# ends, which say where it is: it has no position of its own (junctions@1: the seam of a junction whose two ends share
# no edge). Every other kind is centred on its shape's position (the frame's origin where it gives none), as a capsule
# is: a cone's base half its length behind it and its tip half ahead along its axis, a helix from half its length
# behind to half ahead.
HANDS = ("right", "left")  # a helix's hand: as a right-handed or a left-handed screw going along its axis
RULES = {
    "positive": lambda value: C.number(value) and value > 0,
    "positives": lambda value: isinstance(value, list) and len(value) == 3 and all(C.number(item) and item > 0 for item in value),
    "unit": lambda value: isinstance(value, list) and len(value) == 3 and all(C.number(item) for item in value),
    "hand": lambda value: isinstance(value, str) and value in HANDS,
    "places": lambda value: isinstance(value, list) and len(value) == 2 and all(isinstance(end, list) and len(end) == 3 and all(C.number(item) for item in end) for end in value),
}
# What each rule says of a dimension, in words (for the sentences and the readable contract's table).
RULE_WORDS = {"positive": "a number above 0", "positives": "three numbers, each above 0", "unit": "three numbers, a unit vector, rule 7", "hand": "right or left", "places": "two places, each three numbers"}
DIMENSIONS = {"radius": "positive", "length": "positive", "pitch": "positive", "tube_radius": "positive", "radii": "positives", "size": "positives", "axis": "unit", "start": "unit", "hand": "hand", "ends": "places"}


def thinner(shape):
    """A ring's or a helix's tube is thinner than its radius: tube_radius less than radius, as 64-bit numbers."""
    return float(shape["tube_radius"]) < float(shape["radius"])


def coiled(shape):
    """A helix's tube is thinner than its radius, and its start lies at a right angle to its axis: the two unit vectors'
    dot product within rule 7's bound of 0 (written out, term by term, as the reader's validator writes it)."""
    a, s = [float(v) for v in shape["axis"]], [float(v) for v in shape["start"]]
    return thinner(shape) and abs(a[0] * s[0] + a[1] * s[1] + a[2] * s[2]) <= C.UNIT_NORM_BOUND["json"]


def apart(shape):
    """A segment's two ends are not one place: they differ in some part, as 64-bit numbers (+0 and -0 are one number)."""
    first, second = shape["ends"]
    return any(float(first[k]) != float(second[k]) for k in range(3))


# Each rule across a form's dimensions: what holds, and its words.
ACROSS = {
    "thinner": (thinner, "its tube_radius less than its radius"),
    "coiled": (coiled, "its tube_radius less than its radius, and its start at a right angle to its axis within rule 7's bound"),
    "apart": (apart, "its two ends not one place"),
}


def form(fields, inside, across=None, placed=True):
    return {"fields": fields, "inside": inside, "across": across, "placed": placed}


SHAPES = {
    "sphere": form(("radius",), True),
    "capsule": form(("axis", "length", "radius"), True),
    "marker": form((), False),
    "axes": form(("length",), False),
    "heading_glyph": form(("length", "radius"), False),
    "polyline": form((), False),
    "tube": form(("radius",), True),
    "surface": form((), True),
    "ellipsoid": form(("radii",), True),  # its three radii along its frame's x, y and z
    "cylinder": form(("axis", "length", "radius"), True),  # flat ends; a disc is a short one
    "ring": form(("axis", "radius", "tube_radius"), True, "thinner"),  # in the plane across its axis; radius to its tube's middle
    "cone": form(("axis", "length", "radius"), True),  # its axis from its base to its tip; radius of its base
    "box": form(("size",), True),  # its three sizes along its frame's x, y and z
    "helix": form(("axis", "radius", "pitch", "length", "tube_radius", "hand", "start"), True, "coiled"),  # start: from its axis to it at its low end
    "segment": form(("ends",), False, "apart", placed=False),  # a straight line from its first end to its second, in its frame
}
assert all(set(spec["fields"]) <= set(DIMENSIONS) and spec["across"] in (None, *ACROSS) for spec in SHAPES.values()), "every dimension has its rule"
assert set(DIMENSIONS.values()) == set(RULES) == set(RULE_WORDS) and set(C.SHAPE_CAPABILITY) <= set(SHAPES), "every rule is held, and every kind the name table names has its dimensions"
# The shapes that draw a domain (named by their domain_id), and the kind of domain each draws.
SHAPE_DOMAINS = {"surface": "surface"}

CODES = {
    # files
    "path.missing": ("problem", "A file the package names is not there."),
    "path.link": ("problem", "A file is a link: a package holds its files itself, and no link is followed."),
    "path.kind": ("problem", "What a path names is not a plain file."),
    "path.form": ("problem", "A path is not relative, or has a `..` part, an empty part or a character outside letters, digits, dot, dash and underscore."),
    "size.cap": (
        "problem",
        "A file is larger than this reader's cap for its kind, or its index gives a data file a"
        " length over the cap, and is not read; or a run's fields over all their levels, with"
        " their masks, are over 4 GiB.",
    ),
    "json.invalid": (
        "problem",
        "A document is not UTF-8 JSON, holds NaN or Infinity, or nests deeper than 64.",
    ),
    "machine.path": ("problem", "A package holds a path of a machine."),
    # the manifest
    "manifest.format": ("problem", "The manifest's format is not cells.experiment_package@3; a file of the first replay path, or of an earlier revision of this contract (@2), is named as such."),
    "manifest.version": ("problem", "A document's schema_version is not 3.x.y."),
    "manifest.level": ("problem", "The manifest's level is neither source nor play."),
    "manifest.field": (
        "problem",
        "A required field of the manifest is missing or of the wrong type, or a subject's taxon is "
        "not a whole number from 1.",
    ),
    "manifest.judgement": ("problem", "experiment.judgement does not give `judged` as true or false, or gives an answer without a judgement, or a judgement without its answer, its summary (count, day and tag) and its source."),
    "manifest.visibility": ("problem", "The manifest's visibility is neither public nor private."),
    "manifest.licence": ("problem", "The manifest states no licence."),
    "manifest.example": ("problem", "The manifest's `example` does not say in words that its numbers are invented."),
    "capability.form": ("problem", "A capability, required or optional, is not written <name>@<major>: a name of lower-case letters, digits and underscores from a letter, and a whole major version from 1."),
    "capability.unknown": ("problem", "A required capability is not one this contract defines; a reserved one is named as reserved."),
    "capability.optional": ("note", "An optional capability is not one this contract defines: what needs it is left out."),
    "presentation.dropped": (
        "note",
        "The document of hints on how the package is first shown (cells.presentation@3) says"
        " something it may not: a format or version not the contract's, a field it does not"
        " name or of the wrong type, an id used twice, both run_ids and comparison_id, a run, a"
        " comparison or a preset that is not declared, a time outside the valid intervals of the"
        " run it is held against or with no such run, a camera preset that fails its tests, a"
        " chart with no series, a worked other than rate or turns, a pair of other than two"
        " series, or a scale. The document is dropped whole, and the package plays as if it had"
        " none.",
    ),
    "capability.undeclared": (
        "problem",
        "A run holds a track or a domain whose capability it does not require (a surface:"
        " sheet_geometry@1), a quantity that lists members (quantity_members@1), a relationship of"
        " a junction's kinds, a quantity that says how it is signed (directed) or a segment"
        " (junctions@1), a shape of a form that needs one or a shape that says see_through"
        " (shape_forms@1), a field with an epoch that gives a rule (field_rule@1) or a grid, or a"
        " track of kind field (field_grid@1), a track of kind exchange (field_exchange@1), an"
        " array whose descriptor gives bricks (array_bricks@1), a domain of the kind population or"
        " a track or a shape that names a population (populations@1), a population that joins"
        " another (junctions@1), a view that lists body models (body_model@1), an entity or a"
        " member of a population born or retired within it, an"
        " event or an array, and does not require lifetimes@1, events@1 or raw_binary@1 for it.",
    ),
    "capability.scope": ("problem", "The manifest requires a capability that one of its runs does not require: a package requires only what every run requires."),
    "run.entry": ("problem", "A run's entry in the manifest is missing a field, or names both or neither of source_arrays and replay for its level."),
    "run.twice": ("problem", "Two runs of the manifest, or a run and a refused pick, or two refused picks, have one id: a run id stands once across runs and refused."),
    "refused.field": ("problem", "A refused pick's entry is not a run id, a case id and a path inside the package; or its file lies in the folder of a run's view (a refused pick has no view); or two entries name one file."),
    "refused.file": ("problem", "A refused pick's file is not a JSON object under the cap with the entry's run id, the status refused and its reason in words."),
    "document.missing": (
        "problem",
        "A play manifest does not give the length and digest of one of a run's documents, of a"
        " refused pick's file or of the document of hints.",
    ),
    "document.digest": ("problem", "A document's bytes are not the length or the SHA-256 the play manifest gives."),
    # parameters and comparisons (revision 2.0, step 2: docs/spatial_replay_v2/COMPARISONS.md)
    "run.parameters": (
        "problem",
        "An entry of the manifest's parameters is not a parameter_id of its own with a label and "
        "a unit in words; or a run's or a refused pick's parameters are not an object whose "
        "every key is a declared parameter and every value a number, words, or true or false; or "
        "the runs and refused picks of one case do not give the same parameters; or a parameter "
        "that any of them gives words, or true or false, for has another unit than \"1\"; or a "
        "replicate is not a whole number from 0, is missing where its case has more than one run "
        "or pick, or stands twice in its case; or a physical approximation gives a parameter the "
        "manifest does not declare, or a value that is not a number, words, or true or false.",
    ),
    "comparison.field": ("problem", "A comparison is not an object with an id of its own, a kind of the table with that kind's fields and no other kind's, a label and what it says in words; or same_world is not true or false; or aligned_at is not an event kind and a whole number n from 0, or a run of one of its cases has no more than n exact events of that kind (a case that is a refused pick alone has no run, and is not held to it)."),
    "comparison.case": ("problem", "A comparison does not name at least two cases, each once, each the case of a run or of a refused pick; or a control's control is not one of them."),
    "comparison.change": ("problem", "A change of a control is not an object that names one of its cases other than the control and says in words what was changed, with lists of ids where it gives event_ids or track_ids; or a case other than the control has no change; or a change's parameter is not declared, or does not have different values in the case and in its control (a case with no run gives its value in its refused pick's parameters); or a change's events are not events of every run of its case and of no run of the control, or its tracks not tracks of every run of its case (a refused pick has none, and that is no breach)."),
    "comparison.sweep": ("problem", "A sweep's parameter is not declared; or a run or a refused pick of one of its cases gives no number for it (true and false are none); or two of its cases give the same point."),
    "comparison.pair": ("problem", "A comparison's pairs are not tracks and entities, each a list of objects that give an id for each of at least two of its cases; or a run of one of those cases does not declare the track or the entity it is given; or paired tracks are not of one kind, or paired quantities not of one unit, word for word, and one role."),
    # a run's view
    "view.format": ("problem", "A run's view is not cells.run_view@3; a view of the first replay path, or of an earlier revision of this contract (@2), is named as such."),
    "view.run": ("problem", "A document's run_id is not the id of the run that names it."),
    "view.field": ("problem", "A required section or field of a view is missing or of the wrong type."),
    "view.time": ("problem", "The run's time range is not two finite numbers in order."),
    "view.completion": ("problem", "The run's completion is not complete, partial or failed with its valid intervals inside the run's time, or a partial run has no valid interval, or a partial or failed run gives no reason in words."),
    "view.coordinates": ("problem", "The coordinates are not right-handed with a known length unit and quaternions as x, y, z, w."),
    "frame.id": ("problem", "A frame's id is empty, used twice, or is `world`, which is the root and is never declared."),
    "frame.parent": ("problem", "A frame's parent is not a declared frame or `world`, or the frames form a cycle."),
    "frame.transform": ("problem", "A frame does not have exactly one of a static transform, a pose track and a phase attachment."),
    "frame.track": (
        "problem",
        "A frame is driven by a track that is not declared or is of the wrong kind (a heading is"
        " never a full pose), or a pose track and the frames it drives do not name each other under"
        " one parent; or it is driven by a population's pose track, which drives no frame.",
    ),
    "unit.norm": ("problem", "A unit vector or a unit quaternion, in a document or stored in an array, is further from norm 1 than the contract's bound (a masked direction is exempt)."),
    "entity.id": (
        "problem",
        "An entity's id is empty or used twice, or is of a member's form for a population the view"
        " declares (its id and a colon), which no declared entity has; or a member's id, where"
        " an entity's id is taken, does not write its number the one way (the decimal digits of a"
        " uint32, with no sign and no leading zero but 0's own), or writes a number that stands in"
        " no table of its population.",
    ),
    "entity.field": (
        "problem",
        "An entity's type is not <namespace>.<word>, or its instance kind, lifetime or frame is "
        "not valid, or its taxon is not a whole number from 1.",
    ),
    "name.reserved": (
        "problem",
        "An entity type, an event kind or a kind of event a physical approximation sets is in "
        "the namespace `cells`, the engine's own, and is not a name the engine has registered; "
        "or it, or a piece a physical approximation names, is in a package whose numbers are "
        "invented, which never speaks for the engine.",
    ),
    "lifetime.sample": (
        "problem",
        "A track gives an entity an unmasked sample at a time outside its lifetime: there is no"
        " state outside a life. A member's lifetime is read from its population's table, on the"
        " population's tracks and on its own.",
    ),
    "relationship.field": ("problem", "A relationship names an entity that is not declared, or its intervals are not valid."),
    "junction.ends": ("problem", "An entity that has a relationship of the kind junction_from or junction_to (a junction) does not have exactly one of each, over the same intervals, to two different entities, neither of them itself."),
    "representation.field": ("problem", "A shape's id is used twice, or it names an entity or a frame that is not declared, or its kind or its dimensions are not valid or do not hold together (a ring's or a helix's tube thinner than its radius, a helix's start across its axis, a segment's two ends one place), or it says see_through other than as true or false or where it has no inside, or a position where its kind has none (a segment), or a track it follows is not one of the right kind that records its entity in its frame."),
    "origin.kind": ("problem", "An origin of a track, a frame, a shape or an event is missing, or is not one of simulated, reconstructed, prescribed, empirical, observed and illustrative."),
    # a view's three declarations of detail (section 10.3)
    "body.model": (
        "problem",
        "A view's body models are not a list of entries of body_model_id,"
        " entity_id, kind, ports, origin and taxon, each once; or an entry names an entity the view"
        " does not declare, or one another entry names, a kind the registry does not name, a port"
        " the kind does not have, or leaves out a port the kind requires; or a port binds what the"
        " registry does not allow (the pose's frame is not the entity's frame moved by a rigid"
        " pose; the shape is not one of the entity's in that frame of a form the kind accepts, or"
        " stands for a surface the kind does not list; a turning part's frame does not hang from"
        " the pose's frame by a phase, is bound twice, is not its entity's, or stands on a mount"
        " the run declares an illustration with foot mount; a role, a way it leaves, a foot, a"
        " place or a display is not the kind's; a quantity is not of the body or of a bound part,"
        " or not of a role the display takes, or beads on one that is not signed or directed, or a"
        " category); or its origin is not illustrative; or its taxon is not a whole number from 1."
    ),
    "detail.field": (
        "problem",
        "A view's detail does not hold exactly its three lists, or an entry of them has no id of "
        "its own, no applies_to of the run or of named tracks, entities and shapes, or no words "
        "of what it says, or a named field of the wrong type; or a stage is given outside the "
        "recording reduction, or a source package states a reduction of the packaging; or a "
        "physical approximation's label, pieces, parameters, reads or sets is not of its form "
        "(revision 2.0, step 8), or one of them is given on another list, or a parameter's value "
        "is not its run's.",
    ),
    "detail.applies": ("problem", "A declaration of detail applies to a track, an entity or a shape the view does not declare."),
    "detail.physical": ("problem", "A view with a simulated or reconstructed track declares no physical approximation."),
    # streams and time
    "stream.id": ("problem", "A stream's id is empty or used twice, or a segment's id is used twice in its stream."),
    "segment.time": ("problem", "A segment's time array is not declared, or is not one axis of 64-bit numbers."),
    "segment.support": ("problem", "A segment's support does not start at its first time and end at its last, as the same 64-bit numbers."),
    "segment.order": ("problem", "A stream's segments are not in time order, or two of them overlap."),
    "segment.role": ("problem", "A segment that ends in a left-limit sample includes its right end, or its role is not known."),
    "segment.outside": ("problem", "A segment's support does not lie inside the run's time and inside one of its valid intervals."),
    "time.increasing": ("problem", "A segment's times are not finite and strictly increasing."),
    # tracks
    "track.id": ("problem", "A track's id is empty or used twice."),
    "track.kind": ("problem", "A track's kind is not one of the contract's, or is one this reader does not read yet."),
    "track.stream": ("problem", "A track's stream is not declared."),
    "track.segment": ("problem", "A track gives an entry for a segment its stream does not have, or two entries for one segment."),
    "track.entity": ("problem", "A track names an entity that is not declared, or one twice."),
    "track.array": (
        "problem",
        "A track's array is not declared, or its dtype, shape, component axis or member axis (as"
        " long as its quantity's members, and not mapped) does not fit the track and its segment,"
        " or a static array it names (a curve's material coordinates) is not of its form in one"
        " chunk; or a field's array or a level's is not of its grid's cells (each axis of a level"
        " divided by its factor, rounded up) and its field's members; or an exchange's cells,"
        " amounts and mask are not [rows, bodies, slots] with a slot at least, the same with its"
        " field's members last, and [rows, bodies].",
    ),
    "track.interpolation": ("problem", "A track's interpolation is not allowed for its kind, or gives no largest gap and basis where it interpolates."),
    "track.field": (
        "problem",
        "A required field of a track is missing or of the wrong type; or a field's track names no"
        " declared field, a field whose samples another track holds, or entities other than its"
        " field's one entity.",
    ),
    "array.shared": ("problem", "An array is named by two entries: an array belongs to one segment through the one entry that names it."),
    "mask.values": ("problem", "A validity mask holds a value other than 0 and 1."),
    "quantity.field": (
        "problem",
        "A quantity does not say what it means, its unit, whether it is a state, a rate, a total or"
        " a category, a category's names, or where it lies (entity, material_point, face or"
        " vertex); or a vector does not give its components as x, y, z and a declared frame (or"
        " world) they are in; or a quantity lists members other than as a list of at least one,"
        " each a member_id once and a label in words, or lists them on a vector or a category; or a"
        " quantity says how it is signed (directed) other than as from_to, to_minus_from or"
        " from_minus_to, or on a category or a vector, or on a track with an entity that is no"
        " junction (a declared entity with a junction's relationships, or a member of a population"
        " that joins another) or of a population that joins none. (A summary over a population is"
        " quantity.summary's.)",
    ),
    "quantity.category": ("problem", "A categorical quantity stores a number that has no name in its categories (a masked one is exempt)."),
    # domains: curves and surfaces (sections 8.2, 8.3 and 8.5)
    "domain.field": (
        "problem",
        "A domain has no id of its own, a kind this reader does not read, an entity or a frame that"
        " is not declared, or topology epochs that are not in time order inside the run without"
        " gaps or overlap, each with an id, its start, its end (null: the run's end) and what its"
        " kind counts (a curve's points; a surface's vertices and faces, the ids of each where it"
        " lists them, and its arrays of what joins what; a population's members, from 1 to"
        " 524,288, and its table's arrays); or a surface says whether it is flat other than as true"
        " or false; or a population's entity is not a declared entity of the instance kind"
        " context, or it does not say what each member is (of: a type written <namespace>.<word>"
        " and a label in words).",
    ),
    "track.epoch": (
        "problem",
        "A segment of a track on a domain's elements (a curve's points; a surface's faces or"
        " vertices) names no epoch of its domain, lies outside its epoch's time, holds another"
        " number of elements than its epoch, or names another epoch than the track whose elements"
        " it shares does in that segment (or that track has none there); or a segment of a field's"
        " track names no epoch of its field given on a grid, or lies outside its epoch's time; or"
        " a segment of an exchange lies outside its grid epoch's time.",
    ),
    "curve.material": ("problem", "A curve's material coordinates are missing where its coordinate needs them (or given where it is the point's index), do not increase strictly (a normalized one: from 0 to 1), or an array over its points does not list the same point ids in the same order."),
    "surface.faces": ("problem", "A surface's epoch does not say what joins what as the contract does: face_offsets and face_vertices static uint32 arrays of their form, each one chunk, the offsets from 0, up by at least three for each face, to the length of face_vertices; no more vertices than face_vertices has places; each face's vertices the epoch's own, none twice in one face; and every vertex on a face."),
    "surface.vertices": ("problem", "A surface's epoch does not give its vertices exactly one way: a static float64 array over [vertex, xyz] in one chunk, with a row for each of its vertices, or the entries of one track of kind surface that name the epoch; or a surface that says it is flat has a vertex, static or sampled and not masked, at another height (z in its frame, as a 64-bit number) than the others."),
    "surface.entities": (
        "problem",
        "A surface's epoch does not name one declared entity for each face, each once"
        " (face_entity_ids), or one of them is not alive throughout the epoch; or a face id that"
        " two of its epochs both list names another entity in the later one, a member where an"
        " epoch names a population for its faces. Or a surface's epoch names the population its"
        " faces are the members of (face_population, a large sheet's) other than as an object of"
        " its domain_id and epoch_id, beside face_entity_ids, or names no population and epoch of"
        " it that the view declares; or that epoch has another number of members than the"
        " surface's epoch has faces, or its time does not hold the surface's epoch's; or one of"
        " its members is not alive throughout the surface's epoch.",
    ),
    # populations (revision 2.0, step 5: docs/spatial_replay_v2/POPULATIONS.md)
    "population.table": (
        "problem",
        "An epoch of a population does not give its table as the contract does: numbers, a static"
        " uint32 array of member_count rows in one chunk, strictly increasing; and each of the"
        " other columns with the one it pairs with (birth_s with born, death_s with retired,"
        " parent with has_parent), static arrays of the same rows and of their dtypes, their flags"
        " 0 and 1; a birth strictly before its death where a member is both born and retired"
        " within the run; a parent that is not the member's own number; every member alive at some"
        " time in its epoch. Or a member that stands in two epochs has another birth, death,"
        " parent or end in one; or a parent is no number of the population. Or, of a large"
        " sheet's junctions: a population gives the columns from, to, seam or has_seam, or"
        " from_entity_id or to_entity_id, and joins no other population; or it joins itself or"
        " one the view does not declare; or an end of its junctions is not given exactly one way,"
        " its column (a uint32 number of the population it joins) or its constant (one declared"
        " entity); or a junction has both its ends at one member, or an end at no number of the"
        " population it joins; or a seam (float64 over [entity, end, xyz], with has_seam) has its"
        " two places at one place.",
    ),
    "population.track": (
        "problem",
        "A track gives both entity_ids and population_id; or its population_id names no declared"
        " population; or a track of a population is of a kind other than a position, a direction, a"
        " pose, a phase or a quantity on its entities; or a pose of a population gives frame_ids,"
        " or no parent_frame_id (it drives no frame); or an entry of it names no epoch of the"
        " population, lies outside its epoch, or has arrays of another number of places along"
        " entity than its epoch's member_count.",
    ),
    "population.shape": (
        "problem",
        "A shape gives both entity_id and population_id; or its population_id names no declared"
        " population; or a shape of a population is of a kind that is not drawn for each member (a"
        " marker, a sphere, a capsule, a heading glyph, or one of the six forms), is not placed by"
        " exactly one of a position track and a pose track of that population in its frame, or"
        " follows a direction track that is not one of that population in its frame (a heading"
        " glyph follows one, and a form with an axis may).",
    ),
    "quantity.summary": (
        "problem",
        "A quantity's summary over a population is not an object of population_id, statistic,"
        " of_track_id, q and where; or it names no population the view declares; or its track is"
        " not a quantity of that population's own entity alone; or its statistic is none of count,"
        " sum, mean, least, most, quantile and distribution; or it names a quantity it is of where"
        " it is a count, or none, or one that is not a quantity of one number for each member of"
        " the population, where it is not; or it gives q (from 0 to 1) other than where it is a"
        " quantile; or its where is not a box of a declared frame, its low below its high in each"
        " part, or a number a categorical quantity of the population names; or it is a"
        " distribution whose bins, its quantity's members, do not each give low below high, in"
        " order and not overlapping, or another statistic that is not one number. Or a member of"
        " a quantity that is no distribution gives a bin's low or high. The numbers recorded are"
        " not worked out again.",
    ),
    # fields given by a rule (revision 2.0, step 3: docs/spatial_replay_v2/FIELDS.md)
    "field.field": (
        "problem",
        "A field has no id of its own among the view's fields, no label in words, or an entity or a"
        " frame that is not declared; or its quantity gives what a field has not (a sign,"
        " sampled_from, or the role of a category), members beside an epoch given by a rule, or"
        " components (a vector field, field_vector@1, which is not designed); or a quantity's"
        " sampled_from does not name a declared field of the same unit, word for word, or stands on"
        " a quantity that is not one number on each of its track's entities.",
    ),
    "field.epoch": (
        "problem",
        "A field's epochs are not a list of at least one, in time order inside the run with no gap"
        " and no overlap, each with an id of its own, its start_s and its end_s (null: the run's"
        " end, the last only), as a domain's are; or an epoch does not give exactly one of rule and"
        " grid.",
    ),
    "field.grid": (
        "problem",
        "An epoch's grid gives a key a grid does not give, or no shape of"
        " three whole numbers from 1 with fewer than 2**32 values, no low corner of three numbers,"
        " no spacing of three numbers above 0, values at neither cells nor nodes, a between that is"
        " not sample_only or linear on nodes (or one on cells), no basis in words beside linear (or"
        " one elsewhere), or arrays other than present; or its present mask is not a static uint8"
        " array over its z, y and x, in one chunk or cut into bricks, holding only 0 and 1.",
    ),
    "field.level": (
        "problem",
        "A field track's entry gives levels in a source package (they are the packager's); or its"
        " levels are not a list of {factor, value, validity} with the factors 2, 4, 8 and so on;"
        " or a level's values or mask are not what its level 0 makes: a cell's mean over its fine"
        " cells, given where every one is read, a node's own value.",
    ),
    "field.exchange": (
        "problem",
        "An exchange names no field by an id, or one that is not declared;"
        " its amount is not {meaning, unit, positive} with its meaning and its unit in words and"
        " positive one of from_field and to_field; an entry names an epoch of its field that is"
        " not given on a grid (a rule has no cells), or gives no mask; a segment's first row is"
        " not masked; a cell is not a cell of the grid, in any slot of any row; or an amount that"
        " is read and is not 0 is on a cell where the grid's present mask is 0.",
    ),
    "field.rule": (
        "problem",
        "An epoch's rule is not an object of a form of the table (uniform, gradient, step) with"
        " that form's fields, each a number or three numbers, and no field of another form; or its"
        " region is not everywhere, or a box with three numbers in its low and its high, its low"
        " below its high in every part, and no field of another kind.",
    ),
    # events
    "event.field": ("problem", "An event has no id of its own, or its kind is not <namespace>.<word>, or it names an entity or a track that is not declared."),
    "event.timing": ("problem", "An event's timing is not an exact time inside the run with a sequence of its own, or an interval in order inside the run."),
    "event.boundary": ("problem", "A track an exact event breaks has no segment boundary, and no held sample, at the event's time as the same 64-bit number."),
    "event.interval": ("problem", "An event known only within an interval is given a track to break: it cannot drive a switch."),
    "events.file": ("problem", "A run's events file is not an object with the run's id and a list of events."),
    "value.finite": (
        "problem",
        "An array of numbers holds a value that is not finite: a missing value is masked, never"
        " NaN; or a number of JSON that a validator reads (a parameter's value, a number of a"
        " field's rule or of its box, a time, a count, a place) is not finite, a literal too large"
        " for a 64-bit number: said in place of the field's own code, and nothing more of that"
        " field.",
    ),
    # the array index and the data
    "index.format": ("problem", "A run's array index is not cells.source_arrays@3 at the source level or cells.visualizer.replay@3 at the play level; an index of an earlier revision of this contract (@2) is named as such."),
    "index.field": ("problem", "A required field of an array index is missing or of the wrong type, or a play index's view is not its run's view."),
    "array.descriptor": (
        "problem",
        "An array's descriptor does not give its own id, a known dtype, little-endian C order, a"
        " shape and as many named axes; or it maps an axis to a list that is not one id for each"
        " place, or maps an entity axis (index_maps.entity: a place along an entity axis is the"
        " track's own entity_ids, in order).",
    ),
    "chunk.rows": (
        "problem",
        "An array's chunks do not cover its rows once each, in order; of an array cut into bricks,"
        " its runs of rows do not follow on from row 0, or a chunk does not give its run's rows.",
    ),
    "chunk.range": (
        "problem",
        "A chunk of an array a scale is read from (a quantity's values that are numbers, with or"
        " without members; a field's values, and each level's; an exchange's amounts) does not"
        " give value_min and"
        " value_max as the least and the most of its values that are read (where the mask, and for"
        " a field the grid's present mask, is 1), compared as numbers, both or neither, and"
        " neither where no value of it is read; or a chunk of another array that a place names"
        " gives either.",
    ),
    "chunk.brick": (
        "problem",
        "An array gives bricks (or a chunk a brick) in a source package, or over axes that are not"
        " a grid's z, y and x, or where it is named as no field's values or mask, no level's and no"
        " grid's present mask; or its bricks are not a whole number from 1 for each axis, its"
        " chunks do not hold each brick of each run of rows once, in order, or one brick of one"
        " row is over 4 MiB.",
    ),
    "chunk.length": (
        "problem",
        "A chunk's bytes are not its rows times the bytes of one row; of an array cut into bricks,"
        " its rows times its brick's cells times the bytes of one cell.",
    ),
    "chunk.bounds": (
        "problem",
        "A chunk reaches past the end of its resource, or shares bytes of it with another chunk.",
    ),
    "chunk.source": ("problem", "A chunk's locator is not one of its level: a source chunk gives `source` (raw or npz_member), a play chunk gives resource, byte_offset and byte_length."),
    "chunk.time": ("problem", "A chunk's time bounds are not the times of its first and last rows, as the same 64-bit numbers; or a static array's chunk, which no time indexes, gives time bounds."),
    "resource.entry": ("problem", "An entry of the index's resources does not give a whole length and a SHA-256, or a data file a chunk names is not among them."),
    "resource.length": ("problem", "A data file is not the length its index gives."),
    "resource.digest": ("problem", "A data file's bytes do not have the SHA-256 its index gives."),
    "npz.member": ("problem", "A member of an .npz file is missing, or its dtype or shape is not the descriptor's."),
}


class Report:
    """What one check found: the package's own statements, its problems and its notes."""

    def __init__(self, folder):
        self.folder = folder
        self.problems, self.notes = [], []
        self.said = {}
        # Each document that holds a number that is not finite -> its data: its places are found
        # where a problem is said of it (finite_said), never kept for the whole check (C1).
        self.infinite = {}

    def add(self, code, says, file=None, field=None):
        # What a problem holds is bounded where it is made: its sentence cut at SENTENCE_LIMIT,
        # its place and its file at PLACE_LIMIT (the root of D1 of the lead's review of the
        # combined head, 11 December 2026: a word of a document written whole into each of many
        # problems).
        says, file, field = cut_sentence(says), bounded_place(file), bounded_place(field)
        item = {"code": code, "file": file, "field": field, "says": says}
        (self.problems if CODES[code][0] == "problem" else self.notes).append(item)


def cut_sentence(says):
    """A sentence as a report says it: its first SENTENCE_LIMIT characters, the rest as " ..."."""
    return says[:SENTENCE_LIMIT] + " ..." if len(says) > SENTENCE_LIMIT else says


def bounded_place(words):
    """The place or the file a problem names, as it is said: at most PLACE_LIMIT characters, a
    longer one cut to its first and last PLACE_ENDS with its length said between them
    (``<first 448>\u2026(1,000,017 characters)\u2026<last 448>``), so that what a problem holds is
    bounded where it is made, however its words are made (a part between dots cut alone left a
    megabyte of dots whole). What is so cut is shorter than PLACE_LIMIT, so a place bounded twice
    is bounded once. Two places stay apart wherever they differ in their first or last 448
    characters or in their length, an index at the end among them (the reader's keys of its
    problems, F11, are made of the place so bounded, as its validator bounds it alike:
    contract.js, boundedPlace). Every place and file of every fixture is as it was: none is near
    the limit."""
    if not isinstance(words, str) or len(words) <= PLACE_LIMIT:
        return words
    return f"{words[:PLACE_ENDS]}\u2026({len(words):,} characters)\u2026{words[-PLACE_ENDS:]}"


def is_text(value):
    """Words: a string with a character other than space, tab, line feed and carriage return."""
    return C.words(value)


def is_id(value):
    return isinstance(value, str) and re.fullmatch(C.ID_PATTERN, value) is not None


def section(data, key):
    """A list a document gives under `key`, where it is a list; else none (what is not a list is said where it is
    required, and never read as one)."""
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, list) else []


def reserved(report, name, registered, example, what, file, field):
    """A name of the namespaced form in the engine's own namespace is one the engine has registered, and is never in a
    package whose numbers are invented (one whose manifest carries `example`). Said as name.reserved."""
    if name.split(".", 1)[0] != C.ENGINE_NAMESPACE:
        return
    if example:
        report.add("name.reserved", f"{file}: the {what} {name!r} is in the engine's own namespace, and the package's numbers are invented: an example never speaks for the engine.", file, field)
    elif name not in registered:
        report.add("name.reserved", f"{file}: the {what} {name!r} is in the engine's own namespace, and the engine has registered no such name ({', '.join(registered)}).", file, field)


def place_of(parent, kind, key):
    """A place in a JSON document as its parts (F6 of the search, 10 December 2026): (parent, kind,
    key, whether its words are empty), its words written only where it is said (written), so that a
    long key over many places costs its places and not their product."""
    empty = parent is None or parent[3]
    return (parent, kind, key, kind == "key" and empty and str(key) == "")


def written(at):
    """A place's words, as the walks wrote them: a key after words with a dot, a key first alone, an
    index in brackets."""
    parts = []
    while at is not None:
        parent, kind, key, _ = at
        first = parent is None or parent[3]
        parts.append(f"[{key}]" if kind == "index" else str(key) if first else f".{key}")
        at = parent
    return "".join(reversed(parts))


def infinite_paths(data, at=None):
    """Where a JSON value holds a number that is not a finite 64-bit number: a literal too large
    for one (an integer or a decimal). Places as their parts (place_of), in the order machine_paths
    finds its."""
    if isinstance(data, dict):
        places = (infinite_paths(value, place_of(at, "key", key)) for key, value in data.items())
        return [found for each in places for found in each]
    if isinstance(data, list):
        places = (infinite_paths(value, place_of(at, "index", k)) for k, value in enumerate(data))
        return [found for each in places for found in each]
    if isinstance(data, (int, float)) and not isinstance(data, bool) and not C.number(data):
        return [at]
    return []


def holds_infinite(data):
    """Whether a JSON value holds a number that is not a finite 64-bit number anywhere (C1 of the
    bounds round's search: every place of every document was kept for the whole check, 3.6 GB
    from 126 MB of 1e400 over six runs; only a document that holds one is kept now, and its
    places are found where a problem is said of it)."""
    if isinstance(data, dict):
        return any(holds_infinite(value) for value in data.values())
    if isinstance(data, list):
        return any(holds_infinite(value) for value in data)
    return isinstance(data, (int, float)) and not isinstance(data, bool) and not C.number(data)


def long_integer(text):
    """A JSON integer as it is written; one of more digits than int() reads (Python's limit, 4,300
    digits) is -inf or inf, a number that is not finite, as an integer too large for a 64-bit
    number is (C.number), and as JSON.parse gives the reader (NB2 of the lead's review, 10 December
    2026: before, the document was json.invalid here and value.finite there)."""
    try:
        return int(text)
    except ValueError:
        return -math.inf if text.startswith("-") else math.inf


SEPARATOR = re.compile(r"[.\[]")


def finite_under(places, fields):
    """The fields of `fields` (sorted, each once) where a place of `places` (as its parts) stands
    or that hold one: a place's words are the field, or begin with it and a dot or a bracket. The
    fields that begin with one string lie together in sorted order, so each part of a place's
    words narrows them by a bisect, once however many places share the part, and a field is found
    where it is the shortest left at a dot, a bracket or a place's end. A place's words are never
    written whole: a long key over many places costs its length, not their product (F6 of the
    search), and each problem's field is not held against each place (F13)."""
    held, narrowed = set(), {}  # id(part) -> (low, high, length of its words)
    for place in places:
        chain, at = [], place
        while at is not None and id(at) not in narrowed:
            chain.append(at)
            at = at[0]
        low, high, length = (0, len(fields), 0) if at is None else narrowed[id(at)]
        for at in reversed(chain):
            parent, kind, key, _ = at
            first = parent is None or parent[3]
            words = f"[{key}]" if kind == "index" else str(key) if first else f".{key}"
            begun = 0
            for cut in SEPARATOR.finditer(words):
                if low >= high:
                    break
                part = words[begun : cut.start()]
                low, high = narrowed_by(fields, low, high, length + begun, part)
                begun = cut.start()
                if low < high and len(fields[low]) == length + begun:
                    held.add(fields[low])
            if low < high:
                low, high = narrowed_by(fields, low, high, length + begun, words[begun:])
            length += len(words)
            narrowed[id(at)] = (low, high, length)
        if low < high and len(fields[low]) == length:
            held.add(fields[low])
    return held


def narrowed_by(fields, low, high, start, part):
    """Of fields[low:high], which agree before `start`, those whose characters from it begin with
    `part`, as (low, high)."""
    if not part:
        return low, high
    end = start + len(part)

    def cut(field):
        return field[start:end]

    return (bisect.bisect_left(fields, part, low, high, key=cut),
            bisect.bisect_right(fields, part, low, high, key=cut))


def finite_said(report):
    """The lead's ruling of 9 December 2026: a number of JSON that is not finite (a literal too
    large for a 64-bit number) is value.finite wherever a validator reads a number, and nothing
    more is said of that field. Each problem said of a field of a document (or of an object that
    holds it) where such a number stands is said as value.finite in its place; what is said of
    another field stands. The reader's validator holds the same (package.js, finiteSaid)."""
    asked = {}  # file -> the fields said of it (finite_under finds those over its places)
    for item in report.problems:
        field, kept = item["field"], item["file"] in report.infinite
        if item["code"] != "value.finite" and kept and isinstance(field, str):
            asked.setdefault(item["file"], set()).add(field)
    held = {}  # each document's places found only here, one document at a time (C1)
    for file, them in asked.items():
        held[file] = finite_under(infinite_paths(report.infinite[file]), sorted(them))
    for item in report.problems:
        field, over = item["field"], held.get(item["file"], ())
        if item["code"] != "value.finite" and isinstance(field, str) and field in over:
            said = "holds a number of JSON that is not finite (too large for a 64-bit number),"
            item["code"] = "value.finite"
            item["says"] = cut_sentence(f"{item['file']}: {field} {said} where a number is read.")


def machine_paths(data, at=None, walk=dict.items):
    """Where a JSON value holds a path of a machine: in a string value, or in a key of an object
    (said at the key). Places as their parts (place_of); an object's keys as `walk` gives them
    (as written, or as the reader walks them: walked)."""
    found = []
    if isinstance(data, dict):
        for key, value in walk(data):
            here = place_of(at, "key", key)
            if MACHINE.search(key):
                found.append(here)
            found += machine_paths(value, here, walk)
    elif isinstance(data, list):
        for k, value in enumerate(data):
            found += machine_paths(value, place_of(at, "index", k), walk)
    elif isinstance(data, str) and MACHINE.search(data):
        found.append(at)
    return found


ARRAY_INDEX = re.compile(r"0|[1-9][0-9]{0,9}", re.ASCII)


def walked(data):
    """An object's keys and values in the order the reader's JSON.parse gives them: each key
    that is an array index (a whole number below 2**32 - 1, written without a sign or a leading
    zero) first, in its numeric order, then the rest as they are written (A3 of the bounds
    round's search: the 16 paths of a machine said were each validator's own first 16)."""
    first = sorted(
        (int(key), key) for key in data if ARRAY_INDEX.fullmatch(key) and int(key) < (1 << 32) - 1
    )
    taken = {key for _, key in first}
    return [(key, data[key]) for _, key in first] + [
        (key, value) for key, value in data.items() if key not in taken
    ]


class Package:
    """One check of one folder. Paths in its sentences are relative to the folder (they never name the machine)."""

    def __init__(self, folder):
        self.root = Path(folder).resolve()
        self.report = Report(self.root.name)
        self.raw = {}  # each file read: its bytes
        self.failed = set()  # each file that could not be read: said once, when it was first asked for
        self.parsed = {}  # each JSON document read: its data, or None where it is not JSON (said once)
        self.unparsed = set()  # each JSON document that is not JSON (said once)
        self.level = None
        # For the comparisons: the entries of runs and of refused that can be read on, as (k, entry), and each run whose
        # view was read on, by its id: {view, events}.
        self.sound_runs, self.sound_picks, self.seen = [], [], {}

    def unread(self, path):
        """Whether a document could not be had as JSON (its problem is said): it is not there, not a file, over its cap,
        or not JSON. A document that is JSON `null` is read: its data is None, and its own check says what is wrong."""
        return path in self.failed or path in self.unparsed

    # ---- files, capped and never followed through a link

    def file_bytes(
        self, path, limit, *, field=None, missing="path.missing", cap="size.cap", cap_words=None,
        keep=True,
    ):
        """A file's bytes by its path in the package, read only where it is a plain file under the
        cap; else None, with the problem said once. `missing=None`: a file that is not there is no
        problem. `cap`: the code of a file over the cap, where a kind of document has its own;
        `cap_words`, what the limit is, where it is not this reader's cap (a data file is read no
        further than the length its index gives). `keep=False`: the bytes are not kept here (a data
        file's, which its index keeps under a budget: Index.resource)."""
        if path in self.raw:
            return self.raw[path]
        if path in self.failed:
            return None
        raw = self.read_file(path, limit, field, missing, cap, cap_words)
        if raw is None:
            self.failed.add(path)
        elif keep:
            self.raw[path] = raw
        return raw

    def read_file(self, path, limit, field, missing, cap, cap_words=None):
        over = cap_words or f"this reader's cap of {limit:,}"
        add = self.report.add
        if not C.safe_path(path):
            add("path.form", f"{path!r} is not a path inside the package.", path, field)
            return None
        full, here = self.root, self.root
        for part in path.split("/"):
            here = here / part
            try:
                st = here.lstat()
            except (FileNotFoundError, NotADirectoryError):
                if missing:
                    add(missing, f"{path} is not there.", path, field)
                return None
            except OSError as error:
                # A path the system cannot reach (a name too long for it, a folder it may not read):
                # it is not there to be read, as the reader says it (B4 of the lead's review).
                if missing:
                    add(missing, f"{path} cannot be reached ({error.strerror}).", path, field)
                return None
            if stat.S_ISLNK(st.st_mode):
                add("path.link", f"{here.relative_to(full).as_posix()} is a link: a package holds its files itself, and no link is followed.", path, field)
                return None
        if not stat.S_ISREG(st.st_mode):
            add("path.kind", f"{path} is not a file.", path, field)
            return None
        if st.st_size > limit:
            add(cap, f"{path} is {st.st_size:,} bytes, over {over}: it is not read.", path, field)
            return None
        try:
            with open(here, "rb") as stream:
                raw = stream.read(limit + 1)
        except OSError as error:
            if missing:
                add(missing, f"{path} cannot be read ({error.strerror}).", path, field)
            return None
        if len(raw) > limit:
            add(cap, f"{path} grew past {over} while it was read.", path, field)
            return None
        return raw

    def json_file(self, path, limit, *, field=None, missing="path.missing", cap="size.cap", invalid="json.invalid"):
        """A JSON document's data, read once: None where it cannot be read or is not JSON (said once). Every document is
        read for a path of a machine as it is parsed, at either level (section 5.2). `cap` and `invalid`: the codes of
        a document over the cap and of one that is not JSON, where a kind of document has its own."""
        if path in self.parsed:
            return self.parsed[path]
        raw = self.file_bytes(path, limit, field=field, missing=missing, cap=cap)
        if raw is None:
            return None

        def refuse(constant):
            raise ValueError(f"{constant} is not a number of JSON")

        self.parsed[path] = None
        self.unparsed.add(path)  # until it is parsed: a document that is JSON `null` is read, and is not this
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            self.report.add(invalid, f"{path} is not UTF-8 text.", path, field)
            return None
        # O28 (the lead, 10 December 2026): a document nests at most C.DEPTH_LIMIT deep, found on
        # its text before it is parsed, so that neither the parser nor a walk over the document
        # recurses past it (the reader holds the same).
        if C.nests_past(text):
            limit = C.DEPTH_LIMIT
            said = f"{path} nests deeper than {limit}: a document nests at most {limit} deep"
            self.report.add(invalid, f"{said}, and it is not read.", path, field)
            return None
        try:
            # A document that begins with a byte order mark is not JSON (json.loads refuses it). An
            # integer is kept as it is written, so that the packager carries it over unchanged; one
            # too large for a 64-bit number is no number where a number is held (C.number), as it is
            # not to the reader. One of more digits than int() reads (4,300) is a number that is not
            # finite, as JSON.parse gives the reader Infinity (NB2 of the lead's review).
            data = json.loads(text, parse_constant=refuse, parse_int=long_integer)
        except (ValueError, RecursionError) as error:
            self.report.add(invalid, f"{path} is not JSON ({str(error).splitlines()[0][:120]}).", path, field)
            return None
        self.parsed[path] = data
        self.unparsed.discard(path)
        # At most C.PLACES_LIMIT paths of a machine are said of a document, each written where it
        # is said, and a last line says how many more there are (F6 of the search, agreed by the
        # lead: a key of a million characters over 7,000 places ran out of memory). Every place
        # of a number that is not finite is kept, as its parts (finite_under).
        found = machine_paths(data)
        if len(found) > C.PLACES_LIMIT:  # the 16 said are those the reader says (walked)
            found = machine_paths(data, walk=walked)
        for at in found[: C.PLACES_LIMIT]:
            where = written(at)
            self.report.add("machine.path", f"{path} holds a path of a machine at {where or 'its top'}.", path, where or None)
        if len(found) > C.PLACES_LIMIT:
            more = len(found) - C.PLACES_LIMIT
            said = f"{path} holds {more:,} more paths of a machine, not said each"
            self.report.add("machine.path", f"{said} (at most {C.PLACES_LIMIT} are).", path, None)
        if holds_infinite(data):  # its places found where a problem is said of it (C1)
            self.report.infinite[path] = data
        return data


# ---------------------------------------------------------------- the manifest


def named_format(form):
    """What a format this reader does not read is, in words, where it is one the contract names: of the first replay
    path, or of an earlier revision of this contract (revisions 1.6 and 1.7, the formats @2). Else nothing."""
    if form in C.FIRST_PATH_FORMATS:
        return " That is a format of the first replay path, which this reader does not read."
    if form in C.EARLIER_FORMATS:
        return " That is a format of an earlier revision of the spatial replay (revision 1.6 or 1.7), which this reader no longer reads."
    return ""


def check_version(report, data, file):
    version = data.get("schema_version")
    if not (isinstance(version, str) and re.fullmatch(C.VERSION_PATTERN, version)):
        report.add("manifest.version", f"{file} gives the schema version {version!r}: this reader reads 3.x.y.", file, "schema_version")


def check_capabilities(report, data, file):
    for key in ("required_capabilities", "optional_capabilities"):
        names = data.get(key)
        if not (isinstance(names, list) and all(isinstance(name, str) for name in names)):
            report.add("manifest.field" if file == C.MANIFEST_FILE else "view.field", f"{file}: {key} is not a list of capability names.", file, key)
            continue
        for name in names:
            # The form first: a name that is not <name>@<major> is said so, and only so.
            if not re.fullmatch(C.CAPABILITY_PATTERN, name):
                report.add("capability.form", f"{file} names the capability {name!r} in {key}, which is not written <name>@<major>.", file, key)
                continue
            if name in C.CAPABILITIES:
                continue
            if key == "optional_capabilities":
                report.add("capability.optional", f"{file} names the optional capability {name!r}, which this contract does not define: what needs it is left out.", file, key)
            elif name in C.RESERVED_CAPABILITIES:
                report.add("capability.unknown", f"{file} requires {name!r}, which is reserved and has no reader yet.", file, key)
            else:
                report.add("capability.unknown", f"{file} requires the capability {name!r}, which this contract does not define.", file, key)


def read_manifest(package):
    report, file = package.report, C.MANIFEST_FILE
    data = package.json_file(file, C.MANIFEST_LIMIT)
    if data is None and package.unread(file):
        return None
    if not isinstance(data, dict):
        report.add("manifest.field", f"{file} is not a JSON object.", file)
        return None
    form = data.get("format")
    if form != C.PACKAGE_FORMAT:
        report.add("manifest.format", f"{file} gives the format {form!r}, not {C.PACKAGE_FORMAT}.{named_format(form)}", file, "format")
        return None
    check_version(report, data, file)
    level = data.get("level")
    if level not in C.LEVELS:
        report.add("manifest.level", f"{file} gives the level {level!r}: it is source or play.", file, "level")
        return None
    package.level = level
    experiment = data.get("experiment")
    if not isinstance(experiment, dict):
        report.add("manifest.field", f"{file}: experiment is not an object.", file, "experiment")
        experiment = {}
    for key in ("id", "title", "question", "description", "status"):
        if not is_text(experiment.get(key)) or (key == "id" and not is_id(experiment.get(key))):
            report.add("manifest.field", f"{file}: experiment.{key} is missing or is not {'an id' if key == 'id' else 'words'}.", file, f"experiment.{key}")
    if "group" in experiment and not is_id(experiment["group"]):
        report.add("manifest.field", f"{file}: experiment.group is not an id.", file, "experiment.group")
    judgement = experiment.get("judgement")
    if not (isinstance(judgement, dict) and isinstance(judgement.get("judged"), bool)):
        report.add("manifest.judgement", f"{file}: experiment.judgement.judged must be true or false.", file, "experiment.judgement")
    elif judgement["judged"]:
        # A judged experiment gives its answer, its summary (how many were judged, on what day, under what tag) and
        # the source of the judgement, each in words (the count a whole number).
        summary = judgement.get("summary")
        if not is_text(judgement.get("answer")):
            report.add("manifest.judgement", f"{file}: the experiment is judged and gives no answer.", file, "experiment.judgement.answer")
        if not (isinstance(summary, dict) and C.count(summary.get("count")) and is_text(summary.get("day")) and is_text(summary.get("tag"))):
            report.add("manifest.judgement", f"{file}: the experiment is judged and gives no summary of a count (a whole number from 0), a day and a tag.", file, "experiment.judgement.summary")
        if not is_text(judgement.get("source")):
            report.add("manifest.judgement", f"{file}: the experiment is judged and gives no source of the judgement in words.", file, "experiment.judgement.source")
    elif judgement.get("answer") is not None:
        report.add("manifest.judgement", f"{file}: the experiment is not judged, yet gives an answer.", file, "experiment.judgement.answer")
    if "example" in data and not (isinstance(data["example"], dict) and is_text(data["example"].get("says"))):
        report.add("manifest.example", f"{file}: example must say in words that the numbers are invented.", file, "example")
    if not (isinstance(data.get("subjects"), list) and all(isinstance(item, dict) and is_id(item.get("id")) and is_text(item.get("label")) for item in data["subjects"])):
        report.add("manifest.field", f"{file}: subjects is not a list of entries, each with an id and a label.", file, "subjects")
    else:
        for k, item in enumerate(data["subjects"]):
            wrong = taxon_wrong(item["taxon"]) if "taxon" in item else None
            if wrong:
                said = f"{file}: the subject {item['id']!r} {wrong}."
                report.add("manifest.field", said, file, f"subjects[{k}].taxon")
    if not isinstance(data.get("provenance"), dict):
        report.add("manifest.field", f"{file}: provenance is not an object.", file, "provenance")
    if data.get("visibility") not in C.VISIBILITIES:
        report.add("manifest.visibility", f"{file} gives the visibility {data.get('visibility')!r}: it is public or private.", file, "visibility")
    if not is_text(data.get("licence")):
        report.add("manifest.licence", f"{file} states no licence.", file, "licence")
    if not (isinstance(data.get("created_utc"), str) and re.fullmatch(C.CREATED_PATTERN, data["created_utc"])):
        report.add("manifest.field", f"{file}: created_utc is not a time written as 2026-11-30T00:00:00Z.", file, "created_utc")
    check_capabilities(report, data, file)
    if "refused" in data and not isinstance(data["refused"], list):
        report.add("manifest.field", f"{file}: refused is not a list of refused picks.", file, "refused")
    # Revision 2.0, step 2: the parameters a run may give, and the comparisons, each required and possibly empty.
    for key, what in (("parameters", "the parameters its runs may give"), ("comparisons", "its comparisons")):
        if not isinstance(data.get(key), list):
            report.add("manifest.field", f"{file}: {key} is not a list of {what}, empty where there are none.", file, key)
    runs = data.get("runs")
    if not (isinstance(runs, list) and runs and all(isinstance(run, dict) for run in runs)):
        report.add("manifest.field", f"{file}: runs is not a list of at least one run.", file, "runs")
        return None
    # What the package says of itself, where it says it in words (a report is JSON: no number of the package is copied).
    words = lambda value: value if isinstance(value, str) else None  # noqa: E731
    report.said.update(level=level, experiment=words(experiment.get("id")), visibility=words(data.get("visibility")), licence=words(data.get("licence")), example="example" in data)
    return data


# ---------------------------------------------------------------- arrays

# What is said of an array that gives bricks where none may (revision 2.0, step 6), or of a map of
# its entity axis (revision 2.0, step 4).
BRICKS_AT_SOURCE = (
    "gives bricks (or a chunk of it a brick): a source package gives none, since the packager cuts"
    " them at the play level"
)
BRICKS_NOT_GRID = (
    "gives bricks (or a chunk of it a brick), and its axes are not the z, y and x of a grid, after"
    " its samples where it has them and before its members where it has them: only a field's"
    " values and masks, each level's and a grid's present mask give bricks"
)


def bricked_shape(axes, shape):
    """The layout of an array that may give bricks, from its axes and its shape, or None where its
    axes are not a grid's: [sample,] z, y, x [, member] (C.GRID_AXES). Returns {"rows", "grid",
    "per"}: its rows along the axes before the grid's (its samples, or one row for a static array),
    the cells along z, y and x, and the numbers of one cell (its members, or one)."""
    lead = 1 if axes[:1] == ["sample"] else 0
    tail = axes[lead + 3 :]
    if axes[lead : lead + 3] != list(C.GRID_AXES) or tail not in ([], [MEMBER_AXIS]):
        return None
    rows = shape[0] if lead else 1
    return {"rows": rows, "grid": shape[lead : lead + 3], "per": shape[-1] if tail else 1}
NO_ENTITY_MAP = (
    "maps its entity axis (index_maps.entity), which revision 2.0 removed: a place along an"
    " entity axis is the track's own entity_ids, in order"
)
# O29 (the lead, 10 December 2026): a sample axis is not mapped (rule 14), with no exception.
NO_SAMPLE_MAP = (
    "maps its sample axis (index_maps.sample): rule 14 maps a component axis and a curve's"
    " points, and no other axis"
)

# ---------------------------------------------------------------- each chunk's least and most


def gives_range(track, role):
    """Whether the array a track names under `role` gives each chunk's least and most (FIELDS.md,
    "Which arrays give them"): a quantity's values that are numbers, with or without members,
    wherever they lie (on entities, a curve's points, a surface's faces or vertices), as the
    kind's table (quantity_arrays) has them: float64 or float32; and a field's values on a grid
    (revision 2.0, step 6), with each level's; and an exchange's amounts (answer 4). Never a
    category's, a vector's, a mask, a time, an exchange's cells, a static array of a domain, or an
    array of geometry."""
    if track.get("kind") == "field":
        return role == "value"
    if track.get("kind") == "exchange":
        return role == "amount"
    if track.get("kind") != "quantity" or role != "value":
        return False
    roles, _ = quantity_arrays(track)
    return "float32" in roles["value"][1]


def least_most(values, mask, start, count, places, per):
    """The least and the most of the values that are read in rows [start, start + count) of an
    array over [row, place, per] (flat, in C order), with its mask over [row, place] (None: every
    value is read), compared as numbers; None where no value of those rows is read. With members
    (`per` above 1) it is over the whole chunk: every member of every place read."""
    if mask is None:  # every value of the rows is read: one pass of the built-ins over them
        part = values[start * places * per : (start + count) * places * per]
        return (min(part), max(part)) if len(part) else None
    low = high = None
    for row in range(start, start + count):
        for place in range(places):
            if not mask[row * places + place]:
                continue
            first = (row * places + place) * per
            for n in range(first, first + per):
                value = values[n]
                if low is None or value < low:
                    low = value
                if high is None or value > high:
                    high = value
    return None if low is None else (low, high)


def stated_range(chunk):
    """A chunk's least and most as 64-bit numbers where it gives both as numbers; else None."""
    if not all(name in chunk and C.number(chunk[name]) for name in C.RANGE_KEYS):
        return None
    return float(chunk[C.RANGE_KEYS[0]]), float(chunk[C.RANGE_KEYS[1]])


def range_arrays(view):
    """{array id: its mask's id, or None} of every array a run's view names that gives each
    chunk's least and most (gives_range), for a writer of a package: the fixtures' tool and the
    packager."""
    out = {}
    for track in section(view, "tracks"):
        if not isinstance(track, dict) or not isinstance(track.get("segments"), list):
            continue
        for entry in track["segments"]:
            named = entry.get("arrays") if isinstance(entry, dict) else None
            field = track.get("kind") == "field"  # a field's values: field_range_arrays
            ranged = isinstance(named, dict) and "value" in named and gives_range(track, "value")
            if ranged and not field:
                out[named["value"]] = named.get("validity")
            # An exchange's amounts, over [row, body, slot(, member)], its mask over [row, body].
            if track.get("kind") == "exchange" and isinstance(named, dict) and "amount" in named:
                out[named["amount"]] = named.get("validity")
    return out


def field_range_arrays(view):
    """{array id: {"mask", "present", "cells", "per"}} of each value array of a field's track a
    run's view names (revision 2.0, step 6), for a writer of a source package (the fixtures' tool
    and the recorder): its entry's mask and its grid's present mask (each an id, or None), its
    grid's cells along z, y and x, and the numbers of one cell (its field's members, or one). Its
    one chunk gives the least and the most of its values read where both masks are 1."""
    fields = {f.get("field_id"): f for f in section(view, "fields") if isinstance(f, dict)}
    out = {}
    for track in section(view, "tracks"):
        if not isinstance(track, dict) or track.get("kind") != "field":
            continue
        field = fields.get(track.get("field_id"), {})
        epochs = {e.get("epoch_id"): e for e in field.get("epochs", []) if isinstance(e, dict)}
        members = listed_members(field.get("quantity"))
        for entry in track.get("segments", []):
            grid = epochs.get(entry.get("topology_epoch"), {}).get("grid")
            if not isinstance(grid, dict) or "value" not in entry.get("arrays", {}):
                continue
            present = grid.get("arrays", {}).get("present")
            item = {"mask": entry["arrays"].get("validity"), "present": present}
            item |= {"cells": grid_cells(grid), "per": len(members) if members else 1}
            out[entry["arrays"]["value"]] = item
    return out


def check_range(report, index, key, values, mask):
    """Each chunk of an array a scale is read from, its rows read whole (`values`, with the mask
    of its entry or None), against the least and most it states: both, where any of its values is
    read, as those values' least and most compared as numbers (-0.0 and 0.0 are equal); neither
    where none is. A chunk whose keys are not both numbers is said where the array is named
    (check_ranges), and not held here. Neither is held where the mask does not fit the values."""
    d = index.arrays[key]
    rows, places = d["shape"][0], d["shape"][1] if len(d["shape"]) > 1 else 0
    per = math.prod(d["shape"][2:])
    if places == 0 or per == 0 or (mask is not None and len(mask) != rows * places):
        return
    for k, chunk in enumerate(d["chunks"]):
        given, stated = [name for name in C.RANGE_KEYS if name in chunk], stated_range(chunk)
        if given and stated is None:
            continue
        found = least_most(values, mask, chunk["row_start"], chunk["row_count"], places, per)
        if found == stated:
            continue
        if found is None:
            said = "gives a least and a most, and no value of its rows is read: it gives neither"
        else:
            read = f"its values read run from {found[0]!r} to {found[1]!r}"
            gave = f"gives {stated[0]!r} to {stated[1]!r}" if stated else "gives none"
            said = f"{gave}, and {read}"
        at = f"arrays.{key}.chunks[{k}]"
        report.add("chunk.range", f"{index.file}: chunk {k} of {key!r} {said}.", index.file, at)


def check_ranges(report, index, used, ranged):
    """The least and most of each chunk of every array a place of the view names (`used`): on an
    array a scale is read from (`ranged`), both or neither, each a number; on any other, neither.
    Whether they are the least and the most of the values read is held where the rows are read
    (check_range). An array that nothing names is not held, as its time bounds are not."""
    for key in used:
        d = index.arrays.get(key)
        for k, chunk in enumerate(d["chunks"] if d is not None else []):
            given = [name for name in C.RANGE_KEYS if name in chunk]
            if not given:
                continue
            if key not in ranged:
                said = f"gives {' and '.join(given)}, and no scale is read from it: neither"
            elif stated_range(chunk) is None:
                said = "gives one of value_min and value_max alone, or one that is not a number"
            else:
                continue
            at = f"arrays.{key}.chunks[{k}]"
            report.add("chunk.range", f"{index.file}: chunk {k} of {key!r} {said}.", index.file, at)


# ---------------------------------------------------------------- bricks, for step 6's grid


def bricks_wrong(rows, grid, bricks, cell_bytes, chunks):
    """What is wrong with the layout of an array cut into bricks (FIELDS.md, "Storage"), as a pair
    (what, words), or None. `rows`: its rows along axis zero; `grid`: the cells along each axis
    it bricks; `bricks`: its descriptor's, a whole number of at least 1 for each of them (what:
    "bricks"); `cell_bytes`: the bytes of one cell (its dtype's, times what is whole in every
    brick, such as a quantity's members); `chunks`: its chunks, each with row_start, row_count,
    brick and byte_length. The chunks take the rows in runs that follow on from row 0 to `rows`
    ("rows"), each run every brick once in C order, the last axis fastest, each chunk of the run
    giving the run's rows; a brick is a whole number within the grid for each axis ("outside"),
    stands once in its run ("twice"), and none is left out ("missing"); a chunk holds row_count
    times its brick's cells times cell_bytes, a brick at the grid's high edge only the cells there
    are, nothing padded ("bytes"). The arrays of a field given on a grid give bricks (a field's
    samples and an exchange's arrays, as the packager cuts them). The reader's bricksWrong gives
    the same."""
    good = isinstance(bricks, list) and len(bricks) == len(grid)
    if not (good and all(C.whole(b) and b >= 1 for b in bricks)):
        return "bricks", f"its bricks are not a whole number from 1 for each of {len(grid)} axes"
    counts = C.brick_counts(grid, bricks)
    if rows >= 1 and math.prod(counts) > len(chunks):
        # A run of rows holds every brick once: more bricks than chunks leaves one out (and they
        # are not listed, however many the grid's numbers make).
        said = f"its {len(chunks)} chunks cannot hold the {math.prod(counts)} bricks of a run"
        return "missing", said
    # The bricks of a run in C order, made as each run is read: never all of them at once, which
    # a grid's numbers could make past any bound (B2 of the lead's review: an array of no rows
    # built every brick of its grid). With rows, the line above holds a run's bricks to its chunks.
    row, k = 0, 0
    while row < rows:
        if k >= len(chunks):
            return "missing", f"its chunks end at row {row}, and it has {rows} rows"
        start, count = chunks[k].get("row_start"), chunks[k].get("row_count")
        if not (C.whole(start) and C.whole(count) and start == row and 1 <= count <= rows - row):
            return "rows", f"chunk {k} starts at row {start!r} with {count!r} rows, at row {row}"
        seen = set()  # the run's bricks so far, as tuples (F1 of the search: a list was scanned)
        for place in itertools.product(*(range(n) for n in counts)):
            wanted = list(place)
            if k >= len(chunks):
                return "missing", f"the run of rows from {row} ends before its brick {wanted}"
            chunk = chunks[k]
            brick = chunk.get("brick")
            placed = isinstance(brick, list) and len(brick) == len(grid)
            if not (placed and all(map(C.whole, brick))):
                return "outside", f"chunk {k} gives the brick {brick!r}, no place of {counts}"
            brick = [int(n) for n in brick]
            if any(n < 0 or n >= c for n, c in zip(brick, counts, strict=True)):
                return "outside", f"chunk {k} gives the brick {brick}, outside the grid's {counts}"
            if tuple(brick) in seen:
                return "twice", f"chunk {k} gives the brick {brick} twice in the run from row {row}"
            if brick != wanted:
                return "missing", f"chunk {k} gives the brick {brick}, and {wanted} is next"
            first, many = chunk.get("row_start"), chunk.get("row_count")
            if not (C.whole(first) and C.whole(many) and first == start and many == count):
                return "rows", f"chunk {k} does not give its run's rows, {count} from row {start}"
            held = count * math.prod(C.brick_extent(grid, bricks, brick)) * cell_bytes
            length = chunk.get("byte_length")
            if not (C.whole(length) and length == held):
                return "bytes", f"chunk {k} is {length!r} bytes, its cells {held}"
            seen.add(tuple(brick))
            k += 1
        row += count
    if k != len(chunks):
        return "rows", f"chunk {k} lies past the last of its {rows} rows"
    return None


def unbricked(rows, grid, bricks, per, chunks, parts):
    """The values of an array cut into bricks as one flat list in C order over [row, *grid, per],
    from its chunks (their rows and bricks, as bricks_wrong holds them) and each chunk's values
    (`parts`: flat, C order over [its rows, its brick's cells, per]). Step 6's validator reads a
    field's arrays through it; the reader addresses a value in place (src/spatial/arrays.js,
    brickPlace)."""
    size = rows * math.prod(grid) * per
    # Parts that are arrays fill an array of their own type (no object for each number); else a
    # list.
    typed = parts and isinstance(parts[0], array)
    out = array(parts[0].typecode, bytes(size * parts[0].itemsize)) if typed else [None] * size
    strides = [math.prod(grid[a + 1 :]) for a in range(len(grid))]
    for chunk, part in zip(chunks, parts, strict=True):
        extent = C.brick_extent(grid, bricks, chunk["brick"])
        low = [int(k) * int(b) for k, b in zip(chunk["brick"], bricks, strict=True)]
        # Each run of cells along the last axis lies whole in the brick and in the grid: one slice.
        run = extent[-1] * per
        n = 0
        for row in range(chunk["row_start"], chunk["row_start"] + chunk["row_count"]):
            for local in itertools.product(*(range(e) for e in extent[:-1])):
                cell = sum((low[a] + local[a]) * strides[a] for a in range(len(grid) - 1)) + low[-1]
                first = (row * math.prod(grid) + cell) * per
                out[first : first + run] = part[n : n + run]
                n += run
    return out


class Index:
    """A run's array index, read and checked: its descriptors, and the values of an array on request."""

    def __init__(self, package, file, level, run_id, view=None):
        """`view`: the path of the run's view in the package, which a play index's own `view` names (where given)."""
        self.package, self.file, self.level = package, file, level
        self.base = C.folder_of(file)
        self.arrays, self.values, self.sound = {}, {}, set()
        # The data files read and held to their length and digest, the most lately read last, under
        # DATA_HELD bytes (the last read is kept whatever its size); and each data file's state:
        # True once it was so held, False where it cannot be (said once).
        self.held, self.held_bytes, self.state = {}, 0, {}
        # Each array whose rows were read one at a time: (readable, a value over 1).
        self.rows_said = {}
        self.broken = set()  # arrays the index declares and that cannot be read on: said once, where they are declared
        self.resources = {}  # each sound entry of `resources`: {byte_length, sha256}, the length a whole number
        self.data = package.json_file(file, C.JSON_LIMIT)
        report = package.report
        if not isinstance(self.data, dict):
            if not package.unread(file):
                report.add("index.field", f"{file} is not a JSON object.", file)
            self.data = None
            return
        want = C.SOURCE_ARRAYS_FORMAT if level == "source" else C.REPLAY_FORMAT
        if self.data.get("format") != want:
            report.add("index.format", f"{file} gives the format {self.data.get('format')!r}: a {level} package's index is {want}.{named_format(self.data.get('format'))}", file, "format")
            self.data = None
            return
        check_version(report, self.data, file)
        if self.data.get("run_id") != run_id:
            report.add("view.run", f"{file} gives the run {self.data.get('run_id')!r}; the manifest names it for {run_id!r}.", file, "run_id")
        if level == "play" and not C.safe_path(self.data.get("view")):
            report.add("index.field", f"{file}: view is not a path to the run's view.", file, "view")
        elif level == "play" and view is not None and C.join(self.base, self.data["view"]) != view:
            report.add("index.field", f"{file}: view names {C.join(self.base, self.data['view'])}, and the run's view is {view}.", file, "view")
        arrays, resources = self.data.get("arrays"), self.data.get("resources")
        if not isinstance(arrays, dict) or not isinstance(resources, dict):
            report.add("index.field", f"{file}: arrays and resources are objects, keyed by array id and by path.", file)
            self.data = None
            return
        # Every entry of `resources`, named by a chunk or not: a path inside the package, a whole length, a digest.
        for name, entry in resources.items():
            if not C.safe_path(name):
                report.add("path.form", f"{file}: the resource {name!r} is not a path inside the package.", file, f"resources.{name}")
            elif not (isinstance(entry, dict) and C.count(entry.get("byte_length")) and isinstance(entry.get("sha256"), str) and re.fullmatch(C.SHA256_PATTERN, entry["sha256"])):
                report.add("resource.entry", f"{file}: the resource {name} does not give a whole length (byte_length) and a SHA-256.", file, f"resources.{name}")
            else:
                self.resources[name] = {"byte_length": int(entry["byte_length"]), "sha256": entry["sha256"]}
        # The arrays whose descriptor gives bricks, whatever it gives: they need array_bricks@1.
        self.bricked = sum(1 for d in arrays.values() if isinstance(d, dict) and "bricks" in d)
        for key, descriptor in arrays.items():
            held = self.descriptor(key, descriptor)
            if held is not None:
                self.arrays[key] = held
            else:
                self.broken.add(key)
        self.shared_bytes()

    def shared_bytes(self):
        """No chunk shares bytes of a data file with another, of its array or of another (F3 of the
        search, agreed by the lead on 10 December 2026: neither the recorder nor the packager ever
        writes two chunks over one byte, and chunks over the same bytes declared 8.4 GB from 2.3 MB
        on disk): from the descriptors, before any byte is read, every chunk whose bytes overlap
        another's is chunk.bounds, and its array is not read on. Every such chunk is said, both of
        each pair (the one that begins before the furthest end so far, and the one that holds it),
        so no order of the arrays decides which (A2 of the bounds round's search). A play chunk's
        bytes are its span as the locator reads them, whatever else it gives (B1); two chunks that
        name one member of a .npz are over the same bytes, and are chunk.bounds too (B2). A chunk
        of no bytes shares none."""
        spans, members, shares = [], {}, {}  # shares: (array, chunk) -> what is said of it
        for key, held in self.arrays.items():
            for k, chunk in enumerate(held["chunks"]):
                where = chunk.get("source") if self.level == "source" else chunk
                member = isinstance(where, dict) and self.level == "source"
                member = member and where.get("kind") == "npz_member"
                if member and is_text(where.get("resource")) and is_text(where.get("member")):
                    members.setdefault((where["resource"], where["member"]), []).append((key, k))
                    continue
                raw = isinstance(where, dict)
                raw = raw and (self.level == "play" or where.get("kind") == "raw")
                if not (raw and isinstance(where.get("resource"), str)):
                    continue
                offset, length = where.get("byte_offset"), where.get("byte_length")
                if C.count(offset) and C.count(length) and length > 0:
                    end = int(offset) + int(length)
                    spans.append((where["resource"], int(offset), end, key, k))
        spans.sort(key=lambda span: span[:3])
        reach = {}  # resource -> (the furthest end so far, the chunk that holds it, its start)
        for resource, start, end, key, k in spans:
            furthest, holder, began = reach.get(resource, (0, None, 0))
            if start < furthest:
                said = f"shares bytes of {resource} with another chunk (from byte {start:,})"
                shares.setdefault((key, k), said)
                said = f"shares bytes of {resource} with another chunk (from byte {began:,})"
                shares.setdefault(holder, said)
            if end > furthest:
                reach[resource] = (end, (key, k), start)
        for (resource, name), named in members.items():
            for at in named if len(named) > 1 else ():
                said = f"names the member {name!r} of {resource}, as another chunk does"
                shares.setdefault(at, said)
        report = self.package.report
        for key, held in list(self.arrays.items()):
            said = [(k, shares[key, k]) for k in range(len(held["chunks"])) if (key, k) in shares]
            for k, words in said:
                at = f"arrays.{key}.chunks[{k}]"
                words = f"{self.file}: chunk {k} of {key!r} {words}."
                report.add("chunk.bounds", words, self.file, at)
            if said:
                self.arrays.pop(key)
                self.sound.discard(key)
                self.broken.add(key)

    def descriptor(self, key, d):
        """An array's descriptor held to the contract: the descriptor with its whole numbers as integers, or None where it
        cannot be read on (the problem is said)."""
        report, file, field = self.package.report, self.file, f"arrays.{key}"
        # An array's id is at most C.ID_LIMIT characters, of any words (D1 of the lead's review of
        # the combined head, 11 December 2026: an id of a megabyte was written into the place and
        # the sentence of each problem said of its 4,000 chunks, maps or shared bytes, and both
        # validators ran out of memory). Past it the array is refused once, its id not written,
        # before any loop over its chunks, maps or bytes.
        if isinstance(key, str) and len(key) > C.ID_LIMIT:
            said = f"an array's id is {len(key):,} characters long: an id has at most {C.ID_LIMIT}"
            report.add("array.descriptor", f"{file}: {said}.", file, "arrays")
            return None
        ok = isinstance(d, dict) and d.get("array_id") == key and isinstance(d.get("dtype"), str) and d["dtype"] in C.DTYPES and d.get("byte_order") == C.BYTE_ORDER and d.get("order") == C.ARRAY_ORDER
        shape, axes = (d.get("shape"), d.get("axes")) if isinstance(d, dict) else (None, None)
        ok = ok and isinstance(shape, list) and shape and all(C.count(n) for n in shape)
        ok = ok and isinstance(axes, list) and len(axes) == len(shape) and all(is_text(axis) for axis in axes) and len(set(axes)) == len(axes)
        ok = ok and isinstance(d.get("index_maps", {}), dict) and isinstance(d.get("chunks"), list) and all(isinstance(chunk, dict) for chunk in d["chunks"])
        if not ok:
            report.add("array.descriptor", f"{file}: the array {key!r} does not give its own id, a known dtype, little-endian C order, a shape and as many named axes, with its chunks.", file, field)
            return None
        if len(shape) > C.AXES_LIMIT:
            # F2 of the search: held before any product of the shape is taken (row_bytes, bricks).
            said = f"{file}: the array {key!r} has {len(shape)} axes: an array has at most"
            report.add("array.descriptor", f"{said} {C.AXES_LIMIT}.", file, f"{field}.shape")
            return None
        shape = [int(n) for n in shape]
        # Bricks are a field's on a grid (revision 2.0, step 6), cut by the packager: an array of a
        # source package that gives them, or one whose axes are not a grid's, is said once, here,
        # and not read on; one that may give them is held to their layout (bricked).
        if "bricks" in d or any("brick" in chunk for chunk in d["chunks"]):
            layout = bricked_shape(axes, shape)
            if self.level == "source" or layout is None:
                said = BRICKS_AT_SOURCE if self.level == "source" else BRICKS_NOT_GRID
                report.add("chunk.brick", f"{file}: the array {key!r} {said}.", file, field)
                return None
            return self.brick_layout(key, d, shape, layout)
        sound, chunks = self.maps_sound(key, d, axes, shape), []
        rows, row = 0, C.row_bytes(d["dtype"], shape)
        for k, chunk in enumerate(d["chunks"]):
            at = f"{field}.chunks[{k}]"
            start, count = chunk.get("row_start"), chunk.get("row_count")
            if not (C.whole(start) and C.whole(count) and start == rows and count > 0):
                report.add("chunk.rows", f"{file}: chunk {k} of {key!r} starts at row {start!r} with {count!r} rows, where row {rows} comes next.", file, at)
                return None
            chunk = {**chunk, "row_start": int(start), "row_count": int(count)}
            rows += chunk["row_count"]
            locator = self.locator(key, chunk, at)
            if locator is None:
                sound = False
            else:
                if locator["kind"] == "raw" and locator["byte_length"] != chunk["row_count"] * row:
                    # A row past a data file is said so: a shape's product may have more digits
                    # than str() writes (F2 of the search, 10 December 2026: 300 axes of 2**53-1).
                    cap = C.RESOURCE_LIMIT
                    each = f"{row}" if row <= cap else f"more than {cap:,}"
                    said = f"is {locator['byte_length']:,} bytes for {chunk['row_count']:,} rows"
                    said = f"{file}: chunk {k} of {key!r} {said} of {each} bytes."
                    report.add("chunk.length", said, file, at)
                    sound = False
                if self.level == "play":
                    chunk.update(byte_offset=locator["byte_offset"], byte_length=locator["byte_length"])
                else:
                    chunk["source"] = locator
            chunks.append(chunk)
        if rows != shape[0]:
            report.add("chunk.rows", f"{file}: the chunks of {key!r} hold {rows:,} rows and its shape says {shape[0]:,}.", file, field)
            return None
        if sound:
            self.sound.add(key)
        return {**d, "shape": shape, "chunks": chunks}

    def maps_sound(self, key, d, axes, shape):
        """Whether an array's maps are the contract's (said where not): no map of an entity axis,
        and one id for each place along an axis it maps, each in words, no two the same."""
        report, file, field, sound = self.package.report, self.file, f"arrays.{key}", True
        # Each axis's first place, looked up once (F12 of the search of 10 December 2026: a list's
        # `in` and `index` for each map made many maps over many axes cost their product).
        places = {}
        for at, name in enumerate(axes):
            if isinstance(name, str):
                places.setdefault(name, at)
        for axis, ids in d.get("index_maps", {}).items():
            if axis == "entity":
                # Revision 2.0 removed the map of an entity axis (POPULATIONS.md, answer 12): a
                # track names its entities once. The array is not read on, as one whose map is
                # wrong is not.
                said = f"{file}: the array {key!r} {NO_ENTITY_MAP}."
                report.add("array.descriptor", said, file, f"{field}.index_maps.entity")
                sound = False
                continue
            if axis == "sample":
                # O29 (the lead, 10 December 2026): rule 14 maps a component axis and a curve's
                # points, and no other; a map of a sample axis is refused, where it was passed over.
                said = f"{file}: the array {key!r} {NO_SAMPLE_MAP}."
                report.add("array.descriptor", said, file, f"{field}.index_maps.sample")
                sound = False
                continue
            # One id for each place along the axis, each in words, no two the same.
            listed = isinstance(ids, list) and axis in places
            listed = listed and len(ids) == shape[places[axis]]
            listed = listed and all(is_text(item) for item in ids) and len(set(ids)) == len(ids)
            if not listed:
                said = f"maps its axis {axis!r} to a list that is not one id for each place"
                where = f"{field}.index_maps.{axis}"
                report.add("array.descriptor", f"{file}: the array {key!r} {said}.", file, where)
                sound = False
        return sound

    def brick_layout(self, key, d, shape, layout):
        """An array cut into bricks (array_bricks@1, revision 2.0, step 6), held to its layout as
        the reader's checkIndex holds it: its bricks and its chunks' rows, bricks and bytes
        (bricks_wrong: chunk.rows where a chunk's rows do not follow on as its run's, chunk.length
        where its bytes are not its rows times its brick's cells, chunk.brick for every other
        fault), one brick of one row at most C.BRICK_LIMIT bytes (chunk.brick), its maps as any
        array's, and each chunk's place in its data file. Returns the descriptor, with its layout
        under "bricked", or None where it cannot be read on (said)."""
        report, file, field = self.package.report, self.file, f"arrays.{key}"
        sound = self.maps_sound(key, d, d["axes"], shape)
        cell = C.DTYPES[d["dtype"]][1] * layout["per"]
        wrong = bricks_wrong(layout["rows"], layout["grid"], d.get("bricks"), cell, d["chunks"])
        if wrong is not None:
            code = {"rows": "chunk.rows", "bytes": "chunk.length"}.get(wrong[0], "chunk.brick")
            said = f"{file}: the array {key!r} is cut into bricks, and {wrong[1]}."
            report.add(code, said, file, field)
            return None
        bricks = [int(n) for n in d["bricks"]]
        if math.prod(bricks) * cell > C.BRICK_LIMIT:
            said = f"is cut into bricks of {bricks} cells of {cell} bytes, over"
            said += f" {C.BRICK_LIMIT:,} bytes a brick"
            report.add("chunk.brick", f"{file}: the array {key!r} {said}.", file, f"{field}.bricks")
            return None
        chunks = []
        for k, chunk in enumerate(d["chunks"]):
            at = f"{field}.chunks[{k}]"
            place = {"row_start": int(chunk["row_start"]), "row_count": int(chunk["row_count"])}
            chunk = {**chunk, **place, "brick": [int(n) for n in chunk["brick"]]}
            locator = self.locator(key, chunk, at)
            if locator is None:
                sound = False
            else:
                chunk.update(byte_offset=locator["byte_offset"], byte_length=locator["byte_length"])
            chunks.append(chunk)
        if sound:
            self.sound.add(key)
        return {**d, "shape": shape, "chunks": chunks, "bricks": bricks, "bricked": layout}

    def locator(self, key, chunk, at):
        """A chunk's place in a data file, as one form for both levels, its whole numbers as integers; None with the
        problem said."""
        report, file = self.package.report, self.file
        if self.level == "play":
            where = {"kind": "raw", "resource": chunk.get("resource"), "byte_offset": chunk.get("byte_offset"), "byte_length": chunk.get("byte_length")} if "source" not in chunk else None
        else:
            where = chunk.get("source") if isinstance(chunk.get("source"), dict) and "resource" not in chunk else None
        good = isinstance(where, dict) and isinstance(where.get("kind"), str) and where["kind"] in C.SOURCE_KINDS and isinstance(where.get("resource"), str)
        if good and where["kind"] == "raw":
            good = all(C.count(where.get(name)) for name in ("byte_offset", "byte_length"))
        if good and where["kind"] == "npz_member":
            good = self.level == "source" and is_text(where.get("member"))
        if not good:
            report.add("chunk.source", f"{file}: a chunk of {key!r} does not locate its bytes as a {self.level} package does.", file, at)
            return None
        if where["kind"] == "raw":
            where = {**where, "byte_offset": int(where["byte_offset"]), "byte_length": int(where["byte_length"])}
        if not C.safe_path(where["resource"]):
            report.add("path.form", f"{file}: {where['resource']!r} is not a path inside the package.", file, at)
            return None
        entry = self.resources.get(where["resource"])
        if entry is None:
            report.add("resource.entry", f"{file}: {where['resource']} is not in resources with its length and SHA-256.", file, f"resources.{where['resource']}")
            return None
        if where["kind"] == "raw" and where["byte_offset"] + where["byte_length"] > entry["byte_length"]:
            report.add("chunk.bounds", f"{file}: a chunk of {key!r} ends at byte {where['byte_offset'] + where['byte_length']:,} of {where['resource']}, which is {entry['byte_length']:,} bytes.", file, at)
            return None
        return where

    def read_resources(self):
        """Every data file `resources` lists, named by a chunk or not, held to its length and digest."""
        for name in self.resources:
            self.resource(name)

    def resource(self, name):
        """A data file's bytes, held to the length and the digest its index gives; None with the
        problem said (once). A stated length over the cap of a data file is not read; a file is read
        no further than its stated length. The files read are kept under DATA_HELD bytes, the most
        lately read kept whatever its size; one let go is read again, and held to its length and
        digest again, when it is next asked for (the scale round): what the check holds does not
        grow with the package."""
        if self.state.get(name) is False:
            return None
        raw = self.held.pop(name, None)
        if raw is not None:
            self.held[name] = raw  # the most lately used last
            return raw
        path = C.join(self.base, name)
        report, entry = self.package.report, self.resources[name]
        if entry["byte_length"] > C.RESOURCE_LIMIT:
            report.add("size.cap", f"{self.file} gives {path} the length {entry['byte_length']:,}, over this reader's cap of {C.RESOURCE_LIMIT:,} bytes for a data file: it is not read.", path, f"resources.{name}")
            self.state[name] = False
            return None
        # What the file to be read would put over DATA_HELD is let go first, the least lately
        # used first, so that a large file is never held beside the one it replaces.
        while self.held and self.held_bytes + entry["byte_length"] > DATA_HELD:
            self.held_bytes -= len(self.held.pop(next(iter(self.held))))
        raw = self.package.file_bytes(
            path, entry["byte_length"], field=f"resources.{name}", cap="resource.length",
            cap_words=f"the {entry['byte_length']:,} bytes {self.file} gives", keep=False,
        )
        if raw is not None and len(raw) != entry["byte_length"]:
            report.add("resource.length", f"{path} is {len(raw):,} bytes; {self.file} gives {entry['byte_length']:,}.", path, f"resources.{name}")
            raw = None
        if raw is not None and C.sha256(raw) != entry["sha256"]:
            report.add("resource.digest", f"{path} does not have the SHA-256 that {self.file} gives.", path, f"resources.{name}")
            raw = None
        if raw is None:
            self.state[name] = False
            return None
        self.state[name] = True
        self.held[name] = raw
        self.held_bytes += len(raw)
        while self.held_bytes > DATA_HELD and len(self.held) > 1:
            self.held_bytes -= len(self.held.pop(next(iter(self.held))))
        return raw

    def rows_of(self, key):
        """An array's rows one at a time (a field's arrays: the scale round), for an array whose
        chunks are all located (sound): a function of a row number giving that row's values as an
        array of its dtype, in C order over the row's cells and members, or None where a data file
        it needs cannot be read (said where it was first read). A chunk cut into bricks gives the
        row's part of each brick of its run (bricks_wrong holds their layout). An array of a source
        package's npz member is read whole once (read, which says what is wrong with it) and its
        rows are taken from that."""
        d = self.arrays[key]
        code, size = C.DTYPES[d["dtype"]]
        width = math.prod(d["shape"][1:])  # the numbers of one row
        located = [
            self.locator(key, chunk, f"arrays.{key}.chunks[{k}]")
            for k, chunk in enumerate(d["chunks"])
        ]
        if any(where["kind"] != "raw" for where in located):
            whole = self.read(key)
            return lambda row: None if whole is None else whole[row * width : (row + 1) * width]

        def part_of(where, at, length):
            raw = self.resource(where["resource"])
            if raw is None:
                return None
            out = array(code)
            out.frombytes(raw[where["byte_offset"] + at : where["byte_offset"] + at + length])
            if sys.byteorder != "little":
                out.byteswap()
            return out

        if "bricked" not in d:
            starts = [chunk["row_start"] for chunk in d["chunks"]]

            def row_of(row):
                k = bisect.bisect_right(starts, row) - 1
                at = (row - d["chunks"][k]["row_start"]) * width * size
                return part_of(located[k], at, width * size)

            return row_of
        layout, bricks = d["bricked"], d["bricks"]
        grid, per = layout["grid"], layout["per"]
        each = math.prod(C.brick_counts(grid, bricks))
        firsts = [d["chunks"][k]["row_start"] for k in range(0, len(d["chunks"]), each)]

        def bricked_row(row):
            run = bisect.bisect_right(firsts, row) - 1
            out = array(code, bytes(width * size))
            for k in range(run * each, (run + 1) * each):
                chunk = d["chunks"][k]
                extent = C.brick_extent(grid, bricks, chunk["brick"])
                low = [n * b for n, b in zip(chunk["brick"], bricks, strict=True)]
                count = math.prod(extent) * per
                part = part_of(located[k], (row - chunk["row_start"]) * count * size, count * size)
                if part is None:
                    return None
                # Each run of cells along the last axis lies whole in the brick and in the grid: one
                # slice, its place worked out directly (a grid is over z, y and x).
                line, n = extent[2] * per, 0
                for lz in range(extent[0]):
                    for ly in range(extent[1]):
                        first = (((low[0] + lz) * grid[1] + low[1] + ly) * grid[2] + low[2]) * per
                        out[first : first + line] = part[n : n + line]
                        n += line
            return out

        return bricked_row

    def read(self, key):
        """An array's values as one flat array in C order; None where they cannot be read (the problem is said)."""
        if key in self.values:
            return self.values[key]
        self.values[key] = None
        if key not in self.sound:
            return None
        d, report = self.arrays[key], self.package.report
        code, size = C.DTYPES[d["dtype"]]
        out, parts = array(code), []
        for k, chunk in enumerate(d["chunks"]):
            where = self.locator(key, chunk, f"arrays.{key}.chunks[{k}]")
            raw = self.resource(where["resource"])
            if raw is None:
                return None
            if where["kind"] == "raw":
                part = array(code)
                part.frombytes(raw[where["byte_offset"] : where["byte_offset"] + where["byte_length"]])
                if sys.byteorder != "little":
                    part.byteswap()
            else:
                try:
                    # From the bytes already held to their digest, and never more than the descriptor's own size:
                    # a zip can say little and hold much.
                    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                        info = archive.getinfo(f"{where['member']}.npy")
                        claim = chunk["row_count"] * C.row_bytes(d["dtype"], d["shape"]) + 65_536
                        body = member_bytes(archive, info, claim)
                    # Its type and shape held to the descriptor's before any value is made (B4
                    # of this round's search: 16 million elements of text were made first, 25 s).
                    member = read_npy(body, where["member"], values=False)
                    held = member.descr == C.NPY_DESCR[d["dtype"]]
                    if held and list(member.shape) == [chunk["row_count"], *d["shape"][1:]]:
                        member = read_npy(body, where["member"])
                # What a zip of untrusted bytes may raise beside these (B4 of the lead's review): an
                # encrypted member, a compression it does not read, a stream that ends or is bad.
                except UNREADABLE_ZIP as error:
                    report.add("npz.member", f"{self.file}: the member {where['member']!r} of {where['resource']} cannot be read ({str(error)[:120]}).", self.file, f"arrays.{key}")
                    return None
                if member.descr != C.NPY_DESCR[d["dtype"]] or list(member.shape) != [chunk["row_count"], *d["shape"][1:]]:
                    report.add("npz.member", f"{self.file}: the member {where['member']!r} of {where['resource']} is {member.descr} {list(member.shape)}, not {C.NPY_DESCR[d['dtype']]} {[chunk['row_count'], *d['shape'][1:]]}.", self.file, f"arrays.{key}")
                    return None
                part = array(code, member.values)
            parts.append(part)
        if "bricked" in d:
            # Its chunks are bricks: brought into C order over [rows, z, y, x, per], as every
            # other array's values are read.
            layout = d["bricked"]
            rows, grid, per = layout["rows"], layout["grid"], layout["per"]
            out = unbricked(rows, grid, d["bricks"], per, d["chunks"], parts)
        else:
            for part in parts:
                out.extend(part)
        if d["dtype"].startswith("float") and not all(map(math.isfinite, out)):
            report.add("value.finite", f"{self.file}: the array {key!r} holds a value that is not finite.", self.file, f"arrays.{key}")
            return None
        self.values[key] = out
        return out


# ---------------------------------------------------------------- a run's view


def norm_of(values):
    """The norm of some numbers, their squares added one by one in order, as the viewer's reader adds them. The built-in
    sum is not used: it compensates for rounding from Python 3.12 on, so it could differ from a plain sum in the last
    place, and with it the two validators at the very edge of a bound."""
    total = 0.0
    for value in values:
        total += float(value) * float(value)
    return math.sqrt(total)


def unit(report, values, n, file, field, what):
    """Whether `values` is n finite numbers of norm 1, within the bound for JSON."""
    if not (isinstance(values, list) and len(values) == n and all(C.number(v) for v in values)):
        report.add("view.field", f"{file}: {what} is not {n} numbers.", file, field)
        return False
    norm = norm_of(values)
    if abs(norm - 1.0) > C.UNIT_NORM_BOUND["json"]:
        report.add("unit.norm", f"{file}: {what} has the norm {norm!r}, further from 1 than {C.UNIT_NORM_BOUND['json']}.", file, field)
        return False
    return True


def rigid(report, value, file, field, what):
    """A static rigid transform: a position of three numbers and a unit quaternion."""
    if not (isinstance(value, dict) and isinstance(value.get("position"), list) and len(value["position"]) == 3 and all(C.number(v) for v in value["position"])):
        report.add("view.field", f"{file}: {what} does not give a position of three numbers.", file, field)
        return False
    return unit(report, value.get("orientation"), 4, file, f"{field}.orientation", f"the orientation of {what}")


def origin(report, value, file, field):
    if not (isinstance(value, dict) and value.get("kind") in C.ORIGINS):
        report.add("origin.kind", f"{file}: the origin at {field} is not one of {', '.join(C.ORIGINS)}.", file, field)


def outside(support, span, valid):
    """Whether a segment's support leaves the run's time `span` (start, end) or every one of its valid intervals; None
    where the run's time or its completion cannot be read, and nothing is said."""
    if span is None or valid is None:
        return False
    start, end = float(support["start_s"]), float(support["end_s"])
    inside_run = float(span[0]) <= start and end <= float(span[1])
    return not (inside_run and any(float(item["start_s"]) <= start and end <= float(item["end_s"]) for item in valid))


def check_streams(report, view, index, file, used, left_limits, span=None, valid=None):
    """The streams of a view: {stream id: {segment id: its times}}, with every problem of time said. `left_limits` is
    filled with the (stream, segment) whose last sample is a left limit, the state just before its time. `span` is the
    run's time (start, end) and `valid` its valid intervals, where they can be read: each segment lies inside both."""
    streams = {}
    for s, stream in enumerate(section(view, "streams")):
        at = f"streams[{s}]"
        if not (isinstance(stream, dict) and is_id(stream.get("stream_id")) and stream["stream_id"] not in streams and isinstance(stream.get("segments"), list) and stream["segments"]):
            report.add("stream.id", f"{file}: the stream at {at} has no id of its own, or no segments.", file, at)
            continue
        segments, last = {}, None
        streams[stream["stream_id"]] = segments
        for g, segment in enumerate(stream["segments"]):
            here = f"{at}.segments[{g}]"
            if not (isinstance(segment, dict) and is_id(segment.get("segment_id")) and segment["segment_id"] not in segments):
                report.add("stream.id", f"{file}: the segment at {here} has no id of its own in its stream.", file, here)
                continue
            name, support = segment["segment_id"], segment.get("support")
            segments[name] = None
            if not (isinstance(support, dict) and C.number(support.get("start_s")) and C.number(support.get("end_s")) and isinstance(support.get("end_inclusive"), bool)):
                report.add("view.field", f"{file}: the segment {name!r} gives no support of start_s, end_s and end_inclusive.", file, f"{here}.support")
                continue
            role = segment.get("terminal_sample_role")
            if role is not None and (role != "left_limit" or support["end_inclusive"]):
                report.add("segment.role", f"{file}: the segment {name!r} gives the terminal role {role!r} with end_inclusive {support['end_inclusive']}: a left-limit sample ends a segment that excludes its right end.", file, here)
            if outside(support, span, valid):
                report.add("segment.outside", f"{file}: the segment {name!r} runs from {float(support['start_s'])!r} to {float(support['end_s'])!r}, which is not inside the run's time and inside one of its valid intervals.", file, f"{here}.support")
            key = segment.get("time")
            d = index.arrays.get(key) if isinstance(key, str) else None
            if isinstance(key, str) and key in index.broken:
                continue
            if d is None or d["dtype"] != "float64" or len(d["shape"]) != 1 or d["shape"][0] < 1:
                report.add("segment.time", f"{file}: the segment {name!r} names the time array {key!r}, which is not a declared array of one axis of 64-bit numbers.", file, f"{here}.time")
                continue
            if key in used:
                report.add("array.shared", f"{file}: the array {key!r} is named by {used[key]} and by {here}.", file, f"{here}.time")
                continue
            used[key] = here
            if key not in index.sound:
                continue  # a chunk that cannot be located is said with the index
            # In time order with no overlap, as the supports state it, whether or not the times can be read.
            if last is not None and (support["start_s"] < last[0] or (support["start_s"] == last[0] and last[1])):
                report.add("segment.order", f"{file}: the segment {name!r} starts at {float(support['start_s'])!r}, before the segment ahead of it ends.", file, here)
            last = (support["end_s"], support["end_inclusive"])
            times = index.read(key)
            if times is None:
                continue
            # Chunk by chunk, in order, and no further than the first that breaks the contract (as the reader reads them):
            # its times increase, and from the last time the chunk before it states; its bounds are its first and last
            # times; the first chunk starts at the support's start and the last ends at its end. Times that break any of
            # it are not read on.
            if read_times(report, index, key, times, support, name, file, here):
                segments[name] = times
                if role == "left_limit":
                    left_limits.add((stream["stream_id"], name))
    return streams


def read_times(report, index, key, times, support, name, file, here):
    """A segment's times held to the contract chunk by chunk, saying the first thing wrong; whether nothing is."""
    chunks = index.arrays[key]["chunks"]
    for k, chunk in enumerate(chunks):
        part = times[chunk["row_start"] : chunk["row_start"] + chunk["row_count"]]
        before = chunks[k - 1].get("time_max_s") if k else None
        if any(not b > a for a, b in zip(part, part[1:], strict=False)) or (k and not (C.number(before) and part[0] > before)):
            report.add("time.increasing", f"{file}: the times of the segment {name!r} ({key}) are not strictly increasing.", file, f"{here}.time")
            return False
        for bound, theirs in (("time_min_s", part[0]), ("time_max_s", part[-1])):
            if not C.same_time(chunk.get(bound), theirs):
                report.add("chunk.time", f"{index.file}: chunk {k} of {key!r} gives {bound} as {chunk.get(bound)!r}, and its row's time is {theirs!r}.", index.file, f"arrays.{key}.chunks[{k}].{bound}")
                return False
        for edge, mine, theirs, at in (("start_s", support["start_s"], part[0], k == 0), ("end_s", support["end_s"], part[-1], k == len(chunks) - 1)):
            if at and not C.same_time(mine, theirs):
                report.add("segment.support", f"{file}: the segment {name!r} gives support.{edge} as {float(mine)!r}, and its time array {key!r} has {theirs!r} there: one boundary is one number.", file, f"{here}.support.{edge}")
                return False
    return True


def chunk_times(report, index, key, times, file):
    """A time-indexed array's chunks give the times of their first and last rows, as the same numbers. Returns whether
    every chunk does."""
    sound = True
    for k, chunk in enumerate(index.arrays[key]["chunks"]):
        first, last = times[chunk["row_start"]], times[chunk["row_start"] + chunk["row_count"] - 1]
        for name, theirs in (("time_min_s", first), ("time_max_s", last)):
            if not C.same_time(chunk.get(name), theirs):
                report.add("chunk.time", f"{index.file}: chunk {k} of {key!r} gives {name} as {chunk.get(name)!r}, and its row's time is {theirs!r}.", index.file, f"arrays.{key}.chunks[{k}].{name}")
                sound = False
    return sound


CATEGORY = r"0|[1-9][0-9]*"  # a category's number, written as a JSON object's key: whole, with no leading zero


def association(track):
    """Where a quantity's values lie: `entity` unless the track says another (a value that is not a word is `entity` here,
    and is said by the quantity's check)."""
    said = track.get("association", "entity")
    return said if isinstance(said, str) else "entity"


# Where a quantity's values lie (section 8.4), by its association: the axis after `sample` that its values and its mask
# run along, and, on the elements of a domain, how the track says where they lie: `by`, the field that names the domain
# itself (domain_id) or the track whose elements it shares (curve_track_id, a track of the kind `follows`). The
# capability each needs of its reader is the name table's (C.QUANTITY_ASSOCIATIONS). A kind of track that lies on a
# domain's elements says the same in its own entry of TRACKS, under `place`.
ON_ENTITIES = {"axis": "entity"}
PLACES = {
    "entity": ON_ENTITIES,
    "material_point": {"axis": "point", "by": "curve_track_id", "follows": "curve"},
    "face": {"axis": "face", "by": "domain_id"},
    "vertex": {"axis": "vertex", "by": "domain_id"},
}


def lies_on(track):
    """Where a track's values lie: its quantity's association, or its kind's place; its entities where neither says
    another (an association or a kind that is not known is said by its own check)."""
    kind = track.get("kind")
    if kind == "quantity":
        return PLACES.get(association(track), ON_ENTITIES)
    return TRACKS[kind].get("place", ON_ENTITIES) if isinstance(kind, str) and kind in TRACKS else ON_ENTITIES


def element_axis(track):
    """The axis after `sample` that a track's values and its mask run along: the points of a curve for a curve, its
    material frames and a quantity on its points; the track's entities for every other track."""
    return lies_on(track)["axis"]


# The axis of a quantity's members (quantity_members@1): last, after its entities or a domain's elements. The quantity
# lists its members once, so no array maps the axis, as an epoch lists a surface's faces and vertices.
MEMBER_AXIS = "member"
# Bytes of data files the tools' validator keeps between reads (the scale round): past it the least
# lately read are let go, and read again, and held to their length and digest again, where they are
# asked for again. The last one read is kept whatever its size (a source's data file, up to
# C.RESOURCE_LIMIT).
DATA_HELD = 256 << 20


def quantity_of(track):
    """A quantity track's `quantity` where it is an object; else an empty one (what is wrong is said by its check)."""
    quantity = track.get("quantity") if track.get("kind") == "quantity" else None
    return quantity if isinstance(quantity, dict) else {}


def listed_members(quantity):
    """The ids of a quantity object's members where it lists them as the contract does: a list of
    at least one object, each of a member_id of the id form, once in the list, and a label in
    words. None where it lists none, or lists them otherwise (said by the quantity's check). Their
    number is the length of the list read, never a number a package declares."""
    members = quantity.get("members") if isinstance(quantity, dict) else None
    if not (isinstance(members, list) and members and all(isinstance(member, dict) and is_id(member.get("member_id")) and is_text(member.get("label")) for member in members)):
        return None
    ids = [member["member_id"] for member in members]
    return ids if len(set(ids)) == len(ids) else None


def members_of(track):
    """The ids of a quantity track's members, where it lists them as the contract does."""
    return listed_members(quantity_of(track))


def wrong_members(quantity):
    """Whether a quantity object gives members it cannot have: a list that is not the contract's,
    or members of a vector or of a category (only a quantity of numbers has them)."""
    if not (isinstance(quantity, dict) and "members" in quantity):
        return False
    vector, category = "components" in quantity, quantity.get("role") == "categorical"
    return listed_members(quantity) is None or category or vector


def members_wrong(track):
    """Whether a quantity track gives members it cannot have (wrong_members). Its rows are not
    read: neither validator reads them on."""
    return wrong_members(quantity_of(track))


def axis_length(axis, track, ids):
    """The number of places a track's arrays have along an axis after `sample`, where the track says it: its entities
    (`ids`, as the track names them), a component axis's components, its quantity's members (where it lists them as the
    contract does). None where another holds it (a domain's elements, held with their epoch) or nothing says it."""
    if axis == "entity":
        return len(ids or [])
    if axis in C.COMPONENT_AXES:
        return len(C.COMPONENT_AXES[axis])
    if axis == MEMBER_AXIS:
        members = members_of(track)
        return None if members is None else len(members)
    return None


def quantity_sound(quantity):
    """Whether a quantity object is the contract's: its meaning and its unit in words and a role of
    the table; a category's names of its numbers; a vector's components and basis frame; a quantity
    of numbers' members where it lists them; and how it is signed where it says. Held by one code
    for a quantity track's object and a field's (FIELDS.md: "held by the same code"); what is wrong
    is said as quantity.field by the one that holds it."""
    good = isinstance(quantity, dict) and is_text(quantity.get("meaning")) and is_text(quantity.get("unit")) and quantity.get("role") in C.QUANTITY_ROLES
    if good and quantity["role"] == "categorical":
        names = quantity.get("categories")
        good = isinstance(names, dict) and names and all(re.fullmatch(CATEGORY, key) and is_text(value) for key, value in names.items())
    # A vector names its components, x, y and z, and the frame they are in (whether it is declared is held with the frames).
    good = good and ("components" not in quantity or (quantity["components"] == list(C.COMPONENT_AXES["xyz"]) and is_id(quantity.get("basis_frame_id")) and quantity["role"] != "categorical"))
    # A quantity of numbers may list its members, each an id once with a label in words; a vector or a category none.
    good = good and not wrong_members(quantity)
    # How a quantity of junctions is signed, where it says (that its entities are junctions is held with the relationships):
    # a sign has a meaning on numbers, each member of a quantity of members alike; none on a category, whose numbers are
    # names, nor on a vector, whose components say its direction in its basis frame already.
    good = good and ("directed" not in quantity or (quantity["directed"] in C.DIRECTIONS and quantity["role"] != "categorical" and "components" not in quantity))
    # A summary over a population (revision 2.0, step 5) is held with the view's populations and
    # tracks (quantity.summary: summary_problem).
    return bool(good)


# What a quantity object gives, in words: quantity.field's sentence of a field's quantity.
QUANTITY_WORDS = (
    f"gives its meaning and its unit in words, a role of {', '.join(C.QUANTITY_ROLES)}; a category"
    f" names each of its numbers, and a vector (not a category) its components"
    f" {list(C.COMPONENT_AXES['xyz'])} and its basis frame; a quantity of numbers its members,"
    " where it lists them, as a list of at least one, each a member_id once and a label in words;"
    f" and how it is signed, where it says, as one of {', '.join(C.DIRECTIONS)}, on a quantity of"
    " numbers (not a category or a vector)"
)


def check_quantity(report, track, at, file):
    said = track.get("association", "entity")
    placed = isinstance(said, str) and said in C.QUANTITY_ASSOCIATIONS
    good = quantity_sound(track.get("quantity")) and placed
    if not good:
        roles, places = ", ".join(C.QUANTITY_ROLES), " or ".join(C.QUANTITY_ASSOCIATIONS)
        said = f"gives its meaning and its unit in words, a role of {roles} and where it lies"
        said += f" ({places}); a category names each of its numbers, and a vector (not a category)"
        said += f" its components {list(C.COMPONENT_AXES['xyz'])} and its basis frame; a quantity"
        said += " of numbers its members, where it lists them, as a list of at least one, each a"
        said += " member_id once and a label in words; and how it is signed, where it says, as one"
        said += f" of {', '.join(C.DIRECTIONS)}, on a quantity of numbers (not a category or a"
        said += " vector)"
        words = f"{file}: the quantity of the track {track.get('track_id')!r} {said}."
        report.add("quantity.field", words, file, f"{at}.quantity")
    check_lies(report, track, at, file)


def check_lies(report, track, at, file):
    """A track on a domain's elements names the domain's one entity and where it lies (its domain, or the track whose
    elements it shares). A track on entities has nothing more to say here."""
    by = lies_on(track).get("by")
    ids = track.get("entity_ids")
    if by is not None and not (isinstance(ids, list) and len(ids) == 1 and is_id(track.get(by))):
        report.add("track.field", f"{file}: the {track.get('kind')} track {track.get('track_id')!r} on {elements_words(element_axis(track))} names their one entity and where they lie ({by}); it gives {ids!r} and {track.get(by)!r}.", file, at)


def check_curve(report, track, at, file):
    """A curve names its one entity, its domain, and what its material coordinate s is: a length along the curve as it
    was made (with a unit of length), a number from 0 to 1, or the point's place in its epoch."""
    material = track.get("material")
    check_lies(report, track, at, file)
    if not (isinstance(material, dict) and material.get("coordinate") in C.MATERIAL_COORDINATES and (material["coordinate"] != "reference_arc_length" or material.get("unit") in C.LENGTH_UNITS)):
        report.add("track.field", f"{file}: the curve track {track.get('track_id')!r} says what its material coordinate is ({', '.join(C.MATERIAL_COORDINATES)}), with a unit of {', '.join(C.LENGTH_UNITS)} for a reference arc length.", file, f"{at}.material")


def quantity_arrays(track):
    """What a quantity's value array is, and the policies it may use: a category is whole numbers and is never
    interpolated; a vector is three 64-bit numbers; a quantity of numbers that lists members has one more axis, last, of
    its members. Its values run along its entities or a domain's elements."""
    quantity = track.get("quantity") if isinstance(track.get("quantity"), dict) else {}
    base = element_axis(track)
    if quantity.get("role") == "categorical":
        return {"value": ((base,), ("uint8", "int32", "uint32"))}, {"value": ("hold", "sample_only")}
    if "components" in quantity:
        return {"value": ((base, "xyz"), ("float64",))}, {"value": ("linear", "hold", "sample_only")}
    if "members" in quantity:
        return {"value": ((base, MEMBER_AXIS), ("float64", "float32"))}, {"value": ("linear", "hold", "sample_only")}
    return {"value": ((base,), ("float64", "float32"))}, {"value": ("linear", "hold", "sample_only")}


def categories_of(track):
    """The numbers a categorical quantity names, where its categories are sound; else None."""
    quantity = track.get("quantity") if isinstance(track.get("quantity"), dict) else {}
    names = quantity.get("categories")
    if quantity.get("role") != "categorical" or not (isinstance(names, dict) and names and all(isinstance(key, str) and re.fullmatch(CATEGORY, key) for key in names)):
        return None
    return {int(key) for key in names}


def capability_of(track):
    """The capability a track needs of its reader: by its kind, and for a quantity by where it lies."""
    if track.get("kind") == "quantity":
        return C.QUANTITY_ASSOCIATIONS.get(association(track), C.TRACK_CAPABILITY["quantity"])
    return C.TRACK_CAPABILITY[track["kind"]]


def track_needs(track):
    """Every capability a track needs of its reader, decided by its declaration alone: its kind's (capability_of), and for
    a quantity each that a field of it needs wherever it gives the field, whatever it gives (the name table's
    quantity_field_capability: a reader of revision 1.6 would pass the field over)."""
    quantity = quantity_of(track)
    fields = C.QUANTITY_FIELD_CAPABILITY.items()
    needs = {capability_of(track)} | {need for key, need in fields if key in quantity}
    # A track that names a population needs its reader, whatever it names (revision 2.0, step 5).
    return needs | ({C.POPULATIONS_CAPABILITY} if "population_id" in track else set())


def pose_frames(track):
    """A pose track's frame_ids where they name one frame for each of its entities, each once; else None."""
    frames, ids = track.get("frame_ids"), track.get("entity_ids")
    good = isinstance(frames, list) and isinstance(ids, list) and frames and len(frames) == len(ids) and all(is_id(item) for item in frames) and len(set(frames)) == len(frames)
    return frames if good else None


def check_pose(report, track, at, file):
    """A pose gives the frame it is given in and the frame each of its entities drives, in the entities' order."""
    if not (is_id(track.get("parent_frame_id")) and pose_frames(track)):
        count = len(track["entity_ids"]) if isinstance(track.get("entity_ids"), list) else 0
        report.add("track.field", f"{file}: the pose track {track.get('track_id')!r} gives its parent frame (parent_frame_id) and the frame each of its {count} entities drives (frame_ids), each once and in the entities' order.", file, at)


def check_placed(report, track, at, file):
    """A position or a direction names the frame its values are expressed in (whether it is declared is held with the frames)."""
    if not is_id(track.get("frame_id")):
        report.add("track.field", f"{file}: the {track.get('kind')} track {track.get('track_id')!r} names no frame (frame_id) its values are expressed in.", file, f"{at}.frame_id")


def check_phase(report, track, at, file):
    if track.get("unit") != "rad" or track.get("unwrapped") is not True:
        report.add("track.field", f"{file}: a phase track is in rad and unwrapped; {track.get('track_id')!r} says unit {track.get('unit')!r}, unwrapped {track.get('unwrapped')!r}.", file, at)
    if not is_text(track.get("zero_definition")):
        report.add("track.field", f"{file}: the phase track {track.get('track_id')!r} does not say where its zero is.", file, f"{at}.zero_definition")
    words = track.get("direction_words")
    if words is not None and not (isinstance(words, dict) and all(is_text(words.get(key)) for key in ("positive", "negative", "seen_from"))):
        report.add("track.field", f"{file}: direction_words gives positive, negative and seen_from, each in words.", file, f"{at}.direction_words")


def field_roles(track, members):
    """The arrays of a field's track (FIELDS.md, "The samples: a track of kind field") and the
    policies its values may use: its values over the grid's z, y and x, float32 or float64, with
    a last axis of members where its field lists `members` (a list, or None); its mask over z, y
    and x where it gives one."""
    axes = (*C.GRID_AXES, MEMBER_AXIS) if members else C.GRID_AXES
    roles = {"value": (axes, ("float64", "float32"))}
    return roles, {"value": ("linear", "hold", "sample_only")}


def field_declared(view, track):
    """The field a field's track names, as the view declares it (the first with that id), or None.
    Whether it is sound is held with the fields."""
    named = track.get("field_id")
    for field in section(view, "fields"):
        if isinstance(field, dict) and isinstance(named, str) and field.get("field_id") == named:
            return field
    return None


def exchange_roles(members):
    """The arrays of an exchange (FIELDS.md, "An exchange between bodies and a field") and the
    policies each may use: `cell`, a cell's number for each body and slot, uint32; `amount`, what
    moved with it, float64 or float32, with a last axis of its field's members where the field
    lists `members` (a list, or None); both sample_only, since an amount over an interval is never
    interpolated. Its mask is over [sample, entity], one place for each body's row."""
    amount = ("entity", C.SLOT_AXIS, MEMBER_AXIS) if members else ("entity", C.SLOT_AXIS)
    roles = {"cell": (("entity", C.SLOT_AXIS), ("uint32",))}
    roles["amount"] = (amount, ("float64", "float32"))
    return roles, {"cell": ("sample_only",), "amount": ("sample_only",)}


def exchange_amount_wrong(track):
    """What is wrong with an exchange's own fields, in words, or None: its field by an id, and its
    amount {meaning, unit, positive}: its meaning and its unit in words, positive one of the two
    ways, always given. That the field is declared, and each entry, are held with the fields
    (check_on_exchanges)."""
    if not is_id(track.get("field_id")):
        return f"names no field by an id (field_id): it gives {track.get('field_id')!r}"
    amount = track.get("amount")
    good = isinstance(amount, dict) and set(amount) == set(C.EXCHANGE_AMOUNT_KEYS)
    good = good and is_text(amount["meaning"]) and is_text(amount["unit"])
    if not (good and amount["positive"] in C.EXCHANGE_POSITIVE):
        ways = " or ".join(C.EXCHANGE_POSITIVE)
        said = "gives no amount {meaning, unit, positive}: its meaning and its unit in words,"
        return f"{said} positive {ways}"
    return None


def check_exchange_track(report, track, at, file):
    """An exchange's own fields (exchange_amount_wrong), said as field.exchange."""
    wrong = exchange_amount_wrong(track)
    if wrong:
        words = f"{file}: the exchange track {track.get('track_id')!r} {wrong}."
        report.add("field.exchange", words, file, at)


def check_field_track(report, track, at, file):
    """A field's track names its field by an id (field_id). That the field is declared, that its
    one entity is the field's medium, and that each entry fits a grid epoch of it, are held with
    the fields (check_on_fields)."""
    if not is_id(track.get("field_id")):
        said = f"names no field by an id (field_id): it gives {track.get('field_id')!r}"
        words = f"{file}: the field track {track.get('track_id')!r} {said}."
        report.add("track.field", words, file, at)


# What each kind of track holds: its arrays (name -> the axes after `sample`, the dtypes it may have) and the policies
# each may use under the same name in the track's `interpolation`, as a function of the track; the check of its own
# fields; and, where it has one, the array of unit rows held to the contract's bound on their norm, with whether a
# masked row of it is exempt (a direction may be left undefined where it is masked; a quaternion is a unit quaternion
# wherever it is stored). 32-bit coordinates are not read yet: they need a stated error budget (section 7.2).
TRACKS = {
    "phase": {"arrays": lambda track: ({"value": (("entity",), ("float64",))}, {"value": ("phase_linear", "hold", "sample_only")}), "check": check_phase},
    "quantity": {"arrays": quantity_arrays, "check": check_quantity},
    "rigid_pose": {
        "arrays": lambda track: ({"position": (("entity", "xyz"), ("float64",)), "orientation": (("entity", "xyzw"), ("float64",))}, {"position": ("linear", "hold", "sample_only"), "orientation": ("slerp", "hold", "sample_only")}),
        "check": check_pose,
        "unit": ("orientation", False),
    },
    "position": {"arrays": lambda track: ({"value": (("entity", "xyz"), ("float64",))}, {"value": ("linear", "hold", "sample_only")}), "check": check_placed},
    "direction": {"arrays": lambda track: ({"value": (("entity", "xyz"), ("float64",))}, {"value": ("slerp", "hold", "sample_only")}), "check": check_placed, "unit": ("value", True)},
    # A curve's centerline, one place for each of its epoch's points. Its material coordinates are a static array of
    # their own (arrays.material), held with the curve's epochs (CurveDomain), not here.
    "curve": {"arrays": lambda track: ({"points": (("point", "xyz"), ("float64",))}, {"points": ("linear", "hold", "sample_only")}), "check": check_curve, "place": {"axis": "point", "by": "domain_id"}},
    "material_frames": {"arrays": lambda track: ({"orientation": (("point", "xyzw"), ("float64",))}, {"orientation": ("slerp", "hold", "sample_only")}), "check": check_lies, "unit": ("orientation", False), "place": {"axis": "point", "by": "curve_track_id", "follows": "curve"}},
    # A surface's vertices where it moves: three numbers for each of its epoch's vertices, in the frame of its domain, in
    # the epoch each entry names (what joins them is the epoch's own).
    "surface": {"arrays": lambda track: ({"vertices": (("vertex", "xyz"), ("float64",))}, {"vertices": ("linear", "hold", "sample_only")}), "check": check_lies, "place": {"axis": "vertex", "by": "domain_id"}},
    # A field's samples on a grid (revision 2.0, step 6): values over the grid's z, y and x, and
    # its members last where its field lists them, held to the grid once the fields are read.
    "field": {"arrays": lambda track: field_roles(track, None), "check": check_field_track},
    # An exchange between bodies and a field (revision 2.0, step 6): cells and amounts over its
    # bodies and its slots, held to the field's grid once the fields are read.
    "exchange": {"arrays": lambda track: exchange_roles(None), "check": check_exchange_track},
}
INTERPOLATED = ("linear", "slerp", "phase_linear")


def check_unit_rows(report, values, mask, count, width, key, name, ids, file, where):
    """Every unit row of an array (one for each sample and entity) has norm 1 within the bound for 64-bit numbers; a
    row the mask marks missing is passed over where `mask` is given. Said once, at the first row that is not."""
    if count == 0:
        return True
    bound = C.UNIT_NORM_BOUND["float64"]
    for row in range(len(values) // (count * width)):
        for place in range(count):
            if mask is not None and mask[row * count + place] == 0:
                continue
            start = (row * count + place) * width
            norm = norm_of(values[start : start + width])
            if abs(norm - 1.0) > bound:
                report.add("unit.norm", f"{file}: the array {key!r} of the track {name!r} holds at row {row} for {ids[place]!r} a {'quaternion' if width == 4 else 'direction'} of norm {norm!r}, further from 1 than {bound}.", file, where)
                return False
    return True


def population_track_wrong(track, populations):
    """What is wrong with a track that names a population (POPULATIONS.md, "A track of a
    population"), in words, or None: it gives no entity_ids beside it; it names a population the
    view declares; its kind is one a population's track may be (a quantity on its entities); and a
    pose gives the frame its poses are in and no frames (rule 18's one exception, answer 9).
    Whether each entry names an epoch of the population and fits it is held once the population is
    read (PopulationDomain.check_entry)."""
    named, kind = track.get("population_id"), track.get("kind")
    if "entity_ids" in track:
        return "gives both entity_ids and population_id: exactly one"
    if not (isinstance(named, str) and named in populations):
        return f"names the population {named!r}, which the view does not declare"
    elsewhere = kind == "quantity" and track.get("association", "entity") != "entity"
    if kind not in C.POPULATION_TRACKS or elsewhere:
        kinds = ", ".join(C.POPULATION_TRACKS)
        what = " that does not lie on its entities" if kind == "quantity" else ""
        said = f"is a {kind} track{what}: a population's track is one of {kinds}"
        return f"{said}, a quantity on its entities"
    framed = is_id(track.get("parent_frame_id")) and "frame_ids" not in track
    if kind == "rigid_pose" and not framed:
        said = "is a pose of a population: it gives the frame its poses are in (parent_frame_id)"
        return f"{said} and no frame_ids, since it drives no frame"
    return None


def check_tracks(
    report, view, index, streams, entities, file, used, required, left_limits, ranged, members=None,
    grids=None, exchanges=None,
):
    """The tracks of a view. Returns (tracks, sampled, points): every track with an id of its own; each sound entry of a
    track whose rows can be read, for the check of lifetimes once the entities are read; and each entry of a track on a
    domain's elements, for the check of its epoch and its elements once the domains are read
    (check_on_domains). `members` gains each entry of a track of a population (revision 2.0, step
    5), for the check of its epoch and its rows once the populations are read
    (check_on_populations). `grids` gains each entry of a field's track (revision 2.0, step 6),
    for the check of its grid epoch, its rows and its levels once the fields are read
    (check_on_fields); `exchanges` each entry of an exchange, for the check of its grid epoch
    (and its population's epoch) and its rows once the fields are read (check_on_exchanges)."""
    # `ranged` gains each array a track names where a scale is read from it (gives_range); its
    # chunks' least and most are held where its rows are read (check_range).
    tracks, sampled, points = {}, [], []
    members = [] if members is None else members
    grids = [] if grids is None else grids
    exchanges = [] if exchanges is None else exchanges
    populations = declared_populations(view)
    for t, track in enumerate(section(view, "tracks")):
        at = f"tracks[{t}]"
        if not (isinstance(track, dict) and is_id(track.get("track_id")) and track["track_id"] not in tracks):
            report.add("track.id", f"{file}: the track at {at} has no id of its own.", file, at)
            continue
        name, kind = track["track_id"], track.get("kind")
        tracks[name] = track
        if kind not in C.TRACK_KINDS or kind not in TRACKS:
            reason = "is not a kind of this contract" if kind not in C.TRACK_KINDS else "is a kind this reader does not read yet"
            report.add("track.kind", f"{file}: the track {name!r} is of the kind {kind!r}, which {reason}.", file, f"{at}.kind")
            continue
        for need in sorted(track_needs(track) - required):
            report.add("capability.undeclared", f"{file}: the track {name!r} needs {need}, which the run does not require.", file, f"{at}.kind")
        base = element_axis(track)
        listed = not members_wrong(track)  # a track whose members cannot be had has no rows read
        origin(report, track.get("origin"), file, f"{at}.origin")
        ids = track.get("entity_ids")
        # A track of a population: its members lie on its entity axis, as many as its epoch has.
        populated = "population_id" in track
        if populated:
            wrong = population_track_wrong(track, populations)
            if wrong:
                report.add("population.track", f"{file}: the track {name!r} {wrong}.", file, at)
                continue  # not read on: one fault, one code
            ids = None
        elif not (
            isinstance(ids, list)
            and ids
            and all(isinstance(item, str) and item in entities for item in ids)
            and len(set(ids)) == len(ids)
        ):
            said = f"{file}: the track {name!r} does not name declared entities, each once."
            report.add("track.entity", said, file, f"{at}.entity_ids")
            ids = None
        if not (populated and kind == "rigid_pose"):  # a population's pose: population_track_wrong
            TRACKS[kind]["check"](report, track, at, file)
        if not isinstance(track.get("segments"), list):
            report.add("track.field", f"{file}: the track {name!r} gives no list of entries (segments), one for each segment of its stream it has data in.", file, f"{at}.segments")
        segments = streams.get(track["stream_id"]) if isinstance(track.get("stream_id"), str) else None
        if segments is None:
            report.add("track.stream", f"{file}: the track {name!r} is on the stream {track.get('stream_id')!r}, which is not declared.", file, f"{at}.stream_id")
            continue
        seen = set()
        for g, entry in enumerate(track.get("segments") if isinstance(track.get("segments"), list) else []):
            here = f"{at}.segments[{g}]"
            segment = entry.get("segment_id") if isinstance(entry, dict) else None
            if not isinstance(segment, str) or segment not in segments or segment in seen:
                report.add("track.segment", f"{file}: the track {name!r} gives an entry for the segment {segment!r}, which its stream does not have, or has already.", file, here)
                continue
            seen.add(segment)
            if "support" in entry or (isinstance(entry.get("arrays"), dict) and "time" in entry["arrays"]):
                report.add("track.field", f"{file}: the track {name!r} gives a support or a time array of its own for {segment!r}: the stream's segment states both, once.", file, here)
            times = segments[segment]
            policy = entry.get("interpolation") if isinstance(entry.get("interpolation"), dict) else {}
            arrays = entry.get("arrays") if isinstance(entry.get("arrays"), dict) else {}
            roles, policies = TRACKS[kind]["arrays"](track)
            if kind == "field":
                # Its members are its field's, where the field lists them; its mask is over the
                # grid's axes (revision 2.0, step 6).
                declared = field_declared(view, track)
                quantity = declared.get("quantity") if isinstance(declared, dict) else None
                roles, policies = field_roles(track, listed_members(quantity))
                if "validity" in arrays:
                    roles = {**roles, "validity": (C.GRID_AXES, ("uint8",))}
            elif kind == "exchange":
                # Its amounts carry the field's members last, where the field lists them; its
                # cells none (revision 2.0, step 6). Its mask is over its bodies' rows.
                declared = field_declared(view, track)
                quantity = declared.get("quantity") if isinstance(declared, dict) else None
                roles, policies = exchange_roles(listed_members(quantity))
                if "validity" in arrays:
                    roles = {**roles, "validity": ((base,), ("uint8",))}
            elif "validity" in arrays:
                roles = {**roles, "validity": ((base,), ("uint8",))}  # a validity mask: one value for each sampled element, 0 or 1
            fitted = {}  # role -> the array, for each array that fits the track
            for role, (axes, dtypes) in roles.items():
                key = arrays.get(role)
                d = index.arrays.get(key) if isinstance(key, str) else None
                where = f"{here}.arrays.{role}"
                if isinstance(key, str) and key in index.broken:
                    continue
                if d is None:
                    report.add("track.array", f"{file}: the track {name!r} names the array {key!r} as its {role} in {segment!r}, which is not declared.", file, where)
                    continue
                if gives_range(track, role):
                    ranged.add(key)  # named where a scale is read from it, whether or not it fits
                if key in used:
                    report.add("array.shared", f"{file}: the array {key!r} is named by {used[key]} and by {where}.", file, where)
                    continue
                used[key] = where
                # The number of a domain's elements is its epoch's, held with the epochs
                # (check_on_domains), and so is a population's members' (check_on_populations):
                # None here.
                rows = len(times) if times is not None else d["shape"][0]
                want = [rows] + [axis_length(axis, track, ids) for axis in axes]
                if populated:
                    want[1 + list(axes).index("entity")] = None
                fits = d["dtype"] in dtypes and d["axes"] == ["sample", *axes] and all(w is None or w == n for w, n in zip(want, d["shape"], strict=True))
                # A component axis lists its components by name, in the contract's order: x, y, z (and w); an element axis
                # lists the ids of its elements where the arrays list them (a curve's points), and is not mapped where its
                # epoch lists them; a member axis is not mapped, as its quantity lists its members.
                fits = fits and all(d.get("index_maps", {}).get(axis) == list(C.COMPONENT_AXES[axis]) for axis in axes if axis in C.COMPONENT_AXES)
                fits = fits and all(isinstance(d.get("index_maps", {}).get(axis), list) if ELEMENT_AXES[axis][1]["ids"] is None else axis not in d.get("index_maps", {}) for axis in axes if axis in ELEMENT_AXES)
                fits = fits and all(axis not in d.get("index_maps", {}) for axis in axes if axis == MEMBER_AXIS)
                gridded = [axis for axis in axes if axis in C.GRID_AXES]
                fits = fits and all(axis not in d.get("index_maps", {}) for axis in gridded)
                fits = fits and C.SLOT_AXIS not in d.get("index_maps", {})
                if not fits:
                    named = "".join(f", its {axis} axis mapped to {list(C.COMPONENT_AXES[axis])}" for axis in axes if axis in C.COMPONENT_AXES)
                    named += "".join(f", its {axis} axis mapped to the ids of {elements_words(axis)}" if ELEMENT_AXES[axis][1]["ids"] is None else f", its {axis} axis not mapped (its epoch lists their ids)" for axis in axes if axis in ELEMENT_AXES)
                    named += f", its {MEMBER_AXIS} axis not mapped (its quantity lists its members)" if MEMBER_AXIS in axes else ""
                    wide = " 32-bit coordinates are not read yet: they need a stated error budget." if d["dtype"] == "float32" and "float32" not in dtypes else ""
                    report.add("track.array", f"{file}: the array {key!r} is {d['dtype']} {d['axes']} {d['shape']}; the {role} of the {kind} track {name!r} in {segment!r} is {' or '.join(dtypes)} ['sample', {', '.join(map(repr, axes))}] with {want[0]} samples{named}.{wide}", file, where)
                    continue
                fitted[role] = key
                # No row of an entry is read until its counts are held against its epoch (D490):
                # on a domain's elements by check_on_domains (check_domain_entry_rows), of a
                # population by check_on_populations, of a field by check_on_fields.
                if base == "entity" and not populated and kind not in ("field", "exchange"):
                    values = index.read(key)
                    if role == "validity" and values is not None and any(value > 1 for value in values):
                        report.add("mask.values", f"{file}: the mask {key!r} of the track {name!r} holds a value other than 0 and 1.", file, where)
                    if times is not None and values is not None:
                        chunk_times(report, index, key, times, file)
            # One policy for each array of the track, under the array's name: `value`, or a pose's `position` and `orientation`.
            wrong = next(((role, allowed) for role, allowed in policies.items() if policy.get(role) not in allowed), None)
            ruled = wrong is None
            if wrong:
                report.add("track.interpolation", f"{file}: the {kind} track {name!r} gives the interpolation {policy.get(wrong[0])!r} for its {wrong[0]} in {segment!r}; it may use {', '.join(wrong[1])}.", file, f"{here}.interpolation")
            elif any(policy.get(role) in INTERPOLATED for role in policies) and not (C.number(policy.get("max_gap_s")) and policy["max_gap_s"] > 0 and is_text(policy.get("basis"))):
                report.add("track.interpolation", f"{file}: the track {name!r} interpolates in {segment!r} and gives no largest gap (max_gap_s) with its basis.", file, f"{here}.interpolation")
                ruled = False
            if kind == "exchange":
                # An entry of an exchange: held against its grid epoch (and a population's
                # against its population's epoch), and its rows read, once the fields are read
                # (check_on_exchanges).
                left = (track.get("stream_id"), segment) in left_limits
                item = {"track": name, "segment": segment, "entry": entry, "fitted": fitted}
                item |= {"complete": len(fitted) == len(roles), "at": here, "times": times}
                item |= {"ruled": ruled and listed, "left_limit": left, "population": populated}
                item["sound"] = populated or ids is not None  # its entities held (B1, the review)
                exchanges.append(item)
                continue
            if kind == "field":
                # An entry of a field's track: held against its grid epoch, its rows read and its
                # levels held once the fields are read (check_on_fields). Levels are the
                # packager's: a source package gives none.
                if "levels" in entry and index.level == "source":
                    said = f"gives levels in {segment!r}: they are the packager's, at the play"
                    said += " level, and a source package gives none"
                    words = f"{file}: the field track {name!r} {said}."
                    report.add("field.level", words, file, f"{here}.levels")
                left = (track.get("stream_id"), segment) in left_limits
                item = {"track": name, "segment": segment, "entry": entry, "fitted": fitted}
                item |= {"complete": len(fitted) == len(roles), "at": here, "times": times}
                item |= {"ruled": ruled and listed, "left_limit": left, "sound": ids is not None}
                grids.append(item)
                continue
            if populated:
                # An entry of a population's track: held against its epoch, and its rows read, once
                # the populations are read (check_on_populations).
                left = (track.get("stream_id"), segment) in left_limits
                item = {"track": name, "segment": segment, "entry": entry, "fitted": fitted}
                item |= {"complete": len(fitted) == len(roles), "at": here}
                item |= {"ruled": ruled and listed, "times": times, "left_limit": left}
                members.append(item)
                continue
            if base != "entity":
                # Domain-track entries are read only after check_on_domains confirms their epoch and element counts match
                # (matching the reader's validator: no row of an entry whose count differs from its epoch's is read).
                points.append({"track": name, "segment": segment, "entry": entry, "fitted": fitted, "roles": roles, "ids": ids, "complete": len(fitted) == len(roles), "at": here, "ruled": ruled and listed, "times": times, "sound": ids is not None})
                continue
            # The rows of a sound entry on entities: its unit rows, its categories, and (once the entities are read) the
            # lifetimes of its entities.
            if not (ruled and listed and ids is not None and times is not None and len(fitted) == len(roles)):
                continue
            rows = {role: index.read(key) for role, key in fitted.items()}
            if any(values is None for values in rows.values()) or any(value > 1 for value in rows.get("validity", ())):
                continue  # what cannot be read, or a mask that is not 0 and 1, is said once above
            first = index.arrays[fitted[next(iter(roles))]]
            places = first["shape"][1]
            names = ids  # the track's own entities, in order (revision 2.0 maps no entity axis)
            mask = rows.get("validity")
            if TRACKS[kind].get("unit"):
                role, exempt = TRACKS[kind]["unit"]
                width = len(C.COMPONENT_AXES[roles[role][0][1]])
                if not check_unit_rows(report, rows[role], mask if exempt else None, places, width, fitted[role], name, names, file, f"{here}.arrays.{role}") and not exempt:
                    continue  # an array that is not unit quaternions is not read on, as the reader does not
            known = categories_of(track) if kind == "quantity" else None
            if known is not None:
                stray = next((value for n, value in enumerate(rows["value"]) if (mask is None or mask[n]) and value not in known), None)
                if stray is not None:
                    report.add("quantity.category", f"{file}: the categorical array {fitted['value']!r} of the track {name!r} stores {stray!r}, which its categories ({sorted(known)}) do not name.", file, f"{here}.arrays.value")
            # Each chunk's least and most, where a scale is read from the values (step 4); on a
            # domain's elements in check_domain_entry_rows, once the entry is held sound.
            if gives_range(track, "value"):
                check_range(report, index, fitted["value"], rows["value"], mask)
            sampled.append({"track": name, "at": here, "ids": ids, "times": times, "left_limit": (track.get("stream_id"), segment) in left_limits, "mask": mask, "role": "validity" if "validity" in rows else next(iter(roles))})
    return tracks, sampled, points


def check_domain_entry_rows(report, index, track, item, left_limits, sampled, file):
    """Read and check the rows of a domain-track entry whose epoch and element counts have already been held sound."""
    if not (item["ruled"] and item["sound"] and item["complete"] and item["times"] is not None):
        return
    name, kind, segment, here = item["track"], track["kind"], item["segment"], item["at"]
    roles, fitted, ids, times = item["roles"], item["fitted"], item["ids"], item["times"]
    if any(key not in index.sound for key in fitted.values()):
        return
    rows = {}
    for role, key in fitted.items():
        values = index.read(key)
        rows[role] = values
        if role == "validity" and values is not None and any(value > 1 for value in values):
            report.add("mask.values", f"{file}: the mask {key!r} of the track {name!r} holds a value other than 0 and 1.", file, f"{here}.arrays.{role}")
        if values is not None:
            chunk_times(report, index, key, times, file)
    if any(values is None for values in rows.values()) or any(value > 1 for value in rows.get("validity", ())):
        return  # what cannot be read, or a mask that is not 0 and 1, is said once above
    base = element_axis(track)
    first = index.arrays[fitted[next(iter(roles))]]
    places = first["shape"][1]
    names = first.get("index_maps", {}).get(base, list(range(places)))
    mask = rows.get("validity")
    if places == 0 or (mask is not None and index.arrays[fitted["validity"]]["shape"][1] != places):
        return
    if TRACKS[kind].get("unit"):
        role, exempt = TRACKS[kind]["unit"]
        width = len(C.COMPONENT_AXES[roles[role][0][1]])
        if not check_unit_rows(report, rows[role], mask if exempt else None, places, width, fitted[role], name, names, file, f"{here}.arrays.{role}") and not exempt:
            return  # an array that is not unit quaternions is not read on, as the reader does not
    known = categories_of(track) if kind == "quantity" else None
    if known is not None:
        stray = next((value for n, value in enumerate(rows["value"]) if (mask is None or mask[n]) and value not in known), None)
        if stray is not None:
            report.add("quantity.category", f"{file}: the categorical array {fitted['value']!r} of the track {name!r} stores {stray!r}, which its categories ({sorted(known)}) do not name.", file, f"{here}.arrays.value")
    # Each chunk's least and most, where a scale is read from the values (revision 2.0, step 4).
    if gives_range(track, "value"):
        check_range(report, index, fitted["value"], rows["value"], mask)
    if len(ids) != 1:
        return  # check_lies already reported track.field for non-singleton domain entity_ids
    if mask is not None:
        # The lifetime is the domain's entity's: a row counts as a sample of it where any of its elements is unmasked.
        mask = [1 if any(mask[row * places : (row + 1) * places]) else 0 for row in range(len(times))]
    if sampled is not None:
        sampled.append({"track": name, "at": here, "ids": ids, "times": times, "left_limit": (track.get("stream_id"), segment) in left_limits, "mask": mask, "role": "validity" if "validity" in rows else next(iter(roles))})


def held_entry_rows(report, index, item, file):
    """The rows of an entry of a population's or a field's track, read once the entry is held
    against its epoch (D490, as check_domain_entry_rows reads a domain's): where its policies are
    the contract's, its segment's times are read and every array of it is sound, each array read,
    its chunks' time bounds held (chunk_times) and its mask's values 0 or 1 (mask.values). Returns
    {role: values}, or None where an array cannot be read or its mask is not 0 and 1."""
    if not (item["ruled"] and item["times"] is not None):
        return None
    if any(key not in index.sound for key in item["fitted"].values()):
        return None
    name, here, rows = item["track"], item["at"], {}
    for role, key in item["fitted"].items():
        values = rows[role] = index.read(key)
        if values is None:
            continue
        chunk_times(report, index, key, item["times"], file)
        if role == "validity" and any(value > 1 for value in values):
            said = f"the mask {key!r} of the track {name!r} holds a value other than 0 and 1"
            report.add("mask.values", f"{file}: {said}.", file, f"{here}.arrays.{role}")
    if any(values is None for values in rows.values()):
        return None
    if any(value > 1 for value in rows.get("validity", ())):
        return None
    return rows


def check_lives(report, sampled, lives, file):
    """No unmasked sample of an entity lies outside its lifetime [birth_s, death_s) (section 6.2). A segment's left-limit
    sample is the state just before its time, so it is judged on that side: an entity is still alive there at its own
    death time, and not yet at its own birth time. Said once for each entity of each entry."""
    for item in sampled:
        count, times, mask = len(item["ids"]), item["times"], item["mask"]
        for place, entity in enumerate(item["ids"]):
            life = lives.get(entity)
            if life is None:
                continue  # its lifetime cannot be read, which is said of the entity
            birth, death = life
            for row, time in enumerate(times):
                if mask is not None and mask[row * count + place] == 0:
                    continue
                before = item["left_limit"] and row == len(times) - 1
                inside = (birth is None or birth < time) and (death is None or time <= death) if before else (birth is None or birth <= time) and (death is None or time < death)
                if not inside:
                    limit = " (a left-limit sample, the state just before that time)" if before else ""
                    report.add("lifetime.sample", f"{file}: the track {item['track']!r} gives {entity!r} an unmasked sample at {time!r}{limit}, outside its lifetime [{birth!r}, {death!r}): there is no state outside a life.", file, f"{item['at']}.arrays.{item['role']}.{entity}")
                    break


def read_events(package, view, file, run_id):
    """A run's events: the view's own list, or the file it names. Returns (events, the file they are in)."""
    events, report = view.get("events"), package.report
    if isinstance(events, list):
        return events, file
    if not isinstance(events, str):
        return [], file
    path = C.join(C.folder_of(file), events) if C.safe_path(events) else None
    if path is None:
        report.add("path.form", f"{file}: {events!r} is not a path inside the package.", file, "events")
        return [], file
    data = package.json_file(path, C.JSON_LIMIT, field="events")
    if data is None and package.unread(path):
        return [], path
    if not (isinstance(data, dict) and data.get("run_id") == run_id and isinstance(data.get("events"), list)):
        report.add("events.file", f"{path} is not an object with the run's id ({run_id!r}) and a list of events.", path)
        return [], path
    return data["events"], path


HELD = ("hold", "sample_only")  # the policies under which a sample at a time breaks a track there


class HeldSamples:
    """Where a track has a sample at a time, as the same 64-bit number, in an entry whose every
    array is held or read at its samples only (each policy of the track's kind is hold or
    sample_only): such a sample breaks it there. Made once for each track an event breaks (B6
    of the bounds round's search: each break walked every entry of the track, 16,000 entries by
    16,000 breaks past 60 s): each segment of such an entry once, its times as they are kept,
    ordered by their first time beside the furthest last time so far, so that a time is searched
    only in the segments that can hold it (in a stream whose segments follow one another, one,
    or two where one ends where the next starts). `segments` is the track's stream: {segment id:
    its times}. A track of a kind the contract does not have has none."""

    def __init__(self, track, segments):
        held, seen, kind = [], set(), track.get("kind")
        known = isinstance(kind, str) and kind in TRACKS
        policies = TRACKS[kind]["arrays"](track)[1] if known else None
        entries = track.get("segments") if isinstance(track.get("segments"), list) else []
        for entry in entries if policies is not None else []:
            named = isinstance(entry, dict) and isinstance(entry.get("segment_id"), str)
            if not (named and isinstance(entry.get("interpolation"), dict)):
                continue
            times = segments.get(entry["segment_id"])  # increasing where it is kept (held_in)
            if times is None or not len(times) or entry["segment_id"] in seen:
                continue
            if all(entry["interpolation"].get(role) in HELD for role in policies):
                seen.add(entry["segment_id"])
                held.append(times)
        held.sort(key=lambda times: times[0])
        self.held, self.firsts = held, [times[0] for times in held]
        self.reach = list(itertools.accumulate((times[-1] for times in held), max))

    def at(self, time):
        if not C.number(time):
            return False
        time = float(time)
        j = bisect.bisect_right(self.firsts, time) - 1
        while j >= 0 and self.reach[j] >= time:  # no segment before j reaches the time
            if held_in(self.held[j], time):
                return True
            j -= 1
        return False


def held_in(times, time):
    """Whether a segment's times hold `time`, as C.same_time holds it (+0 and -0 one time): a
    segment's times are kept only where they increase strictly (read_times), so a bisect in them
    as they are finds it, and no set is made of them (F10 of the search, 10 December 2026, each
    time scanned for each event; A5 of the bounds round's search, a set of every time of a
    stream took six times its data, 1.39 GB for 16 million times)."""
    at = bisect.bisect_left(times, time)
    return at < len(times) and times[at] == time


class Starts:
    """The starts of a stream's segments, read once for every event that breaks a track on it
    (F10 of the search): whether a time is one of them, as C.same_time holds it, and the nearest,
    the first in their order at the least distance abs(start - time), as min(...) over them all
    gave it. Starts of one value are one group, whose first is its least in their order, and
    every start of a group is at one distance. Within a family whose distances grow (as floats,
    whose rounding keeps their order) as a start moves away from the time, the least is at a
    neighbour, and the groups at it lie in one run on each side, whose ends are found by bisect;
    the first of them in their order is the least of a table made once (B5 of the bounds round's
    search: a time far from tiny starts is at one rounded distance from them all, and each
    break walked every group). Every start, where the time is a float (an int start meets it as
    a float); and where the time is an int, the int starts (exact) and the float starts (as
    floats) apart, the least of the two taken."""

    def __init__(self, starts):
        numbered = [(k, value) for k, value in enumerate(starts) if C.number(value)]
        self.numbers = {float(value) for _, value in numbered}
        self.every = self.family(numbered, float)
        self.ints = self.family([(k, v) for k, v in numbered if isinstance(v, int)], int)
        self.floats = self.family([(k, v) for k, v in numbered if not isinstance(v, int)], float)

    @staticmethod
    def family(numbered, key):
        firsts = {}
        for k, value in numbered:
            firsts.setdefault(key(value), (k, value))  # each group's first in their order
        keys = sorted(firsts)
        return keys, [firsts[at] for at in keys], key, []  # [] for its table, made where asked

    @staticmethod
    def table(firsts, least):
        """least[j][i]: the place of the first in their order of the groups i to i + 2**j - 1,
        made once, the first time a run of more than two groups is asked of."""
        if not least:
            least.append(list(range(len(firsts))))
            while 2 ** len(least) <= len(firsts):
                last, step = least[-1], 2 ** (len(least) - 1)
                pairs = zip(last, last[step:], strict=False)
                least.append([min(a, b, key=lambda at: firsts[at][0]) for a, b in pairs])
        return least

    def has(self, time):
        return C.number(time) and float(time) in self.numbers

    def nearest(self, time):
        families = [self.ints, self.floats] if isinstance(time, int) else [self.every]
        found = [self.least(family, time) for family in families]
        found = [item for item in found if item is not None]
        if not found:
            return None
        best = min(distance for distance, _ in found)
        items = (item for distance, item in found if distance == best)
        return min(items, key=lambda item: item[0])[1]

    @staticmethod
    def least(family, time):
        keys, firsts, key, least = family
        if not keys:
            return None

        def distance(j):
            return abs(firsts[j][1] - time)

        at = bisect.bisect_left(keys, key(time))
        best = min(distance(j) for j in (at - 1, at) if 0 <= j < len(keys))
        # The run at the least distance below the time ends at at - 1, and above it begins at at.
        low, high = at, at - 1
        if at > 0 and distance(at - 1) == best:
            low = bisect.bisect_left(range(at), True, key=lambda j: distance(j) == best)
        if at < len(keys) and distance(at) == best:
            above = range(at, len(keys))
            high = bisect.bisect_left(above, True, key=lambda j: distance(j) != best) + at - 1
        if high - low < 2:
            return best, min(firsts[low : high + 1])
        least = Starts.table(firsts, least)
        span = (high - low + 1).bit_length() - 1
        ends = (least[span][low], least[span][high - 2**span + 1])
        return best, firsts[min(ends, key=lambda j: firsts[j][0])]


def check_events(report, events, file, view, tracks, entities, streams, start, end, example):
    """Each event: its identity, its kind (held to the engine's own names where it is sound), its timing, and that a
    track it breaks is broken at its time, as the same number."""
    ids, taken = set(), set()
    read_once, held = {}, {}  # stream id -> its Starts; track id -> its HeldSamples
    supports = {}  # stream id -> the supports of its segments
    for stream in view.get("streams") if isinstance(view.get("streams"), list) else []:
        if isinstance(stream, dict) and is_id(stream.get("stream_id")) and isinstance(stream.get("segments"), list):
            supports.setdefault(stream["stream_id"], [segment["support"] for segment in stream["segments"] if isinstance(segment, dict) and isinstance(segment.get("support"), dict)])
    for e, event in enumerate(events):
        at = f"events[{e}]"
        breaks = event.get("continuity", []) if isinstance(event, dict) else None
        named = event.get("entity_ids", []) if isinstance(event, dict) else None
        good = isinstance(event, dict) and is_id(event.get("event_id")) and event["event_id"] not in ids
        good = good and isinstance(event.get("kind"), str) and re.fullmatch(C.NAMESPACED_PATTERN, event["kind"]) and ("label" not in event or is_text(event["label"]))
        good = good and isinstance(named, list) and all(isinstance(item, str) and item in entities for item in named)
        good = good and isinstance(breaks, list) and all(isinstance(item, dict) and isinstance(item.get("track_id"), str) and item["track_id"] in tracks and isinstance(item.get("continuous"), bool) for item in breaks)
        if not good:
            report.add("event.field", f"{file}: the event at {at} needs an id of its own, a kind written <namespace>.<word>, and declared entities and tracks where it names them.", file, at)
            continue
        ids.add(event["event_id"])
        reserved(report, event["kind"], C.CELLS_EVENT_KINDS, example, "event kind", file, f"{at}.kind")
        origin(report, event.get("origin"), file, f"{at}.origin")
        timing = event.get("timing") if isinstance(event.get("timing"), dict) else {}
        inside = lambda value: C.number(value) and (start is None or start <= value <= end)  # noqa: E731
        if timing.get("kind") == "exact":
            sequence = timing.get("sequence")
            timed = inside(timing.get("time_s")) and C.count(sequence) and (float(timing["time_s"]), float(sequence)) not in taken
            if timed:
                taken.add((float(timing["time_s"]), float(sequence)))
        else:
            timed = timing.get("kind") == "interval" and inside(timing.get("earliest_s")) and inside(timing.get("latest_s")) and timing["earliest_s"] <= timing["latest_s"]
        if not timed:
            report.add("event.timing", f"{file}: the event {event['event_id']!r} needs an exact time inside the run with a sequence of its own at that time, or an interval in order inside the run.", file, f"{at}.timing")
            continue
        for b, item in enumerate(breaks):
            if item["continuous"]:
                continue
            here = f"{at}.continuity[{b}]"
            if timing["kind"] == "interval":
                report.add("event.interval", f"{file}: the event {event['event_id']!r} is known only within an interval, and is said to break the track {item['track_id']!r}: it cannot drive a switch.", file, here)
                continue
            track, time = tracks[item["track_id"]], timing["time_s"]
            stream = track.get("stream_id") if isinstance(track.get("stream_id"), str) else None
            if stream not in read_once:  # its times and starts made once (F10 of the search)
                starts = Starts([support.get("start_s") for support in supports.get(stream, [])])
                read_once[stream] = starts
            starts = read_once[stream]
            if item["track_id"] not in held:  # its held entries made once (B6)
                held[item["track_id"]] = HeldSamples(track, streams.get(stream) or {})
            if not held[item["track_id"]].at(time) and not starts.has(time):
                nearest = starts.nearest(time)
                report.add("event.boundary", f"{file}: the event {event['event_id']!r} breaks the track {item['track_id']!r} at {float(time)!r}, and its stream has no segment that starts there (the nearest starts at {nearest!r}) and no held sample there: one boundary is one number.", file, here)


def reach_of(name, frames, reach):
    """Where the walk from the frame `name` up its declared parents stops: None where it reaches
    world, else (the parent it stops at,): one not declared, or one it met before (a loop). One
    walk settles every frame on its path in `reach`, and a walk that meets a settled frame takes
    its result, which is the walk's own: a frame whose parents reach world, or stop at one not
    declared, does so from every frame whose chain meets it; on a loop each frame stops at itself,
    and a frame before the loop at the loop's first frame it meets (F5 of the search, 10 December
    2026: each frame walked the whole chain, a chain's length squared)."""
    path, place = [], {}
    here = name
    while here not in reach:
        place[here] = len(path)
        path.append(here)
        parent = frames[here].get("parent_frame_id")
        if parent == "world":
            reach[here] = None
            break
        if not isinstance(parent, str) or parent not in frames:
            reach[here] = (parent,)
            break
        if parent in place:
            for member in path[place[parent]:]:
                reach[member] = (member,)
            for before in path[: place[parent]]:
                reach[before] = (parent,)
            return reach[name]
        here = parent
    result = reach[here]
    for member in path:
        reach.setdefault(member, result)
    return reach[name]


def check_frames(report, view, tracks, file):
    frames, reach, quoted = {}, {}, {}  # quoted: id of a stop's parent -> its words (B7)
    for f, frame in enumerate(section(view, "frames")):
        at = f"frames[{f}]"
        if not (isinstance(frame, dict) and is_id(frame.get("frame_id")) and frame["frame_id"] != "world" and frame["frame_id"] not in frames):
            report.add("frame.id", f"{file}: the frame at {at} has no id of its own (`world` is the root and is never declared).", file, at)
            continue
        frames[frame["frame_id"]] = frame
    for f, frame in enumerate(section(view, "frames")):
        at = f"frames[{f}]"
        if not (isinstance(frame, dict) and isinstance(frame.get("frame_id"), str) and frames.get(frame["frame_id"]) is frame):
            continue
        name = frame["frame_id"]
        stop = reach_of(name, frames, reach)
        if stop is not None:
            # Each stop quoted once, and no further than a sentence is said (SENTENCE_LIMIT), so
            # that a stop of 3 MB met by 1,000 frames is not written 1,000 times (B7 of this
            # round's search); the words said are as they were, cut where the report cuts them.
            if id(stop[0]) not in quoted:  # one parent, however many stops hold it
                quoted[id(stop[0])] = repr(stop[0])[: SENTENCE_LIMIT + 1]
            said = f"does not reach `world` through declared parents (at {quoted[id(stop[0])]})"
            said = f"{file}: the frame {name!r} {said}."
            report.add("frame.parent", said, file, f"{at}.parent_frame_id")
        # Every frame states where it comes from (section 5.4).
        origin(report, frame.get("origin"), file, f"{at}.origin")
        drives = [key for key in ("static", "pose_track_id", "phase_attachment") if key in frame]
        if len(drives) != 1:
            report.add("frame.transform", f"{file}: the frame {name!r} has {len(drives)} of a static transform, a pose track and a phase attachment: it has exactly one.", file, at)
            continue
        if drives[0] == "static":
            rigid(report, frame["static"], file, f"{at}.static", f"the static transform of {name!r}")
        elif drives[0] == "phase_attachment":
            mount = frame["phase_attachment"] if isinstance(frame["phase_attachment"], dict) else {}
            track = tracks.get(mount.get("track_id")) if isinstance(mount.get("track_id"), str) else None
            if track is None or track.get("kind") != "phase" or not isinstance(track.get("entity_ids"), list) or len(track["entity_ids"]) != 1:
                report.add("frame.track", f"{file}: the frame {name!r} is turned by {mount.get('track_id')!r}, which is not a declared phase track of one entity.", file, f"{at}.phase_attachment.track_id")
            unit(report, mount.get("axis_in_mount"), 3, file, f"{at}.phase_attachment.axis_in_mount", f"the axis of {name!r}")
            rigid(report, mount.get("mount"), file, f"{at}.phase_attachment.mount", f"the mount of {name!r}")
            rigid(report, mount.get("rest"), file, f"{at}.phase_attachment.rest", f"the rest transform of {name!r}")
        else:
            # A frame a pose drives: a declared rigid pose that lists it, under the parent the pose is given in. A
            # heading (a direction track) is never a full pose.
            track = tracks.get(frame["pose_track_id"]) if isinstance(frame["pose_track_id"], str) else None
            listed = pose_frames(track) if track is not None else None
            if track is None or track.get("kind") != "rigid_pose":
                what = f"a {track.get('kind')} track, not a rigid pose: a heading or a position is never a full pose" if track is not None else "not a declared track"
                report.add("frame.track", f"{file}: the frame {name!r} is driven by {frame['pose_track_id']!r}, which is {what}.", file, f"{at}.pose_track_id")
            elif "population_id" in track:
                # Rule 18's one exception (revision 2.0, step 5; answer 9): a population's pose
                # drives no frame.
                said = f"is driven by {frame['pose_track_id']!r}, a pose of a population, which"
                said += " drives no frame: a member that others stand on is followed, with a pose"
                said += " track of its own"
                where = f"{at}.pose_track_id"
                report.add("frame.track", f"{file}: the frame {name!r} {said}.", file, where)
            elif listed is not None and name not in listed:
                report.add("frame.track", f"{file}: the frame {name!r} is driven by the pose track {track['track_id']!r}, whose frame_ids {listed!r} do not list it.", file, f"{at}.pose_track_id")
            elif frame.get("parent_frame_id") != track.get("parent_frame_id"):
                report.add("frame.track", f"{file}: the frame {name!r} has the parent {frame.get('parent_frame_id')!r}, and the pose track {track['track_id']!r} that drives it gives its poses in {track.get('parent_frame_id')!r}: one parent.", file, f"{at}.parent_frame_id")
    for t, track in enumerate(section(view, "tracks")):
        # Each frame a pose track lists is a declared frame that the track drives: the two name each other.
        if not (isinstance(track, dict) and track.get("kind") == "rigid_pose" and isinstance(track.get("track_id"), str) and tracks.get(track["track_id"]) is track):
            continue
        for frame_id in pose_frames(track) or []:
            if frames.get(frame_id, {}).get("pose_track_id") != track["track_id"]:
                report.add("frame.track", f"{file}: the pose track {track['track_id']!r} lists the frame {frame_id!r}, which is {'not driven by it' if frame_id in frames else 'not declared'}.", file, f"tracks[{t}].frame_ids")
    for t, track in enumerate(section(view, "tracks")):
        # A position or a direction is expressed in a declared frame, or in the world.
        mine = isinstance(track, dict) and isinstance(track.get("track_id"), str) and tracks.get(track["track_id"]) is track
        if mine and track.get("kind") in ("position", "direction") and is_id(track.get("frame_id")) and track["frame_id"] != "world" and track["frame_id"] not in frames:
            report.add("track.field", f"{file}: the {track['kind']} track {track['track_id']!r} is expressed in the frame {track['frame_id']!r}, which is not declared.", file, f"tracks[{t}].frame_id")
        # A vector quantity's components are in a declared frame, or in the world.
        quantity = track.get("quantity") if mine and track.get("kind") == "quantity" else None
        if isinstance(quantity, dict) and "components" in quantity and is_id(quantity.get("basis_frame_id")) and quantity["basis_frame_id"] != "world" and quantity["basis_frame_id"] not in frames:
            report.add("quantity.field", f"{file}: the vector quantity of the track {track['track_id']!r} is in the frame {quantity['basis_frame_id']!r}, which is not declared.", file, f"tracks[{t}].quantity.basis_frame_id")
    return frames


def taxon_wrong(value):
    """What is wrong with a taxon (an identifier of the NCBI Taxonomy), in words, or None: the
    lead's ruling of 9 December 2026, a whole number from 1 to the whole-number limit judged by its
    value, so that 83333.0 is 83333 as the reader's validator reads it; never true or false, words
    or a number with a fraction part. No validator looks it up (answer 1 on BODY_MODELS.md); the
    recorder keeps requiring an exact int (check_taxon)."""
    if isinstance(value, bool) or not C.whole(value) or value < 1:
        limit = f"{C.WHOLE_LIMIT:,}"
        said = f"gives the taxon {value!r}: a whole number from 1 to {limit}, never true or false,"
        return f"{said} words or a number with a fraction part"
    return None


def check_entities(report, view, frames, file, required, example):
    """The entities of a view. Returns (entities, lives): every entity with an id of its own, and the lifetime
    (birth_s, death_s) of each one that is sound. The type of a sound one is held to the engine's
    own names. An id of a member's form for a population the view declares is no declared entity's
    (revision 2.0, step 5): `entities` takes such an id wherever an entity's is taken (Known), and
    `lives` gives a member's lifetime once its population is held (Lives)."""
    populations = declared_populations(view)
    entities, lives = Known((), populations), Lives()
    for e, entity in enumerate(section(view, "entities")):
        at = f"entities[{e}]"
        named = entity.get("id") if isinstance(entity, dict) else None
        # An entity's id is at most C.ID_LIMIT characters, of its looser words (D1 of the lead's
        # review of the combined head): past it the entity is refused once, its id not written,
        # and enters neither the entities nor the lives.
        if isinstance(named, str) and len(named) > C.ID_LIMIT:
            said = f"has an id {len(named):,} characters long: an id has at most {C.ID_LIMIT}"
            report.add("entity.id", f"{file}: the entity at {at} {said}.", file, at)
            continue
        if not (is_text(named) and not entities.declared(named)):
            report.add("entity.id", f"{file}: the entity at {at} has no id of its own.", file, at)
            continue
        population = population_of(named, populations)
        if population is not None:
            said = f"has the id {named!r}, of a member's form for the population {population!r}: a"
            said += " member's id is derived from its population's table, and no declared entity"
            said += " has one"
            report.add("entity.id", f"{file}: the entity at {at} {said}.", file, at)
            continue
        name, life = entity["id"], entity.get("lifetime")
        entities[name] = entity
        good = is_text(entity.get("label")) and isinstance(entity.get("type"), str) and re.fullmatch(C.NAMESPACED_PATTERN, entity["type"]) and entity.get("instance_kind") in C.INSTANCE_KINDS
        good = good and isinstance(life, dict) and all(life.get(key) is None or C.number(life.get(key)) for key in ("birth_s", "death_s")) and "birth_s" in life and "death_s" in life
        good = good and (life["birth_s"] is None or life["death_s"] is None or life["birth_s"] < life["death_s"])
        good = good and ("frame_id" not in entity or (isinstance(entity["frame_id"], str) and (entity["frame_id"] in frames or entity["frame_id"] == "world")))
        if not good:
            report.add("entity.field", f"{file}: the entity {name!r} needs a label, a type written <namespace>.<word>, an instance kind, a lifetime of birth_s and death_s in order, and a declared frame where it names one.", file, at)
            continue
        reserved(report, entity["type"], C.CELLS_ENTITY_TYPES, example, "entity type", file, f"{at}.type")
        wrong = taxon_wrong(entity["taxon"]) if "taxon" in entity else None
        if wrong:
            report.add("entity.field", f"{file}: the entity {name!r} {wrong}.", file, f"{at}.taxon")
        lives[name] = (life["birth_s"], life["death_s"])
        # An entity born or retired within the run needs the reader of lifetimes (section 6.2).
        if (life["birth_s"] is not None or life["death_s"] is not None) and C.LIFETIME_CAPABILITY not in required:
            report.add("capability.undeclared", f"{file}: the entity {name!r} has the lifetime [{life['birth_s']!r}, {life['death_s']!r}), which needs {C.LIFETIME_CAPABILITY}, and the run does not require it.", file, f"{at}.lifetime")
    return entities, lives


# ---------------------------------------------------------------- domains (sections 8.2, 8.3 and 8.5)


def inside_epoch(support, epoch):
    """Whether a stream segment's support lies inside an epoch [start_s, end_s): a support that excludes its end (it ends in
    a left-limit sample, the state just before that time) may end where the epoch ends; a null end is the run's end."""
    if epoch["start_s"] > support["start_s"]:
        return False
    if epoch["end_s"] is None:
        return True
    return support["end_s"] < epoch["end_s"] or (not support["end_inclusive"] and support["end_s"] == epoch["end_s"])


def static_array(
    report, index, key, used, where, file, *, dtype, axes, rows=None, mapped=(),
    code="track.array", what="a static array", tail=None,
):
    """A static array a domain names (an epoch's own, or a curve entry's material coordinates),
    held to its form: declared, named once, `dtype` over `axes` with `rows` rows (None: any) and,
    where `tail` is given, that shape after its rows (a seam's two places of three numbers), each
    axis of `mapped` mapped to a list of ids, a component axis to its components and no other axis
    mapped, in one chunk (large static tiling is reserved, section 11.2), and no time bounds on it
    (no time indexes it). Its descriptor, or None where it cannot be read on, said as `code` (a
    descriptor that cannot be read is said with the index, and an array named twice as
    array.shared)."""
    if isinstance(key, str) and key in index.broken:
        return None
    d = index.arrays.get(key) if isinstance(key, str) else None
    if d is None:
        report.add(code, f"{file}: {what} names the array {key!r}, which is not declared.", file, where)
        return None
    if key in used:
        report.add("array.shared", f"{file}: the array {key!r} is named by {used[key]} and by {where}.", file, where)
        return None
    used[key] = where
    maps = d.get("index_maps", {})
    fits = d["dtype"] == dtype and d["axes"] == list(axes) and (rows is None or d["shape"][0] == rows) and len(d["chunks"]) == 1
    fits = fits and (tail is None or d["shape"][1:] == list(tail))
    fits = fits and all(isinstance(maps.get(axis), list) if axis in mapped else maps.get(axis) == list(C.COMPONENT_AXES[axis]) if axis in C.COMPONENT_AXES else axis not in maps for axis in axes)
    if not fits:
        named = "".join(f", its {axis} axis mapped to the ids of its places" if axis in mapped else f", its {axis} axis mapped to {list(C.COMPONENT_AXES[axis])}" if axis in C.COMPONENT_AXES else f", its {axis} axis not mapped" for axis in axes)
        shaped = "" if rows is None else f" of {rows} rows"
        shaped += "" if tail is None else f" ({list(tail)} after its rows)"
        given = f"{d['dtype']} {d['axes']} {d['shape']} in {len(d['chunks'])} chunks"
        said = f"{what} is a static {dtype} array over {list(axes)}{shaped}{named}, in one chunk"
        report.add(code, f"{file}: the array {key!r} is {given}; {said}.", file, where)
        return None
    for k, chunk in enumerate(d["chunks"]):
        if "time_min_s" in chunk or "time_max_s" in chunk:
            report.add("chunk.time", f"{index.file}: chunk {k} of the static array {key!r} gives time bounds; no time indexes it.", index.file, f"arrays.{key}.chunks[{k}]")
            return None
    return d


def epochs_in_order(epochs, start, end, more=lambda epoch: True):
    """Whether a list of epochs is as the contract holds a domain's topology epochs (section 8.5),
    and a field's (FIELDS.md, held as a domain's): at least one, in time order inside the run with
    no gap and no overlap, each starting where the one before ends as the same number, each with an
    id of its own, a start_s and an end_s after it or null (the run's end, the last's only), and
    each giving what `more` asks of it. `start` and `end` are the run's time, None where it cannot
    be read."""
    if not (isinstance(epochs, list) and epochs):
        return False
    names = set()
    for k, epoch in enumerate(epochs):
        good = isinstance(epoch, dict) and is_id(epoch.get("epoch_id"))
        good = good and epoch["epoch_id"] not in names
        good = good and C.number(epoch.get("start_s")) and "end_s" in epoch
        last = good and epoch["end_s"] is None
        good = good and (last or (C.number(epoch["end_s"]) and epoch["start_s"] < epoch["end_s"]))
        good = good and more(epoch)
        # In order with no gap and no overlap: each starts where the one before ends, as one number.
        good = good and (k == 0 or C.same_time(epoch["start_s"], epochs[k - 1]["end_s"]))
        good = good and (not last or k == len(epochs) - 1)
        good = good and (start is None or start <= epoch["start_s"])
        good = good and (start is None or last or epoch["end_s"] <= end)
        if not good:
            return False
        names.add(epoch["epoch_id"])
    return True


class Domain:
    """One domain of a view, of a kind this reader reads (section 8.3): where the elements a track's values lie on are,
    and its topology epochs (section 8.5), over which the number and the meaning of its elements stay fixed: each
    [start_s, end_s), in time order, starting where the one before ends as the same number, inside the run, a null end
    the run's end and the last's only.

    This class holds what every kind shares: the declaration and its epochs (sound), an epoch's static arrays
    (check_statics), and a track's entry against the epoch it names (check_entry, same_ids). A kind adds what differs:
    its element axes (ELEMENTS) and an epoch's static arrays (STATICS), what else an epoch gives (epoch_fields), its own
    rules of an epoch (check_epoch), where an entry's ids come from (entry_ids, ready), and its rules over the tracks on
    it (check_tracks). DOMAINS names the class of each kind."""

    KIND = None  # its `kind` in a view
    CAPABILITY = None  # what a run with a domain of the kind requires of its reader, beside its tracks' own
    # Each element axis: the epoch's field that counts its elements, their least number, the epoch's field that lists
    # their ids (None: the arrays over them list their ids, as a curve's do), and their words.
    ELEMENTS = {}
    # An epoch's static arrays, by their role in its `arrays`: dtype, axes, the number of rows (a function of the epoch,
    # or None), whether the epoch must give it, the code of one that is not so, and its words.
    STATICS = {}
    IDS_CODE = None  # the code of an array whose ids are not its elements', where the arrays list the ids
    FLAGS = ()  # the fields of a declaration of the kind that are true or false where it gives them
    PLACED = "a declared entity and frame"  # what domain.field says a declaration of it names

    def __init__(self, data, at, report, index, file, used):
        self.data, self.at, self.id = data, at, data["domain_id"]
        self.entity, self.frame = data["entity_id"], data["frame_id"]
        # Its epochs in order, each with its counts read once as the integers they are by value (a count written 24.0
        # is 24), the view's own data left as it is; and by id.
        self.epoch_list = [{**epoch, **{spec["count"]: int(epoch[spec["count"]]) for spec in self.ELEMENTS.values()}} for epoch in data["epochs"]]
        self.epochs = {epoch["epoch_id"]: epoch for epoch in self.epoch_list}
        self.report, self.index, self.file, self.used = report, index, file, used
        self.statics = {}  # each epoch's static arrays, by its id: {role: its values, None where they cannot be read}
        self.entries = []  # each track's entry held against its epoch and found sound: (track, item)

    @classmethod
    def sound(cls, data, entities, frames, start, end):
        """Whether a declaration of the kind is sound: its entity and frame declared, and its epochs in time order inside
        the run with no gap and no overlap, each with an id of its own, its start and end, its counts and what else the
        kind asks. `start` and `end` are the run's time, None where it cannot be read."""
        good = isinstance(data.get("entity_id"), str) and data["entity_id"] in entities and isinstance(data.get("frame_id"), str) and (data["frame_id"] == "world" or data["frame_id"] in frames)
        good = good and all(key not in data or isinstance(data[key], bool) for key in cls.FLAGS)

        def counted(epoch):
            """Its counts, each whole and at least its least, and what else its kind asks."""
            specs = cls.ELEMENTS.values()
            whole = all(C.whole(epoch.get(spec["count"])) for spec in specs)
            least = whole and all(epoch[spec["count"]] >= spec["least"] for spec in specs)
            return least and cls.epoch_fields(epoch)

        return good and epochs_in_order(data.get("epochs"), start, end, counted)

    @classmethod
    def epoch_fields(cls, epoch):
        """Whether an epoch gives what the kind asks beyond its id, its times and its counts."""
        return True

    @classmethod
    def wants(cls):
        """What an epoch of the kind gives, in words."""
        return " and ".join(f"a {spec['count']} of at least {spec['least']}" for spec in cls.ELEMENTS.values())

    def check_epochs(self, entities, lives, end):
        """The epochs of a sound declaration: each one's static arrays (kept, by the epoch's id), and the kind's own rules
        of it. `entities` are the view's, `lives` the lifetime of each sound one, `end` the run's end (None where it cannot
        be read)."""
        for k, epoch in enumerate(self.epoch_list):
            self.statics[epoch["epoch_id"]] = self.check_statics(epoch, k)
            self.check_epoch(epoch, k, self.statics[epoch["epoch_id"]], entities, lives, end)

    def check_statics(self, epoch, k):
        """An epoch's static arrays (STATICS), each held to its form and named once. Returns {role: its values} for each
        given, the values None where they cannot be read (said)."""
        named, out = epoch.get("arrays") if isinstance(epoch.get("arrays"), dict) else {}, {}
        for role, spec in self.STATICS.items():
            if role not in named:
                continue
            where, rows = f"{self.at}.epochs[{k}].arrays.{role}", spec["rows"](epoch) if spec["rows"] else None
            what = f"the {spec['words']} of the epoch {epoch['epoch_id']!r}"
            what += f" of the domain {self.id!r}"
            d = static_array(
                self.report, self.index, named[role], self.used, where, self.file,
                dtype=spec["dtype"], axes=spec["axes"], rows=rows, code=spec["code"], what=what,
                tail=spec.get("tail"),
            )
            out[role] = self.index.read(named[role]) if d is not None else None
        return out

    def check_epoch(self, epoch, k, arrays, entities, lives, end):
        """The kind's own rules of one epoch, its static arrays read (`arrays`, as check_statics gives them)."""

    def ready(self, track):
        """Whether a track's entries can be held against the epochs (a kind may need more of the track first: said by the
        track's own check)."""
        return True

    def entry_ids(self, track, item, epoch):
        """The ids of the elements of a track's entry in an epoch, by axis (None: they are known by their places); None
        where they cannot be had (said)."""
        return {axis: epoch.get(spec["ids"]) for axis, spec in self.ELEMENTS.items()}

    def check_entry(self, track, item, support):
        """A track's entry against the epoch it names: one of the domain's, holding the entry's segment (`support`, None
        where it cannot be read), and the number (and, where the arrays list them, the ids) of each element axis of each
        of its arrays the epoch's. Returns {"epoch", "ids"} where the entry is sound; None, with the problem said."""
        report, file = self.report, self.file
        name, segment, entry, at = item["track"], item["segment"], item["entry"], item["at"]
        named = entry.get("topology_epoch")
        epoch = self.epochs.get(named) if isinstance(named, str) else None
        if epoch is None:
            report.add("track.epoch", f"{file}: the {track['kind']} track {name!r} names the epoch {named!r} for {segment!r}, which its domain {self.id!r} does not have ({sorted(self.epochs)}).", file, f"{at}.topology_epoch")
            return None
        if support is not None and not inside_epoch(support, epoch):
            report.add("track.epoch", f"{file}: the segment {segment!r} of the {track['kind']} track {name!r} runs from {float(support['start_s'])!r} to {float(support['end_s'])!r}{'' if support['end_inclusive'] else ' (its end excluded)'}, outside its epoch {epoch['epoch_id']!r}, [{float(epoch['start_s'])!r}, {epoch['end_s']!r}).", file, f"{at}.topology_epoch")
            return None
        ids = self.entry_ids(track, item, epoch)
        if ids is None:
            return None
        for axis, spec in self.ELEMENTS.items():
            count, arrays = epoch[spec["count"]], [(role, key) for role, key in item["fitted"].items() if axis in self.index.arrays[key]["axes"]]
            if spec["ids"] is None:
                if len(ids[axis]) != count:
                    report.add("track.epoch", f"{file}: the {track['kind']} track {name!r} holds {len(ids[axis])} of {spec['words']} in {segment!r}, and its epoch {epoch['epoch_id']!r} has {count}.", file, f"{at}.arrays")
                    return None
                if not self.same_ids(track, item, {axis: ids[axis]}, "its own"):
                    return None
                continue
            wrong = next(((role, key) for role, key in arrays if self.index.arrays[key]["shape"][self.index.arrays[key]["axes"].index(axis)] != count), None)
            if wrong:
                report.add("track.epoch", f"{file}: the array {wrong[1]!r} of the {track['kind']} track {name!r} holds {self.index.arrays[wrong[1]]['shape']} in {segment!r}, and its epoch {epoch['epoch_id']!r} has {count} of {spec['words']}.", file, f"{at}.arrays.{wrong[0]}")
                return None
        self.entries.append((track, item))
        return {"epoch": epoch["epoch_id"], "ids": ids}

    def check_entry_values(self, track, item):
        """Read and check static array values of an entry once its epoch and element counts are held sound."""

    def same_ids(self, track, item, ids, whose):
        """Whether each array of an entry lists, along each axis whose ids the arrays list, the ids `ids` gives, in the same
        order (said as the kind's IDS_CODE where one does not)."""
        for axis, reference in ids.items():
            if self.ELEMENTS[axis]["ids"] is not None:
                continue
            wrong = next(((role, key) for role, key in item["fitted"].items() if axis in self.index.arrays[key]["axes"] and self.index.arrays[key].get("index_maps", {}).get(axis) != reference), None)
            if wrong:
                listed = self.index.arrays[wrong[1]].get("index_maps", {}).get(axis)
                self.report.add(self.IDS_CODE, f"{self.file}: the array {wrong[1]!r} of the {track['kind']} track {item['track']!r} lists its {axis}s as {listed!r}, and {whose} {self.ELEMENTS[axis]['words']} are {reference!r} in {item['segment']!r}: the same ids in the same order.", self.file, f"{item['at']}.arrays.{wrong[0]}")
                return False
        return True

    def check_tracks(self, tracks):
        """The kind's own rules over the tracks that lie on it, once every entry is held."""


class CurveDomain(Domain):
    """A material curve (section 8.2): in each epoch a number of points, whose ids its curve track's arrays list, read from
    its material coordinates (a static array of the curve's entry, strictly increasing; none where the coordinate is the
    point's index). A material frame and a quantity on its points share them in each segment."""

    KIND = "material_curve"
    ELEMENTS = {"point": {"count": "point_count", "least": 2, "ids": None, "words": "a curve's points"}}
    IDS_CODE = "curve.material"

    def ready(self, track):
        material = track.get("material")
        return isinstance(material, dict) and material.get("coordinate") in C.MATERIAL_COORDINATES

    def entry_ids(self, track, item, epoch):
        """The ids of a curve entry's points as its material coordinates give them (as its centerline gives them where the
        coordinate is the point's index), with the static array of the coordinates held to the contract."""
        report, index, file = self.report, self.index, self.file
        name, segment, at, entry = item["track"], item["segment"], item["at"], item["entry"]
        coordinate = track["material"]["coordinate"]
        key = entry["arrays"].get("material") if isinstance(entry.get("arrays"), dict) else None
        where = f"{at}.arrays.material"
        if coordinate == "index":
            if key is not None:
                report.add("curve.material", f"{file}: the curve track {name!r} counts its points by their index, and names material coordinates {key!r} in {segment!r}: an index has no array.", file, where)
                return None
            return {"point": index.arrays[item["fitted"]["points"]].get("index_maps", {}).get("point")}
        if key is None:
            report.add("curve.material", f"{file}: the curve track {name!r} gives no material coordinates (arrays.material) in {segment!r}, which its coordinate {coordinate!r} needs.", file, where)
            return None
        d = static_array(report, index, key, self.used, where, file, dtype="float64", axes=("point",), mapped=("point",), what=f"the material coordinates of the curve track {name!r} in {segment!r}")
        if d is None:
            return None
        return {"point": d["index_maps"]["point"]}

    def check_entry_values(self, track, item):
        """Read material coordinates only after the entry's point count and ids match its epoch."""
        if not (item["ruled"] and item["sound"] and item["complete"] and item["times"] is not None):
            return
        if any(key not in self.index.sound for key in item["fitted"].values()):
            return
        coordinate = track["material"]["coordinate"]
        if coordinate == "index":
            return
        entry, at, name, segment = item["entry"], item["at"], item["track"], item["segment"]
        key = entry["arrays"].get("material") if isinstance(entry.get("arrays"), dict) else None
        if not isinstance(key, str):
            return
        values = self.index.read(key)
        if values is not None:
            increasing = all(b > a for a, b in zip(values, values[1:], strict=False))
            if not increasing or (coordinate == "normalized" and not all(0.0 <= value <= 1.0 for value in values)):
                self.report.add("curve.material", f"{self.file}: the material coordinates {key!r} of the curve track {name!r} in {segment!r} {'do not increase strictly' if not increasing else 'are normalized and leave the range from 0 to 1'}.", self.file, f"{at}.arrays.material")


def faces_wrong(offsets, vertices, vertex_count):
    """What is wrong with what joins what in an epoch of a surface, in words, or None, held in this order: the face_offsets
    start at 0, go up by at least three for each face (a face has at least three vertices) and end at the length of
    face_vertices; the epoch has no more vertices than face_vertices has places (a comparison, before anything is made);
    each face's vertices are places of the epoch's vertices, none twice in one face; and every vertex is on a face. The
    faces are counted by the offsets read, never by a number the package declares, so nothing made here is longer than
    the data read. One pass; the viewer's reader holds the same. Which way round a face's vertices go is not held."""
    faces = len(offsets) - 1  # the epoch's face_count, which the offsets' form was held to
    if offsets[0] != 0:
        return f"its face_offsets start at {offsets[0]}, not 0"
    for face in range(faces):
        if not offsets[face + 1] - offsets[face] >= 3:
            return f"its face {face} runs from {offsets[face]} to {offsets[face + 1]} in face_vertices: a face has at least three vertices"
    if offsets[faces] != len(vertices):
        return f"its face_offsets end at {offsets[faces]}, and it has {len(vertices)} face_vertices"
    if vertex_count > len(vertices):
        return f"it has {vertex_count} vertices and {len(vertices)} places in face_vertices: some vertex is on no face"
    stamp = [0] * vertex_count  # the last face (from 1) that named each vertex
    for face in range(faces):
        for vertex in vertices[offsets[face] : offsets[face + 1]]:
            if vertex >= vertex_count:
                return f"its face {face} names the vertex {vertex}, and the epoch has {vertex_count}"
            if stamp[vertex] == face + 1:
                return f"its face {face} names the vertex {vertex} twice"
            stamp[vertex] = face + 1
    alone = next((vertex for vertex, last in enumerate(stamp) if last == 0), None)
    if alone is not None:
        return f"its vertex {alone} is on no face"
    return None


def ids_of(value, count):
    """Whether a value is a list of ids for `count` elements: words, each once."""
    return isinstance(value, list) and len(value) == count and all(is_text(item) for item in value) and len(set(value)) == len(value)


class SurfaceDomain(Domain):
    """A surface of polygons (sheet_geometry@1): in each epoch a number of vertices and of faces; what joins what, each
    face's vertices by their places among the epoch's (face_offsets and face_vertices, static uint32 arrays); the ids of
    its vertices and of its faces where it lists them (else each is known by its place); the one entity each face is,
    where its faces are entities, as the cells of a sheet are (face_entity_ids), each alive throughout the epoch; and its
    vertices, given one way only: a static array of the epoch where the surface does not move, or the entries of one track
    of kind surface that name the epoch where it moves. Which way round a face's vertices go is not held: a reader draws
    both sides. A surface may say it is flat (`flat`, true or false): where it is true, every vertex of every epoch, static
    or sampled and not masked, has one height (one z, the same 64-bit number) in the surface's frame, held by reading the
    vertices (check_flat)."""

    KIND = "surface"
    CAPABILITY = C.DOMAIN_CAPABILITY["surface"]
    FLAGS = ("flat",)
    ELEMENTS = {
        "vertex": {"count": "vertex_count", "least": 3, "ids": "vertex_ids", "words": "a surface's vertices"},
        "face": {"count": "face_count", "least": 1, "ids": "face_ids", "words": "a surface's faces"},
    }
    STATICS = {
        "face_offsets": {"dtype": "uint32", "axes": ("face_bound",), "rows": lambda epoch: epoch["face_count"] + 1, "required": True, "code": "surface.faces", "words": "face offsets"},
        "face_vertices": {"dtype": "uint32", "axes": ("face_vertex",), "rows": None, "required": True, "code": "surface.faces", "words": "face vertices"},
        "vertices": {"dtype": "float64", "axes": ("vertex", "xyz"), "rows": lambda epoch: epoch["vertex_count"], "required": False, "code": "surface.vertices", "words": "vertices"},
    }
    MOVING = "surface"  # the kind of track that gives its vertices where it moves

    @classmethod
    def epoch_fields(cls, epoch):
        """An epoch of a surface names its arrays (`arrays`, an object with the two of what joins what), and lists the ids
        of its vertices and of its faces, where it lists them, as words, each once, one for each."""
        arrays = epoch.get("arrays")
        good = isinstance(arrays, dict) and all(role in arrays for role, spec in cls.STATICS.items() if spec["required"])
        return good and all(spec["ids"] not in epoch or ids_of(epoch[spec["ids"]], epoch[spec["count"]]) for spec in cls.ELEMENTS.values())

    @classmethod
    def wants(cls):
        return f"{super().wants()}, with its arrays (face_offsets and face_vertices) and, where it lists them, the ids of its vertices and of its faces, one for each, each once; and flat, where the domain says it, true or false"

    def check_epoch(self, epoch, k, arrays, entities, lives, end):
        """What joins what, held by reading its arrays, and the entity of each face."""
        report, file, at = self.report, self.file, f"{self.at}.epochs[{k}]"
        offsets, vertices = arrays.get("face_offsets"), arrays.get("face_vertices")
        if offsets is not None and vertices is not None:
            wrong = faces_wrong(offsets, vertices, epoch["vertex_count"])
            if wrong:
                report.add("surface.faces", f"{file}: the epoch {epoch['epoch_id']!r} of the surface {self.id!r} does not say what joins what: {wrong}.", file, f"{at}.arrays")
        if "face_entity_ids" in epoch:
            self.check_entities(epoch, at, entities, lives, end)
        if "face_population" in epoch:
            self.check_face_population(epoch, k, at)

    def check_face_population(self, epoch, k, at):
        """A large sheet's epoch (revision 2.0, step 5) names the population its faces are the
        members of, face f its row f (face_population): here its form, and that the epoch gives its
        faces' entities one way at most; against the population, once every domain is read
        (check_faces). Each is surface.entities."""
        report, file, named = self.report, self.file, epoch["face_population"]
        what = f"the epoch {epoch['epoch_id']!r} of the surface {self.id!r}"
        if "face_entity_ids" in epoch:
            said = "gives both face_entity_ids and face_population: its faces' entities one way"
            report.add("surface.entities", f"{file}: {what} {said}.", file, f"{at}.face_population")
            return
        keys = C.FACE_POPULATION_KEYS
        form = isinstance(named, dict) and set(named) == set(keys)
        if not (form and all(is_id(named[key]) for key in keys)):
            said = "gives face_population, which is an object of the id of a population"
            said += " (domain_id) and of one of its epochs (epoch_id), and nothing more"
            report.add("surface.entities", f"{file}: {what} {said}.", file, f"{at}.face_population")
            return
        self.face_populations[k] = named

    def check_faces(self, domains, declared, end):
        """A large sheet's faces against the population each epoch names (face_population), once
        every domain of the view is read, in whatever order the view lists them: a population of
        the view (one that is declared and not sound is said of itself), one of its epochs, of as
        many members as the epoch has faces, whose time holds the epoch's (the lead's answer 10);
        and, where the population is held, every member of that epoch's table alive throughout the
        epoch, as a face's declared entity is (the lane's choice). Then a face's id across the
        epochs (check_face_ids), a face's entity read from its population's table. Each is
        surface.entities."""
        report, file, members = self.report, self.file, {}
        for k, named in sorted(self.face_populations.items()):
            epoch, at = self.epoch_list[k], f"{self.at}.epochs[{k}].face_population"
            what = f"the epoch {epoch['epoch_id']!r} of the surface {self.id!r}"
            name = named["domain_id"]  # an id, held by check_face_population
            population = domains.get(name)
            if not isinstance(population, PopulationDomain):
                if name not in declared:
                    said = f"names for its faces the population {name!r}, which the view does"
                    said += " not declare"
                    report.add("surface.entities", f"{file}: {what} {said}.", file, at)
                continue
            theirs = population.epochs.get(named["epoch_id"])
            if theirs is None:
                said = f"names the epoch {named['epoch_id']!r} of the population {name!r}, which it"
                said += f" does not have ({sorted(population.epochs)})"
                report.add("surface.entities", f"{file}: {what} {said}.", file, at)
                continue
            if theirs["member_count"] != epoch["face_count"]:
                said = f"has {epoch['face_count']} faces, and the epoch {theirs['epoch_id']!r} of"
                said += f" the population {name!r} {theirs['member_count']} members: a face for"
                said += " each"
                report.add("surface.entities", f"{file}: {what} {said}.", file, at)
                continue
            start, stop = epoch["start_s"], epoch["end_s"]
            last = theirs["end_s"]
            inside = last is None or (stop is not None and stop <= last)
            if not (theirs["start_s"] <= start and inside):
                said = f"runs from {float(start)!r} to {stop!r}, outside the epoch"
                said += f" {theirs['epoch_id']!r} of the population {name!r},"
                said += f" [{float(theirs['start_s'])!r},"
                said += f" {theirs['end_s']!r}): its time lies inside it"
                report.add("surface.entities", f"{file}: {what} {said}.", file, at)
                continue
            self.faced[k] = name
            columns = population.table(theirs["epoch_id"]) if population.held else None
            if columns is None:
                continue  # the population's own problems are said of it
            limit = stop if stop is not None else end
            for row, number in enumerate(columns["numbers"]):
                birth, death = life_of(columns, row)[:2]
                late = death is not None and limit is not None and death < limit
                if (birth is not None and birth > start) or late:
                    said = f"has the member {C.member_id(name, number)!r} for its face {row}, which"
                    said += " is"
                    said += f" not alive throughout the epoch, [{float(start)!r}, {limit!r}): its"
                    said += f" lifetime is [{birth!r}, {death!r})"
                    report.add("surface.entities", f"{file}: {what} {said}.", file, at)
                    break
            else:
                members[k] = MemberNames(name, columns)
        self.check_face_ids(members)

    def check_entities(self, epoch, at, entities, lives, end):
        """The entity of each face (a sheet whose faces are entities): one declared entity for each face, each once, each
        alive throughout the epoch, [start_s, end_s) (the last's: to the run's end), compared
        exactly as numbers. A member of a population is no declared entity here: a large sheet
        names its population (face_population)."""
        report, file, named = self.report, self.file, epoch["face_entity_ids"]
        known = entities.declared if isinstance(entities, Known) else entities.__contains__
        if not (
            isinstance(named, list)
            and len(named) == epoch["face_count"]
            and all(isinstance(item, str) and known(item) for item in named)
            and len(set(named)) == len(named)
        ):
            report.add("surface.entities", f"{file}: the epoch {epoch['epoch_id']!r} of the surface {self.id!r} names in face_entity_ids one declared entity for each of its {epoch['face_count']} faces, each once.", file, f"{at}.face_entity_ids")
            return
        start, limit = epoch["start_s"], epoch["end_s"] if epoch["end_s"] is not None else end
        for entity in named:
            if entity not in lives:
                continue  # its lifetime cannot be read, which is said of the entity
            birth, death = lives[entity]
            if not ((birth is None or birth <= start) and (death is None or limit is None or death >= limit)):
                report.add("surface.entities", f"{file}: the face of {entity!r} in the epoch {epoch['epoch_id']!r} of the surface {self.id!r} is not alive throughout the epoch, [{float(start)!r}, {limit!r}): its lifetime is [{birth!r}, {death!r}).", file, f"{at}.face_entity_ids")
                return

    def __init__(self, data, at, report, index, file, used):
        super().__init__(data, at, report, index, file, used)
        # each epoch's face_population of a sound form, by the epoch's place
        self.face_populations = {}
        # each epoch whose face_population is held against its population (check_faces), by its
        # place: the population's id, the frame of a seam of junctions between its members
        self.faced = {}

    def check_face_ids(self, members):
        """A face's id keeps its meaning from one epoch to the next: where two epochs both list face ids and face entities,
        an id that stands in both names the same entity in both (said once for each later epoch, as surface.entities).
        A face's entity is its face_entity_ids', or its member's, where its epoch names a population
        that is held and the face is its member's (`members`: the members' ids of such an epoch, by
        the epoch's place). Nothing is held where an epoch lists either not, nor of vertex ids."""
        seen = {}  # a face id -> (the entity it names, the epoch that first gave it)
        for k, epoch in enumerate(self.epoch_list):
            ids, named = epoch.get("face_ids"), epoch.get("face_entity_ids")
            if k in members and isinstance(ids, list):
                named = [members[k][place] for place in range(len(ids))]
            if not (isinstance(ids, list) and isinstance(named, list) and len(named) == len(ids) and all(isinstance(item, str) for item in named)):
                continue
            pairs = list(zip(ids, named, strict=False))  # two lists of one length, held just above
            wrong = next(((face, entity) for face, entity in pairs if face in seen and seen[face][0] != entity), None)
            if wrong:
                first, given = seen[wrong[0]]
                self.report.add("surface.entities", f"{self.file}: the face id {wrong[0]!r} names {wrong[1]!r} in the epoch {epoch['epoch_id']!r} of the surface {self.id!r}, and {first!r} in its earlier epoch {given!r}: a face's id keeps its meaning, and what is new has an id of its own.", self.file, f"{self.at}.epochs[{k}].face_ids")
            for face, entity in pairs:
                seen.setdefault(face, (entity, epoch["epoch_id"]))


    def check_tracks(self, tracks):
        """Each epoch gives its vertices one way: its static array, or the entries of one track of kind surface that name
        it. Decided by the declarations alone (an array or a track that cannot be read is said by its own check)."""
        for k, epoch in enumerate(self.epoch_list):
            moving = sorted(name for name, track in tracks.items() if track.get("kind") == self.MOVING and track.get("domain_id") == self.id and any(isinstance(entry, dict) and entry.get("topology_epoch") == epoch["epoch_id"] for entry in (track["segments"] if isinstance(track.get("segments"), list) else [])))
            static = "vertices" in epoch["arrays"]
            if static + len(moving) != 1:
                ways = (["a static array"] if static else []) + [f"the track {name!r}" for name in moving]
                report = self.report
                report.add("surface.vertices", f"{self.file}: the epoch {epoch['epoch_id']!r} of the surface {self.id!r} gives its vertices {' and '.join(ways) if ways else 'no way'}: exactly one way, a static array (arrays.vertices) or one track of kind {self.MOVING} whose entries name it.", self.file, f"{self.at}.epochs[{k}].arrays")
        if self.data.get("flat") is True:
            self.check_flat()

    def check_flat(self):
        """A flat surface's vertices have one height: the z of every vertex of every epoch's static array, and of every
        unmasked vertex of every row of each entry of its track of kind surface, is one 64-bit number in its frame (+0 and
        -0 are one), said once, as surface.vertices. Only what can be read is held: an epoch's array, or an entry, whose
        values are not sound (said by its own check) holds nothing here, as the reader's validator reads no more. One pass
        over the numbers; nothing is made the size of the data."""
        height, width = None, len(C.COMPONENT_AXES["xyz"])
        found = []  # each set of vertices held: (its values, its mask or None, where it is)
        for k, epoch in enumerate(self.epoch_list):
            values = self.statics.get(epoch["epoch_id"], {}).get("vertices")
            if values is not None:
                found.append((values, None, f"{self.at}.epochs[{k}].arrays.vertices"))
        for track, item in self.entries:
            if track.get("kind") != self.MOVING or not (item["ruled"] and item["times"] is not None and item["sound"]):
                continue
            values = self.index.read(item["fitted"]["vertices"])
            mask = self.index.read(item["fitted"]["validity"]) if "validity" in item["fitted"] else None
            if values is None or ("validity" in item["fitted"] and (mask is None or any(flag > 1 for flag in mask))):
                continue  # what cannot be read, or a mask that is not 0 and 1, is said by its own check
            found.append((values, mask, f"{item['at']}.arrays.vertices"))
        for values, mask, where in found:
            for place in range(len(values) // width):
                if mask is not None and mask[place] == 0:
                    continue
                z = float(values[place * width + 2])
                if height is None:
                    height = z
                elif z != height:
                    self.report.add("surface.vertices", f"{self.file}: the surface {self.id!r} says it is flat, and its vertices lie at the heights {height!r} and {z!r} in its frame ({where}): a flat surface's vertices have one height, in every epoch and at every sample.", self.file, f"{self.at}.flat")
                    return


# ------------------------------------------------- populations (revision 2.0, step 5)


def declared_populations(view):
    """The ids of a view's domains of the kind population, by their declaration, sound or not: an
    id of a member's form for one of them is a member's (POPULATIONS.md, "A member's id")."""
    found = set()
    for item in section(view, "domains"):
        named = item.get("domain_id") if isinstance(item, dict) else None
        if is_id(named) and item.get("kind") == "population":
            found.add(named)
    return found


def population_of(text, populations):
    """The population of which `text` names a member by its form (the id before its first mark),
    where that is one of `populations`; else None. Whether its number is written the one way and
    stands in a table of the population is held apart (check_member_ids)."""
    parts = C.member_parts(text)
    return parts[0] if parts is not None and parts[0] in populations else None


class Known(dict):
    """The view's declared entities, by id; and, where an entity's id is taken, every id of a
    member's form for a population the view declares (answer 7). A place takes such an id by its
    form; whether its number is written the one way and stands in its population's tables is held
    once, as entity.id (check_member_ids). `declared` tells a declared entity from a member."""

    def __init__(self, declared=(), populations=()):
        super().__init__(declared)
        self.populations = frozenset(populations)

    def __contains__(self, key):
        if not isinstance(key, str):
            return False
        return dict.__contains__(self, key) or population_of(key, self.populations) is not None

    def declared(self, key):
        return isinstance(key, str) and dict.__contains__(self, key)


class Lives(dict):
    """Each sound entity's lifetime (birth_s, death_s), by id; and a member's, read from its
    population's tables where the population is held (PopulationDomain.held). A member of a
    population that is not held has no lifetime that can be read, as an entity that is not sound
    has none."""

    def __init__(self):
        super().__init__()
        self.populations = {}  # each population held, by id

    def member(self, key):
        parts = C.member_parts(key)
        domain = self.populations.get(parts[0]) if parts is not None else None
        number = C.member_number(parts[1]) if domain is not None else None
        return domain.life(number) if number is not None else None

    def get(self, key, default=None):
        if isinstance(key, str) and dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        found = self.member(key)
        return default if found is None else found

    def __contains__(self, key):
        return self.get(key) is not None

    def __getitem__(self, key):
        found = self.get(key)
        if found is None:
            raise KeyError(key)
        return found


def stands_in(numbers, number):
    """The row of `number` in a table's numbers (strictly increasing), by bisection; None where
    it is not there."""
    k = bisect.bisect_left(numbers, number)
    return k if k < len(numbers) and numbers[k] == number else None


def table_wrong(columns, epoch, end):
    """What is wrong with the values of one epoch's table of a population (POPULATIONS.md, answer
    8), in words, or None, held in this order: its numbers increase strictly; each flag is 0 or 1;
    a member both born and retired within the run is born strictly before its death; a member's
    parent is not its own number; and every member is alive at some time in the epoch, [start_s,
    end_s) (a null end_s: the run's end, `end`, which is in it; None where it cannot be read).
    `columns`: by role, each a sequence of the epoch's rows as read, `numbers` among them and each
    other column with the one it pairs with. A birth or a death that is not finite is said as
    value.finite, where its array is read. One pass for each rule; nothing is made the size of the
    table. The reader's validator holds the same (tableWrong)."""
    numbers = columns["numbers"]
    for k in range(1, len(numbers)):
        if not numbers[k] > numbers[k - 1]:
            said = f"{numbers[k - 1]} at row {k - 1} and {numbers[k]} at row {k}"
            return f"its numbers do not increase strictly: {said}"
    for _, flag in (*C.POPULATION_PAIRS, C.SEAM_PAIR):
        values = columns.get(flag) or ()
        bad = next((k for k, value in enumerate(values) if value > 1), None)
        if bad is not None:
            return f"its {flag} at row {bad} is {values[bad]}: a flag is 0 or 1"
    born, birth = columns.get("born"), columns.get("birth_s")
    retired, death = columns.get("retired"), columns.get("death_s")
    if born is not None and retired is not None:
        both = (k for k in range(len(numbers)) if born[k] and retired[k])
        bad = next((k for k in both if not birth[k] < death[k]), None)
        if bad is not None:
            said = f"is born at {birth[bad]!r} and retired at {death[bad]!r}"
            return f"the member {numbers[bad]} {said}: a birth is strictly before its death"
    has, parent = columns.get("has_parent"), columns.get("parent")
    if has is not None:
        bad = next((k for k in range(len(numbers)) if has[k] and parent[k] == numbers[k]), None)
        if bad is not None:
            return f"the member {numbers[bad]} is its own parent"
    # A junction's two ends in one population are two members (answer 10); a seam's two places
    # are not one place, compared as numbers (+0 and -0 are one), as a segment's two ends are.
    first, second = columns.get("from"), columns.get("to")
    if first is not None and second is not None:
        bad = next((k for k in range(len(numbers)) if first[k] == second[k]), None)
        if bad is not None:
            said = f"has both its ends at the member {first[bad]}"
            return f"the junction {numbers[bad]} {said}: a junction joins two different members"
    has, seam, size = columns.get("has_seam"), columns.get("seam"), 3 * C.SEAM_ENDS
    if has is not None:
        one = (k for k in range(len(numbers)) if has[k])
        start = (size * k for k in one)
        same = (at // size for at in start if seam[at : at + 3] == seam[at + 3 : at + size])
        bad = next(same, None)
        if bad is not None:
            return f"the seam of the junction {numbers[bad]} has its two places at one place"
    for k in range(len(numbers)):
        if not alive_in(epoch, end, columns, k):
            return f"the member {numbers[k]} is alive at no time of the epoch"
    return None


def alive_in(epoch, end, columns, k):
    """Whether the member of row k of a table (`columns`) is alive at some time in an epoch,
    [start_s, end_s) (a null end_s: to the run's end, `end`, which is in it; None where it cannot
    be read), compared as 64-bit numbers."""
    born, birth = columns.get("born"), columns.get("birth_s")
    retired, death = columns.get("retired"), columns.get("death_s")
    start, stop = float(epoch["start_s"]), epoch["end_s"]
    low = max(start, float(birth[k])) if born is not None and born[k] else start
    alive = retired is None or not retired[k] or low < death[k]
    return alive and (low < stop if stop is not None else end is None or low <= end)


def life_of(columns, k):
    """A member's birth, death and parent, as row k of a table gives them: each None where its flag
    is 0 or its pair is not given (born at the run's start, there at its end, no parent)."""
    out = []
    for value, flag in C.POPULATION_PAIRS:
        flags = columns.get(flag)
        out.append(float(columns[value][k]) if flags is not None and flags[k] == 1 else None)
    return tuple(out)


def ends_of(columns, k):
    """A junction's two ends, as row k of a table gives them by its columns: each None where its
    column is not given (a constant end, or no junction)."""
    return tuple(columns[end][k] if end in columns else None for end in C.JUNCTION_ENDS)


def tables_wrong(tables, end):
    """What is wrong across the epochs' tables of a population, in words, or None, held in this
    order: a member that stands in two epochs has the same birth, death and parent in both (the
    same flag, and where it is 1 the same number, compared as numbers); a member is listed in the
    table of every epoch it is alive at some time in (who is in an epoch's table: every member alive
    at some time in it), so that a member's life read from the epoch in force at a time is its life;
    and every parent is a number of the population, of some epoch's table. `tables`: [(epoch,
    columns)] in the epochs' order, each one table_wrong holds sound, so that its numbers increase
    strictly: a member is found in another epoch by bisection. `end`: the run's end, as table_wrong
    takes it. The reader's validator holds the same (tablesWrong)."""
    for e, (epoch, columns) in enumerate(tables):
        for k, number in enumerate(columns["numbers"]):
            for earlier, other in tables[:e]:
                found = stands_in(other["numbers"], number)
                if found is None:
                    continue
                same = life_of(other, found) == life_of(columns, k)
                if not (same and ends_of(other, found) == ends_of(columns, k)):
                    both = f"{earlier['epoch_id']!r} and {epoch['epoch_id']!r}"
                    said = "with another birth, death, parent or end in one"
                    return f"the member {number} stands in the epochs {both} {said}"
                break
    for epoch, columns in tables:
        for k, number in enumerate(columns["numbers"]):
            for later, other in tables:
                listed = stands_in(other["numbers"], number) is not None
                if later is not epoch and not listed and alive_in(later, end, columns, k):
                    said = f"is alive at some time in the epoch {later['epoch_id']!r}, whose table"
                    said += " does not list it"
                    return f"the member {number} of the epoch {epoch['epoch_id']!r} {said}"
    for epoch, columns in tables:
        has, parent = columns.get("has_parent"), columns.get("parent")
        for k in range(len(has or ())):
            found = (stands_in(other["numbers"], parent[k]) for _, other in tables)
            if has[k] and all(row is None for row in found):
                said = f"has the parent {parent[k]}, which is no number of the population"
                number = columns["numbers"][k]
                return f"the member {number} of the epoch {epoch['epoch_id']!r} {said}"
    return None


class PopulationDomain(Domain):
    """A population (populations@1; POPULATIONS.md): many like bodies, each a member, an entity
    declared as a row of a table in each of the population's epochs, and lying on the entity axis
    of the population's tracks. It has no frame of its own. Its entity is the population as a whole,
    a declared entity of the instance kind context, and `of` says what each member is.

    Each epoch's table (check_epochs) is held to its form (each column a static array over
    [entity] in one chunk, of member_count rows: check_statics, population.table) and, where every
    column it gives is read, to its values (table_wrong); then the tables across the epochs
    (tables_wrong). The population is held (`held`) where nothing of any of it is wrong: then a
    member's life and whether a number is the population's are read from its tables, by bisection
    on each epoch's numbers, and nothing is made for each member. A track of the population holds
    each of its entries against the epoch it names (check_entry)."""

    KIND = "population"
    CAPABILITY = C.DOMAIN_CAPABILITY["population"]
    ELEMENTS = {}  # its members lie on its tracks' entity axis, which is no domain's element axis
    STATICS = {
        role: {
            "dtype": dtype,
            "axes": C.POPULATION_COLUMN_AXES.get(role, ("entity",)),
            "rows": lambda epoch: epoch["member_count"],
            "required": role == "numbers",
            "code": "population.table",
            "words": f"column {role}",
            # a seam's two places of three numbers, after its rows
            **({"tail": (C.SEAM_ENDS, 3)} if role in C.POPULATION_COLUMN_AXES else {}),
        }
        for role, dtype in C.POPULATION_COLUMNS.items()
    }
    PLACED = "a declared entity of the instance kind context"  # what domain.field says it names

    def __init__(self, data, at, report, index, file, used):
        self.data, self.at, self.id = data, at, data["domain_id"]
        self.entity, self.frame = data["entity_id"], None  # a population has no frame of its own
        count = "member_count"
        counted = [{**epoch, count: int(epoch[count])} for epoch in data["epochs"]]
        self.epoch_list = counted
        self.epochs = {epoch["epoch_id"]: epoch for epoch in counted}
        self.report, self.index, self.file, self.used = report, index, file, used
        self.statics, self.entries = {}, []
        self.tables = []  # [(epoch, columns)] in the epochs' order, once the population is held
        self.held = False

    def table(self, epoch_id):
        """The columns of an epoch's table, by role, once the population is held; else None."""
        found = (columns for epoch, columns in self.tables if epoch["epoch_id"] == epoch_id)
        return next(found, None)

    @classmethod
    def sound(cls, data, entities, frames, start, end):
        """Its entity a declared entity (not a member) of the instance kind context; `of`, a type
        of the namespaced form and a label in words; its epochs in order inside the run, each with
        a member_count from 1 to the limit and an object of its table's arrays."""
        named = data.get("entity_id")
        entity = dict.get(entities, named) if isinstance(named, str) else None
        good = isinstance(entity, dict) and entity.get("instance_kind") == "context"
        of = data.get("of")
        good = good and isinstance(of, dict) and isinstance(of.get("type"), str)
        good = good and re.fullmatch(C.NAMESPACED_PATTERN, of["type"]) is not None
        good = good and is_text(of.get("label"))

        def counted(epoch):
            count = epoch.get("member_count")
            whole = C.whole(count) and 1 <= count <= C.POPULATION_LIMIT
            return whole and isinstance(epoch.get("arrays"), dict)

        return bool(good) and epochs_in_order(data.get("epochs"), start, end, counted)

    @classmethod
    def wants(cls):
        limit = f"{C.POPULATION_LIMIT:,}"
        return (
            f"a member_count from 1 to {limit} and its table's arrays (arrays); and of, what each"
            " member is: a type written <namespace>.<word> and a label in words (a population has"
            " no frame of its own)"
        )

    def check_epochs(self, entities, lives, end):
        """Each epoch's table: the columns it gives, numbers among them and each other with its
        pair, a junction's only where it joins, and none of no name; each column held to its form;
        and where all that is sound and each column is read, its values (table_wrong). Then the
        tables across the epochs (tables_wrong). The population is held where nothing is wrong."""
        tables, whole, file = [], True, self.file
        joining = "joins" in self.data
        for k, epoch in enumerate(self.epoch_list):
            at, named = f"{self.at}.epochs[{k}].arrays", epoch["arrays"]
            what = f"the epoch {epoch['epoch_id']!r} of the population {self.id!r}"
            stray = [role for role in named if role not in C.POPULATION_COLUMNS]
            pairs = (*C.POPULATION_PAIRS, C.SEAM_PAIR)
            unpaired = [(a, b) for a, b in pairs if (a in named) != (b in named)]
            wrong = []
            if stray:
                columns = ", ".join(C.POPULATION_COLUMNS)
                said = f"gives {', '.join(map(repr, stray))}, which is no column of a table"
                wrong.append(f"{said} ({columns})")
            if "numbers" not in named:
                wrong.append("gives no numbers")
            if unpaired:
                pairs = " and ".join(f"one of {a} and {b} without the other" for a, b in unpaired)
                wrong.append(f"gives {pairs}")
            # A large sheet's junctions (answer 10): their columns in a population that joins, and
            # each of its ends given exactly one way, its column or its constant on the domain.
            junction = [role for role in C.JUNCTION_COLUMNS if role in named]
            if junction and not joining:
                said = f"gives {', '.join(junction)}, which only a population of junctions gives"
                wrong.append(f"{said} (one that says joins)")
            for side, constant in C.JUNCTION_ENDS.items() if joining else ():
                if (side in named) == (constant in self.data):
                    ways = "both by its column and by" if side in named else "neither by its column"
                    ways += "" if side in named else " nor by"
                    said = f"gives the end {side} of its junctions {ways} {constant}: one way"
                    wrong.append(said)
            for words in wrong:
                self.report.add("population.table", f"{file}: {what} {words}.", file, at)
            columns = self.check_statics(epoch, k)
            if wrong or any(values is None for values in columns.values()):
                whole = False
                continue
            said = table_wrong(columns, epoch, end)
            if said:
                words = f"{file}: the table of {what}: {said}."
                self.report.add("population.table", words, file, at)
                whole = False
                continue
            tables.append((epoch, columns))
        said = tables_wrong(tables, end) if whole else None
        if said:
            words = f"{file}: the tables of the population {self.id!r}: {said}."
            self.report.add("population.table", words, file, f"{self.at}.epochs")
        if whole and not said:
            self.tables, self.held = tables, True

    def find(self, number):
        """(columns, row) of the first epoch in order whose table lists the number, once held;
        else None."""
        for _, columns in self.tables:
            k = stands_in(columns["numbers"], number)
            if k is not None:
                return columns, k
        return None

    def life(self, number):
        """(birth_s, death_s) of the member of that number, as the first epoch in order that lists
        it gives them (tables_wrong holds every other the same): None for a birth at the run's
        start or a death at its end; None in place of both where no table lists it."""
        found = self.find(number)
        return None if found is None else life_of(*found)[:2]

    def changes(self):
        """Whether any member is born or retired within the run (its flag 1), once held."""
        tables = [columns for _, columns in self.tables]
        flags = (columns.get(flag) or () for columns in tables for flag in ("born", "retired"))
        return any(any(values) for values in flags)

    def check_joins(self, domains, declared, entities):
        """A population of junctions (a large sheet's, answer 10), once every domain of the view is
        read, in whatever order the view lists them: `joins` names a population the view declares,
        not itself (one that is declared and not sound is said of itself); a constant end
        (from_entity_id, to_entity_id) is given only where it joins, and names a declared entity,
        not a member; and, where both populations are held, every number of its `from` and `to`
        columns is a number of the population it joins. A population that does not join gives
        neither constant. Each is population.table."""
        report, file, data = self.report, self.file, self.data
        what = f"the population {self.id!r}"
        constants = [key for key in C.JUNCTION_ENDS.values() if key in data]
        self.joined = None
        if "joins" not in data:
            given = [*constants, *([C.SEAM_ORIGIN] if C.SEAM_ORIGIN in data else [])]
            if given:
                said = f"gives {', '.join(given)}, which only a population of junctions gives"
                said += " (one that says joins)"
                report.add("population.table", f"{file}: {what} {said}.", file, self.at)
            return
        name = data["joins"]
        joined = domains.get(name) if isinstance(name, str) else None
        ours = is_id(name) and (isinstance(joined, PopulationDomain) or name in declared)
        if not (ours and name != self.id):
            said = f"joins {name!r}: a population of junctions joins another population the view"
            said += " declares"
            report.add("population.table", f"{file}: {what} {said}.", file, f"{self.at}.joins")
            joined = None
        self.joined = name if isinstance(joined, PopulationDomain) else None
        known = entities.declared if isinstance(entities, Known) else entities.__contains__
        for key in constants:
            if not (isinstance(data[key], str) and known(data[key])):
                said = f"gives {key} {data[key]!r}, which is no declared entity: a constant end of"
                said += " its"
                said += " junctions is one declared entity"
                report.add("population.table", f"{file}: {what} {said}.", file, f"{self.at}.{key}")
        if not (self.held and isinstance(joined, PopulationDomain) and joined.held):
            return  # what of either is not held is said of it
        for epoch, columns in self.tables:
            for end in (end for end in C.JUNCTION_ENDS if end in columns):
                stray = (k for k, number in enumerate(columns[end]) if joined.find(number) is None)
                row = next(stray, None)
                if row is not None:
                    said = f"has the junction {columns['numbers'][row]} in its epoch"
                    said += f" {epoch['epoch_id']!r}"
                    said += f" with its end {end} at {columns[end][row]}, which is no number of the"
                    said += f" population {name!r} it joins"
                    where = f"{self.at}.epochs"
                    report.add("population.table", f"{file}: {what} {said}.", file, where)
                    return

    def check_seams(self, domains):
        """A population of junctions that gives seams (revision 2.0, step 6), once every surface's
        faces are held (check_faces): their places are in the frame of the surface whose faces are
        the members of the population it joins (the lead, 9 December 2026), so some surface's
        epoch names that population as its face_population; and they carry the origin it states
        once, seam_origin (origin.kind for its form), given where an epoch's table gives seam and
        only there (agreed by the lead, 9 December 2026). population.table. The frame is not
        judged where the population it joins is not sound (said of it, or of the joins), nor
        where a surface's face_population is wrong (said of the surface: one fault, one code)."""
        if "joins" not in self.data:
            return  # a seam_origin there is said with the constant ends (check_joins)
        report, file, data, what = self.report, self.file, self.data, f"the population {self.id!r}"
        seams = any(C.SEAM_PAIR[0] in epoch["arrays"] for epoch in self.epoch_list)
        where = f"{self.at}.{C.SEAM_ORIGIN}"
        if seams != (C.SEAM_ORIGIN in data):
            said = "gives seams and no seam_origin" if seams else "gives seam_origin and no seam"
            said += ": the origin its seams carry is given where its tables give seams, and"
            said += " there only"
            report.add("population.table", f"{file}: {what} {said}.", file, where)
            return
        if not seams:
            return
        origin(report, data[C.SEAM_ORIGIN], file, where)
        name = self.joined
        if name is None:
            return
        given = [
            (domain, k)
            for domain in domains.values()
            if isinstance(domain, SurfaceDomain)
            for k, epoch in enumerate(domain.epoch_list)
            if "face_population" in epoch
        ]
        if any(k not in domain.faced for domain, k in given):
            return
        if not any(domain.faced[k] == name for domain, k in given):
            said = "gives seams, whose places are in the frame of the surface whose faces are the"
            said += f" members of {name!r}, and no surface's faces are"
            report.add("population.table", f"{file}: {what} {said}.", file, f"{self.at}.joins")

    def check_entry(self, track, item, support):
        """A population's track's entry against the epoch it names: one of the population's,
        holding the entry's segment (`support`, None where it cannot be read), and each of its
        arrays with the epoch's member_count places along entity. The epoch, or None with the
        problem said (population.track)."""
        report, file, at = self.report, self.file, item["at"]
        name, segment, named = item["track"], item["segment"], item["entry"].get("topology_epoch")
        epoch = self.epochs.get(named) if isinstance(named, str) else None
        if epoch is None:
            said = f"names the epoch {named!r} for {segment!r}, which its population {self.id!r}"
            said += f" does not have ({sorted(self.epochs)})"
            where = f"{at}.topology_epoch"
            report.add("population.track", f"{file}: the track {name!r} {said}.", file, where)
            return None
        if support is not None and not inside_epoch(support, epoch):
            ends = "" if support["end_inclusive"] else " (its end excluded)"
            said = f"runs from {float(support['start_s'])!r} to {float(support['end_s'])!r}{ends},"
            said += f" outside its epoch {epoch['epoch_id']!r}"
            words = f"{file}: the segment {segment!r} of the track {name!r} {said}."
            report.add("population.track", words, file, f"{at}.topology_epoch")
            return None
        count = epoch["member_count"]
        for role, key in item["fitted"].items():
            places = self.index.arrays[key]["shape"][1]
            if places != count:
                said = f"has {places} places along entity in {segment!r}, and its epoch"
                said += f" {epoch['epoch_id']!r} has {count} members"
                words = f"{file}: the array {key!r} of the track {name!r} {said}."
                report.add("population.track", words, file, f"{at}.arrays.{role}")
                return None
        return epoch


class MemberNames:
    """The ids of the members of one epoch's table, by their place, made one at a time where a
    sentence names one (`names[place]`); a place where the table is not held."""

    def __init__(self, population, columns):
        self.population, self.numbers = population, columns["numbers"] if columns else None

    def __getitem__(self, place):
        if self.numbers is None:
            return f"the member at place {place}"
        return C.member_id(self.population, self.numbers[place])


# The kinds of domain this reader reads, by their `kind`: a later kind is one class above and one entry here.
DOMAINS = {kind.KIND: kind for kind in (CurveDomain, SurfaceDomain, PopulationDomain)}
assert set(DOMAINS) == set(C.DOMAIN_KINDS), "every kind of domain of the name table has its class"
# Each element axis of every kind: (its kind's class, its entry of the kind's ELEMENTS).
ELEMENT_AXES = {axis: (kind, spec) for kind in DOMAINS.values() for axis, spec in kind.ELEMENTS.items()}


def elements_words(axis):
    """The elements of an axis in words: a curve's points; a track's entities."""
    return ELEMENT_AXES[axis][1]["words"] if axis in ELEMENT_AXES else "its entities"


def check_domains(
    report, view, index, entities, lives, frames, file, start, end, used, required, example=False
):
    """The domains of a view: each one's declaration and epochs (Domain.sound), and the capability its kind needs, decided
    by its kind alone; then the static arrays and the kind's own rules of each sound one's epochs. Returns {id: Domain}
    of the sound ones. A population (revision 2.0, step 5) has its members' type held to the
    engine's own names as an entity's is, each held one is given to `lives`, a run any of whose
    members is born or retired within it needs lifetimes@1, as an entity's lifetime does, and one
    that joins another (a large sheet's junctions) needs junctions@1. Then a large sheet's faces
    and junctions are held against the populations they name (check_faces, check_joins)."""
    domains, seen = {}, set()
    if not isinstance(view.get("domains"), list):
        return domains  # a required section, said with the others (check_run)
    for d, data in enumerate(view["domains"]):
        at = f"domains[{d}]"
        if not (isinstance(data, dict) and is_id(data.get("domain_id")) and data["domain_id"] not in seen):
            report.add("domain.field", f"{file}: the domain at {at} has no id of its own.", file, at)
            continue
        seen.add(data["domain_id"])
        kind = DOMAINS.get(data["kind"]) if isinstance(data.get("kind"), str) else None
        if kind is not None and kind.CAPABILITY is not None and kind.CAPABILITY not in required:
            report.add("capability.undeclared", f"{file}: the domain {data['domain_id']!r} is a {kind.KIND}, which needs {kind.CAPABILITY}, and the run does not require it.", file, f"{at}.kind")
        name = data["domain_id"]
        if kind is PopulationDomain and "joins" in data and C.JUNCTIONS_CAPABILITY not in required:
            # A population of junctions needs what a junction's relationships need (the lane's
            # choice).
            said = "joins another, a population of junctions, which needs"
            said += f" {C.JUNCTIONS_CAPABILITY}, and the run does not require it"
            words = f"{file}: the population {name!r} {said}."
            report.add("capability.undeclared", words, file, f"{at}.joins")
        if kind is None or not kind.sound(data, entities, frames, start, end):
            wants = kind.wants() if kind is not None else "what its kind asks"
            placed = (kind or Domain).PLACED
            said = f"needs a kind of {', '.join(DOMAINS)}, {placed}, and its topology epochs in"
            said += " time order inside the run with no gap and no overlap, each with an id of its"
            said += f" own, start_s, end_s (null: the run's end, the last only) and {wants}"
            report.add("domain.field", f"{file}: the domain {name!r} {said}.", file, at)
            continue
        domain = kind(data, at, report, index, file, used)
        domains[domain.id] = domain
        if kind is PopulationDomain:
            what = "type of a population's members"
            types = C.CELLS_ENTITY_TYPES
            reserved(report, data["of"]["type"], types, example, what, file, f"{at}.of.type")
        domain.check_epochs(entities, lives, end)
        if kind is PopulationDomain and domain.held:
            lives.populations[domain.id] = domain
            if domain.changes() and C.LIFETIME_CAPABILITY not in required:
                said = "has members born or retired within the run, which needs"
                said += f" {C.LIFETIME_CAPABILITY}, and the run does not require it"
                words = f"{file}: the population {domain.id!r} {said}."
                report.add("capability.undeclared", words, file, at)
    # A large sheet (revision 2.0, step 5): a surface's faces against the population they are the
    # members of, and junctions against the population they join, once every domain is read.
    declared = declared_populations(view)
    for domain in domains.values():
        if isinstance(domain, SurfaceDomain):
            domain.check_faces(domains, declared, end)
        elif isinstance(domain, PopulationDomain):
            domain.check_joins(domains, declared, entities)
    # A seam's frame, once every surface's faces are held, whatever the order of the domains.
    for domain in domains.values():
        if isinstance(domain, PopulationDomain):
            domain.check_seams(domains)
    return domains


# ------------------------------------------------- fields given by a rule (revision 2.0, step 3)


def field_needs(field):
    """The capabilities a field needs of its reader, decided by its declaration alone, sound or not:
    field_rule@1 wherever one of its epochs gives the key `rule`, and field_grid@1 wherever one
    gives the key `grid`, whatever they give."""
    epochs = field.get("epochs") if isinstance(field, dict) else None
    listed = [e for e in epochs if isinstance(e, dict)] if isinstance(epochs, list) else []
    needs = {C.FIELD_RULE_CAPABILITY} if any("rule" in e for e in listed) else set()
    return needs | ({C.FIELD_GRID_CAPABILITY} if any("grid" in e for e in listed) else set())


def number_kind(value):
    """What a rule's value is as a number: "finite" (a finite 64-bit number), "infinite" (a number
    of JSON that is not finite: too large for 64 bits), or None (no number: true and false none)."""
    if C.number(value):
        return "finite"
    return "infinite" if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# Every field of a rule's forms, and of its region's kinds, in the table's order: a field of
# another form, or of another kind, is no field of this one.
RULE_FIELDS = tuple(dict.fromkeys(key for spec in C.RULE_FORMS.values() for key in spec["fields"]))
REGION_FIELDS = tuple(dict.fromkeys(name for names in C.REGION_KINDS.values() for name in names))
# What the quantity of a field does not give: a sign is not a field's; sampled_from is said of a
# quantity of an entity; a summary of a population's (revision 2.0, step 5). Nor is a field of a
# category. A vector field (`components`) is field_vector@1's, proposed and not designed, and is
# refused by that name. Members are a grid's alone: a rule gives one number at a place, so a field
# with members gives every epoch on a grid.
FIELD_NOT = ("directed", "sampled_from", "summary")


def grid_problems(grid):
    """What is wrong with an epoch's grid (FIELDS.md, "An epoch given on a grid"), each (code,
    words), in this order: a key a grid does not give; its shape, three whole numbers from 1 with
    fewer than C.GRID_LIMIT values in all; its low corner, three numbers; its spacing, three
    numbers above 0; values_at, cell or node; between, on nodes only and then one of sample_only
    and linear; basis in words, with linear only; arrays, an object whose one key may be present,
    an array's id. A number of JSON that is not finite is value.finite, and nothing more of it is
    held. The reader's validator holds the same, in the same order (src/spatial/check.js,
    gridProblems). Whether present is a sound mask is held where the run's index is read."""
    if not isinstance(grid, dict):
        return [("field.grid", "is not an object")]
    out = []
    stray = [key for key in grid if key not in C.GRID_KEYS]
    if stray:
        said = f"gives {', '.join(map(str, stray))}, which a grid does not give"
        out.append(("field.grid", said))
    shape = grid.get("shape")
    whole = isinstance(shape, list) and len(shape) == 3
    whole = whole and all(C.whole(n) and n >= 1 for n in shape)
    if not whole:
        out.append(("field.grid", "has no shape of three whole numbers from 1 (x, y and z)"))
    elif math.prod(int(n) for n in shape) >= C.GRID_LIMIT:
        said = f"has {math.prod(int(n) for n in shape):,} values, and a grid has fewer than"
        out.append(("field.grid", f"{said} {C.GRID_LIMIT:,}"))
    for name, positive in (("low", False), ("spacing", True)):
        wrong = numbers_wrong(grid.get(name), "triple", name)
        if wrong:
            out.append(("field.grid", wrong[1]) if wrong[0] == "field.rule" else wrong)
        elif positive and not all(float(n) > 0 for n in grid[name]):
            out.append(("field.grid", f"has a {name} that is not above 0 along every axis"))
    at = grid.get("values_at")
    if at not in C.GRID_VALUES_AT:
        said = f"gives its values at {at!r}, not at a {' or a '.join(C.GRID_VALUES_AT)}"
        out.append(("field.grid", said))
    between, basis = grid.get("between"), grid.get("basis")
    if at == "node" and between not in C.GRID_BETWEEN:
        said = f"gives its values at nodes and the field between them as {between!r}"
        out.append(("field.grid", f"{said}, not one of {', '.join(C.GRID_BETWEEN)}"))
    elif at == "cell" and "between" in grid:
        out.append(("field.grid", "gives its values for cells and says what lies between nodes"))
    if between == "linear" and at == "node" and not is_text(basis):
        out.append(("field.grid", "is linear between its nodes and gives no basis in words"))
    elif "basis" in grid and not (between == "linear" and at == "node"):
        out.append(("field.grid", "gives a basis, which only a grid linear between its nodes has"))
    arrays = grid.get("arrays", {})
    good = isinstance(arrays, dict) and all(key in C.GRID_STATICS for key in arrays)
    if not (good and all(is_id(arrays[key]) for key in arrays)):
        said = f"gives arrays that are not {' and '.join(C.GRID_STATICS)}, an array's id"
        out.append(("field.grid", said))
    return out


def numbers_wrong(value, kind, what):
    """What is wrong with a rule's number, or its three numbers (`kind`: "number", "triple" or
    "unit"), as (code, words), or None: not a number, or not three (field.rule); a number of JSON
    that is not finite (value.finite, and nothing more); three that are not a unit vector, within
    rule 7's bound (unit.norm)."""
    if kind == "number":
        found = number_kind(value)
        if found is None:
            return ("field.rule", f"its {what} is not a number")
        return ("value.finite", f"its {what} is not finite") if found == "infinite" else None
    if not (isinstance(value, list) and len(value) == 3 and all(map(number_kind, value))):
        return ("field.rule", f"its {what} is not three numbers")
    if any(number_kind(item) == "infinite" for item in value):
        return ("value.finite", f"its {what} holds a number that is not finite")
    bound, norm = C.UNIT_NORM_BOUND["json"], norm_of(value)
    if kind == "unit" and abs(norm - 1.0) > bound:
        return ("unit.norm", f"its {what} has the norm {norm!r}, further from 1 than {bound}")
    return None


def rule_problems(rule):
    """What is wrong with an epoch's rule, each (code, words), in this order: its form, a field of
    another form, each of its form's fields; its region's kind, a field of another kind, each corner
    of a box, and a box whose low is not below its high in every part (held only where its six
    numbers are finite). Its origin is its caller's (origin.kind). The reader's validator holds the
    same, in the same order (src/spatial/check.js, ruleProblems)."""
    if not isinstance(rule, dict):
        return [("field.rule", "is not an object")]
    out = []
    form = rule.get("form")
    spec = C.RULE_FORMS.get(form) if isinstance(form, str) else None
    if spec is None:
        out.append(("field.rule", f"is of the form {form!r}, not one of {', '.join(C.RULE_FORMS)}"))
    else:
        stray = [name for name in RULE_FIELDS if name in rule and name not in spec["fields"]]
        if stray:
            out.append(("field.rule", f"is a {form} and gives {', '.join(stray)}, of another form"))
        for name, kind in spec["fields"].items():
            wrong = numbers_wrong(rule.get(name), kind, name)
            if wrong:
                out.append(wrong)
    region = rule.get("region")
    kind = region.get("kind") if isinstance(region, dict) else None
    if not (isinstance(kind, str) and kind in C.REGION_KINDS):
        out.append(("field.rule", f"has no region of the kind {' or '.join(C.REGION_KINDS)}"))
        return out
    stray = [name for name in REGION_FIELDS if name in region and name not in C.REGION_KINDS[kind]]
    if stray:
        out.append(("field.rule", f"has a region {kind} that gives {', '.join(stray)}"))
    corners = []
    for name in C.REGION_KINDS[kind]:
        wrong = numbers_wrong(region.get(name), "triple", f"region's {name}")
        if wrong:
            out.append(wrong)
        corners.append(None if wrong else [float(item) for item in region[name]])
    if corners and all(corners) and not all(a < b for a, b in zip(*corners, strict=True)):
        out.append(("field.rule", "has a box whose low is not below its high in every part"))
    return out


def check_fields(report, view, entities, frames, file, start, end, required):
    """The fields of a view (FIELDS.md), each in this order: the capability it needs, decided by its
    declaration alone (capability.undeclared); its id, label, entity and frame (field.field); its
    quantity, held by the code that holds a quantity track's (quantity_sound: quantity.field), and
    what a field does not give (field.field: a sign, sampled_from, a summary, a category's role,
    members beside a rule, and components by the name field_vector@1); its epochs, held as a
    domain's are (epochs_in_order), each giving exactly one of rule and grid (field.epoch); the
    rule of each epoch that gives a rule (rule_problems; its origin, origin.kind), and the grid of
    each that gives a grid (grid_problems: field.grid).
    Returns (declared, sound): each field with an id of its own, by id (a quantity's sampled_from
    names one of them); and the ids of those with nothing wrong, which a reader evaluates."""
    declared, sound = {}, set()
    for f, field in enumerate(section(view, "fields")):
        at = f"fields[{f}]"
        for need in sorted(field_needs(field) - required):
            way = "by a rule" if need == C.FIELD_RULE_CAPABILITY else "on a grid"
            says = f"{file}: the field at {at} has an epoch given {way}, which needs {need}"
            says += ", and the run does not require it."
            report.add("capability.undeclared", says, file, at)
        named = field.get("field_id") if isinstance(field, dict) else None
        if not (is_id(named) and named not in declared):
            says = "has no id of its own among the view's fields"
            report.add("field.field", f"{file}: the field at {at} {says}.", file, at)
            continue
        name, good = named, True
        declared[name] = field
        placed = isinstance(field.get("entity_id"), str) and field["entity_id"] in entities
        placed = placed and isinstance(field.get("frame_id"), str)
        placed = placed and (field["frame_id"] == "world" or field["frame_id"] in frames)
        if not (is_text(field.get("label")) and placed):
            says = "needs a label in words, a declared entity (its medium), and a declared frame"
            report.add("field.field", f"{file}: the field {name!r} {says} or world.", file, at)
            good = False
        quantity = field.get("quantity")
        if not quantity_sound(quantity):
            says = f"{file}: the quantity of the field {name!r} {QUANTITY_WORDS}."
            report.add("quantity.field", says, file, f"{at}.quantity")
            good = False
        given = [key for key in FIELD_NOT if isinstance(quantity, dict) and key in quantity]
        if isinstance(quantity, dict) and quantity.get("role") == "categorical":
            given.append("the role categorical")
        epochs = field.get("epochs")
        listed = [e for e in epochs if isinstance(e, dict)] if isinstance(epochs, list) else []
        ruled = any("rule" in e for e in listed)
        if isinstance(quantity, dict) and "members" in quantity and ruled:
            given.append("members, and an epoch given by a rule, which gives one number at a place")
        if given:
            says = "a field is a number at a place, or its members' numbers on a grid, in its unit"
            words = f"{file}: the quantity of the field {name!r} gives {', '.join(given)}: {says}."
            report.add("field.field", words, file, f"{at}.quantity")
            good = False
        if isinstance(quantity, dict) and "components" in quantity:
            says = f"gives components: a vector field is {C.FIELD_VECTOR_CAPABILITY}'s, which is"
            says += " proposed and not designed, and this reader does not read it"
            words = f"{file}: the quantity of the field {name!r} {says}."
            report.add("field.field", words, file, f"{at}.quantity")
            good = False
        if not epochs_in_order(epochs, start, end):
            says = "are not a list of at least one in time order inside the run with no gap and no"
            says += " overlap, each with an id of its own, start_s and end_s (null: the run's end,"
            says += " the last only), as a domain's are"
            words = f"{file}: the epochs of the field {name!r} {says}."
            report.add("field.epoch", words, file, f"{at}.epochs")
            good = False
        for k, epoch in enumerate(epochs if isinstance(epochs, list) else []):
            here = f"{at}.epochs[{k}]"
            if not isinstance(epoch, dict):
                continue  # said of the epochs, above
            ways = [way for way in C.FIELD_WAYS if way in epoch]
            if len(ways) != 1:
                says = f"gives {'both' if ways else 'neither'} of rule and grid: exactly one"
                report.add("field.epoch", f"{file}: the epoch at {here} {says}.", file, here)
                good = False
                continue
            if ways == ["grid"]:
                for code, words in grid_problems(epoch["grid"]):
                    says = f"{file}: the grid of the epoch at {here} {words}."
                    report.add(code, says, file, f"{here}.grid")
                    good = False
                continue
            rule = epoch["rule"]
            for code, words in rule_problems(rule):
                says = f"{file}: the rule of the epoch at {here} {words}."
                report.add(code, says, file, f"{here}.rule")
                good = False
            if isinstance(rule, dict):
                stated = rule.get("origin")
                origin(report, stated, file, f"{here}.rule.origin")
                good = good and isinstance(stated, dict) and stated.get("kind") in C.ORIGINS
        if good:
            sound.add(name)
    return declared, sound


def check_sampled(report, view, tracks, fields, file):
    """Each quantity's sampled_from (FIELDS.md, "The field as a body met it"): an object whose
    field_id names a declared field (`fields`, by id) whose quantity's unit is the quantity's, word
    for word; on a quantity that is one number on each of its track's entities (no category, no
    vector, no members). Said as field.field. Whether the values recorded are the field's is held
    by neither validator."""
    for t, track in enumerate(section(view, "tracks")):
        mine = isinstance(track, dict) and isinstance(track.get("track_id"), str)
        quantity = quantity_of(track) if mine and tracks.get(track["track_id"]) is track else {}
        if "sampled_from" not in quantity:
            continue
        at, given = f"tracks[{t}].quantity.sampled_from", quantity["sampled_from"]
        of = f"{file}: the quantity of the track {track['track_id']!r}"
        named = given.get("field_id") if isinstance(given, dict) else None
        field = fields.get(named) if isinstance(named, str) else None
        if field is None:
            says = f"is sampled_from {given!r}, which names no declared field (field_id)"
            report.add("field.field", f"{of} {says}.", file, at)
            continue
        one = track.get("association", "entity") == "entity"
        one = one and quantity.get("role") != "categorical"
        if not (one and "components" not in quantity and "members" not in quantity):
            says = "is sampled_from a field, and is not one number on each of its track's entities"
            report.add("field.field", f"{of} {says}.", file, at)
        theirs = field["quantity"].get("unit") if isinstance(field.get("quantity"), dict) else None
        if is_text(quantity.get("unit")) and is_text(theirs) and quantity["unit"] != theirs:
            says = f"is in {quantity['unit']!r}, and the field {named!r} in {theirs!r}"
            report.add("field.field", f"{of} {says}.", file, at)


# ---------------------------------------- a field's samples on a grid (revision 2.0, step 6)


def grid_cells(grid):
    """A grid's values along z, y and x, as its arrays hold them: its shape the other way round."""
    return [int(n) for n in reversed(grid["shape"])]


def level_shape(cells, factor):
    """The values along z, y and x of a level of `factor`: each axis's divided by it, rounded up."""
    return [-(-n // factor) for n in cells]


def read_keep(mask, present, rows, count):
    """Which values of an entry are read, flat over [rows, cells]: where its mask and the grid's
    present mask are both 1 (FIELDS.md, "The samples"). None where both are absent: every value
    is read."""
    if mask is None and present is None:
        return None
    if mask is None:
        return [int(bool(present[c])) for _ in range(rows) for c in range(count)]
    if present is None:
        return [int(bool(value)) for value in mask]
    pairs = ((r, c) for r in range(rows) for c in range(count))
    return [int(bool(mask[r * count + c] and present[c])) for r, c in pairs]


def grid_least_most(values, keep, cells, per, rows, box):
    """The least and the most of the values read in `rows` (a range) and in `box` (a range along
    each of z, y and x) of an array over [row, z, y, x, per] (flat, C order), `keep` its read
    values over [row, cells] (None: all), compared as numbers; None where none is read. With
    members it is over every member of every cell read, as a quantity's is."""
    nz, ny, nx = cells
    low = high = None
    (z0, z1), (y0, y1), (x0, x1) = box
    for row in rows:
        for z in range(z0, z1):
            for y in range(y0, y1):
                first = (row * nz + z) * ny * nx + y * nx
                if keep is None:
                    part = values[(first + x0) * per : (first + x1) * per]
                    least, most = min(part), max(part)
                    low = least if low is None or least < low else low
                    high = most if high is None or most > high else high
                    continue
                for x in range(x0, x1):
                    if not keep[first + x]:
                        continue
                    for value in values[(first + x) * per : (first + x + 1) * per]:
                        low = value if low is None or value < low else low
                        high = value if high is None or value > high else high
    return None if low is None else (low, high)


def level_row(values, keep, cells, per, factor, at, dtype):
    """One row of a level of `factor` made from that row of level 0 as the packager makes it
    (FIELDS.md, "The samples"): (its values as an array of the dtype, its mask as bytes of 0 and
    1), each flat over [z, y, x(, per)] of the level's shape. Of cells, a coarse cell's value is the
    mean of its fine cells, given only where every one of them is read: their numbers added in a
    64-bit sum in C order (z, then y, then x), one member at a time, divided by their count, and
    rounded once to the dtype; at the grid's high edge a coarse cell holds only the fine cells that
    remain (the lane's choice, open to the lead). Of nodes, a coarse node is the fine node at
    `factor` times its place, its value and whether it is read. The sums are made an offset at a
    time (the scale round): the fine cells at each offset (dz, dy, dx) within the coarse cells, in
    that order, added to every coarse cell at once, into 64-bit typed arrays; so each sum adds the
    same numbers in the same order as one cell's own loop would."""
    nz, ny, nx = cells
    cz, cy, cx = level_shape(cells, factor)
    count, code = cz * cy * cx, C.DTYPES[dtype][0]
    if at == "node":
        out, valid = array(code, bytes(array(code).itemsize * count * per)), bytearray(count)
        for z in range(cz):
            for y in range(cy):
                first, n = ((z * factor) * ny + y * factor) * nx, (z * cy + y) * cx
                for x in range(cx):
                    fine = first + x * factor
                    if keep is None or keep[fine]:
                        valid[n + x] = 1
                        at = (n + x) * per
                        out[at : at + per] = values[fine * per : (fine + 1) * per]
        return out, bytes(valid)
    sums = [array("d", bytes(8 * count)) for _ in range(per)]
    reads = array("I", bytes(4 * count)) if keep is not None else None
    # An offset at or past the grid along an axis adds no fine cell to any coarse cell, so each
    # axis's offsets stop at the grid's cells: the sums add the same numbers in the same order,
    # and a level of a factor far past the grid (a valid 1-cell grid's level of 4096) costs its
    # cells, not factor**3 (B3 of the lead's review).
    offsets = (range(min(factor, n)) for n in (nz, ny, nx))
    for dz, dy, dx in itertools.product(*offsets):
        many = len(range(dx, nx, factor))
        if not many:
            continue
        for z in range(cz):
            fz = z * factor + dz
            if fz >= nz:
                continue
            for y in range(cy):
                fy = y * factor + dy
                if fy >= ny:
                    continue
                first, target = (fz * ny + fy) * nx + dx, (z * cy + y) * cx
                for m in range(per):
                    step = factor * per
                    last = (first + (many - 1) * factor) * per + m + 1
                    fine = values[first * per + m : last : step]
                    held = sums[m][target : target + many]
                    sums[m][target : target + many] = array("d", map(operator.add, held, fine))
                if reads is not None:
                    got = keep[first : first + (many - 1) * factor + 1 : factor]
                    have = reads[target : target + many]
                    reads[target : target + many] = array("I", map(operator.add, have, got))
    fines = array("I")
    sides = [[min(factor, n - k * factor) for k in range(-(-n // factor))] for n in cells]
    for along_z, along_y in itertools.product(sides[0], sides[1]):
        fines.extend(along_z * along_y * along_x for along_x in sides[2])
    valid = b"\x01" * count if reads is None else bytes(map(operator.eq, reads, fines))
    counted = fines if reads is None else reads
    out = array(code, bytes(array(code).itemsize * count * per))
    for m in range(per):
        means = array(code, map(mean_or_zero, sums[m], counted, fines))
        out[m::per] = means
    return out, valid


def mean_or_zero(total, have, want):
    """A coarse cell's mean where every one of its fine cells is read; else 0."""
    return total / want if have == want else 0.0


def first_unequal(a, b):
    """The first place where two sequences of one length differ, or None: equal ones at C speed."""
    if a == b:
        return None
    return next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), None)


def check_present(report, index, key, cells, used, where, file, what):
    """A grid's present mask (FIELDS.md, "An epoch given on a grid"): declared, named once, a
    static uint8 array over [z, y, x] of the grid's cells, no map, no time bounds, in one chunk or
    cut into bricks, holding only 0 and 1. Said as field.grid; one named twice as array.shared.
    Returns its values, or None where it cannot be read on."""
    if key in index.broken:
        return None
    d = index.arrays.get(key)
    if d is None:
        said = f"{file}: {what} names the array {key!r}, which is not declared."
        report.add("field.grid", said, file, where)
        return None
    if key in used:
        said = f"{file}: the array {key!r} is named by {used[key]} and by {where}."
        report.add("array.shared", said, file, where)
        return None
    used[key] = where
    fits = d["dtype"] == "uint8" and d["axes"] == list(C.GRID_AXES) and d["shape"] == cells
    fits = fits and not d.get("index_maps") and ("bricked" in d or len(d["chunks"]) == 1)
    timed = any("time_min_s" in chunk or "time_max_s" in chunk for chunk in d["chunks"])
    if not fits or timed:
        given = f"{d['dtype']} {d['axes']} {d['shape']} in {len(d['chunks'])} chunks"
        said = f"is {given}; {what} is a static uint8 array over {list(C.GRID_AXES)} of {cells}"
        said += ", with no map and no time bounds, in one chunk or cut into bricks"
        report.add("field.grid", f"{file}: the array {key!r} {said}.", file, where)
        return None
    values = index.read(key)
    if values is not None and any(value > 1 for value in values):
        said = f"{what}, the array {key!r}, holds a value other than 0 and 1"
        report.add("field.grid", f"{file}: {said}.", file, where)
        return None
    return values


def level_fits(index, key, dtype, axes, shape):
    """Whether a level's array is declared and of the form wanted: dtype, axes, shape, no map."""
    d = index.arrays.get(key) if isinstance(key, str) else None
    good = d is not None and d["dtype"] == dtype and d["axes"] == list(axes)
    return good and d["shape"] == list(shape) and not d.get("index_maps")


def level_forms(report, index, item, cells, per, used, ranged, file):
    """The form of an entry's levels at the play level (FIELDS.md, "The samples"; answer 4): a
    list, each {factor, value, validity}, the factors 2, 4, 8 and so on (field.level); each array
    declared, of the level's shape and the dtype of level 0, its values with its field's members,
    with no map, named once (track.array, array.shared). Held at the first level that is not so,
    and no further. Returns each level whose form is sound, as (factor, its value array, its mask,
    its shape); a level's values are a scale's (ranged) from then on."""
    entry, at, name, segment = item["entry"], item["at"], item["track"], item["segment"]
    levels, out = entry.get("levels"), []
    if not isinstance(levels, list):
        said = f"gives levels in {segment!r} that are not a list of levels"
        report.add("field.level", f"{file}: the field track {name!r} {said}.", file, f"{at}.levels")
        return out
    d0 = index.arrays[item["fitted"]["value"]]
    rows, dtype, many = d0["shape"][0], d0["dtype"], d0["axes"][-1] == MEMBER_AXIS
    for j, level in enumerate(levels):
        here, factor = f"{at}.levels[{j}]", C.LEVEL_FACTOR ** (j + 1)
        good = isinstance(level, dict) and set(level) == {"factor", "value", "validity"}
        if not (good and C.whole(level["factor"]) and int(level["factor"]) == factor):
            said = f"gives a level at {j} that is not {{factor, value, validity}}"
            said += f" with the factor {factor}"
            report.add("field.level", f"{file}: the field track {name!r} {said}.", file, here)
            return out
        shape = level_shape(cells, factor)
        wanted = {
            "value": (dtype, ["sample", *C.GRID_AXES, *([MEMBER_AXIS] if many else [])],
                      [rows, *shape, *([per] if many else [])]),
            "validity": ("uint8", ["sample", *C.GRID_AXES], [rows, *shape]),
        }
        for role, (kind, axes, size) in wanted.items():
            key, where = level[role], f"{here}.{role}"
            if isinstance(key, str) and key in index.broken:
                return out
            if not level_fits(index, key, kind, axes, size):
                said = f"names {key!r} as the {role} of its level of factor {factor} in"
                said += f" {segment!r}, which is not a declared {kind} array over {axes} of"
                said += f" {size} with no map"
                report.add("track.array", f"{file}: the field track {name!r} {said}.", file, where)
                return out
            if key in used:
                said = f"the array {key!r} is named by {used[key]} and by {where}"
                report.add("array.shared", f"{file}: {said}.", file, where)
                return out
            used[key] = where
        ranged.add(level["value"])
        out.append((factor, level["value"], level["validity"], shape))
    return out


def over_one(values):
    """Whether whole numbers of one byte (a mask's, an array('B') or bytes) hold one over 1: what
    is left once every 0 and 1 is taken out (the scale round: at C speed, no object for each
    value)."""
    return bool(bytes(values).translate(None, b"\x00\x01"))


def array_readable(index, key):
    """Whether Index.read could read an array's chunks (not whether its values are finite): it is
    sound, not found unreadable before, and every data file a raw chunk of it names is held to its
    length and digest (read where it was not yet; said where it was first read). An npz member's
    array is read by Index.read itself."""
    if not isinstance(key, str) or key not in index.sound or index.values.get(key, True) is None:
        return False
    for k, chunk in enumerate(index.arrays[key]["chunks"]):
        where = index.locator(key, chunk, f"arrays.{key}.chunks[{k}]")
        if where is None:
            return False
        if where["kind"] == "raw" and index.state.get(where["resource"]) is not True:
            if index.resource(where["resource"]) is None:
                return False
    return True


def array_rows_held(report, index, key):
    """Whether an array can be read, its rows read one at a time (the scale round), and whether a
    value of it is over 1 (a mask's): (readable, over_one). Its data files are read where its rows
    are; a value that is not finite is said as Index.read says it (value.finite), once, and the
    array is not read on. Read once for each array."""
    if key in index.rows_said:
        return index.rows_said[key]
    if not array_readable(index, key):
        index.rows_said[key] = (False, False)
        return index.rows_said[key]
    d = index.arrays[key]
    rows, floats = d["shape"][0], d["dtype"].startswith("float")
    read, over = index.rows_of(key), False
    for row in range(rows):
        values = read(row)
        if values is None:
            index.rows_said[key] = (False, False)
            return index.rows_said[key]
        if floats and not all(map(math.isfinite, values)):
            said = f"{index.file}: the array {key!r} holds a value that is not finite."
            report.add("value.finite", said, index.file, f"arrays.{key}")
            index.values[key] = None
            index.rows_said[key] = (False, False)
            return index.rows_said[key]
        over = over or (not floats and over_one(values))
    index.rows_said[key] = (True, over)
    return index.rows_said[key]


def field_rows_held(report, index, item, file):
    """held_entry_rows for a field's entry, its rows read one at a time (the scale round): where its
    policies are the contract's, its segment's times are read and every array of it is sound, each
    array read in turn (array_rows_held, which says a value that is not finite), its chunks' time
    bounds held (chunk_times) where it can be read, and its mask's values 0 or 1 (mask.values), in
    the order held_entry_rows says them. Returns ({role: readable}, whether its mask holds only 0
    and 1), or None where held_entry_rows reads nothing."""
    if not (item["ruled"] and item["times"] is not None):
        return None
    if any(key not in index.sound for key in item["fitted"].values()):
        return None
    name, here, readable, mask_ok = item["track"], item["at"], {}, True
    for role, key in item["fitted"].items():
        readable[role], over = array_rows_held(report, index, key)
        if not readable[role]:
            continue
        chunk_times(report, index, key, item["times"], file)
        if role == "validity" and over:
            said = f"the mask {key!r} of the track {name!r} holds a value other than 0 and 1"
            report.add("mask.values", f"{file}: {said}.", file, f"{here}.arrays.{role}")
            mask_ok = False
    return readable, mask_ok


def row_keep(mask, present):
    """Which values of one row are read (read_keep, for one row): where its mask and the grid's
    present mask are both 1. None where both are absent: every value is read. Both hold only 0 and 1
    here, so one bitwise and makes it."""
    if mask is None and present is None:
        return None
    if mask is None:
        return present
    if present is None:
        return mask
    both = int.from_bytes(mask, "little") & int.from_bytes(present, "little")
    return both.to_bytes(len(mask), "little")


def row_least_most(values, keep, cells, per, box):
    """grid_least_most for one row: the least and the most of the values read in `box` of a row's
    values (flat, C order over [z, y, x, per]), `keep` its read values over its cells (None: all),
    compared as numbers, the first met kept among equals as grid_least_most keeps it; None where
    none is read."""
    nz, ny, nx = cells
    low = high = None
    (z0, z1), (y0, y1), (x0, x1) = box
    for z in range(z0, z1):
        for y in range(y0, y1):
            first = (z * ny + y) * nx
            if keep is None:
                part = values[(first + x0) * per : (first + x1) * per]
            elif per == 1:
                here = values[first + x0 : first + x1]
                part = list(itertools.compress(here, keep[first + x0 : first + x1]))
            else:
                spots = [x for x in range(x0, x1) if keep[first + x]]
                part = [v for x in spots for v in values[(first + x) * per : (first + x + 1) * per]]
            if not part:
                continue
            least, most = min(part), max(part)
            low = least if low is None or least < low else low
            high = most if high is None or most > high else high
    return None if low is None else (low, high)


class ChunkRanges:
    """check_grid_range, a row at a time (the scale round): each chunk's least and most of the
    values read, gathered over its rows as they are read, then held against what it states, in the
    order and the words of check_grid_range."""

    def __init__(self, index, key, cells):
        d = index.arrays[key]
        self.index, self.key, self.cells, self.found, self.rows = index, key, cells, {}, {}
        for k, chunk in enumerate(d["chunks"]):
            given, stated = [name for name in C.RANGE_KEYS if name in chunk], stated_range(chunk)
            if given and stated is None:
                continue
            box = [(0, n) for n in cells]
            if "bricked" in d:
                extent = C.brick_extent(cells, d["bricks"], chunk["brick"])
                sides = zip(chunk["brick"], d["bricks"], extent, strict=True)
                box = [(b * s, b * s + e) for b, s, e in sides]
            self.found[k] = None
            for row in range(chunk["row_start"], chunk["row_start"] + chunk["row_count"]):
                self.rows.setdefault(row, []).append((k, box))

    def add(self, row, values, keep, per):
        for k, box in self.rows.get(row, ()):
            found, have = row_least_most(values, keep, self.cells, per, box), self.found[k]
            if found is None or have is None:
                self.found[k] = have if found is None else found
                continue
            low = found[0] if found[0] < have[0] else have[0]
            high = found[1] if found[1] > have[1] else have[1]
            self.found[k] = (low, high)

    def say(self, report):
        index, key, chunks = self.index, self.key, self.index.arrays[self.key]["chunks"]
        for k in sorted(self.found):
            found, stated = self.found[k], stated_range(chunks[k])
            if found == stated:
                continue
            if found is None:
                said = "gives a least and a most, and no value of its cells is read: it gives"
                said += " neither"
            else:
                read = f"its values read run from {found[0]!r} to {found[1]!r}"
                gave = f"gives {stated[0]!r} to {stated[1]!r}" if stated else "gives none"
                said = f"{gave}, and {read}"
            at = f"arrays.{key}.chunks[{k}]"
            report.add("chunk.range", f"{index.file}: chunk {k} of {key!r} {said}.", index.file, at)


class LevelRows:
    """level_values for one level, a row at a time (the scale round): its arrays' rows read beside
    level 0's, the level made again from each row of level 0 (level_row), the first flag and
    the first value it does not make, and its chunks' least and most; said, once every row is read,
    in the order and the words of level_values. Each array is read as Index.read would read it: not
    at all where it is not sound or a data file of it cannot be read (said where the file was read),
    and not on where a value of it is not finite (value.finite)."""

    def __init__(self, index, item, level, cells, per, dtype):
        self.index, self.item, self.cells, self.per, self.dtype = index, item, cells, per, dtype
        self.factor, self.value_key, self.mask_key, self.shape = level
        self.value_ok = array_readable(index, self.value_key)
        self.mask_ok = array_readable(index, self.mask_key)
        self.floats = index.arrays[self.value_key]["dtype"].startswith("float")
        self.finite, self.over, self.flag, self.value = True, False, None, None
        self.read_value = index.rows_of(self.value_key) if self.value_ok else None
        self.read_mask = index.rows_of(self.mask_key) if self.mask_ok else None
        self.ranges = ChunkRanges(index, self.value_key, self.shape) if self.value_ok else None

    def add(self, row, values, keep):
        stored = mask = None
        if self.value_ok:
            stored = self.read_value(row)
            if stored is None:
                self.value_ok = False
            elif self.floats and self.finite and not all(map(math.isfinite, stored)):
                self.finite = False
        if self.mask_ok:
            mask = self.read_mask(row)
            if mask is None:
                self.mask_ok = False
            else:
                self.over = self.over or over_one(mask)
        sound = self.value_ok and self.mask_ok and self.finite
        if not sound or self.over or self.flag is not None:
            return  # what is said of it no longer needs the level made again
        per, at = self.per, self.item["values_at"]
        made, valid = level_row(values, keep, self.cells, per, self.factor, at, self.dtype)
        base, wrong = len(valid) * row, first_unequal(valid, bytes(mask))
        self.flag = None if wrong is None else base + wrong
        if self.flag is not None or self.value is not None:
            return
        # Where every cell agrees, at C speed; else the first read cell that does not.
        if made != stored:
            for n, flag in enumerate(valid):
                if flag and any(stored[n * per + m] != made[n * per + m] for m in range(per)):
                    self.value = base + n
                    return
        self.ranges.add(row, stored, mask, per)

    def say(self, report, here, file):
        index, item = self.index, self.item
        name, segment, times = item["track"], item["segment"], item["times"]
        if self.value_ok and not self.finite:
            said = f"{index.file}: the array {self.value_key!r} holds a value that is not finite."
            report.add("value.finite", said, index.file, f"arrays.{self.value_key}")
            index.values[self.value_key] = None
        stored_ok = self.value_ok and self.finite
        if stored_ok:
            chunk_times(report, index, self.value_key, times, file)
        if self.mask_ok:
            chunk_times(report, index, self.mask_key, times, file)
        if not (stored_ok and self.mask_ok):
            return
        if self.over:
            said = f"the mask {self.mask_key!r} of the field track {name!r} holds a value"
            said += " other than 0 and 1"
            report.add("mask.values", f"{file}: {said}.", file, f"{here}.validity")
            return
        wrong = self.flag if self.flag is not None else self.value
        if wrong is not None:
            said = f"holds at value {wrong} of its level of factor {self.factor} in"
            said += f" {segment!r} what its level 0 does not make (a cell's mean over its fine"
            said += " cells, given where all are read; a node's own value)"
            report.add("field.level", f"{file}: the field track {name!r} {said}.", file, here)
            return
        self.ranges.say(report)


def field_values(report, index, item, levels, cells, per, present, file):
    """check_grid_range, the rows its medium is sampled in, and level_values of a field's entry, its
    rows read one at a time (the scale round): each row of level 0 with its mask, the values read in
    it (row_keep), each chunk's least and most gathered (ChunkRanges), and each level's row made
    again and held (LevelRows). Says level 0's chunks' ranges, and returns the row mask for
    check_lives and what each level has to say (LevelRows.say), which the caller says after the
    entry is listed among the sampled, in the order check_on_fields said them."""
    value_key, mask_key = item["fitted"]["value"], item["fitted"].get("validity")
    d0 = index.arrays[value_key]
    rows, dtype = d0["shape"][0], d0["dtype"]
    read_value, read_mask = index.rows_of(value_key), index.rows_of(mask_key) if mask_key else None
    zero = ChunkRanges(index, value_key, cells)
    held = [LevelRows(index, item, level, cells, per, dtype) for level in levels]
    rowmask = None if mask_key is None and present is None else []
    for row in range(rows):
        values = read_value(row)
        mask = read_mask(row) if read_mask else None
        keep = row_keep(mask, present)
        zero.add(row, values, keep, per)
        if rowmask is not None:
            rowmask.append(int(any(keep)))
        for level in held:
            level.add(row, values, keep)
    zero.say(report)
    return rowmask, held


def may_give_bricks(view):
    """The arrays a view names in a role that may give bricks (C.BRICKED_ROLES), whether or not
    what names them is sound: each field track's values and mask, each of its levels' values and
    mask, and each grid's present mask."""
    out = set()
    # The name table's roles: a grid's static mask, a field track's arrays, a level's arrays.
    statics = [role for role in C.GRID_STATICS if role in C.BRICKED_ROLES]
    own = [role for role in ("value", "validity") if role in C.BRICKED_ROLES]
    leveled = [role[6:] for role in C.BRICKED_ROLES if role.startswith("level ")]
    for field in section(view, "fields"):
        epochs = field.get("epochs") if isinstance(field, dict) else None
        for epoch in epochs if isinstance(epochs, list) else []:
            grid = epoch.get("grid") if isinstance(epoch, dict) else None
            arrays = grid.get("arrays") if isinstance(grid, dict) else None
            for role in statics if isinstance(arrays, dict) else ():
                if isinstance(arrays.get(role), str):
                    out.add(arrays[role])
    for track in section(view, "tracks"):
        if not isinstance(track, dict) or track.get("kind") != "field":
            continue
        for entry in track.get("segments") if isinstance(track.get("segments"), list) else []:
            named = entry.get("arrays") if isinstance(entry, dict) else None
            levels = entry.get("levels") if isinstance(entry, dict) else None
            listed = levels if isinstance(levels, list) else []
            for item, roles in [(named, own), *((level, leveled) for level in listed)]:
                for role in roles:
                    if isinstance(item, dict) and isinstance(item.get(role), str):
                        out.add(item[role])
    return out


def fields_declared(index, fields, sound, tracks):
    """The bytes of a run's fields as their descriptors declare them (F3 of the search): each
    sound field's present masks, and each field track's entries' arrays and their levels' arrays,
    each array once, of those the index holds."""
    keys = set()
    for name in sound:
        for epoch in fields[name]["epochs"]:
            grid = epoch.get("grid")
            if isinstance(grid, dict) and isinstance(grid.get("arrays"), dict):
                keys.add(grid["arrays"].get("present"))
    for track in tracks.values():
        entries = track.get("segments") if track.get("kind") == "field" else None
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            named = entry.get("arrays") if isinstance(entry.get("arrays"), dict) else {}
            keys.update(value for value in named.values() if isinstance(value, str))
            levels = entry.get("levels") if isinstance(entry.get("levels"), list) else []
            for level in levels:
                if isinstance(level, dict):  # a level's array named in words (a list or an object
                    # there is field.level, said where its form is held: A1 of this round's search)
                    named = (level.get(role) for role in ("value", "validity"))
                    keys.update(value for value in named if isinstance(value, str))
    held = (index.arrays[key] for key in keys if isinstance(key, str) and key in index.arrays)
    return sum(math.prod(d["shape"]) * C.DTYPES[d["dtype"]][1] for d in held)


def check_on_fields(
    report, view, index, tracks, grids, fields, sound, entities, file, used, ranged, sampled
):
    """The fields given on a grid, once the view's fields are read (revision 2.0, step 6). Each
    grid epoch's present mask (check_present). Each field's track: its field declared, and no
    other track of it (track.field), its one entity the field's (track.field); and each of its
    entries: an epoch of its field given on a grid that holds the entry's segment (track.epoch),
    its arrays of the grid's cells and its field's members (track.array); only then (D490) its
    rows (held_entry_rows: its chunks' time bounds and its mask's values); and the form of its
    levels at the play level (level_forms). Then, where its rows and its grid's present mask can be
    read, its values: each chunk's least and most (check_grid_range), its samples for the lives of
    its entity, and its levels' values (level_values). Then each array that gives bricks and is
    named where none may be (chunk.brick), and the bytes of the run's fields over all levels
    (size.cap). A field that is not sound is said of the field, and its track is not held."""
    supports = segment_supports(view)
    presents, total = {}, 0
    # The bytes the run's fields declare, from the descriptors alone, said before any mask or row
    # of them is read (F3 of the search, agreed by the lead on 10 December 2026): every present
    # mask, every field track entry's arrays and every level's, as declared, which the total read
    # below never passes. Over the limit, nothing of the fields is read.
    declared = fields_declared(index, fields, sound, tracks)
    if declared > C.FIELDS_LIMIT:
        said = f"the run's fields over all levels, with their masks, are {declared:,} bytes"
        said = f"{file}: {said}, over the limit of {C.FIELDS_LIMIT:,}."
        report.add("size.cap", said, file, "fields")
        return presents
    ok_bricks = may_give_bricks(view)
    for name in sorted(sound):
        field = fields[name]
        for k, epoch in enumerate(field["epochs"]):
            grid = epoch.get("grid")
            if not isinstance(grid, dict):
                continue
            key = grid.get("arrays", {}).get("present")
            if key is None:
                presents[(name, epoch["epoch_id"])] = (True, None)
                continue
            where = f"fields[{field_place(view, name)}].epochs[{k}].grid.arrays.present"
            what = f"the present mask of the epoch {epoch['epoch_id']!r} of the field {name!r}"
            values = check_present(report, index, key, grid_cells(grid), used, where, file, what)
            presents[(name, epoch["epoch_id"])] = (values is not None, values)
            ok_bricks.add(key)
            if key in index.arrays and index.arrays[key]["axes"] == list(C.GRID_AXES):
                total += math.prod(index.arrays[key]["shape"])
    place = {track_id: f"tracks[{t}]" for t, track_id in track_places(view)}
    held, samples = set(), {}  # the field tracks whose entries are held; each field's track
    for name, track in tracks.items():
        if track.get("kind") != "field" or not is_id(track.get("field_id")):
            continue
        named, at = track["field_id"], place.get(name, "tracks")
        if named not in fields:
            said = f"names the field {named!r}, which is not declared"
            words = f"{file}: the field track {name!r} {said}."
            report.add("track.field", words, file, f"{at}.field_id")
            continue
        if named in samples:
            said = f"names the field {named!r}, whose samples are on the track {samples[named]!r}"
            said += ": a field's samples are on one track"
            words = f"{file}: the field track {name!r} {said}."
            report.add("track.field", words, file, f"{at}.field_id")
            continue
        samples[named] = name
        if named not in sound:
            continue  # what is wrong with the field is said of it
        medium, ids = fields[named].get("entity_id"), track.get("entity_ids")
        if not (isinstance(ids, list) and all(isinstance(i, str) and i in entities for i in ids)):
            continue  # entities that are not declared are said as track.entity
        if ids != [medium]:
            said = f"gives the entities {ids!r}: a field's track is of its field's one entity"
            words = f"{file}: the field track {name!r} {said}, [{medium!r}]."
            report.add("track.field", words, file, f"{at}.entity_ids")
            continue
        held.add(name)
    for item in grids:
        name, track = item["track"], tracks[item["track"]]
        if name not in held or not item["complete"]:
            continue
        field = fields[track["field_id"]]
        entry, at, segment = item["entry"], item["at"], item["segment"]
        named = entry.get("topology_epoch")
        epochs = {e["epoch_id"]: e for e in field["epochs"] if isinstance(e.get("grid"), dict)}
        epoch = epochs.get(named) if isinstance(named, str) else None
        if epoch is None:
            said = f"names the epoch {named!r} for {segment!r}, which is not an epoch of its field"
            said += f" given on a grid ({sorted(epochs)})"
            words = f"{file}: the field track {name!r} {said}."
            report.add("track.epoch", words, file, f"{at}.topology_epoch")
            continue
        support = supports.get((track.get("stream_id"), segment))
        if support is not None and not inside_epoch(support, epoch):
            said = f"runs in {segment!r} from {float(support['start_s'])!r} to"
            said += f" {float(support['end_s'])!r}, outside its epoch {named!r}"
            words = f"{file}: the field track {name!r} {said}."
            report.add("track.epoch", words, file, f"{at}.topology_epoch")
            continue
        cells = grid_cells(epoch["grid"])
        members = listed_members(field.get("quantity"))
        per = len(members) if members else 1
        value_key, mask_key = item["fitted"]["value"], item["fitted"].get("validity")
        rows = index.arrays[value_key]["shape"][0]
        wrong = None
        for role, key in item["fitted"].items():
            want = [rows, *cells, *([per] if members and role == "value" else [])]
            if index.arrays[key]["shape"] != want:
                wrong = (role, key, want)
                break
        if wrong:
            said = f"holds {index.arrays[wrong[1]]['shape']} in the array {wrong[1]!r} ({wrong[0]})"
            said += f" in {segment!r}, and its epoch {named!r} is a grid of {wrong[2][1:]}"
            words = f"{file}: the field track {name!r} {said}."
            report.add("track.array", words, file, f"{at}.arrays.{wrong[0]}")
            continue
        # Its rows, read only now that the entry is held against its grid (D490), one at a time.
        gates = field_rows_held(report, index, item, file)
        ok_bricks.update(item["fitted"].values())
        for key in item["fitted"].values():
            total += math.prod(index.arrays[key]["shape"]) * C.DTYPES[index.arrays[key]["dtype"]][1]
        levels = []
        if index.level == "play" and "levels" in entry:
            levels = level_forms(report, index, item, cells, per, used, ranged, file)
            for _, value_key_l, mask_key_l, _ in levels:
                ok_bricks.update((value_key_l, mask_key_l))
                for key in (value_key_l, mask_key_l):
                    d = index.arrays[key]
                    total += math.prod(d["shape"]) * C.DTYPES[d["dtype"]][1]
        readable, present = presents.get((track["field_id"], named), (False, None))
        if not (readable and item["ruled"] and item["sound"] and item["times"] is not None):
            continue  # a present mask that cannot be read is said of it; a policy, of the track
        masked = mask_key and not (gates and gates[0].get("validity") and gates[1])
        if gates is None or not gates[0].get("value") or masked:
            continue  # said where the entry's rows are read (field_rows_held)
        # Each row of level 0 and of each level in turn (the scale round): the ranges of level 0's
        # chunks said now; the medium sampled in a row where any value of it is read (its lifetime,
        # check_lives); then each level's.
        leveled = {**item, "values_at": epoch["grid"]["values_at"]}
        rowmask, held_levels = field_values(
            report, index, leveled, levels, cells, per, present, file
        )
        role = "validity" if mask_key else "value"
        sampled.append({
            "track": name, "at": at, "ids": track["entity_ids"], "times": item["times"],
            "left_limit": item["left_limit"], "mask": rowmask, "role": role,
        })
        for j, level in enumerate(held_levels):
            level.say(report, f"{item['at']}.levels[{j}]", file)
    for key in used:
        d = index.arrays.get(key)
        if d is not None and "bricked" in d and key not in ok_bricks:
            said = f"gives bricks and is named by {used[key]}, where an array gives none: only a"
            said += " field's values and mask, each level's and a grid's present mask give them"
            report.add("chunk.brick", f"{file}: the array {key!r} {said}.", file, f"arrays.{key}")
    if total > C.FIELDS_LIMIT:
        said = f"the run's fields over all levels, with their masks, are {total:,} bytes"
        words = f"{file}: {said}, over the limit of {C.FIELDS_LIMIT:,}."
        report.add("size.cap", words, file, "fields")
    return presents


def exchange_population(report, track, item, population, support, file):
    """An exchange of a population's members (revision 2.0, step 6): its entry names the
    population's epoch (`population_epoch`) beside its grid epoch, holding the entry's segment,
    and each array has that epoch's member_count places along entity. The epoch, or None with the
    problem said (population.track), as a population's track's entry is held (check_entry)."""
    name, segment, at = item["track"], item["segment"], item["at"]
    named = item["entry"].get("population_epoch")
    epoch = population.epochs.get(named) if isinstance(named, str) else None
    if epoch is None:
        said = f"names the population's epoch {named!r} for {segment!r} (population_epoch),"
        said += f" which its population {population.id!r} does not have"
        said += f" ({sorted(population.epochs)})"
        where = f"{at}.population_epoch"
        report.add("population.track", f"{file}: the track {name!r} {said}.", file, where)
        return None
    if support is not None and not inside_epoch(support, epoch):
        ends = "" if support["end_inclusive"] else " (its end excluded)"
        said = f"runs from {float(support['start_s'])!r} to {float(support['end_s'])!r}{ends},"
        said += f" outside its population's epoch {epoch['epoch_id']!r}"
        words = f"{file}: the segment {segment!r} of the track {name!r} {said}."
        report.add("population.track", words, file, f"{at}.population_epoch")
        return None
    count = epoch["member_count"]
    for role, key in item["fitted"].items():
        places = population.index.arrays[key]["shape"][1]
        if places != count:
            said = f"has {places} places along entity in {segment!r}, and its population's epoch"
            said += f" {epoch['epoch_id']!r} has {count} members"
            words = f"{file}: the array {key!r} of the track {name!r} {said}."
            report.add("population.track", words, file, f"{at}.arrays.{role}")
            return None
    return epoch


def exchange_present_wrong(cell, amount, mask, present, places, slots, per):
    """The first (row, body, slot) whose amount is read (its body's row's mask is 1) and is not 0
    for some member, on a cell where the present mask is 0; None where there is none."""
    rows = len(mask) // places if places else 0
    for row in range(rows):
        for body in range(places):
            if not mask[row * places + body]:
                continue
            for slot in range(slots):
                n = (row * places + body) * slots + slot
                if present[cell[n]]:
                    continue
                if any(amount[n * per + m] != 0 for m in range(per)):
                    return row, body, slot
    return None


def check_on_exchanges(
    report, view, index, tracks, exchanges, fields, sound, presents, domains, file, sampled
):
    """The exchanges between bodies and a field (FIELDS.md, "An exchange between bodies and a
    field"), once the fields are read (revision 2.0, step 6). Each exchange's field declared
    (field.exchange). Each entry: an epoch of its field given on a grid, a rule having no cells
    (field.exchange), holding the entry's segment (track.epoch); a mask (field.exchange); for a
    population's members, its population's epoch (exchange_population); its arrays a cell over
    [sample, entity, slot], an amount of the same with its field's members last where the field
    lists them, and a mask over [sample, entity], with at least one slot (track.array). Then, and
    only then (D490), its rows (held_entry_rows): its segment's first row masked for every body,
    every cell of every slot of every row a cell of the grid, and no amount that is read and is
    not 0 on a cell where the grid's present mask is 0 (field.exchange); each chunk's least and
    most of its amounts (check_range); and its bodies' lives (check_lives, member_lives). A slot
    not used gives the amount 0 and names a cell of the grid, any one: it is held as every slot."""
    supports = segment_supports(view)
    place = {track_id: f"tracks[{t}]" for t, track_id in track_places(view)}
    held = set()
    for name, track in tracks.items():
        if track.get("kind") != "exchange" or exchange_amount_wrong(track):
            continue
        named, at = track["field_id"], place.get(name, "tracks")
        if named not in fields:
            said = f"names the field {named!r}, which is not declared"
            words = f"{file}: the exchange track {name!r} {said}."
            report.add("field.exchange", words, file, f"{at}.field_id")
            continue
        if named in sound:
            held.add(name)  # what is wrong with the field is said of it
    for item in exchanges:
        name, track = item["track"], tracks[item["track"]]
        if name not in held or not item["complete"]:
            continue
        field = fields[track["field_id"]]
        entry, at, segment, fitted = item["entry"], item["at"], item["segment"], item["fitted"]
        named = entry.get("topology_epoch")
        epochs = {e["epoch_id"]: e for e in field["epochs"] if isinstance(e.get("grid"), dict)}
        epoch = epochs.get(named) if isinstance(named, str) else None
        if epoch is None:
            said = f"names the epoch {named!r} for {segment!r}, which is not an epoch of its field"
            said += f" given on a grid ({sorted(epochs)}): an exchange is with a grid's cells,"
            said += " and a rule has none"
            words = f"{file}: the exchange track {name!r} {said}."
            report.add("field.exchange", words, file, f"{at}.topology_epoch")
            continue
        support = supports.get((track.get("stream_id"), segment))
        if support is not None and not inside_epoch(support, epoch):
            said = f"runs in {segment!r} from {float(support['start_s'])!r} to"
            said += f" {float(support['end_s'])!r}, outside its epoch {named!r}"
            words = f"{file}: the exchange track {name!r} {said}."
            report.add("track.epoch", words, file, f"{at}.topology_epoch")
            continue
        if "validity" not in fitted:
            said = f"gives no mask (arrays.validity) in {segment!r}: a segment's first row covers"
            said += " no time and is masked"
            words = f"{file}: the exchange track {name!r} {said}."
            report.add("field.exchange", words, file, f"{at}.arrays")
            continue
        population, columns = None, None
        if item["population"]:
            population = domains.get(track.get("population_id"))
            if not isinstance(population, PopulationDomain):
                continue  # a population that is not sound is said of the domain
            found = exchange_population(report, track, item, population, support, file)
            if found is None:
                continue
            places, columns = found["member_count"], population.table(found["epoch_id"])
        elif not item["sound"]:
            # Its entity_ids are not declared entities, each once (said of the track, track.entity):
            # its bodies cannot be counted, and its rows are not read (B1, the lead's review).
            continue
        else:
            places = len(track["entity_ids"])
        cells = grid_cells(epoch["grid"])
        count = math.prod(cells)
        members = listed_members(field.get("quantity"))
        per = len(members) if members else 1
        rows, _, slots = index.arrays[fitted["cell"]]["shape"]
        wants = {
            "cell": [rows, places, slots], "validity": [rows, places],
            "amount": [rows, places, slots, *([per] if members else [])],
        }
        found = (r for r, k in fitted.items() if index.arrays[k]["shape"] != wants[r])
        wrong = next(((r, fitted[r]) for r in found), None)
        if slots < 1 or wrong:
            role, key = wrong or ("cell", fitted["cell"])
            said = f"holds {index.arrays[key]['shape']} in the array {key!r} ({role}) in"
            said += f" {segment!r};"
            said += " its cells are [rows, bodies, slots] with at least one slot, its amounts the"
            said += f" same with its field's {per} members last where the field lists them, and its"
            said += " mask [rows, bodies]"
            words = f"{file}: the exchange track {name!r} {said}."
            report.add("track.array", words, file, f"{at}.arrays.{role}")
            continue
        # Its rows, read only now that the entry is held against its epochs (D490).
        read = held_entry_rows(report, index, item, file)
        if read is None:
            continue
        cell, amount, mask = read["cell"], read["amount"], read["validity"]
        if any(mask[:places]):
            said = f"gives a body's first row of {segment!r} unmasked: a segment's first row"
            said += " covers no time, and is masked"
            words = f"{file}: the exchange track {name!r} {said}."
            report.add("field.exchange", words, file, f"{at}.arrays.validity")
        outside = next((n for n, number in enumerate(cell) if number >= count), None)
        if outside is not None:
            said = f"names the cell {cell[outside]} at place {outside} of {fitted['cell']!r} in"
            said += f" {segment!r}, and its grid has {count} cells: every slot of every row names"
            said += " a cell of the grid, a slot not used too"
            words = f"{file}: the exchange track {name!r} {said}."
            report.add("field.exchange", words, file, f"{at}.arrays.cell")
            continue
        readable, present = presents.get((track["field_id"], named), (False, None))
        if readable and present is not None:
            found = exchange_present_wrong(cell, amount, mask, present, places, slots, per)
            if found is not None:
                row, body, slot = found
                said = f"gives at row {row} of {segment!r}, body {body}, slot {slot} an amount that"
                said += f" is not 0 on the cell {cell[(row * places + body) * slots + slot]}, where"
                said += " the grid's present mask is 0"
                words = f"{file}: the exchange track {name!r} {said}."
                report.add("field.exchange", words, file, f"{at}.arrays.amount")
        check_range(report, index, fitted["amount"], amount, mask)
        if population is not None:
            if columns is not None:
                names = MemberNames(population.id, columns)
                member_lives(report, item, columns, mask, places, names, file)
            continue
        sampled.append({
            "track": name, "at": at, "ids": track["entity_ids"], "times": item["times"],
            "left_limit": item["left_limit"], "mask": mask, "role": "validity",
        })


def field_place(view, name):
    """The place of the first field with that id in the view's list."""
    for f, field in enumerate(section(view, "fields")):
        if isinstance(field, dict) and field.get("field_id") == name:
            return f
    return 0


def track_places(view):
    """(place, id) of each track with an id of the id form, the first of each id."""
    seen = set()
    for t, track in enumerate(section(view, "tracks")):
        named = isinstance(track, dict) and is_id(track.get("track_id"))
        if named and track["track_id"] not in seen:
            seen.add(track["track_id"])
            yield t, track["track_id"]


def field_problems(view):
    """The problems of a view's fields and of its quantities' sampled_from, as check_fields and
    check_sampled find them, for a writer that holds the view before it writes anything (the
    recorder): its entities and frames are those it declares, its time its own, and every
    capability is taken as required (the writer works out the capabilities itself)."""
    report, file = Report("view"), "view.json"

    def ids(key, field):
        found = {}
        for item in section(view, key):
            if isinstance(item, dict) and isinstance(item.get(field), str):
                found.setdefault(item[field], item)
        return found

    entities = Known(ids("entities", "id"), declared_populations(view))
    frames = ids("frames", "frame_id")
    tracks = ids("tracks", "track_id")
    time = view.get("time") if isinstance(view.get("time"), dict) else {}
    start, end = time.get("start_s"), time.get("end_s")
    span = (start, end) if C.number(start) and C.number(end) and start <= end else (None, None)
    declared, _ = check_fields(report, view, entities, frames, file, *span, set(C.CAPABILITIES))
    check_sampled(report, view, tracks, declared, file)
    return report.problems


def body_model_problems(view, required=None):
    """The problems of a view's body models (revision 2.0, step 8) as check_body_models finds them,
    for a writer that holds the view before it writes anything (the recorder): its entities,
    frames, tracks and shapes are those it declares, and every capability is taken as required
    unless `required` is given (the writer works out the capabilities itself)."""
    report, file = Report("view"), "view.json"

    def named(key, field):
        items = [item for item in section(view, key) if isinstance(item, dict)]
        return {item[field]: item for item in reversed(items) if isinstance(item.get(field), str)}

    entities = Known(named("entities", "id"), declared_populations(view))
    frames, tracks = named("frames", "frame_id"), named("tracks", "track_id")
    held = set(C.CAPABILITIES) if required is None else set(required)
    check_body_models(report, view, entities, frames, tracks, file, held)
    return report.problems


def detail_problems(view, manifest, run):
    """The problems of a view's detail (section 10.3, and revision 2.0, step 8: a physical
    approximation's pieces, its numbers as it ran and what a component reads and sets) as
    check_detail finds them, for a writer that holds the view before it writes anything (the
    recorder): `manifest` gives the parameters it declares and whether it carries example, `run`
    the run's own parameters."""
    report = Report("view")
    check_detail(report, view, "view.json", "source", manifest, run)
    return report.problems


def population_problems(view):
    """The problems of a view's populations that its declarations alone show, as the checks above
    find them, for a writer that holds the view before it writes anything (the recorder; revision
    2.0, step 5): each track that names a population (population_track_wrong), each shape of one
    (check_population_shape), each declared entity whose id is of a member's form, and each summary
    recorded over a population (check_summaries). Its tables are the writer's to hold (table_wrong,
    tables_wrong)."""
    report, file = Report("view"), "view.json"
    populations = declared_populations(view)

    def named(key, field):
        items = [item for item in section(view, key) if isinstance(item, dict)]
        return {item[field]: item for item in items if isinstance(item.get(field), str)}

    tracks, frames = named("tracks", "track_id"), named("frames", "frame_id")
    for t, track in enumerate(section(view, "tracks")):
        populated = isinstance(track, dict) and "population_id" in track
        wrong = population_track_wrong(track, populations) if populated else None
        if wrong:
            at = f"tracks[{t}]"
            report.add("population.track", f"{file}: the track at {at} {wrong}.", file, at)
    seen = set()
    for r, shape in enumerate(section(view, "representations")):
        if isinstance(shape, dict) and "population_id" in shape:
            at = f"representations[{r}]"
            check_population_shape(report, shape, at, tracks, frames, populations, seen, file)
    for e, entity in enumerate(section(view, "entities")):
        if isinstance(entity, dict) and population_of(entity.get("id"), populations) is not None:
            said = f"has the id {entity['id']!r}, of a member's form: no declared entity has one"
            at = f"entities[{e}]"
            report.add("entity.id", f"{file}: the entity at {at} {said}.", file, at)
    check_summaries(report, view, tracks, frames, file)
    return report.problems


def check_on_domains(report, view, index, tracks, placed, domains, file, used, left_limits=(), sampled=None):
    """The entries of the tracks that lie on a domain's elements (sections 8.2 to 8.5). A track that names its domain is of
    the domain's one entity and kind, and each of its entries is held against the epoch it names (Domain.check_entry). A
    track that shares another track's elements (a curve's material frames, a quantity on its points) is of the same
    entity, on the same stream, and in each segment names that track's epoch and lists its ids. Then each kind's own
    rules over the tracks on it. A domain that is not sound is said once, of the domain; an entry that is not sound,
    once, of its own track."""
    supports = segment_supports(view)
    place = {}  # each track's place in the view's list, for the field a problem names
    for t, track in enumerate(section(view, "tracks")):
        if isinstance(track, dict) and is_id(track.get("track_id")):
            place.setdefault(track["track_id"], f"tracks[{t}]")
    # The tracks that name their domain: each one's domain, of its entity and of the kind its elements are of.
    lies = {}
    for name, track in tracks.items():
        on = lies_on(track)
        if on.get("by") != "domain_id" or not isinstance(track.get("entity_ids"), list) or len(track["entity_ids"]) != 1 or not is_id(track.get("domain_id")):
            continue  # said by the track's own check
        domain = domains.get(track["domain_id"])
        if domain is None:
            if not any(isinstance(item, dict) and item.get("domain_id") == track["domain_id"] for item in section(view, "domains")):
                report.add("track.field", f"{file}: the {track['kind']} track {name!r} lies in the domain {track['domain_id']!r}, which is not declared.", file, f"{place[name]}.domain_id")
            continue
        if domain.entity != track["entity_ids"][0]:
            report.add("track.field", f"{file}: the {track['kind']} track {name!r} is of {track['entity_ids'][0]!r}, and its domain {domain.id!r} of {domain.entity!r}.", file, f"{place[name]}.domain_id")
            continue
        if ELEMENT_AXES[on["axis"]][0] is not type(domain):
            report.add("track.field", f"{file}: the {track['kind']} track {name!r} lies on {elements_words(on['axis'])}, and its domain {domain.id!r} is a {domain.KIND}.", file, f"{place[name]}.domain_id")
            continue
        lies[name] = domain
    held = {}  # (track, segment) -> what its entry holds ({"epoch", "ids"}), or None where it is not sound
    for item in placed:
        name, segment = item["track"], item["segment"]
        track = tracks[name]
        if lies_on(track).get("by") != "domain_id":
            continue
        held[(name, segment)] = None
        domain = lies.get(name)
        if domain is None or not item["complete"] or not domain.ready(track):
            continue
        found = domain.check_entry(track, item, supports.get((track.get("stream_id"), segment)))
        held[(name, segment)] = found
        if found is not None:
            # Its rows and its static values, read now that the entry is held sound (D490).
            domain.check_entry_values(track, item)
            check_domain_entry_rows(report, index, track, item, left_limits, sampled, file)
    # The tracks that share another track's elements.
    following = {}
    for name, track in tracks.items():
        on = lies_on(track)
        by = on.get("by")
        if by is None or by == "domain_id" or not is_id(track.get(by)):
            continue
        other = tracks.get(track[by])
        if not (isinstance(other, dict) and other.get("kind") == on["follows"] and other.get("entity_ids") == track.get("entity_ids") and other.get("stream_id") == track.get("stream_id")):
            report.add("track.field", f"{file}: the {track.get('kind')} track {name!r} lies on the {on['follows']} track {track[by]!r}, which is not a declared {on['follows']} track of the same entity on the same stream.", file, f"{place[name]}.{by}")
            continue
        following[name] = track[by]
    for item in placed:
        name, segment, entry, at = item["track"], item["segment"], item["entry"], item["at"]
        other = following.get(name)
        if other is None or not item["complete"]:
            continue
        domain = lies.get(other)
        if domain is None:
            continue  # the other track's domain is said of it
        if (other, segment) not in held:
            report.add("track.epoch", f"{file}: the track {name!r} gives values on the elements of {other!r} in {segment!r}, where that track has none.", file, at)
            continue
        reference = held[(other, segment)]
        if reference is None:
            continue  # the other track's entry is not sound, which is said of it
        if entry.get("topology_epoch") != reference["epoch"]:
            report.add("track.epoch", f"{file}: the track {name!r} names the epoch {entry.get('topology_epoch')!r} for {segment!r}, and the track {other!r} it lies on names {reference['epoch']!r} there.", file, f"{at}.topology_epoch")
            continue
        if domain.same_ids(tracks[name], item, reference["ids"], f"those of {other!r}"):
            check_domain_entry_rows(report, index, tracks[name], item, left_limits, sampled, file)
    for domain in domains.values():
        domain.check_tracks(tracks)


def segment_supports(view):
    """{(stream id, segment id): its support} of each segment whose support can be read."""
    supports = {}
    for stream in section(view, "streams"):
        listed = isinstance(stream, dict) and isinstance(stream.get("segments"), list)
        for segment in stream["segments"] if listed else []:
            support = segment.get("support") if isinstance(segment, dict) else None
            good = is_id(stream.get("stream_id")) and isinstance(segment, dict)
            good = good and is_id(segment.get("segment_id")) and isinstance(support, dict)
            good = good and C.number(support.get("start_s")) and C.number(support.get("end_s"))
            if good and isinstance(support.get("end_inclusive"), bool):
                supports[(stream.get("stream_id"), segment.get("segment_id"))] = support
    return supports


def check_on_populations(report, view, index, tracks, members, domains, file):
    """The entries of the tracks of a population (revision 2.0, step 5): each held against the
    epoch it names (PopulationDomain.check_entry); then, and only then (D490), where its policies
    are the contract's and its times and each of its arrays are read, its rows (held_entry_rows:
    its chunks' time bounds and its mask's values), in the order an entity's are held: its
    unit rows, its categories, each chunk's least and most, and, where its population is held,
    that no unmasked sample of a member lies outside its life, read from the epoch's table
    (member_lives). A population that is not sound is said once, of the domain; a track that names
    none, of the track (population_track_wrong)."""
    supports = segment_supports(view)
    for item in members:
        track = tracks[item["track"]]
        population = domains.get(track["population_id"])
        if not isinstance(population, PopulationDomain) or not item["complete"]:
            continue
        support = supports.get((track.get("stream_id"), item["segment"]))
        epoch = population.check_entry(track, item, support)
        if epoch is None or not (item["ruled"] and item["times"] is not None):
            continue
        fitted, kind, name, here = item["fitted"], track["kind"], item["track"], item["at"]
        # Its rows, read only now that the entry is held against its epoch (D490).
        rows = held_entry_rows(report, index, item, file)
        if rows is None:
            continue  # what cannot be read, or a mask that is not 0 and 1, is said once
        roles, _ = TRACKS[kind]["arrays"](track)
        places, mask = epoch["member_count"], rows.get("validity")
        columns = population.table(epoch["epoch_id"])
        names = MemberNames(population.id, columns)
        if TRACKS[kind].get("unit"):
            role, exempt = TRACKS[kind]["unit"]
            width = len(C.COMPONENT_AXES[roles[role][0][1]])
            held, key, where = mask if exempt else None, fitted[role], f"{here}.arrays.{role}"
            given = (rows[role], held, places, width, key, name, names, file, where)
            sound = check_unit_rows(report, *given)
            if not sound and not exempt:
                continue  # an array that is not unit quaternions is not read on, as the reader's
        known = categories_of(track) if kind == "quantity" else None
        if known is not None:
            read = (value for n, value in enumerate(rows["value"]) if mask is None or mask[n])
            stray = next((value for value in read if value not in known), None)
            if stray is not None:
                said = f"stores {stray!r}, which its categories ({sorted(known)}) do not name"
                what = f"the categorical array {fitted['value']!r} of the track {name!r}"
                where = f"{here}.arrays.value"
                report.add("quantity.category", f"{file}: {what} {said}.", file, where)
        if gives_range(track, "value"):
            check_range(report, index, fitted["value"], rows["value"], mask)
        if columns is not None:
            member_lives(report, item, columns, mask, places, names, file)


def member_lives(report, item, columns, mask, places, names, file):
    """No unmasked sample of a population's track gives a member a value outside its life
    [birth_s, death_s), read from the row of its epoch's table at its place (rule 5); a segment's
    left-limit sample is judged on the side before, as an entity's is (check_lives). Only a member
    born or retired within the run can be outside its life, so only those are read. Said once for
    the entry, of the first member found."""
    times, last = item["times"], len(item["times"]) - 1
    born, birth = columns.get("born"), columns.get("birth_s")
    retired, death = columns.get("retired"), columns.get("death_s")
    for place in range(places):
        b = float(birth[place]) if born is not None and born[place] else None
        d = float(death[place]) if retired is not None and retired[place] else None
        if b is None and d is None:
            continue
        for row, time in enumerate(times):
            if mask is not None and mask[row * places + place] == 0:
                continue
            before = item["left_limit"] and row == last
            if before:
                inside = (b is None or b < time) and (d is None or time <= d)
            else:
                inside = (b is None or b <= time) and (d is None or time < d)
            if not inside:
                limit = " (a left-limit sample, the state just before that time)" if before else ""
                role = "validity" if mask is not None else next(iter(item["fitted"]))
                said = f"gives the member {names[place]!r} an unmasked sample at {time!r}{limit},"
                said += f" outside its lifetime [{b!r}, {d!r}): there is no state outside a life"
                at, what = f"{item['at']}.arrays.{role}", f"the track {item['track']!r}"
                report.add("lifetime.sample", f"{file}: {what} {said}.", file, at)
                return


def entity_places(view):
    """Each place of a run's view where an entity's id is taken, a member's too (revision 2.0,
    step 5: POPULATIONS.md, "A member's id"), as (the id given, its field): a track's entity_ids, a
    shape's entity_id, the entity of a curve or of a surface, a relationship's two ends, a field's
    entity (its medium), and what a declaration of detail applies to. An event's entities are its
    file's (event_places). A population's own entity, and a surface's face entities, are declared
    entities, and take no member's id."""
    for t, track in enumerate(section(view, "tracks")):
        ids = track.get("entity_ids") if isinstance(track, dict) else None
        for k, item in enumerate(ids if isinstance(ids, list) else []):
            yield item, f"tracks[{t}].entity_ids[{k}]"
    for r, shape in enumerate(section(view, "representations")):
        if isinstance(shape, dict) and "entity_id" in shape:
            yield shape["entity_id"], f"representations[{r}].entity_id"
    for d, domain in enumerate(section(view, "domains")):
        own = isinstance(domain, dict) and domain.get("kind") != "population"
        if own and "entity_id" in domain:
            yield domain["entity_id"], f"domains[{d}].entity_id"
    for r, relation in enumerate(section(view, "relationships")):
        for key in ("from", "to"):
            if isinstance(relation, dict) and key in relation:
                yield relation[key], f"relationships[{r}].{key}"
    for f, field in enumerate(section(view, "fields")):
        if isinstance(field, dict) and "entity_id" in field:
            yield field["entity_id"], f"fields[{f}].entity_id"
    detail = view.get("detail") if isinstance(view.get("detail"), dict) else {}
    for name in C.DETAIL:
        for k, entry in enumerate(detail.get(name) if isinstance(detail.get(name), list) else []):
            applies = entry.get("applies_to") if isinstance(entry, dict) else None
            named = applies.get("entities") if isinstance(applies, dict) else None
            for i, item in enumerate(named if isinstance(named, list) else []):
                yield item, f"detail.{name}[{k}].applies_to.entities[{i}]"


def event_places(events):
    """Each event's entities, as (the id given, its field)."""
    for e, event in enumerate(events):
        named = event.get("entity_ids") if isinstance(event, dict) else None
        for k, item in enumerate(named if isinstance(named, list) else []):
            yield item, f"events[{e}].entity_ids[{k}]"


def check_member_ids(report, places, populations, held, file):
    """Each id of a member's form, at a place that takes an entity's id (`places`), writes its
    number the one way, and, where its population is held (`held`, by id), names a number that
    stands in one of its tables: entity.id where it does not (answer 7). A place takes such an id
    by its form, so nothing else is said of it there."""
    for value, field in places:
        named = population_of(value, populations)
        if named is None:
            continue
        number = C.member_number(value[len(named) + len(C.MEMBER_MARK) :])
        if number is None:
            said = f"names {value!r}, a member of the population {named!r} by its form, and does"
            said += " not write its number the one way: the decimal digits of a uint32, with no"
            said += " sign and no leading zero but 0's own"
            report.add("entity.id", f"{file}: {field} {said}.", file, field)
        elif named in held and held[named].find(number) is None:
            said = f"names the member {value!r}, whose number stands in no table of its population"
            report.add("entity.id", f"{file}: {field} {said}.", file, field)


def drawn_by(shape, key, kind, tracks, frames):
    """Whether a shape's track (named at `key`) is a declared track of `kind` that records the shape's entity in the
    shape's frame. A track expressed in a frame that is not declared is said once, of the track (track.field)."""
    track = tracks.get(shape.get(key)) if isinstance(shape.get(key), str) else None
    if not (isinstance(track, dict) and track.get("kind") == kind and isinstance(track.get("entity_ids"), list) and shape["entity_id"] in track["entity_ids"]):
        return False
    said = track.get("frame_id")
    return said == shape["frame_id"] or not (isinstance(said, str) and (said == "world" or said in frames))


def follows_curve(shape, tracks, domains):
    """Whether a polyline's or a tube's curve_track_id is a curve track of the shape's entity whose domain is in the
    shape's frame. A domain that is not sound or not declared is said once, of the domain or the curve."""
    track = tracks.get(shape.get("curve_track_id")) if isinstance(shape.get("curve_track_id"), str) else None
    if not (isinstance(track, dict) and track.get("kind") == "curve" and track.get("entity_ids") == [shape["entity_id"]]):
        return False
    domain = domains.get(track.get("domain_id")) if isinstance(track.get("domain_id"), str) else None
    return domain is None or domain.frame == shape["frame_id"]


def draws_domain(shape, view, domains):
    """Whether a shape that draws a domain names a declared domain of its kind, of the shape's entity, in the shape's frame.
    A domain that is not sound is said once, of the domain."""
    key = shape.get("domain_id")
    if not isinstance(key, str):
        return False
    domain = domains.get(key)
    if domain is None:
        return any(isinstance(item, dict) and item.get("domain_id") == key for item in section(view, "domains"))
    return domain.KIND == SHAPE_DOMAINS[shape["kind"]] and domain.entity == shape["entity_id"] and domain.frame == shape["frame_id"]


def shape_needs(shape):
    """The capabilities a shape needs of its reader, decided by its declaration alone, sound or not: its kind's (the name
    table's shape_capability), and see_through's wherever it is given, whatever it gives."""
    if not isinstance(shape, dict):
        return set()
    kind = shape.get("kind")
    needs = {C.SHAPE_CAPABILITY[kind]} if isinstance(kind, str) and kind in C.SHAPE_CAPABILITY else set()
    if "see_through" in shape:
        needs.add(C.SEE_THROUGH_CAPABILITY)
    if "population_id" in shape:  # a shape of a population, whatever it names (step 5)
        needs.add(C.POPULATIONS_CAPABILITY)
    return needs


def body_model_wrong(entry, kind, frames, tracks, entities, shapes, bound):
    """What is wrong with one body model's ports against its kind of the registry (BODY_MODELS.md,
    "What a validator would hold"), in words with the field it is said of, or None. `bound` gains
    each frame a turning part binds; a frame is bound once."""
    spec, ports, body = C.BODY_KINDS[kind], entry["ports"], entry["entity_id"]
    if not (isinstance(ports, dict) and set(ports) <= set(C.BODY_PORTS)):
        given = sorted(ports) if isinstance(ports, dict) else ports
        return f"gives the ports {given!r}: of {', '.join(C.BODY_PORTS)}, and no other", "ports"
    left = [port for port in spec["required"] if port not in ports]
    if left:
        return f"leaves out the port {left[0]!r}, which the kind {kind!r} requires", "ports"
    for port, keys in C.BODY_PORT_KEYS.items():
        if port in ports and not (isinstance(ports[port], dict) and set(ports[port]) == set(keys)):
            said = f"gives the port {port} that is not an object of {', '.join(keys)}"
            return said, f"ports.{port}"
    entity = entities.get(body) if isinstance(body, str) else None
    frame_of = entity.get("frame_id") if isinstance(entity, dict) else None
    pose = ports["pose"]["frame_id"] if "pose" in ports else None
    home = pose or frame_of  # the body's frame, where its shape stands and its parts hang

    def frame_at(named):
        return frames.get(named) if isinstance(named, str) else None

    def track_at(named):
        return tracks.get(named) if isinstance(named, str) else None

    if "pose" in ports:
        frame = frame_at(pose)
        track = track_at(frame.get("pose_track_id")) if isinstance(frame, dict) else None
        if not (pose == frame_of and isinstance(track, dict) and track.get("kind") == "rigid_pose"):
            said = f"binds to its pose the frame {pose!r}, which is not the frame of {body!r}"
            return f"{said} that a track of kind rigid_pose moves", "ports.pose.frame_id"
    if "shape" in ports:
        named, stands = ports["shape"]["representation_id"], ports["shape"]["stands_for"]
        shape = shapes.get(named) if isinstance(named, str) else None
        good = isinstance(shape, dict) and shape.get("entity_id") == body
        good = good and shape.get("frame_id") == home and shape.get("kind") in spec["shapes"]
        if not good:
            said = f"binds to its shape {named!r}, which is not a shape of {body!r} in its frame"
            said += f" of the form {' or '.join(spec['shapes'])}"
            return said, "ports.shape.representation_id"
        if stands not in spec["surfaces"]:
            said = f"says its shape stands for {stands!r}: one of {', '.join(spec['surfaces'])}"
            return said, "ports.shape.stands_for"
    parts = set()
    if "turning" in ports:
        given = ports["turning"]
        if not (isinstance(given, list) and given):
            return "gives turning parts that are not a list of one or more", "ports.turning"
        for k, part in enumerate(given):
            where = f"ports.turning[{k}]"
            keys = set(part) if isinstance(part, dict) else set()
            known = set(C.TURNING_REQUIRED) <= keys <= set(C.TURNING_KEYS)
            if not (isinstance(part, dict) and known):
                keys = ", ".join(C.TURNING_REQUIRED)
                said = f"gives a turning part that is not an object of {keys} and state_track_id"
                return said, where
            frame = frame_at(part["frame_id"])
            hangs = isinstance(frame, dict) and frame.get("parent_frame_id") == home
            if not (hangs and isinstance(frame.get("phase_attachment"), dict)):
                said = f"binds the frame {part['frame_id']!r}, which does not hang from the body's"
                return f"{said} frame by a phase", f"{where}.frame_id"
            if part["frame_id"] in bound:
                return f"binds the frame {part['frame_id']!r} twice", f"{where}.frame_id"
            bound.add(part["frame_id"])
            owner = entities.get(part["entity_id"]) if isinstance(part["entity_id"], str) else None
            if not (isinstance(owner, dict) and owner.get("frame_id") == part["frame_id"]):
                said = f"binds the entity {part['entity_id']!r} to the frame"
                said += f" {part['frame_id']!r}, which is not that entity's"
                return said, f"{where}.entity_id"
            parts.add(part["entity_id"])
            for key, allowed in (("role", spec["roles"]), ("leaves", C.LEAVES), ("foot", C.FEET)):
                if part[key] not in allowed:
                    said = f"gives a turning part the {key} {part[key]!r}: one of"
                    return f"{said} {', '.join(allowed)}", f"{where}.{key}"
            origin_of = frame.get("origin") if isinstance(frame.get("origin"), dict) else {}
            if part["foot"] == "mount" and origin_of.get("kind") == "illustrative":
                said = f"stands the part {part['entity_id']!r} on its mount, and the run declares"
                return f"{said} its frame an illustration: its foot is placed", f"{where}.foot"
            if "state_track_id" in part:
                track = track_at(part["state_track_id"])
                quantity = track.get("quantity") if isinstance(track, dict) else None
                ids = track.get("entity_ids") if isinstance(track, dict) else None
                records = isinstance(ids, list) and part["entity_id"] in ids
                good = records and track.get("kind") == "quantity" and isinstance(quantity, dict)
                if not (good and "categories" in quantity):
                    said = f"gives the state {part['state_track_id']!r}, which is not a quantity"
                    said += f" with categories that records {part['entity_id']!r}"
                    return said, f"{where}.state_track_id"
    if "places" in ports:
        given = ports["places"]
        if not (isinstance(given, list) and given):
            return "gives places that are not a list of one or more", "ports.places"
        for k, item in enumerate(given):
            where = f"ports.places[{k}]"
            if not (isinstance(item, dict) and set(item) == set(C.PLACE_KEYS)):
                return f"gives a place that is not an object of {', '.join(C.PLACE_KEYS)}", where
            place = spec["places"].get(item["place"]) if isinstance(item["place"], str) else None
            if place is None:
                said = f"gives the place {item['place']!r}: one of {', '.join(spec['places'])}"
                return said, f"{where}.place"
            if item["display"] not in place["displays"]:
                said = f"shows a quantity at {item['place']!r} as {item['display']!r}: it takes"
                return f"{said} {', '.join(place['displays'])}", f"{where}.display"
            track = track_at(item["track_id"])
            quantity = track.get("quantity") if isinstance(track, dict) else None
            whose = {body} if place["of"] == "body" else parts
            ids = track.get("entity_ids") if isinstance(track, dict) else None
            records = isinstance(ids, list) and any(isinstance(i, str) and i in whose for i in ids)
            if not (records and track.get("kind") == "quantity" and isinstance(quantity, dict)):
                of = "the body" if place["of"] == "body" else "a bound turning part"
                said = f"shows {item['track_id']!r}, which is not a quantity that records {of}"
                return said, f"{where}.track_id"
            display = C.BODY_DISPLAYS[item["display"]]
            single = not any(key in quantity for key in ("components", "members"))
            if not (quantity.get("role") in display["roles"] and single):
                said = f"shows {item['track_id']!r} as {item['display']!r}, which takes a quantity"
                said += f" of one number of the role {' or '.join(display['roles'])}"
                return said, f"{where}.display"
            if display["signed"]:
                directed = quantity.get("directed") in C.DIRECTIONS
                signed = is_text(quantity.get("sign")) or directed
                if not signed or "categories" in quantity:
                    said = f"shows {item['track_id']!r} as {item['display']!r}, which takes a"
                    said += " quantity that is signed (its sign in words) or directed, and no"
                    said += " category"
                    return said, f"{where}.display"
    return None


def check_body_models(report, view, entities, frames, tracks, file, required):
    """A view's body models (revision 2.0, step 8; BODY_MODELS.md): an optional list; where it
    lists any, the run requires body_model@1 (capability.undeclared). Each entry: its fields and no
    other, an id of its own; an entity the view declares that no other entry names; a kind the
    registry names; its ports against the kind (body_model_wrong); an origin (origin.kind) of the
    kind illustrative; a taxon, where given, a whole number from 1 (taxon_wrong). Each body.model.
    The run's own declared shapes stay required (answer 2): a shape is held as every shape is."""
    if "body_models" not in view:
        return
    given = view["body_models"]
    if not isinstance(given, list):
        report.add("body.model", f"{file}: body_models is not a list.", file, "body_models")
        return
    if given and C.BODY_MODEL_CAPABILITY not in required:
        said = f"lists {len(given)} body models, which need {C.BODY_MODEL_CAPABILITY}, and the"
        words = f"{file}: the view {said} run does not require it."
        report.add("capability.undeclared", words, file, "required_capabilities")
    shapes = {
        shape["representation_id"]: shape
        for shape in reversed(section(view, "representations"))
        if isinstance(shape, dict) and isinstance(shape.get("representation_id"), str)
    }
    seen, bodies, bound = set(), set(), set()
    for m, entry in enumerate(given):
        at = f"body_models[{m}]"
        keys = set(entry) if isinstance(entry, dict) else set()
        known = set(C.BODY_MODEL_REQUIRED) <= keys <= set(C.BODY_MODEL_KEYS)
        if not (isinstance(entry, dict) and known):
            keys = ", ".join(C.BODY_MODEL_REQUIRED)
            said = f"the body model at {at} is not an object of {keys}, and taxon, and nothing more"
            report.add("body.model", f"{file}: {said}.", file, at)
            continue
        name = entry["body_model_id"]
        if not is_id(name) or name in seen:
            words = f"{file}: the body model at {at} has no id of its own."
            report.add("body.model", words, file, f"{at}.body_model_id")
            continue
        seen.add(name)
        what = f"the body model {name!r}"
        body = entry["entity_id"]
        if not (isinstance(body, str) and isinstance(entities.get(body), dict)):
            said = f"names the entity {body!r}, which the view does not declare"
            report.add("body.model", f"{file}: {what} {said}.", file, f"{at}.entity_id")
            continue
        if body in bodies:
            said = f"names the entity {body!r}, which another body model names: one model an entity"
            report.add("body.model", f"{file}: {what} {said}.", file, f"{at}.entity_id")
            continue
        bodies.add(body)
        if not (isinstance(entry["kind"], str) and entry["kind"] in C.BODY_KINDS):
            said = f"is of the kind {entry['kind']!r}, which the registry does not name"
            said += f" ({', '.join(C.BODY_KINDS)})"
            report.add("body.model", f"{file}: {what} {said}.", file, f"{at}.kind")
            continue
        origin(report, entry["origin"], file, f"{at}.origin")
        kind = entry["origin"].get("kind") if isinstance(entry["origin"], dict) else None
        if kind in C.ORIGINS and kind != C.BODY_ORIGIN:
            said = f"gives the origin {kind!r}: a model is always {C.BODY_ORIGIN}"
            report.add("body.model", f"{file}: {what} {said}.", file, f"{at}.origin.kind")
        wrong = taxon_wrong(entry["taxon"]) if "taxon" in entry else None
        if wrong:
            report.add("body.model", f"{file}: {what} {wrong}.", file, f"{at}.taxon")
        wrong = body_model_wrong(entry, entry["kind"], frames, tracks, entities, shapes, bound)
        if wrong:
            report.add("body.model", f"{file}: {what} {wrong[0]}.", file, f"{at}.{wrong[1]}")


def check_shapes(report, view, entities, frames, tracks, domains, file, required):
    """The shapes of a view, in this order, so that one fault gives one code: the capabilities each needs
    (capability.undeclared); its id, entity, frame and kind, each dimension by its rule, what it stands at or follows,
    and see_through (representation.field, and nothing more of it is read); the norm of each of its unit vectors (rule 7,
    unit.norm); where they are units, its kind's rule across its dimensions (representation.field); its origin."""
    seen, populations = set(), declared_populations(view)
    for r, shape in enumerate(section(view, "representations")):
        at = f"representations[{r}]"
        for name in sorted(shape_needs(shape) - required):
            report.add("capability.undeclared", f"{file}: the shape at {at} needs {name}, which the run does not require.", file, at)
        if isinstance(shape, dict) and "population_id" in shape:
            check_population_shape(report, shape, at, tracks, frames, populations, seen, file)
            continue
        good = isinstance(shape, dict) and is_id(shape.get("representation_id")) and shape["representation_id"] not in seen
        good = good and all(isinstance(shape.get(key), str) for key in ("entity_id", "frame_id", "kind"))
        good = good and shape["entity_id"] in entities and (shape["frame_id"] in frames or shape["frame_id"] == "world") and shape["kind"] in SHAPES
        if good:
            seen.add(shape["representation_id"])
            good = all(RULES[DIMENSIONS[key]](shape.get(key)) for key in SHAPES[shape["kind"]]["fields"])
        if good and shape["kind"] in ("marker", "heading_glyph"):
            # A marker or a heading glyph stands at a static position or follows a position track: one of the two.
            good = ("position" in shape) != ("position_track_id" in shape)
            if good and "position" in shape:
                good = isinstance(shape["position"], list) and len(shape["position"]) == 3 and all(C.number(v) for v in shape["position"])
            elif good:
                good = drawn_by(shape, "position_track_id", "position", tracks, frames)
        if good and shape["kind"] not in ("marker", "heading_glyph") and "position" in shape:
            # Any other shape may say where it stands in its frame, in place of the frame's origin: three numbers. A segment
            # says where it is by its two ends, and has no position.
            good = SHAPES[shape["kind"]]["placed"] and isinstance(shape["position"], list) and len(shape["position"]) == 3 and all(C.number(v) for v in shape["position"])
        if good and shape["kind"] == "heading_glyph":
            good = drawn_by(shape, "direction_track_id", "direction", tracks, frames)
        if good and shape["kind"] in ("polyline", "tube"):
            good = follows_curve(shape, tracks, domains)
        if good and shape["kind"] in SHAPE_DOMAINS:
            good = draws_domain(shape, view, domains)
        if good and "see_through" in shape:
            # Whether what lies inside a shape is shown: true or false, on a shape that has an inside. The drawing only.
            good = SHAPES[shape["kind"]]["inside"] and isinstance(shape["see_through"], bool)
        if not good:
            report.add("representation.field", f"{file}: the shape at {at} needs an id of its own, a declared entity and frame, a kind of {', '.join(SHAPES)} and that kind's dimensions ({'; '.join(f'{key}: {RULE_WORDS[rule]}' for key, rule in DIMENSIONS.items())}); a marker or a heading glyph a static position or a position track, not both; a heading glyph its direction track; a polyline or a tube the curve track of its entity; a surface the domain of its entity, of the kind surface, in its frame; see_through, where it is given, true or false on a shape with an inside ({', '.join(kind for kind, spec in SHAPES.items() if spec['inside'])}); a position, where it is given, three numbers on a shape that may have one (not {', '.join(kind for kind, spec in SHAPES.items() if not spec['placed'])}); and each track it follows must record its entity in its frame.", file, at)
            continue
        spec, name = SHAPES[shape["kind"]], shape["representation_id"]
        # Every unit vector of the shape is held (each said), and its rule across its dimensions only where all are units.
        units = [unit(report, shape[key], 3, file, f"{at}.{key}", f"the {key} of the shape {name!r}") for key in spec["fields"] if DIMENSIONS[key] == "unit"]
        if all(units) and spec["across"] is not None:
            holds, words = ACROSS[spec["across"]]
            if not holds(shape):
                report.add("representation.field", f"{file}: the {shape['kind']} {name!r} at {at} needs {words}.", file, at)
        origin(report, shape.get("origin"), file, f"{at}.origin")


def population_shape_placed(shape, tracks, frames):
    """What is wrong with how a population's shape is placed (POPULATIONS.md, "A shape of a
    population"), in words, or None: no static position; exactly one of a position track and a pose
    track; a heading glyph's direction track, and a direction track only where its kind may follow
    one (a form with an axis); each track it names a declared track of its kind of the shape's
    population, in the shape's frame (a pose's poses given in it). A track expressed in a frame
    that is not declared is said once, of the track, and not here."""
    population, frame = shape["population_id"], shape["frame_id"]

    def follows(key, kind, where):
        track = tracks.get(shape.get(key)) if isinstance(shape.get(key), str) else None
        good = isinstance(track, dict) and track.get("kind") == kind
        if not (good and track.get("population_id") == population and "entity_ids" not in track):
            return False
        said = track.get(where)
        return said == frame or not (isinstance(said, str) and (said == "world" or said in frames))

    if "position" in shape:
        return "gives a position: a population's shape stands where its track places each member"
    placed = [key for key in ("position_track_id", "pose_track_id") if key in shape]
    if len(placed) != 1:
        return (
            "is placed by exactly one of a position track (position_track_id) and a pose track"
            " (pose_track_id) of its population"
        )
    by_position = placed == ["position_track_id"]
    if by_position:
        sound = follows("position_track_id", "position", "frame_id")
    else:
        sound = follows("pose_track_id", "rigid_pose", "parent_frame_id")
    if not sound:
        what = "position" if by_position else "pose"
        said = f"is placed by {shape[placed[0]]!r}, which is not a {what} track of the population"
        return f"{said} {population!r} in the shape's frame"
    turned = "axis" in SHAPES[shape["kind"]]["fields"] or shape["kind"] == "heading_glyph"
    if "direction_track_id" in shape and not turned:
        return f"follows a direction track, and a {shape['kind']} has no axis to turn to it"
    if shape["kind"] == "heading_glyph" and "direction_track_id" not in shape:
        return "is a heading glyph, which follows a direction track of its population"
    if "direction_track_id" in shape and not follows("direction_track_id", "direction", "frame_id"):
        said = f"follows {shape['direction_track_id']!r}, which is not a direction track of the"
        return f"{said} population {population!r} in the shape's frame"
    return None


def check_population_shape(report, shape, at, tracks, frames, populations, seen, file):
    """A shape of a population (revision 2.0, step 5), in this order, so that one fault gives one
    code: it gives no entity_id beside its population_id, names a population the view declares, and
    is of a kind that is drawn for each member (population.shape); its id, its frame, its kind's
    dimensions and see_through, as any shape's (representation.field); how it is placed
    (population_shape_placed: population.shape); the norm of each of its unit vectors (unit.norm);
    its kind's rule across its dimensions (representation.field); its origin."""
    named = shape.get("population_id")
    if "entity_id" in shape:
        wrong = "gives both entity_id and population_id: exactly one"
    elif not (isinstance(named, str) and named in populations):
        wrong = f"names the population {named!r}, which the view does not declare"
    elif shape.get("kind") not in C.POPULATION_SHAPES:
        kinds = ", ".join(C.POPULATION_SHAPES)
        wrong = f"is of the kind {shape.get('kind')!r}: a population's shape is one of {kinds},"
        wrong += " drawn for each member"
    else:
        wrong = None
    if wrong:
        report.add("population.shape", f"{file}: the shape at {at} {wrong}.", file, at)
        return
    spec = SHAPES[shape["kind"]]
    good = is_id(shape.get("representation_id")) and shape["representation_id"] not in seen
    frame = shape.get("frame_id")
    good = good and isinstance(frame, str) and (frame in frames or frame == "world")
    if good:
        seen.add(shape["representation_id"])
        good = all(RULES[DIMENSIONS[key]](shape.get(key)) for key in spec["fields"])
    if good and "see_through" in shape:
        good = spec["inside"] and isinstance(shape["see_through"], bool)
    if not good:
        dimensions = "; ".join(f"{key}: {RULE_WORDS[DIMENSIONS[key]]}" for key in spec["fields"])
        said = f"needs an id of its own, a declared frame, its kind's dimensions ({dimensions}) and"
        said += " see_through, where it is given, true or false on a shape with an inside"
        words = f"{file}: the shape at {at} of a population {said}."
        report.add("representation.field", words, file, at)
        return
    name = shape["representation_id"]
    placed = population_shape_placed(shape, tracks, frames)
    if placed:
        words = f"{file}: the shape {name!r} of a population {placed}."
        report.add("population.shape", words, file, at)
        return
    turned = [key for key in spec["fields"] if DIMENSIONS[key] == "unit"]
    units = []
    for key in turned:
        what = f"the {key} of the shape {name!r}"
        units.append(unit(report, shape[key], 3, file, f"{at}.{key}", what))
    if all(units) and spec["across"] is not None:
        holds, words = ACROSS[spec["across"]]
        if not holds(shape):
            said = f"{file}: the {shape['kind']} {name!r} at {at} needs {words}."
            report.add("representation.field", said, file, at)
    origin(report, shape.get("origin"), file, f"{at}.origin")


def relationship_needs(view):
    """The capabilities a view's relationships need of its reader, decided by their kinds alone, wherever one is given
    (the name table's relationship_capability: a reader of revision 1.6 holds a relationship's kind to no list)."""
    kinds = {relation.get("kind") for relation in section(view, "relationships") if isinstance(relation, dict) and isinstance(relation.get("kind"), str)}
    return {C.RELATIONSHIP_CAPABILITY[kind] for kind in kinds if kind in C.RELATIONSHIP_CAPABILITY}


def same_intervals(first, second):
    """Whether two relationships hold over the same intervals: as many, in the same order, each with the same start_s and
    the same end_s as 64-bit numbers, a null or absent end (the run's end) the same as another."""
    if len(first) != len(second):
        return False
    for a, b in zip(first, second, strict=False):  # as long as each other, held above
        x, y = a.get("end_s"), b.get("end_s")
        if not (C.same_time(a["start_s"], b["start_s"]) and (x is None) == (y is None) and (x is None or C.same_time(x, y))):
            return False
    return True


def check_relationships(report, view, entities, file, required):
    """A view's relationships (section 6): each one's kind in words, its two declared entities and its intervals
    (relationship.field); the capability their kinds need (capability.undeclared, once); and each junction's two
    relationships (junction.ends). Returns (junctions, named): each junction whose ends are as the contract states them,
    {id: {"from", "to", "intervals"}}, its first end, its second and when it holds; and the id of every entity that is the
    `from` of a relationship of a junction's kinds, a junction by its declaration, sound or not."""
    relations = section(view, "relationships")
    sound = []
    for r, relation in enumerate(relations):
        spans = relation.get("intervals") if isinstance(relation, dict) else None
        good = isinstance(relation, dict) and is_text(relation.get("kind")) and all(isinstance(relation.get(key), str) and relation[key] in entities for key in ("from", "to"))
        good = good and isinstance(spans, list) and all(isinstance(span, dict) and C.number(span.get("start_s")) and (span.get("end_s") is None or (C.number(span["end_s"]) and span["start_s"] < span["end_s"])) for span in spans)
        sound.append(bool(good))
        if not good:
            report.add("relationship.field", f"{file}: the relationship at relationships[{r}] needs a kind, two declared entities and its intervals of start_s and end_s.", file, f"relationships[{r}]")
    for need in sorted(relationship_needs(view) - required):
        report.add("capability.undeclared", f"{file}: the view has a relationship of a kind that needs {need} ({' or '.join(kind for kind, said in C.RELATIONSHIP_CAPABILITY.items() if said == need)}), which the run does not require.", file, "relationships")
    # A junction's relationships, by its id: each (its place, the relationship, whether it is sound).
    ends = {}
    for r, relation in enumerate(relations):
        if isinstance(relation, dict) and isinstance(relation.get("kind"), str) and relation["kind"] in C.JUNCTION_KINDS and isinstance(relation.get("from"), str):
            ends.setdefault(relation["from"], []).append((r, relation, sound[r]))
    junctions = {}
    first_kind, second_kind = C.JUNCTION_KINDS
    for junction, held in ends.items():
        if not all(good for _, _, good in held):
            continue  # a relationship of it that is not sound is said as relationship.field, and the junction not on
        first = [relation for _, relation, _ in held if relation["kind"] == first_kind]
        second = [relation for _, relation, _ in held if relation["kind"] == second_kind]
        if len(first) != 1 or len(second) != 1:
            wrong = f"has {len(first)} relationships of the kind {first_kind} and {len(second)} of the kind {second_kind}: exactly one of each"
        elif first[0]["to"] == second[0]["to"]:
            wrong = f"has both its ends at {first[0]['to']!r}: a junction joins two different entities"
        elif junction in (first[0]["to"], second[0]["to"]):
            wrong = "has itself as one of its ends: a junction joins two other entities"
        elif not same_intervals(first[0]["intervals"], second[0]["intervals"]):
            wrong = f"holds its first end over {first[0]['intervals']!r} and its second over {second[0]['intervals']!r}: its two relationships hold over the same intervals"
        else:
            junctions[junction] = {"from": first[0]["to"], "to": second[0]["to"], "intervals": first[0]["intervals"]}
            continue
        report.add("junction.ends", f"{file}: the junction {junction!r} {wrong}.", file, f"relationships[{held[0][0]}]")
    return junctions, set(ends)


def check_directed(report, view, tracks, entities, named, file):
    """A quantity that says how it is signed (directed) is of junctions: each declared entity of its track is one by its
    declaration (`named`: the `from` of a relationship of a junction's kinds). A word other than the contract's is said
    by the quantity's own check, and an entity that is not declared by the track's. A large
    sheet's junctions (revision 2.0, step 5) are the members of a population that joins another,
    by its declaration, sound or not: a track of such a population may say it, and so may a track
    of such members by their ids; a track of a population that joins none may not."""
    joining = {
        item["domain_id"]
        for item in section(view, "domains")
        if isinstance(item, dict) and item.get("kind") == "population"
        and is_id(item.get("domain_id"))
        and "joins" in item
    }
    populations = declared_populations(view)
    for t, track in enumerate(section(view, "tracks")):
        mine = isinstance(track, dict) and isinstance(track.get("track_id"), str) and tracks.get(track["track_id"]) is track
        if not (mine and "directed" in quantity_of(track)):
            continue
        named_population = track.get("population_id") if "entity_ids" not in track else None
        if isinstance(named_population, str) and named_population in populations - joining:
            said = "says how it is signed (directed), and its population"
            said += f" {named_population!r} is of no junctions (a population that says joins)"
            where = f"tracks[{t}].quantity.directed"
            words = f"{file}: the quantity of the track {track['track_id']!r} {said}."
            report.add("quantity.field", words, file, where)
            continue
        if not isinstance(track.get("entity_ids"), list):
            continue
        stray = (item for item in track["entity_ids"] if isinstance(item, str) and item in entities)
        stray = (item for item in stray if item not in named)
        stray = next((item for item in stray if population_of(item, joining) is None), None)
        if stray is not None:
            report.add("quantity.field", f"{file}: the quantity of the track {track['track_id']!r} says how it is signed (directed), and its entity {stray!r} is no junction (an entity with a relationship of the kind {C.JUNCTION_KINDS[0]} and one of the kind {C.JUNCTION_KINDS[1]}).", file, f"tracks[{t}].quantity.directed")


def where_problem(where, population, tracks, frames):
    """What is wrong with a summary's `where`, as (code, words), or None: a box of a frame the view
    declares (or world), its low and high three numbers each, the low below the high in each part;
    or one category of a categorical quantity of the population, a number its categories name;
    each with its kind's fields and nothing more. A number of JSON that is not finite is
    value.finite, and nothing more is said of it. The reader's validator holds the same
    (whereProblem)."""
    kind = where.get("kind") if isinstance(where, dict) else None
    fields = C.SUMMARY_WHERE.get(kind) if isinstance(kind, str) else None
    if fields is None or set(where) != {"kind", *fields}:
        kinds = " or ".join(f"a {k} ({', '.join(f)})" for k, f in C.SUMMARY_WHERE.items())
        return ("quantity.summary", f"narrows it by a where that is not {kinds}, and nothing more")
    if kind == "box":
        corners = [where["low"], where["high"]]
        three = all(isinstance(c, list) and len(c) == 3 for c in corners)
        three = three and all(map(number_kind, corners[0] + corners[1]))
        if three and any(number_kind(item) == "infinite" for c in corners for item in c):
            return ("value.finite", "narrows it by a box with a number that is not finite")
        frame = where["frame_id"]
        if not (isinstance(frame, str) and (frame == "world" or frame in frames)):
            return ("quantity.summary", f"narrows it by a box in {frame!r}, no frame of the view")
        if not (three and all(a < b for a, b in zip(*corners, strict=True))):
            said = "narrows it by a box whose low and high are not three numbers each, the low"
            return ("quantity.summary", f"{said} below the high in each")
        return None
    track = tracks.get(where["track_id"]) if isinstance(where["track_id"], str) else None
    quantity = quantity_of(track) if isinstance(track, dict) else {}
    names = quantity.get("categories") if quantity.get("role") == "categorical" else None
    ours = isinstance(track, dict) and track.get("population_id") == population
    if not (ours and "entity_ids" not in track and isinstance(names, dict)):
        said = f"narrows it by the category of {where['track_id']!r}, which is no categorical"
        return ("quantity.summary", f"{said} quantity of the population {population!r}")
    value = where["value"]
    if not (C.whole(value) and str(int(value)) in names):
        said = f"narrows it by the category {value!r}, which is no number {where['track_id']!r}"
        return ("quantity.summary", f"{said} names")
    return None


def bins_problem(quantity):
    """What is wrong with a distribution's bins, its quantity's members, as (code, words), or None:
    each gives low and high, two numbers, half open [low, high), each low below its high, in order
    and not overlapping (no low below the high of the bin before it); a number that is not finite
    is value.finite. Members the quantity does not list as the contract does are said by its own
    check (quantity.field), and nothing more here. The reader's validator holds the same
    (binsProblem)."""
    members = quantity.get("members")
    if "members" in quantity and listed_members(quantity) is None:
        return None
    if not isinstance(members, list):
        return ("quantity.summary", "is a distribution, whose bins are its quantity's members")
    edges = [[member.get(key) for key in C.BIN_KEYS] for member in members]
    if not all(all(map(number_kind, pair)) for pair in edges):
        return ("quantity.summary", "is a distribution, each of whose bins gives low and high")
    if any(number_kind(item) == "infinite" for pair in edges for item in pair):
        return ("value.finite", "is a distribution with a bin's edge that is not finite")
    for k, (low, high) in enumerate(edges):
        if not low < high or (k and low < edges[k - 1][1]):
            said = f"is a distribution whose bin {members[k]['member_id']!r} is"
            said += f" [{low!r}, {high!r}): each bin's low below its high, the bins in order and"
            return ("quantity.summary", f"{said} not overlapping")
    return None


def summary_problem(track, view, tracks, frames):
    """What is wrong with a summary recorded over a population (revision 2.0, step 5;
    POPULATIONS.md, "Summaries", with answer 11), as (code, words), or None, held in this order:
    an object of the contract's keys; a population the view declares, by its declaration; a
    quantity of that population's own entity alone, on its entities; a statistic of the table; the
    quantity of the population it is of, where the statistic needs one (all but a count), one
    number for each member; q, a quantile's alone, from 0 to 1; its `where`; and a distribution's
    bins, or, of any other statistic, one number (no members, no components, no category). Its
    numbers are the run's: no validator works one out again from the members' rows. The reader's
    validator holds the same (summaryProblem)."""
    quantity, summarised = quantity_of(track), "quantity.summary"
    summary = quantity.get("summary")
    if not (isinstance(summary, dict) and set(summary) <= set(C.SUMMARY_KEYS)):
        keys = ", ".join(C.SUMMARY_KEYS)
        return (summarised, f"gives a summary that is not an object of {keys}")
    domains = [d for d in section(view, "domains") if isinstance(d, dict)]
    domains = [d for d in domains if d.get("kind") == "population" and is_id(d.get("domain_id"))]
    declared = {d["domain_id"]: d for d in domains}
    name = summary.get("population_id")
    population = declared.get(name) if isinstance(name, str) else None
    if population is None:
        return (summarised, f"summarises {name!r}, which is no population the view declares")
    own = population.get("entity_id")
    alone = track.get("entity_ids") == [own] and track.get("association", "entity") == "entity"
    if not alone:
        return (summarised, f"is not a quantity of the population's own entity {own!r} alone")
    statistic = summary.get("statistic")
    spec = C.SUMMARY_STATISTICS.get(statistic) if isinstance(statistic, str) else None
    if spec is None:
        table = ", ".join(C.SUMMARY_STATISTICS)
        return (summarised, f"gives the statistic {statistic!r}, none of {table}")
    if spec["of_track"] != ("of_track_id" in summary):
        said = "names no quantity it is of"
        said = "names the quantity it is of (of_track_id)" if spec["of_track"] else said
        return (summarised, f"is a {statistic}, which {said}")
    if spec["of_track"]:
        named = summary["of_track_id"]
        of = tracks.get(named) if isinstance(named, str) else None
        theirs = quantity_of(of) if isinstance(of, dict) else {}
        one = "components" not in theirs and "members" not in theirs
        one = one and theirs.get("role") != "categorical"
        # What else is wrong with that track (both its entities and its population, or a quantity
        # not on its entities) is said by its own check (population.track), and nothing more here.
        ours = isinstance(of, dict) and of.get("kind") == "quantity"
        if not (ours and of.get("population_id") == name and one):
            said = f"is of {named!r}, which is no quantity of one number for each member of"
            return (summarised, f"{said} {name!r}")
    if (statistic == "quantile") != ("q" in summary):
        return (summarised, "gives q where it is a quantile, and only there")
    if "q" in summary:
        kind = number_kind(summary["q"])
        if kind == "infinite":
            return ("value.finite", "gives a q that is not finite")
        if kind is None or not 0 <= summary["q"] <= 1:
            return (summarised, "gives a q that is not a number from 0 to 1")
    if "where" in summary:
        found = where_problem(summary["where"], name, tracks, frames)
        if found:
            return found
    if statistic == "distribution":
        return bins_problem(quantity)
    many = any(key in quantity for key in ("members", "components"))
    if many or quantity.get("role") == "categorical":
        return (summarised, f"is a {statistic}, one number: no members, components or category")
    return None


def check_summaries(report, view, tracks, frames, file):
    """Each summary recorded over a population (summary_problem), said once for its track. A bin's
    low and high on the members of a quantity that is no distribution would be passed over in
    silence: they are quantity.summary too (the lane's choice). The reader's validator holds the
    same."""
    for t, track in enumerate(section(view, "tracks")):
        mine = isinstance(track, dict) and isinstance(track.get("track_id"), str)
        mine = mine and tracks.get(track["track_id"]) is track
        quantity = quantity_of(track) if mine else {}
        at, found = f"tracks[{t}].quantity", None
        if "summary" in quantity:
            found = summary_problem(track, view, tracks, frames)
        members = quantity.get("members") if isinstance(quantity.get("members"), list) else []
        edged = any(isinstance(m, dict) and any(k in m for k in C.BIN_KEYS) for m in members)
        if "summary" not in quantity and edged:
            said = "gives a member a bin's low or high, and is no distribution"
            found = ("quantity.summary", said)
        if found:
            code, said = found
            words = f"{file}: the quantity of the track {track['track_id']!r} {said}."
            report.add(code, words, file, at)


def detail_entry(entry, name, seen, level):
    """What is wrong with one entry of a view's detail, in words; None where nothing is."""
    named = C.DETAIL[name]
    if not isinstance(entry, dict):
        return "is not an object"
    if not is_id(entry.get("id")):
        return "has no id of the contract's form"
    if entry["id"] in seen:
        return f"gives the id {entry['id']!r}, which another entry of the view's detail has"
    applies = entry.get("applies_to")
    if applies != "run" and not (isinstance(applies, dict) and applies and set(applies) <= set(C.DETAIL_APPLIES) and all(isinstance(names, list) and names and all(isinstance(item, str) for item in names) for names in applies.values())):
        return f"applies to neither \"run\" nor an object of {', '.join(C.DETAIL_APPLIES)} (one or more, and no other), each a list of ids"
    if not is_text(entry.get("says")):
        return "does not say in words what it declares"
    for key in named["words"]:
        if key in entry and not is_text(entry[key]):
            return f"gives {key} that is not words"
    for key in named["lists"]:
        if key in entry and not (isinstance(entry[key], list) and all(is_text(item) for item in entry[key])):
            return f"gives {key} that is not a list of words"
    for key in named["flags"]:
        if key in entry and not isinstance(entry[key], bool):
            return f"gives {key} that is not true or false"
    # Revision 2.0, step 8: what models a part is a physical approximation's alone.
    physical = name == "physical_approximation"
    stray = [] if physical else [key for key in C.DETAIL_PHYSICAL_ONLY if key in entry]
    if stray:
        return f"gives {stray[0]}, which only a physical approximation gives"
    if "stage" in entry:
        if name != "recording_reduction":
            return "gives a stage, which only a recording reduction has"
        if entry["stage"] not in C.DETAIL_STAGES:
            return f"gives the stage {entry['stage']!r}, which is not one of {', '.join(C.DETAIL_STAGES)}"
        if entry["stage"] == "packaging" and level == "source":
            return "states a reduction of the packaging in a source package, which no packager has made"
    return None


def pieces_wrong(report, entry, at, file, example):
    """An entry's pieces (MODELLED_PARTS.md, answers 1 to 3): a list, not empty, each an object of
    id and role and nothing more, its id of the form PIECE_PATTERN and once in the entry, its role
    one of the four. A package that carries example names none in the engine's namespace (rule 12,
    name.reserved). No piece is looked up (answer 2). What is wrong is said as detail.field."""
    pieces, seen = entry["pieces"], set()
    if not (isinstance(pieces, list) and pieces):
        return "gives pieces that are not a list of one or more", "pieces"
    for p, piece in enumerate(pieces):
        where = f"pieces[{p}]"
        if not (isinstance(piece, dict) and set(piece) == set(C.PIECE_KEYS)):
            keys = " and ".join(C.PIECE_KEYS)
            said = f"gives a piece at {where} that is not an object of {keys} and nothing more"
            return said, where
        named = piece["id"]
        if not (isinstance(named, str) and re.fullmatch(C.PIECE_PATTERN, named)):
            said = f"gives a piece whose id {named!r} is not words joined by dots (each but the"
            said += " last [a-z][a-z0-9_]*, the last [a-z][A-Za-z0-9_]*, two at least), then @"
            said += " and a"
            return f"{said} whole number from 0 with no leading zero", f"{where}.id"
        if piece["role"] not in C.PIECE_ROLES:
            said = f"gives the piece {named!r} the role {piece['role']!r}"
            return f"{said}: one of {', '.join(C.PIECE_ROLES)}", f"{where}.role"
        if named in seen:
            return f"names the piece {named!r} twice", f"{where}.id"
        seen.add(named)
        if example and named.split(".")[0] == C.ENGINE_NAMESPACE:
            said = f"names the piece {named!r}, in the engine's own namespace, and the package's"
            said += " numbers are invented: an example never speaks for the engine"
            words = f"{file}: the entry {entry['id']!r} {said}."
            report.add("name.reserved", words, file, f"{at}.{where}.id")
    return None


def parameters_held(report, entry, at, file, known):
    """An entry's numbers as it ran (MODELLED_PARTS.md, answer 4): a list, not empty, each an
    object of parameter_id, value and source and nothing more, said as detail.field; the parameter
    declared by the manifest and its value of a kind a run's parameter may have, under the codes a
    run's parameter gives (run.parameters, value.finite); once in the entry, and its source in
    words (detail.field). Where the run gives the parameter too, the two are equal, the kind judged
    before the value: true is not 1 and false is not 0 (same_value; detail.field)."""
    values, seen = entry["parameters"], set()

    def said_of(code, said, where):
        report.add(code, f"{file}: the entry {entry['id']!r} {said}.", file, where)

    if not (isinstance(values, list) and values):
        said = "gives parameters that are not a list of one or more"
        said_of("detail.field", said, f"{at}.parameters")
        return
    for p, item in enumerate(values):
        where = f"{at}.parameters[{p}]"
        if not (isinstance(item, dict) and set(item) == set(C.DETAIL_PARAMETER_KEYS)):
            keys = ", ".join(C.DETAIL_PARAMETER_KEYS)
            said = f"gives a parameter that is not an object of {keys} and nothing more"
            said_of("detail.field", said, where)
            continue
        named, value = item["parameter_id"], item["value"]
        if not (isinstance(named, str) and named in known["declared"]):
            said = f"gives the parameter {named!r}, which the manifest does not declare"
            said_of("run.parameters", said, f"{where}.parameter_id")
            continue
        if named in seen:
            said_of("detail.field", f"gives the parameter {named!r} twice", f"{where}.parameter_id")
            continue
        seen.add(named)
        kind = value_kind(value)
        if kind == "infinite":
            said = f"gives the parameter {named!r} a number that is not finite"
            said_of("value.finite", said, f"{where}.value")
            continue
        if kind is None:
            said = f"gives the parameter {named!r} a value that is not a number, words, or true or"
            said_of("run.parameters", f"{said} false", f"{where}.value")
            continue
        if not is_text(item["source"]):
            said = f"gives the parameter {named!r} no source in words"
            said_of("detail.field", said, f"{where}.source")
        given = known["given"]
        theirs = given.get(named) if isinstance(given, dict) else None
        if theirs is not None and value_kind(theirs) in ("flag", "words", "number"):
            if not same_value(theirs, value):
                said = f"gives the parameter {named!r} the value {value!r}, and its run gives"
                said += f" {theirs!r}: one value, of one kind (true is not 1, false is not 0)"
                said_of("detail.field", said, f"{where}.value")


def flows_held(report, entry, at, file, known):
    """What a component reads and what it sets (MODELLED_PARTS.md, answer 9): where given, an
    object of one or both of its keys and no other; each list not empty, of ids each once, each a
    track or a field the view declares, or a kind of event in an event's form (rule 12 holds for
    one in cells: name.reserved). Nothing else: a component may read what it sets, and two entries
    may set one track. detail.field."""

    def said_of(said, where):
        report.add("detail.field", f"{file}: the entry {entry['id']!r} {said}.", file, where)

    for key, keys in (("reads", C.READS_KEYS), ("sets", C.SETS_KEYS)):
        if key not in entry:
            continue
        given = entry[key]
        if not (isinstance(given, dict) and given and set(given) <= set(keys)):
            said = f"gives {key} that is not an object of one or both of {' and '.join(keys)}"
            said_of(f"{said}, and no other", f"{at}.{key}")
            continue
        for part, items in given.items():
            where = f"{at}.{key}.{part}"
            good = isinstance(items, list) and items
            good = good and all(isinstance(item, str) for item in items)
            if not (good and len(set(items)) == len(items)):
                said = f"gives {key}.{part} that is not a list, not empty, of ids each once"
                said_of(said, where)
                continue
            if part == "event_kinds":
                form = C.NAMESPACED_PATTERN
                bad = next((item for item in items if not re.fullmatch(form, item)), None)
                if bad is not None:
                    said = f"sets the kind of event {bad!r}, which is not written"
                    said_of(f"{said} <namespace>.<word>", where)
                    continue
                for item in items:
                    kinds, example = C.CELLS_EVENT_KINDS, known["example"]
                    reserved(report, item, kinds, example, "kind of event", file, where)
                continue
            pool = known["tracks"] if part == "tracks" else known["fields"]
            what = "track" if part == "tracks" else "field"
            stray = next((item for item in items if item not in pool), None)
            if stray is not None:
                said = f"names in {key}.{part} the {what} {stray!r}, which the view does not"
                said_of(f"{said} declare", where)


def check_detail(report, view, file, level, manifest=None, run=None):
    """A view's three declarations of detail (section 10.3): each entry's form, what it applies to among the view's own
    tracks, entities and shapes, and a physical approximation wherever a track is simulated or
    reconstructed. Revision 2.0, step 8 (MODELLED_PARTS.md): a physical approximation's pieces,
    its numbers as it ran (against the manifest's declared parameters and the run's own, `manifest`
    and `run`), and what a component reads and sets."""
    detail = view.get("detail")
    if not isinstance(detail, dict):
        return  # a required section, said with the others (check_run)
    if set(detail) != set(C.DETAIL) or not all(isinstance(detail[name], list) for name in C.DETAIL):
        report.add("detail.field", f"{file}: detail holds exactly the three lists {', '.join(C.DETAIL)}, each a list (it may be empty).", file, "detail")
        return
    # The ids as the view declares them; an id that is not a string declares nothing (it is said by its own check).
    listed = lambda section, key: {item[key] for item in view.get(section) or [] if isinstance(item, dict) and isinstance(item.get(key), str)} if isinstance(view.get(section), list) else set()  # noqa: E731
    declared = {"tracks": listed("tracks", "track_id"), "entities": listed("entities", "id"), "representations": listed("representations", "representation_id")}
    seen, populations = set(), declared_populations(view)
    manifest = manifest if isinstance(manifest, dict) else {}
    named = {
        "tracks": declared["tracks"],
        "fields": listed("fields", "field_id"),
        "example": "example" in manifest,
        "declared": {
            item["parameter_id"]
            for item in section(manifest, "parameters")
            if isinstance(item, dict) and isinstance(item.get("parameter_id"), str)
        },
        "given": run.get("parameters") if isinstance(run, dict) else None,
    }

    def known(key, item):
        """Whether the view declares what an entry applies to, a member of a population too."""
        if item in declared[key]:
            return True
        return key == "entities" and population_of(item, populations) is not None

    for name in C.DETAIL:
        for k, entry in enumerate(detail[name]):
            at = f"detail.{name}[{k}]"
            wrong = detail_entry(entry, name, seen, level)
            if wrong:
                report.add("detail.field", f"{file}: the entry at {at} {wrong}.", file, at)
                continue
            seen.add(entry["id"])
            if name == "physical_approximation":
                wrong = None
                if "pieces" in entry:
                    wrong = pieces_wrong(report, entry, at, file, named["example"])
                if wrong:
                    words = f"{file}: the entry {entry['id']!r} {wrong[0]}."
                    report.add("detail.field", words, file, f"{at}.{wrong[1]}")
                if "parameters" in entry:
                    parameters_held(report, entry, at, file, named)
                flows_held(report, entry, at, file, named)
            if entry["applies_to"] == "run":
                continue
            # A member of a population the view declares is taken by its form (check_member_ids
            # holds its number).
            given = ((key, item) for key, names in entry["applies_to"].items() for item in names)
            stray = next(((key, item) for key, item in given if not known(key, item)), None)
            if stray:
                what = {"tracks": "track", "entities": "entity", "representations": "shape"}.get(stray[0], stray[0])
                report.add("detail.applies", f"{file}: the entry {entry['id']!r} of {name} applies to the {what} {stray[1]!r}, which the view does not declare.", file, f"{at}.applies_to.{stray[0]}")
    # A track whose id is past ID_LIMIT is refused where it is declared (track.id) and is counted
    # here neither: its id was quoted by detail.physical (the table of sets of the D3 round).
    physical = [
        track.get("track_id")
        for track in view.get("tracks") or []
        if isinstance(track, dict)
        and isinstance(track.get("origin"), dict)
        and track["origin"].get("kind") in C.DETAIL_PHYSICAL_ORIGINS
        and not (isinstance(track.get("track_id"), str) and len(track["track_id"]) > C.ID_LIMIT)
    ] if isinstance(view.get("tracks"), list) else []
    if physical and not detail["physical_approximation"]:
        report.add("detail.physical", f"{file}: the track {physical[0]!r} is {' or '.join(C.DETAIL_PHYSICAL_ORIGINS)}, and the view declares no physical approximation.", file, "detail.physical_approximation")


def check_run(package, manifest, k, run, ids):
    report, level = package.report, package.level
    at = f"runs[{k}]"
    other = "replay" if level == "source" else "source_arrays"
    mine = "source_arrays" if level == "source" else "replay"
    good = is_id(run.get("run_id")) and is_id(run.get("case_id")) and is_text(run.get("label")) and C.safe_path(run.get("view")) and C.safe_path(run.get(mine)) and other not in run
    if not good:
        report.add("run.entry", f"{C.MANIFEST_FILE}: the run at {at} needs run_id, case_id, label, view and, at the {level} level, {mine} and no {other}.", C.MANIFEST_FILE, at)
        return None
    run_id = run["run_id"]
    if run_id in ids:
        report.add("run.twice", f"{C.MANIFEST_FILE}: the run id {run_id!r} is used twice.", C.MANIFEST_FILE, at)
        return None
    ids.add(run_id)
    package.sound_runs.append((k, run))
    file = run["view"]
    view = package.json_file(file, C.JSON_LIMIT, field=f"{at}.view")
    index = Index(package, run[mine], level, run_id, view=run["view"])
    if index.data is not None:
        index.read_resources()
    if level == "play":
        check_documents(package, run, at, view)
    if not isinstance(view, dict):
        if not package.unread(file):
            report.add("view.field", f"{file} is not a JSON object.", file)
        return {"run": run_id, "tracks": 0}
    if view.get("format") != C.VIEW_FORMAT:
        report.add("view.format", f"{file} gives the format {view.get('format')!r}, not {C.VIEW_FORMAT}.{named_format(view.get('format'))}", file, "format")
        return {"run": run_id, "tracks": 0}
    check_version(report, view, file)
    if view.get("run_id") != run_id:
        report.add("view.run", f"{file} gives the run {view.get('run_id')!r}; the manifest names it for {run_id!r}.", file, "run_id")
    for key, kind in (("time", dict), ("completion", dict), ("coordinates", dict), ("frames", list), ("entities", list), ("relationships", list), ("representations", list), ("domains", list), ("fields", list), ("streams", list), ("tracks", list), ("events", (list, str)), ("provenance", dict), ("unavailable", list), ("detail", dict)):
        if not isinstance(view.get(key), kind):
            report.add("view.field", f"{file}: the section {key} is missing or of the wrong type.", file, key)
    check_capabilities(report, view, file)
    # A capability the manifest requires, every run requires (section 5.6).
    asked, own = manifest.get("required_capabilities"), view.get("required_capabilities")
    if isinstance(asked, list) and isinstance(own, list):
        for name in asked:
            if isinstance(name, str) and name not in own:
                report.add("capability.scope", f"{C.MANIFEST_FILE} requires {name!r}, and the run {run_id!r} does not ({file}): a package requires only what every run requires.", C.MANIFEST_FILE, "required_capabilities")
    time = view.get("time") if isinstance(view.get("time"), dict) else {}
    start, end = time.get("start_s"), time.get("end_s")
    timed = C.number(start) and C.number(end) and start <= end and is_text(time.get("origin"))
    if not timed:
        report.add("view.time", f"{file}: time gives start_s {start!r} and end_s {end!r} with its origin in words: two finite numbers in order.", file, "time")
    completion = view.get("completion") if isinstance(view.get("completion"), dict) else {}
    spans = completion.get("valid_intervals")
    good = completion.get("status") in C.COMPLETIONS and isinstance(spans, list) and all(isinstance(span, dict) and C.number(span.get("start_s")) and C.number(span.get("end_s")) and span["start_s"] <= span["end_s"] for span in spans)
    good = good and (not timed or all(start <= span["start_s"] and span["end_s"] <= end for span in spans))
    good = good and (completion.get("status") != "complete" or (timed and len(spans) == 1 and C.same_time(spans[0]["start_s"], start) and C.same_time(spans[0]["end_s"], end)))
    # A partial run has state somewhere; a failed one may have none. Either says in words why it has no more.
    good = good and (completion.get("status") != "partial" or len(spans) >= 1)
    good = good and (completion.get("status") == "complete" or is_text(completion.get("reason")))
    if not good:
        report.add("view.completion", f"{file}: completion gives a status of {', '.join(C.COMPLETIONS)} and its valid intervals inside the run's time; a complete run has the one interval of the whole run, a partial run at least one, and a partial or failed run its reason in words.", file, "completion")
    span, valid = ((start, end) if timed else None), (spans if good else None)
    coordinates = view.get("coordinates") if isinstance(view.get("coordinates"), dict) else {}
    if coordinates.get("handedness") != "right" or coordinates.get("length_unit") not in C.LENGTH_UNITS or coordinates.get("quaternion_order") != C.QUATERNION_ORDER:
        report.add("view.coordinates", f"{file}: coordinates are right-handed, in one of {', '.join(C.LENGTH_UNITS)}, with quaternions as {C.QUATERNION_ORDER}.", file, "coordinates")
    check_detail(report, view, file, level, manifest, run)
    if index.data is None:
        return {"run": run_id, "tracks": 0}
    used, left_limits = {}, set()
    required = {name for name in section(view, "required_capabilities") if isinstance(name, str)}
    # A run whose index holds an array reads it as a binary resource (section 5.6).
    if index.data["arrays"] and C.ARRAYS_CAPABILITY not in required:
        report.add("capability.undeclared", f"{file}: the run's index holds {len(index.data['arrays'])} arrays, which need {C.ARRAYS_CAPABILITY}, and the run does not require it.", file, "required_capabilities")
    # An array whose descriptor gives bricks needs array_bricks@1, whatever it gives (step 4).
    if index.bricked and C.BRICKS_CAPABILITY not in required:
        said = f"{index.bricked} arrays of the run's index give bricks"
        need = f"which need {C.BRICKS_CAPABILITY}, and the run does not require it"
        where = "required_capabilities"
        report.add("capability.undeclared", f"{file}: {said}, {need}.", file, where)
    streams = check_streams(report, view, index, file, used, left_limits, span, valid)
    # The ids of the declared entities, and (revision 2.0, step 5) every id of a member's form for
    # a declared population. An entity whose id is past ID_LIMIT is refused where it is declared
    # (check_entities) and stands here neither: a track that names it names no declared entity, is
    # said once (track.entity, which quotes no entity) and its rows are not read (D3 of the lead's
    # check of af190ff14, 11 December 2026: each wrong row of a track on it quoted the id).
    populations = declared_populations(view)
    listed = [entity for entity in section(view, "entities") if isinstance(entity, dict)]
    declared = {
        item["id"]: item
        for item in listed
        if isinstance(item.get("id"), str) and len(item["id"]) <= C.ID_LIMIT
    }
    known = Known(declared, populations)
    ranged = set()  # the arrays named where a scale is read from them (gives_range)
    members = []  # each entry of a track of a population, held once the populations are read
    grids = []  # each entry of a field's track, held once the fields are read (step 6)
    exchanges = []  # each entry of an exchange, held once the fields are read (step 6)
    tracks, sampled, points = check_tracks(
        report, view, index, streams, known, file, used, required, left_limits, ranged, members,
        grids, exchanges,
    )
    frames = check_frames(report, view, tracks, file)
    example = "example" in manifest  # an example, whose numbers are invented, never speaks for the engine
    entities, lives = check_entities(report, view, frames, file, required, example)
    first, last = (start, end) if timed else (None, None)
    domains = check_domains(
        report, view, index, entities, lives, frames, file, first, last, used, required, example
    )
    # Each entry on a domain's elements against its epoch, and its rows read only then (D490).
    check_on_domains(
        report, view, index, tracks, points, domains, file, used, left_limits, sampled
    )
    # Revision 2.0, step 5: each entry of a population's track against its epoch and its table,
    # and each member's id where an entity's is taken.
    check_on_populations(report, view, index, tracks, members, domains, file)
    check_member_ids(report, entity_places(view), populations, lives.populations, file)
    # Revision 2.0, steps 3 and 6: the fields, given by a rule or on a grid, each field track's
    # entries against its grid, and each quantity sampled from a field.
    span = (start, end) if timed else (None, None)
    fields, sound = check_fields(report, view, entities, frames, file, *span, required)
    presents = check_on_fields(
        report, view, index, tracks, grids, fields, sound, entities, file, used, ranged, sampled
    )
    # Each exchange between bodies and a field, held to its grid (and a population's epoch).
    check_on_exchanges(
        report, view, index, tracks, exchanges, fields, sound, presents, domains, file, sampled
    )
    # Revision 2.0, step 4: each chunk's least and most, on every array a place of the view names.
    check_ranges(report, index, used, ranged)
    check_sampled(report, view, tracks, fields, file)
    check_lives(report, sampled, lives, file)
    check_shapes(report, view, entities, frames, tracks, domains, file, required)
    _, named = check_relationships(report, view, entities, file, required)
    # Revision 2.0, step 8: the view's body models, each bound to a kind of the registry.
    check_body_models(report, view, entities, frames, tracks, file, required)
    check_directed(report, view, tracks, entities, named, file)
    # Revision 2.0, step 5: each summary recorded over a population.
    check_summaries(report, view, tracks, frames, file)
    events, events_file = read_events(package, view, file, run_id)
    package.seen[run_id] = {"view": view, "events": events}  # what the comparisons hold across runs
    # A run with an event needs the reader of events (section 5.6).
    if events and C.EVENTS_CAPABILITY not in required:
        report.add("capability.undeclared", f"{file}: the run has {len(events)} events, which need {C.EVENTS_CAPABILITY}, and the run does not require it.", file, "required_capabilities")
    check_events(report, events, events_file, view, tracks, entities, streams, start if timed else None, end if timed else None, example)
    check_member_ids(report, event_places(events), populations, lives.populations, events_file)
    # The document the view's provenance names is read too, as JSON, for a path of a machine (as every document is).
    reference = view["provenance"].get("reference") if isinstance(view.get("provenance"), dict) else None
    if isinstance(reference, str):
        path = C.join(C.folder_of(file), reference) if C.safe_path(reference) else None
        if path is not None:
            package.json_file(path, C.JSON_LIMIT, field="provenance.reference")
        elif level == "source":  # at the play level it is said with the run's documents
            report.add("path.form", f"{file}: {reference!r} is not a path inside the package.", file, "provenance.reference")
    return {"run": run_id, "tracks": len(tracks), "arrays": len(index.arrays), "events": len(events)}


def named_documents(view):
    """The JSON documents a run's view names beside itself: its events, where they are a file, and its evidence."""
    if not isinstance(view, dict):
        return []
    provenance = view.get("provenance") if isinstance(view.get("provenance"), dict) else {}
    return [path for path in (view.get("events"), provenance.get("reference")) if isinstance(path, str)]


def check_documents(package, run, at, view):
    """A play run's JSON documents are the bytes the manifest's `documents` gives (section 5.7): its view, its index,
    and every document the view names. A reader reads no JSON document of a run that is not listed."""
    report, listed = package.report, run.get("documents")
    listed = listed if isinstance(listed, dict) else {}
    folder = C.folder_of(run["view"])
    wanted = [run["view"], run["replay"]]
    for name in named_documents(view):
        path = C.join(folder, name) if C.safe_path(name) else None
        if path is None:
            report.add("path.form", f"{run['view']}: {name!r} is not a path inside the package.", run["view"])
        else:
            wanted.append(path)
    for path in wanted:
        entry = listed.get(path)
        if not (isinstance(entry, dict) and C.count(entry.get("byte_length")) and isinstance(entry.get("sha256"), str)):
            report.add("document.missing", f"{C.MANIFEST_FILE}: the run {run['run_id']!r} does not give the length and SHA-256 of {path}.", C.MANIFEST_FILE, f"{at}.documents")
            continue
        raw = package.file_bytes(path, C.JSON_LIMIT, field=f"{at}.documents")
        if raw is not None and (len(raw) != entry["byte_length"] or C.sha256(raw) != entry["sha256"]):
            report.add("document.digest", f"{path} is not the {entry['byte_length']:,} bytes with the SHA-256 that {C.MANIFEST_FILE} gives.", path, f"{at}.documents")


def in_view_folder(file, folder):
    """Whether a file lies in the folder of a run's view, or under it. A view at the package's top has the top as its
    folder: a file at the top lies in it, and a file in a folder of its own does not."""
    return C.folder_of(file) == "" if folder == "" else file.startswith(folder + "/")


def check_refused(package, manifest, ids):
    """The picks an engine check refused (the manifest's `refused`): each an entry of its run id, case id and file, the
    run id once across runs and refused, the file outside every run's folder and named once; at the play level held to
    the lengths and digests the entry gives; and the file an object with the entry's run id, the status refused and
    its reason. An entry that is not sound is not read on."""
    report, level, file = package.report, package.level, C.MANIFEST_FILE
    entries = manifest.get("refused", [])
    if not isinstance(entries, list):
        return  # said with the manifest
    folders = [C.folder_of(run["view"]) for run in manifest["runs"] if C.safe_path(run.get("view"))]
    named = set()
    for k, entry in enumerate(entries):
        at = f"refused[{k}]"
        if not (isinstance(entry, dict) and is_id(entry.get("run_id")) and is_id(entry.get("case_id")) and C.safe_path(entry.get("file"))):
            report.add("refused.field", f"{file}: the refused pick at {at} needs a run_id, a case_id and a file inside the package.", file, at)
            continue
        run_id, path = entry["run_id"], entry["file"]
        if run_id in ids:
            report.add("run.twice", f"{file}: the run id {run_id!r} of the refused pick at {at} is used twice: a run id stands once across runs and refused.", file, at)
            continue
        ids.add(run_id)
        if any(in_view_folder(path, folder) for folder in folders):
            report.add("refused.field", f"{file}: the refused pick {run_id!r} names {path}, in the folder of a run's view: a refused pick has no view.", file, f"{at}.file")
            continue
        if path in named:
            report.add("refused.field", f"{file}: the refused pick {run_id!r} names {path}, which another refused pick names.", file, f"{at}.file")
            continue
        named.add(path)
        package.sound_picks.append((k, entry))
        if level == "play":
            listed = entry.get("documents") if isinstance(entry.get("documents"), dict) else {}
            stated = listed.get(path)
            if not (isinstance(stated, dict) and C.count(stated.get("byte_length")) and isinstance(stated.get("sha256"), str)):
                report.add("document.missing", f"{file}: the refused pick {run_id!r} does not give the length and SHA-256 of {path}.", file, f"{at}.documents")
            else:
                raw = package.file_bytes(path, C.JSON_LIMIT, field=f"{at}.file", cap="refused.file")
                if raw is not None and (len(raw) != stated["byte_length"] or C.sha256(raw) != stated["sha256"]):
                    report.add("document.digest", f"{path} is not the {stated['byte_length']:,} bytes with the SHA-256 that {file} gives.", path, f"{at}.documents")
        data = package.json_file(path, C.JSON_LIMIT, field=f"{at}.file", cap="refused.file", invalid="refused.file")
        if not package.unread(path) and not (isinstance(data, dict) and data.get("run_id") == run_id and data.get("status") == "refused" and is_text(data.get("reason"))):
            report.add("refused.file", f"{path} is not an object with the refused pick's run id ({run_id!r}), the status refused and its reason in words.", path)


def check_presentation(package, manifest):
    """The manifest's presentation (revision 2.0, step 7; PRESENTATION.md): an object that names
    its document by a path inside the package, and at the play level gives its exact bytes' length
    and digest; the document read as every document is (under its cap, as JSON, for a path of a
    machine). Each of those is a problem, fatal (answer 19). Where none is said of it, what the
    document says is held (C.presentation_held, against the entries read on and the views read):
    a breach of its meaning is the note presentation.dropped, the document dropped whole and the
    package sound."""
    if "presentation" not in manifest:
        return
    report, file, entry = package.report, C.MANIFEST_FILE, manifest["presentation"]
    if not (isinstance(entry, dict) and isinstance(entry.get("file"), str)):
        said = "presentation is not an object that names its document (file)"
        report.add("manifest.field", f"{file}: {said}.", file, "presentation")
        return
    path, before = entry["file"], len(report.problems)
    if not C.safe_path(path):
        said = f"the presentation's file {path!r} is not a path inside the package"
        report.add("path.form", f"{file}: {said}.", file, "presentation.file")
        return
    limit, field = C.PRESENTATION_LIMIT, "presentation.file"
    if package.level == "play":
        listed = entry.get("documents") if isinstance(entry.get("documents"), dict) else {}
        stated = listed.get(path)
        given = isinstance(stated, dict) and C.count(stated.get("byte_length"))
        if not (given and isinstance(stated.get("sha256"), str)):
            said = f"the presentation does not give the length and SHA-256 of {path}"
            report.add("document.missing", f"{file}: {said}.", file, "presentation.documents")
        else:
            raw = package.file_bytes(path, limit, field=field)
            length, sha = stated["byte_length"], stated["sha256"]
            if raw is not None and (len(raw) != length or C.sha256(raw) != sha):
                said = f"is not the {length:,} bytes with the SHA-256 that {file} gives"
                report.add("document.digest", f"{path} {said}.", path, "presentation.documents")
    raw = package.raw.get(path)
    if raw is not None and len(raw) > limit:  # read before under another document's cap
        said = f"is {len(raw):,} bytes, over this reader's cap of {limit:,}: it is not read"
        report.add("size.cap", f"{path} {said}.", path, field)
        return
    data = package.json_file(path, limit, field=field)
    if package.unread(path) or len(report.problems) > before:
        return  # a problem of its file, said: no hint is read from it
    runs = [run for _, run in package.sound_runs]
    picks = [pick for _, pick in package.sound_picks]
    views = {run["run_id"]: run["view"] for run in runs}

    def view_of(run_id):
        return package.parsed.get(views.get(run_id))

    wrong = C.presentation_held(data, manifest, runs, picks, view_of)
    if wrong:
        said = f"{wrong}: the document is dropped whole, and the package plays as if it had none"
        report.add("presentation.dropped", f"{path}: {said}.", path)


# ---------------------------------------------------------------- parameters and comparisons (revision 2.0, step 2)


def value_kind(value):
    """What a parameter's value is: "flag" (true or false), "words", "number" (a finite 64-bit number), "infinite" (a
    number of JSON that is not finite: too large for 64 bits), or None (anything else, blank words among it)."""
    if isinstance(value, bool):
        return "flag"
    if isinstance(value, str):
        return "words" if is_text(value) else None
    if isinstance(value, (int, float)):
        return "number" if C.number(value) else "infinite"
    return None


def same_value(a, b):
    """Two parameters' values are one: of one kind and equal, numbers as 64-bit numbers (+0 and -0 are one), and two
    numbers that are not finite where they have one sign. A value of no kind is the same as nothing."""
    kind = value_kind(a)
    if kind is None or kind != value_kind(b):
        return False
    if kind == "number":
        return float(a) == float(b)
    if kind == "infinite":
        return (a > 0) == (b > 0)
    return a == b


def point_key(value):
    """A number of a sweep's point as same_value compares it: a finite number by its 64-bit
    value (+0 and -0 one key), one that is not finite by its sign."""
    if value_kind(value) == "number":
        return ("number", float(value))
    return ("infinite", value > 0)


def numeric(value):
    """A number, finite or not (whether it is finite is value.finite's): never true or false."""
    return value_kind(value) in ("number", "infinite")


def check_comparisons(report, manifest, runs, picks):
    """The manifest's parameters and comparisons, from the manifest alone (docs/spatial_replay_v2/COMPARISONS.md).
    `runs` and `picks`: the entries of runs and of refused that can be read on, as (k, entry), in order. Returns what the
    checks across runs read: the cases (case id -> its members, runs first, each {entry, run, parameters}) and each
    comparison that is an object, with the cases it names that are cases, its control, its changes and its pairs."""
    file = C.MANIFEST_FILE
    declared = {}
    for k, item in enumerate(section(manifest, "parameters")):
        at = f"parameters[{k}]"
        if not (isinstance(item, dict) and is_id(item.get("parameter_id")) and is_text(item.get("label")) and is_text(item.get("unit"))):
            report.add("run.parameters", f"{file}: the parameter at {at} needs a parameter_id, a label and a unit, each in words.", file, at)
        elif item["parameter_id"] in declared:
            report.add("run.parameters", f"{file}: the parameter {item['parameter_id']!r} is declared twice.", file, at)
        else:
            declared[item["parameter_id"]] = item
    cases, members = {}, []
    for kind, entries in (("run", runs), ("refused pick", picks)):
        for k, entry in entries:
            at = f"{'runs' if kind == 'run' else 'refused'}[{k}]"
            values = entry.get("parameters")
            member = {"entry": entry, "run": kind == "run", "parameters": values if isinstance(values, dict) else None}
            if member["parameters"] is None:
                report.add("run.parameters", f"{file}: the {kind} {entry['run_id']!r} gives no parameters: an object, empty where it gives none.", file, f"{at}.parameters")
            for key, value in (member["parameters"] or {}).items():
                if key not in declared:
                    report.add("run.parameters", f"{file}: the {kind} {entry['run_id']!r} gives the parameter {key!r}, which the manifest does not declare.", file, f"{at}.parameters.{key}")
                if value_kind(value) == "infinite":
                    report.add("value.finite", f"{file}: the {kind} {entry['run_id']!r} gives the parameter {key!r} a number that is not finite (too large for a 64-bit number).", file, f"{at}.parameters.{key}")
                elif value_kind(value) is None:
                    report.add("run.parameters", f"{file}: the {kind} {entry['run_id']!r} gives the parameter {key!r} a value that is not a number, words, or true or false.", file, f"{at}.parameters.{key}")
            if "replicate" in entry and not C.count(entry["replicate"]):
                report.add("run.parameters", f"{file}: the {kind} {entry['run_id']!r} gives the replicate {entry['replicate']!r}: a whole number from 0, never true or false.", file, f"{at}.replicate")
            member["at"] = at
            cases.setdefault(entry["case_id"], []).append(member)
            members.append(member)
    for case_id, held in cases.items():
        replicates = set()
        for member in held:
            entry = member["entry"]
            if len(held) > 1 and "replicate" not in entry:
                report.add("run.parameters", f"{file}: the case {case_id!r} has {len(held)} runs and refused picks, and {entry['run_id']!r} gives no replicate.", file, member["at"])
            elif "replicate" in entry and C.count(entry["replicate"]):
                if entry["replicate"] in replicates:
                    report.add("run.parameters", f"{file}: the replicate {entry['replicate']!r} stands twice in the case {case_id!r}.", file, f"{member['at']}.replicate")
                replicates.add(entry["replicate"])
            first = held[0]["parameters"]
            given = member["parameters"]
            if member is not held[0] and first is not None and given is not None and not (set(first) == set(given) and all(same_value(first[key], given[key]) for key in first)):
                report.add("run.parameters", f"{file}: {entry['run_id']!r} does not give the parameters {held[0]['entry']['run_id']!r} gives, and both are of the case {case_id!r}.", file, f"{member['at']}.parameters")
    for parameter_id, item in declared.items():
        if item["unit"] != C.NO_UNIT and any(member["parameters"] is not None and value_kind(member["parameters"].get(parameter_id)) in ("words", "flag") for member in members if parameter_id in (member["parameters"] or {})):
            report.add("run.parameters", f"{file}: the parameter {parameter_id!r} is given words, or true or false, and its unit is {item['unit']!r}, not {C.NO_UNIT!r}.", file, "parameters")

    def value_of(case_id, parameter_id):
        """The value a case gives a parameter: its first run's, or its refused pick's where it has no run."""
        given = next((member["parameters"] for member in cases.get(case_id, []) if member["parameters"] is not None), None)
        return (True, given[parameter_id]) if given is not None and parameter_id in given else (False, None)

    found, named = [], set()
    for k, item in enumerate(section(manifest, "comparisons")):
        at = f"comparisons[{k}]"
        if not isinstance(item, dict):
            report.add("comparison.field", f"{file}: the comparison at {at} is not an object.", file, at)
            continue
        if not is_id(item.get("comparison_id")) or item["comparison_id"] in named:
            report.add("comparison.field", f"{file}: the comparison at {at} has no id of its own.", file, f"{at}.comparison_id")
        else:
            named.add(item["comparison_id"])
        kind = item["kind"] if isinstance(item.get("kind"), str) and item["kind"] in C.COMPARISON_KINDS else None
        if kind is None:
            report.add("comparison.field", f"{file}: the comparison at {at} is of the kind {item.get('kind')!r}, which is not one of {', '.join(C.COMPARISON_KINDS)}.", file, f"{at}.kind")
        else:
            for other, spec in C.COMPARISON_KINDS.items():
                for name in spec["fields"] if other != kind else ():
                    if name in item:
                        report.add("comparison.field", f"{file}: the comparison at {at} is a {kind} and gives {name}, a field of a {other}.", file, f"{at}.{name}")
        if not (is_text(item.get("label")) and is_text(item.get("says"))):
            report.add("comparison.field", f"{file}: the comparison at {at} does not give its label and what it says, in words.", file, at)
        if "same_world" in item and not isinstance(item["same_world"], bool):
            report.add("comparison.field", f"{file}: the comparison at {at} gives same_world as {item['same_world']!r}: true or false.", file, f"{at}.same_world")
        aligned = item.get("aligned_at")
        if "aligned_at" in item and not (isinstance(aligned, dict) and isinstance(aligned.get("event_kind"), str) and re.fullmatch(C.NAMESPACED_PATTERN, aligned["event_kind"]) and C.count(aligned.get("n"))):
            report.add("comparison.field", f"{file}: the comparison at {at} gives aligned_at as no kind of event (<namespace>.<word>) and whole number n from 0.", file, f"{at}.aligned_at")
            aligned = None
        listed, held = item.get("cases"), []
        if not isinstance(listed, list) or len(listed) < 2:
            report.add("comparison.case", f"{file}: the comparison at {at} names no list of at least two cases.", file, f"{at}.cases")
        for case_id in listed if isinstance(listed, list) else []:
            if not is_id(case_id) or case_id in held:
                report.add("comparison.case", f"{file}: the comparison at {at} names a case that is not an id, or names one twice.", file, f"{at}.cases")
            elif case_id not in cases:
                report.add("comparison.case", f"{file}: the comparison at {at} names the case {case_id!r}, which is the case of no run and of no refused pick.", file, f"{at}.cases")
            else:
                held.append(case_id)
        control, changes, pairs = None, [], []
        if kind == "control":
            if not is_id(item.get("control")):
                report.add("comparison.field", f"{file}: the control at {at} names no case as its control.", file, f"{at}.control")
            elif item["control"] not in held:
                report.add("comparison.case", f"{file}: the control at {at} is {item['control']!r}, which is not one of its cases.", file, f"{at}.control")
            else:
                control = item["control"]
            if not isinstance(item.get("changes"), list):
                report.add("comparison.field", f"{file}: the control at {at} gives no list of changes.", file, f"{at}.changes")
            changed = set()
            for j, change in enumerate(section(item, "changes")):
                here = f"{at}.changes[{j}]"
                if not (isinstance(change, dict) and is_id(change.get("case_id")) and change["case_id"] in held and change["case_id"] != item.get("control") and is_text(change.get("says"))):
                    report.add("comparison.change", f"{file}: the change at {here} does not name one of the control's cases other than its control, or does not say in words what was changed.", file, here)
                    continue
                changed.add(change["case_id"])
                for key in ("event_ids", "track_ids"):
                    if key in change and not (isinstance(change[key], list) and all(is_id(value) for value in change[key])):
                        report.add("comparison.change", f"{file}: the change at {here} gives {key} as no list of ids.", file, f"{here}.{key}")
                if "parameter_id" in change:
                    parameter_id = change["parameter_id"]
                    if not is_id(parameter_id) or parameter_id not in declared:
                        report.add("comparison.change", f"{file}: the change at {here} names the parameter {parameter_id!r}, which the manifest does not declare.", file, f"{here}.parameter_id")
                    elif control is not None:
                        (has_a, a), (has_b, b) = value_of(change["case_id"], parameter_id), value_of(control, parameter_id)
                        if not (has_a and has_b) or same_value(a, b):
                            report.add("comparison.change", f"{file}: the change at {here} names the parameter {parameter_id!r}, and the case {change['case_id']!r} and its control {control!r} do not give it two different values.", file, f"{here}.parameter_id")
                changes.append((here, change))
            if control is not None:
                for case_id in held:
                    if case_id != control and case_id not in changed:
                        report.add("comparison.change", f"{file}: the control at {at}: its case {case_id!r} has no change.", file, f"{at}.changes")
        if kind == "sweep":
            ids = item.get("parameter_ids")
            if not (isinstance(ids, list) and len(ids) in C.SWEEP_PARAMETERS and all(is_id(value) for value in ids) and len(set(ids)) == len(ids)):
                report.add("comparison.field", f"{file}: the sweep at {at} gives no list of one or two parameters, each once.", file, f"{at}.parameter_ids")
            else:
                for parameter_id in ids:
                    if parameter_id not in declared:
                        report.add("comparison.sweep", f"{file}: the sweep at {at} is over {parameter_id!r}, which the manifest does not declare.", file, f"{at}.parameter_ids")
                # Each point once in a set, keyed as same_value compares them (F14 of the
                # search, 10 December 2026: each against every earlier point cost its square).
                points = set()
                for case_id in held:
                    for member in cases[case_id]:
                        for parameter_id in ids:
                            if not numeric((member["parameters"] or {}).get(parameter_id)):
                                report.add("comparison.sweep", f"{file}: the sweep at {at}: {member['entry']['run_id']!r} gives no number for {parameter_id!r} (true and false are none).", file, f"{member['at']}.parameters")
                    given = cases[case_id][0]["parameters"] or {}
                    point = [given.get(parameter_id) for parameter_id in ids]
                    if all(numeric(value) for value in point):
                        key = tuple(point_key(value) for value in point)
                        if key in points:
                            said = f"the case {case_id!r} gives the same point as another"
                            said = f"{file}: the sweep at {at}: {said} of its cases."
                            report.add("comparison.sweep", said, file, f"{at}.cases")
                        points.add(key)
        if kind == "models" and not is_text(item.get("same")):
            report.add("comparison.field", f"{file}: the models at {at} do not say in words what they were given alike (same).", file, f"{at}.same")
        if "pairs" in item:
            given = item["pairs"]
            if not (isinstance(given, dict) and all(key in C.PAIR_KINDS for key in given)):
                report.add("comparison.pair", f"{file}: the comparison at {at} gives pairs as no object of {' and '.join(C.PAIR_KINDS)}.", file, f"{at}.pairs")
            else:
                for key in C.PAIR_KINDS:
                    if key not in given:
                        continue
                    if not isinstance(given[key], list):
                        report.add("comparison.pair", f"{file}: the comparison at {at} gives pairs.{key} as no list.", file, f"{at}.pairs.{key}")
                        continue
                    # An entity of a pair is an id, or a member's id of a population, by its form.
                    held_as = C.is_entity_id if key == "entities" else is_id
                    for j, pair in enumerate(given[key]):
                        here = f"{at}.pairs.{key}[{j}]"
                        each = isinstance(pair, dict) and all(
                            case_id in held and held_as(value) for case_id, value in pair.items()
                        )
                        if not (each and len(pair) >= 2):
                            report.add("comparison.pair", f"{file}: the pair at {here} does not give an id for each of at least two of the comparison's cases.", file, here)
                            continue
                        pairs.append((here, key, pair))
        found.append({"at": at, "cases": held, "aligned": aligned, "control": control, "changes": changes, "pairs": pairs})
    return {"cases": cases, "comparisons": found}


def declares(view, given):
    """Whether a run's view declares an entity of an id, or (revision 2.0, step 5) one of a
    member's form for a population it declares: taken by its form, its number not held here."""
    listed = [entity for entity in section(view, "entities") if isinstance(entity, dict)]
    # Ids that are strings within the limit alone: an entity whose id is past it is declared
    # nowhere (D3), and one whose id is a list or an object is no name (and no key of a set).
    named = (entity.get("id") for entity in listed)
    if given in {name for name in named if isinstance(name, str) and len(name) <= C.ID_LIMIT}:
        return True
    return population_of(given, declared_populations(view)) is not None


def check_comparison_runs(report, checked, seen):
    """What the comparisons say across their runs' views: aligned_at, a change's events and tracks, and pairs. `seen`:
    each run whose view was read on, by its id, {view, events}. A refused pick has no view and no events, and is held to
    none of these; nor is a run whose view could not be read on (its problems are said with it)."""
    file = C.MANIFEST_FILE

    def runs_of(case_id):
        return [(m["entry"]["run_id"], seen[m["entry"]["run_id"]]) for m in checked["cases"].get(case_id, []) if m["run"] and m["entry"]["run_id"] in seen]

    def tracks_of(view):
        out = {}
        for track in section(view, "tracks"):
            if isinstance(track, dict) and isinstance(track.get("track_id"), str) and track["track_id"] not in out:
                out[track["track_id"]] = track
        return out

    def event_ids(events):
        return {event["event_id"] for event in events if isinstance(event, dict) and isinstance(event.get("event_id"), str)}

    def words_of(track, key):
        quantity = track.get("quantity") if isinstance(track.get("quantity"), dict) else {}
        return quantity.get(key)

    def one(a, b):
        """Two paired tracks are of one kind; two quantities of one unit, word for word, and one role."""
        alike = lambda x, y: isinstance(x, str) and isinstance(y, str) and x == y  # noqa: E731
        return alike(a.get("kind"), b.get("kind")) and (a["kind"] != "quantity" or (alike(words_of(a, "unit"), words_of(b, "unit")) and alike(words_of(a, "role"), words_of(b, "role"))))

    for comparison in checked["comparisons"]:
        at, aligned = comparison["at"], comparison["aligned"]
        if aligned is not None:
            for case_id in comparison["cases"]:
                for run_id, run in runs_of(case_id):
                    exact = sum(1 for event in run["events"] if isinstance(event, dict) and event.get("kind") == aligned["event_kind"] and isinstance(event.get("timing"), dict) and event["timing"].get("kind") == "exact")
                    if exact < aligned["n"] + 1:
                        report.add("comparison.field", f"{file}: the comparison at {at} is aligned at exact event {aligned['n']} of the kind {aligned['event_kind']!r}, and the run {run_id!r} has {exact} of them.", file, f"{at}.aligned_at")
        for here, change in comparison["changes"]:
            events = change.get("event_ids") if isinstance(change.get("event_ids"), list) and all(is_id(value) for value in change["event_ids"]) else []
            tracks = change.get("track_ids") if isinstance(change.get("track_ids"), list) and all(is_id(value) for value in change["track_ids"]) else []
            for event_id in events:
                for run_id, run in runs_of(change["case_id"]):
                    if event_id not in event_ids(run["events"]):
                        report.add("comparison.change", f"{file}: the change at {here} names the event {event_id!r}, and the run {run_id!r} of its case has none.", file, f"{here}.event_ids")
                for run_id, run in runs_of(comparison["control"]) if comparison["control"] is not None else []:
                    if event_id in event_ids(run["events"]):
                        report.add("comparison.change", f"{file}: the change at {here} names the event {event_id!r}, and the run {run_id!r} of the control has it too.", file, f"{here}.event_ids")
            for track_id in tracks:
                for run_id, run in runs_of(change["case_id"]):
                    if track_id not in tracks_of(run["view"]):
                        report.add("comparison.change", f"{file}: the change at {here} names the track {track_id!r}, and the run {run_id!r} of its case has none.", file, f"{here}.track_ids")
        for here, key, pair in comparison["pairs"]:
            paired = []
            for case_id, given in pair.items():
                for run_id, run in runs_of(case_id):
                    if key == "tracks":
                        track = tracks_of(run["view"]).get(given)
                        if track is None:
                            report.add("comparison.pair", f"{file}: the pair at {here} gives the case {case_id!r} the track {given!r}, which its run {run_id!r} does not declare.", file, here)
                        else:
                            paired.append(track)
                    elif not declares(run["view"], given):
                        report.add("comparison.pair", f"{file}: the pair at {here} gives the case {case_id!r} the entity {given!r}, which its run {run_id!r} does not declare.", file, here)
            if any(not one(paired[0], track) for track in paired[1:]):
                report.add("comparison.pair", f"{file}: the pair at {here} pairs tracks that are not of one kind, or quantities not of one unit and one role.", file, here)


def comparison_problems(manifest, seen):
    """The problems of a manifest's parameters and comparisons, as both checks above find them, for a writer that holds
    the manifest and each run's view and events before it writes anything (the recorder): every run entry and every
    refused pick is taken as one that can be read on, and `seen` gives each run's {view, events} by its id."""
    report = Report("manifest")
    for key in ("parameters", "comparisons"):
        if not isinstance(manifest.get(key), list):
            report.add("manifest.field", f"{C.MANIFEST_FILE}: {key} is not a list.", C.MANIFEST_FILE, key)
    sound = lambda key: [(k, entry) for k, entry in enumerate(section(manifest, key)) if isinstance(entry, dict) and is_id(entry.get("run_id")) and is_id(entry.get("case_id"))]  # noqa: E731
    checked = check_comparisons(report, manifest, sound("runs"), sound("refused"))
    check_comparison_runs(report, checked, seen)
    return report.problems


def check(folder):
    """Check one package folder. Returns its report as a dictionary."""
    package = Package(folder)
    manifest = read_manifest(package)
    runs = []
    if manifest is not None:
        ids = set()
        for k, run in enumerate(manifest["runs"]):
            found = check_run(package, manifest, k, run, ids)
            if found:
                runs.append(found)
        check_refused(package, manifest, ids)
        # The parameters and the comparisons: from the manifest, then across the runs whose views were read on.
        checked = check_comparisons(package.report, manifest, package.sound_runs, package.sound_picks)
        check_comparison_runs(package.report, checked, package.seen)
        # Revision 2.0, step 7: the document of hints, last, once every run's view is read.
        check_presentation(package, manifest)
        if package.level == "play":
            # What the packager says it did, where it is there: a JSON document of the package too.
            package.json_file(C.REPORT_FILE, C.JSON_LIMIT, missing=None)
    report = package.report
    finite_said(report)
    return {"folder": report.folder, "readable": not report.problems, **report.said, "runs": runs, "problems": report.problems, "notes": report.notes}


def text_of(result):
    lines = [f"{result['folder']}: {'can be read' if result['readable'] else 'cannot be read'}"]
    if result.get("level"):
        lines.append(f"  a {result['level']} package of {result.get('experiment')!r}, {result.get('visibility')}, licence {result.get('licence')}" + (", with invented numbers" if result.get("example") else ""))
    for run in result["runs"]:
        lines.append(f"  run {run['run']}: {run.get('tracks', 0)} tracks, {run.get('arrays', 0)} arrays, {run.get('events', 0)} events")
    for kind in ("problems", "notes"):
        for item in result[kind]:
            lines.append(f"  {kind[:-1]} [{item['code']}] {item['says']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="*", metavar="FOLDER")
    parser.add_argument("--json", action="store_true", help="the report as JSON")
    parser.add_argument("--codes", action="store_true", help="every code with its kind and what it means")
    args = parser.parse_args(argv)
    # A package's words may hold a lone surrogate (JSON's "\ud800"), which a strict UTF-8 stream
    # cannot write: it is written escaped (F15 of the search, 10 December 2026).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.codes:
        print(json.dumps({code: {"kind": kind, "means": means} for code, (kind, means) in CODES.items()}, indent=1) if args.json else "\n".join(f"{code}  ({kind})  {means}" for code, (kind, means) in CODES.items()))
        return 0
    if not args.folders or not all(Path(folder).is_dir() for folder in args.folders):
        print("a package folder is needed", file=sys.stderr)
        return 2
    results = [check(folder) for folder in args.folders]
    print(json.dumps(results[0] if len(results) == 1 else results, indent=1) if args.json else "\n".join(text_of(result) for result in results))
    return 0 if all(result["readable"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
