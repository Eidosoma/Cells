"""The names, limits and small shared rules of the spatial replay contract, v2.

Contract specification: visualizer/docs/spatial_replay_v2/SPECIFICATION.md (revision 1.7: revision
1.6, agreed 1 December 2026, with the rows promoted on 7 December 2026: surfaces and quantities
on their faces and vertices, six more forms and a see-through shape, a quantity's members, and
junctions), with the breaking cut of revision 2.0 drafted on the viewer lane's branch and not
promoted: the formats are @3 and the schema version 3.0.0 (the lead's ruling on versions,
7 December 2026), and a document of revision 1.6 or 1.7 (@2) is refused by its format, in words.
Revision 2.0's step 2 is drafted too: a package's parameters and its comparisons, in the manifest
(visualizer/docs/spatial_replay_v2/COMPARISONS.md); and its step 3: a field given by a rule, a
view's `fields` (visualizer/docs/spatial_replay_v2/FIELDS.md), with the one evaluation of a rule
in Python, field_value, which the reader's src/spatial/fields.js gives to the same 64 bits; and its
step 4, storage: each chunk's least and most (RANGE_KEYS), no map of an entity axis, and the
layout of bricks (array_bricks@1, brick_counts, brick_extent), which no array of this step gives;
and its step 5: populations (populations@1, POPULATION_COLUMNS, a member's derived id: member_id,
member_parts, member_number) and a large sheet stated through them (JUNCTION_FIELDS,
JUNCTION_COLUMNS, FACE_POPULATION_KEYS) and a summary over one (SUMMARY_STATISTICS).
Canonical Python definitions live here under ``src/cells/records/`` so that
every format, capability and field name is defined once (visualizer/src/spatial/contract.js is
the reader's copy, held equal by tests).

Used by ``cells.records.spatial_replay``, ``cells.records.spatial_replay_validate``, and the
visualizer tools (visualizer/tools/make_replay_fixtures.py, check_replay_package.py and
pack_replay.py). Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

# ---------------------------------------------------------------- formats and files

PACKAGE_FORMAT = "cells.experiment_package@3"
VIEW_FORMAT = "cells.run_view@3"
SOURCE_ARRAYS_FORMAT = "cells.source_arrays@3"
REPLAY_FORMAT = "cells.visualizer.replay@3"
SCHEMA_VERSION = "3.0.0"
# The formats of the first replay path: a v2 reader names them and reads none of them.
FIRST_PATH_FORMATS = ("cells.experiment_package@1", "cells.run_view@1", "cells.visualizer.replay@1")
# The formats of revisions 1.6 and 1.7 of this contract, before the cut of revision 2.0: a reader names them as a
# package of an earlier revision and reads none of them (no backward compatibility is owed, 7 December 2026).
EARLIER_FORMATS = ("cells.experiment_package@2", "cells.run_view@2", "cells.source_arrays@2", "cells.visualizer.replay@2")

MANIFEST_FILE = "experiment_package.json"
REPORT_FILE = "packaging_report.json"  # at the top of a play package: what the packager did
LEVELS = ("source", "play")
VISIBILITIES = ("public", "private")
COMPLETIONS = ("complete", "partial", "failed")
ORIGINS = ("simulated", "reconstructed", "prescribed", "empirical", "observed", "illustrative")
INSTANCE_KINDS = ("individual", "aggregate", "context")

# ---------------------------------------------------------------- parameters and comparisons (revision 2.0, step 2)

# A comparison is a statement in the manifest about cases, of a kind from this table (docs/spatial_replay_v2/
# COMPARISONS.md): the fields each kind adds, and what it says. A later kind is one more line. No capability is needed
# (answer 17): the manifest's `parameters` and `comparisons` are required in every manifest of revision 2.0, and may be
# empty. A comparison gives the fields of its own kind and of no other.
COMPARISON_KINDS = {
    "control": {"fields": ("control", "changes"), "says": "One case is the control of the others, and each other case has at least one change: what was done to it and not to its control"},
    "sweep": {"fields": ("parameter_ids",), "says": "Each case is a point: its runs and refused picks give a number for each of one or two parameters, and no two cases give the same point"},
    "models": {"fields": ("same",), "says": "The cases are models of one thing, and `same` says what they were given alike"},
}
# The unit of a parameter that has none: of one that any run or refused pick gives words, or true or false, for (the
# lane's choice, open to the lead; answer 14 named "" and "1").
NO_UNIT = "1"
# What a comparison's `pairs` may pair across its cases, where what corresponds has different ids in different cases.
PAIR_KINDS = ("tracks", "entities")
# How many parameters a sweep is over: one or two.
SWEEP_PARAMETERS = (1, 2)

# ---------------------------------------------------------------- capabilities (specification, section 12.6)

CAPABILITIES = {
    "raw_binary@1": "Arrays as little-endian binary resources with an index, each resource read whole and checked",
    "entity_quantity@1": "Scalar, categorical, or vector quantities on entities, on a stream",
    "events@1": "Exact events, and events located only within an interval",
    "phase_attachment@1": "An unwrapped phase track and a frame turned by it about a mounted axis",
    "rigid_pose@1": "Position and full orientation of a frame over time",
    "position@1": "Position of an entity over time, with no orientation",
    "direction@1": "A unit direction over time, drawn as a heading with no roll",
    "curve_geometry@1": "A centerline of fixed point count within a topology epoch",
    "material_frames@1": "An orientation at each point of a curve",
    "curve_quantity@1": "Quantities at the points of a curve",
    "sheet_geometry@1": "A surface of polygons with topology epochs, its vertices static or sampled",
    "surface_quantity@1": "Quantities on the faces or the vertices of a surface",
    "lifetimes@1": "Entities that are born or retired within the run",
    "shape_forms@1": "Six more forms of a shape (an ellipsoid, a cylinder, a ring, a cone, a box and a helix), and a shape drawn so that what lies inside it can be seen",
    "quantity_members@1": "Quantities of numbers over a named axis of members, each member with an id and a label, given or missing together",
    "junctions@1": "Junctions: entities that join two others, each end named by a relationship of its own kind, with how a quantity of them is signed, and a straight seam where the two ends share no edge",
    "field_rule@1": (
        "A quantity in space, a field, given in an epoch by a rule of the contract's table"
        " (a uniform value, a gradient or a step), everywhere or in a box"
    ),
    "array_bricks@1": (
        "Arrays cut into bricks along the axes of a grid, each chunk one brick of a run of rows, a"
        " brick at the grid's high edge holding only the cells there are"
    ),
    "field_grid@1": (
        "A quantity in space, a field, given in an epoch on a regular grid of cells or of nodes,"
        " its samples on a track of kind field, with a static mask of where the medium is and"
        " coarser levels the packager makes"
    ),
    "field_exchange@1": (
        "An exchange between bodies and a field given on a grid: for each body and each row, the"
        " cells it met since the row saved before and the amount that moved with each, signed"
    ),
    "populations@1": (
        "Many like bodies as a population: a domain whose epochs each give a table of members in"
        " typed arrays, each member an entity whose id is the population's and its number, and"
        " tracks and shapes that name the population in place of its members"
    ),
    "body_model@1": (
        "A view's body models: an entity that may be drawn with a viewer's model of a kind of body"
        " the registry names, its frames and tracks bound to the kind's ports, an illustration"
    ),
}
# Reserved, with no reader: a package that requires one is refused with its name. None is reserved now.
RESERVED_CAPABILITIES = ()

# ---------------------------------------------------------------- junctions (junctions@1; section 6.3)

# A junction is an entity with two relationships, from it to its two ends: of the first kind to its first end, of the
# second to its second, so that which end is which is never in doubt. A quantity every one of whose entities is a
# junction may say how it is signed (`directed`): a flow counted positive from the first end to the second, or a
# difference between the two ends. A quantity that does not say has no direction.
JUNCTIONS_CAPABILITY = "junctions@1"
JUNCTION_KINDS = ("junction_from", "junction_to")
DIRECTIONS = ("from_to", "to_minus_from", "from_minus_to")
# What a run requires where any of its relationships is of one of these kinds, whatever else it gives.
RELATIONSHIP_CAPABILITY = {kind: JUNCTIONS_CAPABILITY for kind in JUNCTION_KINDS}

# ------------------------------------------------- fields given by a rule (revision 2.0, step 3)

# A field is a quantity in space: what it means, the frame it is given in, the entity it belongs
# to (its medium), and its epochs, each of which gives the field's values one way
# (visualizer/docs/spatial_replay_v2/FIELDS.md): by a rule it states, or on a grid (below). A run
# requires field_rule@1 wherever an epoch of a field gives the key `rule`, whatever it gives.
FIELD_RULE_CAPABILITY = "field_rule@1"
# The keys of an epoch that give a field's values: exactly one of them.
FIELD_WAYS = ("rule", "grid")
# The forms of a rule: each one's fields, by what each is ("number": a number; "triple": three
# numbers; "unit": three numbers that are a unit vector, rule 7), and its value at a place p of the
# field's frame. Each is worked out in scalar 64-bit arithmetic, one operation at a time, strictly
# from the left as the brackets show, with no product and sum fused into one operation
# (field_value; src/spatial/fields.js in the reader). A form that needs another function waits for
# a declared error bound (answer 3). A later form is one entry here and one branch of each
# evaluator.
RULE_FORMS = {
    "uniform": {"fields": {"value": "number"}, "says": "value"},
    "gradient": {
        "fields": {"value": "number", "at": "triple", "gradient": "triple"},
        "says": "(((value + gx*(px-ax)) + gy*(py-ay)) + gz*(pz-az))",
    },
    "step": {
        "fields": {"below": "number", "above": "number", "at": "triple", "normal": "unit"},
        "says": "above where ((nx*(px-ax) + ny*(py-ay)) + nz*(pz-az)) >= 0.0; else below",
    },
}
# Where a rule holds, by its kind, with the fields each gives (three numbers each): everywhere, or
# a box from `low` to `high`, `low` below `high` in every part, its faces in it (the lane's
# choice). Outside its region a field has no value.
REGION_KINDS = {"everywhere": (), "box": ("low", "high")}

# ------------------------------------------- fields given on a grid (revision 2.0, step 6)

# An epoch may give a field's values on a regular grid (FIELDS.md, "An epoch given on a grid"):
# a value for each cell or at each node, saved on a track of kind `field`. A run requires
# field_grid@1 wherever an epoch gives the key `grid`, or a track is of the kind `field`.
FIELD_GRID_CAPABILITY = "field_grid@1"
# A vector field is proposed and not designed: a field whose quantity gives `components` is
# refused by this name.
FIELD_VECTOR_CAPABILITY = "field_vector@1"
# What a grid gives: its values along x, y and z (`shape`), its low corner, its spacing, whether
# a value is a cell's or a node's, and for nodes how the field goes between them.
GRID_KEYS = ("shape", "low", "spacing", "values_at", "between", "basis", "arrays")
GRID_VALUES_AT = ("cell", "node")
GRID_BETWEEN = ("sample_only", "linear")
# A grid's arrays run over these axes, after `sample` where they are saved in time, x last and
# fastest: their shape is the grid's shape the other way round, [nz, ny, nx].
GRID_AXES = ("z", "y", "x")
# The roles a grid's own static arrays take in its `arrays`: the mask of where the medium is.
GRID_STATICS = ("present",)
# The arrays that may give bricks (array_bricks@1), by where a view names them: a field track's
# values and mask, each level's values and mask, and a grid's `present` mask. Every other array
# that gives bricks is refused (chunk.brick).
BRICKED_ROLES = ("value", "validity", "level value", "level validity", "present")
# A level's factor: the first is this, and each the one before it times this (2, 4, 8 and so on).
LEVEL_FACTOR = 2
# The limits, all provisional (FIELDS.md, "The limits proposed"): a grid has fewer values than
# GRID_LIMIT (both validators, field.grid); one brick of one row is at most BRICK_LIMIT bytes
# (both validators, chunk.brick); a run's fields over all levels, and the present masks, are at
# most FIELDS_LIMIT bytes together (both validators, size.cap; the packager writes no more); the
# reader holds at most FIELD_HOLD_LIMIT bytes of a run's resources while a field is shown.
GRID_LIMIT = 1 << 32
BRICK_LIMIT = 4 << 20
FIELDS_LIMIT = 4 << 30
FIELD_HOLD_LIMIT = 256 << 20
# An exchange between bodies and a field given on a grid (FIELDS.md, "An exchange between bodies
# and a field"): a track of kind `exchange` whose rows say, for each of its bodies, the cells it
# met since the row saved before (`cell`, a cell's number) and the amount that moved with each
# (`amount`), over a last axis of slots that is the track's own. A run requires field_exchange@1
# wherever a track is of the kind `exchange`.
FIELD_EXCHANGE_CAPABILITY = "field_exchange@1"
# What an exchange's `amount` gives: its meaning and its unit in words, and which way it is
# positive, always given.
EXCHANGE_AMOUNT_KEYS = ("meaning", "unit", "positive")
EXCHANGE_POSITIVE = ("from_field", "to_field")
# The axis of an exchange's slots: after its bodies, before its field's members.
SLOT_AXIS = "slot"

# ------------------------------------------------- populations (revision 2.0, step 5)

# A population is a domain of the kind `population` (visualizer/docs/spatial_replay_v2/
# POPULATIONS.md): many like bodies, each a member, declared as a row of a table in each of its
# epochs. A member is an entity: its id is derived and never stored, the population's id, the
# mark below and the member's number, as `bodies:17`, and it is taken wherever an entity's id is.
# A track or a shape names the population (`population_id`) in place of its entities. A run
# requires populations@1 wherever a domain of the kind stands, or a track or a shape gives
# `population_id`, whatever it gives.
POPULATIONS_CAPABILITY = "populations@1"
# The mark between a member's two parts. A population's id is of the id form, which has no colon,
# so the first colon of a member's id parts it (answer 7). Settled against the viewer's address
# grammar on 9 December 2026: no address of the viewer reads a colon in an entity's id as a mark
# (POPULATIONS.md, "Built").
MEMBER_MARK = ":"
# A member's number as its id writes it: the decimal digits of a uint32, with no sign, no space and
# no leading zero but the number zero's own.
MEMBER_NUMBER_PATTERN = r"^(0|[1-9][0-9]*)$"
MEMBER_NUMBER_LIMIT = (1 << 32) - 1
# The most members an epoch's table may hold: provisional (answer 12), until a graphics card's
# draw and the fetch of a resource of 5 to 12 MiB are measured.
POPULATION_LIMIT = 1 << 19
# An epoch's table: its columns, each a static array in one chunk, a row for each of the epoch's
# members in the table's order, by role, with its dtype, over [entity] (POPULATION_COLUMN_AXES
# gives the one that is not). `numbers` is required; each of the three of a member's life comes
# with the one it pairs with (POPULATION_PAIRS: its values, then its flag of 0 and 1), or neither.
# The last four are a population of junctions' alone (JUNCTION_COLUMNS). No column gives a least
# and a most.
POPULATION_COLUMNS = {
    "numbers": "uint32",
    "birth_s": "float64",
    "born": "uint8",
    "death_s": "float64",
    "retired": "uint8",
    "parent": "uint32",
    "has_parent": "uint8",
    "from": "uint32",
    "to": "uint32",
    "seam": "float64",
    "has_seam": "uint8",
}
POPULATION_PAIRS = (("birth_s", "born"), ("death_s", "retired"), ("parent", "has_parent"))
# A large sheet (POPULATIONS.md, "A large sheet"; the lead's answer 10 on it, and answer 11 on
# SURFACES.md): its cells a population, which a surface's epoch names for its faces in place of
# face_entity_ids (face_population, an object of FACE_POPULATION_KEYS), face f being its row f; and
# its junctions a population that names the one its ends are members of (`joins`). Each end of
# every junction is given exactly one way: by a column of every epoch's table (`from`, `to`: the
# members' numbers), or by one declared entity named once on the domain (JUNCTION_ENDS: the names
# are the lane's choice, open to the lead). Where a junction has a seam, `seam` gives its two
# places, with `has_seam`, its flag (SEAM_PAIR), over [entity, end, xyz]: in the frame of the
# surface whose faces are the members it joins (the surface's own frame, agreed by the lead on 9
# December 2026), with the origin its population states once (SEAM_ORIGIN, as a declared seam's
# segment states one: the lane's choice, open to the lead). A population that joins needs
# junctions@1 as a junction's relationships do.
JUNCTION_FIELDS = ("joins", "from_entity_id", "to_entity_id", "seam_origin")
SEAM_ORIGIN = "seam_origin"
JUNCTION_ENDS = {"from": "from_entity_id", "to": "to_entity_id"}
JUNCTION_COLUMNS = ("from", "to", "seam", "has_seam")
SEAM_PAIR = ("seam", "has_seam")
SEAM_ENDS = 2
POPULATION_COLUMN_AXES = {"seam": ("entity", "end", "xyz")}
FACE_POPULATION_KEYS = ("domain_id", "epoch_id")
# A summary recorded over a population (POPULATIONS.md, "Summaries"; the lead's answer 11): a
# quantity of the population's own entity whose `quantity` gives `summary`, an object of
# SUMMARY_KEYS: the population, a statistic of the table below, the population's quantity it is
# a statistic of (of_track_id: all but a count), `q` (a quantile's alone, from 0 to 1), and
# `where`, optional, which narrows it to the members in a box of a frame or in one category of a
# categorical quantity of the population (SUMMARY_WHERE: each kind's fields). A distribution's
# bins are its quantity's members, each giving `low` and `high` (BIN_KEYS), half open [low, high),
# each low below its high, in order and not overlapping. What the members give is the run's to
# state: no validator works a summary out again (POPULATIONS.md, "What the validators would hold").
SUMMARY_KEYS = ("population_id", "statistic", "of_track_id", "q", "where")
SUMMARY_STATISTICS = {
    "count": {"of_track": False, "says": "the number of members"},
    "sum": {"of_track": True, "says": "the sum of a quantity over the members"},
    "mean": {"of_track": True, "says": "the mean of a quantity over the members"},
    "least": {"of_track": True, "says": "the least of a quantity over the members"},
    "most": {"of_track": True, "says": "the most of a quantity over the members"},
    "quantile": {"of_track": True, "says": "the q-quantile of a quantity over the members"},
    "distribution": {"of_track": True, "says": "how many members' values lie in each bin"},
}
SUMMARY_WHERE = {"box": ("frame_id", "low", "high"), "category": ("track_id", "value")}
BIN_KEYS = ("low", "high")
# The kinds of track that may name a population, each on its members' entity axis: a quantity only
# where its values lie on its entities (never on a domain's elements). A field's track names its
# one medium (FIELDS.md, answer 1). An exchange of a population's members names, in each entry,
# the population's epoch (`population_epoch`) beside its grid epoch (revision 2.0, step 6).
POPULATION_TRACKS = ("position", "direction", "rigid_pose", "phase", "quantity", "exchange")
# The kinds of shape a population may give, drawn once for each member alive: a mark, a sphere, a
# capsule, a heading, and the six forms of shape_forms@1, with one set of dimensions for all.
POPULATION_SHAPES = ("marker", "sphere", "capsule", "heading_glyph") + (
    "ellipsoid",
    "cylinder",
    "ring",
    "cone",
    "box",
    "helix",
)


def member_id(domain_id, number):
    """A member's id: its population's id, the mark and its number in canonical decimal."""
    return f"{domain_id}{MEMBER_MARK}{int(number)}"


def member_parts(text):
    """(population id, what follows the mark) of an id of a member's form: a string whose first
    mark has an id of the id form before it; None for any other value."""
    if not isinstance(text, str) or MEMBER_MARK not in text:
        return None
    domain_id, rest = text.split(MEMBER_MARK, 1)
    return (domain_id, rest) if re.fullmatch(ID_PATTERN, domain_id) else None


def member_number(rest):
    """The number a member's id writes after its mark, where it writes it the one way (decimal
    digits, no sign and no leading zero but 0's own) and a uint32 holds it; else None."""
    if not (isinstance(rest, str) and re.fullmatch(MEMBER_NUMBER_PATTERN, rest)):
        return None
    number = int(rest)
    return number if number <= MEMBER_NUMBER_LIMIT else None

# ---------------------------------------------------------------- shapes (section 8.1)

# The capability a shape of each kind needs of its reader, for the kinds that need one: a later form is one entry here
# (and its dimensions one entry of SHAPES in each validator). A shape of another kind needs none of its own. A segment,
# the straight seam of a junction whose two ends share no edge, is the junctions'.
SHAPE_CAPABILITY = {kind: "shape_forms@1" for kind in ("ellipsoid", "cylinder", "ring", "cone", "box", "helix")} | {"segment": JUNCTIONS_CAPABILITY}
# What a run requires where any of its shapes says `see_through`.
SEE_THROUGH_CAPABILITY = "shape_forms@1"

# ---------------------------------------------------------------- arrays (section 11)

# dtype -> (the standard library's array code, bytes of one element)
DTYPES = {"float64": ("d", 8), "float32": ("f", 4), "uint8": ("B", 1), "uint32": ("I", 4), "int32": ("i", 4)}
BYTE_ORDER, ARRAY_ORDER = "little", "C"
SOURCE_KINDS = ("raw", "npz_member")
# NumPy's element types for the dtypes above, as an .npz member states them.
NPY_DESCR = {"float64": "<f8", "float32": "<f4", "uint8": "|u1", "uint32": "<u4", "int32": "<i4"}
RESOURCE_ALIGN = 8  # an array starts at a multiple of this in a play resource, so that a typed view needs no copy
RESOURCE_TARGET = 4 << 20  # bytes a play resource aims at, set from measurement
# Each chunk's least and most (revision 2.0, step 4; FIELDS.md, "Storage"): the keys a chunk of an
# array a scale is read from gives, both or neither, over the values of its rows that are read.
RANGE_KEYS = ("value_min", "value_max")
# An array cut into bricks along the axes of a grid (revision 2.0, step 4, wired at step 6):
# `bricks` on its descriptor, `brick` on each chunk, required by presence. Only the arrays of
# BRICKED_ROLES may give them, and only in a play package: the packager cuts them.
BRICKS_CAPABILITY = "array_bricks@1"


def brick_counts(grid, bricks):
    """The number of bricks along each axis of a grid: its cells over a brick's, rounded up."""
    return [-(-int(n) // int(b)) for n, b in zip(grid, bricks, strict=True)]


def brick_extent(grid, bricks, brick):
    """The cells one brick holds along each axis: a whole brick's, or, at the grid's high edge,
    only the cells there are (nothing is padded)."""
    sides = zip(grid, bricks, brick, strict=True)
    return [min(int(b), int(n) - int(k) * int(b)) for n, b, k in sides]


# ---------------------------------------------------------------- tracks and time (sections 7 and 9)

TRACK_KINDS = (
    "phase", "rigid_pose", "position", "direction", "quantity", "curve", "material_frames",
    "surface", "field", "exchange",
)
# The policies a track's array may follow between samples. A constant is a static array or a field, not a policy.
INTERPOLATIONS = ("sample_only", "hold", "linear", "slerp", "phase_linear")
# The capability a track of each kind needs of its reader.
TRACK_CAPABILITY = {
    "phase": "phase_attachment@1",
    "rigid_pose": "rigid_pose@1",
    "position": "position@1",
    "direction": "direction@1",
    "quantity": "entity_quantity@1",
    "curve": "curve_geometry@1",
    "material_frames": "material_frames@1",
    "surface": "sheet_geometry@1",
    "field": FIELD_GRID_CAPABILITY,
    "exchange": FIELD_EXCHANGE_CAPABILITY,
}
# What a quantity is (section 10.1): a rate is never shown as a total, nor a category as a number.
QUANTITY_ROLES = ("state", "rate", "cumulative", "categorical", "diagnostic")
# What a run requires where any of its quantities gives one of these fields, wherever it gives it and whatever it gives
# (a reader of revision 1.6 would pass the field over): `members`, the named members of a quantity of numbers, whose
# values then have one more axis, last, named `member`; `directed`, how a quantity of junctions is signed.
QUANTITY_FIELD_CAPABILITY = {"members": "quantity_members@1", "directed": JUNCTIONS_CAPABILITY}
# Where a quantity's values lie (section 8.4), and the capability a track of each needs of its reader: a quantity on the
# points of a curve is read with the curve, and one on the faces or the vertices of a surface with the surface, not as
# one value for each entity.
QUANTITY_ASSOCIATIONS = {"entity": "entity_quantity@1", "material_point": "curve_quantity@1", "face": "surface_quantity@1", "vertex": "surface_quantity@1"}
# The kinds of spatial domain this contract reads (section 8.3); the others of that section are reserved. A run with a
# domain of a kind named in DOMAIN_CAPABILITY requires that capability of its reader, beside its tracks' own (a material
# curve needs none of its own: its curve track does).
DOMAIN_KINDS = ("material_curve", "surface", "population")
DOMAIN_CAPABILITY = {"surface": "sheet_geometry@1", "population": POPULATIONS_CAPABILITY}
# What a curve's material coordinate s is (section 8.2): a length along the curve as it was made, a number from 0 to 1,
# or the point's place in its epoch's list (and then there is no array of s).
MATERIAL_COORDINATES = ("reference_arc_length", "normalized", "index")
EVENT_TIMINGS = ("exact", "interval")
LENGTH_UNITS = ("m", "mm", "um", "nm")
QUATERNION_ORDER = "xyzw"
# The component axes of a position, a direction and a quaternion: an array names the axis and maps it to these, in order.
COMPONENT_AXES = {"xyz": ("x", "y", "z"), "xyzw": ("x", "y", "z", "w")}
# The capability a run requires where any of its entities is born or retired within it (section 6.2).
LIFETIME_CAPABILITY = "lifetimes@1"
# The capabilities a run requires where it has at least one event, and where its index holds at least one array (5.6).
EVENTS_CAPABILITY = "events@1"
ARRAYS_CAPABILITY = "raw_binary@1"
# How far the norm of a unit vector or a unit quaternion may lie from 1 (section 7.2).
UNIT_NORM_BOUND = {"float64": 1e-9, "json": 1e-9, "float32": 1e-5}

# ---------------------------------------------------------------- the three declarations of detail (section 10.3)

# A view's `detail` holds exactly these three lists. Each entry has an id, what it applies to (the run, or named tracks,
# entities and shapes) and what it says; the named fields of each list are checked for their type where they are
# given: words, lists of words, or true or false. Any other field is left alone.
DETAIL = {
    "physical_approximation": {
        "words": ("label", "model", "equations", "validity", "evidence"),
        "lists": ("resolved", "eliminated", "assumptions"),
        "flags": (),
    },
    "recording_reduction": {"words": ("sampling", "selection", "precision", "filtering", "interpolation", "checked_error"), "lists": (), "flags": ()},
    "rendering_representation": {"words": ("primitive", "tessellation", "aggregation", "magnification"), "lists": (), "flags": ("context_only",)},
}
# Where a recording reduction was made (its `stage`, of recording_reduction only; absent: the source). A source
# package states none of the packager's.
DETAIL_STAGES = ("source", "packaging")
# What an entry applies to where it is not the string "run": one or more of these, each a list of the view's own ids.
DETAIL_APPLIES = ("tracks", "entities", "representations")
# A view with a track of one of these origins declares at least one physical approximation.
DETAIL_PHYSICAL_ORIGINS = ("simulated", "reconstructed")

# ---------------------------------------------------------------- what models a part (step 8)

# Revision 2.0, step 8: the fields an entry of detail.physical_approximation alone may give, each
# optional; on an entry of the other two lists each is refused (detail.field). `label` is words.
DETAIL_PHYSICAL_ONLY = ("label", "pieces", "parameters", "reads", "sets")
# A piece of code that computes a part: its id and its role, the four classes of the engine's
# manifest of declarations (answer 3). Its id's form is PIECE_PATTERN (answer 1): words joined by
# dots, each but the last [a-z][a-z0-9_]*, the last [a-z][A-Za-z0-9_]*, at least two, then `@` and
# a whole number from 0 with no leading zero, ASCII alone. No validator looks a piece up (answer 2).
PIECE_KEYS = ("id", "role")
PIECE_ROLES = ("model", "kind", "law", "operator")
PIECE_PATTERN = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*\.[a-z][A-Za-z0-9_]*@(0|[1-9][0-9]*)$"
# A part's number as it ran: a parameter the manifest declares, its value and where it comes from.
DETAIL_PARAMETER_KEYS = ("parameter_id", "value", "source")
# What a component reads and what it sets: one or both of these keys, each a list of ids.
READS_KEYS = ("tracks", "fields")
SETS_KEYS = ("tracks", "event_kinds")

# ---------------------------------------------------------------- body models (body_model@1)

# Revision 2.0, step 8 (BODY_MODELS.md, the lead's answers 1 to 6): a view's optional `body_models`,
# each binding one entity to the ports of a kind of body the registry below names. A view that
# lists any requires body_model@1. Every entry's origin is of the kind illustrative (answer 4).
BODY_MODEL_CAPABILITY = "body_model@1"
BODY_MODEL_KEYS = ("body_model_id", "entity_id", "kind", "taxon", "origin", "ports")
BODY_MODEL_REQUIRED = ("body_model_id", "entity_id", "kind", "origin", "ports")
BODY_ORIGIN = "illustrative"
# The four ports of body_model@1 and no other (answer 5); pose and shape bind one thing each, and
# turning and places are lists.
BODY_PORTS = ("pose", "shape", "turning", "places")
BODY_PORT_KEYS = {"pose": ("frame_id",), "shape": ("representation_id", "stands_for")}
TURNING_KEYS = ("entity_id", "frame_id", "role", "leaves", "foot", "state_track_id")
TURNING_REQUIRED = ("entity_id", "frame_id", "role", "leaves", "foot")
PLACE_KEYS = ("track_id", "place", "display")
LEAVES = ("+axis", "-axis")
FEET = ("mount", "placed")
# The displays a place may take, each with the roles of the quantity it takes (a tint a level or a
# category, beads a rate, a level a level) of one number; beads only where the quantity is signed
# (`sign` in words) or `directed`, and never a category (answer 6).
BODY_DISPLAYS = {
    "tint": {"roles": ("state", "categorical"), "signed": False},
    "beads": {"roles": ("rate",), "signed": True},
    "level": {"roles": ("state",), "signed": False},
}
# The registry of kinds of body (answer 6): each kind's required ports (a shape for every kind,
# answer 2), the forms of the declared shape it stands in place of, the surfaces that shape may
# stand for (answer 3), the roles of its turning parts, and its places, each of the body or of its
# turning parts, with the displays it takes.
BODY_KINDS = {
    "rod_bacterium": {
        "required": ("pose", "shape"),
        "shapes": ("capsule",),
        "surfaces": ("cell_membrane", "outer_surface"),
        "roles": ("flagellum",),
        "places": {
            "envelope": {"of": "body", "displays": ("tint",)},
            "cytoplasm": {"of": "body", "displays": ("level",)},
            "filament": {"of": "turning", "displays": ("tint",)},
            "motor": {"of": "turning", "displays": ("beads",)},
        },
    },
}

# ---------------------------------------------------------------- untrusted input (section 5.7)

MANIFEST_LIMIT = 1 << 20  # experiment_package.json
JSON_LIMIT = 8 << 20  # every other JSON document
RESOURCE_LIMIT = 1 << 30  # one data file, as its index gives its size
ID_PATTERN = r"^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$"
NAMESPACED_PATTERN = r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$"  # <namespace>.<word>: one dot, each part from a letter
CAPABILITY_PATTERN = r"^[a-z][a-z0-9_]*@[1-9][0-9]*$"  # <name>@<major>, the major a whole number from 1
PATH_PATTERN = r"^(?!\.\.?(/|$))(?!.*/\.\.?(/|$))[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
# Words: a string with at least one character other than space, tab, line feed and carriage return.
WORDS_PATTERN = r"[^ \t\n\r]"
# A schema version within the major, and the time a source package was made; digits are ASCII digits.
VERSION_PATTERN = r"^3\.[0-9]+\.[0-9]+$"
CREATED_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$"
# A category's number, written as a JSON object's key: whole, with no leading zero.
CATEGORY_PATTERN = r"^(0|[1-9][0-9]*)$"
# A path of a machine: a home, a mount or another root folder of one, or a drive letter. ASCII classes only, so that
# both validators match the same strings; read in every key and every string value of every document.
MACHINE_PATTERN = r"(?<![A-Za-z0-9_.-])/(?:home|mnt|Users|tmp|var|root|opt|srv)/|(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
# The largest whole number: a JSON number is whole where its value is an integer no further from 0 than this
# (2**53 - 1, the last integer a 64-bit number holds with all the integers below it).
WHOLE_LIMIT = (1 << 53) - 1
# The words an example keeps on the picture and in the legend (schema/QUANTITY_LAYERS.md, rule 6).
EXAMPLE_SAYS = "Invented numbers · no run of Cells' engine"

# ---------------------------------------------------------------- the engine's own names (section 9.3)

# The namespace of entity types and event kinds that is the engine's own, and the names in it the engine has registered.
# Another name in it is refused, and so is any name in it in a package whose numbers are invented (one that carries
# `example`): an example never speaks for the engine.
ENGINE_NAMESPACE = "cells"
CELLS_ENTITY_TYPES = ("cells.rotor",)
CELLS_EVENT_KINDS = ("cells.control_set",)


def safe_path(text):
    """Whether a path of a package is relative, with forward slashes, no `..` part, no empty part and no drive letter."""
    return isinstance(text, str) and re.fullmatch(PATH_PATTERN, text) is not None


def join(base, text):
    """A path a document names, resolved against the folder of the document that names it; None where it leaves the package."""
    parts = [part for part in base.split("/") if part] if base else []
    for part in text.split("/"):
        if part in ("", ".", ".."):
            return None
        parts.append(part)
    return "/".join(parts)


def folder_of(path):
    return path.rsplit("/", 1)[0] if "/" in path else ""


def number(value):
    """Whether a JSON value is a finite 64-bit number (never a boolean; an integer too large for one is not)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def whole(value):
    """Whether a JSON value is a whole number, judged by its value: a number that is an integer within WHOLE_LIMIT
    of 0 (1.0 is one; true is none)."""
    return number(value) and float(value).is_integer() and abs(value) <= WHOLE_LIMIT


def count(value):
    """Whether a JSON value is a whole number from 0."""
    return whole(value) and value >= 0


def words(value):
    """Whether a JSON value is words: a string with a character other than space, tab, line feed and carriage return."""
    return isinstance(value, str) and re.search(WORDS_PATTERN, value) is not None


def same_time(a, b):
    """Two times are the same only as the same 64-bit number: no tolerance (section 9.1). +0 and -0 are one time."""
    return number(a) and number(b) and float(a) == float(b)


# ------------------------------------------------- the value of a field given by a rule (step 3)


def rule_number(value, what):
    """A rule's number as a 64-bit number, whatever its JSON form (an integer is the 64-bit number
    it rounds to); ValueError where it is not a finite number (true and false are none)."""
    if not number(value):
        raise ValueError(f"{what} is not a finite number")
    return float(value)


def rule_triple(value, what):
    """Three numbers of a rule or a place, as 64-bit numbers; ValueError where they are not three
    finite numbers."""
    if not (isinstance(value, (list, tuple)) and len(value) == 3):
        raise ValueError(f"{what} is not three numbers")
    return tuple(rule_number(item, f"{what}[{k}]") for k, item in enumerate(value))


def rule_value(rule, place):
    """The value a rule gives at a place of its field's frame (three 64-bit numbers), or None
    outside its region (a box is closed: a place on a face is in it). Its form's arithmetic is
    exactly RULE_FORMS's: scalar 64-bit numbers, one operation at a time, strictly from the left as
    the brackets show, each difference, product and sum rounded on its own, and the step's sum
    compared with `>= 0.0`, so that a sum of -0.0 gives `above`. ValueError where the rule is not
    of the table's form."""
    if not isinstance(rule, dict):
        raise ValueError("the rule is not an object")
    form = rule.get("form")
    if not (isinstance(form, str) and form in RULE_FORMS):
        raise ValueError(f"the rule's form is {form!r}, not one of {', '.join(RULE_FORMS)}")
    px, py, pz = place
    region = rule.get("region")
    kind = region.get("kind") if isinstance(region, dict) else None
    if kind == "box":
        lx, ly, lz = rule_triple(region.get("low"), "the box's low")
        hx, hy, hz = rule_triple(region.get("high"), "the box's high")
        if not (lx <= px <= hx and ly <= py <= hy and lz <= pz <= hz):
            return None
    elif kind != "everywhere":
        raise ValueError(f"the rule's region is of the kind {kind!r}, not everywhere or box")
    if form == "uniform":
        return rule_number(rule.get("value"), "the value")
    if form == "gradient":
        value = rule_number(rule.get("value"), "the value")
        ax, ay, az = rule_triple(rule.get("at"), "at")
        gx, gy, gz = rule_triple(rule.get("gradient"), "the gradient")
        return ((value + gx * (px - ax)) + gy * (py - ay)) + gz * (pz - az)
    if form == "step":
        below = rule_number(rule.get("below"), "below")
        above = rule_number(rule.get("above"), "above")
        ax, ay, az = rule_triple(rule.get("at"), "at")
        nx, ny, nz = rule_triple(rule.get("normal"), "the normal")
        total = (nx * (px - ax) + ny * (py - ay)) + nz * (pz - az)
        return above if total >= 0.0 else below
    raise AssertionError(f"RULE_FORMS has {form!r}, and the evaluator has no branch for it")


def epoch_at(epochs, time, side="at"):
    """The epoch of a list that holds a time, compared as 64-bit numbers: on the side `at`, the
    first whose [start_s, end_s) holds it; on the side `before`, the first whose (start_s, end_s]
    holds it, the limit from the left. A null end_s is open here: it is the run's end, which the
    caller holds. None where no epoch holds the time."""
    for epoch in epochs:
        start, end = float(epoch["start_s"]), epoch["end_s"]
        end = math.inf if end is None else float(end)
        if (start < time <= end) if side == "before" else (start <= time < end):
            return epoch
    return None


OUTSIDE_EPOCHS = "No epoch of the field holds this time."
OUTSIDE_REGION = "The place is outside the region of the epoch's rule: the field has none there."
ON_A_GRID = "The field is given on a grid in this epoch: its value is read from its samples."


def field_value(field, place, time, side="at"):
    """The value of a field given by a rule at a place of its frame and a time, and how it was got:
    the engine's one evaluation of a rule, the same 64 bits as the reader's (src/spatial/fields.js,
    valueAt). A producer may ask it for the value its rule gives at a body's place, to hold what it
    records as `sampled_from` against the rule it states.

    `place`: three finite numbers in the field's frame; `time`: a finite number; `side`: "at", or
    "before" for the limit from the left. Returns {"status": "stated", "value", "epoch_id", "form",
    "origin"}, or {"status": "unavailable", "why", "reason"}, with the "epoch_id" that holds the
    time where one does: why is "outside_epochs" (no epoch holds the time), "outside_region" (the
    place is outside the epoch's region) or "grid" (the epoch gives its values on a grid, a later
    step's). A null end of the last epoch is the run's end: a time past the run is the caller's to
    refuse. ValueError where the field, the place, the time or the side is not of the contract's
    form."""
    if side not in ("at", "before"):
        raise ValueError(f"the side is {side!r}, not at or before")
    place = rule_triple(place, "the place")
    time = rule_number(time, "the time")
    epochs = field.get("epochs") if isinstance(field, dict) else None
    good = isinstance(epochs, list) and all(isinstance(epoch, dict) for epoch in epochs)
    good = good and all(number(e.get("start_s")) for e in epochs)
    good = good and all("end_s" in e and (e["end_s"] is None or number(e["end_s"])) for e in epochs)
    if not good:
        raise ValueError("the field gives no epochs, each with its start_s and its end_s")
    epoch = epoch_at(epochs, time, side)
    if epoch is None:
        return {"status": "unavailable", "why": "outside_epochs", "reason": OUTSIDE_EPOCHS}
    eid = epoch.get("epoch_id")
    if ("rule" in epoch) == ("grid" in epoch):
        raise ValueError(f"the epoch {eid!r} gives both or neither of rule and grid")
    if "grid" in epoch:
        return {"status": "unavailable", "why": "grid", "epoch_id": eid, "reason": ON_A_GRID}
    rule = epoch["rule"]
    value = rule_value(rule, place)
    if value is None:
        out = {"status": "unavailable", "why": "outside_region", "epoch_id": eid}
        return {**out, "reason": OUTSIDE_REGION}
    out = {"status": "stated", "value": value, "epoch_id": eid, "form": rule["form"]}
    return {**out, "origin": rule.get("origin")}


NOT_PRESENT = "The place is where the medium is not (the grid's present mask is 0 there)."
MASKED_CELL = "The value there is missing from the run at this time (its mask is 0)."
OUTSIDE_GRID = "The place is outside the grid: the field has no value there."
BETWEEN_NODES = "The field is given at the grid's nodes only, and the place is not one."


def lerp(a, b, u):
    """a + u * (b - a): the one blend of two 64-bit numbers, in time and in space, as the reader
    blends them (src/spatial/fields.js), one operation at a time."""
    return a + u * (b - a)


def grid_spots(grid, place):
    """Where a place of the field's frame lies on a grid, as the reader finds it
    (src/spatial/fields.js, gridSpots): along each axis (x, y, z) the place's fraction of the
    spacing from the low corner, t = (p - low) / spacing, one subtraction and one division in 64
    bits; then, for cells, the one cell that holds the place (min(floor(t), n - 1), a grid closed at
    its high face); for nodes, the one or two nodes about it and the blend between them, where
    `between` is linear (floor(t) and its fraction; one node where t is whole, so that a node's own
    value is its saved one), or the node it is, where `between` is sample_only. Returns
    (per_axis, why): for x, y and z in turn, the one or two places along that axis, each (index,
    fraction), the fraction past the lower of two (None where there is one); or (None, why), why
    "outside_grid" or "between_nodes"."""
    shape, low, spacing = grid["shape"], grid["low"], grid["spacing"]
    node, linear = grid["values_at"] == "node", grid.get("between") == "linear"
    per_axis = []
    for a in range(3):
        n, t = int(shape[a]), (float(place[a]) - float(low[a])) / float(spacing[a])
        top = n - 1 if node else n
        if not (0.0 <= t <= top):
            return None, "outside_grid"
        if not node:
            per_axis.append([(min(math.floor(t), n - 1), None)])
            continue
        whole = math.floor(t)
        if t == whole:
            per_axis.append([(int(whole), None)])
        elif not linear:
            return None, "between_nodes"
        else:
            per_axis.append([(int(whole), t - whole), (int(whole) + 1, None)])
    return per_axis, None


def grid_value(grid, values, valid, present, place):
    """The value a grid gives at a place from one saved time's values: flat lists over [z, y, x]
    (`values`; `valid` its mask, None where it has none; `present` the grid's mask, None where the
    medium is everywhere). A cell's value is its own. Between nodes the blend is linear along x,
    then y, then z, each lerp(a, b, f) with f the place's fraction past the lower node, and only
    over the axes where the place is between two nodes. Returns (value, None), or (None, why): why
    "outside_grid", "between_nodes", "not_present" (a cell or node it needs is where the medium is
    not) or "masked" (one it needs is missing at this time)."""
    per_axis, why = grid_spots(grid, place)
    if per_axis is None:
        return None, why
    nx, ny = int(grid["shape"][0]), int(grid["shape"][1])
    flat = [(z, y, x) for z, _ in per_axis[2] for y, _ in per_axis[1] for x, _ in per_axis[0]]
    indices = [(z * ny + y) * nx + x for z, y, x in flat]
    if present is not None and any(not present[k] for k in indices):
        return None, "not_present"
    if valid is not None and any(not valid[k] for k in indices):
        return None, "masked"

    def at(z, y, x):
        return float(values[(z * ny + y) * nx + x])

    def value_at(z_spot):
        def across_y(y_spot):
            xs = [at(z_spot, y_spot, spot[0]) for spot in per_axis[0]]
            return xs[0] if len(xs) == 1 else lerp(xs[0], xs[1], per_axis[0][0][1])

        ys = [across_y(spot[0]) for spot in per_axis[1]]
        return ys[0] if len(ys) == 1 else lerp(ys[0], ys[1], per_axis[1][0][1])

    zs = [value_at(spot[0]) for spot in per_axis[2]]
    return (zs[0] if len(zs) == 1 else lerp(zs[0], zs[1], per_axis[2][0][1])), None


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(data):
    """A document's bytes, the same for the same data: UTF-8, one space of indent, a final line end, no NaN or Infinity.
    A number is written as the shortest text that reads back as the same 64-bit number (Python's repr)."""
    return (json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def row_bytes(dtype, shape):
    """Bytes of one row (one step along axis zero) of an array of that dtype and shape."""
    return DTYPES[dtype][1] * math.prod(shape[1:])


def names():
    """Every name and number the reader's copy (visualizer/src/spatial/contract.js) must hold too: a test compares the two."""
    return {
        "formats": {"package": PACKAGE_FORMAT, "view": VIEW_FORMAT, "source_arrays": SOURCE_ARRAYS_FORMAT, "replay": REPLAY_FORMAT},
        "first_path_formats": list(FIRST_PATH_FORMATS),
        "earlier_formats": list(EARLIER_FORMATS),
        "schema_version": SCHEMA_VERSION,
        "manifest_file": MANIFEST_FILE,
        "report_file": REPORT_FILE,
        "levels": list(LEVELS),
        "visibilities": list(VISIBILITIES),
        "completions": list(COMPLETIONS),
        "origins": list(ORIGINS),
        "instance_kinds": list(INSTANCE_KINDS),
        "capabilities": CAPABILITIES,
        "reserved_capabilities": list(RESERVED_CAPABILITIES),
        "dtypes": {name: size for name, (_, size) in DTYPES.items()},
        "track_kinds": list(TRACK_KINDS),
        "interpolations": list(INTERPOLATIONS),
        "track_capability": TRACK_CAPABILITY,
        "quantity_roles": list(QUANTITY_ROLES),
        "quantity_associations": QUANTITY_ASSOCIATIONS,
        "domain_kinds": list(DOMAIN_KINDS),
        "domain_capability": DOMAIN_CAPABILITY,
        "material_coordinates": list(MATERIAL_COORDINATES),
        "event_timings": list(EVENT_TIMINGS),
        "length_units": list(LENGTH_UNITS),
        "quaternion_order": QUATERNION_ORDER,
        "component_axes": {axis: list(names) for axis, names in COMPONENT_AXES.items()},
        "lifetime_capability": LIFETIME_CAPABILITY,
        "unit_norm_bound": UNIT_NORM_BOUND,
        "detail": {name: {kind: list(fields) for kind, fields in named.items()} for name, named in DETAIL.items()},
        "detail_stages": list(DETAIL_STAGES),
        "detail_applies": list(DETAIL_APPLIES),
        "detail_physical_origins": list(DETAIL_PHYSICAL_ORIGINS),
        "limits": {"manifest": MANIFEST_LIMIT, "json": JSON_LIMIT, "resource": RESOURCE_LIMIT, "whole": WHOLE_LIMIT},
        "patterns": {"id": ID_PATTERN, "namespaced": NAMESPACED_PATTERN, "capability": CAPABILITY_PATTERN, "path": PATH_PATTERN, "sha256": SHA256_PATTERN, "words": WORDS_PATTERN, "version": VERSION_PATTERN, "created": CREATED_PATTERN, "category": CATEGORY_PATTERN, "machine": MACHINE_PATTERN},
        "source_kinds": list(SOURCE_KINDS),
        "byte_order": BYTE_ORDER,
        "array_order": ARRAY_ORDER,
        "events_capability": EVENTS_CAPABILITY,
        "arrays_capability": ARRAYS_CAPABILITY,
        "example_says": EXAMPLE_SAYS,
        "engine_namespace": ENGINE_NAMESPACE,
        "cells_entity_types": list(CELLS_ENTITY_TYPES),
        "cells_event_kinds": list(CELLS_EVENT_KINDS),
        "shape_capability": SHAPE_CAPABILITY,
        "see_through_capability": SEE_THROUGH_CAPABILITY,
        "quantity_field_capability": QUANTITY_FIELD_CAPABILITY,
        "junction_kinds": list(JUNCTION_KINDS),
        "directions": list(DIRECTIONS),
        "relationship_capability": RELATIONSHIP_CAPABILITY,
        "comparison_kinds": {kind: {"fields": list(spec["fields"]), "says": spec["says"]} for kind, spec in COMPARISON_KINDS.items()},
        "no_unit": NO_UNIT,
        "pair_kinds": list(PAIR_KINDS),
        "sweep_parameters": list(SWEEP_PARAMETERS),
        "field_rule_capability": FIELD_RULE_CAPABILITY,
        "range_keys": list(RANGE_KEYS),
        "bricks_capability": BRICKS_CAPABILITY,
        "field_ways": list(FIELD_WAYS),
        "rule_forms": {
            form: {"fields": dict(spec["fields"]), "says": spec["says"]}
            for form, spec in RULE_FORMS.items()
        },
        "region_kinds": {kind: list(fields) for kind, fields in REGION_KINDS.items()},
        "field_grid_capability": FIELD_GRID_CAPABILITY,
        "field_vector_capability": FIELD_VECTOR_CAPABILITY,
        "field_exchange_capability": FIELD_EXCHANGE_CAPABILITY,
        "exchange_amount_keys": list(EXCHANGE_AMOUNT_KEYS),
        "exchange_positive": list(EXCHANGE_POSITIVE),
        "slot_axis": SLOT_AXIS,
        "grid_keys": list(GRID_KEYS),
        "grid_values_at": list(GRID_VALUES_AT),
        "grid_between": list(GRID_BETWEEN),
        "grid_axes": list(GRID_AXES),
        "grid_statics": list(GRID_STATICS),
        "bricked_roles": list(BRICKED_ROLES),
        "level_factor": LEVEL_FACTOR,
        "grid_limits": {
            "values": GRID_LIMIT,
            "brick": BRICK_LIMIT,
            "fields": FIELDS_LIMIT,
            "held": FIELD_HOLD_LIMIT,
        },
        "populations_capability": POPULATIONS_CAPABILITY,
        "member_mark": MEMBER_MARK,
        "member_number_pattern": MEMBER_NUMBER_PATTERN,
        "member_number_limit": MEMBER_NUMBER_LIMIT,
        "population_limit": POPULATION_LIMIT,
        "population_columns": dict(POPULATION_COLUMNS),
        "population_pairs": [list(pair) for pair in POPULATION_PAIRS],
        "junction_fields": list(JUNCTION_FIELDS),
        "junction_ends": dict(JUNCTION_ENDS),
        "junction_columns": list(JUNCTION_COLUMNS),
        "seam_pair": list(SEAM_PAIR),
        "seam_origin": SEAM_ORIGIN,
        "seam_ends": SEAM_ENDS,
        "population_column_axes": {
            role: list(axes) for role, axes in POPULATION_COLUMN_AXES.items()
        },
        "face_population_keys": list(FACE_POPULATION_KEYS),
        "summary_keys": list(SUMMARY_KEYS),
        "summary_statistics": {
            name: dict(spec) for name, spec in SUMMARY_STATISTICS.items()
        },
        "summary_where": {kind: list(fields) for kind, fields in SUMMARY_WHERE.items()},
        "bin_keys": list(BIN_KEYS),
        "population_tracks": list(POPULATION_TRACKS),
        "population_shapes": list(POPULATION_SHAPES),
        "detail_physical_only": list(DETAIL_PHYSICAL_ONLY),
        "piece_keys": list(PIECE_KEYS),
        "piece_roles": list(PIECE_ROLES),
        "piece_pattern": PIECE_PATTERN,
        "detail_parameter_keys": list(DETAIL_PARAMETER_KEYS),
        "reads_keys": list(READS_KEYS),
        "sets_keys": list(SETS_KEYS),
        "body_model_capability": BODY_MODEL_CAPABILITY,
        "body_model_keys": list(BODY_MODEL_KEYS),
        "body_model_required": list(BODY_MODEL_REQUIRED),
        "body_origin": BODY_ORIGIN,
        "body_ports": list(BODY_PORTS),
        "body_port_keys": {port: list(keys) for port, keys in BODY_PORT_KEYS.items()},
        "turning_keys": list(TURNING_KEYS),
        "turning_required": list(TURNING_REQUIRED),
        "place_keys": list(PLACE_KEYS),
        "leaves": list(LEAVES),
        "feet": list(FEET),
        "body_displays": {
            name: {"roles": list(spec["roles"]), "signed": spec["signed"]}
            for name, spec in BODY_DISPLAYS.items()
        },
        "body_kinds": {
            kind: {
                "required": list(spec["required"]),
                "shapes": list(spec["shapes"]),
                "surfaces": list(spec["surfaces"]),
                "roles": list(spec["roles"]),
                "places": {
                    place: {"of": item["of"], "displays": list(item["displays"])}
                    for place, item in spec["places"].items()
                },
            }
            for kind, spec in BODY_KINDS.items()
        },
    }
