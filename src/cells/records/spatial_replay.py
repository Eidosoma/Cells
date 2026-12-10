"""Spatial replay source packages (``cells.experiment_package@3``, level ``source``) of runs.

The recorder of the spatial replay contract, v2 (visualizer/docs/spatial_replay_v2/SPECIFICATION.md,
sections 3.2, 5, 8, 9, 11 and 17). A producer hands it a finished run's arrays, on the host, with
the contract's own declarations as plain dictionaries: entities, frames, shapes, domains without
their epochs' arrays, the fields of each track without its segments, events, the three
declarations of detail and the words of provenance. It adds only what is mechanical, and refuses
to finalize a package the contract's validator (``cells.records.spatial_replay_validate``)
refuses. One vocabulary: the contract's own JSON; the classes below carry arrays beside it and
mirror nothing of it.

**Passive.** It is called after a run, with arrays already on the host. It reads nothing back into
a run, draws no random number and chooses no step. It imports no model, kind, operator, registry or
execution code and no JAX (numpy, the standard library and the contract's two modules beside it
only), so a driver that writes its own files can call it, and so can a producer whose models are
not pieces of Cells. Recording while a run executes is reserved (section 3.2).

**Streams and segments** (section 9.1). A stream is one float64 timestamp array and the times it is
cut at, each of them one of its own times, strictly inside it. Each segment runs from one cut (or
the first time) to the next (or the last), both ends included, so a cut time is the last row of
one segment and the first of the next, the same float64 number in both; a segment that ends at a
cut excludes its end and ends in a left-limit sample. The ids are ``s0``, ``s1``, ... in order.

**Rows at a cut.** A run saved one row at a cut time and the package has two. Each track says which
of the two the saved row is (``at_boundary``; ``same`` where it is not given, but at a change of
epoch, below):
- ``same``, a track continuous there: the saved value in both rows, unmasked;
- ``after``: the saved row is the later segment's first; the earlier segment's last row, its limit
  from the left, is masked and never filled in (it stores 0);
- ``before``, the mirror: the later segment's first row is masked.
A masked row of an array whose rows the contract holds to unit norm even where masked (a pose's
orientation, a material frame) stores the identity quaternion instead of 0. A mask is written
only for a segment that needs one, and a producer's own mask (``validity``) is cut with it.

**Curves and their epochs** (sections 8.2, 8.3 and 8.5). A domain (``Domain``) is the contract's
declaration. One of the kind ``material_curve`` gives the ids of each epoch's points beside it
(``ids``), which the curve, its material frames and a quantity on its points all list. A curve's
epochs have no static arrays of their own: its material coordinates are its track's.

**Tracks on a curve's points**: a curve, its material frames, a quantity on its points. The number
of points is fixed only within an epoch, so each array comes as one for each epoch the track has
values in, by the epoch's id: ``{"e0": [rows, point, ...], ...}``, and a curve's material
coordinates so too (``material``, ``[point]``, written once for each entry, as an array belongs to
one entry). An epoch's array has a row for each time of its stream's segments that lie in it. A
cut inside the epoch is one row, as on entities. At a change of epoch each side has its own row at
the cut's time, the earlier epoch's last and the later's first, and a run that saved one row there
has nothing for the other: so a track with values beside a change of epoch states
``at_boundary``, which has no default there, and is refused where it does not. ``same``: it holds
both rows, each epoch's own; ``after``: the saved row is the later epoch's first, and the earlier
epoch's last is masked; ``before``, the mirror. The masked row may be left out of the array handed
in (the earlier epoch's ends a row short, or the later's begins a row short), and the recorder
writes it as it writes every masked row. Each entry names the epoch its segment lies in
(``topology_epoch``), found by the validator's own rule. An entry lies inside one epoch, so the
producer cuts the stream wherever an epoch of the domain starts or ends inside it, and a stream
that is not cut there is refused with the time: a cut changes every track on its stream, and
which row each saves there is its producer's to say.

**Surfaces, members, junctions and forms** (revision 1.7 of the contract). A domain of the kind
``surface`` (``flat`` where it says so) gives each epoch's static arrays beside it by role
(``Domain.arrays``: its ``face_offsets``, ``face_vertices`` and, where it does not move,
``vertices``), each one chunk with no time bounds, of the dtype and axes its kind's class in the
validator names (``DOMAINS[kind].STATICS``), held to the epoch's counts before anything is written
and named by the recorder in the epoch's ``arrays``; its epoch lists the ids of its vertices and
faces itself, so no array maps them. A surface that moves and a quantity on its faces or vertices
are tracks on its elements, laid as a curve's are. A quantity of numbers that lists ``members``
gives its arrays one more axis, last: ``[T, entity, member]``, or ``[rows, element, member]`` for
each epoch on a domain's elements, its length the number of members the list holds (the
validator's ``axis_length``) and not mapped; a mask stays ``[T, entity]``. A quantity's
``directed``, relationships of the kinds ``junction_from`` and ``junction_to``, a shape's
``see_through``, the six forms of ``shape_forms@1``, and a segment and a surface drawn pass as
declared.

**Only revision 2.0.** Its validator passes over a field it does not know, so the recorder refuses
by name, before anything is written, what revision 2.0 does not have: a domain of another kind, a
track that lies on anything but its entities, a curve's points, a surface's faces or vertices or
a population's members, a view section the contract has not, and the fields in
``UNREAD``, which a reader would pass over in silence (a curve said to be flat). It writes revision
2.0's formats (@3) only: a package of revision 1.7 (@2) is not written.

**Files** (sections 5.2, 5.5 and 11), for each run: ``runs/<run_id>/view.json``,
``source_arrays.json``, ``evidence.json``, ``events.json`` where there are events, and one raw
data file, ``data/arrays.bin``: every array little-endian in C order, each at an 8-byte boundary,
located by ``{kind: "raw", resource, byte_offset, byte_length}``, with the file's length and SHA-256
in the index's ``resources``. Axes come from the validator's own table of track kinds
(``TRACKS[kind]["arrays"]``) and index maps by axis: a component axis to its components, a curve's
points to their ids, and an entity axis, a surface's faces and vertices and a member axis to none
(revision 2.0 maps no entity axis: a place along it is the track's own ``entity_ids``). Each chunk
of an array a scale is read from (the validator's ``gives_range``: a quantity's values that are
numbers, with or without members) gives ``value_min`` and ``value_max``, the least and the most of
its values that are read (``range_of``), or neither where none is; every other chunk gives neither.
A value that is not finite is refused, masked or not. The manifest, ``experiment_package.json``, is
written for one run or several.
Documents are canonical JSON (the contract's ``json_bytes``) and ``created_utc`` is the caller's,
so the same input gives the same bytes.

**Capabilities**, where a view gives none, are worked out from what the run holds, by the
validator's and the name table's own entries: each track's (its kind, where a quantity's values
lie, its quantity's members and ``directed``), a relationship of a junction's kinds, each domain's
kind's, each shape's (its form, a segment's too, and ``see_through``), an entity born or retired
within the run, events, and arrays. Relationships and shapes pass as declared.

**Provenance** (section 14). A package says where it comes from in ``provenance.source`` and in
each run's evidence, in one of three forms (``source_statement``). A run of the engine names its
frozen snapshot by identity (``engine_source``: ``git_revision``, ``clean``, ``patch_sha256``,
``snapshot_manifest_sha256``, ``snapshot_name``), never by its path; from a checkout
(``source=None``) the package says in words that no frozen snapshot was used and that the run is
for development only. A producer that ran no Cells engine states its own source
(``producer_source``: its code's name, the revision it ran at, whether it ran from exactly that
revision, its patch's SHA-256 where it did not, and its own words), with no words of development
and no path. A run of the engine that also uses modules from outside the checkout names the
engine's source, and those modules' identities in ``provenance``, in the producer's words:
``producer_source`` is for a run in which no Cells engine ran. The evidence document is the
recorder's: identities only, no path, no argv.

**Parameters and comparisons** (revision 2.0, step 2; visualizer/
docs/spatial_replay_v2/COMPARISONS.md). The package declares the parameters its runs may give
(``write(parameters=[{parameter_id, label, unit}, ...])``) and states how its runs' cases relate
(``write(comparisons=[...])``, the contract's own dictionaries: a control, a sweep, or models).
Each run gives its parameters (``Run.parameters``, an empty object where it gives none) and, where
its case has more than one run, which repeat it is (``Run.replicate``). Both lists are written as
given, empty where there are none: the recorder finds no sweep and names no control. What a
validator would refuse of them (an undeclared parameter, a case that is no run's, a sweep over a
value that is no number, a change its runs do not hold) is refused before anything is written.

**A field given by a rule** (revision 2.0, step 3; visualizer/docs/
spatial_replay_v2/FIELDS.md). A run gives its fields as Field carriers (``Run(..., fields=
(Field(...),))``): each its declaration, its epochs and each epoch's rule, written in the view's
``fields`` as given (an empty list where a run has none), with field_rule@1 among the run's
capabilities. A quantity of an entity may say ``sampled_from`` a field, which passes as declared.
What a validator would refuse of them is refused before anything is written. The engine's one
evaluation of a rule is ``field_value`` (the name table's), which a producer may ask for its rule's
value at a body's place; the recorder holds no recorded value to the rule.

**A field given on a grid** (revision 2.0, step 6; FIELDS.md, "What a
producer would write"). A Field gives an epoch's grid in place of its rule (``Field.grid``, by the
epoch's id), with its samples: their stream, their values as the run saved them (float64 or
float32, never narrowed), their mask and the grid's present mask where given, their policy in time
and their origin. The recorder writes the grid in the view, its present mask as a static array,
and the samples as one track of kind ``field`` with an entry for each segment of the stream inside
a grid epoch, each chunk with its least and its most over the values read; field_grid@1 is worked
out. It writes no level and cuts no brick: those are the packager's. What a validator would refuse
of a grid or of its samples is refused with words before anything is written, and a vector field
(field_vector@1, not designed) by name.

**An exchange between bodies and a field** (revision 2.0, step 6, its second half; FIELDS.md). An
``Exchange`` among a run's tracks gives, by grid epoch, what moved between each body and the cells
of the field's grid since the row saved before: ``cell`` and ``amount`` [rows, bodies, slots] (the
field's members last on ``amount``) and ``validity`` [rows, bodies], as the run saved them. A slot
not used gives the amount 0 and names a cell of the grid; a row whose mask is 0 says nothing of its
body. An exchange of a population's members gives its arrays by the pair (grid epoch, population
epoch). The recorder writes a track of kind ``exchange`` with each chunk's least and most of the
amounts read, works out field_exchange@1, and refuses with words what a validator would refuse.

**A population** (revision 2.0, step 5; visualizer/docs/
spatial_replay_v2/POPULATIONS.md). Many like bodies are one ``Domain`` of the kind ``population``:
its declaration (``entity_id``, the bodies as a whole, of the instance kind context; ``of``, what
each member is; its epochs, each with its ``member_count``) and each epoch's table beside it by
the epoch's id (``Domain.arrays``: ``numbers``, uint32 and strictly increasing, and each other
column with the one it pairs with: ``birth_s`` and ``born``, ``death_s`` and ``retired``,
``parent`` and ``has_parent``), each column one chunk named by the recorder. A track of the
population gives ``population_id`` in place of ``entity_ids`` and one array for each epoch it has
values in, by the epoch's id, ``[rows, member, ...]`` in its table's order, laid as a curve's are;
a shape of it gives ``population_id`` too. A member's id is derived, ``<population>:<number>``, and
is taken wherever an entity's is: a member followed at a finer step is named by it. The recorder
masks a member outside its life, from the table, on the population's tracks and on a followed
member's own: that is mechanical. It refuses, before anything is written, a table the validator
would refuse (table_wrong, tables_wrong: a number used twice or out of order, a flag other than
0 and 1, a birth not before its death, a member its own parent or alive in an epoch whose table
does not list it), a mask of the producer's that gives a member a value outside its life, a
population's track or shape the validator would refuse; a large sheet's faces and junctions,
and a summary over a population, the validator would refuse (large_sheet, junction_columns,
population_problems). populations@1 is worked out, lifetimes@1 where a member is born or retired
within the run, and junctions@1 where a population joins another.

**Finalization.** The package is built beside its destination (``.<name>.recording``), checked
there by the validator, and moved into place only where it passes. On any failure what was written
is removed, with any folder above the destination made for it, and nothing that was there before
is touched: ``RecordingRefused`` before anything is written, ``PackageInvalid`` (with the
validator's problems) after.

Usage: ``write(directory, experiment={...}, subjects=[...], runs=[Run(...)], provenance={...},
created_utc="2026-12-01T00:00:00Z", licence="MIT", visibility="public", source=engine_source())``;
a producer that ran no Cells engine gives ``source=producer_source(name, revision, clean=...)``,
and a run's domains go in ``Run(..., domains=(Domain(...),))``.
"""

import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V

# 0.2.0: curves, their material frames and quantities on their points, over topology epochs. A run
# on entities alone is written as 0.1.0 wrote it, but for this version in its provenance.
# 0.3.0: what revision 1.7 of the contract promoted: surfaces and quantities on their faces and
# vertices, a quantity's members and how it is signed, junctions, the six forms and a see-through
# shape. A run on entities or curves is written as 0.2.0 wrote it, but for this version.
# 0.4.0: what revision 2.0 of the contract promoted: the formats @3 and the schema version 3.0.0; a
# package's parameters and comparisons, and a run's replicate; fields given by a rule and on a
# grid, and an exchange between bodies and a field; each chunk's least and most, and no map of an
# entity axis; populations, a large sheet stated through them, and summaries; body models and what
# models a part; a run past 1 GiB in more than one data file; and a document of hints. A package
# of revision 1.7 (@2) is not written.
RECORDER = {"module": "cells.records.spatial_replay", "version": "0.4.0"}
LEVEL = "source"
DATA_FILE = "data/arrays.bin"


def data_file(number):
    """The name of a run's data file by its number: data/arrays.bin, the first and, below the cap of
    a data file (C.RESOURCE_LIMIT), the only one; then data/arrays-0001.bin and so on (the scale
    round)."""
    return DATA_FILE if number == 0 else f"data/arrays-{number:04d}.bin"
AT_BOUNDARY = ("same", "after", "before")
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
NO_SNAPSHOT = (
    "Made from a checkout, not from a frozen snapshot: the engine's source is not named by a "
    "snapshot's identity, and the run is for development only."
)
# The view's sections in the order they are written, after its format and run_id. A producer gives
# each of them but those the recorder writes from the run's carriers (RECORDED); the recorder adds
# the provenance's reference to the evidence, and the capabilities where the view gives none.
VIEW_SECTIONS = (
    "time",
    "completion",
    "coordinates",
    "frames",
    "entities",
    "relationships",
    "representations",
    "domains",
    "fields",
    "streams",
    "tracks",
    "events",
    "provenance",
    "unavailable",
    "required_capabilities",
    "optional_capabilities",
    "detail",
)
RECORDED = ("domains", "fields", "streams", "tracks", "events")
VIEW_OPTIONAL = ("laws", "constants", "unstated")  # Shown by a reader, drawn from by none.
# A view's optional sections the contract reads (revision 2.0, step 8): its body models.
VIEW_READ = ("body_models",)
# Fields revision 2.0 does not have, which its reader would pass over in silence, by the kind of
# domain that gives them: a curve said to be flat (a surface may say it). Refused by name. A
# quantity's members and directed, a shape's see_through and a junction's two kinds of relationship
# are revision 1.7's, and are written; so are a large sheet's (revision 2.0, step 5).
UNREAD = {"material_curve": ("flat",), "surface": (), "population": ()}
# The static arrays of a track's entry, beside its arrays over time, by the track's kind: a curve's
# material coordinates (section 8.2), float64 over its points, their ids mapped; none where its
# coordinate is the point's index. The validator holds them in CurveDomain.entry_ids, in no table,
# so this is the one entry the recorder keeps of a kind.
ENTRY_STATICS = {"curve": {"material": ("float64", ("point",))}}
# The element axes of each kind of domain (section 8.3): a material curve's points, the field of
# an epoch that counts them, and their words, the arrays over them listing their ids; and a
# surface's vertices and faces, whose ids its epoch lists itself where it lists them (``ids``: the
# field that does), so that no array maps them.
ELEMENTS = {
    "point": {"count": "point_count", "words": "a curve's points"},
    "vertex": {"count": "vertex_count", "words": "a surface's vertices", "ids": "vertex_ids"},
    "face": {"count": "face_count", "words": "a surface's faces", "ids": "face_ids"},
    # A population's members (revision 2.0, step 5) lie on its tracks' entity axis, a row of its
    # epoch's table each: no array maps them, as no array maps an entity axis.
    "entity": {"count": "member_count", "words": "a population's members", "ids": None},
}
# The element axes of each kind of domain, in order.
AXES_OF = {"material_curve": ("point",), "surface": ("vertex", "face"), "population": ("entity",)}
SNAPSHOT_KEYS = (
    "git_revision",
    "clean",
    "patch_sha256",
    "snapshot_manifest_sha256",
    "snapshot_name",
)
# A producer's statement of its own source (producer_source): its keys in the order they are
# written, and the most characters of its name or its revision, and of its words.
PRODUCER_KEYS = ("engine", "name", "revision", "clean", "patch_sha256", "says")
SHORT, SENTENCE = 200, 1000
NUMPY_DTYPES = {name: np.dtype(f"<{code}") for name, (code, _) in C.DTYPES.items()}


class RecordingRefused(ValueError):
    """A declaration or an array the recorder refuses before it writes anything."""


class PackageInvalid(ValueError):
    """What was written fails the contract's validator; nothing is left behind."""

    def __init__(self, problems):
        self.problems = list(problems)
        lines = [f"[{item['code']}] {item['says']}" for item in self.problems[:20]]
        more = len(self.problems) - len(lines)
        super().__init__(
            "the source package fails the contract's validator:\n"
            + "\n".join(lines)
            + (f"\n... and {more} more" if more > 0 else "")
        )


@dataclass(frozen=True)
class Stream:
    """One sampling schedule: its float64 times, and the times it is cut at (each one of them,
    strictly inside, in increasing order)."""

    stream_id: str
    label: str
    times: np.ndarray
    boundaries: tuple = ()


@dataclass(frozen=True)
class Track:
    """A track: the contract's fields without ``segments`` (``fields``), its arrays by role
    (``values``, and optionally the producer's own ``validity`` mask of 0 and 1), the
    interpolation of every segment, and which row a cut's saved value is (``at_boundary``). On
    entities each array runs over its stream's times (``{"value": [T, entity]}``, a mask
    [T, entity]); on a domain's elements it is one array for each epoch the track has values in,
    by the epoch's id (``{"points": {"e0": [rows, point, xyz], ...}}``, a mask [rows, point]),
    with a curve's material coordinates beside them (``"material": {"e0": [point], ...}``).
    ``at_boundary`` not given (None) is ``same`` at every cut but a change of epoch beside which
    a track on a domain's elements has values: there it is stated, or refused."""

    fields: dict
    values: dict
    interpolation: dict
    at_boundary: str | None = None


@dataclass(frozen=True)
class Domain:
    """A domain: the contract's fields, its epochs without ``arrays`` (``fields``), of the kind
    ``material_curve``, ``surface`` or ``population``; each epoch's static arrays by role
    (``arrays``, ``{epoch_id: {role: array}}``: a surface's face_offsets, face_vertices and, where
    it does not move, vertices; a population's table of its members, numbers and, where given,
    birth_s, born, death_s, retired and parent), which a curve's epochs do not have, so it is left
    empty there; and the ids of each epoch's points (``ids``, ``{epoch_id: {"point": [id, ...]}}``),
    which its curve, its material frames and a quantity on them all list (a surface's epoch lists
    its own)."""

    fields: dict
    arrays: dict = field(default_factory=dict)
    ids: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Field:
    """A field (revision 2.0, steps 3 and 6; FIELDS.md, "What a producer would write"): the
    contract's fields of it without ``epochs`` (``fields``: field_id, label, entity_id, frame_id
    and quantity), its epochs in time order (``epochs``: (epoch_id, start_s, end_s), end_s None
    for the run's end, the last's only), and each epoch's values one way, by the epoch's id: a
    rule (``rule``: the contract's own dictionary, its form, the form's fields, its region and its
    origin), or a grid (``grid``: its shape, low, spacing, values_at, and between and basis on
    nodes) with its samples. The samples of the epochs given on a grid are one track of kind
    `field` on the stream ``stream_id``: by the epoch's id, ``values`` [rows, z, y, x] (and the
    field's members last, where its quantity lists them), float64 or float32 as the run saved
    them (never narrowed), its rows the stream's times in that epoch's segments, in order (a
    segment that ends in a left-limit sample with that row); ``validity`` [rows, z, y, x] of 0 and
    1 where some are missing; ``present`` [z, y, x] of 0 and 1 where the medium is not everywhere
    on the grid; ``policy``, the track's interpolation (linear, hold or sample_only, with
    max_gap_s and basis); ``origin``; and ``track``, the track's own id and label (by default
    "<field_id>-samples" and the field's label). The recorder writes no level and cuts no brick:
    those are the packager's."""

    fields: dict
    rule: dict = field(default_factory=dict)
    epochs: tuple = ()
    grid: dict | None = None
    stream_id: str | None = None
    values: dict = field(default_factory=dict)
    validity: dict = field(default_factory=dict)
    present: dict = field(default_factory=dict)
    policy: dict | None = None
    origin: dict | None = None
    track: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Exchange:
    """An exchange between bodies and a field given on a grid (revision 2.0, step 6; FIELDS.md,
    "What a producer would write"), handed in among a run's tracks: the track's own fields
    (``fields``: track_id, kind "exchange", label, field_id, entity_ids, stream_id, ``amount``
    {meaning, unit, positive}, origin), and by the id of an epoch of the field given on a grid its
    rows as the run saved them, the stream's times in its segments inside the epoch, in order:
    ``cell`` [rows, bodies, slots] uint32, a cell's number i + nx (j + ny k); ``amount`` the same,
    float64 or float32 as handed in (never narrowed), with the field's members last where its
    quantity lists them; ``validity`` [rows, bodies] of 0 and 1, each segment's first row 0. A row
    says what moved since the row saved before; slots that name one cell add; a slot not used
    gives the amount 0 and names a cell of the grid; a row whose mask is 0 says nothing of its body.
    An exchange of a population's members gives ``population_id`` in place of ``entity_ids``, and
    its arrays by the pair (the grid epoch's id, the population epoch's id), [rows, members, slots]
    in the population epoch's table order; its mask reads no member outside its life."""

    fields: dict
    cell: dict = field(default_factory=dict)
    amount: dict = field(default_factory=dict)
    validity: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Run:
    """One run: its entry's words, the view's own sections (``view``, without domains, streams,
    tracks and events), its streams and tracks, its events (the contract's dictionaries), the
    producer's identities for its evidence (``evidence``; no path) and its domains. Its
    ``parameters``: a value for each parameter its case sets, keyed by a parameter the package
    declares (None: it gives none, written as an empty object); its ``replicate``: which repeat of
    its case it is, a whole number from 0, where its case has more than one run (None: not
    written); its ``fields``: Field carriers, written in the view's ``fields`` (none: empty)."""

    run_id: str
    case_id: str
    label: str
    view: dict
    streams: tuple
    tracks: tuple
    events: tuple = ()
    evidence: dict = field(default_factory=dict)
    parameters: dict | None = None
    domains: tuple = ()
    replicate: int | None = None
    fields: tuple = ()


# ------------------------------------------------------------------ streams, segments and rows


def stream_times(times, what="a stream"):
    """`times` as one axis of finite, strictly increasing float64 numbers, never converted."""
    times = np.asarray(times)
    if times.dtype != np.float64 or times.ndim != 1 or times.size < 1:
        raise RecordingRefused(f"{what}'s times are one axis of float64 numbers")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise RecordingRefused(f"{what}'s times are finite and strictly increasing")
    return times


def cut(times, boundaries=()):
    """The rows (first, last) of each segment of a stream cut at `boundaries`, both ends included:
    a cut time is the last row of one segment and the first of the next. Each cut is one of the
    stream's own times, as the same float64 number, strictly inside it."""
    times = stream_times(times)
    rows, previous = [], 0
    for boundary in boundaries:
        number = isinstance(boundary, (float, int, np.floating, np.integer))
        found = np.flatnonzero(times == np.float64(boundary)) if number else ()
        if isinstance(boundary, (bool, np.bool_)) or len(found) != 1:
            raise RecordingRefused(
                f"the cut at {boundary!r} is not one of the stream's own times: one boundary is "
                "one float64 number"
            )
        at = int(found[0])
        if not previous < at < len(times) - 1:
            raise RecordingRefused(
                f"the cut at {boundary!r} is not strictly inside the stream and after the cut "
                "before it"
            )
        rows.append((previous, at))
        previous = at
    rows.append((previous, len(times) - 1))
    return rows


def segment_rows(
    values, spans, at_boundary="same", validity=None, *, fill=0.0, cut_before=False, cut_after=False
):
    """[(rows, mask)] for each segment (first, last) of `spans`: the rows of `values` ([T, ...])
    in that segment, and its mask ([rows, element], uint8) or None where it needs none. A cut's
    saved row is placed by `at_boundary` (the module docstring); a masked cut row stores `fill`.
    `validity`, the producer's own mask over the rows of `values` ([T, element], 0 or 1), is cut
    with the values. `cut_before` and `cut_after`: whether the first segment starts at a cut of
    its stream and the last ends at one (an epoch's rows, between the epochs before and after)."""
    if at_boundary not in AT_BOUNDARY:
        raise RecordingRefused(f"at_boundary is one of {', '.join(AT_BOUNDARY)}")
    values = np.asarray(values)
    if values.ndim < 2:
        raise RecordingRefused(
            "a track's array runs over samples and its elements: [T, element, ...]"
        )
    if validity is not None:
        validity = np.asarray(validity)
        if validity.shape != values.shape[:2] or not np.isin(validity, (0, 1)).all():
            raise RecordingRefused(
                f"a validity mask is 0 or 1 at each sample and element, {list(values.shape[:2])}"
            )
    out = []
    for g, (first, last) in enumerate(spans):
        rows = values[first : last + 1].copy()
        mask = np.ones(rows.shape[:2], dtype=np.uint8)
        if validity is not None:
            mask &= validity[first : last + 1].astype(np.uint8)
        if at_boundary == "after" and (g < len(spans) - 1 or cut_after):
            mask[-1], rows[-1] = 0, fill
        if at_boundary == "before" and (g > 0 or cut_before):
            mask[0], rows[0] = 0, fill
        out.append((rows, None if mask.all() else mask))
    return out


# ------------------------------------------------------------------ the source of a package


def engine_source(root=None):
    """The identity of the frozen snapshot this engine runs from, read from ``SNAPSHOT.json``
    beside ``src/`` (at `root`, by default the folder above this package's ``src``): a dict of
    git_revision, clean, patch_sha256, snapshot_manifest_sha256 and snapshot_name. Clean: its
    patch is empty and its selected files' status lists nothing (a frozen untracked file adds
    nothing to the patch). None from a checkout, which has no ``SNAPSHOT.json``. Its
    ``repository`` field, a path of its host, is never read into the package."""
    root = Path(__file__).resolve().parents[3] if root is None else Path(root)
    path = root / "SNAPSHOT.json"
    if not path.is_file():
        return None
    raw = path.read_bytes()
    try:
        snapshot = json.loads(raw)
        revision, patch = snapshot["git_revision"], snapshot["patch_sha256"]
        status = snapshot["selected_status_porcelain_v1_z"]
    except (ValueError, KeyError, TypeError) as error:
        raise RecordingRefused(
            f"SNAPSHOT.json gives no revision, patch digest and status ({error})"
        ) from None
    identity = {
        "git_revision": revision,
        "clean": patch == EMPTY_SHA256 and status == "",
        "patch_sha256": patch,
        "snapshot_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "snapshot_name": root.resolve().name,
    }
    return source_identity(identity)


def source_identity(identity):
    """A snapshot's identity held to its form; None stays None (a checkout)."""
    if identity is None:
        return None
    good = isinstance(identity, dict) and set(identity) == set(SNAPSHOT_KEYS)
    good = good and isinstance(identity["git_revision"], str)
    good = good and re.fullmatch(r"[0-9a-f]{40}", identity["git_revision"]) is not None
    good = good and isinstance(identity["clean"], bool)
    good = good and all(
        isinstance(identity[key], str) and re.fullmatch(C.SHA256_PATTERN, identity[key])
        for key in ("patch_sha256", "snapshot_manifest_sha256")
    )
    good = good and (not identity["clean"] or identity["patch_sha256"] == EMPTY_SHA256)
    good = good and isinstance(identity["snapshot_name"], str)
    good = good and re.fullmatch(C.ID_PATTERN, identity["snapshot_name"]) is not None
    if not good:
        raise RecordingRefused(
            "a snapshot is named by git_revision (40 hex digits), clean, patch_sha256, "
            "snapshot_manifest_sha256 and a plain snapshot_name, and nothing else"
        )
    return {key: identity[key] for key in SNAPSHOT_KEYS}


def producer_source(name, revision, *, clean, patch_sha256=None, says=None):
    """The source of a producer that ran no Cells engine, as it states it, for ``write(source=
    ...)``: `name`, the plain name of its code; `revision`, the revision it ran at, in its own
    form (a commit, a version); `clean`, whether it ran from exactly that revision (True or
    False); `patch_sha256`, the SHA-256 of its patch where it did not (where it did, none or the
    empty patch's, as for the engine's snapshot); `says`, its own words. Short plain strings, and
    never a path of a machine (the validator's own pattern says what one is). Written as
    ``{"engine": false, "name", "revision", "clean"[, "patch_sha256"][, "says"]}``, with no words
    of development. It is for a run in which no Cells engine ran: a run of the engine that also
    uses modules from outside the checkout names the engine's source (``engine_source()``, or
    None from a checkout) and gives those modules' identities in ``provenance``, in the
    producer's words."""
    source = {"engine": False, "name": name, "revision": revision, "clean": clean}
    if patch_sha256 is not None:
        source["patch_sha256"] = patch_sha256
    if says is not None:
        source["says"] = says
    return producer_identity(source)


def short(value, limit):
    """Whether a value is a short plain string: words on one line of printable characters."""
    return isinstance(value, str) and C.words(value) and len(value) <= limit and value.isprintable()


def producer_identity(source):
    """A producer's statement of its source held to its form (producer_source), before anything
    is written."""
    keys = set(source) if isinstance(source, dict) else set()
    good = keys <= set(PRODUCER_KEYS) and {"engine", "name", "revision", "clean"} <= keys
    good = good and source["engine"] is False and isinstance(source["clean"], bool)
    good = good and short(source["name"], SHORT) and short(source["revision"], SHORT)
    good = good and ("says" not in source or short(source["says"], SENTENCE))
    patch = source.get("patch_sha256") if good else None
    good = good and (
        "patch_sha256" not in source
        or (isinstance(patch, str) and re.fullmatch(C.SHA256_PATTERN, patch) is not None)
    )
    good = good and (not source["clean"] or patch in (None, EMPTY_SHA256))
    if not good:
        raise RecordingRefused(
            "a producer that ran no Cells engine names its source by engine (false), name and "
            f"revision (plain words on one line, at most {SHORT} characters each), clean (true or "
            "false) and, where it gives them, patch_sha256 (64 hex digits, the empty patch's or "
            f"none where clean) and says (plain words, at most {SENTENCE} characters), and "
            "nothing else"
        )
    found = [V.written(at) for at in V.machine_paths(source)]  # places as their words (F6)
    if found:
        raise RecordingRefused(
            f"the producer's source holds a path of a machine at {', '.join(found)}: its code is "
            "named by its name and revision, never by where it lies"
        )
    return {key: source[key] for key in PRODUCER_KEYS if key in source}


def source_statement(source):
    """What a package says of its source, in one of three forms, each held to its form: None, a
    run of the engine from a checkout, said in words that no frozen snapshot was used and that
    the run is for development only; ``engine_source()``, a run of the engine from a frozen
    snapshot, by the snapshot's identity; ``producer_source(...)``, a producer that ran no Cells
    engine, as it states its own source. Anything else is refused."""
    if source is None:
        return {"frozen_snapshot": False, "says": NO_SNAPSHOT}
    if isinstance(source, dict) and source.get("engine") is False:
        return producer_identity(source)
    # A snapshot by a key only a snapshot has: a producer's statement that leaves out its
    # `engine` shares clean and patch_sha256 with it, and is of neither form.
    own = set(SNAPSHOT_KEYS) - set(PRODUCER_KEYS)
    if isinstance(source, dict) and "engine" not in source and set(source) & own:
        return {"frozen_snapshot": True, **source_identity(source)}
    raise RecordingRefused(
        "a package's source is one of three: None (a run of the engine from a checkout, for "
        "development only), engine_source() (a run of the engine from a frozen snapshot, by its "
        "identity) or producer_source(...) (a producer that ran no Cells engine, by its code's "
        "name and revision), and nothing else"
    )


# ------------------------------------------------------------------ documents and arrays


def plain(value, where="a document"):
    """`value` as JSON's own types: NumPy scalars become numbers; an array, a non-string key or
    any other object is refused (arrays belong to tracks)."""
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise RecordingRefused(f"{where}: an object's keys are strings")
        return {key: plain(item, f"{where}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, f"{where}[{k}]") for k, item in enumerate(value)]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RecordingRefused(f"{where}: {value!r} is not a number of JSON")
        return value
    raise RecordingRefused(f"{where}: a {type(value).__name__} is not JSON (arrays go in tracks)")


def physical_approximation(
    entry_id, applies_to, says, *, pieces=(), parameters=(), label=None, reads=None, sets=None,
    **words,
):
    """An entry of a view's detail.physical_approximation (section 10.3; revision 2.0, step 8,
    MODELLED_PARTS.md, "What a producer would write"): its id, what it applies to ("run", or an
    object of tracks, entities and representations) and what it says, with the named fields of
    the list as keywords (model, equations, validity, evidence, resolved, eliminated, assumptions);
    the pieces that compute it as (id, role) pairs, its numbers as it ran as (parameter_id, value,
    source) triples, a short `label`, and what it `reads` and `sets` (objects of lists of ids),
    each optional. What a validator would refuse is refused when the package is written."""
    entry = {"id": entry_id, "applies_to": applies_to, "says": says}
    if label is not None:
        entry["label"] = label
    entry.update(words)
    if pieces:
        entry["pieces"] = [{"id": piece, "role": role} for piece, role in pieces]
    if parameters:
        entry["parameters"] = [
            {"parameter_id": name, "value": value, "source": source}
            for name, value, source in parameters
        ]
    if reads is not None:
        entry["reads"] = reads
    if sets is not None:
        entry["sets"] = sets
    return entry


def check_taxon(value, where="taxon"):
    """Hold an optional NCBI taxon identifier to a positive Python int (D487): refuses float
    literals such as ``83333.0``, booleans, non-positive values, and non-integers, while admitting
    positive ints (and NumPy integer scalars via ``.item()``)."""
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) is not int or not (0 < value <= C.WHOLE_LIMIT):
        raise RecordingRefused(
            f"{where}: taxon {value!r} must be a positive integer (type int, not bool or float)"
        )
    return value


def document(data):
    return C.json_bytes(plain(data))


def unread(fields, what, name):
    """Refuse, by name, any field of UNREAD[what] that `fields` gives: revision 2.0 does not have
    it, and its reader would pass it over in silence."""
    given = [key for key in UNREAD[what] if isinstance(fields, dict) and key in fields]
    if given:
        raise RecordingRefused(
            f"{name} gives {', '.join(given)}, which revision 2.0 of the contract does not have "
            "and its reader would pass over in silence: it is not written"
        )


class Arrays:
    """The arrays of one run, laid out in raw data files: each little-endian, in C order, at an
    8-byte boundary, whole in one file. A run whose arrays would pass the cap of a data file
    (C.RESOURCE_LIMIT) has more than one file, a further one begun where the next array would pass
    it (data_file); an array over the cap is refused, and its stream is cut into shorter
    segments."""

    def __init__(self):
        self.items, self.size, self.number, self.sizes = [], 0, 0, [0]

    def add(self, array_id, values, axes, index_maps=None, *, times=None, scale=None):
        """One array, in one chunk. `scale`: the least and the most of its values that are read,
        where a scale is read from it (range_of), or None: its chunk then gives neither."""
        if not (isinstance(array_id, str) and re.fullmatch(C.ID_PATTERN, array_id)):
            raise RecordingRefused(f"the array id {array_id!r} is not an id of the contract")
        if any(item[0] == array_id for item in self.items):
            raise RecordingRefused(f"the array id {array_id!r} is used twice")
        name = values.dtype.name
        if name not in NUMPY_DTYPES:
            raise RecordingRefused(f"the array {array_id!r} is {name}, which the contract has not")
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            # A missing value is masked, never NaN (value.finite), masked or not; and a least or a
            # most that is not a number has no JSON.
            raise RecordingRefused(f"the array {array_id!r} holds a value that is not finite")
        data = np.ascontiguousarray(values, dtype=NUMPY_DTYPES[name])  # Little-endian, same values.
        if data.nbytes > C.RESOURCE_LIMIT:
            raise RecordingRefused(
                f"the array {array_id!r} is {data.nbytes:,} bytes, over the"
                f" {C.RESOURCE_LIMIT:,} one data file may hold: cut its stream into shorter"
                " segments, so that each is one array"
            )
        self.size += -self.size % C.RESOURCE_ALIGN
        if self.items and self.size + data.nbytes > C.RESOURCE_LIMIT:
            self.number, self.size = self.number + 1, 0  # a further data file
            self.sizes.append(0)
        chunk = {
            "source": {
                "kind": "raw",
                "resource": data_file(self.number),
                "byte_offset": self.size,
                "byte_length": data.nbytes,
            },
            "row_start": 0,
            "row_count": int(data.shape[0]),
        }
        if times is not None:
            chunk["time_min_s"], chunk["time_max_s"] = float(times[0]), float(times[-1])
        if scale is not None:
            chunk.update(zip(C.RANGE_KEYS, scale, strict=True))
        descriptor = {
            "array_id": array_id,
            "dtype": name,
            "byte_order": C.BYTE_ORDER,
            "order": C.ARRAY_ORDER,
            "shape": [int(n) for n in data.shape],
            "axes": list(axes),
            "index_maps": index_maps or {},
            "chunks": [chunk],
        }
        self.items.append((array_id, data, descriptor, self.size, self.number))
        self.size += data.nbytes
        self.sizes[self.number] = self.size
        return array_id

    def index(self, run_id, digests):
        """The run's array index; `digests`, each data file's SHA-256 by its name (write)."""
        resources = {
            data_file(n): {"byte_length": size, "sha256": digests[data_file(n)]}
            for n, size in enumerate(self.sizes)
        } if self.items else {}
        return {
            "format": C.SOURCE_ARRAYS_FORMAT,
            "schema_version": C.SCHEMA_VERSION,
            "run_id": run_id,
            "arrays": {array_id: descriptor for array_id, _, descriptor, *_ in self.items},
            "resources": resources,
        }

    def write(self, folder):
        """Write the run's data files under its folder (none for a run with no array); returns each
        one's SHA-256 by its name. Each array is written, and digested, from its own buffer (C
        order, little-endian), with no copy of it made."""
        digests = {}
        for number in range(len(self.sizes) if self.items else 0):
            name, digest, written = data_file(number), hashlib.sha256(), 0
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                for _, data, _, offset, at in self.items:
                    if at != number:
                        continue
                    pad = bytes(offset - written)
                    raw = memoryview(data.reshape(-1)).cast("B")
                    for part in (pad, raw):
                        stream.write(part)
                        digest.update(part)
                    written = offset + data.nbytes
            digests[name] = digest.hexdigest()
        return digests


def roles_of(fields):
    """The track's roles from the validator's table: {role: (axes after sample, dtypes)}, the
    unit-norm role exempt from no mask (or None)."""
    kind = fields.get("kind")
    if not isinstance(kind, str) or kind not in V.TRACKS:
        raise RecordingRefused(
            f"the track {fields.get('track_id')!r} is of no kind the contract reads"
        )
    roles, _ = V.TRACKS[kind]["arrays"](fields)
    unit = V.TRACKS[kind].get("unit")
    return roles, unit[0] if unit and not unit[1] else None


def maps_of(axes, element, ids):
    """The index maps of an array over `axes`: each component axis to its components, and the
    element axis to its elements' ids where they are listed (`ids`; None: it is not mapped)."""
    maps = {}
    for axis in axes:
        if axis in C.COMPONENT_AXES:
            maps[axis] = list(C.COMPONENT_AXES[axis])
        elif axis == element and ids is not None:
            maps[axis] = list(ids)
    return maps


def fitted(values, dtypes, want, what, why=""):
    """`values` as handed in, held to one of `dtypes` (never converted) and to the shape `want`
    (None: any number of at least one); refused, saying what it is and why it is so."""
    values = np.asarray(values)
    shape = list(values.shape)
    fits = values.dtype.name in dtypes and len(shape) == len(want)
    fits = fits and all(n >= 1 if w is None else n == w for w, n in zip(want, shape, strict=True))
    if not fits:
        raise RecordingRefused(
            f"{what}: {values.dtype.name} {shape} handed in, and {' or '.join(dtypes)} {want} "
            f"wanted{why}, never converted"
        )
    return values


def range_of(values, mask):
    """The least and the most of a chunk's values that are read (revision 2.0, step 4): `values`
    over [rows, place, ...], `mask` over [rows, place] or None (every value read); with members,
    over every member of every place read. None where no value is read: the chunk gives neither
    key. Compared as numbers, so that -0.0 and 0.0 are one."""
    read = values if mask is None else values[np.asarray(mask, dtype=bool)]
    if read.size == 0:
        return None
    return float(read.min()), float(read.max())


def padded(values, rows, short):
    """`values` with the row a change of epoch masks added where they are handed in without it:
    one row short of `rows`, at the end of the earlier epoch's array (`short` "end", under
    ``after``) or at the start of the later's ("start", under ``before``). It stores 0 until it
    is masked, as every masked row is."""
    values = np.asarray(values)
    if short is None or values.ndim < 1 or len(values) != rows - 1:
        return values
    row = np.zeros((1, *values.shape[1:]), dtype=values.dtype)
    return np.concatenate([values, row] if short == "end" else [row, values])


# ------------------------------------------------------------------ domains and their epochs


@dataclass(frozen=True)
class Epochs:
    """A domain as the tracks on it are laid: its id, its epochs in order (their counts as the
    integers they are), by epoch the ids its arrays list, and its kind; and a population's tables,
    by epoch, each column a NumPy array as handed in (``tables``; none for another kind)."""

    domain_id: str
    epochs: tuple
    ids: dict
    kind: str
    tables: dict = field(default_factory=dict)

    def life(self, number):
        """A member's (birth_s, death_s), None where it is born at the run's start or there at its
        end, as the first epoch in order whose table lists it gives them; None where none does."""
        for epoch in self.epochs:
            columns = self.tables.get(epoch["epoch_id"])
            k = V.stands_in(columns["numbers"], number) if columns else None
            if k is not None:
                return V.life_of(columns, k)[:2]
        return None

    def lives(self, epoch_id, times, left_limit):
        """The mask of a population's lives over an epoch's members at some times, [rows, members]
        of uint8: 1 where a member is alive at the time (its row of the epoch's table), the last
        time on the side before where `left_limit` (the state just before a cut)."""
        columns = self.tables[epoch_id]
        birth = np.full(len(columns["numbers"]), -np.inf)
        death = np.full(len(columns["numbers"]), np.inf)
        if "born" in columns:
            birth = np.where(columns["born"] == 1, columns["birth_s"], -np.inf)
        if "retired" in columns:
            death = np.where(columns["retired"] == 1, columns["death_s"], np.inf)
        at = np.asarray(times, dtype=np.float64)[:, None]
        alive = (birth[None, :] <= at) & (at < death[None, :])
        if left_limit:
            alive[-1] = (birth < at[-1]) & (at[-1] <= death)
        return alive.astype(np.uint8)

    def lying(self, stream, track_id):
        """The id of the epoch each segment of `stream` lies in, by the validator's own rule
        (inside_epoch), or None where it lies in none and reaches into none. Refused, with the
        time the stream is to be cut at, where a segment reaches across an epoch's start or end."""
        found, ends = [], {e[key] for e in self.epochs for key in ("start_s", "end_s")} - {None}
        for support in stream["supports"]:
            inside = [e["epoch_id"] for e in self.epochs if V.inside_epoch(support, e)]
            start, end, closed = (support[key] for key in ("start_s", "end_s", "end_inclusive"))
            across = sorted(t for t in ends if start < t and (t < end or (closed and t == end)))
            if inside or not across:
                found.append(inside[0] if inside else None)
                continue
            at, times, sid = float(across[0]), stream["times"], stream["id"]
            if at < times[-1]:
                how = "is not cut" if np.any(times == at) else "has no sample"
                raise RecordingRefused(
                    f"the stream {sid!r} {how} at {at!r}, where an epoch of the domain "
                    f"{self.domain_id!r} starts or ends: each entry of a track on its elements "
                    f"({track_id!r}) lies inside one epoch, so the stream is cut there, at one of "
                    "its own times (Stream.boundaries)"
                )
            raise RecordingRefused(
                f"the stream {sid!r} ends at {at!r}, where an epoch of the domain "
                f"{self.domain_id!r} starts or ends: its last segment reaches into two epochs, and "
                "no cut can part them (a cut is inside its stream)"
            )
        return found

    def groups(self, name, lying, given, validity, statics, axis):
        """A track's arrays on the domain's elements as one group for each epoch it gives values
        in, in the epochs' order: each role, its mask and its static arrays by the epoch's id, an
        epoch its stream's segments lie in (`lying`, from ``lying``), the same for every role."""
        named = {**given, **statics}
        keys = {key for values in named.values() if isinstance(values, dict) for key in values}
        if not all(isinstance(values, dict) and set(values) == keys for values in named.values()):
            raise RecordingRefused(
                f"each array of the track {name!r}, on {ELEMENTS[axis]['words']}, is one array for "
                "each epoch it has values in, by the epoch's id, the same epochs for every array"
            )
        if validity is not None and not (isinstance(validity, dict) and set(validity) <= keys):
            raise RecordingRefused(
                f"the mask of the track {name!r} is one array for each epoch it has values in, "
                f"by the epoch's id, of the epochs its arrays give ({sorted(keys, key=str)})"
            )
        reached = [key for key in dict.fromkeys(lying) if key is not None]
        if not keys <= set(reached):
            raise RecordingRefused(
                f"the track {name!r} gives arrays for the epochs {sorted(keys, key=str)} of the "
                f"domain {self.domain_id!r}, and its stream's segments lie in {reached}"
            )
        spec = ELEMENTS[axis]
        return [
            {
                "epoch": eid,
                "segments": [g for g, key in enumerate(lying) if key == eid],
                "values": {role: given[role][eid] for role in given},
                "validity": (validity or {}).get(eid),
                "statics": {role: statics[role][eid] for role in statics},
                "ids": self.ids[eid].get(axis),
                "count": epoch[spec["count"]],
                "why": f", from its {spec['count']} of {epoch[spec['count']]}",
            }
            for epoch in self.epochs
            if (eid := epoch["epoch_id"]) in keys
        ]


def declared(view, populations=()):
    """What a domain's rule reads of its view: its entities by id, and every id of a member's form
    for a population of the run (`populations`, by id: the validator's Known), the ids of its
    frames, and its time (None, None where it cannot be read)."""
    entities = V.Known(
        {
            item["id"]: item
            for item in V.section(view, "entities")
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        },
        populations,
    )
    frames = {
        item["frame_id"]
        for item in V.section(view, "frames")
        if isinstance(item, dict) and isinstance(item.get("frame_id"), str)
    }
    time = view.get("time") if isinstance(view.get("time"), dict) else {}
    start, end = time.get("start_s"), time.get("end_s")
    timed = C.number(start) and C.number(end) and start <= end
    return entities, frames, start if timed else None, end if timed else None


def domain_written(domain, view, arrays, populations=()):
    """One domain as its view writes it, and as the tracks on it are laid (``Epochs``): a
    surface's static arrays, or a population's tables, added to `arrays`, one chunk each with no
    time bounds, and named in its epochs' ``arrays``. The declaration is held first by its kind's
    own rule in the validator (``DOMAINS[kind].sound``), so that its epochs can be read; then each
    static array and the ids of each epoch's points against its counts; and a population's tables
    by the validator's own rules (table_wrong, tables_wrong). `populations`: the ids of the run's
    populations, whose members' ids an entity's place takes."""
    if not (isinstance(domain, Domain) and isinstance(domain.fields, dict)):
        raise RecordingRefused("a run's domains are Domain carriers of the contract's fields")
    fields = plain(domain.fields, "a domain")
    name, said, epochs = fields.get("domain_id"), fields.get("kind"), fields.get("epochs")
    if not (isinstance(said, str) and said in C.DOMAIN_KINDS):
        raise RecordingRefused(
            f"the domain {name!r} is of the kind {said!r}, which revision 2.0 of the contract does "
            f"not read: a domain is of the kind {', '.join(C.DOMAIN_KINDS)}"
        )
    good = isinstance(name, str) and re.fullmatch(C.ID_PATTERN, name) and isinstance(epochs, list)
    good = good and all(isinstance(e, dict) and isinstance(e.get("epoch_id"), str) for e in epochs)
    if not good:
        raise RecordingRefused(
            f"the domain {name!r} gives an id, a kind of {', '.join(C.DOMAIN_KINDS)} and its "
            "epochs, each with an id"
        )
    unread(fields, said, f"the domain {name!r}")
    kind = V.DOMAINS[said]  # Its kind's class in the validator: its rule and its static arrays.
    if not kind.STATICS and (domain.arrays or any("arrays" in epoch for epoch in epochs)):
        raise RecordingRefused(
            f"the domain {name!r} gives static arrays for its epochs, and a curve's epochs have "
            "none: its material coordinates are its curve track's"
        )
    stray = (set(domain.arrays) | set(domain.ids)) - {epoch["epoch_id"] for epoch in epochs}
    if stray:
        given = "static arrays and ids" if kind.STATICS else "ids"
        raise RecordingRefused(
            f"the domain {name!r} gives {given} for its own epochs only, not "
            f"{sorted(stray, key=str)}"
        )
    required = [role for role, spec in kind.STATICS.items() if spec["required"]]
    written = []
    for epoch in epochs:
        eid, statics = epoch["epoch_id"], domain.arrays.get(epoch["epoch_id"], {})
        if "arrays" in epoch or set(statics) - set(kind.STATICS) or set(required) - set(statics):
            raise RecordingRefused(
                f"the epoch {eid!r} of the {said} {name!r} gives the static arrays "
                f"{sorted(statics)} beside it (Domain.arrays): its kind's are "
                f"{list(kind.STATICS)}, of which {required} are required, and the epoch names "
                "none itself (the recorder names them)"
            )
        pairs = (*C.POPULATION_PAIRS, C.SEAM_PAIR)
        unpaired = [(a, b) for a, b in pairs if (a in statics) != (b in statics)]
        if said == "population" and unpaired:
            raise RecordingRefused(
                f"the epoch {eid!r} of the population {name!r} gives one of "
                f"{' and '.join(f'{a} and {b}' for a, b in unpaired)} without the other: each "
                "column of a table comes with the one it pairs with, or neither"
            )
        if said == "population":
            junction_columns(fields, eid, name, statics)
        roles = {role: f"{name}-{eid}-{role}" for role in kind.STATICS if role in statics}
        written.append({**epoch, "arrays": roles} if roles else epoch)
    if said == "population" and "joins" in fields:
        seams = any(C.SEAM_PAIR[0] in domain.arrays.get(e["epoch_id"], {}) for e in epochs)
        if seams != (C.SEAM_ORIGIN in fields):
            given = "seams and no seam_origin" if seams else "seam_origin and no seam"
            raise RecordingRefused(
                f"the population {name!r} gives {given}: the origin its seams carry is given where"
                " its tables give seams, and there only"
            )
    fields = {**fields, "epochs": written}
    entities, frames, start, end = declared(view, populations)
    if not kind.sound(fields, entities, frames, start, end):
        raise RecordingRefused(
            f"the domain {name!r} needs {kind.PLACED}, and its epochs in time order "
            "inside the run with no gap and no overlap, each with an id of its own, start_s, end_s "
            f"(None: the run's end, the last only) and {kind.wants()}"
        )
    axes = {axis: ELEMENTS[axis] for axis in AXES_OF[said]}
    counted = [
        {**epoch, **{spec["count"]: int(epoch[spec["count"]]) for spec in axes.values()}}
        for epoch in written
    ]
    listed, tables = {}, {}
    for epoch in counted:
        what = f"the epoch {epoch['epoch_id']!r} of the {said} {name!r}"
        listed[epoch["epoch_id"]] = epoch_ids(epoch, domain.ids.get(epoch["epoch_id"]), what, axes)
        for role, values in domain.arrays.get(epoch["epoch_id"], {}).items():
            spec = kind.STATICS[role]
            rows = spec["rows"](epoch) if spec["rows"] else None
            want = [rows] + [len(C.COMPONENT_AXES.get(a, ())) or None for a in spec["axes"][1:]]
            want = [rows, *spec["tail"]] if "tail" in spec else want  # a seam's two places of three
            counts = [f"{e['count']} of {epoch[e['count']]}" for e in axes.values()]
            why = f", from its {' and '.join(counts)}" + (" (None: any)" if None in want else "")
            values = fitted(values, (spec["dtype"],), want, f"the {spec['words']} of {what}", why)
            maps = maps_of(spec["axes"], None, None)
            arrays.add(epoch["arrays"][role], values, list(spec["axes"]), maps)
            if said == "population":
                tables.setdefault(epoch["epoch_id"], {})[role] = values
    if said == "population":
        population_tables(name, counted, tables, end)
    return fields, Epochs(name, tuple(counted), listed, said, tables)


def large_sheet(domains, laid, view):
    """A large sheet's cells and junctions (revision 2.0, step 5) against the populations they
    name, once every domain is laid, as the validator holds them (check_faces, check_joins):
    a population of junctions joins another population of the run, its constant ends are declared
    entities, and every number of its end columns stands in a table of the one it joins; a
    surface's epoch that names a population for its faces names it alone, of an epoch of the run's
    with as many members as it has faces, whose time holds its own, each member alive throughout
    it. Refused, in words, where any is not."""
    declared = {item.get("id") for item in view.get("entities") or [] if isinstance(item, dict)}
    for data in domains:
        name, laid_here = data["domain_id"], laid[data["domain_id"]]
        if data["kind"] == "population" and "joins" in data:
            joined = laid.get(data["joins"]) if isinstance(data["joins"], str) else None
            if joined is None or joined.kind != "population" or data["joins"] == name:
                raise RecordingRefused(
                    f"the population {name!r} joins {data['joins']!r}: a population of junctions "
                    "joins another population of the run"
                )
            for key in (key for key in C.JUNCTION_ENDS.values() if key in data):
                if not isinstance(data[key], str) or data[key] not in declared:
                    raise RecordingRefused(
                        f"the population {name!r} gives {key} {data[key]!r}, which is no declared "
                        "entity: a constant end of its junctions is one declared entity"
                    )
            for eid, columns in laid_here.tables.items():
                for end in (end for end in C.JUNCTION_ENDS if end in columns):
                    stray = [int(n) for n in columns[end] if joined.life(int(n)) is None]
                    if stray:
                        raise RecordingRefused(
                            f"the population {name!r} has in its epoch {eid!r} a junction whose "
                            f"end {end} is {stray[0]}, which is no number of the population "
                            f"{data['joins']!r} it joins"
                        )
        for epoch in data["epochs"] if data["kind"] == "surface" else ():
            if "face_population" in epoch:
                faces_named(name, epoch, laid, view)


def faces_named(name, epoch, laid, view):
    """A surface's epoch that names the population its faces are the members of (face_population),
    against that population, as the validator holds it (check_face_population, check_faces)."""
    what = f"the epoch {epoch['epoch_id']!r} of the surface {name!r}"
    named, keys = epoch["face_population"], C.FACE_POPULATION_KEYS
    form = isinstance(named, dict) and set(named) == set(keys)
    if "face_entity_ids" in epoch or not (form and all(isinstance(named[k], str) for k in keys)):
        raise RecordingRefused(
            f"{what} gives face_population, an object of the id of a population (domain_id) and of "
            "one of its epochs (epoch_id) and nothing more, in place of face_entity_ids"
        )
    population = laid.get(named["domain_id"])
    ours = population is not None and population.kind == "population"
    theirs = [e for e in population.epochs if e["epoch_id"] == named["epoch_id"]] if ours else []
    if not theirs:
        raise RecordingRefused(
            f"{what} names for its faces {named!r}, which is no epoch of a population of the run"
        )
    theirs, end, stop = theirs[0], (view.get("time") or {}).get("end_s"), epoch["end_s"]
    if theirs["member_count"] != epoch["face_count"]:
        raise RecordingRefused(
            f"{what} has {epoch['face_count']} faces, and the epoch it names has "
            f"{theirs['member_count']} members: a face for each"
        )
    inside = theirs["end_s"] is None or (stop is not None and stop <= theirs["end_s"])
    if not (theirs["start_s"] <= epoch["start_s"] and inside):
        raise RecordingRefused(
            f"{what} runs outside the epoch of the population it names: its time lies inside it"
        )
    columns, limit = population.tables[theirs["epoch_id"]], stop if stop is not None else end
    for row, number in enumerate(columns["numbers"]):
        birth, death = V.life_of(columns, row)[:2]
        late = limit is not None and death is not None and death < limit
        if (birth is not None and birth > epoch["start_s"]) or late:
            raise RecordingRefused(
                f"{what} has the member {C.member_id(named['domain_id'], number)!r} for its face "
                f"{row}, which is not alive throughout the epoch"
            )


def junction_columns(fields, eid, name, statics):
    """A large sheet's junctions (revision 2.0, step 5): their columns only in a population that
    joins another, and there each end of its junctions given exactly one way, by its column or by
    one declared entity on the domain (from_entity_id, to_entity_id). Refused, in words, where it
    is not, as the validator refuses it (population.table)."""
    what = f"the epoch {eid!r} of the population {name!r}"
    given = [role for role in C.JUNCTION_COLUMNS if role in statics]
    if "joins" not in fields:
        constants = [key for key in C.JUNCTION_ENDS.values() if key in fields]
        constants += [C.SEAM_ORIGIN] if C.SEAM_ORIGIN in fields else []
        if given or constants:
            raise RecordingRefused(
                f"{what} gives {', '.join(given + constants)}, which only a population of "
                "junctions gives (one that says joins)"
            )
        return
    for end, constant in C.JUNCTION_ENDS.items():
        if (end in statics) == (constant in fields):
            ways = "both by its column and by" if end in statics else "neither by its column nor by"
            raise RecordingRefused(
                f"{what} gives the end {end} of its junctions {ways} {constant}: each end is given "
                "one way"
            )


def population_tables(name, epochs, tables, end):
    """A population's tables held by the validator's own rules, before anything is written: each
    epoch's (table_wrong: its numbers in order and each once, its flags 0 and 1, a birth before its
    death, no member its own parent, each member alive in its epoch) and across the epochs
    (tables_wrong: one life in every table, every member alive in an epoch listed in its table, a
    parent of the population). Refused, with what is wrong, where any is."""
    read = []
    for epoch in epochs:
        given = tables[epoch["epoch_id"]].items()
        # Each column as the validator reads it: a seam's, flat, its two places of three in a row.
        read.append((epoch, {role: values.reshape(-1).tolist() for role, values in given}))
    for epoch, columns in read:
        wrong = V.table_wrong(columns, epoch, end)
        if wrong:
            raise RecordingRefused(
                f"the table of the epoch {epoch['epoch_id']!r} of the population {name!r} is not "
                f"as the contract states it: {wrong}"
            )
    wrong = V.tables_wrong(read, end)
    if wrong:
        said = f"are not as the contract states them: {wrong}"
        raise RecordingRefused(f"the tables of the population {name!r} {said}")


def epoch_ids(epoch, given, what, axes):
    """{axis: ids} of an epoch, for each element axis of its kind (`axes`) whose ids the arrays
    over it list (a curve's points), held to the epoch's count: given beside the epoch for those
    axes, for no other (a surface's epoch lists its own)."""
    given, listed = dict(given or {}), {}
    for axis, spec in axes.items():
        ids, count = given.pop(axis, None), epoch[spec["count"]]
        if "ids" in spec:
            if ids is not None:
                raise RecordingRefused(
                    f"{what} lists the ids of {spec['words']} itself ({spec['ids']}), and they are "
                    "given beside it"
                )
            continue
        if not (isinstance(ids, (list, tuple)) and len(ids) == count):
            raise RecordingRefused(
                f"{what} gives one id for each of its {count} of {spec['words']} "
                f"(Domain.ids[{epoch['epoch_id']!r}][{axis!r}]): the arrays over them list them"
            )
        listed[axis] = list(ids)
    if given:
        raise RecordingRefused(f"{what} gives ids of {sorted(given)}, none its kind's elements")
    return listed


# ------------------------------------------------------------------ fields given by a rule


def field_value(field, place, time, side="at"):
    """The value a field gives at a place of its frame and a time, and how it was got: the engine's
    one evaluation of a rule (the name table's field_value), of a Field carrier as the recorder
    writes it or of a field's declaration as a view gives it. A producer may ask it for its rule's
    value at a body's place, so that what it records as `sampled_from` can be held against the rule
    it states; the recorder itself holds no recorded value to the rule, as no validator does. A
    place may be a NumPy array of three float64 numbers, as a run saves it (never converted)."""
    declared = field_written(field) if isinstance(field, Field) else field
    if isinstance(place, np.ndarray):
        if place.dtype != np.float64 or place.shape != (3,):
            raise ValueError(
                f"the place is {place.dtype} {list(place.shape)}: float64 [3] is asked"
            )
        place = place.tolist()
    return C.field_value(declared, place, time, side)


def field_written(given, arrays=None):
    """One field as its view writes it (revision 2.0, steps 3 and 6): its declaration with its
    epochs in the order given, each with its rule or its grid as given, a grid's present mask
    added to `arrays` where it gives one (and only named where `arrays` is None, as a producer's
    evaluation asks). Refused by name, before anything is written: epochs given among its fields
    (the recorder writes them), an epoch that is not (epoch_id, start_s, end_s), a time that is a
    32-bit number, an epoch with neither or both of a rule and a grid, a rule or a grid of no
    epoch, a grid the validator would refuse (field.grid), a present mask that is not uint8 [z,
    y, x] of the grid's cells holding 0 and 1, and a vector field (field_vector@1, not
    designed). What else a validator would refuse of a field is refused with its view, before
    anything is written (V.field_problems)."""
    if not (isinstance(given, Field) and isinstance(given.fields, dict)):
        raise RecordingRefused("a run's fields are Field carriers of the contract's fields")
    name = given.fields.get("field_id")
    # A grid of none is None; any other that is not a dict is refused, an empty list too (NB3).
    grids = {} if given.grid is None else given.grid
    if not isinstance(grids, dict):
        raise RecordingRefused(f"the field {name!r} gives its grids (Field.grid) by epoch id")
    quantity = given.fields.get("quantity")
    if isinstance(quantity, dict) and "components" in quantity:
        raise RecordingRefused(
            f"the field {name!r} gives components: a vector field is "
            f"{C.FIELD_VECTOR_CAPABILITY}'s, which the contract proposes and has not designed"
        )
    if "epochs" in given.fields:
        raise RecordingRefused(
            f"the field {name!r} gives epochs among its fields: the recorder writes them, from "
            "Field.epochs and Field.rule"
        )
    if not isinstance(given.rule, dict):
        raise RecordingRefused(f"the field {name!r} gives its rules (Field.rule) by epoch id")
    loose = [key for key in CARRIER_PARTS["Field"] if not dict_of(given, key)]
    if loose:
        raise RecordingRefused(f"the field {name!r} gives Field.{loose[0]} not as a dict (NB3)")
    written = []
    for item in given.epochs:
        if not (isinstance(item, (list, tuple)) and len(item) == 3 and isinstance(item[0], str)):
            raise RecordingRefused(
                f"the field {name!r} gives each epoch as (epoch_id, start_s, end_s), not {item!r}"
            )
        epoch_id, start, end = item
        wide = [t for t in (start, end) if isinstance(t, np.floating) and t.dtype != np.float64]
        if wide:
            raise RecordingRefused(
                f"the epoch {epoch_id!r} of the field {name!r} gives a time as a "
                f"{wide[0].dtype} number: a time is 64 bits, and is never converted"
            )
        if (epoch_id in given.rule) == (epoch_id in grids):
            raise RecordingRefused(
                f"the epoch {epoch_id!r} of the field {name!r} gives "
                f"{'both' if epoch_id in grids else 'neither'} of a rule (Field.rule) and a grid "
                "(Field.grid): exactly one"
            )
        written.append({"epoch_id": epoch_id, "start_s": start, "end_s": end})
        if epoch_id in given.rule:
            written[-1]["rule"] = given.rule[epoch_id]
            continue
        grid = plain(grids[epoch_id], f"the grid of the epoch {epoch_id!r} of the field {name!r}")
        problems = V.grid_problems({**grid, "arrays": {}} if isinstance(grid, dict) else grid)
        if problems or "arrays" in grid:
            said = "; ".join(words for _, words in problems)
            said = said or "gives arrays: the recorder names them"
            where = f"the grid of the epoch {epoch_id!r} of the field {name!r}"
            raise RecordingRefused(f"{where} {said}")
        if epoch_id in given.present:
            mask = given.present[epoch_id]
            cells = V.grid_cells(grid)
            if not (isinstance(mask, np.ndarray) and mask.dtype == np.uint8):
                raise RecordingRefused(
                    f"the present mask of the epoch {epoch_id!r} of the field {name!r} is uint8"
                )
            if list(mask.shape) != cells or np.any(mask > 1):
                raise RecordingRefused(
                    f"the present mask of the epoch {epoch_id!r} of the field {name!r} is"
                    f" {list(mask.shape)}: [z, y, x] of the grid's cells, {cells}, of 0 and 1"
                )
            key = f"{name}-present-{epoch_id}"
            if arrays is not None:
                arrays.add(key, mask, list(C.GRID_AXES))
            grid = {**grid, "arrays": {"present": key}}
        written[-1]["grid"] = grid
    named = {epoch["epoch_id"] for epoch in written}
    stray = sorted((set(given.rule) | set(grids) | set(given.present)) - named, key=str)
    if stray:
        said = f"gives rules or grids of no epoch of it: {stray}"
        raise RecordingRefused(f"the field {name!r} {said}")
    # Its samples, their mask and its present masks are of its epochs given on a grid only: one of
    # another epoch, or of none, was passed over in silence (NB3 of the lead's review).
    on_grid = {epoch["epoch_id"] for epoch in written if "grid" in epoch}
    loose = (set(given.values) | set(given.validity) | set(given.present)) - on_grid
    if loose:
        said = "gives samples (Field.values), their mask (Field.validity) or a present mask"
        said += f" (Field.present) of no epoch of it given on a grid: {sorted(loose, key=str)}"
        raise RecordingRefused(f"the field {name!r} {said}")
    return plain({**given.fields, "epochs": written}, f"the field {name!r}")


def field_track_written(given, declared, stream, arrays):
    """The track of kind `field` of a field's epochs given on a grid (revision 2.0, step 6), or
    None where it has none: one entry for each segment of its stream that lies inside an epoch
    given on a grid, its rows of the epoch's values (Field.values: [rows, z, y, x], members last),
    its mask where given, each chunk's least and most over the values read where its mask and the
    grid's present mask are both 1. Refused with words, before anything is written: no stream, or
    a stream the run does not have; a segment that lies across a change of the field's epochs
    (cut the stream there, Stream.boundaries); values that are not float64 or float32, or not of
    the epoch's rows, the grid's cells and the field's members; a mask that is not uint8 of 0 and
    1 of those rows and cells; and a value that is not finite (the arrays' own refusal)."""
    name = given.fields.get("field_id")
    grids = given.grid or {}
    if not grids:
        return None
    if not isinstance(stream, dict):
        raise RecordingRefused(
            f"the field {name!r} is given on a grid and names no stream of the run (stream_id) "
            "for its samples"
        )
    if not (isinstance(given.policy, dict) and isinstance(given.origin, dict)):
        raise RecordingRefused(
            f"the field {name!r} is given on a grid and gives no policy of its samples in time"
            " (Field.policy) or no origin (Field.origin)"
        )
    epochs = [epoch for epoch in declared["epochs"] if "grid" in epoch]
    members = V.listed_members(given.fields.get("quantity"))
    per = len(members) if members else None
    track_id = given.track.get("track_id", f"{name}-samples")
    rows_of = {epoch["epoch_id"]: [] for epoch in epochs}
    for g, (first, last) in enumerate(stream["spans"]):
        support = stream["supports"][g]
        inside = [epoch for epoch in epochs if V.inside_epoch(support, epoch)]
        crosses = [
            epoch
            for epoch in declared["epochs"]
            if not V.inside_epoch(support, epoch)
            and epoch["start_s"] < support["end_s"]
            and (epoch["end_s"] is None or support["start_s"] < epoch["end_s"])
        ]
        if not inside and crosses and any("grid" in epoch for epoch in crosses):
            raise RecordingRefused(
                f"the segment s{g} of the stream {stream['id']!r}, from {support['start_s']!r} to "
                f"{support['end_s']!r}, lies across a change of the epochs of the field {name!r}: "
                "cut the stream at the change (Stream.boundaries)"
            )
        if inside:
            rows_of[inside[0]["epoch_id"]].append((g, first, last))
    entries = []
    for epoch in epochs:
        eid, segments = epoch["epoch_id"], rows_of[epoch["epoch_id"]]
        if not segments:
            continue
        cells = V.grid_cells(epoch["grid"])
        rows = sum(last - first + 1 for _, first, last in segments)
        values = given.values.get(eid)
        want = [rows, *cells, *([per] if per else [])]
        what = f"the values of the epoch {eid!r} of the field {name!r}"
        why = f": its stream's {rows} times in its segments, the grid's cells [z, y, x]"
        why += ", its members" if per else ""
        values = fitted(values, ("float64", "float32"), want, what, why)
        mask = given.validity.get(eid)
        if mask is not None:
            whose = f"the mask of the epoch {eid!r} of {name!r}"
            mask = fitted(mask, ("uint8",), [rows, *cells], whose)
            if np.any(mask > 1):
                raise RecordingRefused(f"{whose} holds other than 0 and 1")
        present = given.present.get(eid)
        at = 0
        for g, first, last in segments:
            count = last - first + 1
            part, own = values[at : at + count], None if mask is None else mask[at : at + count]
            at += count
            keep = None
            if own is not None or present is not None:
                keep = np.ones(part.shape[: 1 + len(cells)], dtype=bool)
                keep &= own.astype(bool) if own is not None else True
                keep &= present.astype(bool)[None] if present is not None else True
            times = stream["times"][first : last + 1]
            segment = f"s{g}"
            axes = ["sample", *C.GRID_AXES, *(["member"] if per else [])]
            named = {"value": arrays.add(
                f"{track_id}-value-{segment}", part, axes, times=times, scale=range_of(part, keep)
            )}
            if own is not None:
                named["validity"] = arrays.add(
                    f"{track_id}-validity-{segment}", own, ["sample", *C.GRID_AXES], times=times
                )
            entry = {"segment_id": segment, "topology_epoch": eid, "arrays": named}
            entries.append({**entry, "interpolation": dict(given.policy)})
    label = given.track.get("label", given.fields.get("label"))
    fields = {"track_id": track_id, "kind": "field", "label": label, "field_id": name}
    fields |= {"entity_ids": [given.fields.get("entity_id")], "stream_id": given.stream_id}
    origin = plain(given.origin, "a field's origin")
    return {**plain(fields, "a field's track"), "origin": origin, "segments": entries}


def exchange_written(given, declared, field_of, stream, arrays, populations=(), laid=None):
    """The track of kind `exchange` an Exchange gives (revision 2.0, step 6): one entry for each
    segment of its stream inside an epoch of its field given on a grid, its rows of the epoch's
    arrays (Exchange.cell, amount and validity), each chunk of its amounts with its least and most
    over the bodies' rows read. Of a population's members (`populations`: the run's populations'
    ids; `laid`: their Epochs by id), each segment lies in an epoch of the population too, which
    its entry names (population_epoch), and its arrays are by the pair (grid epoch, population
    epoch), one place for each of that epoch's members. Refused with words, before anything is
    written: its own fields as a validator holds them (V.exchange_amount_wrong, and a population's
    track's, V.population_track_wrong); a field the run does not give, or one with no epoch given
    on a grid; a segment across a change of the field's epochs, or of its population's; arrays not
    of the epoch's rows, the bodies and one number of slots (the amounts with the field's members
    last), or of the contract's dtypes; a mask that is not 0 and 1, or that reads a member outside
    its life; a segment's first row not masked; a cell that is not a cell of the grid, in any slot
    of any row; and an amount read and not 0 on a cell where the grid's present mask is 0.
    `declared`: the field as the view gives it; `field_of`: the Field handed in (its present
    masks)."""
    fields = given.fields if isinstance(given.fields, dict) else {}
    name = fields.get("track_id")
    population = None
    if "population_id" in fields:
        wrong = V.population_track_wrong(fields, populations)
        if wrong:
            raise RecordingRefused(f"the exchange {name!r} {wrong}")
        population = (laid or {}).get(fields["population_id"])
    wrong = V.exchange_amount_wrong(fields)
    if wrong:
        raise RecordingRefused(f"the exchange {name!r} {wrong}")
    named = fields["field_id"]
    if declared is None or field_of is None:
        said = f"names the field {named!r}, which the run does not give"
        raise RecordingRefused(f"the exchange {name!r} {said}")
    ids = fields.get("entity_ids")
    if population is None and not (isinstance(ids, list) and ids):
        raise RecordingRefused(f"the exchange {name!r} names no bodies (entity_ids)")
    epochs = [epoch for epoch in declared["epochs"] if "grid" in epoch]
    if not epochs:
        raise RecordingRefused(
            f"the exchange {name!r} is with the field {named!r}, which no epoch gives on a grid: a"
            " rule has no cells"
        )
    members = V.listed_members(declared.get("quantity"))
    per = len(members) if members else None
    # Each group of segments, by its grid epoch (and its population's epoch), in time order.
    lying = population.lying(stream, name) if population is not None else None
    rows_of = {}
    for g, (first, last) in enumerate(stream["spans"]):
        support = stream["supports"][g]
        inside = [epoch for epoch in epochs if V.inside_epoch(support, epoch)]
        crosses = [
            epoch for epoch in declared["epochs"]
            if not V.inside_epoch(support, epoch) and epoch["start_s"] < support["end_s"]
            and (epoch["end_s"] is None or support["start_s"] < epoch["end_s"])
        ]
        if not inside and crosses and any("grid" in epoch for epoch in crosses):
            raise RecordingRefused(
                f"the segment s{g} of the stream {stream['id']!r} lies across a change of the"
                f" epochs of the field {named!r}: cut the stream at the change"
                " (Stream.boundaries)"
            )
        if inside and (population is None or lying[g] is not None):
            key = inside[0]["epoch_id"] if population is None else (inside[0]["epoch_id"], lying[g])
            rows_of.setdefault(key, []).append((g, first, last))
    by_id = {epoch["epoch_id"]: epoch for epoch in epochs}
    entries = []
    for key, segments in rows_of.items():
        eid, pid = (key, None) if population is None else key
        epoch = by_id[eid]
        rows = sum(last - first + 1 for _, first, last in segments)
        if pid is None:
            whose, places = f"the exchange {name!r} in the epoch {eid!r}", len(ids)
        else:
            whose = f"the exchange {name!r} in the epochs {eid!r} and {pid!r} (its population's)"
            places = next(e for e in population.epochs if e["epoch_id"] == pid)["member_count"]
        why = f": its stream's {rows} times in its segments, its {places} bodies, its slots"
        given_cell = given.cell.get(key)
        cell = fitted(given_cell, ("uint32",), [rows, places, None], f"the cells of {whose}", why)
        slots = cell.shape[2]
        want = [rows, places, slots, *([per] if per else [])]
        more = ", its field's members" if per else ""
        dtypes, given_amount = ("float64", "float32"), given.amount.get(key)
        amount = fitted(given_amount, dtypes, want, f"the amounts of {whose}", why + more)
        given_mask = given.validity.get(key)
        mask = fitted(given_mask, ("uint8",), [rows, places], f"the mask of {whose}", why)
        if np.any(mask > 1):
            raise RecordingRefused(f"the mask of {whose} holds other than 0 and 1")
        count = math.prod(epoch["grid"]["shape"])
        if np.any(cell >= count):
            raise RecordingRefused(
                f"the cells of {whose} name a cell that is not one of its grid's {count}: every"
                " slot of every row names a cell of the grid, a slot not used too"
            )
        present = field_of.present.get(eid)
        if present is not None:
            read = np.broadcast_to(mask.astype(bool)[:, :, None], cell.shape)
            moved = amount != 0 if per is None else np.any(amount != 0, axis=-1)
            absent = np.asarray(present).reshape(-1)[cell] == 0
            if np.any(read & moved & absent):
                said = "gives an amount read and not 0 on a cell where the grid's present mask is 0"
                raise RecordingRefused(f"{whose} {said}")
        at = 0
        for g, first, last in segments:
            size = last - first + 1
            part = slice(at, at + size)
            at += size
            if np.any(mask[part][0]):
                said = "is not masked: a segment's first row covers no time"
                raise RecordingRefused(f"the first row of the segment s{g} of {whose} {said}")
            times = stream["times"][first : last + 1]
            if pid is not None:
                alive = population.lives(pid, times, g < len(stream["spans"]) - 1)
                if np.any((mask[part] == 1) & (alive == 0)):
                    said = "reads a member outside its life: there is no exchange outside a life"
                    raise RecordingRefused(f"the mask of the segment s{g} of {whose} {said}")
            segment = f"s{g}"
            axes = ["sample", "entity", C.SLOT_AXIS]
            entry_arrays = {
                "cell": arrays.add(f"{name}-cell-{segment}", cell[part], axes, times=times),
                "amount": arrays.add(
                    f"{name}-amount-{segment}", amount[part], [*axes, *(["member"] if per else [])],
                    times=times, scale=range_of(amount[part], mask[part]),
                ),
                "validity": arrays.add(
                    f"{name}-validity-{segment}", mask[part], ["sample", "entity"], times=times
                ),
            }
            interpolation = {"cell": "sample_only", "amount": "sample_only"}
            entry = {"segment_id": segment, "topology_epoch": eid}
            if pid is not None:
                entry["population_epoch"] = pid
            entries.append({**entry, "arrays": entry_arrays, "interpolation": interpolation})
    return {**plain(fields, "an exchange"), "segments": entries}


def lies_on(fields):
    """Where a track's values lie: on its entities ({"axis": "entity"}), or on a domain's
    elements, with the field that says where (``by``): a curve its domain, its material frames and
    a quantity on its points the curve whose points they share (``follows``), and a surface that
    moves and a quantity on its faces or vertices their domain. A quantity that says it lies on
    anything else is refused: revision 2.0 has no other place. A track of a population (revision
    2.0, step 5) lies on the members of each of its entries' epochs, on its entity axis."""
    if "population_id" in fields:
        return {"axis": "entity", "by": "population_id"}
    said = fields.get("association", "entity") if fields.get("kind") == "quantity" else "entity"
    if not (isinstance(said, str) and said in C.QUANTITY_ASSOCIATIONS):
        raise RecordingRefused(
            f"the quantity track {fields.get('track_id')!r} lies on {said!r}, which revision 2.0 "
            "of the contract does not have: a track lies on its entities, a curve's points or a "
            f"surface's faces or vertices (association {' or '.join(C.QUANTITY_ASSOCIATIONS)})"
        )
    axis = V.element_axis(fields)
    if axis == "entity":
        return {"axis": "entity"}
    if fields.get("kind") == "curve" or axis in AXES_OF["surface"]:
        return {"axis": axis, "by": "domain_id"}
    return {"axis": "point", "by": "curve_track_id", "follows": "curve"}


def domain_of(fields, tracks, domains):
    """Where a track on a domain's elements lies (lies_on): its domain_id, or the domain of the
    curve whose points it shares (for its material frames and a quantity on its points), of the
    kind its elements are of. None for a track on its entities."""
    on = lies_on(fields)
    by = on.get("by")
    if by is None:
        return None
    kind, name, named = fields.get("kind"), fields.get("track_id"), fields.get(by)
    if by not in ("domain_id", "population_id"):
        other = tracks.get(named) if isinstance(named, str) else None
        if not (isinstance(other, dict) and other.get("kind") == on["follows"]):
            raise RecordingRefused(
                f"the {kind} track {name!r} lies on the {on['follows']} track {named!r} ({by}), "
                "which the run does not have"
            )
        named = other.get("domain_id")
    epochs = domains.get(named) if isinstance(named, str) else None
    if epochs is None:
        raise RecordingRefused(
            f"the {kind} track {name!r} lies on {ELEMENTS[on['axis']]['words']} in the domain "
            f"{named!r}, which the run does not have"
        )
    if on["axis"] not in AXES_OF[epochs.kind]:
        raise RecordingRefused(
            f"the {kind} track {name!r} lies on {ELEMENTS[on['axis']]['words']}, and its domain "
            f"{named!r} is a {epochs.kind}"
        )
    return epochs


# ------------------------------------------------------------------ tracks


def track_arrays(arrays, track, stream, epochs=None, populations=None):
    """Cut one track's arrays at its stream's segments and add them; returns its entries.
    `stream`: its id, times, the rows and supports of its segments. `epochs`: the domain a track
    on a domain's elements, or the population a track of a population, lies in (``domain_of``),
    else None. `populations`: the run's populations, by id (``Epochs``), whose members' lives mask
    a track's rows (life_masks)."""
    fields = track.fields
    name = fields.get("track_id")
    if "segments" in fields:
        raise RecordingRefused(f"the track {name!r} gives its fields without segments")
    roles, unit_role = roles_of(fields)
    ids = fields.get("entity_ids")
    populated = epochs is not None and epochs.kind == "population"
    named = isinstance(ids, list) and ids and all(isinstance(item, str) for item in ids)
    if not (populated or named):
        raise RecordingRefused(f"the track {name!r} names its entities (entity_ids)")
    statics = ENTRY_STATICS.get(fields["kind"], {})
    given = dict(track.values)
    validity = given.pop("validity", None)
    fixed = {role: given.pop(role) for role in statics if role in given}
    if set(given) != set(roles):
        raise RecordingRefused(
            f"the track {name!r} gives the arrays {sorted(roles)}, not {sorted(given)}"
        )
    at = track.at_boundary
    if at is not None and at not in AT_BOUNDARY:
        raise RecordingRefused(f"at_boundary is one of {', '.join(AT_BOUNDARY)}, or not given")
    spans, times = stream["spans"], stream["times"]
    axis = V.element_axis(fields)
    if epochs is None:  # On its entities: one array over its stream's times, for every segment.
        everything = {"epoch": None, "segments": list(range(len(spans))), "values": given}
        # No array maps an entity axis (revision 2.0, step 4): a place along it is the track's
        # own entity_ids, in order, so the group lists no ids for the maps.
        everything.update(validity=validity, statics=fixed, ids=None, count=len(ids), why="")
        groups = [everything]
    else:
        lying = epochs.lying(stream, name)
        groups = epochs.groups(name, lying, given, validity, fixed, axis)
        mine = {group["epoch"] for group in groups}
        changes = [
            g
            for g in range(len(spans) - 1)
            if lying[g] != lying[g + 1] and {lying[g], lying[g + 1]} & mine
        ]
        if at is None and changes:
            time = float(times[spans[changes[0]][1]])
            raise RecordingRefused(
                f"the {fields['kind']} track {name!r} has values beside a change of epoch of the "
                f"domain {epochs.domain_id!r} at {time!r}, where each side gives its own row: it "
                "states which of them its run saved (at_boundary): 'same', both, each epoch's "
                "own; 'after', the later epoch's first, the earlier epoch's last masked (its "
                "array may end a row short); 'before', the earlier epoch's last, the later "
                "epoch's first masked (its array may begin a row short)"
            )
    at = at or "same"
    entries = []
    for group in groups:
        segments, listed, count = group["segments"], group["ids"], group["count"]
        base = spans[segments[0]][0]
        local = [(spans[g][0] - base, spans[g][1] - base) for g in segments]
        rows = local[-1][1] + 1
        where = "" if group["epoch"] is None else f" in the epoch {group['epoch']!r}"
        ends = {"cut_before": segments[0] > 0, "cut_after": segments[-1] < len(spans) - 1}
        # At a change of epoch (an end of an epoch's segments that is a cut), the masked row may be
        # left out; on entities neither end is a cut.
        short = "end" if at == "after" and ends["cut_after"] else None
        short = "start" if at == "before" and ends["cut_before"] else short
        left = ""
        if short:
            masked = float(times[spans[segments[-1]][1] if short == "end" else base])
            left = f" (or {rows - 1}, without the row at {masked!r} that {at!r} masks)"
        why = group["why"] and f": a row for each of its stream's {rows} times in it{left}"
        why += group["why"]
        own = None if group["validity"] is None else padded(group["validity"], rows, short)
        cuts = {}
        for role, (axes, dtypes) in roles.items():
            # The element axis this group's count (its entities, or its epoch's elements), and
            # another by the validator's own word for its length (axis_length): a component axis
            # its components', a member axis its quantity's members' (None where they are not
            # listed as the contract does: the validator refuses that, after).
            want = [rows] + [count if a == axis else V.axis_length(a, fields, ids) for a in axes]
            what = f"the {role} of the track {name!r}{where}"
            members = V.axis_length(V.MEMBER_AXIS, fields, ids) if V.MEMBER_AXIS in axes else None
            said = f"; its quantity lists {members} members" if members else ""
            values = padded(group["values"][role], rows, short)
            values = fitted(values, dtypes, want, what, why + said)
            fill = np.array([0.0, 0.0, 0.0, 1.0]) if role == unit_role else 0.0
            cuts[role] = segment_rows(values, local, at, own, fill=fill, **ends)
        # A member of a population is masked outside its life, from its population's table: that
        # is mechanical (revision 2.0, step 5). A producer's own mask that gives it a value there is
        # refused.
        population = epochs if populated else None
        lives = life_masks(name, group, spans, times, population, ids, populations)
        for k, life in enumerate(lives):
            first, last = local[k]
            if life is None:
                continue
            # The producer's mask as segment_rows cut it: a row at a cut that at_boundary gives to
            # the segment on the other side is masked here, and gives no value outside a life here
            # (B5 of the lead's review: a member born or retired at a cut was refused falsely).
            # segment_rows gives None where its mask is all 1, as the producer's rows are then.
            cut = next(iter(cuts.values()))[k][1] if own is not None and cuts else None
            given = None if own is None else np.asarray(own)[first : last + 1] == 1
            given = given if cut is None else cut == 1
            if given is not None and np.any(given & (life == 0)):
                raise RecordingRefused(
                    f"the mask of the track {name!r}{where} gives a member of a population a value "
                    f"in {f's{segments[k]}'!r} at a time outside its life, read from its "
                    "population's table: there is no state outside a life"
                )
            for role in cuts:
                rows_of, mask = cuts[role][k]
                both = life if mask is None else mask & life
                cuts[role][k] = (rows_of, None if both.all() else both)
        static = {}
        for role, (dtype, axes) in statics.items():
            if role in group["statics"]:
                want = [count if a == axis else len(C.COMPONENT_AXES[a]) for a in axes]
                what = f"the {role} of the track {name!r}{where}"
                static[role] = (fitted(group["statics"][role], (dtype,), want, what), axes)
        for k, g in enumerate(segments):
            segment, (first, last) = f"s{g}", spans[g]
            named, mask = {}, None
            for role, (axes, _) in roles.items():
                rows_of, mask = cuts[role][k]
                named[role] = arrays.add(
                    f"{name}-{role}-{segment}",
                    rows_of,
                    ["sample", *axes],
                    maps_of(axes, axis, listed),
                    times=times[first : last + 1],
                    scale=range_of(rows_of, mask) if V.gives_range(fields, role) else None,
                )
            if mask is not None:
                named["validity"] = arrays.add(
                    f"{name}-validity-{segment}",
                    mask,
                    ["sample", axis],
                    maps_of((axis,), axis, listed),
                    times=times[first : last + 1],
                )
            for role, (values, axes) in static.items():
                named[role] = arrays.add(
                    f"{name}-{role}-{segment}", values, list(axes), maps_of(axes, axis, listed)
                )
            entry = {"segment_id": segment}
            if group["epoch"] is not None:
                entry["topology_epoch"] = group["epoch"]
            entry.update(arrays=named, interpolation=dict(track.interpolation))
            entries.append(entry)
    return entries


def life_masks(name, group, spans, times, population, ids, populations):
    """The mask of each segment of a group of a track's rows that a population's members' lives
    give (revision 2.0, step 5), [rows, places] of uint8, 1 where the place is alive at the time
    (a segment's last row, where it ends at a cut, on the side before); None for a segment where
    no place is a member. A track of a population (`population`, its Epochs) lives as its entry's
    epoch's table says; a track of entities, where one of them is a member of a population of the
    run (`populations`, by id), as the first epoch in order that lists it says (one life in every
    table: tables_wrong). Every other place is not masked here."""
    out = []
    lives = None
    if population is None:
        found = [
            (k, populations[parts[0]], C.member_number(parts[1]))
            for k, item in enumerate(ids)
            if (parts := C.member_parts(item)) and parts[0] in (populations or {})
        ]
        lives = {k: None if number is None else table.life(number) for k, table, number in found}
        if not lives:
            return [None] * len(group["segments"])
    for g in group["segments"]:
        first, last = spans[g]
        at, left = times[first : last + 1], g < len(spans) - 1
        if population is not None:
            out.append(population.lives(group["epoch"], at, left))
            continue
        alive = np.ones((len(at), len(ids)), dtype=np.uint8)
        for k, life in lives.items():
            if life is None:
                raise RecordingRefused(
                    f"the track {name!r} names {ids[k]!r}, a member that no table of its "
                    "population lists, or whose number is not written the one way"
                )
            birth = -np.inf if life[0] is None else life[0]
            death = np.inf if life[1] is None else life[1]
            alive[:, k] = (birth <= at) & (at < death)
            if left:
                alive[-1, k] = birth < at[-1] <= death
        out.append(alive)
    return out


def capabilities_of(view, tracks, events, arrays, domains, fields=(), populations=None):
    """The capabilities a run needs of its reader, from what it holds (if its view gives none), by
    the validator's and the name table's own entries. A curve's domain needs none of its own: its
    curve track does; a surface's needs its kind's; a field given by a rule, field_rule@1; a
    population populations@1, and lifetimes@1 where its tables (`populations`: Epochs by id) give
    a member born or retired within the run."""
    populations = populations or {}
    needed = {need for track in tracks for need in V.track_needs(track)}
    needed |= {need for item in fields for need in V.field_needs(item)}
    needed |= V.relationship_needs(view)
    needed |= {V.DOMAINS[domain["kind"]].CAPABILITY for domain in domains} - {None}
    # A population of junctions (a large sheet's) needs what a junction's relationships need.
    if any(domain["kind"] == "population" and "joins" in domain for domain in domains):
        needed.add(C.JUNCTIONS_CAPABILITY)
    shapes = V.section(view, "representations")
    needed |= {need for shape in shapes for need in V.shape_needs(shape)}
    needed |= {C.ARRAYS_CAPABILITY} if arrays.items else set()
    needed |= {C.EVENTS_CAPABILITY} if events else set()
    needed |= {C.BODY_MODEL_CAPABILITY} if view.get("body_models") else set()
    lives = [
        entity.get("lifetime") or {}
        for entity in view.get("entities") or []
        if isinstance(entity, dict)
    ]
    if any(life.get("birth_s") is not None or life.get("death_s") is not None for life in lives):
        needed.add(C.LIFETIME_CAPABILITY)
    # A member of a population born or retired within the run (its flag 1 in a table) needs it too.
    tables = [columns for laid in populations.values() for columns in laid.tables.values()]
    flags = [columns[role] for columns in tables for role in ("born", "retired") if role in columns]
    if any(np.any(values == 1) for values in flags):
        needed.add(C.LIFETIME_CAPABILITY)
    return sorted(needed)


def carriers_wrong(run):
    """What is wrong with the carriers of a run's parts, in words, or None: each of its streams a
    Stream, each track a Track or an Exchange, each domain a Domain and each field a Field; and
    each part of one given by epoch id or by role a dict (CARRIER_PARTS), a Field's grid a dict or
    None, and a Domain's static arrays of each epoch a dict. Refused by name before anything is
    laid, where a TypeError or an AttributeError came out of the recorder (NB3 of the lead's
    review, 10 December 2026)."""
    kinds = {"streams": (Stream,), "tracks": (Track, Exchange), "domains": (Domain,)}
    kinds["fields"] = (Field,)
    for part, carriers in kinds.items():
        items = getattr(run, part)
        if not isinstance(items, (list, tuple)):
            return f"gives its {part} as {type(items).__name__}: a tuple of carriers"
        for k, item in enumerate(items):
            if not isinstance(item, carriers):
                named = " or ".join(carrier.__name__ for carrier in carriers)
                return f"gives {part}[{k}] as {type(item).__name__}, not a {named}"
            kind = type(item).__name__
            loose = [key for key in CARRIER_PARTS.get(kind, ()) if not dict_of(item, key)]
            if kind == "Field" and not (item.grid is None or isinstance(item.grid, dict)):
                loose.append("grid")
            if kind == "Domain" and not loose:
                statics = item.arrays.items()
                loose = [f"arrays[{eid!r}]" for eid, got in statics if not isinstance(got, dict)]
            if loose:
                said = f"{kind}.{loose[0]} of {part}[{k}]"
                return f"gives {said} not as a dict (by epoch id or by role)"
    return None


# The parts of a carrier given by epoch id or by role: each a dict (carriers_wrong, NB3).
CARRIER_PARTS = {
    "Track": ("values",), "Domain": ("arrays", "ids"), "Exchange": ("cell", "amount", "validity"),
    "Field": ("rule", "values", "validity", "present", "track"),
}


def dict_of(carrier, key):
    return isinstance(getattr(carrier, key), dict)


def run_files(run):
    """{path in the run's folder: bytes} of one run's documents, its arrays to write, and the
    capabilities it requires."""
    if not (isinstance(run.run_id, str) and re.fullmatch(C.ID_PATTERN, run.run_id)):
        raise RecordingRefused(f"the run id {run.run_id!r} is not an id of the contract")
    wrong = carriers_wrong(run)
    if wrong:
        raise RecordingRefused(f"the run {run.run_id!r} {wrong}")
    view = dict(run.view)
    stray = set(view) - (set(VIEW_SECTIONS) - set(RECORDED)) - set(VIEW_OPTIONAL) - set(VIEW_READ)
    if stray:
        raise RecordingRefused(
            f"the view of {run.run_id!r} gives {sorted(stray)}: the recorder writes them, or the "
            "contract has no such section"
        )
    for e, entity in enumerate(V.section(view, "entities")):
        if isinstance(entity, dict) and "taxon" in entity:
            check_taxon(entity["taxon"], f"entities[{e}].taxon")
    # A body model's taxon too (revision 2.0, step 8): an exact int, as the lead ruled (D487).
    models = view.get("body_models")
    for m, model in enumerate(models if isinstance(models, list) else []):
        if isinstance(model, dict) and "taxon" in model:
            check_taxon(model["taxon"], f"body_models[{m}].taxon")
    arrays, domains, laid = Arrays(), [], {}
    # The run's populations (revision 2.0, step 5), whose members' ids an entity's place takes.
    given = [domain.fields for domain in run.domains if isinstance(domain, Domain)]
    populations = {
        fields["domain_id"]
        for fields in given
        if isinstance(fields, dict)
        and fields.get("kind") == "population"
        and isinstance(fields.get("domain_id"), str)
    }
    for domain in run.domains:
        data, epochs = domain_written(domain, view, arrays, populations)
        if epochs.domain_id in laid:
            raise RecordingRefused(f"the domain {epochs.domain_id!r} is given twice")
        domains.append(data)
        laid[epochs.domain_id] = epochs
    large_sheet(domains, laid, view)
    fields = [field_written(item, arrays) for item in run.fields]
    streams, of_stream = [], {}
    for stream in run.streams:
        if stream.stream_id in of_stream:
            raise RecordingRefused(f"the stream {stream.stream_id!r} is given twice")
        times = stream_times(stream.times, f"the stream {stream.stream_id!r}")
        spans = cut(times, stream.boundaries)
        segments = []
        for g, (first, last) in enumerate(spans):
            final = g == len(spans) - 1
            rows = times[first : last + 1]
            segment = {
                "segment_id": f"s{g}",
                "support": {
                    "start_s": float(rows[0]),
                    "end_s": float(rows[-1]),
                    "end_inclusive": final,
                },
                "time": arrays.add(f"{stream.stream_id}-time-s{g}", rows, ["sample"], times=rows),
            }
            if not final:
                segment["terminal_sample_role"] = "left_limit"
            segments.append(segment)
        streams.append({"stream_id": stream.stream_id, "label": stream.label, "segments": segments})
        supports = [segment["support"] for segment in segments]
        of_stream[stream.stream_id] = {
            "id": stream.stream_id,
            "times": times,
            "spans": spans,
            "supports": supports,
        }
    fields_of = {
        track.fields["track_id"]: track.fields
        for track in run.tracks
        if isinstance(track.fields, dict) and isinstance(track.fields.get("track_id"), str)
    }
    tracks = []
    laid_populations = {key: epochs for key, epochs in laid.items() if epochs.kind == "population"}
    exchanges = []
    for track in run.tracks:
        stream_id = track.fields.get("stream_id") if isinstance(track.fields, dict) else None
        if not isinstance(stream_id, str) or stream_id not in of_stream:
            raise RecordingRefused(f"the track {track.fields!r:.80} is on no stream of the run")
        if isinstance(track, Exchange):
            exchanges.append((track, of_stream[stream_id]))  # written once the fields are (below)
            continue
        # A track of a population is held as the validator holds one before its arrays are laid
        # (population_track_wrong); a summary over one with the view (population_problems).
        if "population_id" in track.fields:
            wrong = V.population_track_wrong(track.fields, populations)
            if wrong:
                raise RecordingRefused(f"the track {track.fields.get('track_id')!r} {wrong}")
        epochs = domain_of(track.fields, fields_of, laid)
        entries = track_arrays(arrays, track, of_stream[stream_id], epochs, laid_populations)
        tracks.append({**plain(track.fields, "a track"), "segments": entries})
    # Each field's samples on a grid (revision 2.0, step 6): one track of kind field.
    for item, declared in zip(run.fields, fields, strict=True):
        stream = of_stream.get(item.stream_id) if isinstance(item.stream_id, str) else None
        if item.grid and stream is None:
            named = item.fields.get("field_id")
            raise RecordingRefused(
                f"the field {named!r} is given on a grid and its samples are on the stream "
                f"{item.stream_id!r}, which the run does not have"
            )
        written_track = field_track_written(item, declared, stream, arrays)
        if written_track is not None:
            tracks.append(written_track)
    # Each exchange between bodies and a field given on a grid (revision 2.0, step 6).
    given_fields = {
        item.fields.get("field_id"): (item, declared)
        for item, declared in zip(run.fields, fields, strict=True)
    }
    for exchange, stream in exchanges:
        named = exchange.fields.get("field_id") if isinstance(exchange.fields, dict) else None
        field_of, declared = given_fields.get(named, (None, None))
        held = (populations, laid_populations)
        tracks.append(exchange_written(exchange, declared, field_of, stream, arrays, *held))
    events = plain(list(run.events), "the events")
    recorded = {
        "domains": domains,
        "fields": fields,
        "streams": streams,
        "tracks": tracks,
        "events": "events.json" if events else [],
    }
    written = {
        "format": C.VIEW_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "run_id": run.run_id,
    }
    for key in VIEW_SECTIONS:
        if key in recorded:
            written[key] = recorded[key]
        elif key == "provenance":
            written[key] = {**view.get("provenance", {}), "reference": "evidence.json"}
        elif key in view:
            written[key] = view[key]
        elif key == "required_capabilities":
            held = (view, tracks, events, arrays, domains, fields, laid_populations)
            written[key] = capabilities_of(*held)
        elif key == "optional_capabilities":
            written[key] = []  # Nothing optional unless it is said.
    written.update({key: view[key] for key in VIEW_OPTIONAL if key in view})
    for key in VIEW_READ:
        if key in view:
            written[key] = plain(view[key], "a view's body models")
    # The fields, and each quantity sampled from one, held as a validator holds them, before
    # anything is written.
    problems = V.field_problems(written)
    if problems:
        said = "; ".join(item["says"] for item in problems[:5])
        more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise RecordingRefused(f"the fields of {run.run_id!r} are not sound: {said}{more}")
    # The body models (revision 2.0, step 8), held as a validator holds them against the view and
    # the capabilities worked out, before anything is written.
    problems = V.body_model_problems(written, written.get("required_capabilities"))
    if problems:
        said = "; ".join(item["says"] for item in problems[:5])
        more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise RecordingRefused(f"the body models of {run.run_id!r} are not sound: {said}{more}")
    # A population's shapes and the ids of its members, held as a validator holds them, before
    # anything is written (revision 2.0, step 5).
    problems = V.population_problems(written)
    if problems:
        said = "; ".join(item["says"] for item in problems[:5])
        more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise RecordingRefused(f"the population of {run.run_id!r} is not sound: {said}{more}")
    files = {"view.json": document(written)}
    if events:
        files["events.json"] = document({"run_id": run.run_id, "events": events})
    return files, arrays, written["required_capabilities"]


# ------------------------------------------------------------------ the package


def presentation_document(given, manifest, seen):
    """The document of hints (revision 2.0, step 7; PRESENTATION.md, "What a producer would
    write"): the producer's says, opening, charts and camera presets, with the format and the
    version the recorder writes. Refused (RecordingRefused) where a validator would drop it
    (C.presentation_held: its form, its ids in the manifest, a preset's tests, a chart's form, a
    hinted time against its run), and where it asks what the runs cannot give
    (C.presentation_left: an id no run declares, what is wrong against a run that records it, a kind
    of chart that is no word of the table; of the four additions to an opening, a word of drawn
    that is not one of the three and a way a field cannot take): the recorder has every run before
    it, and fails closed (answer 19)."""
    if not isinstance(given, dict):
        raise RecordingRefused(
            "the presentation is a dictionary of says, opening, charts and camera_presets"
        )
    taken = sorted(set(given) & {"format", "schema_version"})
    if taken:
        raise RecordingRefused(f"the presentation gives {taken}: the recorder's")
    head = {"format": C.PRESENTATION_FORMAT, "schema_version": C.SCHEMA_VERSION}
    hints = head | plain(given, "the presentation")
    views = {run_id: item["view"] for run_id, item in seen.items()}
    wrong = C.presentation_held(hints, manifest, manifest["runs"], [], views.get)
    if wrong:
        raise RecordingRefused(f"the presentation is not sound: {wrong}")
    left = C.presentation_left(hints, views)
    if left:
        said = "; ".join(left[:5])
        more = f"; and {len(left) - 5} more" if len(left) > 5 else ""
        raise RecordingRefused(f"the presentation asks what its runs cannot give: {said}{more}")
    return hints


def write(
    directory,
    *,
    experiment,
    subjects,
    runs,
    provenance,
    created_utc,
    licence,
    visibility,
    source=None,
    example=None,
    required_capabilities=None,
    optional_capabilities=(),
    parameters=(),
    comparisons=(),
    presentation=None,
):
    """Write a source package of `runs` at `directory`, which must not exist, and return the
    validator's report of it. `visibility` (public or private), like `licence` and `created_utc`,
    has no default: it is always said, so that a private run is never published by leaving it
    out. `source`: ``engine_source()`` for a run of the engine (None: a checkout, said in words),
    or ``producer_source(...)`` for a producer that ran no Cells engine. `example`:
    ``{says, made_by}`` for invented numbers only. The experiment's required capabilities are,
    where none are given, those every run requires. `parameters`: the parameters its runs may
    give, each ``{parameter_id, label, unit}`` (a unit of ``"1"`` where a value is words, or true
    or false); `comparisons`: how its runs' cases relate, each the contract's own dictionary
    (visualizer/docs/spatial_replay_v2/COMPARISONS.md). Both are written as given, empty where
    there are none; the recorder works nothing out, and refuses what a validator would refuse of
    them before anything is written. `presentation`: how the package is best first shown, a
    dictionary of ``says``, ``opening``, ``charts`` and ``camera_presets`` (revision 2.0, step 7;
    visualizer/docs/spatial_replay_v2/PRESENTATION.md), written as ``presentation.json`` with its
    format and version and named in the manifest; refused, before anything is written, where a
    validator would drop it and where it asks what the runs cannot give (presentation_document)."""
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise RecordingRefused(f"{directory.name} is there already: nothing is written over")
    building = directory.parent / f".{directory.name}.recording"
    if building.exists() or building.is_symlink():
        raise RecordingRefused(f"{building.name} is there: another recording's, left as it is")
    if not runs:
        raise RecordingRefused("a package holds at least one run")
    if isinstance(subjects, (list, tuple)):
        for k, item in enumerate(subjects):
            if isinstance(item, dict) and "taxon" in item:
                check_taxon(item["taxon"], f"subjects[{k}].taxon")
    statement = source_statement(source)
    for name, given in (("parameters", parameters), ("comparisons", comparisons)):
        if not isinstance(given, (list, tuple)):
            raise RecordingRefused(f"the package's {name} are a list, empty where there are none")
    folders, entries, needs, seen = {}, [], [], {}
    for run in runs:
        files, arrays, needed = run_files(run)
        if run.run_id in folders:
            raise RecordingRefused(f"the run id {run.run_id!r} is used twice")
        evidence = {"run_id": run.run_id, "recorder": RECORDER, "source": statement}
        taken = sorted(set(evidence) & set(run.evidence))
        if taken:
            raise RecordingRefused(f"the evidence of {run.run_id!r} gives {taken}: the recorder's")
        evidence.update(plain(run.evidence, "the evidence"))
        files["evidence.json"] = document(evidence)
        # The run's detail against the package's parameters and the run's own (revision 2.0, step
        # 8): a physical approximation's pieces, its numbers as it ran and what it reads and sets.
        held = {"parameters": list(parameters)}
        held |= {"example": example} if example is not None else {}
        given = {"parameters": {} if run.parameters is None else run.parameters}
        problems = V.detail_problems(json.loads(files["view.json"]), held, given)
        if problems:
            said = "; ".join(item["says"] for item in problems[:5])
            more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
            raise RecordingRefused(f"the detail of {run.run_id!r} is not sound: {said}{more}")
        folders[run.run_id] = (files, arrays)
        needs.append(set(needed))
        # What a comparison is held to across runs: the run's view and its events, as written.
        events = json.loads(files["events.json"])["events"] if "events.json" in files else []
        seen[run.run_id] = {"view": json.loads(files["view.json"]), "events": events}
        entry = {"run_id": run.run_id, "case_id": run.case_id}
        if run.replicate is not None:
            entry["replicate"] = run.replicate
        entry |= {
            "label": run.label,
            "view": f"runs/{run.run_id}/view.json",
            "source_arrays": f"runs/{run.run_id}/source_arrays.json",
            "parameters": {} if run.parameters is None else run.parameters,
        }
        entries.append(plain(entry, f"the entry of {run.run_id!r}"))
    if required_capabilities is None:
        required_capabilities = sorted(set.intersection(*needs))
    manifest = {
        "format": C.PACKAGE_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "level": LEVEL,
        "experiment": experiment,
        **({"example": example} if example is not None else {}),
        "subjects": subjects,
        "parameters": plain(list(parameters), "the parameters"),
        "runs": entries,
        "comparisons": plain(list(comparisons), "the comparisons"),
        "provenance": {**provenance, "recorder": RECORDER, "source": statement},
        "visibility": visibility,
        "licence": licence,
        "required_capabilities": list(required_capabilities),
        "optional_capabilities": list(optional_capabilities),
        "created_utc": created_utc,
    }
    # The parameters and the comparisons, held as a validator holds them, before anything is
    # written.
    problems = V.comparison_problems(manifest, seen)
    if problems:
        said = "; ".join(item["says"] for item in problems[:5])
        more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise RecordingRefused(
            f"the package's parameters or comparisons are not sound: {said}{more}"
        )
    # Revision 2.0, step 7: the document of hints, held as a validator holds it and against every
    # run, before anything is written.
    hints = None
    if presentation is not None:
        hints = presentation_document(presentation, manifest, seen)
        manifest["presentation"] = {"file": C.PRESENTATION_FILE}
    raw_manifest = document(manifest)
    made = []  # The folders above the destination made for it, removed again on a failure.
    try:
        for folder in reversed(directory.parents):
            if not folder.exists():
                folder.mkdir()
                made.append(folder)
        building.mkdir()
        for run_id, (files, arrays) in folders.items():
            folder = building / "runs" / run_id
            digests = arrays.write(folder)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "source_arrays.json").write_bytes(document(arrays.index(run_id, digests)))
            for name, raw in files.items():
                (folder / name).write_bytes(raw)
        (building / C.MANIFEST_FILE).write_bytes(raw_manifest)
        if hints is not None:
            (building / C.PRESENTATION_FILE).write_bytes(document(hints))
        report = V.check(building)
        # A document of hints the validator drops is a note to a reader; the recorder fails closed.
        dropped = [note for note in report["notes"] if note["code"] == "presentation.dropped"]
        problems = list(report["problems"]) + dropped
        if report.get("level") != LEVEL and not problems:
            problems.append(
                {"code": "manifest.level", "says": "the package is not at level source"}
            )
        if problems:
            raise PackageInvalid(problems)
        building.rename(directory)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        for folder in reversed(made):
            try:
                folder.rmdir()
            except OSError:
                pass
        raise
    return {**report, "folder": directory.name}
