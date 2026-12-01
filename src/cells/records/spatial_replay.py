"""Spatial replay source packages (``cells.experiment_package@2``, level ``source``) of runs.

The recorder of the spatial replay contract, v2 (visualizer/docs/spatial_replay_v2/SPECIFICATION.md,
sections 3.2, 5, 9, 11 and 17). A producer hands it a finished run's arrays, on the host, with the
contract's own declarations as plain dictionaries: entities, frames, shapes, the fields of each
track without its segments, events, the three declarations of detail and the words of provenance.
It adds only what is mechanical, and refuses to finalize a package the contract's validator
(``cells.records.spatial_replay_validate``) refuses. One vocabulary: the contract's own JSON; the
classes below carry arrays beside it and mirror nothing of it.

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
of the two the saved row is (``at_boundary``):
- ``same``, a track continuous there: the saved value in both rows, unmasked;
- ``after``: the saved row is the later segment's first; the earlier segment's last row, its limit
  from the left, is masked and never filled in (it stores 0);
- ``before``, the mirror: the later segment's first row is masked.
A masked row of an array whose rows the contract holds to unit norm even where masked (a pose's
orientation) stores the identity quaternion instead of 0. A mask is written only for a segment
that needs one, and a producer's own mask over the stream's rows (``validity``) is cut with it.

**Files** (sections 5.2, 5.5 and 11), for each run: ``runs/<run_id>/view.json``,
``source_arrays.json``, ``evidence.json``, ``events.json`` where there are events, and one raw
data file, ``data/arrays.bin``: every array little-endian in C order, each at an 8-byte boundary,
located by ``{kind: "raw", resource, byte_offset, byte_length}``, with the file's length and SHA-256
in the index's ``resources``. Axes and index maps come from the validator's own table of track kinds
(``TRACKS[kind]["arrays"]``), the entity axis mapped to the track's ``entity_ids``. The manifest,
``experiment_package.json``, is written for one run or several. Documents are canonical JSON (the
contract's ``json_bytes``) and ``created_utc`` is the caller's, so the same input gives the same
bytes. Tracks on a curve's points are not written yet: no producer needs them.

**Provenance** (section 14). A run of the engine names its frozen snapshot by identity
(``engine_source``: ``git_revision``, ``clean``, ``patch_sha256``, ``snapshot_manifest_sha256``,
``snapshot_name``), never by its path; from a checkout the package says in words that no frozen
snapshot was used. The evidence document is the recorder's: identities only, no path, no argv.

**Finalization.** The package is built beside its destination (``.<name>.recording``), checked
there by the validator, and moved into place only where it passes. On any failure what was written
is removed, with any folder above the destination made for it, and nothing that was there before
is touched: ``RecordingRefused`` before anything is written, ``PackageInvalid`` (with the
validator's problems) after.

Usage: ``write(directory, experiment={...}, subjects=[...], runs=[Run(...)], provenance={...},
created_utc="2026-12-01T00:00:00Z", licence="MIT", source=engine_source())``.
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

RECORDER = {"module": "cells.records.spatial_replay", "version": "0.1.0"}
LEVEL = "source"
DATA_FILE = "data/arrays.bin"
AT_BOUNDARY = ("same", "after", "before")
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
NO_SNAPSHOT = (
    "Made from a checkout, not from a frozen snapshot: the engine's source is not named by a "
    "snapshot's identity, and the run is for development only."
)
# The view's sections a producer gives; the recorder writes format, run_id, streams, tracks and
# events itself, and the provenance's reference to the evidence.
VIEW_SECTIONS = (
    "time",
    "completion",
    "coordinates",
    "frames",
    "entities",
    "relationships",
    "representations",
    "domains",
    "provenance",
    "unavailable",
    "required_capabilities",
    "optional_capabilities",
    "detail",
)
VIEW_OPTIONAL = ("laws", "constants", "unstated")  # Shown by a reader, drawn from by none.
SNAPSHOT_KEYS = (
    "git_revision",
    "clean",
    "patch_sha256",
    "snapshot_manifest_sha256",
    "snapshot_name",
)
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
    """A track: the contract's fields without ``segments`` (``fields``), its arrays over its
    stream's times by role (``values``, e.g. ``{"value": [T, entity]}``, and optionally the
    producer's own ``validity`` mask [T, entity] of 0 and 1), the interpolation of every segment,
    and which row a cut's saved value is (``at_boundary``)."""

    fields: dict
    values: dict
    interpolation: dict
    at_boundary: str = "same"


@dataclass(frozen=True)
class Run:
    """One run: its entry's words, the view's own sections (``view``, without streams, tracks and
    events), its streams and tracks, its events (the contract's dictionaries) and the producer's
    identities for its evidence (``evidence``; no path)."""

    run_id: str
    case_id: str
    label: str
    view: dict
    streams: tuple
    tracks: tuple
    events: tuple = ()
    evidence: dict = field(default_factory=dict)
    parameters: dict | None = None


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


def segment_rows(values, spans, at_boundary="same", validity=None, *, fill=0.0):
    """[(rows, mask)] for each segment (first, last) of `spans`: the rows of `values` ([T, ...])
    in that segment, and its mask ([rows, element], uint8) or None where it needs none. A cut's
    saved row is placed by `at_boundary` (the module docstring); a masked cut row stores `fill`.
    `validity`, the producer's own mask over the stream's rows ([T, element], 0 or 1), is cut
    with the values."""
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
        if at_boundary == "after" and g < len(spans) - 1:
            mask[-1], rows[-1] = 0, fill
        if at_boundary == "before" and g > 0:
            mask[0], rows[0] = 0, fill
        out.append((rows, None if mask.all() else mask))
    return out


# ------------------------------------------------------------------ the snapshot's identity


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


def source_statement(identity):
    """What a package says of the engine's source: the snapshot's identity, or the words that no
    frozen snapshot was used."""
    identity = source_identity(identity)
    if identity is None:
        return {"frozen_snapshot": False, "says": NO_SNAPSHOT}
    return {"frozen_snapshot": True, **identity}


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


def document(data):
    return C.json_bytes(plain(data))


class Arrays:
    """The arrays of one run, laid out in one raw data file: each little-endian, in C order, at an
    8-byte boundary."""

    def __init__(self):
        self.items, self.size = [], 0

    def add(self, array_id, values, axes, index_maps=None, *, times=None):
        if not (isinstance(array_id, str) and re.fullmatch(C.ID_PATTERN, array_id)):
            raise RecordingRefused(f"the array id {array_id!r} is not an id of the contract")
        if any(item[0] == array_id for item in self.items):
            raise RecordingRefused(f"the array id {array_id!r} is used twice")
        name = values.dtype.name
        if name not in NUMPY_DTYPES:
            raise RecordingRefused(f"the array {array_id!r} is {name}, which the contract has not")
        data = np.ascontiguousarray(values, dtype=NUMPY_DTYPES[name])  # Little-endian, same values.
        self.size += -self.size % C.RESOURCE_ALIGN
        chunk = {
            "source": {
                "kind": "raw",
                "resource": DATA_FILE,
                "byte_offset": self.size,
                "byte_length": data.nbytes,
            },
            "row_start": 0,
            "row_count": int(data.shape[0]),
        }
        if times is not None:
            chunk["time_min_s"], chunk["time_max_s"] = float(times[0]), float(times[-1])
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
        self.items.append((array_id, data, descriptor, self.size))
        self.size += data.nbytes
        return array_id

    def index(self, run_id, sha256):
        resources = {DATA_FILE: {"byte_length": self.size, "sha256": sha256}} if self.items else {}
        return {
            "format": C.SOURCE_ARRAYS_FORMAT,
            "schema_version": C.SCHEMA_VERSION,
            "run_id": run_id,
            "arrays": {array_id: descriptor for array_id, _, descriptor, _ in self.items},
            "resources": resources,
        }

    def write(self, path):
        """Write the data file (none for a run with no array); returns its SHA-256."""
        if not self.items:
            return None
        digest, written = hashlib.sha256(), 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            for _, data, _, offset in self.items:
                pad = bytes(offset - written)
                raw = data.tobytes(order="C")
                for part in (pad, raw):
                    stream.write(part)
                    digest.update(part)
                written = offset + len(raw)
        return digest.hexdigest()


def roles_of(fields):
    """The track's roles from the validator's table: {role: (axes after sample, dtypes)}, the
    unit-norm role exempt from no mask (or None)."""
    kind = fields.get("kind")
    if kind not in V.TRACKS:
        raise RecordingRefused(
            f"the track {fields.get('track_id')!r} is of no kind the contract reads"
        )
    roles, _ = V.TRACKS[kind]["arrays"](fields)
    if V.element_axis(fields) != "entity":
        raise RecordingRefused(
            f"the {kind} track {fields.get('track_id')!r} lies on "
            f"{V.elements_words(V.element_axis(fields))}, which is not written yet"
        )
    unit = V.TRACKS[kind].get("unit")
    return roles, unit[0] if unit and not unit[1] else None


def track_arrays(arrays, track, spans, times):
    """Cut one track's arrays at its stream's segments and add them; returns its segment entries."""
    fields = track.fields
    name = fields.get("track_id")
    if "segments" in fields:
        raise RecordingRefused(f"the track {name!r} gives its fields without segments")
    roles, unit_role = roles_of(fields)
    ids = fields.get("entity_ids")
    if not (isinstance(ids, list) and ids and all(isinstance(item, str) for item in ids)):
        raise RecordingRefused(f"the track {name!r} names its entities (entity_ids)")
    given = dict(track.values)
    validity = given.pop("validity", None)
    if set(given) != set(roles):
        raise RecordingRefused(
            f"the track {name!r} gives the arrays {sorted(roles)}, not {sorted(given)}"
        )
    cuts = {}
    for role, (axes, dtypes) in roles.items():
        values = np.asarray(given[role])
        want = [len(times)] + [
            len(ids) if axis == "entity" else len(C.COMPONENT_AXES[axis]) for axis in axes
        ]
        if list(values.shape) != want or values.dtype.name not in dtypes:
            raise RecordingRefused(
                f"the {role} of the track {name!r} is {values.dtype.name} {list(values.shape)}; "
                f"it is {' or '.join(dtypes)} {want}, never converted"
            )
        fill = 0.0
        if role == unit_role:
            fill = np.array([0.0, 0.0, 0.0, 1.0])
        cuts[role] = segment_rows(values, spans, track.at_boundary, validity, fill=fill)
    entries = []
    for g, (first, last) in enumerate(spans):
        segment = f"s{g}"
        named, mask = {}, None
        for role, (axes, _) in roles.items():
            rows, mask = cuts[role][g]
            maps = {"entity": list(ids)}
            maps.update(
                {axis: list(C.COMPONENT_AXES[axis]) for axis in axes if axis in C.COMPONENT_AXES}
            )
            named[role] = arrays.add(
                f"{name}-{role}-{segment}",
                rows,
                ["sample", *axes],
                maps,
                times=times[first : last + 1],
            )
        if mask is not None:
            named["validity"] = arrays.add(
                f"{name}-validity-{segment}",
                mask,
                ["sample", "entity"],
                {"entity": list(ids)},
                times=times[first : last + 1],
            )
        entries.append(
            {"segment_id": segment, "arrays": named, "interpolation": dict(track.interpolation)}
        )
    return entries


def capabilities_of(view, tracks, events):
    """The capabilities a run needs of its reader, from what it holds (if its view gives none)."""
    needed = {V.capability_of(track) for track in tracks}
    needed |= {"raw_binary@1"} if tracks else set()
    needed |= {"events@1"} if events else set()
    lives = [
        entity.get("lifetime") or {}
        for entity in view.get("entities") or []
        if isinstance(entity, dict)
    ]
    if any(life.get("birth_s") is not None or life.get("death_s") is not None for life in lives):
        needed.add(C.LIFETIME_CAPABILITY)
    return sorted(needed)


def run_files(run):
    """{path in the run's folder: bytes} of one run's documents, and its arrays to write."""
    if not (isinstance(run.run_id, str) and re.fullmatch(C.ID_PATTERN, run.run_id)):
        raise RecordingRefused(f"the run id {run.run_id!r} is not an id of the contract")
    view = dict(run.view)
    stray = set(view) - set(VIEW_SECTIONS) - set(VIEW_OPTIONAL)
    if stray:
        raise RecordingRefused(
            f"the view of {run.run_id!r} gives {sorted(stray)}: the recorder writes them, or the "
            "contract has no such section"
        )
    arrays, streams, spans_of, times_of = Arrays(), [], {}, {}
    for stream in run.streams:
        if stream.stream_id in spans_of:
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
        spans_of[stream.stream_id], times_of[stream.stream_id] = spans, times
    tracks = []
    for track in run.tracks:
        stream_id = track.fields.get("stream_id") if isinstance(track.fields, dict) else None
        if stream_id not in spans_of:
            raise RecordingRefused(f"the track {track.fields!r:.80} is on no stream of the run")
        entries = track_arrays(arrays, track, spans_of[stream_id], times_of[stream_id])
        tracks.append({**plain(track.fields, "a track"), "segments": entries})
    events = plain(list(run.events), "the events")
    written = {
        "format": C.VIEW_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "run_id": run.run_id,
    }
    for key in VIEW_SECTIONS:
        if key == "provenance":
            written["streams"], written["tracks"] = streams, tracks
            written["events"] = "events.json" if events else []
            written["provenance"] = {**view.get("provenance", {}), "reference": "evidence.json"}
        elif key == "required_capabilities" and key not in view:
            written[key] = capabilities_of(view, tracks, events)
        elif key in ("domains", "optional_capabilities") and key not in view:
            written[key] = []  # No curve is written yet, and nothing optional unless it is said.
        elif key in view:
            written[key] = view[key]
    written.update({key: view[key] for key in VIEW_OPTIONAL if key in view})
    files = {"view.json": document(written)}
    if events:
        files["events.json"] = document({"run_id": run.run_id, "events": events})
    return files, arrays, written["required_capabilities"]


# ------------------------------------------------------------------ the package


def write(
    directory,
    *,
    experiment,
    subjects,
    runs,
    provenance,
    created_utc,
    licence,
    visibility="public",
    source=None,
    example=None,
    required_capabilities=None,
    optional_capabilities=(),
):
    """Write a source package of `runs` at `directory`, which must not exist, and return the
    validator's report of it. `source`: ``engine_source()`` for a run of the engine (None: a
    checkout, said in words). `example`: ``{says, made_by}`` for invented numbers only. The
    experiment's required capabilities are, where none are given, those every run requires."""
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise RecordingRefused(f"{directory.name} is there already: nothing is written over")
    building = directory.parent / f".{directory.name}.recording"
    if building.exists() or building.is_symlink():
        raise RecordingRefused(f"{building.name} is there: another recording's, left as it is")
    if not runs:
        raise RecordingRefused("a package holds at least one run")
    statement = source_statement(source)
    folders, entries, needs = {}, [], []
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
        folders[run.run_id] = (files, arrays)
        needs.append(set(needed))
        entry = {
            "run_id": run.run_id,
            "case_id": run.case_id,
            "label": run.label,
            "view": f"runs/{run.run_id}/view.json",
            "source_arrays": f"runs/{run.run_id}/source_arrays.json",
        }
        if run.parameters is not None:
            entry["parameters"] = run.parameters
        entries.append(entry)
    if required_capabilities is None:
        required_capabilities = sorted(set.intersection(*needs))
    manifest = {
        "format": C.PACKAGE_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "level": LEVEL,
        "experiment": experiment,
        **({"example": example} if example is not None else {}),
        "subjects": subjects,
        "runs": entries,
        "provenance": {**provenance, "recorder": RECORDER, "source": statement},
        "visibility": visibility,
        "licence": licence,
        "required_capabilities": list(required_capabilities),
        "optional_capabilities": list(optional_capabilities),
        "created_utc": created_utc,
    }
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
            digest = arrays.write(folder / DATA_FILE)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "source_arrays.json").write_bytes(document(arrays.index(run_id, digest)))
            for name, raw in files.items():
                (folder / name).write_bytes(raw)
        (building / C.MANIFEST_FILE).write_bytes(raw_manifest)
        report = V.check(building)
        problems = list(report["problems"])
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
