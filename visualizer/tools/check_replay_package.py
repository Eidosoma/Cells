#!/usr/bin/env python3
"""Check a spatial replay package, v2, at either level, before a packager or a viewer reads it.

    python3 -I tools/check_replay_package.py FOLDER [FOLDER ...] [--json]
    python3 -I tools/check_replay_package.py --codes

FOLDER holds experiment_package.json (cells.experiment_package@2) at its top: a source package, as a run writes it,
or a play package, as tools/pack_replay.py makes it.

Exit status 0: every package can be read; 1: one cannot, with every problem found, each a code and one sentence that
names the file and the field; 2: a wrong call. --json gives the report as JSON (of several folders: a list, in the
order they were named). --codes prints every code with its kind and what it means.

What it keeps to:
  * It reads and never writes. Nothing of a package is imported or run.
  * A package is untrusted input (specification, section 5.7): every file is capped in size before it is read, no
    link is followed, and no path leads outside the folder.
  * Times are compared as 64-bit numbers with no tolerance (section 9.1), and where two differ both places are named.
  * It judges no science: it says whether a package can be read, never whether a run is right.

DRAFT: the contract is docs/spatial_replay_v2/SPECIFICATION.md, and its source side still awaits the engine lead's
agreement. This reader holds the documents and the tracks built so far: the manifest, a run's view (time, frames,
entities and their lifetimes, shapes, streams, phase tracks, quantities on entities with their masks, poses, positions,
directions, and events), its array index and its data. A track of a kind it does not read yet is a problem, never
passed in silence. Standard library only.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import stat
import sys
import zipfile
from array import array
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib import replay_contract as C  # noqa: E402
from lib.npy_reader import read_npy  # noqa: E402

SENTENCE_LIMIT = 2_000
# A path of a machine: a home, a mount or another root folder of one, or a drive letter.
MACHINE = re.compile(r"(?<![\w.-])/(?:home|mnt|Users|tmp|var|root|opt|srv)/|(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
# The dimensions of each kind of shape. A marker and a heading glyph also stand at a static position or follow a position
# track, and a heading glyph follows a direction track: it is drawn along the heading, its roll unknown (section 7.3).
SHAPES = {"sphere": ("radius",), "capsule": ("axis", "length", "radius"), "marker": (), "axes": ("length",), "heading_glyph": ("length", "radius")}

CODES = {
    # files
    "path.missing": ("problem", "A file the package names is not there."),
    "path.link": ("problem", "A file is a link: a package holds its files itself, and no link is followed."),
    "path.kind": ("problem", "What a path names is not a plain file."),
    "path.form": ("problem", "A path is not relative, or has a `..` part, an empty part or a character outside letters, digits, dot, dash and underscore."),
    "size.cap": ("problem", "A file is larger than this reader's cap for its kind, and is not read."),
    "json.invalid": ("problem", "A document is not UTF-8 JSON, or holds NaN or Infinity."),
    "machine.path": ("problem", "A play package holds a path of a machine."),
    # the manifest
    "manifest.format": ("problem", "The manifest's format is not cells.experiment_package@2; a file of the first replay path is named as such."),
    "manifest.version": ("problem", "A document's schema_version is not 2.x.y."),
    "manifest.level": ("problem", "The manifest's level is neither source nor play."),
    "manifest.field": ("problem", "A required field of the manifest is missing or of the wrong type."),
    "manifest.judgement": ("problem", "experiment.judgement does not give `judged` as true or false, or gives an answer without a judgement, or a judgement without one."),
    "manifest.visibility": ("problem", "The manifest's visibility is neither public nor private."),
    "manifest.licence": ("problem", "The manifest states no licence."),
    "manifest.example": ("problem", "The manifest's `example` does not say in words that its numbers are invented."),
    "capability.unknown": ("problem", "A required capability is not one this contract defines; a reserved one is named as reserved."),
    "capability.optional": ("note", "An optional capability is not one this contract defines: what needs it is left out."),
    "capability.undeclared": ("problem", "A run holds a track whose capability it does not require, or an entity born or retired within it and does not require lifetimes@1."),
    "run.entry": ("problem", "A run's entry in the manifest is missing a field, or names both or neither of source_arrays and replay for its level."),
    "run.twice": ("problem", "Two runs of the manifest have one id."),
    "document.missing": ("problem", "A play manifest does not give the length and digest of one of a run's documents."),
    "document.digest": ("problem", "A document's bytes are not the length or the SHA-256 the play manifest gives."),
    # a run's view
    "view.format": ("problem", "A run's view is not cells.run_view@2."),
    "view.run": ("problem", "A document's run_id is not the id of the run that names it."),
    "view.field": ("problem", "A required section or field of a view is missing or of the wrong type."),
    "view.time": ("problem", "The run's time range is not two finite numbers in order."),
    "view.completion": ("problem", "The run's completion is not complete, partial or failed with its valid intervals inside the run's time."),
    "view.coordinates": ("problem", "The coordinates are not right-handed with a known length unit and quaternions as x, y, z, w."),
    "frame.id": ("problem", "A frame's id is empty, used twice, or is `world`, which is the root and is never declared."),
    "frame.parent": ("problem", "A frame's parent is not a declared frame or `world`, or the frames form a cycle."),
    "frame.transform": ("problem", "A frame does not have exactly one of a static transform, a pose track and a phase attachment."),
    "frame.track": ("problem", "A frame is driven by a track that is not declared or is of the wrong kind (a heading is never a full pose), or a pose track and the frames it drives do not name each other under one parent."),
    "unit.norm": ("problem", "A unit vector or a unit quaternion, in a document or stored in an array, is further from norm 1 than the contract's bound (a masked direction is exempt)."),
    "entity.id": ("problem", "An entity's id is empty or used twice."),
    "entity.field": ("problem", "An entity's type is not <namespace>.<word>, or its instance kind, lifetime or frame is not valid."),
    "lifetime.sample": ("problem", "A track gives an entity an unmasked sample at a time outside its lifetime: there is no state outside a life."),
    "relationship.field": ("problem", "A relationship names an entity that is not declared, or its intervals are not valid."),
    "representation.field": ("problem", "A shape's id is used twice, or it names an entity or a frame that is not declared, or its kind or its dimensions are not valid, or a track it follows is not one of the right kind that records its entity in its frame."),
    "origin.kind": ("problem", "An origin is not one of simulated, reconstructed, prescribed, empirical, observed and illustrative."),
    # streams and time
    "stream.id": ("problem", "A stream's id is empty or used twice, or a segment's id is used twice in its stream."),
    "segment.time": ("problem", "A segment's time array is not declared, or is not one axis of 64-bit numbers."),
    "segment.support": ("problem", "A segment's support does not start at its first time and end at its last, as the same 64-bit numbers."),
    "segment.order": ("problem", "A stream's segments are not in time order, or two of them overlap."),
    "segment.role": ("problem", "A segment that ends in a left-limit sample includes its right end, or its role is not known."),
    "time.increasing": ("problem", "A segment's times are not finite and strictly increasing."),
    # tracks
    "track.id": ("problem", "A track's id is empty or used twice."),
    "track.kind": ("problem", "A track's kind is not one of the contract's, or is one this reader does not read yet."),
    "track.stream": ("problem", "A track's stream is not declared."),
    "track.segment": ("problem", "A track gives an entry for a segment its stream does not have, or two entries for one segment."),
    "track.entity": ("problem", "A track names an entity that is not declared, or its array's entity axis does not list the same ids in the same order."),
    "track.array": ("problem", "A track's array is not declared, or its dtype, shape or component axis does not fit the track and its segment."),
    "track.interpolation": ("problem", "A track's interpolation is not allowed for its kind, or gives no largest gap and basis where it interpolates."),
    "track.field": ("problem", "A required field of a track is missing or of the wrong type."),
    "array.shared": ("problem", "An array is named by two entries: an array belongs to one segment through the one entry that names it."),
    "mask.values": ("problem", "A validity mask holds a value other than 0 and 1."),
    "quantity.field": ("problem", "A quantity does not say what it means, its unit, whether it is a state, a rate, a total or a category, or a category's names."),
    # events
    "event.field": ("problem", "An event has no id of its own, or its kind is not <namespace>.<word>, or it names an entity or a track that is not declared."),
    "event.timing": ("problem", "An event's timing is not an exact time inside the run with a sequence of its own, or an interval in order inside the run."),
    "event.boundary": ("problem", "A track an exact event breaks has no segment boundary, and no held sample, at the event's time as the same 64-bit number."),
    "event.interval": ("problem", "An event known only within an interval is given a track to break: it cannot drive a switch."),
    "events.file": ("problem", "A run's events file is not an object with the run's id and a list of events."),
    "value.finite": ("problem", "An array of numbers holds a value that is not finite: a missing value is masked, never NaN."),
    # the array index and the data
    "index.format": ("problem", "A run's array index is not cells.source_arrays@2 at the source level or cells.visualizer.replay@2 at the play level."),
    "index.field": ("problem", "A required field of an array index is missing or of the wrong type."),
    "array.descriptor": ("problem", "An array's descriptor does not give its own id, a known dtype, little-endian C order, a shape and as many named axes."),
    "chunk.rows": ("problem", "An array's chunks do not cover its rows once each, in order."),
    "chunk.length": ("problem", "A chunk's bytes are not its rows times the bytes of one row."),
    "chunk.bounds": ("problem", "A chunk reaches past the end of its resource."),
    "chunk.source": ("problem", "A chunk's locator is not one of its level: a source chunk gives `source` (raw or npz_member), a play chunk gives resource, byte_offset and byte_length."),
    "chunk.time": ("problem", "A chunk's time bounds are not the times of its first and last rows, as the same 64-bit numbers."),
    "resource.entry": ("problem", "A data file a chunk names is not in the index's resources with its length and SHA-256."),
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

    def add(self, code, says, file=None, field=None):
        if len(says) > SENTENCE_LIMIT:
            says = says[:SENTENCE_LIMIT] + " ..."
        item = {"code": code, "file": file, "field": field, "says": says}
        (self.problems if CODES[code][0] == "problem" else self.notes).append(item)


def is_text(value):
    return isinstance(value, str) and value.strip() != ""


def is_id(value):
    return isinstance(value, str) and re.fullmatch(C.ID_PATTERN, value) is not None


def machine_paths(data, at=""):
    found = []
    if isinstance(data, dict):
        for key, value in data.items():
            found += machine_paths(value, f"{at}.{key}" if at else str(key))
    elif isinstance(data, list):
        for k, value in enumerate(data):
            found += machine_paths(value, f"{at}[{k}]")
    elif isinstance(data, str) and MACHINE.search(data):
        found.append(at)
    return found


class Package:
    """One check of one folder. Paths in its sentences are relative to the folder (they never name the machine)."""

    def __init__(self, folder):
        self.root = Path(folder).resolve()
        self.report = Report(self.root.name)
        self.raw = {}  # each file read: its bytes
        self.level = None

    # ---- files, capped and never followed through a link

    def file_bytes(self, path, limit, *, field=None, missing="path.missing"):
        """A file's bytes by its path in the package, read only where it is a plain file under the cap; else None."""
        if path in self.raw:
            return self.raw[path]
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
                add(missing, f"{path} is not there.", path, field)
                return None
            if stat.S_ISLNK(st.st_mode):
                add("path.link", f"{here.relative_to(full).as_posix()} is a link: a package holds its files itself, and no link is followed.", path, field)
                return None
        if not stat.S_ISREG(st.st_mode):
            add("path.kind", f"{path} is not a file.", path, field)
            return None
        if st.st_size > limit:
            add("size.cap", f"{path} is {st.st_size:,} bytes, over this reader's cap of {limit:,}: it is not read.", path, field)
            return None
        with open(here, "rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            add("size.cap", f"{path} grew past this reader's cap of {limit:,} bytes while it was read.", path, field)
            return None
        self.raw[path] = raw
        return raw

    def json_file(self, path, limit, *, field=None, missing="path.missing"):
        raw = self.file_bytes(path, limit, field=field, missing=missing)
        if raw is None:
            return None

        def refuse(constant):
            raise ValueError(f"{constant} is not a number of JSON")

        try:
            return json.loads(raw.decode("utf-8"), parse_constant=refuse)
        except UnicodeDecodeError:
            self.report.add("json.invalid", f"{path} is not UTF-8 text.", path, field)
        except (ValueError, RecursionError) as error:
            self.report.add("json.invalid", f"{path} is not JSON ({str(error).splitlines()[0][:120]}).", path, field)
        return None


# ---------------------------------------------------------------- the manifest


def check_version(report, data, file):
    version = data.get("schema_version")
    if not (isinstance(version, str) and re.fullmatch(r"2\.\d+\.\d+", version)):
        report.add("manifest.version", f"{file} gives the schema version {version!r}: this reader reads 2.x.y.", file, "schema_version")


def check_capabilities(report, data, file):
    for key in ("required_capabilities", "optional_capabilities"):
        names = data.get(key)
        if not (isinstance(names, list) and all(isinstance(name, str) for name in names)):
            report.add("manifest.field" if file == C.MANIFEST_FILE else "view.field", f"{file}: {key} is not a list of capability names.", file, key)
            continue
        for name in names:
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
    if data is None:
        return None
    if not isinstance(data, dict):
        report.add("manifest.field", f"{file} is not a JSON object.", file)
        return None
    form = data.get("format")
    if form != C.PACKAGE_FORMAT:
        first = " That is a format of the first replay path, which this reader does not read." if form in C.FIRST_PATH_FORMATS else ""
        report.add("manifest.format", f"{file} gives the format {form!r}, not {C.PACKAGE_FORMAT}.{first}", file, "format")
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
    elif judgement["judged"] and not is_text(judgement.get("answer")):
        report.add("manifest.judgement", f"{file}: the experiment is judged and gives no answer.", file, "experiment.judgement.answer")
    elif not judgement["judged"] and judgement.get("answer") is not None:
        report.add("manifest.judgement", f"{file}: the experiment is not judged, yet gives an answer.", file, "experiment.judgement.answer")
    if "example" in data and not (isinstance(data["example"], dict) and is_text(data["example"].get("says"))):
        report.add("manifest.example", f"{file}: example must say in words that the numbers are invented.", file, "example")
    if not (isinstance(data.get("subjects"), list) and all(isinstance(item, dict) and is_id(item.get("id")) and is_text(item.get("label")) for item in data["subjects"])):
        report.add("manifest.field", f"{file}: subjects is not a list of entries, each with an id and a label.", file, "subjects")
    if not isinstance(data.get("provenance"), dict):
        report.add("manifest.field", f"{file}: provenance is not an object.", file, "provenance")
    if data.get("visibility") not in C.VISIBILITIES:
        report.add("manifest.visibility", f"{file} gives the visibility {data.get('visibility')!r}: it is public or private.", file, "visibility")
    if not is_text(data.get("licence")):
        report.add("manifest.licence", f"{file} states no licence.", file, "licence")
    if not is_text(data.get("created_utc")) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", str(data.get("created_utc"))):
        report.add("manifest.field", f"{file}: created_utc is not a time written as 2026-11-30T00:00:00Z.", file, "created_utc")
    check_capabilities(report, data, file)
    if level == "play":
        for where in machine_paths(data):
            report.add("machine.path", f"{file} holds a path of a machine at {where}.", file, where)
    runs = data.get("runs")
    if not (isinstance(runs, list) and runs and all(isinstance(run, dict) for run in runs)):
        report.add("manifest.field", f"{file}: runs is not a list of at least one run.", file, "runs")
        return None
    report.said.update(level=level, experiment=experiment.get("id"), visibility=data.get("visibility"), licence=data.get("licence"), example=bool(data.get("example")))
    return data


# ---------------------------------------------------------------- arrays


class Index:
    """A run's array index, read and checked: its descriptors, and the values of an array on request."""

    def __init__(self, package, file, level, run_id):
        self.package, self.file, self.level = package, file, level
        self.base = C.folder_of(file)
        self.arrays, self.values, self.sound = {}, {}, set()
        self.broken = set()  # arrays the index declares and that cannot be read on: said once, where they are declared
        self.data = package.json_file(file, C.JSON_LIMIT)
        report = package.report
        if not isinstance(self.data, dict):
            if self.data is not None:
                report.add("index.field", f"{file} is not a JSON object.", file)
            self.data = None
            return
        want = C.SOURCE_ARRAYS_FORMAT if level == "source" else C.REPLAY_FORMAT
        if self.data.get("format") != want:
            report.add("index.format", f"{file} gives the format {self.data.get('format')!r}: a {level} package's index is {want}.", file, "format")
            self.data = None
            return
        check_version(report, self.data, file)
        if self.data.get("run_id") != run_id:
            report.add("view.run", f"{file} gives the run {self.data.get('run_id')!r}; the manifest names it for {run_id!r}.", file, "run_id")
        if level == "play" and not C.safe_path(self.data.get("view")):
            report.add("index.field", f"{file}: view is not a path to the run's view.", file, "view")
        arrays, resources = self.data.get("arrays"), self.data.get("resources")
        if not isinstance(arrays, dict) or not isinstance(resources, dict):
            report.add("index.field", f"{file}: arrays and resources are objects, keyed by array id and by path.", file)
            self.data = None
            return
        self.resources = resources
        for key, descriptor in arrays.items():
            if self.descriptor(key, descriptor):
                self.arrays[key] = descriptor
            else:
                self.broken.add(key)
        if level == "play":
            for where in machine_paths(self.data):
                report.add("machine.path", f"{file} holds a path of a machine at {where}.", file, where)

    def descriptor(self, key, d):
        report, file, field = self.package.report, self.file, f"arrays.{key}"
        ok = isinstance(d, dict) and d.get("array_id") == key and d.get("dtype") in C.DTYPES and d.get("byte_order") == C.BYTE_ORDER and d.get("order") == C.ARRAY_ORDER
        shape, axes = (d.get("shape"), d.get("axes")) if isinstance(d, dict) else (None, None)
        ok = ok and isinstance(shape, list) and shape and all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in shape)
        ok = ok and isinstance(axes, list) and len(axes) == len(shape) and all(is_text(axis) for axis in axes) and len(set(axes)) == len(axes)
        ok = ok and isinstance(d.get("index_maps", {}), dict) and isinstance(d.get("chunks"), list) and all(isinstance(chunk, dict) for chunk in d["chunks"])
        if not ok:
            report.add("array.descriptor", f"{file}: the array {key!r} does not give its own id, a known dtype, little-endian C order, a shape and as many named axes, with its chunks.", file, field)
            return False
        sound = True
        for axis, ids in d.get("index_maps", {}).items():
            if axis not in axes or not isinstance(ids, list) or len(ids) != shape[axes.index(axis)] or len(set(map(str, ids))) != len(ids):
                report.add("array.descriptor", f"{file}: the array {key!r} maps its axis {axis!r} to a list that is not one id for each place.", file, f"{field}.index_maps.{axis}")
                sound = False
        rows, row = 0, C.row_bytes(d["dtype"], shape)
        for k, chunk in enumerate(d["chunks"]):
            at = f"{field}.chunks[{k}]"
            start, count = chunk.get("row_start"), chunk.get("row_count")
            if not (isinstance(start, int) and isinstance(count, int) and start == rows and count > 0):
                report.add("chunk.rows", f"{file}: chunk {k} of {key!r} starts at row {start!r} with {count!r} rows, where row {rows} comes next.", file, at)
                return False
            rows += count
            locator = self.locator(key, chunk, at)
            if locator is None:
                sound = False
            elif locator["kind"] == "raw" and locator["byte_length"] != count * row:
                report.add("chunk.length", f"{file}: chunk {k} of {key!r} is {locator['byte_length']:,} bytes for {count:,} rows of {row} bytes.", file, at)
                sound = False
        if rows != shape[0]:
            report.add("chunk.rows", f"{file}: the chunks of {key!r} hold {rows:,} rows and its shape says {shape[0]:,}.", file, field)
            return False
        if sound:
            self.sound.add(key)
        return True

    def locator(self, key, chunk, at):
        """A chunk's place in a data file, as one form for both levels; None with the problem said."""
        report, file = self.package.report, self.file
        if self.level == "play":
            where = {"kind": "raw", "resource": chunk.get("resource"), "byte_offset": chunk.get("byte_offset"), "byte_length": chunk.get("byte_length")} if "source" not in chunk else None
        else:
            where = chunk.get("source") if isinstance(chunk.get("source"), dict) and "resource" not in chunk else None
        good = isinstance(where, dict) and where.get("kind") in C.SOURCE_KINDS and isinstance(where.get("resource"), str)
        if good and where["kind"] == "raw":
            good = all(isinstance(where.get(name), int) and not isinstance(where.get(name), bool) and where[name] >= 0 for name in ("byte_offset", "byte_length"))
        if good and where["kind"] == "npz_member":
            good = self.level == "source" and is_text(where.get("member"))
        if not good:
            report.add("chunk.source", f"{file}: a chunk of {key!r} does not locate its bytes as a {self.level} package does.", file, at)
            return None
        if not C.safe_path(where["resource"]):
            report.add("path.form", f"{file}: {where['resource']!r} is not a path inside the package.", file, at)
            return None
        entry = self.resources.get(where["resource"])
        if not (isinstance(entry, dict) and isinstance(entry.get("byte_length"), int) and isinstance(entry.get("sha256"), str) and re.fullmatch(C.SHA256_PATTERN, entry["sha256"])):
            report.add("resource.entry", f"{file}: {where['resource']} is not in resources with its length and SHA-256.", file, f"resources.{where['resource']}")
            return None
        if where["kind"] == "raw" and where["byte_offset"] + where["byte_length"] > entry["byte_length"]:
            report.add("chunk.bounds", f"{file}: a chunk of {key!r} ends at byte {where['byte_offset'] + where['byte_length']:,} of {where['resource']}, which is {entry['byte_length']:,} bytes.", file, at)
            return None
        return where

    def resource(self, name):
        """A data file's bytes, held to the length and the digest its index gives; None with the problem said (once)."""
        path = C.join(self.base, name)
        key = ("resource", path)
        if key in self.values:
            return self.values[key]
        report, entry = self.package.report, self.resources[name]
        raw = self.package.file_bytes(path, C.RESOURCE_LIMIT, field=f"resources.{name}")
        if raw is not None and len(raw) != entry["byte_length"]:
            report.add("resource.length", f"{path} is {len(raw):,} bytes; {self.file} gives {entry['byte_length']:,}.", path, f"resources.{name}")
            raw = None
        if raw is not None and C.sha256(raw) != entry["sha256"]:
            report.add("resource.digest", f"{path} does not have the SHA-256 that {self.file} gives.", path, f"resources.{name}")
            raw = None
        self.values[key] = raw
        return raw

    def read(self, key):
        """An array's values as one flat array in C order; None where they cannot be read (the problem is said)."""
        if key in self.values:
            return self.values[key]
        self.values[key] = None
        if key not in self.sound:
            return None
        d, report = self.arrays[key], self.package.report
        code, size = C.DTYPES[d["dtype"]]
        out = array(code)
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
                        if info.file_size > chunk["row_count"] * C.row_bytes(d["dtype"], d["shape"]) + 65_536:
                            raise ValueError("the member is larger than its descriptor says")
                        member = read_npy(archive.read(info), where["member"])
                except (KeyError, ValueError, OSError, zipfile.BadZipFile) as error:
                    report.add("npz.member", f"{self.file}: the member {where['member']!r} of {where['resource']} cannot be read ({str(error)[:120]}).", self.file, f"arrays.{key}")
                    return None
                if member.descr != C.NPY_DESCR[d["dtype"]] or list(member.shape) != [chunk["row_count"], *d["shape"][1:]]:
                    report.add("npz.member", f"{self.file}: the member {where['member']!r} of {where['resource']} is {member.descr} {list(member.shape)}, not {C.NPY_DESCR[d['dtype']]} {[chunk['row_count'], *d['shape'][1:]]}.", self.file, f"arrays.{key}")
                    return None
                part = array(code, member.values)
            out.extend(part)
        if d["dtype"].startswith("float") and not all(map(math.isfinite, out)):
            report.add("value.finite", f"{self.file}: the array {key!r} holds a value that is not finite.", self.file, f"arrays.{key}")
            return None
        self.values[key] = out
        return out


# ---------------------------------------------------------------- a run's view


def unit(report, values, n, file, field, what):
    """Whether `values` is n finite numbers of norm 1, within the bound for JSON."""
    if not (isinstance(values, list) and len(values) == n and all(C.number(v) for v in values)):
        report.add("view.field", f"{file}: {what} is not {n} numbers.", file, field)
        return False
    norm = math.sqrt(sum(float(v) * float(v) for v in values))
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


def check_streams(report, view, index, file, used, left_limits):
    """The streams of a view: {stream id: {segment id: its times}}, with every problem of time said. `left_limits` is
    filled with the (stream, segment) whose last sample is a left limit, the state just before its time."""
    streams = {}
    for s, stream in enumerate(view.get("streams") or []):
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
            times = index.read(key)
            if times is None:
                continue
            if any(not b > a for a, b in zip(times, times[1:])):
                report.add("time.increasing", f"{file}: the times of the segment {name!r} ({key}) are not strictly increasing.", file, f"{here}.time")
                continue
            for edge, mine, theirs in (("start_s", support["start_s"], times[0]), ("end_s", support["end_s"], times[-1])):
                if not C.same_time(mine, theirs):
                    report.add("segment.support", f"{file}: the segment {name!r} gives support.{edge} as {float(mine)!r}, and its time array {key!r} has {theirs!r} there: one boundary is one number.", file, f"{here}.support.{edge}")
            if last is not None and (support["start_s"] < last[0] or (support["start_s"] == last[0] and last[1])):
                report.add("segment.order", f"{file}: the segment {name!r} starts at {float(support['start_s'])!r}, before the segment ahead of it ends.", file, here)
            last = (support["end_s"], support["end_inclusive"])
            segments[name] = times
            if role == "left_limit":
                left_limits.add((stream["stream_id"], name))
            chunk_times(report, index, key, times, file)
    return streams


def chunk_times(report, index, key, times, file):
    """A time-indexed array's chunks give the times of their first and last rows, as the same numbers."""
    for k, chunk in enumerate(index.arrays[key]["chunks"]):
        first, last = times[chunk["row_start"]], times[chunk["row_start"] + chunk["row_count"] - 1]
        for name, theirs in (("time_min_s", first), ("time_max_s", last)):
            if not C.same_time(chunk.get(name), theirs):
                report.add("chunk.time", f"{index.file}: chunk {k} of {key!r} gives {name} as {chunk.get(name)!r}, and its row's time is {theirs!r}.", index.file, f"arrays.{key}.chunks[{k}].{name}")


def check_quantity(report, track, at, file):
    quantity = track.get("quantity")
    good = isinstance(quantity, dict) and is_text(quantity.get("meaning")) and is_text(quantity.get("unit")) and quantity.get("role") in C.QUANTITY_ROLES
    if good and quantity["role"] == "categorical":
        names = quantity.get("categories")
        good = isinstance(names, dict) and names and all(re.fullmatch(r"\d+", key) and is_text(value) for key, value in names.items())
    if not good:
        report.add("quantity.field", f"{file}: the quantity of the track {track.get('track_id')!r} gives its meaning and its unit in words and a role of {', '.join(C.QUANTITY_ROLES)}; a category names each of its numbers.", file, f"{at}.quantity")


def quantity_arrays(track):
    """What a quantity's value array is, and the policies it may use: a category is whole numbers and is never interpolated."""
    quantity = track.get("quantity") if isinstance(track.get("quantity"), dict) else {}
    if quantity.get("role") == "categorical":
        return {"value": (("entity",), ("uint8", "int32", "uint32"))}, {"value": ("hold", "sample_only")}
    return {"value": (("entity",), ("float64", "float32"))}, {"value": ("linear", "hold", "sample_only")}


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
}
MASK = (("entity",), ("uint8",))  # a validity mask: one value for each sampled element, 0 or 1
INTERPOLATED = ("linear", "slerp", "phase_linear")


def check_unit_rows(report, values, mask, count, width, key, name, ids, file, where):
    """Every unit row of an array (one for each sample and entity) has norm 1 within the bound for 64-bit numbers; a
    row the mask marks missing is passed over where `mask` is given. Said once, at the first row that is not."""
    bound = C.UNIT_NORM_BOUND["float64"]
    for row in range(len(values) // (count * width)):
        for place in range(count):
            if mask is not None and mask[row * count + place] == 0:
                continue
            start = (row * count + place) * width
            norm = math.sqrt(sum(value * value for value in values[start : start + width]))
            if abs(norm - 1.0) > bound:
                report.add("unit.norm", f"{file}: the array {key!r} of the track {name!r} holds at row {row} for {ids[place]!r} a {'quaternion' if width == 4 else 'direction'} of norm {norm!r}, further from 1 than {bound}.", file, where)
                return False
    return True


def check_tracks(report, view, index, streams, entities, file, used, required, left_limits):
    """The tracks of a view. Returns (tracks, sampled): every track with an id of its own, and each sound entry of a
    track whose rows can be read, for the check of lifetimes once the entities are read."""
    tracks, sampled = {}, []
    for t, track in enumerate(view.get("tracks") or []):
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
        if C.TRACK_CAPABILITY[kind] not in required:
            report.add("capability.undeclared", f"{file}: the track {name!r} needs {C.TRACK_CAPABILITY[kind]}, which the run does not require.", file, f"{at}.kind")
        origin(report, track.get("origin"), file, f"{at}.origin")
        ids = track.get("entity_ids")
        if not (isinstance(ids, list) and ids and all(item in entities for item in ids) and len(set(ids)) == len(ids)):
            report.add("track.entity", f"{file}: the track {name!r} does not name declared entities, each once.", file, f"{at}.entity_ids")
            ids = None
        TRACKS[kind]["check"](report, track, at, file)
        segments = streams.get(track.get("stream_id"))
        if segments is None:
            report.add("track.stream", f"{file}: the track {name!r} is on the stream {track.get('stream_id')!r}, which is not declared.", file, f"{at}.stream_id")
            continue
        seen = set()
        for g, entry in enumerate(track.get("segments") if isinstance(track.get("segments"), list) else []):
            here = f"{at}.segments[{g}]"
            segment = entry.get("segment_id") if isinstance(entry, dict) else None
            if segment not in segments or segment in seen:
                report.add("track.segment", f"{file}: the track {name!r} gives an entry for the segment {segment!r}, which its stream does not have, or has already.", file, here)
                continue
            seen.add(segment)
            if "support" in entry or (isinstance(entry.get("arrays"), dict) and "time" in entry["arrays"]):
                report.add("track.field", f"{file}: the track {name!r} gives a support or a time array of its own for {segment!r}: the stream's segment states both, once.", file, here)
            times = segments[segment]
            policy = entry.get("interpolation") if isinstance(entry.get("interpolation"), dict) else {}
            arrays = entry.get("arrays") if isinstance(entry.get("arrays"), dict) else {}
            roles, policies = TRACKS[kind]["arrays"](track)
            if "validity" in arrays:
                roles = {**roles, "validity": MASK}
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
                if key in used:
                    report.add("array.shared", f"{file}: the array {key!r} is named by {used[key]} and by {where}.", file, where)
                    continue
                used[key] = where
                want = [len(times) if times is not None else d["shape"][0]] + [len(ids or []) if axis == "entity" else len(C.COMPONENT_AXES[axis]) if axis in C.COMPONENT_AXES else None for axis in axes]
                fits = d["dtype"] in dtypes and d["axes"] == ["sample", *axes] and all(w is None or w == n for w, n in zip(want, d["shape"]))
                # A component axis lists its components by name, in the contract's order: x, y, z (and w).
                fits = fits and all(d.get("index_maps", {}).get(axis) == list(C.COMPONENT_AXES[axis]) for axis in axes if axis in C.COMPONENT_AXES)
                if not fits:
                    named = "".join(f", its {axis} axis mapped to {list(C.COMPONENT_AXES[axis])}" for axis in axes if axis in C.COMPONENT_AXES)
                    wide = " 32-bit coordinates are not read yet: they need a stated error budget." if d["dtype"] == "float32" and "float32" not in dtypes else ""
                    report.add("track.array", f"{file}: the array {key!r} is {d['dtype']} {d['axes']} {d['shape']}; the {role} of the {kind} track {name!r} in {segment!r} is {' or '.join(dtypes)} ['sample', {', '.join(map(repr, axes))}] with {want[0]} samples{named}.{wide}", file, where)
                    continue
                fitted[role] = key
                if ids is not None and "entity" in axes and d.get("index_maps", {}).get("entity") != ids:
                    report.add("track.entity", f"{file}: the array {key!r} lists its entities as {d.get('index_maps', {}).get('entity')!r}, and the track {name!r} as {ids!r}: the same ids in the same order.", file, where)
                values = index.read(key)
                if role == "validity" and values is not None and any(value > 1 for value in values):
                    report.add("mask.values", f"{file}: the mask {key!r} of the track {name!r} holds a value other than 0 and 1.", file, where)
                if times is not None:
                    chunk_times(report, index, key, times, file)
            # One policy for each array of the track, under the array's name: `value`, or a pose's `position` and `orientation`.
            wrong = next(((role, allowed) for role, allowed in policies.items() if policy.get(role) not in allowed), None)
            ruled = wrong is None
            if wrong:
                report.add("track.interpolation", f"{file}: the {kind} track {name!r} gives the interpolation {policy.get(wrong[0])!r} for its {wrong[0]} in {segment!r}; it may use {', '.join(wrong[1])}.", file, f"{here}.interpolation")
            elif any(policy.get(role) in INTERPOLATED for role in policies) and not (C.number(policy.get("max_gap_s")) and policy["max_gap_s"] > 0 and is_text(policy.get("basis"))):
                report.add("track.interpolation", f"{file}: the track {name!r} interpolates in {segment!r} and gives no largest gap (max_gap_s) with its basis.", file, f"{here}.interpolation")
                ruled = False
            # The rows of a sound entry: its unit rows, and (once the entities are read) the lifetimes of its entities.
            if not (ruled and ids is not None and times is not None and len(fitted) == len(roles)):
                continue
            rows = {role: index.read(key) for role, key in fitted.items()}
            if any(values is None for values in rows.values()) or any(value > 1 for value in rows.get("validity", ())):
                continue  # what cannot be read, or a mask that is not 0 and 1, is said once above
            if TRACKS[kind].get("unit"):
                role, exempt = TRACKS[kind]["unit"]
                width = len(C.COMPONENT_AXES[roles[role][0][1]])
                if not check_unit_rows(report, rows[role], rows.get("validity") if exempt else None, len(ids), width, fitted[role], name, ids, file, f"{here}.arrays.{role}") and not exempt:
                    continue  # an array that is not unit quaternions is not read on, as the reader does not
            sampled.append({"track": name, "at": here, "ids": ids, "times": times, "left_limit": (track.get("stream_id"), segment) in left_limits, "mask": rows.get("validity"), "role": "validity" if "validity" in rows else next(iter(roles))})
    return tracks, sampled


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
    if data is None:
        return [], path
    if not (isinstance(data, dict) and data.get("run_id") == run_id and isinstance(data.get("events"), list)):
        report.add("events.file", f"{path} is not an object with the run's id ({run_id!r}) and a list of events.", path)
        return [], path
    return data["events"], path


def check_events(report, events, file, view, tracks, entities, streams, start, end):
    """Each event: its identity, its timing, and that a track it breaks is broken at its time, as the same number."""
    ids, taken = set(), set()
    supports = {stream.get("stream_id"): [segment.get("support") for segment in stream.get("segments", []) if isinstance(segment, dict) and isinstance(segment.get("support"), dict)] for stream in view.get("streams") or [] if isinstance(stream, dict)}
    for e, event in enumerate(events):
        at = f"events[{e}]"
        breaks = event.get("continuity", []) if isinstance(event, dict) else None
        good = isinstance(event, dict) and is_id(event.get("event_id")) and event["event_id"] not in ids
        good = good and isinstance(event.get("kind"), str) and re.fullmatch(C.NAMESPACED_PATTERN, event["kind"]) and ("label" not in event or is_text(event["label"]))
        good = good and isinstance(event.get("entity_ids", []), list) and all(item in entities for item in event.get("entity_ids", []))
        good = good and isinstance(breaks, list) and all(isinstance(item, dict) and item.get("track_id") in tracks and isinstance(item.get("continuous"), bool) for item in breaks)
        if not good:
            report.add("event.field", f"{file}: the event at {at} needs an id of its own, a kind written <namespace>.<word>, and declared entities and tracks where it names them.", file, at)
            continue
        ids.add(event["event_id"])
        origin(report, event.get("origin"), file, f"{at}.origin")
        timing = event.get("timing") if isinstance(event.get("timing"), dict) else {}
        inside = lambda value: C.number(value) and (start is None or start <= value <= end)  # noqa: E731
        if timing.get("kind") == "exact":
            sequence = timing.get("sequence")
            timed = inside(timing.get("time_s")) and isinstance(sequence, int) and not isinstance(sequence, bool) and sequence >= 0 and (float(timing["time_s"]), sequence) not in taken
            if timed:
                taken.add((float(timing["time_s"]), sequence))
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
            starts = [support.get("start_s") for support in supports.get(track.get("stream_id"), [])]
            held = False
            for entry in track.get("segments") if isinstance(track.get("segments"), list) else []:
                times = (streams.get(track.get("stream_id")) or {}).get(entry.get("segment_id")) if isinstance(entry, dict) else None
                policy = entry.get("interpolation", {}).get("value") if isinstance(entry, dict) and isinstance(entry.get("interpolation"), dict) else None
                held = held or (policy in ("hold", "sample_only") and times is not None and any(C.same_time(time, value) for value in times))
            if not held and not any(C.same_time(time, value) for value in starts):
                nearest = min((value for value in starts if C.number(value)), key=lambda value: abs(value - time), default=None)
                report.add("event.boundary", f"{file}: the event {event['event_id']!r} breaks the track {item['track_id']!r} at {float(time)!r}, and its stream has no segment that starts there (the nearest starts at {nearest!r}) and no held sample there: one boundary is one number.", file, here)


def check_frames(report, view, tracks, file):
    frames = {}
    for f, frame in enumerate(view.get("frames") or []):
        at = f"frames[{f}]"
        if not (isinstance(frame, dict) and is_id(frame.get("frame_id")) and frame["frame_id"] != "world" and frame["frame_id"] not in frames):
            report.add("frame.id", f"{file}: the frame at {at} has no id of its own (`world` is the root and is never declared).", file, at)
            continue
        frames[frame["frame_id"]] = frame
    for f, frame in enumerate(view.get("frames") or []):
        at = f"frames[{f}]"
        if not isinstance(frame, dict) or frames.get(frame.get("frame_id")) is not frame:
            continue
        name = frame["frame_id"]
        seen, here = {name}, frame
        while here is not None:
            parent = here.get("parent_frame_id")
            if parent == "world":
                break
            if parent not in frames or parent in seen:
                report.add("frame.parent", f"{file}: the frame {name!r} does not reach `world` through declared parents (at {parent!r}).", file, f"{at}.parent_frame_id")
                break
            seen.add(parent)
            here = frames[parent]
        drives = [key for key in ("static", "pose_track_id", "phase_attachment") if key in frame]
        if len(drives) != 1:
            report.add("frame.transform", f"{file}: the frame {name!r} has {len(drives)} of a static transform, a pose track and a phase attachment: it has exactly one.", file, at)
            continue
        if "origin" in frame:
            origin(report, frame["origin"], file, f"{at}.origin")
        if drives[0] == "static":
            rigid(report, frame["static"], file, f"{at}.static", f"the static transform of {name!r}")
        elif drives[0] == "phase_attachment":
            mount = frame["phase_attachment"] if isinstance(frame["phase_attachment"], dict) else {}
            track = tracks.get(mount.get("track_id"))
            if track is None or track.get("kind") != "phase" or len(track.get("entity_ids") or []) != 1:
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
            elif listed is not None and name not in listed:
                report.add("frame.track", f"{file}: the frame {name!r} is driven by the pose track {track['track_id']!r}, whose frame_ids {listed!r} do not list it.", file, f"{at}.pose_track_id")
            elif frame.get("parent_frame_id") != track.get("parent_frame_id"):
                report.add("frame.track", f"{file}: the frame {name!r} has the parent {frame.get('parent_frame_id')!r}, and the pose track {track['track_id']!r} that drives it gives its poses in {track.get('parent_frame_id')!r}: one parent.", file, f"{at}.parent_frame_id")
    for t, track in enumerate(view.get("tracks") or []):
        # Each frame a pose track lists is a declared frame that the track drives: the two name each other.
        if not (isinstance(track, dict) and track.get("kind") == "rigid_pose" and tracks.get(track.get("track_id")) is track):
            continue
        for frame_id in pose_frames(track) or []:
            if frames.get(frame_id, {}).get("pose_track_id") != track["track_id"]:
                report.add("frame.track", f"{file}: the pose track {track['track_id']!r} lists the frame {frame_id!r}, which is {'not driven by it' if frame_id in frames else 'not declared'}.", file, f"tracks[{t}].frame_ids")
    for t, track in enumerate(view.get("tracks") or []):
        # A position or a direction is expressed in a declared frame, or in the world.
        if isinstance(track, dict) and track.get("kind") in ("position", "direction") and tracks.get(track.get("track_id")) is track and is_id(track.get("frame_id")) and track["frame_id"] != "world" and track["frame_id"] not in frames:
            report.add("track.field", f"{file}: the {track['kind']} track {track['track_id']!r} is expressed in the frame {track['frame_id']!r}, which is not declared.", file, f"tracks[{t}].frame_id")
    return frames


def check_entities(report, view, frames, file, required):
    """The entities of a view. Returns (entities, lives): every entity with an id of its own, and the lifetime
    (birth_s, death_s) of each one that is sound."""
    entities, lives = {}, {}
    for e, entity in enumerate(view.get("entities") or []):
        at = f"entities[{e}]"
        if not (isinstance(entity, dict) and is_text(entity.get("id")) and entity["id"] not in entities):
            report.add("entity.id", f"{file}: the entity at {at} has no id of its own.", file, at)
            continue
        name, life = entity["id"], entity.get("lifetime")
        entities[name] = entity
        good = is_text(entity.get("label")) and isinstance(entity.get("type"), str) and re.fullmatch(C.NAMESPACED_PATTERN, entity["type"]) and entity.get("instance_kind") in C.INSTANCE_KINDS
        good = good and isinstance(life, dict) and all(life.get(key) is None or C.number(life.get(key)) for key in ("birth_s", "death_s")) and "birth_s" in life and "death_s" in life
        good = good and (life["birth_s"] is None or life["death_s"] is None or life["birth_s"] < life["death_s"])
        good = good and ("frame_id" not in entity or entity["frame_id"] in frames or entity["frame_id"] == "world")
        if not good:
            report.add("entity.field", f"{file}: the entity {name!r} needs a label, a type written <namespace>.<word>, an instance kind, a lifetime of birth_s and death_s in order, and a declared frame where it names one.", file, at)
            continue
        lives[name] = (life["birth_s"], life["death_s"])
        # An entity born or retired within the run needs the reader of lifetimes (section 6.2).
        if (life["birth_s"] is not None or life["death_s"] is not None) and C.LIFETIME_CAPABILITY not in required:
            report.add("capability.undeclared", f"{file}: the entity {name!r} has the lifetime [{life['birth_s']!r}, {life['death_s']!r}), which needs {C.LIFETIME_CAPABILITY}, and the run does not require it.", file, f"{at}.lifetime")
    return entities, lives


def drawn_by(shape, key, kind, tracks, frames):
    """Whether a shape's track (named at `key`) is a declared track of `kind` that records the shape's entity in the
    shape's frame. A track expressed in a frame that is not declared is said once, of the track (track.field)."""
    track = tracks.get(shape.get(key)) if isinstance(shape.get(key), str) else None
    if not (isinstance(track, dict) and track.get("kind") == kind and isinstance(track.get("entity_ids"), list) and shape["entity_id"] in track["entity_ids"]):
        return False
    return track.get("frame_id") == shape["frame_id"] or not (track.get("frame_id") == "world" or track.get("frame_id") in frames)


def check_shapes(report, view, entities, frames, tracks, file):
    seen = set()
    for r, shape in enumerate(view.get("representations") or []):
        at = f"representations[{r}]"
        good = isinstance(shape, dict) and is_id(shape.get("representation_id")) and shape["representation_id"] not in seen
        good = good and shape.get("entity_id") in entities and (shape.get("frame_id") in frames or shape.get("frame_id") == "world") and shape.get("kind") in SHAPES
        if good:
            seen.add(shape["representation_id"])
            for key in SHAPES[shape["kind"]]:
                value = shape.get(key)
                if key == "axis":
                    good = good and isinstance(value, list) and len(value) == 3 and all(C.number(v) for v in value)
                else:
                    good = good and C.number(value) and value > 0
        if good and shape["kind"] in ("marker", "heading_glyph"):
            # A marker or a heading glyph stands at a static position or follows a position track: one of the two.
            good = ("position" in shape) != ("position_track_id" in shape)
            if good and "position" in shape:
                good = isinstance(shape["position"], list) and len(shape["position"]) == 3 and all(C.number(v) for v in shape["position"])
            elif good:
                good = drawn_by(shape, "position_track_id", "position", tracks, frames)
        if good and shape["kind"] == "heading_glyph":
            good = drawn_by(shape, "direction_track_id", "direction", tracks, frames)
        if not good:
            report.add("representation.field", f"{file}: the shape at {at} needs an id of its own, a declared entity and frame, a kind of {', '.join(SHAPES)} and that kind's dimensions; a marker or a heading glyph a static position or a position track, not both; a heading glyph its direction track; and each track it follows must record its entity in its frame.", file, at)
            continue
        if shape["kind"] == "capsule":
            unit(report, shape["axis"], 3, file, f"{at}.axis", f"the axis of the shape {shape['representation_id']!r}")
        origin(report, shape.get("origin"), file, f"{at}.origin")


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
    file = run["view"]
    view = package.json_file(file, C.JSON_LIMIT, field=f"{at}.view")
    index = Index(package, run[mine], level, run_id)
    if level == "play":
        check_documents(package, run, at, view)
    if not isinstance(view, dict):
        if view is not None:
            report.add("view.field", f"{file} is not a JSON object.", file)
        return {"run": run_id, "tracks": 0}
    if view.get("format") != C.VIEW_FORMAT:
        first = " That is a format of the first replay path, which this reader does not read." if view.get("format") in C.FIRST_PATH_FORMATS else ""
        report.add("view.format", f"{file} gives the format {view.get('format')!r}, not {C.VIEW_FORMAT}.{first}", file, "format")
        return {"run": run_id, "tracks": 0}
    check_version(report, view, file)
    if view.get("run_id") != run_id:
        report.add("view.run", f"{file} gives the run {view.get('run_id')!r}; the manifest names it for {run_id!r}.", file, "run_id")
    for key, kind in (("time", dict), ("completion", dict), ("coordinates", dict), ("frames", list), ("entities", list), ("relationships", list), ("representations", list), ("streams", list), ("tracks", list), ("events", (list, str)), ("provenance", dict), ("unavailable", list)):
        if not isinstance(view.get(key), kind):
            report.add("view.field", f"{file}: the section {key} is missing or of the wrong type.", file, key)
    check_capabilities(report, view, file)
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
    if not good:
        report.add("view.completion", f"{file}: completion gives a status of {', '.join(C.COMPLETIONS)} and its valid intervals inside the run's time; a complete run has the one interval of the whole run.", file, "completion")
    coordinates = view.get("coordinates") if isinstance(view.get("coordinates"), dict) else {}
    if coordinates.get("handedness") != "right" or coordinates.get("length_unit") not in C.LENGTH_UNITS or coordinates.get("quaternion_order") != C.QUATERNION_ORDER:
        report.add("view.coordinates", f"{file}: coordinates are right-handed, in one of {', '.join(C.LENGTH_UNITS)}, with quaternions as {C.QUATERNION_ORDER}.", file, "coordinates")
    if index.data is None:
        return {"run": run_id, "tracks": 0}
    used, left_limits = {}, set()
    required = set(view.get("required_capabilities") or []) if isinstance(view.get("required_capabilities"), list) else set()
    streams = check_streams(report, view, index, file, used, left_limits)
    entities_known = {entity.get("id") for entity in view.get("entities") or [] if isinstance(entity, dict)}
    tracks, sampled = check_tracks(report, view, index, streams, entities_known, file, used, required, left_limits)
    frames = check_frames(report, view, tracks, file)
    entities, lives = check_entities(report, view, frames, file, required)
    check_lives(report, sampled, lives, file)
    check_shapes(report, view, entities, frames, tracks, file)
    for r, relation in enumerate(view.get("relationships") or []):
        spans = relation.get("intervals") if isinstance(relation, dict) else None
        good = isinstance(relation, dict) and is_text(relation.get("kind")) and relation.get("from") in entities and relation.get("to") in entities
        good = good and isinstance(spans, list) and all(isinstance(span, dict) and C.number(span.get("start_s")) and (span.get("end_s") is None or (C.number(span["end_s"]) and span["start_s"] < span["end_s"])) for span in spans)
        if not good:
            report.add("relationship.field", f"{file}: the relationship at relationships[{r}] needs a kind, two declared entities and its intervals of start_s and end_s.", file, f"relationships[{r}]")
    events, events_file = read_events(package, view, file, run_id)
    check_events(report, events, events_file, view, tracks, entities, streams, start if timed else None, end if timed else None)
    if level == "play":
        for where in machine_paths(view):
            report.add("machine.path", f"{file} holds a path of a machine at {where}.", file, where)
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
        if not (isinstance(entry, dict) and isinstance(entry.get("byte_length"), int) and isinstance(entry.get("sha256"), str)):
            report.add("document.missing", f"{C.MANIFEST_FILE}: the run {run['run_id']!r} does not give the length and SHA-256 of {path}.", C.MANIFEST_FILE, f"{at}.documents")
            continue
        raw = package.file_bytes(path, C.JSON_LIMIT, field=f"{at}.documents")
        if raw is not None and (len(raw) != entry["byte_length"] or C.sha256(raw) != entry["sha256"]):
            report.add("document.digest", f"{path} is not the {entry['byte_length']:,} bytes with the SHA-256 that {C.MANIFEST_FILE} gives.", path, f"{at}.documents")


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
    report = package.report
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
