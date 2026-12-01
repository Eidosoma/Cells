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
entities and their lifetimes, shapes, streams, phase tracks, quantities on entities with their masks (numbers, vectors
and categories), poses, positions, directions, curves in their domains and topology epochs with their material frames
and the quantities on their points, and events), its array index and its data. A track of a kind it does not read yet
is a problem, never passed in silence. Standard library only.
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

if not __package__:  # Run as a file, not as cells.records.spatial_replay_validate: the package is beside it.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cells.records import spatial_replay_contract as C  # noqa: E402
from cells.records.spatial_replay_npy import read_npy  # noqa: E402

SENTENCE_LIMIT = 2_000
# A path of a machine: a home, a mount or another root folder of one, or a drive letter.
MACHINE = re.compile(r"(?<![\w.-])/(?:home|mnt|Users|tmp|var|root|opt|srv)/|(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
# The dimensions of each kind of shape. A marker and a heading glyph also stand at a static position or follow a position
# track, and a heading glyph follows a direction track: it is drawn along the heading, its roll unknown (section 7.3). A
# polyline and a tube follow a curve track: the recorded centerline, the tube of a radius about it (section 8.2).
SHAPES = {"sphere": ("radius",), "capsule": ("axis", "length", "radius"), "marker": (), "axes": ("length",), "heading_glyph": ("length", "radius"), "polyline": (), "tube": ("radius",)}

CODES = {
    # files
    "path.missing": ("problem", "A file the package names is not there."),
    "path.link": ("problem", "A file is a link: a package holds its files itself, and no link is followed."),
    "path.kind": ("problem", "What a path names is not a plain file."),
    "path.form": ("problem", "A path is not relative, or has a `..` part, an empty part or a character outside letters, digits, dot, dash and underscore."),
    "size.cap": ("problem", "A file is larger than this reader's cap for its kind, and is not read."),
    "json.invalid": ("problem", "A document is not UTF-8 JSON, or holds NaN or Infinity."),
    "machine.path": ("problem", "A package holds a path of a machine."),
    # the manifest
    "manifest.format": ("problem", "The manifest's format is not cells.experiment_package@2; a file of the first replay path is named as such."),
    "manifest.version": ("problem", "A document's schema_version is not 2.x.y."),
    "manifest.level": ("problem", "The manifest's level is neither source nor play."),
    "manifest.field": ("problem", "A required field of the manifest is missing or of the wrong type."),
    "manifest.judgement": ("problem", "experiment.judgement does not give `judged` as true or false, or gives an answer without a judgement, or a judgement without one."),
    "manifest.visibility": ("problem", "The manifest's visibility is neither public nor private."),
    "manifest.licence": ("problem", "The manifest states no licence."),
    "manifest.example": ("problem", "The manifest's `example` does not say in words that its numbers are invented."),
    "capability.form": ("problem", "A capability, required or optional, is not written <name>@<major>: a name of lower-case letters, digits and underscores from a letter, and a whole major version from 1."),
    "capability.unknown": ("problem", "A required capability is not one this contract defines; a reserved one is named as reserved."),
    "capability.optional": ("note", "An optional capability is not one this contract defines: what needs it is left out."),
    "capability.undeclared": ("problem", "A run holds a track whose capability it does not require, or an entity born or retired within it and does not require lifetimes@1."),
    "run.entry": ("problem", "A run's entry in the manifest is missing a field, or names both or neither of source_arrays and replay for its level."),
    "run.twice": ("problem", "Two runs of the manifest, or a run and a refused pick, or two refused picks, have one id: a run id stands once across runs and refused."),
    "refused.field": ("problem", "A refused pick's entry is not a run id, a case id and a path inside the package; or its file lies in the folder of a run's view (a refused pick has no view); or two entries name one file."),
    "refused.file": ("problem", "A refused pick's file is not a JSON object under the cap with the entry's run id, the status refused and its reason in words."),
    "document.missing": ("problem", "A play manifest does not give the length and digest of one of a run's documents."),
    "document.digest": ("problem", "A document's bytes are not the length or the SHA-256 the play manifest gives."),
    # a run's view
    "view.format": ("problem", "A run's view is not cells.run_view@2."),
    "view.run": ("problem", "A document's run_id is not the id of the run that names it."),
    "view.field": ("problem", "A required section or field of a view is missing or of the wrong type."),
    "view.time": ("problem", "The run's time range is not two finite numbers in order."),
    "view.completion": ("problem", "The run's completion is not complete, partial or failed with its valid intervals inside the run's time, or a partial run has no valid interval."),
    "view.coordinates": ("problem", "The coordinates are not right-handed with a known length unit and quaternions as x, y, z, w."),
    "frame.id": ("problem", "A frame's id is empty, used twice, or is `world`, which is the root and is never declared."),
    "frame.parent": ("problem", "A frame's parent is not a declared frame or `world`, or the frames form a cycle."),
    "frame.transform": ("problem", "A frame does not have exactly one of a static transform, a pose track and a phase attachment."),
    "frame.track": ("problem", "A frame is driven by a track that is not declared or is of the wrong kind (a heading is never a full pose), or a pose track and the frames it drives do not name each other under one parent."),
    "unit.norm": ("problem", "A unit vector or a unit quaternion, in a document or stored in an array, is further from norm 1 than the contract's bound (a masked direction is exempt)."),
    "entity.id": ("problem", "An entity's id is empty or used twice."),
    "entity.field": ("problem", "An entity's type is not <namespace>.<word>, or its instance kind, lifetime or frame is not valid."),
    "name.reserved": ("problem", "An entity type or an event kind is in the namespace `cells`, the engine's own, and is not a name the engine has registered; or it is in a package whose numbers are invented, which never speaks for the engine."),
    "lifetime.sample": ("problem", "A track gives an entity an unmasked sample at a time outside its lifetime: there is no state outside a life."),
    "relationship.field": ("problem", "A relationship names an entity that is not declared, or its intervals are not valid."),
    "representation.field": ("problem", "A shape's id is used twice, or it names an entity or a frame that is not declared, or its kind or its dimensions are not valid, or a track it follows is not one of the right kind that records its entity in its frame."),
    "origin.kind": ("problem", "An origin is not one of simulated, reconstructed, prescribed, empirical, observed and illustrative."),
    # a view's three declarations of detail (section 10.3)
    "detail.field": ("problem", "A view's detail does not hold exactly its three lists, or an entry of them has no id of its own, no applies_to of the run or of named tracks, entities and shapes, or no words of what it says, or a named field of the wrong type; or a stage is given outside the recording reduction, or a source package states a reduction of the packaging."),
    "detail.applies": ("problem", "A declaration of detail applies to a track, an entity or a shape the view does not declare."),
    "detail.physical": ("problem", "A view with a simulated or reconstructed track declares no physical approximation."),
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
    "quantity.field": ("problem", "A quantity does not say what it means, its unit, whether it is a state, a rate, a total or a category, a category's names, or where it lies (entity or material_point); or a vector does not give its components as x, y, z and a declared frame (or world) they are in."),
    "quantity.category": ("problem", "A categorical quantity stores a number that has no name in its categories (a masked one is exempt)."),
    # curves (sections 8.2, 8.3 and 8.5)
    "domain.field": ("problem", "A domain has no id of its own, a kind this reader does not read, an entity or a frame that is not declared, or topology epochs that are not in time order inside the run without gaps or overlap, each with an id, its start, its end (null: the run's end) and its number of points."),
    "track.epoch": ("problem", "A segment of a track on a curve's points names no epoch of its domain, lies outside its epoch's time, holds another number of points than its epoch, or names another epoch than its curve does in that segment (or its curve has no points there)."),
    "curve.material": ("problem", "A curve's material coordinates are missing where its coordinate needs them (or given where it is the point's index), do not increase strictly (a normalized one: from 0 to 1), or an array over its points does not list the same point ids in the same order."),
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
    "chunk.time": ("problem", "A chunk's time bounds are not the times of its first and last rows, as the same 64-bit numbers; or a static array's chunk, which no time indexes, gives time bounds."),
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


def reserved(report, name, registered, example, what, file, field):
    """A name of the namespaced form in the engine's own namespace is one the engine has registered, and is never in a
    package whose numbers are invented (one whose manifest carries `example`). Said as name.reserved."""
    if name.split(".", 1)[0] != C.ENGINE_NAMESPACE:
        return
    if example:
        report.add("name.reserved", f"{file}: the {what} {name!r} is in the engine's own namespace, and the package's numbers are invented: an example never speaks for the engine.", file, field)
    elif name not in registered:
        report.add("name.reserved", f"{file}: the {what} {name!r} is in the engine's own namespace, and the engine has registered no such name ({', '.join(registered)}).", file, field)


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
        self.failed = set()  # each file that could not be read: said once, when it was first asked for
        self.parsed = {}  # each JSON document read: its data, or None where it is not JSON (said once)
        self.level = None

    # ---- files, capped and never followed through a link

    def file_bytes(self, path, limit, *, field=None, missing="path.missing", cap="size.cap"):
        """A file's bytes by its path in the package, read only where it is a plain file under the cap; else None,
        with the problem said once. `missing=None`: a file that is not there is no problem. `cap`: the code of a file
        over the cap, where a kind of document has its own."""
        if path in self.raw:
            return self.raw[path]
        if path in self.failed:
            return None
        raw = self.read_file(path, limit, field, missing, cap)
        if raw is None:
            self.failed.add(path)
        else:
            self.raw[path] = raw
        return raw

    def read_file(self, path, limit, field, missing, cap):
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
            if stat.S_ISLNK(st.st_mode):
                add("path.link", f"{here.relative_to(full).as_posix()} is a link: a package holds its files itself, and no link is followed.", path, field)
                return None
        if not stat.S_ISREG(st.st_mode):
            add("path.kind", f"{path} is not a file.", path, field)
            return None
        if st.st_size > limit:
            add(cap, f"{path} is {st.st_size:,} bytes, over this reader's cap of {limit:,}: it is not read.", path, field)
            return None
        with open(here, "rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            add(cap, f"{path} grew past this reader's cap of {limit:,} bytes while it was read.", path, field)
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
        try:
            data = json.loads(raw.decode("utf-8"), parse_constant=refuse)
        except UnicodeDecodeError:
            self.report.add(invalid, f"{path} is not UTF-8 text.", path, field)
            return None
        except (ValueError, RecursionError) as error:
            self.report.add(invalid, f"{path} is not JSON ({str(error).splitlines()[0][:120]}).", path, field)
            return None
        self.parsed[path] = data
        for where in machine_paths(data):
            self.report.add("machine.path", f"{path} holds a path of a machine at {where or 'its top'}.", path, where or None)
        return data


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
    if "refused" in data and not isinstance(data["refused"], list):
        report.add("manifest.field", f"{file}: refused is not a list of refused picks.", file, "refused")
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


CATEGORY = r"0|[1-9][0-9]*"  # a category's number, written as a JSON object's key: whole, with no leading zero


def association(track):
    """Where a quantity's values lie: `entity` unless the track says another (a value that is not a word is `entity` here,
    and is said by the quantity's check)."""
    said = track.get("association", "entity")
    return said if isinstance(said, str) else "entity"


def element_axis(track):
    """The axis after `sample` that a track's values and its mask run along: the points of a curve for a curve, its
    material frames and a quantity on its points; the track's entities for every other track."""
    on_points = track.get("kind") in ("curve", "material_frames") or (track.get("kind") == "quantity" and association(track) == "material_point")
    return "point" if on_points else "entity"


def check_quantity(report, track, at, file):
    quantity = track.get("quantity")
    good = isinstance(quantity, dict) and is_text(quantity.get("meaning")) and is_text(quantity.get("unit")) and quantity.get("role") in C.QUANTITY_ROLES
    if good and quantity["role"] == "categorical":
        names = quantity.get("categories")
        good = isinstance(names, dict) and names and all(re.fullmatch(CATEGORY, key) and is_text(value) for key, value in names.items())
    # A vector names its components, x, y and z, and the frame they are in (whether it is declared is held with the frames).
    good = good and ("components" not in quantity or (quantity["components"] == list(C.COMPONENT_AXES["xyz"]) and is_id(quantity.get("basis_frame_id")) and quantity["role"] != "categorical"))
    said = track.get("association", "entity")
    good = good and isinstance(said, str) and said in C.QUANTITY_ASSOCIATIONS
    if not good:
        report.add("quantity.field", f"{file}: the quantity of the track {track.get('track_id')!r} gives its meaning and its unit in words, a role of {', '.join(C.QUANTITY_ROLES)} and where it lies ({' or '.join(C.QUANTITY_ASSOCIATIONS)}); a category names each of its numbers, and a vector (not a category) its components {list(C.COMPONENT_AXES['xyz'])} and its basis frame.", file, f"{at}.quantity")
    if association(track) == "material_point":
        check_on_curve(report, track, at, file)


def check_on_curve(report, track, at, file):
    """A track on a curve's points other than the curve itself names the curve's one entity and its curve track."""
    ids = track.get("entity_ids")
    if not (isinstance(ids, list) and len(ids) == 1 and is_id(track.get("curve_track_id"))):
        report.add("track.field", f"{file}: the {track.get('kind')} track {track.get('track_id')!r} on a curve's points names the curve's one entity and its curve track (curve_track_id); it gives {ids!r} and {track.get('curve_track_id')!r}.", file, at)


def check_curve(report, track, at, file):
    """A curve names its one entity, its domain, and what its material coordinate s is: a length along the curve as it
    was made (with a unit of length), a number from 0 to 1, or the point's place in its epoch."""
    ids, material = track.get("entity_ids"), track.get("material")
    if not (isinstance(ids, list) and len(ids) == 1 and is_id(track.get("domain_id"))):
        report.add("track.field", f"{file}: the curve track {track.get('track_id')!r} names its one entity and its domain (domain_id); it gives {ids!r} and {track.get('domain_id')!r}.", file, at)
    if not (isinstance(material, dict) and material.get("coordinate") in C.MATERIAL_COORDINATES and (material["coordinate"] != "reference_arc_length" or material.get("unit") in C.LENGTH_UNITS)):
        report.add("track.field", f"{file}: the curve track {track.get('track_id')!r} says what its material coordinate is ({', '.join(C.MATERIAL_COORDINATES)}), with a unit of {', '.join(C.LENGTH_UNITS)} for a reference arc length.", file, f"{at}.material")


def quantity_arrays(track):
    """What a quantity's value array is, and the policies it may use: a category is whole numbers and is never
    interpolated; a vector is three 64-bit numbers. Its values run along its entities or a curve's points."""
    quantity = track.get("quantity") if isinstance(track.get("quantity"), dict) else {}
    base = element_axis(track)
    if quantity.get("role") == "categorical":
        return {"value": ((base,), ("uint8", "int32", "uint32"))}, {"value": ("hold", "sample_only")}
    if "components" in quantity:
        return {"value": ((base, "xyz"), ("float64",))}, {"value": ("linear", "hold", "sample_only")}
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
    # A curve's centerline, one place for each of its epoch's points. Its material coordinates are a static array of
    # their own (arrays.material), held with the curve's epochs (check_points), not here.
    "curve": {"arrays": lambda track: ({"points": (("point", "xyz"), ("float64",))}, {"points": ("linear", "hold", "sample_only")}), "check": check_curve},
    "material_frames": {"arrays": lambda track: ({"orientation": (("point", "xyzw"), ("float64",))}, {"orientation": ("slerp", "hold", "sample_only")}), "check": check_on_curve, "unit": ("orientation", False)},
}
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
    """The tracks of a view. Returns (tracks, sampled, points): every track with an id of its own; each sound entry of a
    track whose rows can be read, for the check of lifetimes once the entities are read; and each entry of a track on a
    curve's points, for the check of its epoch and its points once the domains are read (check_points)."""
    tracks, sampled, points = {}, [], []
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
        if capability_of(track) not in required:
            report.add("capability.undeclared", f"{file}: the track {name!r} needs {capability_of(track)}, which the run does not require.", file, f"{at}.kind")
        base = element_axis(track)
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
                if key in used:
                    report.add("array.shared", f"{file}: the array {key!r} is named by {used[key]} and by {where}.", file, where)
                    continue
                used[key] = where
                # The number of a curve's points is its epoch's, held with the epochs (check_points): None here.
                want = [len(times) if times is not None else d["shape"][0]] + [len(ids or []) if axis == "entity" else len(C.COMPONENT_AXES[axis]) if axis in C.COMPONENT_AXES else None for axis in axes]
                fits = d["dtype"] in dtypes and d["axes"] == ["sample", *axes] and all(w is None or w == n for w, n in zip(want, d["shape"]))
                # A component axis lists its components by name, in the contract's order: x, y, z (and w); a point axis
                # lists the ids of the curve's points.
                fits = fits and all(d.get("index_maps", {}).get(axis) == list(C.COMPONENT_AXES[axis]) for axis in axes if axis in C.COMPONENT_AXES)
                fits = fits and all(isinstance(d.get("index_maps", {}).get(axis), list) for axis in axes if axis == "point")
                if not fits:
                    named = "".join(f", its {axis} axis mapped to {list(C.COMPONENT_AXES[axis])}" for axis in axes if axis in C.COMPONENT_AXES)
                    named += ", its point axis mapped to the ids of the points" if "point" in axes else ""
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
            if base == "point":
                points.append({"track": name, "segment": segment, "entry": entry, "fitted": fitted, "complete": len(fitted) == len(roles), "at": here})
            # The rows of a sound entry: its unit rows, its categories, and (once the entities are read) the lifetimes of
            # its entities.
            if not (ruled and ids is not None and times is not None and len(fitted) == len(roles)):
                continue
            rows = {role: index.read(key) for role, key in fitted.items()}
            if any(values is None for values in rows.values()) or any(value > 1 for value in rows.get("validity", ())):
                continue  # what cannot be read, or a mask that is not 0 and 1, is said once above
            first = index.arrays[fitted[next(iter(roles))]]
            places, names = first["shape"][1], first.get("index_maps", {}).get(base, ids)  # the entities, or the points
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
            if base == "point" and mask is not None:
                # The lifetime is the curve's: a row counts as a sample of it where any of its points is unmasked.
                mask = [1 if any(mask[row * places : (row + 1) * places]) else 0 for row in range(len(times))]
            sampled.append({"track": name, "at": here, "ids": ids, "times": times, "left_limit": (track.get("stream_id"), segment) in left_limits, "mask": mask, "role": "validity" if "validity" in rows else next(iter(roles))})
    return tracks, sampled, points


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


def check_events(report, events, file, view, tracks, entities, streams, start, end, example):
    """Each event: its identity, its kind (held to the engine's own names where it is sound), its timing, and that a
    track it breaks is broken at its time, as the same number."""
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
        reserved(report, event["kind"], C.CELLS_EVENT_KINDS, example, "event kind", file, f"{at}.kind")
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
            track = tracks.get(mount.get("track_id")) if isinstance(mount.get("track_id"), str) else None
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
        if not (isinstance(track, dict) and track.get("kind") == "rigid_pose" and isinstance(track.get("track_id"), str) and tracks.get(track["track_id"]) is track):
            continue
        for frame_id in pose_frames(track) or []:
            if frames.get(frame_id, {}).get("pose_track_id") != track["track_id"]:
                report.add("frame.track", f"{file}: the pose track {track['track_id']!r} lists the frame {frame_id!r}, which is {'not driven by it' if frame_id in frames else 'not declared'}.", file, f"tracks[{t}].frame_ids")
    for t, track in enumerate(view.get("tracks") or []):
        # A position or a direction is expressed in a declared frame, or in the world.
        if isinstance(track, dict) and track.get("kind") in ("position", "direction") and tracks.get(track.get("track_id")) is track and is_id(track.get("frame_id")) and track["frame_id"] != "world" and track["frame_id"] not in frames:
            report.add("track.field", f"{file}: the {track['kind']} track {track['track_id']!r} is expressed in the frame {track['frame_id']!r}, which is not declared.", file, f"tracks[{t}].frame_id")
        # A vector quantity's components are in a declared frame, or in the world.
        quantity = track.get("quantity") if isinstance(track, dict) and track.get("kind") == "quantity" and tracks.get(track.get("track_id")) is track else None
        if isinstance(quantity, dict) and "components" in quantity and is_id(quantity.get("basis_frame_id")) and quantity["basis_frame_id"] != "world" and quantity["basis_frame_id"] not in frames:
            report.add("quantity.field", f"{file}: the vector quantity of the track {track['track_id']!r} is in the frame {quantity['basis_frame_id']!r}, which is not declared.", file, f"tracks[{t}].quantity.basis_frame_id")
    return frames


def check_entities(report, view, frames, file, required, example):
    """The entities of a view. Returns (entities, lives): every entity with an id of its own, and the lifetime
    (birth_s, death_s) of each one that is sound. The type of a sound one is held to the engine's own names."""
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
        reserved(report, entity["type"], C.CELLS_ENTITY_TYPES, example, "entity type", file, f"{at}.type")
        lives[name] = (life["birth_s"], life["death_s"])
        # An entity born or retired within the run needs the reader of lifetimes (section 6.2).
        if (life["birth_s"] is not None or life["death_s"] is not None) and C.LIFETIME_CAPABILITY not in required:
            report.add("capability.undeclared", f"{file}: the entity {name!r} has the lifetime [{life['birth_s']!r}, {life['death_s']!r}), which needs {C.LIFETIME_CAPABILITY}, and the run does not require it.", file, f"{at}.lifetime")
    return entities, lives


def check_domains(report, view, entities, frames, file, start, end):
    """The domains of a view (section 8.3): where a curve's points lie, and the topology epochs over which their number
    and meaning stay fixed (section 8.5). Epochs are [start_s, end_s), in time order, each starting where the one before
    ends, inside the run; a null end is the run's end, and only the last has one. Returns {id: domain} of the sound ones."""
    domains, seen = {}, set()
    if not isinstance(view.get("domains"), list):
        return domains  # a required section, said with the others (check_run)
    for d, domain in enumerate(view["domains"]):
        at = f"domains[{d}]"
        if not (isinstance(domain, dict) and is_id(domain.get("domain_id")) and domain["domain_id"] not in seen):
            report.add("domain.field", f"{file}: the domain at {at} has no id of its own.", file, at)
            continue
        seen.add(domain["domain_id"])
        epochs, names = domain.get("epochs"), set()
        good = domain.get("kind") in C.DOMAIN_KINDS and isinstance(domain.get("entity_id"), str) and domain["entity_id"] in entities and isinstance(domain.get("frame_id"), str) and (domain["frame_id"] == "world" or domain["frame_id"] in frames)
        good = good and isinstance(epochs, list) and len(epochs) > 0
        for k, epoch in enumerate(epochs if good else []):
            count = epoch.get("point_count") if isinstance(epoch, dict) else None
            good = isinstance(epoch, dict) and is_id(epoch.get("epoch_id")) and epoch["epoch_id"] not in names and C.number(epoch.get("start_s")) and "end_s" in epoch
            good = good and (epoch["end_s"] is None or (C.number(epoch["end_s"]) and epoch["start_s"] < epoch["end_s"])) and isinstance(count, int) and not isinstance(count, bool) and count >= 2
            # In order with no gap and no overlap: each starts where the one before ends, as the same number.
            good = good and (k == 0 or C.same_time(epoch["start_s"], epochs[k - 1]["end_s"])) and (epoch["end_s"] is not None or k == len(epochs) - 1)
            good = good and (start is None or (start <= epoch["start_s"] and (epoch["end_s"] is None or epoch["end_s"] <= end)))
            if not good:
                break
            names.add(epoch["epoch_id"])
        if not good:
            report.add("domain.field", f"{file}: the domain {domain['domain_id']!r} needs a kind of {', '.join(C.DOMAIN_KINDS)}, a declared entity and frame, and its topology epochs in time order inside the run with no gap and no overlap, each with an id of its own, start_s, end_s (null: the run's end, the last only) and a point_count of at least 2.", file, at)
            continue
        domains[domain["domain_id"]] = domain
    return domains


def inside_epoch(support, epoch):
    """Whether a stream segment's support lies inside an epoch [start_s, end_s): a support that excludes its end (it ends in
    a left-limit sample, the state just before that time) may end where the epoch ends; a null end is the run's end."""
    if epoch["start_s"] > support["start_s"]:
        return False
    if epoch["end_s"] is None:
        return True
    return support["end_s"] < epoch["end_s"] or (not support["end_inclusive"] and support["end_s"] == epoch["end_s"])


def check_points(report, view, index, tracks, points, domains, file, used):
    """The entries of tracks on a curve's points, against the curve's domain (sections 8.2 and 8.5). Each entry of a
    curve names an epoch of its domain, lies inside that epoch's time, and holds its number of points; the material
    coordinates of a curve (unless they are the points' index) are a static array of their own, strictly increasing, for
    the same points as its centerline. A material frame or a quantity on the points names its curve, on the same stream,
    and in each segment the curve's epoch and the curve's point ids in the same order. A domain that is not sound is
    said once, of the domain; an entry of a curve that is not sound is said once, of the curve."""
    supports = {}
    for stream in view.get("streams") or []:
        for segment in stream.get("segments", []) if isinstance(stream, dict) and isinstance(stream.get("segments"), list) else []:
            support = segment.get("support") if isinstance(segment, dict) else None
            if is_id(stream.get("stream_id")) and is_id(segment.get("segment_id")) and isinstance(support, dict) and C.number(support.get("start_s")) and C.number(support.get("end_s")) and isinstance(support.get("end_inclusive"), bool):
                supports[(stream.get("stream_id"), segment.get("segment_id"))] = support
    point_ids = lambda key: index.arrays[key].get("index_maps", {}).get("point")  # noqa: E731
    place = {}  # each track's place in the view's list, for the field a problem names
    for t, track in enumerate(view.get("tracks") or []):
        if isinstance(track, dict) and is_id(track.get("track_id")):
            place.setdefault(track["track_id"], f"tracks[{t}]")
    # The curves: each one's domain, and the point ids and the epoch of each of its sound entries.
    domain_of, sound, epoch_of = {}, {}, {}
    for name, track in tracks.items():
        if track.get("kind") != "curve" or not isinstance(track.get("entity_ids"), list) or len(track["entity_ids"]) != 1 or not is_id(track.get("domain_id")):
            continue  # said by the curve's own check
        domain = domains.get(track["domain_id"])
        if domain is None:
            if not any(isinstance(item, dict) and item.get("domain_id") == track["domain_id"] for item in view.get("domains") or [] if isinstance(view.get("domains"), list)):
                report.add("track.field", f"{file}: the curve track {name!r} lies in the domain {track['domain_id']!r}, which is not declared.", file, f"{place[name]}.domain_id")
            continue
        if domain["entity_id"] != track["entity_ids"][0]:
            report.add("track.field", f"{file}: the curve track {name!r} is of {track['entity_ids'][0]!r}, and its domain {domain['domain_id']!r} of {domain['entity_id']!r}.", file, f"{place[name]}.domain_id")
            continue
        domain_of[name] = domain
    for item in points:
        name, segment, entry, at = item["track"], item["segment"], item["entry"], item["at"]
        track = tracks[name]
        if track.get("kind") != "curve":
            continue
        sound[(name, segment)] = None
        domain, material = domain_of.get(name), track.get("material")
        if domain is None or not item["complete"] or not (isinstance(material, dict) and material.get("coordinate") in C.MATERIAL_COORDINATES):
            continue
        epochs = {epoch["epoch_id"]: epoch for epoch in domain["epochs"]}
        epoch = epochs.get(entry.get("topology_epoch")) if isinstance(entry.get("topology_epoch"), str) else None
        if epoch is None:
            report.add("track.epoch", f"{file}: the curve track {name!r} names the epoch {entry.get('topology_epoch')!r} for {segment!r}, which its domain {domain['domain_id']!r} does not have ({sorted(epochs)}).", file, f"{at}.topology_epoch")
            continue
        support = supports.get((track.get("stream_id"), segment))
        if support is not None and not inside_epoch(support, epoch):
            report.add("track.epoch", f"{file}: the segment {segment!r} of the curve track {name!r} runs from {float(support['start_s'])!r} to {float(support['end_s'])!r}{'' if support['end_inclusive'] else ' (its end excluded)'}, outside its epoch {epoch['epoch_id']!r}, [{float(epoch['start_s'])!r}, {epoch['end_s']!r}).", file, f"{at}.topology_epoch")
            continue
        reference = material_ids(report, index, track, entry, item, file, used, point_ids)
        if reference is None:
            continue
        if len(reference) != epoch["point_count"]:
            report.add("track.epoch", f"{file}: the curve track {name!r} holds {len(reference)} points in {segment!r}, and its epoch {epoch['epoch_id']!r} has {epoch['point_count']}.", file, f"{at}.arrays")
            continue
        wrong = next(((role, key) for role, key in item["fitted"].items() if point_ids(key) != reference), None)
        if wrong:
            report.add("curve.material", f"{file}: the array {wrong[1]!r} of the curve track {name!r} lists its points as {point_ids(wrong[1])!r}, and its material coordinates as {reference!r}: the same ids in the same order.", file, f"{at}.arrays.{wrong[0]}")
            continue
        sound[(name, segment)], epoch_of[(name, segment)] = reference, epoch["epoch_id"]
    # The tracks that lie on a curve's points: its material frames, and quantities on them.
    on_curve = set()
    for name, track in tracks.items():
        if not (track.get("kind") == "material_frames" or (track.get("kind") == "quantity" and association(track) == "material_point")) or not is_id(track.get("curve_track_id")):
            continue
        curve = tracks.get(track["curve_track_id"])
        if not (isinstance(curve, dict) and curve.get("kind") == "curve" and curve.get("entity_ids") == track.get("entity_ids") and curve.get("stream_id") == track.get("stream_id")):
            report.add("track.field", f"{file}: the {track.get('kind')} track {name!r} lies on the curve track {track['curve_track_id']!r}, which is not a declared curve track of the same entity on the same stream.", file, f"{place[name]}.curve_track_id")
            continue
        on_curve.add(name)
    for item in points:
        name, segment, entry, at = item["track"], item["segment"], item["entry"], item["at"]
        if name not in on_curve or not item["complete"]:
            continue
        curve = tracks[name]["curve_track_id"]
        if curve not in domain_of:
            continue  # the curve's domain is said of the curve
        if (curve, segment) not in sound:
            report.add("track.epoch", f"{file}: the track {name!r} gives values on the points of {curve!r} in {segment!r}, where that curve has no points.", file, at)
            continue
        reference = sound[(curve, segment)]
        if reference is None:
            continue  # the curve's entry is not sound, which is said of the curve
        if entry.get("topology_epoch") != epoch_of[(curve, segment)]:
            report.add("track.epoch", f"{file}: the track {name!r} names the epoch {entry.get('topology_epoch')!r} for {segment!r}, and its curve {curve!r} names {epoch_of[(curve, segment)]!r} there.", file, f"{at}.topology_epoch")
            continue
        wrong = next(((role, key) for role, key in item["fitted"].items() if point_ids(key) != reference), None)
        if wrong:
            report.add("curve.material", f"{file}: the array {wrong[1]!r} of the track {name!r} lists its points as {point_ids(wrong[1])!r}, and its curve {curve!r} as {reference!r} in {segment!r}: the same ids in the same order.", file, f"{at}.arrays.{wrong[0]}")


def material_ids(report, index, track, entry, item, file, used, point_ids):
    """The ids of a curve entry's points as its material coordinates give them (as its centerline gives them where the
    coordinate is the point's index), with the static array of the coordinates held to the contract; None where they
    cannot be had, with the problem said."""
    name, segment, at = item["track"], item["segment"], item["at"]
    coordinate = track["material"]["coordinate"]
    key = entry["arrays"].get("material") if isinstance(entry.get("arrays"), dict) else None
    where = f"{at}.arrays.material"
    if coordinate == "index":
        if key is not None:
            report.add("curve.material", f"{file}: the curve track {name!r} counts its points by their index, and names material coordinates {key!r} in {segment!r}: an index has no array.", file, where)
            return None
        return point_ids(item["fitted"]["points"])
    if key is None:
        report.add("curve.material", f"{file}: the curve track {name!r} gives no material coordinates (arrays.material) in {segment!r}, which its coordinate {coordinate!r} needs.", file, where)
        return None
    if isinstance(key, str) and key in index.broken:
        return None
    d = index.arrays.get(key) if isinstance(key, str) else None
    if d is None:
        report.add("track.array", f"{file}: the curve track {name!r} names the array {key!r} as its material coordinates in {segment!r}, which is not declared.", file, where)
        return None
    if key in used:
        report.add("array.shared", f"{file}: the array {key!r} is named by {used[key]} and by {where}.", file, where)
        return None
    used[key] = where
    if d["dtype"] != "float64" or d["axes"] != ["point"] or not isinstance(d.get("index_maps", {}).get("point"), list):
        report.add("track.array", f"{file}: the array {key!r} is {d['dtype']} {d['axes']} {d['shape']}; the material coordinates of the curve track {name!r} in {segment!r} are a static float64 array over ['point'], its point axis mapped to the ids of the points.", file, where)
        return None
    for k, chunk in enumerate(d["chunks"]):
        if "time_min_s" in chunk or "time_max_s" in chunk:
            report.add("chunk.time", f"{index.file}: chunk {k} of the static array {key!r} gives time bounds; no time indexes it.", index.file, f"arrays.{key}.chunks[{k}]")
            return None
    values = index.read(key)
    if values is not None:
        increasing = all(b > a for a, b in zip(values, values[1:]))
        if not increasing or (coordinate == "normalized" and not all(0.0 <= value <= 1.0 for value in values)):
            report.add("curve.material", f"{file}: the material coordinates {key!r} of the curve track {name!r} in {segment!r} {'do not increase strictly' if not increasing else 'are normalized and leave the range from 0 to 1'}.", file, where)
    return d["index_maps"]["point"]


def drawn_by(shape, key, kind, tracks, frames):
    """Whether a shape's track (named at `key`) is a declared track of `kind` that records the shape's entity in the
    shape's frame. A track expressed in a frame that is not declared is said once, of the track (track.field)."""
    track = tracks.get(shape.get(key)) if isinstance(shape.get(key), str) else None
    if not (isinstance(track, dict) and track.get("kind") == kind and isinstance(track.get("entity_ids"), list) and shape["entity_id"] in track["entity_ids"]):
        return False
    return track.get("frame_id") == shape["frame_id"] or not (track.get("frame_id") == "world" or track.get("frame_id") in frames)


def follows_curve(shape, tracks, domains):
    """Whether a polyline's or a tube's curve_track_id is a curve track of the shape's entity whose domain is in the
    shape's frame. A domain that is not sound or not declared is said once, of the domain or the curve."""
    track = tracks.get(shape.get("curve_track_id")) if isinstance(shape.get("curve_track_id"), str) else None
    if not (isinstance(track, dict) and track.get("kind") == "curve" and track.get("entity_ids") == [shape["entity_id"]]):
        return False
    domain = domains.get(track.get("domain_id")) if isinstance(track.get("domain_id"), str) else None
    return domain is None or domain["frame_id"] == shape["frame_id"]


def check_shapes(report, view, entities, frames, tracks, domains, file):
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
        if good and shape["kind"] in ("polyline", "tube"):
            good = follows_curve(shape, tracks, domains)
        if not good:
            report.add("representation.field", f"{file}: the shape at {at} needs an id of its own, a declared entity and frame, a kind of {', '.join(SHAPES)} and that kind's dimensions; a marker or a heading glyph a static position or a position track, not both; a heading glyph its direction track; a polyline or a tube the curve track of its entity; and each track it follows must record its entity in its frame.", file, at)
            continue
        if shape["kind"] == "capsule":
            unit(report, shape["axis"], 3, file, f"{at}.axis", f"the axis of the shape {shape['representation_id']!r}")
        origin(report, shape.get("origin"), file, f"{at}.origin")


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
    if "stage" in entry:
        if name != "recording_reduction":
            return "gives a stage, which only a recording reduction has"
        if entry["stage"] not in C.DETAIL_STAGES:
            return f"gives the stage {entry['stage']!r}, which is not one of {', '.join(C.DETAIL_STAGES)}"
        if entry["stage"] == "packaging" and level == "source":
            return "states a reduction of the packaging in a source package, which no packager has made"
    return None


def check_detail(report, view, file, level):
    """A view's three declarations of detail (section 10.3): each entry's form, what it applies to among the view's own
    tracks, entities and shapes, and a physical approximation wherever a track is simulated or reconstructed."""
    detail = view.get("detail")
    if not isinstance(detail, dict):
        return  # a required section, said with the others (check_run)
    if set(detail) != set(C.DETAIL) or not all(isinstance(detail[name], list) for name in C.DETAIL):
        report.add("detail.field", f"{file}: detail holds exactly the three lists {', '.join(C.DETAIL)}, each a list (it may be empty).", file, "detail")
        return
    # The ids as the view declares them; an id that is not a string declares nothing (it is said by its own check).
    listed = lambda section, key: {item[key] for item in view.get(section) or [] if isinstance(item, dict) and isinstance(item.get(key), str)} if isinstance(view.get(section), list) else set()  # noqa: E731
    declared = {"tracks": listed("tracks", "track_id"), "entities": listed("entities", "id"), "representations": listed("representations", "representation_id")}
    seen = set()
    for name in C.DETAIL:
        for k, entry in enumerate(detail[name]):
            at = f"detail.{name}[{k}]"
            wrong = detail_entry(entry, name, seen, level)
            if wrong:
                report.add("detail.field", f"{file}: the entry at {at} {wrong}.", file, at)
                continue
            seen.add(entry["id"])
            if entry["applies_to"] == "run":
                continue
            stray = next(((key, item) for key, names in entry["applies_to"].items() for item in names if item not in declared[key]), None)
            if stray:
                what = {"tracks": "track", "entities": "entity", "representations": "shape"}.get(stray[0], stray[0])
                report.add("detail.applies", f"{file}: the entry {entry['id']!r} of {name} applies to the {what} {stray[1]!r}, which the view does not declare.", file, f"{at}.applies_to.{stray[0]}")
    physical = [track.get("track_id") for track in view.get("tracks") or [] if isinstance(track, dict) and isinstance(track.get("origin"), dict) and track["origin"].get("kind") in C.DETAIL_PHYSICAL_ORIGINS] if isinstance(view.get("tracks"), list) else []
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
    for key, kind in (("time", dict), ("completion", dict), ("coordinates", dict), ("frames", list), ("entities", list), ("relationships", list), ("representations", list), ("domains", list), ("streams", list), ("tracks", list), ("events", (list, str)), ("provenance", dict), ("unavailable", list), ("detail", dict)):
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
    # A partial run has state somewhere; a failed one may have none.
    good = good and (completion.get("status") != "partial" or len(spans) >= 1)
    if not good:
        report.add("view.completion", f"{file}: completion gives a status of {', '.join(C.COMPLETIONS)} and its valid intervals inside the run's time; a complete run has the one interval of the whole run, and a partial run at least one.", file, "completion")
    coordinates = view.get("coordinates") if isinstance(view.get("coordinates"), dict) else {}
    if coordinates.get("handedness") != "right" or coordinates.get("length_unit") not in C.LENGTH_UNITS or coordinates.get("quaternion_order") != C.QUATERNION_ORDER:
        report.add("view.coordinates", f"{file}: coordinates are right-handed, in one of {', '.join(C.LENGTH_UNITS)}, with quaternions as {C.QUATERNION_ORDER}.", file, "coordinates")
    check_detail(report, view, file, level)
    if index.data is None:
        return {"run": run_id, "tracks": 0}
    used, left_limits = {}, set()
    required = set(view.get("required_capabilities") or []) if isinstance(view.get("required_capabilities"), list) else set()
    streams = check_streams(report, view, index, file, used, left_limits)
    entities_known = {entity["id"] for entity in view.get("entities") or [] if isinstance(entity, dict) and isinstance(entity.get("id"), str)}
    tracks, sampled, points = check_tracks(report, view, index, streams, entities_known, file, used, required, left_limits)
    frames = check_frames(report, view, tracks, file)
    example = "example" in manifest  # an example, whose numbers are invented, never speaks for the engine
    entities, lives = check_entities(report, view, frames, file, required, example)
    domains = check_domains(report, view, entities, frames, file, start if timed else None, end if timed else None)
    check_points(report, view, index, tracks, points, domains, file, used)
    check_lives(report, sampled, lives, file)
    check_shapes(report, view, entities, frames, tracks, domains, file)
    for r, relation in enumerate(view.get("relationships") or []):
        spans = relation.get("intervals") if isinstance(relation, dict) else None
        good = isinstance(relation, dict) and is_text(relation.get("kind")) and relation.get("from") in entities and relation.get("to") in entities
        good = good and isinstance(spans, list) and all(isinstance(span, dict) and C.number(span.get("start_s")) and (span.get("end_s") is None or (C.number(span["end_s"]) and span["start_s"] < span["end_s"])) for span in spans)
        if not good:
            report.add("relationship.field", f"{file}: the relationship at relationships[{r}] needs a kind, two declared entities and its intervals of start_s and end_s.", file, f"relationships[{r}]")
    events, events_file = read_events(package, view, file, run_id)
    check_events(report, events, events_file, view, tracks, entities, streams, start if timed else None, end if timed else None, example)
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
        if not (isinstance(entry, dict) and isinstance(entry.get("byte_length"), int) and isinstance(entry.get("sha256"), str)):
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
        if level == "play":
            listed = entry.get("documents") if isinstance(entry.get("documents"), dict) else {}
            stated = listed.get(path)
            if not (isinstance(stated, dict) and isinstance(stated.get("byte_length"), int) and isinstance(stated.get("sha256"), str)):
                report.add("document.missing", f"{file}: the refused pick {run_id!r} does not give the length and SHA-256 of {path}.", file, f"{at}.documents")
            else:
                raw = package.file_bytes(path, C.JSON_LIMIT, field=f"{at}.file", cap="refused.file")
                if raw is not None and (len(raw) != stated["byte_length"] or C.sha256(raw) != stated["sha256"]):
                    report.add("document.digest", f"{path} is not the {stated['byte_length']:,} bytes with the SHA-256 that {file} gives.", path, f"{at}.documents")
        data = package.json_file(path, C.JSON_LIMIT, field=f"{at}.file", cap="refused.file", invalid="refused.file")
        if data is not None and not (isinstance(data, dict) and data.get("run_id") == run_id and data.get("status") == "refused" and is_text(data.get("reason"))):
            report.add("refused.file", f"{path} is not an object with the refused pick's run id ({run_id!r}), the status refused and its reason in words.", path)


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
        if package.level == "play":
            # What the packager says it did, where it is there: a JSON document of the package too.
            package.json_file(C.REPORT_FILE, C.JSON_LIMIT, missing=None)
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
