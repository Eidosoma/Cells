#!/usr/bin/env python3
"""Write the name registry and the JSON Schemas of the spatial replay contract, v2, from its name table.

    python3 -I tools/replay_schema.py --write      write the files under schema/spatial_replay/
    python3 -I tools/replay_schema.py --check      exit 1, naming each committed file that is not what --write writes

The files (schema/SPATIAL_REPLAY.md is the readable contract; tests/spatial_replay.test.mjs holds them):
  * registry.json: the whole name table, `names()` of tools/lib/replay_contract.py, as the contract's own JSON bytes.
  * One JSON Schema (draft 2020-12) for each document of a package: experiment_package, run_view, source_arrays,
    replay, events and refused (.schema.json each).

Every name, pattern and limit comes from the name table (tools/lib/replay_contract.py) or from the tables the tools'
validator keeps beside it (tools/check_replay_package.py: the kinds of track with their arrays and policies, the kinds
of shape with their dimensions, a category's number): nothing is copied here. A schema states the structure of one
document: types, required fields, names and forms. What needs an array's values or another document (a declared id,
a time on a boundary, a digest) only the validators hold, and each schema says so. A schema refuses a document only
where a validator that reads its level refuses it, or stops on it; where the two validators differ, it follows the
stricter one, except where JSON Schema cannot tell what they tell apart (1.0 from 1; which characters are white
space), and there it is looser than both.

The same name table gives the same bytes. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_replay_package as checker  # noqa: E402
from lib import replay_contract as C  # noqa: E402

OUT = HERE.parent / "schema" / "spatial_replay"
DRAFT = "https://json-schema.org/draft/2020-12/schema"
WRITTEN = "Written by tools/replay_schema.py from the name table (tools/lib/replay_contract.py) and the validator's tables (tools/check_replay_package.py); do not edit by hand. schema/SPATIAL_REPLAY.md is the readable contract."
REST = "The validators (tools/check_replay_package.py at both levels, src/spatial/check.js and src/spatial/package.js at the play level) hold the rest: every rule that needs an array's values or another document, such as an id that is declared, a time that is a boundary, or a length and a digest."

# The forms the validators hold with regular expressions of their own (check_replay_package.py, check_version and
# read_manifest), anchored here as JSON Schema's ECMA patterns.
VERSION = r"^2\.\d+\.\d+$"
CREATED = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"


def ref(name):
    return {"$ref": f"#/$defs/{name}"}


def obj(required=(), properties=None, **more):
    out = {"type": "object"}
    if required:
        out["required"] = list(required)
    if properties:
        out["properties"] = properties
    out.update(more)
    return out


def array_of(item, **more):
    return {"type": "array", "items": item, **more}


def when(condition, then, otherwise=None):
    out = {"if": condition, "then": then}
    if otherwise is not None:
        out["else"] = otherwise
    return out


def has(field, schema):
    """A condition: the field is there and fits `schema`."""
    return {"required": [field], "properties": {field: schema}}


def common_defs():
    """The small forms every document uses."""
    return {
        "words": {"description": "Words: a string that is not blank. The validators refuse white space alone, each by its own test of white space (Python's str.strip, JavaScript's String.prototype.trim); this schema refuses the empty string only.", "type": "string", "minLength": 1},
        "id": {"description": "An id of the contract's form: letters and digits, joined by single dots, underscores or hyphens.", "type": "string", "pattern": C.ID_PATTERN},
        "path": {"description": "A path inside the package: relative, with forward slashes, no `.` or `..` part, no empty part, no drive letter, and only letters, digits, dot, dash and underscore.", "type": "string", "pattern": C.PATH_PATTERN},
        "namespaced": {"description": "<namespace>.<word>: two parts of lower-case letters, digits and underscores, each from a letter, with one dot between them.", "type": "string", "pattern": C.NAMESPACED_PATTERN},
        "number": {"description": "A number. JSON holds no NaN or Infinity, and the validators refuse a document that writes one.", "type": "number"},
        "number_or_null": {"type": ["number", "null"]},
        "count": {"description": "A whole number from 0. The Python validator also refuses a number written with a decimal point or an exponent (1.0, 1e0); JSON Schema, as the JavaScript reader, cannot tell 1.0 from 1.", "type": "integer", "minimum": 0},
        "digest": {"description": "A SHA-256 as 64 lower-case hexadecimal digits.", "type": "string", "pattern": C.SHA256_PATTERN},
        "version": {"description": "The schema version: 2.x.y. A digit here is 0 to 9 (the Python validator's \\d also takes the digits of other scripts).", "type": "string", "pattern": VERSION},
        "required_capabilities": {"description": "Capabilities a reader must have: each one this contract defines (a reserved one is refused by name).", **array_of({"enum": list(C.CAPABILITIES)})},
        "optional_capabilities": {"description": "Capabilities a reader may lack: each written <name>@<major>; one the contract does not define is a note, and what needs it is left out.", **array_of({"type": "string", "pattern": C.CAPABILITY_PATTERN})},
        "origin": {"description": "Where a track, a frame, a shape or an event comes from.", **obj(["kind"], {"kind": {"enum": list(C.ORIGINS)}})},
        "triple": {"type": "array", "items": ref("number"), "minItems": 3, "maxItems": 3},
        "quad": {"type": "array", "items": ref("number"), "minItems": 4, "maxItems": 4},
        "rigid": {"description": "A static rigid transform: a position in the parent frame and a unit quaternion x, y, z, w (its norm is held by the validators).", **obj(["position", "orientation"], {"position": ref("triple"), "orientation": ref("quad")})},
        "document": {"description": "The length and the SHA-256 of one document's exact bytes.", **obj(["byte_length", "sha256"], {"byte_length": ref("count"), "sha256": ref("digest")})},
    }


def engine_name(registered):
    """A namespaced name in the engine's own namespace is one the engine has registered (in a package with `example`,
    none is allowed: that needs the manifest, and is the validators')."""
    return when({"type": "string", "pattern": f"^{re.escape(C.ENGINE_NAMESPACE)}\\."}, {"enum": list(registered)})


def refs_in(data):
    """The names of the definitions a part of a schema refers to, directly."""
    if isinstance(data, dict):
        found = {data["$ref"].rsplit("/", 1)[1]} if isinstance(data.get("$ref"), str) else set()
        return found.union(*(refs_in(value) for value in data.values()))
    if isinstance(data, list):
        return set().union(*(refs_in(value) for value in data))
    return set()


def schema(title, description, defs, body):
    """One schema file: its body, and the definitions it reaches (no other), in the order they were written."""
    reached, todo = set(), refs_in(body)
    while todo:
        name = todo.pop()
        reached.add(name)
        todo |= refs_in(defs[name]) - reached
    return {"$schema": DRAFT, "title": title, "$comment": WRITTEN, "description": f"{description} {REST}", **body, "$defs": {name: value for name, value in defs.items() if name in reached}}


# ---------------------------------------------------------------- the manifest


def manifest_schema():
    defs = common_defs()
    judgement = obj(
        ["judged"],
        {"judged": {"type": "boolean"}},
        **when(has("judged", {"const": True}), {"required": ["answer"], "properties": {"answer": ref("words")}}, {"properties": {"answer": {"description": "An experiment that is not judged has no answer: absent or null.", "type": "null"}}}),
    )
    experiment = obj(
        ["id", "title", "question", "description", "status", "judgement"],
        {
            "id": ref("id"),
            "title": ref("words"),
            "question": ref("words"),
            "description": ref("words"),
            "status": ref("words"),
            "group": ref("id"),
            "judgement": judgement,
        },
    )
    run = obj(
        ["run_id", "case_id", "label", "view"],
        {
            "run_id": ref("id"),
            "case_id": ref("id"),
            "label": ref("words"),
            "view": ref("path"),
            "source_arrays": ref("path"),
            "replay": ref("path"),
            "documents": {"description": "At the play level, an object: each JSON document of the run by its path in the package (its view, its index, and each document the view names), with its length and digest. The validators look up the paths they want and read no other entry, and read none at the source level."},
        },
    )
    refused = obj(
        ["run_id", "case_id", "file"],
        {
            "run_id": ref("id"),
            "case_id": ref("id"),
            "file": ref("path"),
            "documents": {"description": "At the play level, an object: the refused pick's file by its path, with its length and digest. The validators look up that path and read no other entry, and read none at the source level."},
        },
    )
    source, play = C.LEVELS
    body = obj(
        ["format", "schema_version", "level", "experiment", "subjects", "runs", "provenance", "visibility", "licence", "required_capabilities", "optional_capabilities", "created_utc"],
        {
            "format": {"const": C.PACKAGE_FORMAT},
            "schema_version": ref("version"),
            "level": {"enum": list(C.LEVELS)},
            "experiment": experiment,
            "example": {"description": "The package's numbers are invented: `says` gives that in words.", **obj(["says"], {"says": ref("words")})},
            "subjects": array_of(obj(["id", "label"], {"id": ref("id"), "label": ref("words")})),
            "runs": array_of(run, minItems=1),
            "refused": array_of(refused),
            "provenance": {"type": "object"},
            "visibility": {"enum": list(C.VISIBILITIES)},
            "licence": ref("words"),
            "required_capabilities": ref("required_capabilities"),
            "optional_capabilities": ref("optional_capabilities"),
            "created_utc": {"description": "The time the producer finalized the source package, as 2026-11-30T00:00:00Z. A digit here is 0 to 9 (the Python validator's \\d also takes the digits of other scripts).", "type": "string", "pattern": CREATED},
        },
        allOf=[
            when(has("level", {"const": source}), {"properties": {"runs": {"items": {"required": ["source_arrays"], "properties": {"replay": False}}}}}),
            when(has("level", {"const": play}), {"properties": {"runs": {"items": {"required": ["replay", "documents"], "properties": {"source_arrays": False, "documents": {"type": "object"}}}}, "refused": {"items": {"required": ["documents"], "properties": {"documents": {"type": "object"}}}}}}),
        ],
    )
    return schema(f"{C.PACKAGE_FORMAT}: the manifest of a spatial replay package, at either level", f"{C.MANIFEST_FILE} at the package's top.", defs, body)


# ---------------------------------------------------------------- a run's view


def interpolation_of(roles, policies):
    """An entry's `interpolation`: one allowed policy for each array of the track, under the array's name, and a largest
    gap with its basis wherever one of them interpolates."""
    out = obj(list(policies), {role: {"enum": list(allowed)} for role, allowed in policies.items()})
    moving = [has(role, {"enum": [policy for policy in allowed if policy in checker.INTERPOLATED]}) for role, allowed in policies.items() if any(policy in checker.INTERPOLATED for policy in allowed)]
    if moving:
        out.update(when({"anyOf": moving}, {"required": ["max_gap_s", "basis"], "properties": {"max_gap_s": {"type": "number", "exclusiveMinimum": 0}, "basis": ref("words")}}))
    return out


def entries_of(roles, policies, epoch=False):
    """The entries of a track of one kind: the arrays it names (and an optional mask, `validity`) and their policies."""
    arrays = obj(list(roles), {**{role: {"type": "string"} for role in roles}, "validity": {"type": "string"}})
    entry = obj(["arrays", "interpolation"] + (["topology_epoch"] if epoch else []), {"arrays": arrays, "interpolation": interpolation_of(roles, policies)})
    if epoch:
        entry["properties"]["topology_epoch"] = {"type": "string"}
    return {"properties": {"segments": {"items": entry}}}


def track_schema():
    """A track: what every kind gives, then each kind's own fields and arrays, from the validator's table (TRACKS)."""
    base = obj(
        ["track_id", "kind", "entity_ids", "stream_id", "origin"],
        {
            "track_id": ref("id"),
            "kind": {"enum": list(C.TRACK_KINDS)},
            "entity_ids": {"type": "array", "items": ref("words"), "minItems": 1, "uniqueItems": True},
            "stream_id": ref("id"),
            "segments": {
                "description": "One entry for each segment of the track's stream in which it has data. The validators read a value that is not a list as no entries.",
                "items": obj(["segment_id"], {"segment_id": ref("id"), "support": False, "arrays": {"type": "object", "properties": {"time": False}}, "interpolation": {"type": "object"}, "topology_epoch": {}}),
            },
            "origin": ref("origin"),
        },
    )
    kinds = []

    def kind(name, then):
        kinds.append(when(has("kind", {"const": name}), then))

    def roles(sample):
        arrays, policies = checker.TRACKS[sample["kind"]]["arrays"](sample)
        return list(arrays), policies

    # A phase, in radians and unwrapped, with its zero in words and optional words for its two directions.
    kind("phase", {
        "required": ["unit", "unwrapped", "zero_definition"],
        "properties": {
            "unit": {"const": "rad"},
            "unwrapped": {"const": True},
            "zero_definition": ref("words"),
            "direction_words": {"anyOf": [{"type": "null"}, obj(["positive", "negative", "seen_from"], {"positive": ref("words"), "negative": ref("words"), "seen_from": ref("words")})]},
        },
        "allOf": [entries_of(*roles({"kind": "phase"}))],
    })
    # A quantity: a number, a vector of x, y and z, or a category; on entities or on a curve's points.
    categorical, point = "categorical", "material_point"
    assert categorical in C.QUANTITY_ROLES and point in C.QUANTITY_ASSOCIATIONS
    number_roles = roles({"kind": "quantity", "quantity": {"role": "state"}})
    category_roles = roles({"kind": "quantity", "quantity": {"role": categorical}})
    vector_roles = roles({"kind": "quantity", "quantity": {"role": "state", "components": list(C.COMPONENT_AXES["xyz"])}})
    assert number_roles[1] == vector_roles[1], "a vector quantity has the policies of a number"
    # A category's names are held only where the role is categorical, and a basis frame only where there are components.
    quantity = obj(
        ["meaning", "unit", "role"],
        {"meaning": ref("words"), "unit": ref("words"), "role": {"enum": list(C.QUANTITY_ROLES)}, "components": {"const": list(C.COMPONENT_AXES["xyz"])}},
        allOf=[
            when(has("role", {"const": categorical}), {"required": ["categories"], "properties": {"categories": {"type": "object", "minProperties": 1, "propertyNames": {"pattern": f"^({checker.CATEGORY})$"}, "additionalProperties": ref("words")}, "components": False}}),
            when({"required": ["components"]}, {"required": ["basis_frame_id"], "properties": {"basis_frame_id": ref("id")}}),
        ],
    )
    kind("quantity", {
        "required": ["quantity"],
        "properties": {"quantity": quantity, "association": {"enum": list(C.QUANTITY_ASSOCIATIONS)}},
        "allOf": [
            when({"required": ["quantity"], "properties": {"quantity": has("role", {"const": categorical})}}, entries_of(*category_roles), entries_of(*number_roles)),
            when(has("association", {"const": point}), {"required": ["curve_track_id"], "properties": {"entity_ids": {"maxItems": 1}, "curve_track_id": ref("id"), "segments": {"items": {"required": ["topology_epoch"], "properties": {"topology_epoch": {"type": "string"}}}}}}),
        ],
    })
    # A full pose: the frame each of its entities drives, under one parent.
    kind("rigid_pose", {
        "required": ["parent_frame_id", "frame_ids"],
        "properties": {"parent_frame_id": ref("id"), "frame_ids": {"type": "array", "items": ref("id"), "minItems": 1, "uniqueItems": True}},
        "allOf": [entries_of(*roles({"kind": "rigid_pose"}))],
    })
    # A position and a direction, each in the frame it names.
    for name in ("position", "direction"):
        kind(name, {"required": ["frame_id"], "properties": {"frame_id": ref("id")}, "allOf": [entries_of(*roles({"kind": name}))]})
    # A curve: its one entity, its domain and its material coordinate; each entry names its topology epoch.
    arc = "reference_arc_length"
    assert arc in C.MATERIAL_COORDINATES
    kind("curve", {
        "required": ["domain_id", "material"],
        "properties": {
            "entity_ids": {"maxItems": 1},
            "domain_id": ref("id"),
            "material": obj(["coordinate"], {"coordinate": {"enum": list(C.MATERIAL_COORDINATES)}}, **when(has("coordinate", {"const": arc}), {"required": ["unit"], "properties": {"unit": {"enum": list(C.LENGTH_UNITS)}}})),
        },
        "allOf": [entries_of(*roles({"kind": "curve"}), epoch=True)],
    })
    # Material frames: the curve track they lie on; each entry names its topology epoch.
    kind("material_frames", {
        "required": ["curve_track_id"],
        "properties": {"entity_ids": {"maxItems": 1}, "curve_track_id": ref("id")},
        "allOf": [entries_of(*roles({"kind": "material_frames"}), epoch=True)],
    })
    assert {item["if"]["properties"]["kind"]["const"] for item in kinds} == set(C.TRACK_KINDS) == set(checker.TRACKS), "every kind of track has its rules here"
    base["allOf"] = kinds
    return base


def shape_schema():
    """A shape of a representation: its kind's dimensions (the validator's SHAPES), and what it stands at or follows."""
    dimension = {"type": "number", "exclusiveMinimum": 0}
    rules = []
    for kind, dimensions in checker.SHAPES.items():
        then = {"required": list(dimensions), "properties": {name: (ref("triple") if name == "axis" else dimension) for name in dimensions}}
        if kind in ("marker", "heading_glyph"):
            then["oneOf"] = [{"required": ["position"]}, {"required": ["position_track_id"]}]
            then["properties"].update(position=ref("triple"), position_track_id=ref("id"))
        if kind == "heading_glyph":
            then["required"].append("direction_track_id")
            then["properties"]["direction_track_id"] = ref("id")
        if kind in ("polyline", "tube"):
            then["required"].append("curve_track_id")
            then["properties"]["curve_track_id"] = ref("id")
        rules.append(when(has("kind", {"const": kind}), then))
    return obj(
        ["representation_id", "entity_id", "frame_id", "kind", "origin"],
        {"representation_id": ref("id"), "entity_id": ref("words"), "frame_id": ref("id"), "kind": {"enum": list(checker.SHAPES)}, "origin": ref("origin")},
        allOf=rules,
    )


def event_schema():
    exact, interval = "exact", "interval"
    assert set(C.EVENT_TIMINGS) == {exact, interval}
    timing = obj(
        ["kind"],
        {"kind": {"enum": list(C.EVENT_TIMINGS)}},
        allOf=[
            when(has("kind", {"const": exact}), {"required": ["time_s", "sequence"], "properties": {"time_s": ref("number"), "sequence": ref("count")}}),
            when(has("kind", {"const": interval}), {"required": ["earliest_s", "latest_s"], "properties": {"earliest_s": ref("number"), "latest_s": ref("number")}}),
        ],
    )
    return obj(
        ["event_id", "kind", "timing", "origin"],
        {
            "event_id": ref("id"),
            "kind": {"allOf": [ref("namespaced"), engine_name(C.CELLS_EVENT_KINDS)]},
            "label": ref("words"),
            "timing": timing,
            "entity_ids": {"description": "A list (the JavaScript reader also takes null as none).", **array_of(ref("words"))},
            "continuity": {"description": "A list (the JavaScript reader also takes null as none).", **array_of(obj(["track_id", "continuous"], {"track_id": ref("id"), "continuous": {"type": "boolean"}}))},
            "origin": ref("origin"),
        },
    )


def detail_schema():
    """A view's three declarations of detail: exactly these three lists, each entry typed by its list's named fields."""
    lists = {}
    for name, named in C.DETAIL.items():
        properties = {
            "id": ref("id"),
            "applies_to": {"anyOf": [{"const": "run"}, {"type": "object", "minProperties": 1, "propertyNames": {"enum": list(C.DETAIL_APPLIES)}, "additionalProperties": {"type": "array", "items": {"type": "string"}, "minItems": 1}}]},
            "says": ref("words"),
            **{key: ref("words") for key in named["words"]},
            **{key: array_of(ref("words")) for key in named["lists"]},
            **{key: {"type": "boolean"} for key in named["flags"]},
            "stage": {"description": "Where the reduction was made; absent, the source. A source package states none of the packaging (the Python validator; it reads the level in the manifest).", "enum": list(C.DETAIL_STAGES)} if name == "recording_reduction" else False,
        }
        lists[name] = array_of(obj(["id", "applies_to", "says"], properties))
    return obj(list(C.DETAIL), lists, additionalProperties=False)


def view_schema():
    defs = common_defs()
    defs.update(track=track_schema(), shape=shape_schema(), event=event_schema())
    frame = obj(
        ["frame_id", "parent_frame_id"],
        {
            "frame_id": {"allOf": [ref("id"), {"not": {"const": "world"}}]},
            "parent_frame_id": ref("id"),
            "static": ref("rigid"),
            "pose_track_id": ref("id"),
            "phase_attachment": obj(["track_id", "axis_in_mount", "mount", "rest"], {"track_id": ref("id"), "axis_in_mount": ref("triple"), "mount": ref("rigid"), "rest": ref("rigid")}),
            "origin": ref("origin"),
        },
        oneOf=[{"required": ["static"]}, {"required": ["pose_track_id"]}, {"required": ["phase_attachment"]}],
    )
    entity = obj(
        ["id", "label", "type", "instance_kind", "lifetime"],
        {
            "id": {"description": "An entity's id is words (not held to the id form).", **ref("words")},
            "label": ref("words"),
            "type": {"allOf": [ref("namespaced"), engine_name(C.CELLS_ENTITY_TYPES)]},
            "instance_kind": {"enum": list(C.INSTANCE_KINDS)},
            "lifetime": obj(["birth_s", "death_s"], {"birth_s": ref("number_or_null"), "death_s": ref("number_or_null")}),
            "frame_id": ref("id"),
        },
    )
    relationship = obj(
        ["kind", "from", "to", "intervals"],
        {"kind": ref("words"), "from": ref("words"), "to": ref("words"), "intervals": array_of(obj(["start_s"], {"start_s": ref("number"), "end_s": ref("number_or_null")}))},
    )
    domain = obj(
        ["domain_id", "kind", "entity_id", "frame_id", "epochs"],
        {
            "domain_id": ref("id"),
            "kind": {"enum": list(C.DOMAIN_KINDS)},
            "entity_id": ref("words"),
            "frame_id": ref("id"),
            "epochs": array_of(obj(["epoch_id", "start_s", "end_s", "point_count"], {"epoch_id": ref("id"), "start_s": ref("number"), "end_s": ref("number_or_null"), "point_count": {"type": "integer", "minimum": 2}}), minItems=1),
        },
    )
    segment = obj(
        ["segment_id", "support", "time"],
        {
            "segment_id": ref("id"),
            "support": obj(["start_s", "end_s", "end_inclusive"], {"start_s": ref("number"), "end_s": ref("number"), "end_inclusive": {"type": "boolean"}}),
            "time": {"description": "The id of the segment's own array of times.", "type": "string"},
            "terminal_sample_role": {"enum": ["left_limit", None]},
        },
        **when(has("terminal_sample_role", {"const": "left_limit"}), {"properties": {"support": {"properties": {"end_inclusive": {"const": False}}}}}),
    )
    completion = obj(
        ["status", "valid_intervals"],
        {
            "status": {"enum": list(C.COMPLETIONS)},
            "valid_intervals": array_of(obj(["start_s", "end_s"], {"start_s": ref("number"), "end_s": ref("number")})),
            "reason": {"description": "Why a partial or failed run has no more state, in words. Not held by a validator."},
        },
        allOf=[
            when(has("status", {"const": "complete"}), {"properties": {"valid_intervals": {"minItems": 1, "maxItems": 1}}}),
            when(has("status", {"const": "partial"}), {"properties": {"valid_intervals": {"minItems": 1}}}),
        ],
    )
    sections = ["format", "schema_version", "run_id", "time", "completion", "coordinates", "frames", "entities", "relationships", "representations", "domains", "streams", "tracks", "events", "provenance", "unavailable", "detail", "required_capabilities", "optional_capabilities"]
    body = obj(
        sections,
        {
            "format": {"const": C.VIEW_FORMAT},
            "schema_version": ref("version"),
            "run_id": ref("id"),
            "time": obj(["start_s", "end_s", "origin"], {"start_s": ref("number"), "end_s": ref("number"), "origin": ref("words")}),
            "completion": completion,
            "coordinates": obj(["handedness", "length_unit", "quaternion_order"], {"handedness": {"const": "right"}, "length_unit": {"enum": list(C.LENGTH_UNITS)}, "quaternion_order": {"const": C.QUATERNION_ORDER}}),
            "frames": array_of(frame),
            "entities": array_of(entity),
            "relationships": array_of(relationship),
            "representations": array_of(ref("shape")),
            "domains": array_of(domain),
            "streams": array_of(obj(["stream_id", "segments"], {"stream_id": ref("id"), "segments": array_of(segment, minItems=1)})),
            "tracks": array_of(ref("track")),
            "events": {"anyOf": [array_of(ref("event")), ref("path")]},
            "provenance": obj(properties={"reference": {"description": "The document the provenance names, where it is a string: a path inside the package.", **when({"type": "string"}, ref("path"))}}),
            "unavailable": {"type": "array"},
            "detail": detail_schema(),
            "required_capabilities": ref("required_capabilities"),
            "optional_capabilities": ref("optional_capabilities"),
            "laws": {"description": "Optional; read by no validator."},
            "constants": {"description": "Optional; read by no validator."},
            "unstated": {"description": "Optional; read by no validator."},
        },
    )
    return schema(f"{C.VIEW_FORMAT}: a run's view", "A run's view (the manifest's runs[].view), at either level.", defs, body)


# ---------------------------------------------------------------- the array indexes, the events file, a refused pick


def index_schema(level):
    defs = common_defs()
    rows = {"row_start": ref("count"), "row_count": {"type": "integer", "minimum": 1}, "time_min_s": {"description": "Required on the chunks of an array a segment or a track names, as its first row's time; absent on a curve's material coordinates. Held by the validators."}, "time_max_s": {"description": "As time_min_s, its last row's time."}}
    if level == "source":
        raw, npz = C.SOURCE_KINDS
        locator = obj(
            ["kind", "resource"],
            {"kind": {"enum": list(C.SOURCE_KINDS)}, "resource": ref("path")},
            allOf=[
                when(has("kind", {"const": raw}), {"required": ["byte_offset", "byte_length"], "properties": {"byte_offset": ref("count"), "byte_length": ref("count")}}),
                when(has("kind", {"const": npz}), {"required": ["member"], "properties": {"member": ref("words")}}),
            ],
        )
        chunk = obj(["source", "row_start", "row_count"], {"source": locator, "resource": False, **rows})
        top = {"format": {"const": C.SOURCE_ARRAYS_FORMAT}}
        required = ["format", "schema_version", "run_id", "arrays", "resources"]
        # Only the tools' validator reads a source package, and it holds an entry of `resources` only where a chunk names it.
        resources = {"description": "Each data file by its path, relative to the index, with its length and digest: held only where a chunk names it (resource.entry).", "type": "object"}
    else:
        chunk = obj(["resource", "byte_offset", "byte_length", "row_start", "row_count"], {"resource": ref("path"), "byte_offset": ref("count"), "byte_length": ref("count"), "source": False, **rows})
        top = {"format": {"const": C.REPLAY_FORMAT}, "view": ref("path")}
        required = ["format", "schema_version", "run_id", "view", "arrays", "resources"]
        # The reader's validator reads every entry of `resources` at the play level, named by a chunk or not.
        resources = {"description": "Each data file by its path, relative to the index, with its length and digest. The JavaScript reader reads every entry; the Python validator holds an entry where a chunk names it.", **obj(additionalProperties=ref("document"), propertyNames=ref("path"))}
    descriptor = obj(
        ["array_id", "dtype", "byte_order", "order", "shape", "axes", "chunks"],
        {
            "array_id": {"description": "The array's id, the same as its key.", "type": "string"},
            "dtype": {"enum": list(C.DTYPES)},
            "byte_order": {"const": C.BYTE_ORDER},
            "order": {"const": C.ARRAY_ORDER},
            "shape": array_of(ref("count"), minItems=1),
            "axes": {"type": "array", "items": ref("words"), "uniqueItems": True},
            "index_maps": obj(additionalProperties={"type": "array"}),
            "chunks": array_of(chunk),
        },
    )
    body = obj(
        required,
        {
            **top,
            "schema_version": ref("version"),
            "run_id": ref("id"),
            "arrays": obj(additionalProperties=descriptor),
            "resources": resources,
        },
    )
    if level == "source":
        return schema(f"{C.SOURCE_ARRAYS_FORMAT}: a source run's array index", "A source run's array index (the manifest's runs[].source_arrays).", defs, body)
    return schema(f"{C.REPLAY_FORMAT}: a play run's array index", "A play run's array index (the manifest's runs[].replay).", defs, body)


def events_schema():
    defs = common_defs()
    defs["event"] = event_schema()
    body = obj(["run_id", "events"], {"run_id": ref("id"), "events": array_of(ref("event"))})
    return schema("A run's events file", "The events file a view names (its `events` as a path), at either level.", defs, body)


def refused_schema():
    defs = common_defs()
    body = obj(["run_id", "status", "reason"], {"run_id": ref("id"), "status": {"const": "refused"}, "reason": ref("words")})
    return schema("A refused pick's file", "The file of a pick an engine check refused (the manifest's refused[].file), at either level.", defs, body)


# ---------------------------------------------------------------- the files


def files():
    """Each file's name under schema/spatial_replay/ and its bytes."""
    documents = {
        "registry.json": C.names(),
        "experiment_package.schema.json": manifest_schema(),
        "run_view.schema.json": view_schema(),
        "source_arrays.schema.json": index_schema("source"),
        "replay.schema.json": index_schema("play"),
        "events.schema.json": events_schema(),
        "refused.schema.json": refused_schema(),
    }
    return {name: C.json_bytes(data) for name, data in documents.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="write the files under schema/spatial_replay/")
    action.add_argument("--check", action="store_true", help="exit 1 where a committed file is not what --write writes")
    args = parser.parse_args(argv)
    wanted = files()
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, raw in wanted.items():
            (OUT / name).write_bytes(raw)
        print(f"wrote {len(wanted)} files under schema/spatial_replay/")
        return 0
    differ = [name for name, raw in wanted.items() if not (OUT / name).is_file() or (OUT / name).read_bytes() != raw]
    stray = sorted(path.name for path in OUT.glob("*") if path.name not in wanted) if OUT.is_dir() else []
    for name in differ:
        state = "is not there" if not (OUT / name).is_file() else "is not what `python3 -I tools/replay_schema.py --write` writes"
        print(f"schema/spatial_replay/{name} {state}", file=sys.stderr)
    for name in stray:
        print(f"schema/spatial_replay/{name} is not a file this tool writes", file=sys.stderr)
    return 1 if differ or stray else 0


if __name__ == "__main__":
    sys.exit(main())
