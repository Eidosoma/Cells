#!/usr/bin/env python3
"""Write the name registry and the JSON Schemas of the spatial replay contract, v2, from its name table.

    python3 -I tools/replay_schema.py --write      write the files under schema/spatial_replay/, and the tables of
                                                   track kinds, shapes, capabilities and codes in
                                                   schema/SPATIAL_REPLAY.md
    python3 -I tools/replay_schema.py --check      exit 1, naming each committed file (or table) that is not what
                                                   --write writes

The files (schema/SPATIAL_REPLAY.md is the readable contract; tests/spatial_replay.test.mjs holds them):
  * registry.json: the whole name table, `names()` of tools/lib/replay_contract.py, as the contract's own JSON bytes.
  * One JSON Schema (draft 2020-12) for each document of a package: experiment_package, run_view, source_arrays,
    replay, events, refused and presentation (.schema.json each).
  * In schema/SPATIAL_REPLAY.md, between its marks, the table of the kinds of track (their arrays, axes, dtypes and
    interpolations) and the table of the kinds of shape (their dimensions), from the validator's TRACKS and SHAPES; the
    table of capabilities, from the name table; and the table of codes, from the validator's CODES.

Every name, pattern and limit comes from the name table (tools/lib/replay_contract.py) or from the tables the tools'
validator keeps beside it (tools/check_replay_package.py: the kinds of track with their arrays and policies, the kinds
of shape with their dimensions): nothing is copied here. A schema states the structure of one document: types,
required fields, names and forms. What needs an array's values or another document (a declared id, a time on a
boundary, a digest) only the validators hold, and each schema says so. A schema refuses a document only where the
validators that read its level refuse it.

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
CONTRACT = HERE.parent / "schema" / "SPATIAL_REPLAY.md"
DRAFT = "https://json-schema.org/draft/2020-12/schema"
WRITTEN = "Written by tools/replay_schema.py from the name table (tools/lib/replay_contract.py) and the validator's tables (tools/check_replay_package.py); do not edit by hand. schema/SPATIAL_REPLAY.md is the readable contract."
REST = "The validators (tools/check_replay_package.py at both levels, src/spatial/check.js and src/spatial/package.js at the play level) hold the rest: every rule that needs an array's values or another document, such as an id that is declared, a time that is a boundary, or a length and a digest."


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
        "words": {"description": "Words: a string with at least one character other than space, tab, line feed and carriage return.", "type": "string", "pattern": C.WORDS_PATTERN},
        "id": {"description": "An id of the contract's form: letters and digits, joined by single dots, underscores or hyphens.", "type": "string", "pattern": C.ID_PATTERN},
        "path": {"description": "A path inside the package: relative, with forward slashes, no `.` or `..` part, no empty part, no drive letter, and only letters, digits, dot, dash and underscore.", "type": "string", "pattern": C.PATH_PATTERN},
        "namespaced": {"description": "<namespace>.<word>: two parts of lower-case letters, digits and underscores, each from a letter, with one dot between them.", "type": "string", "pattern": C.NAMESPACED_PATTERN},
        "number": {"description": "A finite 64-bit number. JSON holds no NaN or Infinity, the validators refuse a document that writes one, and a number too large for 64 bits is refused by its field's own code.", "type": "number"},
        "number_or_null": {"type": ["number", "null"]},
        "count": {"description": "A whole number from 0, judged by its value (1.0 is one; true is none), no larger than 2**53 - 1.", "type": "integer", "minimum": 0, "maximum": C.WHOLE_LIMIT},
        "digest": {"description": "A SHA-256 as 64 lower-case hexadecimal digits.", "type": "string", "pattern": C.SHA256_PATTERN},
        "version": {"description": "The schema version: 3.x.y, in ASCII digits.", "type": "string", "pattern": C.VERSION_PATTERN},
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
        **when(
            has("judged", {"const": True}),
            {
                "required": ["answer", "summary", "source"],
                "properties": {"answer": ref("words"), "summary": obj(["count", "day", "tag"], {"count": ref("count"), "day": ref("words"), "tag": ref("words")}), "source": ref("words")},
            },
            {"properties": {"answer": {"description": "An experiment that is not judged has no answer: absent or null.", "type": "null"}}},
        ),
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
    # Revision 2.0, step 2 (docs/spatial_replay_v2/COMPARISONS.md): a run's and a refused pick's parameters and replicate.
    defs["value"] = {"description": "A parameter's value: a number, words, or true or false. A number is finite (value.finite); a parameter given words, or true or false, has the unit \"1\".", "anyOf": [{"type": "number"}, ref("words"), {"type": "boolean"}]}
    given = {
        "parameters": {"description": "A value for each parameter its case sets, keyed by a parameter the manifest declares: the runs and refused picks of one case give the same.", **obj(additionalProperties=ref("value"))},
        "replicate": {"description": "Which repeat of its case it is: required where its case has more than one run or refused pick, once in its case.", **ref("count")},
    }
    run = obj(
        ["run_id", "case_id", "label", "view", "parameters"],
        {
            "run_id": ref("id"),
            "case_id": ref("id"),
            "label": ref("words"),
            "view": ref("path"),
            "source_arrays": ref("path"),
            "replay": ref("path"),
            "documents": {"description": "At the play level, an object: each JSON document of the run by its path in the package (its view, its index, and each document the view names), with its length and digest. The validators look up the paths they want and read no other entry, and read none at the source level."},
            **given,
        },
    )
    refused = obj(
        ["run_id", "case_id", "file", "parameters"],
        {
            "run_id": ref("id"),
            "case_id": ref("id"),
            "file": ref("path"),
            "documents": {"description": "At the play level, an object: the refused pick's file by its path, with its length and digest. The validators look up that path and read no other entry, and read none at the source level."},
            **given,
        },
    )
    parameter = obj(["parameter_id", "label", "unit"], {"parameter_id": ref("id"), "label": ref("words"), "unit": ref("words")})
    pair = {"description": "What corresponds across cases: an id for each of at least two of the comparison's cases, keyed by the case.", **obj(minProperties=2, additionalProperties=ref("id"))}
    change = obj(["case_id", "says"], {"case_id": ref("id"), "says": ref("words"), "parameter_id": ref("id"), "event_ids": array_of(ref("id")), "track_ids": array_of(ref("id"))})
    kinds = C.COMPARISON_KINDS
    # A comparison gives its own kind's fields and no other kind's.
    own_fields = [when(has("kind", {"const": kind}), {"required": list(spec["fields"]), "properties": {field: False for other, also in kinds.items() if other != kind for field in also["fields"]}}) for kind, spec in kinds.items()]
    comparison = obj(
        ["comparison_id", "kind", "label", "says", "cases"],
        {
            "comparison_id": ref("id"),
            "kind": {"enum": list(kinds)},
            "label": ref("words"),
            "says": ref("words"),
            "cases": {"description": "At least two cases, each the case of a run or of a refused pick, each once.", **array_of(ref("id"), minItems=2, uniqueItems=True)},
            "same_world": {"type": "boolean"},
            "aligned_at": obj(["event_kind", "n"], {"event_kind": ref("namespaced"), "n": ref("count")}),
            "pairs": obj(properties={kind: array_of(pair) for kind in C.PAIR_KINDS}, additionalProperties=False),
            "control": ref("id"),
            "changes": array_of(change),
            "parameter_ids": array_of(ref("id"), minItems=min(C.SWEEP_PARAMETERS), maxItems=max(C.SWEEP_PARAMETERS), uniqueItems=True),
            "same": ref("words"),
        },
        allOf=own_fields,
    )
    source, play = C.LEVELS
    body = obj(
        ["format", "schema_version", "level", "experiment", "subjects", "parameters", "runs", "comparisons", "provenance", "visibility", "licence", "required_capabilities", "optional_capabilities", "created_utc"],
        {
            "format": {"const": C.PACKAGE_FORMAT},
            "schema_version": ref("version"),
            "level": {"enum": list(C.LEVELS)},
            "experiment": experiment,
            "example": {"description": "The package's numbers are invented: `says` gives that in words.", **obj(["says"], {"says": ref("words")})},
            "subjects": array_of(obj(["id", "label"], {"id": ref("id"), "label": ref("words"), "taxon": TAXON})),
            "parameters": {"description": "The parameters a run may give, each once: required, and empty where there are none.", **array_of(parameter)},
            "runs": array_of(run, minItems=1),
            "comparisons": {"description": "How the package's runs relate, each a comparison of a kind of the table: required, and empty where there are none.", **array_of(comparison)},
            "refused": array_of(refused),
            "presentation": {
                "description": "Optional (revision 2.0, step 7): the document of hints on how the package is first shown, by its path (presentation.schema.json); at the play level `documents`, its file by its path with its length and digest, as a refused pick's entry gives its file's. What is wrong here is a problem; what is wrong in the document's meaning is a note, and the document is dropped.",
                **obj(["file"], {"file": ref("path"), "documents": {"description": "At the play level, an object: the document's file by its path, with its length and digest. The validators look up that path and read no other entry, and read none at the source level."}}),
            },
            "provenance": {"type": "object"},
            "visibility": {"enum": list(C.VISIBILITIES)},
            "licence": ref("words"),
            "required_capabilities": ref("required_capabilities"),
            "optional_capabilities": ref("optional_capabilities"),
            "created_utc": {"description": "The time the producer finalized the source package, as 2026-11-30T00:00:00Z, in ASCII digits.", "type": "string", "pattern": C.CREATED_PATTERN},
        },
        allOf=[
            when(has("level", {"const": source}), {"properties": {"runs": {"items": {"required": ["source_arrays"], "properties": {"replay": False}}}}}),
            when(has("level", {"const": play}), {"properties": {"runs": {"items": {"required": ["replay", "documents"], "properties": {"source_arrays": False, "documents": {"type": "object"}}}}, "refused": {"items": {"required": ["documents"], "properties": {"documents": {"type": "object"}}}}, "presentation": {"required": ["documents"], "properties": {"documents": {"type": "object"}}}}}),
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
    """The entries of a track of one kind: the arrays it names (and an optional mask, `validity`) and their policies, and
    where `epoch` is true, the topology epoch each entry lies in."""
    arrays = obj(list(roles), {**{role: {"type": "string"} for role in roles}, "validity": {"type": "string"}})
    entry = obj(["arrays", "interpolation"] + (["topology_epoch"] if epoch else []), {"arrays": arrays, "interpolation": interpolation_of(roles, policies)})
    if epoch:
        entry["properties"]["topology_epoch"] = {"type": "string"}
    return {"properties": {"segments": {"items": entry}}}


def lies_on_domain(place):
    """What a track on a domain's elements gives: its one entity, where it lies (`by`), and its topology epoch in each entry."""
    return {"required": [place["by"]], "properties": {"entity_ids": {"maxItems": 1}, place["by"]: ref("id"), "segments": {"items": {"required": ["topology_epoch"], "properties": {"topology_epoch": {"type": "string"}}}}}}


def quantity_schema():
    """A quantity object, as the validators hold one by one code (quantity_sound), a track's and a field's alike: its meaning,
    unit and role. A category's names are held only where the role is categorical, and a basis frame only where there are
    components. Members, where a quantity of numbers lists them: a list of at least one, each a member_id and a label (that
    each id stands once is the validators'); never on a category or a vector. How a quantity is signed, on numbers only (a
    quantity of members' too): never on a category or a vector."""
    categorical = "categorical"
    # A member is a bin of a distribution where it gives low and high (revision 2.0, step 5): both or neither (that only a
    # distribution's give them, in order and half open, is the validators').
    bin_edges = {key: {"description": f"A distribution's bin: its {key} edge, the bin [low, high).", **ref("number")} for key in C.BIN_KEYS}
    member = obj(["member_id", "label"], {"member_id": ref("id"), "label": ref("words"), **bin_edges}, allOf=[when({"required": [a]}, {"required": [b]}) for a, b in (C.BIN_KEYS, C.BIN_KEYS[::-1])])
    # A summary over a population (revision 2.0, step 5): its keys, a statistic of the table, a quantile's q from 0 to 1, a
    # where of a kind of the table with its fields; which statistic names a quantity it is of, and that it is one of the
    # population's, are the validators'.
    wheres = {"box": {"frame_id": ref("id"), "low": ref("triple"), "high": ref("triple")}, "category": {"track_id": ref("id"), "value": {"type": "integer", "minimum": 0}}}
    assert set(wheres) == set(C.SUMMARY_WHERE) and all(list(wheres[k]) == list(f) for k, f in C.SUMMARY_WHERE.items())
    where = {"oneOf": [obj(["kind", *fields], {"kind": {"const": kind}, **wheres[kind]}, additionalProperties=False) for kind, fields in C.SUMMARY_WHERE.items()]}
    summary = obj(
        ["population_id", "statistic"],
        {"population_id": ref("id"), "statistic": {"enum": list(C.SUMMARY_STATISTICS)}, "of_track_id": ref("id"), "q": {"type": "number", "minimum": 0, "maximum": 1}, "where": where},
        additionalProperties=False,
        description="A summary recorded over a population (needs populations@1): what this quantity of the population's own entity is a statistic of.",
    )
    return obj(
        ["meaning", "unit", "role"],
        {
            "meaning": ref("words"),
            "unit": ref("words"),
            "role": {"enum": list(C.QUANTITY_ROLES)},
            "components": {"const": list(C.COMPONENT_AXES["xyz"])},
            "members": {"description": f"The quantity's members, one more axis of its values, last ({checker.MEMBER_AXIS}): each an id once and a label (needs {C.QUANTITY_FIELD_CAPABILITY['members']}).", **array_of(member, minItems=1)},
            "directed": {"description": f"How a quantity of junctions is signed (needs {C.QUANTITY_FIELD_CAPABILITY['directed']}); that every entity of its track is a junction is the validators'.", "enum": list(C.DIRECTIONS)},
            "summary": summary,
        },
        allOf=[
            when(has("role", {"const": categorical}), {"required": ["categories"], "properties": {"categories": {"type": "object", "minProperties": 1, "propertyNames": {"pattern": C.CATEGORY_PATTERN}, "additionalProperties": ref("words")}, "components": False, "members": False, "directed": False}}),
            when({"required": ["components"]}, {"required": ["basis_frame_id"], "properties": {"basis_frame_id": ref("id"), "members": False, "directed": False}}),
        ],
    )


def track_schema():
    """A track: what every kind gives, then each kind's own fields and arrays, from the validator's table (TRACKS). A track
    gives exactly one of entity_ids and population_id (revision 2.0, step 5): a track of a population is of a kind of the
    name table's population_tracks (a quantity on its entities), each entry names its topology epoch, and a pose of a
    population gives its parent frame and no frames."""
    base = obj(
        ["track_id", "kind", "stream_id", "segments", "origin"],
        {
            "track_id": ref("id"),
            "kind": {"enum": list(C.TRACK_KINDS)},
            "entity_ids": {"type": "array", "items": ref("words"), "minItems": 1, "uniqueItems": True},
            "population_id": {"description": "The population whose members the track's values lie on, in place of entity_ids (needs populations@1).", **ref("id")},
            "stream_id": ref("id"),
            "segments": {
                "description": "One entry for each segment of the track's stream in which it has data; a list, which may be empty.",
                **array_of(obj(["segment_id"], {"segment_id": ref("id"), "support": False, "arrays": {"type": "object", "properties": {"time": False}}, "interpolation": {"type": "object"}, "topology_epoch": {}})),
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
    # A quantity: a number, a vector of x, y and z, or a category; on entities, or on a domain's elements (a curve's
    # points, a surface's faces or vertices: the validator's PLACES).
    categorical = "categorical"
    assert categorical in C.QUANTITY_ROLES and set(checker.PLACES) == set(C.QUANTITY_ASSOCIATIONS)
    number_roles = roles({"kind": "quantity", "quantity": {"role": "state"}})
    category_roles = roles({"kind": "quantity", "quantity": {"role": categorical}})
    vector_roles = roles({"kind": "quantity", "quantity": {"role": "state", "components": list(C.COMPONENT_AXES["xyz"])}})
    assert number_roles[1] == vector_roles[1], "a vector quantity has the policies of a number"
    # A quantity of an entity may say it is a field's value at its place (sampled_from: FIELDS.md): an object that names a
    # field of the view (that the field is declared, and of the same unit, is the validators').
    quantity = quantity_schema()
    quantity["properties"]["sampled_from"] = {"description": "The field this quantity's values were sampled from, at each entity's place: an object that names a declared field of the same unit (the validators hold both).", **obj(["field_id"], {"field_id": ref("id")})}
    kind("quantity", {
        "required": ["quantity"],
        "properties": {"quantity": quantity, "association": {"enum": list(C.QUANTITY_ASSOCIATIONS)}},
        "allOf": [
            when({"required": ["quantity"], "properties": {"quantity": has("role", {"const": categorical})}}, entries_of(*category_roles), entries_of(*number_roles)),
            *[when(has("association", {"const": name}), lies_on_domain(place)) for name, place in checker.PLACES.items() if "by" in place],
        ],
    })
    # A full pose: the frame each of its entities drives, under one parent; a population's drives none (rule 18's one
    # exception), and gives its parent alone.
    kind("rigid_pose", {
        "required": ["parent_frame_id"],
        "properties": {"parent_frame_id": ref("id"), "frame_ids": {"type": "array", "items": ref("id"), "minItems": 1, "uniqueItems": True}},
        "allOf": [entries_of(*roles({"kind": "rigid_pose"})), when({"required": ["population_id"]}, {"properties": {"frame_ids": False}}, {"required": ["frame_ids"]})],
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
    # A surface's vertices where it moves: its one entity, its domain; each entry names its epoch.
    kind("surface", {**lies_on_domain(checker.TRACKS["surface"]["place"]), "allOf": [entries_of(*roles({"kind": "surface"}), epoch=True)]})
    # A field's samples on a grid (revision 2.0, step 6): its field, its one entity (the field's medium) and no population;
    # each entry names its grid epoch, and at the play level may give its levels, each {factor, value, validity}. That a
    # source gives none, that the factors are 2, 4, 8 and so on, and that the entity is the field's, are the validators'.
    level = obj(["factor", "value", "validity"], {"factor": {"allOf": [ref("count"), {"minimum": C.LEVEL_FACTOR}]}, "value": ref("id"), "validity": ref("id")}, additionalProperties=False)
    field_entries = entries_of(*roles({"kind": "field"}), epoch=True)
    field_entries["properties"]["segments"]["items"]["properties"]["levels"] = array_of(level, minItems=1)
    kind("field", {"required": ["field_id", "entity_ids"], "properties": {"field_id": ref("id"), "entity_ids": {"maxItems": 1}, "population_id": False}, "allOf": [field_entries]})
    # An exchange between bodies and a field (revision 2.0, step 6): its field, its amount's meaning and unit in words and
    # which way it is positive; each entry names its grid epoch and gives its mask, and one of a population's members also
    # its population's epoch. That the field is declared and gives a grid there, that every cell is a cell of it, that a
    # segment's first row is masked and that no amount read is on a cell not present, are the validators'.
    amount = obj(list(C.EXCHANGE_AMOUNT_KEYS), {"meaning": ref("words"), "unit": ref("words"), "positive": {"enum": list(C.EXCHANGE_POSITIVE)}}, additionalProperties=False)
    exchange_entries = entries_of(*roles({"kind": "exchange"}), epoch=True)
    entry = exchange_entries["properties"]["segments"]["items"]
    entry["properties"]["arrays"]["required"] = [*entry["properties"]["arrays"]["required"], "validity"]
    entry["properties"]["population_epoch"] = {"description": "The epoch of the track's population that holds the entry, for an exchange of a population's members (its grid epoch is its topology_epoch).", "type": "string"}
    kind("exchange", {"required": ["field_id", "amount"], "properties": {"field_id": ref("id"), "amount": amount}, "allOf": [exchange_entries]})
    assert {item["if"]["properties"]["kind"]["const"] for item in kinds} == set(C.TRACK_KINDS) == set(checker.TRACKS), "every kind of track has its rules here"
    # Exactly one of entity_ids and population_id; a track of a population lies on its members, in an epoch of it.
    of_population = {"properties": {"kind": {"enum": list(C.POPULATION_TRACKS)}, "association": {"const": "entity"}, "segments": {"items": {"required": ["topology_epoch"], "properties": {"topology_epoch": {"type": "string"}}}}}}
    base["allOf"] = [*kinds, {"oneOf": [{"required": ["entity_ids"]}, {"required": ["population_id"]}]}, when({"required": ["population_id"]}, of_population)]
    return base


# What each rule of a shape's dimensions (the validator's RULES) is as a schema. A unit vector's norm, and a rule across
# a form's dimensions (ACROSS), are the validators'.
RULE_SCHEMA = {
    "positive": {"type": "number", "exclusiveMinimum": 0},
    "positives": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0}, "minItems": 3, "maxItems": 3},
    "unit": ref("triple"),
    "hand": {"enum": list(checker.HANDS)},
    "places": {"type": "array", "items": ref("triple"), "minItems": 2, "maxItems": 2},
}


def shape_schema():
    """A shape of a representation: its kind's dimensions (the validator's SHAPES, each by its rule), see_through where
    its kind has an inside, and what it stands at or follows."""
    assert set(RULE_SCHEMA) == set(checker.RULES), "every rule of a dimension has its schema"
    rules = []
    for kind, spec in checker.SHAPES.items():
        dimensions = spec["fields"]
        then = {"required": list(dimensions), "properties": {name: RULE_SCHEMA[checker.DIMENSIONS[name]] for name in dimensions}}
        then["properties"]["see_through"] = {"type": "boolean"} if spec["inside"] else False
        if not spec["placed"]:
            then["properties"]["position"] = False  # its dimensions say where it is
        if kind in ("marker", "heading_glyph"):
            # A population's (revision 2.0, step 5) may be placed by a pose track of the population in place of either.
            then["oneOf"] = [{"required": ["position"]}, {"required": ["position_track_id"]}, {"required": ["pose_track_id", "population_id"]}]
            then["properties"].update(position=ref("triple"), position_track_id=ref("id"))
        if kind == "heading_glyph":
            then["required"].append("direction_track_id")
            then["properties"]["direction_track_id"] = ref("id")
        if kind in ("polyline", "tube"):
            then["required"].append("curve_track_id")
            then["properties"]["curve_track_id"] = ref("id")
        if kind in checker.SHAPE_DOMAINS:
            then["required"].append("domain_id")
            then["properties"]["domain_id"] = ref("id")
        rules.append(when(has("kind", {"const": kind}), then))
    # A shape gives exactly one of entity_id and population_id (revision 2.0, step 5): a population's is of a kind drawn for
    # each member, placed by exactly one track of the population (which and of what kind is the validators').
    placed = {"oneOf": [{"required": ["position_track_id"]}, {"required": ["pose_track_id"]}]}
    of_population = {"properties": {"kind": {"enum": list(C.POPULATION_SHAPES)}, "position": False, "position_track_id": ref("id"), "pose_track_id": ref("id"), "direction_track_id": ref("id")}, **placed}
    rules += [{"oneOf": [{"required": ["entity_id"]}, {"required": ["population_id"]}]}, when({"required": ["population_id"]}, of_population)]
    return obj(
        ["representation_id", "frame_id", "kind", "origin"],
        {"representation_id": ref("id"), "entity_id": ref("words"), "population_id": {"description": "The population drawn, the shape once for each member alive, in place of entity_id (needs populations@1).", **ref("id")}, "frame_id": ref("id"), "kind": {"enum": list(checker.SHAPES)}, "origin": ref("origin")},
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
            "entity_ids": {"description": "Absent, or a list (null is not one).", **array_of(ref("words"))},
            "continuity": {"description": "Absent, or a list (null is not one).", **array_of(obj(["track_id", "continuous"], {"track_id": ref("id"), "continuous": {"type": "boolean"}}))},
            "origin": ref("origin"),
        },
    )


# A taxon (an identifier of the NCBI Taxonomy, revision 2.0, step 8): a whole number from 1, held by its value.
TAXON = {"description": "An identifier of the NCBI Taxonomy: a whole number from 1, judged by its value; no validator looks it up.", "allOf": [ref("count"), {"minimum": 1}]}


def physical_parts():
    """What a physical approximation names of how a part is modelled (revision 2.0, step 8; MODELLED_PARTS.md): its
    pieces, its numbers as it ran, and what a component reads and sets. Each is refused on the other two lists."""
    piece = obj(list(C.PIECE_KEYS), {"id": {"type": "string", "pattern": C.PIECE_PATTERN}, "role": {"enum": list(C.PIECE_ROLES)}}, additionalProperties=False)
    number = obj(list(C.DETAIL_PARAMETER_KEYS), {"parameter_id": ref("id"), "value": {"description": "A number (finite), words, or true or false, as a run's parameter is; equal to the run's own where it gives the parameter, the kind judged first.", "type": ["number", "string", "boolean"]}, "source": ref("words")}, additionalProperties=False)
    ids = {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True}
    kinds = {"type": "array", "items": ref("namespaced"), "minItems": 1, "uniqueItems": True}
    return {
        "pieces": {"description": "The named pieces of code that compute what the entry applies to; no validator looks one up.", **array_of(piece, minItems=1)},
        "parameters": {"description": "The numbers the pieces ran with: each a parameter the manifest declares, its value and where it comes from.", **array_of(number, minItems=1)},
        "reads": obj([], {"tracks": ids, "fields": ids}, additionalProperties=False, minProperties=1, description="What the component takes in: tracks and fields the view declares."),
        "sets": obj([], {"tracks": ids, "event_kinds": kinds}, additionalProperties=False, minProperties=1, description="What the component determines: tracks the view declares and kinds of event."),
    }


def body_model_schema():
    """A view's body model (revision 2.0, step 8; BODY_MODELS.md): an entity drawn with a model of a kind the registry
    names, its ports bound. What the registry allows of each kind, and what a port names, the validators hold."""
    turning = obj(list(C.TURNING_REQUIRED), {"entity_id": ref("words"), "frame_id": ref("id"), "role": ref("words"), "leaves": {"enum": list(C.LEAVES)}, "foot": {"enum": list(C.FEET)}, "state_track_id": ref("id")}, additionalProperties=False)
    place = obj(list(C.PLACE_KEYS), {"track_id": ref("id"), "place": ref("words"), "display": {"enum": list(C.BODY_DISPLAYS)}}, additionalProperties=False)
    ports = obj(
        [],
        {
            "pose": obj(["frame_id"], {"frame_id": ref("id")}, additionalProperties=False),
            "shape": obj(["representation_id", "stands_for"], {"representation_id": ref("id"), "stands_for": ref("words")}, additionalProperties=False),
            "turning": array_of(turning, minItems=1),
            "places": array_of(place, minItems=1),
        },
        additionalProperties=False,
    )
    return obj(
        list(C.BODY_MODEL_REQUIRED),
        {
            "body_model_id": ref("id"),
            "entity_id": ref("words"),
            "kind": {"enum": list(C.BODY_KINDS)},
            "taxon": TAXON,
            "origin": {"allOf": [ref("origin"), {"properties": {"kind": {"const": C.BODY_ORIGIN}}}]},
            "ports": ports,
        },
        additionalProperties=False,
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
        if name == "physical_approximation":
            properties.update(physical_parts())
        else:
            properties.update({key: False for key in C.DETAIL_PHYSICAL_ONLY})
        lists[name] = array_of(obj(["id", "applies_to", "says"], properties))
    return obj(list(C.DETAIL), lists, additionalProperties=False)


# What an epoch of a kind of domain gives beyond its counts, its ids and its arrays (which the kind's class states): a
# surface whose faces are entities names one entity for each face (held to the view's entities by the validators).
EPOCH_EXTRAS = {
    "surface": {
        "face_entity_ids": {"description": "One declared entity for each face, each once, each alive throughout the epoch (the validators hold the entities and their lives).", "type": "array", "items": {"type": "string"}, "uniqueItems": True},
        # A large sheet (revision 2.0, step 5) names the population its faces are the members of, in place of
        # face_entity_ids: its id and one of its epochs, nothing more (the validators hold them to the view's).
        "face_population": obj(list(C.FACE_POPULATION_KEYS), {key: ref("id") for key in C.FACE_POPULATION_KEYS}, additionalProperties=False, description="The population whose members the faces are, face f its row f, and the epoch of it: in place of face_entity_ids (needs populations@1)."),
    },
    # A population's epoch counts its members, from 1 to the limit, provisional (revision 2.0, step 5).
    "population": {"member_count": {"description": f"The members of the epoch's table, at most {C.POPULATION_LIMIT} (provisional).", "allOf": [ref("count"), {"minimum": 1, "maximum": C.POPULATION_LIMIT}]}},
}


def domain_schema():
    """A domain: what every kind gives, then each kind's epochs (their counts, the ids they list and the arrays they name),
    from the validator's classes of the kinds of domain (DOMAINS)."""
    kinds = []
    for name, kind in checker.DOMAINS.items():
        required, properties = [], {}
        for spec in kind.ELEMENTS.values():
            required.append(spec["count"])
            properties[spec["count"]] = {"allOf": [ref("count"), {"minimum": spec["least"]}]}
            if spec["ids"] is not None:
                properties[spec["ids"]] = {"description": "The ids of the epoch's elements, one for each, each once, in their order.", "type": "array", "items": ref("words"), "uniqueItems": True}
        if kind.STATICS:
            required.append("arrays")
            properties["arrays"] = obj([role for role, spec in kind.STATICS.items() if spec["required"]], {role: {"description": f"The id of the epoch's {spec['words']}: a static {spec['dtype']} array over {list(spec['axes'])}.", "type": "string"} for role, spec in kind.STATICS.items()})
        properties.update(EPOCH_EXTRAS.get(name, {}))
        required += [key for key, value in EPOCH_EXTRAS.get(name, {}).items() if key == "member_count"]
        # What a declaration of the kind may say, true or false (a surface: whether it is flat, its vertices' heights held by
        # the validators).
        flags = {key: {"description": f"Optional: true or false ({key}).", "type": "boolean"} for key in kind.FLAGS}
        items = {"required": required, "properties": properties}
        if name == "surface":
            items["not"] = {"required": ["face_entity_ids", "face_population"]}  # its faces' entities one way at most
        then = {"properties": {**flags, "epochs": {"items": items}}}
        if name == "population":
            # A population has no frame of its own; it says what each member is; a population of junctions (a large sheet's,
            # revision 2.0, step 5) names the one it joins, and a constant end only beside it (which end is given how, the
            # validators hold).
            then["required"] = ["of"]
            ends = {key: {"description": f"Only with joins: one declared entity, the end {end} of every junction, in place of the column {end}.", **ref("words")} for end, key in C.JUNCTION_ENDS.items()}
            then["properties"].update({"of": obj(["type", "label"], {"type": {"allOf": [ref("namespaced"), engine_name(C.CELLS_ENTITY_TYPES)]}, "label": ref("words")}), "joins": {"description": "A population of junctions: the population whose members its junctions join.", **ref("id")}, **ends, C.SEAM_ORIGIN: {"description": "Only where its tables give seam: the origin its seams carry, whose places are in the frame of the surface whose faces are the members it joins (that the tables give seam, and that such a surface is declared, are the validators').", **ref("origin")}})
            then["allOf"] = [when({"required": [key]}, {"required": ["joins"]}) for key in C.JUNCTION_ENDS.values()]
        else:
            then["required"] = ["frame_id"]
        kinds.append(when(has("kind", {"const": name}), then))
    assert set(checker.DOMAINS) == set(C.DOMAIN_KINDS) and set(EPOCH_EXTRAS) <= set(C.DOMAIN_KINDS), "every kind of domain has its rules here"
    return obj(
        ["domain_id", "kind", "entity_id", "epochs"],
        {
            "domain_id": ref("id"),
            "kind": {"enum": list(C.DOMAIN_KINDS)},
            "entity_id": ref("words"),
            "frame_id": ref("id"),
            "epochs": array_of(obj(["epoch_id", "start_s", "end_s"], {"epoch_id": ref("id"), "start_s": ref("number"), "end_s": ref("number_or_null")}), minItems=1),
        },
        allOf=kinds,
    )


def field_schema():
    """A field, given by a rule or on a grid (revision 2.0, steps 3 and 6: docs/spatial_replay_v2/FIELDS.md): its id,
    label, entity (its medium) and frame; its quantity, a quantity object with no components, sign, sampled_from or
    category (the validators' check_fields), which may list members; and its epochs, at least one, each giving exactly one
    of a rule of a form of the name table with that form's fields and no other form's, in a region of a kind of the
    table, with its origin; and a grid. That the epochs meet in time order inside the run, that a box's low is below its
    high, that every number is finite and a normal a unit vector, are the validators'."""
    kinds = {"number": ref("number"), "triple": ref("triple"), "unit": {"description": "Three numbers, a unit vector (rule 7: its norm is the validators').", **ref("triple")}}
    every = list(dict.fromkeys(name for spec in C.RULE_FORMS.values() for name in spec["fields"]))
    forms = [when(has("form", {"const": form}), {"required": list(spec["fields"]), "properties": {**{name: kinds[kind] for name, kind in spec["fields"].items()}, **{name: False for name in every if name not in spec["fields"]}}}) for form, spec in C.RULE_FORMS.items()]
    corners = list(dict.fromkeys(name for names in C.REGION_KINDS.values() for name in names))
    regions = [when(has("kind", {"const": kind}), {"required": list(names), "properties": {**{name: ref("triple") for name in names}, **{name: False for name in corners if name not in names}}}) for kind, names in C.REGION_KINDS.items()]
    region = obj(["kind"], {"kind": {"enum": list(C.REGION_KINDS)}}, allOf=regions)
    rule = obj(["form", "region", "origin"], {"form": {"enum": list(C.RULE_FORMS)}, "region": region, "origin": ref("origin")}, allOf=forms)
    grid, ruled = C.FIELD_WAYS[1], C.FIELD_WAYS[0]
    # A grid (revision 2.0, step 6): its shape along x, y and z, its low corner, its spacing, whether a value is a cell's
    # or a node's, and on nodes how the field goes between them (linear with its basis); its static present mask, where
    # it gives one. Fewer than 2**32 values, a spacing above 0, and the mask's form are the validators'.
    node, linear = C.GRID_VALUES_AT[1], C.GRID_BETWEEN[1]
    shape = {"type": "array", "items": {"allOf": [ref("count"), {"minimum": 1}]}, "minItems": 3, "maxItems": 3}
    grid_form = obj(
        ["shape", "low", "spacing", "values_at"],
        {"shape": shape, "low": ref("triple"), "spacing": ref("triple"), "values_at": {"enum": list(C.GRID_VALUES_AT)}, "between": {"enum": list(C.GRID_BETWEEN)}, "basis": ref("words"), "arrays": obj(properties={name: ref("id") for name in C.GRID_STATICS}, additionalProperties=False)},
        additionalProperties=False,
        allOf=[
            when(has("values_at", {"const": node}), {"required": ["between"]}, {"properties": {"between": False}}),
            when({"required": ["between"], "properties": {"between": {"const": linear}}}, {"required": ["basis"]}, {"properties": {"basis": False}}),
        ],
    )
    epoch = obj(["epoch_id", "start_s", "end_s"], {"epoch_id": ref("id"), "start_s": ref("number"), "end_s": ref("number_or_null"), ruled: rule, grid: grid_form}, oneOf=[{"required": [ruled]}, {"required": [grid]}])
    # A field's quantity is no vector (field_vector@1 is not designed), no sign, no category, and not itself sampled from
    # a field; members are a grid's (that a field with members gives no rule is the validators').
    one_number = {"properties": {**{key: False for key in ("components", "directed", "sampled_from")}, "role": {"not": {"const": "categorical"}}}}
    return obj(
        ["field_id", "label", "entity_id", "frame_id", "quantity", "epochs"],
        {
            "field_id": ref("id"),
            "label": ref("words"),
            "entity_id": {"description": "The declared entity the field is of: its medium.", **ref("words")},
            "frame_id": ref("id"),
            "quantity": {"allOf": [quantity_schema(), one_number]},
            "epochs": array_of(epoch, minItems=1),
        },
    )


def view_schema():
    defs = common_defs()
    defs.update(track=track_schema(), shape=shape_schema(), event=event_schema())
    frame = obj(
        ["frame_id", "parent_frame_id", "origin"],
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
            "id": {"description": "An entity's id is words (not held to the id form), at most the id's limit of characters (D1 of the lead's review of the combined head).", **ref("words"), "maxLength": C.ID_LIMIT},
            "label": ref("words"),
            "type": {"allOf": [ref("namespaced"), engine_name(C.CELLS_ENTITY_TYPES)]},
            "instance_kind": {"enum": list(C.INSTANCE_KINDS)},
            "lifetime": obj(["birth_s", "death_s"], {"birth_s": ref("number_or_null"), "death_s": ref("number_or_null")}),
            "frame_id": ref("id"),
            "taxon": TAXON,
        },
    )
    relationship = obj(
        ["kind", "from", "to", "intervals"],
        {"kind": ref("words"), "from": ref("words"), "to": ref("words"), "intervals": array_of(obj(["start_s"], {"start_s": ref("number"), "end_s": ref("number_or_null")}))},
    )
    domain = domain_schema()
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
            "reason": {"description": "Why a partial or failed run has no more state, in words: required of both."},
        },
        allOf=[
            when(has("status", {"const": "complete"}), {"properties": {"valid_intervals": {"minItems": 1, "maxItems": 1}}}),
            when(has("status", {"const": "partial"}), {"properties": {"valid_intervals": {"minItems": 1}}}),
            when(has("status", {"enum": ["partial", "failed"]}), {"required": ["reason"], "properties": {"reason": ref("words")}}),
        ],
    )
    sections = ["format", "schema_version", "run_id", "time", "completion", "coordinates", "frames", "entities", "relationships", "representations", "domains", "fields", "streams", "tracks", "events", "provenance", "unavailable", "detail", "required_capabilities", "optional_capabilities"]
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
            "fields": {"description": "The view's fields given by a rule (field_rule@1): required, and empty where there are none.", **array_of(field_schema())},
            "streams": array_of(obj(["stream_id", "segments"], {"stream_id": ref("id"), "segments": array_of(segment, minItems=1)})),
            "tracks": array_of(ref("track")),
            "events": {"anyOf": [array_of(ref("event")), ref("path")]},
            "provenance": obj(properties={"reference": {"description": "The document the provenance names, where it is a string: a path inside the package.", **when({"type": "string"}, ref("path"))}}),
            "unavailable": {"type": "array"},
            "detail": detail_schema(),
            "body_models": {"description": "Optional (revision 2.0, step 8): the run's body models; a view that lists any requires body_model@1.", **array_of(body_model_schema())},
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
    rows = {"row_start": ref("count"), "row_count": {"allOf": [ref("count"), {"minimum": 1}]}, "time_min_s": {"description": "Required on the chunks of an array a segment or a track names, as its first row's time; absent on a curve's material coordinates. Held by the validators."}, "time_max_s": {"description": "As time_min_s, its last row's time."}}
    # Each chunk's least and most (revision 2.0, step 4): numbers, both or neither. Which arrays give them, and that they
    # are the least and the most of the values read, the validators hold (chunk.range). Bricks are step 6's: a chunk
    # gives a brick only where its array gives bricks, at the play level (revision 2.0, step 6; their layout is the
    # validators', chunk.brick); a source package gives none.
    least, most = C.RANGE_KEYS
    rows |= {least: {"description": "On a chunk of an array a scale is read from (a quantity's values that are numbers), with value_max, the least of its values read (where the mask is 1), compared as numbers; neither where none is read, and neither on any other array. Held by the validators.", **ref("number")}, most: {"description": "With value_min: the most of the chunk's values read.", **ref("number")}}
    pair = [when({"required": [least]}, {"required": [most]}), when({"required": [most]}, {"required": [least]})]
    # Both validators hold every entry of `resources`, named by a chunk or not: a path, a whole length and a digest.
    resources = {"description": "Each data file by its path, relative to the index, with its length and digest; every entry is held, and every file it names is read.", **obj(additionalProperties=ref("document"), propertyNames=ref("path"))}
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
        chunk = obj(["source", "row_start", "row_count"], {"source": locator, "resource": False, "brick": False, **rows}, allOf=pair)
        top = {"format": {"const": C.SOURCE_ARRAYS_FORMAT}}
        required = ["format", "schema_version", "run_id", "arrays", "resources"]
    else:
        whole = {"type": "array", "items": ref("count"), "minItems": len(C.GRID_AXES), "maxItems": len(C.GRID_AXES)}
        chunk = obj(["resource", "byte_offset", "byte_length", "row_start", "row_count"], {"resource": ref("path"), "byte_offset": ref("count"), "byte_length": ref("count"), "source": False, "brick": {"description": "Where its array gives bricks: the place of the chunk's brick along z, y and x.", **whole}, **rows}, allOf=pair)
        top = {"format": {"const": C.REPLAY_FORMAT}, "view": ref("path")}
        required = ["format", "schema_version", "run_id", "view", "arrays", "resources"]
    descriptor = obj(
        ["array_id", "dtype", "byte_order", "order", "shape", "axes", "chunks"],
        {
            "array_id": {"description": "The array's id, the same as its key: any words, at most the id's limit of characters (D1 of the lead's review of the combined head).", "type": "string", "maxLength": C.ID_LIMIT},
            "dtype": {"enum": list(C.DTYPES)},
            "byte_order": {"const": C.BYTE_ORDER},
            "order": {"const": C.ARRAY_ORDER},
            "shape": array_of(ref("count"), minItems=1, maxItems=C.AXES_LIMIT),
            "axes": {"type": "array", "items": ref("words"), "uniqueItems": True, "maxItems": C.AXES_LIMIT},
            "index_maps": {"description": "For an axis of `axes`: one id for each place along it, each in words, no two the same. A component axis is mapped to its components and a curve's points to their ids; an entity axis never (revision 2.0 removed index_maps.entity: a place along an entity axis is the track's own entity_ids, in order).", **obj(additionalProperties={"type": "array", "items": ref("words"), "uniqueItems": True}, propertyNames={"not": {"enum": ["entity", "sample"]}})},
            "chunks": array_of(chunk),
            "bricks": False if level == "source" else {"description": "The cells of one brick along z, y and x, each at least 1 (needs array_bricks@1): only a field's values and masks, its levels' and a grid's present mask give them.", "type": "array", "items": {"allOf": [ref("count"), {"minimum": 1}]}, "minItems": len(C.GRID_AXES), "maxItems": len(C.GRID_AXES)},
        },
    )
    body = obj(
        required,
        {
            **top,
            "schema_version": ref("version"),
            "run_id": ref("id"),
            "arrays": obj(additionalProperties=descriptor, propertyNames={"maxLength": C.ID_LIMIT}),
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


def presentation_schema():
    """The document of hints on how a package is first shown (revision 2.0, step 7; docs/spatial_replay_v2/
    PRESENTATION.md), at either level. A document this schema refuses is no package's problem: the validators drop it
    whole with the note presentation.dropped, and the package stays sound. That an id of the opening names a run, a
    comparison or a preset that is declared, a preset's tests, and a hinted time against its run are the validators'. A
    field the document does not name drops it (the lane's choice), so each object is closed."""
    defs = common_defs()
    # The population's id, its lookahead counting to the member's mark and not to the end of the whole (D2 of the lead's
    # review of the combined head, 11 December 2026: the id's limit counted the mark and the number too, and refused a
    # population's id of 256 characters with a number, which both validators take), then the mark and the number. The
    # one place a pattern of the contract is built by joining patterns.
    mark = re.escape(C.MEMBER_MARK)
    head = C.ID_PATTERN.replace("$)", f"{mark})", 1)
    assert head != C.ID_PATTERN and head.startswith("^(?="), C.ID_PATTERN
    member = head.rstrip("$") + mark + C.MEMBER_NUMBER_PATTERN.lstrip("^")
    defs["entity"] = {"description": "An entity's id, or a member of a population: the population's id, a colon and its number in decimal digits written the one way.", "anyOf": [ref("id"), {"type": "string", "pattern": member}]}
    nothing = {"type": "null"}
    series = obj(
        ["track_id"],
        {"track_id": ref("id"), "entity_id": {"anyOf": [ref("entity"), nothing]}, "member_id": {"anyOf": [ref("id"), nothing]}, "worked": {"anyOf": [{"enum": list(C.WORKED)}, nothing]}},
        additionalProperties=False,
    )
    pair = when(has("kind", {"const": "pair"}), {"properties": {"series": {"minItems": C.PAIR_SERIES, "maxItems": C.PAIR_SERIES}}})
    chart = obj(
        ["chart_id", "series"],
        {"chart_id": ref("id"), "label": {"type": ["string", "null"]}, "kind": {"description": f"A word of the viewer's table of kinds ({', '.join(C.CHART_KINDS)}); another word is drawn as the viewer's default, and is no breach. The recorder refuses it.", "type": ["string", "null"]}, "series": array_of(series, minItems=1)},
        additionalProperties=False,
        allOf=[pair],
    )
    preset = obj(list(C.PRESET_KEYS), {"preset_id": ref("id"), "label": ref("words"), "frame_id": ref("id"), "position": ref("triple"), "target": ref("triple"), "up": ref("triple")}, additionalProperties=False)
    colour = {"oneOf": [obj([way], {key: ref("id") for key in keys}, additionalProperties=False) for way, keys in C.COLOUR_KEYS.items()]}
    # The four additions to an opening (approved by the lead on 10 December 2026): a field shown first by its id or with the
    # ways it is drawn, an exchange, the trails of a part's kind, and the part whose card is open.
    drawn = {"description": f"Words of the viewer's table of ways to draw a field ({', '.join(C.FIELD_DRAWN)}); another word, and a way the field cannot take in a run (a volume of a field with no epoch on a grid of more than one value along each axis), is drawn as the viewer's default, and is no breach. The recorder refuses both.", "anyOf": [array_of(ref("words")), nothing]}
    field = {"anyOf": [ref("id"), obj(["field_id"], {"field_id": ref("id"), "drawn": drawn}, additionalProperties=False)]}
    exchange = obj(["track_id"], {"track_id": ref("id"), "entity_id": {"anyOf": [ref("entity"), nothing]}}, additionalProperties=False, description="What moved between bodies and a field, shown first: an exchange's track, for every body or for the one entity or member named.")
    opening = obj(
        properties={
            "run_ids": array_of(ref("id"), minItems=min(C.OPENING_RUNS), maxItems=max(C.OPENING_RUNS), uniqueItems=True),
            "comparison_id": ref("id"),
            "time_s": ref("number"),
            "side": {"enum": list(C.SIDES)},
            "camera_preset_id": ref("id"),
            "centre_on": ref("entity"),
            "colour_by": colour,
            "fields": array_of(field, uniqueItems=True, description="The fields shown first, each once (by its id, or {field_id, drawn}): that a field is given once across both forms is the validators'."),
            "exchange": exchange,
            "trails_of": {"description": "The trails shown first: of every body of that entity's type, or of every member of that member's population, its own standing out.", **ref("entity")},
            "select": {"description": "The part whose card is open first.", **ref("entity")},
        },
        additionalProperties=False,
        **{"not": {"required": ["run_ids", "comparison_id"]}},
    )
    body = obj(
        ["format", "schema_version"],
        {"format": {"const": C.PRESENTATION_FORMAT}, "schema_version": ref("version"), "says": ref("words"), "opening": opening, "charts": array_of(chart), "camera_presets": array_of(preset)},
        additionalProperties=False,
    )
    return schema(f"{C.PRESENTATION_FORMAT}: how a spatial replay package is first shown, at either level", f"The document of hints the manifest's `presentation` names ({C.PRESENTATION_FILE} as the recorder writes it), at most {C.PRESENTATION_LIMIT:,} bytes. A document this schema refuses is dropped whole with the note presentation.dropped, and the package stays sound.", defs, body)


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
        "presentation.schema.json": presentation_schema(),
    }
    return {name: C.json_bytes(data) for name, data in documents.items()}


# ---------------------------------------------------------------- the tables of the readable contract

# What a track of each kind holds, as the validator reads it: a label, and a track of that kind to ask TRACKS with.
VARIANTS = [
    ("`phase`", {"kind": "phase"}),
    ("`quantity`, a number", {"kind": "quantity", "quantity": {"role": "state"}}),
    ("`quantity`, a number over its members", {"kind": "quantity", "quantity": {"role": "state", "members": [{"member_id": "m0", "label": "First"}]}}),
    ("`quantity`, a vector", {"kind": "quantity", "quantity": {"role": "state", "components": list(C.COMPONENT_AXES["xyz"])}}),
    ("`quantity`, a category", {"kind": "quantity", "quantity": {"role": "categorical"}}),
    ("`rigid_pose`", {"kind": "rigid_pose"}),
    ("`position`", {"kind": "position"}),
    ("`direction`", {"kind": "direction"}),
    ("`curve`", {"kind": "curve"}),
    ("`material_frames`", {"kind": "material_frames"}),
    ("`surface`", {"kind": "surface"}),
    ("`field`", {"kind": "field"}),
    ("`exchange`", {"kind": "exchange"}),
]


def code(items, joiner=", "):
    return joiner.join(f"`{item}`" for item in items)


def track_table():
    """The table of the kinds of track: each one's capability, its arrays (the axes after `sample`, the dtypes) and the
    interpolations each array allows, from the validator's TRACKS."""
    lines = ["| Kind | Capability | Arrays: role, axes after `sample`, dtypes | Interpolations allowed |", "| --- | --- | --- | --- |"]
    kinds = set()
    for label, track in VARIANTS:
        kinds.add(track["kind"])
        arrays, policies = checker.TRACKS[track["kind"]]["arrays"](track)
        # Its kind's capability first, then what its fields need (the validator's track_needs: a quantity's members).
        needs = lambda track: " and ".join(f"`{name}`" for name in [checker.capability_of(track), *sorted(checker.track_needs(track) - {checker.capability_of(track)})])  # noqa: E731
        capability = needs(track)
        # A quantity on a domain's elements, by its association (the validator's PLACES): its capability and its axes.
        placed = [(checker.elements_words(place["axis"]), {**track, "association": name}) for name, place in checker.PLACES.items() if "by" in place] if track["kind"] == "quantity" else []
        capability += "".join(f"; on {words}, {needs(other)}" for words, other in placed)
        parts = []
        for role, (axes, dtypes) in arrays.items():
            elsewhere = [f"on {words} `[{', '.join(checker.TRACKS['quantity']['arrays'](other)[0][role][0])}]`" for words, other in placed]
            shape = f"`[{', '.join(axes)}]`" + (f" ({'; '.join(elsewhere)})" if elsewhere else "")
            parts.append(f"`{role}`: {shape}, {code(dtypes, ' or ')}")
        if track["kind"] == "curve":
            parts.append("and `material`, a static array (below)")
        if track["kind"] == "field":
            parts.append("with a last axis `member` where its field lists members; `validity` over `[z, y, x]`; and at the play level its levels (below)")
        if track["kind"] == "exchange":
            parts.append("`amount` with a last axis `member` where its field lists members; and `validity` over `[entity]`, always given")
        allowed = [code(policy) if list(policies) == ["value"] else f"`{role}`: {code(policy)}" for role, policy in policies.items()]
        lines.append(f"| {label} | {capability} | {'; '.join(parts)} | {'; '.join(allowed)} |")
    assert kinds == set(checker.TRACKS) == set(C.TRACK_KINDS), "every kind of track is in the table"
    return "\n".join(lines)


def shape_table():
    """The table of the kinds of shape: each one's capability (the name table's shape_capability), its dimensions by their
    rules (the validator's SHAPES, DIMENSIONS and RULE_WORDS), what it stands at or follows, its rule across its
    dimensions (ACROSS), and whether it may say see_through."""
    lines = ["| Kind | Capability | Its fields, each required | What follows | `see_through` |", "| --- | --- | --- | --- | --- |"]
    for kind, spec in checker.SHAPES.items():
        fields = [f"`{name}` ({checker.RULE_WORDS[checker.DIMENSIONS[name]]})" for name in spec["fields"]]
        fields += {"heading_glyph": ["`direction_track_id`"], "polyline": ["`curve_track_id`"], "tube": ["`curve_track_id`"]}.get(kind, [])
        fields += ["`domain_id`"] if kind in checker.SHAPE_DOMAINS else []
        follows = ["exactly one of `position` (three numbers) and `position_track_id`"] if kind in ("marker", "heading_glyph") else []
        follows += [checker.ACROSS[spec["across"]][1]] if spec["across"] else []
        follows += ["no `position`"] if not spec["placed"] else []
        capability = f"`{C.SHAPE_CAPABILITY[kind]}`" if kind in C.SHAPE_CAPABILITY else "none"
        see = f"`true` or `false`, optional (`{C.SEE_THROUGH_CAPABILITY}`)" if spec["inside"] else "never"
        lines.append(f"| `{kind}` | {capability} | {', '.join(fields) or 'none'} | {'; '.join(follows)} | {see} |")
    return "\n".join(lines)


def code_table():
    """The table of the codes: the tools' validator's CODES, in its order and with its words."""
    lines = ["| Code | Kind | What it means |", "| --- | --- | --- |"]
    lines += [f"| `{name}` | {kind} | {means} |" for name, (kind, means) in checker.CODES.items()]
    return "\n".join(lines)


def capability_table():
    """The table of the capabilities: the name table's, in its order and with its words."""
    lines = ["| Capability | A package that requires it holds |", "| --- | --- |"]
    lines += [f"| `{name}` | {says} |" for name, says in C.CAPABILITIES.items()]
    return "\n".join(lines)


TABLES = {"track kinds": track_table, "shape kinds": shape_table, "capabilities": capability_table, "codes": code_table}


def contract(text):
    """The readable contract with each of its marked tables written anew; None where a mark is missing."""
    for name, make in TABLES.items():
        begin, end = f"<!-- {name}: written by tools/replay_schema.py; do not edit by hand -->\n", f"\n<!-- end of {name} -->"
        start, stop = text.find(begin), text.find(end)
        if start < 0 or stop < start:
            return None
        text = text[: start + len(begin)] + make() + text[stop:]
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="write the files under schema/spatial_replay/ and the tables of schema/SPATIAL_REPLAY.md")
    action.add_argument("--check", action="store_true", help="exit 1 where a committed file or table is not what --write writes")
    args = parser.parse_args(argv)
    wanted = files()
    text = CONTRACT.read_text(encoding="utf-8")
    written = contract(text)
    if written is None:
        print("schema/SPATIAL_REPLAY.md does not mark the tables this tool writes", file=sys.stderr)
        return 1
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, raw in wanted.items():
            (OUT / name).write_bytes(raw)
        CONTRACT.write_text(written, encoding="utf-8")
        print(f"wrote {len(wanted)} files under schema/spatial_replay/ and {len(TABLES)} tables of schema/SPATIAL_REPLAY.md")
        return 0
    differ = [name for name, raw in wanted.items() if not (OUT / name).is_file() or (OUT / name).read_bytes() != raw]
    stray = sorted(path.name for path in OUT.glob("*") if path.name not in wanted) if OUT.is_dir() else []
    for name in differ:
        state = "is not there" if not (OUT / name).is_file() else "is not what `python3 -I tools/replay_schema.py --write` writes"
        print(f"schema/spatial_replay/{name} {state}", file=sys.stderr)
    for name in stray:
        print(f"schema/spatial_replay/{name} is not a file this tool writes", file=sys.stderr)
    if written != text:
        print(f"schema/SPATIAL_REPLAY.md: its tables of {', '.join(TABLES)} are not what `python3 -I tools/replay_schema.py --write` writes", file=sys.stderr)
    return 1 if differ or stray or written != text else 0


if __name__ == "__main__":
    sys.exit(main())
