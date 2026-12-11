#!/usr/bin/env python3
"""Write the conformance fixtures of the spatial replay contract, v2: small source packages with invented numbers.

    python3 -I tools/make_replay_fixtures.py OUT [--only NAME ...] [--list]

Each fixture is one source package (cells.experiment_package@3, level "source") in OUT/NAME, written to the same
bytes every time. No engine runs: every number is invented, every package says so (`example`), and nothing in one is
a result. The fixtures are what the packager (tools/pack_replay.py), the two validators and the reader's tests read.

The contract is schema/SPATIAL_REPLAY.md, at revision 1.7 of docs/spatial_replay_v2/SPECIFICATION.md, with the cut of
revision 2.0 drafted on this branch (the formats @3, the schema version 3.0.0) and its steps built so far: among them,
step 4's storage, each chunk's least and most of an array a scale is read from (written by write_run, from the view)
and no map of an entity axis; and the first half of step 5, a population (the fixture `populations`, which --members
writes larger for measuring, never committed). Standard library only.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import sys
import zipfile
from array import array
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_replay_package as V  # noqa: E402  (the contract's validator: which arrays give each chunk's least and most)
from lib import replay_contract as C  # noqa: E402

MADE_BY = "visualizer/tools/make_replay_fixtures.py"
MADE = "2026-11-30T00:00:00Z"  # the one time every fixture states: a fixture is the same bytes whenever it is written
LICENCE = "MIT"
NOT_CHECKED = {"status": "not_checked", "says": "Invented numbers: nothing is checked against a model or a measurement."}


# ---------------------------------------------------------------- arrays of one run


def npy_bytes(dtype, shape, raw):
    """One .npy file (version 1.0) of little-endian values in C order, as NumPy writes it."""
    header = f"{{'descr': '{C.NPY_DESCR[dtype]}', 'fortran_order': False, 'shape': ({', '.join(map(str, shape))}{',' if len(shape) == 1 else ''}), }}"
    header += " " * (-(10 + len(header) + 1) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + raw


class Arrays:
    """The arrays of one source run: collected as flat lists in C order, then written as one data file with its index
    (cells.source_arrays@3). The file is raw little-endian values, or an .npz of one member for each array, as a
    run that saves with NumPy writes."""

    def __init__(self, run_id):
        self.run_id = run_id
        self.items = []

    def add(self, array_id, dtype, axes, shape, values, *, index_maps=None, times=None):
        """One array. `times` are the times of its rows where axis zero is `sample`: its chunk states their bounds.
        `index_maps` maps a component axis to its components and a curve's points to their ids. A map of an entity axis
        is not written: revision 2.0 removed it (step 4), a place along that axis being the track's own entity_ids, and
        the tools that write packages of their own with these functions (tools/lib/spatial_test_packages.py,
        tools/make_chart_fixture.py) still hand one in."""
        if len(values) != math.prod(shape):
            raise ValueError(f"{array_id}: {len(values)} values for the shape {shape}")
        maps = {axis: ids for axis, ids in (index_maps or {}).items() if axis != "entity"}
        self.items.append({"array_id": array_id, "dtype": dtype, "axes": list(axes), "shape": list(shape), "values": values, "index_maps": maps, "times": times})
        return array_id

    def write(self, folder, kind="raw", scaled=None, fields=None):
        """Write the data file under `folder` and return the index document. A run with no array has no data file.
        `scaled`: each array a scale is read from, with its entry's mask or None (the validator's range_arrays): its
        one chunk gives the least and the most of its values that are read, or neither where none is (revision 2.0,
        step 4). `fields`: each value array of a field's track, with its mask, its grid's present mask, its cells and
        its members (the validator's field_range_arrays), its pair over the values read where both masks are 1 (step
        6)."""
        if not self.items:
            return {"format": C.SOURCE_ARRAYS_FORMAT, "schema_version": C.SCHEMA_VERSION, "run_id": self.run_id, "arrays": {}, "resources": {}}
        resource = "data/native-0000.bin" if kind == "raw" else "data/native-0000.npz"
        raw, arrays, members = bytearray(), {}, []
        scaled = scaled or {}
        stored = {item["array_id"]: array(C.DTYPES[item["dtype"]][0], item["values"]) for item in self.items}  # as the file holds them
        for item in self.items:
            code, size = C.DTYPES[item["dtype"]]
            packed = array(code, item["values"])
            if sys.byteorder != "little":
                packed.byteswap()
            if kind == "raw":
                raw += bytes(-len(raw) % C.RESOURCE_ALIGN)
                source = {"kind": "raw", "resource": resource, "byte_offset": len(raw), "byte_length": len(packed) * size}
                raw += packed.tobytes()
            else:
                member = item["array_id"].replace("-", "_")
                source = {"kind": "npz_member", "resource": resource, "member": member}
                members.append((member, npy_bytes(item["dtype"], item["shape"], packed.tobytes())))
            chunk = {"source": source, "row_start": 0, "row_count": item["shape"][0]}
            if item["times"] is not None:
                chunk["time_min_s"], chunk["time_max_s"] = item["times"][0], item["times"][-1]
            if item["array_id"] in scaled:
                shape, mask = item["shape"], scaled[item["array_id"]]
                found = V.least_most(stored[item["array_id"]], stored[mask] if mask else None, 0, shape[0], shape[1], math.prod(shape[2:]))
                chunk.update(zip(C.RANGE_KEYS, found) if found else {})
            if item["array_id"] in (fields or {}):
                spec, rows = fields[item["array_id"]], item["shape"][0]
                mask, present = (stored[spec[name]] if spec[name] else None for name in ("mask", "present"))
                keep = V.read_keep(mask, present, rows, math.prod(spec["cells"]))
                found = V.grid_least_most(stored[item["array_id"]], keep, spec["cells"], spec["per"], range(rows), [(0, n) for n in spec["cells"]])
                chunk.update(zip(C.RANGE_KEYS, found) if found else {})
            arrays[item["array_id"]] = {"array_id": item["array_id"], "dtype": item["dtype"], "byte_order": C.BYTE_ORDER, "order": C.ARRAY_ORDER, "shape": item["shape"], "axes": item["axes"], "index_maps": item["index_maps"], "chunks": [chunk]}
        if kind != "raw":
            # A zip that is the same bytes whenever it is written: stored, one date, one set of attributes.
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
                for member, data in members:
                    info = zipfile.ZipInfo(f"{member}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                    info.create_system, info.external_attr = 3, 0o644 << 16
                    archive.writestr(info, data)
            raw = buffer.getvalue()
        path = folder / resource
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(raw))
        return {"format": C.SOURCE_ARRAYS_FORMAT, "schema_version": C.SCHEMA_VERSION, "run_id": self.run_id, "arrays": arrays, "resources": {resource: {"byte_length": len(raw), "sha256": C.sha256(bytes(raw))}}}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(C.json_bytes(data))


# The parameters the packages of this tool's functions give a run, each with its label and its unit (revision 2.0,
# step 2: docs/spatial_replay_v2/COMPARISONS.md). A manifest declares those its runs and refused picks give, in the order
# they first stand there. Invented, as every number here is; a parameter whose values are words, or true or false, has
# the unit "1".
PARAMETERS = {
    "quarter_turns_forward": ("Quarter turns forward", "1"),
    "quarter_turns_back": ("Quarter turns back", "1"),
    "sample_interval_s": ("Time between two samples", "s"),
    "drag_pN_nm_s_per_rad": ("Drag on the shaft", "pN nm s/rad"),
    "torque_pN_nm": ("The size of the torque set", "pN nm"),
    "planned_end_s": ("The time the run was to end at", "s"),
    "fast_interval_s": ("Time between two fast samples", "s"),
    "slow_interval_s": ("Time between two slow samples", "s"),
    "rate": ("The parts' rates, as a share of the full rates", "1"),
    "move_per_step_nm": ("How far the rod moves in a step", "nm"),
    "division_s": ("The time a cell divides at", "s"),
    "drag": ("Drag on the part", "pN nm s"),
    "model": ("The model of the part", "1"),
    "setting_held": ("The drive's setting held all through", "1"),
    "turns_per_s": ("The wheel's turns a second at the start", "1/s"),
    "samples": ("Samples of the fast stream", "1"),
    "gate_opens_s": ("The time the gate opens at", "s"),
    "switch_s": ("The time of the switch", "s"),
    "bodies": ("Bodies in the picture", "1"),
    "rise": ("The rise of the medium's level along x while it is a gradient", "1/nm"),
    "members_most": ("The most members an epoch of the population holds", "1"),
    "cells": ("The cells of the sheet", "1"),
    "speed_nm_s": ("The bodies' speed along x", "nm/s"),
}


def declared(*entries):
    """The manifest's `parameters`: each parameter the entries give, in the order it first stands, from PARAMETERS."""
    names = list(dict.fromkeys(name for entry in entries for name in entry.get("parameters", {})))
    return [{"parameter_id": name, "label": PARAMETERS[name][0], "unit": PARAMETERS[name][1]} for name in names]


def hinted(folder, hints):
    """Write a fixture's document of hints on how it is first shown (revision 2.0, step 7; PRESENTATION.md) at its top,
    with the format and the version, and give the manifest's entry that names it."""
    write_json(folder / C.PRESENTATION_FILE, {"format": C.PRESENTATION_FORMAT, "schema_version": C.SCHEMA_VERSION, **hints})
    return {"file": C.PRESENTATION_FILE}


def manifest(experiment, subjects, runs, capabilities, refused=None, comparisons=(), presentation=None):
    """A source manifest of a fixture: its words, its parameters (those its runs and refused picks give), its runs (and the
    picks a check refused, where there are any), the comparisons it states (none unless given), its document of hints
    (`hinted`, where it has one), and that its numbers are invented."""
    data = {
        "format": C.PACKAGE_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "level": "source",
        "experiment": {**experiment, "status": "Conformance fixture with invented numbers: not a run of any experiment", "judgement": {"judged": False}},
        "example": {"says": C.EXAMPLE_SAYS, "made_by": MADE_BY},
        "subjects": subjects,
        "parameters": declared(*runs, *(refused or [])),
        "runs": runs,
        "comparisons": list(comparisons),
        "provenance": {"made_by": MADE_BY, "engine": None, "says": "Written by the viewer's fixture tool. No engine ran."},
        "visibility": "public",
        "licence": LICENCE,
        "required_capabilities": capabilities,
        "optional_capabilities": [],
        "created_utc": MADE,
    }
    if refused is not None:
        data["refused"] = refused
    if presentation is not None:
        data["presentation"] = presentation
    return data


def run_entry(run_id, case_id, label, parameters, replicate=None):
    """A run's entry: its ids, its words, its files and its parameters, and which repeat of its case it is, where given."""
    entry = {"run_id": run_id, "case_id": case_id}
    if replicate is not None:
        entry["replicate"] = replicate
    return entry | {"label": label, "view": f"runs/{run_id}/view.json", "source_arrays": f"runs/{run_id}/source_arrays.json", "parameters": parameters}


def evidence(run_id):
    return {"run_id": run_id, "validation": {"numerical": NOT_CHECKED, "physical": NOT_CHECKED, "biological": NOT_CHECKED}, "references": []}


IDENTITY = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
ALWAYS = {"birth_s": None, "death_s": None}
INVENTED = {"kind": "simulated", "provider_ref": "fixture", "says": "Invented numbers, written as a model's output would be."}
SET = {"kind": "prescribed", "provider_ref": "fixture", "says": "Invented numbers, written as an experiment's schedule would be."}
DRAWN = {"kind": "illustrative", "says": "Drawn for context. No state of a model is behind it."}
WORDS = {"positive": "counter-clockwise", "negative": "clockwise", "seen_from": "the positive end of the mount axis"}


def invented(follows, recording=(), rendering=(), physical=()):
    """A view's three declarations of detail (section 10.3) for invented numbers: no model was solved, and its numbers
    follow the rule given in words. A fixture may declare more of each."""
    entry = {"id": "invented", "applies_to": "run", "says": f"Invented numbers: no model was solved. {follows}"}
    return {"physical_approximation": [entry, *physical], "recording_reduction": list(recording), "rendering_representation": list(rendering)}


def view_of(run_id, start, end, *, capabilities, streams, tracks, detail, frames=(), entities=(), relationships=(), shapes=(), events=(), completion=None, domains=(), fields=()):
    """A run's view with every section the contract asks for, each written even where it is empty."""
    view = {
        "format": C.VIEW_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "run_id": run_id,
        "time": {"origin": "The first sample of the invented schedule", "start_s": start, "end_s": end},
        "completion": completion or {"status": "complete", "valid_intervals": [{"start_s": start, "end_s": end}]},
        "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": C.QUATERNION_ORDER},
        "frames": list(frames),
        "entities": list(entities),
        "relationships": list(relationships),
        "representations": list(shapes),
        "domains": list(domains),
        "fields": list(fields),
        "streams": list(streams),
        "tracks": list(tracks),
        "events": events if isinstance(events, str) else list(events),
        "provenance": {"reference": "evidence.json"},
        "unavailable": [],
        "required_capabilities": capabilities,
        "optional_capabilities": [],
        "detail": detail,
    }
    return view


def write_run(folder, run_id, view, arrays, *, kind="raw", events=None):
    """One run's files: its arrays and their index, its view, its evidence, and its events where they are a file. Each
    chunk of an array its view reads a scale from gives its least and most (revision 2.0, step 4)."""
    write_json(folder / "runs" / run_id / "source_arrays.json", arrays.write(folder / "runs" / run_id, kind, V.range_arrays(view), V.field_range_arrays(view)))
    write_json(folder / "runs" / run_id / "view.json", view)
    write_json(folder / "runs" / run_id / "evidence.json", evidence(run_id))
    if events is not None:
        write_json(folder / "runs" / run_id / "events.json", {"run_id": run_id, "events": events})


def shaft_on_body(track_id):
    """The frames, entities and shapes of an invented shaft on an invented body, the shaft turned by a phase track."""
    frames = [
        {"frame_id": "body-frame", "parent_frame_id": "world", "static": IDENTITY, "origin": DRAWN},
        {
            "frame_id": "shaft-frame",
            "parent_frame_id": "body-frame",
            "phase_attachment": {"track_id": track_id, "axis_in_mount": [0.0, 0.0, 1.0], "mount": {"position": [10.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}, "rest": {"position": [1.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}},
            "origin": {**DRAWN, "says": "The mount and its axis are drawn for context: the direction drawn is a convention of the picture."},
        },
    ]
    entities = [
        {"id": "body-0", "label": "Body", "type": "example.body", "instance_kind": "context", "lifetime": ALWAYS, "frame_id": "body-frame"},
        {"id": "shaft-0", "label": "Shaft", "type": "example.shaft", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": "shaft-frame"},
    ]
    shapes = [
        {"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "body-frame", "kind": "sphere", "radius": 8.0, "origin": DRAWN},
        {"representation_id": "shaft-shape", "entity_id": "shaft-0", "frame_id": "shaft-frame", "kind": "capsule", "axis": [0.0, 0.0, 1.0], "length": 6.0, "radius": 0.5, "origin": DRAWN},
        {"representation_id": "shaft-mark", "entity_id": "shaft-0", "frame_id": "shaft-frame", "kind": "marker", "position": [0.5, 0.0, 0.0], "origin": DRAWN},
    ]
    return frames, entities, shapes


def phase_track(track_id, stream_id, entries):
    return {"track_id": track_id, "kind": "phase", "label": "Shaft angle", "entity_ids": ["shaft-0"], "unit": "rad", "unwrapped": True, "stream_id": stream_id, "direction_words": WORDS, "zero_definition": "The shaft's angle at the first sample", "segments": entries, "origin": INVENTED}


def quantity_track(track_id, stream_id, label, meaning, unit, role, entries, *, sign=None, origin=INVENTED, categories=None, entity="shaft-0", vector_in=None):
    """A quantity on one entity: a number, a category (`categories`), or a vector of x, y and z in the frame `vector_in`."""
    quantity = {"meaning": meaning, "unit": unit, "role": role}
    if sign:
        quantity["sign"] = sign
    if categories:
        quantity["categories"] = categories
    if vector_in:
        quantity["components"], quantity["basis_frame_id"] = list(C.COMPONENT_AXES["xyz"]), vector_in
    return {"track_id": track_id, "kind": "quantity", "label": label, "entity_ids": [entity], "stream_id": stream_id, "quantity": quantity, "segments": entries, "origin": origin}


def cut_stream(arrays, name, steps, dt):
    """The segments of a stream cut once: each a list of sample numbers n (times n dt), the first ending in a left-limit
    sample, the state just before the cut. Returns the stream's segments and each one's times."""
    segments, times_of = [], []
    for g, numbers in enumerate(steps):
        times = [n * dt for n in numbers]
        final = g == len(steps) - 1
        segment = {"segment_id": f"s{g}", "support": {"start_s": times[0], "end_s": times[-1], "end_inclusive": final}, "time": arrays.add(f"{name}-time-s{g}", "float64", ["sample"], [len(times)], times, times=times)}
        if not final:
            segment["terminal_sample_role"] = "left_limit"
        segments.append(segment)
        times_of.append(times)
    return segments, times_of


# ---------------------------------------------------------------- the fixtures


def many_turns(out):
    """A shaft on a body that turns a quarter turn each sample for 200 turns, then turns back for 100.

    One stream, one segment: the phase is continuous at the reversal. The sample times are n/1024 s and the phase is
    n times a quarter turn, so a reader's answers can be written down by hand: at sample 1 the shaft's frame is turned
    a quarter turn, right-handed, about its mount's +z. A second stream keeps every 64th sample of the same angle: its
    values exist at its samples only, since nothing between two of them says how many turns went by.
    """
    run_id, dt, quarter = "turns-a", 1.0 / 1024.0, math.pi / 2.0
    forward, back = 800, 400
    steps = list(range(forward + 1)) + [forward - k for k in range(1, back + 1)]
    times = [n * dt for n in range(len(steps))]
    phase = [k * quarter for k in steps]
    end = times[-1]
    sparse = list(range(0, len(steps), 64)) + [len(steps) - 1]

    arrays = Arrays(run_id)
    arrays.add("shaft-time", "float64", ["sample"], [len(times)], times, times=times)
    arrays.add("shaft-phase-values", "float64", ["sample", "entity"], [len(times), 1], phase, index_maps={"entity": ["shaft-0"]}, times=times)
    arrays.add("sparse-time", "float64", ["sample"], [len(sparse)], [times[n] for n in sparse], times=[times[n] for n in sparse])
    arrays.add("sparse-angle-values", "float64", ["sample", "entity"], [len(sparse), 1], [phase[n] for n in sparse], index_maps={"entity": ["shaft-0"]}, times=[times[n] for n in sparse])

    frames, entities, shapes = shaft_on_body("shaft-phase")
    whole = {"start_s": 0.0, "end_s": end, "end_inclusive": True}
    view = view_of(
        run_id,
        0.0,
        end,
        capabilities=["raw_binary@1", "phase_attachment@1", "entity_quantity@1"],
        detail=invented("The angle is a quarter turn more at each sample for 200 turns, then a quarter turn less for 100."),
        frames=frames,
        entities=entities,
        shapes=shapes,
        relationships=[{"kind": "part_of", "from": "shaft-0", "to": "body-0", "intervals": [{"start_s": 0.0, "end_s": None}]}],
        streams=[
            {"stream_id": "shaft", "label": "Shaft, every sample", "segments": [{"segment_id": "s0", "support": whole, "time": "shaft-time"}]},
            {"stream_id": "sparse", "label": "Shaft, every 64th sample", "segments": [{"segment_id": "s0", "support": whole, "time": "sparse-time"}]},
        ],
        tracks=[
            phase_track("shaft-phase", "shaft", [{"segment_id": "s0", "arrays": {"value": "shaft-phase-values"}, "interpolation": {"value": "phase_linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples, with the reversal on a sample"}}]),
            quantity_track("sparse-angle", "sparse", "Shaft angle, kept sparsely", "The shaft's unwrapped angle, kept at every 64th sample", "rad", "state", [{"segment_id": "s0", "arrays": {"value": "sparse-angle-values"}, "interpolation": {"value": "sample_only"}}]),
        ],
    )
    folder = out / "many-turns"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-many-turns", "title": "Many turns (conformance fixture)", "question": "Does a recorded angle keep its whole turns and its reversal?", "description": "An invented shaft turns a quarter turn each sample for 200 turns, then turns back for 100. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented shaft on an invented body"}],
            [run_entry(run_id, "a", "A quarter turn each sample", {"quarter_turns_forward": forward, "quarter_turns_back": back, "sample_interval_s": dt})],
            ["raw_binary@1", "phase_attachment@1", "entity_quantity@1"],
        ),
    )
    return folder


def driven_detail(dt, drag=1.0, torque=64.0):
    """The driven shaft's three declarations of detail, each list filled: what its invented numbers follow, how they
    were kept, and how they are drawn. Between them they apply to the run, to tracks, to an entity and to shapes.

    Revision 2.0, step 8 (MODELLED_PARTS.md): the rule names its pieces, in the invented namespace `example` (a package
    that carries example names none in `cells`), and its numbers as it ran, each with where it comes from; and the run's
    own entry is a component with no shape, the drive: it has a label, reads the shaft's angle, sets the torque and the
    work it does, and says each change of the torque as an event of the kind example.torque_set. The rule reads the
    torque the drive sets, so a card joins the two. (The drive is the run's own entry, not one of its own, so that the
    list of what the run models is the one the view's checks hold.)"""
    rule = {
        "id": "speed-rule",
        "applies_to": {"tracks": ["shaft-speed", "shaft-work", "shaft-heat"]},
        "says": "The rule the invented numbers follow: a shaft with no inertia, whose speed follows the torque at once.",
        "model": "A stated rule, not a solved model: a shaft with no inertia under a set torque against a linear drag",
        "equations": "speed = torque / drag; the rate of work = torque times speed; the rate of heat = drag times speed squared",
        "resolved": ["The shaft's angle", "The shaft's angular speed"],
        "eliminated": ["The shaft's inertia"],
        "assumptions": ["The drag is the same throughout a run", "The torque changes only where an event says so"],
        "validity": "These invented numbers only",
        "pieces": [{"id": "example.model.driven_shaft@1", "role": "model"}, {"id": "example.law.linearDrag@2", "role": "law"}],
        "parameters": [
            {"parameter_id": "drag_pN_nm_s_per_rad", "value": drag, "source": "Invented: the arm's own setting, as its run's parameters give it"},
            {"parameter_id": "torque_pN_nm", "value": torque, "source": "Invented: the size of the torque the drive sets, as a measurement's reference would be given"},
        ],
        "reads": {"tracks": ["shaft-torque"]},
        "sets": {"tracks": ["shaft-speed", "shaft-heat"]},
    }
    drive = {
        "label": "The invented drive",
        "reads": {"tracks": ["shaft-phase"]},
        "sets": {"tracks": ["shaft-torque", "shaft-work"], "event_kinds": ["example.torque_set"]},
        "pieces": [{"id": "example.operator.stepped_drive@1", "role": "operator"}],
        "parameters": [{"parameter_id": "torque_pN_nm", "value": torque, "source": "Invented: set by the example"}],
    }
    kept = [
        {
            "id": "every-step",
            "applies_to": {"tracks": ["shaft-phase", "shaft-speed", "shaft-work", "shaft-heat"]},
            "says": f"The mechanics are kept at every step of {dt:g} s in 64-bit numbers, and cut at each change of the torque.",
            "stage": "source",
            "sampling": f"Every {dt:g} s, with a left-limit sample at each change of the torque",
            "precision": "64-bit numbers",
            "interpolation": "The angle and the energies change at a constant rate between two steps; the speed is held from one step to the next",
        },
        {
            "id": "speed-at-changes",
            "applies_to": {"tracks": ["shaft-speed"]},
            "says": "As the engine saves a rotor's speed: one row at a change of the torque, which holds the speed of the step that starts there. The speed just before a change has no saved value: its left-limit sample there is masked.",
            "stage": "source",
            "sampling": "One row at each change of the torque, given to the step that starts there",
        },
        {"id": "one-shaft", "applies_to": {"entities": ["shaft-0"]}, "says": "Only the shaft is recorded: the body it is on is drawn for context.", "selection": "The one shaft"},
    ]
    drawn = [
        {"id": "body-drawn", "applies_to": {"representations": ["body-shape"]}, "says": "The body is a sphere drawn for context: no state of a model is behind it.", "primitive": "A sphere", "magnification": "None: drawn in the run's nanometres", "context_only": True},
        {"id": "shaft-drawn", "applies_to": {"representations": ["shaft-shape", "shaft-mark"]}, "says": "The shaft is drawn as a capsule with a mark on it, turned by its recorded angle; their sizes are the picture's choice.", "primitive": "A capsule and a marker", "tessellation": "The picture's own", "context_only": False},
    ]
    detail = invented("The speed is the torque over the drag; the angle, the work and the heat follow from it.", recording=kept, rendering=drawn, physical=[rule])
    detail["physical_approximation"][0].update(drive)
    return detail


def driven_shaft(out):
    """A shaft driven by a torque that is set, reversed and stopped, in two arms that differ in the drag alone.

    The numbers are invented and follow one rule, speed = torque / drag, so that every answer can be written down by
    hand. The torque is 64 pN nm until 2 s, -64 until 3 s, then 0. The speed jumps at each change, so the mechanics
    stream is cut there into three segments, each of the first two ending in a left-limit sample; the angle and the
    energies go on unbroken, the same value in both rows at a change. The speed is shaped as the engine saves a rotor's
    speed: one row at a change, holding the speed of the step that starts there. So it is held from each sample to the
    next, its left-limit sample at a change is masked (it holds no saved value, stored as 0), and the later segment's
    first sample holds the speed after the change. The torque itself is a held value with a sample at each change and
    one at the end, and each change is an exact event. The second arm is saved as an .npz, as a run that saves with
    NumPy writes.
    """
    torque, dt = 64.0, 1.0 / 64.0
    schedule = [(0, 128, torque), (128, 192, -torque), (192, 224, 0.0)]  # first step, last step, the torque set
    folder, runs = out / "driven-shaft", []
    for run_id, case_id, drag, kind in (("drag-1", "drag-1x", 1.0, "raw"), ("drag-2", "drag-2x", 2.0, "npz")):
        arrays, segments, entries = Arrays(run_id), [], {"phase": [], "speed": [], "work": [], "heat": []}
        angle = work = 0.0
        for g, (first, last, set_torque) in enumerate(schedule):
            speed = set_torque / drag
            times = [n * dt for n in range(first, last + 1)]
            rows = {"phase": [angle + speed * (t - times[0]) for t in times], "speed": [speed] * len(times), "work": [work + set_torque * speed * (t - times[0]) for t in times]}
            rows["heat"] = [work + drag * speed * speed * (t - times[0]) for t in times]
            angle, work = rows["phase"][-1], rows["work"][-1]
            final = g == len(schedule) - 1
            segment = {"segment_id": f"s{g}", "support": {"start_s": times[0], "end_s": times[-1], "end_inclusive": final}, "time": arrays.add(f"mechanics-time-s{g}", "float64", ["sample"], [len(times)], times, times=times)}
            if not final:
                segment["terminal_sample_role"] = "left_limit"
            segments.append(segment)
            # As the engine saves a rotor's speed: one row at a change of torque, holding the speed of the step that
            # starts there. The segment that ends at a change has no saved speed in its left-limit row: it is masked,
            # and stores 0 (a masked value is never read). The angle and the energies do not jump: both rows hold them.
            if not final:
                rows["speed"][-1] = 0.0
            for name, values in rows.items():
                key = arrays.add(f"{name}-s{g}", "float64", ["sample", "entity"], [len(times), 1], values, index_maps={"entity": ["shaft-0"]}, times=times)
                if name == "speed":
                    policy = {"value": "hold", "basis": "Invented: the speed is the torque over the drag, the same from one change of the torque to the next"}
                else:
                    policy = {"value": "phase_linear" if name == "phase" else "linear", "max_gap_s": dt, "basis": "Invented: each value changes at a constant rate between two changes of the torque"}
                named = {"value": key}
                if name == "speed" and not final:
                    named["validity"] = arrays.add(f"speed-valid-s{g}", "uint8", ["sample", "entity"], [len(times), 1], [1] * (len(times) - 1) + [0], index_maps={"entity": ["shaft-0"]}, times=times)
                entries[name].append({"segment_id": f"s{g}", "arrays": named, "interpolation": policy})
        end = schedule[-1][1] * dt
        changes = [first * dt for first, _, _ in schedule] + [end]
        set_values = [value for _, _, value in schedule] + [schedule[-1][2]]
        arrays.add("control-time", "float64", ["sample"], [len(changes)], changes, times=changes)
        arrays.add("torque-values", "float64", ["sample", "entity"], [len(changes), 1], set_values, index_maps={"entity": ["shaft-0"]}, times=changes)
        frames, entities, shapes = shaft_on_body("shaft-phase")
        broken = [{"track_id": "shaft-phase", "continuous": True}, {"track_id": "shaft-speed", "continuous": False}, {"track_id": "shaft-torque", "continuous": False}, {"track_id": "shaft-work", "continuous": True}]
        events = [
            {"event_id": "torque-reversed", "kind": "example.torque_set", "label": "The torque is reversed", "timing": {"kind": "exact", "time_s": changes[1], "sequence": 0}, "entity_ids": ["shaft-0"], "origin": SET, "state_change": {"from": torque, "to": -torque}, "continuity": broken, "source_resolution_s": dt},
            {"event_id": "torque-stopped", "kind": "example.torque_set", "label": "The torque is taken away", "timing": {"kind": "exact", "time_s": changes[2], "sequence": 0}, "entity_ids": ["shaft-0"], "origin": SET, "state_change": {"from": -torque, "to": 0.0}, "continuity": broken, "source_resolution_s": dt},
        ]
        turning = "Positive in the direction of a positive angle"
        view = view_of(
            run_id,
            0.0,
            end,
            capabilities=["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1"],
            detail=driven_detail(dt, drag, torque),
            frames=frames,
            entities=entities,
            shapes=shapes,
            relationships=[{"kind": "part_of", "from": "shaft-0", "to": "body-0", "intervals": [{"start_s": 0.0, "end_s": None}]}],
            streams=[
                {"stream_id": "mechanics", "label": "Mechanics, every step", "segments": segments},
                {"stream_id": "control", "label": "The torque that is set", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": end, "end_inclusive": True}, "time": "control-time"}]},
            ],
            tracks=[
                phase_track("shaft-phase", "mechanics", entries["phase"]),
                quantity_track("shaft-speed", "mechanics", "Angular speed", "The shaft's angular speed about its axis", "rad/s", "rate", entries["speed"], sign=turning),
                quantity_track("shaft-work", "mechanics", "Work done on the shaft", "The work the set torque has done on the shaft since the start", "pN nm", "cumulative", entries["work"], sign="Positive where the torque does work on the shaft"),
                quantity_track("shaft-heat", "mechanics", "Heat given to the surroundings", "The energy the drag has turned to heat since the start", "pN nm", "cumulative", entries["heat"], sign="Never negative"),
                quantity_track("shaft-torque", "control", "Torque set", "The torque set on the shaft from outside", "pN nm", "state", [{"segment_id": "s0", "arrays": {"value": "torque-values"}, "interpolation": {"value": "hold"}}], sign=turning, origin=SET),
            ],
            events="events.json",
        )
        write_run(folder, run_id, view, arrays, kind=kind, events=events)
        runs.append(run_entry(run_id, case_id, f"Drag {drag:g} pN nm s/rad", {"drag_pN_nm_s_per_rad": drag, "torque_pN_nm": torque, "sample_interval_s": dt}))
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-driven-shaft", "title": "A driven shaft (conformance fixture)", "question": "How does twice the drag change the turning of a shaft under one set torque?", "description": "An invented shaft is driven by a torque that is set, reversed and taken away, at one drag and at twice that drag. The numbers follow speed = torque / drag and are invented. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented shaft on an invented body"}],
            runs,
            ["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1"],
        ),
    )
    return folder


def gaps(out):
    """Four runs of one quantity with something missing: masked samples, a run that stopped early, a run that failed,
    and a run that failed before it had any state.

    The quantity is n at sample n (times n/8 s), kept twice: on a track that interpolates and on a track that holds.
    Samples 3 and 4 are masked in the first run. The second run was to last 1 s and stopped at 0.5 s; the third
    failed at 0.25 s. None says more than it recorded. The fourth was to last 1 s too and failed at its start: it has no
    valid interval, no stream, no track and no shape. One more pick was refused by a check and is no run: the manifest
    names it under `refused`, with its file and the check's reason.
    """
    dt, planned = 1.0 / 8.0, 1.0
    folder, runs = out / "gaps", []
    cases = (("masked", "masked", "Two samples masked", 8, "complete", None), ("stopped", "stopped-early", "Stopped at half its time", 4, "partial", "The run was stopped before its planned end."), ("failed", "failed", "Failed at a quarter of its time", 2, "failed", "An invented numerical failure: the state after 0.25 s is not valid."))
    for run_id, case_id, label, last, status, reason in cases:
        times = [n * dt for n in range(last + 1)]
        values = [float(n) for n in range(last + 1)]
        mask = [0 if run_id == "masked" and n in (3, 4) else 1 for n in range(last + 1)]
        arrays = Arrays(run_id)
        arrays.add("time", "float64", ["sample"], [len(times)], times, times=times)
        maps = {"entity": ["shaft-0"]}
        entry = {}
        for name in ("ramp", "step"):
            entry[name] = {"value": arrays.add(f"{name}-values", "float64", ["sample", "entity"], [len(times), 1], values, index_maps=maps, times=times), "validity": arrays.add(f"{name}-valid", "uint8", ["sample", "entity"], [len(times), 1], mask, index_maps=maps, times=times)}
        completion = {"status": status, "valid_intervals": [{"start_s": 0.0, "end_s": times[-1]}]}
        if reason:
            completion["reason"] = reason
        view = view_of(
            run_id,
            0.0,
            planned,
            capabilities=["raw_binary@1", "entity_quantity@1"],
            detail=invented("The value is n at sample n, 1/8 s apart."),
            completion=completion,
            entities=[{"id": "shaft-0", "label": "Shaft", "type": "example.shaft", "instance_kind": "individual", "lifetime": ALWAYS}],
            streams=[{"stream_id": "steps", "label": "Every step", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": times[-1], "end_inclusive": True}, "time": "time"}]}],
            tracks=[
                quantity_track("ramp", "steps", "A value that rises", "An invented value, n at sample n", "1", "state", [{"segment_id": "s0", "arrays": entry["ramp"], "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}]),
                quantity_track("step", "steps", "A value that is held", "An invented value, n from sample n until the next", "1", "state", [{"segment_id": "s0", "arrays": entry["step"], "interpolation": {"value": "hold"}}]),
            ],
        )
        write_run(folder, run_id, view, arrays)
        runs.append(run_entry(run_id, case_id, label, {"planned_end_s": planned, "sample_interval_s": dt}))
    # A run that failed before it had any state: no valid interval, and nothing recorded.
    run_id = "no-state"
    completion = {"status": "failed", "valid_intervals": [], "reason": "An invented failure at the start: the run stopped before its first state was saved."}
    detail = invented("The run was to follow the same rule, and failed before it saved anything.")
    write_run(folder, run_id, view_of(run_id, 0.0, planned, capabilities=[], detail=detail, completion=completion, streams=[], tracks=[]), Arrays(run_id))
    runs.append(run_entry(run_id, "failed-at-start", "Failed before any state", {"planned_end_s": planned}))
    # A pick an engine check refused: no run and no view, only the check's reason, in a folder of its own.
    refused = {"run_id": "refused", "case_id": "refused-by-check", "file": "runs/refused/REFUSED.json", "parameters": {"planned_end_s": planned, "sample_interval_s": 0.5}}
    write_json(folder / refused["file"], {"run_id": "refused", "status": "refused", "reason": "An invented check refused this pick: its invented time step is longer than the check allows."})
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-gaps", "title": "Gaps (conformance fixture)", "question": "Does what is missing stay missing?", "description": "One invented value in four runs: with two samples masked, stopped early, failed, and failed before any state; and one pick a check refused. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented value on an invented shaft"}],
            runs,
            # What every run requires, and nothing more (specification, section 5.6): the run that failed at its start
            # requires nothing, so the package does not either; each other run's view requires its own.
            [],
            refused=[refused],
        ),
    )
    return folder


S = math.sqrt(0.5)  # cos and sin of an eighth turn: a quarter turn's quaternion is (axis * S, S)


def body_with_part(out):
    """A body whose full pose is recorded, with one part fixed on it and a second part turned on it by a recorded phase.

    Four samples, n/64 s apart, in the world. The body stands at (100, 8(n - 1), 0). At sample 0 it is not turned; at
    sample 1 it is turned a quarter turn about +z; at samples 2 and 3 it is turned so and also rolled a quarter, then a
    half turn about its own long axis (its local +x): R_z(90) R_x(90) is the quaternion (1/2, 1/2, 1/2, 1/2), and
    R_z(90) R_x(180) is (S, S, 0, 0), which sample 3 stores as -q, the same orientation with the other sign, so that the
    reader must take the shorter arc to it. The first part is fixed in the body's frame at (0, 5, 0), turned a quarter
    turn about the body's +x. The second part turns about the body's +x on a mount at (-6, 0, 0), from a rest place at
    (0, 1, 0), a quarter turn each sample. Every answer can be written down by hand.
    """
    run_id, dt, samples = "body-a", 1.0 / 64.0, 4
    times = [n * dt for n in range(samples)]
    position = [[100.0, 8.0 * (n - 1), 0.0] for n in range(samples)]
    orientation = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, S, S], [0.5, 0.5, 0.5, 0.5], [-S, -S, 0.0, 0.0]]
    phase = [n * math.pi / 2.0 for n in range(samples)]

    arrays = Arrays(run_id)
    arrays.add("mechanics-time", "float64", ["sample"], [samples], times, times=times)
    arrays.add("body-position", "float64", ["sample", "entity", "xyz"], [samples, 1, 3], [v for row in position for v in row], index_maps={"entity": ["body-0"], "xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
    arrays.add("body-orientation", "float64", ["sample", "entity", "xyzw"], [samples, 1, 4], [v for row in orientation for v in row], index_maps={"entity": ["body-0"], "xyzw": list(C.COMPONENT_AXES["xyzw"])}, times=times)
    arrays.add("part-phase-values", "float64", ["sample", "entity"], [samples, 1], phase, index_maps={"entity": ["part-1"]}, times=times)

    drawn_part = {**DRAWN, "says": "The parts' places on the body and their shapes are drawn for context; the turn of the second part is recorded."}
    frames = [
        {"frame_id": "body-frame", "parent_frame_id": "world", "pose_track_id": "body-pose", "origin": INVENTED},
        {"frame_id": "part-0-frame", "parent_frame_id": "body-frame", "static": {"position": [0.0, 5.0, 0.0], "orientation": [S, 0.0, 0.0, S]}, "origin": drawn_part},
        {
            "frame_id": "part-1-frame",
            "parent_frame_id": "body-frame",
            "phase_attachment": {"track_id": "part-phase", "axis_in_mount": [1.0, 0.0, 0.0], "mount": {"position": [-6.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}, "rest": {"position": [0.0, 1.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}},
            "origin": drawn_part,
        },
    ]
    entities = [
        {"id": "body-0", "label": "Body", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": "body-frame"},
        {"id": "part-0", "label": "A part fixed on the body", "type": "example.part", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": "part-0-frame"},
        {"id": "part-1", "label": "A part turned on the body", "type": "example.part", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": "part-1-frame"},
    ]
    shapes = [
        {"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "body-frame", "kind": "capsule", "axis": [1.0, 0.0, 0.0], "length": 12.0, "radius": 2.0, "origin": DRAWN},
        {"representation_id": "body-mark", "entity_id": "body-0", "frame_id": "body-frame", "kind": "marker", "position": [0.0, 2.0, 0.0], "origin": {**DRAWN, "says": "A mark off the body's long axis, drawn where the recorded roll puts it."}},
        {"representation_id": "part-0-axes", "entity_id": "part-0", "frame_id": "part-0-frame", "kind": "axes", "length": 1.0, "origin": DRAWN},
        {"representation_id": "part-1-mark", "entity_id": "part-1", "frame_id": "part-1-frame", "kind": "marker", "position": [0.0, 0.0, 0.0], "origin": DRAWN},
    ]
    pose = {
        "track_id": "body-pose",
        "kind": "rigid_pose",
        "label": "Body pose",
        "entity_ids": ["body-0"],
        "frame_ids": ["body-frame"],
        "parent_frame_id": "world",
        "stream_id": "mechanics",
        "segments": [{"segment_id": "s0", "arrays": {"position": "body-position", "orientation": "body-orientation"}, "interpolation": {"position": "linear", "orientation": "slerp", "max_gap_s": dt, "basis": "Invented: a constant velocity and a constant turn between samples"}}],
        "origin": INVENTED,
    }
    turned = {"track_id": "part-phase", "kind": "phase", "label": "Angle of the turned part", "entity_ids": ["part-1"], "unit": "rad", "unwrapped": True, "stream_id": "mechanics", "direction_words": WORDS, "zero_definition": "The part's angle at the first sample", "segments": [{"segment_id": "s0", "arrays": {"value": "part-phase-values"}, "interpolation": {"value": "phase_linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}], "origin": INVENTED}
    capabilities = ["raw_binary@1", "rigid_pose@1", "phase_attachment@1"]
    view = view_of(
        run_id,
        0.0,
        times[-1],
        capabilities=capabilities,
        detail=invented("The body moves 8 nm along y each sample and is turned and rolled by quarter turns; the second part turns a quarter turn each sample."),
        frames=frames,
        entities=entities,
        shapes=shapes,
        relationships=[{"kind": "part_of", "from": part, "to": "body-0", "intervals": [{"start_s": 0.0, "end_s": None}]} for part in ("part-0", "part-1")],
        streams=[{"stream_id": "mechanics", "label": "Mechanics, every sample", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": times[-1], "end_inclusive": True}, "time": "mechanics-time"}]}],
        tracks=[pose, turned],
    )
    folder = out / "body-with-part"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-body-with-part", "title": "A body with a part (conformance fixture)", "question": "Are a recorded pose, its roll and a part's own turn and offset composed in the right order and hand?", "description": "An invented body is moved, turned and rolled about its own long axis, with one part fixed on it and another turned on it. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented body with two invented parts"}],
            [run_entry(run_id, "a", "Turned, then rolled", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def heading(out):
    """An entity whose position and heading are recorded, and nothing else: no turn about the heading, and no frame.

    Five samples, n/64 s apart, in the world. The entity is at (0,0,0), (4,0,0), (4,4,0), (4,4,0), (4,4,4) and heads
    along +x, +y, +z, nowhere (at rest: the direction is masked, and stored as zeros), +z. A heading glyph draws it.
    """
    run_id, dt, samples = "heading-a", 1.0 / 64.0, 5
    times = [n * dt for n in range(samples)]
    position = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 4.0, 0.0], [4.0, 4.0, 0.0], [4.0, 4.0, 4.0]]
    direction = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    known = [1, 1, 1, 0, 1]
    maps = {"entity": ["entity-0"], "xyz": list(C.COMPONENT_AXES["xyz"])}

    arrays = Arrays(run_id)
    arrays.add("motion-time", "float64", ["sample"], [samples], times, times=times)
    arrays.add("position-values", "float64", ["sample", "entity", "xyz"], [samples, 1, 3], [v for row in position for v in row], index_maps=maps, times=times)
    arrays.add("direction-values", "float64", ["sample", "entity", "xyz"], [samples, 1, 3], [v for row in direction for v in row], index_maps=maps, times=times)
    arrays.add("direction-valid", "uint8", ["sample", "entity"], [samples, 1], known, index_maps={"entity": ["entity-0"]}, times=times)

    capabilities = ["raw_binary@1", "position@1", "direction@1"]
    basis = "Invented: a constant velocity, and a constant turn along the great arc, between samples"
    view = view_of(
        run_id,
        0.0,
        times[-1],
        capabilities=capabilities,
        detail=invented("The entity moves 4 nm at a time along the axes and heads along them, and rests once with no heading."),
        entities=[{"id": "entity-0", "label": "An entity with a heading", "type": "example.entity", "instance_kind": "individual", "lifetime": ALWAYS}],
        shapes=[
            {
                "representation_id": "entity-heading",
                "entity_id": "entity-0",
                "frame_id": "world",
                "kind": "heading_glyph",
                "position_track_id": "entity-position",
                "direction_track_id": "entity-direction",
                "length": 3.0,
                "radius": 0.5,
                "origin": {**DRAWN, "says": "The glyph's length and radius are drawn. It points along the recorded heading; its turn about the heading is not known and is not drawn."},
            }
        ],
        streams=[{"stream_id": "motion", "label": "Motion, every sample", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": times[-1], "end_inclusive": True}, "time": "motion-time"}]}],
        tracks=[
            {"track_id": "entity-position", "kind": "position", "label": "Position", "entity_ids": ["entity-0"], "frame_id": "world", "stream_id": "motion", "segments": [{"segment_id": "s0", "arrays": {"value": "position-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": basis}}], "origin": INVENTED},
            {"track_id": "entity-direction", "kind": "direction", "label": "Heading", "entity_ids": ["entity-0"], "frame_id": "world", "stream_id": "motion", "segments": [{"segment_id": "s0", "arrays": {"value": "direction-values", "validity": "direction-valid"}, "interpolation": {"value": "slerp", "max_gap_s": dt, "basis": basis}}], "origin": INVENTED},
        ],
    )
    folder = out / "heading"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-heading", "title": "A heading (conformance fixture)", "question": "Is a recorded heading drawn as a heading, with no turn about it made up?", "description": "An invented entity moves and turns its heading, and rests once with no heading. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented entity with a heading"}],
            [run_entry(run_id, "a", "Moving and turning", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def lives(out):
    """Six entities on one position track: present throughout, born later, retired early, and one that divides.

    Samples n/8 s apart, n = 0 to 8, in the world. entity-0 is present throughout, at (n, 0, 0); entity-1 is born at
    0.25 s, at (n, 10, 0); entity-2 is retired at 0.75 s, at (n, 20, 0); entity-3, at (n, 30, 0), divides at 0.5 s
    into entity-4 and entity-5, new ids, at (4, 30 + (n - 4), 0) and (4, 30 - (n - 4), 0): they start where it ended.
    The division is an exact event that breaks the track, so the stream is cut there, its first segment ending in a
    left-limit sample: the state just before the division, when entity-3 is still alive and the two it divides into are not yet.
    One table holds every entity at every sample, and a mask leaves out what is not alive (section 11.2).
    """
    run_id, dt = "lives-a", 1.0 / 8.0
    ids = [f"entity-{k}" for k in range(6)]
    born = {"entity-1": 0.25, "entity-4": 0.5, "entity-5": 0.5}
    retired = {"entity-2": 0.75, "entity-3": 0.5}
    place = {
        "entity-0": lambda n: [float(n), 0.0, 0.0],
        "entity-1": lambda n: [float(n), 10.0, 0.0],
        "entity-2": lambda n: [float(n), 20.0, 0.0],
        "entity-3": lambda n: [float(n), 30.0, 0.0],
        "entity-4": lambda n: [4.0, 30.0 + (n - 4), 0.0],
        "entity-5": lambda n: [4.0, 30.0 - (n - 4), 0.0],
    }

    def alive(entity, time, before):
        """[birth, death): on a left-limit sample, the state just before its time."""
        birth, death = born.get(entity), retired.get(entity)
        if before:
            return (birth is None or birth < time) and (death is None or time <= death)
        return (birth is None or birth <= time) and (death is None or time < death)

    arrays, segments, entries = Arrays(run_id), [], []
    maps = {"entity": ids, "xyz": list(C.COMPONENT_AXES["xyz"])}
    for g, steps in enumerate((range(0, 5), range(4, 9))):
        times = [n * dt for n in steps]
        left_limit = g == 0
        flags = [[1 if alive(entity, n * dt, left_limit and n == steps[-1]) else 0 for entity in ids] for n in steps]
        values = [v for row, n in zip(flags, steps) for flag, entity in zip(row, ids) for v in (place[entity](n) if flag else [0.0, 0.0, 0.0])]
        segment = {"segment_id": f"s{g}", "support": {"start_s": times[0], "end_s": times[-1], "end_inclusive": not left_limit}, "time": arrays.add(f"positions-time-s{g}", "float64", ["sample"], [len(times)], times, times=times)}
        if left_limit:
            segment["terminal_sample_role"] = "left_limit"
        segments.append(segment)
        value = arrays.add(f"positions-s{g}", "float64", ["sample", "entity", "xyz"], [len(times), len(ids), 3], values, index_maps=maps, times=times)
        valid = arrays.add(f"positions-valid-s{g}", "uint8", ["sample", "entity"], [len(times), len(ids)], [flag for row in flags for flag in row], index_maps={"entity": ids}, times=times)
        entries.append({"segment_id": f"s{g}", "arrays": {"value": value, "validity": valid}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant velocity between samples"}})

    labels = ["An entity present throughout", "An entity born later", "An entity retired early", "An entity that divides", "The first entity it divides into", "The second entity it divides into"]
    entities = [{"id": entity, "label": label, "type": "example.entity", "instance_kind": "individual", "lifetime": {"birth_s": born.get(entity), "death_s": retired.get(entity)}} for entity, label in zip(ids, labels)]
    events = [
        {"event_id": "entity-1-born", "kind": "example.entity_born", "label": "An entity is born", "timing": {"kind": "exact", "time_s": 0.25, "sequence": 0}, "entity_ids": ["entity-1"], "origin": INVENTED},
        {"event_id": "entity-3-divided", "kind": "example.entity_divided", "label": "An entity divides into two", "timing": {"kind": "exact", "time_s": 0.5, "sequence": 0}, "entity_ids": ["entity-3", "entity-4", "entity-5"], "origin": INVENTED, "state_change": {"retired": ["entity-3"], "born": ["entity-4", "entity-5"]}, "continuity": [{"track_id": "positions", "continuous": False}], "source_resolution_s": dt},
        {"event_id": "entity-2-retired", "kind": "example.entity_retired", "label": "An entity is retired", "timing": {"kind": "exact", "time_s": 0.75, "sequence": 0}, "entity_ids": ["entity-2"], "origin": INVENTED},
    ]
    capabilities = ["raw_binary@1", "position@1", "events@1", C.LIFETIME_CAPABILITY]
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("Each entity moves 1 nm along x each sample; one is born, one retired, and one divides into two that move apart along y."),
        entities=entities,
        relationships=[{"kind": "descends_from", "from": entity, "to": "entity-3", "intervals": [{"start_s": 0.5, "end_s": None}]} for entity in ("entity-4", "entity-5")],
        shapes=[{"representation_id": f"{entity}-mark", "entity_id": entity, "frame_id": "world", "kind": "marker", "position_track_id": "positions", "origin": DRAWN} for entity in ids],
        streams=[{"stream_id": "positions", "label": "Positions, every sample", "segments": segments}],
        tracks=[{"track_id": "positions", "kind": "position", "label": "Positions", "entity_ids": ids, "frame_id": "world", "stream_id": "positions", "segments": entries, "origin": INVENTED}],
        events=events,
    )
    folder = out / "lives"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-lives", "title": "Lives (conformance fixture)", "question": "Do entities appear at their birth and disappear at their retirement, and does a division give new ids?", "description": "Six invented entities: present throughout, born later, retired early, and one that divides into two. Nothing here is a result."},
            [{"id": "subject-0", "label": "Six invented entities"}],
            [run_entry(run_id, "a", "Born, retired and divided", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def two_clocks(out):
    """One run with two clocks: a fast stream every 1/64 s and a slow one every 1/8 s, each evaluated on its own.

    The fast stream carries a value that is n at sample n (n/64 s) until an exact event at 0.3125 s (sample 20), and
    n + 100 from it on: the fast stream is cut there, its first segment ending in a left-limit sample. The slow stream is
    not cut: 0.3125 s lies half way between two of its samples. It carries a vector, (k, 2k, -k) at sample k (k/8 s), and
    a category, held: 0 ("free") until 0.625 s and 1 ("held") from it on. Every answer can be written down by hand.
    """
    run_id, fast, slow, cut = "clocks-a", 1.0 / 64.0, 1.0 / 8.0, 20
    arrays = Arrays(run_id)
    segments, times_of = cut_stream(arrays, "fast", (range(0, cut + 1), range(cut, 65)), fast)
    entries = []
    for g, times in enumerate(times_of):
        values = [t / fast + (0.0 if g == 0 else 100.0) for t in times]
        key = arrays.add(f"fast-values-s{g}", "float64", ["sample", "entity"], [len(times), 1], values, index_maps={"entity": ["body-0"]}, times=times)
        entries.append({"segment_id": f"s{g}", "arrays": {"value": key}, "interpolation": {"value": "linear", "max_gap_s": fast, "basis": "Invented: a constant rate between samples, with the step on a sample"}})
    times = [k * slow for k in range(9)]
    arrays.add("slow-time", "float64", ["sample"], [len(times)], times, times=times)
    arrays.add("slow-vector-values", "float64", ["sample", "entity", "xyz"], [len(times), 1, 3], [v for k in range(9) for v in (float(k), 2.0 * k, -1.0 * k)], index_maps={"entity": ["body-0"], "xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
    arrays.add("slow-state-values", "uint8", ["sample", "entity"], [len(times), 1], [0 if k < 5 else 1 for k in range(9)], index_maps={"entity": ["body-0"]}, times=times)
    capabilities = ["raw_binary@1", "entity_quantity@1", "events@1"]
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("The fast value is n at sample n and steps up by 100 at 0.3125 s; the slow vector is (k, 2k, -k) at sample k; the state is set from outside."),
        entities=[{"id": "body-0", "label": "Body", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS}],
        shapes=[{"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "world", "kind": "sphere", "radius": 1.0, "origin": DRAWN}],
        streams=[
            {"stream_id": "fast", "label": "Fast, every 1/64 s", "segments": segments},
            {"stream_id": "slow", "label": "Slow, every 1/8 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "slow-time"}]},
        ],
        tracks=[
            quantity_track("fast-value", "fast", "A fast value", "An invented value, n at sample n, stepping up by 100 at 0.3125 s", "1", "state", entries, entity="body-0"),
            quantity_track("slow-vector", "slow", "A slow vector", "An invented vector, (k, 2k, -k) at sample k", "pN", "state", [{"segment_id": "s0", "arrays": {"value": "slow-vector-values"}, "interpolation": {"value": "linear", "max_gap_s": slow, "basis": "Invented: a constant rate between samples"}}], entity="body-0", vector_in="world"),
            quantity_track("slow-state", "slow", "A slow state", "An invented state, set from outside: free until 0.625 s, held from then on", "1", "categorical", [{"segment_id": "s0", "arrays": {"value": "slow-state-values"}, "interpolation": {"value": "hold"}}], entity="body-0", origin=SET, categories={"0": "free", "1": "held"}),
        ],
        events=[{"event_id": "fast-step", "kind": "example.value_stepped", "label": "The fast value steps up by 100", "timing": {"kind": "exact", "time_s": cut * fast, "sequence": 0}, "entity_ids": ["body-0"], "origin": INVENTED, "continuity": [{"track_id": "fast-value", "continuous": False}], "source_resolution_s": fast}],
    )
    folder = out / "two-clocks"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-two-clocks", "title": "Two clocks (conformance fixture)", "question": "Is each track evaluated on its own stream's samples at one playhead time?", "description": "An invented body with a value saved every 1/64 s that steps at an exact event, and a vector and a state saved every 1/8 s. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented body"}],
            [run_entry(run_id, "a", "Two rates", {"fast_interval_s": fast, "slow_interval_s": slow})],
            capabilities,
        ),
    )
    return folder


def interval(out):
    """A switch known only within an interval, and a value read at each sample around it.

    One stream, every 1/8 s from 0 to 1 s, cut nowhere. The value is 0 at samples 0 to 2 and 1 from sample 3 (0.375 s)
    on, and exists at its samples only (sample_only). The switch is an event known only to lie between 0.25 s and
    0.375 s: it names no exact time, so it breaks no track, and nothing is evaluated as if it happened at one.
    """
    run_id, dt = "interval-a", 1.0 / 8.0
    times = [k * dt for k in range(9)]
    arrays = Arrays(run_id)
    arrays.add("steps-time", "float64", ["sample"], [len(times)], times, times=times)
    arrays.add("part-values", "float64", ["sample", "entity"], [len(times), 1], [0.0 if k < 3 else 1.0 for k in range(9)], index_maps={"entity": ["part-0"]}, times=times)
    capabilities = ["raw_binary@1", "entity_quantity@1", "events@1"]
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("The value is 0 before the switch and 1 after it, read at each sample."),
        entities=[{"id": "part-0", "label": "Part", "type": "example.part", "instance_kind": "individual", "lifetime": ALWAYS}],
        streams=[{"stream_id": "steps", "label": "Every 1/8 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "steps-time"}]}],
        tracks=[quantity_track("part-value", "steps", "A value read at each sample", "An invented value, 0 before the switch and 1 after it, read at each sample", "1", "state", [{"segment_id": "s0", "arrays": {"value": "part-values"}, "interpolation": {"value": "sample_only"}}], entity="part-0")],
        events=[{"event_id": "part-switched", "kind": "example.part_switched", "label": "The part switches, at a time known only within an interval", "timing": {"kind": "interval", "earliest_s": 0.25, "latest_s": 0.375}, "entity_ids": ["part-0"], "origin": INVENTED, "source_resolution_s": dt}],
    )
    folder = out / "interval"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-interval", "title": "A switch within an interval (conformance fixture)", "question": "Does a switch known only within an interval stay an interval?", "description": "An invented part switches at a time known only to lie between two samples. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented part"}],
            [run_entry(run_id, "a", "A switch within an interval", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def curve(out):
    """One curve whose centerline, material frames and a value at each point are recorded over two topology epochs.

    Samples every 1/8 s from 0 to 1 s, in the world. In the first epoch, until 0.5 s, the curve has five points, p0 to p4,
    at reference arc lengths 0, 2, 4, 6 and 8 nm: point i is at (2i, 16 t i, 0), a straight line that shears; its
    material frame is turned by i pi t about +x; its value is i + 8t. From 0.5 s it has nine new points, q0 to q8, at
    reference arc lengths j pi / 2 nm, on a quarter circle of radius 8 nm about the z axis: point j is at
    (8 cos(j pi / 16), 8 sin(j pi / 16), 8 (t - 0.5)), its material frame is turned by j pi / 16 about +z, and its value
    is j + 8 (t - 0.5). The stream is cut at 0.5 s, the first segment ending in a left-limit sample, and an exact event
    there says the points were described anew: nothing is interpolated across it. At 0.75 s the point q4 is masked, in
    the centerline and in the material frames (stored as zeros and as the identity: a masked quaternion is still a unit one).
    """
    run_id, dt = "curve-a", 1.0 / 8.0
    arrays = Arrays(run_id)
    segments, times_of = cut_stream(arrays, "shape", (range(0, 5), range(4, 9)), dt)
    epochs = [{"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "point_count": 5}, {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "point_count": 9}]
    first = {
        "ids": [f"p{i}" for i in range(5)],
        "s": [2.0 * i for i in range(5)],
        "point": lambda i, t: [2.0 * i, 16.0 * t * i, 0.0],
        "frame": lambda i, t: [math.sin(i * math.pi * t / 2.0), 0.0, 0.0, math.cos(i * math.pi * t / 2.0)],
        "value": lambda i, t: i + 8.0 * t,
    }
    second = {
        "ids": [f"q{j}" for j in range(9)],
        "s": [j * math.pi / 2.0 for j in range(9)],
        "point": lambda j, t: [8.0 * math.cos(j * math.pi / 16.0), 8.0 * math.sin(j * math.pi / 16.0), 8.0 * (t - 0.5)],
        "frame": lambda j, t: [0.0, 0.0, math.sin(j * math.pi / 32.0), math.cos(j * math.pi / 32.0)],
        "value": lambda j, t: j + 8.0 * (t - 0.5),
    }
    masked = {(1, 0.75, 4)}  # (segment, time, point): q4 at 0.75 s
    entries = {"curve": [], "frames": [], "value": []}
    for g, (times, epoch, shape) in enumerate(zip(times_of, epochs, (first, second))):
        ids, count = shape["ids"], len(shape["ids"])
        known = [[0 if (g, t, i) in masked else 1 for i in range(count)] for t in times]
        points = [v for t, row in zip(times, known) for i, flag in enumerate(row) for v in (shape["point"](i, t) if flag else [0.0, 0.0, 0.0])]
        frames = [v for t, row in zip(times, known) for i, flag in enumerate(row) for v in (shape["frame"](i, t) if flag else [0.0, 0.0, 0.0, 1.0])]
        values = [shape["value"](i, t) for t in times for i in range(count)]
        on_points = {"point": ids}
        curve_arrays = {
            "points": arrays.add(f"centerline-s{g}", "float64", ["sample", "point", "xyz"], [len(times), count, 3], points, index_maps={**on_points, "xyz": list(C.COMPONENT_AXES["xyz"])}, times=times),
            "material": arrays.add(f"material-s{g}", "float64", ["point"], [count], shape["s"], index_maps=on_points),
        }
        frame_arrays = {"orientation": arrays.add(f"frames-s{g}", "float64", ["sample", "point", "xyzw"], [len(times), count, 4], frames, index_maps={**on_points, "xyzw": list(C.COMPONENT_AXES["xyzw"])}, times=times)}
        if any(0 in row for row in known):
            flags = [flag for row in known for flag in row]
            curve_arrays["validity"] = arrays.add(f"centerline-valid-s{g}", "uint8", ["sample", "point"], [len(times), count], flags, index_maps=on_points, times=times)
            frame_arrays["validity"] = arrays.add(f"frames-valid-s{g}", "uint8", ["sample", "point"], [len(times), count], flags, index_maps=on_points, times=times)
        value = arrays.add(f"values-s{g}", "float64", ["sample", "point"], [len(times), count], values, index_maps=on_points, times=times)
        common = {"segment_id": f"s{g}", "topology_epoch": epoch["epoch_id"]}
        entries["curve"].append({**common, "arrays": curve_arrays, "interpolation": {"points": "linear", "max_gap_s": dt, "basis": "Invented: each point moves at a constant velocity between samples"}})
        entries["frames"].append({**common, "arrays": frame_arrays, "interpolation": {"orientation": "slerp", "max_gap_s": dt, "basis": "Invented: each frame turns at a constant rate about one axis between samples, by less than a half turn"}})
        entries["value"].append({**common, "arrays": {"value": value}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}})
    capabilities = ["raw_binary@1", "curve_geometry@1", "material_frames@1", "curve_quantity@1", "events@1"]
    on_curve = {"entity_ids": ["curve-0"], "curve_track_id": "curve-0-centerline", "stream_id": "shape"}
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("The curve shears as a straight line of five points, then is described anew as a quarter circle of nine that rises along z."),
        entities=[{"id": "curve-0", "label": "A curve", "type": "example.curve", "instance_kind": "individual", "lifetime": ALWAYS}],
        domains=[{"domain_id": "curve-0-domain", "kind": "material_curve", "entity_id": "curve-0", "frame_id": "world", "epochs": epochs}],
        shapes=[
            {"representation_id": "curve-0-line", "entity_id": "curve-0", "frame_id": "world", "kind": "polyline", "curve_track_id": "curve-0-centerline", "origin": {**INVENTED, "says": "The recorded centerline, drawn through its points."}},
            {"representation_id": "curve-0-tube", "entity_id": "curve-0", "frame_id": "world", "kind": "tube", "curve_track_id": "curve-0-centerline", "radius": 0.5, "origin": {**DRAWN, "says": "The tube's radius is drawn; its centerline is the recorded one."}},
        ],
        streams=[{"stream_id": "shape", "label": "Shape, every 1/8 s", "segments": segments}],
        tracks=[
            {"track_id": "curve-0-centerline", "kind": "curve", "label": "Centerline", "entity_ids": ["curve-0"], "domain_id": "curve-0-domain", "stream_id": "shape", "material": {"coordinate": "reference_arc_length", "unit": "nm"}, "segments": entries["curve"], "origin": INVENTED},
            {"track_id": "curve-0-frames", "kind": "material_frames", "label": "Material frames", **on_curve, "segments": entries["frames"], "origin": INVENTED},
            {"track_id": "curve-0-value", "kind": "quantity", "label": "A value at each point", **on_curve, "association": "material_point", "quantity": {"meaning": "An invented value at each point of the curve", "unit": "1", "role": "state"}, "segments": entries["value"], "origin": INVENTED},
        ],
        events=[
            {
                "event_id": "curve-0-renumbered",
                "kind": "example.points_renumbered",
                "label": "The curve's points are described anew",
                "timing": {"kind": "exact", "time_s": 0.5, "sequence": 0},
                "entity_ids": ["curve-0"],
                "origin": INVENTED,
                "continuity": [{"track_id": track, "continuous": False} for track in ("curve-0-centerline", "curve-0-frames", "curve-0-value")],
                "source_resolution_s": dt,
            }
        ],
    )
    folder = out / "curve"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-curve", "title": "A curve (conformance fixture)", "question": "Do a curve's points, material frames and values keep their identity, and is nothing blended across a change of its points?", "description": "An invented curve shears as a line of five points, then is described anew as a quarter circle of nine points. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented curve"}],
            [run_entry(run_id, "a", "Two epochs", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def moving_rod(out, schematic=False):
    """A rod that moves along a path fifteen of its lengths long, turned by a recorded pose, with five parts that each turn on it.

    Two runs, the second at three quarters of the first's rates. Every 1/128 s, 256 steps to 2 s, in nanometres. The rod
    is 2,500 long and 1,000 across (a capsule 1,500 between its ends' centres, of radius 500, along its own +x). It starts
    at (40,000, -20,000, 5,000) and moves 200 a step along its own +x (150 in the second run) for 96 steps, stands and
    turns a quarter turn about the world's +z over 32 steps, moves on 64 steps, turns another quarter turn over 32 steps,
    and moves on 32 steps: 192 steps along its path, 38,400 in the first run. All the while it rolls about its own long axis,
    one turn every 64 steps (every 256/3 in the second run), so that its orientation at step n is R_z(heading) R_x(roll).

    Part k (0 to 4) turns about an axis of its own on a mount on the rod: (12 + k)/16 of a turn each step in the first
    run, 96 to 128 turns a second, and three quarters of that in the second. Its angle is unwrapped and has no jump: a
    part that reverses turns back at the same rate from the step of its reversal. Part 1 turns in reverse while the rod
    turns the first time (steps 96 to 128); parts 0 and 3 while it turns the second time (steps 192 to 224). Each
    reversal and each return is an exact event, and the state of each part (forward or reverse) is a held category with
    a sample at each change. The rod carries three quantities: its speed along its path (held from each step to the next), the
    distance it has moved, and a level that rises at a constant rate from -80, by 40 over the first run and by 20 over
    the second. A fourth quantity is on a slower stream of its own: a reading taken every eighth step, k at step 8 k
    (0 to 32, the same in both runs), read between its samples as a straight line over no more than those eight
    steps, with the sample at step 40 masked. So at step n it reads n/8, and from step 33 to step 47, while the rod
    is moving, it reads nothing: its neighbours there are a masked sample, or sixteen steps apart. Its mounts: part 0 at the rod's rear end, its axis along the rod's -x; parts 1 to 4 on its side at
    x = -500, -250, 250 and 500 and at 0, 120, 240 and 180 degrees round it from its +y, each axis leaning an eighth
    turn back from the way out of the rod. The package declares the rod as a capsule with a mark off its axis, and
    each part as a small pointer with a mark at its tip: plain shapes, as a package declares. Every answer can be
    written down by hand.

    With `schematic` it is the fixture `schematic-mounts` (below): one run, the first, with other mounts.
    """
    dt, steps = 1.0 / 128.0, 256
    moves = ((0, 96), (128, 192), (224, 256))  # the steps at which a stretch of moving along the path starts and ends
    turns = ((96, 128, (1,)), (192, 224, (0, 3)))  # a stretch of turning, and the parts that turn in reverse through it
    start = (40000.0, -20000.0, 5000.0)
    radius, between = 500.0, 1500.0
    back = math.pi / 4.0  # how far a part's axis leans back from the way out of the rod, towards its rear
    # Where each part's mount is on the rod: along its long axis, and round it; the first is at the rear end.
    mounts = [(None, 0.0), (-500.0, 0.0), (-250.0, 2.0 * math.pi / 3.0), (250.0, 4.0 * math.pi / 3.0), (500.0, math.pi)]
    folder, runs = out / ("schematic-mounts" if schematic else "moving-rod"), []
    times = [n * dt for n in range(steps + 1)]
    changes = [0, 96, 128, 192, 224, 256]
    parts = [f"part-{k}" for k in range(5)]
    capabilities = ["raw_binary@1", "rigid_pose@1", "phase_attachment@1", "entity_quantity@1", "events@1", C.BODY_MODEL_CAPABILITY]
    # The model of a body the run declares (revision 2.0, step 8; BODY_MODELS.md, its example): the rod may be drawn as a
    # rod-shaped bacterium, its capsule the cell membrane, its five parts flagella that leave along +axis, each standing
    # on its mount (or, where the run declares the mounts an illustration, placed by the kind's rule), its level shown on
    # the envelope and the parts' state on the filaments. It names no organism: no taxon.
    model = {
        "body_model_id": "rod-0-model",
        "entity_id": "rod-0",
        "kind": "rod_bacterium",
        "origin": {"kind": "illustrative", "says": "Invented numbers: the rod is drawn as a rod-shaped bacterium for context."},
        "ports": {
            "pose": {"frame_id": "rod-frame"},
            "shape": {"representation_id": "rod-shape", "stands_for": "cell_membrane"},
            "turning": [{"entity_id": part, "frame_id": f"{part}-frame", "role": "flagellum", "leaves": "+axis", "foot": "placed" if schematic else "mount", "state_track_id": "part-state"} for part in parts],
            "places": [{"track_id": "rod-level", "place": "envelope", "display": "tint"}, {"track_id": "part-state", "place": "filament", "display": "tint"}],
        },
    }

    def reversed_at(k, n):
        """Whether part k turns in reverse through the step that starts at n."""
        return any(a <= n < b and k in which for a, b, which in turns)

    def named(which):
        """The parts of these numbers, as an event's label names them."""
        return ("Turning part " if len(which) == 1 else "Turning parts ") + " and ".join(str(k + 1) for k in which)

    def mount_of(k):
        """A part's mount in the rod's frame: its place on the rod's surface, and the turn that takes +z onto its axis."""
        if schematic:
            # On a ring of the rod's own radius, 525 beyond the centre of its rear end's round cap and so 25 beyond
            # the rod's end, a fifth of a turn apart; each axis along the rod's -x.
            around = 2.0 * math.pi * k / 5.0
            return [-(between / 2.0 + 525.0), radius * math.cos(around), radius * math.sin(around)], [0.0, -S, 0.0, S]
        along, around = mounts[k]
        if along is None:
            return [-(between / 2.0 + radius), 0.0, 0.0], [0.0, -S, 0.0, S]  # at the rear end, its axis along the rod's -x
        normal = (0.0, math.cos(around), math.sin(around))
        axis = (-math.sin(back), normal[1] * math.cos(back), normal[2] * math.cos(back))
        # The shortest turn from +z onto the axis: about z cross axis, by the angle between them.
        cross = (-axis[1], axis[0], 0.0)
        size = math.hypot(*cross)
        half = math.acos(axis[2]) / 2.0
        return [along, radius * normal[1], radius * normal[2]], [cross[0] / size * math.sin(half), cross[1] / size * math.sin(half), 0.0, math.cos(half)]

    cases = (("rates-1", "full-rate", "At the full rates", 1.0), ("rates-34", "three-quarter-rate", "At three quarters of the rates", 0.75))
    # Where a part stands on the rod: recorded, as a model that has mounts would state them; or, for the schematic
    # fixture, declared an illustration, which says that the run records that a part turns and not where it stands.
    mount_origin = {**DRAWN, "says": "The mounts are schematic: the run records each part's angle, not where the part stands on the rod."} if schematic else {**INVENTED, "says": "Invented numbers: the mount and its axis, as a model that has them would state them."}
    for run_id, case_id, label, rate in cases[:1] if schematic else cases:
        step = 200.0 * rate
        moving = [any(a <= n < b for a, b in moves) for n in range(steps + 1)]  # whether the rod moves along its path through the step that starts at n
        position, orientation, moved, speed, level = [], [], [], [], []
        at, far = list(start), 0.0
        for n in range(steps + 1):
            quarter = sum(min(1.0, max(0.0, (n - a) / (b - a))) for a, b, _ in turns)
            angle, roll = quarter * math.pi / 2.0, 2.0 * math.pi * rate * n / 64.0
            position.append(list(at))
            cz, sz, cx, sx = math.cos(angle / 2.0), math.sin(angle / 2.0), math.cos(roll / 2.0), math.sin(roll / 2.0)
            orientation.append([cz * sx, sz * sx, sz * cx, cz * cx])  # R_z(heading) R_x(roll)
            moved.append(far)
            speed.append(step / dt if moving[n] else 0.0)
            level.append(-80.0 + (40.0 if rate == 1.0 else 20.0) * n / steps)
            if n < steps and moving[n]:
                # A stretch of moving starts and ends on a whole quarter turn: the rod's +x is then along a world axis.
                way = (round(math.cos(angle)), round(math.sin(angle)))
                at[0] += step * way[0]
                at[1] += step * way[1]
                far += step
        arrays = Arrays(run_id)
        arrays.add("mechanics-time", "float64", ["sample"], [steps + 1], times, times=times)
        arrays.add("rod-position", "float64", ["sample", "entity", "xyz"], [steps + 1, 1, 3], [v for row in position for v in row], index_maps={"entity": ["rod-0"], "xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
        arrays.add("rod-orientation", "float64", ["sample", "entity", "xyzw"], [steps + 1, 1, 4], [v for row in orientation for v in row], index_maps={"entity": ["rod-0"], "xyzw": list(C.COMPONENT_AXES["xyzw"])}, times=times)
        rod = {"entity": ["rod-0"]}
        arrays.add("rod-speed-values", "float64", ["sample", "entity"], [steps + 1, 1], speed, index_maps=rod, times=times)
        arrays.add("rod-path-values", "float64", ["sample", "entity"], [steps + 1, 1], moved, index_maps=rod, times=times)
        arrays.add("rod-level-values", "float64", ["sample", "entity"], [steps + 1, 1], level, index_maps=rod, times=times)
        for k in range(5):
            each, angle, phase = 2.0 * math.pi * rate * (12 + k) / 16.0, 0.0, []
            for n in range(steps + 1):
                phase.append(angle)
                angle += -each if reversed_at(k, n) else each
            arrays.add(f"part-{k}-phase-values", "float64", ["sample", "entity"], [steps + 1, 1], phase, index_maps={"entity": [parts[k]]}, times=times)
        change_times = [n * dt for n in changes]
        arrays.add("control-time", "float64", ["sample"], [len(changes)], change_times, times=change_times)
        # The reading, on a slower stream of its own: every eighth step, with the sample at step 40 masked.
        read_times = [n * dt for n in range(0, steps + 1, 8)]
        arrays.add("survey-time", "float64", ["sample"], [len(read_times)], read_times, times=read_times)
        arrays.add("rod-reading-values", "float64", ["sample", "entity"], [len(read_times), 1], [float(k) for k in range(len(read_times))], index_maps=rod, times=read_times)
        arrays.add("rod-reading-valid", "uint8", ["sample", "entity"], [len(read_times), 1], [0 if k == 5 else 1 for k in range(len(read_times))], index_maps=rod, times=read_times)
        arrays.add("part-state-values", "uint8", ["sample", "entity"], [len(changes), 5], [1 if reversed_at(k, n) else 0 for n in changes for k in range(5)], index_maps={"entity": parts}, times=change_times)

        whole = {"start_s": 0.0, "end_s": times[-1], "end_inclusive": True}
        smooth = "Invented: a constant rate between samples"
        frames = [{"frame_id": "rod-frame", "parent_frame_id": "world", "pose_track_id": "rod-pose", "origin": INVENTED}]
        entities = [{"id": "rod-0", "label": "Rod", "type": "example.rod", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": "rod-frame"}]
        shapes = [
            {"representation_id": "rod-shape", "entity_id": "rod-0", "frame_id": "rod-frame", "kind": "capsule", "axis": [1.0, 0.0, 0.0], "length": between, "radius": radius, "origin": {**INVENTED, "says": "Invented numbers: the rod's length and width, as a model that has a rod would state them."}},
            {"representation_id": "rod-mark", "entity_id": "rod-0", "frame_id": "rod-frame", "kind": "marker", "position": [0.0, radius, 0.0], "origin": {**DRAWN, "says": "A mark off the rod's long axis, drawn where the recorded roll puts it."}},
        ]
        tracks = [
            {"track_id": "rod-pose", "kind": "rigid_pose", "label": "Rod pose", "entity_ids": ["rod-0"], "frame_ids": ["rod-frame"], "parent_frame_id": "world", "stream_id": "mechanics", "segments": [{"segment_id": "s0", "arrays": {"position": "rod-position", "orientation": "rod-orientation"}, "interpolation": {"position": "linear", "orientation": "slerp", "max_gap_s": dt, "basis": "Invented: a constant velocity and a constant turn between samples"}}], "origin": INVENTED},
        ]
        pointer = {**DRAWN, "says": "A pointer drawn for context on the turning part's frame: the run records its angle, not a form."}
        for k in range(5):
            place, turn = mount_of(k)
            frames.append({"frame_id": f"part-{k}-frame", "parent_frame_id": "rod-frame", "phase_attachment": {"track_id": f"part-{k}-phase", "axis_in_mount": [0.0, 0.0, 1.0], "mount": {"position": place, "orientation": turn}, "rest": dict(IDENTITY)}, "origin": mount_origin})
            entities.append({"id": parts[k], "label": f"Turning part {k + 1}", "type": "example.turning_part", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": f"part-{k}-frame"})
            shapes.append({"representation_id": f"part-{k}-pointer", "entity_id": parts[k], "frame_id": f"part-{k}-frame", "kind": "capsule", "position": [60.0, 0.0, 30.0], "axis": [1.0, 0.0, 0.0], "length": 120.0, "radius": 15.0, "origin": pointer})
            shapes.append({"representation_id": f"part-{k}-mark", "entity_id": parts[k], "frame_id": f"part-{k}-frame", "kind": "marker", "position": [135.0, 0.0, 30.0], "origin": pointer})
            tracks.append({"track_id": f"part-{k}-phase", "kind": "phase", "label": f"Angle of turning part {k + 1}", "entity_ids": [parts[k]], "unit": "rad", "unwrapped": True, "stream_id": "mechanics", "direction_words": WORDS, "zero_definition": "The part's angle at the first sample", "segments": [{"segment_id": "s0", "arrays": {"value": f"part-{k}-phase-values"}, "interpolation": {"value": "phase_linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples, with each reversal on a sample"}}], "origin": INVENTED})
        tracks += [
            quantity_track("rod-speed", "mechanics", "Speed along the path", "The rod's speed along its own long axis", "nm/s", "rate", [{"segment_id": "s0", "arrays": {"value": "rod-speed-values"}, "interpolation": {"value": "hold", "basis": "Invented: the speed is the same from one step to the next"}}], entity="rod-0"),
            quantity_track("rod-path", "mechanics", "Distance along the path", "The length of the path the rod has moved along since the start", "nm", "cumulative", [{"segment_id": "s0", "arrays": {"value": "rod-path-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": smooth}}], entity="rod-0"),
            quantity_track("rod-level", "mechanics", "Level", "An invented level of the rod, rising at a constant rate", "mV", "state", [{"segment_id": "s0", "arrays": {"value": "rod-level-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": smooth}}], entity="rod-0"),
            {"track_id": "part-state", "kind": "quantity", "label": "Turning state", "entity_ids": parts, "stream_id": "control", "quantity": {"meaning": "Which way each turning part is set to turn", "unit": "1", "role": "categorical", "categories": {"0": "forward", "1": "reverse"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "part-state-values"}, "interpolation": {"value": "hold"}}], "origin": SET},
        ]
        # The reading comes last among the tracks: on the slower stream, masked at one sample.
        tracks.append(quantity_track("rod-reading", "survey", "Reading", "An invented reading of the rod, taken every eighth step", "1", "state", [{"segment_id": "s0", "arrays": {"value": "rod-reading-values", "validity": "rod-reading-valid"}, "interpolation": {"value": "linear", "max_gap_s": 8.0 * dt, "basis": "Invented: a straight line between two readings that follow one another"}}], entity="rod-0"))
        events = []
        for a, b, which in turns:
            broken = [{"track_id": "part-state", "continuous": False}, *({"track_id": f"part-{k}-phase", "continuous": True} for k in which), {"track_id": "rod-pose", "continuous": True}]
            ids = [parts[k] for k in which]
            many = len(which) > 1
            events.append({"event_id": f"reversed-{a}", "kind": "example.turning_set", "label": f"{named(which)} {'reverse' if many else 'reverses'}", "timing": {"kind": "exact", "time_s": a * dt, "sequence": 0}, "entity_ids": ids, "origin": SET, "state_change": {"from": "forward", "to": "reverse"}, "continuity": broken, "source_resolution_s": dt})
            events.append({"event_id": f"forward-{b}", "kind": "example.turning_set", "label": f"{named(which)} {'turn' if many else 'turns'} forward again", "timing": {"kind": "exact", "time_s": b * dt, "sequence": 0}, "entity_ids": ids, "origin": SET, "state_change": {"from": "reverse", "to": "forward"}, "continuity": broken, "source_resolution_s": dt})
        view = view_of(
            run_id,
            0.0,
            times[-1],
            capabilities=capabilities,
            detail=invented("The rod moves at a set speed along its own long axis, stands while it turns a quarter turn, and rolls at a constant rate; each part turns at a constant rate, in reverse while its state says so."),
            frames=frames,
            entities=entities,
            shapes=shapes,
            relationships=[{"kind": "part_of", "from": part, "to": "rod-0", "intervals": [{"start_s": 0.0, "end_s": None}]} for part in parts],
            streams=[
                {"stream_id": "mechanics", "label": "Mechanics, every step", "segments": [{"segment_id": "s0", "support": whole, "time": "mechanics-time"}]},
                {"stream_id": "control", "label": "The state that is set", "segments": [{"segment_id": "s0", "support": whole, "time": "control-time"}]},
                {"stream_id": "survey", "label": "A reading, every eighth step", "segments": [{"segment_id": "s0", "support": whole, "time": "survey-time"}]},
            ],
            tracks=tracks,
            events="events.json",
        )
        view["body_models"] = [model]
        write_run(folder, run_id, view, arrays, events=events)
        runs.append(run_entry(run_id, case_id, label, {"rate": rate, "sample_interval_s": dt, "move_per_step_nm": step}))
    experiment = {"id": "fixture-moving-rod", "title": "A moving rod (conformance fixture)", "question": "Is a body with turning parts placed by its recorded pose, and each part turned by its recorded angle and no more?", "description": "An invented rod moves along a path fifteen of its lengths long, turning twice, with five parts that each turn about a hundred times a second and reverse a few times, at the full rates and at three quarters of them. Nothing here is a result."}
    if schematic:
        experiment = {"id": "fixture-schematic-mounts", "title": "A rod whose parts' mounts are schematic (conformance fixture)", "question": "Where a run records that a part turns, and not where it stands on its body, is the part still turned by its recorded angle and no more?", "description": "The invented moving rod again, in one run, with its five turning parts' mounts declared as illustrations: on a ring just beyond the rod's rear end, each turning about the rod's long axis. Nothing here is a result."}
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            experiment,
            [{"id": "subject-0", "label": "An invented rod with five turning parts"}],
            runs,
            capabilities,
        ),
    )
    return folder


def schematic_mounts(out):
    """The moving rod with its turning parts' mounts declared as illustrations, off the rod: the run records that each part turns, not where it stands.

    One run, the first of `moving-rod` (above), number for number, but for the mounts. Each part's frame is declared
    an illustration, and its mount stands on a ring of the rod's own radius, 500, about the rod's long axis, 525
    beyond the centre of the round cap at the rod's rear end: at (-1,275, 500 cos a, 500 sin a) in the rod's frame,
    with a = 0, 72, 144, 216 and 288 degrees for parts 0 to 4. Each turns about the rod's -x. A mount is then
    sqrt(525^2 + 500^2) = 725 from the cap's centre at (-750, 0, 0) and 225 off the rod's surface (20, 21 and 29 times
    25). The point of the surface nearest a mount is 500 from the cap's centre towards it:
    (-750 - 10,500/29, (10,000/29) cos a, (10,000/29) sin a), about (-1,112.07, 344.83 cos a, 344.83 sin a).
    """
    return moving_rod(out, schematic=True)


def joined(faces, order=()):
    """Faces given by their corners as points: the vertices, each once, in the order the faces first name them (after the
    vertices `order` lists, where a later epoch keeps an earlier one's), and what joins what as the contract writes it
    (face_offsets, face_vertices: each face's vertices by their places)."""
    vertices, place, offsets, named = list(order), {point: k for k, point in enumerate(order)}, [0], []
    for face in faces:
        for point in face:
            if point not in place:
                place[point] = len(vertices)
                vertices.append(point)
            named.append(place[point])
        offsets.append(len(named))
    return vertices, offsets, named


def add_faces(arrays, name, faces, order=()):
    """An epoch's arrays of what joins what (static uint32 arrays, with no time bounds), from faces given by their corners
    (its vertices in the order `joined` gives). Returns the vertices and the epoch's `arrays`."""
    vertices, offsets, named = joined(faces, order)
    return vertices, {
        "face_offsets": arrays.add(f"{name}-face-offsets", "uint32", ["face_bound"], [len(offsets)], offsets),
        "face_vertices": arrays.add(f"{name}-face-vertices", "uint32", ["face_vertex"], [len(named)], named),
    }


# A six-sided cell of the invented sheet about (x, y), in nm: its corners counter-clockwise from its right.
CORNERS = ((2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2))
CELL_CENTRES = ((0, 0), (3, 2), (0, 4), (-3, 2), (-3, -2), (0, -4), (3, -2))
SURFACE_SHAPE = {"kind": "prescribed", "provider_ref": "fixture", "says": "Invented polygons, given as a fixed layout would be."}


def sheet(out):
    """A sheet of seven six-sided cells lying flat, one in the middle and six round it, sharing their corners, each face a
    cell; at 0.5 s one of them divides.

    In nm, at z = 0, from 0 to 1 s. Cell k is centred at c_k: (0, 0), (3, 2), (0, 4), (-3, 2), (-3, -2), (0, -4), (3, -2), for
    k = 0 to 6, and its corners, counter-clockwise from its right, are c_k + (2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2) and
    (1, -2). The epoch e0, from 0 to 0.5 s, lists the vertices once each, in the order the cells name them first (the six
    of cell 0, then four, three, three, three, three and two new ones: 24), with the ids v0 to v23; its faces are the cells
    in order, each of six vertices; face k is the entity cell-k, and its id is fk, the number of its cell. The sheet as a whole is the entity sheet-0, and
    the surface is its. Its vertices do not move: a static array of each epoch.

    At 0.5 s cell-3, centred at (-3, 2), divides along the line through its middle from its corner (-1, 2) to its corner
    (-5, 2): cell-7 is its upper half, (-1, 2), (-2, 4), (-4, 4), (-5, 2), and cell-8 its lower half, (-5, 2), (-4, 0),
    (-2, 0), (-1, 2), each a face of four vertices. So e0 ends at 0.5 s and e1 starts there, as the same number. e1 has
    the same 24 vertices, in the same order with the same ids, and eight faces: the cells 0, 1, 2, 4, 5, 6, 7 and 8, in that
    order, each face's id the number of its cell, f0, f1, f2, f4, f5, f6, f7 and f8. A face that is the same cell in both
    epochs keeps its id, and the two halves have ids no earlier epoch used: an id keeps its meaning. cell-3 is retired at 0.5 s and cell-7 and cell-8 are born then, by an exact event that cuts the
    cells' stream, its first segment ending in a left-limit sample. A value of each cell, k + t at t (in s), recorded every
    1/4 s, is an ordinary quantity of the cells, masked where a cell is not alive (one table of all nine).
    """
    run_id, dt, cut = "sheet-a", 0.25, 0.5
    arrays = Arrays(run_id)
    corners = {f"cell-{k}": tuple((cx + x, cy + y) for x, y in CORNERS) for k, (cx, cy) in enumerate(CELL_CENTRES)}
    halves = corners["cell-3"]
    corners["cell-7"], corners["cell-8"] = halves[:4], halves[3:] + halves[:1]
    layouts = (("e0", 0.0, cut, [f"cell-{k}" for k in range(7)]), ("e1", cut, None, ["cell-0", "cell-1", "cell-2", "cell-4", "cell-5", "cell-6", "cell-7", "cell-8"]))
    order, epochs = (), []
    for name, start, end, cells in layouts:
        vertices, joins = add_faces(arrays, name, [corners[cell] for cell in cells], order)
        order = vertices
        joins["vertices"] = arrays.add(f"{name}-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [float(v) for x, y in vertices for v in (x, y, 0)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])})
        epochs.append({"epoch_id": name, "start_s": start, "end_s": end, "vertex_count": len(vertices), "face_count": len(cells), "vertex_ids": [f"v{n}" for n in range(len(vertices))], "face_ids": [f"f{cell.removeprefix('cell-')}" for cell in cells], "face_entity_ids": cells, "arrays": joins})
    ids = [f"cell-{k}" for k in range(9)]
    born, retired = {"cell-7": cut, "cell-8": cut}, {"cell-3": cut}

    def alive(cell, time, before):
        """[birth, death): on a left-limit sample, the state just before its time."""
        birth, death = born.get(cell), retired.get(cell)
        if before:
            return (birth is None or birth < time) and (death is None or time <= death)
        return (birth is None or birth <= time) and (death is None or time < death)

    segments, times_of = cut_stream(arrays, "cells", (range(0, 3), range(2, 5)), dt)
    entries = []
    for g, times in enumerate(times_of):
        flags = [[1 if alive(cell, t, g == 0 and n == len(times) - 1) else 0 for cell in ids] for n, t in enumerate(times)]
        values = [k + t if flag else 0.0 for t, row in zip(times, flags) for k, flag in enumerate(row)]
        value = arrays.add(f"cell-values-s{g}", "float64", ["sample", "entity"], [len(times), len(ids)], values, index_maps={"entity": ids}, times=times)
        valid = arrays.add(f"cell-valid-s{g}", "uint8", ["sample", "entity"], [len(times), len(ids)], [flag for row in flags for flag in row], index_maps={"entity": ids}, times=times)
        entries.append({"segment_id": f"s{g}", "arrays": {"value": value, "validity": valid}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}})
    capabilities = ["raw_binary@1", "entity_quantity@1", "sheet_geometry@1", "events@1", C.LIFETIME_CAPABILITY]
    drawn = {"id": "sheet-drawn", "applies_to": {"representations": ["sheet-0-faces"]}, "says": "Each face is drawn as a flat polygon of its own, both of its sides.", "primitive": "Flat polygons", "tessellation": "Each face is cut into triangles for drawing only"}
    life = lambda cell: {"birth_s": born.get(cell), "death_s": retired.get(cell)}  # noqa: E731
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("Seven six-sided cells lie flat and still, and one divides in two along its middle; the value of cell k is k + t.", rendering=[drawn]),
        entities=[{"id": "sheet-0", "label": "A sheet of cells", "type": "example.sheet", "instance_kind": "individual", "lifetime": ALWAYS}] + [{"id": cell, "label": f"Cell {cell[5:]}", "type": "example.cell", "instance_kind": "individual", "lifetime": life(cell)} for cell in ids],
        relationships=[{"kind": "part_of", "from": cell, "to": "sheet-0", "intervals": [{"start_s": born.get(cell, 0.0), "end_s": retired.get(cell)}]} for cell in ids] + [{"kind": "descends_from", "from": cell, "to": "cell-3", "intervals": [{"start_s": cut, "end_s": None}]} for cell in ("cell-7", "cell-8")],
        domains=[{"domain_id": "sheet-0-surface", "kind": "surface", "entity_id": "sheet-0", "frame_id": "world", "epochs": epochs}],
        shapes=[{"representation_id": "sheet-0-faces", "entity_id": "sheet-0", "frame_id": "world", "kind": "surface", "domain_id": "sheet-0-surface", "origin": SURFACE_SHAPE}],
        streams=[{"stream_id": "cells", "label": "The cells, every 1/4 s", "segments": segments}],
        tracks=[{"track_id": "cell-value", "kind": "quantity", "label": "A value of each cell", "entity_ids": ids, "stream_id": "cells", "quantity": {"meaning": "An invented value of each cell, k + t", "unit": "1", "role": "state"}, "segments": entries, "origin": INVENTED}],
        events=[{"event_id": "cell-3-divided", "kind": "example.cell_divided", "label": "Cell 3 divides in two", "timing": {"kind": "exact", "time_s": cut, "sequence": 0}, "entity_ids": ["cell-3", "cell-7", "cell-8"], "origin": INVENTED, "state_change": {"retired": ["cell-3"], "born": ["cell-7", "cell-8"]}, "continuity": [{"track_id": "cell-value", "continuous": False}], "source_resolution_s": dt}],
    )
    folder = out / "sheet"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-sheet", "title": "A sheet of cells (conformance fixture)", "question": "Are a sheet's cells its faces, sharing their corners, each with its own values, and is a division a new epoch?", "description": "Seven invented six-sided cells lie flat, one in the middle and six round it, and one divides in two. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented sheet of cells"}],
            [run_entry(run_id, "a", "Seven cells, one dividing", {"sample_interval_s": dt, "division_s": cut})],
            capabilities,
        ),
    )
    return folder


def fan(points):
    """The faces of a flat fan: a middle vertex and a ring round it, one triangle (the middle, a ring vertex, the next) for
    each vertex of the ring, as corner points."""
    middle = (0, 0)
    return [(middle, points[k], points[(k + 1) % len(points)]) for k in range(len(points))]


def surface(out):
    """One body whose surface is a flat fan of six triangles round a middle vertex: at rest in one run; in another growing,
    and at 0.5 s described anew as twelve triangles.

    In nm, at z = 0, from 0 to 1 s, samples every 1/4 s. The middle vertex v0 is at (0, 0); the ring v1 to v6 at (2, 0),
    (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2), counter-clockwise; face f (0 to 5) is (v0, v(f + 1), v(f + 2)), the last
    (v0, v6, v1). The epoch lists no ids: each vertex and face is known by its place. The value on face f is f + 4t,
    linear between samples.

    In the run surface-a the body is at rest: its vertices are a static array. Face 2's sample at 0.5 s is masked, and
    there is a value on each vertex j too, j + 8t, held from each sample to the next. A vector lies on each face f as
    well, (f, 2f, 4t) in the world, linear between samples; and a category on each vertex, held: the middle vertex v0 is
    "middle" (1) throughout, v1 is "rim" (0) until 0.5 s and "pinned" (2) from it on, and every other vertex is "rim".

    In the run surface-b the body grows: the middle vertex stays where it is, and each other vertex moves outward from it
    at a constant rate, from its place p at 0 s to p (1 + t) at t (so v1 is at (2 + 2t, 0, 0)). Its vertices are a track of
    kind surface, linear between samples, and v3 is masked in its sample at 1 s. At 0.5 s its surface is described anew (a new mesh, not a division): the epoch e0
    ends and e1 starts there, as the same number, with the same seven vertices first and then the middle of each outer
    edge, v7 to v12: ((2, 0) + (1, 2)) / 2 = (1.5, 1), then (0, 2), (-1.5, 1), (-1.5, -1), (0, -2), (1.5, -1). Each fan
    triangle is cut in two at its outer edge's middle: the faces of e1 are (v0, v(k + 1), v(k + 7)) and (v0, v(k + 7),
    v(k + 2)) for k = 0 to 5 (the last (v0, v12, v1)), twelve in all, and face f carries f + 4t. An exact event there says
    the surface was described anew; the stream is cut there, its first segment ending in a left-limit sample, and nothing is
    interpolated across it.
    """
    dt, folder, runs, cut = 0.25, out / "surface", [], 0.5
    middles = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(CORNERS, CORNERS[1:] + CORNERS[:1])]
    twelve = [face for k in range(len(CORNERS)) for face in (((0, 0), CORNERS[k], middles[k]), ((0, 0), middles[k], CORNERS[(k + 1) % len(CORNERS)]))]
    on = {"entity_ids": ["body-0"], "domain_id": "body-0-surface", "stream_id": "surface", "origin": INVENTED}
    linear = {"max_gap_s": dt, "basis": "Invented: a constant rate between samples"}
    for run_id, label, grows in (("surface-a", "At rest", False), ("surface-b", "Growing, described anew", True)):
        arrays, epochs, tracks, entries = Arrays(run_id), [], [], {"vertices": [], "faces": []}
        if grows:
            segments, times_of = cut_stream(arrays, "surface", (range(0, 3), range(2, 5)), dt)
            layouts = (("e0", 0.0, cut, fan(CORNERS)), ("e1", cut, None, twelve))
        else:
            times_of = [[n * dt for n in range(5)]]
            segments = [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": arrays.add("surface-time", "float64", ["sample"], [5], times_of[0], times=times_of[0])}]
            layouts = (("e0", 0.0, None, fan(CORNERS)),)
        order = ()
        for g, ((name, start, end, faces), times) in enumerate(zip(layouts, times_of)):
            vertices, joins = add_faces(arrays, name, faces, order)
            order = vertices
            suffix = f"-s{g}" if grows else ""
            masked = set() if grows else {(0.5, 2)}
            face_arrays = {"value": arrays.add(f"face-values{suffix}", "float64", ["sample", "face"], [len(times), len(faces)], [f + 4.0 * t for t in times for f in range(len(faces))], times=times)}
            if masked:
                face_arrays["validity"] = arrays.add("face-valid", "uint8", ["sample", "face"], [len(times), len(faces)], [0 if (t, f) in masked else 1 for t in times for f in range(len(faces))], times=times)
            entries["faces"].append({"segment_id": f"s{g}", "topology_epoch": name, "arrays": face_arrays, "interpolation": {"value": "linear", **linear}})
            if grows:
                moving = arrays.add(f"body-vertices{suffix}", "float64", ["sample", "vertex", "xyz"], [len(times), len(vertices), 3], [(1.0 + t) * value for t in times for x, y in vertices for value in (x, y, 0)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
                moving_arrays = {"vertices": moving}
                if g == 1:  # v3 has no saved place at 1 s: masked, its stored place kept (a masked value is never read)
                    moving_arrays["validity"] = arrays.add(f"body-vertices-valid{suffix}", "uint8", ["sample", "vertex"], [len(times), len(vertices)], [0 if (t, j) == (1.0, 3) else 1 for t in times for j in range(len(vertices))], times=times)
                entries["vertices"].append({"segment_id": f"s{g}", "topology_epoch": name, "arrays": moving_arrays, "interpolation": {"vertices": "linear", "max_gap_s": dt, "basis": "Invented: each vertex moves at a constant velocity"}})
            else:
                joins["vertices"] = arrays.add("e0-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [float(v) for x, y in vertices for v in (x, y, 0)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])})
                vertex_value = arrays.add("vertex-values", "float64", ["sample", "vertex"], [len(times), len(vertices)], [j + 8.0 * t for t in times for j in range(len(vertices))], times=times)
                tracks.append({"track_id": "vertex-value", "kind": "quantity", "label": "A value at each vertex", **on, "association": "vertex", "quantity": {"meaning": "An invented value at each vertex, j + 8t, set at each sample", "unit": "1", "role": "state"}, "segments": [{"segment_id": "s0", "topology_epoch": name, "arrays": {"value": vertex_value}, "interpolation": {"value": "hold"}}]})
                push = arrays.add("face-push", "float64", ["sample", "face", "xyz"], [len(times), len(faces), 3], [v for t in times for f in range(len(faces)) for v in (float(f), 2.0 * f, 4.0 * t)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
                tracks.append({"track_id": "face-push", "kind": "quantity", "label": "A push on each face", **on, "association": "face", "quantity": {"meaning": "An invented vector on each face, (f, 2f, 4t)", "unit": "pN", "role": "state", "components": list(C.COMPONENT_AXES["xyz"]), "basis_frame_id": "world"}, "segments": [{"segment_id": "s0", "topology_epoch": name, "arrays": {"value": push}, "interpolation": {"value": "linear", **linear}}]})
                state = arrays.add("vertex-state", "uint8", ["sample", "vertex"], [len(times), len(vertices)], [1 if j == 0 else 2 if (j == 1 and t >= 0.5) else 0 for t in times for j in range(len(vertices))], times=times)
                tracks.append({"track_id": "vertex-state", "kind": "quantity", "label": "A state of each vertex", **on, "association": "vertex", "quantity": {"meaning": "An invented state of each vertex, set from outside", "unit": "1", "role": "categorical", "categories": {"0": "rim", "1": "middle", "2": "pinned"}}, "segments": [{"segment_id": "s0", "topology_epoch": name, "arrays": {"value": state}, "interpolation": {"value": "hold"}}]})
            epochs.append({"epoch_id": name, "start_s": start, "end_s": end, "vertex_count": len(vertices), "face_count": len(faces), "arrays": joins})
        tracks.insert(0, {"track_id": "face-value", "kind": "quantity", "label": "A value on each face", **on, "association": "face", "quantity": {"meaning": "An invented value on each face, f + 4t", "unit": "1", "role": "state"}, "segments": entries["faces"]})
        events = []
        if grows:
            tracks.insert(0, {"track_id": "body-0-vertices", "kind": "surface", "label": "The body's surface", **on, "segments": entries["vertices"]})
            events.append({"event_id": "surface-described-anew", "kind": "example.surface_remeshed", "label": "The surface is described anew, as twelve triangles", "timing": {"kind": "exact", "time_s": cut, "sequence": 0}, "entity_ids": ["body-0"], "origin": INVENTED, "continuity": [{"track_id": "body-0-vertices", "continuous": False}, {"track_id": "face-value", "continuous": False}], "source_resolution_s": dt})
        capabilities = ["raw_binary@1", "sheet_geometry@1", "surface_quantity@1"] + (["events@1"] if events else [])
        drawn = {"id": "surface-drawn", "applies_to": {"representations": ["body-0-faces"]}, "says": "Each face is drawn as a flat triangle, both of its sides.", "primitive": "Flat polygons", "tessellation": "None: each face is a triangle"}
        follows = "Each vertex but the middle one moves outward at a constant rate, from p to p (1 + t), and the fan is described anew as twelve triangles at 0.5 s; the value on face f is f + 4t." if grows else "A flat fan of six triangles lies still; the value on face f is f + 4t and on vertex j is j + 8t."
        view = view_of(
            run_id,
            0.0,
            1.0,
            capabilities=capabilities,
            detail=invented(follows, rendering=[drawn]),
            entities=[{"id": "body-0", "label": "A body", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS}],
            domains=[{"domain_id": "body-0-surface", "kind": "surface", "entity_id": "body-0", "frame_id": "world", "epochs": epochs}],
            shapes=[{"representation_id": "body-0-faces", "entity_id": "body-0", "frame_id": "world", "kind": "surface", "domain_id": "body-0-surface", "origin": INVENTED if grows else SURFACE_SHAPE}],
            streams=[{"stream_id": "surface", "label": "The surface, every 1/4 s", "segments": segments}],
            tracks=tracks,
            events=events,
        )
        write_run(folder, run_id, view, arrays)
        runs.append(run_entry(run_id, "growing" if grows else "at-rest", label, {"sample_interval_s": dt}))
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-surface", "title": "A body's surface (conformance fixture)", "question": "Do values on a surface's faces and vertices keep to their faces and vertices as the surface moves and is described anew, and is a missing one missing?", "description": "An invented body's surface is a flat fan of six triangles, at rest, and growing and described anew as twelve, with a value on its faces and one on its vertices. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented body"}],
            runs,
            # What every run requires, and nothing more (section 5.6): the run at rest has no event.
            ["raw_binary@1", "sheet_geometry@1", "surface_quantity@1"],
        ),
    )
    return folder


def forms(out):
    """A body drawn in the six forms of shape_forms@1, with a wheel and a filament turned on it by a recorded angle, and a
    core seen inside it.

    In nm, from 0 to 1 s, nine samples n/8 s apart. Only the wheel's angle is recorded (invented): an eighth of a turn
    each sample, n pi/4, so a whole turn by 1 s. It turns the frame wheel-frame about the +z of a mount at (0, 0, 4) in
    the body's frame (body-frame, the world's): at 0.5 s, half a turn, a point at (1, 0, 0) of the wheel's frame is at
    (-1, 0, 4). Every shape is drawn for context, an illustration: the body an ellipsoid of radii (6, 4, 3) that is seen
    through, the core inside it a box of sizes (2, 2, 2) at (-2, 0, 0), a collar under the mount a cylinder along +z of
    length 1 and radius 0.75 at (0, 0, 3.5), a tip a cone of length 3 and radius 1 at (-7.5, 0, 0) pointing along -x
    (its base at x = -6, on the body, and its tip at x = -9); on the wheel's frame, the wheel a ring about +z of radius 2
    and tube 0.25, and a filament a right-handed helix along +z of radius 0.5, pitch 1, length 4 and tube 0.125 at
    (2, 0, 2), starting from its axis towards +x at its low end.
    """
    run_id, dt, samples = "forms-a", 1.0 / 8.0, 9
    times = [n * dt for n in range(samples)]
    arrays = Arrays(run_id)
    arrays.add("wheel-time", "float64", ["sample"], [samples], times, times=times)
    arrays.add("wheel-phase-values", "float64", ["sample", "entity"], [samples, 1], [n * math.pi / 4.0 for n in range(samples)], index_maps={"entity": ["wheel-0"]}, times=times)
    up = [0.0, 0.0, 1.0]
    frames = [
        {"frame_id": "body-frame", "parent_frame_id": "world", "static": IDENTITY, "origin": DRAWN},
        {
            "frame_id": "wheel-frame",
            "parent_frame_id": "body-frame",
            "phase_attachment": {"track_id": "wheel-phase", "axis_in_mount": up, "mount": {"position": [0.0, 0.0, 4.0], "orientation": [0.0, 0.0, 0.0, 1.0]}, "rest": IDENTITY},
            "origin": {**DRAWN, "says": "The mount and its axis are drawn for context: the wheel's turn is recorded, its place is not."},
        },
    ]
    entity = lambda name, label, frame: {"id": name, "label": label, "type": f"example.{name.split('-')[0]}", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": frame}  # noqa: E731
    entities = [entity("body-0", "A body", "body-frame"), entity("core-0", "A core inside the body", "body-frame"), entity("wheel-0", "A wheel on the body", "wheel-frame"), entity("filament-0", "A filament on the wheel", "wheel-frame")]
    shape = lambda name, of, frame, kind, **dimensions: {"representation_id": name, "entity_id": of, "frame_id": frame, "kind": kind, **dimensions, "origin": DRAWN}  # noqa: E731
    shapes = [
        shape("body-shape", "body-0", "body-frame", "ellipsoid", radii=[6.0, 4.0, 3.0], see_through=True),
        shape("core-shape", "core-0", "body-frame", "box", size=[2.0, 2.0, 2.0], position=[-2.0, 0.0, 0.0]),
        shape("collar-shape", "body-0", "body-frame", "cylinder", axis=up, length=1.0, radius=0.75, position=[0.0, 0.0, 3.5]),
        shape("tip-shape", "body-0", "body-frame", "cone", axis=[-1.0, 0.0, 0.0], length=3.0, radius=1.0, position=[-7.5, 0.0, 0.0]),
        shape("wheel-shape", "wheel-0", "wheel-frame", "ring", axis=up, radius=2.0, tube_radius=0.25),
        shape("filament-shape", "filament-0", "wheel-frame", "helix", axis=up, radius=0.5, pitch=1.0, length=4.0, tube_radius=0.125, hand="right", start=[1.0, 0.0, 0.0], position=[2.0, 0.0, 2.0]),
    ]
    rendering = [
        {"id": "filament-drawn", "applies_to": {"representations": ["filament-shape"]}, "says": "The helix is a picture of a filament on the turning wheel: no curve of it is recorded, only the wheel's angle.", "primitive": "A tube along a helix", "context_only": True},
        {"id": "body-seen-through", "applies_to": {"representations": ["body-shape"]}, "says": "The body is drawn so that the core inside it can be seen; what lies inside what is the relationships'."},
    ]
    capabilities = ["raw_binary@1", "phase_attachment@1", "shape_forms@1"]
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("The wheel turns an eighth of a turn each sample; every shape is drawn for context.", rendering=rendering),
        frames=frames,
        entities=entities,
        shapes=shapes,
        relationships=[{"kind": kind, "from": part, "to": whole, "intervals": [{"start_s": 0.0, "end_s": None}]} for kind, part, whole in (("located_in", "core-0", "body-0"), ("attached_to", "wheel-0", "body-0"), ("attached_to", "filament-0", "wheel-0"))],
        streams=[{"stream_id": "wheel", "label": "The wheel, every 1/8 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "wheel-time"}]}],
        tracks=[{"track_id": "wheel-phase", "kind": "phase", "label": "The wheel's angle", "entity_ids": ["wheel-0"], "unit": "rad", "unwrapped": True, "stream_id": "wheel", "direction_words": WORDS, "zero_definition": "The wheel's angle at the first sample", "segments": [{"segment_id": "s0", "arrays": {"value": "wheel-phase-values"}, "interpolation": {"value": "phase_linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}], "origin": INVENTED}],
    )
    folder = out / "forms"
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-forms", "title": "Forms of shapes (conformance fixture)", "question": "Can a package say what its picture is of, in six forms, and see inside one?", "description": "An invented body drawn as an ellipsoid with a core inside it, a collar, a tip, and a wheel and a filament that a recorded angle turns. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented body with a turning wheel"}],
            [run_entry(run_id, "a", "An eighth of a turn each sample", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


# The members of the junctions fixture's quantities (quantity_members@1): ids and labels, plainly.
MEMBERS = [{"member_id": f"m{k}", "label": label} for k, label in enumerate(("First", "Second", "Third"))]
# A square cell of the junctions fixture's sheet, its lower left corner at (x, y), in nm: its corners counter-clockwise.
SQUARE = ((0, 0), (2, 0), (2, 2), (0, 2))


def junctions(out):
    """A flat sheet of four square cells joined by junctions, with a bath held at its value and a node that fills and
    empties; and a flat body's surface that moves in its plane, with a value of two members on each face.

    The run junctions-a, in nm, from 0 to 1 s, samples every 1/4 s (t). The sheet lies flat at z = 0.5 in the world and
    says so (flat: true): four cells, each a square of side 2, cell-0 at (0, 0), cell-1 at (2, 0), cell-2 at (0, 2) and
    cell-3 at (2, 2) (their lower left corners), each a face of the surface, its corners counter-clockwise from its lower
    left. Its vertices are listed once each in the order the cells name them first: (0, 0), (2, 0), (2, 2), (0, 2), then
    (4, 0), (4, 2), then (2, 4), (0, 4), then (4, 4): nine; the faces are (v0, v1, v2, v3), (v1, v4, v5, v2), (v3, v2, v6,
    v7) and (v2, v5, v8, v6). They do not move: a static array. The sheet as a whole is the entity sheet-0, of the
    instance kind context.

    Each cell holds an invented amount of three members, m0, m1 and m2 ("First", "Second", "Third"), in amol, linear
    between samples. m1 is k + t in cell-k and m2 is 10 + k. m0 moves through the junctions: cell-0 holds 4 - t/4,
    cell-1 and cell-2 hold 2, and cell-3 holds 1 - 3t/4 until 0.5 s and 0.625 + 13 (t - 0.5)/4 from it (1, 0.8125, 0.625,
    1.4375 and 2.25 at the five samples).

    Seven junctions, each an entity of the type example.junction with its two relationships, junction_from to its first
    end and junction_to to its second, from 0 s on: j-0-1 from cell-0 to cell-1, j-0-2 from cell-0 to cell-2, j-1-3 from
    cell-1 to cell-3 and j-2-3 from cell-2 to cell-3, each across the edge the two share; j-0-3 from cell-0 to cell-3,
    which share a corner and no edge, so its seam is a shape of kind segment from the middle of cell-0, (1, 1, 0.5), to
    the middle of cell-3, (3, 3, 0.5); j-bath from bath-0 to cell-0; and j-node from cell-3 to node-0. The flow of m0
    through each (junction-flow, directed from_to: positive from its first end to its second, amol/s, held from each
    sample to the next) is 0.5 through each of the four across an edge, 0.25 through j-0-3, 1 through j-bath, and through
    j-node 2 until 0.5 s and -2 from it. How open each junction is (junction-open, no direction) is (n + 1)/8 for the
    n-th of them in that order, held.

    bath-0 is held at the value 4 (bath-level, its origin prescribed). node-0 fills and empties (node-content, its
    origin simulated): 1 + 2t until 0.5 s, then 2 - 2 (t - 0.5), linear (1, 1.5, 2, 1.5, 1). So the cells' and the node's
    m0 add up to 10 + t, and the bath has given t: the total on sheet-0 (sheet-total), the cells' and the node's m0 less
    what the bath has given, stays 10 at every sample, and the closure residual (sheet-residual), that sum less the
    total, is 0.

    Across each junction, m0 at its ends (a cell's m0, the bath's level, the node's content): junction-difference,
    directed to_minus_from, is m0 at its second end less m0 at its first, and junction-drop, directed from_minus_to, m0 at
    its first end less m0 at its second, linear (at 1/4 s, 2 - 3.9375 = -1.9375 across j-0-1, and 1.5 - 0.8125 = 0.6875
    across j-node). junction-member-flow, directed from_to, is the flow of each member through each junction, held: m0's
    as junction-flow's, and 0 for m1 and m2, which do not move (m1 is made in each cell, and m2 stays). junction-heading,
    a vector of each junction, (n, 0, 1) for the n-th in the world, and junction-state, a category ("open", 1, for every
    junction), are held and say no direction: a vector's components and a category's names have no sign along a
    junction.

    The run members-b: one body's surface, the flat fan of six triangles about a middle vertex (as in the fixture
    surface), at z = -1 in the world, flat: true, from 0 to 1 s, samples every 1/4 s. The middle vertex v0 stays at
    (0, 0, -1); each ring vertex moves outward in the surface's plane, from its place p at 0 s to p (1 + t) at t, z
    staying -1, linear between samples (its track of kind surface). v3 is masked in its sample at 1 s, and its stored
    place there is (0, 0, 0), off the height: a masked vertex holds nothing. On each face f a value of two members, m0
    ("First") f + 4t and m1 ("Second") 10 + f - 4t, linear; face 2 is masked at 0.5 s, both its members together.
    """
    folder, runs, dt = out / "junctions", [], 0.25
    times = [n * dt for n in range(5)]
    whole = {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}
    linear = {"max_gap_s": dt, "basis": "Invented: a constant rate between samples"}
    held = {"basis": "Invented: set at each sample and held to the next"}

    # ---- junctions-a: the sheet of four cells
    run_id, arrays, height = "junctions-a", Arrays("junctions-a"), 0.5
    cells = [f"cell-{k}" for k in range(4)]
    lower_left = {"cell-0": (0, 0), "cell-1": (2, 0), "cell-2": (0, 2), "cell-3": (2, 2)}
    corners = {cell: tuple((x0 + x, y0 + y) for x, y in SQUARE) for cell, (x0, y0) in lower_left.items()}
    vertices, joins = add_faces(arrays, "e0", [corners[cell] for cell in cells])
    joins["vertices"] = arrays.add("e0-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [float(v) for x, y in vertices for v in (x, y, height)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])})
    epochs = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": len(vertices), "face_count": len(cells), "face_ids": [f"f{k}" for k in range(4)], "face_entity_ids": cells, "arrays": joins}]
    arrays.add("sheet-time", "float64", ["sample"], [len(times)], times, times=times)

    def m0(k, t):
        """The amount of m0 in cell-k at t, by the rule above."""
        return (4.0 - t / 4.0, 2.0, 2.0, 1.0 - 0.75 * t if t <= 0.5 else 0.625 + 3.25 * (t - 0.5))[k]

    amounts = [value for t in times for k in range(4) for value in (m0(k, t), k + t, 10.0 + k)]
    arrays.add("cell-amount-values", "float64", ["sample", "entity", "member"], [len(times), 4, len(MEMBERS)], amounts, index_maps={"entity": cells}, times=times)

    def entity_track(track_id, label, entity_ids, values, quantity, policy, origin=INVENTED):
        """A quantity on entities over the sheet's stream, its values one row for each sample."""
        key = arrays.add(f"{track_id}-values", "float64", ["sample", "entity"], [len(times), len(entity_ids)], values, index_maps={"entity": entity_ids}, times=times)
        return {"track_id": track_id, "kind": "quantity", "label": label, "entity_ids": entity_ids, "stream_id": "sheet", "quantity": quantity, "segments": [{"segment_id": "s0", "arrays": {"value": key}, "interpolation": policy}], "origin": origin}

    node = [1.0 + 2.0 * t if t <= 0.5 else 2.0 - 2.0 * (t - 0.5) for t in times]
    # The junctions, each (its id, its first end, its second end, the flow of m0 from the first to the second at t).
    joins_of = [
        ("j-0-1", "cell-0", "cell-1", lambda t: 0.5),
        ("j-0-2", "cell-0", "cell-2", lambda t: 0.5),
        ("j-1-3", "cell-1", "cell-3", lambda t: 0.5),
        ("j-2-3", "cell-2", "cell-3", lambda t: 0.5),
        ("j-0-3", "cell-0", "cell-3", lambda t: 0.25),
        ("j-bath", "bath-0", "cell-0", lambda t: 1.0),
        ("j-node", "cell-3", "node-0", lambda t: 2.0 if t < 0.5 else -2.0),
    ]
    junction_ids = [name for name, *_ in joins_of]
    flows = [flow(t) for t in times for _, _, _, flow in joins_of]
    tracks = [
        {"track_id": "cell-amount", "kind": "quantity", "label": "Amounts in each cell", "entity_ids": cells, "stream_id": "sheet", "quantity": {"meaning": "An invented amount of each of three members in each cell", "unit": "amol", "role": "state", "members": MEMBERS}, "segments": [{"segment_id": "s0", "arrays": {"value": "cell-amount-values"}, "interpolation": {"value": "linear", **linear}}], "origin": INVENTED},
        entity_track("junction-flow", "The flow through each junction", junction_ids, flows, {"meaning": "The flow of m0 through each junction, from its first end to its second", "unit": "amol/s", "role": "rate", "directed": "from_to"}, {"value": "hold", **held}),
        entity_track("junction-open", "How open each junction is", junction_ids, [(n + 1) / 8.0 for _ in times for n in range(len(junction_ids))], {"meaning": "How open each junction is, from 0 to 1", "unit": "1", "role": "state"}, {"value": "hold", **held}),
        entity_track("bath-level", "The bath's level", ["bath-0"], [4.0] * len(times), {"meaning": "The level of m0 the bath is held at", "unit": "amol", "role": "state"}, {"value": "hold", **held}, origin=SET),
        entity_track("node-content", "The node's content", ["node-0"], node, {"meaning": "The amount of m0 in the node, which fills and empties", "unit": "amol", "role": "state"}, {"value": "linear", **linear}),
        entity_track("sheet-total", "The total of m0", ["sheet-0"], [10.0] * len(times), {"meaning": "The cells' and the node's amount of m0, less what the bath has given since 0 s: conserved", "unit": "amol", "role": "state"}, {"value": "linear", **linear}),
        entity_track("sheet-residual", "What does not close", ["sheet-0"], [0.0] * len(times), {"meaning": "The cells' and the node's amount of m0, less what the bath has given, less the total", "unit": "amol", "role": "diagnostic"}, {"value": "linear", **linear}),
    ]
    # Added after the tracks above, so that their arrays come after theirs and nothing of those changes: the two signed
    # differences across each junction, the flow of each member through it, and a vector and a category of it that say
    # no direction (docstring, last paragraph but one).

    def at_end(end, t):
        """m0 at a junction's end at t: a cell's member m0, the bath's level, the node's content."""
        return m0(int(end[5:]), t) if end.startswith("cell-") else 4.0 if end == "bath-0" else 1.0 + 2.0 * t if t <= 0.5 else 2.0 - 2.0 * (t - 0.5)

    def across(name, label, meaning, directed, sign):
        """A quantity of the junctions: m0 at one end less m0 at the other, by `sign` (second less first, or first less second)."""
        values = [sign(at_end(first, t), at_end(second, t)) for t in times for _, first, second, _ in joins_of]
        return entity_track(name, label, junction_ids, values, {"meaning": meaning, "unit": "amol", "role": "state", "directed": directed}, {"value": "linear", **linear})

    member_flow = arrays.add("junction-member-flow-values", "float64", ["sample", "entity", "member"], [len(times), len(junction_ids), len(MEMBERS)], [value for t in times for _, _, _, flow in joins_of for value in (flow(t), 0.0, 0.0)], index_maps={"entity": junction_ids}, times=times)
    heading = arrays.add("junction-heading-values", "float64", ["sample", "entity", "xyz"], [len(times), len(junction_ids), 3], [value for _ in times for n in range(len(junction_ids)) for value in (float(n), 0.0, 1.0)], index_maps={"entity": junction_ids, "xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
    state = arrays.add("junction-state-values", "uint8", ["sample", "entity"], [len(times), len(junction_ids)], [1] * (len(times) * len(junction_ids)), index_maps={"entity": junction_ids}, times=times)
    on_junctions = {"entity_ids": junction_ids, "stream_id": "sheet", "origin": INVENTED}
    tracks += [
        across("junction-difference", "The difference across each junction", "m0 at each junction's second end less m0 at its first", "to_minus_from", lambda first, second: second - first),
        across("junction-drop", "The drop across each junction", "m0 at each junction's first end less m0 at its second", "from_minus_to", lambda first, second: first - second),
        {"track_id": "junction-member-flow", "kind": "quantity", "label": "The flow of each member through each junction", **on_junctions, "quantity": {"meaning": "The flow of each member through each junction, from its first end to its second", "unit": "amol/s", "role": "rate", "members": MEMBERS, "directed": "from_to"}, "segments": [{"segment_id": "s0", "arrays": {"value": member_flow}, "interpolation": {"value": "hold", **held}}]},
        {"track_id": "junction-heading", "kind": "quantity", "label": "A vector of each junction", **on_junctions, "quantity": {"meaning": "An invented vector of each junction, (n, 0, 1) for the n-th, in the world", "unit": "1", "role": "state", "components": list(C.COMPONENT_AXES["xyz"]), "basis_frame_id": "world"}, "segments": [{"segment_id": "s0", "arrays": {"value": heading}, "interpolation": {"value": "hold", **held}}]},
        {"track_id": "junction-state", "kind": "quantity", "label": "Whether each junction is open", **on_junctions, "quantity": {"meaning": "Whether each junction is open or shut, set from outside", "unit": "1", "role": "categorical", "categories": {"0": "shut", "1": "open"}}, "segments": [{"segment_id": "s0", "arrays": {"value": state}, "interpolation": {"value": "hold"}}]},
    ]
    entity = lambda name, label, kind, instance="individual": {"id": name, "label": label, "type": f"example.{kind}", "instance_kind": instance, "lifetime": ALWAYS}  # noqa: E731
    entities = [entity("sheet-0", "A sheet of cells", "sheet", "context")] + [entity(cell, f"Cell {cell[5:]}", "cell") for cell in cells]
    entities += [entity("bath-0", "A bath", "bath"), entity("node-0", "A node", "node")]
    entities += [entity(name, f"Junction from {first} to {second}", "junction") for name, first, second, _ in joins_of]
    always = [{"start_s": 0.0, "end_s": None}]
    relationships = [{"kind": "part_of", "from": cell, "to": "sheet-0", "intervals": always} for cell in cells]
    first_kind, second_kind = C.JUNCTION_KINDS
    relationships += [{"kind": kind, "from": name, "to": end, "intervals": always} for name, first, second, _ in joins_of for kind, end in ((first_kind, first), (second_kind, second))]
    shapes = [
        {"representation_id": "sheet-0-faces", "entity_id": "sheet-0", "frame_id": "world", "kind": "surface", "domain_id": "sheet-0-surface", "origin": SURFACE_SHAPE},
        # cell-0 and cell-3 share a corner and no edge: the seam of the junction between them is stated, from the middle of
        # the one to the middle of the other.
        {"representation_id": "j-0-3-seam", "entity_id": "j-0-3", "frame_id": "world", "kind": "segment", "ends": [[1.0, 1.0, height], [3.0, 3.0, height]], "origin": DRAWN},
    ]
    capabilities = ["raw_binary@1", "entity_quantity@1", "sheet_geometry@1", "quantity_members@1", "junctions@1"]
    drawn = [
        {"id": "sheet-drawn", "applies_to": {"representations": ["sheet-0-faces"]}, "says": "Each cell is drawn as a flat square of its own, both of its sides.", "primitive": "Flat polygons", "tessellation": "Each face is cut into triangles for drawing only"},
        {"id": "seam-drawn", "applies_to": {"representations": ["j-0-3-seam"]}, "says": "The junction between two cells that share no edge is drawn as a straight line between their middles, a choice of the picture.", "primitive": "A straight line", "context_only": True},
    ]
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("Four square cells lie flat and still; an invented amount of m0 flows between them, from a bath held at its value and into a node that fills and empties, and its total stays 10.", rendering=drawn),
        entities=entities,
        relationships=relationships,
        domains=[{"domain_id": "sheet-0-surface", "kind": "surface", "entity_id": "sheet-0", "frame_id": "world", "flat": True, "epochs": epochs}],
        shapes=shapes,
        streams=[{"stream_id": "sheet", "label": "The sheet, every 1/4 s", "segments": [{"segment_id": "s0", "support": whole, "time": "sheet-time"}]}],
        tracks=tracks,
    )
    write_run(folder, run_id, view, arrays)
    runs.append(run_entry(run_id, "sheet", "Four cells joined", {"sample_interval_s": dt}))

    # ---- members-b: a flat body's surface moving in its plane, with two members on each face
    run_id, arrays, height = "members-b", Arrays("members-b"), -1.0
    faces = fan(CORNERS)
    vertices, joins = add_faces(arrays, "e0", faces)
    arrays.add("surface-time", "float64", ["sample"], [len(times)], times, times=times)
    masked_vertex, masked_face = (1.0, 3), (0.5, 2)
    places = [value for t in times for j, (x, y) in enumerate(vertices) for value in ((0.0, 0.0, 0.0) if (t, j) == masked_vertex else ((1.0 + t) * x, (1.0 + t) * y, height))]
    moving = {"vertices": arrays.add("body-vertices", "float64", ["sample", "vertex", "xyz"], [len(times), len(vertices), 3], places, index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)}
    moving["validity"] = arrays.add("body-vertices-valid", "uint8", ["sample", "vertex"], [len(times), len(vertices)], [0 if (t, j) == masked_vertex else 1 for t in times for j in range(len(vertices))], times=times)
    two = MEMBERS[:2]
    values = [value for t in times for f in range(len(faces)) for value in ((0.0, 0.0) if (t, f) == masked_face else (f + 4.0 * t, 10.0 + f - 4.0 * t))]
    face_arrays = {"value": arrays.add("face-amount-values", "float64", ["sample", "face", "member"], [len(times), len(faces), len(two)], values, times=times)}
    face_arrays["validity"] = arrays.add("face-amount-valid", "uint8", ["sample", "face"], [len(times), len(faces)], [0 if (t, f) == masked_face else 1 for t in times for f in range(len(faces))], times=times)
    on = {"entity_ids": ["body-0"], "domain_id": "body-0-surface", "stream_id": "surface", "origin": INVENTED}
    tracks = [
        {"track_id": "body-0-vertices", "kind": "surface", "label": "The body's surface", **on, "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": moving, "interpolation": {"vertices": "linear", "max_gap_s": dt, "basis": "Invented: each vertex moves at a constant velocity in the surface's plane"}}]},
        {"track_id": "face-amount", "kind": "quantity", "label": "Two amounts on each face", **on, "association": "face", "quantity": {"meaning": "An invented amount of each of two members on each face", "unit": "amol", "role": "state", "members": two}, "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": face_arrays, "interpolation": {"value": "linear", **linear}}]},
    ]
    epochs = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": len(vertices), "face_count": len(faces), "arrays": joins}]
    capabilities = ["raw_binary@1", "sheet_geometry@1", "surface_quantity@1", "quantity_members@1"]
    drawn = {"id": "surface-drawn", "applies_to": {"representations": ["body-0-faces"]}, "says": "Each face is drawn as a flat triangle, both of its sides.", "primitive": "Flat polygons", "tessellation": "None: each face is a triangle"}
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("A flat fan of six triangles grows in its own plane, each ring vertex from p to p (1 + t); on face f, m0 is f + 4t and m1 is 10 + f - 4t.", rendering=[drawn]),
        entities=[{"id": "body-0", "label": "A body", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS}],
        domains=[{"domain_id": "body-0-surface", "kind": "surface", "entity_id": "body-0", "frame_id": "world", "flat": True, "epochs": epochs}],
        shapes=[{"representation_id": "body-0-faces", "entity_id": "body-0", "frame_id": "world", "kind": "surface", "domain_id": "body-0-surface", "origin": INVENTED}],
        streams=[{"stream_id": "surface", "label": "The surface, every 1/4 s", "segments": [{"segment_id": "s0", "support": whole, "time": "surface-time"}]}],
        tracks=tracks,
    )
    write_run(folder, run_id, view, arrays)
    runs.append(run_entry(run_id, "body", "A flat body growing in its plane", {"sample_interval_s": dt}))
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-junctions", "title": "Junctions and members (conformance fixture)", "question": "Does a junction keep which end is which, does a quantity keep its members apart, and does a flat sheet stay at one height?", "description": "Four invented square cells lie flat, joined by junctions, with a bath and a node; and an invented flat body grows in its plane. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented sheet of cells"}, {"id": "subject-1", "label": "An invented body"}],
            runs,
            # What every run requires, and nothing more (section 5.6).
            ["raw_binary@1", "sheet_geometry@1", "quantity_members@1"],
        ),
    )
    return folder


def flat_epochs(out):
    """A flat body's surface over three epochs, two at rest and one that moves; a plate that is not flat; and members on a
    surface's vertices and on a curve's points.

    The run flat-a, in nm, from 0 to 1.5 s, samples every 1/4 s (t), in the world.

    body-0's surface says it is flat (flat: true): a square of side 2 at z = 0.25, its vertices v0 to v3 at (0, 0), (2, 0),
    (2, 2) and (0, 2). In the epoch e0, from 0 to 0.5 s, its faces are (v0, v1, v2) and (v0, v2, v3), at rest (a static
    array); in e1, from 0.5 to 1 s, the square is described anew across its other diagonal, (v0, v1, v3) and (v1, v2, v3),
    still at rest; in e2, from 1 s on, with the faces of e1, it grows in its own plane, each vertex from its place p at
    1 s to p t at t (z staying 0.25), linear between samples (its track of kind surface). Its stream, body, is cut at
    0.5 s and 1 s, each earlier segment ending in a left-limit sample. On each vertex j, in every epoch, a value of two
    members, m0 ("First") j + t and m1 ("Second") 2j - t, linear.

    plate-0's surface says it is not flat (flat: false): a square tilted across x, its vertices at (4, 0, 0), (6, 0, 0),
    (6, 2, 1) and (4, 2, 1), at two heights, faces (v0, v1, v2) and (v0, v2, v3), at rest throughout (one epoch).

    filament-0 is a curve of three points, p0 to p2 at (i, 4, 0), still, its points counted by their index, on a stream
    of its own (filament, uncut); on each point i a value of two members, m0 i + t and m1 10 + i - t, linear.
    """
    folder, run_id, dt, height = out / "flat-epochs", "flat-a", 0.25, 0.25
    arrays = Arrays(run_id)
    times = [n * dt for n in range(7)]
    linear = {"max_gap_s": dt, "basis": "Invented: a constant rate between samples"}
    two = MEMBERS[:2]
    square = ((0, 0), (2, 0), (2, 2), (0, 2))
    meshes = (("e0", 0.0, 0.5, ((0, 1, 2), (0, 2, 3))), ("e1", 0.5, 1.0, ((0, 1, 3), (1, 2, 3))), ("e2", 1.0, None, ((0, 1, 3), (1, 2, 3))))
    epochs, segments, vertex_entries, moving_entries = [], [], [], []
    for g, (name, start, end, faces) in enumerate(meshes):
        rows = [t for t in times if start <= t and (end is None or t <= end)]
        joins = {
            "face_offsets": arrays.add(f"body-{name}-face-offsets", "uint32", ["face_bound"], [len(faces) + 1], [3 * k for k in range(len(faces) + 1)]),
            "face_vertices": arrays.add(f"body-{name}-face-vertices", "uint32", ["face_vertex"], [3 * len(faces)], [vertex for face in faces for vertex in face]),
        }
        segment = {"segment_id": f"s{g}", "support": {"start_s": rows[0], "end_s": rows[-1], "end_inclusive": end is None}, "time": arrays.add(f"body-time-s{g}", "float64", ["sample"], [len(rows)], rows, times=rows)}
        if end is not None:
            segment["terminal_sample_role"] = "left_limit"
        segments.append(segment)
        if end is not None:  # at rest: a static array
            joins["vertices"] = arrays.add(f"body-{name}-vertices", "float64", ["vertex", "xyz"], [4, 3], [float(v) for x, y in square for v in (x, y, height)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])})
        else:  # moving in its plane, from p at 1 s to p t at t
            moving = arrays.add(f"body-vertices-s{g}", "float64", ["sample", "vertex", "xyz"], [len(rows), 4, 3], [v for t in rows for x, y in square for v in (t * x, t * y, height)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}, times=rows)
            moving_entries.append({"segment_id": f"s{g}", "topology_epoch": name, "arrays": {"vertices": moving}, "interpolation": {"vertices": "linear", "max_gap_s": dt, "basis": "Invented: each vertex moves at a constant velocity in the surface's plane"}})
        values = arrays.add(f"vertex-amount-s{g}", "float64", ["sample", "vertex", "member"], [len(rows), 4, len(two)], [v for t in rows for j in range(4) for v in (j + t, 2.0 * j - t)], times=rows)
        vertex_entries.append({"segment_id": f"s{g}", "topology_epoch": name, "arrays": {"value": values}, "interpolation": {"value": "linear", **linear}})
        epochs.append({"epoch_id": name, "start_s": start, "end_s": end, "vertex_count": 4, "face_count": len(faces), "arrays": joins})
    plate = {
        "face_offsets": arrays.add("plate-e0-face-offsets", "uint32", ["face_bound"], [3], [0, 3, 6]),
        "face_vertices": arrays.add("plate-e0-face-vertices", "uint32", ["face_vertex"], [6], [0, 1, 2, 0, 2, 3]),
        "vertices": arrays.add("plate-e0-vertices", "float64", ["vertex", "xyz"], [4, 3], [4.0, 0.0, 0.0, 6.0, 0.0, 0.0, 6.0, 2.0, 1.0, 4.0, 2.0, 1.0], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}),
    }
    points = ["p0", "p1", "p2"]
    arrays.add("filament-time", "float64", ["sample"], [len(times)], times, times=times)
    arrays.add("filament-points", "float64", ["sample", "point", "xyz"], [len(times), 3, 3], [v for _ in times for i in range(3) for v in (float(i), 4.0, 0.0)], index_maps={"point": points, "xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
    arrays.add("filament-amount", "float64", ["sample", "point", "member"], [len(times), 3, len(two)], [v for t in times for i in range(3) for v in (i + t, 10.0 + i - t)], index_maps={"point": points}, times=times)
    body = {"entity_ids": ["body-0"], "domain_id": "body-0-surface", "stream_id": "body", "origin": INVENTED}
    on_filament = {"entity_ids": ["filament-0"], "stream_id": "filament", "origin": INVENTED}
    tracks = [
        {"track_id": "body-0-vertices", "kind": "surface", "label": "The body's surface where it moves", **body, "segments": moving_entries},
        {"track_id": "vertex-amount", "kind": "quantity", "label": "Two amounts at each vertex", **body, "association": "vertex", "quantity": {"meaning": "An invented amount of each of two members at each vertex", "unit": "amol", "role": "state", "members": two}, "segments": vertex_entries},
        {"track_id": "filament-0-line", "kind": "curve", "label": "The filament", **on_filament, "domain_id": "filament-0-domain", "material": {"coordinate": "index"}, "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": {"points": "filament-points"}, "interpolation": {"points": "hold", "basis": "Invented: the filament does not move"}}]},
        {"track_id": "filament-amount", "kind": "quantity", "label": "Two amounts at each point", **on_filament, "association": "material_point", "curve_track_id": "filament-0-line", "quantity": {"meaning": "An invented amount of each of two members at each point of the filament", "unit": "amol", "role": "state", "members": two}, "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": {"value": "filament-amount"}, "interpolation": {"value": "linear", **linear}}]},
    ]
    entity = lambda name, label, kind: {"id": name, "label": label, "type": f"example.{kind}", "instance_kind": "individual", "lifetime": ALWAYS}  # noqa: E731
    shapes = [
        {"representation_id": "body-0-faces", "entity_id": "body-0", "frame_id": "world", "kind": "surface", "domain_id": "body-0-surface", "origin": INVENTED},
        {"representation_id": "plate-0-faces", "entity_id": "plate-0", "frame_id": "world", "kind": "surface", "domain_id": "plate-0-surface", "origin": SURFACE_SHAPE},
        {"representation_id": "filament-0-drawn", "entity_id": "filament-0", "frame_id": "world", "kind": "polyline", "curve_track_id": "filament-0-line", "origin": INVENTED},
    ]
    capabilities = ["raw_binary@1", "sheet_geometry@1", "surface_quantity@1", "curve_geometry@1", "curve_quantity@1", "quantity_members@1"]
    drawn = {"id": "faces-drawn", "applies_to": {"representations": ["body-0-faces", "plate-0-faces"]}, "says": "Each face is drawn as a flat triangle, both of its sides.", "primitive": "Flat polygons", "tessellation": "None: each face is a triangle"}
    view = view_of(
        run_id,
        0.0,
        1.5,
        capabilities=capabilities,
        detail=invented("A flat square at rest is described anew, then grows in its own plane; a tilted square is not flat; a filament lies still; two members on the square's vertices and on the filament's points.", rendering=[drawn]),
        entities=[entity("body-0", "A body", "body"), entity("plate-0", "A plate", "plate"), entity("filament-0", "A filament", "filament")],
        domains=[
            {"domain_id": "body-0-surface", "kind": "surface", "entity_id": "body-0", "frame_id": "world", "flat": True, "epochs": epochs},
            {"domain_id": "plate-0-surface", "kind": "surface", "entity_id": "plate-0", "frame_id": "world", "flat": False, "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": 4, "face_count": 2, "arrays": plate}]},
            {"domain_id": "filament-0-domain", "kind": "material_curve", "entity_id": "filament-0", "frame_id": "world", "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "point_count": 3}]},
        ],
        shapes=shapes,
        streams=[
            {"stream_id": "body", "label": "The body, every 1/4 s, cut where its surface is described anew", "segments": segments},
            {"stream_id": "filament", "label": "The filament, every 1/4 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.5, "end_inclusive": True}, "time": "filament-time"}]},
        ],
        tracks=tracks,
    )
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-flat-epochs", "title": "Flat over epochs, and members elsewhere (conformance fixture)", "question": "Does a flat surface keep one height as it is described anew and as it moves, is a surface that is not flat left so, and do members keep to a surface's vertices and a curve's points?", "description": "An invented square at rest, described anew and then growing in its plane; an invented tilted square; an invented filament. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented body, plate and filament"}],
            [run_entry(run_id, "a", "Three epochs, a plate, a filament", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def shaft_models(inertia):
    """How each model of the shaft in the fixture comparisons is modelled (revision 2.0, step 8; MODELLED_PARTS.md, "Two runs
    that model one thing at different detail"): an entry of one id, `shaft-model`, in every run, each saying its own
    model, so that two runs of the comparison of the kind models pair them; and an entry the model with inertia alone has,
    `inertia`, which pairs with none. They give no numbers as it ran: the rows of the table change the runs' own."""
    entry = {
        "id": "shaft-model",
        "label": "How the shaft turns",
        "applies_to": {"entities": ["shaft-0"], "tracks": ["angle", "spin" if inertia else "speed"]},
        "says": "The shaft's speed eases to the setting over the drag over one sample." if inertia else "The shaft turns with no inertia: its speed is the setting over the drag at once.",
        "resolved": ["The shaft's angle", "Its speed", *(["Its inertia"] if inertia else [])],
        "eliminated": ["Thermal motion", *([] if inertia else ["The shaft's inertia"])],
        "reads": {"tracks": ["setting"]},
        "sets": {"tracks": ["spin" if inertia else "speed", "angle"]},
        "pieces": [{"id": "example.model.shaft_with_inertia@1" if inertia else "example.model.shaft@1", "role": "model"}],
    }
    if not inertia:
        return [entry]
    eases = {"id": "inertia", "applies_to": {"tracks": ["spin"]}, "says": "Invented: the shaft's inertia makes its speed ease to the setting over one sample.", "resolved": ["The shaft's inertia"]}
    return [entry, eases]


def comparisons(out):
    """The worked example of docs/spatial_replay_v2/COMPARISONS.md: a driven shaft in five runs and a refused pick.

    A drive's setting turns a shaft with no inertia: 8 pN nm until 0.5 s and -4 from then on, the change an exact event,
    so the speed is the setting over the drag, kept every quarter of a second to 1 s. The case as-set (drag 0.25) has two
    repeats, the same numbers twice; drag-doubled has twice the drag; setting-held keeps the setting at 8; drag-quadrupled
    was refused by an invented check and has no run; with-inertia is another model of the same shaft, given the same drag
    and the same schedule, whose speed eases to the new setting over one sample and is called `spin`. By hand, at the
    samples 0, 0.25, 0.5, 0.75 and 1 s: as-set's speed 32, 32, then -16 (masked just before 0.5 s), its angle 0, 8, 16,
    12, 8; drag-doubled half of each; setting-held 32 throughout, its angle 0, 8, 16, 24, 32; with-inertia's spin 32, 32,
    8, -16, -16, unbroken, its angle 0, 8, 13, 12, 8 (the spin's mean over each step).

    Three comparisons: held-against-changed, a control (setting-held is the control of as-set, which differs in the
    parameter setting_held, the change's event and the setting's track); across-drag, a sweep over the drag at three
    points, the third the refused pick alone, aligned at the change; and two-models, as-set and with-inertia, their speeds
    paired. The package opens on the control's two arms: setting-held, and as-set's first repeat.
    """
    dt, change = 0.25, 0.5
    folder, runs = out / "comparisons", []
    held = {"value": "hold", "basis": "Invented: the speed is the setting over the drag, the same from one change of the setting to the next"}
    eased = {"value": "linear", "max_gap_s": dt, "basis": "Invented: the speed eases at a constant rate between two samples"}
    turning = {"value": "phase_linear", "max_gap_s": dt, "basis": "Invented: the angle changes at a constant rate between two samples"}
    # (run id, case, its repeat, label, drag, the setting changes, the model eases, its parameters' model)
    cases = (
        ("as-set-0", "as-set", 0, "As set up, first repeat", 0.25, True, False),
        ("as-set-1", "as-set", 1, "As set up, second repeat", 0.25, True, False),
        ("drag-doubled", "drag-doubled", None, "Twice the drag", 0.5, True, False),
        ("setting-held", "setting-held", None, "The setting never changed", 0.25, False, False),
        ("with-inertia", "with-inertia", None, "Another model: with inertia", 0.25, True, True),
    )
    for run_id, case_id, replicate, label, drag, changes, inertia in cases:
        arrays = Arrays(run_id)
        settings = [8.0 if n * dt < change or not changes else -4.0 for n in range(5)]
        if inertia:
            speeds = [32.0, 32.0, 8.0, -16.0, -16.0]
        else:
            speeds = [setting / drag for setting in settings]
        angles = [0.0]
        for n in range(4):
            angles.append(angles[-1] + (speeds[n] + speeds[n + 1]) / 2 * dt if inertia else angles[-1] + speeds[n] * dt)
        speed_id = "spin" if inertia else "speed"
        steps = [[0, 1, 2], [2, 3, 4]] if changes else [[0, 1, 2, 3, 4]]
        segments, times_of = cut_stream(arrays, "mechanics", steps, dt)
        entries = {"angle": [], speed_id: []}
        maps = {"entity": ["shaft-0"]}
        for g, numbers in enumerate(steps):
            times, final = times_of[g], g == len(steps) - 1
            entries["angle"].append({"segment_id": f"s{g}", "arrays": {"value": arrays.add(f"angle-s{g}", "float64", ["sample", "entity"], [len(numbers), 1], [angles[n] for n in numbers], index_maps=maps, times=times)}, "interpolation": turning})
            # The speed jumps at the change, and its left-limit sample there is masked (stored as 0); a spin that eases
            # does not jump, and holds its value in both rows.
            jumps = changes and not inertia and not final
            values = [speeds[n] for n in numbers[:-1]] + [0.0 if jumps else speeds[numbers[-1]]]
            named = {"value": arrays.add(f"{speed_id}-s{g}", "float64", ["sample", "entity"], [len(numbers), 1], values, index_maps=maps, times=times)}
            if jumps:
                named["validity"] = arrays.add(f"{speed_id}-valid-s{g}", "uint8", ["sample", "entity"], [len(numbers), 1], [1] * (len(numbers) - 1) + [0], index_maps=maps, times=times)
            entries[speed_id].append({"segment_id": f"s{g}", "arrays": named, "interpolation": eased if inertia else held})
        control_times = [0.0, change, 1.0]
        arrays.add("control-time", "float64", ["sample"], [3], control_times, times=control_times)
        arrays.add("setting-values", "float64", ["sample", "entity"], [3, 1], [settings[0], settings[2], settings[4]], index_maps=maps, times=control_times)
        frames, entities, shapes = shaft_on_body("angle")
        events = []
        if changes:
            broken = [{"track_id": "angle", "continuous": True}, {"track_id": speed_id, "continuous": inertia}, {"track_id": "setting", "continuous": False}]
            events = [{"event_id": "setting-changed", "kind": "example.setting_changed", "label": "The setting changes", "timing": {"kind": "exact", "time_s": change, "sequence": 0}, "entity_ids": ["shaft-0"], "origin": SET, "state_change": {"control": "setting", "from": 8.0, "to": -4.0}, "continuity": broken}]
        view = view_of(
            run_id,
            0.0,
            1.0,
            capabilities=["raw_binary@1", "phase_attachment@1", "entity_quantity@1", *(["events@1"] if events else [])],
            detail=invented("The speed is the setting over the drag, or eases to it over one sample in the model with inertia; the angle follows from it.", physical=shaft_models(inertia)),
            frames=frames,
            entities=entities,
            shapes=shapes,
            relationships=[{"kind": "part_of", "from": "shaft-0", "to": "body-0", "intervals": [{"start_s": 0.0, "end_s": None}]}],
            streams=[
                {"stream_id": "mechanics", "label": "Mechanics, every quarter of a second", "segments": segments},
                {"stream_id": "control", "label": "The drive's setting", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "control-time"}]},
            ],
            tracks=[
                phase_track("angle", "mechanics", entries["angle"]),
                quantity_track(speed_id, "mechanics", "Angular speed", "The shaft's angular speed about its axis", "rad/s", "rate", entries[speed_id]),
                quantity_track("setting", "control", "The drive's setting", "The setting of the drive that turns the shaft", "pN nm", "state", [{"segment_id": "s0", "arrays": {"value": "setting-values"}, "interpolation": {"value": "hold"}}], origin=SET),
            ],
            events=events,
        )
        write_run(folder, run_id, view, arrays)
        model = "with inertia" if inertia else "no inertia"
        runs.append(run_entry(run_id, case_id, label, {"drag": drag, "model": model, "setting_held": not changes}, replicate=replicate))
    # A pick an invented check refused: the sweep's third point, which has no run.
    refused = {"run_id": "drag-quadrupled", "case_id": "drag-quadrupled", "file": "refused/drag-quadrupled.json", "parameters": {"drag": 1.0, "model": "no inertia", "setting_held": False}}
    write_json(folder / refused["file"], {"run_id": "drag-quadrupled", "status": "refused", "reason": "An invented check refused this pick: four times the drag is past the range it allows."})
    stated = [
        {"comparison_id": "held-against-changed", "kind": "control", "label": "The setting held, and the setting changed", "says": "The same shaft and the same drag. In one case the drive's setting is changed half way through.", "cases": ["setting-held", "as-set"], "control": "setting-held", "same_world": True, "changes": [{"case_id": "as-set", "says": "At 0.5 s the drive's setting goes from 8 to -4 pN nm.", "parameter_id": "setting_held", "event_ids": ["setting-changed"], "track_ids": ["setting"]}]},
        {"comparison_id": "across-drag", "kind": "sweep", "label": "Across the drag", "says": "The same schedule at three values of the drag.", "cases": ["as-set", "drag-doubled", "drag-quadrupled"], "parameter_ids": ["drag"], "aligned_at": {"event_kind": "example.setting_changed", "n": 0}},
        {"comparison_id": "two-models", "kind": "models", "label": "With no inertia, and with inertia", "says": "Two models of one shaft.", "cases": ["as-set", "with-inertia"], "same": "The same drag and the same schedule of the drive's setting.", "pairs": {"tracks": [{"as-set": "speed", "with-inertia": "spin"}]}},
    ]
    # How it is best first shown (revision 2.0, step 7): the two models just before the setting changes, its time held
    # against as-set's first repeat. The speed is as-set's alone (with-inertia calls it spin), so its chart and its colour
    # are wrong against one of the two runs: no breach, and the reader says so for that run. Three of the four additions to
    # an opening (approved 10 December 2026) are wrong against its runs too: the speed as an exchange (as-set's is a
    # quantity, and with-inertia has none); the trails of the body, whose place no run records; and the card of a part no
    # run declares. It shows no field (its runs give none: the view shows the first field a run shown gives), and a field
    # wrong against a run is planted in the tests.
    hints = hinted(folder, {
        "says": "Opens on the two models just before the setting changes: the speed with no inertia, and the turns a second of the shaft.",
        "opening": {"comparison_id": "two-models", "time_s": 0.5, "side": "before", "camera_preset_id": "side", "centre_on": "shaft-0", "colour_by": {"track_id": "speed"}, "exchange": {"track_id": "speed"}, "trails_of": "body-0", "select": "shaft-9"},
        "charts": [
            {"chart_id": "speed", "label": "The speed with no inertia", "series": [{"track_id": "speed"}]},
            {"chart_id": "turns", "series": [{"track_id": "angle", "worked": "turns"}]},
        ],
        "camera_presets": [{"preset_id": "side", "label": "From the side", "frame_id": "world", "position": [40.0, 0.0, 6.0], "target": [0.0, 0.0, 6.0], "up": [0.0, 0.0, 1.0]}],
    })
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-comparisons", "title": "Comparisons (conformance fixture)", "question": "Does a package say how its runs relate: a control, a sweep with a refused point, repeats of one case, and two models?", "description": "An invented shaft driven by a setting, in five runs and one refused pick, with three comparisons stated. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented shaft on an invented body"}],
            runs,
            ["raw_binary@1", "phase_attachment@1", "entity_quantity@1"],
            refused=[refused],
            comparisons=stated,
            presentation=hints,
        ),
    )
    return folder


STATED = {"kind": "prescribed", "provider_ref": "fixture", "says": "Invented numbers, written as a stated setting would be."}


def field_rule(out):
    """A medium whose level is given by a rule, and three bodies that move in it (docs/spatial_replay_v2/FIELDS.md).

    Two runs of three bodies that move in straight lines, sampled every 1/8 s from 0 to 1 s, in the world, in nm: body-0 at
    (-32 + 64 t, 8, 0), body-1 at (16, -40 + 80 t, 4), body-2 at (48 + 64 t, 0, -8). In the run `rising` the medium's
    level (its unit "1") is a gradient until 0.5 s, 2 at the origin and rising 1/32 a nm along x, inside the box from
    (-64, -64, -16) to (64, 64, 16); from 0.5 s on it is a step through the origin with the normal (0.6, -0.8, 0): 3 on the
    normal's side and on the plane, 1 on the other, everywhere. In the run `level` it is 2 everywhere, the whole run.

    Each body records the level at its place as `level-met`, sampled_from the field: the rule's own value there, as the
    name table's field_value gives it. By hand, in `rising`: body-0 meets 1 + 2 t until 0.5 s, then 1 at 0.5 and 0.625 s
    and 3 from 0.75 s, once it has crossed the plane; body-1 meets 2.5, then 3 at 0.5 and 0.625 s and 1 from 0.75 s;
    body-2 meets 3.5, 3.75, and 4 at 0.25 s, on the box's face at x = 64 (a box holds its faces), then leaves the box, so
    the rule has no value at its place at 0.375 s or just before 0.5 s, and those two samples are masked; from 0.5 s it
    meets 3. At 0.5 s the run keeps both rows, the gradient's value just before the change and the step's after it, and an
    exact event says that the medium changed. In `level` every body meets 2 throughout.

    One comparison, a control: `level` is the control of `rising`, whose change is the gradient's rise (the parameter
    `rise`: 1/32 against 0), with the event and the track of the level met.
    """
    folder, dt, change = out / "field-rule", 0.125, 0.5
    bodies = ["body-0", "body-1", "body-2"]
    place = {"body-0": lambda t: [-32.0 + 64.0 * t, 8.0, 0.0], "body-1": lambda t: [16.0, -40.0 + 80.0 * t, 4.0], "body-2": lambda t: [48.0 + 64.0 * t, 0.0, -8.0]}
    quantity = {"meaning": "The level of the medium", "unit": "1", "role": "state"}
    gradient = {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0], "gradient": [0.03125, 0.0, 0.0], "region": {"kind": "box", "low": [-64.0, -64.0, -16.0], "high": [64.0, 64.0, 16.0]}, "origin": STATED}
    step = {"form": "step", "below": 1.0, "above": 3.0, "at": [0.0, 0.0, 0.0], "normal": [0.6, -0.8, 0.0], "region": {"kind": "everywhere"}, "origin": STATED}
    uniform = {"form": "uniform", "value": 2.0, "region": {"kind": "everywhere"}, "origin": STATED}
    epochs = {
        "rising": [{"epoch_id": "gradient", "start_s": 0.0, "end_s": change, "rule": gradient}, {"epoch_id": "step", "start_s": change, "end_s": None, "rule": step}],
        "level": [{"epoch_id": "level", "start_s": 0.0, "end_s": None, "rule": uniform}],
    }
    maps, runs = {"entity": bodies}, []
    entities = [{"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": ALWAYS}]
    entities += [{"id": body, "label": f"Body {k}", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS} for k, body in enumerate(bodies)]
    moving = {"value": "linear", "max_gap_s": dt, "basis": "Invented: each body moves at a constant velocity"}
    for run_id, rise in (("rising", 0.03125), ("level", 0.0)):
        arrays, field = Arrays(run_id), {"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world", "quantity": quantity, "epochs": epochs[run_id]}
        changes = run_id == "rising"
        steps = [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]] if changes else [list(range(9))]
        segments, times_of = cut_stream(arrays, "bodies", steps, dt)
        places, met = [], []
        for g, times in enumerate(times_of):
            # The last row of a segment that ends at the change is the state just before it: the field's limit from the left.
            sides = ["before" if changes and g == 0 and k == len(times) - 1 else "at" for k in range(len(times))]
            found = [[C.field_value(field, place[body](t), t, side) for body in bodies] for t, side in zip(times, sides)]
            values = [item["value"] if item["status"] == "stated" else 0.0 for row in found for item in row]
            valid = [1 if item["status"] == "stated" else 0 for row in found for item in row]
            position = arrays.add(f"places-s{g}", "float64", ["sample", "entity", "xyz"], [len(times), len(bodies), 3], [v for t in times for body in bodies for v in place[body](t)], index_maps={**maps, "xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
            places.append({"segment_id": f"s{g}", "arrays": {"value": position}, "interpolation": moving})
            named = {"value": arrays.add(f"level-met-s{g}", "float64", ["sample", "entity"], [len(times), len(bodies)], values, index_maps=maps, times=times)}
            if not all(valid):
                named["validity"] = arrays.add(f"level-met-valid-s{g}", "uint8", ["sample", "entity"], [len(times), len(bodies)], valid, index_maps=maps, times=times)
            # Along a straight path through a gradient, or a level that is the same everywhere, the level met changes at a
            # constant rate between samples; across a step it jumps where a body crosses the plane, and is read at the samples.
            policy = {"value": "sample_only"} if changes and g == 1 else {"value": "linear", "max_gap_s": dt, "basis": "Invented: along a straight path through a gradient, or a level medium, the level met changes at a constant rate"}
            met.append({"segment_id": f"s{g}", "arrays": named, "interpolation": policy})
        events = []
        if changes:
            events = [{"event_id": "medium-changed", "kind": "example.medium_changed", "label": "The medium's level changes from a gradient to a step", "timing": {"kind": "exact", "time_s": change, "sequence": 0}, "entity_ids": ["medium"], "origin": STATED, "continuity": [{"track_id": "level-met", "continuous": False}, {"track_id": "places", "continuous": True}]}]
        capabilities = ["raw_binary@1", "position@1", "entity_quantity@1", C.FIELD_RULE_CAPABILITY, *(["events@1"] if events else [])]
        view = view_of(
            run_id,
            0.0,
            1.0,
            capabilities=capabilities,
            detail=invented("The bodies move in straight lines, the medium's level is a stated rule, and the level each body met is the rule's own value at its place."),
            entities=entities,
            shapes=[{"representation_id": f"{body}-mark", "entity_id": body, "frame_id": "world", "kind": "marker", "position_track_id": "places", "origin": DRAWN} for body in bodies],
            fields=[field],
            streams=[{"stream_id": "bodies", "label": "The bodies, every 1/8 s", "segments": segments}],
            tracks=[
                {"track_id": "places", "kind": "position", "label": "Where the bodies are", "entity_ids": bodies, "frame_id": "world", "stream_id": "bodies", "segments": places, "origin": INVENTED},
                {"track_id": "level-met", "kind": "quantity", "label": "The level each body met", "entity_ids": bodies, "stream_id": "bodies", "quantity": {"meaning": "The level of the medium at the body's place", "unit": "1", "role": "state", "sampled_from": {"field_id": "level"}}, "segments": met, "origin": INVENTED},
            ],
            events=events,
        )
        write_run(folder, run_id, view, arrays)
        runs.append(run_entry(run_id, run_id, "A level that rises along x, then steps" if changes else "A level medium", {"rise": rise}))
    comparison = {"comparison_id": "rising-against-level", "kind": "control", "label": "A rising level, and a level one", "says": "The same bodies on the same paths. In one case the medium's level rises along x, then steps across a plane at 0.5 s.", "cases": ["level", "rising"], "control": "level", "same_world": True, "changes": [{"case_id": "rising", "says": "The level rises along x by 1/32 a nm until 0.5 s, then steps from 1 to 3 across a plane.", "parameter_id": "rise", "event_ids": ["medium-changed"], "track_ids": ["level-met"]}]}
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-field-rule", "title": "A field given by a rule (conformance fixture)", "question": "Does a package state the level of a medium by a rule, and the level each body met at its place?", "description": "Three invented bodies move through an invented medium whose level a rule states, in two runs: a level that rises along x and then steps, and a level one. Nothing here is a result."},
            [{"id": "subject-0", "label": "Invented bodies in an invented medium"}],
            runs,
            ["raw_binary@1", "position@1", "entity_quantity@1", C.FIELD_RULE_CAPABILITY],
            comparisons=[comparison],
        ),
    )
    return folder


def grid_samples(shape, times, rule, typecode):
    """The values of a field on a grid at each saved time, flat over [time, z, y, x(, member)], by `rule(i, j, k, t)` (a
    number, or a list of a number for each member), stored as `typecode` stores them."""
    nx, ny, nz = shape
    return list(array(typecode, [v for t in times for k in range(nz) for j in range(ny) for i in range(nx) for v in (lambda got: got if isinstance(got, list) else [got])(rule(i, j, k, t))]))


def grid_met(field, grid, values, valid, present, times, policy, place, t, side="at"):
    """The value of a field at a body's place and time, as the reader gives it (src/spatial/grid_reader.js): the grid's own
    value at a saved time (the name table's grid_value), or the blend of the two saved times about it by the track's
    linear policy, lerp(s0, s1, u) with u = (t - t0) / (t1 - t0); before the first epoch given on a grid, the rule's
    (field_value). Returns the value, or None where there is none. `values` and `valid` are flat over [time, cells]."""
    epoch = C.epoch_at(field["epochs"], t, side)
    if "rule" in epoch:
        found = C.field_value(field, place, t, side)
        return found["value"] if found["status"] == "stated" else None
    count = math.prod(grid["shape"])

    def at(row):
        got, _ = C.grid_value(grid, values[row * count : (row + 1) * count], None if valid is None else valid[row * count : (row + 1) * count], present, place)
        return got

    if t in times:
        return at(times.index(t))
    later = next(n for n, time in enumerate(times) if time > t)
    t0, t1 = times[later - 1], times[later]
    if policy["value"] != "linear" or t1 - t0 > policy["max_gap_s"]:
        return None
    s0, s1 = at(later - 1), at(later)
    return None if s0 is None or s1 is None else C.lerp(s0, s1, (t - t0) / (t1 - t0))


def field_grid(out, size=None, saved=3):
    """A medium whose levels are given on grids, and bodies that move in it (docs/spatial_replay_v2/FIELDS.md, "An epoch
    given on a grid"). All numbers are invented; lengths in nm, times in s.

    The run `solved`, from 0 to 1 s. Two fields of the medium, both saved every 1/4 s on the stream `medium-steps` (five
    saved times), slower than the bodies, which are saved every 1/8 s:
      * `solved-level`: a level on a grid of 10 by 7 by 5 cells (x, y, z), its low corner (-50, -35, -25), cells of 10
        nm, 32-bit values. Cell (i, j, k) at the saved time t holds 1 + 0.1 i + 0.01 j + 0.001 k + 0.25 t, rounded to 32
        bits. The medium is not where i >= 8 and j >= 5 (the grid's present mask is 0 there), and cell (5, 3, 2) is
        missing at 0.5 s (its mask is 0). Its samples blend linearly in time within 1/4 s. Packed with bricks of 4 cells
        along each axis (pack_replay.py --brick 4), every axis ends in a partial brick: x in 4, 4 and 2, y in 4 and 3,
        z in 4 and 1; its levels are of factors 2 (5 by 4 by 3 cells) and 4 (3 by 2 by 2).
      * `node-level`: two members, m0 and m1, at the nodes of a grid of 5 by 4 by 3 nodes from (-40, -30, -20), 20 nm
        apart, linear between nodes, 64-bit values: node (i, j, k) at t holds m0 = i j + k + 4 t and m1 = 100 + i - j +
        2 k t. Held from one saved time to the next.
    Three bodies move in straight lines: body-0 at (-45 + 90 t, 2, 3), which meets the missing cell at 0.5 s; body-1 at
    (20 + 25 t, 10 + 20 t, -10), which goes where the medium is not; body-2 at (50 - 40 t, -35 + 10 t, -25 + 5 t), which
    starts on the grid's high face along x (a grid is closed there). Each records `level-met`, sampled_from
    `solved-level`: the grid's own value at its place, at the field's saved times and blended between them at the times
    between, masked where there is none.

    The run `switching`, from 0 to 1 s: the field `level` is a rule until 0.5 s, 2 everywhere, and from 0.5 s a grid of
    4 by 3 by 2 cells from (-20, -15, -10), cells of 10 nm, 64-bit values, cell (i, j, k) at t holding 2 + 0.5 i + 0.25
    j - 0.125 k + (t - 0.5), saved at 0.5, 0.75 and 1 s. body-0 at (-15 + 20 t, -5, -5) records the rule's value until
    0.5 s and the grid's from then on.

    `size` (the maker's --grid option, never committed) writes the run `solved` alone, its level on a grid of size by
    size by size cells, saved at `saved` times (3 unless said), for measuring: its samples blend within the largest gap
    between its saved times, and one body with a shape, body-0 at (-4 nx + 8 nx t, 0, 0) through the grid's middle along
    x, records the level it met, so that a viewer offers the field.
    """
    size = [size] * 3 if isinstance(size, int) else size  # the cells along x, y and z
    folder = out / ("field-grid" if size is None else f"field-grid-{'x'.join(map(str, size))}")
    dt, slow = 0.125, 0.25
    medium = {"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": ALWAYS}
    linear ={"value": "linear", "max_gap_s": slow, "basis": "Invented: each cell's level changes at a constant rate between saved times"}
    level_q = {"meaning": "The level of the first substance in the medium, the mean over each cell", "unit": "uM", "role": "state"}
    runs = []

    def bodies_run(arrays, place, field, grid, values, valid, present, times, policy, steps):
        """The bodies' places and the level each met, on the stream `bodies` (every 1/8 s)."""
        segments, times_of = cut_stream(arrays, "bodies", [steps], dt)
        b_times = times_of[0]
        found = [grid_met(field, grid, values, valid, present, times, policy, place[body](t), t) for t in b_times for body in place]
        names = list(place)
        position = arrays.add("places-s0", "float64", ["sample", "entity", "xyz"], [len(b_times), len(names), 3], [v for t in b_times for body in names for v in place[body](t)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}, times=b_times)
        named = {"value": arrays.add("level-met-s0", "float64", ["sample", "entity"], [len(b_times), len(names)], [0.0 if v is None else v for v in found], times=b_times)}
        if any(v is None for v in found):
            named["validity"] = arrays.add("level-met-valid-s0", "uint8", ["sample", "entity"], [len(b_times), len(names)], [0 if v is None else 1 for v in found], times=b_times)
        moving = {"value": "linear", "max_gap_s": dt, "basis": "Invented: each body moves at a constant velocity"}
        tracks = [
            {"track_id": "places", "kind": "position", "label": "Where the bodies are", "entity_ids": names, "frame_id": "world", "stream_id": "bodies", "segments": [{"segment_id": "s0", "arrays": {"value": position}, "interpolation": moving}], "origin": INVENTED},
            {"track_id": "level-met", "kind": "quantity", "label": "The level each body met", "entity_ids": names, "stream_id": "bodies", "quantity": {"meaning": "The level of the medium at the body's place", "unit": "uM", "role": "state", "sampled_from": {"field_id": field["field_id"]}}, "segments": [{"segment_id": "s0", "arrays": named, "interpolation": {"value": "sample_only"}}], "origin": INVENTED},
        ]
        shapes = [{"representation_id": f"{body}-mark", "entity_id": body, "frame_id": "world", "kind": "marker", "position_track_id": "places", "origin": DRAWN} for body in names]
        entities = [{"id": body, "label": f"Body {k}", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS} for k, body in enumerate(names)]
        return segments, tracks, shapes, entities

    # ---- solved: a level on a grid of cells with a present mask, and two members at nodes
    run_id, arrays = "solved", Arrays("solved")
    shape = list(size) if size else [10, 7, 5]
    times = [n * (1.0 / (saved - 1) if size else slow) for n in range(saved if size else 5)]
    nx, ny, nz = shape
    count = nx * ny * nz
    present = [0 if i >= nx * 8 // 10 and j >= ny * 5 // 7 else 1 for k in range(nz) for j in range(ny) for i in range(nx)]
    values = grid_samples(shape, times, lambda i, j, k, t: 1 + 0.1 * i + 0.01 * j + 0.001 * k + 0.25 * t, "f")
    valid = None
    if size is None:
        valid = [0 if (row, (2 * ny + 3) * nx + 5) == (2, k) else 1 for row in range(len(times)) for k in range(count)]
    segments, times_of = cut_stream(arrays, "medium-steps", [list(range(len(times)))], times[1] if size else slow)
    grid = {"shape": shape, "low": [-5.0 * nx, -5.0 * ny, -5.0 * nz], "spacing": [10.0, 10.0, 10.0], "values_at": "cell", "arrays": {"present": arrays.add("solved-level-present", "uint8", list(C.GRID_AXES), [nz, ny, nx], present)}}
    solved = {"field_id": "solved-level", "label": "The level that is solved", "entity_id": "medium", "frame_id": "world", "quantity": level_q, "epochs": [{"epoch_id": "g0", "start_s": 0.0, "end_s": None, "grid": grid}]}
    # The largest gap its samples blend within: 1/4 s as saved, and for measuring the largest between its saved times.
    linear = {**linear, "max_gap_s": max(b - a for a, b in zip(times, times[1:]))} if size else linear
    named = {"value": arrays.add("solved-level-s0", "float32", ["sample", *C.GRID_AXES], [len(times), nz, ny, nx], values, times=times)}
    if valid is not None:
        named["validity"] = arrays.add("solved-level-valid-s0", "uint8", ["sample", *C.GRID_AXES], [len(times), nz, ny, nx], valid, times=times)
    field_tracks = [{"track_id": "solved-level-samples", "kind": "field", "label": "The solved level, saved", "field_id": "solved-level", "entity_ids": ["medium"], "stream_id": "medium-steps", "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": named, "interpolation": linear}], "origin": INVENTED}]
    fields = [solved]
    if size is None:
        node_shape, members = [5, 4, 3], [{"member_id": "m0", "label": "First"}, {"member_id": "m1", "label": "Second"}]
        node_grid = {"shape": node_shape, "low": [-40.0, -30.0, -20.0], "spacing": [20.0, 20.0, 20.0], "values_at": "node", "between": "linear", "basis": "Invented: the level changes at a constant rate between nodes"}
        nodes = grid_samples(node_shape, times, lambda i, j, k, t: [float(i * j + k) + 4.0 * t, 100.0 + i - j + 2.0 * k * t], "d")
        fields.append({"field_id": "node-level", "label": "Two levels at the nodes", "entity_id": "medium", "frame_id": "world", "quantity": {"meaning": "The levels of two substances in the medium, at each node", "unit": "uM", "role": "state", "members": members}, "epochs": [{"epoch_id": "n0", "start_s": 0.0, "end_s": None, "grid": node_grid}]})
        node_values = arrays.add("node-level-s0", "float64", ["sample", *C.GRID_AXES, "member"], [len(times), node_shape[2], node_shape[1], node_shape[0], 2], nodes, times=times)
        held = {"value": "hold", "basis": "Invented: each node's levels are held from one saved time to the next"}
        field_tracks.append({"track_id": "node-level-samples", "kind": "field", "label": "Two levels at the nodes, saved", "field_id": "node-level", "entity_ids": ["medium"], "stream_id": "medium-steps", "segments": [{"segment_id": "s0", "topology_epoch": "n0", "arrays": {"value": node_values}, "interpolation": held}], "origin": INVENTED})
    streams = [{"stream_id": "medium-steps", "label": "The medium, every 1/4 s", "segments": segments}]
    tracks, shapes, entities = list(field_tracks), [], [medium]
    if size is None:
        place = {"body-0": lambda t: [-45.0 + 90.0 * t, 2.0, 3.0], "body-1": lambda t: [20.0 + 25.0 * t, 10.0 + 20.0 * t, -10.0], "body-2": lambda t: [50.0 - 40.0 * t, -35.0 + 10.0 * t, -25.0 + 5.0 * t]}
    else:
        place = {"body-0": lambda t: [-4.0 * nx + 8.0 * nx * t, 0.0, 0.0]}
    b_segments, b_tracks, shapes, b_entities = bodies_run(arrays, place, solved, grid, values, valid, present, times, linear, list(range(9)))
    streams.append({"stream_id": "bodies", "label": "The bodies, every 1/8 s", "segments": b_segments})
    tracks += b_tracks
    entities += b_entities
    capabilities = ["raw_binary@1", C.FIELD_GRID_CAPABILITY, "position@1", "entity_quantity@1"]
    view = view_of(run_id, 0.0, 1.0, capabilities=capabilities, detail=invented("Each cell's level, and each node's, follows the rule given in words; the level each body met is the grid's own value at its place."), entities=entities, shapes=shapes, fields=fields, streams=streams, tracks=tracks)
    write_run(folder, run_id, view, arrays)
    runs.append(run_entry(run_id, run_id, "A level solved on a grid of cells, and two at nodes", {}))
    shared = ["raw_binary@1", C.FIELD_GRID_CAPABILITY]
    if size is None:
        # ---- switching: a rule until 0.5 s, then a grid
        run_id, arrays = "switching", Arrays("switching")
        g_shape, g_times = [4, 3, 2], [0.5, 0.75, 1.0]
        g_values = grid_samples(g_shape, g_times, lambda i, j, k, t: 2.0 + 0.5 * i + 0.25 * j - 0.125 * k + (t - 0.5), "d")
        g_grid = {"shape": g_shape, "low": [-20.0, -15.0, -10.0], "spacing": [10.0, 10.0, 10.0], "values_at": "cell"}
        level = {"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world", "quantity": level_q, "epochs": [{"epoch_id": "r0", "start_s": 0.0, "end_s": 0.5, "rule": {"form": "uniform", "value": 2.0, "region": {"kind": "everywhere"}, "origin": STATED}}, {"epoch_id": "g0", "start_s": 0.5, "end_s": None, "grid": g_grid}]}
        g_segments, _ = cut_stream(arrays, "medium-steps", [[2, 3, 4]], slow)
        g_named = {"value": arrays.add("level-s0", "float64", ["sample", *C.GRID_AXES], [3, 2, 3, 4], g_values, times=g_times)}
        place = {"body-0": lambda t: [-15.0 + 20.0 * t, -5.0, -5.0]}
        b_segments, b_tracks, shapes, b_entities = bodies_run(arrays, place, level, g_grid, g_values, None, None, g_times, linear, list(range(9)))
        tracks = [{"track_id": "level-samples", "kind": "field", "label": "The level, saved once it is solved", "field_id": "level", "entity_ids": ["medium"], "stream_id": "medium-steps", "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": g_named, "interpolation": linear}], "origin": INVENTED}, *b_tracks]
        view = view_of(run_id, 0.0, 1.0, capabilities=["raw_binary@1", "position@1", "entity_quantity@1", C.FIELD_RULE_CAPABILITY, C.FIELD_GRID_CAPABILITY], detail=invented("The medium's level is a stated rule until 0.5 s, then solved on a grid; the level the body met is the rule's, then the grid's own value at its place."), entities=[medium, *b_entities], shapes=shapes, fields=[level], streams=[{"stream_id": "medium-steps", "label": "The medium once it is solved, every 1/4 s", "segments": g_segments}, {"stream_id": "bodies", "label": "The body, every 1/8 s", "segments": b_segments}], tracks=tracks)
        write_run(folder, run_id, view, arrays)
        runs.append(run_entry(run_id, run_id, "A level given by a rule, then solved on a grid", {}))
        shared += ["position@1", "entity_quantity@1"]
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-field-grid", "title": "A field given on a grid (conformance fixture)", "question": "Does a package save a medium's level on a grid of cells and of nodes, with where the medium is, and the level each body met at its place?", "description": "Invented bodies move through an invented medium whose levels are saved on grids."},
            [{"id": "subject-0", "label": "Invented bodies in an invented medium"}],
            runs,
            shared,
        ),
    )
    return folder


def block_of(place, grid, at_cells=True):
    """The numbers i + nx (j + ny k) of the 2 by 2 by 2 cells whose centres (or nodes) are nearest a place on a grid, in C
    order (x fastest): an invented stencil, as a producer of an exchange might meet the cells about a body."""
    low = []
    for axis in range(3):
        where = (place[axis] - grid["low"][axis]) / grid["spacing"][axis] - (0.5 if at_cells else 0.0)
        low.append(min(max(math.floor(where), 0), grid["shape"][axis] - 2))
    nx, ny = grid["shape"][0], grid["shape"][1]
    return [low[0] + di + nx * (low[1] + dj + ny * (low[2] + dk)) for dk in (0, 1) for dj in (0, 1) for di in (0, 1)]


def cell_at(place, grid):
    """The number of the cell of a grid that holds a place (its high face closed)."""
    found = []
    for axis in range(3):
        where = math.floor((place[axis] - grid["low"][axis]) / grid["spacing"][axis])
        found.append(min(max(where, 0), grid["shape"][axis] - 1))
    return found[0] + grid["shape"][0] * (found[1] + grid["shape"][1] * found[2])


def exchange_rows(times, bodies, slots, met, alive, unused, per=1):
    """The arrays of an exchange over [row, body, slot(, member)]: `met(body, t0, t1)` gives the [(cell, amount or a list
    of an amount for each member)] a body met in (t0, t1], the cells in the order first met; a row whose body does not
    live (alive(body, t) false) or the segment's first row is masked (0), its slots naming `unused(body)` with the amount
    0; a slot not used names `unused(body)` with the amount 0. Returns (cells, amounts, mask), flat."""
    cells, amounts, mask = [], [], []
    for row, t in enumerate(times):
        for body in bodies:
            given = row > 0 and alive(body, t)
            pairs = met(body, times[row - 1], t) if given else []
            if len(pairs) > slots:
                raise ValueError(f"{body} meets {len(pairs)} cells in a row, more than its {slots} slots")
            mask.append(1 if given else 0)
            for slot in range(slots):
                cell, amount = pairs[slot] if slot < len(pairs) else (unused(body), [0.0] * per if per > 1 else 0.0)
                cells.append(cell)
                amounts.extend(amount if per > 1 else [amount])
    return cells, amounts, mask


def field_exchange(out, bodies=None):
    """An exchange between bodies and a field given on a grid (docs/spatial_replay_v2/FIELDS.md, "An exchange between
    bodies and a field"). All numbers are invented, the amounts too: nothing takes them out of the fields' values or puts
    them in. Lengths in nm, times in s, amounts in amol.

    The run `taken`, from 0 to 1 s, holds the medium of the fixture field-grid's run `solved`: `level`, a grid of 10 by 7
    by 5 cells from (-50, -35, -25), cells of 10 nm, 32-bit values 1 + 0.1 i + 0.01 j + 0.001 k + 0.25 t saved every
    1/4 s, the medium not where i >= 8 and j >= 5 (its present mask); and `two-levels`, two members m0 and m1 at the
    nodes of a grid of 5 by 4 by 3 from (-40, -30, -20), 20 nm apart, 64-bit values held from one saved time to the next.
    The exchanges are saved every 1/8 s on the stream `bodies`, nine rows. A row says what moved since the row saved
    before; the first row covers no time and is masked. A body's block is the 2 by 2 by 2 cells (or nodes) nearest it.
      * `level-exchange`, positive from_field, 12 slots, of seven bodies:
        - body-0 at (-45 + 90 t, 2, 3) takes 0.125 amol from each cell of its block every 1/32 s: a row names every cell
          of the four blocks it met since the row before, more than one block's eight, each with its sum;
        - body-1 at (15 + 5 t, 15 + 5 t, -10) gives 0.25 amol to each cell of its block each row (an amount of -0.25):
          the cells (6..7, 4..5, 1..2), beside the region the present mask leaves out; its slots not used name the cell
          (8, 5, 1), where the medium is not, with the amount 0. body-0 and body-1 both name the cell (6, 4, 2), 186, in
          the rows at 0.625 and 0.75 s, one taking and one giving: two bodies on one cell in one row, each its own share;
        - body-2 at (-20, -10, 0) takes 0.5 and 0.25 amol from the cell it is in, in two slots, and 0.125 from the cell
          below it, each row: three slots used of twelve, the rest naming cell 0 with the amount 0;
        - body-3 at (-20, 10, 0), born at 0.375 s, and body-4 at (20, -10, 0), retired at 0.625 s, as body-2, masked
          where they do not live (body-3 at 0.375 s too: that row covers time before its birth);
        - pair-front at (0, 0, -10) and pair-back at (10, 0, -10), the two parts of the body `pair` (part_of), each take
          0.25 amol from the cell it is in each row: a body that exchanges at two places of its own is two entities.
      * `two-levels-exchange`, positive to_field, 8 slots, of body-0 with the nodes of `two-levels`: 0.25 amol of m0 and
        0.5 of m1 to each node of its block each row (a field that lists members: the amount's last axis is its members).
    The run `crowd`, from 0 to 1 s: a population `swarm` of the entity all-swarm, its epochs q0 to 0.5 s (members 0, 1
    and 2) and q1 from then on (0, 2 and 3), member 1 retired and member 3 born at 0.5 s; `crowd-level`, a grid of 4 by
    3 by 2 cells from (-20, -15, -10), cells of 10 nm, 64-bit values 2 + 0.5 i + t saved at 0, 0.5 and 1 s; and
    `swarm-exchange`, positive from_field, 2 slots, on the stream `swarm-steps` every 1/8 s cut at 0.5 s: member n at
    (-15 + 10 (n mod 4), -10 + 10 (n mod 3), -5) takes 0.1 (n + 1) amol from the cell it is in each row, an entry for each
    epoch of the population (population_epoch) in the grid epoch g0; and `swarm-poses`, a pose of each member alive, at
    its place moved t along x, not turned.

    `bodies` (the maker's --bodies option, never committed) writes the run `taken` alone, its `level-exchange` of that
    many bodies of 8 slots each on a grid of 64 cells along each axis, for measuring.
    """
    folder = out / ("field-exchange" if bodies is None else f"field-exchange-{bodies}")
    dt, slow = 0.125, 0.25
    medium = {"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": ALWAYS}
    level_q = {"meaning": "The level of the first substance in the medium, the mean over each cell", "unit": "uM", "role": "state"}
    linear = {"value": "linear", "max_gap_s": slow, "basis": "Invented: each cell's level changes at a constant rate between saved times"}
    once = {"cell": "sample_only", "amount": "sample_only"}
    runs, shared = [], ["raw_binary@1", C.FIELD_GRID_CAPABILITY, C.FIELD_EXCHANGE_CAPABILITY]

    # ---- taken: the medium of field-grid's run solved, and bodies that take from it and give to it
    run_id, arrays = "taken", Arrays("taken")
    shape = [64, 64, 64] if bodies else [10, 7, 5]
    nx, ny, nz = shape
    times = [n * slow for n in range(5)]
    present = [0 if i >= nx * 8 // 10 and j >= ny * 5 // 7 else 1 for k in range(nz) for j in range(ny) for i in range(nx)]
    grid = {"shape": shape, "low": [-5.0 * nx, -5.0 * ny, -5.0 * nz], "spacing": [10.0, 10.0, 10.0], "values_at": "cell", "arrays": {"present": arrays.add("level-present", "uint8", list(C.GRID_AXES), [nz, ny, nx], present)}}
    level = {"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world", "quantity": level_q, "epochs": [{"epoch_id": "g0", "start_s": 0.0, "end_s": None, "grid": grid}]}
    m_segments, _ = cut_stream(arrays, "medium-steps", [list(range(5))], slow)
    values = grid_samples(shape, times, lambda i, j, k, t: 1 + 0.1 * i + 0.01 * j + 0.001 * k + 0.25 * t, "f")
    tracks = [{"track_id": "level-samples", "kind": "field", "label": "The level, saved", "field_id": "level", "entity_ids": ["medium"], "stream_id": "medium-steps", "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": {"value": arrays.add("level-s0", "float32", ["sample", *C.GRID_AXES], [5, nz, ny, nx], values, times=times)}, "interpolation": linear}], "origin": INVENTED}]
    fields, entities, relationships = [level], [medium], []
    b_segments, b_times = cut_stream(arrays, "bodies", [list(range(9))], dt)
    b_times = b_times[0]
    taken = {"meaning": "The amount of the first substance moved between a body and a cell", "unit": "amol", "positive": "from_field"}
    if bodies:
        # Many bodies on a lattice through the grid, each taking 0.125 amol from each cell of its block where the medium is,
        # each row (a cell of its block where the medium is not is met with no amount: its slot is not used).
        names = [f"body-{n}" for n in range(bodies)]
        side = max(1, round(bodies ** (1.0 / 3.0)) + 1)
        place = {name: [-5.0 * nx + 10.0 * nx * ((n % side) + 0.5) / side, -5.0 * ny + 10.0 * ny * (((n // side) % side) + 0.5) / side, -5.0 * nz + 10.0 * nz * ((n // side // side % side) + 0.5) / side] for n, name in enumerate(names)}
        slots, met = 8, (lambda body, t0, t1: [(cell, 0.125) for cell in block_of(place[body], grid) if present[cell]])
        alive, unused = (lambda body, t: True), (lambda body: 0)
        entities += [{"id": name, "label": f"Body {n}", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS} for n, name in enumerate(names)]
    else:
        names = ["body-0", "body-1", "body-2", "body-3", "body-4", "pair-front", "pair-back"]
        path = {"body-0": lambda t: [-45.0 + 90.0 * t, 2.0, 3.0], "body-1": lambda t: [15.0 + 5.0 * t, 15.0 + 5.0 * t, -10.0]}
        still = {"body-2": [-20.0, -10.0, 0.0], "body-3": [-20.0, 10.0, 0.0], "body-4": [20.0, -10.0, 0.0], "pair-front": [0.0, 0.0, -10.0], "pair-back": [10.0, 0.0, -10.0]}
        lives = {"body-3": {"birth_s": 0.375, "death_s": None}, "body-4": {"birth_s": None, "death_s": 0.625}}

        def met(body, t0, t1):
            if body == "body-0":  # every 1/32 s since the row before: four blocks, the cells in the order first met
                sums = {}
                for step in range(1, 5):
                    for cell in block_of(path[body](t0 + (t1 - t0) * step / 4), grid):
                        sums[cell] = sums.get(cell, 0.0) + 0.125
                return list(sums.items())
            if body == "body-1":
                return [(cell, -0.25) for cell in block_of(path[body](t1), grid)]
            if body in ("pair-front", "pair-back"):
                return [(cell_at(still[body], grid), 0.25)]
            here = cell_at(still[body], grid)
            return [(here, 0.5), (here, 0.25), (here - nx * ny, 0.125)]

        slots = 12
        alive = lambda body, t: body not in lives or ((lives[body]["birth_s"] is None or lives[body]["birth_s"] < t) and (lives[body]["death_s"] is None or t < lives[body]["death_s"]))  # noqa: E731
        unused = lambda body: 8 + nx * (5 + ny * 1) if body == "body-1" else 0  # noqa: E731
        entities += [{"id": name, "label": f"Body {name[-1]}", "type": "example.body", "instance_kind": "individual", "lifetime": lives.get(name, ALWAYS)} for name in names[:5]]
        entities += [{"id": "pair", "label": "A body with two parts", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS}]
        entities += [{"id": name, "label": f"The {name[5:]} part of the pair", "type": "example.part", "instance_kind": "individual", "lifetime": ALWAYS} for name in names[5:]]
        relationships = [{"kind": "part_of", "from": part, "to": "pair", "intervals": [{"start_s": 0.0, "end_s": None}]} for part in names[5:]]
    cells, amounts, mask = exchange_rows(b_times, names, slots, met, alive, unused)
    count = len(b_times)
    exchange_arrays = {
        "cell": arrays.add("level-exchange-cell-s0", "uint32", ["sample", "entity", "slot"], [count, len(names), slots], cells, times=b_times),
        "amount": arrays.add("level-exchange-amount-s0", "float64", ["sample", "entity", "slot"], [count, len(names), slots], amounts, times=b_times),
        "validity": arrays.add("level-exchange-valid-s0", "uint8", ["sample", "entity"], [count, len(names)], mask, times=b_times),
    }
    tracks.append({"track_id": "level-exchange", "kind": "exchange", "label": "What the bodies took from the level and gave to it", "field_id": "level", "entity_ids": names, "stream_id": "bodies", "amount": taken, "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": exchange_arrays, "interpolation": once}], "origin": INVENTED})
    capabilities = list(shared)
    if not bodies:
        # The two levels at nodes, and body-0's exchange with both.
        node_shape, members = [5, 4, 3], [{"member_id": "m0", "label": "First"}, {"member_id": "m1", "label": "Second"}]
        node_grid = {"shape": node_shape, "low": [-40.0, -30.0, -20.0], "spacing": [20.0, 20.0, 20.0], "values_at": "node", "between": "linear", "basis": "Invented: the level changes at a constant rate between nodes"}
        fields.append({"field_id": "two-levels", "label": "Two levels at the nodes", "entity_id": "medium", "frame_id": "world", "quantity": {"meaning": "The levels of two substances in the medium, at each node", "unit": "uM", "role": "state", "members": members}, "epochs": [{"epoch_id": "n0", "start_s": 0.0, "end_s": None, "grid": node_grid}]})
        nodes = grid_samples(node_shape, times, lambda i, j, k, t: [float(i * j + k) + 4.0 * t, 100.0 + i - j + 2.0 * k * t], "d")
        node_values = arrays.add("two-levels-s0", "float64", ["sample", *C.GRID_AXES, "member"], [5, node_shape[2], node_shape[1], node_shape[0], 2], nodes, times=times)
        tracks.append({"track_id": "two-levels-samples", "kind": "field", "label": "Two levels at the nodes, saved", "field_id": "two-levels", "entity_ids": ["medium"], "stream_id": "medium-steps", "segments": [{"segment_id": "s0", "topology_epoch": "n0", "arrays": {"value": node_values}, "interpolation": {"value": "hold", "basis": "Invented: each node's levels are held from one saved time to the next"}}], "origin": INVENTED})
        given = {"meaning": "The amounts of the two substances moved between the body and a node", "unit": "amol", "positive": "to_field"}
        n_cells, n_amounts, n_mask = exchange_rows(b_times, ["body-0"], 8, lambda body, t0, t1: [(node, [0.25, 0.5]) for node in block_of(path["body-0"](t1), node_grid, at_cells=False)], lambda body, t: True, lambda body: 0, per=2)
        node_arrays = {
            "cell": arrays.add("two-levels-exchange-cell-s0", "uint32", ["sample", "entity", "slot"], [count, 1, 8], n_cells, times=b_times),
            "amount": arrays.add("two-levels-exchange-amount-s0", "float64", ["sample", "entity", "slot", "member"], [count, 1, 8, 2], n_amounts, times=b_times),
            "validity": arrays.add("two-levels-exchange-valid-s0", "uint8", ["sample", "entity"], [count, 1], n_mask, times=b_times),
        }
        tracks.append({"track_id": "two-levels-exchange", "kind": "exchange", "label": "What body-0 gave to the two levels", "field_id": "two-levels", "entity_ids": ["body-0"], "stream_id": "bodies", "amount": given, "segments": [{"segment_id": "s0", "topology_epoch": "n0", "arrays": node_arrays, "interpolation": once}], "origin": INVENTED})
        capabilities += [C.LIFETIME_CAPABILITY]
    streams = [{"stream_id": "medium-steps", "label": "The medium, every 1/4 s", "segments": m_segments}, {"stream_id": "bodies", "label": "The bodies, every 1/8 s", "segments": b_segments}]
    view = view_of(run_id, 0.0, 1.0, capabilities=capabilities, detail=invented("Each cell's level follows the rule given in words, and what each body took or gave is invented as the docstring of the maker says."), entities=entities, relationships=relationships, fields=fields, streams=streams, tracks=tracks)
    write_run(folder, run_id, view, arrays)
    runs.append(run_entry(run_id, run_id, "Bodies that take from a level on a grid and give to it", {}))

    if not bodies:
        # ---- crowd: a population's members take from a level on a grid
        run_id, arrays = "crowd", Arrays("crowd")
        g_shape, g_times = [4, 3, 2], [0.0, 0.5, 1.0]
        g_grid = {"shape": g_shape, "low": [-20.0, -15.0, -10.0], "spacing": [10.0, 10.0, 10.0], "values_at": "cell"}
        crowd_level = {"field_id": "crowd-level", "label": "The level about the swarm", "entity_id": "medium", "frame_id": "world", "quantity": level_q, "epochs": [{"epoch_id": "g0", "start_s": 0.0, "end_s": None, "grid": g_grid}]}
        g_segments, _ = cut_stream(arrays, "medium-steps", [[0, 1, 2]], 0.5)
        g_values = grid_samples(g_shape, g_times, lambda i, j, k, t: 2.0 + 0.5 * i + t, "d")
        level_track = {"track_id": "crowd-level-samples", "kind": "field", "label": "The level about the swarm, saved", "field_id": "crowd-level", "entity_ids": ["medium"], "stream_id": "medium-steps", "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": {"value": arrays.add("crowd-level-s0", "float64", ["sample", *C.GRID_AXES], [3, 2, 3, 4], g_values, times=g_times)}, "interpolation": {"value": "linear", "max_gap_s": 0.5, "basis": "Invented: each cell's level changes at a constant rate between saved times"}}], "origin": INVENTED}
        change = 0.5
        tables = {"q0": [0, 1, 2], "q1": [0, 2, 3]}
        born, retired = {3: change}, {1: change}
        epochs = []
        for epoch_id, start, end in (("q0", 0.0, change), ("q1", change, None)):
            numbers = tables[epoch_id]
            columns = {
                "numbers": ("uint32", numbers),
                "birth_s": ("float64", [float(born.get(n, 0.0)) for n in numbers]),
                "born": ("uint8", [1 if n in born else 0 for n in numbers]),
                "death_s": ("float64", [float(retired.get(n, 0.0)) for n in numbers]),
                "retired": ("uint8", [1 if n in retired else 0 for n in numbers]),
                "parent": ("uint32", [0 for n in numbers]),
                "has_parent": ("uint8", [0 for n in numbers]),
            }
            named = {role: arrays.add(f"swarm-{epoch_id}-{role}", dtype, ["entity"], [len(numbers)], values) for role, (dtype, values) in columns.items()}
            epochs.append({"epoch_id": epoch_id, "start_s": start, "end_s": end, "member_count": len(numbers), "arrays": named})
        s_segments, s_times = cut_stream(arrays, "swarm-steps", [list(range(0, 5)), list(range(4, 9))], dt)
        place = lambda n: [-15.0 + 10.0 * (n % 4), -10.0 + 10.0 * (n % 3), -5.0]  # noqa: E731
        entries, poses = [], []
        for g, (seg_times, epoch_id) in enumerate(zip(s_times, ("q0", "q1"))):
            numbers, last = tables[epoch_id], len(seg_times) - 1

            def lives_at(n, t, row=0, last=last, g=g):
                birth, death = born.get(n), retired.get(n)
                if g == 0 and row == last:  # the left-limit sample: the state just before the cut
                    return (birth is None or birth < t) and (death is None or t <= death)
                return (birth is None or birth <= t) and (death is None or t < death)

            s_cells, s_amounts, s_mask = [], [], []
            for row, t in enumerate(seg_times):
                for n in numbers:
                    given = row > 0 and lives_at(n, t, row)
                    s_mask.append(1 if given else 0)
                    s_cells += [cell_at(place(n), g_grid), 0]
                    s_amounts += [0.1 * (n + 1) if given else 0.0, 0.0]
            shape_s = [len(seg_times), len(numbers)]
            alive_rows = [1 if lives_at(n, t, row) else 0 for row, t in enumerate(seg_times) for n in numbers]
            moved = [v for row, t in enumerate(seg_times) for k, n in enumerate(numbers) for v in ([place(n)[0] + t, place(n)[1], place(n)[2]] if alive_rows[row * len(numbers) + k] else [0.0, 0.0, 0.0])]
            poses.append({"segment_id": f"s{g}", "topology_epoch": epoch_id, "arrays": {
                "position": arrays.add(f"swarm-position-s{g}", "float64", ["sample", "entity", "xyz"], [*shape_s, 3], moved, index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}, times=seg_times),
                "orientation": arrays.add(f"swarm-orientation-s{g}", "float64", ["sample", "entity", "xyzw"], [*shape_s, 4], [0.0, 0.0, 0.0, 1.0] * (len(seg_times) * len(numbers)), index_maps={"xyzw": list(C.COMPONENT_AXES["xyzw"])}, times=seg_times),
                "validity": arrays.add(f"swarm-pose-valid-s{g}", "uint8", ["sample", "entity"], shape_s, alive_rows, times=seg_times),
            }, "interpolation": {"position": "linear", "orientation": "slerp", "max_gap_s": dt, "basis": "Invented: each member moves along x at a constant velocity, not turning"}})
            entries.append({"segment_id": f"s{g}", "topology_epoch": "g0", "population_epoch": epoch_id, "arrays": {
                "cell": arrays.add(f"swarm-exchange-cell-s{g}", "uint32", ["sample", "entity", "slot"], [*shape_s, 2], s_cells, times=seg_times),
                "amount": arrays.add(f"swarm-exchange-amount-s{g}", "float64", ["sample", "entity", "slot"], [*shape_s, 2], s_amounts, times=seg_times),
                "validity": arrays.add(f"swarm-exchange-valid-s{g}", "uint8", ["sample", "entity"], shape_s, s_mask, times=seg_times),
            }, "interpolation": once})
        swarm_exchange = {"track_id": "swarm-exchange", "kind": "exchange", "label": "What the swarm took from the level", "field_id": "crowd-level", "population_id": "swarm", "stream_id": "swarm-steps", "amount": taken, "segments": entries, "origin": INVENTED}
        c_entities = [medium, {"id": "all-swarm", "label": "The swarm", "type": "example.bodies", "instance_kind": "context", "lifetime": ALWAYS}]
        c_capabilities = [*shared, C.LIFETIME_CAPABILITY, C.POPULATIONS_CAPABILITY, "rigid_pose@1"]
        swarm_poses = {"track_id": "swarm-poses", "kind": "rigid_pose", "label": "Where the swarm's members are", "population_id": "swarm", "parent_frame_id": "world", "stream_id": "swarm-steps", "segments": poses, "origin": INVENTED}
        domains = [{"domain_id": "swarm", "kind": "population", "entity_id": "all-swarm", "of": {"type": "example.body", "label": "Body"}, "epochs": epochs}]
        c_streams = [{"stream_id": "medium-steps", "label": "The medium, every 1/2 s", "segments": g_segments}, {"stream_id": "swarm-steps", "label": "The swarm, every 1/8 s", "segments": s_segments}]
        view = view_of(run_id, 0.0, 1.0, capabilities=c_capabilities, detail=invented("Each cell's level follows the rule given in words, and what each member took is invented as the docstring of the maker says."), entities=c_entities, domains=domains, fields=[crowd_level], streams=c_streams, tracks=[level_track, swarm_exchange, swarm_poses])
        write_run(folder, run_id, view, arrays)
        runs.append(run_entry(run_id, run_id, "A population's members take from a level on a grid", {}))
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-field-exchange", "title": "An exchange between bodies and a field (conformance fixture)", "question": "Does a package say what moved between each body and each cell of a field's grid, row by row?", "description": "Invented bodies take from an invented medium whose level is saved on a grid, and give to it."},
            [{"id": "subject-0", "label": "Invented bodies in an invented medium"}],
            runs,
            shared,
        ),
    )
    return folder


POPULATION_MEMBERS = 8  # the most members an epoch of the fixture `populations` holds (--members writes it larger)


def populations(out, most=POPULATION_MEMBERS):
    """Many like bodies as a population, with births, deaths and a division over two epochs (POPULATIONS.md).

    One run, `bodies-a`, from 0 to 1 s, sampled every 1/8 s on the stream `steps`, which is cut at 0.5 s, where the
    population's epochs change, so that its first segment ends in a left-limit sample (the state just before 0.5 s). The
    population `bodies` is of the entity `all-bodies` (the bodies as a whole, of the instance kind context), each member
    a "Body" of the type example.body. Its first epoch, p0, from 0 to 0.5 s, has N = most - 2 members, numbered 0, 2, 4,
    ..., 2 (N - 1); its second, p1, from 0.5 s to the run's end, has `most`. Member 2 is retired at 0.75 s; member 6
    divides at 0.5 s (it is retired then) into two daughters with new numbers, 2N + 1 and 2N + 3, born then with member
    6 as their parent; the last of p0's, 2 (N - 1), is born at 0.25 s; and 2N + 5 is born at 0.75 s, with no parent.
    Every other member lives the whole run. Each epoch's table lists every member alive at some time in it: p0 its N,
    and p1 the N - 1 that live on and the three born in it. A member in both has a row in each, with one life.

    By hand, at the fixture's own size (most 8, so N = 6): p0's numbers are 0, 2, 4, 6, 8, 10 and p1's 0, 2, 4, 8, 10,
    13, 15, 17; member 10 is born at 0.25 s, 6 retired at 0.5 s, 13 and 15 born at 0.5 s with the parent 6, 2 retired at
    0.75 s and 17 born then. Its ids are `bodies:0`, `bodies:2` and so on.

    Three tracks of the population, an entry in each segment in its epoch, each row masked where a member is not alive:
    `places`, member n at (2n - 16 + 16t, 2 (n mod 5), 0) nm in the world, and a daughter from its parent's place at
    0.5 s, at (4, 2 + 8 (t - 0.5), 0) for the first and (4, 2 - 8 (t - 0.5), 0) for the second; `headings`, +x, and a
    daughter +y or -y; and `sizes`, 1 + (n mod 4) + t nm. A masked value stores 0. One shape of the population, a
    heading glyph placed by `places` and turned by `headings`. Two members followed at a finer step, every 1/32 s on
    the stream `fine`: member 4, alive the whole run, and the first daughter, born at 0.5 s, on one pose track of their
    own that drives a frame for each, at its place and turned to its heading (the identity, or a quarter turn about z),
    each frame with a capsule; the daughter's pose masked before its birth, its orientation the identity there. The
    division is an exact event of the three members, which breaks `places` at the cut; each daughter descends_from
    member 6; and a declaration of detail says that the two are followed at the finer step.

    The maker's option --members writes the same at another `most` (2,000, or 2**19 for the limit), for measuring.
    """
    folder = out / ("populations" if most == POPULATION_MEMBERS else f"populations-{most}")
    run_id, dt, fine, change, count = "bodies-a", 0.125, 1.0 / 32.0, 0.5, most - 2
    if count < 5:
        raise ValueError("the fixture `populations` needs at least 7 members in an epoch")
    daughters, late = (2 * count + 1, 2 * count + 3), 2 * count + 5
    born = {2 * (count - 1): 0.25, daughters[0]: change, daughters[1]: change, late: 0.75}
    retired = {2: 0.75, 6: change}
    parents = {daughters[0]: 6, daughters[1]: 6}
    tables = {"p0": [2 * k for k in range(count)]}
    tables["p1"] = [n for n in tables["p0"] if n != 6] + [*daughters, late]
    followed = (4, daughters[0])
    member = lambda n: C.member_id("bodies", n)  # noqa: E731

    def alive(n, t, before=False):
        """[birth, death): on a left-limit sample, the state just before its time."""
        birth, death = born.get(n), retired.get(n)
        if before:
            return (birth is None or birth < t) and (death is None or t <= death)
        return (birth is None or birth <= t) and (death is None or t < death)

    def place(n, t):
        if n in daughters:
            return [4.0, 2.0 + (8.0 if n == daughters[0] else -8.0) * (t - change), 0.0]
        return [2.0 * n - 16.0 + 16.0 * t, 2.0 * (n % 5), 0.0]

    def heading(n):
        return [0.0, 1.0 if n == daughters[0] else -1.0, 0.0] if n in daughters else [1.0, 0.0, 0.0]

    arrays = Arrays(run_id)
    epochs = []
    for epoch_id, start, end in (("p0", 0.0, change), ("p1", change, None)):
        numbers = tables[epoch_id]
        columns = {
            "numbers": ("uint32", numbers),
            "birth_s": ("float64", [float(born.get(n, 0.0)) for n in numbers]),
            "born": ("uint8", [1 if n in born else 0 for n in numbers]),
            "death_s": ("float64", [float(retired.get(n, 0.0)) for n in numbers]),
            "retired": ("uint8", [1 if n in retired else 0 for n in numbers]),
            "parent": ("uint32", [parents.get(n, 0) for n in numbers]),
            "has_parent": ("uint8", [1 if n in parents else 0 for n in numbers]),
        }
        named = {role: arrays.add(f"bodies-{epoch_id}-{role}", dtype, ["entity"], [len(numbers)], values) for role, (dtype, values) in columns.items()}
        epochs.append({"epoch_id": epoch_id, "start_s": start, "end_s": end, "member_count": len(numbers), "arrays": named})
    xyz = {"xyz": list(C.COMPONENT_AXES["xyz"])}
    segments, times_of = cut_stream(arrays, "steps", [list(range(0, 5)), list(range(4, 9))], dt)
    entries = {"places": [], "headings": [], "sizes": []}
    moving = {"max_gap_s": dt, "basis": "Invented: each body moves at a constant velocity between samples"}
    for g, (times, epoch_id) in enumerate(zip(times_of, ("p0", "p1"))):
        numbers, last = tables[epoch_id], len(times) - 1
        valid = array("B", (1 if alive(n, t, g == 0 and row == last) else 0 for row, t in enumerate(times) for n in numbers))
        flat = lambda make, width, times=times, numbers=numbers, valid=valid: array("d", (v for row, t in enumerate(times) for k, n in enumerate(numbers) for v in (make(n, t) if valid[row * len(numbers) + k] else [0.0] * width)))  # noqa: E731
        shape = [len(times), len(numbers)]
        values = {
            "places": arrays.add(f"places-s{g}", "float64", ["sample", "entity", "xyz"], [*shape, 3], flat(place, 3), index_maps=xyz, times=times),
            "headings": arrays.add(f"headings-s{g}", "float64", ["sample", "entity", "xyz"], [*shape, 3], flat(lambda n, t: heading(n), 3), index_maps=xyz, times=times),
            "sizes": arrays.add(f"sizes-s{g}", "float64", ["sample", "entity"], shape, flat(lambda n, t: [1.0 + n % 4 + t], 1), times=times),
        }
        policies = {"places": {"value": "linear", **moving}, "headings": {"value": "slerp", **moving}, "sizes": {"value": "linear", "max_gap_s": dt, "basis": "Invented: each body grows at a constant rate"}}
        for track_id, key in values.items():
            mask = arrays.add(f"{track_id}-valid-s{g}", "uint8", ["sample", "entity"], shape, valid, times=times)
            entries[track_id].append({"segment_id": f"s{g}", "topology_epoch": epoch_id, "arrays": {"value": key, "validity": mask}, "interpolation": policies[track_id]})
    # The two followed at a finer step: one pose track of their own, a frame for each.
    steps = [k * fine for k in range(33)]
    seen = [[1 if alive(n, t) else 0 for n in followed] for t in steps]
    turned = {4: [0.0, 0.0, 0.0, 1.0], daughters[0]: [0.0, 0.0, S, S]}
    positions = [v for row, t in enumerate(steps) for k, n in enumerate(followed) for v in (place(n, t) if seen[row][k] else [0.0, 0.0, 0.0])]
    orientations = [v for row, t in enumerate(steps) for k, n in enumerate(followed) for v in (turned[n] if seen[row][k] else [0.0, 0.0, 0.0, 1.0])]
    fine_time = arrays.add("fine-time", "float64", ["sample"], [len(steps)], steps, times=steps)
    poses = {
        "position": arrays.add("followed-position", "float64", ["sample", "entity", "xyz"], [len(steps), 2, 3], positions, index_maps=xyz, times=steps),
        "orientation": arrays.add("followed-orientation", "float64", ["sample", "entity", "xyzw"], [len(steps), 2, 4], orientations, index_maps={"xyzw": list(C.COMPONENT_AXES["xyzw"])}, times=steps),
        "validity": arrays.add("followed-valid", "uint8", ["sample", "entity"], [len(steps), 2], [flag for row in seen for flag in row], times=steps),
    }
    frames = [{"frame_id": f"body-{n}-frame", "parent_frame_id": "world", "pose_track_id": "followed-poses", "origin": INVENTED} for n in followed]
    entities = [{"id": "all-bodies", "label": "The bodies", "type": "example.bodies", "instance_kind": "context", "lifetime": ALWAYS}]
    arrow = {"kind": "illustrative", "says": "Drawn for the picture: each body's place and heading are recorded, and the arrow's size is the picture's."}
    shapes = [{"representation_id": "body-arrows", "population_id": "bodies", "frame_id": "world", "kind": "heading_glyph", "length": 3.0, "radius": 0.5, "position_track_id": "places", "direction_track_id": "headings", "origin": arrow}]
    shapes += [{"representation_id": f"body-{n}-capsule", "entity_id": member(n), "frame_id": f"body-{n}-frame", "kind": "capsule", "axis": [1.0, 0.0, 0.0], "length": 3.0, "radius": 0.75, "origin": DRAWN} for n in followed]
    of = {"population_id": "bodies", "stream_id": "steps", "origin": INVENTED}
    tracks = [
        {"track_id": "places", "kind": "position", "label": "Where the bodies are", "frame_id": "world", **of, "segments": entries["places"]},
        {"track_id": "headings", "kind": "direction", "label": "Where the bodies head", "frame_id": "world", **of, "segments": entries["headings"]},
        {"track_id": "sizes", "kind": "quantity", "label": "The bodies' sizes", "quantity": {"meaning": "The size of a body", "unit": "nm", "role": "state"}, **of, "segments": entries["sizes"]},
        {"track_id": "followed-poses", "kind": "rigid_pose", "label": "Two bodies followed", "entity_ids": [member(n) for n in followed], "frame_ids": [f"body-{n}-frame" for n in followed], "parent_frame_id": "world", "stream_id": "fine", "origin": INVENTED, "segments": [{"segment_id": "s0", "arrays": poses, "interpolation": {"position": "linear", "orientation": "slerp", "max_gap_s": fine, "basis": "Invented: each body moves at a constant velocity and keeps its heading"}}]},
    ]
    # Three summaries recorded over the population (revision 2.0, step 5), each a quantity of all-bodies read at its samples
    # only, its numbers the members' own at each saved time (a segment's last row the state just before the cut): how many
    # bodies given there lie in the box BOX, the mean of their sizes, and how many of their sizes lie in each bin [k, k + 1)
    # for k from 1 to 5. Added after every other array, so that nothing of the rest changes.
    box = {"kind": "box", "frame_id": "world", "low": [-16.0, -1.0, -1.0], "high": [0.0, 9.0, 1.0]}
    bins = [{"member_id": f"b{k}", "label": f"From {k} nm to {k + 1} nm", "low": float(k), "high": float(k + 1)} for k in range(1, 6)]
    summaries = {"count-in-box": [], "mean-size": [], "size-bins": []}
    for g, (times, epoch_id) in enumerate(zip(times_of, ("p0", "p1"))):
        numbers, last, rows = tables[epoch_id], len(times) - 1, {"count-in-box": [], "mean-size": [], "size-bins": []}
        for row, t in enumerate(times):
            given = [n for n in numbers if alive(n, t, g == 0 and row == last)]
            inside = [n for n in given if all(box["low"][c] <= place(n, t)[c] <= box["high"][c] for c in range(3))]
            sizes = [1.0 + n % 4 + t for n in given]
            rows["count-in-box"].append(float(len(inside)))
            rows["mean-size"].append(sum(sizes) / len(sizes))
            rows["size-bins"] += [float(sum(1 for size in sizes if b["low"] <= size < b["high"])) for b in bins]
        for track_id, values in rows.items():
            shape = [len(times), 1, len(bins)] if track_id == "size-bins" else [len(times), 1]
            key = arrays.add(f"{track_id}-s{g}", "float64", ["sample", "entity", "member"] if track_id == "size-bins" else ["sample", "entity"], shape, values, times=times)
            summaries[track_id].append({"segment_id": f"s{g}", "arrays": {"value": key}, "interpolation": {"value": "sample_only"}})
    stated = {"entity_ids": ["all-bodies"], "stream_id": "steps", "origin": INVENTED}
    tracks += [
        {"track_id": "count-in-box", "kind": "quantity", "label": "Bodies in the box", "quantity": {"meaning": "How many bodies lie in a box of the world", "unit": "1", "role": "state", "summary": {"population_id": "bodies", "statistic": "count", "where": box}}, **stated, "segments": summaries["count-in-box"]},
        {"track_id": "mean-size", "kind": "quantity", "label": "The bodies' mean size", "quantity": {"meaning": "The mean of the bodies' sizes", "unit": "nm", "role": "state", "summary": {"population_id": "bodies", "statistic": "mean", "of_track_id": "sizes"}}, **stated, "segments": summaries["mean-size"]},
        {"track_id": "size-bins", "kind": "quantity", "label": "The bodies' sizes, in bins", "quantity": {"meaning": "How many bodies' sizes lie in each bin", "unit": "1", "role": "state", "members": bins, "summary": {"population_id": "bodies", "statistic": "distribution", "of_track_id": "sizes"}}, **stated, "segments": summaries["size-bins"]},
    ]
    divided = [member(n) for n in (6, *daughters)]
    events = [{"event_id": "body-6-divided", "kind": "example.body_divided", "label": "A body divides into two", "timing": {"kind": "exact", "time_s": change, "sequence": 0}, "entity_ids": divided, "origin": INVENTED, "state_change": {"retired": divided[:1], "born": divided[1:]}, "continuity": [{"track_id": "places", "continuous": False}]}]
    followed_detail = {"id": "followed-finer", "applies_to": {"entities": [member(n) for n in followed]}, "says": "Two bodies are saved every 1/32 s on a stream of their own, beside every 1/8 s for all of them.", "sampling": "Every 1/32 s for the two followed; every 1/8 s for the population"}
    capabilities = ["raw_binary@1", "position@1", "direction@1", "entity_quantity@1", "rigid_pose@1", "events@1", C.LIFETIME_CAPABILITY, C.POPULATIONS_CAPABILITY, "quantity_members@1"]
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("Each body moves along x at a constant velocity; one divides into two that move apart along y, some are born and some retired.", recording=[followed_detail]),
        frames=frames,
        entities=entities,
        relationships=[{"kind": "descends_from", "from": member(n), "to": member(6), "intervals": [{"start_s": change, "end_s": None}]} for n in daughters],
        shapes=shapes,
        domains=[{"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies", "of": {"type": "example.body", "label": "Body"}, "epochs": epochs}],
        streams=[{"stream_id": "steps", "label": "Every body, every 1/8 s", "segments": segments}, {"stream_id": "fine", "label": "Two bodies, every 1/32 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": fine_time}]}],
        tracks=tracks,
        events=events,
    )
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-populations", "title": "Many like bodies (conformance fixture)", "question": "Does a package declare many like bodies as a table of members over epochs, with their lives, their tracks, and two of them followed at a finer step?", "description": "Invented bodies that move, are born, retire and divide, declared as a population and not one by one. Nothing here is a result."},
            [{"id": "subject-0", "label": "Invented bodies"}],
            [run_entry(run_id, "a", "Bodies born, retired and divided", {"members_most": most, "sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def junctions_compact(out):
    """The sheet of the fixture junctions stated through populations: a large sheet's compact form, with the same numbers.

    The run junctions-a of the fixture junctions (its docstring has the numbers), its cells and junctions declared as rows
    of tables in place of entities one by one (POPULATIONS.md, "A large sheet"), so that a test holds the reader's answers
    for the two forms the same. The four cells are the population `cells` (of the type example.cell, "Cell"), cell-k its
    member cells:k, its own entity sheet-0, its table giving each cell's life, there for the whole run (flags 0); the
    surface's one epoch names it for its faces (face_population), face f its row f. The seven junctions are three populations, each joining `cells`, of the entity junctions-0 (the sheet's junctions as
    a whole, context): `joins`, the five between two cells, from and to columns of the cells' numbers in the order of the
    fixture junctions (j-0-1, j-0-2, j-1-3, j-2-3, j-0-3), the last with its seam from (1, 1, 0.5) to (3, 3, 0.5) where the
    two share no edge (in the fixture junctions a shape of kind segment); `bath-joins`, the one from bath-0, its first end
    the constant from_entity_id bath-0 and its second its to column (cell 0); `node-joins`, the one to node-0, its first end
    its from column (cell 3) and its second the constant to_entity_id node-0. The tracks of the cells and the junctions name
    their populations; those of the bath, the node and the sheet are as in the fixture junctions. Of the junctions' tracks
    the flow is given for all three populations, and the difference across, the flow of each member, the vector and the
    category for `joins`. No relationship is declared: a member's ends are its table's.
    """
    folder, run_id, dt, height = out / "junctions-compact", "junctions-a", 0.25, 0.5
    times = [n * dt for n in range(5)]
    whole = {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}
    linear = {"max_gap_s": dt, "basis": "Invented: a constant rate between samples"}
    held = {"basis": "Invented: set at each sample and held to the next"}
    arrays = Arrays(run_id)
    lower_left = [(0, 0), (2, 0), (0, 2), (2, 2)]
    vertices, joins = add_faces(arrays, "e0", [tuple((x0 + x, y0 + y) for x, y in SQUARE) for x0, y0 in lower_left])
    joins["vertices"] = arrays.add("e0-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [float(v) for x, y in vertices for v in (x, y, height)], index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])})
    surface_epochs = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": len(vertices), "face_count": 4, "face_ids": [f"f{k}" for k in range(4)], "face_population": {"domain_id": "cells", "epoch_id": "c0"}, "arrays": joins}]
    arrays.add("sheet-time", "float64", ["sample"], [len(times)], times, times=times)

    def m0(k, t):
        """The amount of m0 in cell k at t, as the fixture junctions gives it."""
        return (4.0 - t / 4.0, 2.0, 2.0, 1.0 - 0.75 * t if t <= 0.5 else 0.625 + 3.25 * (t - 0.5))[k]

    def at_end(end, t):
        """m0 at a junction's end at t: a cell's (its number), the bath's level, the node's content."""
        return m0(end, t) if isinstance(end, int) else 4.0 if end == "bath-0" else 1.0 + 2.0 * t if t <= 0.5 else 2.0 - 2.0 * (t - 0.5)

    # The three populations of junctions: (its id, its rows: each (first end, second end, the flow of m0 at t, its seam)).
    between = [(0, 1, 0.5, None), (0, 2, 0.5, None), (1, 3, 0.5, None), (2, 3, 0.5, None), (0, 3, 0.25, ((1.0, 1.0, height), (3.0, 3.0, height)))]
    groups = {
        "joins": [(a, b, lambda t, flow=flow: flow, seam) for a, b, flow, seam in between],
        "bath-joins": [("bath-0", 0, lambda t: 1.0, None)],
        "node-joins": [(3, "node-0", lambda t: 2.0 if t < 0.5 else -2.0, None)],
    }
    # The cells' table gives their lives too, every one there for the whole run (its flags 0), as the fixture's cells are.
    lives = {"numbers": ("uint32", [0, 1, 2, 3]), "birth_s": ("float64", [0.0] * 4), "born": ("uint8", [0] * 4), "death_s": ("float64", [0.0] * 4), "retired": ("uint8", [0] * 4)}
    domains = [{"domain_id": "cells", "kind": "population", "entity_id": "sheet-0", "of": {"type": "example.cell", "label": "Cell"}, "epochs": [{"epoch_id": "c0", "start_s": 0.0, "end_s": None, "member_count": 4, "arrays": {role: arrays.add(f"cells-c0-{role}", dtype, ["entity"], [4], values) for role, (dtype, values) in lives.items()}}]}]
    for name, rows in groups.items():
        count, columns = len(rows), {"numbers": ("uint32", ["entity"], [len(rows)], list(range(len(rows))))}
        domain = {"domain_id": name, "kind": "population", "entity_id": "junctions-0", "of": {"type": "example.junction", "label": "Junction"}, "joins": "cells"}
        for k, (end, constant) in enumerate(C.JUNCTION_ENDS.items()):
            if all(isinstance(row[k], int) for row in rows):
                columns[end] = ("uint32", ["entity"], [count], [row[k] for row in rows])
            else:
                domain[constant] = rows[0][k]
        if any(row[3] for row in rows):
            columns["seam"] = ("float64", list(C.POPULATION_COLUMN_AXES["seam"]), [count, C.SEAM_ENDS, 3], [v for row in rows for place in (row[3] or ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))) for v in place])
            columns["has_seam"] = ("uint8", ["entity"], [count], [1 if row[3] else 0 for row in rows])
            # Its seams' places are in the frame of the surface whose faces are the cells (the lead, 9 December 2026),
            # and carry the origin the population states once (revision 2.0, step 6).
            domain["seam_origin"] = INVENTED
        maps = {"seam": {"xyz": list(C.COMPONENT_AXES["xyz"])}}
        named = {role: arrays.add(f"{name}-j0-{role}", dtype, axes, shape, values, index_maps=maps.get(role)) for role, (dtype, axes, shape, values) in columns.items()}
        domains.append({**domain, "epochs": [{"epoch_id": "j0", "start_s": 0.0, "end_s": None, "member_count": count, "arrays": named}]})

    def track(track_id, label, population, values, shape, quantity, policy, axes=("sample", "entity"), maps=None):
        """A quantity of a population over the sheet's stream, its one entry in the population's one epoch."""
        key = arrays.add(f"{track_id}-values", "float64", list(axes), [len(times), *shape], values, index_maps=maps, times=times)
        epoch = "c0" if population == "cells" else "j0"
        return {"track_id": track_id, "kind": "quantity", "label": label, "population_id": population, "stream_id": "sheet", "quantity": quantity, "segments": [{"segment_id": "s0", "topology_epoch": epoch, "arrays": {"value": key}, "interpolation": policy}], "origin": INVENTED}

    def entity_track(track_id, label, entity_ids, values, quantity, policy, origin=INVENTED):
        """A quantity of declared entities over the sheet's stream, as the fixture junctions gives it."""
        key = arrays.add(f"{track_id}-values", "float64", ["sample", "entity"], [len(times), len(entity_ids)], values, times=times)
        return {"track_id": track_id, "kind": "quantity", "label": label, "entity_ids": entity_ids, "stream_id": "sheet", "quantity": quantity, "segments": [{"segment_id": "s0", "arrays": {"value": key}, "interpolation": policy}], "origin": origin}

    amounts = [value for t in times for k in range(4) for value in (m0(k, t), k + t, 10.0 + k)]
    tracks = [track("cell-amount", "Amounts in each cell", "cells", amounts, [4, len(MEMBERS)], {"meaning": "An invented amount of each of three members in each cell", "unit": "amol", "role": "state", "members": MEMBERS}, {"value": "linear", **linear}, ("sample", "entity", "member"))]
    flow = {"meaning": "The flow of m0 through each junction, from its first end to its second", "unit": "amol/s", "role": "rate", "directed": "from_to"}
    for name, rows in groups.items():
        tracks.append(track(f"{name}-flow", "The flow through each junction", name, [row[2](t) for t in times for row in rows], [len(rows)], flow, {"value": "hold", **held}))
    rows = groups["joins"]
    tracks += [
        track("joins-difference", "The difference across each junction", "joins", [at_end(b, t) - at_end(a, t) for t in times for a, b, _, _ in rows], [len(rows)], {"meaning": "m0 at each junction's second end less m0 at its first", "unit": "amol", "role": "state", "directed": "to_minus_from"}, {"value": "linear", **linear}),
        track("joins-member-flow", "The flow of each member through each junction", "joins", [value for t in times for _, _, flow_of, _ in rows for value in (flow_of(t), 0.0, 0.0)], [len(rows), len(MEMBERS)], {"meaning": "The flow of each member through each junction, from its first end to its second", "unit": "amol/s", "role": "rate", "members": MEMBERS, "directed": "from_to"}, {"value": "hold", **held}, ("sample", "entity", "member")),
        track("joins-heading", "A vector of each junction", "joins", [value for _ in times for n in range(len(rows)) for value in (float(n), 0.0, 1.0)], [len(rows), 3], {"meaning": "An invented vector of each junction, (n, 0, 1) for the n-th, in the world", "unit": "1", "role": "state", "components": list(C.COMPONENT_AXES["xyz"]), "basis_frame_id": "world"}, {"value": "hold", **held}, ("sample", "entity", "xyz"), {"xyz": list(C.COMPONENT_AXES["xyz"])}),
    ]
    state = arrays.add("joins-state-values", "uint8", ["sample", "entity"], [len(times), len(rows)], [1] * (len(times) * len(rows)), times=times)
    tracks.append({"track_id": "joins-state", "kind": "quantity", "label": "Whether each junction is open", "population_id": "joins", "stream_id": "sheet", "quantity": {"meaning": "Whether each junction is open or shut, set from outside", "unit": "1", "role": "categorical", "categories": {"0": "shut", "1": "open"}}, "segments": [{"segment_id": "s0", "topology_epoch": "j0", "arrays": {"value": state}, "interpolation": {"value": "hold"}}], "origin": INVENTED})
    node = [1.0 + 2.0 * t if t <= 0.5 else 2.0 - 2.0 * (t - 0.5) for t in times]
    tracks += [
        entity_track("bath-level", "The bath's level", ["bath-0"], [4.0] * len(times), {"meaning": "The level of m0 the bath is held at", "unit": "amol", "role": "state"}, {"value": "hold", **held}, origin=SET),
        entity_track("node-content", "The node's content", ["node-0"], node, {"meaning": "The amount of m0 in the node, which fills and empties", "unit": "amol", "role": "state"}, {"value": "linear", **linear}),
        entity_track("sheet-total", "The total of m0", ["sheet-0"], [10.0] * len(times), {"meaning": "The cells' and the node's amount of m0, less what the bath has given since 0 s: conserved", "unit": "amol", "role": "state"}, {"value": "linear", **linear}),
    ]
    entity = lambda name, label, kind, instance="individual": {"id": name, "label": label, "type": f"example.{kind}", "instance_kind": instance, "lifetime": ALWAYS}  # noqa: E731
    entities = [entity("sheet-0", "A sheet of cells", "sheet", "context"), entity("junctions-0", "The sheet's junctions", "junctions", "context"), entity("bath-0", "A bath", "bath"), entity("node-0", "A node", "node")]
    shapes = [{"representation_id": "sheet-0-faces", "entity_id": "sheet-0", "frame_id": "world", "kind": "surface", "domain_id": "sheet-0-surface", "origin": SURFACE_SHAPE}]
    capabilities = ["raw_binary@1", "entity_quantity@1", "sheet_geometry@1", "quantity_members@1", "junctions@1", C.POPULATIONS_CAPABILITY]
    drawn = [{"id": "sheet-drawn", "applies_to": {"representations": ["sheet-0-faces"]}, "says": "Each cell is drawn as a flat square of its own, both of its sides.", "primitive": "Flat polygons", "tessellation": "Each face is cut into triangles for drawing only"}]
    view = view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=invented("Four square cells lie flat and still; an invented amount of m0 flows between them, from a bath held at its value and into a node that fills and empties, and its total stays 10. The cells and the junctions are stated as tables.", rendering=drawn),
        entities=entities,
        domains=[{"domain_id": "sheet-0-surface", "kind": "surface", "entity_id": "sheet-0", "frame_id": "world", "flat": True, "epochs": surface_epochs}, *domains],
        shapes=shapes,
        streams=[{"stream_id": "sheet", "label": "The sheet, every 1/4 s", "segments": [{"segment_id": "s0", "support": whole, "time": "sheet-time"}]}],
        tracks=tracks,
    )
    write_run(folder, run_id, view, arrays)
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-junctions-compact", "title": "Junctions stated as tables (conformance fixture)", "question": "Does a sheet whose cells and junctions are stated as tables of members give the same sheet as one whose cells and junctions are declared one by one?", "description": "The four invented square cells of the fixture junctions, with their bath and node, stated through populations. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented sheet of cells"}],
            [run_entry(run_id, "sheet", "Four cells joined, stated as tables", {"sample_interval_s": dt})],
            capabilities,
        ),
    )
    return folder


def large_sheet(out, cells):
    """A large sheet stated as tables, for measuring (written by --cells, never committed): a flat square of side k cells,
    k the largest whole number whose square is at most `cells`, each cell a unit square, its member of the population
    `cells` (cell i + k j at (i, j), its number i + k j); and its junctions across the edges two populations that join it,
    `across-x` (from cell i + k j to i + 1 + k j) and `across-y` (from i + k j to i + k (j + 1)), since the edges of a
    sheet of 2**19 cells, nearly twice as many, are past the limit of members an epoch. From 0 to 1 s, samples every 1/2 s:
    an amount in each cell, (i + j) / k + t, and the flow through each junction, 1 - t, directed from its first end to
    its second. The surface does not move: a static array of its (k + 1)**2 vertices."""
    k = max(2, math.isqrt(cells))
    folder, run_id, times = out / f"sheet-compact-{k * k}", "sheet-a", [0.0, 0.5, 1.0]
    arrays, n = Arrays(run_id), k * k
    corner = lambda i, j: i + (k + 1) * j  # noqa: E731
    offsets = array("I", range(0, 4 * n + 1, 4))
    named = array("I", (v for j in range(k) for i in range(k) for v in (corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1))))
    places = array("d", (v for j in range(k + 1) for i in range(k + 1) for v in (float(i), float(j), 0.0)))
    faces = {"face_offsets": arrays.add("e0-face-offsets", "uint32", ["face_bound"], [n + 1], offsets), "face_vertices": arrays.add("e0-face-vertices", "uint32", ["face_vertex"], [4 * n], named)}
    faces["vertices"] = arrays.add("e0-vertices", "float64", ["vertex", "xyz"], [(k + 1) ** 2, 3], places, index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])})
    arrays.add("sheet-time", "float64", ["sample"], [3], times, times=times)
    of = lambda kind, label: {"type": f"example.{kind}", "label": label}  # noqa: E731
    domains = [
        {"domain_id": "sheet-surface", "kind": "surface", "entity_id": "sheet", "frame_id": "world", "flat": True, "epochs": [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": (k + 1) ** 2, "face_count": n, "face_population": {"domain_id": "cells", "epoch_id": "c0"}, "arrays": faces}]},
        {"domain_id": "cells", "kind": "population", "entity_id": "sheet", "of": of("cell", "Cell"), "epochs": [{"epoch_id": "c0", "start_s": 0.0, "end_s": None, "member_count": n, "arrays": {"numbers": arrays.add("cells-numbers", "uint32", ["entity"], [n], array("I", range(n)))}}]},
    ]
    amounts = array("d", ((i + j) / k + t for t in times for j in range(k) for i in range(k)))
    on = {"stream_id": "sheet", "origin": INVENTED}
    tracks = [{"track_id": "cell-amount", "kind": "quantity", "label": "An amount in each cell", "population_id": "cells", "quantity": {"meaning": "An invented amount in each cell", "unit": "amol", "role": "state"}, **on, "segments": [{"segment_id": "s0", "topology_epoch": "c0", "arrays": {"value": arrays.add("cell-amount-values", "float64", ["sample", "entity"], [3, n], amounts, times=times)}, "interpolation": {"value": "linear", "max_gap_s": 0.5, "basis": "Invented: a constant rate between samples"}}]}]
    for name, step in (("across-x", (1, 0)), ("across-y", (0, 1))):
        ends = [(i + k * j, i + step[0] + k * (j + step[1])) for j in range(k - step[1]) for i in range(k - step[0])]
        count = len(ends)
        table = {"numbers": arrays.add(f"{name}-numbers", "uint32", ["entity"], [count], array("I", range(count))), "from": arrays.add(f"{name}-from", "uint32", ["entity"], [count], array("I", (a for a, _ in ends))), "to": arrays.add(f"{name}-to", "uint32", ["entity"], [count], array("I", (b for _, b in ends)))}
        domains.append({"domain_id": name, "kind": "population", "entity_id": "junctions", "of": of("junction", "Junction"), "joins": "cells", "epochs": [{"epoch_id": "j0", "start_s": 0.0, "end_s": None, "member_count": count, "arrays": table}]})
        flows = array("d", (1.0 - t for t in times for _ in range(count)))
        tracks.append({"track_id": f"{name}-flow", "kind": "quantity", "label": "The flow through each junction", "population_id": name, "quantity": {"meaning": "An invented flow through each junction, from its first end to its second", "unit": "amol/s", "role": "rate", "directed": "from_to"}, **on, "segments": [{"segment_id": "s0", "topology_epoch": "j0", "arrays": {"value": arrays.add(f"{name}-flow-values", "float64", ["sample", "entity"], [3, count], flows, times=times)}, "interpolation": {"value": "hold", "basis": "Invented: set at each sample and held to the next"}}]})
    entities = [{"id": name, "label": label, "type": f"example.{name}", "instance_kind": "context", "lifetime": ALWAYS} for name, label in (("sheet", "A large sheet"), ("junctions", "Its junctions"))]
    capabilities = ["raw_binary@1", "entity_quantity@1", "sheet_geometry@1", "junctions@1", C.POPULATIONS_CAPABILITY]
    shapes = [{"representation_id": "sheet-faces", "entity_id": "sheet", "frame_id": "world", "kind": "surface", "domain_id": "sheet-surface", "origin": SURFACE_SHAPE}]
    view = view_of(run_id, 0.0, 1.0, capabilities=capabilities, detail=invented("A flat square of invented cells, stated as tables, for measuring."), entities=entities, domains=domains, shapes=shapes, streams=[{"stream_id": "sheet", "label": "Every 1/2 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "sheet-time"}]}], tracks=tracks)
    write_run(folder, run_id, view, arrays)
    write_json(folder / C.MANIFEST_FILE, manifest({"id": "measure-sheet-compact", "title": "A large sheet stated as tables (for measuring)", "question": "How large a sheet stated as tables can be written, packed, checked and read?", "description": "Invented cells and junctions, for measuring. Nothing here is a result."}, [{"id": "subject-0", "label": "An invented sheet"}], [run_entry(run_id, "a", "A large sheet", {"cells": n})], capabilities))
    return folder


def bodies_in_medium(out, count=32, cells=(16, 8, 4)):
    """The whole picture (revision 2.0, step 8): `count` bodies in one run that share one field on a grid. All numbers are
    invented, and the level's fall is said to be; lengths in nm, times in s, amounts in amol.

    The run `swimming`, from 0 to 2 s. The bodies are saved every 1/16 s on the stream `bodies` (33 rows); the medium every
    1/4 s on the stream `medium` (9 rows); the drives' settings at each change on the stream `control`.
      * The medium: `level`, a grid of 16 by 8 by 4 cells (x, y, z) of 2,000 nm from (-16,000, -8,000, -4,000), 32-bit
        values: 2 everywhere at 0 s, falling by 0.01 for each amol the bodies take from a cell (invented, and said to be).
        No present mask: the medium is everywhere. Packed with bricks of 4 cells, a brick is 8,000 nm along each axis.
      * The bodies: body-0 to body-31, side by side in 8 rows along y and 4 layers along z, 2,000 nm apart, each starting
        at x = -12,000 and moving along +x at 6,000 nm/s, so that each crosses from one brick of the grid into the next
        (x = -8,000) by 2/3 s; each rolls about its own long axis half a turn a second. A body is a capsule 2,500 long and
        1,000 across (between its ends' centres 1,500, radius 500), along its own +x: its declared shape.
      * Its five turning parts, body-b-part-0 to body-b-part-4, each on a frame hung from the body's by a phase, on the
        moving rod's mounts; part k turns 4 + k turns a second, in reverse while its body's drive is set to reverse. Each
        part's angle is a track of its own, unwrapped. Their state (forward or reverse) is one categorical track of all of
        them, held, sampled at each change.
      * Each body's drive is set to reverse at 0.5 + (b mod 4)/8 s and forward again at 1.25 + (b mod 4)/8 s (a
        categorical track of all the bodies, `drive-setting`); each change is an exact event of the kind
        example.drive_set naming every body that changes then: eight events.
      * Each body records `level-met`, the level at its place (sampled_from the field: the grid's own value at a saved
        time, the straight line between two saved times), `stock`, what it holds (the amount it has taken), and
        `uptake`, an exchange of eight slots with the field, positive from_field: each row after the first it takes
        0.125 amol from each of the 2 by 2 by 2 cells nearest it.
      * Each has a body model (body_model@1): a rod_bacterium, its capsule the cell membrane, its parts flagella that
        leave along +axis standing on their mounts, its level met on the envelope and its parts' state on the filaments.
      * The physical approximations: `swimming`, how the bodies move (pieces in the invented namespace example, and the
        speed and the count as it ran); `response`, a component with no shape that reads the level met and sets the
        drive's setting and the kind of event (a label, reads, sets); `turning-parts`, which reads that setting and sets
        the parts' state; and `uptake`, which reads the field and sets the exchange, the level and the stock.
    One track of each quantity holds every body (a pose of all the bodies and their 32 frames, a level met, a stock, a
    setting, an exchange), so that each entry applies to all of them at once: four entries, not one for each body.

    `count` and `cells` (the maker's --medium-bodies option, never committed) write it with more bodies on a larger grid
    for measuring: 256 bodies in 16 rows and 16 layers on a grid of 128 an axis.
    """
    dt, slow, steps, spacing = 1.0 / 16.0, 0.25, 32, 2000.0
    nx, ny, nz = cells
    folder = out / ("bodies-in-medium" if count == 32 and tuple(cells) == (16, 8, 4) else f"bodies-in-medium-{count}-{nx}")
    rows_y, rows_z = (8, 4) if count == 32 else (16, max(1, count // 16))
    if rows_y * rows_z != count:
        raise ValueError(f"{count} bodies do not fill {rows_y} rows by {rows_z} layers")
    speed, roll_rate, radius, between = 6000.0, math.pi, 500.0, 1500.0
    low = [-nx * spacing / 2.0, -ny * spacing / 2.0, -nz * spacing / 2.0]
    grid = {"shape": [nx, ny, nz], "low": low, "spacing": [spacing] * 3, "values_at": "cell"}
    bodies = [f"body-{b}" for b in range(count)]
    parts = [[f"body-{b}-part-{k}" for k in range(5)] for b in range(count)]
    times = [n * dt for n in range(steps + 1)]
    slow_times = [n * slow for n in range(9)]
    reverse_at = {body: 0.5 + (b % 4) / 8.0 for b, body in enumerate(bodies)}
    forward_at = {body: 1.25 + (b % 4) / 8.0 for b, body in enumerate(bodies)}
    changes = sorted({0.0, 2.0, *reverse_at.values(), *forward_at.values()})

    def start(b):
        row, layer = b % rows_y, b // rows_y
        return [low[0] + 2.0 * spacing, (row - (rows_y - 1) / 2.0) * ny * spacing / rows_y, (layer - (rows_z - 1) / 2.0) * nz * spacing / rows_z]

    def place(b, t):
        x, y, z = start(b)
        return [x + speed * t, y, z]

    def reversed_at(body, t):
        return reverse_at[body] <= t < forward_at[body]

    # The parts' mounts, as the moving rod's (moving_rod): part 0 at the rear end along -x, the others on its side.
    back = math.pi / 4.0
    mounts = [(None, 0.0), (-500.0, 0.0), (-250.0, 2.0 * math.pi / 3.0), (250.0, 4.0 * math.pi / 3.0), (500.0, math.pi)]

    def mount_of(k):
        along, around = mounts[k]
        if along is None:
            return [-(between / 2.0 + radius), 0.0, 0.0], [0.0, -S, 0.0, S]
        normal = (0.0, math.cos(around), math.sin(around))
        axis = (-math.sin(back), normal[1] * math.cos(back), normal[2] * math.cos(back))
        cross = (-axis[1], axis[0], 0.0)
        size = math.hypot(*cross)
        half = math.acos(axis[2]) / 2.0
        return [along, radius * normal[1], radius * normal[2]], [cross[0] / size * math.sin(half), cross[1] / size * math.sin(half), 0.0, math.cos(half)]

    arrays = Arrays("swimming")
    whole = {"start_s": 0.0, "end_s": 2.0, "end_inclusive": True}
    arrays.add("bodies-time", "float64", ["sample"], [len(times)], times, times=times)
    arrays.add("medium-time", "float64", ["sample"], [len(slow_times)], slow_times, times=slow_times)
    arrays.add("control-time", "float64", ["sample"], [len(changes)], changes, times=changes)
    position = [v for t in times for b in range(count) for v in place(b, t)]
    orientation = [v for t in times for _ in range(count) for v in (math.sin(roll_rate * t / 2.0), 0.0, 0.0, math.cos(roll_rate * t / 2.0))]
    arrays.add("body-position", "float64", ["sample", "entity", "xyz"], [len(times), count, 3], position, index_maps={"xyz": list(C.COMPONENT_AXES["xyz"])}, times=times)
    arrays.add("body-orientation", "float64", ["sample", "entity", "xyzw"], [len(times), count, 4], orientation, index_maps={"xyzw": list(C.COMPONENT_AXES["xyzw"])}, times=times)
    # What each body took: 0.125 amol from each cell of its block in each row after the first.
    taken_each = 0.125

    def met(body, t0, t1):
        return [(cell, taken_each) for cell in block_of(place(bodies.index(body), t1), grid)]

    cells_flat, amounts, mask = exchange_rows(times, bodies, 8, met, lambda body, t: True, lambda body: 0)
    arrays.add("uptake-cell", "uint32", ["sample", "entity", "slot"], [len(times), count, 8], cells_flat, times=times)
    arrays.add("uptake-amount", "float64", ["sample", "entity", "slot"], [len(times), count, 8], amounts, times=times)
    arrays.add("uptake-valid", "uint8", ["sample", "entity"], [len(times), count], mask, times=times)
    # The level falls by 0.01 for each amol taken from a cell, up to each saved time of the medium (invented).
    taken = {}  # cell -> [(time, amount)]
    for row, t in enumerate(times):
        for b in range(count):
            if not mask[row * count + b]:
                continue
            for slot in range(8):
                n = (row * count + b) * 8 + slot
                taken.setdefault(cells_flat[n], []).append((t, amounts[n]))
    falls = {cell: [sum(a for time, a in got if time <= s) for s in slow_times] for cell, got in taken.items()}
    width = nx * ny * nz
    level_values = list(array("f", [2.0 - 0.01 * falls[c][row] if c in falls else 2.0 for row in range(len(slow_times)) for c in range(width)]))
    arrays.add("level-values", "float32", ["sample", *C.GRID_AXES], [len(slow_times), nz, ny, nx], level_values, times=slow_times)
    policy = {"value": "linear", "max_gap_s": slow, "basis": "Invented: each cell's level changes at a constant rate between saved times"}
    field = {"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world", "quantity": {"meaning": "The level of a substance in the medium, the mean over each cell", "unit": "uM", "role": "state"}, "epochs": [{"epoch_id": "g0", "start_s": 0.0, "end_s": None, "grid": grid}]}
    met_values = [grid_met(field, grid, level_values, None, None, slow_times, policy, place(b, t), t) for t in times for b in range(count)]
    arrays.add("level-met-values", "float64", ["sample", "entity"], [len(times), count], met_values, times=times)
    held = [taken_each * 8 * row for row in range(len(times)) for _ in range(count)]
    arrays.add("stock-values", "float64", ["sample", "entity"], [len(times), count], held, times=times)
    arrays.add("drive-setting-values", "uint8", ["sample", "entity"], [len(changes), count], [1 if reversed_at(body, s) else 0 for s in changes for body in bodies], times=changes)
    arrays.add("part-state-values", "uint8", ["sample", "entity"], [len(changes), 5 * count], [1 if reversed_at(body, s) else 0 for s in changes for body in bodies for _ in range(5)], times=changes)
    frames = [{"frame_id": f"{body}-frame", "parent_frame_id": "world", "pose_track_id": "body-pose", "origin": INVENTED} for body in bodies]
    entities = [{"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": ALWAYS}]
    entities += [{"id": body, "label": f"Body {b + 1}", "type": "example.body", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": f"{body}-frame"} for b, body in enumerate(bodies)]
    sized = {**INVENTED, "says": "Invented numbers: the body's length and width, as a model that has a body would state them."}
    shapes = [{"representation_id": f"{body}-shape", "entity_id": body, "frame_id": f"{body}-frame", "kind": "capsule", "axis": [1.0, 0.0, 0.0], "length": between, "radius": radius, "origin": sized} for body in bodies]
    smooth = "Invented: a constant rate between samples"
    tracks = [
        {"track_id": "body-pose", "kind": "rigid_pose", "label": "Where each body is", "entity_ids": bodies, "frame_ids": [f"{body}-frame" for body in bodies], "parent_frame_id": "world", "stream_id": "bodies", "segments": [{"segment_id": "s0", "arrays": {"position": "body-position", "orientation": "body-orientation"}, "interpolation": {"position": "linear", "orientation": "slerp", "max_gap_s": dt, "basis": "Invented: a constant velocity and a constant roll"}}], "origin": INVENTED},
    ]
    relationships, models = [], []
    for b, body in enumerate(bodies):
        for k, part in enumerate(parts[b]):
            mount, turn = mount_of(k)
            frames.append({"frame_id": f"{part}-frame", "parent_frame_id": f"{body}-frame", "phase_attachment": {"track_id": f"{part}-phase", "axis_in_mount": [0.0, 0.0, 1.0], "mount": {"position": mount, "orientation": turn}, "rest": dict(IDENTITY)}, "origin": {**INVENTED, "says": "Invented numbers: the mount and its axis, as a model that has them would state them."}})
            entities.append({"id": part, "label": f"Turning part {k + 1} of body {b + 1}", "type": "example.turning_part", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": f"{part}-frame"})
            rate, angle, phase = 2.0 * math.pi * (4 + k), 0.0, []
            for n, time in enumerate(times):
                phase.append(angle)
                angle += (-rate if reversed_at(body, time) else rate) * dt
            arrays.add(f"{part}-phase-values", "float64", ["sample", "entity"], [len(times), 1], phase, times=times)
            tracks.append({"track_id": f"{part}-phase", "kind": "phase", "label": f"Angle of turning part {k + 1} of body {b + 1}", "entity_ids": [part], "unit": "rad", "unwrapped": True, "stream_id": "bodies", "direction_words": WORDS, "zero_definition": "The part's angle at the first sample", "segments": [{"segment_id": "s0", "arrays": {"value": f"{part}-phase-values"}, "interpolation": {"value": "phase_linear", "max_gap_s": dt, "basis": smooth}}], "origin": INVENTED})
            relationships.append({"kind": "part_of", "from": part, "to": body, "intervals": [{"start_s": 0.0, "end_s": None}]})
        models.append({
            "body_model_id": f"{body}-model", "entity_id": body, "kind": "rod_bacterium",
            "origin": {"kind": "illustrative", "says": "Invented numbers: the body is drawn as a rod-shaped bacterium for context."},
            "ports": {
                "pose": {"frame_id": f"{body}-frame"},
                "shape": {"representation_id": f"{body}-shape", "stands_for": "cell_membrane"},
                "turning": [{"entity_id": part, "frame_id": f"{part}-frame", "role": "flagellum", "leaves": "+axis", "foot": "mount", "state_track_id": "part-state"} for part in parts[b]],
                "places": [{"track_id": "level-met", "place": "envelope", "display": "tint"}, {"track_id": "part-state", "place": "filament", "display": "tint"}],
            },
        })
    every_part = [part for row in parts for part in row]
    tracks += [
        {"track_id": "level-samples", "kind": "field", "label": "The level, saved", "field_id": "level", "entity_ids": ["medium"], "stream_id": "medium", "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": {"value": "level-values"}, "interpolation": policy}], "origin": INVENTED},
        {"track_id": "level-met", "kind": "quantity", "label": "The level each body met", "entity_ids": bodies, "stream_id": "bodies", "quantity": {"meaning": "The level of the medium at the body's place", "unit": "uM", "role": "state", "sampled_from": {"field_id": "level"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "level-met-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": smooth}}], "origin": INVENTED},
        {"track_id": "stock", "kind": "quantity", "label": "What each body holds", "entity_ids": bodies, "stream_id": "bodies", "quantity": {"meaning": "The amount of the substance each body has taken from the medium", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "stock-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": smooth}}], "origin": INVENTED},
        {"track_id": "uptake", "kind": "exchange", "label": "What each body took from the level", "field_id": "level", "entity_ids": bodies, "stream_id": "bodies", "amount": {"meaning": "The amount of the substance moved between a body and a cell", "unit": "amol", "positive": "from_field"}, "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": {"cell": "uptake-cell", "amount": "uptake-amount", "validity": "uptake-valid"}, "interpolation": {"cell": "sample_only", "amount": "sample_only"}}], "origin": INVENTED},
        {"track_id": "drive-setting", "kind": "quantity", "label": "Each body's drive", "entity_ids": bodies, "stream_id": "control", "quantity": {"meaning": "Which way each body's drive is set to turn its parts", "unit": "1", "role": "categorical", "categories": {"0": "forward", "1": "reverse"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "drive-setting-values"}, "interpolation": {"value": "hold"}}], "origin": SET},
        {"track_id": "part-state", "kind": "quantity", "label": "Turning state", "entity_ids": every_part, "stream_id": "control", "quantity": {"meaning": "Which way each turning part is set to turn", "unit": "1", "role": "categorical", "categories": {"0": "forward", "1": "reverse"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "part-state-values"}, "interpolation": {"value": "hold"}}], "origin": SET},
    ]
    events = []
    for n, s in enumerate(changes[1:-1]):
        reversing = [body for body in bodies if reverse_at[body] == s]
        changing = reversing or [body for body in bodies if forward_at[body] == s]
        broken = [{"track_id": "drive-setting", "continuous": False}, {"track_id": "part-state", "continuous": False}]
        words = ("forward", "reverse") if reversing else ("reverse", "forward")
        events.append({"event_id": f"drive-set-{n}", "kind": "example.drive_set", "label": f"{len(changing)} bodies set their drives to {words[1]}", "timing": {"kind": "exact", "time_s": s, "sequence": 0}, "entity_ids": changing, "origin": SET, "state_change": {"from": words[0], "to": words[1]}, "continuity": broken, "source_resolution_s": dt})
    phases = [f"{part}-phase" for part in every_part]
    physical = [
        {"id": "swimming", "label": "How each body moves", "applies_to": {"entities": bodies, "tracks": ["body-pose"]}, "says": "Invented: each body moves along +x at a set speed and rolls about its own long axis half a turn a second.", "resolved": ["Each body's place and turn"], "eliminated": ["What drives a body forward", "Its thermal motion"],
         "pieces": [{"id": "example.model.swimmers@1", "role": "model"}, {"id": "example.law.constantSpeed@1", "role": "law"}],
         "parameters": [{"parameter_id": "speed_nm_s", "value": speed, "source": "Invented: the speed every body is set to"}, {"parameter_id": "bodies", "value": count, "source": "Invented: the bodies in the picture"}]},
        {"id": "response", "label": "The response to the level met", "applies_to": {"entities": bodies, "tracks": ["drive-setting"]}, "says": "Invented: each body sets its drive to reverse for three quarters of a second, at a time set by its row, and says each change as an event; said to answer the level it met, which no rule here works out.", "resolved": ["The drive's setting"], "eliminated": ["The chain of reactions a response stands for"],
         "reads": {"tracks": ["level-met"]}, "sets": {"tracks": ["drive-setting"], "event_kinds": ["example.drive_set"]}, "pieces": [{"id": "example.law.levelResponse@1", "role": "law"}]},
        {"id": "turning-parts", "label": "The turning parts", "applies_to": {"entities": every_part, "tracks": [*phases, "part-state"]}, "says": "Invented: each turning part turns at its own rate, in reverse while its body's drive is set so.", "resolved": ["Each part's angle and state"],
         "reads": {"tracks": ["drive-setting"]}, "sets": {"tracks": ["part-state"]}, "pieces": [{"id": "example.kind.turningPart@1", "role": "kind"}]},
        {"id": "uptake", "label": "What the bodies take", "applies_to": {"tracks": ["uptake", "level-samples", "stock"]}, "says": "Invented: each body takes 0.125 amol from each of the cells nearest it each sixteenth of a second, and the level of a cell falls by 0.01 for each amol taken from it (said to, not solved).", "resolved": ["What each body takes", "The level of each cell"], "eliminated": ["How the substance spreads in the medium"],
         "reads": {"fields": ["level"]}, "sets": {"tracks": ["uptake", "level-samples", "stock"]}, "pieces": [{"id": "example.operator.uptake@1", "role": "operator"}]},
    ]
    capabilities = ["raw_binary@1", "rigid_pose@1", "phase_attachment@1", "entity_quantity@1", "events@1", C.FIELD_GRID_CAPABILITY, C.FIELD_EXCHANGE_CAPABILITY, C.BODY_MODEL_CAPABILITY]
    view = view_of(
        "swimming", 0.0, 2.0, capabilities=capabilities,
        detail=invented("The bodies move at a set speed, turn their parts, and take from a medium whose level falls where they take from it.", physical=physical),
        frames=frames, entities=entities, shapes=shapes, relationships=relationships, fields=[field],
        streams=[
            {"stream_id": "bodies", "label": "The bodies, every 1/16 s", "segments": [{"segment_id": "s0", "support": whole, "time": "bodies-time"}]},
            {"stream_id": "medium", "label": "The medium, every 1/4 s", "segments": [{"segment_id": "s0", "support": whole, "time": "medium-time"}]},
            {"stream_id": "control", "label": "The drives' settings, at each change", "segments": [{"segment_id": "s0", "support": whole, "time": "control-time"}]},
        ],
        tracks=tracks, events="events.json",
    )
    view["body_models"] = models
    write_run(folder, "swimming", view, arrays, events=events)
    runs = [run_entry("swimming", "swimming", f"{count} bodies in a medium", {"bodies": count, "speed_nm_s": speed, "sample_interval_s": dt})]
    # How the picture is best first shown (revision 2.0, step 7): at 1 s, while some drives are set to reverse, from above
    # the medium, the first body kept in the middle and coloured by the level it met, and two charts of the first body:
    # the level it met, and what it holds. With the four additions to an opening (approved 10 December 2026), the package
    # asks to open on its own whole picture: the medium's level seen through as a volume, what every body took from it,
    # every body's trail with the first body's standing out, and the first body's card open. The variant of many bodies
    # (--medium-bodies) carries the same.
    hints = hinted(folder, {
        "says": "Opens at 1 s, from above the medium, on the first body: the medium's level seen through, what every body took from it, every body's trail, and the first body's card.",
        "opening": {"run_ids": ["swimming"], "time_s": 1.0, "camera_preset_id": "above", "centre_on": "body-0", "colour_by": {"track_id": "level-met"}, "fields": [{"field_id": "level", "drawn": ["volume"]}], "exchange": {"track_id": "uptake"}, "trails_of": "body-0", "select": "body-0"},
        "charts": [
            {"chart_id": "level-met", "label": "The level the first body met", "kind": "line", "series": [{"track_id": "level-met", "entity_id": "body-0"}]},
            {"chart_id": "stock", "label": "What the first body holds", "series": [{"track_id": "stock", "entity_id": "body-0"}]},
        ],
        "camera_presets": [{"preset_id": "above", "label": "From above the medium", "frame_id": "world", "position": [0.0, 0.0, 40000.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]}],
    })
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-bodies-in-medium", "title": "Bodies in a medium (conformance fixture)", "question": "Does a package hold the whole picture: many bodies, each with its parts, its model and what it takes from a medium they share?", "description": "Invented bodies move through an invented medium, turn their parts, set their drives and take from the medium, whose level falls where they take from it."},
            [{"id": "subject-0", "label": "Invented bodies in an invented medium"}],
            runs,
            capabilities,
            presentation=hints,
        ),
    )
    return folder


FIXTURES = {"many-turns": many_turns, "driven-shaft": driven_shaft, "gaps": gaps, "body-with-part": body_with_part, "heading": heading, "lives": lives, "two-clocks": two_clocks, "interval": interval, "curve": curve, "sheet": sheet, "surface": surface, "forms": forms, "junctions": junctions, "flat-epochs": flat_epochs, "moving-rod": moving_rod, "schematic-mounts": schematic_mounts, "comparisons": comparisons, "field-rule": field_rule, "populations": populations, "junctions-compact": junctions_compact, "field-grid": field_grid, "field-exchange": field_exchange, "bodies-in-medium": bodies_in_medium}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", nargs="?", help="the folder the fixtures are written under")
    parser.add_argument("--only", nargs="+", choices=sorted(FIXTURES), help="write these fixtures only")
    parser.add_argument("--list", action="store_true", help="name the fixtures and write nothing")
    parser.add_argument("--members", type=int, help="write the fixture populations alone, its larger epoch holding this many members (at least 7; 2000, or 524288 for the limit), into OUT/populations-<members>, for measuring: it is never committed")
    parser.add_argument("--grid", help="write the run solved of the fixture field-grid alone, its level on a grid of this many cells along each axis (128 or 256), or along x, y and z (128x128x64), into OUT/field-grid-<cells>, for measuring; never committed")
    parser.add_argument("--saved", type=int, default=3, help="with --grid: the saved times (at least 2)")
    parser.add_argument("--cells", type=int, help="write a large sheet stated as tables alone, about this many cells (a square; 20000, or 524288 for the limit), into OUT/sheet-compact-<cells>, for measuring: it is never committed")
    parser.add_argument("--medium-bodies", type=int, help="write the fixture bodies-in-medium alone with this many bodies (a multiple of 16) on a grid of 128 cells an axis, into OUT/bodies-in-medium-<bodies>-128, for measuring: it is never committed")
    parser.add_argument("--bodies", type=int, help="write the run taken of the fixture field-exchange alone, its exchange of this many bodies of 8 slots each (32768 for 2**15), into OUT/field-exchange-<bodies>, for measuring: it is never committed")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(f"{name}  {FIXTURES[name].__doc__.strip().splitlines()[0]}" for name in sorted(FIXTURES)))
        return 0
    if not args.out:
        parser.error("OUT is needed")
    out = Path(args.out)
    if args.members is not None:
        if args.only or not 7 <= args.members <= C.POPULATION_LIMIT:
            parser.error(f"--members writes the fixture populations alone, at 7 to {C.POPULATION_LIMIT} members")
        print(json.dumps({"out": out.name, "fixtures": {"populations": populations(out, args.members).name}}))
        return 0
    if args.grid is not None:
        parts = args.grid.split("x")
        cells = [int(part) for part in parts] if all(part.isdigit() for part in parts) else []
        cells = cells * 3 if len(cells) == 1 else cells
        if args.only or args.members is not None or args.cells is not None or len(cells) != 3 or min(cells) < 2 or args.saved < 2:
            parser.error("--grid writes the run solved of field-grid alone, of at least 2 cells along each axis (N, or NXxNYxNZ) and 2 saved times")
        print(json.dumps({"out": out.name, "fixtures": {"field-grid": field_grid(out, cells, args.saved).name}}))
        return 0
    if args.medium_bodies is not None:
        if args.only or args.members is not None or args.grid is not None or args.cells is not None or args.bodies is not None or args.medium_bodies < 16 or args.medium_bodies % 16:
            parser.error("--medium-bodies writes bodies-in-medium alone, of a multiple of 16 bodies")
        print(json.dumps({"out": out.name, "fixtures": {"bodies-in-medium": bodies_in_medium(out, args.medium_bodies, (128, 128, 128)).name}}))
        return 0
    if args.bodies is not None:
        if args.only or args.members is not None or args.grid is not None or args.cells is not None or args.bodies < 1:
            parser.error("--bodies writes the run taken of field-exchange alone, of at least one body")
        print(json.dumps({"out": out.name, "fixtures": {"field-exchange": field_exchange(out, args.bodies).name}}))
        return 0
    if args.cells is not None:
        if args.only or args.members is not None or not 4 <= args.cells <= C.POPULATION_LIMIT:
            parser.error(f"--cells writes a large sheet alone, of 4 to {C.POPULATION_LIMIT} cells")
        print(json.dumps({"out": out.name, "fixtures": {"sheet-compact": large_sheet(out, args.cells).name}}))
        return 0
    written = {name: FIXTURES[name](out).name for name in (args.only or sorted(FIXTURES))}
    print(json.dumps({"out": out.name, "fixtures": written}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
