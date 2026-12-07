#!/usr/bin/env python3
"""Write the conformance fixtures of the spatial replay contract, v2: small source packages with invented numbers.

    python3 -I tools/make_replay_fixtures.py OUT [--only NAME ...] [--list]

Each fixture is one source package (cells.experiment_package@2, level "source") in OUT/NAME, written to the same
bytes every time. No engine runs: every number is invented, every package says so (`example`), and nothing in one is
a result. The fixtures are what the packager (tools/pack_replay.py), the two validators and the reader's tests read.

The contract is schema/SPATIAL_REPLAY.md, frozen at revision 1.6 of docs/spatial_replay_v2/SPECIFICATION.md.
Standard library only.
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
    (cells.source_arrays@2). The file is raw little-endian values, or an .npz of one member for each array, as a
    run that saves with NumPy writes."""

    def __init__(self, run_id):
        self.run_id = run_id
        self.items = []

    def add(self, array_id, dtype, axes, shape, values, *, index_maps=None, times=None):
        """One array. `times` are the times of its rows where axis zero is `sample`: its chunk states their bounds."""
        if len(values) != math.prod(shape):
            raise ValueError(f"{array_id}: {len(values)} values for the shape {shape}")
        self.items.append({"array_id": array_id, "dtype": dtype, "axes": list(axes), "shape": list(shape), "values": values, "index_maps": index_maps or {}, "times": times})
        return array_id

    def write(self, folder, kind="raw"):
        """Write the data file under `folder` and return the index document. A run with no array has no data file."""
        if not self.items:
            return {"format": C.SOURCE_ARRAYS_FORMAT, "schema_version": C.SCHEMA_VERSION, "run_id": self.run_id, "arrays": {}, "resources": {}}
        resource = "data/native-0000.bin" if kind == "raw" else "data/native-0000.npz"
        raw, arrays, members = bytearray(), {}, []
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


def manifest(experiment, subjects, runs, capabilities, refused=None):
    """A source manifest of a fixture: its words, its runs (and the picks a check refused, where there are any), and that
    its numbers are invented."""
    data = {
        "format": C.PACKAGE_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "level": "source",
        "experiment": {**experiment, "status": "Conformance fixture with invented numbers: not a run of any experiment", "judgement": {"judged": False}},
        "example": {"says": C.EXAMPLE_SAYS, "made_by": MADE_BY},
        "subjects": subjects,
        "runs": runs,
        "provenance": {"made_by": MADE_BY, "engine": None, "says": "Written by the viewer's fixture tool. No engine ran."},
        "visibility": "public",
        "licence": LICENCE,
        "required_capabilities": capabilities,
        "optional_capabilities": [],
        "created_utc": MADE,
    }
    if refused is not None:
        data["refused"] = refused
    return data


def run_entry(run_id, case_id, label, parameters):
    return {"run_id": run_id, "case_id": case_id, "label": label, "view": f"runs/{run_id}/view.json", "source_arrays": f"runs/{run_id}/source_arrays.json", "parameters": parameters}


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


def view_of(run_id, start, end, *, capabilities, streams, tracks, detail, frames=(), entities=(), relationships=(), shapes=(), events=(), completion=None, domains=()):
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
    """One run's files: its arrays and their index, its view, its evidence, and its events where they are a file."""
    write_json(folder / "runs" / run_id / "source_arrays.json", arrays.write(folder / "runs" / run_id, kind))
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


def driven_detail(dt):
    """The driven shaft's three declarations of detail, each list filled: what its invented numbers follow, how they
    were kept, and how they are drawn. Between them they apply to the run, to tracks, to an entity and to shapes."""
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
    return invented("The speed is the torque over the drag; the angle, the work and the heat follow from it.", recording=kept, rendering=drawn, physical=[rule])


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
            detail=driven_detail(dt),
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
    refused = {"run_id": "refused", "case_id": "refused-by-check", "file": "runs/refused/REFUSED.json"}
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
    capabilities = ["raw_binary@1", "rigid_pose@1", "phase_attachment@1", "entity_quantity@1", "events@1"]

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


FIXTURES = {"many-turns": many_turns, "driven-shaft": driven_shaft, "gaps": gaps, "body-with-part": body_with_part, "heading": heading, "lives": lives, "two-clocks": two_clocks, "interval": interval, "curve": curve, "moving-rod": moving_rod, "schematic-mounts": schematic_mounts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", nargs="?", help="the folder the fixtures are written under")
    parser.add_argument("--only", nargs="+", choices=sorted(FIXTURES), help="write these fixtures only")
    parser.add_argument("--list", action="store_true", help="name the fixtures and write nothing")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(f"{name}  {FIXTURES[name].__doc__.strip().splitlines()[0]}" for name in sorted(FIXTURES)))
        return 0
    if not args.out:
        parser.error("OUT is needed")
    out = Path(args.out)
    written = {name: FIXTURES[name](out).name for name in (args.only or sorted(FIXTURES))}
    print(json.dumps({"out": out.name, "fixtures": written}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
