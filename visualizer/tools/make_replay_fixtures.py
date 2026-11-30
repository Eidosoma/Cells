#!/usr/bin/env python3
"""Write the conformance fixtures of the spatial replay contract, v2: small source packages with invented numbers.

    python3 -I tools/make_replay_fixtures.py OUT [--only NAME ...] [--list]

Each fixture is one source package (cells.experiment_package@2, level "source") in OUT/NAME, written to the same
bytes every time. No engine runs: every number is invented, every package says so (`example`), and nothing in one is
a result. The fixtures are what the packager (tools/pack_replay.py), the two validators and the reader's tests read.

DRAFT: the contract is docs/spatial_replay_v2/SPECIFICATION.md, and its source side still awaits the engine lead's
agreement. Standard library only.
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
        """Write the data file under `folder` and return the index document."""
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


def manifest(experiment, subjects, runs, capabilities):
    """A source manifest of a fixture: its words, its runs, and that its numbers are invented."""
    return {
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


def view_of(run_id, start, end, *, capabilities, streams, tracks, frames=(), entities=(), relationships=(), shapes=(), events=(), completion=None):
    """A run's view with every section the contract asks for."""
    return {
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
        "streams": list(streams),
        "tracks": list(tracks),
        "events": events if isinstance(events, str) else list(events),
        "provenance": {"reference": "evidence.json"},
        "unavailable": [],
        "required_capabilities": capabilities,
        "optional_capabilities": [],
    }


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


def quantity_track(track_id, stream_id, label, meaning, unit, role, entries, *, sign=None, origin=INVENTED, categories=None):
    quantity = {"meaning": meaning, "unit": unit, "role": role}
    if sign:
        quantity["sign"] = sign
    if categories:
        quantity["categories"] = categories
    return {"track_id": track_id, "kind": "quantity", "label": label, "entity_ids": ["shaft-0"], "stream_id": stream_id, "quantity": quantity, "segments": entries, "origin": origin}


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


def driven_shaft(out):
    """A shaft driven by a torque that is set, reversed and stopped, in two arms that differ in the drag alone.

    The numbers are invented and follow one rule, speed = torque / drag, so that every answer can be written down by
    hand. The torque is 64 pN nm until 2 s, -64 until 3 s, then 0. The speed jumps at each change, so the mechanics
    stream is cut there into three segments, each of the first two ending in a left-limit sample; the angle and the
    energies go on unbroken. The torque itself is a held value with a sample at each change and one at the end, and
    each change is an exact event. The second arm is saved as an .npz, as a run that saves with NumPy writes.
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
            for name, values in rows.items():
                key = arrays.add(f"{name}-s{g}", "float64", ["sample", "entity"], [len(times), 1], values, index_maps={"entity": ["shaft-0"]}, times=times)
                policy = {"value": "phase_linear" if name == "phase" else "linear", "max_gap_s": dt, "basis": "Invented: each value changes at a constant rate between two changes of the torque"}
                entries[name].append({"segment_id": f"s{g}", "arrays": {"value": key}, "interpolation": policy})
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
    """Three runs of one quantity with something missing: masked samples, a run that stopped early, a run that failed.

    The quantity is n at sample n (times n/8 s), kept twice: on a track that interpolates and on a track that holds.
    Samples 3 and 4 are masked in the first run. The second run was to last 1 s and stopped at 0.5 s; the third
    failed at 0.25 s. Neither says more than it recorded.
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
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-gaps", "title": "Gaps (conformance fixture)", "question": "Does what is missing stay missing?", "description": "One invented value in three runs: with two samples masked, stopped early, and failed. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented value on an invented shaft"}],
            runs,
            ["raw_binary@1", "entity_quantity@1"],
        ),
    )
    return folder


FIXTURES = {"many-turns": many_turns, "driven-shaft": driven_shaft, "gaps": gaps}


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
