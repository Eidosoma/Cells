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
import json
import math
import sys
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


class Arrays:
    """The arrays of one source run: collected as flat lists in C order, then written as one raw little-endian file
    with its index (cells.source_arrays@2)."""

    def __init__(self, run_id):
        self.run_id = run_id
        self.items = []

    def add(self, array_id, dtype, axes, shape, values, *, index_maps=None, times=None):
        """One array. `times` are the times of its rows where axis zero is `sample`: its chunk states their bounds."""
        if len(values) != math.prod(shape):
            raise ValueError(f"{array_id}: {len(values)} values for the shape {shape}")
        self.items.append({"array_id": array_id, "dtype": dtype, "axes": list(axes), "shape": list(shape), "values": values, "index_maps": index_maps or {}, "times": times})
        return array_id

    def write(self, folder, resource="data/native-0000.bin"):
        """Write the data file under `folder` and return the index document."""
        raw, arrays = bytearray(), {}
        for item in self.items:
            code, size = C.DTYPES[item["dtype"]]
            packed = array(code, item["values"])
            if sys.byteorder != "little":
                packed.byteswap()
            raw += bytes(-len(raw) % C.RESOURCE_ALIGN)
            chunk = {"source": {"kind": "raw", "resource": resource, "byte_offset": len(raw), "byte_length": len(packed) * size}, "row_start": 0, "row_count": item["shape"][0]}
            if item["times"] is not None:
                chunk["time_min_s"], chunk["time_max_s"] = item["times"][0], item["times"][-1]
            raw += packed.tobytes()
            arrays[item["array_id"]] = {"array_id": item["array_id"], "dtype": item["dtype"], "byte_order": C.BYTE_ORDER, "order": C.ARRAY_ORDER, "shape": item["shape"], "axes": item["axes"], "index_maps": item["index_maps"], "chunks": [chunk]}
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
DRAWN = {"kind": "illustrative", "says": "Drawn for context. No state of a model is behind it."}


# ---------------------------------------------------------------- the fixtures


def many_turns(out):
    """A shaft on a body that turns a quarter turn each sample for 200 turns, then turns back for 100.

    One stream, one segment: the phase is continuous at the reversal. The sample times are n/1024 s and the phase is
    n times a quarter turn, so a reader's answers can be written down by hand: at sample 1 the shaft's frame is turned
    a quarter turn, right-handed, about its mount's +z.
    """
    run_id, dt, quarter = "turns-a", 1.0 / 1024.0, math.pi / 2.0
    forward, back = 800, 400
    steps = list(range(forward + 1)) + [forward - k for k in range(1, back + 1)]
    times = [n * dt for n in range(len(steps))]
    phase = [k * quarter for k in steps]
    end = times[-1]

    arrays = Arrays(run_id)
    arrays.add("shaft-time", "float64", ["sample"], [len(times)], times, times=times)
    arrays.add("shaft-phase-values", "float64", ["sample", "entity"], [len(times), 1], phase, index_maps={"entity": ["shaft-0"]}, times=times)

    view = {
        "format": C.VIEW_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "run_id": run_id,
        "time": {"origin": "The first sample of the invented schedule", "start_s": 0.0, "end_s": end},
        "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": end}]},
        "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": C.QUATERNION_ORDER},
        "frames": [
            {"frame_id": "body-frame", "parent_frame_id": "world", "static": IDENTITY, "origin": DRAWN},
            {
                "frame_id": "shaft-frame",
                "parent_frame_id": "body-frame",
                "phase_attachment": {"track_id": "shaft-phase", "axis_in_mount": [0.0, 0.0, 1.0], "mount": {"position": [10.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}, "rest": {"position": [1.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}},
                "origin": {**DRAWN, "says": "The mount and its axis are drawn for context: the direction drawn is a convention of the picture."},
            },
        ],
        "entities": [
            {"id": "body-0", "label": "Body", "type": "example.body", "instance_kind": "context", "lifetime": ALWAYS, "frame_id": "body-frame"},
            {"id": "shaft-0", "label": "Shaft", "type": "example.shaft", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": "shaft-frame"},
        ],
        "relationships": [{"kind": "part_of", "from": "shaft-0", "to": "body-0", "intervals": [{"start_s": 0.0, "end_s": None}]}],
        "representations": [
            {"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "body-frame", "kind": "sphere", "radius": 8.0, "origin": DRAWN},
            {"representation_id": "shaft-shape", "entity_id": "shaft-0", "frame_id": "shaft-frame", "kind": "capsule", "axis": [0.0, 0.0, 1.0], "length": 6.0, "radius": 0.5, "origin": DRAWN},
            {"representation_id": "shaft-mark", "entity_id": "shaft-0", "frame_id": "shaft-frame", "kind": "marker", "position": [0.5, 0.0, 0.0], "origin": DRAWN},
        ],
        "streams": [{"stream_id": "shaft", "label": "Shaft, every sample", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": end, "end_inclusive": True}, "time": "shaft-time"}]}],
        "tracks": [
            {
                "track_id": "shaft-phase",
                "kind": "phase",
                "label": "Shaft angle",
                "entity_ids": ["shaft-0"],
                "unit": "rad",
                "unwrapped": True,
                "stream_id": "shaft",
                "direction_words": {"positive": "counter-clockwise", "negative": "clockwise", "seen_from": "the positive end of the mount axis"},
                "zero_definition": "The shaft's angle at the first sample",
                "segments": [{"segment_id": "s0", "arrays": {"value": "shaft-phase-values"}, "interpolation": {"value": "phase_linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples, with the reversal on a sample"}}],
                "origin": INVENTED,
            }
        ],
        "events": [],
        "provenance": {"reference": "evidence.json"},
        "unavailable": [],
        "required_capabilities": ["raw_binary@1", "phase_attachment@1"],
        "optional_capabilities": [],
    }

    folder = out / "many-turns"
    write_json(folder / "runs" / run_id / "source_arrays.json", arrays.write(folder / "runs" / run_id))
    write_json(folder / "runs" / run_id / "view.json", view)
    write_json(folder / "runs" / run_id / "evidence.json", evidence(run_id))
    write_json(
        folder / C.MANIFEST_FILE,
        manifest(
            {"id": "fixture-many-turns", "title": "Many turns (conformance fixture)", "question": "Does a recorded angle keep its whole turns and its reversal?", "description": "An invented shaft turns a quarter turn each sample for 200 turns, then turns back for 100. Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented shaft on an invented body"}],
            [run_entry(run_id, "a", "A quarter turn each sample", {"quarter_turns_forward": forward, "quarter_turns_back": back, "sample_interval_s": dt})],
            ["raw_binary@1", "phase_attachment@1"],
        ),
    )
    return folder


FIXTURES = {"many-turns": many_turns}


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
