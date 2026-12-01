"""The packages the spatial view's own checks write for themselves (tests/spatial_view.test.mjs and tools/check_spatial.mjs,
through tools/lib/spatial_test_packages.mjs), beside the conformance fixtures, with the fixture tool's own functions
(tools/make_replay_fixtures.py). Each is a source package; the checks pack it. The numbers are invented and say so.

    python3 -I tools/lib/spatial_test_packages.py OUT NAME...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_replay_fixtures as F  # noqa: E402


def lined_up(out):
    """Two runs of one body whose value is nought until a switch and then rises by 8 a second, sampled every 1/8 s from 0
    to 1 s; the switch, an exact event, at 0.25 s in one run and at 0.5 s in the other. The fixture tool's two-run packages
    have their events at one time in both runs, and lining two runs up at an event needs two."""
    folder, runs, dt = out / "lined-up", [], 1.0 / 8.0
    for run_id, at in (("early", 0.25), ("late", 0.5)):
        times = [n * dt for n in range(9)]
        arrays = F.Arrays(run_id)
        arrays.add("value-time", "float64", ["sample"], [9], times, times=times)
        arrays.add("value-values", "float64", ["sample", "entity"], [9, 1], [8.0 * max(0.0, t - at) for t in times], index_maps={"entity": ["body-0"]}, times=times)
        view = F.view_of(
            run_id,
            0.0,
            1.0,
            capabilities=["raw_binary@1", "entity_quantity@1", "events@1"],
            detail=F.invented("The value is nought until the switch, then rises by 8 a second."),
            entities=[{"id": "body-0", "label": "Body", "type": "example.body", "instance_kind": "individual", "lifetime": F.ALWAYS}],
            shapes=[{"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "world", "kind": "sphere", "radius": 2.0, "origin": F.DRAWN}],
            streams=[{"stream_id": "values", "label": "Every 1/8 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "value-time"}]}],
            tracks=[F.quantity_track("body-value", "values", "A value", "An invented value that rises from the switch", "1", "state", [{"segment_id": "s0", "arrays": {"value": "value-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}], entity="body-0")],
            events=[{"event_id": "switched", "kind": "example.switched", "label": "The switch", "timing": {"kind": "exact", "time_s": at, "sequence": 0}, "entity_ids": ["body-0"], "origin": F.SET}],
        )
        F.write_run(folder, run_id, view, arrays)
        runs.append(F.run_entry(run_id, run_id, f"Switched at {at:g} s", {"switch_s": at}))
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-lined-up", "title": "Two switches (a test's own package)", "question": "Do two runs line up at their switch?", "description": "An invented value rises from a switch, at two times. Nothing here is a result."}, [{"id": "subject-0", "label": "An invented body"}], runs, ["raw_binary@1", "entity_quantity@1", "events@1"]))
    return folder


PACKAGES = {"lined-up": lined_up}


def main(argv):
    out, names = Path(argv[0]), argv[1:]
    for name in names:
        PACKAGES[name](out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
