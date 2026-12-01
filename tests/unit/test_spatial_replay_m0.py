"""The recorder is passive on Milestone 0's world (validation/spatial_replay/m0_rotor.py).

SPECIFICATION.md, section 16.1 (producer neutrality), shown once on the engine's own run; the
recorder's other claims are held without a run (test_spatial_replay_recorder.py). One arm of the
free rotor is run once in this process, and recorded after it has returned:
1. Recording changes nothing the run holds or saves. The result's arrays after recording are, bit
   for bit, the ones it held before; and what write_run saves of the result after recording is
   what it saved before: every array of trajectory.npz and every diagnostic. The comparison
   itself is shown to catch one changed bit.
2. The package's arrays are the result's own, compared directly in NumPy at the index's offsets,
   against rows taken here from the result by its own times (never through the recorder's
   cutting): the angle, the work and the heat in both rows at a change, the speed's saved row in
   the later segment and its left limit masked, the torque at each change and at the end.
3. The validator passes the package and refuses a planted breach of a copy of it: an event moved
   one ulp off the change it records (event.boundary).

One run is enough for claim 1 (the lead's choice of 1 December 2026, D456). The recorder is called
after the run has returned, with the result on the host, and imports nothing of the engine
(test_spatial_replay_recorder.py holds that), so nothing it does can reach back into the run. What
is left to show is that it leaves the result as it found it. A second run with the recorder off
would compare the engine with itself.

It runs the world compiled (jit=True). Eagerly (jit=False, as FOR_THE_LEAD.md, question 9 asked)
one step of this world takes about 16 s and four steps 33 s, and the full run of 224 steps did not
end in ten minutes, so no tier can hold the eager run. Compiled, the run took 9.5 to 12 s when it
was first measured, on a less loaded machine (6 to 9 s of it the compile, about 2.7 s its 225
observations).

Its reason: the producer-neutrality row of section 16.1, on the one engine world of Milestone 0.
Its seconds: 18.5 to 19.7 s cold by pytest's own count (3 passed; 17 s of it the one fixture: the
compile, the run, write_run twice and the recording), on eight shared cores of a machine at a load
of about 43 on 32 CPUs, with no JAX compilation cache. Not measured on a quiet core: the tier is
the lead's to place at landing.
"""

import copy
import json
import shutil

import numpy as np
import pytest

from cells.records import io
from cells.records import spatial_replay_validate as V
from validation.spatial_replay import m0_rotor as m0

RUN_ID, DRAG = m0.ARMS[0]


def saved(folder):
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def stored(package, array_id):
    folder = package / "runs" / RUN_ID
    index = json.loads((folder / "source_arrays.json").read_bytes())
    d = index["arrays"][array_id]
    source = d["chunks"][0]["source"]
    dtype = np.dtype({"float64": "<f8", "uint8": "|u1"}[d["dtype"]])
    raw = (folder / source["resource"]).read_bytes()
    count = source["byte_length"] // dtype.itemsize
    return np.frombuffer(raw, dtype, count, source["byte_offset"]).reshape(d["shape"])


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    """The arm, run once and recorded after: the result, write_run's folders of it before and
    after recording, the package, the recorder's report, and what the result held before
    recording (copies of its arrays, and its diagnostics)."""
    out = tmp_path_factory.mktemp("m0")
    result, _ = m0.run_arm(DRAG, jit=True)
    io.write_run(out / "before", result)
    held = {"accepted_times": np.array(result.times, copy=True)}
    held |= {name: np.array(value, copy=True) for name, value in result.history._asdict().items()}
    held |= {f"observed_{k}": np.array(v, copy=True) for k, v in vars(result.observations).items()}
    diagnostics = copy.deepcopy(result.diagnostics)
    report = m0.record(out, [(RUN_ID, DRAG, result, "0" * 64)], created_utc="2026-12-01T00:00:00Z")
    io.write_run(out / "after", result)
    folders = {"before": out / "before", "after": out / "after"}
    return result, folders, out / "package", report, (held, diagnostics)


def test_recording_changes_nothing_the_run_holds_or_saves(arm):
    result, folders, _, _, (held, diagnostics) = arm
    # What write_run saves of the result is the same before recording and after it.
    a, b = saved(folders["before"]), saved(folders["after"])
    assert sorted(a) == sorted(b) and len(a) > 20
    assert all(same_bits(a[name], b[name]) for name in a), [
        n for n in a if not same_bits(a[n], b[n])
    ]
    assert result.diagnostics == diagnostics
    # The result's arrays after recording are the ones held before it, and the ones saved.
    assert same_bits(result.times, b["accepted_times"]) and same_bits(
        result.times, held["accepted_times"]
    )
    for name, value in result.history._asdict().items():
        assert same_bits(value, b[name]) and same_bits(value, held[name]), name
    for name, value in vars(result.observations).items():
        key = "observation_times" if name == "times" else f"observed_{name}"
        assert same_bits(value, b[key]) and same_bits(value, held[f"observed_{name}"]), name
    # Planted: the comparison catches one changed bit of one saved number.
    changed = np.array(held["rotor_angle_rad"], copy=True)
    changed.view(np.uint64).reshape(-1)[-1] ^= np.uint64(1)
    assert not same_bits(changed, held["rotor_angle_rad"])


def test_the_package_holds_the_results_own_arrays(arm):
    result, _, package, report, _ = arm
    times = np.asarray(result.times)
    two, three = (int(np.flatnonzero(times == t)[0]) for t in (2.0, 3.0))
    rows = [(0, two), (two, three), (three, len(times) - 1)]  # Each segment's first and last row.
    view = json.loads((package / "runs" / RUN_ID / "view.json").read_bytes())
    entries = {track["track_id"]: track["segments"] for track in view["tracks"]}
    for g, (first, last) in enumerate(rows):
        assert same_bits(stored(package, f"mechanics-time-s{g}"), times[first : last + 1])
        for track, values in (
            ("rotor-angle", result.history.rotor_angle_rad),
            ("rotor-work", result.history.rotor_external_work_pJ),
            ("rotor-heat", result.history.rotor_dissipated_energy_pJ),
        ):
            assert same_bits(stored(package, f"{track}-value-s{g}"), values[first : last + 1])
            assert "validity" not in entries[track][g]["arrays"]
        speed = np.array(result.observations.rotor_speed_rad_s[first : last + 1], copy=True)
        mask = np.ones(speed.shape, dtype=np.uint8)
        if g < 2:  # The left limit at a change: masked, storing 0.
            speed[-1], mask[-1] = 0.0, 0
            assert same_bits(stored(package, f"rotor-speed-validity-s{g}"), mask)
        else:
            assert "validity" not in entries["rotor-speed"][g]["arrays"]
        assert same_bits(stored(package, f"rotor-speed-value-s{g}"), speed)
    # By hand: 32 rad/s forward, -32 back, then still (8 pN nm over 0.25 pN nm s/rad).
    assert stored(package, "rotor-speed-value-s1")[0, 0] == -8.0 / DRAG
    assert stored(package, "rotor-angle-value-s1")[0, 0] == 2.0 * 8.0 / DRAG
    control = stored(package, "control-time-s0")
    assert same_bits(control, times[[0, two, three, len(times) - 1]])
    assert stored(package, "rotor-torque-value-s0")[:, 0].tolist() == [8.0, -8.0, 0.0, 0.0]
    events = json.loads((package / "runs" / RUN_ID / "events.json").read_bytes())["events"]
    assert [e["timing"]["time_s"] for e in events] == [times[two], times[three]]
    assert [e["kind"] for e in events] == ["cells.control_set"] * 2
    assert report["problems"] == [] and report["level"] == "source"


def test_the_validator_passes_the_package_and_refuses_a_planted_breach(arm, tmp_path):
    _, _, package, _, _ = arm
    assert V.check(package)["problems"] == []
    planted = tmp_path / "planted"
    shutil.copytree(package, planted)
    path = planted / "runs" / RUN_ID / "events.json"
    events = json.loads(path.read_bytes())
    events["events"][0]["timing"]["time_s"] = float(np.nextafter(2.0, 3.0))
    path.write_text(json.dumps(events))
    assert {item["code"] for item in V.check(planted)["problems"]} == {"event.boundary"}
    assert V.check(package)["problems"] == []  # The package itself is as it was.
