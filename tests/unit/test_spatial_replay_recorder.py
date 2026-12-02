"""The spatial replay recorder and the contract's validator (src/cells/records/spatial_replay*.py).

Host only: no world runs and no JAX is imported here (Milestone 0's run is held by
test_spatial_replay_m0.py). The package below is a toy with invented numbers, and says so. Each
claim is tested once, with a planted error it must catch (D187):
1. The cutting, against rows and masks written down by hand for a track continuous at a cut
   (`same`), one whose saved row is the later segment's first (`after`) and one whose saved row
   is the earlier segment's last (`before`), read back from the package's own bytes. Planted:
   the `after` track recorded as `before`, which the validator passes and the rows tell apart.
2. Refusals before anything is written: a cut off the stream's times (one ulp away), a cut at
   its first time, a 32-bit array where the contract asks 64 bits (never converted), an array of
   the wrong shape, a destination that is there, another recording's folder beside it, a
   visibility left unsaid (it has no default, so a private run is never published by it); on a
   curve, its points fewer or more than their epoch's count, a curve that does not state its
   at_boundary at a change of epoch (each side gives its own row there, so there is no default),
   and a stream not cut where an epoch of the curve's domain starts; and by name, what revision
   1.6 does not have: a domain of another kind, a quantity on anything but entities or a curve's
   points, a view section the contract has not, a quantity's members and a shape's see_through,
   and a relationship of a kind a later proposal gives a meaning to (junction_from).
3. Nothing is left behind when finalization fails: a path of a machine in the evidence is
   refused by the validator, and the package, its building folder and the folders made above it
   are gone, while a file that was there stays.
4. A snapshot is named by identity (git_revision, clean, patch_sha256, snapshot_manifest_sha256,
   snapshot_name) and never by its host path; a checkout says in words that it used none.
   Planted: an identity that carries `repository`, and one that calls a dirty patch clean. A
   producer that ran no Cells engine states its own source (producer_source), written as it is
   stated, in its order, in the manifest and the evidence, with no words of development, and the
   checkout's words, written here by hand, are the engine's, unchanged. Planted, each refused
   with nothing written: a path of a machine as a revision and in the words of a statement built
   by hand, a clean run with a patch, a clean that is not true or false, and a statement of none
   of the three forms.
5. The same input gives the same bytes; the validator passes what the recorder wrote and refuses
   a planted breach of it (one byte of its data). The recorder's version, 0.2.0, is one word of
   provenance in the manifest and the evidence and nowhere else: the toy, on entities alone,
   written with 0.1.0 in its place differs from it in that word only.
6. The recorder imports no model, kind, operator, registry or execution code and no JAX, and the
   validator, its table and its NPY reader the standard library alone: by an AST scan of full
   module names (planted: `import jax`, `from cells.models import x`, `from cells.records import
   io`), and in a fresh `python -I` process, where the validator loads neither NumPy nor JAX.
7. A curve over two epochs (three points, then four), with its material coordinates, material
   frames and a value at each point: each entry names its segment's epoch, every array over the
   points lists that epoch's ids, the coordinates are static, one for each entry, and at the
   change of epoch each side's row is masked or kept as its `at_boundary` says (`after`, `same`,
   `before`), against rows written down by hand and read back from the package's own bytes, with
   the capabilities its run requires; and cut again inside its second epoch, with the producer's
   own mask on the value (a point missing at the last time), two segments from one epoch's array,
   each with its own coordinates and its masks, each array handed in without the row at the
   change that its `after` or `before` masks, which the recorder writes as it writes every masked
   row (0, and the identity for a material frame).

Its reason: the recorder's and the moved validator's claims, held without a run (FOR_THE_LEAD.md,
questions 2 and 9, Open 7). Its seconds: 2.88 s cold on one CPU under
``scripts/test_tiers.py measure`` (pytest 2.02 s; 10 passed, JAX compilation cache disabled),
placed in tier 1: the lead's measure, at landing, of the ten tests that landed with Milestone 0.
"""

import ast
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cells.records import spatial_replay as rec
from cells.records import spatial_replay_contract as C
from cells.records import spatial_replay_validate as V

ROOT = Path(__file__).resolve().parents[2]
CREATED = "2026-12-01T00:00:00Z"
EXAMPLE = {"says": C.EXAMPLE_SAYS, "made_by": "tests/unit/test_spatial_replay_recorder.py"}
INVENTED = {"kind": "simulated", "says": "Invented numbers, as a model's output would be."}
SET = {"kind": "prescribed", "says": "Invented numbers, as a schedule would be."}

# The toy's one stream: five samples a quarter second apart, cut at 0.5 s (row 2).
TIMES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
ANGLE = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])  # continuous: `same`
SPEED = np.array([[4.0, 8.0], [4.0, 8.0], [-2.0, -4.0], [-2.0, -4.0], [-2.0, -4.0]])  # `after`
LEVEL = np.array([[1.0], [1.0], [1.0], [5.0], [5.0]])  # `before`


def toy(*, speed_at="after", evidence=None, angle=ANGLE, cut_at=0.5):
    """The toy run: a phase, a jumping speed on two entities, a level, and a held setting."""
    ids = ["e0", "e1"]
    held = {"value": "hold", "basis": "Invented: constant between the cut and the ends"}
    linear = {"value": "phase_linear", "max_gap_s": 0.25, "basis": "Invented: constant rate"}

    def quantity(track_id, entity_ids, role, stream_id="mech"):
        meaning = {"meaning": f"The toy's {track_id}", "unit": "1/s", "role": role}
        return {
            "track_id": track_id,
            "kind": "quantity",
            "entity_ids": entity_ids,
            "stream_id": stream_id,
            "quantity": meaning,
            "origin": INVENTED if stream_id == "mech" else SET,
        }

    tracks = (
        rec.Track(
            {
                "track_id": "angle",
                "kind": "phase",
                "entity_ids": ["e0"],
                "unit": "rad",
                "unwrapped": True,
                "stream_id": "mech",
                "zero_definition": "The toy's angle at its first sample",
                "origin": INVENTED,
            },
            {"value": angle},
            linear,
        ),
        rec.Track(quantity("speed", ids, "rate"), {"value": SPEED}, held, speed_at),
        rec.Track(quantity("level", ["e0"], "state"), {"value": LEVEL}, held, "before"),
        rec.Track(
            quantity("setting", ["e0"], "state", "set"), {"value": SPEED[[0, 2, 4], :1]}, held
        ),
    )
    breaks = [{"track_id": "speed", "continuous": False}, {"track_id": "angle", "continuous": True}]
    event = {
        "event_id": "cut",
        "kind": "example.setting_changed",
        "timing": {"kind": "exact", "time_s": TIMES[2], "sequence": 0},
        "entity_ids": ["e0"],
        "origin": SET,
        "state_change": {"control": "setting", "from": 4.0, "to": -2.0},
        "continuity": breaks,
    }
    entity = {"label": "A toy", "type": "example.toy", "instance_kind": "individual"}
    always = {"birth_s": None, "death_s": None}
    view = {
        "time": {"origin": "The toy's first sample", "start_s": 0.0, "end_s": 1.0},
        "completion": {"status": "complete", "valid_intervals": [{"start_s": 0.0, "end_s": 1.0}]},
        "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": "xyzw"},
        "frames": [],
        "entities": [{"id": name, **entity, "lifetime": always} for name in ids],
        "relationships": [],
        "representations": [],
        "unavailable": [],
        "detail": {
            "physical_approximation": [
                {"id": "invented", "applies_to": "run", "says": "Invented numbers: no model."}
            ],
            "recording_reduction": [],
            "rendering_representation": [],
        },
    }
    streams = (
        rec.Stream("mech", "The toy, every sample", TIMES, (cut_at,)),
        rec.Stream("set", "The toy's setting", TIMES[[0, 2, 4]]),
    )
    return rec.Run(
        "toy",
        "toy",
        "A toy",
        view,
        streams,
        tracks,
        (event,),
        evidence or {"made_by": "a test"},
        {"cut_s": 0.5},
    )


# ------------------------------------------------------------------ a run on a curve (7)

DRAWN = {"kind": "illustrative", "says": "Drawn for context: no state is behind it."}
LINEAR = {"max_gap_s": 0.25, "basis": "Invented: a constant rate between samples"}
E0, E1 = TIMES[:3], TIMES[2:]  # The rows of an epoch until 0.5 s (its end included), and from it.


def on(track_id, kind, values, policy, at=None, **fields):
    """A track of invented numbers on the stream `shape` (`at`: its at_boundary, None not given)."""
    fields = {
        "track_id": track_id,
        "kind": kind,
        "stream_id": "shape",
        "origin": INVENTED,
        **fields,
    }
    return rec.Track(fields, values, policy, at)


def on_domains(run_id, entities, domains, tracks, *, cuts=(0.5,), events=(), **sections):
    """A run on domains: the toy's view with its own `entities` ((id, type, birth, death)) and
    `sections`, and one stream, `shape`, of the toy's five times cut at `cuts`."""
    view = {
        **toy().view,
        "entities": [
            {
                "id": name,
                "label": f"Invented {name}",
                "type": kind,
                "instance_kind": "individual",
                "lifetime": {"birth_s": birth, "death_s": death},
            }
            for name, kind, birth, death in entities
        ],
        **sections,
    }
    streams = (rec.Stream("shape", "Every sample", TIMES, cuts),)
    evidence = {"made_by": "a test"}
    return rec.Run(run_id, run_id, run_id, view, streams, tracks, events, evidence, None, domains)


def filament(
    *,
    cuts=(0.5,),
    points_in_e1=4,
    masked=False,
    line_at="after",
    frames_at="same",
    value_at="before",
    short=False,
):
    """A filament of three points, a0 to a2, until 0.5 s (epoch e0), and of four, b0 to b3, from it
    (e1). Point i of e0 is at (i, t, 0), 1 nm from the next along it; point j of e1 at (j/2, 0, t),
    0.5 nm from the next. Its material frames are a half turn about x in e0 and about z in e1, and
    its value at each point is i + 10t in e0 and j + 10t in e1. Each epoch gives a row at 0.5 s:
    by default the centerline's saved row is e1's (`after`), the material frames hold both
    (`same`), and the value's saved row is e0's (`before`). `masked`: the producer's own mask on
    the value, b2 missing at 1 s. `short`: each array handed in without the row at 0.5 s that its
    `at_boundary` masks."""
    i, j = np.arange(3.0), np.arange(points_in_e1) / 2.0
    zero0, zero1 = np.zeros((3, 3)), np.zeros((3, points_in_e1))

    def without(arrays, at):
        """`arrays` by epoch, without the row at 0.5 s that `at` masks, where they are `short`."""
        if not short or at == "same":
            return arrays
        return (
            {**arrays, "e0": arrays["e0"][:-1]}
            if at == "after"
            else {**arrays, "e1": arrays["e1"][1:]}
        )

    line = {
        "e0": np.stack([i + zero0, E0[:, None] + zero0, zero0], axis=-1),
        "e1": np.stack([j + zero1, zero1, E1[:, None] + zero1], axis=-1),
    }
    material = {"e0": np.arange(3.0), "e1": np.arange(4) / 2.0}
    frames = {
        "e0": np.tile([1.0, 0.0, 0.0, 0.0], (3, 3, 1)),
        "e1": np.tile([0.0, 0.0, 1.0, 0.0], (3, points_in_e1, 1)),
    }
    value = {
        "e0": np.arange(3.0) + 10.0 * E0[:, None],
        "e1": np.arange(points_in_e1) + 10.0 * E1[:, None],
    }
    line, frames, value = (
        without(line, line_at),
        without(frames, frames_at),
        without(value, value_at),
    )
    domain = rec.Domain(
        {
            "domain_id": "f0-domain",
            "kind": "material_curve",
            "entity_id": "f0",
            "frame_id": "world",
            "epochs": [
                {"epoch_id": "e0", "start_s": 0.0, "end_s": 0.5, "point_count": 3},
                {"epoch_id": "e1", "start_s": 0.5, "end_s": None, "point_count": 4},
            ],
        },
        ids={"e0": {"point": ["a0", "a1", "a2"]}, "e1": {"point": ["b0", "b1", "b2", "b3"]}},
    )
    follows = {"entity_ids": ["f0"], "curve_track_id": "f0-line"}
    meaning = {"meaning": "An invented value at each point", "unit": "pN", "role": "state"}
    missing = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 1]], dtype=np.uint8)  # b2 at 1 s
    missing = missing[1:] if short and value_at == "before" else missing  # As the value's e1.
    tracks = (
        on(
            "f0-line",
            "curve",
            {"points": line, "material": material},
            {"points": "linear", **LINEAR},
            line_at,
            entity_ids=["f0"],
            domain_id="f0-domain",
            material={"coordinate": "reference_arc_length", "unit": "nm"},
        ),
        on(
            "f0-frames",
            "material_frames",
            {"orientation": frames},
            {"orientation": "hold"},
            frames_at,
            **follows,
        ),
        on(
            "f0-tension",
            "quantity",
            {"value": value, "validity": {"e1": missing}} if masked else {"value": value},
            {"value": "linear", **LINEAR},
            value_at,
            association="material_point",
            quantity=meaning,
            **follows,
        ),
    )
    shape = {"entity_id": "f0", "frame_id": "world", "curve_track_id": "f0-line"}
    shapes = [
        {"representation_id": "f0-drawn", "kind": "polyline", **shape, "origin": INVENTED},
        {"representation_id": "f0-tube", "kind": "tube", **shape, "radius": 0.25, "origin": DRAWN},
    ]
    entities = [("f0", "example.filament", None, None)]
    return on_domains("filament", entities, (domain,), tracks, cuts=cuts, representations=shapes)


def amended(run, *, track=None, domain=None, **view):
    """`run` with `view`'s sections given, `track` (an index and its new fields) or its one
    domain's fields changed: a planted declaration revision 1.6 does not have."""
    tracks, domains = run.tracks, run.domains
    if track is not None:
        k, fields = track
        tracks = tuple(
            replace(t, fields={**t.fields, **fields}) if n == k else t for n, t in enumerate(tracks)
        )
    if domain is not None:
        domains = (replace(domains[0], fields={**domains[0].fields, **domain}),)
    return replace(run, view={**run.view, **view}, tracks=tracks, domains=domains)


# The toy's speed with members, the filament's tube drawn see-through, and a relationship of a
# kind a later proposal names: none is in 1.6.
WITH_MEMBERS = {**toy().tracks[1].fields["quantity"], "members": [{"member_id": "m", "label": "M"}]}
SEE_THROUGH = [{**filament().view["representations"][1], "see_through": True}]
ALWAYS = [{"start_s": 0.0, "end_s": None}]
JOINED = [{"kind": "junction_from", "from": "e0", "to": "e1", "intervals": ALWAYS}]


def write(folder, run=None, *, leave_out=(), **changes):
    words = {
        "id": "toy",
        "title": "A toy",
        "question": "Is a toy cut right?",
        "description": "A toy.",
    }
    words.update(status="A test's toy: invented numbers", judgement={"judged": False})
    arguments = dict(
        experiment=words,
        subjects=[{"id": "toy", "label": "A toy"}],
        runs=[run or toy()],
        provenance={"says": "Written by a test."},
        created_utc=CREATED,
        licence="MIT",
        visibility="public",
        example=EXAMPLE,
    )
    arguments.update(changes)
    for name in leave_out:
        del arguments[name]
    return rec.write(folder, **arguments)


def stored(folder, array_id, run="toy"):
    """An array as the package's own bytes give it, read with NumPy at the index's offsets (not
    through the recorder or the validator)."""
    index = json.loads((folder / "runs" / run / "source_arrays.json").read_bytes())
    d = index["arrays"][array_id]
    source = d["chunks"][0]["source"]
    raw = (folder / "runs" / run / source["resource"]).read_bytes()
    dtype = np.dtype(rec.NUMPY_DTYPES[d["dtype"]])
    count = source["byte_length"] // dtype.itemsize
    return np.frombuffer(raw, dtype, count, source["byte_offset"]).reshape(d["shape"])


def entries(folder, run="toy"):
    view = json.loads((folder / "runs" / run / "view.json").read_bytes())
    return {track["track_id"]: track["segments"] for track in view["tracks"]}, view


# ------------------------------------------------------------------ 1. the cutting


def test_the_cutting_gives_the_rows_and_masks_written_by_hand(tmp_path):
    assert rec.cut(TIMES, (0.5,)) == [(0, 2), (2, 4)]
    report = write(tmp_path / "toy")
    assert report["problems"] == [] and report["level"] == "source"
    folder = tmp_path / "toy"
    tracks, view = entries(folder)
    stream = view["streams"][0]
    assert [s["segment_id"] for s in stream["segments"]] == ["s0", "s1"]
    assert [s["support"] for s in stream["segments"]] == [
        {"start_s": 0.0, "end_s": 0.5, "end_inclusive": False},
        {"start_s": 0.5, "end_s": 1.0, "end_inclusive": True},
    ]
    assert stream["segments"][0]["terminal_sample_role"] == "left_limit"
    assert "terminal_sample_role" not in stream["segments"][1]
    assert stored(folder, "mech-time-s0").tolist() == [0.0, 0.25, 0.5]
    assert stored(folder, "mech-time-s1").tolist() == [0.5, 0.75, 1.0]
    wanted = {
        # same: the saved row in both segments, no mask.
        "angle": [([[0.0], [1.0], [2.0]], None), ([[2.0], [3.0], [4.0]], None)],
        # after: the earlier segment's last row masked, storing 0; the later's first is saved.
        "speed": [
            ([[4.0, 8.0], [4.0, 8.0], [0.0, 0.0]], [[1, 1], [1, 1], [0, 0]]),
            ([[-2.0, -4.0], [-2.0, -4.0], [-2.0, -4.0]], None),
        ],
        # before: the later segment's first row masked, storing 0; the earlier's last is saved.
        "level": [([[1.0], [1.0], [1.0]], None), ([[0.0], [5.0], [5.0]], [[0], [1], [1]])],
    }
    for name, segments in wanted.items():
        for entry, (rows, mask) in zip(tracks[name], segments, strict=True):
            assert stored(folder, entry["arrays"]["value"]).tolist() == rows, name
            found = entry["arrays"].get("validity")
            assert (stored(folder, found).tolist() if found else None) == mask, name
    assert tracks["setting"][0]["arrays"] == {"value": "setting-value-s0"}  # Unbroken stream.
    # Planted: the speed recorded as `before`. The validator passes it (both are sound), and the
    # rows written by hand tell it from `after`.
    planted = tmp_path / "planted"
    assert write(planted, toy(speed_at="before"))["problems"] == []
    first = entries(planted)[0]["speed"][0]["arrays"]
    assert stored(planted, first["value"]).tolist() != wanted["speed"][0][0]
    assert "validity" not in first


# ------------------------------------------------------------------ 2. refusals


@pytest.mark.parametrize(
    "plant, says",
    [
        (dict(run=toy(cut_at=float(np.nextafter(0.5, 1.0)))), "not one of the stream's own times"),
        (dict(run=toy(cut_at=0.0)), "strictly inside"),
        (dict(run=toy(angle=ANGLE.astype(np.float32))), "never converted"),
        (dict(run=toy(angle=ANGLE[:, 0])), "never converted"),
        # On a curve: a declared count the arrays handed in do not have.
        (dict(run=filament(points_in_e1=5)), "epoch 'e1': float64 .* point_count of 4"),
        # A change of epoch with no at_boundary stated: there each side gives its own row.
        (dict(run=filament(line_at=None)), "'f0-line' has values beside a change of epoch .* 0.5"),
        # An epoch that starts inside a segment: the stream is not cut where it changes.
        (dict(run=filament(cuts=())), "the stream 'shape' is not cut at 0.5, where an epoch of"),
        # By name, what revision 1.6 does not have: another kind of domain, a quantity on faces, a
        # section the contract has not, a quantity's members, a shape drawn see-through, a
        # relationship of a later proposal's kind.
        (
            dict(run=amended(filament(), domain={"kind": "surface"})),
            "the domain 'f0-domain' is of the kind 'surface', which revision 1.6",
        ),
        (
            dict(run=amended(toy(), track=(1, {"association": "face"}))),
            "the quantity track 'speed' lies on 'face', which revision 1.6",
        ),
        (dict(run=amended(toy(), camera_presets=[])), r"gives \['camera_presets'\]: the recorder"),
        (
            dict(run=amended(toy(), track=(1, {"quantity": WITH_MEMBERS}))),
            "the quantity of the track 'speed' gives members, which revision 1.6",
        ),
        (
            dict(run=amended(filament(), representations=SEE_THROUGH)),
            "the shape 'f0-tube' gives see_through, which revision 1.6",
        ),
        (
            dict(run=amended(toy(), relationships=JOINED)),
            "from 'e0' to 'e1', is of the kind 'junction_from', which revision 1.6",
        ),
    ],
)
def test_a_malformed_declaration_is_refused_with_nothing_written(tmp_path, plant, says):
    with pytest.raises(rec.RecordingRefused, match=says):
        write(tmp_path / "toy", **plant)
    assert list(tmp_path.iterdir()) == []


def test_nothing_is_written_over(tmp_path):
    (tmp_path / "toy").mkdir()
    (tmp_path / ".other.recording").mkdir()
    (tmp_path / ".other.recording" / "theirs.txt").write_text("another recording's\n")
    with pytest.raises(rec.RecordingRefused, match="there already"):
        write(tmp_path / "toy")
    with pytest.raises(rec.RecordingRefused, match="another recording's"):
        write(tmp_path / "other")
    # Nor is a package written whose visibility is not said: it has no default.
    with pytest.raises(TypeError, match="visibility"):
        write(tmp_path / "unsaid", leave_out=("visibility",))
    assert (tmp_path / ".other.recording" / "theirs.txt").read_text() == "another recording's\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".other.recording", "toy"]


# ------------------------------------------------------------------ 3. nothing left behind


def test_a_package_the_validator_refuses_leaves_nothing_behind(tmp_path):
    (tmp_path / "kept.txt").write_text("there before\n")
    destination = tmp_path / "made" / "deeper" / "toy"
    with pytest.raises(rec.PackageInvalid) as refused:
        write(destination, toy(evidence={"made_at": "/srv/runs/abc"}))
    assert {item["code"] for item in refused.value.problems} == {"machine.path"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.txt"]
    assert (tmp_path / "kept.txt").read_text() == "there before\n"


# ------------------------------------------------------------------ 4. a snapshot by identity


def test_a_snapshot_is_named_by_identity_never_by_its_path(tmp_path):
    empty = hashlib.sha256(b"").hexdigest()
    assert rec.engine_source(tmp_path) is None  # A checkout: no SNAPSHOT.json.
    assert rec.source_statement(None) == {"frozen_snapshot": False, "says": rec.NO_SNAPSHOT}
    root = tmp_path / "m0-source"
    root.mkdir()
    snapshot = {"repository": "/srv/runs/abc", "git_revision": "a" * 40, "patch_sha256": empty}
    raw = json.dumps({**snapshot, "selected_status_porcelain_v1_z": ""}).encode()
    (root / "SNAPSHOT.json").write_bytes(raw)
    identity = rec.engine_source(root)
    assert identity == {
        "git_revision": "a" * 40,
        "clean": True,
        "patch_sha256": empty,
        "snapshot_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "snapshot_name": "m0-source",
    }
    # An untracked file frozen with the snapshot adds nothing to its patch: it is not clean.
    status = "?? src/cells/new.py\0"
    (root / "SNAPSHOT.json").write_text(
        json.dumps({**snapshot, "selected_status_porcelain_v1_z": status})
    )
    assert rec.engine_source(root)["clean"] is False
    report = write(tmp_path / "toy", source=identity)
    assert report["problems"] == []
    evidence = json.loads((tmp_path / "toy" / "runs" / "toy" / "evidence.json").read_bytes())
    assert evidence["source"] == {"frozen_snapshot": True, **identity}
    assert "/srv/" not in (tmp_path / "toy" / C.MANIFEST_FILE).read_text()
    # Planted: the host path carried along, and a dirty patch called clean.
    for wrong in (
        {**identity, "repository": "/srv/runs/abc"},
        {**identity, "patch_sha256": "b" * 64},
    ):
        with pytest.raises(rec.RecordingRefused, match="named by"):
            rec.source_statement(wrong)


def test_a_producer_that_ran_no_engine_states_its_own_source(tmp_path):
    # The words of a checkout, written here by hand: the engine's own, and unchanged.
    assert rec.source_statement(None) == {
        "frozen_snapshot": False,
        "says": (
            "Made from a checkout, not from a frozen snapshot: the engine's source is not named by "
            "a snapshot's identity, and the run is for development only."
        ),
    }
    patch = "c" * 64
    said = "One local change to how it writes its output"
    source = rec.producer_source(
        "An example simulator", "v2.3.1", clean=False, patch_sha256=patch, says=said
    )
    wanted = [
        ("engine", False),
        ("name", "An example simulator"),
        ("revision", "v2.3.1"),
        ("clean", False),
        ("patch_sha256", patch),
        ("says", said),
    ]
    assert list(source.items()) == wanted
    assert write(tmp_path / "toy", source=source)["problems"] == []
    folder = tmp_path / "toy"
    manifest = json.loads((folder / C.MANIFEST_FILE).read_bytes())
    evidence = json.loads((folder / "runs" / "toy" / "evidence.json").read_bytes())
    # Written as it is stated, in its order, in the manifest and in each run's evidence.
    assert list(manifest["provenance"]["source"].items()) == wanted
    assert list(evidence["source"].items()) == wanted
    assert b"development" not in (folder / C.MANIFEST_FILE).read_bytes()
    # Clean, with neither a patch nor words: the four fields alone.
    clean = {"engine": False, "name": "A", "revision": "1.0", "clean": True}
    assert rec.producer_source("A", "1.0", clean=True) == clean
    # Planted, each refused before anything is written: a path of a machine as the revision and
    # in the words of a statement built by hand, a clean run with a patch, a clean that is not
    # true or false, and statements of none of the three forms.
    for wrong, says in (
        (dict(revision="/srv/runs/abc", clean=True), "a path of a machine at revision"),
        (dict(revision="1.0", clean=True, patch_sha256=patch), "names its source by"),
        (dict(revision="1.0", clean=1), "names its source by"),
    ):
        with pytest.raises(rec.RecordingRefused, match=says):
            rec.producer_source("A", **wrong)
    with pytest.raises(rec.RecordingRefused, match="a path of a machine at says"):
        write(tmp_path / "planted", source={**source, "says": "Kept in /srv/runs/abc"})
    unsaid = {key: value for key, value in clean.items() if key != "engine"}
    for other in ("v2.3.1", {**clean, "engine": True}, unsaid, {"name": "A"}):
        with pytest.raises(rec.RecordingRefused, match="one of three: None .* producer_source"):
            write(tmp_path / "planted", source=other)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["toy"]


# ------------------------------------------------------------------ 5. same bytes; the validator


def files_of(folder):
    return {
        str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()
    }


def test_the_same_input_gives_the_same_bytes_and_the_validator_holds_them(tmp_path, monkeypatch):
    write(tmp_path / "a")
    write(tmp_path / "b")
    made = files_of(tmp_path / "a")
    assert made == files_of(tmp_path / "b")
    assert sorted(made) == [
        "experiment_package.json",
        "runs/toy/data/arrays.bin",
        "runs/toy/events.json",
        "runs/toy/evidence.json",
        "runs/toy/source_arrays.json",
        "runs/toy/view.json",
    ]
    # The recorder's version is one word of provenance, in the manifest and in the evidence, and
    # in nothing else. 0.2.0 writes curves; a run on entities alone, as this toy, is written as
    # 0.1.0 wrote it but for that word (held against 0.1.0's own recorder when it was raised).
    recorder = {"module": "cells.records.spatial_replay", "version": "0.2.0"}
    manifest = json.loads(made["experiment_package.json"])
    assert manifest["provenance"]["recorder"] == recorder
    assert json.loads(made["runs/toy/evidence.json"])["recorder"] == recorder
    monkeypatch.setattr(rec, "RECORDER", {**recorder, "version": "0.1.0"})
    write(tmp_path / "older")
    older = files_of(tmp_path / "older")
    changed = sorted(name for name in made if older[name] != made[name])
    assert changed == ["experiment_package.json", "runs/toy/evidence.json"]
    assert all(older[name] == made[name].replace(b'"0.2.0"', b'"0.1.0"') for name in changed)
    data = tmp_path / "a" / "runs" / "toy" / "data" / "arrays.bin"
    raw = bytearray(data.read_bytes())
    raw[-1] ^= 1  # Planted: one bit of the data file.
    data.write_bytes(bytes(raw))
    assert {item["code"] for item in V.check(tmp_path / "a")["problems"]} == {"resource.digest"}


# ------------------------------------------------------------------ 6. imports

SIBLINGS = {"cells.records.spatial_replay_contract", "cells.records.spatial_replay_npy"}
STANDARD = set(sys.stdlib_module_names) | {"__future__"}


def imported(source):
    """Every module a module's text imports, by its full name: `from a.b import c` gives a.b.c
    where a.b is a package of Cells (a folder under src), else a.b."""
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            module = "." if node.level else node.module
            package = (ROOT / "src" / module.replace(".", "/")).is_dir()
            out |= {f"{module}.{alias.name}" for alias in node.names} if package else {module}
    return out


def outside(source, allowed):
    return {name for name in imported(source) if name.split(".")[0] not in STANDARD} - allowed


def test_the_recorder_and_the_validator_import_no_engine_code():
    here = ROOT / "src" / "cells" / "records"
    recorder = (here / "spatial_replay.py").read_text()
    allowed = {"numpy", "cells.records.spatial_replay_validate", *SIBLINGS}
    assert outside(recorder, allowed) == set()
    for name in ("spatial_replay_validate", "spatial_replay_contract", "spatial_replay_npy"):
        assert outside((here / f"{name}.py").read_text(), SIBLINGS) == set(), name
    for plant in ("import jax", "from cells.models import x", "from cells.records import io"):
        assert outside(recorder + f"\n{plant}\n", allowed), plant
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        "import cells.records.spatial_replay_validate\n"
        "first = sorted(m for m in ('numpy', 'jax') if m in sys.modules)\n"
        "import cells.records.spatial_replay\n"
        "engine = sorted(m for m in sys.modules if m.startswith('cells.') and not m.startswith("
        "('cells.records', 'cells.execution.blas_threads')) and m != 'cells.execution')\n"
        "print(first, 'jax' in sys.modules, engine)\n"
    )
    done = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[] False []"


# ------------------------------------------------------------------ 7. a curve, epoch by epoch


def descriptors(folder, run):
    return json.loads((folder / "runs" / run / "source_arrays.json").read_bytes())["arrays"]


def test_a_curve_is_written_on_its_points_epoch_by_epoch(tmp_path):
    folder = tmp_path / "filament"
    assert write(folder, filament())["problems"] == []
    tracks, view = entries(folder, "filament")
    index = descriptors(folder, "filament")
    # The capabilities its run requires, from its three tracks and its arrays (it has no event).
    curves = ["curve_geometry@1", "curve_quantity@1", "material_frames@1", "raw_binary@1"]
    assert view["required_capabilities"] == curves
    assert json.loads((folder / C.MANIFEST_FILE).read_bytes())["required_capabilities"] == curves
    # The domain as declared, its epochs with no arrays of their own (a curve's are its track's).
    assert [epoch.get("arrays") for epoch in view["domains"][0]["epochs"]] == [None, None]
    # Each entry names the epoch its segment lies in: s0 in e0, s1 in e1.
    epochs = {
        name: [(e["segment_id"], e["topology_epoch"]) for e in found]
        for name, found in tracks.items()
    }
    assert epochs == {
        name: [("s0", "e0"), ("s1", "e1")] for name in ("f0-line", "f0-frames", "f0-tension")
    }
    line0, line1 = (entry["arrays"] for entry in tracks["f0-line"])
    frames0, frames1 = (entry["arrays"] for entry in tracks["f0-frames"])
    value0, value1 = (entry["arrays"] for entry in tracks["f0-tension"])
    # Every array over the points lists their ids, epoch by epoch; the material coordinates are
    # static (no time bounds), one for each entry.
    xyz, xyzw = ["x", "y", "z"], ["x", "y", "z", "w"]
    a, b = ["a0", "a1", "a2"], ["b0", "b1", "b2", "b3"]
    assert index[line0["points"]]["index_maps"] == {"point": a, "xyz": xyz}
    assert index[line0["validity"]]["index_maps"] == {"point": a}
    assert index[frames1["orientation"]]["index_maps"] == {"point": b, "xyzw": xyzw}
    assert index[value1["value"]]["index_maps"] == {"point": b}
    for found in (line0, line1):
        d = index[found["material"]]
        assert (d["axes"], d["index_maps"], sorted(d["chunks"][0])) == (
            ["point"],
            {"point": a if found is line0 else b},
            ["row_count", "row_start", "source"],
        )
    assert stored(folder, line0["material"], "filament").tolist() == [0.0, 1.0, 2.0]
    assert stored(folder, line1["material"], "filament").tolist() == [0.0, 0.5, 1.0, 1.5]
    # The centerline (`after`): e0's row at 0.5 s is masked and stores 0; e1's is the saved one.
    assert stored(folder, line0["points"], "filament").tolist() == [
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 0.25, 0], [1, 0.25, 0], [2, 0.25, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ]
    assert stored(folder, line0["validity"], "filament").tolist() == [[1] * 3, [1] * 3, [0] * 3]
    assert stored(folder, line1["points"], "filament").tolist() == [
        [[0, 0, 0.5], [0.5, 0, 0.5], [1, 0, 0.5], [1.5, 0, 0.5]],
        [[0, 0, 0.75], [0.5, 0, 0.75], [1, 0, 0.75], [1.5, 0, 0.75]],
        [[0, 0, 1], [0.5, 0, 1], [1, 0, 1], [1.5, 0, 1]],
    ]
    assert "validity" not in line1
    # The material frames (`same`): each epoch's own row at 0.5 s, both kept.
    assert stored(folder, frames0["orientation"], "filament")[-1].tolist() == [[1, 0, 0, 0]] * 3
    assert stored(folder, frames1["orientation"], "filament")[0].tolist() == [[0, 0, 1, 0]] * 4
    assert "validity" not in frames0 and "validity" not in frames1
    # The value at each point (`before`): e1's first row is masked and stores 0.
    assert stored(folder, value0["value"], "filament").tolist() == [
        [0, 1, 2],
        [2.5, 3.5, 4.5],
        [5, 6, 7],
    ]
    assert "validity" not in value0
    assert stored(folder, value1["value"], "filament").tolist() == [
        [0, 0, 0, 0],
        [7.5, 8.5, 9.5, 10.5],
        [10, 11, 12, 13],
    ]
    assert stored(folder, value1["validity"], "filament").tolist() == [[0] * 4, [1] * 4, [1] * 4]
    # Cut at 0.75 s too, inside e1, with the producer's own mask on the value (b2 at 1 s): e1 now
    # holds two segments, read from its one array, each with its own material coordinates. Each
    # array is handed in without the row at 0.5 s its at_boundary masks, the frames now `after`.
    folder = tmp_path / "filament-cut"
    cut = filament(cuts=(0.5, 0.75), masked=True, short=True, frames_at="after")
    assert write(folder, cut)["problems"] == []
    tracks = entries(folder, "filament")[0]
    lies = [(e["segment_id"], e["topology_epoch"]) for e in tracks["f0-line"]]
    assert lies == [("s0", "e0"), ("s1", "e1"), ("s2", "e1")]
    line0, line1, line2 = (entry["arrays"] for entry in tracks["f0-line"])
    frames0, frames1, _ = (entry["arrays"] for entry in tracks["f0-frames"])
    _, value1, value2 = (entry["arrays"] for entry in tracks["f0-tension"])
    # e0's centerline and frames came in two rows short of 0.5 s: the recorder wrote the masked
    # row, storing 0 and the identity as it stores every masked row; e1's first rows are saved.
    assert stored(folder, line0["points"], "filament").tolist() == [
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 0.25, 0], [1, 0.25, 0], [2, 0.25, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ]
    assert stored(folder, frames0["orientation"], "filament").tolist() == [
        [[1, 0, 0, 0]] * 3,
        [[1, 0, 0, 0]] * 3,
        [[0, 0, 0, 1]] * 3,
    ]
    for found in (line0, frames0):
        assert stored(folder, found["validity"], "filament").tolist() == [[1] * 3, [1] * 3, [0] * 3]
    assert stored(folder, frames1["orientation"], "filament")[0].tolist() == [[0, 0, 1, 0]] * 4
    assert line1["material"] != line2["material"]
    for found in (line1, line2):
        assert stored(folder, found["material"], "filament").tolist() == [0.0, 0.5, 1.0, 1.5]
    # The centerline (`after`): s1, from 0.5 s to 0.75 s, ends in a masked row; s2 needs no mask.
    assert stored(folder, line1["points"], "filament").tolist() == [
        [[0, 0, 0.5], [0.5, 0, 0.5], [1, 0, 0.5], [1.5, 0, 0.5]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ]
    assert stored(folder, line2["points"], "filament")[0].tolist() == [
        [0, 0, 0.75],
        [0.5, 0, 0.75],
        [1, 0, 0.75],
        [1.5, 0, 0.75],
    ]
    assert "validity" not in line2
    # The value (`before`): s1 and s2 each start in a masked row, and s2 keeps b2's at 1 s.
    assert stored(folder, value1["value"], "filament").tolist() == [[0] * 4, [7.5, 8.5, 9.5, 10.5]]
    assert stored(folder, value2["value"], "filament").tolist() == [[0] * 4, [10, 11, 12, 13]]
    assert stored(folder, value1["validity"], "filament").tolist() == [[0] * 4, [1] * 4]
    assert stored(folder, value2["validity"], "filament").tolist() == [[0] * 4, [1, 1, 0, 1]]
