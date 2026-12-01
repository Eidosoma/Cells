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
   the wrong shape, a destination that is there, another recording's folder beside it.
3. Nothing is left behind when finalization fails: a path of a machine in the evidence is
   refused by the validator, and the package, its building folder and the folders made above it
   are gone, while a file that was there stays.
4. A snapshot is named by identity (git_revision, clean, patch_sha256, snapshot_manifest_sha256,
   snapshot_name) and never by its host path; a checkout says in words that it used none.
   Planted: an identity that carries `repository`, and one that calls a dirty patch clean.
5. The same input gives the same bytes; the validator passes what the recorder wrote and refuses
   a planted breach of it (one byte of its data).
6. The recorder imports no model, kind, operator, registry or execution code and no JAX, and the
   validator, its table and its NPY reader the standard library alone: by an AST scan of full
   module names (planted: `import jax`, `from cells.models import x`, `from cells.records import
   io`), and in a fresh `python -I` process, where the validator loads neither NumPy nor JAX.
7. A shape the producer declares passes through as declared: a cylinder with shape_forms@1 is
   written and passes. Planted: the same package without the capability, which is refused.

Its reason: the recorder's and the moved validator's claims, held without a run (FOR_THE_LEAD.md,
questions 2 and 9, Open 7). Its seconds: 1.83 s cold on one CPU under
``scripts/test_tiers.py measure`` (pytest 1.23 s; 10 passed, JAX compilation cache disabled),
placed in tier 1; claim 7's row, added since, takes 0.02 s.
"""

import ast
import hashlib
import json
import subprocess
import sys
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


def write(folder, run=None, **changes):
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
        example=EXAMPLE,
    )
    arguments.update(changes)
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
        (
            dict(
                run=rec.Run(
                    **{
                        **vars(toy()),
                        "tracks": (
                            rec.Track(
                                {
                                    "track_id": "faces",
                                    "kind": "quantity",
                                    "association": "face",
                                    "entity_ids": ["e0"],
                                    "domain_id": "toy-surface",
                                    "stream_id": "mech",
                                    "quantity": {"meaning": "Faces", "unit": "1", "role": "state"},
                                    "origin": INVENTED,
                                },
                                {"value": LEVEL},
                                {"value": "hold"},
                            ),
                        ),
                    }
                )
            ),
            "lies on a surface's faces, which is not written yet",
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


# ------------------------------------------------------------------ 5. same bytes; the validator


def files_of(folder):
    return {
        str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()
    }


def test_the_same_input_gives_the_same_bytes_and_the_validator_holds_them(tmp_path):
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


# ------------------------------------------------------------------ 7. a shape as declared


def test_a_declared_form_passes_through_with_its_capability(tmp_path):
    cylinder = {
        "representation_id": "toy-shape",
        "entity_id": "e0",
        "frame_id": "world",
        "kind": "cylinder",
        "axis": [0.0, 0.0, 1.0],
        "length": 2.0,
        "radius": 0.5,
        "origin": {"kind": "illustrative", "says": "Drawn for context: no state is behind it."},
    }
    needed = ["entity_quantity@1", "events@1", "phase_attachment@1", "raw_binary@1"]

    def run(capabilities):
        base = toy()
        view = {**base.view, "representations": [cylinder], "required_capabilities": capabilities}
        return rec.Run(**{**vars(base), "view": view})

    assert write(tmp_path / "toy", run([*needed, "shape_forms@1"]))["problems"] == []
    assert entries(tmp_path / "toy")[1]["representations"] == [cylinder]
    with pytest.raises(rec.PackageInvalid) as refused:
        write(tmp_path / "planted", run(needed))
    assert {item["code"] for item in refused.value.problems} == {"capability.undeclared"}
