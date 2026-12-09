#!/usr/bin/env python3
"""Make a play package of a spatial replay source package, v2: the same meaning, in resources a browser can seek.

    python3 -I tools/pack_replay.py SOURCE OUT [--target BYTES] [--json]

SOURCE is a source package (cells.experiment_package@3, level "source"). OUT is a folder that does not exist yet, or
is empty: the play package is put there. The source is checked first (tools/check_replay_package.py) and a package
that cannot be read is refused with its problems, before anything is written. The play package is built beside OUT,
in .<name of OUT>.packing (which must not be there yet), checked there, and only then moved to OUT. A pack that fails
at any point removes what it made (that folder, and any folder above OUT it made) and leaves OUT as it was; it never
deletes anything it did not make.

What it keeps to (specification, section 3.3):
  * It computes no physics. It fits nothing, invents no coordinate and fills in nothing that was not recorded.
  * Every id and meaning of the source is kept: the view is carried over as it is, with its declarations of detail
    (it reduces nothing, so it adds no recording reduction of its own); its own identity is in the play manifest.
  * A 64-bit array passes through as its own bytes.
  * The same source gives the same bytes: no clock is read, and nothing of the machine is written.
  * Each segment's arrays are cut at the same rows into resources of about --target bytes, so that a seek fetches
    one resource for the tracks of a segment.
  * Each play chunk of an array a scale is read from (a quantity's values that are numbers, with or without members)
    gives value_min and value_max, the least and the most of the values it writes that are read (where its entry's mask
    is 1), or neither where none is (revision 2.0, step 4); no other chunk gives either. It cuts no bricks yet: no
    array of step 4 gives them, and cut_bricks is the layout step 6's grid will be cut with.
  * A population's tables (revision 2.0, step 5) are static arrays, carried whole with the run's other static arrays;
    the arrays of its tracks, over [sample, member, ...], are cut at the same rows as any track's. Nothing it writes for
    a source without a population changes, so its version stays.

Exit status 0: packed; 1: the source or the result cannot be read, or the pack failed (and left nothing); 2: a wrong
call, among them an OUT that is there and not an empty folder, or a folder beside it from another pack.

The contract is schema/SPATIAL_REPLAY.md, at revision 1.7 of docs/spatial_replay_v2/SPECIFICATION.md, with the cut of
revision 2.0 drafted on this branch (the formats @3, the schema version 3.0.0): a source of revision 1.6 or 1.7 (@2) is
refused by its check, by its format. Standard library only.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import shutil
import sys
from array import array
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_replay_package as checker  # noqa: E402
from lib import replay_contract as C  # noqa: E402

TOOL = "visualizer/tools/pack_replay.py"
# Raised whenever the bytes it writes for a source change. 0.3.0 (revision 2.0, step 4): each chunk's least and most, and
# no map of an entity axis, which its sources no longer give.
VERSION = "0.3.0"
REPORT_FILE = C.REPORT_FILE


def little(values):
    if sys.byteorder != "little":
        values = array(values.typecode, values)
        values.byteswap()
    return values.tobytes()


def cut_bricks(values, rows, grid, bricks, per, step):
    """An array cut into bricks as the play level stores one (revision 2.0, step 4, built for step 6's grid;
    docs/spatial_replay_v2/FIELDS.md, "Storage"): `values` flat in C order over [row, *grid, per]; runs of `step` rows,
    each run every brick of the grid once in C order, the last axis fastest, a brick at the grid's high edge holding only
    the cells there are (nothing padded). Returns [(row_start, row_count, brick, values)], each chunk's values flat in C
    order over [its rows, its brick's cells, per], as the validators' bricks_wrong and bricksWrong hold them. No array
    of step 4 gives bricks, so pack_run cuts none: step 6's packager cuts a field's arrays so, and the test reads back
    what it cuts through the reader's brickPlace (src/spatial/arrays.js) and the validator's unbricked."""
    counts, cells = C.brick_counts(grid, bricks), math.prod(grid)
    strides = [math.prod(grid[a + 1 :]) for a in range(len(grid))]
    out = []
    for start in range(0, rows, step):
        count = min(step, rows - start)
        for brick in itertools.product(*(range(n) for n in counts)):
            extent, low = C.brick_extent(grid, bricks, brick), [k * b for k, b in zip(brick, bricks)]
            part = []
            for row in range(start, start + count):
                for local in itertools.product(*(range(e) for e in extent)):
                    first = (row * cells + sum((low[a] + local[a]) * strides[a] for a in range(len(grid)))) * per
                    part.extend(values[first : first + per])
            out.append((start, count, list(brick), part))
    return out


def segment_groups(view, index):
    """The sampled arrays of each segment of each stream, in the view's order: [(label, time array, [the tracks' arrays])].
    A static array a track names (a curve's material coordinates) has no sample axis and is not cut by rows: it goes with
    the run's static arrays, as does every array no segment names (a domain's epoch's own: what joins what on a surface,
    and its static vertices)."""
    groups = []
    for stream in view.get("streams", []):
        for segment in stream["segments"]:
            members = [segment["time"]]
            for track in view.get("tracks", []):
                if track.get("stream_id") != stream["stream_id"]:
                    continue
                for entry in track.get("segments", []):
                    if entry["segment_id"] == segment["segment_id"]:
                        members += [key for key in entry.get("arrays", {}).values() if key not in members and index.arrays[key]["axes"][0] == "sample"]
            groups.append((f"{stream['stream_id']}/{segment['segment_id']}", segment["time"], members))
    return groups


def pack_run(package, out, run, target, report):
    """Write one run's play files under `out`. Returns the run's entry for the play manifest."""
    run_id, folder = run["run_id"], C.folder_of(run["view"])
    view = package.json_file(run["view"], C.JSON_LIMIT)
    index = checker.Index(package, run["source_arrays"], "source", run_id)
    arrays, resources, placed = {}, {}, set()
    listed = []

    def descriptor(key):
        d = index.arrays[key]
        return {"array_id": key, "dtype": d["dtype"], "byte_order": C.BYTE_ORDER, "order": C.ARRAY_ORDER, "shape": d["shape"], "axes": d["axes"], "index_maps": d.get("index_maps", {}), "chunks": []}

    def write_resource(name, parts):
        """One resource: each part's bytes at a multiple of the alignment. Returns each part's (offset, length)."""
        raw, places = bytearray(), []
        for part in parts:
            raw += bytes(-len(raw) % C.RESOURCE_ALIGN)
            places.append((len(raw), len(part)))
            raw += part
        path = out / C.join(folder, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(raw))
        resources[name] = {"byte_length": len(raw), "sha256": C.sha256(bytes(raw))}
        return places

    scaled = checker.range_arrays(view)  # each array a scale is read from, with its entry's mask (or None)

    def scale(key, values, start, count):
        """The least and most of the values read in a play chunk's rows, as the chunk gives them; {} where none is read."""
        shape, mask = index.arrays[key]["shape"], scaled[key]
        found = checker.least_most(values[key], values[mask] if mask else None, start, count, shape[1], math.prod(shape[2:]))
        return dict(zip(C.RANGE_KEYS, found)) if found else {}

    for number, (label, time_key, members) in enumerate(segment_groups(view, index)):
        values = {key: index.read(key) for key in members}
        times, rows = values[time_key], index.arrays[time_key]["shape"][0]
        row = {key: C.row_bytes(index.arrays[key]["dtype"], index.arrays[key]["shape"]) for key in members}
        step = max(1, target // sum(row.values()))
        for key in members:
            arrays[key] = descriptor(key)
            placed.add(key)
        for part, start in enumerate(range(0, rows, step)):
            count = min(step, rows - start)
            name = f"data/segment-{number:04d}-{part:04d}.bin"
            width = {key: row[key] // C.DTYPES[index.arrays[key]["dtype"]][1] for key in members}
            places = write_resource(name, [little(values[key][start * width[key] : (start + count) * width[key]]) for key in members])
            for key, (offset, length) in zip(members, places):
                chunk = {"resource": name, "row_start": start, "row_count": count, "byte_offset": offset, "byte_length": length, "time_min_s": times[start], "time_max_s": times[start + count - 1]}
                arrays[key]["chunks"].append({**chunk, **(scale(key, values, start, count) if key in scaled else {})})
        listed.append({"segment": label, "arrays": members, "rows": rows, "resources": (rows + step - 1) // step})
    static = [key for key in index.arrays if key not in placed]
    if static:
        places = write_resource("data/static-0000.bin", [little(index.read(key)) for key in static])
        for key, (offset, length) in zip(static, places):
            arrays[key] = descriptor(key)
            arrays[key]["chunks"].append({"resource": "data/static-0000.bin", "row_start": 0, "row_count": index.arrays[key]["shape"][0], "byte_offset": offset, "byte_length": length})

    # The view is carried over as it is, its declarations of detail with it: this packager reduces nothing, so it adds
    # no entry of its own. What made the play package is in the play manifest's provenance.
    play_view = copy.deepcopy(view)
    replay ={"format": C.REPLAY_FORMAT, "schema_version": C.SCHEMA_VERSION, "run_id": run_id, "view": "view.json", "arrays": arrays, "resources": resources}
    documents = {}

    def document(path, raw):
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_bytes(raw)
        documents[path] = {"byte_length": len(raw), "sha256": C.sha256(raw)}

    document(run["view"], C.json_bytes(play_view))
    document(C.join(folder, "replay.json"), C.json_bytes(replay))
    # Every JSON document the view names goes with it, as its own bytes.
    for name in checker.named_documents(view):
        path = C.join(folder, name)
        raw = package.file_bytes(path, C.JSON_LIMIT)
        if raw is None:
            report["omitted"].append({"run_id": run_id, "file": path, "why": "the view names it and it is not there"})
        else:
            document(path, raw)
    report["runs"].append({"run_id": run_id, "segments": listed, "static_arrays": static, "bytes": sum(entry["byte_length"] for entry in resources.values()), "arrays": {key: {"dtype": d["dtype"], "shape": d["shape"], "from": [chunk["source"] for chunk in index.arrays[key]["chunks"]]} for key, d in arrays.items()}})
    entry = {key: value for key, value in run.items() if key != "source_arrays"}
    entry["replay"] = C.join(folder, "replay.json")
    entry["documents"] = documents
    return entry


def sibling_of(out):
    """The folder a play package is built in, beside OUT: .<name of OUT>.packing."""
    return out.parent / f".{out.name}.packing"


def pack(source, out, target=C.RESOURCE_TARGET):
    """Pack `source` into `out`. Returns (status, result): 0 with the packaging report, or 1 with a check's report.

    The source is checked before anything is written. The play package is built in the folder beside `out`
    (sibling_of, made here and not there before), checked there, and moved to `out` (absent, or an empty folder) in one
    rename. On any failure the folder beside it, and every folder above `out` made for it, are removed: `out` is left
    as it was, and nothing that was there before is deleted."""
    found = checker.check(source)
    if not found["readable"] or found.get("level") != "source":
        if found["readable"]:
            found["problems"].append({"code": "manifest.level", "file": C.MANIFEST_FILE, "field": "level", "says": f"{found['folder']} is a {found.get('level')} package: the packager reads a source package."})
            found["readable"] = False
        return 1, found
    made_above, above = [], out.parent  # the folders above OUT that are not there yet, the deepest first
    while not os.path.lexists(above):
        made_above.append(above)
        above = above.parent
    for folder in reversed(made_above):
        folder.mkdir()
    building = sibling_of(out)
    try:
        building.mkdir()  # never one that is there already
    except BaseException:
        remove_made(None, made_above)
        raise
    try:
        report = build(source, building, target)
        made = checker.check(building)
        if not made["readable"]:
            made["folder"] = out.name  # the package's own name, not the folder it was built in
            remove_made(building, made_above)
            return 1, made
        os.replace(building, out)
    except BaseException:
        remove_made(building, made_above)
        raise
    return 0, report


def remove_made(building, made_above):
    """Remove the folder a pack was built in and the folders above OUT made for it (each only while it is empty)."""
    if building is not None:
        shutil.rmtree(building, ignore_errors=True)
    for folder in made_above:
        try:
            folder.rmdir()
        except OSError:
            break  # not empty: something else is there now, and it is left alone


def build(source, out, target):
    """Write the play package of the checked source package `source` into the folder `out`. Returns the packaging report."""
    package = checker.Package(source)
    manifest = package.json_file(C.MANIFEST_FILE, C.MANIFEST_LIMIT)
    raw_manifest = package.file_bytes(C.MANIFEST_FILE, C.MANIFEST_LIMIT)
    report = {"packager": {"tool": TOOL, "version": VERSION}, "source": {"experiment": manifest["experiment"]["id"], "manifest_sha256": C.sha256(raw_manifest)}, "target_bytes": target, "runs": [], "omitted": [], "converted": []}
    play = {key: value for key, value in manifest.items() if key != "runs"}
    play["level"] = "play"
    play["runs"] = [pack_run(package, out, run, target, report) for run in manifest["runs"]]
    if "refused" in manifest:
        # A refused pick's file goes with it as its own bytes, and its entry gives their length and digest.
        play["refused"] = []
        for entry in manifest["refused"]:
            raw = package.file_bytes(entry["file"], C.JSON_LIMIT)
            (out / entry["file"]).parent.mkdir(parents=True, exist_ok=True)
            (out / entry["file"]).write_bytes(raw)
            play["refused"].append({**entry, "documents": {entry["file"]: {"byte_length": len(raw), "sha256": C.sha256(raw)}}})
    play["provenance"] = {**manifest["provenance"], "packager": {"tool": TOOL, "version": VERSION}, "source_package": {"manifest_sha256": C.sha256(raw_manifest)}}
    (out / C.MANIFEST_FILE).write_bytes(C.json_bytes(play))
    (out / REPORT_FILE).write_bytes(C.json_bytes(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--target", type=int, default=C.RESOURCE_TARGET, help="bytes a resource aims at")
    parser.add_argument("--json", action="store_true", help="the result as JSON")
    args = parser.parse_args(argv)
    source, out = Path(args.source), Path(os.path.abspath(args.out))
    if not source.is_dir() or args.target < 1 or not out.name:
        print("a source package folder, a folder to pack into and a target of at least one byte are needed", file=sys.stderr)
        return 2
    if os.path.lexists(out) and (out.is_symlink() or not out.is_dir() or any(out.iterdir())):
        print(f"{out.name} is there already and is not an empty folder: nothing is written over", file=sys.stderr)
        return 2
    if os.path.lexists(sibling_of(out)):
        print(f"{sibling_of(out).name} is there already beside {out.name}: another pack may be making it, and it is left alone", file=sys.stderr)
        return 2
    try:
        status, result = pack(source, out, args.target)
    except OSError as error:
        print(f"{out.name}: the pack failed ({error.strerror or type(error).__name__}); nothing of it is left, and {out.name} is as it was", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=1))
    elif status:
        print(checker.text_of(result))
    else:
        print(f"{out.name}: packed {len(result['runs'])} run(s), {sum(run['bytes'] for run in result['runs']):,} bytes of arrays")
    return status


if __name__ == "__main__":
    sys.exit(main())
