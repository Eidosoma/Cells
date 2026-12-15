"""The packages the spatial view's own checks write for themselves (tests/spatial_view.test.mjs and tools/check_spatial.mjs,
through tools/lib/spatial_test_packages.mjs), beside the conformance fixtures, with the fixture tool's own functions
(tools/make_replay_fixtures.py). Each is a source package; the checks pack it. The numbers are invented and say so.
"flat-sheet" is the fixture tool's dividing sheet of cells saying that it is flat, which the view draws as a slab;
"members-one" a body with a quantity of eight members, a list long enough to be cut; "two-cells" a junction drawn
on an edge whose flow changes sign; "sheet-cases" two cells three ways: flat with a corner masked and a state of each
vertex, turned up at their edge (a sheet that is not flat), and see-through; "rod-among-kinds" the fixture tool's
moving rod with shapes of the newer kinds beside it and on it (a see-through form it starts inside, a form, a body's
surface with a value on each face, one more shape of the rod's own) and two amounts of the rod as a quantity's members,
for a body model, a part's path and the charts in a scene of every kind.
"many-forms" and "many-forms-solid" are a bench's: 4,096 bodies of the six declared forms, with and without a quarter
of them see-through, for what a drawn frame of them costs (packed with tools/pack_replay.py and served, as the checks
serve theirs).

    python3 -I tools/lib/spatial_test_packages.py OUT NAME...
"""
import json
import math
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
        arrays.add("value-values", "float64", ["sample", "entity"], [9, 1], [8.0 * max(0.0, t - at) for t in times], times=times)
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


def surface_drawn(out):
    """A body's surface declared an illustration: the fixture's flat fan of six triangles round a middle vertex at the
    origin, at rest (tools/make_replay_fixtures.py, `surface`, as in its run surface-a), drawn for context, with the same
    value on each face f, f + 4t, recorded every 1/4 s from 0 to 1 s."""
    folder, run_id, dt = out / "surface-drawn", "drawn-a", 0.25
    arrays, times = F.Arrays(run_id), [n * dt for n in range(5)]
    faces = F.fan(F.CORNERS)
    vertices, joins = F.add_faces(arrays, "e0", faces)
    joins["vertices"] = arrays.add("e0-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [float(v) for x, y in vertices for v in (x, y, 0)], index_maps={"xyz": list(F.C.COMPONENT_AXES["xyz"])})
    segments = [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": arrays.add("surface-time", "float64", ["sample"], [5], times, times=times)}]
    values = arrays.add("face-values", "float64", ["sample", "face"], [len(times), len(faces)], [f + 4.0 * t for t in times for f in range(len(faces))], times=times)
    on = {"entity_ids": ["body-0"], "domain_id": "body-0-surface", "stream_id": "surface", "origin": F.INVENTED}
    tracks = [{"track_id": "face-value", "kind": "quantity", "label": "A value on each face", **on, "association": "face", "quantity": {"meaning": "An invented value on each face, f + 4t", "unit": "1", "role": "state"}, "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": {"value": values}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}]}]
    epochs = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": len(vertices), "face_count": len(faces), "arrays": joins}]
    capabilities = ["raw_binary@1", "sheet_geometry@1", "surface_quantity@1"]
    drawn = {"id": "surface-drawn", "applies_to": {"representations": ["body-0-faces"]}, "says": "Each face is drawn as a flat triangle, both of its sides, for context.", "primitive": "Flat polygons", "tessellation": "None: each face is a triangle"}
    view = F.view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=F.invented("A flat fan of six triangles drawn for context; the value on face f is f + 4t.", rendering=[drawn]),
        entities=[{"id": "body-0", "label": "A body", "type": "example.body", "instance_kind": "individual", "lifetime": F.ALWAYS}],
        domains=[{"domain_id": "body-0-surface", "kind": "surface", "entity_id": "body-0", "frame_id": "world", "epochs": epochs}],
        shapes=[{"representation_id": "body-0-faces", "entity_id": "body-0", "frame_id": "world", "kind": "surface", "domain_id": "body-0-surface", "origin": F.DRAWN}],
        streams=[{"stream_id": "surface", "label": "The surface, every 1/4 s", "segments": segments}],
        tracks=tracks,
    )
    F.write_run(folder, run_id, view, arrays)
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-surface-drawn", "title": "A body's surface drawn for context (a test's own package)", "question": "Is a surface drawn for context told from a recorded one?", "description": "An invented body's surface, a flat fan of six triangles, drawn for context, with a value on each face. Nothing here is a result."}, [{"id": "subject-0", "label": "An invented body"}], [F.run_entry(run_id, "drawn", "Drawn for context", {"sample_interval_s": dt})], capabilities))
    return folder


def flat_sheet(out):
    """The fixture tool's sheet of seven six-sided cells, one of which divides at 0.5 s (tools/make_replay_fixtures.py,
    `sheet`), written by that tool's own function, with its surface saying that it is flat: every vertex lies at z = 0 in
    every epoch. Nothing else differs but the package's name and its experiment's id and title."""
    made = F.sheet(out / "flat-sheet-source")
    folder = out / "flat-sheet"
    made.rename(folder)
    (out / "flat-sheet-source").rmdir()
    view_file = folder / "runs" / "sheet-a" / "view.json"
    view = json.loads(view_file.read_text())
    for domain in view["domains"]:
        domain["flat"] = True
    F.write_json(view_file, view)
    manifest_file = folder / F.C.MANIFEST_FILE
    manifest = json.loads(manifest_file.read_text())
    manifest["experiment"].update({"id": "fixture-flat-sheet", "title": "A flat sheet of cells (a test's own package)"})
    F.write_json(manifest_file, manifest)
    return folder


def members_one(out):
    """One body, a sphere of radius 1 at the origin, with a quantity of eight members of its own, recorded every 1/4 s
    from 0 to 1 s and linear between: member k (its id mk, its label "Member k + 1") is k + 4t. No fixture has a quantity
    of members on one part, or a list of members long enough to be cut."""
    folder, run_id, dt = out / "members-one", "members-a", 0.25
    arrays, times = F.Arrays(run_id), [n * dt for n in range(5)]
    members = [{"member_id": f"m{k}", "label": f"Member {k + 1}"} for k in range(8)]
    arrays.add("value-time", "float64", ["sample"], [len(times)], times, times=times)
    values = arrays.add("amount-values", "float64", ["sample", "entity", "member"], [len(times), 1, len(members)], [k + 4.0 * t for t in times for k in range(len(members))], times=times)
    track = {"track_id": "body-amounts", "kind": "quantity", "label": "Eight amounts", "entity_ids": ["body-0"], "stream_id": "values", "quantity": {"meaning": "An invented amount of each of eight members, k + 4t", "unit": "amol", "role": "state", "members": members}, "segments": [{"segment_id": "s0", "arrays": {"value": values}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}], "origin": F.INVENTED}
    capabilities = ["raw_binary@1", "entity_quantity@1", "quantity_members@1"]
    view = F.view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=F.invented("Member k of the body's amounts is k + 4t."),
        entities=[{"id": "body-0", "label": "A body", "type": "example.body", "instance_kind": "individual", "lifetime": F.ALWAYS}],
        shapes=[{"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "world", "kind": "sphere", "radius": 1.0, "origin": F.DRAWN}],
        streams=[{"stream_id": "values", "label": "Every 1/4 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "value-time"}]}],
        tracks=[track],
    )
    F.write_run(folder, run_id, view, arrays)
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-members-one", "title": "Eight members of one part (a test's own package)", "question": "Is a long list of members said in part, with a way to see it all?", "description": "An invented body with an amount of each of eight members. Nothing here is a result."}, [{"id": "subject-0", "label": "An invented body"}], [F.run_entry(run_id, "a", "Eight members", {"sample_interval_s": dt})], capabilities))
    return folder


def two_cells(out):
    """A flat sheet of two square cells of side 2 at z = 0, cell-a from (0, 0) to (2, 2) and cell-b from (2, 0) to (4, 2),
    sharing the edge from (2, 0) to (2, 2), and one junction between them, j-b-a, whose first end is cell-b (on the right)
    and whose second is cell-a; from 0 to 1 s, samples every 1/4 s, linear between. Its flow (directed from_to) is -1 + 2t,
    negative until 0.5 s and positive from then; a difference (directed to_minus_from, cell-a's less cell-b's) is 1 - 2t.
    No fixture has a junction drawn on an edge whose quantity is ever negative."""
    folder, run_id, dt = out / "two-cells", "cells-a", 0.25
    arrays, times = F.Arrays(run_id), [n * dt for n in range(5)]
    cells = {"cell-a": (0, 0), "cell-b": (2, 0)}
    vertices, joins = F.add_faces(arrays, "e0", [tuple((x0 + x, y0 + y) for x, y in F.SQUARE) for x0, y0 in cells.values()])
    joins["vertices"] = arrays.add("e0-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [float(v) for x, y in vertices for v in (x, y, 0)], index_maps={"xyz": list(F.C.COMPONENT_AXES["xyz"])})
    epochs = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": len(vertices), "face_count": 2, "face_entity_ids": list(cells), "arrays": joins}]
    arrays.add("sheet-time", "float64", ["sample"], [len(times)], times, times=times)
    linear = {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}

    def junction_track(track_id, label, values, quantity):
        key = arrays.add(f"{track_id}-values", "float64", ["sample", "entity"], [len(times), 1], values, times=times)
        return {"track_id": track_id, "kind": "quantity", "label": label, "entity_ids": ["j-b-a"], "stream_id": "sheet", "quantity": quantity, "segments": [{"segment_id": "s0", "arrays": {"value": key}, "interpolation": linear}], "origin": F.INVENTED}

    tracks = [
        junction_track("flow", "The flow through the junction", [-1.0 + 2.0 * t for t in times], {"meaning": "An invented flow from the junction's first end to its second, -1 + 2t", "unit": "amol/s", "role": "rate", "directed": "from_to"}),
        junction_track("difference", "A difference across the junction", [1.0 - 2.0 * t for t in times], {"meaning": "An invented difference, its second end's less its first's, 1 - 2t", "unit": "amol", "role": "state", "directed": "to_minus_from"}),
    ]
    entity = lambda name, label, kind, instance="individual": {"id": name, "label": label, "type": f"example.{kind}", "instance_kind": instance, "lifetime": F.ALWAYS}  # noqa: E731
    entities = [entity("sheet-0", "A sheet of two cells", "sheet", "context"), entity("cell-a", "Cell A", "cell"), entity("cell-b", "Cell B", "cell"), entity("j-b-a", "Junction from cell-b to cell-a", "junction")]
    always = [{"start_s": 0.0, "end_s": None}]
    first_kind, second_kind = F.C.JUNCTION_KINDS
    relationships = [{"kind": "part_of", "from": cell, "to": "sheet-0", "intervals": always} for cell in cells] + [{"kind": first_kind, "from": "j-b-a", "to": "cell-b", "intervals": always}, {"kind": second_kind, "from": "j-b-a", "to": "cell-a", "intervals": always}]
    capabilities = ["raw_binary@1", "entity_quantity@1", "sheet_geometry@1", "junctions@1"]
    drawn = {"id": "sheet-drawn", "applies_to": {"representations": ["sheet-0-faces"]}, "says": "Each cell is drawn as a flat square of its own, both of its sides.", "primitive": "Flat polygons", "tessellation": "Each face is cut into triangles for drawing only"}
    view = F.view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=F.invented("Two square cells lie flat and still; the flow through their junction is -1 + 2t, from cell-b to cell-a.", rendering=[drawn]),
        entities=entities,
        relationships=relationships,
        domains=[{"domain_id": "sheet-0-surface", "kind": "surface", "entity_id": "sheet-0", "frame_id": "world", "flat": True, "epochs": epochs}],
        shapes=[{"representation_id": "sheet-0-faces", "entity_id": "sheet-0", "frame_id": "world", "kind": "surface", "domain_id": "sheet-0-surface", "origin": F.SURFACE_SHAPE}],
        streams=[{"stream_id": "sheet", "label": "The sheet, every 1/4 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "sheet-time"}]}],
        tracks=tracks,
    )
    F.write_run(folder, run_id, view, arrays)
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-two-cells", "title": "Two cells and a junction (a test's own package)", "question": "Does a junction keep its sign, and which way it counts positive?", "description": "Two invented square cells and the junction between them, with a flow that changes sign. Nothing here is a result."}, [{"id": "subject-0", "label": "An invented sheet of cells"}], [F.run_entry(run_id, "a", "Two cells joined", {"sample_interval_s": dt})], capabilities))
    return folder


def sheet_cases(out):
    """Three runs of two square cells of side 2, cell-a from (0, 0) to (2, 2) and cell-b from (2, 0) to (4, 2), sharing
    the edge from (2, 0) to (2, 2), from 0 to 1 s, samples every 1/4 s: cell-a's corners counter-clockwise from (0, 0),
    cell-b's clockwise from (2, 0), which no validator bars (SURFACES.md). Their vertices are v0 (0, 0), v1 (2, 0),
    v2 (2, 2) and v3 (0, 2), then cell-b's v4 (4, 2) and v5 (4, 0).

    masked-a: the sheet at z = 0 says it is flat; v4 and v5 move outward in its plane, to (4 + t, y, 0) at t, linear (a
    track of kind surface), and v4 has no saved place at 0.5 s (masked, its stored place (0, 0, 0)); a state of each
    vertex, held: v0 and v3 "rim", v1 and v2 "shared", v4 and v5 "outer"; and a junction j-b-a from cell-b to cell-a, its
    flow 1 (directed from_to), held.
    folded-a: the same cells, still, cell-b turned up about their edge by 45 degrees, v4 at (2 + sqrt 2, 2, sqrt 2) and v5
    at (2 + sqrt 2, 0, sqrt 2); the sheet does not say it is flat; the junction and its flow as in masked-a.
    see-a: the two cells still at z = 0, flat, the sheet's shape see-through, with a value of each cell, k + t for the
    k-th, linear.
    No fixture has a flat sheet with a vertex masked, a category on a flat sheet's vertices, a cell listed clockwise, a
    junction on a sheet that is not flat, or a see-through slab."""
    folder, dt, runs, requires = out / "sheet-cases", 0.25, [], []
    times = [n * dt for n in range(5)]
    corners = [((0, 0), (2, 0), (2, 2), (0, 2)), ((2, 0), (2, 2), (4, 2), (4, 0))]
    root2 = math.sqrt(2.0)
    whole = {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}
    held = {"value": "hold", "basis": "Invented: set at each sample and held to the next"}
    always = [{"start_s": 0.0, "end_s": None}]
    first_kind, second_kind = F.C.JUNCTION_KINDS
    xyz = {"xyz": list(F.C.COMPONENT_AXES["xyz"])}

    def one(run_id, label, says, *, flat, moving=False, folded=False, joined=False, states=False, see=False):
        arrays = F.Arrays(run_id)
        vertices, joins = F.add_faces(arrays, "e0", corners)
        arrays.add("sheet-time", "float64", ["sample"], [len(times)], times, times=times)

        def place(x, y, t):
            """Where the vertex laid out at (x, y) stands at t."""
            if folded and x > 2:
                return (2.0 + (x - 2.0) / root2, float(y), (x - 2.0) / root2)
            return (x + t if moving and x > 2 else float(x), float(y), 0.0)

        on = {"entity_ids": ["sheet-0"], "domain_id": "sheet-0-surface", "stream_id": "sheet", "origin": F.INVENTED}
        tracks, capabilities = [], ["raw_binary@1", "sheet_geometry@1"]
        if moving:
            masked = (0.5, 4)
            places = [v for t in times for j, (x, y) in enumerate(vertices) for v in ((0.0, 0.0, 0.0) if (t, j) == masked else place(x, y, t))]
            moved = {"vertices": arrays.add("sheet-vertices", "float64", ["sample", "vertex", "xyz"], [len(times), len(vertices), 3], places, index_maps=xyz, times=times)}
            moved["validity"] = arrays.add("sheet-vertices-valid", "uint8", ["sample", "vertex"], [len(times), len(vertices)], [0 if (t, j) == masked else 1 for t in times for j in range(len(vertices))], times=times)
            tracks.append({"track_id": "sheet-vertices", "kind": "surface", "label": "The sheet's vertices", **on, "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": moved, "interpolation": {"vertices": "linear", "max_gap_s": dt, "basis": "Invented: each vertex moves at a constant velocity in the sheet's plane"}}]})
        else:
            joins["vertices"] = arrays.add("e0-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [v for x, y in vertices for v in place(x, y, 0.0)], index_maps=xyz)
        if states:
            state = arrays.add("vertex-state-values", "uint8", ["sample", "vertex"], [len(times), len(vertices)], [0 if x == 0 else 1 if x == 2 else 2 for _ in times for x, _y in vertices], times=times)
            tracks.append({"track_id": "vertex-state", "kind": "quantity", "label": "A state of each vertex", **on, "association": "vertex", "quantity": {"meaning": "An invented state of each vertex, set from outside", "unit": "1", "role": "categorical", "categories": {"0": "rim", "1": "shared", "2": "outer"}}, "segments": [{"segment_id": "s0", "topology_epoch": "e0", "arrays": {"value": state}, "interpolation": {"value": "hold"}}]})
            capabilities.append("surface_quantity@1")
        entities = [{"id": "sheet-0", "label": "A sheet of two cells", "type": "example.sheet", "instance_kind": "context", "lifetime": F.ALWAYS}] + [{"id": cell, "label": f"Cell {cell[-1].upper()}", "type": "example.cell", "instance_kind": "individual", "lifetime": F.ALWAYS} for cell in ("cell-a", "cell-b")]
        relationships = [{"kind": "part_of", "from": cell, "to": "sheet-0", "intervals": always} for cell in ("cell-a", "cell-b")]
        if joined:
            flow = arrays.add("flow-values", "float64", ["sample", "entity"], [len(times), 1], [1.0] * len(times), times=times)
            tracks.append({"track_id": "flow", "kind": "quantity", "label": "The flow through the junction", "entity_ids": ["j-b-a"], "stream_id": "sheet", "quantity": {"meaning": "An invented flow from the junction's first end to its second, 1", "unit": "amol/s", "role": "rate", "directed": "from_to"}, "segments": [{"segment_id": "s0", "arrays": {"value": flow}, "interpolation": held}], "origin": F.INVENTED})
            entities.append({"id": "j-b-a", "label": "Junction from cell-b to cell-a", "type": "example.junction", "instance_kind": "individual", "lifetime": F.ALWAYS})
            relationships += [{"kind": first_kind, "from": "j-b-a", "to": "cell-b", "intervals": always}, {"kind": second_kind, "from": "j-b-a", "to": "cell-a", "intervals": always}]
            capabilities += ["entity_quantity@1", "junctions@1"]
        if see:
            value = arrays.add("cell-value-values", "float64", ["sample", "entity"], [len(times), 2], [k + t for t in times for k in range(2)], times=times)
            tracks.append({"track_id": "cell-value", "kind": "quantity", "label": "A value of each cell", "entity_ids": ["cell-a", "cell-b"], "stream_id": "sheet", "quantity": {"meaning": "An invented value of each cell, k + t for the k-th", "unit": "1", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": value}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}], "origin": F.INVENTED})
            capabilities += ["entity_quantity@1", "shape_forms@1"]
        drawn = {"id": "sheet-drawn", "applies_to": {"representations": ["sheet-0-faces"]}, "says": "Each cell is drawn as a flat square of its own, both of its sides.", "primitive": "Flat polygons", "tessellation": "Each face is cut into triangles for drawing only"}
        epochs = [{"epoch_id": "e0", "start_s": 0.0, "end_s": None, "vertex_count": len(vertices), "face_count": 2, "face_entity_ids": ["cell-a", "cell-b"], "arrays": joins}]
        shape = {"representation_id": "sheet-0-faces", "entity_id": "sheet-0", "frame_id": "world", "kind": "surface", "domain_id": "sheet-0-surface", "origin": F.SURFACE_SHAPE, **({"see_through": True} if see else {})}
        view = F.view_of(
            run_id,
            0.0,
            1.0,
            capabilities=capabilities,
            detail=F.invented(says, rendering=[drawn]),
            entities=entities,
            relationships=relationships,
            domains=[{"domain_id": "sheet-0-surface", "kind": "surface", "entity_id": "sheet-0", "frame_id": "world", **({"flat": True} if flat else {}), "epochs": epochs}],
            shapes=[shape],
            streams=[{"stream_id": "sheet", "label": "The sheet, every 1/4 s", "segments": [{"segment_id": "s0", "support": whole, "time": "sheet-time"}]}],
            tracks=tracks,
        )
        F.write_run(folder, run_id, view, arrays)
        runs.append(F.run_entry(run_id, run_id, label, {"sample_interval_s": dt}))
        requires.append(capabilities)

    one("masked-a", "A corner masked", "Two square cells lie flat; cell-b's outer corners move outward, one of them unsaved at 0.5 s; a state of each vertex is held, and a flow of 1 through their junction.", flat=True, moving=True, joined=True, states=True)
    one("folded-a", "Turned up at their edge", "Two square cells still, the second turned up by 45 degrees about their edge; a flow of 1 through their junction.", flat=False, folded=True, joined=True)
    one("see-a", "See-through", "Two square cells lie flat and still, drawn see-through; the k-th has the value k + t.", flat=True, see=True)
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-sheet-cases", "title": "Two cells three ways (a test's own package)", "question": "Is a sheet of two cells drawn right with a corner masked, turned up at their edge, and see-through?", "description": "Two invented square cells: flat with a corner unsaved at one sample, turned up at their edge, and see-through. Nothing here is a result."}, [{"id": "subject-0", "label": "An invented sheet of cells"}], runs, [name for name in requires[0] if all(name in each for each in requires)]))
    return folder


def rod_among_kinds(out):
    """The fixture tool's moving rod (tools/make_replay_fixtures.py, `moving_rod`: two runs, 2 s, in nanometres, the rod
    starting at (40,000, -20,000, 5,000) and moving along the world's +x first), written by that tool's own function,
    with this added to each run, all of it lying still in the world:

      - shell-0, a see-through ellipsoid of radii (4,000, 3,000, 3,000) about the rod's first place: the rod starts
        inside it and leaves it through its +x end (it is 3,800 along at step 19);
      - block-0, a box of side 2,000 about (48,000, -16,000, 5,000), beside the path;
      - plate-0, a flat fan of six triangles under the path's first stretch: the fixture tool's six corners, each
        coordinate times 1,000, about (52,000, -20,000, 2,000), with a value on each face, f + 4t for face f;
      - one more shape of the rod's own: a ring about its long axis at its middle (radius 650, its tube 60), in the
        rod's frame, an illustration as the rod's mark is;
      - two amounts of the rod as one quantity with two members, a ("Alpha") 1 + t and b ("Beta") 8 - 2t, in amol.

    The plate's values and the amounts are saved every 1/2 s (0, 0.5, 1, 1.5 and 2 s) on a stream of their own and are
    linear between samples. Every answer can be written down by hand."""
    folder, dt, times = out / "rod-among-kinds", 0.5, [n * 0.5 for n in range(5)]
    members = [{"member_id": "a", "label": "Alpha"}, {"member_id": "b", "label": "Beta"}]
    linear = {"max_gap_s": dt, "basis": "Invented: a constant rate between samples"}
    drawn = lambda name, of, frame, kind, **dimensions: {"representation_id": name, "entity_id": of, "frame_id": frame, "kind": kind, **dimensions, "origin": F.DRAWN}  # noqa: E731
    thing = lambda name, label: {"id": name, "label": label, "type": f"example.{name.split('-')[0]}", "instance_kind": "context", "lifetime": F.ALWAYS}  # noqa: E731
    write_run = F.write_run

    def with_kinds(target, run_id, view, arrays, **more):
        time = arrays.add("slow-time", "float64", ["sample"], [len(times)], times, times=times)
        faces = F.fan(F.CORNERS)
        vertices, joins = F.add_faces(arrays, "plate-e0", faces)
        joins["vertices"] = arrays.add("plate-vertices", "float64", ["vertex", "xyz"], [len(vertices), 3], [value for x, y in vertices for value in (52000.0 + 1000.0 * x, -20000.0 + 1000.0 * y, 2000.0)], index_maps={"xyz": list(F.C.COMPONENT_AXES["xyz"])})
        on_faces = arrays.add("plate-face-values", "float64", ["sample", "face"], [len(times), len(faces)], [f + 4.0 * t for t in times for f in range(len(faces))], times=times)
        amounts = arrays.add("rod-amount-values", "float64", ["sample", "entity", "member"], [len(times), 1, len(members)], [value for t in times for value in (1.0 + t, 8.0 - 2.0 * t)], times=times)
        view["required_capabilities"] = [*view["required_capabilities"], *(name for name in CAPABILITIES if name not in view["required_capabilities"])]
        view["entities"] += [thing("shell-0", "A shell the rod starts inside"), thing("block-0", "A block beside the path"), thing("plate-0", "A plate under the path")]
        view["representations"] += [
            drawn("shell-shape", "shell-0", "world", "ellipsoid", radii=[4000.0, 3000.0, 3000.0], position=[40000.0, -20000.0, 5000.0], see_through=True),
            drawn("block-shape", "block-0", "world", "box", size=[2000.0, 2000.0, 2000.0], position=[48000.0, -16000.0, 5000.0]),
            drawn("rod-band", "rod-0", "rod-frame", "ring", axis=[1.0, 0.0, 0.0], radius=650.0, tube_radius=60.0),
            {"representation_id": "plate-faces", "entity_id": "plate-0", "frame_id": "world", "kind": "surface", "domain_id": "plate-0-surface", "origin": F.SURFACE_SHAPE},
        ]
        view["domains"] = [*view.get("domains", []), {"domain_id": "plate-0-surface", "kind": "surface", "entity_id": "plate-0", "frame_id": "world", "epochs": [{"epoch_id": "plate-e0", "start_s": 0.0, "end_s": None, "vertex_count": len(vertices), "face_count": len(faces), "arrays": joins}]}]
        view["streams"] += [{"stream_id": "slow", "label": "Every 1/2 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 2.0, "end_inclusive": True}, "time": time}]}]
        view["tracks"] += [
            {"track_id": "plate-face-value", "kind": "quantity", "label": "A value on each face of the plate", "entity_ids": ["plate-0"], "domain_id": "plate-0-surface", "stream_id": "slow", "origin": F.INVENTED, "association": "face", "quantity": {"meaning": "An invented value on each face, f + 4t", "unit": "1", "role": "state"}, "segments": [{"segment_id": "s0", "topology_epoch": "plate-e0", "arrays": {"value": on_faces}, "interpolation": {"value": "linear", **linear}}]},
            {"track_id": "rod-amounts", "kind": "quantity", "label": "Two amounts of the rod", "entity_ids": ["rod-0"], "stream_id": "slow", "quantity": {"meaning": "An invented amount of each of two members in the rod: 1 + t and 8 - 2t", "unit": "amol", "role": "state", "members": members}, "segments": [{"segment_id": "s0", "arrays": {"value": amounts}, "interpolation": {"value": "linear", **linear}}], "origin": F.INVENTED},
        ]
        return write_run(target, run_id, view, arrays, **more)

    F.write_run = with_kinds
    try:
        made = F.moving_rod(out / "rod-among-kinds-source")
    finally:
        F.write_run = write_run
    made.rename(folder)
    (out / "rod-among-kinds-source").rmdir()
    manifest_file = folder / F.C.MANIFEST_FILE
    manifest = json.loads(manifest_file.read_text())
    manifest["required_capabilities"] = [*manifest["required_capabilities"], *(name for name in CAPABILITIES if name not in manifest["required_capabilities"])]
    manifest["experiment"].update({"id": "fixture-rod-among-kinds", "title": "A moving rod among shapes of every kind (a test's own package)"})
    F.write_json(manifest_file, manifest)
    return folder


def rods_many(out, count=32, spacing=3000.0):
    """The fixture tool's moving rod (`moving_rod`: two runs, 2 s, in nanometres) written `count` times in each run, side
    by side: rod b moves as the fixture's rod does, `spacing` b further along the world's +y, with its five turning
    parts turning as the fixture's do. Rod 0 and its parts keep the fixture's ids (rod-0, part-0 to part-4); rod b's are
    rod-b and rod-b-part-k, each with frames of its own. The rods' pose is one track of all of them, and so is each of
    their quantities (its speed, its distance, its level, its reading) and their parts' state: two rods' series of one
    quantity are two parts of one track. Each part's angle is a track of its own, as the fixture's is. For the card of a
    body among many: its charts, a second body added to a chart, and the next and the one before among its type."""
    folder = out / "rods-many"
    write_run = F.write_run

    def many(target, run_id, view, arrays, **more):
        items = {item["array_id"]: item for item in arrays.items}
        rows = items["rod-position"]["shape"][0]
        position, orientation = items["rod-position"]["values"], items["rod-orientation"]["values"]
        items["rod-position"].update(shape=[rows, count, 3], values=[v for n in range(rows) for b in range(count) for v in (position[3 * n], position[3 * n + 1] + spacing * b, position[3 * n + 2])])
        items["rod-orientation"].update(shape=[rows, count, 4], values=[v for n in range(rows) for b in range(count) for v in orientation[4 * n : 4 * n + 4]])
        for name in ("rod-speed-values", "rod-path-values", "rod-level-values", "rod-reading-values", "rod-reading-valid"):
            item = items[name]
            item.update(shape=[item["shape"][0], count], values=[v for v in item["values"] for _ in range(count)])
        state = items["part-state-values"]
        changes = state["shape"][0]
        state.update(shape=[changes, 5 * count], values=[state["values"][5 * i + k] for i in range(changes) for b in range(count) for k in range(5)])
        rods = ["rod-0", *(f"rod-{b}" for b in range(1, count))]
        parts = [[f"part-{k}" if b == 0 else f"rod-{b}-part-{k}" for k in range(5)] for b in range(count)]
        for k in range(5):
            base = items[f"part-{k}-phase-values"]
            for b in range(1, count):
                arrays.add(f"rod-{b}-part-{k}-phase-values", base["dtype"], base["axes"], base["shape"], list(base["values"]), times=base["times"])
        frames = {frame["frame_id"]: frame for frame in view["frames"]}
        entities = {entity["id"]: entity for entity in view["entities"]}
        shapes = [shape for shape in view["representations"]]
        tracks = {track["track_id"]: track for track in view["tracks"]}
        rename = lambda b, words: words if b == 0 else words.replace("rod-frame", f"rod-{b}-frame").replace("part-", f"rod-{b}-part-").replace("rod-0", f"rod-{b}").replace("rod-shape", f"rod-{b}-shape").replace("rod-mark", f"rod-{b}-mark")  # noqa: E731
        for b in range(1, count):
            view["frames"].append({**frames["rod-frame"], "frame_id": f"rod-{b}-frame"})
            view["entities"].append({**entities["rod-0"], "id": f"rod-{b}", "label": f"Rod {b + 1}", "frame_id": f"rod-{b}-frame"})
            for k in range(5):
                frame = frames[f"part-{k}-frame"]
                view["frames"].append({**frame, "frame_id": f"rod-{b}-part-{k}-frame", "parent_frame_id": f"rod-{b}-frame", "phase_attachment": {**frame["phase_attachment"], "track_id": f"rod-{b}-part-{k}-phase"}})
                view["entities"].append({**entities[f"part-{k}"], "id": parts[b][k], "label": f"Turning part {k + 1} of rod {b + 1}", "frame_id": f"rod-{b}-part-{k}-frame"})
                phase = tracks[f"part-{k}-phase"]
                view["tracks"].append({**phase, "track_id": f"rod-{b}-part-{k}-phase", "label": f"Angle of turning part {k + 1} of rod {b + 1}", "entity_ids": [parts[b][k]], "segments": [{**phase["segments"][0], "arrays": {"value": f"rod-{b}-part-{k}-phase-values"}}]})
            for shape in shapes:
                view["representations"].append({**shape, "representation_id": rename(b, shape["representation_id"]), "entity_id": rename(b, shape["entity_id"]), "frame_id": rename(b, shape["frame_id"])})
            view["relationships"] += [{"kind": "part_of", "from": parts[b][k], "to": f"rod-{b}", "intervals": [{"start_s": 0.0, "end_s": None}]} for k in range(5)]
        entities["rod-0"]["label"] = "Rod 1"
        tracks["rod-pose"].update(entity_ids=rods, frame_ids=["rod-frame", *(f"rod-{b}-frame" for b in range(1, count))])
        for name in ("rod-speed", "rod-path", "rod-level", "rod-reading"):
            tracks[name]["entity_ids"] = rods
        tracks["part-state"]["entity_ids"] = [part for row in parts for part in row]
        return write_run(target, run_id, view, arrays, **more)

    F.write_run = many
    try:
        made = F.moving_rod(out / "rods-many-source")
    finally:
        F.write_run = write_run
    return renamed(made, folder, f"{count} rods, each with five turning parts (a check's own package)")


# What the rod among the kinds asks of a reader beyond the moving rod's own.
CAPABILITIES = ("shape_forms@1", "sheet_geometry@1", "surface_quantity@1", "quantity_members@1")


FORMS = (
    ("ellipsoid", {"radii": [0.6, 0.4, 0.3]}),
    ("cylinder", {"axis": [0.0, 0.0, 1.0], "length": 0.8, "radius": 0.3}),
    ("ring", {"axis": [0.0, 0.0, 1.0], "radius": 0.5, "tube_radius": 0.1}),
    ("cone", {"axis": [1.0, 0.0, 0.0], "length": 0.8, "radius": 0.35}),
    ("box", {"size": [0.7, 0.5, 0.4]}),
    ("helix", {"axis": [0.0, 0.0, 1.0], "radius": 0.25, "pitch": 0.2, "length": 0.8, "tube_radius": 0.05, "hand": "right", "start": [1.0, 0.0, 0.0]}),
)


def many_forms(out, name="many-forms", see=True):
    """4,096 bodies of the six declared forms in turn, four at a time, the first of each four see-through (none in
    many-forms-solid), each drawn for context and placed by one position track: body n at (2 (n mod 64) - 63,
    2 floor(n / 64) - 63, sin(4 t + n / 8)) nm, sampled every 1/8 s from 0 to 1 s, linear between. For the speed of the
    view's drawing: a bench, not a check."""
    count, dt = 4096, 1.0 / 8.0
    folder, run_id, times = out / name, "forms-many", [k * dt for k in range(9)]
    ids = [f"body-{n}" for n in range(count)]
    arrays = F.Arrays(run_id)
    arrays.add("places-time", "float64", ["sample"], [len(times)], times, times=times)
    places = [v for t in times for n in range(count) for v in (2.0 * (n % 64) - 63.0, 2.0 * (n // 64) - 63.0, math.sin(4.0 * t + n / 8.0))]
    arrays.add("places-values", "float64", ["sample", "entity", "xyz"], [len(times), count, 3], places, index_maps={"xyz": list(F.C.COMPONENT_AXES["xyz"])}, times=times)
    shapes = []
    for n, entity in enumerate(ids):
        kind, dimensions = FORMS[(n // 4) % len(FORMS)]
        shape = {"representation_id": f"{entity}-shape", "entity_id": entity, "frame_id": "world", "kind": kind, **dimensions, "position_track_id": "places", "origin": F.DRAWN}
        if see and n % 4 == 0:
            shape["see_through"] = True
        shapes.append(shape)
    capabilities = ["raw_binary@1", "position@1", "shape_forms@1"]
    view = F.view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=F.invented("4,096 bodies drawn for context in the six forms, moving up and down."),
        entities=[{"id": entity, "label": f"Body {n}", "type": "example.body", "instance_kind": "individual", "lifetime": F.ALWAYS} for n, entity in enumerate(ids)],
        shapes=shapes,
        streams=[{"stream_id": "places", "label": "Every 1/8 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "places-time"}]}],
        tracks=[{"track_id": "places", "kind": "position", "label": "Places", "entity_ids": ids, "frame_id": "world", "stream_id": "places", "segments": [{"segment_id": "s0", "arrays": {"value": "places-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant velocity between samples"}}], "origin": F.INVENTED}],
    )
    F.write_run(folder, run_id, view, arrays)
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": f"fixture-{name}", "title": "Many forms (a bench's own package)", "question": "How fast is a picture of many declared forms drawn?", "description": "4,096 invented bodies in the six forms, a quarter of them see-through. Nothing here is a result."}, [{"id": "subject-0", "label": "Invented bodies"}], [F.run_entry(run_id, "many", "4,096 bodies", {"bodies": count})], capabilities))
    return folder


def field_many(out, count=2000):
    """The fixture field-rule's run `rising` with 2,000 bodies in place of three, for what a field drawn among many bodies
    costs (a bench, not a check): the same field, a gradient in its box until 0.5 s and a step across a plane after it,
    and body n of a grid of 50 by 40 moving along x at 16 nm a second from (-60 + 120 (n mod 50) / 49, -60 + 120
    floor(n / 50) / 39, 0) nm, sampled every 1/8 s from 0 to 1 s, with the level it met sampled from the field as the
    name table's field_value gives it (none outside the box: masked). Invented numbers, and the package says so."""
    folder, dt, change, run_id = out / "field-many", 0.125, 0.5, "rising"
    bodies = [f"body-{n}" for n in range(count)]
    start = [(-60.0 + 120.0 * (n % 50) / 49.0, -60.0 + 120.0 * (n // 50) / 39.0, 0.0) for n in range(count)]
    place = lambda n, t: [start[n][0] + 16.0 * t, start[n][1], start[n][2]]  # noqa: E731
    quantity = {"meaning": "The level of the medium", "unit": "1", "role": "state"}
    gradient = {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0], "gradient": [0.03125, 0.0, 0.0], "region": {"kind": "box", "low": [-64.0, -64.0, -16.0], "high": [64.0, 64.0, 16.0]}, "origin": F.STATED}
    step = {"form": "step", "below": 1.0, "above": 3.0, "at": [0.0, 0.0, 0.0], "normal": [0.6, -0.8, 0.0], "region": {"kind": "everywhere"}, "origin": F.STATED}
    field = {"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world", "quantity": quantity, "epochs": [{"epoch_id": "gradient", "start_s": 0.0, "end_s": change, "rule": gradient}, {"epoch_id": "step", "start_s": change, "end_s": None, "rule": step}]}
    arrays = F.Arrays(run_id)
    segments, times_of = F.cut_stream(arrays, "bodies", [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]], dt)
    moving = {"value": "linear", "max_gap_s": dt, "basis": "Invented: each body moves at a constant velocity"}
    places, met = [], []
    for g, times in enumerate(times_of):
        sides = ["before" if g == 0 and k == len(times) - 1 else "at" for k in range(len(times))]
        found = [[F.C.field_value(field, place(n, t), t, side) for n in range(count)] for t, side in zip(times, sides)]
        values = [item["value"] if item["status"] == "stated" else 0.0 for row in found for item in row]
        valid = [1 if item["status"] == "stated" else 0 for row in found for item in row]
        position = arrays.add(f"places-s{g}", "float64", ["sample", "entity", "xyz"], [len(times), count, 3], [v for t in times for n in range(count) for v in place(n, t)], index_maps={"xyz": list(F.C.COMPONENT_AXES["xyz"])}, times=times)
        places.append({"segment_id": f"s{g}", "arrays": {"value": position}, "interpolation": moving})
        named = {"value": arrays.add(f"level-met-s{g}", "float64", ["sample", "entity"], [len(times), count], values, times=times)}
        if not all(valid):
            named["validity"] = arrays.add(f"level-met-valid-s{g}", "uint8", ["sample", "entity"], [len(times), count], valid, times=times)
        policy = {"value": "sample_only"} if g == 1 else {"value": "linear", "max_gap_s": dt, "basis": "Invented: along a straight path through a gradient the level met changes at a constant rate"}
        met.append({"segment_id": f"s{g}", "arrays": named, "interpolation": policy})
    events = [{"event_id": "medium-changed", "kind": "example.medium_changed", "label": "The medium's level changes from a gradient to a step", "timing": {"kind": "exact", "time_s": change, "sequence": 0}, "entity_ids": ["medium"], "origin": F.STATED, "continuity": [{"track_id": "level-met", "continuous": False}, {"track_id": "places", "continuous": True}]}]
    capabilities = ["raw_binary@1", "position@1", "entity_quantity@1", F.C.FIELD_RULE_CAPABILITY, "events@1"]
    view = F.view_of(
        run_id,
        0.0,
        1.0,
        capabilities=capabilities,
        detail=F.invented("2,000 bodies move in straight lines through a medium whose level is a stated rule, and record the level they met."),
        entities=[{"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": F.ALWAYS}] + [{"id": body, "label": f"Body {n}", "type": "example.body", "instance_kind": "individual", "lifetime": F.ALWAYS} for n, body in enumerate(bodies)],
        shapes=[{"representation_id": f"{body}-mark", "entity_id": body, "frame_id": "world", "kind": "marker", "position_track_id": "places", "origin": F.DRAWN} for body in bodies],
        fields=[field],
        streams=[{"stream_id": "bodies", "label": "The bodies, every 1/8 s", "segments": segments}],
        tracks=[
            {"track_id": "places", "kind": "position", "label": "Where the bodies are", "entity_ids": bodies, "frame_id": "world", "stream_id": "bodies", "segments": places, "origin": F.INVENTED},
            {"track_id": "level-met", "kind": "quantity", "label": "The level each body met", "entity_ids": bodies, "stream_id": "bodies", "quantity": {"meaning": "The level of the medium at the body's place", "unit": "1", "role": "state", "sampled_from": {"field_id": "level"}}, "segments": met, "origin": F.INVENTED},
        ],
        events=events,
    )
    F.write_run(folder, run_id, view, arrays)
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-field-many", "title": "A field among many bodies (a bench's own package)", "question": "How fast is a field drawn among many bodies?", "description": "2,000 invented bodies move through an invented medium whose level a rule states. Nothing here is a result."}, [{"id": "subject-0", "label": "Invented bodies in an invented medium"}], [F.run_entry(run_id, "many", "2,000 bodies in a rising level", {"bodies": count})], capabilities))
    return folder


def bodies_in_medium(out, count=24):
    """Two runs of one population of bodies moving through a medium whose level a rule states, for a population's view in
    a comparison and over a field (docs/spatial_replay_v2/POPULATIONS.md, "How the view would draw it"; no fixture has a
    population in two runs, or one in a field). Each run, 0 to 1 s sampled every 1/8 s, has the population `bodies` of
    `count` members in one epoch, numbered 0, 3, 6, ... (a member's number is not its place), all alive the whole run:
    body 3k starts at (-40 + 16 (k mod 6), -24 + 16 floor(k / 6), 0) nm and moves along +x at 24 nm a second. Run
    `rising`: the level is 2 + x / 32 in the box from (-64, -64, -16) to (64, 64, 16) nm; run `level`: 2 everywhere. Each
    body records the level it met, sampled from the field: the rule's own value at its place, by the name table's
    field_value. One shape of the population, a sphere of radius 1.5 nm drawn for the picture. One comparison, a control
    (`level` the control of `rising`), whose runs share their coordinates. Invented numbers, and the package says so."""
    folder, dt = out / "bodies-in-medium", 0.125
    numbers = [3 * k for k in range(count)]
    place = lambda k, t: [-40.0 + 16.0 * (k % 6) + 24.0 * t, -24.0 + 16.0 * (k // 6), 0.0]  # noqa: E731
    quantity = {"meaning": "The level of the medium", "unit": "1", "role": "state"}
    rules = {
        "rising": {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0], "gradient": [0.03125, 0.0, 0.0], "region": {"kind": "box", "low": [-64.0, -64.0, -16.0], "high": [64.0, 64.0, 16.0]}, "origin": F.STATED},
        "level": {"form": "uniform", "value": 2.0, "region": {"kind": "everywhere"}, "origin": F.STATED},
    }
    moving = {"value": "linear", "max_gap_s": dt, "basis": "Invented: each body moves at a constant velocity"}
    capabilities = ["raw_binary@1", "position@1", "entity_quantity@1", F.C.FIELD_RULE_CAPABILITY, F.C.POPULATIONS_CAPABILITY]
    runs = []
    for run_id, rise in (("rising", 0.03125), ("level", 0.0)):
        arrays = F.Arrays(run_id)
        field = {"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world", "quantity": quantity, "epochs": [{"epoch_id": run_id, "start_s": 0.0, "end_s": None, "rule": rules[run_id]}]}
        epoch = {"epoch_id": "p0", "start_s": 0.0, "end_s": None, "member_count": count, "arrays": {"numbers": arrays.add("bodies-p0-numbers", "uint32", ["entity"], [count], numbers)}}
        segments, times_of = F.cut_stream(arrays, "steps", [list(range(9))], dt)
        times = times_of[0]
        found = [[F.C.field_value(field, place(k, t), t, "at") for k in range(count)] for t in times]
        values = [item["value"] if item["status"] == "stated" else 0.0 for row in found for item in row]
        position = arrays.add("places-s0", "float64", ["sample", "entity", "xyz"], [len(times), count, 3], [v for t in times for k in range(count) for v in place(k, t)], index_maps={"xyz": list(F.C.COMPONENT_AXES["xyz"])}, times=times)
        met = arrays.add("level-met-s0", "float64", ["sample", "entity"], [len(times), count], values, times=times)
        of = {"population_id": "bodies", "stream_id": "steps", "origin": F.INVENTED}
        view = F.view_of(
            run_id,
            0.0,
            1.0,
            capabilities=capabilities,
            detail=F.invented("The bodies move in straight lines, the medium's level is a stated rule, and the level each body met is the rule's own value at its place."),
            entities=[{"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": F.ALWAYS}, {"id": "all-bodies", "label": "The bodies", "type": "example.bodies", "instance_kind": "context", "lifetime": F.ALWAYS}],
            domains=[{"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies", "of": {"type": "example.body", "label": "Body"}, "epochs": [epoch]}],
            shapes=[{"representation_id": "body-balls", "population_id": "bodies", "frame_id": "world", "kind": "sphere", "radius": 1.5, "position_track_id": "places", "origin": F.DRAWN}],
            fields=[field],
            streams=[{"stream_id": "steps", "label": "Every body, every 1/8 s", "segments": segments}],
            tracks=[
                {"track_id": "places", "kind": "position", "label": "Where the bodies are", "frame_id": "world", **of, "segments": [{"segment_id": "s0", "topology_epoch": "p0", "arrays": {"value": position}, "interpolation": moving}]},
                {"track_id": "level-met", "kind": "quantity", "label": "The level each body met", "quantity": {"meaning": "The level of the medium at the body's place", "unit": "1", "role": "state", "sampled_from": {"field_id": "level"}}, **of, "segments": [{"segment_id": "s0", "topology_epoch": "p0", "arrays": {"value": met}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: along a straight path through a gradient, or a level medium, the level met changes at a constant rate"}}]},
            ],
        )
        F.write_run(folder, run_id, view, arrays)
        runs.append(F.run_entry(run_id, run_id, "Bodies in a level that rises along x" if rise else "Bodies in a level medium", {"rise": rise}))
    comparison = {"comparison_id": "rising-against-level", "kind": "control", "label": "A rising level, and a level one", "says": "The same bodies on the same paths. In one case the medium's level rises along x.", "cases": ["level", "rising"], "control": "level", "same_world": True, "changes": [{"case_id": "rising", "says": "The level rises along x by 1/32 a nm.", "parameter_id": "rise", "track_ids": ["level-met"]}]}
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-bodies-in-medium", "title": "Bodies in a medium (a check's own package)", "question": "How are many like bodies drawn in two runs and over a field?", "description": "Invented bodies, declared as a population, move through an invented medium whose level a rule states, in two runs. Nothing here is a result."}, [{"id": "subject-0", "label": "Invented bodies in an invented medium"}], runs, capabilities, comparisons=[comparison]))
    return folder


def renamed(made, folder, title):
    """A package the fixture tool's own function wrote, moved to `folder` and given its own experiment id and title."""
    source = made.parent
    made.rename(folder)
    source.rmdir()
    manifest_file = folder / F.C.MANIFEST_FILE
    manifest = json.loads(manifest_file.read_text())
    manifest["experiment"].update({"id": f"fixture-{folder.name}", "title": title})
    F.write_json(manifest_file, manifest)
    return folder


def patched(folder, run_id, arrays):
    """Write new values into a source package's arrays in place (`arrays`: id -> values, of the array's own dtype and
    length), and give its resource its new digest: nothing else of the package changes."""
    import hashlib
    import struct

    index_file = folder / "runs" / run_id / "source_arrays.json"
    index = json.loads(index_file.read_text())
    codes = {"uint8": "B", "uint32": "I", "float64": "d"}
    for array_id, values in arrays.items():
        array = index["arrays"][array_id]
        (chunk,) = array["chunks"]
        source = chunk["source"]
        resource = folder / "runs" / run_id / source["resource"]
        data = bytearray(resource.read_bytes())
        packed = struct.pack(f"<{len(values)}{codes[array['dtype']]}", *values)
        assert len(packed) == source["byte_length"], array_id
        data[source["byte_offset"] : source["byte_offset"] + len(packed)] = packed
        resource.write_bytes(bytes(data))
        index["resources"][source["resource"]] = {"byte_length": len(data), "sha256": hashlib.sha256(bytes(data)).hexdigest()}
    F.write_json(index_file, index)


# The cells of the fixture junctions-compact numbered apart from their faces' places: cell k is the member RENUMBERED[k].
RENUMBERED = (10, 13, 17, 20)


def sheet_renumbered(out):
    """The fixture tool's large sheet junctions-compact (tools/make_replay_fixtures.py, `junctions_compact`), written by
    that tool's own function, with its four cells numbered 10, 13, 17 and 20 in place of 0 to 3, and each junction's ends
    with them: face f is still its table's row f, and cell 17 is face 2. A view that took a cell's number for its face's
    place would draw a junction between the wrong cells, or none. Nothing else differs but the package's name and title."""
    folder = renamed(F.junctions_compact(out / "sheet-renumbered-source"), out / "sheet-renumbered", "A large sheet whose cells' numbers are not their places (a test's own package)")
    to = lambda ends: [RENUMBERED[end] for end in ends]  # noqa: E731
    patched(folder, "junctions-a", {"cells-c0-numbers": list(RENUMBERED), "joins-j0-from": to([0, 0, 1, 2, 0]), "joins-j0-to": to([1, 2, 3, 3, 3]), "bath-joins-j0-to": to([0]), "node-joins-j0-from": to([3])})
    return folder


def junctions_recorded(out):
    """The fixture tool's sheet of junctions (tools/make_replay_fixtures.py, `junctions`), written by that tool's own
    function, with the seam of j-0-3 (its shape of kind segment) declared as what the run states rather than an
    illustration, as a large sheet's seam in its junctions' table is: the sheet junctions-compact states with tables,
    stated so that the two say the same of every part, for a check that holds their two pictures the same. Its one run is
    the sheet's: the fixture's second, a flat body (members-b), is left out, as the compact package has none."""
    folder = renamed(F.junctions(out / "junctions-recorded-source"), out / "junctions-recorded", "Cells and their junctions, the seam stated as recorded (a test's own package)")
    manifest_file = folder / F.C.MANIFEST_FILE
    manifest = json.loads(manifest_file.read_text())
    manifest["runs"] = [run for run in manifest["runs"] if run["run_id"] == "junctions-a"]
    manifest["subjects"] = manifest["subjects"][:1]
    F.write_json(manifest_file, manifest)
    for item in sorted((folder / "runs" / "members-b").rglob("*"), reverse=True):
        item.unlink() if item.is_file() else item.rmdir()
    (folder / "runs" / "members-b").rmdir()
    view_file = folder / "runs" / "junctions-a" / "view.json"
    view = json.loads(view_file.read_text())
    for shape in view["representations"]:
        if shape["kind"] == "segment":
            shape["origin"] = {"kind": "prescribed", "provider_ref": "fixture", "says": "Invented places, given as the junctions' table of the same sheet gives them."}
    F.write_json(view_file, view)
    return folder


def field_exchange_drawn(out):
    """The fixture tool's field-exchange (tools/make_replay_fixtures.py, `field_exchange`), written by that tool's own
    function, with one sphere drawn for context at the origin of its run "taken" (on the medium, which has no place): the
    fixture's runs record no shape, and where none is recorded the view traces their values on the card and draws no
    field. With it the view draws the fields, and Eaten, as recorded, of the node grid of two members (two-levels) and of
    the cell grid (level). Nothing else differs but the package's name and title."""
    folder = renamed(F.field_exchange(out / "field-exchange-drawn-source"), out / "field-exchange-drawn", "Bodies that take from and give to a field, with a sphere drawn (a test's own package)")
    view_file = folder / "runs" / "taken" / "view.json"
    view = json.loads(view_file.read_text())
    view["representations"].append({"representation_id": "medium-mark", "entity_id": "medium", "frame_id": "world", "kind": "sphere", "radius": 2.0, "origin": F.DRAWN})
    F.write_json(view_file, view)
    return folder


def exchange_many(out, count=32):
    """`count` bodies side by side in one medium, each taking from the cells it passes, with its place, a shape and the
    level it met (docs/spatial_replay_v2/FIELDS.md, "An exchange between bodies and a field"; the fixture field-exchange's
    bodies have no place, so its exchange is drawn with no body in the picture). Made with the fixture tool's own makers
    (tools/make_replay_fixtures.py: its stream, its grid's samples, a cell's number and an exchange's rows). Invented
    numbers, lengths in nm, times in s, amounts in amol. One run, `side-by-side`, 0 to 1 s:
      * `level`, a grid of 24 by 32 by 2 cells of 10 nm from (-120, -160, -10) (as many cells along y as bodies where there
        are more than 32, about the origin), 32-bit values 1 + 0.01 i + 0.001 j + 0.25 t saved every 1/4 s, blended between
        them;
      * the stream `steps` cut in two at 0.5 s: 0, 1/8, 1/4, 3/8 and 1/2 s (a left-limit sample), then 1/2, 3/4, 7/8 and 1 s,
        so that 1/2 to 3/4 s is past the poses' largest gap of 1/8 s;
      * body b (Body b + 1) at (-110 + 200 t, -155 + 10 b, -5) (y from the grid's first cell's middle): a pose of each, one track of all (`body-pose`); body-5's pose
        masked at 3/8 s; body-7 born at 3/8 s, no pose before;
      * `uptake`, positive from_field, 6 slots: in each row, every cell along x the body passed since the row before, from
        the cell it was in to the cell it is in, each 0.01 (b + 1) amol, slots not used naming cell 0 with 0; a segment's
        first row masked, and a row where the body has no pose;
      * `level-met`, the level each body met, sampled from the field: its cell's value at its saved time.
    One sphere of radius 3 nm a body, drawn for the picture. With `count` other than 32 (measuring only, never committed) it
    is written to exchange-many-<count>."""
    folder, dt = out / ("exchange-many" if count == 32 else f"exchange-many-{count}"), 0.125
    arrays, run_id = F.Arrays("side-by-side"), "side-by-side"
    shape = [24, max(32, count), 2]
    low = [-120.0, -5.0 * shape[1], -10.0]
    nx, ny, nz = shape
    grid = {"shape": shape, "low": low, "spacing": [10.0, 10.0, 10.0], "values_at": "cell"}
    quantity = {"meaning": "The level of the first substance in the medium, the mean over each cell", "unit": "uM", "role": "state"}
    rule = lambda i, j, k, t: 1 + 0.01 * i + 0.001 * j + 0.25 * t  # noqa: E731
    level = {"field_id": "level", "label": "The level of the medium", "entity_id": "medium", "frame_id": "world", "quantity": quantity, "epochs": [{"epoch_id": "g0", "start_s": 0.0, "end_s": None, "grid": grid}]}
    m_segments, _ = F.cut_stream(arrays, "medium-steps", [list(range(5))], 0.25)
    m_times = [0.25 * n for n in range(5)]
    values = F.grid_samples(shape, m_times, rule, "f")
    field_track = {"track_id": "level-samples", "kind": "field", "label": "The level, saved", "field_id": "level", "entity_ids": ["medium"], "stream_id": "medium-steps", "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": {"value": arrays.add("level-s0", "float32", ["sample", *F.C.GRID_AXES], [5, nz, ny, nx], values, times=m_times)}, "interpolation": {"value": "linear", "max_gap_s": 0.25, "basis": "Invented: each cell's level changes at a constant rate between saved times"}}], "origin": F.INVENTED}
    segments, times_of = F.cut_stream(arrays, "steps", [[0, 1, 2, 3, 4], [4, 6, 7, 8]], dt)
    names = [f"body-{b}" for b in range(count)]
    x_at = lambda t: -110.0 + 200.0 * t  # noqa: E731
    place = lambda b, t: [x_at(t), low[1] + 5.0 + 10.0 * b, -5.0]  # noqa: E731
    born = {"body-7": 0.375}
    posed = lambda name, t: not (name == "body-5" and t == 0.375) and (name not in born or born[name] <= t)  # noqa: E731

    def met(name, t0, t1):
        b = names.index(name)
        first, last = F.cell_at(place(b, t0), grid), F.cell_at(place(b, t1), grid)
        return [(cell, 0.01 * (b + 1)) for cell in range(first, last + 1)]

    pose_entries, uptake_entries, met_entries = [], [], []
    for g, times in enumerate(times_of):
        rows = len(times)
        positions = [v for t in times for b, name in enumerate(names) for v in (place(b, t) if posed(name, t) else [0.0, 0.0, 0.0])]
        valid = [1 if posed(name, t) else 0 for t in times for name in names]
        pose_entries.append({"segment_id": f"s{g}", "arrays": {
            "position": arrays.add(f"body-position-s{g}", "float64", ["sample", "entity", "xyz"], [rows, count, 3], positions, index_maps={"xyz": list(F.C.COMPONENT_AXES["xyz"])}, times=times),
            "orientation": arrays.add(f"body-orientation-s{g}", "float64", ["sample", "entity", "xyzw"], [rows, count, 4], [0.0, 0.0, 0.0, 1.0] * (rows * count), index_maps={"xyzw": list(F.C.COMPONENT_AXES["xyzw"])}, times=times),
            "validity": arrays.add(f"body-pose-valid-s{g}", "uint8", ["sample", "entity"], [rows, count], valid, times=times),
        }, "interpolation": {"position": "linear", "orientation": "slerp", "max_gap_s": dt, "basis": "Invented: each body moves along x at a constant velocity, not turning"}})
        cells, amounts, mask = F.exchange_rows(times, names, 6, met, lambda name, t: posed(name, t), lambda name: 0)
        uptake_entries.append({"segment_id": f"s{g}", "topology_epoch": "g0", "arrays": {
            "cell": arrays.add(f"uptake-cell-s{g}", "uint32", ["sample", "entity", "slot"], [rows, count, 6], cells, times=times),
            "amount": arrays.add(f"uptake-amount-s{g}", "float64", ["sample", "entity", "slot"], [rows, count, 6], amounts, times=times),
            "validity": arrays.add(f"uptake-valid-s{g}", "uint8", ["sample", "entity"], [rows, count], mask, times=times),
        }, "interpolation": {"cell": "sample_only", "amount": "sample_only"}})
        levels = []
        for t in times:
            for b in range(count):
                c = F.cell_at(place(b, t), grid)
                levels.append(rule(c % nx, (c // nx) % ny, c // (nx * ny), t))
        met_entries.append({"segment_id": f"s{g}", "arrays": {"value": arrays.add(f"level-met-s{g}", "float64", ["sample", "entity"], [rows, count], levels, times=times), "validity": arrays.add(f"level-met-valid-s{g}", "uint8", ["sample", "entity"], [rows, count], valid, times=times)}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: the level a body meets changes at a constant rate between saved times"}})
    entities = [{"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": F.ALWAYS}]
    entities += [{"id": name, "label": f"Body {b + 1}", "type": "example.body", "instance_kind": "individual", "lifetime": {"birth_s": born[name], "death_s": None} if name in born else F.ALWAYS, "frame_id": f"{name}-frame"} for b, name in enumerate(names)]
    frames = [{"frame_id": f"{name}-frame", "parent_frame_id": "world", "pose_track_id": "body-pose", "origin": F.INVENTED} for name in names]
    shapes = [{"representation_id": f"{name}-ball", "entity_id": name, "frame_id": f"{name}-frame", "kind": "sphere", "radius": 3.0, "origin": F.DRAWN} for name in names]
    tracks = [
        field_track,
        {"track_id": "body-pose", "kind": "rigid_pose", "label": "Where each body is", "entity_ids": names, "frame_ids": [f"{name}-frame" for name in names], "parent_frame_id": "world", "stream_id": "steps", "segments": pose_entries, "origin": F.INVENTED},
        {"track_id": "uptake", "kind": "exchange", "label": "What each body took from the level", "field_id": "level", "entity_ids": names, "stream_id": "steps", "amount": {"meaning": "The amount of the first substance moved between a body and a cell", "unit": "amol", "positive": "from_field"}, "segments": uptake_entries, "origin": F.INVENTED},
        {"track_id": "level-met", "kind": "quantity", "label": "The level each body met", "entity_ids": names, "stream_id": "steps", "quantity": {"meaning": "The level of the medium in the cell the body is in, at its saved time", "unit": "uM", "role": "state", "sampled_from": {"field_id": "level"}}, "segments": met_entries, "origin": F.INVENTED},
    ]
    capabilities = ["raw_binary@1", "rigid_pose@1", "entity_quantity@1", F.C.LIFETIME_CAPABILITY, F.C.FIELD_GRID_CAPABILITY, F.C.FIELD_EXCHANGE_CAPABILITY]
    streams = [{"stream_id": "medium-steps", "label": "The medium, every 1/4 s", "segments": m_segments}, {"stream_id": "steps", "label": "The bodies, every 1/8 s, cut at 1/2 s, with no row at 5/8 s", "segments": segments}]
    view = F.view_of(run_id, 0.0, 1.0, capabilities=capabilities, detail=F.invented("Each cell's level follows the rule given in words; each body moves along x and takes from every cell it passes, as the docstring of the maker says."), entities=entities, frames=frames, shapes=shapes, fields=[level], streams=streams, tracks=tracks)
    F.write_run(folder, run_id, view, arrays)
    run = F.run_entry(run_id, run_id, f"{count} bodies that take from a level on a grid, side by side", {})
    F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-exchange-many", "title": f"{count} bodies side by side, each taking from a medium (a check's own package)", "question": "How is what many bodies took from a field drawn, with where each has been?", "description": "Invented bodies move side by side through an invented medium whose level is saved on a grid, and take from each cell they pass. Nothing here is a result."}, [{"id": "subject-0", "label": "Invented bodies in an invented medium"}], [run], capabilities))
    return folder


PACKAGES = {"field-exchange-drawn": field_exchange_drawn, "exchange-many": exchange_many, "exchange-many-256": lambda out: exchange_many(out, 256), "exchange-many-2000": lambda out: exchange_many(out, 2000), "sheet-renumbered": sheet_renumbered, "junctions-recorded": junctions_recorded, "lined-up": lined_up, "surface-drawn": surface_drawn, "flat-sheet": flat_sheet, "members-one": members_one, "two-cells": two_cells, "sheet-cases": sheet_cases, "rod-among-kinds": rod_among_kinds, "many-forms": many_forms, "many-forms-solid": lambda out: many_forms(out, "many-forms-solid", see=False), "field-many": field_many, "bodies-in-medium": bodies_in_medium, "rods-many": rods_many}


def main(argv):
    out, names = Path(argv[0]), argv[1:]
    for name in names:
        PACKAGES[name](out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
