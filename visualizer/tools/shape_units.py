#!/usr/bin/env python3
"""The published shapes of the protein atlas's units, each stood in its membrane: data/proteins/shapes/units.json.

It takes the surfaces that tools/shape_particle.py makes of Protein Data Bank entries (schema/MACHINE_SHAPES.md), works out where
the membrane lay about each, and writes them together in one pack, each turned so that y is the way out of the cell and 0 the
middle of its membrane. An entry of a membrane protein seldom says where the membrane was: the height, and for a structure with
no turning axis the lean, are the viewer's own estimate and are said to be wherever they are shown.

How a structure is stood. A slab 3 nm thick, the oily core of a membrane, is laid over it: each residue that is not buried counts
by how readily it leaves water for octanol (Wimley and White, 1996, whole residues, kcal/mol), and the slab stands where the sum
over the residues within it is best.
    axis   a ring of like chains stands with its turning axis along the way out, so only the height is looked for; the free search
           is made as well and its lean from the axis written down: how good the search is, where the answer is known;
    free   any other structure is tried every way round, on a grid of directions and then finer about the best.
Which end is out is read from the residues that UniProt places outside the cell, across its membrane and inside it (its features,
matched by the entry's own alignment to UniProt), never from a frame's sign; the tool refuses where the slab and UniProt disagree
(OFF, APART). A junction's channel crosses two membranes: each half is stood by itself, out is the way to the other half, and 0 is
the lower membrane's middle.

How a surface is made light. Marching tetrahedra leave many slivers: every edge shorter than CLOSE is closed up into its middle,
the shortest first, where the surface stays closed and no face turns over; then the whole goes out by the hair that makes good what
it lost, so that it holds its own volume as before.

A shape in the pack is a shape file (cells.visualizer.machine-shape@1) whose `frame` is the membrane's, with `stands` beside it:
    by       axis or free, with `lean_deg` where both were made;
    other    a junction: the height of the other membrane's middle;
    reach    how far the drawn surface goes above and below 0 and from the axis, nm;
    told     how far from 0, by their mean, UniProt's residues outside, across and inside lie, nm, and how many they are.

Standard library only. It reads what it is given (untrusted data) and writes only --out.

    python3 -I tools/shape_particle.py ENTRY.cif.gz --measure data/catalogue/measures/animals.NAME.json --by chains --width 0.6 \\
        --most-triangles 60000 --most-bytes 3000000 --out SHAPES/NAME.json        (for each)
    python3 -I tools/shape_units.py --shapes SHAPES --measures data/catalogue/measures --uniprot places.json.gz \\
        --entry nav1-2=PATH/6J8E.cif.gz ... --out data/proteins/shapes/units.json
"""

from __future__ import annotations

import argparse
import gzip
import heapq
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_particle as M  # noqa: E402  the reader and the frame, used as they are
import shape_particle as S  # noqa: E402

CLOSE = 0.3  # nm: edges shorter than this are closed up
UNIT = 0.02  # nm: the grid the vertices are written on
CORE = 1.5  # nm: half the oily core's thickness
# Water to octanol, kcal/mol a residue (Wimley WC, Creamer TP, White SH, Biochemistry 1996, 35:5109): below zero, it would rather leave water.
LEAVES = {"ALA": 0.50, "ARG": 1.81, "ASN": 0.85, "ASP": 3.64, "CYS": -0.02, "GLN": 0.77, "GLU": 3.63, "GLY": 1.15, "HIS": 2.33, "ILE": -1.12,
          "LEU": -1.25, "LYS": 2.80, "MET": -0.67, "PHE": -1.71, "PRO": 0.14, "SER": 0.46, "THR": 0.25, "TRP": -2.09, "TYR": -0.71, "VAL": -0.46}
STEP = 0.05  # nm: the heights tried
OFF = 0.75  # nm: the most the middle of the residues UniProt has crossing the membrane may lie from the slab's
APART = 1.5  # nm: the least the residues outside and inside must lie apart, by their means
DISTANCE = 1.0  # nm: how near a residue counts as closing another in
# How each structure is placed: the entities that cross the membrane, the UniProt entry whose domains tell the sides (the protein's own
# where the download has it, else the human one of the same gene, whose numbers it shares), and the way. `own` names the entity whose
# own residue numbers are UniProt's, for a file that carries no alignment (the assembly of 3LUT).
KINDS = {
    "nav1-2": {"uniprot": "Q99250"}, "nav1-3": {"uniprot": "Q9NY46"}, "nav1-6": {"uniprot": "Q9UQD0"},
    "kv1-2": {"uniprot": "P16389", "axis": True, "own": "2"}, "kv1-3": {"uniprot": "P22001", "axis": True}, "kv2-1": {"uniprot": "Q14721", "axis": True},
    "kv3-1": {"uniprot": "P48547", "axis": True}, "kir2-1": {"uniprot": "P63252", "axis": True},
    "hcn1": {"uniprot": "O60741", "axis": True}, "hcn4": {"uniprot": "Q9Y3Q4", "axis": True},
    "cav1-2": {"uniprot": "Q13936"}, "cav1-3": {"uniprot": "Q01668"}, "cav2-1": {"uniprot": "O00555"}, "cav2-2": {"uniprot": "Q00975"},
    "cav2-3": {"uniprot": "Q15878"}, "cav3-1": {"uniprot": "O43497"}, "cav3-3": {"uniprot": "Q9P0X4"},
    "cx50-channel": {"uniprot": "P48165", "axis": True, "two": True},
}


def lighter(vertices, triangles):
    """A closed surface with its short edges closed up: vertices (nm) and triangles."""
    points, faces = [list(v) for v in vertices], {n: tuple(tri) for n, tri in enumerate(triangles)}
    of = [set() for _ in points]
    for n, tri in faces.items():
        for v in tri:
            of[v].add(n)

    def facing(tri, moved=None, to=None):
        a, b, c = (to if v in moved else points[v] for v in tri) if moved else (points[v] for v in tri)
        return M.cross([b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)])

    queue = []
    def ask(a, b):
        far = math.dist(points[a], points[b])
        if far < CLOSE:
            heapq.heappush(queue, (far, min(a, b), max(a, b)))
    for tri in triangles:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            if a < b:
                ask(a, b)
    gone = set()
    while queue:
        far, a, b = heapq.heappop(queue)
        if a in gone or b in gone or abs(math.dist(points[a], points[b]) - far) > 1e-9:
            continue
        shared = of[a] & of[b]
        round_a, round_b = ({v for n in of[x] for v in faces[n]} - {a, b} for x in (a, b))
        if len(shared) != 2 or len(round_a & round_b) != 2:
            continue  # closing it would pinch the surface
        to = [(points[a][i] + points[b][i]) / 2 for i in range(3)]
        rest = (of[a] | of[b]) - shared
        turned = False
        for n in rest:
            was, now = facing(faces[n]), facing(faces[n], (a, b), to)
            size = math.sqrt(M.dot(was, was) * M.dot(now, now))
            if size > 0 and M.dot(was, now) < 0.5 * size:
                turned = True
                break
        if turned:
            continue
        points[a] = to
        gone.add(b)
        for n in shared:
            for v in faces.pop(n):
                of[v].discard(n)
        for n in list(of[b]):
            faces[n] = tuple(a if v == b else v for v in faces[n])
            of[a].add(n)
        of[b].clear()
        for v in {v for n in of[a] for v in faces[n]} - {a}:
            ask(a, v)
    used = sorted({v for tri in faces.values() for v in tri})
    number = {old: new for new, old in enumerate(used)}
    points, faces = [points[v] for v in used], [tuple(number[v] for v in tri) for _, tri in sorted(faces.items())]
    # Closed up it holds a little less: every point goes out by as much as makes that good.
    held = S.held(vertices, triangles)
    for _ in range(3):
        ways, area = [[0.0, 0.0, 0.0] for _ in points], 0.0
        for tri in faces:
            normal = facing(tri)
            area += math.sqrt(M.dot(normal, normal)) / 2
            for v in tri:
                for i in range(3):
                    ways[v][i] += normal[i]
        out = (held - S.held(points, faces)) / area
        points[:] = [[p[i] + out * w[i] / (math.sqrt(M.dot(w, w)) or 1) for i in range(3)] for p, w in zip(points, ways)]
    return points, faces


def domains(path, wanted):
    """UniProt's topological domains of the entries wanted: accession -> [(first, last, 1 outside or -1 inside)]."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        results = json.load(handle)["results"]
    out = {}
    for entry in results:
        if entry["primaryAccession"] not in wanted:
            continue
        rows = []
        for item in entry.get("features", []):
            if item["type"] == "Topological domain" and item.get("description", "").split(";")[0] in ("Extracellular", "Cytoplasmic"):
                rows.append((item["location"]["start"]["value"], item["location"]["end"]["value"], 1 if item["description"].startswith("Extracellular") else -1))
            elif item["type"] == "Transmembrane":
                rows.append((item["location"]["start"]["value"], item["location"]["end"]["value"], 0))
        out[entry["primaryAccession"]] = {"name": entry["proteinDescription"].get("recommendedName", {}).get("fullName", {}).get("value", ""), "rows": rows}
    return out


def load(path, left_out):
    """The residues of model 1 but for the entities left out: the alpha carbon in ångström, which way its side chain points, name, entity and number."""
    data = M.categories(M.opened(path), ["atom_site", "entity", "struct_ref", "struct_ref_seq"])
    held = {}
    for row in data["atom_site"]:
        if row.get("group_PDB") != "ATOM" or row.get("pdbx_PDB_model_num", "1") != "1" or row.get("label_entity_id") in left_out:
            continue
        if row.get("label_alt_id") not in (None, "", ".", "?", "A") or row.get("label_atom_id") not in ("CA", "CB"):
            continue
        key = (row.get("auth_asym_id") or row.get("label_asym_id"), row.get("label_seq_id"), row.get("pdbx_PDB_ins_code"))
        item = held.setdefault(key, {"name": (row.get("label_comp_id") or "").upper(), "entity": row.get("label_entity_id"), "number": int(row["label_seq_id"]), "own": int(row["auth_seq_id"])})
        item[row["label_atom_id"]] = tuple(float(row[f"Cartn_{axis}"]) for axis in "xyz")
    return data, [item for item in held.values() if "CA" in item]


def exposed(residues):
    """How far each residue is from buried, 1 to 0, by how many others stand about the end of its side chain."""
    cells, size = {}, DISTANCE * 10
    for item in residues:
        cells.setdefault(tuple(int(math.floor(v / size)) for v in item["CA"]), []).append(item["CA"])
    out = []
    for item in residues:
        x, y, z = item["CA"]
        if "CB" in item:
            way = M.unit([item["CB"][i] - item["CA"][i] for i in range(3)])
            x, y, z = x + 5 * way[0], y + 5 * way[1], z + 5 * way[2]
        i, j, k = (int(math.floor(v / size)) for v in (x, y, z))
        near = 0
        for a in (i - 1, i, i + 1):
            for b in (j - 1, j, j + 1):
                for c in (k - 1, k, k + 1):
                    for p in cells.get((a, b, c), ()):
                        near += (p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2 < size * size
        out.append(max(0.0, min(1.0, (20 - near) / 12)))
    return out


def slab(points, worth, way):
    """The best height of the slab along one way, and its sum."""
    at = [p[0] * way[0] + p[1] * way[1] + p[2] * way[2] for p in points]
    low = min(at) - STEP
    sums = [0.0] * (int((max(at) - low) / STEP) + 3)
    for place, value in zip(at, worth):
        sums[int((place - low) / STEP) + 1] += value
    for n in range(1, len(sums)):
        sums[n] += sums[n - 1]
    width, best = int(round(2 * CORE / STEP)), (-math.inf, 0.0)
    for n in range(len(sums) - width):
        total = sums[n + width] - sums[n]
        if total > best[0]:
            best = (total, low + (n + width / 2) * STEP)
    return best


def about(way, angle, count):
    """Ways leaning by an angle from one way, round it."""
    side = M.unit(M.cross(way, [1, 0, 0] if abs(way[0]) < 0.8 else [0, 1, 0]))
    other = M.cross(way, side)
    return [M.unit([math.cos(angle) * way[i] + math.sin(angle) * (math.cos(2 * math.pi * n / count) * side[i] + math.sin(2 * math.pi * n / count) * other[i]) for i in range(3)]) for n in range(count)]


def search(points, worth):
    """The way and the height at which the slab does best, tried every way round and then finer."""
    count, turn = 900, math.pi * (3 - math.sqrt(5))
    ways = []
    for n in range(count):
        z = 1 - (n + 0.5) / count  # half a sphere: a slab has no up
        r = math.sqrt(1 - z * z)
        ways.append((r * math.cos(turn * n), r * math.sin(turn * n), z))
    best = max((slab(points, worth, way) + (way,) for way in ways), key=lambda one: one[0])
    for angle in (3.0, 1.5, 0.7, 0.3):
        for _ in range(4):
            found = max((slab(points, worth, way) + (tuple(way),) for way in about(best[2], math.radians(angle), 12)), key=lambda one: one[0])
            if found[0] <= best[0]:
                break
            best = found
    return best


def sides(data, residues, points, told, way, middle, own=None):
    """How far along the way, from the slab's middle, the residues UniProt puts outside and inside the cell lie: their means and counts."""
    # Each entity's numbers in UniProt, by the entry's own alignment.
    refs = {row["id"]: row for row in data["struct_ref"]}
    shifts = {}
    for row in data["struct_ref_seq"]:
        ref = refs.get(row.get("ref_id"), {})
        try:
            shifts.setdefault(ref.get("entity_id"), []).append((int(row["seq_align_beg"]), int(row["seq_align_end"]), int(row["db_align_beg"]) - int(row["seq_align_beg"]), row.get("pdbx_db_accession")))
        except (KeyError, ValueError):
            continue
    means = {}
    for side in (1, 0, -1):
        found = []
        for item, point in zip(residues, points):
            numbers = [item["own"]] if item["entity"] == own else [item["number"] + shift for first, last, shift, name in shifts.get(item["entity"], []) if first <= item["number"] <= last and name in told["names"]]
            if any(a <= numbers[0] <= b and s == side for a, b, s in told["rows"]) if numbers else False:
                found.append(M.dot(point, way) - middle)
        means[side] = (sum(found) / len(found) if found else None, len(found))
    return means


def place(name, path, args, told):
    """One structure's row of the table."""
    kind = KINDS[name]
    shape = json.loads((args.shapes / f"{name}.json").read_text(encoding="utf-8"))
    record = argparse.Namespace(entry=str(path), measure=str(args.measures / f"animals.{name}.json"), exclude=[], part=[], frame_from=None, frame_to=None, frame_along=None, frame_turn=None, ribosome=False, large=[], small=[])
    S.from_measure(record)
    left = tuple(one for given in record.exclude for one in given.split(",") if one)
    data, residues = load(path, left)
    _, every = S.residues(data, left)
    chosen = {}
    for text in record.part:
        part, ids = text.split("=")
        by, ids = ("chain", ids[7:]) if ids.startswith("chains:") else ("entity", ids)
        ids = ids.split(",")
        chosen[part] = [xyz for xyz, entity, chain in every if (chain if by == "chain" else entity) in ids]
    origin, frame, words = S.frame_of(data, every, record, chosen, left)
    if words != shape["frame"]:
        raise SystemExit(f"{name}: the frame worked out is not the shape's own ({words!r}, {shape['frame']!r})")
    points = [tuple(M.dot([item["CA"][i] - origin[i] for i in range(3)], axis) / 10 for axis in frame) for item in residues]
    worth = [-LEAVES.get(item["name"], 0.0) * open_ for item, open_ in zip(residues, exposed(residues))]
    mine = told[kind["uniprot"]]
    row = {"by": "axis" if kind.get("axis") else "free"}
    if kind.get("two"):
        # Each half by itself, the way out being the way to the other.
        out = (0.0, 1.0, 0.0)
        halves = [[(p, w) for p, w in zip(points, worth) if side * p[1] > 0] for side in (-1, 1)]
        low, high = (slab([p for p, _ in half], [w for _, w in half], out)[1] for half in halves)
        means = [sides(data, [r for r, p in zip(residues, points) if side * p[1] > 0], [p for p in points if side * p[1] > 0], mine, (0.0, -float(side), 0.0), -side * at) for side, at in ((-1, low), (1, high))]
        row["other"] = round(high - low, 2)
        means = means[0]
        way, middle = out, low
    else:
        if kind.get("axis"):
            way = (0.0, 1.0, 0.0)
            score, middle = slab(points, worth, way)
            found = search(points, worth)
            row["lean_deg"] = round(math.degrees(math.acos(min(1.0, abs(M.dot(found[2], way))))), 1)
        else:
            score, middle, way = search(points, worth)
        means = sides(data, residues, points, mine, way, middle, kind.get("own"))
        if (means[-1][0] or 0) > 0:
            way, middle = tuple(-v for v in way), -middle
            means = {side: (-mean if count else None, count) for side, (mean, count) in means.items()}
    # UniProt may place no residue of the entry outside (Kv3.1's loops there are not in it); inside, and across, it must.
    if not means[-1][1] or not means[0][1] or abs(means[0][0]) > OFF or (means[1][0] if means[1][1] else means[0][0]) - means[-1][0] < APART:
        raise SystemExit(f"{name}: the slab does not lie where UniProt has the entry's residues ({means}); nothing is made")
    within = [p for p in points if abs(M.dot(p, way) - middle) < CORE]
    centre = [sum(p[i] for p in within) / len(within) for i in range(3)] if not kind.get("axis") else [0.0, 0.0, 0.0]
    # The membrane's frame: y the way out, x the shape's own first axis made square to it (it is seen from the front as it was).
    x = M.unit([(1.0, 0.0, 0.0)[i] - way[0] * way[i] for i in range(3)]) if abs(way[0]) < 0.9 else M.unit([(0.0, 1.0, 0.0)[i] - way[1] * way[i] for i in range(3)])
    z = M.cross(x, way)
    foot = [centre[i] - way[i] * M.dot(centre, way) for i in range(3)]
    made, reach, was = [], {"top": 0.0, "bottom": 0.0, "radius": 0.0}, [0.0, 0.0]
    for mesh in shape["meshes"]:
        flat = mesh["vertices"]
        old = [[flat[n + i] * shape["unit_nm"] for i in range(3)] for n in range(0, len(flat), 3)]
        faces = [tuple(mesh["triangles"][n:n + 3]) for n in range(0, len(mesh["triangles"]), 3)]
        new, fewer = lighter(old, faces)
        volumes = S.held(old, faces), S.held(new, fewer)
        if abs(volumes[1] - volumes[0]) > 0.005 * volumes[0]:
            raise SystemExit(f"{name}: closing up {mesh['id']}'s short edges changed what it holds, {volumes}; nothing is made")
        stood = [(M.dot([v[i] - foot[i] for i in range(3)], x), M.dot(v, way) - middle, M.dot([v[i] - foot[i] for i in range(3)], z)) for v in new]
        for px, py, pz in stood:
            reach = {"top": max(reach["top"], py), "bottom": min(reach["bottom"], py), "radius": max(reach["radius"], math.hypot(px, pz))}
        made.append({**mesh, "vertices": [int(round(v / UNIT)) for point in stood for v in point], "triangles": [v for tri in fewer for v in tri]})
    row["reach"] = {key: round(value, 1) for key, value in reach.items()}
    row["told"] = {"uniprot": kind["uniprot"], **{side: [means[key][0] and round(means[key][0], 1), means[key][1]] for side, key in (("outside", 1), ("across", 0), ("inside", -1))}}
    counts = {"meshes": len(made), "vertices": sum(len(mesh["vertices"]) for mesh in made) // 3, "triangles": sum(len(mesh["triangles"]) for mesh in made) // 3}
    frame = "the membrane's: origin in its middle, on the axis; y the way out of the cell, by the viewer's own estimate" + ("; the lower of its two membranes" if kind.get("two") else "")
    return {**shape, "tool": "tools/shape_units.py, of tools/shape_particle.py's", "frame": frame, "unit_nm": UNIT, "counts": counts, "meshes": made, "stands": row}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--shapes", type=Path, required=True)
    parser.add_argument("--measures", type=Path, required=True)
    parser.add_argument("--uniprot", type=Path, required=True)
    parser.add_argument("--entry", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    entries = dict(one.split("=", 1) for one in args.entry)
    told = domains(args.uniprot, {kind["uniprot"] for kind in KINDS.values()})
    # An entry may name another entry of UniProt for the same protein: the sheep's connexin 50, and an unreviewed one of human Kv3.1.
    others = {"P48165": ["P55917"], "P48547": ["Q3KNS8"]}
    for accession, one in told.items():
        one["names"] = {accession, *others.get(accession, [])}
    shapes = {}
    for name, path in entries.items():
        shape = shapes[name] = place(name, Path(path), args, told)
        print(name, json.dumps(shape["counts"]), json.dumps(shape["stands"]), file=sys.stderr, flush=True)
    data = {
        "format": "cells.visualizer.unit-shapes@1",
        "tool": "tools/shape_units.py",
        "note": "Each surface is the viewer's own, worked out from an entry's coordinates, an illustration: the Protein Data Bank states no surface. Where the membrane lies about it is the viewer's own estimate too: no entry states it.",
        "definition": f"stands: lengths in nanometres from the middle of the membrane, y the way out of the cell; edges shorter than {CLOSE:g} nm closed up",
    }
    head = json.dumps(data, ensure_ascii=False, separators=(",", ":"))[:-1]
    rows = ",\n".join(f"{json.dumps(name)}:{json.dumps(shape, ensure_ascii=False, separators=(',', ':'))}" for name, shape in shapes.items())
    text = f'{head},"shapes":{{\n{rows}\n}}}}\n'
    (args.out.write_text(text, encoding="utf-8") if args.out else sys.stdout.write(text))


if __name__ == "__main__":
    main()
