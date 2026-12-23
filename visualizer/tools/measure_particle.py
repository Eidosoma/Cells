#!/usr/bin/env python3
"""How large a ribosome, or any machine, is: measured by the viewer from a Protein Data Bank entry's own coordinates.

The Cell view draws a bacterium's ribosome from this measure (schema/SPECIES_SHAPES.md, `ribosome`),
and a machine's closer view may be drawn from the machine mode below.
A PDB entry states no size: every number here is the viewer's own, worked out from the entry's
polymer atoms (model 1, `ATOM` records of `_atom_site`), and is named so wherever it is written.

What it measures, for the two subunits together and for each one (an entity is in the large
subunit or the small one by its own description: 23S, 5S, 50S or a large-subunit protein; 16S,
30S or a small-subunit protein; anything else, such as a tRNA or a messenger, is reported and
left out; a eukaryote's 28S, 5.8S, 25S, 60S, 18S and 40S and its eL, eS, uL and uS proteins
are named too):

- the centre of its atoms, and its own three axes: the axes of its atoms' spread, longest first;
- across each axis, the ellipsoid of the same spread: a solid ellipsoid whose variance along an
  axis is a fifth of its half-width squared, so each half-width is the square root of five
  times the atoms' variance along that axis. This is the shape the picture draws;
- beside it, the farthest atoms along each axis, and the middle 98% of them;
- the radius of gyration.

And how the small subunit lies on the large one, in a frame fixed by the particle itself: y runs
from the large subunit's centre to the small one's, x is the whole particle's longest axis made
square to y (the next one where the longest runs along y), z completes a right-handed frame;
its origin is the centre of both subunits' atoms. Each
subunit's centre and its axes are given in that frame. An axis's sign is chosen so that its
largest part is positive, and the third axis so that each subunit's frame is right-handed, so
that two entries give comparable numbers and a drawing is never mirrored.

The machine mode (`--machine`) measures any machine. The whole: every polymer atom of model 1
(one place for an atom given in alternatives), but for the entities left out with --exclude (a
ribosome's translocon, a polymerase's DNA). Named parts, each by the entity ids or the author
chain ids the caller states (never by a name's pattern), and each chain's own body: each with
its atoms, centre, own axes, the ellipsoid of the same spread, its farthest atoms and radius of
gyration. A frame: with --frame-from and --frame-to, the origin the whole's centre, y from the
first part's centre to the second's, x the whole's longest axis made square to y, z = x × y;
without them, the whole's own axes. Or, for a machine of like chains round one axis (a channel round its
pore), --frame-turn: y the axis they turn about, worked out by laying the first chain on each of the others,
and --frame-up, what lies towards its upper end (a channel's outside loops), or --frame-down, towards its
lower one; refused where the chains
do not turn about one axis, or where those residues lie at neither end. Every centre and axis is given in
that frame, signs settled as above. And how whole each entity is: its copies, the residues modelled against its sequence
(`_entity_poly_seq`) and the atoms to a modelled residue. A biological assembly's file
(`<id>-assembly1.cif.gz`) is taken as the machine, its copies as the chains it holds.

The ring mode (`--ring`) measures a machine deposited as one unit of a ring (a nuclear pore's spoke): the axis its first
assembly's operators turn about (they must turn about one axis and leave it in place), and from the unit's polymer atoms the
ring's width across, its opening and its height along that axis, each beside the middle 98% of the atoms. The copies are
never built: the operators place them round the axis, so the unit's own distances from it are the ring's.

Standard library only. It reads the files it is given (untrusted data: an mmCIF file, gzipped
or not, parsed by the small reader below) and writes only the file named by --out. It refuses,
and writes nothing, where a subunit, a part or a frame's part has no atom.

    python3 -I tools/measure_particle.py ENTRY.cif.gz [MORE.cif.gz ...] [--exclude IDS] [--out FILE]
    python3 -I tools/measure_particle.py --machine ENTRY.cif.gz [--exclude IDS] \
        [--part NAME=ENTITY,ENTITY | --part NAME=chains:A,B ...] [--frame-from PART --frame-to PART [--frame-along PART]] \
        [--frame-turn ENTITY|chains:A,B,C --frame-up|--frame-down ENTITY[:FROM-TO,FROM-TO]] [--out FILE]
    python3 -I tools/measure_particle.py --ring ENTRY.cif.gz [MORE.cif.gz ...] [--exclude IDS] [--out FILE]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path

TOKEN = re.compile(r'"[^"]*"(?=\s|$)|\'[^\']*\'(?=\s|$)|\S+')
DEFINITION = (
    "each subunit as the ellipsoid of the same spread as its polymer atoms (model 1): along each of its own three axes "
    "a half-width of the square root of five times the atoms' variance; the farthest atoms beside it"
)
LARGE = re.compile(r"\b50s\b|\b23s\b|\b5s\b|large ribosomal subunit|large subunit ribosomal protein|ribosomal protein [bu]?l\d"
                   r"|\b60s\b|\b28s\b|\b25s\b|\b5\.8s\b|ribosomal protein [eu]l\d|\b[eu]l\d+[a-z]?\b", re.I)
SMALL = re.compile(r"\b30s\b|\b16s\b|small ribosomal subunit|small subunit ribosomal protein|ribosomal protein [bu]?s\d"
                   r"|\b40s\b|\b18s\b|ribosomal protein [eu]s\d|\b[eu]s\d+[a-z]?\b", re.I)
MACHINE_DEFINITION = (
    "the whole, each named part and each chain as the ellipsoid of the same spread as its polymer atoms (model 1, one place for an atom "
    "given in alternatives): along each of its own three axes a half-width of the square root of five times the atoms' variance; the "
    "farthest atoms beside it"
)


def opened(path):
    """The file's text, gzipped or not."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode("utf-8", errors="replace")


def categories(text, wanted):
    """Each wanted category's rows, as dicts of its items: from loops, and from items given one a line."""
    out = {name: [] for name in wanted}
    single = {name: {} for name in wanted}
    names, row, mode, block, pending = [], [], None, None, None
    for line in text.splitlines():
        if block is not None:
            if line.startswith(";"):
                tokens, block = [" ".join(block)], None
            else:
                block.append(line)
                continue
        elif line.startswith(";"):
            block = [line[1:]]
            continue
        elif line.startswith("#"):
            mode, names, row = None, [], []
            continue
        else:
            tokens = [t[1:-1] if len(t) > 1 and t[0] in "\"'" and t[-1] == t[0] else t for t in TOKEN.findall(line)]
        if not tokens:
            continue
        if tokens[0] == "loop_":
            mode, names, row = "names", [], []
            continue
        if mode == "names" and tokens[0].startswith("_"):
            names.append(tokens[0])
            continue
        if mode in ("names", "rows") and names:
            mode = "rows"
            category = names[0].split(".")[0][1:]
            if category not in out:
                continue
            row.extend(tokens)
            while len(row) >= len(names):
                out[category].append(dict(zip((name.split(".", 1)[1] for name in names), row[: len(names)])))
                del row[: len(names)]
            continue
        if tokens[0].startswith("_") and "." in tokens[0]:
            category, item = tokens[0][1:].split(".", 1)
            if category in single:
                if len(tokens) > 1:
                    single[category][item] = tokens[1]
                else:
                    pending = (category, item)
            continue
        if pending:
            single[pending[0]][pending[1]] = tokens[0]
            pending = None
    for category, items in single.items():
        if items and not out[category]:
            out[category].append(items)
    return out


def eigen(matrix):
    """The eigenvalues and unit eigenvectors of a symmetric 3 by 3 matrix, largest first (Jacobi's method)."""
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(100):
        p, q = max(((0, 1), (0, 2), (1, 2)), key=lambda pq: abs(a[pq[0]][pq[1]]))
        if abs(a[p][q]) < 1e-14 * max(1.0, abs(a[p][p]) + abs(a[q][q])):
            break
        theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(theta), math.sin(theta)
        for k in range(3):
            akp, akq = a[k][p], a[k][q]
            a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
        for k in range(3):
            apk, aqk = a[p][k], a[q][k]
            a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
        for k in range(3):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    order = sorted(range(3), key=lambda i: -a[i][i])
    return [a[i][i] for i in order], [[v[k][i] for k in range(3)] for i in order]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    length = math.sqrt(dot(a, a))
    return [x / length for x in a]


def settled(axes):
    """Axes with each sign fixed (its largest part positive) and the third set so that the frame is right-handed."""
    out = []
    for axis in axes[:2]:
        big = max(range(3), key=lambda i: abs(axis[i]))
        out.append(axis if axis[big] >= 0 else [-x for x in axis])
    out.append(cross(out[0], out[1]))
    return out


def spread(points):
    """Centre, own axes, the ellipsoid of the same spread and the farthest atoms of a set of points (in ångström)."""
    n = len(points)
    centre = [sum(p[i] for p in points) / n for i in range(3)]
    cov = [[0.0] * 3 for _ in range(3)]
    for p in points:
        d = [p[i] - centre[i] for i in range(3)]
        for i in range(3):
            for j in range(i, 3):
                cov[i][j] += d[i] * d[j]
    for i in range(3):
        for j in range(i, 3):
            cov[i][j] /= n
            cov[j][i] = cov[i][j]
    values, axes = eigen(cov)
    farthest, middle = [], []
    for axis in axes:
        along = sorted(dot([p[i] - centre[i] for i in range(3)], axis) for p in points)
        farthest.append(along[-1] - along[0])
        middle.append(along[int(0.99 * n) - 1] - along[int(0.01 * n)])
    return {"atoms": n, "centre": centre, "axes": axes, "half": [math.sqrt(5 * max(value, 0.0)) for value in values], "farthest": farthest, "middle": middle, "gyration": math.sqrt(sum(values))}


def nm(value, places=2):
    return round(value / 10, places) + 0.0  # never "-0.0"


def named(path):
    """The entry's id, and the biological assembly its file holds, or None: `1G4A-assembly1.cif.gz` is 1G4A's assembly 1."""
    stem = Path(path).name.split(".")[0]
    match = re.fullmatch(r"(.+?)-assembly(\d+)", stem, re.I)
    return (match.group(1).upper(), match.group(2)) if match else (stem.upper(), None)


def described(data, path):
    """What the file says it is: its id, the assembly it holds, its title, method and resolution."""
    entry, assembly = named(path)
    resolution = data["em_3d_reconstruction"][0].get("resolution") if data["em_3d_reconstruction"] else (data["refine"][0].get("ls_d_res_high") if data["refine"] else None)
    return {
        "entry": entry,
        **({"assembly": assembly} if assembly else {}),
        "title": data["struct"][0].get("title") if data["struct"] else None,
        "method": data["exptl"][0].get("method") if data["exptl"] else None,
        "resolution_A": resolution,
    }


def sides(names, exclude=(), named=None):
    """Each entity's subunit in the two-subunit mode: the caller's word where it names the entity (`named`, entity id -> large or
    small: by ids, never by a name's pattern), else by its own description; None where neither places it."""
    named = named or {}
    return {entity: named.get(entity) or ("large" if LARGE.search(description) else "small" if SMALL.search(description) else None) for entity, description in names.items() if entity not in exclude}


def measure(path, exclude=(), named=None):
    """One entry's measure as a ribosome: what the file says it is, and the particle's sizes and the arrangement of its two subunits.
    `named` places entities the caller names in a subunit (a chain whose description names neither, such as RACK1)."""
    data = categories(opened(path), ["entity", "atom_site", "struct", "exptl", "em_3d_reconstruction", "refine"])
    names = {row.get("id"): row.get("pdbx_description", "") for row in data["entity"]}
    named = named or {}
    for entity in named:
        if entity not in names:
            raise SystemExit(f"{Path(path).name}: the entity {entity} named for a subunit is not in the entry; nothing is measured")
    placed = sides(names, exclude, named)
    sets, found = {"large": [], "small": [], "other": []}, {"large": set(), "small": set(), "other": set()}
    chains = {}
    for row in data["atom_site"]:
        if row.get("group_PDB") != "ATOM" or row.get("pdbx_PDB_model_num", "1") != "1" or row.get("label_entity_id") in exclude:
            continue
        entity = row.get("label_entity_id")
        description = names.get(entity, "")
        side = placed.get(entity) or "other"
        try:
            sets[side].append((float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"])))
        except (KeyError, ValueError):
            continue
        found[side].add(description)
        chains.setdefault((row.get("auth_asym_id") or row.get("label_asym_id"), entity), side)
    # Every polymer chain, as it was placed: by its description, by the caller's word, or left out (on the error stream, so
    # that the record itself is as it was).
    for (chain, entity), side in chains.items():
        how = "left out" if side == "other" else f"{side}, by the caller" if entity in named else f"{side}, by its description"
        print(f"{Path(path).name}: chain {chain} (entity {entity}, {names.get(entity, '')}): {how}", file=sys.stderr)
    for entity in named:
        if not any(owner == entity for _, owner in chains):
            raise SystemExit(f"{Path(path).name}: the entity {entity} named for a subunit has no atoms; nothing is measured")
    if not sets["large"] or not sets["small"]:
        raise SystemExit(f"{Path(path).name}: no atoms of {'a large' if not sets['large'] else 'a small'} subunit were found; nothing is measured")
    whole, large, small = spread(sets["large"] + sets["small"]), spread(sets["large"]), spread(sets["small"])
    # The particle's own frame: y from the large subunit's centre to the small one's, x its longest axis made square to y.
    y = unit([small["centre"][i] - large["centre"][i] for i in range(3)])
    # The longest of the particle's own axes that is not along y (within about 6 degrees of it), made square to y.
    for x in whole["axes"]:
        x = [x[i] - dot(x, y) * y[i] for i in range(3)]
        if dot(x, x) > 0.01:
            break
    x = unit(x)
    big = max(range(3), key=lambda i: abs(x[i]))
    if x[big] < 0:
        x = [-v for v in x]
    z = cross(x, y)
    frame = [x, y, z]
    inside = lambda vector: [dot(vector, axis) for axis in frame]  # noqa: E731
    def subunit(part):
        return {
            "atoms": part["atoms"],
            "centre_nm": [nm(v) for v in inside([part["centre"][i] - whole["centre"][i] for i in range(3)])],
            "axes": [[round(v, 4) + 0.0 for v in axis] for axis in settled([inside(axis) for axis in part["axes"]])],
            "across_nm": [nm(2 * h, 1) for h in part["half"]],
            "farthest_nm": [nm(v, 1) for v in part["farthest"]],
            "radius_of_gyration_nm": nm(part["gyration"]),
        }
    return {
        **described(data, path),
        **({"placed_by_the_caller": {entity: {"subunit": side, "description": names.get(entity, "")} for entity, side in sorted(named.items())}} if named else {}),
        "left_out": sorted(found["other"]),
        "whole": {
            "atoms": whole["atoms"],
            "across_nm": [nm(2 * h, 1) for h in whole["half"]],
            "farthest_nm": [nm(v, 1) for v in whole["farthest"]],
            "middle_98_percent_nm": [nm(v, 1) for v in whole["middle"]],
            "radius_of_gyration_nm": nm(whole["gyration"]),
        },
        "large": subunit(large),
        "small": subunit(small),
        "between_centres_nm": nm(math.dist(large["centre"], small["centre"]), 1),
    }


def framed(whole, y=None):
    """A right-handed frame for the whole: y as given and x its longest axis made square to y (the next one if the longest runs along
    y), z = x × y; or, with no y, its own axes, longest first. Each sign is settled as `settled` settles it."""
    if y is None:
        return settled(whole["axes"])
    for x in whole["axes"]:
        x = [x[i] - dot(x, y) * y[i] for i in range(3)]
        if dot(x, x) > 0.01:
            break
    x = unit(x)
    big = max(range(3), key=lambda i: abs(x[i]))
    if x[big] < 0:
        x = [-v for v in x]
    return [x, y, cross(x, y)]


def body(points, origin, inside):
    """One body's measure: its atoms, its centre and own axes in the frame, the ellipsoid of the same spread, its farthest atoms."""
    part = spread(points)
    return {
        "atoms": part["atoms"],
        "centre_nm": [nm(v) for v in inside([part["centre"][i] - origin[i] for i in range(3)])],
        "axes": [[round(v, 4) + 0.0 for v in axis] for axis in settled([inside(axis) for axis in part["axes"]])],
        "across_nm": [nm(2 * h, 1) for h in part["half"]],
        "farthest_nm": [nm(v, 1) for v in part["farthest"]],
        "radius_of_gyration_nm": nm(part["gyration"]),
    }


def laid_frame(axes, y):
    """A right-handed frame laid along a part: x that part's longest axis (`axes`, its own, longest first; the sign set so that
    its largest component is positive), y as given made square to x, z = x × y. A y that runs along the part gives no frame."""
    x = unit(axes[0])
    big = max(range(3), key=lambda i: abs(x[i]))
    if x[big] < 0:
        x = [-v for v in x]
    square = [y[i] - dot(y, x) * x[i] for i in range(3)]
    if dot(square, square) < 1e-6:
        raise SystemExit("the frame's y runs along the part it is laid along; no frame is made")
    square = unit(square)
    return [x, square, cross(x, square)]


def turning_axis(file, chains, marks):
    """The one axis that like chains turn about (a channel's pore), and how certain it is: the first chain's alpha carbons laid on
    each other chain's by least squares. Each such turn is of more than 5°, its axis (the direction it leaves alone) lies within 2°
    of their mean, it carries the chains no more than 0.2 nm along the mean, and it leaves the one line that suits all the turns
    best in place within 0.3 nm; else there is no axis. A ring of which a chain is of another kind (a V-ATPase's) has one too."""
    if len(chains) < 2:
        raise SystemExit(f"{file}: --frame-turn needs two like chains or more; it has {len(chains)}; nothing is measured")
    moves, axes, turns, fits = [], [], [], []
    for other in chains[1:]:
        common = sorted(set(marks[chains[0]]) & set(marks[other]), key=int)
        if len(common) < 10:
            raise SystemExit(f"{file}: the chains {chains[0]} and {other} share {len(common)} residues; too few for their turn; nothing is measured")
        rotation, shift, left = fitted([(marks[chains[0]][seq], marks[other][seq]) for seq in common])
        # The direction a rotation leaves alone is the first axis of its symmetric half, at any angle but none (a half turn too).
        values, vectors = eigen_any([[(rotation[i][j] + rotation[j][i]) / 2 for j in range(3)] for i in range(3)])
        turn = math.degrees(math.acos(max(-1.0, min(1.0, (values[1] + values[2]) / 2))))
        if turn < 5:
            raise SystemExit(f"{file}: the chains {chains[0]} and {other} are turned {turn:.1f}° one from the other: no axis; nothing is measured")
        axes.append(vectors[0] if not axes or dot(vectors[0], axes[0]) >= 0 else [-v for v in vectors[0]])
        moves.append((rotation, shift))
        turns.append(round(turn, 1))
        fits.append(left)
    mean = unit([sum(axis[i] for axis in axes) for i in range(3)])
    apart = max(math.degrees(math.acos(max(-1.0, min(1.0, dot(axis, mean))))) for axis in axes)
    # The line's point beside the chains' middle: (I - R) p = t for every turn, by least squares, from that middle.
    count = sum(len(marks[c]) for c in chains)
    middle = [sum(p[i] for c in chains for p in marks[c].values()) / count for i in range(3)]
    normal, right, steps = [[mean[i] * mean[j] for j in range(3)] for i in range(3)], [0.0] * 3, []
    for rotation, shift in moves:
        less = [[(1.0 if i == j else 0.0) - rotation[i][j] for j in range(3)] for i in range(3)]
        step = [dot(rotation[i], middle) + shift[i] - middle[i] for i in range(3)]
        steps.append((less, step))
        for i in range(3):
            for j in range(3):
                normal[i][j] += sum(less[k][i] * less[k][j] for k in range(3))
            right[i] += sum(less[k][i] * step[k] for k in range(3))
    beside = solved(normal, right)
    if beside is None:
        raise SystemExit(f"{file}: the axis's place cannot be worked out from the turns; nothing is measured")
    left = [[step[i] - dot(less[i], beside) for i in range(3)] for less, step in steps]
    along = max(abs(dot(rest, mean)) for rest in left)
    aside = max(math.sqrt(max(0.0, dot(rest, rest) - dot(rest, mean) ** 2)) for rest in left)
    if apart > 2 or along > 2 or aside > 3:
        raise SystemExit(f"{file}: the chains {','.join(chains)} do not turn about one axis (their axes lie up to {apart:.1f}° from their mean; the turns carry them up to "
                         f"{along / 10:.2f} nm along it and leave its line {aside / 10:.2f} nm out of place); nothing is measured")
    return mean, [middle[i] + beside[i] for i in range(3)], {"chains": list(chains), "turns_deg": turns, "axes_apart_deg": round(apart, 2), "fit_rms_nm": nm(max(fits), 2)}


def turned_y(data, file, turn, up, exclude=()):
    """The y of a machine that stands on the axis its like chains turn about, and how it was found: `turn` as `part_of` gives it, `up`
    as `end_of` does. Read from the entry's rows by itself, so that the shape tool stands a surface on the same axis."""
    by, ids = turn
    entity, ranges, end = up
    marks, held, ends = {}, {}, []
    for row in data["atom_site"]:
        if row.get("group_PDB") != "ATOM" or row.get("pdbx_PDB_model_num", "1") != "1" or row.get("label_entity_id") in exclude or row.get("label_alt_id") not in (None, "", ".", "?", "A"):
            continue
        seq = str(row.get("label_seq_id"))
        if not seq.isdigit():
            continue
        try:
            xyz = (float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"]))
        except (KeyError, ValueError):
            continue
        chain = row.get("auth_asym_id") or row.get("label_asym_id")
        if row.get("label_atom_id") == "CA" and (row.get("label_entity_id") if by == "entities" else chain) in ids:
            marks.setdefault(chain, {})[seq] = xyz
            held[chain] = row.get("label_entity_id")
        if row.get("label_entity_id") == entity and (not ranges or any(lo <= int(seq) <= hi for lo, hi in ranges)):
            ends.append(xyz)
    if len(set(held.values())) != 1:
        raise SystemExit(f"{file}: --frame-turn {','.join(ids)} names chains of {len(set(held.values()))} entities; give one entity, or chains of one; nothing is measured")
    y, middle, turned = turning_axis(file, list(marks), marks)
    if not ends:
        raise SystemExit(f"{file}: --frame-{end} names no atom; nothing is measured")
    height = sum(dot([point[i] - middle[i] for i in range(3)], y) for point in ends) / len(ends)
    if abs(height) < 5:
        raise SystemExit(f"{file}: --frame-{end}'s residues lie {abs(height) / 10:.2f} nm from the chains' middle along the axis, at neither end; nothing is measured")
    y = y if (height > 0) == (end == "up") else [-v for v in y]
    return y, {"turn": turned, end: {"entity": entity, "residues": [list(pair) for pair in ranges], "from_the_middle_nm": nm(abs(height), 1)}}


def measure_machine(path, parts, exclude=(), frame=None, along=None, turn=None, up=None):
    """One entry's measure as a machine: the whole, the parts the caller names, each chain, and how whole each entity is."""
    data = categories(opened(path), ["entity", "entity_poly_seq", "atom_site", "struct", "exptl", "em_3d_reconstruction", "refine"])
    file = Path(path).name
    names = {row.get("id"): row.get("pdbx_description", "") for row in data["entity"]}
    atoms = []  # (x, y, z), entity id, author chain id, residue number in the sequence
    for row in data["atom_site"]:
        if row.get("group_PDB") != "ATOM" or row.get("pdbx_PDB_model_num", "1") != "1" or row.get("label_entity_id") in exclude:
            continue
        if row.get("label_alt_id") not in (None, "", ".", "?", "A"):
            continue  # one place for an atom given in alternatives: the first
        try:
            xyz = (float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"]))
        except (KeyError, ValueError):
            continue
        atoms.append((xyz, row.get("label_entity_id"), row.get("auth_asym_id") or row.get("label_asym_id"), row.get("label_seq_id")))
    if not atoms:
        raise SystemExit(f"{file}: no polymer atoms in model 1; nothing is measured")
    chosen = {}
    for name, (by, ids) in parts.items():
        points = [atom[0] for atom in atoms if (atom[1] if by == "entities" else atom[2]) in ids]
        if not points:
            raise SystemExit(f"{file}: the part {name} ({by} {','.join(ids)}) names no atom; nothing is measured")
        chosen[name] = points
    whole = spread([atom[0] for atom in atoms])
    between = turned = None
    if turn:
        y, turned = turned_y(data, file, turn, up, exclude)
        axes = framed(whole, y)
    elif frame:
        start, end = spread(chosen[frame[0]])["centre"], spread(chosen[frame[1]])["centre"]
        y = unit([end[i] - start[i] for i in range(3)])
        # Laid along a part (--frame-along): that part's longest axis along x, the tray's, and y from the one part to the other
        # made square to it, so that the rest stands on that part; else x the whole's longest axis made square to y.
        axes = laid_frame(spread(chosen[along])["axes"], y) if along else framed(whole, y)
        between = nm(math.dist(start, end), 1)
    else:
        axes = framed(whole)
    inside = lambda vector: [dot(vector, axis) for axis in axes]  # noqa: E731
    origin = whole["centre"]
    # Each chain, in the order the file gives them.
    chains = {}
    for xyz, entity, chain, _ in atoms:
        chains.setdefault(chain, (entity, []))[1].append(xyz)
    # How whole each entity is: its copies, the residues modelled against its sequence, the atoms to a modelled residue.
    length = {}
    for row in data["entity_poly_seq"]:
        length.setdefault(row.get("entity_id"), set()).add(row.get("num"))
    counted = {}
    for _, entity, chain, residue in atoms:
        item = counted.setdefault(entity, {"chains": set(), "residues": set(), "atoms": 0})
        item["chains"].add(chain)
        item["atoms"] += 1
        if residue not in (None, ".", "?"):
            item["residues"].add((chain, residue))
    entities = []
    for entity, item in counted.items():
        copies, residues, sequence = len(item["chains"]), len(item["residues"]), len(length.get(entity, ()))
        entities.append({
            "entity": entity, "description": names.get(entity, ""), "copies": copies,
            "sequence_length": sequence or None,
            "residues_modelled_per_copy": round(residues / copies, 1) if copies else 0,
            "modelled_share": round(residues / copies / sequence, 3) if sequence and copies else None,
            "atoms_per_modelled_residue": round(item["atoms"] / residues, 2) if residues else None,
        })
    return {
        **described(data, path),
        "left_out": [{"entity": entity, "description": names.get(entity, "")} for entity in exclude if entity in names],
        "whole": {
            "atoms": whole["atoms"],
            "axes": [[round(v, 4) + 0.0 for v in axis] for axis in settled([inside(axis) for axis in whole["axes"]])],
            "across_nm": [nm(2 * h, 1) for h in whole["half"]],
            "farthest_nm": [nm(v, 1) for v in whole["farthest"]],
            "middle_98_percent_nm": [nm(v, 1) for v in whole["middle"]],
            "radius_of_gyration_nm": nm(whole["gyration"]),
        },
        **({"frame": {"from": frame[0], "to": frame[1], **({"along": along} if along else {}), "between_centres_nm": between}} if frame else {"frame": turned} if turned else {}),
        "parts": {name: {"by": parts[name][0], "ids": list(parts[name][1]), **body(points, origin, inside)} for name, points in chosen.items()},
        "chains": [{"chain": chain, "entity": entity, "description": names.get(entity, ""), **body(points, origin, inside)} for chain, (entity, points) in chains.items()],
        "entities": entities,
    }


RING_DEFINITION = (
    "a ring of copies of the deposited unit round one axis: the unit's polymer atoms (model 1, one place for an atom given in "
    "alternatives), and the axis that its first biological assembly's own operators turn about (_pdbx_struct_assembly_gen and "
    "_pdbx_struct_oper_list); across, twice the farthest atom's distance from the axis; the opening, twice the nearest atom's; "
    "the height, the atoms' extent along the axis; each beside it for the middle 98% of the atoms. Each number rests on single "
    "atoms of a model"
)


def operator_ids(expression):
    """The operator ids of an assembly's expression: `1,2,3`, `(1-8)` or `1-4,6`; None for a product of two lists."""
    text = (expression or "").strip()
    if re.search(r"\)\s*\(", text):
        return None
    ids = []
    for piece in text.strip("()").split(","):
        piece = piece.strip()
        if re.fullmatch(r"\d+-\d+", piece):
            lo, hi = (int(x) for x in piece.split("-"))
            ids.extend(str(n) for n in range(lo, hi + 1))
        elif piece:
            ids.append(piece)
    return ids


def solved(a, b):
    """x with a x = b for a 3 by 3 matrix (Cramer's rule); None where a is singular."""
    def det(m):
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    whole = det(a)
    if abs(whole) < 1e-9:
        return None
    return [det([[b[r] if c == k else a[r][c] for c in range(3)] for r in range(3)]) / whole for k in range(3)]


def ring_axis(data, file):
    """The axis that assembly 1's operators turn about: its direction, a point on it (Å) and how many copies the operators make."""
    # Its rows may give the operators in one list or one a row, each applied to the same chains: the whole deposited unit.
    rows = [row for row in data["pdbx_struct_assembly_gen"] if row.get("assembly_id") == "1"]
    lists = [operator_ids(row.get("oper_expression")) for row in rows]
    chains = {"".join((row.get("asym_id_list") or "").split()) for row in rows}
    ids = [one for listed in lists for one in (listed or [])]
    if not rows or any(listed is None for listed in lists) or len(chains) != 1 or len(set(ids)) != len(ids):
        raise SystemExit(f"{file}: its first assembly does not place copies of one unit by one list of operators; no ring is measured")
    given = {row.get("id"): row for row in data["pdbx_struct_oper_list"]}
    operators = []
    for one in ids:
        row = given.get(one)
        try:
            rotation = [[float(row[f"matrix[{i}][{j}]"]) for j in (1, 2, 3)] for i in (1, 2, 3)]
            shift = [float(row[f"vector[{i}]"]) for i in (1, 2, 3)]
        except (KeyError, TypeError, ValueError):
            raise SystemExit(f"{file}: its operator {one} is not stated whole; no ring is measured")
        # A place listed twice is one copy (9SOB lists its seven turned copies over again): within a hundredth of an ångström.
        if not any(all(abs(a - b) < 1e-5 for i in range(3) for a, b in zip(rotation[i], other[i])) and math.dist(shift, moved) < 0.01 for other, moved in operators):
            operators.append((rotation, shift))
    turning = []
    for rotation, _ in operators:
        w = [rotation[2][1] - rotation[1][2], rotation[0][2] - rotation[2][0], rotation[1][0] - rotation[0][1]]
        if math.sqrt(dot(w, w)) > 1e-3:
            turning.append(unit(w))
    if not turning:
        raise SystemExit(f"{file}: no operator of its first assembly turns the unit (only the identity, or half turns); no ring is measured")
    first = turning[0]
    turning = [axis if dot(axis, first) >= 0 else [-x for x in axis] for axis in turning]
    direction = unit([sum(axis[i] for axis in turning) for i in range(3)])
    if any(dot(axis, direction) < math.cos(math.radians(1)) for axis in turning):
        raise SystemExit(f"{file}: its operators do not turn about one axis; no ring is measured")
    # The point of the axis nearest the origin: each operator leaves the axis's points where they are, (I - R) p = t.
    normal = [[direction[i] * direction[j] for j in range(3)] for i in range(3)]
    right = [0.0, 0.0, 0.0]
    for rotation, shift in operators:
        less = [[(1.0 if i == j else 0.0) - rotation[i][j] for j in range(3)] for i in range(3)]
        for i in range(3):
            for j in range(3):
                normal[i][j] += sum(less[k][i] * less[k][j] for k in range(3))
            right[i] += sum(less[k][i] * shift[k] for k in range(3))
    point = solved(normal, right)
    if point is None:
        raise SystemExit(f"{file}: the axis's place cannot be worked out from its operators; no ring is measured")
    for rotation, shift in operators:
        moved = [dot(rotation[i], point) + shift[i] for i in range(3)]
        if math.dist(moved, point) > 1.0:
            raise SystemExit(f"{file}: its operators do not all leave one axis in place; no ring is measured")
    return direction, point, len(operators)


def measure_ring(path, exclude=()):
    """One entry's measure as a ring of copies of its deposited unit round the axis its assembly's operators state."""
    data = categories(opened(path), ["entity", "atom_site", "struct", "exptl", "em_3d_reconstruction", "refine", "pdbx_struct_assembly_gen", "pdbx_struct_oper_list"])
    file = Path(path).name
    if named(path)[1]:
        raise SystemExit(f"{file}: a ring is measured from the deposited unit and its operators, not from an assembly's file")
    direction, point, copies = ring_axis(data, file)
    names = {row.get("id"): row.get("pdbx_description", "") for row in data["entity"]}
    out, along, chains = [], [], set()
    for row in data["atom_site"]:
        if row.get("group_PDB") != "ATOM" or row.get("pdbx_PDB_model_num", "1") != "1" or row.get("label_entity_id") in exclude:
            continue
        if row.get("label_alt_id") not in (None, "", ".", "?", "A"):
            continue
        try:
            xyz = (float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"]))
        except (KeyError, ValueError):
            continue
        offset = [xyz[i] - point[i] for i in range(3)]
        height = dot(offset, direction)
        out.append(math.sqrt(max(0.0, dot(offset, offset) - height * height)))
        along.append(height)
        chains.add(row.get("auth_asym_id") or row.get("label_asym_id"))
    if not out:
        raise SystemExit(f"{file}: no polymer atoms in model 1; nothing is measured")
    out.sort()
    along.sort()
    n = len(out)
    low, high = int(0.01 * n), int(0.99 * n) - 1
    return {
        **described(data, path),
        "left_out": [{"entity": entity, "description": names.get(entity, "")} for entity in exclude if entity in names],
        "ring": {
            "copies": copies,
            "atoms_in_unit": n,
            "chains_in_unit": len(chains),
            "axis": [round(x, 4) + 0.0 for x in direction],
            "axis_point_nm": [nm(x) for x in point],
            "across_nm": nm(2 * out[-1], 1),
            "opening_nm": nm(2 * out[0], 1),
            "height_nm": nm(along[-1] - along[0], 1),
            "middle_98_percent": {"across_nm": nm(2 * out[high], 1), "opening_nm": nm(2 * out[low], 1), "height_nm": nm(along[high] - along[low], 1)},
        },
    }


REPEAT_DEFINITION = (
    "a filament's repeat: the screw that carries the unit's chains onto the next unit's (the rotation and shift that lay the "
    "unit's alpha carbons, or a nucleic acid's phosphorus atoms, best on the same residues of the next unit's chains, by least "
    "squares), as its axis, its rise along the axis and its twist about it; the unit as the ellipsoid of the same spread as its "
    "polymer atoms (model 1, one place for an atom given in alternatives), in a frame whose y runs along the axis and whose x "
    "runs out from the axis to the unit's centre; and the filament's width, twice the farthest atom of the unit from the axis, "
    "and its opening, twice the nearest, each beside the middle 98% of the unit's atoms"
)


def eigen_any(matrix):
    """The eigenvalues and unit eigenvectors of a symmetric n by n matrix, largest first (Jacobi's method)."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(200):
        p, q = max(((i, j) for i in range(n) for j in range(i + 1, n)), key=lambda pq: abs(a[pq[0]][pq[1]]))
        if abs(a[p][q]) < 1e-14 * max(1.0, abs(a[p][p]) + abs(a[q][q])):
            break
        theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(theta), math.sin(theta)
        for k in range(n):
            akp, akq = a[k][p], a[k][q]
            a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
        for k in range(n):
            apk, aqk = a[p][k], a[q][k]
            a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
        for k in range(n):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    order = sorted(range(n), key=lambda i: -a[i][i])
    return [a[i][i] for i in order], [[v[k][i] for k in range(n)] for i in order]


def fitted(pairs):
    """The rotation R and shift t that lay the first points of `pairs` best on the second (q = R p + t), by least squares
    (Horn's quaternion method), and the root mean square of what is left, in Å."""
    n = len(pairs)
    pc = [sum(p[i] for p, _ in pairs) / n for i in range(3)]
    qc = [sum(q[i] for _, q in pairs) / n for i in range(3)]
    m = [[0.0] * 3 for _ in range(3)]
    for p, q in pairs:
        for i in range(3):
            for j in range(3):
                m[i][j] += (p[i] - pc[i]) * (q[j] - qc[j])
    (sxx, sxy, sxz), (syx, syy, syz), (szx, szy, szz) = m
    k = [[sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
         [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
         [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
         [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz]]
    _, vectors = eigen_any(k)
    w, x, y, z = vectors[0]
    r = [[w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]]
    t = [qc[i] - dot(r[i], pc) for i in range(3)]
    left = math.sqrt(sum(math.dist([dot(r[i], p) + t[i] for i in range(3)], q) ** 2 for p, q in pairs) / n)
    return r, t, left


def screw_of(rotation, shift):
    """A rotation and shift as a screw: its axis (the way its rise is positive), a point of the axis (the one nearest the
    origin), the rise along the axis (Å) and the twist about it (degrees, right-handed about the axis)."""
    w = [rotation[2][1] - rotation[1][2], rotation[0][2] - rotation[2][0], rotation[1][0] - rotation[0][1]]
    if math.sqrt(dot(w, w)) < 1e-6:
        raise SystemExit("the unit and the next are not turned one from the other: no axis")
    axis = unit(w)
    if dot(shift, axis) < 0:
        axis = [-x for x in axis]
    cosine = (rotation[0][0] + rotation[1][1] + rotation[2][2] - 1) / 2
    sine = dot(w, axis) / 2
    twist = math.degrees(math.atan2(sine, cosine))
    rise = dot(shift, axis)
    across = [shift[i] - rise * axis[i] for i in range(3)]
    less = [[(1.0 if i == j else 0.0) - rotation[i][j] for j in range(3)] for i in range(3)]
    normal = [[axis[i] * axis[j] + sum(less[k][i] * less[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    right = [sum(less[k][i] * across[k] for k in range(3)) for i in range(3)]
    point = solved(normal, right)
    if point is None:
        raise SystemExit("the axis's place cannot be worked out from the unit and the next")
    return axis, point, rise, twist


def measure_repeat(path, unit_chains, next_chains, along_chains=None):
    """One entry's measure as a filament's repeat: the screw from the unit's chains to the next unit's, the unit on the axis,
    and the filament's width."""
    data = categories(opened(path), ["entity", "atom_site", "struct", "exptl", "em_3d_reconstruction", "refine", "em_helical_entity"])
    file = Path(path).name
    if len(unit_chains) != len(next_chains):
        raise SystemExit(f"{file}: the unit and the next name {len(unit_chains)} and {len(next_chains)} chains; give as many, in the same order")
    if along_chains is not None and len(along_chains) != len(unit_chains):
        raise SystemExit(f"{file}: the unit and the next along name {len(unit_chains)} and {len(along_chains)} chains; give as many, in the same order")
    wanted = set(unit_chains) | set(next_chains) | set(along_chains or [])
    marks, atoms, entities = {}, {chain: [] for chain in wanted}, {}
    for row in data["atom_site"]:
        if row.get("group_PDB") != "ATOM" or row.get("pdbx_PDB_model_num", "1") != "1":
            continue
        if row.get("label_alt_id") not in (None, "", ".", "?", "A"):
            continue
        chain = row.get("auth_asym_id") or row.get("label_asym_id")
        if chain not in wanted:
            continue
        try:
            xyz = (float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"]))
        except (KeyError, ValueError):
            continue
        atoms[chain].append(xyz)
        entities[chain] = row.get("label_entity_id")
        if row.get("label_atom_id") in ("CA", "P"):
            marks.setdefault(chain, {})[row.get("label_seq_id")] = xyz
    for chain in wanted:
        if not atoms[chain]:
            raise SystemExit(f"{file}: the chain {chain} has no polymer atom in model 1; nothing is measured")
    def matched(others):
        pairs = []
        for one, other in zip(unit_chains, others):
            if entities[one] != entities[other]:
                raise SystemExit(f"{file}: the chains {one} and {other} are not of one entity; the unit and the next must hold the same chains in the same order")
            common = sorted(set(marks.get(one, {})) & set(marks.get(other, {})), key=lambda seq: int(seq) if str(seq).isdigit() else 0)
            pairs.extend((marks[one][seq], marks[other][seq]) for seq in common)
        if len(pairs) < 10:
            raise SystemExit(f"{file}: the unit and the next share {len(pairs)} residues; too few for their screw")
        return pairs
    pairs = matched(next_chains)
    rotation, shift, left = fitted(pairs)
    axis, point, rise, twist = screw_of(rotation, shift)
    points = [xyz for chain in unit_chains for xyz in atoms[chain]]
    centre = [sum(p[i] for p in points) / len(points) for i in range(3)]
    along = None
    if along_chains is not None:
        # The next unit along the filament: the step of the unit's centre, read along the axis of the screw round it, and what of
        # it is not along it. (The fit's shift alone is the move of the file's origin, which a turn about another axis than the
        # screw's carries far from the unit: read so, a microtubule's step came out 8.299 nm where its centre moves 8.159 nm.)
        turned, moved, off = fitted(matched(along_chains))
        w = [turned[2][1] - turned[1][2], turned[0][2] - turned[2][0], turned[1][0] - turned[0][1]]
        angle = math.degrees(math.atan2(dot(w, axis) / 2, (turned[0][0] + turned[1][1] + turned[2][2] - 1) / 2))
        shifted = [dot(turned[i], centre) + moved[i] - centre[i] for i in range(3)]
        step = dot(shifted, axis)
        if step < 0:
            raise SystemExit(f"{file}: the next unit along lies the other way along the axis from the next unit round it")
        aside = math.sqrt(max(0.0, dot(shifted, shifted) - step * step))
        along = {"chains": list(along_chains), "rise_nm": nm(step, 3), "twist_deg": round(angle, 2) + 0.0, "off_axis_nm": nm(aside, 3), "fit_rms_nm": nm(off, 3)}
    height = dot([centre[i] - point[i] for i in range(3)], axis)
    foot = [point[i] + height * axis[i] for i in range(3)]
    outward = [centre[i] - foot[i] for i in range(3)]
    radius = math.sqrt(dot(outward, outward))
    x = unit(outward) if radius > 1e-6 else unit(cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]))
    frame = [x, axis, cross(x, axis)]
    inside = lambda vector: [dot(vector, row) for row in frame]  # noqa: E731
    out = sorted(math.sqrt(max(0.0, dot(d, d) - dot(d, axis) ** 2)) for d in ([p[i] - foot[i] for i in range(3)] for p in points))
    high, low = out[int(0.99 * len(out)) - 1], out[int(0.01 * len(out))]
    helical = data["em_helical_entity"][0] if data["em_helical_entity"] else {}
    number = lambda value: float(value) if value not in (None, "", "?", ".") else None  # noqa: E731
    return {
        **described(data, path),
        "unit": {"chains": list(unit_chains), "entities": [entities[chain] for chain in unit_chains], **body(points, foot, inside)},
        "next": {"chains": list(next_chains)},
        "screw": {"rise_nm": nm(rise, 3), "twist_deg": round(twist, 2) + 0.0, "fit_rms_nm": nm(left, 3), "residues_fitted": len(pairs)},
        **({"along": along} if along else {}),
        "radius_nm": nm(radius, 2),
        "width_nm": nm(2 * out[-1], 1),
        "opening_nm": nm(2 * out[0], 1),
        "middle_98_percent": {"width_nm": nm(2 * high, 1), "opening_nm": nm(2 * low, 1)},
        "helical_record": {"rise_nm": nm(number(helical.get("axial_rise_per_subunit")), 3) if number(helical.get("axial_rise_per_subunit")) is not None else None,
                           "twist_deg": number(helical.get("angular_rotation_per_subunit")), "symmetry": helical.get("axial_symmetry")} if helical else None,
    }


def part_of(text):
    """`NAME=ENTITY,ENTITY` (entity ids) or `NAME=chains:A,B` (author chain ids), as (name, (by, ids))."""
    name, _, said = text.partition("=")
    by, ids = ("chains", said[len("chains:"):]) if said.startswith("chains:") else ("entities", said)
    ids = [one.strip() for one in ids.split(",") if one.strip()]
    if not name.strip() or not ids:
        raise SystemExit(f"--part {text}: give NAME=ENTITY,ENTITY or NAME=chains:A,B")
    return name.strip(), (by, ids)


def end_of(text, end):
    """`ENTITY` or `ENTITY:FROM-TO,FROM-TO` (residues by their number in the entity's sequence), as (entity, ranges, the end they lie at)."""
    entity, _, said = (text or "").partition(":")
    ranges = []
    for piece in filter(None, (one.strip() for one in said.split(","))):
        found = re.fullmatch(r"(\d+)-(\d+)", piece)
        if not found or int(found[1]) > int(found[2]):
            raise SystemExit(f"--frame-{end} {text}: give ENTITY, or ENTITY:FROM-TO,FROM-TO")
        ranges.append((int(found[1]), int(found[2])))
    if not entity.strip():
        raise SystemExit(f"--frame-{end} {text}: give ENTITY, or ENTITY:FROM-TO,FROM-TO")
    return entity.strip(), ranges, end


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("entries", nargs="+", help="mmCIF files of PDB entries, gzipped or not; a biological assembly's file as <id>-assembly1.cif.gz")
    parser.add_argument("--out", help="write the measures here, as JSON (else they are printed)")
    parser.add_argument("--exclude", action="append", default=[], help="entity ids to leave out of the whole (comma-separated; may be given again)")
    parser.add_argument("--machine", action="store_true", help="measure any machine: the whole, named parts, each chain and how whole each entity is")
    parser.add_argument("--along", help="repeat mode: the chains of the next unit along the filament (its step read along the screw's axis), where the screw is round it")
    parser.add_argument("--repeat", nargs=2, metavar=("UNIT", "NEXT"), help="measure a filament's repeat: the chains of one unit and of the next (comma-separated author chain ids, in the same order)")
    parser.add_argument("--ring", action="store_true", help="measure a ring of copies of the deposited unit round the axis its first assembly's operators turn about: across, opening, height")
    parser.add_argument("--part", action="append", default=[], help="machine mode: NAME=ENTITY,ENTITY or NAME=chains:A,B (may be given again)")
    parser.add_argument("--frame-from", help="machine mode: the part whose centre the frame's y runs from")
    parser.add_argument("--frame-to", help="machine mode: the part whose centre the frame's y runs to")
    parser.add_argument("--frame-along", help="machine mode, with --frame-from and --frame-to: the part laid along the frame's x (its longest axis), y then made square to it, so that the rest stands on that part")
    parser.add_argument("--frame-turn", help="machine mode: the frame's y the axis that like chains turn about (a channel's pore): an ENTITY of several chains, or chains:A,B,C")
    parser.add_argument("--frame-up", help="machine mode, with --frame-turn: what lies towards the axis's upper end, ENTITY or ENTITY:FROM-TO,FROM-TO (residue numbers in its sequence)")
    parser.add_argument("--frame-down", help="machine mode, with --frame-turn, in --frame-up's place: what lies towards the axis's lower end")
    parser.add_argument("--large", action="append", default=[], help="two-subunit mode: entity ids to place in the large subunit whatever their description says (comma-separated)")
    parser.add_argument("--small", action="append", default=[], help="two-subunit mode: entity ids to place in the small subunit whatever their description says (comma-separated)")
    arguments = parser.parse_args()
    exclude = tuple(one.strip() for given in arguments.exclude for one in given.split(",") if one.strip())
    named = {}
    for side in ("large", "small"):
        for entity in (one.strip() for given in getattr(arguments, side) for one in given.split(",") if one.strip()):
            if named.get(entity, side) != side:
                raise SystemExit(f"the entity {entity} is named for both subunits")
            named[entity] = side
    turn = up = None
    if arguments.frame_turn or arguments.frame_up or arguments.frame_down:
        if not arguments.machine or arguments.frame_from or arguments.frame_to or arguments.frame_along or not arguments.frame_turn or bool(arguments.frame_up) == bool(arguments.frame_down):
            raise SystemExit("--frame-turn goes with --frame-up or --frame-down, one of the two, in the machine mode, without --frame-from, --frame-to and --frame-along")
        _, turn = part_of(f"turn={arguments.frame_turn}")
        up = end_of(arguments.frame_up or arguments.frame_down, "up" if arguments.frame_up else "down")
    if arguments.repeat:
        if arguments.ring or arguments.machine or named or arguments.part or arguments.frame_from or arguments.frame_to or arguments.frame_along or arguments.exclude:
            raise SystemExit("--repeat measures a filament's repeat alone: no --ring, --machine, --part, --frame-from, --frame-to, --exclude, --large or --small")
        if len(arguments.entries) != 1:
            raise SystemExit("--repeat measures one entry")
        unit_chains, next_chains = ([one.strip() for one in given.split(",") if one.strip()] for given in arguments.repeat)
        along_chains = [one.strip() for one in arguments.along.split(",") if one.strip()] if arguments.along else None
        measured = measure_repeat(arguments.entries[0], unit_chains, next_chains, along_chains)
        record = {"format": "cells.visualizer.repeat-measure@1", "tool": "tools/measure_particle.py", "definition": REPEAT_DEFINITION, "measured": {measured["entry"]: measured}}
        text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
        if arguments.out:
            Path(arguments.out).write_text(text, encoding="utf-8")
            print(f"wrote {arguments.out}")
        else:
            sys.stdout.write(text)
        return
    if arguments.ring:
        if arguments.machine or named or arguments.part or arguments.frame_from or arguments.frame_to or arguments.frame_along:
            raise SystemExit("--ring measures a ring alone: no --machine, --part, --frame-from, --frame-to, --large or --small")
        record = {
            "format": "cells.visualizer.ring-measure@1",
            "tool": "tools/measure_particle.py",
            "definition": RING_DEFINITION,
            "measured": {entry["entry"]: entry for entry in (measure_ring(path, exclude) for path in arguments.entries)},
        }
        text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
        if arguments.out:
            Path(arguments.out).write_text(text, encoding="utf-8")
            print(f"wrote {arguments.out}")
        else:
            sys.stdout.write(text)
        return
    if named and arguments.machine:
        raise SystemExit("--large and --small are for the two-subunit mode; the machine mode names its parts with --part")
    if not arguments.machine:
        if arguments.part or arguments.frame_from or arguments.frame_to or arguments.frame_along:
            raise SystemExit("--part, --frame-from and --frame-to are for the machine mode: add --machine")
        record = {
            "format": "cells.visualizer.particle@1",
            "tool": "tools/measure_particle.py",
            "definition": DEFINITION,
            "frame": "origin at the centre of both subunits' atoms; y from the large subunit's centre to the small one's; x the whole particle's longest axis made square to y (the next one if the longest runs along y); z = x × y",
            "measured": {entry["entry"]: entry for entry in (measure(path, exclude, named) for path in arguments.entries)},
        }
    else:
        parts = {}
        for text in arguments.part:
            name, said = part_of(text)
            if name in parts:
                raise SystemExit(f"--part {name} is given twice")
            parts[name] = said
        frame = None
        if arguments.frame_from or arguments.frame_to:
            frame = (arguments.frame_from, arguments.frame_to)
            for name in frame:
                if not name or name not in parts:
                    raise SystemExit(f"the frame's part {name or '(none)'} is not given with --part; nothing is measured")
        if arguments.frame_along and (not frame or arguments.frame_along not in parts):
            raise SystemExit(f"--frame-along names a part given with --part, with --frame-from and --frame-to: {arguments.frame_along} is not; nothing is measured")
        record = {
            "format": "cells.visualizer.machine-measure@1",
            "tool": "tools/measure_particle.py",
            "definition": MACHINE_DEFINITION,
            "frame": (
                f"origin at the centre of the whole's atoms; x along the part {arguments.frame_along}'s longest axis; y from the part {frame[0]}'s centre to the part {frame[1]}'s, made square to x; z = x × y"
                if frame and arguments.frame_along else
                f"origin at the centre of the whole's atoms; y from the part {frame[0]}'s centre to the part {frame[1]}'s; x the whole's longest axis made square to y (the next one if the longest runs along y); z = x × y"
                if frame else
                f"origin at the centre of the whole's atoms; y the axis that the chains of {arguments.frame_turn} turn about, {'towards ' + arguments.frame_up if arguments.frame_up else 'away from ' + arguments.frame_down}; x the whole's longest axis made square to y (the next one if the longest runs along y); z = x × y"
                if turn else "origin at the centre of the whole's atoms; its own axes, longest first, each sign set so that its largest part is positive; z = x × y"
            ),
            "measured": {},
        }
        for path in arguments.entries:
            measured = measure_machine(path, parts, exclude, frame, arguments.frame_along, turn, up)
            record["measured"][measured["entry"] + (f"-assembly{measured['assembly']}" if measured.get("assembly") else "")] = measured
    text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
    if arguments.out:
        Path(arguments.out).write_text(text, encoding="utf-8")
        print(f"wrote {arguments.out}")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
