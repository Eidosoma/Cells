"""The packager's part of a field given on a grid (revision 2.0, step 6: docs/spatial_replay_v2/FIELDS.md, "Storage" and
"The samples: a track of kind field"), for tools/pack_replay.py. Standard library only.

  * A field's values, its mask and its grid's present mask are cut into bricks of at most `edge` cells along each axis
    (64 unless said; fewer where one brick of one row would be over 4 MiB), where the grid is larger than one brick
    along any axis; one saved time to a chunk. A grid that fits one brick is cut by its rows, one saved time to a chunk.
  * Its levels are the packager's (answer 4): coarser copies of each entry, the factors 2, 4, 8 and so on, made from
    level 0 until the coarsest fits one brick. A level of cell values gives each coarse cell the mean of its fine cells,
    only where all of them are read (where the mask and present are both 1): their numbers added in a 64-bit sum in C
    order (z, then y, then x), one member at a time, divided by their count, and rounded once to the values' dtype. At
    the grid's high edge a coarse cell holds only the fine cells that remain, and is not masked for being partial (the
    lane's choice, open to the lead). A level of node values keeps every second node (every factor-th), its values saved
    values. Each level is stated in the view's detail.recording_reduction with stage "packaging".
  * Resources: each level by itself, and in it each saved time by itself, its bricks in C order (z slowest, x fastest),
    each value brick followed by its mask's, a new resource begun where the next would take one past `target` bytes.
    A slice across z at a saved time fetches the resources that hold one layer of bricks; the coarsest level of a time
    is one resource where it fits one brick.
  * Each chunk of a field's values, and of each level's, gives its least and most over the values read in it.
  * The bytes of a run's fields over all levels, with their present masks, are at most 4 GiB (C.FIELDS_LIMIT): a source
    whose levels would pass that is refused before anything is written.
"""

from __future__ import annotations

import itertools
import math
import operator
import sys
from array import array

from lib import replay_contract as C

BRICK_EDGE = 64  # cells along each axis of a brick the packager cuts, at most: about 1 MiB of 32-bit values


def little(values):
    """An array's bytes, little-endian."""
    if sys.byteorder != "little":
        values = array(values.typecode, values)
        values.byteswap()
    return values.tobytes()


def brick_sides(cells, cell_bytes, edge):
    """The cells of one brick along z, y and x: `edge`, or the grid's own where it is smaller, halved along the longest
    side until one brick of one row is at most C.BRICK_LIMIT bytes."""
    sides = [min(edge, n) for n in cells]
    while math.prod(sides) * cell_bytes > C.BRICK_LIMIT and max(sides) > 1:
        longest = sides.index(max(sides))
        sides[longest] = -(-sides[longest] // 2)
    return sides


def cut_bricks(values, rows, grid, bricks, per, step):
    """An array cut into bricks as the play level stores one (FIELDS.md, "Storage"): `values` flat in C order over [row,
    *grid, per]; runs of `step` rows, each run every brick of the grid once in C order, the last axis fastest, a brick at
    the grid's high edge holding only the cells there are (nothing padded). Returns [(row_start, row_count, brick,
    values)], each chunk's values flat in C order over [its rows, its brick's cells, per], as the validators'
    bricks_wrong and bricksWrong hold them. Each run of cells along the last axis is copied at once."""
    counts, cells = C.brick_counts(grid, bricks), math.prod(grid)
    strides = [math.prod(grid[a + 1 :]) for a in range(len(grid))]
    out = []
    for start in range(0, rows, step):
        count = min(step, rows - start)
        for brick in itertools.product(*(range(n) for n in counts)):
            extent, low = C.brick_extent(grid, bricks, brick), [k * b for k, b in zip(brick, bricks)]
            run, part = extent[-1] * per, []
            for row in range(start, start + count):
                for local in itertools.product(*(range(e) for e in extent[:-1])):
                    cell = sum((low[a] + local[a]) * strides[a] for a in range(len(grid) - 1)) + low[-1]
                    first = (row * cells + cell) * per
                    part.extend(values[first : first + run])
            out.append((start, count, list(brick), part))
    return out


def make_level(values, keep, cells, per, rows, factor, at, typecode):
    """A level of `factor` made from level 0 (the module's head): (its values as an array of `typecode`, its mask as a
    list of 0 and 1), each flat over [row, z, y, x(, per)] of the level's shape. `keep` is 1 where a value of level 0 is
    read, over [row, cells] (None: all). Of cells, each coarse cell's fine cells are added in C order: the fine cells at
    each offset (dz, dy, dx) within the coarse cells, in that order, are added to every coarse cell at once."""
    nz, ny, nx = cells
    cz, cy, cx = (-(-n // factor) for n in cells)
    count = cz * cy * cx
    out, valid = [], []
    for row in range(rows):
        base = row * nz * ny * nx
        if at == "node":
            for z in range(cz):
                for y in range(cy):
                    for x in range(cx):
                        fine = base + ((z * factor) * ny + y * factor) * nx + x * factor
                        read = keep is None or keep[fine]
                        valid.append(1 if read else 0)
                        out.extend(values[fine * per : (fine + 1) * per] if read else [0.0] * per)
            continue
        sums = [[0.0] * count for _ in range(per)]
        reads = [0] * count
        for dz, dy, dx in itertools.product(range(factor), repeat=3):
            for z in range(cz):
                fz = z * factor + dz
                if fz >= nz:
                    continue
                for y in range(cy):
                    fy = y * factor + dy
                    if fy >= ny:
                        continue
                    many = len(range(dx, nx, factor))  # the coarse cells along x with a fine cell at dx
                    first, target = base + (fz * ny + fy) * nx + dx, (z * cy + y) * cx
                    for m in range(per):
                        fine = values[first * per + m : (first + (many - 1) * factor) * per + m + 1 : factor * per]
                        sums[m][target : target + many] = map(operator.add, sums[m][target : target + many], fine)
                    got = [1] * many if keep is None else keep[first : first + (many - 1) * factor + 1 : factor]
                    reads[target : target + many] = map(operator.add, reads[target : target + many], got)
        for k in range(count):
            z, y, x = k // (cy * cx), (k // cx) % cy, k % cx
            fine = math.prod(min(factor, n - c * factor) for n, c in zip(cells, (z, y, x), strict=True))
            read = reads[k] == fine
            valid.append(1 if read else 0)
            out.extend(sums[m][k] / fine if read else 0.0 for m in range(per))
    return array(typecode, out), valid


def field_entries(view):
    """Each entry of a field's track, in the view's order: {track, entry, value, validity, grid, epoch} with its grid
    epoch's grid; and {(field, epoch): present array} of each grid that gives one."""
    fields = {field["field_id"]: field for field in view.get("fields", []) if isinstance(field, dict)}
    entries, presents = [], {}
    for field in fields.values():
        for epoch in field.get("epochs", []):
            present = epoch.get("grid", {}).get("arrays", {}).get("present") if "grid" in epoch else None
            if present:
                presents[(field["field_id"], epoch["epoch_id"])] = present
    for track in view.get("tracks", []):
        if track.get("kind") != "field":
            continue
        field = fields[track["field_id"]]
        epochs = {epoch["epoch_id"]: epoch for epoch in field["epochs"]}
        for entry in track.get("segments", []):
            epoch = epochs[entry["topology_epoch"]]
            members = field["quantity"].get("members")
            item = {"track": track, "entry": entry, "value": entry["arrays"]["value"], "validity": entry["arrays"].get("validity")}
            item |= {"grid": epoch["grid"], "epoch": epoch["epoch_id"], "field": field["field_id"], "per": len(members) if members else 1}
            entries.append(item)
    return entries, presents


def pack_fields(view, index, times_of, write_resource, scale, target, edge, number):
    """Write the arrays of a run's fields given on a grid (the module's head). `times_of(track, entry)` gives an entry's
    times; `write_resource(name, parts)` writes one resource and gives each part's (offset, length); `scale(values,
    keep, cells, per, rows, box)` the least and most of a chunk's values read. Returns (descriptors, the keys it wrote,
    the detail entries it adds, its report); the view's entries gain their levels in place. Raises ValueError where the
    run's fields over all levels would pass C.FIELDS_LIMIT."""
    entries, presents = field_entries(view)
    descriptors, written, details, said = {}, set(), [], []
    taken = set(index.arrays)
    plans, total = [], 0
    for item in entries:
        d = index.arrays[item["value"]]
        cells, per, rows = [int(n) for n in reversed(item["grid"]["shape"])], item["per"], d["shape"][0]
        cell_bytes = C.DTYPES[d["dtype"]][1] * per
        sides = brick_sides(cells, cell_bytes, edge)
        factors, shape = [], cells
        while any(n > s for n, s in zip(shape, sides, strict=True)):
            factor = C.LEVEL_FACTOR ** (len(factors) + 1)
            factors.append(factor)
            shape = [-(-n // factor) for n in cells]
        sizes = [rows * math.prod(cells) * (cell_bytes + (1 if item["validity"] else 0))]
        sizes += [rows * math.prod(-(-n // f) for n in cells) * (cell_bytes + 1) for f in factors]
        total += sum(sizes)
        plans.append((item, cells, per, rows, sides, factors))
    for key in set(presents.values()):
        total += math.prod(index.arrays[key]["shape"])
    if total > C.FIELDS_LIMIT:
        raise ValueError(f"the run's fields over all levels, with their present masks, would be {total:,} bytes, over the limit of {C.FIELDS_LIMIT:,}")

    def descriptor(key, dtype, shape, axes, bricks=None):
        found = {"array_id": key, "dtype": dtype, "byte_order": C.BYTE_ORDER, "order": C.ARRAY_ORDER, "shape": shape, "axes": axes, "index_maps": {}, "chunks": []}
        return {**found, "bricks": list(bricks)} if bricks else found

    def fresh(key):
        """An array id the index does not have yet: the key, or the key with a number after it."""
        name, n = key, 1
        while name in taken:
            name, n = f"{key}-{n}", n + 1
        taken.add(name)
        return name

    def cut(values, rows, cells, per, sides):
        """The chunks of one array: bricks where the grid is larger than one brick, else rows; one saved time to each."""
        if any(n > s for n, s in zip(cells, sides, strict=True)):
            return cut_bricks(values, rows, cells, sides, per, 1), sides
        width = math.prod(cells) * per
        return [(row, 1, None, values[row * width : (row + 1) * width]) for row in range(rows)], None

    groups = itertools.count()
    for key in sorted(set(presents.values())):
        d, values = index.arrays[key], index.read(key)
        cells = d["shape"]
        sides = brick_sides(cells, 1, edge)
        chunks, bricks = cut(values, 1, cells, 1, sides)
        descriptors[key] = descriptor(key, "uint8", cells, list(C.GRID_AXES), bricks)
        written.add(key)
        name = f"data/field-{number:04d}-present-{next(groups):04d}.bin"
        places = write_resource(name, [little(array("B", part)) for *_, part in chunks])
        for (start, count, brick, _), (offset, length) in zip(chunks, places, strict=True):
            # Cut into bricks, its one row is the grid; else it is a static array of its own rows (z), in one chunk.
            rows = count if brick is not None else cells[0]
            chunk = {"resource": name, "row_start": start, "row_count": rows, "byte_offset": offset, "byte_length": length}
            descriptors[key]["chunks"].append({**chunk, **({"brick": brick} if brick is not None else {})})
    for item, cells, per, rows, sides, factors in plans:
        entry, d = item["entry"], index.arrays[item["value"]]
        typecode = C.DTYPES[d["dtype"]][0]
        values = index.read(item["value"])
        mask = index.read(item["validity"]) if item["validity"] else None
        present_key = presents.get((item["field"], item["epoch"]))
        present = index.read(present_key) if present_key else None
        count = math.prod(cells)
        keep = None
        if mask is not None or present is not None:
            keep = [int(bool((mask[r * count + c] if mask is not None else 1) and (present[c] if present is not None else 1))) for r in range(rows) for c in range(count)]
        times = times_of(item["track"], entry)
        member_axes = ["member"] if d["axes"][-1] == "member" else []
        levels = [(1, item["value"], item["validity"], values, mask, keep, cells)]
        made = []
        for factor in factors:
            shape = [-(-n // factor) for n in cells]
            level_values, level_valid = make_level(values, keep, cells, per, rows, factor, item["grid"]["values_at"], typecode)
            value_key, mask_key = fresh(f"{item['value']}-l{factor}"), fresh(f"{item['value']}-l{factor}-valid")
            levels.append((factor, value_key, mask_key, level_values, level_valid, level_valid, shape))
            made.append({"factor": factor, "value": value_key, "validity": mask_key})
            details.append({"id": fresh(f"{item['track']['track_id']}.{entry['segment_id']}.level-{factor}"), "applies_to": {"tracks": [item["track"]["track_id"]]}, "stage": "packaging", "says": f"A level of factor {factor} of the field's samples in {entry['segment_id']}, made by the packager for a picture at a distance: each coarse {'cell the mean of its fine cells, given only where every one of them is read; a cell at the grid' + chr(39) + 's high edge holds the fine cells that remain' if item['grid']['values_at'] == 'cell' else 'node the fine node at ' + str(factor) + ' times its place'}. Level 0 is kept as it was saved.", "sampling": f"every {factor} cells along each axis", "checked_error": "Each level is made again from level 0 by both validators and held to the same numbers."})
        if made:
            entry["levels"] = made
        for factor, value_key, mask_key, level_values, level_mask, level_keep, shape in levels:
            value_chunks, bricks = cut(level_values, rows, shape, per, sides)
            mask_chunks = cut(level_mask, rows, shape, 1, sides)[0] if mask_key else []
            descriptors[value_key] = descriptor(value_key, d["dtype"], [rows, *shape, *([per] if member_axes else [])], ["sample", *C.GRID_AXES, *member_axes], bricks)
            written.add(value_key)
            if mask_key:
                descriptors[mask_key] = descriptor(mask_key, "uint8", [rows, *shape], ["sample", *C.GRID_AXES], bricks)
                written.add(mask_key)
            per_row = len(value_chunks) // rows
            for row in range(rows):
                parts, owners = [], []
                for k in range(row * per_row, (row + 1) * per_row):
                    parts.append(little(array(typecode, value_chunks[k][3])))
                    owners.append((value_key, value_chunks[k]))
                    if mask_key:
                        parts.append(little(array("B", mask_chunks[k][3])))
                        owners.append((mask_key, mask_chunks[k]))
                # A new resource where the next part would take one past the target.
                start, size = 0, 0
                for k, part in enumerate(parts + [None]):
                    if part is None or (size and size + len(part) > target):
                        name = f"data/field-{number:04d}-{next(groups):04d}.bin"
                        places = write_resource(name, parts[start:k])
                        for (key, (r0, rn, brick, part_values)), (offset, length) in zip(owners[start:k], places, strict=True):
                            chunk = {"resource": name, "row_start": r0, "row_count": rn, "byte_offset": offset, "byte_length": length, "time_min_s": times[r0], "time_max_s": times[r0 + rn - 1]}
                            if brick is not None:
                                chunk["brick"] = brick
                            if key == value_key:
                                box = [(0, n) for n in shape] if brick is None else [(b * s, b * s + e) for b, s, e in zip(brick, bricks, C.brick_extent(shape, bricks, brick), strict=True)]
                                chunk.update(scale(level_values, level_keep, shape, per, range(r0, r0 + rn), box))
                            descriptors[key]["chunks"].append(chunk)
                        start, size = k, 0
                    if part is not None:
                        size += len(part)
        said.append({"track_id": item["track"]["track_id"], "segment": entry["segment_id"], "bricks": sides if any(n > s for n, s in zip(cells, sides, strict=True)) else None, "levels": [level["factor"] for level in made]})
    return descriptors, written, details, said
