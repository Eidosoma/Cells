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
  * It holds one saved time at a time (the scale round): each level's row is made from that row of level 0, read from
    the source as its bytes (the tools' validator's Index.rows_of), and cut into bricks as bytes; its sums and its
    counts are typed arrays, and no list holds a number for each value. What it holds grows with a grid's cells, never
    with its saved times. The bytes it writes for a source are those it wrote before.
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


def brick_lines(values, grid, bricks, per, brick, width=1):
    """One brick of one row, as the runs of cells along the last axis it holds, in C order (to be joined): `values` is
    the row's numbers in C order over [*grid, per] as any sequence that slices (bytes of `width` bytes a number, an
    array, a list); a brick at the grid's high edge holds only the cells there are (nothing padded)."""
    strides = [math.prod(grid[a + 1 :]) for a in range(len(grid))]
    extent, low = C.brick_extent(grid, bricks, brick), [k * b for k, b in zip(brick, bricks)]
    run, out = extent[-1] * per * width, []
    for local in itertools.product(*(range(e) for e in extent[:-1])):
        cell = sum((low[a] + local[a]) * strides[a] for a in range(len(grid) - 1)) + low[-1]
        first = cell * per * width
        out.append(values[first : first + run])
    return out


def cut_bricks(values, rows, grid, bricks, per, step):
    """An array cut into bricks as the play level stores one (FIELDS.md, "Storage"): `values` flat in C order over [row,
    *grid, per]; runs of `step` rows, each run every brick of the grid once in C order, the last axis fastest, a brick at
    the grid's high edge holding only the cells there are (nothing padded). Returns [(row_start, row_count, brick,
    values)], each chunk's values flat in C order over [its rows, its brick's cells, per], as the validators'
    bricks_wrong and bricksWrong hold them. A row's brick is cut by brick_lines, which the packager cuts with."""
    counts, width = C.brick_counts(grid, bricks), math.prod(grid) * per
    out = []
    for start in range(0, rows, step):
        count = min(step, rows - start)
        for brick in itertools.product(*(range(n) for n in counts)):
            part = []
            for row in range(start, start + count):
                for line in brick_lines(values[row * width : (row + 1) * width], grid, bricks, per, list(brick)):
                    part.extend(line)
            out.append((start, count, list(brick), part))
    return out


def fine_counts(cells, factor):
    """The fine cells each coarse cell of a level of `factor` holds, over [z, y, x] of the level's shape (an array of
    whole numbers): factor cubed, or fewer at the grid's high edge."""
    each = [[min(factor, n - c * factor) for c in range(-(-n // factor))] for n in cells]
    out = array("I")
    for nz_, ny_ in itertools.product(each[0], each[1]):
        out.extend(nz_ * ny_ * nx_ for nx_ in each[2])
    return out


def level_row(values, keep, cells, per, factor, at, typecode):
    """One saved time of a level of `factor` made from that time of level 0 (the module's head): (its values as an array
    of `typecode`, its mask as bytes of 0 and 1), over [z, y, x(, per)] of the level's shape. `values` is the row of
    level 0 as an array, `keep` its values read over its cells (bytes of 0 and 1; None: all). Of cells, each coarse
    cell's fine cells are added in C order: the fine cells at each offset (dz, dy, dx) within the coarse cells, in that
    order, are added to every coarse cell at once, into 64-bit sums held as typed arrays."""
    nz, ny, nx = cells
    cz, cy, cx = (-(-n // factor) for n in cells)
    count = cz * cy * cx
    if at == "node":
        out, valid = array(typecode), bytearray()
        for z in range(cz):
            for y in range(cy):
                first = ((z * factor) * ny + y * factor) * nx
                fine = range(first, first + (cx - 1) * factor + 1, factor)
                for spot in fine:
                    read = keep is None or keep[spot]
                    valid.append(1 if read else 0)
                    out.extend(values[spot * per : (spot + 1) * per] if read else array(typecode, bytes(out.itemsize * per)))
        return out, bytes(valid)
    sums = [array("d", bytes(8 * count)) for _ in range(per)]
    reads = array("I", bytes(4 * count)) if keep is not None else None
    # Each axis's offsets stop at the grid's cells: an offset past them adds no fine cell, so the sums add the same
    # numbers in the same order (the validator's level_row, B3 of the lead's review).
    for dz, dy, dx in itertools.product(*(range(min(factor, n)) for n in (nz, ny, nx))):
        many = len(range(dx, nx, factor))  # the coarse cells along x with a fine cell at dx
        if not many:
            continue
        for z in range(cz):
            fz = z * factor + dz
            if fz >= nz:
                continue
            for y in range(cy):
                fy = y * factor + dy
                if fy >= ny:
                    continue
                first, target = (fz * ny + fy) * nx + dx, (z * cy + y) * cx
                for m in range(per):
                    fine = values[first * per + m : (first + (many - 1) * factor) * per + m + 1 : factor * per]
                    held = sums[m]
                    held[target : target + many] = array("d", map(operator.add, held[target : target + many], fine))
                if reads is not None:
                    got = keep[first : first + (many - 1) * factor + 1 : factor]
                    reads[target : target + many] = array("I", map(operator.add, reads[target : target + many], got))
    fines = fine_counts(cells, factor)
    valid = b"\x01" * count if reads is None else bytes(map(operator.eq, reads, fines))
    counted = fines if reads is None else reads
    out = array(typecode, bytes(array(typecode).itemsize * count * per))
    for m in range(per):
        means = array(typecode, map(lambda total, have, want: total / want if have == want else 0.0, sums[m], counted, fines))
        if per == 1:
            out = means
        else:
            out[m::per] = means
    return out, valid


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


def row_chunks(raw, row, shape, per, sides, width):
    """One saved time of an array, its bytes `raw` (C order over [*shape, per], `width` bytes a number), cut as the play
    level stores it: [(row, 1, brick, bytes)], every brick in C order where the grid is larger than one brick; else one
    chunk of the whole row (brick None)."""
    if any(n > s for n, s in zip(shape, sides, strict=True)):
        counts = C.brick_counts(shape, sides)
        return [(row, 1, list(brick), b"".join(brick_lines(raw, shape, sides, per, list(brick), width))) for brick in itertools.product(*(range(n) for n in counts))]
    return [(row, 1, None, raw)]


def pack_fields(view, index, times_of, write_resource, scale, target, edge, number):
    """Write the arrays of a run's fields given on a grid (the module's head). `times_of(track, entry)` gives an entry's
    times; `write_resource(name, parts)` writes one resource and gives each part's (offset, length); `scale(values,
    keep, cells, per, box)` the least and most of one saved time's values read in a box. Returns (descriptors, the keys
    it wrote, the detail entries it adds, its report); the view's entries gain their levels in place. Raises ValueError
    where the run's fields over all levels would pass C.FIELDS_LIMIT."""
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

    groups = itertools.count()
    present_values = {}
    for key in sorted(set(presents.values())):
        d, values = index.arrays[key], index.read(key)
        cells = d["shape"]
        sides = brick_sides(cells, 1, edge)
        present_values[key] = bytes(values)
        chunks = row_chunks(present_values[key], 0, cells, 1, sides, 1)
        bricked = any(n > s for n, s in zip(cells, sides, strict=True))
        descriptors[key] = descriptor(key, "uint8", cells, list(C.GRID_AXES), sides if bricked else None)
        written.add(key)
        name = f"data/field-{number:04d}-present-{next(groups):04d}.bin"
        places = write_resource(name, [part for *_, part in chunks])
        for (start, count, brick, _), (offset, length) in zip(chunks, places, strict=True):
            # Cut into bricks, its one row is the grid; else it is a static array of its own rows (z), in one chunk.
            rows = count if brick is not None else cells[0]
            chunk = {"resource": name, "row_start": start, "row_count": rows, "byte_offset": offset, "byte_length": length}
            descriptors[key]["chunks"].append({**chunk, **({"brick": brick} if brick is not None else {})})
    for item, cells, per, rows, sides, factors in plans:
        entry, d = item["entry"], index.arrays[item["value"]]
        typecode, width = C.DTYPES[d["dtype"]][0], C.DTYPES[d["dtype"]][1]
        read_values = index.rows_of(item["value"])
        read_mask = index.rows_of(item["validity"]) if item["validity"] else None
        present_key = presents.get((item["field"], item["epoch"]))
        present = present_values[present_key] if present_key else None
        times = times_of(item["track"], entry)
        member_axes = ["member"] if d["axes"][-1] == "member" else []
        levels = [(1, item["value"], item["validity"], cells)]
        made = []
        for factor in factors:
            shape = [-(-n // factor) for n in cells]
            value_key, mask_key = fresh(f"{item['value']}-l{factor}"), fresh(f"{item['value']}-l{factor}-valid")
            levels.append((factor, value_key, mask_key, shape))
            made.append({"factor": factor, "value": value_key, "validity": mask_key})
            details.append({"id": fresh(f"{item['track']['track_id']}.{entry['segment_id']}.level-{factor}"), "applies_to": {"tracks": [item["track"]["track_id"]]}, "stage": "packaging", "says": f"A level of factor {factor} of the field's samples in {entry['segment_id']}, made by the packager for a picture at a distance: each coarse {'cell the mean of its fine cells, given only where every one of them is read; a cell at the grid' + chr(39) + 's high edge holds the fine cells that remain' if item['grid']['values_at'] == 'cell' else 'node the fine node at ' + str(factor) + ' times its place'}. Level 0 is kept as it was saved.", "sampling": f"every {factor} cells along each axis", "checked_error": "Each level is made again from level 0 by both validators and held to the same numbers."})
        if made:
            entry["levels"] = made

        for factor, value_key, mask_key, shape in levels:
            bricked = any(n > s for n, s in zip(shape, sides, strict=True))
            bricks = sides if bricked else None
            descriptors[value_key] = descriptor(value_key, d["dtype"], [rows, *shape, *([per] if member_axes else [])], ["sample", *C.GRID_AXES, *member_axes], bricks)
            written.add(value_key)
            if mask_key:
                descriptors[mask_key] = descriptor(mask_key, "uint8", [rows, *shape], ["sample", *C.GRID_AXES], bricks)
                written.add(mask_key)
            for row in range(rows):
                at = item["grid"]["values_at"]
                level_values, level_mask, level_keep = level_of(read_values, read_mask, present, row, factor, (cells, per, at, typecode))
                value_chunks = row_chunks(little(level_values), row, shape, per, sides, width)
                mask_chunks = row_chunks(level_mask, row, shape, 1, sides, 1) if mask_key else []
                parts, owners = [], []
                for k, chunk in enumerate(value_chunks):
                    parts.append(chunk[3])
                    owners.append((value_key, chunk))
                    if mask_key:
                        parts.append(mask_chunks[k][3])
                        owners.append((mask_key, mask_chunks[k]))
                # A new resource where the next part would take one past the target.
                start, size = 0, 0
                for k, part in enumerate(parts + [None]):
                    if part is None or (size and size + len(part) > target):
                        name = f"data/field-{number:04d}-{next(groups):04d}.bin"
                        places = write_resource(name, parts[start:k])
                        for (key, (r0, rn, brick, _)), (offset, length) in zip(owners[start:k], places, strict=True):
                            chunk = {"resource": name, "row_start": r0, "row_count": rn, "byte_offset": offset, "byte_length": length, "time_min_s": times[r0], "time_max_s": times[r0 + rn - 1]}
                            if brick is not None:
                                chunk["brick"] = brick
                            if key == value_key:
                                box = [(0, n) for n in shape] if brick is None else [(b * s, b * s + e) for b, s, e in zip(brick, bricks, C.brick_extent(shape, bricks, brick), strict=True)]
                                chunk.update(scale(level_values, level_keep, shape, per, box))
                            descriptors[key]["chunks"].append(chunk)
                        start, size = k, 0
                    if part is not None:
                        size += len(part)
        said.append({"track_id": item["track"]["track_id"], "segment": entry["segment_id"], "bricks": sides if any(n > s for n, s in zip(cells, sides, strict=True)) else None, "levels": [level["factor"] for level in made]})
    return descriptors, written, details, said


def level_of(read_values, read_mask, present, row, factor, form):
    """One saved time of a level, made from that time of level 0 (level_row; factor 1 is level 0 itself): (its values,
    its mask's bytes or None, the values read over its cells: bytes of 0 and 1, or None). `form` is (cells, per,
    values_at, typecode)."""
    cells, per, at, typecode = form
    values = read_values(row)
    mask = bytes(read_mask(row)) if read_mask else None
    keep = index_row_keep(mask, present)
    if factor == 1:
        return values, mask, keep
    level_values, level_valid = level_row(values, keep, cells, per, factor, at, typecode)
    return level_values, level_valid, level_valid


def index_row_keep(mask, present):
    """Which values of one saved time are read: where its mask and the grid's present mask are both 1 (bytes of 0 and 1);
    None where it has neither. The source was checked before it is packed, so both hold only 0 and 1."""
    if mask is None and present is None:
        return None
    if mask is None:
        return present
    if present is None:
        return mask
    return (int.from_bytes(mask, "little") & int.from_bytes(present, "little")).to_bytes(len(mask), "little")
