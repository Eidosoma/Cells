// A field given on a grid, read (revision 2.0, step 6: docs/spatial_replay_v2/FIELDS.md, "What the reader keeps, and
// what it fetches"). A field's samples are on a track of kind `field`, which the run keeps with its field and not among
// its tracks: no seek of the run's own touches it, and nothing of it is fetched until a field is asked for. What a time
// and a region need is said in bricks (or rows, where an array is not cut into bricks), fetched within a budget of bytes
// and let go again; a value at a place is the grid's own (fields.js, gridValue) at one saved time, or blended between
// two by the track's policy within its max_gap_s; a whole box or slice of values is one typed array, with no object made
// for each cell. The whole check's part of a grid (verifyGrids) is here too: what the tools' validator holds of a field's
// values once it reads them (check_on_fields), held in the same order.

import { DTYPES, NAMES, ReplayProblem, TYPED, brickExtent, sameTime } from "./contract.js";
import { brickPlace, unbricked } from "./arrays.js";
import { brickedShape, gridCells, levelShape } from "./check.js";
import { BETWEEN_NODES, MASKED_CELL, NOT_PRESENT, OUTSIDE_GRID, gridValue, lerp } from "./fields.js";

const product = (list) => list.reduce((total, n) => total * n, 1);
const UNSAVED = "No saved sample of the field holds this time.";
const WHY = { outside_grid: OUTSIDE_GRID, between_nodes: BETWEEN_NODES, not_present: NOT_PRESENT, masked: MASKED_CELL };
const unavailable = (why, reason, more = {}) => ({ status: "unavailable", why, reason, ...more });

/**
 * One saved array of a grid, read in place: (row, z, y, x, member) -> its number, or undefined while the chunk that holds
 * it is not read (its resource is put in `needs`; one read from, in `keep`). A static array (the present mask) has one
 * row, row 0. An array cut into bricks is read through brickPlace, any other by its rows.
 */
function arrayReader(store, id, needs, keep) {
  const d = store.descriptor(id), layout = brickedShape(d.axes, d.shape), [nz, ny, nx] = layout.grid, per = layout.per;
  const bricked = Array.isArray(d.bricks) ? { grid: layout.grid, bricks: d.bricks, per, chunks: d.chunks } : null;
  const width = nz * ny * nx * per;
  return (row, z, y, x, m = 0) => {
    let k, at;
    if (bricked) {
      const place = brickPlace(bricked, row, [z, y, x]);
      if (!place) return undefined;
      [k, at] = [place.chunk, place.at + m];
    } else {
      k = store.chunkOf(id, row);
      at = (row - d.chunks[k].row_start) * width + ((z * ny + y) * nx + x) * per + m;
    }
    const name = d.chunks[k].resource;
    if (!store.isRead(name)) return needs?.add(name), undefined;
    keep?.add(name);
    return store.chunk(id, k)[at];
  };
}

/** The chunks of an array that hold a box of cells (each [low, high) along z, y and x) at a row: by its bricks, or its row's. */
function chunksIn(store, id, row, box) {
  const d = store.descriptor(id);
  if (!Array.isArray(d.bricks)) return [store.chunkOf(id, row)];
  return d.chunks.flatMap((chunk, k) => {
    if (!(chunk.row_start <= row && row < chunk.row_start + chunk.row_count)) return [];
    const inside = chunk.brick.every((b, a) => b * d.bricks[a] < box[a][1] && box[a][0] < (b + 1) * d.bricks[a]);
    return inside ? [k] : [];
  });
}

/**
 * One array's numbers at a row over a box of cells ([low, high) along z, y and x), one member's, as a typed array of
 * `Typed` in C order over the box, copied run by run along x from each chunk that holds them: by its bricks, or its row.
 * Written into `into` where it is given (a typed array the caller keeps, at least as long as the box), and no array is
 * made. A chunk not read yet has its resource put in `needs`, and the numbers are not filled.
 */
function boxOf(store, id, row, box, member, Typed, needs, into = null) {
  const d = store.descriptor(id), layout = brickedShape(d.axes, d.shape), per = layout.per, [nz, ny, nx] = layout.grid;
  const [[z0, z1], [y0, y1], [x0, x1]] = box, sy = y1 - y0, sx = x1 - x0, out = into ?? new Typed(Math.max(0, (z1 - z0) * sy * sx));
  const bricks = Array.isArray(d.bricks) ? d.bricks : null;
  for (const k of chunksIn(store, id, row, box)) {
    const chunk = d.chunks[k];
    if (!store.isRead(chunk.resource)) {
      needs.add(chunk.resource);
      continue;
    }
    const values = store.chunk(id, k);
    // The chunk's own box (its brick's, or the whole grid's) and where the row starts in it.
    const low = bricks ? chunk.brick.map((b, a) => b * bricks[a]) : [0, 0, 0];
    const extent = bricks ? brickExtent(layout.grid, bricks, chunk.brick) : [nz, ny, nx];
    const base = (row - chunk.row_start) * extent[0] * extent[1] * extent[2] * per;
    const xa = Math.max(x0, low[2]), xb = Math.min(x1, low[2] + extent[2]);
    for (let z = Math.max(z0, low[0]); z < Math.min(z1, low[0] + extent[0]); z += 1) {
      for (let y = Math.max(y0, low[1]); y < Math.min(y1, low[1] + extent[1]); y += 1) {
        let from = base + (((z - low[0]) * extent[1] + (y - low[1])) * extent[2] + (xa - low[2])) * per + member;
        let to = ((z - z0) * sy + (y - y0)) * sx + (xa - x0);
        for (let x = xa; x < xb; x += 1, from += per, to += 1) out[to] = values[from];
      }
    }
  }
  return out;
}

/**
 * One array's chunks at a row as views of the store's own typed arrays, with no copy (the reader's speed round, point 6):
 * [{ low: [z, y, x], extent: [z, y, x], values }] of each chunk that holds the row (each brick's, or the row's whole grid),
 * `values` over the chunk's cells in C order (x fastest), `per` numbers a cell. A chunk not read yet has its resource put
 * in `needs`, and no part.
 */
function partsOf(store, id, row, needs) {
  const d = store.descriptor(id), layout = brickedShape(d.axes, d.shape), per = layout.per, bricks = Array.isArray(d.bricks) ? d.bricks : null;
  const out = [];
  for (const k of chunksIn(store, id, row, layout.grid.map((n) => [0, n]))) {
    const chunk = d.chunks[k];
    if (!store.isRead(chunk.resource)) {
      needs.add(chunk.resource);
      continue;
    }
    const values = store.chunk(id, k), low = bricks ? chunk.brick.map((b, a) => b * bricks[a]) : [0, 0, 0];
    const extent = bricks ? brickExtent(layout.grid, bricks, chunk.brick) : layout.grid, size = extent[0] * extent[1] * extent[2] * per;
    const base = (row - chunk.row_start) * size;
    out.push({ low, extent, values: values.subarray(base, base + size) });
  }
  return out;
}

/** The part of `parts` (partsOf) that holds a cell, and the cell's place in it: [part, n], or null. */
function partAt(parts, z, y, x) {
  for (const part of parts) {
    const [lz, ly, lx] = part.low, [ez, ey, ex] = part.extent;
    if (z >= lz && z < lz + ez && y >= ly && y < ly + ey && x >= lx && x < lx + ex) return [part, ((z - lz) * ey + (y - ly)) * ex + (x - lx)];
  }
  return null;
}

/** The reader of one field given on a grid: its track's entries, each held by both validators' checks, by segment. */
export class GridField {
  constructor(run, field, track, entries) {
    this.run = run;
    this.field = field;
    this.track = track;
    this.entries = entries; // segment id -> { epoch, grid, cells, per, arrays, levels, present, policy }
    this.held = new Set(); // the resources this field asked to keep while it is shown
  }

  /** The entry and the saved rows a time needs, by the track's policy, as RunView.valuesAt finds a track's. */
  when(time, side, needs, keep) {
    const run = this.run, segment = run.segmentAt(this.track.stream_id, time, side), entry = segment ? this.entries.get(segment.id) : undefined;
    if (!entry) return { result: unavailable("unsaved", UNSAVED) };
    const where = run.locate(segment, time, needs, keep);
    if (!where) return { result: { status: "loading" } };
    if (where.outside) return { result: unavailable("unsaved", UNSAVED) };
    const policy = entry.policy.value, exact = where.next === undefined, terminal = segment.leftLimit && where.row === segment.rows - 1;
    const base = { segment, entry };
    if (exact && side === "before" && policy === "hold" && where.row > 0 && !terminal) return { ...base, rows: [where.row - 1], how: "held", sampleTime: where.time0 };
    if (exact) return { ...base, rows: [where.row], how: "saved", sampleTime: where.time0 };
    if (policy === "sample_only") return { result: unavailable("between_samples", "Values exist only at the saved samples.", { sampleTime: where.time0, nextTime: where.time1 }) };
    if (policy === "hold") return { ...base, rows: [where.row], how: "held", sampleTime: where.time0 };
    if (where.time1 - where.time0 > entry.policy.max_gap_s) return { result: unavailable("gap", "The saved samples here are further apart than the track allows a value between them.", { sampleTime: where.time0, nextTime: where.time1 }) };
    return { ...base, rows: [where.row, where.next], how: "interpolated", u: where.u, sampleTime: where.time0, nextTime: where.time1 };
  }

  /** What a level of an entry reads: its arrays (present only at level 0, a level's mask holding it), its factor and its grid. */
  levelOf(entry, level) {
    if (level === 0) return { factor: 1, value: entry.arrays.value, validity: entry.arrays.validity ?? null, present: entry.present.key, grid: entry.grid, cells: entry.cells };
    const found = entry.levels[level - 1];
    if (!found) return null;
    const grid = { ...entry.grid, shape: [...found.shape].reverse(), spacing: entry.grid.spacing.map((s) => s * found.factor) };
    return { factor: found.factor, value: found.value, validity: found.validity, present: null, grid, cells: found.shape };
  }

  /**
   * The field's value at a place of its frame and a time, at a level (0, the saved grid, or a coarser level the packager
   * made), for one member of a field that lists members (its place in the list):
   *   { status: "saved" | "held" | "interpolated", value, unit, epoch_id, form: "grid", origin, values_at, cells, level,
   *     member_id, sampleTime, nextTime }
   *   { status: "loading" }   while a brick it needs is not read (prepare, or prepareField)
   *   { status: "unavailable", why, reason }   why: "unsaved" (no saved sample of the field holds the time),
   *     "between_samples", "gap", "outside_grid", "between_nodes", "not_present", "masked", "no_level" or "unread"
   * `cells` are the cells or nodes read, each [z, y, x] of the level read. Nothing is fetched: what is not read is put in
   * `needs`. At a coarser level a place's cell is the coarse cell that holds it by the level's own spacing, and a place
   * outside the saved grid has no value at any level.
   */
  value(epoch, place, time, side, { level = 0, member = 0, needs = null, keep = null } = {}) {
    const found = this.when(time, side, needs, keep);
    if (found.result) return found.result;
    const { entry } = found;
    if (entry.epoch !== epoch.epoch_id) return unavailable("unsaved", UNSAVED);
    const read = this.levelOf(entry, level);
    if (!read) return unavailable("no_level", `The field has no level ${level} in this segment.`);
    const fine = gridValue(entry.grid, place, () => ({ value: 0, present: 1, valid: 1 }));
    if (fine.why === "outside_grid") return unavailable(fine.why, WHY[fine.why]);
    const store = this.run.store, values = arrayReader(store, read.value, needs, keep);
    const valid = read.validity ? arrayReader(store, read.validity, needs, keep) : null, present = read.present ? arrayReader(store, read.present, needs, keep) : null;
    const spatial = (row) =>
      gridValue(read.grid, place, (z, y, x) => {
        const v = values(row, z, y, x, member), p = present ? present(0, z, y, x) : 1, ok = valid ? valid(row, z, y, x) : 1;
        return v === undefined || p === undefined || ok === undefined ? null : { value: v, present: p, valid: ok };
      });
    let got;
    try {
      got = found.rows.map(spatial);
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.run.note(error);
      return unavailable("unread", `The field's samples cannot be read: ${error.says}`);
    }
    const loading = got.find((one) => one.why === "loading");
    if (loading) return { status: "loading" };
    const wrong = got.find((one) => one.why);
    if (wrong) return unavailable(wrong.why, WHY[wrong.why], { sampleTime: found.sampleTime });
    const value = got.length === 1 ? got[0].value : lerp(got[0].value, got[1].value, found.u);
    const members = this.field.quantity?.members;
    return { status: found.how, value, unit: this.field.quantity.unit, epoch_id: epoch.epoch_id, form: "grid", origin: this.track.origin, values_at: entry.grid.values_at, cells: got[0].cells, level: read.factor, member_id: members ? members[member]?.member_id ?? null : null, sampleTime: found.sampleTime, ...(found.nextTime === undefined ? {} : { nextTime: found.nextTime }) };
  }

  /** A box of cells at a level, [low, high) along z, y and x, from one given in x, y and z (`box`: { low, high }), or the whole grid. */
  boxOf(read, box) {
    const cells = read.cells;
    if (!box) return cells.map((n) => [0, n]);
    return [2, 1, 0].map((a, k) => [Math.max(0, box.low[a]), Math.min(cells[k], box.high[a])]);
  }

  /**
   * What a time and a box at a level need: { status: "grid", resources, bytes, total, held } (each resource named once,
   * the bytes of those not read yet, and of all of them, held or not), the time's own rows' chunks of the values and the
   * mask, and the present mask's bricks.
   * Or the result that says why there is none ({ status: "loading" } while the times themselves are not read).
   */
  needs(epoch, time, side, { level = 0, box = null } = {}) {
    const store = this.run.store, times = new Set(), found = this.when(time, side, times, null);
    if (found.result) {
      if (found.result.status !== "loading") return found.result;
      const bytes = [...times].reduce((sum, name) => sum + (store.index.resources[name]?.byte_length ?? 0), 0);
      return { status: "loading", resources: [...times], bytes, total: bytes };
    }
    if (found.entry.epoch !== epoch.epoch_id) return unavailable("unsaved", UNSAVED);
    const read = this.levelOf(found.entry, level);
    if (!read) return unavailable("no_level", `The field has no level ${level} in this segment.`);
    const region = this.boxOf(read, box), names = new Set();
    for (const row of found.rows) for (const id of [read.value, read.validity].filter(Boolean)) for (const k of chunksIn(store, id, row, region)) names.add(store.resourceOf(id, k));
    if (read.present) for (const k of chunksIn(store, read.present, 0, region)) names.add(store.resourceOf(read.present, k));
    const bytes = [...names].filter((name) => !store.isRead(name)).reduce((sum, name) => sum + store.index.resources[name].byte_length, 0);
    const total = [...names].reduce((sum, name) => sum + store.index.resources[name].byte_length, 0);
    return { status: "grid", resources: [...names], bytes, total, held: [...names].filter((name) => store.isRead(name)).length };
  }

  /**
   * Read what a time and a box at a level need, within a budget of bytes (by default the reader's limit for a field
   * shown). Resolves to { status: "read", bytes, resources } once every resource is held, or { status: "over_budget",
   * bytes, budget } where they would be more than the budget, or the result that says why there is none. The store keeps
   * up to the budget while the field is shown (releaseField lets go). An AbortSignal (`signal`) cancels it, at its start
   * or once its reads come back: it resolves to { status: "cancelled" }, and the resources it asked for are let go, not
   * held (those the field kept already stay kept).
   */
  async prepare(epoch, time, side, { level = 0, box = null, budget = NAMES.grid_limits.held, signal = null } = {}) {
    const store = this.run.store;
    for (let round = 0; round < 4; round += 1) {
      if (signal?.aborted) return { status: "cancelled" };
      const need = this.needs(epoch, time, side, { level, box });
      if (need.status !== "grid" && need.status !== "loading") return need;
      const total = need.resources.reduce((sum, name) => sum + store.index.resources[name].byte_length, 0);
      if (total > budget) return { status: "over_budget", bytes: total, budget };
      store.budget = Math.max(store.budget, budget);
      const added = need.resources.filter((name) => !this.held.has(name));
      for (const name of added) this.held.add(name);
      // Each resource read as a request of its own, which no seek of the run cancels (ArrayStore.read); then the store
      // lets go of what is over its budget, never what this field keeps. A cancelled prepare keeps nothing it read late.
      await Promise.all(need.resources.map((name) => store.read(name)));
      if (signal?.aborted) {
        for (const name of added) this.held.delete(name);
        store.evict(this.held);
        return { status: "cancelled" };
      }
      store.evict(this.held);
      if (need.status === "grid") return { status: "read", bytes: total, resources: need.resources.length };
    }
    return { status: "loading" };
  }

  /**
   * The least and the most of the field's saved values at a level, over every entry, from its chunks' value_min and
   * value_max alone (revision 2.0, step 4): { low, high, chunks }, nothing fetched; low above high where no value is
   * read. With members the pair is every member's together (answer 4): a member's own needs its values read.
   */
  range(level = 0) {
    const store = this.run.store, out = { low: Infinity, high: -Infinity, chunks: 0 };
    for (const entry of this.entries.values()) {
      const read = this.levelOf(entry, level);
      for (const chunk of read ? store.descriptor(read.value).chunks : []) {
        if (typeof chunk.value_min !== "number" || typeof chunk.value_max !== "number") continue;
        out.chunks += 1;
        out.low = Math.min(out.low, chunk.value_min);
        out.high = Math.max(out.high, chunk.value_max);
      }
    }
    return out;
  }

  /** Let go of what this field asked to keep: the store keeps its usual budget again and evicts what is over it. */
  release(budget) {
    this.held.clear();
    this.run.store.budget = budget;
    this.run.store.evict();
  }

  /**
   * Keep exactly `keep` (resources' names) of what this field asked to keep, and let go of the rest: the store's budget is
   * left as it is, and it evicts what is over it, never what is kept.
   */
  keepOnly(keep) {
    this.held = new Set(keep);
    this.run.store.evict(this.held);
  }

  /** What this field keeps now: { resources, bytes } (the bytes of those of them the store holds). */
  holding() {
    const store = this.run.store, resources = [...this.held];
    return { resources, bytes: resources.filter((name) => store.isRead(name)).reduce((sum, name) => sum + store.index.resources[name].byte_length, 0) };
  }

  /** Each level of the field (0 the saved grid) as the first entry declares it: [{ level, factor, shape }], the shape along x, y and z. */
  levels() {
    const entry = this.entries.values().next().value;
    if (!entry) return [];
    return [{ level: 0, factor: 1, shape: [...entry.cells].reverse() }, ...entry.levels.map((found, k) => ({ level: k + 1, factor: found.factor, shape: [...found.shape].reverse() }))];
  }

  /**
   * The field's saved times: { status: "times", times, segments } with `times` a Float64Array of every saved row of the
   * field's entries, segment after segment, and `segments` [{ segment, rows, leftLimit }] in the same order; or { status:
   * "loading", resources } while a chunk of the times is not read.
   */
  times() {
    const run = this.run, store = run.store, segments = (run.streams.get(this.track.stream_id)?.segments ?? []).filter((segment) => this.entries.has(segment.id));
    const needs = new Set();
    for (const segment of segments) for (const chunk of store.descriptor(segment.timeId).chunks) if (!store.isRead(chunk.resource)) needs.add(chunk.resource);
    if (needs.size) return { status: "loading", resources: [...needs] };
    const times = new Float64Array(segments.reduce((sum, segment) => sum + segment.rows, 0));
    let at = 0;
    for (const segment of segments) {
      for (const [k, chunk] of store.descriptor(segment.timeId).chunks.entries()) times.set(store.chunk(segment.timeId, k).subarray(0, chunk.row_count), at + chunk.row_start);
      at += segment.rows;
    }
    return { status: "times", times, segments: segments.map((segment) => ({ segment: segment.id, rows: segment.rows, leftLimit: segment.leftLimit })) };
  }

  /**
   * The saved rows about a time, from the stream's times alone, and the weight between them: { status: "grid", epoch_id,
   * segment, rows: [r0] or [r0, r1], how: "saved" | "held" | "interpolated", u, sampleTime, nextTime } (u 0 where one row
   * serves); { status: "loading", resources } while those times are not read; or { status: "unavailable", why, reason,
   * sampleTime, nextTime }: "between_samples" (with the saved time before), "gap", "unsaved".
   */
  rowsAt(epoch, time, side) {
    const needs = new Set(), found = this.when(time, side, needs, null);
    if (found.result) return found.result.status === "loading" ? { status: "loading", resources: [...needs] } : found.result;
    if (found.entry.epoch !== epoch.epoch_id) return unavailable("unsaved", UNSAVED);
    const out = { status: "grid", epoch_id: epoch.epoch_id, segment: found.segment.id, rows: found.rows, how: found.how, u: found.rows.length > 1 ? found.u : 0, sampleTime: found.sampleTime };
    return found.nextTime === undefined ? out : { ...out, nextTime: found.nextTime };
  }

  /**
   * One saved row of an entry (`segment`, `row`) at a level, over a box, written into `into`, a Float32Array the caller
   * keeps, in C order over the box (x fastest): the 32-bit values themselves where the package holds 32 bits, and no box
   * of 64 bits is made; `none` where a value is not given (not present, or masked). One member's, for a field that lists
   * members. Gives { status: "read", size, low, level, sampleTime } (`size` the box's cells along x, y and z, `low` its
   * first cell, `level` the factor); { status: "loading", resources } while a resource it needs is not read; or why none
   * ("no_segment", "no_level", "no_row", "target": `into` is not a Float32Array as long as the box).
   */
  rowInto(segment, row, { level = 0, box = null, member = 0, into = null, none = NaN } = {}) {
    const entry = this.entries.get(segment);
    if (!entry) return unavailable("no_segment", `The field's samples have no segment ${JSON.stringify(segment)}.`);
    const read = this.levelOf(entry, level);
    if (!read) return unavailable("no_level", `The field has no level ${level} in this segment.`);
    const store = this.run.store, rows = store.descriptor(read.value).shape[0];
    if (!(Number.isInteger(row) && row >= 0 && row < rows)) return unavailable("no_row", `The segment ${JSON.stringify(segment)} has no saved row ${row}.`);
    const region = this.boxOf(read, box), [[z0, z1], [y0, y1], [x0, x1]] = region, size = [x1 - x0, y1 - y0, z1 - z0], count = Math.max(0, product(size));
    if (!(into instanceof Float32Array && into.length >= count)) return unavailable("target", `The values are written into a Float32Array of at least ${count} numbers.`);
    const needs = new Set(), segmentAt = this.run.streams.get(this.track.stream_id)?.segments.find((one) => one.id === segment), times = segmentAt ? store.row(segmentAt.timeId, row) : null;
    if (segmentAt && !times) needs.add(store.resourceOf(segmentAt.timeId, store.chunkOf(segmentAt.timeId, row)));
    let masks, present;
    try {
      boxOf(store, read.value, row, region, member, Float32Array, needs, into);
      masks = read.validity ? boxOf(store, read.validity, row, region, 0, Uint8Array, needs) : null;
      present = read.present ? boxOf(store, read.present, 0, region, 0, Uint8Array, needs) : null;
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.run.note(error);
      return unavailable("unread", `The field's samples cannot be read: ${error.says}`);
    }
    if (needs.size) return { status: "loading", resources: [...needs] };
    for (let n = 0; n < count; n += 1) if ((present && !present[n]) || (masks && !masks[n])) into[n] = none;
    return { status: "read", size, low: [x0, y0, z0], level: read.factor, sampleTime: times ? times.values[times.offset] : null };
  }

  /**
   * One saved row at a level, as views of the chunks' own numbers, with no copy (the reader's speed round, point 6: what
   * rowInto copies, cell by cell, into the view's array): { status: "read", size, level, sampleTime, per, member, dtype,
   * values, validity, present }, `size` the level's cells along x, y and z; `values` its chunks at the row, each { low,
   * extent, values } (partsOf: a brick's, or the whole grid's), the member's number of a cell at `per` x the cell's
   * place + `member`; `validity` and `present` the same of the row's mask and the grid's present mask, or null where the
   * entry has none. A cell is the value rowInto writes where both masks hold 1 there, and its `none` elsewhere; a value of
   * 64 bits is the number rowInto rounds to 32. The views are the store's own: their numbers never change, and holding one
   * keeps its resource's bytes in memory after the store lets go of them (let go of it at the next row). Loading, or why
   * none, as rowInto says.
   */
  rowView(segment, row, { level = 0, member = 0 } = {}) {
    const entry = this.entries.get(segment);
    if (!entry) return unavailable("no_segment", `The field's samples have no segment ${JSON.stringify(segment)}.`);
    const read = this.levelOf(entry, level);
    if (!read) return unavailable("no_level", `The field has no level ${level} in this segment.`);
    const store = this.run.store, rows = store.descriptor(read.value).shape[0];
    if (!(Number.isInteger(row) && row >= 0 && row < rows)) return unavailable("no_row", `The segment ${JSON.stringify(segment)} has no saved row ${row}.`);
    const needs = new Set(), segmentAt = this.run.streams.get(this.track.stream_id)?.segments.find((one) => one.id === segment), times = segmentAt ? store.row(segmentAt.timeId, row) : null;
    if (segmentAt && !times) needs.add(store.resourceOf(segmentAt.timeId, store.chunkOf(segmentAt.timeId, row)));
    let values, validity, present;
    try {
      values = partsOf(store, read.value, row, needs);
      validity = read.validity ? partsOf(store, read.validity, row, needs) : null;
      present = read.present ? partsOf(store, read.present, 0, needs) : null;
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.run.note(error);
      return unavailable("unread", `The field's samples cannot be read: ${error.says}`);
    }
    if (needs.size) return { status: "loading", resources: [...needs] };
    const d = store.descriptor(read.value), per = brickedShape(d.axes, d.shape).per;
    return { status: "read", size: [read.cells[2], read.cells[1], read.cells[0]], level: read.factor, sampleTime: times ? times.values[times.offset] : null, per, member, dtype: d.dtype, values, validity, present };
  }

  /**
   * Which cells of the level's grid hold another number, in rowInto's 32 bits (with `none` where a value is not given),
   * at row `b` than at row `a` of one segment (the reader's speed round, point 6: so that a view uploads only those):
   * { status: "read", count, changed: Uint8Array over the cells in C order (1: changed), low: [x, y, z], high: [x, y, z]
   * (the box of the changed cells, high excluded; [0, 0, 0] both where none changed) }. Compared bit for bit: +0 and -0,
   * and a value and `none`, differ; a cell not given at either row is the same. Read from the chunks in place: nothing is
   * copied. Loading, or why none, as rowView says of either row.
   */
  rowChanges(segment, a, b, { level = 0, member = 0, none = NaN } = {}) {
    const first = this.rowView(segment, a, { level, member }), second = this.rowView(segment, b, { level, member });
    for (const found of [first, second]) if (found.status !== "read") return found;
    const [nx, ny, nz] = first.size, per = first.per, changed = new Uint8Array(nx * ny * nz), word = new Float32Array(2), bits = new Uint32Array(word.buffer);
    const low = [nx, ny, nz], high = [0, 0, 0];
    let count = 0;
    const cellOf = (found, z, y, x) => {
      const at = partAt(found.values, z, y, x), mask = found.validity ? partAt(found.validity, z, y, x) : null, given = found.present ? partAt(found.present, z, y, x) : null;
      if ((given && !given[0].values[given[1]]) || (mask && !mask[0].values[mask[1]])) return none;
      return at[0].values[at[1] * per + member];
    };
    for (const part of first.values) {
      const [lz, ly, lx] = part.low, [ez, ey, ex] = part.extent, other = second.values.find((one) => one.low[0] === lz && one.low[1] === ly && one.low[2] === lx);
      const plain = !first.validity && !first.present && other;
      for (let z = lz; z < lz + ez; z += 1) {
        for (let y = ly; y < ly + ey; y += 1) {
          for (let x = lx, n = ((z - lz) * ey + (y - ly)) * ex; x < lx + ex; x += 1, n += 1) {
            if (plain) (word[0] = part.values[n * per + member]), (word[1] = other.values[n * per + member]);
            else (word[0] = cellOf(first, z, y, x)), (word[1] = cellOf(second, z, y, x));
            if (bits[0] === bits[1]) continue;
            changed[(z * ny + y) * nx + x] = 1;
            count += 1;
            if (x < low[0]) low[0] = x;
            if (y < low[1]) low[1] = y;
            if (z < low[2]) low[2] = z;
            if (x + 1 > high[0]) high[0] = x + 1;
            if (y + 1 > high[1]) high[1] = y + 1;
            if (z + 1 > high[2]) high[2] = z + 1;
          }
        }
      }
    }
    return { status: "read", count, changed, low: count ? low : [0, 0, 0], high: count ? high : [0, 0, 0] };
  }

  /**
   * A box of the field's values at a time and a level as one typed array, for a drawing: { status, values, valid, size,
   * low, epoch_id, level, how, sampleTime, nextTime }. `values` is a Float64Array over [z, y, x] of the box in C order (x
   * fastest), each the saved value, the held one or the blend of two by the track's policy (one member's, for a field
   * that lists members); `valid` a Uint8Array, 1 where the value is given (present, unmasked, at both saved times of a
   * blend). `size` is the box's cells along x, y and z, and `low` its first cell. A slice is a box one cell thick. No
   * object is made for a cell. { status: "loading" } while a resource it needs is not read.
   */
  box(epoch, time, side, { level = 0, box = null, member = 0 } = {}) {
    const found = this.when(time, side, null, null);
    if (found.result) return found.result;
    if (found.entry.epoch !== epoch.epoch_id) return unavailable("unsaved", UNSAVED);
    const read = this.levelOf(found.entry, level);
    if (!read) return unavailable("no_level", `The field has no level ${level} in this segment.`);
    const store = this.run.store, needs = new Set(), region = this.boxOf(read, box);
    const [[z0, z1], [y0, y1], [x0, x1]] = region, size = [x1 - x0, y1 - y0, z1 - z0], count = Math.max(0, product(size));
    // Each array's numbers of the box at a row, copied run by run along x from the chunks that hold them.
    let first, second, masks, present;
    try {
      first = boxOf(store, read.value, found.rows[0], region, member, Float64Array, needs);
      second = found.rows.length > 1 ? boxOf(store, read.value, found.rows[1], region, member, Float64Array, needs) : null;
      masks = read.validity ? found.rows.map((row) => boxOf(store, read.validity, row, region, 0, Uint8Array, needs)) : [];
      present = read.present ? boxOf(store, read.present, 0, region, 0, Uint8Array, needs) : null;
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.run.note(error);
      return unavailable("unread", `The field's samples cannot be read: ${error.says}`);
    }
    if (needs.size) return { status: "loading", resources: [...needs] };
    const out = second ? new Float64Array(count) : first, given = new Uint8Array(count).fill(1);
    for (let n = 0; n < count; n += 1) {
      if ((present && !present[n]) || masks.some((mask) => !mask[n])) {
        given[n] = 0;
        out[n] = 0;
      } else if (second) out[n] = lerp(first[n], second[n], found.u);
    }
    return { status: found.how, values: out, valid: given, size, low: [x0, y0, z0], epoch_id: epoch.epoch_id, level: read.factor, how: found.how, sampleTime: found.sampleTime, ...(found.nextTime === undefined ? {} : { nextTime: found.nextTime }) };
  }
}

// ---- the whole check's part of a grid (RunView.verify), as the tools' validator holds it (check_on_fields)
//
// The scale round: a field's values are read one saved row at a time, within a budget, and let go after each row: its
// chunks (each held to its digest when its resource is read, and to being finite when it is first viewed), its levels
// made again from that row of level 0, each chunk's least and most gathered over its rows, and the medium's life. What
// is said is said in the order the whole check said it before, and only once every row of what it is said of is read:
// a value that is not finite anywhere in an array silences what its values would say, as it did when the array was read
// whole. The work is cut into steps between which a Pacer may give the page back.

/** The least and most of the values read in a box of one row's values (C order over [z, y, x, per]), as the tools' validator finds them (row_least_most). */
function rowLeastMost(values, keep, cells, per, box) {
  const [, ny, nx] = cells, [[z0, z1], [y0, y1], [x0, x1]] = box;
  let low = null, high = null;
  for (let z = z0; z < z1; z += 1) {
    for (let y = y0; y < y1; y += 1) {
      const first = (z * ny + y) * nx;
      for (let x = x0; x < x1; x += 1) {
        if (keep && !keep[first + x]) continue;
        for (let m = 0; m < per; m += 1) {
          const value = values[(first + x) * per + m];
          if (low === null || value < low) low = value;
          if (high === null || value > high) high = value;
        }
      }
    }
  }
  return low === null ? null : [low, high];
}

/**
 * Which values of one row are read: where its mask and the grid's present mask are both 1 (read_keep, for a row), made a
 * plane of `plane` cells at a time; with whether any is. Null where both are absent: every value is read.
 */
async function rowKeep(mask, present, plane, pacer, into = null) {
  if (!mask && !present) return { keep: null, any: true };
  const keep = mask && present ? into ?? new Uint8Array(mask.length) : mask ?? present;
  let any = false;
  for (let start = 0; start < keep.length; start += plane) {
    const end = Math.min(keep.length, start + plane);
    if (mask && present) for (let c = start; c < end; c += 1) keep[c] = mask[c] && present[c] ? 1 : 0;
    if (!any) for (let c = start; c < end; c += 1) if (keep[c]) {
      any = true;
      break;
    }
    await pacer.step(end - start, "a plane of read values");
  }
  return { keep, any };
}

/**
 * Each chunk's least and most of an array's values read, gathered a row at a time, then held against what it states, in
 * the order and the words of gridRangesWrong: [[k, words], ...].
 */
class ChunkRanges {
  constructor(d, cells) {
    this.d = d;
    this.cells = cells;
    this.found = new Map();
    this.rows = new Map();
    this.left = new Map(); // a chunk's rows still to add: it is held against what it states once the last is added
    for (const [k, chunk] of d.chunks.entries()) {
      const given = NAMES.range_keys.some((name) => Object.hasOwn(chunk, name)), stated = statedOf(chunk);
      if (given && !stated) continue;
      let box = cells.map((n) => [0, n]);
      if (Array.isArray(d.bricks)) box = chunk.brick.map((b, a) => [b * d.bricks[a], Math.min(cells[a], (b + 1) * d.bricks[a])]);
      this.found.set(k, null);
      this.left.set(k, chunk.row_count);
      for (let row = chunk.row_start; row < chunk.row_start + chunk.row_count; row += 1) {
        if (!this.rows.has(row)) this.rows.set(row, []);
        this.rows.get(row).push([k, box]);
      }
    }
  }

  /**
   * The values read of a row, gathered into each chunk it is part of; whether each chunk whose rows it completes is right.
   * Rows may come in any order, each once: a chunk is held against what it states once the last of its rows is added.
   */
  async add(row, values, keep, per, pacer = null) {
    let right = true;
    for (const [k, box] of this.rows.get(row) ?? []) {
      // A plane of the chunk's box a step (the same least and most as the box read at once, in the same order).
      for (let z = box[0][0]; z < box[0][1]; z += 1) {
        const found = rowLeastMost(values, keep, this.cells, per, [[z, z + 1], box[1], box[2]]), have = this.found.get(k);
        if (found === null || have === null) this.found.set(k, have === null ? found : have);
        else this.found.set(k, [found[0] < have[0] ? found[0] : have[0], found[1] > have[1] ? found[1] : have[1]]);
        await pacer?.step((box[1][1] - box[1][0]) * (box[2][1] - box[2][0]), "a chunk's least and most");
      }
      const left = this.left.get(k) - 1;
      this.left.set(k, left);
      if (left === 0 && !this.agrees(k)) right = false;
    }
    return right;
  }

  agrees(k) {
    const found = this.found.get(k), stated = statedOf(this.d.chunks[k]);
    return found === null ? stated === null : stated !== null && found[0] === stated[0] && found[1] === stated[1];
  }

  wrong() {
    const out = [];
    for (const [k, found] of [...this.found].sort((a, b) => a[0] - b[0])) {
      const stated = statedOf(this.d.chunks[k]);
      if (this.agrees(k)) continue;
      out.push([k, found === null ? "gives a least and a most, and no value of its cells is read: it gives neither" : `${stated ? `gives ${stated[0]} to ${stated[1]}` : "gives none"}, and its values read run from ${found[0]} to ${found[1]}`]);
    }
    return out;
  }
}

const statedOf = (chunk) => (NAMES.range_keys.every((name) => typeof chunk[name] === "number" && Number.isFinite(chunk[name])) ? NAMES.range_keys.map((name) => chunk[name]) : null);

/** Each chunk of a field's values, or of a level's, against the least and most it states (check_grid_range): [[k, words], ...]. */
export function gridRangesWrong(d, values, keep, cells, per) {
  const ranges = new ChunkRanges(d, cells), count = product(cells);
  for (let row = 0; row < d.shape[0]; row += 1) {
    const at = row * count, here = values.subarray(at * per, (at + count) * per), kept = keep ? keep.subarray(at, at + count) : null;
    for (const [k, box] of ranges.rows.get(row) ?? []) {
      const found = rowLeastMost(here, kept, cells, per, box), have = ranges.found.get(k);
      if (found === null || have === null) ranges.found.set(k, have === null ? found : have);
      else ranges.found.set(k, [found[0] < have[0] ? found[0] : have[0], found[1] > have[1] ? found[1] : have[1]]);
    }
  }
  return ranges.wrong();
}

/**
 * Coarse planes [z0, z1) of one row of a level of `factor` made from that row of level 0 (level_expected): written into
 * `out` (the level's row, C order over [z, y, x(, per)] of its shape) and `valid`. Of cells, a coarse cell's value is the
 * mean of its fine cells, given only where every one of them is read: their numbers added in a 64-bit sum in C order (z,
 * then y, then x), one member at a time, divided by their count, and rounded once to the dtype; a coarse cell at the
 * grid's high edge holds only the fine cells that remain. Of nodes, the fine node at `factor` times its place.
 */
function levelPlanes(values, keep, cells, per, factor, at, out, valid, z0, z1, y0 = 0, y1 = null) {
  const [nz, ny, nx] = cells, [, cy, cx] = levelShape(cells, factor), node = at === "node";
  // A coarse line a call (levelLine): short calls the engine optimises whole. A plane's long loops in one call were
  // entered part way and left by a deoptimisation at every call, and a band now and then ran slow (the scale round).
  for (let z = z0; z < z1; z += 1) {
    for (let y = y0; y < (y1 ?? cy); y += 1) levelLine(values, keep, nz, ny, nx, per, factor, node, out, valid, z, y, cy, cx);
  }
}

/** One coarse line (z, y) of a level's row, its x from 0 to cx (levelPlanes). */
function levelLine(values, keep, nz, ny, nx, per, factor, node, out, valid, z, y, cy, cx) {
  for (let x = 0; x < cx; x += 1) {
    const n = (z * cy + y) * cx + x;
    if (node) {
      const fine = ((z * factor) * ny + y * factor) * nx + x * factor;
      if (keep && !keep[fine]) continue;
      valid[n] = 1;
      for (let m = 0; m < per; m += 1) out[n * per + m] = values[fine * per + m];
      continue;
    }
    const zb = Math.min((z + 1) * factor, nz), yb = Math.min((y + 1) * factor, ny), xb = Math.min((x + 1) * factor, nx);
    let all = true;
    if (keep) {
      check: for (let fz = z * factor; fz < zb; fz += 1) for (let fy = y * factor; fy < yb; fy += 1) for (let fx = x * factor; fx < xb; fx += 1) if (!keep[(fz * ny + fy) * nx + fx]) {
        all = false;
        break check;
      }
    }
    if (!all) continue;
    valid[n] = 1;
    const count = (zb - z * factor) * (yb - y * factor) * (xb - x * factor);
    for (let m = 0; m < per; m += 1) {
      let total = 0;
      for (let fz = z * factor; fz < zb; fz += 1) for (let fy = y * factor; fy < yb; fy += 1) for (let fx = x * factor; fx < xb; fx += 1) total += values[((fz * ny + fy) * nx + fx) * per + m];
      out[n * per + m] = total / count;
    }
  }
}

/**
 * A level of `factor` made from level 0 as the packager makes it (level_expected): { values, valid }, each over [row, z,
 * y, x(, per)] of the level's shape (levelPlanes, for each row).
 */
export function levelMade(values, keep, cells, per, rows, factor, at, dtype) {
  const shape = levelShape(cells, factor), count = product(shape), fine = product(cells);
  const out = new TYPED[dtype](rows * count * per), valid = new Uint8Array(rows * count);
  for (let row = 0; row < rows; row += 1) {
    levelPlanes(values.subarray(row * fine * per, (row + 1) * fine * per), keep ? keep.subarray(row * fine, (row + 1) * fine) : null, cells, per, factor, at, out.subarray(row * count * per, (row + 1) * count * per), valid.subarray(row * count, (row + 1) * count), 0, shape[0]);
  }
  return { values: out, valid };
}

/**
 * The steps of a long check, between which the page may be given back: `step()` yields (with `pause`, a macrotask)
 * once `slice` milliseconds have passed since the page last had it, and stops the check where `signal` is aborted.
 * `longest` is the longest the check held the thread between two yields, in milliseconds; `onStep(done)` is told the work
 * done so far. With no slice (Infinity, as in Node, where a check is one call that ends with its verdict) it never yields.
 */
export class Pacer {
  constructor({ slice = Infinity, pause = null, signal = null, onStep = null } = {}) {
    this.slice = slice;
    this.pause = pause ?? (() => new Promise((resolve) => setTimeout(resolve, 0)));
    this.signal = signal;
    this.onStep = onStep;
    this.since = performance.now();
    this.longest = 0;
    this.done = 0;
  }

  async step(work = 0, at = null) {
    this.done += work;
    if (this.signal?.aborted) throw this.signal.reason ?? new DOMException("The check was stopped.", "AbortError");
    const now = this.account(at);
    if (now - this.since < this.slice) return;
    this.onStep?.(this.done);
    await this.pause();
    this.since = performance.now();
  }

  /** The stretch since the page last had the thread, counted as held up to now (`at` says where it ends); returns now. */
  account(at = null) {
    const now = performance.now();
    if (now - this.since > this.longest) [this.longest, this.longestAt] = [now - this.since, at];
    return now;
  }

  /**
   * Wait for `promise` (a data file fetched and digested), the page having the thread meanwhile: the stretch up to it is
   * counted as held (`at`), and the count starts again once it is done.
   */
  async wait(promise, at = null) {
    this.account(at);
    try {
      return await promise;
    } finally {
      this.since = performance.now();
    }
  }

  /** After a wait on which the page had the thread (a resource fetched and digested): the count starts again. */
  resumed() {
    this.since = performance.now();
  }
}

/** The cells of one plane of an array's grid (its y by x), the step the whole check takes over a row's cells. */
const planeOf = (d) => {
  const grid = brickedShape(d.axes, d.shape).grid;
  return grid[1] * grid[2];
};

/** Whether a row's values hold one over 1 (a mask's), read a plane at a time. */
async function anyOver(values, plane, pacer) {
  for (let start = 0; start < values.length; start += plane) {
    const end = Math.min(values.length, start + plane);
    for (let n = start; n < end; n += 1) if (values[n] > 1) return true;
    await pacer.step(end - start, "a plane of a mask");
  }
  return false;
}

/**
 * A reader of one array's rows, one at a time, for the whole check: `row(r)` resolves to { values } (that row's numbers,
 * C order over its cells and members, in a typed array of its dtype), { unread: true } where a data file it needs could
 * not be read, or { problem } where a chunk of it holds a value that is not finite (the ReplayProblem the store gives,
 * said by the caller where the whole check said it). Its chunks are read in order, each held to its digest when its
 * resource is fetched (ArrayStore.read; the page has the thread meanwhile: Pacer.wait). `used(name, fetched)` is told
 * each resource a row read, `fetched` where this read fetched it. A data file that cannot be read is said (`said(problem,
 * name)`, the run's note: one said at its first read is not said twice). `row.resources(r)` names the resources a row
 * needs, in order.
 */
function rowReader(store, id, pacer, used, said) {
  const d = store.descriptor(id), layout = brickedShape(d.axes, d.shape), per = layout.per, grid = layout.grid;
  const Typed = TYPED[d.dtype], width = product(grid) * per;
  const bricks = Array.isArray(d.bricks) ? d.bricks : null;
  const each = bricks ? product(bricks.map((b, a) => Math.ceil(grid[a] / b))) : 1;
  const firsts = d.chunks.filter((_, k) => k % each === 0).map((chunk) => chunk.row_start);
  const runOf = (row) => {
    let low = 0, high = firsts.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (firsts[middle] <= row) low = middle;
      else high = middle - 1;
    }
    return low;
  };
  let out = null; // the row's buffer, made once and written anew for each row: the caller keeps nothing of it past a row
  const read = async (row) => {
    const run = runOf(row);
    out ??= new Typed(width);
    for (let k = run * each; k < (run + 1) * each; k += 1) {
      const chunk = d.chunks[k], fetching = !store.isRead(chunk.resource);
      try {
        await (fetching ? pacer.wait(store.read(chunk.resource), "a data file read") : store.read(chunk.resource));
      } catch (error) {
        if (!(error instanceof ReplayProblem)) throw error;
        said(error, chunk.resource);
        return { unread: true };
      }
      used(chunk.resource, fetching);
      let values;
      try {
        values = store.chunk(id, k);
      } catch (error) {
        if (!(error instanceof ReplayProblem)) throw error;
        return { problem: error };
      }
      if (!bricks) {
        out.set(values.subarray((row - chunk.row_start) * width, (row - chunk.row_start + 1) * width));
        continue;
      }
      const extent = brickExtent(grid, bricks, chunk.brick), low = chunk.brick.map((b, a) => b * bricks[a]);
      const line = extent[2] * per, cellsIn = extent[0] * extent[1] * extent[2];
      let from = (row - chunk.row_start) * cellsIn * per;
      for (let z = 0; z < extent[0]; z += 1) {
        for (let y = 0; y < extent[1]; y += 1, from += line) out.set(values.subarray(from, from + line), (((low[0] + z) * grid[1] + low[1] + y) * grid[2] + low[2]) * per);
      }
      await pacer.step(cellsIn, "a brick read");
    }
    return { values: out };
  };
  read.resources = (row) => {
    const run = runOf(row), names = [];
    for (let k = run * each; k < Math.min(d.chunks.length, (run + 1) * each); k += 1) names.push(d.chunks[k].resource);
    return names;
  };
  return read;
}

/**
 * What the whole check holds of a run's fields given on a grid, in the order the tools' validator holds it
 * (check_on_fields): each grid's present mask holding only 0 and 1 (field.grid); each field track's entry: its arrays'
 * time bounds and its mask's values (as any track's); then, where its present mask and its rows can be read, each chunk's
 * least and most (chunk.range), its samples against its medium's life (lifetime.sample), and each level's time bounds,
 * mask, values (field.level) and least and most. `touch(id)` gives a held array's chunks' values, or null where one
 * cannot be read (said). `timesOf(stream, segment)` gives a segment's times, or undefined.
 *
 * Each saved row of each entry is read once, for all of it at once (rowReader: its values, its mask, each level's), and
 * its own facts are kept; what is said is said once every row is read, from those facts in the order of the rows, as the
 * tools' validator says it, so that the order the rows are read in changes no word. The rows are read in their order,
 * but those `first()` names, [{ field, segment, rows }], come first, as soon as the check can take them: it is asked again
 * before each row, so that a page may change it as its playhead moves (RunView.fieldRowsFirst). `held(field, segment,
 * row)` is told each row whose own checks passed (its chunks read and finite, its mask 0 and 1, its levels made again and
 * equal, and each chunk's least and most where it is the last of the chunk's rows read), in the order they are done;
 * `failed(field, segment, row)` each row whose own checks did not, at once. `done(names, kept)` is told the resources no
 * row left to read needs, once a row is done: in `kept`, those a row `first()` names needs (the page reads those held),
 * in `names` the rest. `used` and `said` are rowReader's. `pacer` cuts the work into steps (Pacer).
 *
 * It is gridCheck(...).all(). A whole check that takes the rows a page asks for first before it comes to the fields
 * (RunView.verify: before the tracks' rows, and between their steps) calls gridCheck's first() there: it reads the rows
 * `first()` names and no other (nothing, and no step, where it names none). What it would say (a present mask's words, a
 * data file that cannot be read) is kept, and said at the start of all(), where it was always said, so that no word moves.
 */
export async function verifyGrids(run, touch, timesOf, options = {}) {
  await gridCheck(run, touch, timesOf, options).all();
}

/** verifyGrids in two calls: first(), the rows asked first alone, as often as asked; then all(), the rest (verifyGrids). */
export function gridCheck(run, touch, timesOf, { pacer = new Pacer(), done = () => {}, held = () => {}, failed = () => {}, first = () => [], used = () => {}, said = null } = {}) {
  const read = run.read, grids = read?.grids, store = run.store, file = run.entry.view;
  if (!grids) return { first: async () => {}, all: async () => {} };
  // What is said while rows asked first are read (first()), kept until all() says it in its place.
  let early = null, begun = false;
  const speak = (problem, name) => {
    if (early) early.push([problem, name]);
    else if (name === undefined || !said) run.note(problem);
    else said(problem, name);
  };
  const note = (code, says, at, where = file) => speak(new ReplayProblem(code, says, where, at));
  const tell = (problem, name) => speak(problem, name);
  const timeBounds = (id, times) => {
    for (const [k, chunk] of store.descriptor(id).chunks.entries()) {
      for (const [name, theirs] of [["time_min_s", times[chunk.row_start]], ["time_max_s", times[chunk.row_start + chunk.row_count - 1]]]) {
        if (!sameTime(chunk[name], theirs)) note("chunk.time", `${store.file}: chunk ${k} of ${JSON.stringify(id)} gives ${name} as ${JSON.stringify(chunk[name])}, and its row's time is ${theirs}.`, `arrays.${id}.chunks[${k}].${name}`, store.file);
      }
    }
  };
  // A static array read as touching it whole reads it (not at all where it is not sound or a chunk of it cannot be read;
  // its first chunk, in order, that holds a value that is not finite, said), its bricks a step at a time.
  const readWhole = async (id) => {
    if (!run.index?.sound?.has(id)) return null;
    const got = await rowReader(store, id, pacer, used, tell)(0);
    if (got.problem) speak(got.problem);
    return got.values ?? null;
  };
  // Each grid's present mask, and each entry's state: made once, by the first of first() and all() to need them.
  let states = null, left = null, byPlace = null, taken = null;
  const setUp = async () => {
  const presents = new Map();
  for (const [key, present] of grids.presents) {
    if (!present.key) presents.set(key, { ok: true, values: null });
    else if (!present.form) presents.set(key, { ok: false });
    else {
      const values = await readWhole(present.key);
      const ok = values !== null && !(await anyOver(values, planeOf(store.descriptor(present.key)), pacer));
      if (values !== null && !ok) note("field.grid", `${file}: the present mask of the epoch ${JSON.stringify(key.split("\n")[1])} of the field ${JSON.stringify(key.split("\n")[0])}, the array ${JSON.stringify(present.key)}, holds a value other than 0 and 1.`, `fields.${key.split("\n")[0]}`);
      presents.set(key, { ok, values: ok ? values : null });
    }
  }
  // Each field track's entry held against its grid (D490: no row of an entry is read until its counts are held against
  // its epoch), as the tools' validator reads them (held_entry_rows): its arrays (its values, its mask) read through a
  // row at a time; and, where its present mask, its entry and its times allow, the rest of check_on_fields over the
  // same rows (`gated`).
  states = grids.entries.map((item) => {
    const found = read.tracks.get(item.track), entry = found?.entries?.get(item.segment) ?? null;
    const times = found ? timesOf(found.track.stream_id, item.segment) : undefined;
    const roles = Object.entries(entry?.arrays ?? {}).map(([role, id]) => {
      const sound = Boolean(run.index?.sound?.has(id)), d = sound ? store.descriptor(id) : null;
      return { role, id, sound, rows: sound ? d.shape[0] : 0, uint8: sound && d.dtype === "uint8", plane: sound ? planeOf(d) : 0 };
    });
    const readers = new Map(roles.filter((one) => one.sound).map((one) => [one.role, rowReader(store, one.id, pacer, used, tell)]));
    const present = presents.get(`${item.field}\n${item.epoch}`);
    const state = { item, entry, times, roles, readers, present, gated: Boolean(entry && present?.ok && item.sound && times), rows: Math.max(0, ...roles.map((one) => one.rows)), facts: [] };
    if (state.gated) {
      state.zero = new ChunkRanges(store.descriptor(item.arrays.value), item.cells);
      state.medium = found.track.entity_ids[0];
      state.life = read.lives.get(state.medium);
      const segmentOf = run.streams.get(found.track.stream_id)?.segments.find((one) => one.id === item.segment);
      state.leftLimit = segmentOf ? segmentOf.leftLimit : false;
      state.levels = item.levels.map((level) => {
        const value = Boolean(run.index?.sound?.has(level.value)), mask = Boolean(run.index?.sound?.has(level.validity));
        return {
          level, value, mask, ranges: new ChunkRanges(store.descriptor(level.value), level.shape),
          nextValue: value ? rowReader(store, level.value, pacer, used, tell) : null, nextMask: mask ? rowReader(store, level.validity, pacer, used, tell) : null,
        };
      });
    }
    return state;
  });
  left = new Map();
  for (const state of states) for (let row = 0; row < state.rows; row += 1) for (const name of needs(state, row)) left.set(name, (left.get(name) ?? 0) + 1);
  byPlace = new Map(states.map((state, k) => [`${state.item.field}\n${state.item.segment}`, k]));
  taken = states.map((state) => new Uint8Array(state.rows));
  };
  let ready = null;
  // The resources a row needs, and how many rows still to read need each: once none does, it is done.
  const needs = (state, row) => {
    const names = new Set();
    for (const one of state.roles) if (one.sound && row < one.rows) for (const name of state.readers.get(one.role).resources(row)) names.add(name);
    for (const one of state.levels ?? []) {
      if (one.nextValue) for (const name of one.nextValue.resources(row)) names.add(name);
      if (one.nextMask) for (const name of one.nextMask.resources(row)) names.add(name);
    }
    return names;
  };
  // The rows `first()` names that are still to read, as [state, row].
  const wanted = () => {
    const out = [];
    for (const want of first() ?? []) {
      const k = byPlace.get(`${want?.field}\n${want?.segment}`);
      if (k === undefined) continue;
      for (const row of Array.isArray(want.rows) ? want.rows : []) if (Number.isInteger(row) && row >= 0 && row < states[k].rows && !taken[k][row]) out.push([k, row]);
    }
    return out;
  };
  const kept = () => {
    const names = new Set();
    for (const want of first() ?? []) {
      const k = byPlace.get(`${want?.field}\n${want?.segment}`);
      if (k !== undefined) for (const row of Array.isArray(want.rows) ? want.rows : []) if (Number.isInteger(row) && row >= 0 && row < states[k].rows) for (const name of needs(states[k], row)) names.add(name);
    }
    return names;
  };
  // One saved row of one entry: every array of it read once, its own facts kept, and held or failed at once.
  const readRow = async (state, row) => {
    const facts = {}, got = {}, { item } = state;
    for (const one of state.roles) {
      if (!one.sound || row >= one.rows) continue;
      const found = await state.readers.get(one.role)(row);
      if (found.problem) facts[one.role] = { problem: found.problem };
      else if (found.unread) facts[one.role] = { unread: true };
      else {
        facts[one.role] = { ok: true, over: one.uint8 ? await anyOver(found.values, one.plane, pacer) : false };
        got[one.role] = found.values;
      }
    }
    const masked = Boolean(state.entry?.arrays?.validity);
    let rowSound = false;
    if (state.gated && facts.value?.ok && (!masked || (facts.validity?.ok && !facts.validity.over))) {
      const values = got.value, count = product(item.cells), plane = item.cells[1] * item.cells[2], dtype = store.descriptor(item.arrays.value).dtype;
      state.keepInto ??= got.validity && state.present.values ? new Uint8Array(count) : null;
      const { keep, any } = await rowKeep(got.validity ?? null, state.present.values, plane, pacer, state.keepInto);
      rowSound = await state.zero.add(row, values, keep, item.per, pacer);
      // The medium is sampled in a row where any value of it is read: its life (as check_lives holds a track's samples).
      if (state.life && any) {
        const before = state.leftLimit && row === state.rows - 1, time = state.times[row], { birth_s: birth, death_s: death } = state.life;
        const inside = before ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death);
        if (!inside) facts.outside = { row, time, before };
      }
      // Each level, beside level 0: its arrays' row read, made again from level 0's row (levelPlanes, a coarse plane at a
      // time), the first flag and, where none, the first value of the row it does not make, and its chunks' least and most.
      facts.levels = [];
      for (const one of state.levels) {
        const own = { flag: -1, wrong: -1 };
        facts.levels.push(own);
        let stored = null, flags = null;
        if (one.nextValue) {
          const found = await one.nextValue(row);
          if (found.problem) own.problem = found.problem;
          if (found.unread) own.unread = true;
          stored = found.values ?? null;
        }
        if (one.nextMask) {
          const found = await one.nextMask(row);
          if (found.unread) own.maskUnread = true;
          flags = found.values ?? null;
          if (flags) own.over = await anyOver(flags, plane, pacer);
        }
        if (!(one.value && one.mask) || own.problem || own.unread || own.maskUnread || own.over) {
          rowSound = false;
          continue;
        }
        const shape = one.level.shape, size = product(shape);
        const made = (one.made ??= new TYPED[dtype](size * item.per)), valid = (one.valid ??= new Uint8Array(size));
        valid.fill(0);
        // A band of coarse rows of a plane a step: about 2^17 fine cells added in each.
        const factor = one.level.factor, band = Math.max(1, Math.floor(131072 / (shape[2] * factor ** 3)));
        for (let z = 0; z < shape[0]; z += 1) {
          for (let y = 0; y < shape[1]; y += band) {
            levelPlanes(values, keep, item.cells, item.per, factor, item.grid.values_at, made, valid, z, z + 1, y, Math.min(shape[1], y + band));
            await pacer.step(Math.min(band, shape[1] - y) * shape[2] * factor ** 3, "a band of a level made");
          }
        }
        const levelPlane = shape[1] * shape[2];
        for (let n0 = 0; n0 < size && own.flag < 0; n0 += levelPlane) {
          for (let n = n0; n < Math.min(size, n0 + levelPlane); n += 1) if (valid[n] !== flags[n]) {
            own.flag = row * size + n;
            break;
          }
          await pacer.step(levelPlane, "a plane of a level's flags");
        }
        if (own.flag >= 0) {
          rowSound = false;
          continue;
        }
        for (let n0 = 0; n0 < size && own.wrong < 0; n0 += levelPlane) {
          search: for (let n = n0; n < Math.min(size, n0 + levelPlane); n += 1) {
            if (!valid[n]) continue;
            for (let m = 0; m < item.per; m += 1) if (stored[n * item.per + m] !== made[n * item.per + m]) {
              own.wrong = row * size + n;
              break search;
            }
          }
          await pacer.step(levelPlane, "a plane of a level's values");
        }
        if (own.wrong >= 0) rowSound = false;
        else if (!(await one.ranges.add(row, stored, flags, item.per, pacer))) rowSound = false;
      }
      if (facts.outside) rowSound = false;
    }
    state.facts[row] = facts;
    if (state.gated) {
      if (rowSound) held(item.field, item.segment, row);
      else failed(item.field, item.segment, row);
    }
    const free = [], stay = [], keep = kept();
    for (const name of needs(state, row)) {
      const count = left.get(name) - 1;
      left.set(name, count);
      if (count === 0) (keep.has(name) ? stay : free).push(name);
    }
    if (free.length || stay.length) done(free, stay);
    // A step once a row is done, so that a page may draw it, and ask for other rows first, before the next is chosen.
    await pacer.step(0, "a row held");
  };
  return {
    /** The rows `first()` names now and still to read, each read and held (or failed) at once; nothing where it names none. */
    async first() {
      if (begun || !(first() ?? []).some((want) => Array.isArray(want?.rows) && want.rows.length)) return;
      early ??= [];
      await (ready ??= setUp());
      for (let pick = wanted()[0]; pick; pick = wanted()[0]) {
        taken[pick[0]][pick[1]] = 1;
        await readRow(states[pick[0]], pick[1]);
      }
    },
    /** The rest: what first() kept, said; then every row not read yet, as verifyGrids reads them; then what they say. */
    async all() {
      begun = true;
      await (ready ??= setUp());
      const kept = early ?? [];
      early = null;
      for (const [problem, name] of kept) speak(problem, name);
      await rest();
    },
  };

  async function rest() {
  // Every row of every entry, once: those `first()` names as soon as they are named, then the rest in order.
  let at = 0, row = 0;
  for (;;) {
    let pick = wanted()[0] ?? null;
    if (!pick) {
      while (at < states.length && (row >= states[at].rows || taken[at][row])) {
        if (row >= states[at].rows) [at, row] = [at + 1, 0];
        else row += 1;
      }
      if (at >= states.length) break;
      pick = [at, row];
    }
    taken[pick[0]][pick[1]] = 1;
    await readRow(states[pick[0]], pick[1]);
  }
  // What reading each entry's arrays through says (its arrays' time bounds and its mask's values), in the order of the
  // run's tracks, from each row's facts in the order of its rows: the first row of an array that holds a value not finite
  // says it, and one that cannot be read stops it (said where it was read).
  const ofTrack = new Map(states.map((state) => [`${state.item.track}\n${state.item.segment}`, state]));
  const through = new Map();
  for (const [name, found] of read.tracks) {
    if (found.track.kind !== "field") continue;
    for (const [segment, entry] of found.entries) {
      const state = ofTrack.get(`${name}\n${segment}`);
      if (!entry || !state) continue;
      const got = {};
      for (const one of state.roles) {
        let ok = one.sound, over = false;
        for (let r = 0; ok && r < one.rows; r += 1) {
          const fact = state.facts[r]?.[one.role];
          if (fact?.problem) run.note(fact.problem);
          if (!fact?.ok) ok = false;
          else over ||= fact.over;
        }
        got[one.role] = { ok, over: ok && over };
        if (ok && state.times) timeBounds(one.id, state.times);
      }
      if (got.validity?.ok && got.validity.over) note("mask.values", `${file}: the mask ${JSON.stringify(entry.arrays.validity)} of the track ${JSON.stringify(name)} holds a value other than 0 and 1.`, `tracks.${name}`);
      through.set(state, got);
    }
  }
  // What the rest says of each entry, in the order of the grid's entries, from each row's facts in the order of its rows.
  for (const state of states) {
    const { item, entry, times } = state, got = through.get(state);
    if (!got || !state.gated) continue;
    if (!got.value?.ok || (entry.arrays.validity && (!got.validity?.ok || got.validity.over))) continue;
    let readAll = true, outside = null;
    const levels = state.levels.map((of) => ({ of, value: of.value, mask: of.mask, problem: null, over: false, flag: -1, wrongValue: -1 }));
    for (let r = 0; r < state.rows; r += 1) {
      const facts = state.facts[r];
      if (!facts?.levels) {
        readAll = false;
        break;
      }
      if (outside === null && facts.outside) outside = facts.outside;
      for (const [i, one] of levels.entries()) {
        const own = facts.levels[i];
        if (one.value && !one.problem) {
          if (own.problem) one.problem = own.problem;
          if (own.unread) one.value = false;
        }
        if (one.mask) {
          if (own.maskUnread) one.mask = false;
          else if (!one.over && own.over) one.over = true;
        }
        if (!(one.value && one.mask) || one.problem || one.over || one.flag >= 0) continue;
        if (own.flag >= 0) {
          one.flag = own.flag;
          continue;
        }
        if (one.wrongValue < 0 && own.wrong >= 0) one.wrongValue = own.wrong;
      }
    }
    if (!readAll) continue;
    for (const [k, words] of state.zero.wrong()) note("chunk.range", `${store.file}: chunk ${k} of ${JSON.stringify(item.arrays.value)} ${words}.`, `arrays.${item.arrays.value}.chunks[${k}]`, store.file);
    if (outside) note("lifetime.sample", `${file}: the track ${JSON.stringify(item.track)} gives ${JSON.stringify(state.medium)} an unmasked sample at ${outside.time}${outside.before ? " (a left-limit sample, the state just before that time)" : ""}, outside its lifetime [${state.life.birth_s}, ${state.life.death_s}): there is no state outside a life.`, `${item.at}.arrays.${entry.arrays.validity ? "validity" : "value"}.${state.medium}`);
    // Each level's values, held against level 0 (level_values), said in its turn.
    for (const one of levels) {
      const level = one.of.level;
      if (one.value && one.problem) run.note(one.problem);
      const stored = one.value && !one.problem, flags = one.mask;
      if (stored) timeBounds(level.value, times);
      if (flags) timeBounds(level.validity, times);
      if (!stored || !flags) continue;
      if (one.over) {
        note("mask.values", `${file}: the mask ${JSON.stringify(level.validity)} of the field track ${JSON.stringify(item.track)} holds a value other than 0 and 1.`, `${level.at}.validity`);
        continue;
      }
      const wrong = one.flag >= 0 ? one.flag : one.wrongValue;
      if (wrong >= 0) {
        note("field.level", `${file}: the field track ${JSON.stringify(item.track)} holds at value ${wrong} of its level of factor ${level.factor} in ${JSON.stringify(item.segment)} what its level 0 does not make (a cell's mean over its fine cells, given where all are read; a node's own value).`, level.at);
        continue;
      }
      for (const [k, words] of one.of.ranges.wrong()) note("chunk.range", `${store.file}: chunk ${k} of ${JSON.stringify(level.value)} ${words}.`, `arrays.${level.value}.chunks[${k}]`, store.file);
    }
  }
  }
}

/** The bytes of one row of an array of a grid, for the measurements. */
export const rowBytesOf = (d) => DTYPES[d.dtype] * product(d.shape.slice(1));
export { gridCells };
