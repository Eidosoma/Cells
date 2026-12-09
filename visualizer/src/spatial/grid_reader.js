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

/**
 * Which values of an entry are read, over [rows, cells]: where its mask and the grid's present mask are both 1. Null where
 * both are absent: every value is read (read_keep).
 */
function readKeep(mask, present, rows, count) {
  if (!mask && !present) return null;
  const keep = new Uint8Array(rows * count);
  for (let r = 0; r < rows; r += 1) for (let c = 0; c < count; c += 1) keep[r * count + c] = (mask ? mask[r * count + c] : 1) && (present ? present[c] : 1) ? 1 : 0;
  return keep;
}

/** The least and most of the values read in rows [r0, r1) and a box of z, y and x, as the tools' validator finds them (grid_least_most). */
function leastMost(values, keep, cells, per, r0, r1, box) {
  const [nz, ny, nx] = cells, [[z0, z1], [y0, y1], [x0, x1]] = box;
  let low = null, high = null;
  for (let row = r0; row < r1; row += 1) {
    for (let z = z0; z < z1; z += 1) {
      for (let y = y0; y < y1; y += 1) {
        const first = (row * nz + z) * ny * nx + y * nx;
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
  }
  return low === null ? null : [low, high];
}

/** Each chunk of a field's values, or of a level's, against the least and most it states (check_grid_range): [[k, words], ...]. */
export function gridRangesWrong(d, values, keep, cells, per) {
  const out = [];
  for (const [k, chunk] of d.chunks.entries()) {
    const given = NAMES.range_keys.some((name) => Object.hasOwn(chunk, name)), stated = NAMES.range_keys.every((name) => typeof chunk[name] === "number" && Number.isFinite(chunk[name])) ? NAMES.range_keys.map((name) => chunk[name]) : null;
    if (given && !stated) continue;
    let box = cells.map((n) => [0, n]);
    if (Array.isArray(d.bricks)) box = chunk.brick.map((b, a) => [b * d.bricks[a], Math.min(cells[a], (b + 1) * d.bricks[a])]);
    const found = leastMost(values, keep, cells, per, chunk.row_start, chunk.row_start + chunk.row_count, box);
    if (found === null ? stated === null : stated !== null && found[0] === stated[0] && found[1] === stated[1]) continue;
    out.push([k, found === null ? "gives a least and a most, and no value of its cells is read: it gives neither" : `${stated ? `gives ${stated[0]} to ${stated[1]}` : "gives none"}, and its values read run from ${found[0]} to ${found[1]}`]);
  }
  return out;
}

/**
 * A level of `factor` made from level 0 as the packager makes it (level_expected): { values, valid }, each over [row, z,
 * y, x(, per)] of the level's shape. Of cells, a coarse cell's value is the mean of its fine cells, given only where every
 * one of them is read: their numbers added in a 64-bit sum in C order (z, then y, then x), one member at a time, divided
 * by their count, and rounded once to the dtype; a coarse cell at the grid's high edge holds only the fine cells that
 * remain. Of nodes, the fine node at `factor` times its place.
 */
export function levelMade(values, keep, cells, per, rows, factor, at, dtype) {
  const [nz, ny, nx] = cells, [cz, cy, cx] = levelShape(cells, factor);
  const out = new TYPED[dtype](rows * cz * cy * cx * per), valid = new Uint8Array(rows * cz * cy * cx);
  let n = 0;
  for (let row = 0; row < rows; row += 1) {
    const base = row * nz * ny * nx;
    for (let z = 0; z < cz; z += 1) {
      for (let y = 0; y < cy; y += 1) {
        for (let x = 0; x < cx; x += 1, n += 1) {
          if (at === "node") {
            const fine = base + ((z * factor) * ny + y * factor) * nx + x * factor;
            if (keep && !keep[fine]) continue;
            valid[n] = 1;
            for (let m = 0; m < per; m += 1) out[n * per + m] = values[fine * per + m];
            continue;
          }
          const spots = [];
          for (let fz = z * factor; fz < Math.min((z + 1) * factor, nz); fz += 1) for (let fy = y * factor; fy < Math.min((y + 1) * factor, ny); fy += 1) for (let fx = x * factor; fx < Math.min((x + 1) * factor, nx); fx += 1) spots.push(base + (fz * ny + fy) * nx + fx);
          if (keep && !spots.every((s) => keep[s])) continue;
          valid[n] = 1;
          for (let m = 0; m < per; m += 1) {
            let total = 0;
            for (const s of spots) total += values[s * per + m];
            out[n * per + m] = total / spots.length;
          }
        }
      }
    }
  }
  return { values: out, valid };
}

/**
 * What the whole check holds of a run's fields given on a grid once their arrays are read, in the order the tools'
 * validator holds it (check_on_fields): each grid's present mask holding only 0 and 1 (field.grid); each field track's
 * entry: its arrays' time bounds and its mask's values (as any track's); then, where its present mask and its rows can be
 * read, each chunk's least and most (chunk.range), its samples against its medium's life (lifetime.sample), and each
 * level's time bounds, mask, values (field.level) and least and most. `touch(id)` gives an array's chunks' values, or null
 * where one cannot be read (said). `timesOf(stream, segment)` gives a segment's times, or undefined.
 */
export function verifyGrids(run, touch, timesOf) {
  const read = run.read, grids = read?.grids, store = run.store, file = run.entry.view;
  if (!grids) return;
  const note = (code, says, at, where = file) => run.note(new ReplayProblem(code, says, where, at));
  // An array whose chunks are not all located (said where it is declared) is not read, as the tools' validator reads it
  // not (Index.read).
  const whole = (id) => {
    if (!run.index?.sound?.has(id)) return null;
    const parts = touch(id);
    if (!parts) return null;
    const d = store.descriptor(id);
    if (Array.isArray(d.bricks)) return unbricked(brickedShape(d.axes, d.shape), d.bricks, d.chunks, parts, TYPED[d.dtype]);
    if (parts.length === 1) return parts[0];
    const out = new TYPED[d.dtype](parts.reduce((sum, part) => sum + part.length, 0));
    let n = 0;
    for (const part of parts) out.set(part, (n += part.length) - part.length);
    return out;
  };
  const timeBounds = (id, times) => {
    for (const [k, chunk] of store.descriptor(id).chunks.entries()) {
      for (const [name, theirs] of [["time_min_s", times[chunk.row_start]], ["time_max_s", times[chunk.row_start + chunk.row_count - 1]]]) {
        if (!sameTime(chunk[name], theirs)) note("chunk.time", `${store.file}: chunk ${k} of ${JSON.stringify(id)} gives ${name} as ${JSON.stringify(chunk[name])}, and its row's time is ${theirs}.`, `arrays.${id}.chunks[${k}].${name}`, store.file);
      }
    }
  };
  const presents = new Map();
  for (const [key, present] of grids.presents) {
    if (!present.key) presents.set(key, { ok: true, values: null });
    else if (!present.form) presents.set(key, { ok: false });
    else {
      const values = whole(present.key);
      const ok = values !== null && !values.some((value) => value > 1);
      if (values !== null && !ok) note("field.grid", `${file}: the present mask of the epoch ${JSON.stringify(key.split("\n")[1])} of the field ${JSON.stringify(key.split("\n")[0])}, the array ${JSON.stringify(present.key)}, holds a value other than 0 and 1.`, `fields.${key.split("\n")[0]}`);
      presents.set(key, { ok, values: ok ? values : null });
    }
  }
  // Each field track's sound entries (as RunView.verify reads every track's): its arrays' time bounds and its mask's values,
  // read only where checkOnFields held the entry against its grid (D490: no row of an entry is read until its counts are
  // held against its epoch), as the tools' validator reads them (held_entry_rows).
  const held = new Set(grids.entries.map((item) => `${item.track}\n${item.segment}`));
  const readable = new Map();
  for (const [name, found] of read.tracks) {
    if (found.track.kind !== "field") continue;
    for (const [segment, entry] of found.entries) {
      if (!entry || !held.has(`${name}\n${segment}`)) continue;
      const times = timesOf(found.track.stream_id, segment), got = {};
      for (const [role, id] of Object.entries(entry.arrays)) {
        got[role] = whole(id);
        if (got[role] && times) timeBounds(id, times);
      }
      if (got.validity && got.validity.some((value) => value > 1)) note("mask.values", `${file}: the mask ${JSON.stringify(entry.arrays.validity)} of the track ${JSON.stringify(name)} holds a value other than 0 and 1.`, `tracks.${name}`);
      readable.set(`${name}\n${segment}`, { got, times, entry });
    }
  }
  for (const item of grids.entries) {
    const found = readable.get(`${item.track}\n${item.segment}`), present = presents.get(`${item.field}\n${item.epoch}`);
    if (!found || !present?.ok || !item.sound || !found.times) continue;
    const { got, times, entry } = found, values = got.value, mask = got.validity ?? null;
    if (!values || (entry.arrays.validity && (!mask || mask.some((value) => value > 1)))) continue;
    const count = product(item.cells), rows = store.descriptor(item.arrays.value).shape[0], keep = readKeep(mask, present.values, rows, count);
    for (const [k, said] of gridRangesWrong(store.descriptor(item.arrays.value), values, keep, item.cells, item.per)) note("chunk.range", `${store.file}: chunk ${k} of ${JSON.stringify(item.arrays.value)} ${said}.`, `arrays.${item.arrays.value}.chunks[${k}]`, store.file);
    // The medium is sampled in a row where any value of it is read: its life (as check_lives holds a track's samples).
    const medium = run.read.tracks.get(item.track).track.entity_ids[0], life = run.read.lives.get(medium);
    if (life) {
      const segment = run.streams.get(run.read.tracks.get(item.track).track.stream_id)?.segments.find((one) => one.id === item.segment);
      const leftLimit = segment ? segment.leftLimit : false;
      for (let row = 0; row < rows; row += 1) {
        if (keep && !keep.subarray(row * count, (row + 1) * count).some(Boolean)) continue;
        const before = leftLimit && row === rows - 1, time = times[row], { birth_s: birth, death_s: death } = life;
        const inside = before ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death);
        if (inside) continue;
        note("lifetime.sample", `${file}: the track ${JSON.stringify(item.track)} gives ${JSON.stringify(medium)} an unmasked sample at ${time}${before ? " (a left-limit sample, the state just before that time)" : ""}, outside its lifetime [${life.birth_s}, ${life.death_s}): there is no state outside a life.`, `${item.at}.arrays.${entry.arrays.validity ? "validity" : "value"}.${medium}`);
        break;
      }
    }
    // Each level's values, held against level 0 (level_values).
    const dtype = store.descriptor(item.arrays.value).dtype;
    for (const level of item.levels) {
      const stored = whole(level.value), flags = whole(level.validity);
      for (const [id, values_] of [[level.value, stored], [level.validity, flags]]) if (values_) timeBounds(id, times);
      if (!stored || !flags) continue;
      if (flags.some((value) => value > 1)) {
        note("mask.values", `${file}: the mask ${JSON.stringify(level.validity)} of the field track ${JSON.stringify(item.track)} holds a value other than 0 and 1.`, `${level.at}.validity`);
        continue;
      }
      const made = levelMade(values, keep, item.cells, item.per, rows, level.factor, item.grid.values_at, dtype);
      let wrong = made.valid.findIndex((flag, n) => flag !== flags[n]);
      if (wrong < 0) wrong = made.valid.findIndex((flag, n) => flag && Array.from({ length: item.per }, (_, m) => stored[n * item.per + m] !== made.values[n * item.per + m]).some(Boolean));
      if (wrong >= 0) {
        note("field.level", `${file}: the field track ${JSON.stringify(item.track)} holds at value ${wrong} of its level of factor ${level.factor} in ${JSON.stringify(item.segment)} what its level 0 does not make (a cell's mean over its fine cells, given where all are read; a node's own value).`, level.at);
        continue;
      }
      for (const [k, said] of gridRangesWrong(store.descriptor(level.value), stored, flags, level.shape, item.per)) note("chunk.range", `${store.file}: chunk ${k} of ${JSON.stringify(level.value)} ${said}.`, `arrays.${level.value}.chunks[${k}]`, store.file);
    }
  }
}

/** The bytes of one row of an array of a grid, for the measurements. */
export const rowBytesOf = (d) => DTYPES[d.dtype] * product(d.shape.slice(1));
export { gridCells };
