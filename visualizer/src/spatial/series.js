// A track of one number read whole, for the charts: every saved sample of one entity of one track of one run, as
// arrays of 64-bit numbers, and the array kernels that work on them (docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md,
// section 8).
//
//   const kept = new Series();                       // the series read so far, each once
//   const one = await kept.read(run, "track-id", 0); // { t, v, ok, segs, limits, held, n, note }
//   trace(one, { from, to, columns, ... })           // what a chart draws of it: its samples joined, or, where they
//                                                    // outnumber the pixel columns, each column's least and greatest;
//                                                    // of a series kept at its samples only, each sample as a mark
//   rateOf(one)                                      // the difference between saved samples that follow one another
//   changeRows(one)                                  // the rows whose value is not the row's before
//   matchesOf(a, b)                                  // the rows of two series saved at one time
//
// What is read is what the reader's own rules give (src/spatial/package.js): a resource is held to its digest and a
// chunk to its checks as it is first read; a masked sample is no value; a category is a number its quantity names; and
// there is no value of an entity outside its lifetime. Nothing here draws, and nothing here makes up a value between
// two saved samples: a rate is a difference of two saved samples, and says so.
//
// A series is copied out of the run's store as each chunk is read, in the same turn of the event loop, so that the
// store may let go of the chunk while the picture plays (src/spatial/arrays.js: its budget). A series held costs 9
// bytes a sample (its value and its mask), and its times 8 more, once for every track that shares its stream.

import { ReplayProblem, memberNumber, memberParts } from "./contract.js";

const TURN = 2 * Math.PI;

/** The numbers of one place (an entity) of every row of an array, copied into `out` from `at` on. */
async function copyColumn(store, id, place, out, at) {
  const descriptor = store.descriptor(id), chunks = descriptor.chunks, width = descriptor.shape.slice(1).reduce((product, size) => product * size, 1);
  for (const [k, chunk] of chunks.entries()) {
    // The chunk is copied in the turn its resource is found read: a seek of the picture may evict it right after.
    let view = store.chunk(id, k);
    for (let tries = 0; !view && tries < 4; tries += 1) {
      await store.read(chunk.resource);
      view = store.chunk(id, k);
    }
    if (!view) throw new ReplayProblem("resource.held", `${store.file}: the array ${JSON.stringify(id)} could not be held long enough to be read whole.`, store.file, `arrays.${id}`);
    const start = at + chunk.row_start;
    if (width === 1) out.set(view, start);
    else for (let row = 0; row < chunk.row_count; row += 1) out[start + row] = view[row * width + place];
  }
}

/** The series of tracks read whole: each entity of each track of each run read once, and let go with the arms (`clear`). */
export class Series {
  constructor() {
    this.cache = new Map(); // "<run>\n<track>\n<entity>" -> a promise of a series
    this.times = new Map(); // "<run>\n<stream>\n<segments>" -> a promise of the times of those segments, shared
  }

  clear() {
    this.cache.clear();
    this.times.clear();
  }

  /**
   * One entity of one track of one run read whole (the entity by its place in the track's list, the first unless said,
   * or by its id). Resolves to a series, never rejects: what could not be read is said in its `note`, and it then has
   * no sample.
   */
  read(run, trackId, entity = 0, member = null) {
    const key = this.keyOf(run, trackId, entity, member);
    if (!this.cache.has(key)) {
      this.cache.set(
        key,
        this.whole(run, trackId, entity, member).catch((error) => {
          if (error?.name === "AbortError") this.cache.delete(key); // cut short: read again when asked
          return emptySeries(run, trackId, entity, String(error?.says || error?.message || error));
        })
      );
    }
    return this.cache.get(key);
  }

  /** What a reading is kept under: the run, the track, and the entity's place in the track's list, however the entity was named. */
  keyOf(run, trackId, entity, member = null) {
    // A member of a population (revision 2.0, step 6) is kept under its id: its place differs from one epoch to the next.
    const place = typeof entity === "string" ? (run.tracks.get(trackId)?.entities?.indexOf(entity) ?? -1) : entity;
    return `${run.id}\n${trackId}\n${place >= 0 ? place : entity}${member === null ? "" : `\n${member}`}`;
  }

  /** Whether a track's first entity has been read, or is being read, in each of some runs that have the track: charting it again fetches nothing. */
  has(runs, trackId, member = null) {
    return runs.every((run) => !run.tracks.has(trackId) || this.cache.has(this.keyOf(run, trackId, 0, member)));
  }

  /** The times of a stream's segments, one after another: read once for every track that has those segments. */
  timesOf(run, segments) {
    const key = `${run.id}\n${segments[0]?.stream}\n${segments.map((segment) => segment.id).join(",")}`;
    if (!this.times.has(key)) {
      const read = (async () => {
        const out = new Float64Array(segments.reduce((sum, segment) => sum + segment.rows, 0));
        let at = 0;
        for (const segment of segments) {
          await copyColumn(run.store, segment.timeId, 0, out, at);
          at += segment.rows;
        }
        return out;
      })();
      read.catch(() => this.times.delete(key));
      this.times.set(key, read);
    }
    return this.times.get(key);
  }

  async whole(run, trackId, entity, member = null) {
    const track = run.tracks.get(trackId), store = run.store;
    if (!track || !store) return emptySeries(run, trackId, entity, "This run did not save it.");
    // A quantity that lists members (quantity_members@1) has one number for each member of each part: one member's is a
    // series as any other, read at the member's place among the part's numbers. With no member named it has none.
    const members = track.kind === "quantity" && !track.onPoints && track.members ? track.members : null, each = members ? members.length : 1;
    const which = members ? members.findIndex((item) => item.member_id === member) : 0;
    if (members && member === null) return emptySeries(run, trackId, entity, `It has ${members.length} members (${members.map((item) => item.label).join(", ")}): one of them is charted, named by its id.`);
    if (members && which < 0) return emptySeries(run, trackId, entity, `This run's quantity lists no member ${JSON.stringify(member)}.`);
    if (!members && member !== null) return emptySeries(run, trackId, entity, "It lists no members: it is charted whole.");
    // What lies on a surface's faces or vertices has no number for a part, whatever its arrays' shape.
    if (track.onPoints || (track.axis ?? "entity") !== "entity" || !(Object.keys(track.layout ?? {}).length === 1 && track.layout.value === each)) return emptySeries(run, trackId, entity, "Not one number for each part: it is not charted.");
    // A track of a population (revision 2.0, step 6: the views' ask): a member's series, by its id, read at its row of each
    // entry's epoch's table, and masked where it is in none or not alive.
    const parts = track.population && typeof entity === "string" ? memberParts(entity) : null;
    const number = parts && parts[0] === track.population.id ? memberNumber(parts[1]) : null;
    if (track.population && number === null) return emptySeries(run, trackId, entity, `The track is of the population ${JSON.stringify(track.population.id)}: one member is charted, named by its id.`);
    const place = track.population ? -1 : typeof entity === "string" ? track.entities.indexOf(entity) : entity;
    if (!track.population && !(Number.isInteger(place) && place >= 0 && place < track.entities.length)) return emptySeries(run, trackId, entity, `The track records no part ${JSON.stringify(entity)}.`);
    const rows = track.population ? new Map((await run.memberRows(entity, trackId)).map((item) => [item.segment, item.row])) : null;
    const segments = (run.streams.get(track.stream)?.segments ?? []).filter((segment) => track.entries.get(segment.id));
    const n = segments.reduce((sum, segment) => sum + segment.rows, 0);
    const masked = segments.some((segment) => track.entries.get(segment.id).arrays.validity);
    const t = segments.length ? await this.timesOf(run, segments) : new Float64Array(0);
    const v = new Float64Array(n);
    let ok = masked ? new Uint8Array(n).fill(1) : null;
    const segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length), policies = [];
    let at = 0;
    for (const [g, segment] of segments.entries()) {
      const entry = track.entries.get(segment.id);
      segs[g] = at;
      limits[g] = segment.leftLimit ? 1 : 0;
      policies.push(entry.policy.value);
      const here = rows ? rows.get(segment.id) ?? -1 : place;
      if (here >= 0) {
        await copyColumn(store, entry.arrays.value, here * each + which, v, at);
        if (entry.arrays.validity) await copyColumn(store, entry.arrays.validity, here, ok, at);
      } else (ok ??= new Uint8Array(n).fill(1)).fill(0, at, at + segment.rows);
      at += segment.rows;
    }
    segs[segments.length] = n;
    const entityId = rows ? entity : track.entities[place];
    // No value of an entity outside its lifetime, whatever the arrays hold (specification, section 6.2). A segment's
    // left-limit sample is the state just before its time, and is judged on that side. A member's, from its tables.
    const life = rows ? await run.lifeOf(entity) : run.read?.lives?.get(entityId);
    if (rows && life && (life.birth_s !== null || life.death_s !== null)) {
      ok ??= new Uint8Array(n).fill(1);
      for (let g = 0; g < segments.length; g += 1) {
        for (let row = segs[g]; row < segs[g + 1]; row += 1) {
          const before = limits[g] && row === segs[g + 1] - 1, time = t[row], { birth_s: birth, death_s: death } = life;
          if (!(before ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death))) ok[row] = 0;
        }
      }
    }
    if (!rows && (!life || life.birth_s !== null || life.death_s !== null)) {
      ok ??= new Uint8Array(n).fill(1);
      for (let g = 0; g < segments.length; g += 1) for (let row = segs[g]; row < segs[g + 1]; row += 1) if (!run.lives(entityId, t[row], limits[g] && row === segs[g + 1] - 1 ? "before" : "at")) ok[row] = 0;
    }
    // A category is a number its quantity names, where it is not masked: the reader's own rule, held here too.
    if (track.categories) {
      for (let row = 0; row < n; row += 1) {
        if ((ok && !ok[row]) || Object.hasOwn(track.categories, String(v[row]))) continue;
        throw new ReplayProblem("quantity.category", `${run.entry.view}: the categorical track ${JSON.stringify(trackId)} stores ${v[row]}, which its categories (${Object.keys(track.categories).join(", ")}) do not name.`, run.entry.view, `tracks.${trackId}`);
      }
    }
    return { runId: run.id, trackId, entity: entityId, member: members ? member : null, place, n, t, v, ok, segs, limits, policies, held: policies.length > 0 && policies.every((policy) => policy === "hold"), sampleOnly: policies.includes("sample_only"), note: null };
  }
}

/** A series with no sample, and why. */
export function emptySeries(run, trackId, entity, note) {
  return { runId: run.id, trackId, entity: typeof entity === "string" ? entity : (run.tracks.get(trackId)?.entities?.[entity] ?? null), place: -1, n: 0, t: new Float64Array(0), v: new Float64Array(0), ok: null, segs: new Int32Array([0]), limits: new Uint8Array(0), policies: [], held: false, sampleOnly: false, note };
}

/** The first row whose time is not before `time`. */
export function lowerBound(t, time, low = 0, high = t.length) {
  while (low < high) {
    const middle = (low + high) >> 1;
    if (t[middle] < time) low = middle + 1;
    else high = middle;
  }
  return low;
}

/** The least and the greatest value of a series' samples that are not missing: { low, high, count }. */
export function extentOf(series) {
  const { v, ok, n } = series;
  let low = Infinity, high = -Infinity, count = 0;
  for (let row = 0; row < n; row += 1) {
    if (ok && !ok[row]) continue;
    const value = v[row];
    if (value < low) low = value;
    if (value > high) high = value;
    count += 1;
  }
  return { low, high, count };
}

/** Polylines as they are drawn, grown as they are written: each a flat list of x, y. */
class Pen {
  constructor() {
    this.lines = [];
    this.now = null;
    this.size = 0;
  }

  move(x, y) {
    this.end();
    this.now = new Float64Array(64);
    this.size = 0;
    this.line(x, y);
  }

  line(x, y) {
    if (!this.now) return this.move(x, y);
    if (this.size + 2 > this.now.length) {
      const grown = new Float64Array(this.now.length * 2);
      grown.set(this.now);
      this.now = grown;
    }
    this.now[this.size] = x;
    this.now[this.size + 1] = y;
    this.size += 2;
  }

  end() {
    if (this.now && this.size) this.lines.push(this.now.slice(0, this.size));
    this.now = null;
  }
}

/**
 * The kernel of a long series: one pass over the rows [first, end) that keeps, for each pixel column, the first, the
 * least, the greatest and the last of the values in it, each already on the chart's scale (y = yAt + yPer * value: the
 * least y and the greatest y, whichever way the scale runs). `seen` is 0 for a column with no sample, 1 for one whose
 * first sample follows the sample before it unbroken, and 2 where a missing sample or a boundary between segments lies
 * between them (`broken` says whether that holds before the first row; the same is given back for after the last).
 * `perColumn` is the columns a second of time. It is the cost of charting a long series, so it is written with nothing
 * in its loop but arithmetic on arrays.
 */
function columnsOf(series, first, end, { from, shift, perColumn, columns, yAt, yPer, broken }) {
  const { t, v, ok, segs } = series, segments = segs.length - 1, most = columns - 1;
  const firstY = new Float64Array(columns), low = new Float64Array(columns), high = new Float64Array(columns), lastY = new Float64Array(columns), seen = new Uint8Array(columns);
  let g = 1;
  while (g < segments && segs[g] < first) g += 1;
  let next = g < segments ? segs[g] : -1, gap = broken;
  for (let row = first; row < end; row += 1) {
    if (row === next) {
      if (row > 0) gap = true;
      g += 1;
      next = g < segments ? segs[g] : -1;
    }
    if (ok !== null && ok[row] !== 1) {
      gap = true;
      continue;
    }
    let column = Math.floor((t[row] + shift - from) * perColumn);
    if (column < 0) column = 0;
    else if (column > most) column = most;
    const y = yAt + yPer * v[row];
    if (seen[column] === 0) {
      seen[column] = gap ? 2 : 1;
      firstY[column] = low[column] = high[column] = y;
    } else if (y < low[column]) low[column] = y;
    else if (y > high[column]) high[column] = y;
    lastY[column] = y;
    gap = false;
  }
  return { first: firstY, low, high, last: lastY, seen, broken: gap };
}

/**
 * What a chart draws of a series over a stretch of time, in pixels:
 * { lines, dots, dense, sampled, partly, samples, columns }.
 *
 *   x = (time + shift - from) * width / (to - from)          `shift` puts a run's own time on the chart's (a lineup)
 *   y = yAt + yPer * value                                    the chart's own scale
 *
 * Where the saved samples in the stretch are no more than the pixel columns, each is drawn where it is: joined to the
 * next by a straight line, or, for a held value (`series.held`), by a step, which is what a held value is. Where they
 * outnumber the columns (`dense`), each column draws one upright line from the least to the greatest saved value in
 * it, entered at its first and left at its last, so that no extreme is lost; nothing else is drawn of the column. A
 * missing sample and a boundary between two segments break the line, and a sample with a break on both its sides is a
 * dot (`dots`, x and y of each). One sample beyond each end of the stretch is joined to, so that a line that leaves
 * the picture is drawn to its edge.
 *
 * A series kept at its saved samples only (`series.sampleOnly`: any of its segments says `sample_only`) has no value
 * between two samples, so a line between them would be made up. It is drawn as its samples and nothing else
 * (`sampled`): each saved sample in the stretch is a dot at its time, joined to none, in the stretch or beyond it.
 * Where the samples outnumber the columns, each column that holds samples is one upright mark from the least to the
 * greatest saved value in it (`lines`, two points each), or a dot where they are one value, and no column is joined
 * to the next. `partly` says that some segment of the series is not kept so: its samples are marks too, which draws
 * less than that segment declares and nothing it does not.
 */
export function trace(series, { from, to, width, shift = 0, yAt, yPer, held = series.held }) {
  const { t, v, ok, n, segs } = series, columns = Math.max(1, Math.floor(width));
  const pen = new Pen(), dots = [];
  const out = { lines: pen.lines, dots: null, dense: false, sampled: false, partly: false, samples: 0, columns };
  if (!n || !(to > from)) return (out.dots = new Float64Array(0)), out;
  const per = width / (to - from), xOf = (row) => (t[row] + shift - from) * per, yOf = (row) => yAt + yPer * v[row];
  const first = lowerBound(t, from - shift), last = lowerBound(t, to - shift, first); // rows [first, last) lie in [from, to)
  let end = last;
  while (end < n && t[end] + shift === to) end += 1; // the stretch's own end is in the picture
  if (series.sampleOnly) {
    // Kept at its saved samples only: its samples as marks, each where it is, and nothing joined.
    out.sampled = true;
    out.partly = series.policies.some((policy) => policy !== "sample_only");
    out.samples = end - first;
    if (out.samples <= columns) {
      for (let row = first; row < end; row += 1) if (!ok || ok[row] === 1) dots.push(xOf(row), yOf(row));
    } else {
      // More samples than columns: what each column holds (`columnsOf`), as one upright mark, or a dot of one value.
      out.dense = true;
      const wide = width / columns, found = columnsOf(series, first, end, { from, shift, perColumn: per / wide, columns, yAt, yPer, broken: true });
      for (let column = 0; column < columns; column += 1) {
        if (!found.seen[column]) continue;
        const x = (column + 0.5) * wide;
        if (found.low[column] === found.high[column]) dots.push(x, found.low[column]);
        else {
          pen.move(x, found.low[column]);
          pen.line(x, found.high[column]);
        }
      }
      pen.end();
    }
    out.lines = pen.lines;
    out.dots = Float64Array.from(dots);
    return out;
  }
  // Whether a row is the first of a segment after the first: a boundary breaks the line. Asked of rows in their order.
  const segments = segs.length - 1;
  let g = 1;
  const startOf = (row) => {
    while (g < segments && segs[g] < row) g += 1;
    return g < segments && segs[g] === row;
  };
  const good = (row) => !ok || ok[row] === 1;
  out.samples = end - first;
  // The sample before the stretch, where the line comes from it unbroken.
  let joined = false, alone = null; // whether the pen is down, and a sample put down with nothing joined to it yet
  const put = (x, y, broken) => {
    if (broken || !joined) {
      if (alone) dots.push(alone[0], alone[1]);
      pen.move(x, y);
      alone = [x, y];
    } else {
      // A held value goes across at the value it had, then up or down to the new one, where the new one is another.
      const before = pen.now[pen.size - 1];
      if (held) pen.line(x, before);
      if (!held || y !== before) pen.line(x, y);
      alone = null;
    }
    joined = true;
  };
  let broken = true;
  if (first > 0 && good(first - 1)) {
    put(xOf(first - 1), yOf(first - 1), true);
    broken = false;
  }
  if (out.samples <= columns) {
    for (let row = first; row < end; row += 1) {
      if (row > 0 && startOf(row)) broken = true;
      if (!good(row)) {
        // A held value holds up to the next sample of its segment, also where that sample is missing: then it ends there.
        if (held && joined && !broken) {
          pen.line(xOf(row), pen.now[pen.size - 1]);
          alone = null;
        }
        broken = true;
        joined = false;
        continue;
      }
      put(xOf(row), yOf(row), broken);
      broken = false;
    }
  } else {
    // Dense: one pass over the samples keeps each column's first, least, greatest and last value (`columnsOf`); then
    // each column that holds a sample is drawn, in order.
    out.dense = true;
    const wide = width / columns, found = columnsOf(series, first, end, { from, shift, perColumn: per / wide, columns, yAt, yPer, broken });
    for (let column = 0; column < columns; column += 1) {
      if (!found.seen[column]) continue;
      const x = (column + 0.5) * wide, firstY = found.first[column];
      put(x, firstY, found.seen[column] === 2);
      // Upright through the least and the greatest: points of their own, so that the pen's step (a held value) is not asked of them.
      if (found.low[column] !== firstY || found.high[column] !== firstY || found.last[column] !== firstY) {
        pen.line(x, found.low[column]);
        pen.line(x, found.high[column]);
        pen.line(x, found.last[column]);
        alone = null;
      }
    }
    broken = found.broken;
  }
  // The sample after the stretch, where the line goes on to it unbroken.
  if (end < n && good(end) && !(startOf(end) && end > 0) && !broken && joined) put(xOf(end), yOf(end), false);
  if (alone) dots.push(alone[0], alone[1]);
  pen.end();
  // A polyline of one point draws nothing: it is its dot, where it lies in the picture.
  out.lines = pen.lines.filter((line) => line.length > 2);
  out.dots = Float64Array.from(dots.filter((value, k) => (k % 2 ? dots[k - 1] : value) >= 0 && (k % 2 ? dots[k - 1] : value) <= width));
  return out;
}

/**
 * What a strip draws of a state over a stretch of time, in pixels: { spans, ticks, mixed, samples }.
 *
 * A held state keeps its value from the sample that sets it to the next sample of its segment, and to its segment's
 * last sample at most: `spans` holds each such stretch at least a pixel column wide as x, width and state, three
 * numbers each. A stretch narrower than a column is not lost: its column is a tick (`ticks`, the same three numbers),
 * in its own state where it is the only short one there, and with no state (NaN) where the column holds several:
 * `mixed` counts those columns. A state that is not held (kept at its samples only) is a tick at each sample. A
 * missing sample is no state, and nothing is drawn of it.
 */
export function strip(series, { from, to, width, shift = 0, held = series.held }) {
  const { t, v, ok, n, segs } = series, columns = Math.max(1, Math.floor(width)), wide = width / columns;
  const spans = [], state = new Float64Array(columns), flag = new Uint8Array(columns); // 0: no short stretch; 1: one state; 2: several
  const out = { spans: null, ticks: null, mixed: 0, samples: 0 };
  if (!n || !(to > from)) return (out.spans = new Float64Array(0)), (out.ticks = new Float64Array(0)), out;
  const per = width / (to - from), good = (row) => !ok || ok[row] === 1;
  const put = (start, end, value) => {
    const x0 = (start + shift - from) * per, x1 = (end + shift - from) * per;
    if (x1 < 0 || x0 > width) return;
    const left = Math.max(0, x0), right = Math.min(width, x1);
    if (right - left >= wide) return void spans.push(left, right - left, value);
    const column = Math.min(columns - 1, Math.floor(left / wide));
    if (flag[column] === 0) (flag[column] = 1), (state[column] = value);
    else if (state[column] !== value) flag[column] = 2;
  };
  for (let g = 0; g + 1 < segs.length; g += 1) {
    const first = segs[g], end = segs[g + 1];
    let start = -1;
    for (let row = first; row < end; row += 1) {
      const here = good(row);
      if (here && !held) put(t[row], t[row], v[row]); // kept at its samples only
      if (!held) continue;
      if (start >= 0 && (!here || v[row] !== v[start])) {
        put(t[start], t[row], v[start]);
        start = -1;
      }
      if (here && start < 0) start = row;
    }
    if (held && start >= 0) put(t[start], t[end - 1], v[start]);
  }
  const ticks = [];
  for (let column = 0; column < columns; column += 1) {
    if (!flag[column]) continue;
    ticks.push(column * wide, wide, flag[column] === 2 ? NaN : state[column]);
    if (flag[column] === 2) out.mixed += 1;
  }
  out.samples = lowerBound(t, to - shift) - lowerBound(t, from - shift);
  out.spans = Float64Array.from(spans);
  out.ticks = Float64Array.from(ticks);
  return out;
}

/**
 * The rate of a series, worked out from its saved samples and from nothing else: between two saved samples that
 * follow one another in one segment, neither of them missing, (the later value - the earlier) / (the later time - the
 * earlier), over `per` (2π for turns from an angle in radians). It is a series of its own, held from the earlier
 * sample to the later, with no value where either sample is missing or a boundary lies between them. `closes` marks
 * the rows that only close the last step of a stretch: they repeat the rate before them and are no difference of
 * their own. Of a series kept at its saved samples only (any of its segments says `sample_only`) there is no rate: it
 * has no value between two samples, so the series returned has no sample, and its `note` says why.
 */
export function rateOf(series, { per = 1 } = {}) {
  if (series.sampleOnly) return { ...series, n: 0, t: new Float64Array(0), v: new Float64Array(0), ok: null, closes: new Uint8Array(0), segs: new Int32Array([0]), limits: new Uint8Array(0), policies: [], held: false, note: "It is kept at its saved samples only: nothing is worked out between them.", rate: { per } };
  const { t, v, ok, n, segs } = series;
  const rate = new Float64Array(n), has = new Uint8Array(n), closes = new Uint8Array(n);
  const good = (row) => !ok || ok[row] === 1;
  for (let g = 0; g + 1 < segs.length; g += 1) {
    for (let row = segs[g]; row + 1 < segs[g + 1]; row += 1) {
      if (!good(row) || !good(row + 1) || !(t[row + 1] > t[row])) continue;
      rate[row] = (v[row + 1] - v[row]) / (t[row + 1] - t[row]) / per;
      has[row] = 1;
    }
    for (let row = segs[g] + 1; row < segs[g + 1]; row += 1) {
      if (has[row] || !has[row - 1] || closes[row - 1]) continue;
      rate[row] = rate[row - 1];
      has[row] = 1;
      closes[row] = 1;
    }
  }
  return { ...series, v: rate, ok: has, closes, held: true, sampleOnly: false, policies: series.policies.map(() => "hold"), rate: { per } };
}
export const TURNS = TURN;

/**
 * The rows of a series whose state is not the state of the row before: another value, a value where there was none,
 * or none where there was one. The first row is no change. Across a boundary the row before is the earlier segment's
 * last. Returns the rows, in order.
 */
export function changeRows(series) {
  const { v, ok, n } = series, rows = [];
  const good = (row) => !ok || ok[row] === 1;
  for (let row = 1; row < n; row += 1) {
    const now = good(row), before = good(row - 1);
    if (now !== before || (now && v[row] !== v[row - 1])) rows.push(row);
  }
  return Int32Array.from(rows);
}

/**
 * The rows of two series saved at one time, compared exactly, neither missing: { a, b } (rows of each, in order), with
 * how many samples of each are not missing (`ofA`, `ofB`). Where a time is saved twice in both (a left-limit sample and
 * the sample that follows it, at a cut), the two states are matched each to each; where it is saved twice in one only,
 * its later row, the state at that time, is the one matched.
 */
export function matchesOf(first, second) {
  const a = [], b = [];
  const good = (series, row) => !series.ok || series.ok[row] === 1;
  let i = 0, j = 0, ofA = 0, ofB = 0;
  for (let row = 0; row < first.n; row += 1) if (good(first, row)) ofA += 1;
  for (let row = 0; row < second.n; row += 1) if (good(second, row)) ofB += 1;
  while (i < first.n && j < second.n) {
    const ta = first.t[i], tb = second.t[j];
    if (ta < tb) i += 1;
    else if (tb < ta) j += 1;
    else {
      let iEnd = i + 1, jEnd = j + 1;
      while (iEnd < first.n && first.t[iEnd] === ta) iEnd += 1;
      while (jEnd < second.n && second.t[jEnd] === ta) jEnd += 1;
      const pairs = iEnd - i > 1 && jEnd - j > 1 ? [[i, j], [iEnd - 1, jEnd - 1]] : [[iEnd - 1, jEnd - 1]];
      for (const [ra, rb] of pairs) {
        if (!good(first, ra) || !good(second, rb)) continue;
        a.push(ra);
        b.push(rb);
      }
      i = iEnd;
      j = jEnd;
    }
  }
  return { a: Int32Array.from(a), b: Int32Array.from(b), ofA, ofB };
}
