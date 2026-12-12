// An exchange between bodies and a field (revision 2.0, step 6: docs/spatial_replay_v2/FIELDS.md, "An exchange between
// bodies and a field"), read: what moved between each body and each cell of a field's grid, over a stretch of time a
// visitor chooses, as typed arrays with no object made for a cell, a slot or a body; and the whole check's part of it,
// as the tools' validator holds it (check_on_exchanges).
//
// A row says what moved since the row saved before it in its segment; a segment's first row covers no time and is
// masked. A stretch (from, to] holds the rows saved after `from` and at or before `to`. A row whose mask is 0 says
// nothing of that body, whatever its slots hold; a slot not used gives the amount 0 and names a cell of the grid, any
// one, and adds nothing. Slots of one body that name one cell add, signed, as every row of the stretch does.

import { NAMES, ReplayProblem, TYPED, memberId, memberNumber, memberParts, sameTime } from "./contract.js";
import { rangesWrong } from "./check.js";

const EMPTY = 0xffffffff; // no cell has this number: a grid has fewer than 2**32 values
const unavailable = (why, reason, more = {}) => ({ status: "unavailable", why, reason, ...more });
/** { population, number } of a member's id written the one way; else null. */
const memberOf = (id) => {
  const parts = memberParts(id), number = parts ? memberNumber(parts[1]) : null;
  return number === null ? null : { population: parts[0], number };
};

/** Sums by a whole number from 0 below 2**32 - 1, in typed arrays (open addressing), with no object made for a key. */
export class TypedSums {
  constructor(expected = 16) {
    let size = 16;
    while (size < expected * 2) size *= 2;
    this.keys = new Uint32Array(size).fill(EMPTY);
    this.sums = new Float64Array(size);
    this.used = 0;
  }

  slot(key) {
    const mask = this.keys.length - 1;
    let at = (Math.imul(key, 0x9e3779b1) >>> 0) & mask;
    while (this.keys[at] !== EMPTY && this.keys[at] !== key) at = (at + 1) & mask;
    return at;
  }

  add(key, amount) {
    let at = this.slot(key);
    if (this.keys[at] === EMPTY) {
      if ((this.used + 1) * 2 > this.keys.length) {
        this.grow();
        at = this.slot(key);
      }
      this.keys[at] = key;
      this.used += 1;
    }
    this.sums[at] += amount;
  }

  grow() {
    const { keys, sums } = this;
    this.keys = new Uint32Array(keys.length * 2).fill(EMPTY);
    this.sums = new Float64Array(keys.length * 2);
    for (let n = 0; n < keys.length; n += 1) {
      if (keys[n] === EMPTY) continue;
      const at = this.slot(keys[n]);
      this.keys[at] = keys[n];
      this.sums[at] = sums[n];
    }
  }

  /** The keys in increasing order, and the sum of each: { keys: Uint32Array, sums: Float64Array }. */
  sorted() {
    const keys = new Uint32Array(this.used);
    let n = 0;
    for (const key of this.keys) if (key !== EMPTY) keys[n++] = key;
    keys.sort();
    const sums = new Float64Array(keys.length);
    for (let k = 0; k < keys.length; k += 1) sums[k] = this.sums[this.slot(keys[k])];
    return { keys, sums };
  }
}

/** The first place of a sorted array of times whose time is above `time` (`after`) or at or above it. */
function firstFrom(times, time, after) {
  let low = 0, high = times.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (after ? times[mid] > time : times[mid] >= time) high = mid;
    else low = mid + 1;
  }
  return low;
}

/**
 * The reader of one exchange: its entries, each held by both validators' checks (check.js, checkOnExchanges), by segment.
 * Every call reads only what is held in the run's store: what it needs is said by `needs` and read by `prepare`.
 */
export class ExchangeReader {
  constructor(run, track, entries) {
    this.run = run;
    this.track = track;
    this.entries = entries; // segment id -> the entry as checkOnExchanges holds it
    this.held = new Set(); // the resources this exchange asked to keep while it is shown
    this.soFar = new Map(); // the sums from the run's start kept as they go, by whose and which member (cellsSoFar)
    this.positive = track.amount.positive;
    this.unit = track.amount.unit;
  }

  /** A segment's times, read whole, or null with their resources put in `needs`. */
  timesOf(segment, needs) {
    const store = this.run.store, d = store.descriptor(segment.timeId), parts = [];
    for (const [k, chunk] of d.chunks.entries()) {
      if (!store.isRead(chunk.resource)) {
        needs?.add(chunk.resource);
        continue;
      }
      parts.push(store.chunk(segment.timeId, k));
    }
    if (parts.length !== d.chunks.length) return null;
    return parts.length === 1 ? parts[0] : Float64Array.from(parts.flatMap((part) => [...part]));
  }

  /**
   * The rows of each entry a stretch (from, to] holds: [{ entry, segment, first, last }] (rows first to last, both in), or
   * null while a segment's times are not read (put in `needs`).
   */
  rowsIn(from, to, needs) {
    const stream = this.run.streams.get(this.track.stream_id), out = [];
    let waiting = false;
    for (const segment of stream?.segments ?? []) {
      const entry = this.entries.get(segment.id);
      if (!entry || segment.end <= from || segment.start > to) continue;
      const times = this.timesOf(segment, needs);
      if (!times) {
        waiting = true;
        continue;
      }
      const first = firstFrom(times, from, true), last = firstFrom(times, to, true) - 1;
      if (first <= last) out.push({ entry, segment, first, last, times });
    }
    return waiting ? null : out;
  }

  /** The chunks of an array that hold rows first to last. */
  chunksOf(id, first, last) {
    return this.run.store.descriptor(id).chunks.flatMap((chunk, k) => (chunk.row_start <= last && first < chunk.row_start + chunk.row_count ? [k] : []));
  }

  /**
   * What a stretch (from, to] needs: { status: "exchange", resources, bytes } (each resource once, and the bytes of those
   * not read yet), or { status: "loading", resources } while the segments' times are not read.
   */
  needs(from, to) {
    const store = this.run.store, times = new Set(), rows = this.rowsIn(from, to, times);
    if (!rows) return { status: "loading", resources: [...times] };
    const names = new Set();
    for (const { entry, first, last } of rows) {
      for (const id of Object.values(entry.arrays)) for (const k of this.chunksOf(id, first, last)) names.add(store.resourceOf(id, k));
      // A population's members: its epoch's table too, which says whose each place is.
      const reader = entry.population ? this.run.populations.get(entry.population) : null, epoch = reader?.epochOf(entry.populationEpoch);
      if (epoch) reader.tableOf(epoch, names);
    }
    const bytes = [...names].filter((name) => !store.isRead(name)).reduce((sum, name) => sum + store.index.resources[name].byte_length, 0);
    return { status: "exchange", resources: [...names], bytes };
  }

  /**
   * Read what a stretch needs, within a budget of bytes (the reader's limit for a field shown, unless said): resolves to {
   * status: "read", bytes, resources } or { status: "over_budget", bytes, budget }. What it reads is kept until release.
   * A seek of the run does not cancel these reads; an AbortSignal (`signal`) does, and then nothing late is kept.
   */
  async prepare(from, to, { budget = NAMES.grid_limits.held, signal = null } = {}) {
    const store = this.run.store;
    for (let round = 0; round < 4; round += 1) {
      if (signal?.aborted) return { status: "cancelled" };
      const need = this.needs(from, to);
      const total = need.resources.reduce((sum, name) => sum + store.index.resources[name].byte_length, 0);
      if (total > budget) return { status: "over_budget", bytes: total, budget };
      store.budget = Math.max(store.budget, budget);
      for (const name of need.resources) this.held.add(name);
      await Promise.all(need.resources.map((name) => store.read(name)));
      if (signal?.aborted) {
        for (const name of need.resources) this.held.delete(name);
        store.evict(this.held);
        return { status: "cancelled" };
      }
      store.evict(this.held);
      if (need.status === "exchange") return { status: "read", bytes: total, resources: need.resources.length };
    }
    return { status: "loading" };
  }

  /** Let go of what this exchange asked to keep: the store keeps its usual budget again. */
  release(budget) {
    this.held.clear();
    this.run.store.budget = budget;
    this.run.store.evict();
  }

  /** An array's numbers at one row, as a view of its chunk, from place `start` of the row: (values, offset). */
  rowOf(id, row) {
    const store = this.run.store, k = store.chunkOf(id, row), chunk = store.descriptor(id).chunks[k];
    if (!store.isRead(chunk.resource)) return null;
    const d = store.descriptor(id), width = d.shape.slice(1).reduce((a, b) => a * b, 1);
    return { values: store.chunk(id, k), offset: (row - chunk.row_start) * width };
  }

  /** The place of a body in an entry: its entity's place, or a member's in the entry's epoch's table (undefined while loading). */
  placeOf(entry, entity, needs) {
    if (!entry.population) return this.track.entity_ids.indexOf(entity);
    const parts = memberOf(entity);
    if (!parts || parts.population !== entry.population) return -1;
    const population = this.run.populations.get(entry.population), epoch = population?.epochOf(entry.populationEpoch);
    const table = epoch ? population.tableOf(epoch, needs) : null;
    if (table === undefined) return undefined;
    return table ? table.numbers.indexOf(parts.number) : -1;
  }

  /** The place of a field's member: its id or its place in the field's list, or 0 where the field lists none. */
  memberPlace(entry, member) {
    if (!entry.members) return 0;
    return typeof member === "string" ? entry.members.indexOf(member) : member;
  }

  /**
   * Each row of the stretch for one body (`entity`: an entity's id, or a member's of a population) or every body (null),
   * as `visit(cell, amount, place)` on each slot of a row whose mask is 1 and whose amount is not 0, for one member of the
   * field. Returns { status: "read", epoch } or why not.
   */
  each(from, to, { entity = null, member = 0 } = {}, visit, seen = null) {
    if (!(typeof from === "number" && typeof to === "number" && from <= to)) return unavailable("malformed", "The stretch is not two numbers in order.");
    const needs = new Set(), rows = this.rowsIn(from, to, needs);
    if (!rows) return { status: "loading", resources: [...needs] };
    const epochs = new Set(rows.map(({ entry }) => entry.epoch));
    if (epochs.size > 1) return unavailable("epochs", "The stretch holds rows of more than one grid epoch, whose cells are numbered apart: ask for each.");
    return this.eachRows(rows, { entity, member }, visit, seen, needs);
  }

  /** `each` over rows already found (rowsIn's, or a part of them): each row first to last of each, in their order. */
  eachRows(rows, { entity = null, member = 0 } = {}, visit, seen = null, needs = new Set()) {
    for (const { entry, first, last } of rows) {
      const m = this.memberPlace(entry, member);
      if (!(Number.isInteger(m) && m >= 0 && m < entry.per)) return unavailable("no_member", `The field has no member ${JSON.stringify(member)}.`);
      const place = entity === null ? null : this.placeOf(entry, entity, needs);
      if (place === undefined) return { status: "loading", resources: [...needs] };
      if (place !== null && place < 0) continue; // not a body of this entry
      const { places, slots, per } = entry;
      for (let row = first; row <= last; row += 1) {
        const cell = this.rowOf(entry.arrays.cell, row), amount = this.rowOf(entry.arrays.amount, row), mask = this.rowOf(entry.arrays.validity, row);
        if (!cell || !amount || !mask) {
          for (const id of Object.values(entry.arrays)) for (const k of this.chunksOf(id, row, row)) needs.add(this.run.store.resourceOf(id, k));
          continue;
        }
        const low = place === null ? 0 : place, high = place === null ? places : place + 1;
        for (let body = low; body < high; body += 1) {
          if (!mask.values[mask.offset + body]) continue;
          seen?.(body, entry);
          for (let slot = 0; slot < slots; slot += 1) {
            const n = body * slots + slot, value = amount.values[amount.offset + n * per + m];
            if (value !== 0) visit(cell.values[cell.offset + n], value, body, entry);
          }
        }
      }
    }
    if (needs.size) return { status: "loading", resources: [...needs] };
    return { status: "read", epoch: rows.length ? rows[0].entry.epoch : null, rows: rows.reduce((sum, { first, last }) => sum + last - first + 1, 0) };
  }

  /**
   * The cells one body (`entity`) or every body (null) took from or gave to over a stretch (from, to], each with its summed
   * amount, signed as recorded (`positive` says which way is positive): { status: "summed", cells: Uint32Array, amounts:
   * Float64Array, positive, unit, epoch_id, rows } in increasing order of cell, for one member of a field that lists
   * members; or { status: "loading", resources }, or why not ("epochs" where the stretch holds rows of two grid epochs,
   * "no_member", "malformed").
   */
  cells(from, to, options = {}) {
    return this.cellsSoFar(from, to, options) ?? this.cellsAll(from, to, options);
  }

  /** `cells` by summing every row of the stretch (as it was before the reader's speed round; the reference `cellsSoFar`
   *  is held to, and what `cells` gives where no kept sums can answer). */
  cellsAll(from, to, options = {}) {
    const sums = new TypedSums(64);
    const done = this.each(from, to, options, (cell, value) => sums.add(cell, value));
    if (done.status !== "read") return done;
    const { keys, sums: amounts } = sums.sorted();
    return { status: "summed", cells: keys, amounts, positive: this.positive, unit: this.unit, epoch_id: done.epoch, rows: done.rows };
  }

  /**
   * `cells` of a stretch that begins before the run's first saved row (from the run's start: every row saved at or before
   * `to`), from sums kept as they go (the reader's speed round, point 4): each row is summed once, into the sums of the
   * rows before it, in the order `cells` sums them (each cell's amounts added row after row, body after body, slot after
   * slot), so that each cell's sum is the same 64-bit number. Kept by whose and which member, with what they were after
   * every so many rows (sixteen marks along the stream at most), so that a stretch that ends before the sums kept starts
   * from the last such mark before it. Given only where `cells` would sum: every row of the stretch read (else null, and
   * `cells` says what it needs), of one grid epoch, of no population's entry, of a member the field has; else null.
   */
  cellsSoFar(from, to, { entity = null, member = 0 } = {}) {
    if (!(typeof from === "number" && typeof to === "number" && from <= to)) return null;
    const rows = this.rowsIn(from, to, null);
    if (!rows || rows.some((range) => range.first !== 0 || range.entry.population)) return null;
    // The first rows of the stream: each segment with an entry, in order, from the first, each whole but the last.
    const entered = (this.run.streams.get(this.track.stream_id)?.segments ?? []).filter((segment) => this.entries.has(segment.id));
    if (rows.some((range, k) => range.segment !== entered[k] || (k + 1 < rows.length && range.last !== range.segment.rows - 1))) return null;
    if (new Set(rows.map(({ entry }) => entry.epoch)).size > 1) return null;
    const store = this.run.store;
    for (const { entry, first, last } of rows) for (const id of Object.values(entry.arrays)) for (const k of this.chunksOf(id, first, last)) if (!store.isRead(store.resourceOf(id, k))) return null;
    const key = `${entity ?? ""}\n${member}`, wanted = rows.reduce((sum, { first, last }) => sum + last - first + 1, 0);
    let state = this.soFar.get(key);
    if (!state) {
      const total = (this.run.streams.get(this.track.stream_id)?.segments ?? []).reduce((sum, segment) => sum + (this.entries.has(segment.id) ? segment.rows : 0), 0);
      this.soFar.set(key, (state = { sums: new TypedSums(64), at: 0, every: Math.max(1, Math.ceil(total / 16)), marks: new Map() }));
    }
    if (wanted < state.at) {
      // From the last mark at or before the stretch's end: its sums, added into empty ones (0 + a sum is that sum).
      let mark = 0;
      for (const at of state.marks.keys()) if (at <= wanted && at > mark) mark = at;
      state.sums = new TypedSums(64);
      state.at = mark;
      if (mark) {
        const { keys, sums } = state.marks.get(mark);
        for (let k = 0; k < keys.length; k += 1) state.sums.add(keys[k], sums[k]);
      }
    }
    // The rows after those summed, in order, a mark kept at every `every` rows.
    while (state.at < wanted) {
      const stop = Math.min(wanted, (Math.floor(state.at / state.every) + 1) * state.every), part = [];
      let at = 0;
      for (const range of rows) {
        const length = range.last - range.first + 1, low = Math.max(state.at, at), high = Math.min(stop, at + length);
        if (low < high) part.push({ ...range, first: range.first + low - at, last: range.first + high - 1 - at });
        at += length;
      }
      const done = this.eachRows(part, { entity, member }, (cell, value) => state.sums.add(cell, value));
      if (done.status !== "read") {
        this.soFar.delete(key);
        return null;
      }
      state.at = stop;
      if (stop % state.every === 0 && !state.marks.has(stop)) state.marks.set(stop, state.sums.sorted());
    }
    const { keys, sums } = state.sums.sorted();
    return { status: "summed", cells: keys, amounts: sums, positive: this.positive, unit: this.unit, epoch_id: rows.length ? rows[0].entry.epoch : null, rows: wanted };
  }

  /**
   * Each body's total over a stretch (from, to], signed as recorded: { status: "summed", bodies, totals: Float64Array,
   * positive, unit, rows }, `bodies` the track's entity ids (an exchange of entities) or a Uint32Array of member numbers in
   * increasing order (of a population's members, whose epochs may differ); for one body (`entity`) also its `total`.
   */
  totals(from, to, { entity = null, member = 0 } = {}) {
    const population = this.track.population_id ?? null;
    if (!population) {
      const totals = new Float64Array(this.track.entity_ids.length), read = new Uint32Array(totals.length);
      const done = this.each(from, to, { entity, member }, (cell, value, body) => (totals[body] += value), (body) => (read[body] += 1));
      if (done.status !== "read") return done;
      const out = { status: "summed", bodies: this.track.entity_ids, totals, read, positive: this.positive, unit: this.unit, rows: done.rows };
      if (entity === null) return out;
      const at = this.track.entity_ids.indexOf(entity);
      return { ...out, total: totals[at] ?? 0, rows_read: read[at] ?? 0 };
    }
    // A population's members, by their numbers, read from each entry's epoch's table; and how many rows read each.
    const sums = new TypedSums(64), counts = new TypedSums(64), needs = new Set();
    const tableOf = (entry) => {
      const reader = this.run.populations.get(entry.population);
      return reader.tableOf(reader.epochOf(entry.populationEpoch), needs);
    };
    const done = this.each(from, to, { entity, member }, (cell, value, body, entry) => {
      const table = tableOf(entry);
      if (table) sums.add(table.numbers[body], value);
    }, (body, entry) => {
      const table = tableOf(entry);
      if (table) counts.add(table.numbers[body], 1);
    });
    if (done.status !== "read") return done;
    if (needs.size) return { status: "loading", resources: [...needs] };
    const { keys, sums: totals } = sums.sorted(), counted = counts.sorted(), read = new Uint32Array(keys.length);
    for (let k = 0, j = 0; k < keys.length; k += 1) {
      while (j < counted.keys.length && counted.keys[j] < keys[k]) j += 1;
      if (j < counted.keys.length && counted.keys[j] === keys[k]) read[k] = counted.sums[j];
    }
    const out = { status: "summed", bodies: keys, totals, read, positive: this.positive, unit: this.unit, rows: done.rows };
    if (entity === null) return out;
    const parts = memberOf(entity), at = parts ? keys.indexOf(parts.number) : -1;
    const seen = parts ? counted.keys.indexOf(parts.number) : -1;
    return { ...out, total: at >= 0 ? totals[at] : 0, rows_read: seen >= 0 ? counted.sums[seen] : 0, member_id: parts ? memberId(parts.population, parts.number) : null };
  }
}

/**
 * The whole check's part of the exchanges (RunView.verify), as the tools' validator holds it (check_on_exchanges): for
 * each entry checkOnExchanges held whose arrays are sound and whose times are read, its rows read whole: each array's
 * chunks' time bounds (chunk.time) and its mask's values (mask.values); then its segment's first row masked for every
 * body, every cell of every slot of every row a cell of the grid, and no amount read and not 0 on a cell where the grid's
 * present mask is 0 (field.exchange); each chunk's least and most of its amounts (chunk.range); and its bodies' lives
 * (lifetime.sample). `touch(id)` gives an array's chunks, or null where one cannot be read (said); `timesOf(stream,
 * segment)` gives a segment's times, or undefined.
 */
export function verifyExchanges(run, touch, timesOf) {
  const read = run.read, exchanges = read?.exchanges, store = run.store, file = run.entry.view;
  if (!exchanges) return;
  const note = (code, says, at, where = file) => run.note(new ReplayProblem(code, says, where, at));
  const whole = (id) => {
    if (!run.index?.sound?.has(id)) return null;
    const parts = touch(id);
    if (!parts) return null;
    if (parts.length === 1) return parts[0];
    const out = new TYPED[store.descriptor(id).dtype](parts.reduce((sum, part) => sum + part.length, 0));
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
  // Each grid's present mask, read as the whole check of the fields reads it (verifyGrids): where it is sound.
  const presents = new Map();
  const presentOf = (key) => {
    if (presents.has(key)) return presents.get(key);
    const present = read.grids?.presents?.get(key) ?? { form: true, key: null };
    let found = { ok: true, values: null };
    if (present.key && !present.form) found = { ok: false, values: null };
    else if (present.key) {
      const values = whole(present.key);
      found = values !== null && !values.some((value) => value > 1) ? { ok: true, values } : { ok: false, values: null };
    }
    presents.set(key, found);
    return found;
  };
  for (const item of exchanges.entries) {
    if (!item.readable) continue;
    const declared = read.tracks.get(item.track).track, times = timesOf(declared.stream_id, item.segment);
    if (!times) continue;
    const got = {};
    for (const [role, id] of Object.entries(item.arrays)) {
      got[role] = whole(id);
      if (got[role]) timeBounds(id, times);
    }
    if (got.validity && got.validity.some((value) => value > 1)) note("mask.values", `${file}: the mask ${JSON.stringify(item.arrays.validity)} of the track ${JSON.stringify(item.track)} holds a value other than 0 and 1.`, `${item.at}.arrays.validity`);
    if (Object.values(got).some((values) => !values) || got.validity.some((value) => value > 1)) continue;
    const { cell, amount, validity: mask } = got, { places, slots, per, count } = item;
    if (mask.subarray(0, places).some(Boolean)) note("field.exchange", `${file}: the exchange track ${JSON.stringify(item.track)} gives a body's first row of ${JSON.stringify(item.segment)} unmasked: a segment's first row covers no time, and is masked.`, `${item.at}.arrays.validity`);
    const outside = cell.findIndex((number) => number >= count);
    if (outside >= 0) {
      note("field.exchange", `${file}: the exchange track ${JSON.stringify(item.track)} names the cell ${cell[outside]} at place ${outside} of ${JSON.stringify(item.arrays.cell)} in ${JSON.stringify(item.segment)}, and its grid has ${count} cells: every slot of every row names a cell of the grid, a slot not used too.`, `${item.at}.arrays.cell`);
      continue;
    }
    const present = presentOf(`${item.field}\n${item.epoch}`);
    if (present.ok && present.values) {
      const rows = mask.length / places;
      find: for (let row = 0; row < rows; row += 1) {
        for (let body = 0; body < places; body += 1) {
          if (!mask[row * places + body]) continue;
          for (let slot = 0; slot < slots; slot += 1) {
            const n = (row * places + body) * slots + slot;
            if (present.values[cell[n]]) continue;
            for (let m = 0; m < per; m += 1) {
              if (amount[n * per + m] === 0) continue;
              note("field.exchange", `${file}: the exchange track ${JSON.stringify(item.track)} gives at row ${row} of ${JSON.stringify(item.segment)}, body ${body}, slot ${slot} an amount that is not 0 on the cell ${cell[n]}, where the grid's present mask is 0.`, `${item.at}.arrays.amount`);
              break find;
            }
          }
        }
      }
    }
    for (const [k, said] of rangesWrong(store.descriptor(item.arrays.amount), amount, mask)) note("chunk.range", `${store.file}: chunk ${k} of ${JSON.stringify(item.arrays.amount)} ${said}.`, `arrays.${item.arrays.amount}.chunks[${k}]`, store.file);
    // Its bodies' lives: an entity's as the run's lives give it; a member's from its epoch's table, where the population is held.
    const segment = run.streams.get(declared.stream_id)?.segments.find((one) => one.id === item.segment), leftLimit = segment ? segment.leftLimit : false;
    const last = times.length - 1;
    const outsideLife = (birth, death, row) => {
      const before = leftLimit && row === last, time = times[row];
      return !(before ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death));
    };
    const limit = (row) => (leftLimit && row === last ? " (a left-limit sample, the state just before that time)" : "");
    if (item.population) {
      const reader = run.populations.get(item.population), table = reader?.held ? reader.tables.get(item.populationEpoch) : null;
      if (!table) continue;
      const { born, birth_s: birth, retired, death_s: death } = table;
      lives: for (let place = 0; place < places; place += 1) {
        const b = born && born[place] ? birth[place] : null, d = retired && retired[place] ? death[place] : null;
        if (b === null && d === null) continue;
        for (let row = 0; row < times.length; row += 1) {
          if (!mask[row * places + place] || !outsideLife(b, d, row)) continue;
          note("lifetime.sample", `${file}: the track ${JSON.stringify(item.track)} gives the member ${JSON.stringify(memberId(item.population, table.numbers[place]))} an unmasked sample at ${times[row]}${limit(row)}, outside its lifetime [${b}, ${d}): there is no state outside a life.`, `${item.at}.arrays.validity`);
          break lives;
        }
      }
      continue;
    }
    for (const [place, entityId] of declared.entity_ids.entries()) {
      const life = read.lives.get(entityId);
      if (!life) continue;
      for (let row = 0; row < times.length; row += 1) {
        if (!mask[row * places + place] || !outsideLife(life.birth_s, life.death_s, row)) continue;
        note("lifetime.sample", `${file}: the track ${JSON.stringify(item.track)} gives ${JSON.stringify(entityId)} an unmasked sample at ${times[row]}${limit(row)}, outside its lifetime [${life.birth_s}, ${life.death_s}): there is no state outside a life.`, `${item.at}.arrays.validity.${entityId}`);
        break;
      }
    }
  }
}
