// A play package of the spatial replay, v2, opened for reading: its manifest, and each run as a view that answers
// "what is the state at this time?" (specification, sections 5, 7, 9 and 11).
//
//   const pkg = await openPackage(resolver);          // the manifest: words, runs, what blocks playback
//   const run = await pkg.openRun("run-id");          // the run's view and its array index; no array is read yet
//   await run.prepare(time);                          // read what the state at `time` needs
//   run.sample("track-id", time)                      // { status, value, ... } of a phase or a quantity
//   run.vector("track-id", time)                      // { status, value: [x, y, z], ... } of a position or a direction
//   run.pose("track-id", time)                        // { status, position, orientation, ... } of a pose
//   run.frame("frame-id", time)                       // { available, position, orientation } in world coordinates
//   run.alive("entity-id", time)                      // whether the entity is alive then
//
// There is no drawing here, and it runs in Node as it does in a browser. The reader plays what was recorded and
// nothing else: a value between samples is given only by the track's own declared policy, a missing value stays
// unavailable with its reason, and a time is compared as a 64-bit number with no slack.
//
// DRAFT, as the contract is: it reads the tracks built so far (check.js, TRACKS).

import { ArrayStore, sha256 } from "./arrays.js";
import { TRACKS, checkEvents, checkIndex, checkManifest, checkRunEntry, checkView } from "./check.js";
import { CAPABILITIES, LIMITS, MANIFEST_FILE, NAMES, ReplayProblem, folderOf, joinPath, sameTime } from "./contract.js";
import { IDENTITY, arc, compose, norm, phaseAttachment, slerp } from "./math.js";

/** The capabilities this reader reads so far. A package that requires another is named and not played. */
export const SUPPORTED = Object.freeze(["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1", "rigid_pose@1", "position@1", "direction@1", "lifetimes@1"]);
const INTERPOLATED = ["linear", "slerp", "phase_linear"];

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

function parse(buffer, file, add, field = null) {
  try {
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(buffer));
  } catch (error) {
    add("json.invalid", `${file} is not UTF-8 JSON (${String(error?.message || error).split("\n")[0].slice(0, 120)}).`, file, field);
    return undefined;
  }
}

/** Read a document, saying a problem of reading it through `add`. Returns its bytes, or null. */
async function readDocument(resolver, path, limit, add, field = null) {
  try {
    return await resolver.read(path, { limit });
  } catch (error) {
    if (!(error instanceof ReplayProblem)) throw error;
    add(error.code, error.says, error.file ?? path, field);
    return null;
  }
}

/** The JSON documents a run's view names beside itself: its events, where they are a file, and its evidence. */
export function namedDocuments(view) {
  if (!isObject(view)) return [];
  return [typeof view.events === "string" ? view.events : null, typeof view.provenance?.reference === "string" ? view.provenance.reference : null].filter((path) => path !== null);
}

/**
 * Open a package: read and check its manifest. The package's words stay readable whatever blocks its playback.
 * `supports` is what this reader can play.
 */
export async function openPackage(resolver, { supports = SUPPORTED } = {}) {
  const problems = [], notes = [];
  const add = (code, says, file = null, field = null) => (code === "capability.optional" ? notes : problems).push({ code, file, field, says });
  const raw = await readDocument(resolver, MANIFEST_FILE, LIMITS.manifest, add);
  const manifest = raw ? parse(raw, MANIFEST_FILE, add) : undefined;
  let level = manifest === undefined ? null : checkManifest(add, manifest);
  if (level === "source") {
    add("manifest.level", `${MANIFEST_FILE} is a source package: a viewer plays a play package, which tools/pack_replay.py makes of it.`, MANIFEST_FILE, "level");
    level = null;
  }
  return new ReplayPackage({ resolver, manifest: isObject(manifest) ? manifest : null, level, problems, notes, supports });
}

export class ReplayPackage {
  constructor({ resolver, manifest, level, problems, notes, supports }) {
    this.resolver = resolver;
    this.manifest = manifest;
    this.level = level;
    this.problems = problems;
    this.notes = notes;
    this.supports = new Set(supports);
    this.experiment = isObject(manifest?.experiment) ? manifest.experiment : {};
    /** The words an example keeps on the picture (rule 6), or null: its numbers are invented. */
    this.example = isObject(manifest?.example) ? manifest.example : null;
    this.visibility = manifest?.visibility ?? null;
    this.licence = manifest?.licence ?? null;
    this.runs = [];
    if (level) {
      const ids = new Set();
      const add = (code, says, file = null, field = null) => problems.push({ code, file, field, says });
      for (const [k, run] of manifest.runs.entries()) if (checkRunEntry(add, run, k, level, ids)) this.runs.push(run);
    }
    this.opened = new Map();
  }

  /** Whether nothing is wrong with what was read so far. */
  get readable() {
    return this.problems.length === 0;
  }

  /** The required capabilities this reader cannot play, by name: of the package, or of one run's view. */
  missing(required) {
    return (Array.isArray(required) ? required : []).filter((name) => name in CAPABILITIES && !this.supports.has(name));
  }

  /** Why the whole package cannot be played, in words; null where it can. */
  get blocked() {
    if (!this.level) return "The package cannot be read.";
    const missing = this.missing(this.manifest.required_capabilities);
    return missing.length ? `This viewer does not play ${missing.join(", ")} yet, which the package requires.` : null;
  }

  /** Open one run: read and check its view and its index, held to the digests the manifest gives. No array is read. */
  openRun(runId) {
    if (!this.opened.has(runId)) this.opened.set(runId, this.readRun(runId));
    return this.opened.get(runId);
  }

  async readRun(runId) {
    const entry = this.runs.find((run) => run.run_id === runId);
    if (!entry) throw new ReplayProblem("run.entry", `${MANIFEST_FILE} has no readable run ${JSON.stringify(runId)}.`, MANIFEST_FILE, "runs");
    const problems = [], notes = [];
    const add = (code, says, file = null, field = null) => (code === "capability.optional" ? notes : problems).push({ code, file, field, says });
    const at = `runs[${this.manifest.runs.indexOf(entry)}]`;
    const listed = isObject(entry.documents) ? entry.documents : {};
    const held = async (path) => {
      const raw = await readDocument(this.resolver, path, LIMITS.json, add, `${at}.documents`);
      const stated = listed[path];
      if (!(isObject(stated) && Number.isInteger(stated.byte_length) && typeof stated.sha256 === "string")) {
        add("document.missing", `${MANIFEST_FILE}: the run ${JSON.stringify(runId)} does not give the length and SHA-256 of ${path}.`, MANIFEST_FILE, `${at}.documents`);
        return raw;
      }
      if (raw && (raw.byteLength !== stated.byte_length || (await sha256(raw)) !== stated.sha256)) add("document.digest", `${path} is not the ${stated.byte_length} bytes with the SHA-256 that ${MANIFEST_FILE} gives.`, path, `${at}.documents`);
      return raw;
    };
    const viewRaw = await held(entry.view), indexRaw = await held(entry.replay);
    const view = viewRaw ? parse(viewRaw, entry.view, add, `${at}.view`) : undefined;
    const indexData = indexRaw ? parse(indexRaw, entry.replay, add) : undefined;
    const index = indexData === undefined ? null : checkIndex(add, indexData, entry.replay, runId);
    const read = view === undefined ? null : checkView(add, view, index, entry.view, runId);
    // Every other JSON document the view names is held to the manifest too; a reader reads none that is not listed.
    const beside = new Map();
    for (const name of namedDocuments(view)) {
      const path = joinPath(folderOf(entry.view), name);
      if (path) beside.set(name, { path, raw: await held(path) });
      else add("path.form", `${entry.view}: ${JSON.stringify(name)} is not a path inside the package.`, entry.view);
    }
    // The run's events: the view's own list, or the file it names.
    let events = [], eventsFile = entry.view;
    if (read && Array.isArray(view.events)) events = view.events;
    else if (read && typeof view.events === "string" && beside.get(view.events)?.raw) {
      eventsFile = beside.get(view.events).path;
      const data = parse(beside.get(view.events).raw, eventsFile, add, "events");
      if (isObject(data) && data.run_id === runId && Array.isArray(data.events)) events = data.events;
      else if (data !== undefined) add("events.file", `${eventsFile} is not an object with the run's id (${JSON.stringify(runId)}) and a list of events.`, eventsFile);
    }
    const sound = read ? checkEvents(add, events, eventsFile, view, read) : [];
    const store = index ? new ArrayStore({ index: indexData, file: entry.replay, resolver: this.resolver }) : null;
    return new RunView({ pkg: this, entry, view: isObject(view) ? view : null, index, read, store, problems, notes, events: { all: events, sound, file: eventsFile } });
  }
}

const UNAVAILABLE = (reason) => ({ status: "unavailable", reason });
const MASKED = "This sample is missing from the run.";
const NOT_ALIVE = "The entity is not alive at this time.";

/** The numbers of one entity in one row of each array of a track: 1 for a scalar, 3 for xyz, 4 for xyzw. */
function layoutOf(track) {
  const { arrays } = TRACKS[track.kind](track);
  return Object.fromEntries(Object.entries(arrays).map(([role, want]) => [role, want.axes.length > 1 ? NAMES.component_axes[want.axes[1]].length : 1]));
}

/** One run, opened. */
export class RunView {
  constructor({ pkg, entry, view, index, read, store, problems, notes, events = { all: [], sound: [], file: null } }) {
    this.package = pkg;
    this.read = read;
    this.declaredEvents = events;
    /**
     * The run's events in the order they happen: exact ones by time, then sequence; one known only within an interval
     * by its earliest time. Each is the package's own record with `time` (an exact event's time, else null).
     */
    this.events = events.sound
      .map((event) => ({ ...event, time: event.timing.kind === "exact" ? event.timing.time_s : null, earliest: event.timing.kind === "exact" ? event.timing.time_s : event.timing.earliest_s }))
      .sort((a, b) => a.earliest - b.earliest || (a.timing.sequence ?? 0) - (b.timing.sequence ?? 0));
    this.entry = entry;
    this.id = entry.run_id;
    this.label = entry.label;
    this.view = view;
    this.store = store;
    this.problems = problems;
    this.notes = notes;
    this.start = view?.time?.start_s ?? 0;
    this.end = view?.time?.end_s ?? 0;
    this.seek = 0;
    this.streams = new Map();
    this.tracks = new Map();
    this.frames = read?.frames ?? new Map();
    this.entities = read?.entities ?? new Map();
    this.shapes = read?.shapes ?? new Map();
    if (!read || !store) return;
    for (const [id, segments] of read.streams) {
      const stream = { id, segments: [] };
      for (const [segmentId, found] of segments) {
        if (!found) continue;
        const support = found.segment.support, chunks = store.descriptor(found.timeId).chunks;
        const segment = { id: segmentId, stream: id, start: support.start_s, end: support.end_s, endInclusive: support.end_inclusive, leftLimit: found.segment.terminal_sample_role === "left_limit", timeId: found.timeId, rows: store.descriptor(found.timeId).shape[0], at: found.at };
        stream.segments.push(segment);
        // What a chunk of times must be, held when it is first read: its bounds, its order, and the segment's support.
        store.checks.set(found.timeId, (k, values) => {
          const chunk = chunks[k], file = store.file, here = `arrays.${found.timeId}.chunks[${k}]`;
          for (let n = 1; n < values.length; n += 1) if (!(values[n] > values[n - 1])) throw new ReplayProblem("time.increasing", `${entry.view}: the times of the segment ${JSON.stringify(segmentId)} (${found.timeId}) are not strictly increasing.`, entry.view, `${found.at}.time`);
          if (k > 0 && !(values[0] > chunks[k - 1].time_max_s)) throw new ReplayProblem("time.increasing", `${entry.view}: the times of the segment ${JSON.stringify(segmentId)} (${found.timeId}) are not strictly increasing.`, entry.view, `${found.at}.time`);
          if (!sameTime(chunk.time_min_s, values[0])) throw new ReplayProblem("chunk.time", `${file}: chunk ${k} of ${JSON.stringify(found.timeId)} gives time_min_s as ${JSON.stringify(chunk.time_min_s)}, and its row's time is ${values[0]}.`, file, `${here}.time_min_s`);
          if (!sameTime(chunk.time_max_s, values[values.length - 1])) throw new ReplayProblem("chunk.time", `${file}: chunk ${k} of ${JSON.stringify(found.timeId)} gives time_max_s as ${JSON.stringify(chunk.time_max_s)}, and its row's time is ${values[values.length - 1]}.`, file, `${here}.time_max_s`);
          if (k === 0 && !sameTime(support.start_s, values[0])) throw new ReplayProblem("segment.support", `${entry.view}: the segment ${JSON.stringify(segmentId)} gives support.start_s as ${support.start_s}, and its time array ${JSON.stringify(found.timeId)} has ${values[0]} there: one boundary is one number.`, entry.view, `${found.at}.support.start_s`);
          if (k === chunks.length - 1 && !sameTime(support.end_s, values[values.length - 1])) throw new ReplayProblem("segment.support", `${entry.view}: the segment ${JSON.stringify(segmentId)} gives support.end_s as ${support.end_s}, and its time array ${JSON.stringify(found.timeId)} has ${values[values.length - 1]} there: one boundary is one number.`, entry.view, `${found.at}.support.end_s`);
        });
      }
      this.streams.set(id, stream);
    }
    for (const [id, found] of read.tracks) {
      if (!found.sound) continue;
      const declared = found.track, entities = declared.entity_ids, holds = TRACKS[declared.kind](declared);
      // `unitRole` is the array of unit rows that is held to its norm as each row is read: a direction's, whose masked
      // rows are exempt. A pose's quaternions are every one of them held when a chunk of them is read (below).
      const unitRole = holds.unit && holds.maskedExempt ? holds.unit : null;
      this.tracks.set(id, { id, kind: declared.kind, label: declared.label || id, unit: declared.unit ?? declared.quantity?.unit ?? null, stream: declared.stream_id, entities, entries: found.entries, declared, layout: layoutOf(declared), unitRole, frames: declared.kind === "rigid_pose" ? declared.frame_ids : null, frame: declared.frame_id ?? null });
      for (const entry of found.entries.values()) {
        // A mask is 0 or 1 and nothing else, held when a chunk of it is first read.
        const mask = entry?.arrays.validity;
        if (mask) store.checks.set(mask, (k, values) => {
          if (values.some((value) => value > 1)) throw new ReplayProblem("mask.values", `${this.entry.view}: the mask ${JSON.stringify(mask)} of the track ${JSON.stringify(id)} holds a value other than 0 and 1.`, this.entry.view, `tracks.${id}`);
        });
        // Every quaternion of a pose is a unit quaternion, masked or not, held when a chunk of it is first read.
        const unitId = holds.unit && !holds.maskedExempt ? entry?.arrays[holds.unit] : null;
        if (unitId) store.checks.set(unitId, (k, values) => {
          const bound = NAMES.unit_norm_bound.float64, width = NAMES.component_axes.xyzw.length, row0 = store.descriptor(unitId).chunks[k].row_start, perRow = entities.length * width;
          for (let n = 0; n < values.length; n += width) {
            const length = norm(values.subarray(n, n + width));
            if (Math.abs(length - 1) > bound) throw new ReplayProblem("unit.norm", `${this.entry.view}: the array ${JSON.stringify(unitId)} of the track ${JSON.stringify(id)} holds at row ${row0 + Math.floor(n / perRow)} for ${JSON.stringify(entities[(n % perRow) / width])} a quaternion of norm ${length}, further from 1 than ${bound}.`, this.entry.view, `${entry.at}.arrays.${holds.unit}`);
          }
        });
      }
    }
  }

  /** Whether nothing is wrong with what was read so far (an array read later may still add a problem). */
  get readable() {
    return this.problems.length === 0 && this.view !== null && this.store !== null;
  }

  /** Why this run cannot be played, in words; null where it can. */
  get blocked() {
    if (!this.readable) return "The run cannot be read.";
    const missing = this.package.missing(this.view.required_capabilities);
    return missing.length ? `This viewer does not play ${missing.join(", ")} yet, which the run requires.` : null;
  }

  note(problem) {
    if (!this.problems.some((item) => item.code === problem.code && item.file === problem.file && item.field === problem.field)) this.problems.push({ code: problem.code, file: problem.file, field: problem.field, says: problem.says });
  }

  /** The segment of a stream that holds a time: on the side `before`, the one that ends there or runs up to it. */
  segmentAt(stream, time, side = "at") {
    const segments = this.streams.get(stream)?.segments ?? [];
    if (side === "before") for (let k = segments.length - 1; k >= 0; k -= 1) if (segments[k].start < time && time <= segments[k].end) return segments[k];
    return segments.find((segment) => segment.start <= time && (time < segment.end || (time === segment.end && segment.endInclusive))) ?? null;
  }

  /**
   * Where a time lies among a segment's samples: { row, time0 } on a sample, { row, next, time0, time1, u } between
   * two. Resources still to be read are put in `needs`, and null is returned; those read from are put in `keep`.
   */
  locate(segment, time, needs, keep) {
    const store = this.store, id = segment.timeId, chunks = store.descriptor(id).chunks;
    let low = 0, high = chunks.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (chunks[middle].time_min_s <= time) low = middle;
      else high = middle - 1;
    }
    const between = time > chunks[low].time_max_s && low + 1 < chunks.length; // after this chunk's last sample, before the next one's first
    const wanted = between ? [low, low + 1] : [low];
    const values = wanted.map((k) => (store.isRead(store.resourceOf(id, k)) ? (keep?.add(store.resourceOf(id, k)), store.chunk(id, k)) : (needs?.add(store.resourceOf(id, k)), null)));
    if (values.includes(null)) return null;
    if (between) return { row: chunks[low].row_start + chunks[low].row_count - 1, next: chunks[low + 1].row_start, time0: values[0][values[0].length - 1], time1: values[1][0], u: (time - values[0][values[0].length - 1]) / (values[1][0] - values[0][values[0].length - 1]) };
    const times = values[0];
    let a = 0, b = times.length - 1;
    while (a < b) {
      const middle = (a + b + 1) >> 1;
      if (times[middle] <= time) a = middle;
      else b = middle - 1;
    }
    const row = chunks[low].row_start + a;
    if (times[a] === time) return { row, time0: times[a] };
    // Before the first sample or after the last: outside what was recorded, whatever the support says.
    if (times[a] > time || a === times.length - 1) return { outside: true };
    return { row, next: row + 1, time0: times[a], time1: times[a + 1], u: (time - times[a]) / (times[a + 1] - times[a]) };
  }

  /**
   * A track's values at a time for one of its entities, each of its arrays by its own declared policy:
   *   { status: "saved", values, sampleTime }                      on a saved sample
   *   { status: "held" | "interpolated", values, sampleTime, ... }  between two, where the policies allow
   *   { status: "unavailable", reason }                             where nothing was recorded, or the policies give none
   *   { status: "loading" }                                         while what it needs is not read (see prepare)
   * `values` holds the numbers of each array of the track (its `value`, or a pose's `position` and `orientation`) for
   * the entity `entity`: its place in the track's list (the first unless said) or its id. A masked sample is missing:
   * it is no value, it ends an interpolation, and it is not held on from before. A pose's two arrays share one mask,
   * and a pose between two samples is given only where each of its arrays' policies gives a value there. On the side
   * `before`, the values are the limit from the left: the same inside a segment, the earlier segment's last sample at
   * a boundary, and the sample before for a held array on one of its own samples. No value is given of an entity
   * outside its lifetime (section 6.2), whatever the arrays hold.
   */
  evaluate(trackId, time, side = "at", { needs = null, keep = null, entity = 0 } = {}) {
    const track = this.tracks.get(trackId);
    if (!track) return UNAVAILABLE(`The run has no readable track ${JSON.stringify(trackId)}.`);
    const place = typeof entity === "string" ? track.entities.indexOf(entity) : entity;
    if (!(Number.isInteger(place) && place >= 0 && place < track.entities.length)) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} records no entity ${JSON.stringify(entity)}.`);
    const segment = this.segmentAt(track.stream, time, side);
    if (!segment) return UNAVAILABLE("Nothing was recorded at this time.");
    const entry = track.entries.get(segment.id);
    if (!entry) return UNAVAILABLE("The track has nothing recorded in this stretch of the run.");
    if (!this.lives(track.entities[place], time, side)) return UNAVAILABLE(NOT_ALIVE);
    try {
      const where = this.locate(segment, time, needs, keep);
      if (!where) return { status: "loading" };
      if (where.outside) return UNAVAILABLE("Nothing was recorded at this time.");
      const store = this.store, roles = Object.entries(track.layout), policy = entry.policy;
      // The numbers of the entity in one row of an array; undefined while its resource is not read.
      const numbers = (id, row, width) => {
        const name = store.resourceOf(id, store.chunkOf(id, row));
        if (!store.isRead(name)) return needs?.add(name), undefined;
        keep?.add(name);
        const at = store.row(id, row);
        return Array.from(at.values.subarray(at.offset + place * width, at.offset + (place + 1) * width));
      };
      // A row: { values }, { masked: true }, or undefined while it is not read.
      const read = (row) => {
        const flag = entry.arrays.validity ? numbers(entry.arrays.validity, row, 1)?.[0] : 1;
        const values = Object.fromEntries(roles.map(([role, width]) => [role, numbers(entry.arrays[role], row, width)]));
        if (flag === undefined || Object.values(values).includes(undefined)) return undefined;
        if (!flag) return { masked: true };
        if (track.unitRole) this.unitRow(track, entry, track.unitRole, row, place, values[track.unitRole]);
        return { values };
      };
      // On a sample on the side `before`, a held array's limit from the left is the sample before.
      const held = roles.filter(([role]) => policy[role] === "hold").map(([role]) => role), exact = where.next === undefined;
      if (exact && side === "before" && held.length && where.row > 0) {
        const prior = read(where.row - 1), here = held.length < roles.length ? read(where.row) : prior;
        if (!prior || !here) return { status: "loading" };
        if (prior.masked || here.masked) return UNAVAILABLE(MASKED);
        const values = Object.fromEntries(roles.map(([role]) => [role, held.includes(role) ? prior.values[role] : here.values[role]]));
        return { status: "held", values, row: where.row - 1, segment: segment.id };
      }
      const first = read(where.row);
      if (!first) return { status: "loading" };
      if (exact) return first.masked ? { ...UNAVAILABLE(MASKED), sampleTime: where.time0 } : { status: "saved", values: first.values, sampleTime: where.time0, row: where.row, segment: segment.id };
      if (roles.some(([role]) => policy[role] === "sample_only")) return { ...UNAVAILABLE("Values exist only at the saved samples."), sampleTime: where.time0, nextTime: where.time1 };
      if (held.length === roles.length) return first.masked ? { ...UNAVAILABLE("The sample before this time is missing from the run, and an older value is not held on past it."), sampleTime: where.time0 } : { status: "held", values: first.values, sampleTime: where.time0, row: where.row, segment: segment.id };
      if (where.time1 - where.time0 > policy.max_gap_s) return { ...UNAVAILABLE("The saved samples here are further apart than the track allows a value between them."), sampleTime: where.time0, nextTime: where.time1 };
      const second = read(where.next);
      if (!second) return { status: "loading" };
      if (first.masked || second.masked) return { ...UNAVAILABLE("A sample beside this time is missing from the run, so no value is given between the two."), sampleTime: where.time0, nextTime: where.time1 };
      const values = {};
      for (const [role] of roles) {
        const a = first.values[role], b = second.values[role], how = policy[role];
        if (how === "hold") values[role] = a;
        else if (how === "slerp") {
          // A quaternion by the shorter of the two arcs (q and -q are one orientation); a direction by its great arc.
          values[role] = a.length === 4 ? slerp(a, b, where.u) : arc(a, b, where.u);
          if (!values[role]) return { ...UNAVAILABLE("The two saved directions are opposite: no one arc joins them, so no value is given between them."), sampleTime: where.time0, nextTime: where.time1 };
        } else values[role] = a.map((value, k) => value + where.u * (b[k] - value));
      }
      return { status: "interpolated", values, sampleTime: where.time0, nextTime: where.time1, row: where.row, segment: segment.id, policy: roles.length === 1 ? policy[roles[0][0]] : Object.fromEntries(roles.map(([role]) => [role, policy[role]])) };
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.note(error);
      return UNAVAILABLE(error.says);
    }
  }

  /** A unit row (a direction) read at a time is held to the contract's bound on its norm, when it is read. */
  unitRow(track, entry, role, row, place, values) {
    const length = norm(values), bound = NAMES.unit_norm_bound.float64;
    if (Math.abs(length - 1) > bound) throw new ReplayProblem("unit.norm", `${this.entry.view}: the array ${JSON.stringify(entry.arrays[role])} of the track ${JSON.stringify(track.id)} holds at row ${row} for ${JSON.stringify(track.entities[place])} a ${values.length === 4 ? "quaternion" : "direction"} of norm ${length}, further from 1 than ${bound}.`, this.entry.view, `${entry.at}.arrays.${role}`);
  }

  /**
   * A scalar track's value at a time (a phase, or a quantity of one number): what `evaluate` gives, with `value` the
   * number of the entity. A track of vectors or poses is read by `vector` or `pose`.
   */
  sample(trackId, time, side = "at", options = {}) {
    const track = this.tracks.get(trackId);
    if (track && !(track.layout.value === 1 && Object.keys(track.layout).length === 1)) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}: ${track.kind === "rigid_pose" ? "pose()" : "vector()"} reads it.`);
    const { values, ...found } = this.evaluate(trackId, time, side, options);
    return values ? { ...found, value: values.value[0] } : found;
  }

  /**
   * A position or a direction at a time, [x, y, z] in the track's own frame (its `frame_id`), with the statuses of
   * `sample`. A direction is a heading only: nothing here, and no frame of the run, gives it a turn about itself.
   */
  vector(trackId, time, side = "at", options = {}) {
    const track = this.tracks.get(trackId);
    if (track && !["position", "direction"].includes(track.kind)) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, not a position or a direction.`);
    const { values, ...found } = this.evaluate(trackId, time, side, options);
    return values ? { ...found, value: values.value } : found;
  }

  /** A pose at a time, { position, orientation } in its track's parent frame, with the statuses of `sample`. */
  pose(trackId, time, side = "at", options = {}) {
    const track = this.tracks.get(trackId);
    if (track && track.kind !== "rigid_pose") return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, not a pose: a heading is never a full pose.`);
    const { values, ...found } = this.evaluate(trackId, time, side, options);
    return values ? { ...found, position: values.position, orientation: values.orientation } : found;
  }

  /**
   * Whether an entity is alive at a time (section 6.2): its lifetime is [birth_s, death_s), a null birth being the
   * run's start and a null death its end, which is shown. On the side `before` it is the limit from the left: alive
   * at its own death time, not yet at its own birth time, and not at the run's start.
   */
  alive(entityId, time, side = "at") {
    const inRun = side === "before" ? this.start < time && time <= this.end : this.start <= time && time <= this.end;
    return inRun && this.lives(entityId, time, side);
  }

  /** Whether a time lies in an entity's lifetime, on a side; false for an entity whose lifetime cannot be read. */
  lives(entityId, time, side = "at") {
    const life = this.read?.lives?.get(entityId);
    if (!life) return false;
    const { birth_s: birth, death_s: death } = life;
    return side === "before" ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death);
  }

  /**
   * A frame's place in the world at a time: { available: true, position, orientation }, composed in 64-bit numbers
   * along its parents; or { available: false, reason } (with `loading: true` while what it needs is not read).
   */
  frame(frameId, time, side = "at", options = {}) {
    if (frameId === "world") return { available: true, ...IDENTITY };
    const found = this.frames.get(frameId);
    if (!found?.sound) return { available: false, reason: `The run has no readable frame ${JSON.stringify(frameId)}.` };
    const frame = found.frame;
    let local;
    if (frame.static) local = frame.static;
    else {
      // A pose of the frame's own entity, or a phase that turns it about its mount.
      const track = frame.pose_track_id ? this.tracks.get(frame.pose_track_id) : null;
      const driven = frame.pose_track_id ? this.pose(frame.pose_track_id, time, side, { ...options, entity: track?.frames?.indexOf(frameId) ?? -1 }) : this.sample(frame.phase_attachment.track_id, time, side, options);
      if (driven.status === "loading") return { available: false, loading: true, reason: "Being read." };
      if (driven.status === "unavailable") return { available: false, reason: driven.reason };
      local = frame.pose_track_id ? { position: driven.position, orientation: driven.orientation } : phaseAttachment(frame.phase_attachment, driven.value);
    }
    const parent = this.frame(frame.parent_frame_id, time, side, options);
    return parent.available ? { available: true, ...compose(parent, local) } : parent;
  }

  /**
   * Put in `needs` the resources the state of a track at a time needs, for all its entities at once, and in `keep`
   * those already read: the sample on which the time lies (and the one before it, for a held array on the side
   * `before`), or the sample before the time and, where an array interpolates across a gap the track allows, the next.
   */
  touch(trackId, time, side, needs, keep) {
    const track = this.tracks.get(trackId), segment = track ? this.segmentAt(track.stream, time, side) : null;
    const entry = segment ? track.entries.get(segment.id) : null;
    if (!entry) return;
    let where;
    try {
      where = this.locate(segment, time, needs, keep);
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      return this.note(error);
    }
    if (!where || where.outside) return;
    const policies = Object.keys(track.layout).map((role) => entry.policy[role]);
    let rows = [where.row];
    if (where.next === undefined && side === "before" && where.row > 0 && policies.includes("hold")) rows = policies.every((policy) => policy === "hold") ? [where.row - 1] : [where.row, where.row - 1];
    if (where.next !== undefined && policies.some((policy) => INTERPOLATED.includes(policy)) && !policies.includes("sample_only") && where.time1 - where.time0 <= entry.policy.max_gap_s) rows.push(where.next);
    for (const id of Object.values(entry.arrays)) {
      for (const row of rows) {
        const name = this.store.resourceOf(id, this.store.chunkOf(id, row));
        (this.store.isRead(name) ? keep : needs).add(name);
      }
    }
  }

  /**
   * Read what the state at a time needs. Each call is a seek with a number of its own; requests of an older seek
   * that the newer one does not need are cancelled. Resolves to { seek, current }: `current` is false where a later
   * seek has been made meanwhile, and then the state must not be shown.
   */
  async prepare(time, { side = "at", tracks = [...this.tracks.keys()] } = {}) {
    const seek = ++this.seek;
    try {
      for (let round = 0; round < 8; round += 1) {
        const needs = new Set(), keep = new Set();
        for (const id of tracks) this.touch(id, time, side, needs, keep);
        if (!needs.size) break;
        await this.store.load(needs, { keep });
        if (seek !== this.seek) return { seek, current: false };
      }
    } catch (error) {
      if (error instanceof ReplayProblem) this.note(error);
      else if (error?.name !== "AbortError") throw error;
    }
    return { seek, current: seek === this.seek };
  }

  /**
   * What the whole check holds of the rows of one track's entry, read whole: an unmasked direction is a unit vector,
   * and no unmasked sample of an entity lies outside its lifetime (a segment's left-limit sample is the state just
   * before its time, and is judged on the side `before`). Each is said once for each array or entity.
   */
  checkRows(track, entry, segment, times, values) {
    const count = track.entities.length, mask = values.validity ?? null, file = this.entry.view;
    const masked = (row, place) => mask !== null && mask[row * count + place] === 0;
    if (track.unitRole) {
      const width = track.layout[track.unitRole], rows = values[track.unitRole], bound = NAMES.unit_norm_bound.float64;
      find: for (let row = 0; row < times.length; row += 1) {
        for (let place = 0; place < count; place += 1) {
          if (masked(row, place)) continue;
          const start = (row * count + place) * width, length = norm(rows.subarray(start, start + width));
          if (Math.abs(length - 1) > bound) {
            this.note(new ReplayProblem("unit.norm", `${file}: the array ${JSON.stringify(entry.arrays[track.unitRole])} of the track ${JSON.stringify(track.id)} holds at row ${row} for ${JSON.stringify(track.entities[place])} a direction of norm ${length}, further from 1 than ${bound}.`, file, `${entry.at}.arrays.${track.unitRole}`));
            break find;
          }
        }
      }
    }
    for (const [place, entityId] of track.entities.entries()) {
      const life = this.read.lives.get(entityId);
      if (!life) continue; // its lifetime cannot be read, which is said of the entity
      for (let row = 0; row < times.length; row += 1) {
        const side = segment.leftLimit && row === times.length - 1 ? "before" : "at";
        if (masked(row, place) || this.lives(entityId, times[row], side)) continue;
        this.note(new ReplayProblem("lifetime.sample", `${file}: the track ${JSON.stringify(track.id)} gives ${JSON.stringify(entityId)} an unmasked sample at ${times[row]}${side === "before" ? " (a left-limit sample, the state just before that time)" : ""}, outside its lifetime [${life.birth_s}, ${life.death_s}): there is no state outside a life.`, file, `${entry.at}.arrays.${entry.arrays.validity ? "validity" : Object.keys(track.layout)[0]}.${entityId}`));
        break;
      }
    }
  }

  /**
   * Read every array of the run and hold each to the contract: every resource's digest, every chunk's values, every
   * chunk's time bounds. The whole check, as the tools' validator makes it; a player never needs it.
   */
  async verify() {
    const store = this.store;
    if (!store) return;
    store.budget = Infinity; // the whole run is held while it is checked
    for (const name of Object.keys(store.index.resources)) await store.read(name).catch((error) => (error instanceof ReplayProblem ? this.note(error) : Promise.reject(error)));
    const touch = (id) => {
      const chunks = store.descriptor(id).chunks, parts = [];
      for (let k = 0; k < chunks.length; k += 1) {
        if (!store.isRead(chunks[k].resource)) return null;
        try {
          parts.push(store.chunk(id, k));
        } catch (error) {
          if (!(error instanceof ReplayProblem)) throw error;
          this.note(error);
          return null;
        }
      }
      return parts;
    };
    const timesOf = new Map(); // segment's time array -> its times, where they could be read
    const whole = (parts) => (parts.length === 1 ? parts[0] : Float64Array.from(parts.flatMap((part) => [...part])));
    for (const stream of this.streams.values()) {
      for (const segment of stream.segments) {
        const times = touch(segment.timeId);
        if (times) timesOf.set(`${stream.id}\n${segment.id}`, times);
        for (const track of this.tracks.values()) {
          const entry = track.stream === stream.id ? track.entries.get(segment.id) : null;
          const parts = {};
          for (const [role, id] of Object.entries(entry?.arrays ?? {})) {
            parts[role] = touch(id);
            if (!parts[role] || !times) continue;
            const flat = whole(times);
            for (const [k, chunk] of store.descriptor(id).chunks.entries()) {
              for (const [name, theirs] of [["time_min_s", flat[chunk.row_start]], ["time_max_s", flat[chunk.row_start + chunk.row_count - 1]]]) {
                if (!sameTime(chunk[name], theirs)) this.note(new ReplayProblem("chunk.time", `${store.file}: chunk ${k} of ${JSON.stringify(id)} gives ${name} as ${JSON.stringify(chunk[name])}, and its row's time is ${theirs}.`, store.file, `arrays.${id}.chunks[${k}].${name}`));
              }
            }
          }
          if (entry && times && Object.values(parts).every(Boolean)) this.checkRows(track, entry, segment, whole(times), Object.fromEntries(Object.entries(parts).map(([role, part]) => [role, whole(part)])));
        }
      }
    }
    // A track an exact event breaks is broken at the event's time: by a segment that starts there, or a held sample there.
    if (!this.read || !this.view) return;
    const heldAt = (track, time) =>
      (Array.isArray(track.segments) ? track.segments : []).some((entry) => {
        const times = timesOf.get(`${track.stream_id}\n${entry?.segment_id}`);
        return ["hold", "sample_only"].includes(entry?.interpolation?.value) && Boolean(times?.some((part) => part.includes(time)));
      });
    checkEvents((code, says, file, field) => this.note(new ReplayProblem(code, says, file, field)), this.declaredEvents.all, this.declaredEvents.file, this.view, this.read, heldAt);
  }
}

/**
 * Check a whole play package as the tools' validator does: every document and every array. Returns
 * { readable, problems, notes }, each problem { code, file, field, says }.
 */
export async function checkPackage(resolver) {
  const pkg = await openPackage(resolver);
  const problems = [...pkg.problems], notes = [...pkg.notes];
  for (const entry of pkg.runs) {
    const run = await pkg.openRun(entry.run_id);
    await run.verify();
    problems.push(...run.problems);
    notes.push(...run.notes);
  }
  return { readable: problems.length === 0, problems, notes };
}
