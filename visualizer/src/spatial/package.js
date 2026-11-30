// A play package of the spatial replay, v2, opened for reading: its manifest, and each run as a view that answers
// "what is the state at this time?" (specification, sections 5, 7, 9 and 11).
//
//   const pkg = await openPackage(resolver);          // the manifest: words, runs, what blocks playback
//   const run = await pkg.openRun("run-id");          // the run's view and its array index; no array is read yet
//   await run.prepare(time);                          // read what the state at `time` needs
//   run.sample("track-id", time)                      // { status, value, ... }
//   run.frame("frame-id", time)                       // { available, position, orientation } in world coordinates
//
// There is no drawing here, and it runs in Node as it does in a browser. The reader plays what was recorded and
// nothing else: a value between samples is given only by the track's own declared policy, a missing value stays
// unavailable with its reason, and a time is compared as a 64-bit number with no slack.
//
// DRAFT, as the contract is: it reads the tracks built so far (check.js, TRACKS).

import { ArrayStore, sha256 } from "./arrays.js";
import { checkEvents, checkIndex, checkManifest, checkRunEntry, checkView } from "./check.js";
import { CAPABILITIES, LIMITS, MANIFEST_FILE, ReplayProblem, folderOf, joinPath, sameTime } from "./contract.js";
import { IDENTITY, compose, phaseAttachment } from "./math.js";

/** The capabilities this reader reads so far. A package that requires another is named and not played. */
export const SUPPORTED = Object.freeze(["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1"]);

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
      const entities = found.track.entity_ids;
      this.tracks.set(id, { id, kind: found.track.kind, label: found.track.label || id, unit: found.track.unit ?? found.track.quantity?.unit ?? null, stream: found.track.stream_id, entities, entries: found.entries, declared: found.track });
      // A mask is 0 or 1 and nothing else, held when a chunk of it is first read.
      for (const entry of found.entries.values()) {
        const mask = entry?.arrays.validity;
        if (mask) store.checks.set(mask, (k, values) => {
          if (values.some((value) => value > 1)) throw new ReplayProblem("mask.values", `${this.entry.view}: the mask ${JSON.stringify(mask)} of the track ${JSON.stringify(id)} holds a value other than 0 and 1.`, this.entry.view, `tracks.${id}`);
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
   * A track's value at a time, as its own declared policy gives it:
   *   { status: "saved", value, sampleTime }                      on a saved sample
   *   { status: "held" | "interpolated", value, sampleTime, ... }  between two, where the policy allows
   *   { status: "unavailable", reason }                            where nothing was recorded, or the policy gives none
   *   { status: "loading" }                                        while what it needs is not read (see prepare)
   * `value` is the number of one of the track's entities (`entity`, its place in the track's list; the first unless
   * said). A masked sample is missing: it is no value, it ends an interpolation, and it is not held on from before.
   * On the side `before`, the value is the limit from the left: the same inside a segment, the earlier segment's last
   * sample at a boundary, and the sample before for a held value on one of its own samples.
   */
  sample(trackId, time, side = "at", { needs = null, keep = null, entity = 0 } = {}) {
    const track = this.tracks.get(trackId);
    if (!track) return UNAVAILABLE(`The run has no readable track ${JSON.stringify(trackId)}.`);
    const segment = this.segmentAt(track.stream, time, side);
    if (!segment) return UNAVAILABLE("Nothing was recorded at this time.");
    const entry = track.entries.get(segment.id);
    if (!entry) return UNAVAILABLE("The track has nothing recorded in this stretch of the run.");
    try {
      const where = this.locate(segment, time, needs, keep);
      if (!where) return { status: "loading" };
      if (where.outside) return UNAVAILABLE("Nothing was recorded at this time.");
      const store = this.store;
      // One number of a row of an array over [sample, entity]; undefined while its resource is not read.
      const cell = (id, row) => {
        const name = store.resourceOf(id, store.chunkOf(id, row));
        if (!store.isRead(name)) return needs?.add(name), undefined;
        keep?.add(name);
        const at = store.row(id, row);
        return at.values[at.offset + entity];
      };
      // A row's value: { value }, { masked: true }, or undefined while it is not read.
      const read = (row) => {
        const flag = entry.arrays.validity ? cell(entry.arrays.validity, row) : 1, value = cell(entry.arrays.value, row);
        return flag === undefined || value === undefined ? undefined : flag ? { value } : { masked: true };
      };
      const policy = entry.policy.value, exact = where.next === undefined;
      if (exact && side === "before" && policy === "hold" && where.row > 0) {
        const prior = read(where.row - 1);
        if (!prior) return { status: "loading" };
        return prior.masked ? UNAVAILABLE(MASKED) : { status: "held", value: prior.value, row: where.row - 1, segment: segment.id };
      }
      const first = read(where.row);
      if (!first) return { status: "loading" };
      if (exact) return first.masked ? { ...UNAVAILABLE(MASKED), sampleTime: where.time0 } : { status: "saved", value: first.value, sampleTime: where.time0, row: where.row, segment: segment.id };
      if (policy === "sample_only") return { ...UNAVAILABLE("Values exist only at the saved samples."), sampleTime: where.time0, nextTime: where.time1 };
      if (policy === "hold") return first.masked ? { ...UNAVAILABLE("The sample before this time is missing from the run, and an older value is not held on past it."), sampleTime: where.time0 } : { status: "held", value: first.value, sampleTime: where.time0, row: where.row, segment: segment.id };
      if (where.time1 - where.time0 > entry.policy.max_gap_s) return { ...UNAVAILABLE("The saved samples here are further apart than the track allows a value between them."), sampleTime: where.time0, nextTime: where.time1 };
      const second = read(where.next);
      if (!second) return { status: "loading" };
      if (first.masked || second.masked) return { ...UNAVAILABLE("A sample beside this time is missing from the run, so no value is given between the two."), sampleTime: where.time0, nextTime: where.time1 };
      return { status: "interpolated", value: first.value + where.u * (second.value - first.value), sampleTime: where.time0, nextTime: where.time1, row: where.row, segment: segment.id, policy };
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.note(error);
      return UNAVAILABLE(error.says);
    }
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
      const phase = this.sample(frame.phase_attachment.track_id, time, side, options);
      if (phase.status === "loading") return { available: false, loading: true, reason: "Being read." };
      if (phase.status === "unavailable") return { available: false, reason: phase.reason };
      local = phaseAttachment(frame.phase_attachment, phase.value);
    }
    const parent = this.frame(frame.parent_frame_id, time, side, options);
    return parent.available ? { available: true, ...compose(parent, local) } : parent;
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
        for (const id of tracks) this.sample(id, time, side, { needs, keep });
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
    for (const stream of this.streams.values()) {
      for (const segment of stream.segments) {
        const times = touch(segment.timeId);
        if (times) timesOf.set(`${stream.id}\n${segment.id}`, times);
        for (const track of this.tracks.values()) {
          const entry = track.stream === stream.id ? track.entries.get(segment.id) : null;
          for (const id of Object.values(entry?.arrays ?? {})) {
            if (!touch(id) || !times) continue;
            const flat = times.length === 1 ? times[0] : Float64Array.from(times.flatMap((part) => [...part]));
            for (const [k, chunk] of store.descriptor(id).chunks.entries()) {
              for (const [name, theirs] of [["time_min_s", flat[chunk.row_start]], ["time_max_s", flat[chunk.row_start + chunk.row_count - 1]]]) {
                if (!sameTime(chunk[name], theirs)) this.note(new ReplayProblem("chunk.time", `${store.file}: chunk ${k} of ${JSON.stringify(id)} gives ${name} as ${JSON.stringify(chunk[name])}, and its row's time is ${theirs}.`, store.file, `arrays.${id}.chunks[${k}].${name}`));
              }
            }
          }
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
