// A play package of the spatial replay, v2, opened for reading: its manifest, and each run as a view that answers
// "what is the state at this time?" (specification, sections 5, 7, 9 and 11).
//
//   const pkg = await openPackage(resolver);          // the manifest: words, runs, what blocks playback
//   await pkg.hint()                                  // how it is first shown, as its document of hints says (step 7)
//   const run = await pkg.openRun("run-id");          // the run's view and its array index; no array is read yet
//   await run.prepare(time);                          // read what the state at `time` needs
//   run.sample("track-id", time)                      // { status, value, label?, ... } of a phase or a quantity of one number
//   run.sample("track-id", time, "at", { member })    // { status, values, members, value?, member?, ... } of a quantity that lists members
//   run.vector("track-id", time)                      // { status, value: [x, y, z], ... } of a position, a direction or a vector quantity
//   run.entitiesAt("track-id", time)                  // { status, values, valid, ids, count, width, members?, ... } of a track of entities, every entity at once, typed
//   run.entitiesAt("track-id", time)                  // ... of a track of a population: { ..., ids: null, population, epoch, numbers } every member at once, typed
//   run.sample("track-id", time, "at", { entity: "bodies:17" })  // one member of a population's track, by its id, as an entity's
//   run.population("domain-id", time)                 // { status, epoch, count, of, numbers, birth_s, born, death_s, retired, parent, has_parent } typed
//   run.member("bodies:17", time)                     // { status, id, label, epoch, row, alive, birth_s, death_s, parent } of one member
//   run.population("joins", time)                     // ... and, of junctions (a large sheet's): { joins, fromEntity, toEntity, from, to, seam, has_seam } typed
//   run.member("joins:4", time)                       // ... and, of a junction: { from, to, seam } (each end a member's id or the constant entity)
//   run.surface("domain-id", time)                    // ... a large sheet's: { facePopulation: { population, epoch }, faceNumbers } (typed: face f's member)
//   run.tracks.get("mean-size").summary               // what a quantity recorded over a population summarises (frozen), or null; members: a distribution's bins { low, high }
//   run.pose("track-id", time)                        // { status, position, orientation, ... } of a pose
//   run.curve("track-id", time)                       // { status, points, valid, ids, s, epoch, ... } of a curve
//   run.materialFrames("track-id", time)              // { status, orientations, valid, ids, epoch, ... } of a curve's material frames
//   run.along("track-id", time)                       // { status, values, valid, ids, epoch, ... } of a quantity on a curve's points
//   run.surface("domain-id", time)                    // { status, epoch, vertexCount, faceCount, vertices, faceOffsets, faceVertices, flat, ... } of a surface, typed
//   run.onSurface("track-id", time)                   // { status, association, values, valid, ids, epoch, ... } of a quantity on a surface, typed
//   run.epoch("domain-id", time)                      // the epoch of a domain in force then
//   run.field("field-id", [x, y, z], time)            // { status, value, unit, epoch_id, form, origin } of a field given by a rule, at a place of its frame
//   run.frame("frame-id", time)                       // { available, position, orientation } in world coordinates
//   run.alive("entity-id", time)                      // whether the entity is alive then
//   run.junction("entity-id")                         // { id, from, to, intervals } of the junction the entity is, or null (run.junctions: all)
//
// There is no drawing here, and it runs in Node as it does in a browser. The reader plays what was recorded and
// nothing else: a value between samples is given only by the track's own declared policy, a missing value stays
// unavailable with its reason, nothing is interpolated across a change of a domain's epoch, and a time is compared as
// a 64-bit number with no slack. Each kind of domain is read by a class of its own (DomainReader, and one class for each
// kind, named in READERS); the values on a domain's elements come from one typed kernel (DomainReader.elementsAt).
//
// It reads the tracks and the domains of the contract at revision 2.0 (check.js, TRACKS and DOMAINS): it reads the
// formats @3, and names a package of an earlier revision (@2) as one that it no longer reads.

import { ArrayStore, sha256 } from "./arrays.js";
import { DOMAINS, TRACKS, axisLength, categoriesOf, checkComparisonRuns, checkComparisons, checkEvents, checkIndex, checkMachinePaths, checkManifest, placeOf, checkRefusedEntry, checkRefusedFile, checkRunEntry, checkView, elementAxis, entityPlaces, eventPlaces, facesWrong, givesRange, isEarlierRevision, liesOn, memberIdsWrong, membersOf, membersWrong, rangesWrong, standsIn, tableWrong, tablesWrong } from "./check.js";
import { openingOf } from "./comparisons.js";
import { HINTS, drawnLeft, exchangeLeft, fieldEntries, openingLeft, presentationHeld, presentationWrong, selectLeft, seriesLeft, trailsLeft } from "./presentation.js";
import { CAPABILITIES, LIMITS, MANIFEST_FILE, NAMES, ReplayProblem, cutSentence, folderOf, problemOf, isCount, joinPath, memberId, memberNumber, memberParts, nestsPast, own, ownValue, safePath, sameTime } from "./contract.js";
import { epochAt, valueAt } from "./fields.js";
import { ExchangeReader, verifyExchanges } from "./exchange_reader.js";
import { GridField, Pacer, gridCheck } from "./grid_reader.js";
import { bodyModelOf, declarationsOf, entitiesOfType, entriesOf, modelledBy, pairedEntries, physicalOf, sourceOf } from "./modelled.js";
import { IDENTITY, arc, arcInto, compose, composeInto, norm, phaseAttachment, phaseAttachmentInto, slerp } from "./math.js";

/** The capabilities this reader reads so far. A package that requires another is named and not played. A field given by
 *  a rule (field_rule@1) is read and evaluated (RunView.field), a field given on a grid (field_grid@1) is read from its
 *  arrays, bricked or not (array_bricks@1: RunView.field, fieldNeeds, prepareField, fieldBox, releaseField), and a
 *  population (populations@1) is read, its members' tables and the state of its tracks (RunView.population,
 *  RunView.entitiesAt, RunView.member); what draws any of them is the view's. */
export const SUPPORTED = Object.freeze(["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1", "rigid_pose@1", "position@1", "direction@1", "curve_geometry@1", "material_frames@1", "curve_quantity@1", "sheet_geometry@1", "surface_quantity@1", "lifetimes@1", "shape_forms@1", "quantity_members@1", "junctions@1", "field_rule@1", "populations@1", "field_grid@1", "array_bricks@1", "field_exchange@1", "body_model@1"]);
const INTERPOLATED = ["linear", "slerp", "phase_linear"];
const HELD = ["hold", "sample_only"]; // the policies under which a sample at a time breaks a track there
/** The codes that are notes, not problems: what needs an optional capability is left out, and a document of hints dropped. */
const NOTE_CODES = new Set(["capability.optional", "presentation.dropped"]);

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

/** Whether a JSON value holds a number that is not finite anywhere, nothing made (holds_infinite). */
function holdsInfinite(data) {
  if (Array.isArray(data)) return data.some(holdsInfinite);
  if (isObject(data)) return Object.values(data).some(holdsInfinite);
  return typeof data === "number" && !Number.isFinite(data);
}

/** Where a JSON value holds a number that is not finite: a literal too large for a 64-bit number (infinite_paths). */
function infinitePaths(data, at = null) {
  if (Array.isArray(data)) return data.flatMap((value, k) => infinitePaths(value, placeOf(at, "index", k)));
  if (isObject(data)) return Object.entries(data).flatMap(([key, value]) => infinitePaths(value, placeOf(at, "key", key)));
  return typeof data === "number" && !Number.isFinite(data) ? [at] : [];
}

/**
 * The lead's ruling of 9 December 2026: a number of JSON that is not finite (a literal too large for a 64-bit number) is
 * value.finite wherever a validator reads a number, and nothing more is said of that field. Each problem said of a field of
 * a document (or of an object that holds it) where such a number stands (`infinite`: document -> its data, where it holds
 * one) is said as value.finite in its place; what is said of another field stands. The tools' validator holds the same
 * (finite_said).
 */
const SEPARATOR = /[.[]/g;

/**
 * The fields of `fields` (sorted as < compares, each once) where a place of `places` (as its parts) stands or that hold
 * one: a place's words are the field, or begin with it and a dot or a bracket. The fields that begin with one string lie
 * together in sorted order, so each part of a place's words narrows them by a search, once however many places share the
 * part, and a field is found where it is the shortest left at a dot, a bracket or a place's end. A place's words are never
 * written whole: a long key over many places costs its length, not their product (F6 of the search), and each problem's
 * field is not held against each place (F13). The tools' validator holds the same (finite_under).
 */
function finiteUnder(places, fields) {
  const held = new Set(), narrowed = new Map(); // part -> [low, high, the length of its words]
  for (const place of places) {
    const chain = [];
    let at = place;
    while (at !== null && !narrowed.has(at)) {
      chain.push(at);
      at = at[0];
    }
    let [low, high, length] = at === null ? [0, fields.length, 0] : narrowed.get(at);
    for (let k = chain.length - 1; k >= 0; k--) {
      const [parent, kind, key] = chain[k], first = parent === null || parent[3];
      const words = kind === "index" ? `[${key}]` : first ? String(key) : `.${key}`;
      let begun = 0;
      for (const cut of words.matchAll(SEPARATOR)) {
        if (low >= high) break;
        [low, high] = narrowedBy(fields, low, high, length + begun, words.slice(begun, cut.index));
        begun = cut.index;
        if (low < high && fields[low].length === length + begun) held.add(fields[low]);
      }
      if (low < high) [low, high] = narrowedBy(fields, low, high, length + begun, words.slice(begun));
      length += words.length;
      narrowed.set(chain[k], [low, high, length]);
    }
    if (low < high && fields[low].length === length) held.add(fields[low]);
  }
  return held;
}

/** Of fields[low..high), which agree before `start`, those whose code units from it begin with `part`, as [low, high]. */
function narrowedBy(fields, low, high, start, part) {
  if (!part) return [low, high];
  const end = start + part.length;
  const search = (after) => {
    let lo = low, hi = high;
    while (lo < hi) {
      const middle = (lo + hi) >> 1, cut = fields[middle].slice(start, end);
      if (after ? cut <= part : cut < part) lo = middle + 1;
      else hi = middle;
    }
    return lo;
  };
  return [search(false), search(true)];
}

/** A problem's code, file and field as one key, each with its type, so that a key is equal where === held all three equal
 *  (F11 of the search; their values are words or null). */
const problemKey = (item) => JSON.stringify([item.code, item.file, item.field].map((part) => [typeof part, part]));

/**
 * Whether an entity is alive at a time, on a side, from a run's `lifeSpans()`: what `run.alive(entityId, time, side)`
 * says, compared here with no call of the run (the reader's speed round, point 3); null for a member of a population of
 * the run, whose life is its row of the table in force (`run.alive`, or memberSpans and memberAliveIn).
 */
export function aliveIn(spans, entityId, time, side = "at") {
  const parts = memberParts(entityId);
  if (parts && spans.populations.has(parts[0])) return null;
  if (!(side === "before" ? spans.start < time && time <= spans.end : spans.start <= time && time <= spans.end)) return false;
  const k = spans.index.get(entityId);
  if (k === undefined) return false;
  return side === "before" ? spans.birth[k] < time && time <= spans.death[k] : spans.birth[k] <= time && time < spans.death[k];
}

/**
 * Whether a member of a population is alive at a time, on a side, from its population's spans then (RunView.memberSpans)
 * and its row of them (memberRow): what `run.alive(memberId, time, side)` says, compared with no call of the run (the
 * reader's speed round, again). False where the spans are null or undefined (no epoch in force, as outside the run; a
 * table that cannot be read; one not read yet: `alive` says false of each) or the member is not in the table (row -1).
 */
export function memberAliveIn(spans, row, time, side = "at") {
  if (!spans || !(row >= 0)) return false;
  return side === "before" ? spans.birth[row] < time && time <= spans.death[row] : spans.birth[row] <= time && time < spans.death[row];
}

/**
 * A member's row of its population's spans (RunView.memberSpans): its place in the table in force, or -1 where the id is
 * no member of that population written the one way, or the table does not list it. A caller works it out once for each
 * member and each spans: they are the same object for as long as one table is in force.
 */
export function memberRow(spans, memberId) {
  const parts = spans ? memberParts(memberId) : null, number = parts && parts[0] === spans.population ? memberNumber(parts[1]) : null;
  return number === null ? -1 : standsIn(spans.numbers, number);
}

/**
 * Whether a declared entity lives at a time, from a run's spans (lifeSpans) at its place in them (RunView.lifePlacesOf):
 * what `lives` says, by the same comparisons, a null birth or death being -Infinity or Infinity there (the same answer at
 * every number; a time that is no number is asked of `lives` by the caller). `place` -1 is an entity whose life the run
 * does not record, which lives at no time.
 */
const livesIn = (spans, place, time, before) => place >= 0 && (before ? spans.birth[place] < time && time <= spans.death[place] : spans.birth[place] <= time && time < spans.death[place]);

export function finiteSaid(problems, infinite) {
  const asked = new Map(); // file -> the fields said of it (finiteUnder finds those over its places)
  for (const item of problems) {
    if (item.code === "value.finite" || !infinite.has(item.file) || typeof item.field !== "string") continue;
    if (!asked.has(item.file)) asked.set(item.file, new Set());
    asked.get(item.file).add(item.field);
  }
  // Each document's places found only here, one document at a time (C1 of the bounds round's search).
  const held = new Map([...asked].map(([file, fields]) => [file, finiteUnder(infinitePaths(infinite.get(file)), [...fields].sort())]));
  for (const item of problems) {
    const field = item.field;
    if (item.code === "value.finite" || typeof field !== "string" || !held.get(item.file)?.has(field)) continue;
    item.code = "value.finite";
    item.says = cutSentence(`${item.file}: ${field} holds a number of JSON that is not finite (too large for a 64-bit number), where a number is read.`);
  }
  return problems;
}

/**
 * A document's data, or undefined where it is not UTF-8 JSON. Every document is read for a path of a machine as it is
 * parsed, and for its numbers that are not finite (`infinite`, document -> its data where it holds one, where given: finiteSaid).
 */
function parse(buffer, file, add, field = null, infinite = null) {
  let data, text;
  try {
    // A byte order mark is kept, and is not JSON: a document that begins with one is refused, as the tools' validator does.
    text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(buffer);
    // O28 (the lead, 10 December 2026): a document nests at most 64 deep, found on its text before it is parsed, so that
    // no walk over it (a path of a machine, its numbers, the checks) recurses past it (nestsPast; the tools' validator
    // holds the same).
    if (nestsPast(text)) {
      add("json.invalid", `${file} nests deeper than ${LIMITS.depth}: a document nests at most ${LIMITS.depth} deep, and it is not read.`, file, field);
      return undefined;
    }
    data = JSON.parse(text);
  } catch (error) {
    add("json.invalid", `${file} is not UTF-8 JSON (${String(error?.message || error).split("\n")[0].slice(0, 120)}).`, file, field);
    return undefined;
  }
  checkMachinePaths(add, data, file);
  // A document that holds a number that is not finite is kept, its places found where a problem is said of it (C1 of the
  // bounds round's search: every place of every document kept for the whole check, 2.26 GB from 126 MB of 1e400).
  if (holdsInfinite(data)) infinite?.set(file, data);
  return data;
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
  const problems = [], notes = [], infinite = new Map();
  const add = (code, says, file = null, field = null) => (NOTE_CODES.has(code) ? notes : problems).push(problemOf(code, says, file, field));
  const raw = await readDocument(resolver, MANIFEST_FILE, LIMITS.manifest, add);
  const manifest = raw ? parse(raw, MANIFEST_FILE, add, null, infinite) : undefined;
  let level = manifest === undefined ? null : checkManifest(add, manifest);
  if (level === "source") {
    add("manifest.level", `${MANIFEST_FILE} is a source package: a viewer plays a play package, which tools/pack_replay.py makes of it.`, MANIFEST_FILE, "level");
    level = null;
  }
  const pkg = new ReplayPackage({ resolver, manifest: isObject(manifest) ? manifest : null, level, problems, notes, supports, infinite });
  // The document of hints, after the manifest and before any run's view, where the manifest names one (step 7).
  await pkg.readPresentation();
  return pkg;
}

export class ReplayPackage {
  constructor({ resolver, manifest, level, problems, notes, supports, infinite = new Map() }) {
    this.resolver = resolver;
    /** Each document read that holds a number that is not finite, by its path: its data (finiteSaid finds the places). */
    this.infinite = infinite;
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
    /** The picks an engine check refused, each the manifest's sound entry { run_id, case_id, file, documents }: no run, and no view. */
    this.refused = [];
    if (level) {
      const ids = new Set();
      const add = (code, says, file = null, field = null) => problems.push(problemOf(code, says, file, field));
      for (const [k, run] of manifest.runs.entries()) if (checkRunEntry(add, run, k, level, ids)) this.runs.push(run);
      // A run id stands once across runs and refused, and a refused pick's file lies in no run's folder.
      const folders = manifest.runs.filter((run) => safePath(run.view)).map((run) => folderOf(run.view)), files = new Set();
      for (const [k, entry] of (Array.isArray(manifest.refused) ? manifest.refused : []).entries()) if (checkRefusedEntry(add, entry, k, ids, folders, files)) this.refused.push(entry);
      // The parameters and the comparisons, from the manifest alone; what they say across the runs' views is held by the
      // whole check (checkPackage). The opening is read from the manifest alone too (comparisons.js).
      this.checked = checkComparisons(add, manifest, this.runs, this.refused);
    }
    /** The runs the view opens on, and the default opening run: { comparison, arms, run_id, unread } (comparisons.js), or null. */
    this.opening = level ? openingOf(manifest, this.runs, this.refused) : null;
    this.opened = new Map();
    /** The document of hints as read (readPresentation): null where the manifest names none. */
    this.presentation = null;
  }

  /**
   * The document of hints on how the package is first shown (revision 2.0, step 7; PRESENTATION.md), read where the
   * manifest names one: the manifest's `presentation` an object that names its file by a path inside the package, with
   * its exact bytes' length and digest; the file under its cap of 256 KiB, JSON, with no path of a machine. Each of
   * those is a problem, and fatal (answer 19): no hint is read from such a file. Then what it says is held (presentation.js,
   * presentationWrong): a breach of its meaning is the note presentation.dropped, and the document is dropped whole. Its
   * hinted time is held against its run's view by `hint`, which opens that run.
   */
  async readPresentation() {
    if (!this.level || !own(this.manifest, "presentation")) return;
    const entry = this.manifest.presentation, before = this.problems.length;
    const add = (code, says, file = null, field = null) => this.problems.push(problemOf(code, says, file, field));
    if (!(isObject(entry) && typeof entry.file === "string")) {
      add("manifest.field", `${MANIFEST_FILE}: presentation is not an object that names its document (file).`, MANIFEST_FILE, "presentation");
      this.presentation = { status: "unread", file: null };
      return;
    }
    const path = entry.file;
    if (!safePath(path)) {
      add("path.form", `${MANIFEST_FILE}: the presentation's file ${JSON.stringify(path)} is not a path inside the package.`, MANIFEST_FILE, "presentation.file");
      this.presentation = { status: "unread", file: path };
      return;
    }
    const raw = await readDocument(this.resolver, path, HINTS.limit, add, "presentation.file");
    const stated = ownValue(entry.documents, path) ?? null;
    if (!(isObject(stated) && isCount(stated.byte_length) && typeof stated.sha256 === "string")) add("document.missing", `${MANIFEST_FILE}: the presentation does not give the length and SHA-256 of ${path}.`, MANIFEST_FILE, "presentation.documents");
    else if (raw && (raw.byteLength !== stated.byte_length || (await sha256(raw)) !== stated.sha256)) add("document.digest", `${path} is not the ${stated.byte_length} bytes with the SHA-256 that ${MANIFEST_FILE} gives.`, path, "presentation.documents");
    const data = raw ? parse(raw, path, add, "presentation.file", this.infinite) : undefined;
    if (data === undefined || this.problems.length > before) {
      this.presentation = { status: "unread", file: path };
      return;
    }
    const { wrong, opened } = presentationWrong(data, this.manifest, this.runs, this.refused);
    this.presentation = { status: "read", file: path, document: data, opened, note: null, holding: null };
    if (wrong) this.dropPresentation(wrong);
  }

  /** Drop the document of hints whole, with its note (once). */
  dropPresentation(wrong) {
    const found = this.presentation;
    if (found.status === "dropped") return;
    found.status = "dropped";
    found.note = problemOf("presentation.dropped", `${found.file}: ${wrong}: the document is dropped whole, and the package plays as if it had none.`, found.file);
    this.notes.push(found.note);
  }

  /**
   * How the package is first shown, as its document of hints says (revision 2.0, step 7; PRESENTATION.md). A package
   * whose manifest names no document answers { status: "none" }, and opens as before (`opening`). Else one of:
   *   { status: "unread", file }   its file could not be had (a problem of the package, said in `problems`)
   *   { status: "dropped", file, note }   a breach of its meaning: the note presentation.dropped, and no hint
   *   { status: "read", file, says, opening, charts, presets }
   * `opening` is { comparison_id, arms, run_id, time_s, side, camera_preset_id, preset, centre_on, colour_by, fields,
   * left }: the arms as the opening shows them ({ case_id, run_id, refused }: run_ids' runs, a comparison's arms, or the
   * default opening's), run_id the run its time is held against, each hinted field or null (`fields` the ids of the fields
   * shown first, of either form), and `left` what each run shown cannot give of it ([{ run_id, says }]); and where the
   * document uses one of the four additions of 9 December 2026, `fields_drawn`, `exchange`, `trails_of` and `select`
   * (addedHint). Each chart is { chart_id, label, kind, known, series, opened, said,
   * left }, in the document's order and in the one form a chart is asked for in (src/charts/request.js): `known` false
   * where its kind is a word the table has not (drawn as the viewer's default, which `said` says), `opened` false past
   * the first 8 charts or for more than 8 series (listed, not opened: answer 22, item 8), and `left` what each run shown
   * cannot give of each series ([{ run_id, series, says }]). `presets` are the document's camera presets. It opens the run
   * a hinted time is held against, and the runs shown, and holds the time against that run's valid intervals: outside
   * them, the document is dropped.
   */
  async hint() {
    const found = this.presentation;
    if (!found) return { status: "none" };
    if (found.status === "unread") return { status: "unread", file: found.file };
    const viewOf = async (runId) => (await this.openRun(runId)).view;
    // Its time is held once, as a promise every call shares, so that no call answers for a document another drops.
    found.holding ??= (async () => {
      if (found.status !== "read") return;
      const wrong = await presentationHeld(found.document, this.manifest, this.runs, this.refused, viewOf);
      if (wrong) this.dropPresentation(wrong);
    })();
    await found.holding;
    if (found.status === "dropped") return { status: "dropped", file: found.file, note: found.note };
    const document = found.document, opened = found.opened, opening = own(document, "opening") ? document.opening : {};
    const shown = [];
    for (const arm of opened.arms) if (arm.run_id !== null && !shown.some((item) => item.run_id === arm.run_id)) shown.push({ run_id: arm.run_id, view: await viewOf(arm.run_id) });
    const presets = own(document, "camera_presets") ? document.camera_presets : [];
    const given = (key) => (own(opening, key) ? opening[key] : null);
    const charts = (own(document, "charts") ? document.charts : []).map((chart, place) => {
      const kind = ownValue(chart, "kind") ?? null, known = kind === null || HINTS.chart_kinds.includes(kind);
      const series = chart.series.map((one) => ({ track_id: one.track_id, entity_id: ownValue(one, "entity_id") ?? null, member_id: ownValue(one, "member_id") ?? null, worked: ownValue(one, "worked") ?? null }));
      const opens = place < HINTS.opened_charts && series.length <= HINTS.opened_series;
      const said = [];
      if (!known) said.push(`${JSON.stringify(kind)} is no kind of chart this reader knows (${HINTS.chart_kinds.join(", ")}): it is drawn as the viewer's default for what it charts.`);
      if (!opens) said.push(place >= HINTS.opened_charts ? `It is past the first ${HINTS.opened_charts} charts: listed, and not opened.` : `It has ${series.length} series, more than ${HINTS.opened_series}: listed, and not opened.`);
      const left = [];
      for (const { run_id: runId, view } of shown) for (const [k, one] of series.entries()) {
        const words = seriesLeft(one, view, known ? kind : null);
        if (words) left.push({ run_id: runId, series: k, says: words });
      }
      return { chart_id: chart.chart_id, label: ownValue(chart, "label") || null, kind: known ? kind : null, known, series, opened: opens, said, left };
    });
    const preset = presets.find((item) => item.preset_id === given("camera_preset_id")) ?? null;
    const left = shown.flatMap(({ run_id: runId, view }) => openingLeft(document, view).map((says) => ({ run_id: runId, says })));
    const entries = fieldEntries(opening);
    return {
      status: "read",
      file: found.file,
      says: own(document, "says") ? document.says : null,
      opening: { comparison_id: opened.comparison_id, arms: opened.arms.map((arm) => ({ ...arm })), run_id: opened.run_id, time_s: given("time_s"), side: given("side") ?? (given("time_s") === null ? null : "at"), camera_preset_id: given("camera_preset_id"), preset, centre_on: given("centre_on"), colour_by: given("colour_by"), fields: entries.map((entry) => entry.field_id), left, ...this.addedHint(opening, entries, shown) },
      charts,
      presets,
    };
  }

  /**
   * The four additions to an opening (PRESENTATION.md, "Added on 9 December 2026", approved by the lead on 10 December
   * 2026), as `hint` gives them, beside what the opening gave before: none of these keys where the document uses none of
   * the four, so that such a document answers as before, key for key. Else all four:
   *   fields_drawn  [{ field_id, drawn, said, left }] for each field shown first, in its order: `drawn` the ways it names
   *                 that this reader knows, in the table's order (slice, level, volume), or null where none stands and the
   *                 viewer's default does; `said` a sentence for each word it does not know (drawn as the default);
   *                 `left` each run shown that cannot take a way it names ([{ run_id, ways, says }]: drawn as the default)
   *   exchange      { track_id, entity_id, left } or null: the exchange shown first, for every body or for the one named
   *                 (entity_id null), and what each run shown cannot give of it ([{ run_id, says }])
   *   trails_of     { entity_id, left } or null: the trails of every body of that entity's type, or of every member of
   *                 that member's population, its own standing out
   *   select        { entity_id, left } or null: the part whose card is open first
   * Each run's `left` is said in `opening.left` too, as the rest of what a run cannot give of the opening is.
   */
  addedHint(opening, entries, shown) {
    const drawing = own(opening, "fields") && Array.isArray(opening.fields) && opening.fields.some(isObject);
    if (!(drawing || ["exchange", "trails_of", "select"].some((key) => own(opening, key)))) return {};
    const leftOf = (words) => shown.flatMap(({ run_id: runId, view }) => {
      const says = words(view);
      return says ? [{ run_id: runId, says }] : [];
    });
    const fieldsDrawn = entries.map((entry) => {
      const asked = Array.isArray(entry.drawn) ? entry.drawn : [], known = HINTS.drawn.filter((way) => asked.includes(way));
      const unknown = [...new Set(asked.filter((word) => !HINTS.drawn.includes(word)))];
      return {
        field_id: entry.field_id,
        drawn: known.length ? known : null,
        said: unknown.map((word) => `${JSON.stringify(word)} is no way of drawing a field this reader knows (${HINTS.drawn.join(", ")}): the field is drawn as the viewer's default.`),
        left: shown.flatMap(({ run_id: runId, view }) => {
          const found = drawnLeft(entry, view);
          return found ? [{ run_id: runId, ways: found.ways, says: found.says }] : [];
        }),
      };
    });
    const exchange = own(opening, "exchange") ? { track_id: opening.exchange.track_id, entity_id: ownValue(opening.exchange, "entity_id") ?? null, left: leftOf((view) => exchangeLeft(opening.exchange, view)) } : null;
    const trails = own(opening, "trails_of") ? { entity_id: opening.trails_of, left: leftOf((view) => trailsLeft(opening.trails_of, view)) } : null;
    const select = own(opening, "select") ? { entity_id: opening.select, left: leftOf((view) => selectLeft(opening.select, view)) } : null;
    return { fields_drawn: fieldsDrawn, exchange, trails_of: trails, select };
  }

  /**
   * One refused pick, by its run id: its document read, held to the length and the digest its entry gives, and checked.
   * Resolves to { run_id, case_id, reason }; throws the first ReplayProblem where the document cannot be had so.
   */
  async refusal(runId) {
    const entry = this.refused.find((item) => item.run_id === runId);
    if (!entry) throw new ReplayProblem("refused.field", `${MANIFEST_FILE} has no readable refused pick ${JSON.stringify(runId)}.`, MANIFEST_FILE, "refused");
    const problems = [];
    const found = await this.readRefusal(entry, (code, says, file = null, field = null) => problems.push(problemOf(code, says, file, field)));
    if (problems.length) throw new ReplayProblem(problems[0].code, problems[0].says, problems[0].file, problems[0].field);
    return found;
  }

  /** A refused pick's document, each problem said through `add`: { run_id, case_id, reason }, or null. */
  async readRefusal(entry, add) {
    const at = `refused[${this.manifest.refused.indexOf(entry)}]`, file = entry.file;
    // A document over the cap or not JSON is a refused pick's file that is not one: refused.file, as anything else wrong in it.
    const asRefusal = (code, ...rest) => add(code === "size.cap" || code === "json.invalid" ? "refused.file" : code, ...rest);
    const raw = await readDocument(this.resolver, file, LIMITS.json, asRefusal, `${at}.file`);
    const stated = ownValue(entry.documents, file) ?? null;
    if (!(isObject(stated) && isCount(stated.byte_length) && typeof stated.sha256 === "string")) add("document.missing", `${MANIFEST_FILE}: the refused pick ${JSON.stringify(entry.run_id)} does not give the length and SHA-256 of ${file}.`, MANIFEST_FILE, `${at}.documents`);
    else if (raw && (raw.byteLength !== stated.byte_length || (await sha256(raw)) !== stated.sha256)) add("document.digest", `${file} is not the ${stated.byte_length} bytes with the SHA-256 that ${MANIFEST_FILE} gives.`, file, `${at}.documents`);
    if (!raw) return null;
    const data = parse(raw, file, asRefusal, `${at}.file`, this.infinite);
    if (data === undefined || !checkRefusedFile(add, data, entry)) return null;
    return { run_id: entry.run_id, case_id: entry.case_id, reason: data.reason };
  }

  /** Whether nothing is wrong with what was read so far. */
  get readable() {
    return this.problems.length === 0;
  }

  /** The required capabilities this reader cannot play, by name: of the package, or of one run's view. */
  missing(required) {
    return (Array.isArray(required) ? required : []).filter((name) => own(CAPABILITIES, name) && !this.supports.has(name));
  }

  /**
   * Why the whole package cannot be played, in words; null where it can. A package of an earlier revision of the
   * contract (its format @2) is said to be one, and not only unreadable: this reader no longer reads it.
   */
  get blocked() {
    if (!this.level && isEarlierRevision(this.manifest)) return `This is a package of an earlier revision of the spatial replay (${this.manifest.format}, of revision 1.6 or 1.7), which this viewer no longer reads.`;
    if (!this.level) return "The package cannot be read.";
    const missing = this.missing(this.manifest.required_capabilities);
    return missing.length ? `This viewer does not play ${missing.join(", ")} yet, which the package requires.` : null;
  }

  /** Open one run: read and check its view and its index, held to the digests the manifest gives. No array is read. */
  /**
   * What made the package (revision 2.0, step 8; MODELLED_PARTS.md, answer 5), where the manifest's provenance.source has
   * one of the recorder's three forms: { form: "snapshot" | "checkout" | "producer", ... } (modelled.js, sourceOf), or null.
   */
  source() {
    return sourceOf(this.manifest);
  }

  /**
   * Two runs of a comparison of the kind `models`, their physical approximations of one id paired and the ones only one
   * run has (MODELLED_PARTS.md, answer 10; modelled.js, pairedEntries): { comparison, cases: [a, b], runs: [a, b],
   * paired, only }, the first run of each case opened. `cases` names two of the comparison's cases, in the order to set
   * them; absent, its first two. Null where the package names no comparison of that kind by the id, where `cases` are not
   * two of its own, or where one of them has no run (a case that is a refused pick alone).
   */
  async modelPairs(comparisonId, cases = null) {
    const comparison = (Array.isArray(this.manifest?.comparisons) ? this.manifest.comparisons : []).find((item) => isObject(item) && item.comparison_id === comparisonId);
    if (!(comparison && comparison.kind === "models" && Array.isArray(comparison.cases))) return null;
    const chosen = cases ?? comparison.cases.slice(0, 2);
    if (!(Array.isArray(chosen) && chosen.length === 2 && chosen[0] !== chosen[1] && chosen.every((id) => comparison.cases.includes(id)))) return null;
    const entries = chosen.map((caseId) => this.runs.find((run) => run.case_id === caseId));
    if (entries.some((entry) => !entry)) return null;
    const [a, b] = await Promise.all(entries.map((entry) => this.openRun(entry.run_id)));
    return { comparison: comparisonId, cases: [...chosen], runs: [a.id, b.id], ...pairedEntries(a.view, b.view) };
  }

  /**
   * A run opened: its view and its array index read and checked, once (a later call gives the same run). `evidence`:
   * "now" (as before), the document the view's provenance names (its evidence) read and held as every document is before
   * the run is given; or "later" (the reader's speed round, point 7), the run given without it, so that it can be placed
   * and its bodies drawn first, and the evidence read when `readEvidence` is asked, or by the run's whole check (verify)
   * before it says anything. What is said of the evidence is the same in the end (the same problems, word for word);
   * meanwhile `evidenceState` says "later" or "reading". The first call's choice holds for the run. A run that cannot be
   * played (`blocked`: it cannot be read, or it needs what this reader does not play) is never given with its evidence
   * left for later: its evidence is read before it is given, so that it says every problem the opening as before says,
   * in that order, and is blocked as that opening is (readRun).
   */
  openRun(runId, { evidence = "now" } = {}) {
    if (!this.opened.has(runId)) this.opened.set(runId, this.readRun(runId, { evidence }));
    return this.opened.get(runId);
  }

  /**
   * A run read (openRun). With its evidence "later", it is read first without it; where the run so read cannot be played
   * (`blocked`: a problem in its view, its index, its events or another document, no view or index, or a capability this
   * reader does not play), it is read again as before, its evidence with the rest, so that it says every problem the
   * opening as before says, in the same order, is blocked as that opening is, and is given with its evidence read
   * ("now"). Each document is fetched once for both: the second read takes the first's bytes (and its failures) as they
   * came, and fetches the evidence alone. A run that can be played is given as the first read made it, its evidence left
   * for later.
   */
  async readRun(runId, { evidence = "now" } = {}) {
    const entry = this.runs.find((run) => run.run_id === runId);
    if (!entry) throw new ReplayProblem("run.entry", `${MANIFEST_FILE} has no readable run ${JSON.stringify(runId)}.`, MANIFEST_FILE, "runs");
    if (evidence !== "later") return this.buildRun(entry, runId, "now", this.resolver);
    // The documents fetched while the run is opened, kept by path for the second read, and let go once it is given (the
    // evidence read later is fetched then, and kept by no one here).
    const reads = new Map();
    let opening = true;
    const documents = {
      kind: this.resolver.kind,
      read: (path, options) => {
        if (!opening) return this.resolver.read(path, options);
        if (!reads.has(path)) reads.set(path, this.resolver.read(path, options));
        return reads.get(path);
      },
    };
    try {
      const run = await this.buildRun(entry, runId, "later", documents);
      if (!run.blocked || !run.evidenceLater) return run;
      return await this.buildRun(entry, runId, "now", documents);
    } finally {
      opening = false;
      reads.clear();
    }
  }

  /** A run read from its documents (`documents`, a resolver of them), its evidence "now" or "later" (readRun). */
  async buildRun(entry, runId, evidence, documents) {
    const problems = [], notes = [];
    // A problem said of a track's rows against its segment's declared times is kept by that segment (check.js, its head).
    const rowsHeld = new Map();
    const add = (code, says, file = null, field = null, more = null) => {
      const item = problemOf(code, says, file, field);
      (NOTE_CODES.has(code) ? notes : problems).push(item);
      if (more?.rowsOf) rowsHeld.set(item, more.rowsOf);
    };
    const at = `runs[${this.manifest.runs.indexOf(entry)}]`;
    const listed = isObject(entry.documents) ? entry.documents : {};
    // Documents known to be needed are asked for together; each is held, parsed and said in its turn, as if read one by one.
    const coming = new Map();
    const ask = (paths) => {
      for (const path of paths) if (!coming.has(path)) coming.set(path, documents.read(path, { limit: LIMITS.json })), coming.get(path).catch(() => {});
    };
    const asked = { read: (path, options) => coming.get(path) ?? documents.read(path, options) };
    const held = async (path) => {
      const raw = await readDocument(asked, path, LIMITS.json, add, `${at}.documents`);
      const stated = ownValue(listed, path);
      if (!(isObject(stated) && isCount(stated.byte_length) && typeof stated.sha256 === "string")) {
        add("document.missing", `${MANIFEST_FILE}: the run ${JSON.stringify(runId)} does not give the length and SHA-256 of ${path}.`, MANIFEST_FILE, `${at}.documents`);
        return raw;
      }
      if (raw && (raw.byteLength !== stated.byte_length || (await sha256(raw)) !== stated.sha256)) add("document.digest", `${path} is not the ${stated.byte_length} bytes with the SHA-256 that ${MANIFEST_FILE} gives.`, path, `${at}.documents`);
      return raw;
    };
    ask([entry.view, entry.replay]);
    const viewRaw = await held(entry.view), indexRaw = await held(entry.replay);
    const view = viewRaw ? parse(viewRaw, entry.view, add, `${at}.view`, this.infinite) : undefined;
    const indexData = indexRaw ? parse(indexRaw, entry.replay, add, null, this.infinite) : undefined;
    const index = indexData === undefined ? null : checkIndex(add, indexData, entry.replay, runId, entry.view);
    const parameterIds = new Set((Array.isArray(this.manifest.parameters) ? this.manifest.parameters : []).filter((item) => isObject(item) && typeof item.parameter_id === "string").map((item) => item.parameter_id));
    const read = view === undefined ? null : checkView(add, view, index, entry.view, runId, { example: own(this.manifest, "example"), asked: this.manifest.required_capabilities, parameterIds, given: ownValue(entry, "parameters") ?? null });
    // Every other JSON document the view names is held to the manifest too; a reader reads none that is not listed. The
    // evidence, where it is asked for later, is read then (readEvidence): not here.
    const reference = read && typeof view.provenance?.reference === "string" ? view.provenance.reference : null;
    const later = evidence === "later" && reference !== null && reference !== view.events && joinPath(folderOf(entry.view), reference) !== null;
    const beside = new Map();
    const names = namedDocuments(view).filter((name) => !(later && name === reference));
    ask(names.map((name) => joinPath(folderOf(entry.view), name)).filter(Boolean));
    for (const name of names) {
      const path = joinPath(folderOf(entry.view), name);
      if (path) beside.set(name, { path, raw: await held(path) });
      else add("path.form", `${entry.view}: ${JSON.stringify(name)} is not a path inside the package.`, entry.view);
    }
    // Each document the view names is parsed once, where the view can be read, and so read for a path of a machine.
    const parsed = new Map();
    const document = (name, field) => {
      const found = beside.get(name);
      if (!found?.raw) return undefined;
      if (!parsed.has(found.path)) parsed.set(found.path, parse(found.raw, found.path, add, field, this.infinite));
      return parsed.get(found.path);
    };
    // The run's events: the view's own list, or the file it names.
    let events = [], eventsFile = entry.view;
    if (read && Array.isArray(view.events)) events = view.events;
    else if (read && typeof view.events === "string" && beside.get(view.events)?.raw) {
      eventsFile = beside.get(view.events).path;
      const data = document(view.events, "events");
      if (isObject(data) && data.run_id === runId && Array.isArray(data.events)) events = data.events;
      else if (data !== undefined) add("events.file", `${eventsFile} is not an object with the run's id (${JSON.stringify(runId)}) and a list of events.`, eventsFile);
    }
    // The document its provenance names (its evidence): read as JSON, as every document is, though nothing of it is drawn.
    if (reference !== null && !later) document(reference, "provenance.reference");
    // A run with an event needs the reader of events (section 5.6).
    const required = Array.isArray(view?.required_capabilities) ? view.required_capabilities : [];
    if (read && events.length && !required.includes(NAMES.events_capability)) add("capability.undeclared", `${entry.view}: the run has ${events.length} events, which need ${NAMES.events_capability}, and the run does not require it.`, entry.view, "required_capabilities");
    const sound = read ? checkEvents(add, events, eventsFile, view, read) : [];
    // A member's id among an event's entities, written the one way (revision 2.0, step 5); its number against its
    // population's tables is held by the whole check (RunView.verify).
    if (read) for (const [field, words] of memberIdsWrong(eventPlaces(events), read.populations)) add("entity.id", `${eventsFile}: ${field} ${words}.`, eventsFile, field);
    const store = index ? new ArrayStore({ index: indexData, file: entry.replay, resolver: this.resolver }) : null;
    const run = new RunView({ pkg: this, entry, view: isObject(view) ? view : null, index, read, store, problems, notes, rowsHeld, events: { all: events, sound, file: eventsFile } });
    // The evidence left for later: read, held to the manifest and parsed as above, its problems said in the run's list.
    if (later) {
      run.evidenceLater = async () => {
        const path = joinPath(folderOf(entry.view), reference);
        beside.set(reference, { path, raw: await held(path) });
        document(reference, "provenance.reference");
        return { status: "read" };
      };
    }
    return run;
  }
}

const UNAVAILABLE = (reason) => ({ status: "unavailable", reason });
const MASKED = "This sample is missing from the run.";
const NOT_ALIVE = "The entity is not alive at this time.";

/**
 * The numbers of one entity (or one element) in one row of each array of a track: 1 for a scalar, 3 for xyz, 4 for
 * xyzw, and for a quantity that lists members, its number of members. A track whose members cannot be had has none
 * (0): it has no entry the reader reads (check.js).
 */
function layoutOf(track) {
  const { arrays } = TRACKS[track.kind](track);
  return Object.fromEntries(Object.entries(arrays).map(([role, want]) => [role, want.axes.slice(1).reduce((width, axis) => width * (axisLength(axis, track, null) ?? 0), 1)]));
}

/** A quantity's members as the reader gives them: a frozen list of { member_id, label }, the same at every call; null
 *  where it lists none, or lists them where it cannot have them (and then no entry of it is read). A distribution's bins
 *  (revision 2.0, step 5) give `low` and `high` too: a member is the bin [low, high). */
function membersList(track) {
  if (membersOf(track) === null || membersWrong(track)) return null;
  const binned = track.quantity.summary?.statistic === "distribution";
  return Object.freeze(track.quantity.members.map((member) => Object.freeze({ member_id: member.member_id, label: member.label, ...(binned ? { low: member.low, high: member.high } : {}) })));
}

/** What a quantity recorded over a population summarises (revision 2.0, step 5), as the reader gives it: a frozen copy of
 *  its `summary` ({ population_id, statistic, of_track_id?, q?, where? }), the run's statement, read as given; null where
 *  it gives none. Whether it is the contract's is held by the validators (quantity.summary). */
function summaryOf(track) {
  const summary = track.kind === "quantity" ? track.quantity?.summary : undefined;
  return summary && typeof summary === "object" ? Object.freeze(structuredClone(summary)) : null;
}

const LOADING = Object.freeze({ status: "loading" });
const BEFORE_MISSING = "The sample before this time is missing from the run, and an older value is not held on past it.";
const BESIDE_MISSING = "A sample beside this time is missing from the run, so no value is given between the two.";
const OPPOSITE = "The two saved directions are opposite: no one arc joins them, so no value is given between them.";

/**
 * One domain of a run, opened for reading (sections 8.2 to 8.5): its epochs, the epoch in force at a time, its static
 * arrays read whole through the run's store, and the values of a track on its elements at a time and a side, every
 * element at once (`elementsAt`, the one kernel every kind reads with). A kind adds what differs (CurveReader,
 * SurfaceReader), and READERS names the class of each. `checked` is the domain as check.js held it (its Domain).
 */
class DomainReader {
  constructor(run, checked) {
    this.run = run;
    this.checked = checked;
    this.id = checked.id;
    this.entity = checked.entity;
    this.frame = checked.frame;
    /** Its epochs, in time order, as the view gives them. */
    this.epochs = checked.data.epochs;
    /** Each static array read whole (its id -> its values), held once it is read. */
    this.wholes = new Map();
    /** Each entry's buffers for its values between two samples, made once and used again at every such time. */
    this.buffers = new Map();
  }

  /**
   * The epoch in force at a time, on a side: the one whose [start_s, end_s) holds it (the last's null end is the run's
   * end); on the side `before`, the one that runs up to it. Null where none is, outside the run.
   */
  epochAt(time, side = "at") {
    const run = this.run;
    if (side === "before" ? !(run.start < time && time <= run.end) : !(run.start <= time && time <= run.end)) return null;
    for (const epoch of this.epochs) {
      const end = epoch.end_s ?? Infinity;
      if (side === "before" ? epoch.start_s < time && time <= end : epoch.start_s <= time && time < end) return epoch;
    }
    return null;
  }

  /**
   * A static array read whole: the store's own typed view of its one chunk (a static array is one chunk: check.js), or
   * undefined while its resource is not read (put in `needs`). Once read it is held, and a later call costs nothing.
   */
  whole(id, needs = null, keep = null) {
    const held = this.wholes.get(id);
    if (held) return held;
    const store = this.run.store, resource = store.resourceOf(id, 0);
    if (!store.isRead(resource)) return needs?.add(resource), undefined;
    keep?.add(resource);
    const values = store.chunk(id, 0);
    this.wholes.set(id, values);
    return values;
  }

  /** Put in `needs` the resources of the static arrays of the epoch in force at a time that are not held yet (those read in
   *  `keep`). A static array once read whole is held here, and needs no resource again. */
  touch(time, side, needs, keep) {
    const epoch = this.epochAt(time, side), arrays = epoch ? this.checked.statics.get(epoch.epoch_id) : null;
    for (const id of Object.values(arrays ?? {})) if (id && !this.wholes.has(id)) for (const chunk of this.run.store.descriptor(id).chunks) (this.run.store.isRead(chunk.resource) ? keep : needs).add(chunk.resource);
  }

  /** What the whole check holds of the static arrays of every epoch, each read whole (RunView.verify). */
  verify() {}

  /** What the whole check holds of a track's entry beyond its rows, read whole (RunView.verify): a kind's static arrays of an entry. */
  verifyEntry() {}

  /** What the whole check holds of the rows of a track's entry on this domain, read whole (RunView.verify, as its rows
   *  are held): `values` by role, typed, its mask as `validity` where it has one. A kind may hold more of them. */
  verifyRows() {}

  /** The buffers of an entry for its values between two samples: { values, valid }, made once for its number of elements. */
  buffersOf(entry, length, count) {
    let found = this.buffers.get(entry);
    if (!found) this.buffers.set(entry, (found = { values: new Float64Array(length), valid: new Uint8Array(count) }));
    return found;
  }

  /**
   * One row of a track's entry for every element at once: { values, mask }, typed views over the store's chunks with no
   * copy (mask null where the entry has none); undefined while a resource is not read. A categorical value is held to
   * its quantity's names when its row is first read (a masked one is exempt).
   */
  rowOf(track, entry, row, needs, keep) {
    const values = this.run.rowView(entry.arrays[track.role], row, entry.count * track.layout[track.role], needs, keep);
    const mask = entry.arrays.validity ? this.run.rowView(entry.arrays.validity, row, entry.count, needs, keep) : null;
    if (values === undefined || mask === undefined) return undefined;
    if (track.categories) {
      const seen = (entry.categorized ??= new Set());
      if (!seen.has(row)) {
        for (let k = 0; k < entry.count; k += 1) if ((!mask || mask[k]) && !Object.hasOwn(track.categories, String(values[k]))) this.run.categoryRow(track, entry, values[k]);
        seen.add(row);
      }
    }
    return { values, mask };
  }

  /**
   * The values of a track on this domain's elements at a time and a side, every element at once, each by the track's own
   * declared policy: what `RunView.evaluate` gives an entity, for all the elements of the entry's epoch together.
   *   { status, sampleTime, nextTime?, row, segment, policy?, epoch, ids, count, width, values, valid, members? }
   * `values` holds `width` numbers for each element, `valid` 1 where an element is given. A quantity that lists members
   * gives them as `members` (its list of { member_id, label }, the same at every call), and `width` is their number: an
   * element's numbers are its members', in the list's order, given or missing together. On a saved or a held sample
   * both are typed views over the store's own chunks; between two samples they are the entry's own buffers, written
   * anew at each call (a caller that keeps them copies them). An element masked in a sample used is not given, and
   * where none is the status is `unavailable` with the first element's reason. Unavailable or loading before an entry
   * is reached: { status, reason } alone.
   */
  elementsAt(track, time, side = "at", needs = null, keep = null) {
    const found = this.run.whereIs(track, time, side, track.entities[0], needs, keep);
    if (found.result) return found.result;
    const { segment, entry, where } = found, how = entry.policy[track.role];
    const exact = where.next === undefined, terminal = segment.leftLimit && where.row === segment.rows - 1;
    // On a sample on the side `before`, a held value's limit from the left is the sample before; but a segment's
    // left-limit sample is itself the limit from the left at its time, and is read as it is (section 9.3).
    if (exact && side === "before" && how === "hold" && where.row > 0 && !terminal) {
      const prior = this.rowOf(track, entry, where.row - 1, needs, keep);
      return prior ? this.given(track, entry, segment, "held", where.row - 1, undefined, prior, MASKED) : LOADING;
    }
    const first = this.rowOf(track, entry, where.row, needs, keep);
    if (!first) return LOADING;
    if (exact) return this.given(track, entry, segment, "saved", where.row, where.time0, first, MASKED);
    if (how === "sample_only") return this.none(track, entry, segment, "Values exist only at the saved samples.");
    if (how === "hold") return this.given(track, entry, segment, "held", where.row, where.time0, first, BEFORE_MISSING);
    if (where.time1 - where.time0 > entry.policy.max_gap_s) return this.none(track, entry, segment, "The saved samples here are further apart than the track allows a value between them.");
    const second = this.rowOf(track, entry, where.next, needs, keep);
    if (!second) return LOADING;
    // Between two samples: each element given in both, by the policy (a quaternion by the shorter arc, a direction by
    // its great arc, a number or a vector linearly), into the entry's buffers.
    const width = track.layout[track.role], count = entry.count, { values, valid } = this.buffersOf(entry, count * width, count);
    const a = first.values, b = second.values, u = where.u, ma = first.mask, mb = second.mask, turning = how === "slerp";
    let any = false;
    for (let k = 0, at = 0; k < count; k += 1, at += width) {
      if ((ma !== null && ma[k] === 0) || (mb !== null && mb[k] === 0)) {
        valid[k] = 0;
        continue;
      }
      if (turning) {
        // Only a curve's material frames turn: a few points, each its own small arc.
        const turned = width === 4 ? slerp(a.subarray(at, at + width), b.subarray(at, at + width), u) : arc(a.subarray(at, at + width), b.subarray(at, at + width), u);
        if (!turned) {
          valid[k] = 0;
          continue;
        }
        values.set(turned, at);
      } else for (let c = at, stop = at + width; c < stop; c += 1) values[c] = a[c] + u * (b[c] - a[c]);
      valid[k] = 1;
      any = true;
    }
    // Where no element is given, the first one's reason: missing beside this time, or two opposite directions.
    if (!any) return this.none(track, entry, segment, (ma !== null && ma[0] === 0) || (mb !== null && mb[0] === 0) ? BESIDE_MISSING : OPPOSITE);
    const out = this.result(track, entry, segment, "interpolated", where.row, where.time0, values, valid);
    out.nextTime = where.time1;
    out.policy = how;
    return out;
  }

  /** The one object `elementsAt` gives: the status, the row, the entry's epoch and elements, and the values. */
  result(track, entry, segment, status, row, sampleTime, values, valid) {
    const out = { status, row, segment: segment.id, epoch: entry.epoch, ids: entry.ids, count: entry.count, width: track.layout[track.role], values, valid };
    if (sampleTime !== undefined) out.sampleTime = sampleTime;
    if (track.members) out.members = track.members; // `width` is then its number of members
    return out;
  }

  /** What `elementsAt` gives where no element is given: unavailable with its reason, and the entry's epoch and elements. */
  none(track, entry, segment, reason) {
    const out = this.result(track, entry, segment, "unavailable", undefined, undefined, null, null);
    out.reason = reason;
    return out;
  }

  /** A row read at a sample, as `elementsAt` gives it: its values and its mask (all given where it has none), or none
   *  given, with `masked` as the reason, where every element is masked. */
  given(track, entry, segment, status, row, sampleTime, { values, mask }, masked) {
    const valid = mask ?? onesOf(entry.count);
    for (let k = 0; k < entry.count; k += 1) if (valid[k] !== 0) return this.result(track, entry, segment, status, row, sampleTime, values, valid);
    return this.none(track, entry, segment, masked);
  }

  /**
   * A track on this domain's elements at a time as lists: `ids` (a copy), `epoch`, `segment`, `valid` (true or false for
   * each element) and `values` (each element's numbers as a list, or null where it is not given), with the statuses of
   * `RunView.sample`; where no element is given, `unavailable` with the reason of the first. What `along`, `curve` and
   * `materialFrames` give, made from `elementsAt`.
   */
  listAt(track, time, side, needs, keep) {
    const found = this.elementsAt(track, time, side, needs, keep);
    if (found.count === undefined) return found; // loading, or unavailable before an entry is reached
    const { values, valid, width, count, ids, epoch, segment, ...status } = found;
    const list = Array.from({ length: count }, (_, k) => (valid && valid[k] !== 0 ? Array.from(values.subarray(k * width, (k + 1) * width)) : null));
    const shared = { ids: ids && [...ids], epoch, segment, valid: list.map((item) => item !== null), values: list };
    if (status.status === "unavailable") return { ...UNAVAILABLE(status.reason), ...shared };
    return { ...status, ...shared };
  }
}

/** A Uint8Array of `count` ones, made once for each count and shared: the mask of an entry that has none. */
const ONES = new Map();
function onesOf(count) {
  let ones = ONES.get(count);
  if (!ones) ONES.set(count, (ones = new Uint8Array(count).fill(1)));
  return ones;
}

/**
 * A material curve, opened (section 8.2): its points in each epoch, whose ids its curve track's arrays list, with their
 * material coordinates (a static array of the curve's entry, strictly increasing; none where the coordinate is the
 * point's index).
 */
class CurveReader extends DomainReader {
  constructor(run, checked) {
    super(run, checked);
    this.materials = new Map(); // a curve entry's material coordinates -> its values, held to the contract when first read
  }

  /**
   * A curve at a time, from its track: the lists `listAt` gives, with `points` and `s`, each point's material coordinate
   * (null where the coordinate is the point's index).
   */
  curve(track, time, side, needs, keep) {
    const { values, ...found } = this.listAt(track, time, side, needs, keep);
    if (!values) return found;
    const s = this.material(track, track.entries.get(found.segment), needs, keep);
    if (s === undefined) return LOADING;
    return { ...found, points: values, s: s && Array.from(s) };
  }

  /**
   * The material coordinates of a curve's entry, read whole and held to the contract (strictly increasing; a normalized
   * one from 0 to 1): a typed array, null where the coordinate is the point's index, or undefined while it is not read
   * (what it needs is put in `needs`).
   */
  material(track, entry, needs = null, keep = null) {
    const id = entry?.statics?.material;
    if (!id) return null;
    if (this.materials.has(id)) return this.materials.get(id);
    const values = this.whole(id, needs, keep);
    if (values === undefined) return undefined;
    const coordinate = track.declared.material.coordinate, increasing = values.every((value, n) => n === 0 || value > values[n - 1]);
    if (!increasing || (coordinate === "normalized" && !values.every((value) => value >= 0 && value <= 1))) throw new ReplayProblem("curve.material", `${this.run.entry.view}: the material coordinates ${JSON.stringify(id)} of the curve track ${JSON.stringify(track.id)} ${increasing ? "are normalized and leave the range from 0 to 1" : "do not increase strictly"}.`, this.run.entry.view, `${entry.at}.arrays.material`);
    this.materials.set(id, values);
    return values;
  }

  verifyEntry(track, entry) {
    if (entry.statics?.material) this.material(track, entry);
  }
}

/**
 * A surface of polygons, opened (sheet_geometry@1): in each epoch what joins what (face_offsets and face_vertices, read
 * whole through the store and held to the contract once, in one pass, when they are first read), the ids of its vertices
 * and faces and the entity of each face where the epoch gives them, and its vertices: the epoch's static array, or where
 * the surface moves, the values of its track of kind surface at a time, by the track's own policy (elementsAt).
 */
class SurfaceReader extends DomainReader {
  constructor(run, checked) {
    super(run, checked);
    /** Whether the surface says it is flat (its `flat` is true): every vertex of every epoch, static or sampled and not
     *  masked, at one height in its frame, held by the whole check (heights). */
    this.flat = checked.data.flat === true;
    /** The height of the first vertex the whole check held, and whether one at another height was said. */
    this.height = null;
    this.unflat = false;
    /** Each epoch's faces once read: { faceOffsets, faceVertices } held to the contract, or { problem } where they break
     *  it (said once, and given as unavailable from then on). */
    this.faces = new Map();
    /** Each epoch's surface that does not move, once read: a frozen result, the same object at every call. */
    this.fixed = new Map();
    /** Each epoch's track of kind surface, where the surface moves in it: its reader's track, found once. */
    this.moving = new Map();
  }

  /** The track of kind surface whose entries name an epoch (its reader's track), or null: found once, by declaration. */
  movingOf(epoch) {
    if (!this.moving.has(epoch.epoch_id)) {
      const kind = this.checked.constructor.MOVING;
      const found = [...this.run.tracks.values()].find((track) => track.kind === kind && track.domain === this && Array.isArray(track.declared.segments) && track.declared.segments.some((entry) => isObject(entry) && entry.topology_epoch === epoch.epoch_id));
      this.moving.set(epoch.epoch_id, found ?? null);
    }
    return this.moving.get(epoch.epoch_id);
  }

  /** The ids of an epoch's static arrays whose form is sound (check.js), by role. */
  arraysOf(epoch) {
    return this.checked.statics.get(epoch.epoch_id) ?? {};
  }

  /**
   * A large sheet's epoch (revision 2.0, step 5): { facePopulation, faceNumbers } where the epoch names the population its
   * faces are the members of and the validators hold it so (check.js, checkFaces), `facePopulation` { population, epoch }
   * and `faceNumbers` that epoch's table's own column of numbers (face f is the member <population>:<faceNumbers[f]>), or
   * null where its table cannot be read; both null where the epoch names none. undefined while the table is not read (put
   * in `needs`). Nothing is made for a face.
   */
  facesFrom(epoch, needs = null, keep = null) {
    const k = this.epochs.indexOf(epoch), named = this.checked.faceEpochs.get(k);
    if (!named) return { facePopulation: null, faceNumbers: null };
    const population = this.run.populations.get(named.name), theirs = population?.epochOf(named.epochId);
    const table = theirs ? population.tableOf(theirs, needs, keep) : null;
    if (table === undefined) return undefined;
    return { facePopulation: Object.freeze({ population: named.name, epoch: named.epochId }), faceNumbers: table ? table.numbers : null };
  }

  /**
   * What joins what in an epoch: { faceOffsets, faceVertices }, read whole through the store and held to the contract
   * once, in one pass (facesWrong); undefined while a resource is not read (put in `needs`). Throws the ReplayProblem
   * where they break the contract, at every call.
   */
  facesOf(epoch, needs = null, keep = null) {
    const held = this.faces.get(epoch.epoch_id), ids = this.arraysOf(epoch);
    if (held?.problem) throw held.problem;
    if (held) return held;
    const faceOffsets = this.whole(ids.face_offsets, needs, keep), faceVertices = this.whole(ids.face_vertices, needs, keep);
    if (faceOffsets === undefined || faceVertices === undefined) return undefined;
    const wrong = facesWrong(faceOffsets, faceVertices, epoch.vertex_count);
    if (wrong) {
      const problem = new ReplayProblem("surface.faces", `${this.run.entry.view}: the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)} does not say what joins what: ${wrong}.`, this.run.entry.view, `${this.checked.at}.epochs[${this.epochs.indexOf(epoch)}].arrays`);
      this.faces.set(epoch.epoch_id, { problem });
      throw problem;
    }
    const faces = { faceOffsets, faceVertices };
    this.faces.set(epoch.epoch_id, faces);
    return faces;
  }

  /**
   * The surface at a time, on a side: the epoch in force and its { status, epoch, vertexCount, faceCount, vertices,
   * valid, faceOffsets, faceVertices, vertexIds, faceIds, faceEntityIds, facePopulation, faceNumbers, flat } (a large
   * sheet's faces: facesFrom), `flat` whether the surface says it is
   * flat (every vertex at one height in its frame, held by the whole check). `vertices` holds three numbers for each vertex
   * in the domain's frame, and `faceOffsets` and `faceVertices` what joins what: face f's vertices, by their places, are
   * faceVertices[faceOffsets[f]] up to faceVertices[faceOffsets[f + 1]]. All are typed arrays read through the store;
   * an id list is null where the epoch gives none. A surface that does not move has the status `static` and `valid`
   * null, and is the same object at every call within its epoch: nothing is made for a call. Where it moves, its vertices
   * are its track's at the time, by the track's policy, with that status (saved, held or interpolated), `sampleTime` and
   * the rest of what elementsAt gives, `valid` 1 for each vertex given and `track` the track's id: one object a call,
   * its vertices typed views over the store on a sample and the track's own buffer between two.
   */
  surfaceAt(time, side, needs, keep) {
    const epoch = this.epochAt(time, side);
    if (!epoch) return UNAVAILABLE("The surface has no epoch at this time.");
    const ids = this.arraysOf(epoch), fixed = own(epoch.arrays, "vertices"), track = fixed ? null : this.movingOf(epoch);
    if (!ids.face_offsets || !ids.face_vertices || (fixed ? !ids.vertices : !track)) return UNAVAILABLE("The arrays of the surface's epoch at this time cannot be read.");
    const faces = this.facesOf(epoch, needs, keep), members = this.facesFrom(epoch, needs, keep);
    if (!fixed) {
      const found = this.elementsAt(track, time, side, needs, keep);
      if (faces === undefined || members === undefined || found.status === "loading") return LOADING;
      if (found.count === undefined || !found.values || found.epoch !== epoch.epoch_id) return found.count === undefined ? found : UNAVAILABLE(found.reason ?? "The surface's track has no vertices in this epoch at this time.");
      found.vertexCount = epoch.vertex_count;
      found.faceCount = epoch.face_count;
      found.vertices = found.values;
      found.faceOffsets = faces.faceOffsets;
      found.faceVertices = faces.faceVertices;
      found.vertexIds = epoch.vertex_ids ?? null;
      found.faceIds = epoch.face_ids ?? null;
      found.faceEntityIds = epoch.face_entity_ids ?? null;
      found.facePopulation = members.facePopulation;
      found.faceNumbers = members.faceNumbers;
      found.track = track.id;
      found.flat = this.flat;
      return found;
    }
    const vertices = this.whole(ids.vertices, needs, keep);
    if (faces === undefined || vertices === undefined || members === undefined) return LOADING;
    let surface = this.fixed.get(epoch.epoch_id);
    if (!surface) this.fixed.set(epoch.epoch_id, (surface = Object.freeze({ status: "static", epoch: epoch.epoch_id, vertexCount: epoch.vertex_count, faceCount: epoch.face_count, vertices, valid: null, ...faces, vertexIds: epoch.vertex_ids ?? null, faceIds: epoch.face_ids ?? null, faceEntityIds: epoch.face_entity_ids ?? null, ...members, flat: this.flat })));
    return surface;
  }

  verify() {
    // Each epoch's arrays whose form is sound, read whole: what joins what, and the values of its static vertices (and,
    // where the surface says it is flat, their heights). An array whose resource could not be read is said with the
    // resource.
    for (const [k, epoch] of this.epochs.entries()) {
      const ids = this.arraysOf(epoch);
      for (const read of [() => ids.face_offsets && ids.face_vertices && this.facesOf(epoch), () => ids.vertices && this.heights(this.whole(ids.vertices), null, `${this.checked.at}.epochs[${k}].arrays.vertices`)]) {
        try {
          read();
        } catch (error) {
          if (!(error instanceof ReplayProblem)) throw error;
          this.run.note(error);
        }
      }
    }
    this.verifyFaces();
  }

  /**
   * A large sheet's faces (revision 2.0, step 5), once its populations' tables are read (after RunView.verify holds them):
   * each epoch that names a held population, held against its declaration (check.js, checkFaces), has every member of the
   * table it names alive throughout it, as a face's declared entity is (surface.entities); then the face ids across the
   * epochs, a face's entity read from its population's table (checkFaceIds). Where no epoch names a population, the face
   * ids were held with the declarations. The tools' validator holds the same (check_faces).
   */
  verifyFaces() {
    const checked = this.checked;
    if (!checked.facePopulations.size) return;
    const members = new Map(), end = this.run.read?.end ?? null, file = this.run.entry.view;
    for (const [k, { name, epochId }] of [...checked.faceEpochs].sort(([a], [b]) => a - b)) {
      const population = this.run.populations.get(name), table = population?.held ? population.tables.get(epochId) : null;
      if (!table) continue; // the population's own problems are said of it
      const epoch = this.epochs[k], start = epoch.start_s, limit = epoch.end_s ?? end;
      let row = 0;
      for (; row < table.count; row += 1) {
        const { birth_s: birth, death_s: death } = PopulationReader.lifeAt(table, row);
        if (!((birth === null || birth <= start) && (death === null || limit === null || death >= limit))) break;
      }
      if (row < table.count) {
        const { birth_s: birth, death_s: death } = PopulationReader.lifeAt(table, row);
        this.run.note(new ReplayProblem("surface.entities", `${file}: the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)} has the member ${JSON.stringify(memberId(name, table.numbers[row]))} for its face ${row}, which is not alive throughout the epoch, [${start}, ${limit}): its lifetime is [${birth}, ${death}).`, file, `${checked.at}.epochs[${k}].face_population`));
        continue;
      }
      members.set(k, (place) => memberId(name, table.numbers[place]));
    }
    checked.checkFaceIds(members, (code, says, where, field) => this.run.note(new ReplayProblem(code, says, where, field)));
  }

  /** The rows of an entry of the surface's own track of kind surface, read whole: where it says it is flat, the heights
   *  of its vertices, each unmasked one (`values.validity`, where the entry has a mask). */
  verifyRows(track, entry, values) {
    if (track.kind === this.checked.constructor.MOVING) this.heights(values.vertices, values.validity ?? null, `${entry.at}.arrays.vertices`);
  }

  /**
   * Where the surface says it is flat, the heights of some of its vertices (three numbers each; `mask`, one place for
   * each, or null): each z one 64-bit number with every z held before it (+0 and -0 are one), said once as
   * surface.vertices. One pass over the typed values; nothing is made. The tools' validator holds the same (check_flat).
   */
  heights(vertices, mask, where) {
    if (!this.flat || this.unflat || !vertices) return;
    for (let place = 0, at = 2; at < vertices.length; place += 1, at += 3) {
      if (mask !== null && mask[place] === 0) continue;
      if (this.height === null) this.height = vertices[at];
      else if (vertices[at] !== this.height) {
        this.unflat = true;
        this.run.note(new ReplayProblem("surface.vertices", `${this.run.entry.view}: the surface ${JSON.stringify(this.id)} says it is flat, and its vertices lie at the heights ${this.height} and ${vertices[at]} in its frame (${where}): a flat surface's vertices have one height, in every epoch and at every sample.`, this.run.entry.view, `${this.checked.at}.flat`));
        return;
      }
    }
  }
}

/**
 * A population, opened (populations@1; POPULATIONS.md): its epochs and, in each, its table of members, each column read
 * whole through the store as a typed array and held to the contract once, when it is first read (tableWrong). A member is
 * an entity whose id is derived (`<population>:<number>`, memberId), never stored: no object is made for a member, and a
 * member's id is made only where one is asked for. A member's life is its row of the table of the epoch in force: the
 * whole check holds that every member alive at some time in an epoch is listed in its table, with one life in every
 * table it stands in (tablesWrong), so that this is its life.
 */
class PopulationReader extends DomainReader {
  constructor(run, checked) {
    super(run, checked);
    /** What each member is: { type, label } (a member is shown as the label and its number: "Body 4172"). */
    this.of = Object.freeze({ type: checked.data.of.type, label: checked.data.of.label });
    /** A population of junctions (a large sheet's, revision 2.0, step 5): the population whose members its junctions join,
     *  where the validators hold it so (check.js, checkJoins), else null; and each end given by one declared entity in
     *  place of its column (from_entity_id, to_entity_id), else null. */
    this.joins = checked.joined ?? null;
    this.fromEntity = typeof checked.data.from_entity_id === "string" ? checked.data.from_entity_id : null;
    this.toEntity = typeof checked.data.to_entity_id === "string" ? checked.data.to_entity_id : null;
    /** Each epoch's table once read, by its id: a frozen { epoch, count, numbers, birth_s, born, death_s, retired, parent,
     *  has_parent } of typed views over the store's own bytes (a column the epoch does not give is null), or null where it
     *  cannot be read or breaks the contract (said once). */
    this.tables = new Map();
    /** Whether the population is held: every epoch's table read and sound, and the tables across epochs (the whole check,
     *  verify); null until the whole check has looked. */
    this.held = null;
  }

  /** The epoch of the population of that id, or undefined. */
  epochOf(epochId) {
    return this.epochs.find((epoch) => epoch.epoch_id === epochId);
  }

  /**
   * An epoch's table, read whole: undefined while a resource is not read (put in `needs`), null where it cannot be read
   * (its form or its values break the contract: said once), else the frozen table. Once read it is held, and a later call
   * costs nothing.
   */
  tableOf(epoch, needs = null, keep = null) {
    if (this.tables.has(epoch.epoch_id)) return this.tables.get(epoch.epoch_id);
    const ids = this.checked.statics.get(epoch.epoch_id) ?? {};
    if (!this.checked.shaped.has(epoch.epoch_id) || Object.values(ids).some((id) => !id)) return this.tables.set(epoch.epoch_id, null), null;
    const columns = Object.fromEntries(Object.keys(NAMES.population_columns).map((role) => [role, null]));
    let waiting = false;
    try {
      for (const [role, id] of Object.entries(ids)) {
        const values = this.whole(id, needs, keep);
        if (values === undefined) waiting = true;
        else columns[role] = values;
      }
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.run.note(error);
      return this.tables.set(epoch.epoch_id, null), null;
    }
    if (waiting) return undefined;
    const wrong = tableWrong(Object.fromEntries(Object.entries(columns).filter(([, values]) => values !== null)), epoch, this.run.read?.end ?? null);
    if (wrong) {
      this.run.note(new ReplayProblem("population.table", `${this.run.entry.view}: the table of the epoch ${JSON.stringify(epoch.epoch_id)} of the population ${JSON.stringify(this.id)}: ${wrong}.`, this.run.entry.view, `${this.checked.at}.epochs[${this.epochs.indexOf(epoch)}].arrays`));
      return this.tables.set(epoch.epoch_id, null), null;
    }
    const table = Object.freeze({ epoch: epoch.epoch_id, count: epoch.member_count, ...columns });
    this.tables.set(epoch.epoch_id, table);
    return table;
  }

  /** Put in `needs` the resources of an epoch's table that are not held yet (those read in `keep`). */
  touchEpoch(epoch, needs, keep) {
    if (this.tables.has(epoch.epoch_id)) return;
    for (const id of Object.values(this.checked.statics.get(epoch.epoch_id) ?? {})) if (id && !this.wholes.has(id)) for (const chunk of this.run.store.descriptor(id).chunks) (this.run.store.isRead(chunk.resource) ? keep : needs).add(chunk.resource);
  }

  /** A member's birth and death as row k of a table gives them: { birth_s, death_s }, a null where it is born at the run's
   *  start or there at its end. Made where one member is asked for, never for every member. */
  static lifeAt(table, k) {
    return { birth_s: table.born && table.born[k] ? table.birth_s[k] : null, death_s: table.retired && table.retired[k] ? table.death_s[k] : null };
  }

  /**
   * Whether the member of a number is alive at a time, on a side (section 6.2): its row of the table of the epoch in force
   * then, read from its columns; false where the table does not list it, and undefined while the table is not read (what
   * it needs is put in `needs`).
   */
  aliveAt(number, time, side, needs = null, keep = null) {
    const epoch = this.epochAt(time, side);
    if (!epoch) return false;
    const table = this.tableOf(epoch, needs, keep);
    if (table === undefined) return undefined;
    const k = table ? standsIn(table.numbers, number) : -1;
    if (k < 0) return false;
    const birth = table.born && table.born[k] ? table.birth_s[k] : null, death = table.retired && table.retired[k] ? table.death_s[k] : null;
    return side === "before" ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death);
  }

  /**
   * A table's lives as spans (the reader's speed round, again): { population, epoch, count, numbers, birth, death }, its
   * numbers the table's own column, and each member's birth and death as row k gives them (aliveAt), -Infinity for one
   * there from the run's start and Infinity for one there to its end. Made once for each table, and the same object after.
   */
  spansOf(table) {
    const kept = (this.tableSpans ??= new WeakMap());
    let spans = kept.get(table);
    if (!spans) {
      const birth = new Float64Array(table.count), death = new Float64Array(table.count);
      for (let k = 0; k < table.count; k += 1) {
        birth[k] = table.born && table.born[k] ? table.birth_s[k] : -Infinity;
        death[k] = table.retired && table.retired[k] ? table.death_s[k] : Infinity;
      }
      spans = Object.freeze({ population: this.id, epoch: table.epoch, count: table.count, numbers: table.numbers, birth, death });
      kept.set(table, spans);
    }
    return spans;
  }

  /** The member of a number as the first epoch in order that lists it gives it, once the whole check holds the population:
   *  { table, row }, or null. */
  find(number) {
    for (const epoch of this.epochs) {
      const table = this.tables.get(epoch.epoch_id), k = table ? standsIn(table.numbers, number) : -1;
      if (k >= 0) return { table, row: k };
    }
    return null;
  }

  /** A member's life { birth_s, death_s } once the population is held (the whole check), or null: what the run's lives
   *  give for its id (check.js, Lives). */
  life(number) {
    const found = this.held ? this.find(number) : null;
    return found ? PopulationReader.lifeAt(found.table, found.row) : null;
  }

  /**
   * The whole check of the population: each epoch's table read whole and held to the contract (tableWrong), then the
   * tables across the epochs (tablesWrong). Where nothing is wrong the population is held: its members' lives are the run's
   * (check.js, Lives), and a run any of whose members is born or retired within it needs lifetimes@1. The tools' validator
   * holds the same (PopulationDomain.check_epochs).
   */
  verify() {
    const tables = [];
    for (const epoch of this.epochs) {
      const table = this.tableOf(epoch);
      if (table) tables.push([epoch, table]);
    }
    if (tables.length !== this.epochs.length) return (this.held = false);
    const wrong = tablesWrong(tables, this.run.read?.end ?? null);
    if (wrong) this.run.note(new ReplayProblem("population.table", `${this.run.entry.view}: the tables of the population ${JSON.stringify(this.id)}: ${wrong}.`, this.run.entry.view, `${this.checked.at}.epochs`));
    this.held = !wrong;
    if (!this.held) return false;
    this.run.read.lives.populations.set(this.id, this);
    const changes = tables.some(([, table]) => [table.born, table.retired].some((flags) => flags && flags.some((flag) => flag === 1)));
    const required = Array.isArray(this.run.view.required_capabilities) ? this.run.view.required_capabilities : [];
    if (changes && !required.includes(NAMES.lifetime_capability)) this.run.note(new ReplayProblem("capability.undeclared", `${this.run.entry.view}: the population ${JSON.stringify(this.id)} has members born or retired within the run, which needs ${NAMES.lifetime_capability}, and the run does not require it.`, this.run.entry.view, this.checked.at));
    return true;
  }

  /** A population of junctions, once every population is verified: where it and the population it joins are both held,
   *  every number of its `from` and `to` columns is a number of that population (population.table, said once). The tools'
   *  validator holds the same (PopulationDomain.check_joins, its last part). */
  verifyJoins() {
    const joined = this.joins ? this.run.populations.get(this.joins) : null;
    if (!(this.held && joined?.held)) return;
    for (const epoch of this.epochs) {
      const table = this.tables.get(epoch.epoch_id);
      for (const end of Object.keys(NAMES.junction_ends)) {
        const column = table[end];
        for (let row = 0; column && row < column.length; row += 1) {
          if (joined.find(column[row])) continue;
          return this.run.note(new ReplayProblem("population.table", `${this.run.entry.view}: the population ${JSON.stringify(this.id)} has the junction ${table.numbers[row]} in its epoch ${JSON.stringify(epoch.epoch_id)} with its end ${end} at ${column[row]}, which is no number of the population ${JSON.stringify(this.joins)} it joins.`, this.run.entry.view, `${this.checked.at}.epochs`));
        }
      }
    }
  }
}

/** The kinds of domain this reader reads, by their `kind`: a later kind is one class above and one entry here. */
const READERS = Object.freeze({ material_curve: CurveReader, surface: SurfaceReader, population: PopulationReader });
// Every kind of domain the validators read has its reader, and no other: a kind with none fails here, when the module
// is loaded, not when a run that has one is opened.
if (JSON.stringify(Object.keys(READERS).sort()) !== JSON.stringify(Object.keys(DOMAINS).sort())) throw new Error(`the readers of domains (${Object.keys(READERS).join(", ")}) are not the kinds the validators read (${Object.keys(DOMAINS).join(", ")})`);

/** The bytes of the data files a run's whole check asks for before it comes to them (RunView.verify, `atOnce`): a larger one alone. */
const AHEAD = 16 << 20;

/** One run, opened. */
export class RunView {
  constructor({ pkg, entry, view, index, read, store, problems, notes, rowsHeld = new Map(), events = { all: [], sound: [], file: null } }) {
    this.package = pkg;
    this.read = read;
    /** The index as `checkIndex` holds it: its sound resources among the rest. */
    this.index = index;
    this.declaredEvents = events;
    /**
     * The run's events in the order they happen: exact ones by time, then sequence; one known only within an interval
     * by its earliest time. Each is the package's own record with `time` (an exact event's time, else null) and
     * `interval` ({ earliest_s, latest_s } of an event known only within an interval, else null): such an event names
     * no time, and nothing is evaluated as if it happened at one.
     */
    this.events = events.sound
      .map((event) => ({ ...event, time: event.timing.kind === "exact" ? event.timing.time_s : null, earliest: event.timing.kind === "exact" ? event.timing.time_s : event.timing.earliest_s, interval: event.timing.kind === "interval" ? { earliest_s: event.timing.earliest_s, latest_s: event.timing.latest_s } : null }))
      .sort((a, b) => a.earliest - b.earliest || (a.timing.sequence ?? 0) - (b.timing.sequence ?? 0));
    this.entry = entry;
    this.id = entry.run_id;
    this.label = entry.label;
    this.view = view;
    this.store = store;
    this.problems = problems;
    this.notes = notes;
    /** The problems said of a track's rows against its segment's declared times, each by its "<stream>\n<segment>". */
    this.rowsHeld = rowsHeld;
    this.start = view?.time?.start_s ?? 0;
    this.end = view?.time?.end_s ?? 0;
    this.seek = 0;
    this.streams = new Map();
    this.tracks = new Map();
    this.frames = read?.frames ?? new Map();
    this.entities = read?.entities ?? new Map();
    this.shapes = read?.shapes ?? new Map();
    /** The run's junctions (junctions@1), by the junction's entity id: { id, from, to, intervals }, its first end, its
     *  second, and when it holds ({ start_s, end_s }, a null end the run's end), frozen; only those whose two
     *  relationships are as the contract states them. */
    this.junctions = read?.junctions ?? new Map();
    /** The run's fields (field_rule@1, field_grid@1), by id: each its declaration as the view gives it, with nothing wrong
     *  in it (check.js). Nothing of it is fetched until it is asked for: a rule is JSON alone, and a grid's samples are
     *  read by its own calls (RunView.field, fieldNeeds, prepareField, fieldBox). */
    this.fields = read?.fields ?? new Map();
    /** The reader of each field given on a grid whose track is held, by the field's id (grid_reader.js). A field's track
     *  is kept here, not among the run's tracks: no seek of the run's own touches it. */
    this.grids = new Map();
    /** The reader of each exchange between bodies and a field whose entries are held (exchange_reader.js), by its track's
     *  id. An exchange's track is kept here, not among the run's tracks: no seek of the run's own touches it. */
    this.exchanges = new Map();
    /** The sound domains of the run, by id, each opened by the reader of its kind (READERS): where the elements a track's
     *  values lie on are, and its topology epochs. */
    this.domains = new Map();
    /** The run's populations (populations@1), by id: each the reader of a sound one, among `domains` too. */
    this.populations = new Map();
    if (!read || !store) return;
    for (const [id, checked] of read.domains) this.domains.set(id, new READERS[checked.constructor.KIND](this, checked));
    for (const [id, domain] of this.domains) if (domain instanceof PopulationReader) this.populations.set(id, domain);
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
    // Each field given on a grid: its track's entries that both checks hold (check.js, checkOnFields), by segment.
    for (const item of read.grids?.entries ?? []) {
      const found = read.tracks.get(item.track), entry = found?.entries.get(item.segment);
      if (!entry || !this.fields.has(item.field)) continue;
      if (!this.grids.has(item.field)) this.grids.set(item.field, new GridField(this, this.fields.get(item.field), found.track, new Map()));
      this.grids.get(item.field).entries.set(item.segment, { epoch: item.epoch, grid: item.grid, cells: item.cells, per: item.per, arrays: item.arrays, levels: item.levels, present: item.present, policy: entry.policy, at: item.at });
    }
    // Each exchange between bodies and a field: its entries that both checks hold (check.js, checkOnExchanges), by segment.
    for (const item of read.exchanges?.entries ?? []) {
      if (!item.readable) continue;
      if (!this.exchanges.has(item.track)) this.exchanges.set(item.track, new ExchangeReader(this, read.tracks.get(item.track).track, new Map()));
      this.exchanges.get(item.track).entries.set(item.segment, item);
    }
    for (const [id, found] of read.tracks) {
      if (!found.sound || found.track.kind === "field" || found.track.kind === "exchange") continue; // read with its field (above)
      const declared = found.track, entities = declared.entity_ids, holds = TRACKS[declared.kind](declared), axis = elementAxis(declared), onPoints = axis === "point";
      // `unitRole` is the array of unit rows that is held to its norm as each row is read: a direction's, whose masked
      // rows are exempt. A pose's and a material frame's quaternions are every one of them held when a chunk of them is
      // read (below).
      const unitRole = holds.unit && holds.maskedExempt ? holds.unit : null;
      // The domain a track on a domain's elements lies on (by its own domain_id, or by the track whose elements it shares),
      // and the frame a track's numbers are in: a position's or a direction's own, a vector quantity's basis, and for a
      // track on a domain's elements, the frame of its domain.
      const on = liesOn(declared), curveId = declared.kind === "curve" ? id : onPoints ? declared.curve_track_id : null;
      const domainId = on.by === "domain_id" ? declared.domain_id : on.by ? read.tracks.get(declared[on.by])?.track.domain_id : undefined;
      const domain = typeof domainId === "string" ? this.domains.get(domainId) ?? null : null;
      const frame = declared.frame_id ?? declared.quantity?.basis_frame_id ?? domain?.frame ?? null;
      const layout = layoutOf(declared);
      // A quantity's members, where it lists them: each entity's (or element's) values are one number for each, in the
      // list's order, given or missing together (quantity_members@1).
      const members = declared.kind === "quantity" ? membersList(declared) : null;
      // How a quantity of junctions is signed, where it says (junctions@1): from_to, a flow counted positive from each
      // junction's first end to its second; to_minus_from or from_minus_to, a difference between its two ends. Null: no
      // direction.
      const directed = declared.kind === "quantity" && NAMES.directions.includes(declared.quantity?.directed) ? declared.quantity.directed : null;
      // A track of a population (populations@1): its entities are the members of each entry's epoch, as many as its table
      // lists (each entry's `count`), read with its population's reader; it lists none of its own.
      const population = found.population ? this.domains.get(found.population) ?? null : null;
      if (found.population && !population) continue; // its population is not sound: nothing of the track can be read (said of the domain)
      this.tracks.set(id, { id, kind: declared.kind, label: declared.label || id, unit: declared.unit ?? declared.quantity?.unit ?? null, stream: declared.stream_id, entities: population ? null : entities, entries: found.entries, declared, layout, unitRole, frames: declared.kind === "rigid_pose" && !population ? declared.frame_ids : null, frame: frame ?? (population && declared.kind === "rigid_pose" ? declared.parent_frame_id : null), axis, onPoints, curve: curveId, domain, population, role: Object.keys(layout)[0], categories: declared.kind === "quantity" ? categoriesOf(declared) : null, members, directed, summary: summaryOf(declared) });
      for (const entry of found.entries.values()) {
        // A mask is 0 or 1 and nothing else, held when a chunk of it is first read.
        const mask = entry?.arrays.validity;
        if (mask) store.checks.set(mask, (k, values) => {
          if (values.some((value) => value > 1)) throw new ReplayProblem("mask.values", `${this.entry.view}: the mask ${JSON.stringify(mask)} of the track ${JSON.stringify(id)} holds a value other than 0 and 1.`, this.entry.view, `tracks.${id}`);
        });
        // Every quaternion of a pose or a material frame is a unit quaternion, masked or not, held when a chunk of it is
        // first read. A row holds one for each entity, or for each of the epoch's elements, or each member of the epoch.
        const unitId = holds.unit && !holds.maskedExempt ? entry?.arrays[holds.unit] : null, count = axis === "entity" && !found.population ? entities.length : entry?.count;
        const named = (place) => (found.population ? `the member at place ${place} of the epoch ${entry.epoch}` : axis === "entity" ? entities[place] : entry.ids?.[place] ?? place);
        if (unitId) store.checks.set(unitId, (k, values) => {
          const bound = NAMES.unit_norm_bound.float64, width = NAMES.component_axes.xyzw.length, row0 = store.descriptor(unitId).chunks[k].row_start, perRow = count * width;
          for (let n = 0; n < values.length; n += width) {
            const length = norm(values.subarray(n, n + width));
            if (Math.abs(length - 1) > bound) throw new ReplayProblem("unit.norm", `${this.entry.view}: the array ${JSON.stringify(unitId)} of the track ${JSON.stringify(id)} holds at row ${row0 + Math.floor(n / perRow)} for ${JSON.stringify(named((n % perRow) / width))} a quaternion of norm ${length}, further from 1 than ${bound}.`, this.entry.view, `${entry.at}.arrays.${holds.unit}`);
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

  /**
   * A problem said once: none of the run's problems has its code, file and field. The keys of the run's problems are a
   * set kept by what is appended to them, read again whole where the list is another or shorter and dropped where a
   * problem is taken out of it (verify), so that it says what some() over them all said (F11 of the search, 10 December
   * 2026: each new problem against every one before it).
   */
  note(problem) {
    if (this.noted?.problems !== this.problems || this.noted.count > this.problems.length) this.noted = { problems: this.problems, count: 0, keys: new Set() };
    for (const noted = this.noted; noted.count < this.problems.length; noted.count += 1) noted.keys.add(problemKey(this.problems[noted.count]));
    // Bounded before it is keyed, as every problem it is held against was (problemOf).
    const item = problemOf(problem.code, problem.says, problem.file, problem.field), key = problemKey(item);
    if (this.noted.keys.has(key)) return;
    this.problems.push(item);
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
    // The one or two chunks of times read in place: no list is made for them (the scale round).
    const named = store.resourceOf(id, low), held = store.isRead(named);
    (held ? keep : needs)?.add(named);
    const times = held ? store.chunk(id, low) : null;
    let after = null, nextHeld = true;
    if (between) {
      const next = store.resourceOf(id, low + 1);
      nextHeld = store.isRead(next);
      (nextHeld ? keep : needs)?.add(next);
      if (nextHeld) after = store.chunk(id, low + 1);
    }
    if (!held || !nextHeld) return null;
    if (between) return { row: chunks[low].row_start + chunks[low].row_count - 1, next: chunks[low + 1].row_start, time0: times[times.length - 1], time1: after[0], u: (time - times[times.length - 1]) / (after[0] - times[times.length - 1]) };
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
   * a boundary (its left-limit sample, held or not, and no value where it is masked), and the sample before for a held
   * array on another of its own samples. No value is given of an entity
   * outside its lifetime (section 6.2), whatever the arrays hold.
   */
  evaluate(trackId, time, side = "at", { needs = null, keep = null, entity = 0 } = {}) {
    const track = this.tracks.get(trackId);
    if (!track) return UNAVAILABLE(`The run has no readable track ${JSON.stringify(trackId)}.`);
    if (track.axis !== "entity") return UNAVAILABLE(`The track ${JSON.stringify(trackId)} lies on ${track.onPoints ? "the points of a curve" : "a surface"}: ${track.kind === "curve" ? "curve()" : track.kind === "material_frames" ? "materialFrames()" : track.onPoints ? "along()" : track.kind === "surface" ? "surface()" : "onSurface()"} reads it.`);
    if (track.population) {
      try {
        return this.memberValues(track, entity, time, side, needs, keep);
      } catch (error) {
        if (!(error instanceof ReplayProblem)) throw error;
        this.note(error);
        return UNAVAILABLE(error.says);
      }
    }
    const place = typeof entity === "string" ? track.entities.indexOf(entity) : entity;
    if (!(Number.isInteger(place) && place >= 0 && place < track.entities.length)) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} records no entity ${JSON.stringify(entity)}.`);
    try {
      const found = this.whereIs(track, time, side, track.entities[place], needs, keep);
      return found.result ?? this.valuesAt(track, found, side, place, needs, keep);
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.note(error);
      return UNAVAILABLE(error.says);
    }
  }

  /**
   * Where a track's state at a time is to be read: { segment, entry, where } (where: what `locate` gives), or
   * { result } to be given as it is, unavailable with its reason or loading. `entityId` is the entity whose lifetime
   * holds: a track's entity, or a curve's.
   */
  whereIs(track, time, side, entityId, needs, keep) {
    const segment = this.segmentAt(track.stream, time, side);
    if (!segment) return { result: UNAVAILABLE("Nothing was recorded at this time.") };
    const entry = track.entries.get(segment.id);
    if (!entry) return { result: UNAVAILABLE("The track has nothing recorded in this stretch of the run.") };
    // A member's life is its row of its population's table in force: undefined while that table is not read.
    const alive = this.liveAt(entityId, time, side, needs, keep);
    if (alive === undefined) return { result: LOADING };
    if (!alive) return { result: UNAVAILABLE(NOT_ALIVE) };
    const where = this.locate(segment, time, needs, keep);
    if (!where) return { result: { status: "loading" } };
    if (where.outside) return { result: UNAVAILABLE("Nothing was recorded at this time.") };
    return { segment, entry, where };
  }

  /**
   * The values of one place of a track's rows (an entity, or a point of a curve) where `whereIs` says, by each array's
   * own policy: what `evaluate` gives. It may throw a ReplayProblem, which its caller notes.
   */
  /**
   * The numbers of a place in one row of an array (`valuesAt`): a list of `width` numbers, or undefined while its resource
   * is not read (put in `needs`; one read from, in `keep`). No view is made over the row.
   */
  placeNumbers(id, row, place, width, needs, keep) {
    const store = this.store, name = store.resourceOf(id, store.chunkOf(id, row));
    if (!store.isRead(name)) return needs?.add(name), undefined;
    keep?.add(name);
    const at = store.row(id, row), out = new Array(width), first = at.offset + place * width;
    for (let n = 0; n < width; n += 1) out[n] = at.values[first + n];
    return out;
  }

  /** A row of a place for `valuesAt`: { values }, { masked: true }, or undefined while it is not read. */
  placeRow(track, entry, roles, row, place, needs, keep) {
    let flag = 1;
    if (entry.arrays.validity) {
      const store = this.store, id = entry.arrays.validity, name = store.resourceOf(id, store.chunkOf(id, row));
      if (!store.isRead(name)) {
        needs?.add(name);
        flag = undefined;
      } else {
        keep?.add(name);
        const at = store.row(id, row);
        flag = at.values[at.offset + place];
      }
    }
    const values = {};
    let missing = false;
    for (const [role, width] of roles) {
      values[role] = this.placeNumbers(entry.arrays[role], row, place, width, needs, keep);
      if (values[role] === undefined) missing = true;
    }
    if (flag === undefined || missing) return undefined;
    if (!flag) return { masked: true };
    if (track.unitRole) this.unitRow(track, entry, track.unitRole, row, place, values[track.unitRole]);
    if (track.categories) this.categoryRow(track, entry, values.value[0]);
    return { values };
  }

  valuesAt(track, { segment, entry, where }, side, place, needs, keep) {
    // The track's roles and the entry's held roles, made once for each (the scale round: nothing made for nothing).
    const roles = (track.roleEntries ??= Object.entries(track.layout)), policy = entry.policy;
    const read = (row) => this.placeRow(track, entry, roles, row, place, needs, keep);
    // On a sample on the side `before`, a held array's limit from the left is the sample before; but a segment's
    // left-limit sample is itself the limit from the left at its time, and is read as it is (section 9.3: a track that
    // jumps there shows its left-limit sample, which may be masked).
    const held = (entry.heldRoles ??= roles.filter(([role]) => policy[role] === "hold").map(([role]) => role)), exact = where.next === undefined;
    const terminal = segment.leftLimit && where.row === segment.rows - 1;
    if (exact && side === "before" && held.length && where.row > 0 && !terminal) {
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
  }

  /**
   * The values of one member of a population's track at a time (populations@1), asked for by its id (`bodies:17`), as
   * `evaluate` gives an entity's: its place is its row of the table of the entry's epoch, found by bisection, and it has
   * no value where that table does not list it or it is not alive. Loading while the table or a row is not read.
   */
  memberValues(track, entity, time, side, needs, keep) {
    const population = track.population, parts = memberParts(entity), number = parts && parts[0] === population.id ? memberNumber(parts[1]) : null;
    if (number === null) return UNAVAILABLE(`The track ${JSON.stringify(track.id)} is of the population ${JSON.stringify(population.id)}: a member is asked for by its id, as ${JSON.stringify(memberId(population.id, 0))}, written the one way.`);
    const found = this.whereIs(track, time, side, entity, needs, keep);
    if (found.result) return found.result;
    const table = population.tableOf(population.epochOf(found.entry.epoch), needs, keep);
    if (table === undefined) return LOADING;
    const place = table ? standsIn(table.numbers, number) : -1;
    if (place < 0) return UNAVAILABLE(NOT_ALIVE);
    return this.valuesAt(track, found, side, place, needs, keep);
  }

  /** A unit row (a direction) read at a time is held to the contract's bound on its norm, when it is read. */
  unitRow(track, entry, role, row, place, values) {
    const length = norm(values), bound = NAMES.unit_norm_bound.float64;
    const who = track.population ? `the member at place ${place} of the epoch ${entry.epoch}` : (track.onPoints ? entry.ids : track.entities)[place];
    if (Math.abs(length - 1) > bound) throw new ReplayProblem("unit.norm", `${this.entry.view}: the array ${JSON.stringify(entry.arrays[role])} of the track ${JSON.stringify(track.id)} holds at row ${row} for ${JSON.stringify(who)} a ${values.length === 4 ? "quaternion" : "direction"} of norm ${length}, further from 1 than ${bound}.`, this.entry.view, `${entry.at}.arrays.${role}`);
  }

  /** A category read at a time is a number its quantity names, when it is read (a masked one is exempt: it is not read). */
  categoryRow(track, entry, value) {
    if (!Object.hasOwn(track.categories, String(value))) throw new ReplayProblem("quantity.category", `${this.entry.view}: the categorical array ${JSON.stringify(entry.arrays.value)} of the track ${JSON.stringify(track.id)} stores ${value}, which its categories (${Object.keys(track.categories).join(", ")}) do not name.`, this.entry.view, `${entry.at}.arrays.value`);
  }

  /**
   * A scalar track's value at a time (a phase, or a quantity of one number): what `evaluate` gives, with `value` the
   * number of the entity, and for a category `label`, the word its quantity gives that number. A track of vectors or
   * poses is read by `vector` or `pose`, and a track on a curve's points by `curve`, `materialFrames` or `along`.
   */
  sample(trackId, time, side = "at", options = {}) {
    const track = this.tracks.get(trackId);
    if (track && !track.onPoints && !track.members && !(track.layout.value === 1 && Object.keys(track.layout).length === 1)) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}: ${track.kind === "rigid_pose" ? "pose()" : "vector()"} reads it.`);
    if (track?.members) return this.memberSample(track, time, side, options);
    if (track && options.member !== undefined) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} lists no members.`);
    const { values, ...found } = this.evaluate(trackId, time, side, options);
    if (!values) return found;
    return track.categories ? { ...found, value: values.value[0], label: track.categories[String(values.value[0])] } : { ...found, value: values.value[0] };
  }

  /**
   * `sample` of a quantity that lists members (quantity_members@1): what `evaluate` gives, with `values` the entity's
   * numbers, one for each member in the track's order (given or missing together: one mask place holds all of them),
   * and `members` the track's list of { member_id, label }, the same at every call. Where `options.member` names one,
   * by its id or its place, `member` is its id and `value` its number too; a member the track does not list is
   * unavailable.
   */
  memberSample(track, time, side, options) {
    const asked = options.member, place = asked === undefined ? null : typeof asked === "string" ? track.members.findIndex((member) => member.member_id === asked) : asked;
    if (place !== null && !(Number.isInteger(place) && place >= 0 && place < track.members.length)) return UNAVAILABLE(`The track ${JSON.stringify(track.id)} lists no member ${JSON.stringify(asked)}.`);
    const { values, ...found } = this.evaluate(track.id, time, side, options);
    if (!values) return found;
    const out = { ...found, values: values.value, members: track.members };
    if (place !== null) Object.assign(out, { member: track.members[place].member_id, value: values.value[place] });
    return out;
  }

  /**
   * A track of three numbers for each entity at a time: a position or a direction, [x, y, z] in the track's own frame
   * (its `frame_id`), or a vector quantity in its basis frame (`basis_frame_id`); the track's `frame` names either. The
   * statuses are those of `sample`. A direction is a heading only: nothing here, and no frame of the run, gives it a
   * turn about itself.
   */
  vector(trackId, time, side = "at", options = {}) {
    const track = this.tracks.get(trackId);
    if (track && (track.onPoints || track.members || !(track.layout.value === 3 && Object.keys(track.layout).length === 1))) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is ${track.members ? "a quantity of members: sample() reads it" : `of the kind ${track.kind}, not a position, a direction or a vector quantity of an entity`}.`);
    const { values, ...found } = this.evaluate(trackId, time, side, options);
    return values ? { ...found, value: values.value } : found;
  }

  /**
   * A track of one array on entities at a time and a side, every entity at once: what `evaluate` gives each entity, typed,
   * in the manner of `DomainReader.elementsAt`.
   *   { status, row, segment, sampleTime?, nextTime?, policy?, ids, count, width, values, valid, members? }
   * `ids` is the track's list of entities, the same list at every call; `values` holds `width` numbers for each (for a
   * quantity that lists members, one for each member, in the order of `members`, its list of { member_id, label }), and
   * `valid` 1 where an entity is given: its sample (or both, between two) unmasked, and the entity alive at the time on
   * the side (section 6.2). On a saved or a held sample `values` is a typed view over the store's chunk; between two
   * samples it is the track's own buffer, and `valid` is always the track's own: both are written anew at each call (a
   * caller that keeps them copies them), and nothing that grows with the entities is made for a call. Where no entity is
   * given the status is `unavailable`, with the first entity's reason; loading, or unavailable before a sample is reached:
   * { status, reason } alone. A pose, of two arrays, is read one entity at a time (`pose`).
   */
  entitiesAt(trackId, time, side = "at", { needs = null, keep = null } = {}) {
    const track = this.tracks.get(trackId);
    if (!track) return UNAVAILABLE(`The run has no readable track ${JSON.stringify(trackId)}.`);
    if (track.axis !== "entity") return UNAVAILABLE(`The track ${JSON.stringify(trackId)} lies on ${track.onPoints ? "the points of a curve" : "a surface"}, not on entities.`);
    if (track.kind === "rigid_pose" && track.population) return this.posesAt(track, time, side, needs, keep);
    if (Object.keys(track.layout).length !== 1) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, of more than one array: pose() reads it.`);
    try {
      return this.entityRows(track, time, side, needs, keep);
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.note(error);
      return UNAVAILABLE(error.says);
    }
  }

  /**
   * `entitiesAt` of a population's pose track (revision 2.0, step 6: the views' ask): every member of the entry's epoch at
   * once, typed, its place and its turn read by the track's own policies as `entitiesAt` reads one array (between two
   * samples its place blended, its turn by its arc), in the track's frame (`frame`, its parent_frame_id):
   *   { status, row, segment, sampleTime?, nextTime?, population, epoch, numbers, count, positions: Float64Array(3 count),
   *     orientations: Float64Array(4 count), valid: Uint8Array(count), frame }
   * `valid` is 1 where both are given. The arrays are views or buffers as `entitiesAt` gives them, written anew at each
   * call; nothing is made for a member. Unavailable or loading as `entitiesAt` is. `spans`, where given (framesAtOnce's:
   * the run's lifeSpans), is how each declared entity's life is compared (entityRows); the same answer.
   */
  posesAt(track, time, side, needs, keep, spans = null) {
    try {
      const at = this.entityRows(this.roleOf(track, "position"), time, side, needs, keep, spans);
      if (!at.values) return at;
      const turn = this.entityRows(this.roleOf(track, "orientation"), time, side, needs, keep, spans);
      if (!turn.values) return turn;
      const buffers = (this.poseValid ??= new Map());
      let valid = buffers.get(track.id);
      if (!valid || valid.length !== at.count) buffers.set(track.id, (valid = new Uint8Array(at.count)));
      for (let k = 0; k < at.count; k += 1) valid[k] = at.valid[k] && turn.valid[k] ? 1 : 0;
      const { values, valid: _, width, ...shared } = at;
      return { ...shared, positions: values, orientations: turn.values, valid, frame: track.frame };
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.note(error);
      return UNAVAILABLE(error.says);
    }
  }

  /** A track as one of its arrays, `role`, is read by entityRows: the same track, made once for each role. */
  roleOf(track, role) {
    const roles = (this.trackRoles ??= new Map()), key = `${track.id}\n${role}`;
    if (!roles.has(key)) roles.set(key, { ...track, role, unitRole: null, categories: null });
    return roles.get(key);
  }

  /**
   * A table of a population's epoch, read whole (PopulationReader.tableOf), waiting for its resources: the table, or null
   * where it cannot be read.
   */
  async tableAt(population, epochId) {
    const epoch = population.epochOf(epochId);
    if (!epoch) return null;
    for (let tries = 0; tries < 4; tries += 1) {
      const needs = new Set(), table = population.tableOf(epoch, needs);
      if (table !== undefined) return table;
      await Promise.all([...needs].map((name) => this.store.read(name)));
    }
    return null;
  }

  /**
   * A member's rows on a track of its population (revision 2.0, step 6: the views' ask): for each segment the track has an
   * entry in, { segment, epoch, row }, its row of that entry's epoch's table, or -1 where it is not in it. Resolves to that
   * list, empty where the id is no member of the track's population written the one way. The tables are read, not checked.
   */
  async memberRows(memberId, trackId) {
    const parts = memberParts(memberId), number = parts ? memberNumber(parts[1]) : null, track = this.tracks.get(trackId);
    if (number === null || !track?.population || track.population.id !== parts[0]) return [];
    const out = [];
    for (const segment of this.streams.get(track.stream)?.segments ?? []) {
      const entry = track.entries.get(segment.id);
      if (!entry) continue;
      const table = await this.tableAt(track.population, entry.epoch);
      out.push({ segment: segment.id, epoch: entry.epoch, row: table ? standsIn(table.numbers, number) : -1 });
    }
    return out;
  }

  /**
   * A member's life read from its population's tables, without the whole check (revision 2.0, step 6: the views' ask):
   * resolves to { birth_s, death_s }, each null where it is there from the run's start or to its end, from the first
   * epoch whose table lists it; or null where the id is no member's of a population of the run, or no table lists it.
   */
  async lifeOf(memberId) {
    const parts = memberParts(memberId), population = parts ? this.populations.get(parts[0]) : undefined;
    const number = population ? memberNumber(parts[1]) : null;
    if (number === null) return null;
    for (const epoch of population.epochs) {
      const table = await this.tableAt(population, epoch.epoch_id), row = table ? standsIn(table.numbers, number) : -1;
      if (row < 0) continue;
      return { birth_s: table.born?.[row] ? table.birth_s[row] : null, death_s: table.retired?.[row] ? table.death_s[row] : null };
    }
    return null;
  }

  /**
   * `entitiesAt` for a track found: each entity by the track's own declared policy, as `valuesAt` reads one. On a track of
   * a population (populations@1) its entities are the members of the entry's epoch, in its table's order: `ids` is null,
   * and `population` (its id), `epoch` and `numbers` (the table's own typed column, each member's number: its id is the
   * population's, the mark and the number) say whose each place is; a member is given where its row of the table says it
   * is alive, read from the table's typed columns. Nothing is made for each member. `spans`, where given (the run's
   * lifeSpans: framesAtOnce's, the reader's speed round), compares a declared entity's life with its place in them
   * (lifePlacesOf) and no call of `lives`, the same answer; a member of a population named on the track, and a time that
   * is no number, are asked of `lives` as before.
   */
  entityRows(track, time, side, needs, keep, spans = null) {
    const segment = this.segmentAt(track.stream, time, side);
    if (!segment) return UNAVAILABLE("Nothing was recorded at this time.");
    const entry = track.entries.get(segment.id);
    if (!entry) return UNAVAILABLE("The track has nothing recorded in this stretch of the run.");
    const population = track.population, table = population ? population.tableOf(population.epochOf(entry.epoch), needs, keep) : null;
    const where = this.locate(segment, time, needs, keep);
    if (!where || table === undefined) return LOADING;
    if (population && !table) return UNAVAILABLE("The population's table of this epoch cannot be read.");
    if (where.outside) return UNAVAILABLE("Nothing was recorded at this time.");
    const role = track.role, width = track.layout[role], entities = track.entities, count = population ? entry.count : entities.length, how = entry.policy[role];
    const exact = where.next === undefined, terminal = segment.leftLimit && where.row === segment.rows - 1;
    const shared = population ? { ids: null, population: population.id, epoch: entry.epoch, numbers: table.numbers, count, width } : { ids: entities, count, width };
    if (track.members) shared.members = track.members;
    // Whether the entity at a place is alive at the time, on the side: a member's from its row of the table, in place.
    const before = side === "before", { born, birth_s: birth, retired, death_s: death } = table ?? {};
    const places = spans && !population && typeof time === "number" && time === time ? this.lifePlacesOf(entities) : null;
    const alive = population ? (k) => (!born || !born[k] || (before ? birth[k] < time : birth[k] <= time)) && (!retired || !retired[k] || (before ? time <= death[k] : time < death[k])) : places ? (k) => (places[k] === -2 ? this.lives(entities[k], time, side) : livesIn(spans, places[k], time, before)) : (k) => this.lives(entities[k], time, side);
    const none = (reason, more = {}) => ({ ...UNAVAILABLE(reason), ...more, ...shared, values: null, valid: null });
    // Which sample each entity is read from, and with what reason a masked one is no value (as `valuesAt` says it).
    let status, row = where.row, masked, first, second = null;
    if (exact && side === "before" && how === "hold" && where.row > 0 && !terminal) {
      // On a sample on the side `before`, a held value's limit from the left is the sample before (section 9.3).
      [status, row, masked] = ["held", where.row - 1, MASKED];
      first = this.entityRow(track, entry, row, needs, keep);
    } else {
      first = this.entityRow(track, entry, where.row, needs, keep);
      if (exact) [status, masked] = ["saved", MASKED];
      else if (how === "sample_only") return none("Values exist only at the saved samples.", { sampleTime: where.time0, nextTime: where.time1 });
      else if (how === "hold") [status, masked] = ["held", BEFORE_MISSING];
      else if (where.time1 - where.time0 > entry.policy.max_gap_s) return none("The saved samples here are further apart than the track allows a value between them.", { sampleTime: where.time0, nextTime: where.time1 });
      else {
        [status, masked] = ["interpolated", BESIDE_MISSING];
        second = first ? this.entityRow(track, entry, where.next, needs, keep) : null;
      }
    }
    if (!first || (status === "interpolated" && !second)) return LOADING;
    // The entry's buffers, made once for its number of entities and used again at every call.
    const buffers = (this.entityBuffers ??= new Map()), byRole = buffers.get(entry) ?? new Map();
    buffers.set(entry, byRole);
    let found = byRole.get(role);
    if (!found) byRole.set(role, (found = { values: new Float64Array(count * width), valid: new Uint8Array(count) }));
    const valid = found.valid, ma = first.mask, mb = second?.mask ?? null, turning = how === "slerp";
    const values = status === "interpolated" ? found.values : first.values;
    let any = false, reason = null;
    for (let k = 0, at = 0; k < count; k += 1, at += width) {
      valid[k] = 0;
      if (!alive(k)) {
        reason ??= NOT_ALIVE;
        continue;
      }
      if ((ma !== null && ma[k] === 0) || (mb !== null && mb[k] === 0)) {
        reason ??= masked;
        continue;
      }
      if (status === "interpolated") {
        const a = first.values, b = second.values, u = where.u;
        // A heading or a turn by its arc, written in place: nothing is made for an entity (a population's may be many).
        if (turning && !arcInto(a, at, b, at, width, u, values, at)) {
          reason ??= OPPOSITE;
          continue;
        }
        if (!turning) for (let c = at, stop = at + width; c < stop; c += 1) values[c] = a[c] + u * (b[c] - a[c]);
      }
      valid[k] = 1;
      any = true;
    }
    const times = status === "held" && row !== where.row ? {} : { sampleTime: where.time0 };
    if (status === "interpolated") Object.assign(times, { nextTime: where.time1 });
    if (!any) return none(reason ?? masked, times);
    const out = { status, row, segment: segment.id, ...times, ...shared, values, valid };
    if (status === "interpolated") out.policy = how;
    return out;
  }

  /**
   * One row of an entity track's array for every entity at once: { values, mask }, typed views over the store's chunks
   * with no copy (mask null where the entry has none); undefined while a resource is not read. Its unmasked values are
   * held to the track's categories, or a direction's to its norm, when the row is first read (`valuesAt` holds each one).
   */
  entityRow(track, entry, row, needs, keep) {
    const count = track.population ? entry.count : track.entities.length, width = track.layout[track.role];
    const values = this.rowView(entry.arrays[track.role], row, count * width, needs, keep);
    const mask = entry.arrays.validity ? this.rowView(entry.arrays.validity, row, count, needs, keep) : null;
    if (values === undefined || mask === undefined) return undefined;
    if (track.categories || track.unitRole) {
      const seen = (entry.rowsHeld ??= new Set());
      if (!seen.has(row)) {
        for (let k = 0; k < count; k += 1) {
          if (mask && !mask[k]) continue;
          if (track.categories) this.categoryRow(track, entry, values[k]);
          else this.unitRow(track, entry, track.unitRole, row, k, values.subarray(k * width, (k + 1) * width));
        }
        seen.add(row);
      }
    }
    return { values, mask };
  }

  /**
   * A track on a domain's elements at a time: what `read(domain, track)` gives, the domain being the reader of the one the
   * track lies on. A problem met while reading is noted and given as unavailable. A track whose domain is not sound has
   * nothing readable: what is said is where it was recorded.
   */
  onDomain(trackId, time, side, needs, keep, read) {
    const track = this.tracks.get(trackId);
    if (!track) return UNAVAILABLE(`The run has no readable track ${JSON.stringify(trackId)}.`);
    if (track.axis === "entity") return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, not on a domain's elements.`);
    try {
      if (!track.domain) return this.whereIs(track, time, side, track.entities[0], needs, keep).result ?? UNAVAILABLE("The track's domain cannot be read.");
      return read(track.domain, track);
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.note(error);
      return UNAVAILABLE(error.says);
    }
  }

  /**
   * A curve at a time: `points` ([x, y, z] of each point in the frame of the curve's domain, the track's `frame`, or
   * null where it is not given), `valid`, `ids`, `epoch`, and `s`, each point's material coordinate (null where the
   * coordinate is the point's index), with the statuses of `sample`. Nothing is interpolated across a change of epoch: an
   * epoch is a segment of its own, and a segment's last sample before a change is its left limit.
   */
  curve(trackId, time, side = "at", { needs = null, keep = null } = {}) {
    const track = this.tracks.get(trackId);
    if (track && track.kind !== "curve") return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, not a curve.`);
    return this.onDomain(trackId, time, side, needs, keep, (domain, curve) => domain.curve(curve, time, side, needs, keep));
  }

  /**
   * A curve's material frames at a time: `orientations` ([x, y, z, w] of each point, a turn from the point's own frame
   * into the frame of the curve's domain, or null where it is not given), `valid`, `ids` and `epoch`, with the
   * statuses of `sample`.
   */
  materialFrames(trackId, time, side = "at", { needs = null, keep = null } = {}) {
    const track = this.tracks.get(trackId);
    if (track && track.kind !== "material_frames") return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, not a curve's material frames.`);
    return this.onDomain(trackId, time, side, needs, keep, (domain, frames) => {
      const { values, ...found } = domain.listAt(frames, time, side, needs, keep);
      return values ? { ...found, orientations: values } : found;
    });
  }

  /**
   * A quantity on a curve's points at a time: `values` (each point's number, or [x, y, z] of a vector, or null where it
   * is not given), and for a category `labels`, the word of each; `valid`, `ids` and `epoch`, with the statuses of
   * `sample`. A masked point is null, and so is a point between two samples that is masked in either; where no point is
   * given the status is `unavailable`, with the reason of the first.
   */
  along(trackId, time, side = "at", { needs = null, keep = null } = {}) {
    const track = this.tracks.get(trackId);
    if (track && !(track.kind === "quantity" && track.onPoints)) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, not a quantity on a curve's points.`);
    return this.onDomain(trackId, time, side, needs, keep, (domain, quantity) => {
      const { values, ...found } = domain.listAt(quantity, time, side, needs, keep);
      if (!values) return found;
      // A point's members are a list, even of one: `members` says which number is whose.
      const numbers = values.map((value) => (value === null ? null : value.length === 1 && !quantity.members ? value[0] : value));
      return quantity.categories ? { ...found, values: numbers, labels: numbers.map((value) => (value === null ? null : quantity.categories[String(value)])) } : { ...found, values: numbers };
    });
  }

  /**
   * A surface at a time, on a side (sheet_geometry@1): the epoch of its domain in force then, with its counts, its
   * vertices and what joins what, as typed arrays (SurfaceReader.surfaceAt), or { status: "unavailable", reason } or
   * { status: "loading" } (see prepare). A problem met while reading is noted and given as unavailable.
   */
  surface(domainId, time, side = "at", { needs = null, keep = null } = {}) {
    const domain = this.domains.get(domainId);
    if (!(domain instanceof SurfaceReader)) return UNAVAILABLE(`The run has no readable surface ${JSON.stringify(domainId)}.`);
    try {
      return domain.surfaceAt(time, side, needs, keep);
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      this.note(error);
      return UNAVAILABLE(error.says);
    }
  }

  /**
   * A quantity on a surface's faces or vertices at a time, on a side (surface_quantity@1): what the surface's one kernel
   * gives (DomainReader.elementsAt), every face or vertex at once, with `association` (face or vertex) and, for a
   * category, `categories` (the word of each stored number). `values` holds each element's numbers (one, or three of a
   * vector), `valid` 1 where an element is given: a missing value is one whose `valid` is 0, and its number is not a
   * value. Both are typed arrays: views over the store's chunks on a sample, the track's own buffers between two (written
   * anew at the next call). `ids` are the epoch's ids of its faces or vertices (null where it lists none: each is known by
   * its place), the same list at every call.
   */
  onSurface(trackId, time, side = "at", { needs = null, keep = null } = {}) {
    const track = this.tracks.get(trackId);
    if (track && !(track.kind === "quantity" && track.domain instanceof SurfaceReader)) return UNAVAILABLE(`The track ${JSON.stringify(trackId)} is of the kind ${track.kind}, not a quantity on a surface's faces or vertices.`);
    return this.onDomain(trackId, time, side, needs, keep, (domain, quantity) => {
      const found = domain.elementsAt(quantity, time, side, needs, keep);
      if (found.count === undefined) return found; // loading, or unavailable before an entry is reached
      found.association = quantity.axis;
      found.categories = quantity.categories;
      return found;
    });
  }

  /**
   * The value of a field given by a rule at a place of the field's frame and a time, on a side, and how it was got:
   *   { status: "stated", value, unit, epoch_id, form, origin }   the rule's own value, worked out by fields.js (valueAt)
   *   { status: "unavailable", why, reason, epoch_id? }            none, and why: "no_field" (the run has no readable field
   *     of that id), "outside_run" (the time is outside the run's), "outside_epochs" (no epoch of the field holds it),
   *     "outside_region" (the place is outside the epoch's region), or "malformed" (the place is not three finite
   *     numbers, or the side is neither "at" nor "before")
   * The place is in the field's frame: a frame that moves carries the field with it, and run.frame says where it is. No
   * array is read and nothing is fetched, so nothing needs preparing: a rule is JSON alone. On the side `before`, the
   * limit from the left: at a time where one epoch ends and the next begins, the earlier one's rule.
   *
   * In an epoch given on a grid (field_grid@1) the value is read from the field's samples (GridField.value), with the
   * options { level, member }: { status: "saved" | "held" | "interpolated", value, unit, epoch_id, form: "grid", origin,
   * values_at, cells, level, member_id, sampleTime, nextTime }; { status: "loading" } while what it needs is not read
   * (fieldNeeds, prepareField); or none, and why ("unsaved", "between_samples", "gap", "outside_grid", "between_nodes",
   * "not_present", "masked", "no_level", "unread", and the rule's own).
   */
  field(fieldId, place, time, side = "at", options = {}) {
    const found = typeof fieldId === "string" ? this.fields.get(fieldId) : undefined;
    if (!found) return { status: "unavailable", why: "no_field", reason: `The run has no readable field ${JSON.stringify(fieldId)}.` };
    if (side === "before" ? !(this.start < time && time <= this.end) : !(this.start <= time && time <= this.end)) return { status: "unavailable", why: "outside_run", reason: "The time is outside the run's." };
    try {
      // An epoch given on a grid is read from the field's samples (field_grid@1: grid_reader.js); a rule as before.
      const epoch = Array.isArray(found.epochs) && (side === "at" || side === "before") ? epochAt(found.epochs, time, side) : null;
      if (epoch && Object.hasOwn(epoch, "grid")) return this.gridValue(fieldId, found, epoch, place, time, side, options);
      const got = valueAt(found, place, time, side);
      return got.status === "stated" ? { ...got, unit: found.quantity.unit } : got;
    } catch (error) {
      if (!(error instanceof TypeError)) throw error;
      return { status: "unavailable", why: "malformed", reason: `${error.message}.` };
    }
  }

  /** A field's value at a place in an epoch given on a grid (GridField.value), or why there is none. */
  gridValue(fieldId, found, epoch, place, time, side, { level = 0, member = 0, needs = null, keep = null } = {}) {
    if (!(Array.isArray(place) && place.length === 3 && place.every((n) => typeof n === "number" && Number.isFinite(n)))) throw new TypeError("the place is not three finite numbers");
    const grid = this.grids.get(fieldId);
    if (!grid) return { status: "unavailable", why: "unread", epoch_id: epoch.epoch_id, reason: "The field's samples cannot be read: its track is not sound." };
    return grid.value(epoch, place, time, side, { level, member, needs, keep });
  }

  /**
   * The epoch of a field given on a grid that holds a time, and its reader; or the answer that says why there is none (a
   * field given by a rule there has nothing to fetch).
   */
  gridAt(fieldId, time, side) {
    const found = typeof fieldId === "string" ? this.fields.get(fieldId) : undefined;
    if (!found) return { result: { status: "unavailable", why: "no_field", reason: `The run has no readable field ${JSON.stringify(fieldId)}.` } };
    if (side === "before" ? !(this.start < time && time <= this.end) : !(this.start <= time && time <= this.end)) return { result: { status: "unavailable", why: "outside_run", reason: "The time is outside the run's." } };
    const epoch = epochAt(found.epochs, time, side);
    if (!epoch) return { result: { status: "unavailable", why: "outside_epochs", reason: "No epoch of the field holds this time." } };
    if (!Object.hasOwn(epoch, "grid")) return { result: { status: "rule", epoch_id: epoch.epoch_id, resources: [], bytes: 0 } };
    const grid = this.grids.get(fieldId);
    if (!grid) return { result: { status: "unavailable", why: "unread", epoch_id: epoch.epoch_id, reason: "The field's samples cannot be read: its track is not sound." } };
    return { epoch, grid };
  }

  /**
   * What a field given on a grid needs at a time, at a level, over a box of cells ({ low, high } along x, y and z, high
   * not included; the whole grid where none is given): { status: "grid", resources, bytes, total, held }, the resources
   * by name, the bytes of those not read yet and of all of them (`total`, held or not); { status: "rule" } where the
   * epoch is a rule's (nothing to fetch); or why none.
   */
  fieldNeeds(fieldId, time, { side = "at", level = 0, box = null } = {}) {
    const at = this.gridAt(fieldId, time, side);
    return at.result ?? at.grid.needs(at.epoch, time, side, { level, box });
  }

  /**
   * Read what a field given on a grid needs at a time, a level and a box, within a budget of bytes (by default the
   * reader's limit for a field shown, 256 MiB): resolves to { status: "read", bytes, resources }, { status:
   * "over_budget", bytes, budget }, or why none. What it reads is kept until releaseField. An AbortSignal (`signal`, a
   * seek's) cancels it: it resolves to { status: "cancelled" }, and what it read late is let go, not held.
   */
  async prepareField(fieldId, time, { side = "at", level = 0, box = null, budget = NAMES.grid_limits.held, signal = null } = {}) {
    const at = this.gridAt(fieldId, time, side);
    return at.result ?? at.grid.prepare(at.epoch, time, side, { level, box, budget, signal });
  }

  /**
   * The least and the most of a field's saved values on a grid at a level, over every epoch, from the index alone
   * (GridField.range): { low, high, chunks }, nothing fetched; or null where the run has no readable samples of it.
   */
  fieldRange(fieldId, { level = 0 } = {}) {
    return this.grids.get(fieldId)?.range(level) ?? null;
  }

  /**
   * Let go of what a field given on a grid asked to keep: the store's own budget again (64 MiB unless said). With `keep`
   * (resources' names), the field keeps exactly those and lets go of the rest, and the store's budget is left as it is
   * (revision 2.0, step 6: the view's ask).
   */
  releaseField(fieldId, { budget = 64 << 20, keep = null } = {}) {
    const grid = this.grids.get(fieldId);
    if (keep) grid?.keepOnly(keep);
    else grid?.release(budget);
  }

  /** What a field given on a grid keeps now: { resources, bytes }; null where the run has no readable samples of it. */
  fieldHeld(fieldId) {
    return this.grids.get(fieldId)?.holding() ?? null;
  }

  /** Each level of a field given on a grid: [{ level, factor, shape }], 0 the saved grid, the shape along x, y and z. */
  fieldLevels(fieldId) {
    return this.grids.get(fieldId)?.levels() ?? [];
  }

  /**
   * A field's saved times on a grid: { status: "times", times: Float64Array, segments: [{ segment, rows, leftLimit }] },
   * every saved row segment after segment; { status: "loading", resources } while they are not read; or why none.
   */
  fieldTimes(fieldId) {
    const grid = this.grids.get(fieldId);
    return grid ? grid.times() : { status: "unavailable", why: "no_field", reason: `The run has no readable samples of a field ${JSON.stringify(fieldId)}.` };
  }

  /**
   * A box (or a slice: a box one cell thick) of a field given on a grid at a time and a level, as one typed array of
   * values and one of whether each is given (GridField.box); { status: "loading" } while what it needs is not read.
   */
  fieldBox(fieldId, time, { side = "at", level = 0, box = null, member = 0 } = {}) {
    const at = this.gridAt(fieldId, time, side);
    return at.result ?? at.grid.box(at.epoch, time, side, { level, box, member });
  }

  /**
   * The saved rows of a field given on a grid about a time, and the weight between them, from the stream's times alone
   * (revision 2.0, step 6: the view's ask; GridField.rowsAt): { status: "grid", epoch_id, segment, rows: [r0] or [r0,
   * r1], how: "saved" | "held" | "interpolated", u, sampleTime, nextTime }; { status: "loading", resources } while those
   * times are not read; or { status: "unavailable", why, reason, sampleTime, nextTime } ("between_samples", "gap",
   * "unsaved", and those of a time outside the field's epochs).
   */
  fieldRows(fieldId, time, side = "at") {
    const at = this.gridAt(fieldId, time, side);
    return at.result ?? at.grid.rowsAt(at.epoch, time, side);
  }

  /**
   * One saved row of a field given on a grid (its segment and its row in it) over a box at a level, written into `into`,
   * a Float32Array the view keeps: the package's own 32 bits where it holds 32, and `none` where a value is not given
   * (GridField.rowInto). { status: "read", size, low, level, sampleTime }; { status: "loading", resources }; or why none.
   */
  fieldRow(fieldId, segment, row, { level = 0, box = null, member = 0, into = null, none = NaN } = {}) {
    const grid = this.grids.get(fieldId);
    if (!grid) return { status: "unavailable", why: "no_field", reason: `The run has no readable samples of a field ${JSON.stringify(fieldId)}.` };
    return grid.rowInto(segment, row, { level, box, member, into, none });
  }

  /**
   * One saved row of a field given on a grid at a level as views of its chunks' own numbers, with no copy, and its masks
   * the same (GridField.rowView): what fieldRow copies cell by cell, for a view that uploads each chunk as it stands (the
   * reader's speed round, point 6). { status: "read", size, level, sampleTime, per, member, dtype, values, validity,
   * present }; loading, or why none, as fieldRow says.
   */
  fieldRowView(fieldId, segment, row, { level = 0, member = 0 } = {}) {
    const grid = this.grids.get(fieldId);
    if (!grid) return { status: "unavailable", why: "no_field", reason: `The run has no readable samples of a field ${JSON.stringify(fieldId)}.` };
    return grid.rowView(segment, row, { level, member });
  }

  /**
   * Which cells of a field's grid at a level hold another number in fieldRow's 32 bits at row `b` than at row `a` of one
   * segment (GridField.rowChanges): { status: "read", count, changed, low, high }, so that a view uploads only those.
   */
  fieldRowChanges(fieldId, segment, a, b, { level = 0, member = 0, none = NaN } = {}) {
    const grid = this.grids.get(fieldId);
    if (!grid) return { status: "unavailable", why: "no_field", reason: `The run has no readable samples of a field ${JSON.stringify(fieldId)}.` };
    return grid.rowChanges(segment, a, b, { level, member, none });
  }

  // ---- what models a part, and a body's model (revision 2.0, step 8: modelled.js)

  /**
   * The run's physical approximations in the order written, each as the reader keeps it: { id, label, applies, says,
   * entry, pieces, parameters (each with the manifest's declaration), reads, sets } (modelled.js, physicalOf).
   */
  physical() {
    const declarations = declarationsOf(this.package?.manifest);
    return entriesOf(this.view).map((entry) => physicalOf(entry, declarations));
  }

  /**
   * The physical approximations that apply to an entity, to one of its tracks or to one of its shapes, each with which:
   * [{ entry, run, entity, tracks, shapes }] (modelled.js, modelledBy), in the run's order.
   */
  modelledBy(entityId) {
    return modelledBy(this.view, entityId);
  }

  /**
   * One physical approximation by its id, as physical() keeps it, or null. (The card's `run.entry(id)`: a run's `entry`
   * is its manifest entry already.)
   */
  modelledEntry(id) {
    return this.physical().find((item) => item.id === id) ?? null;
  }

  /** The manifest's declaration of a parameter ({ parameter_id, label, unit }), or null. */
  parameterOf(parameterId) {
    return declarationsOf(this.package?.manifest).get(parameterId) ?? null;
  }

  /** The declared entities of a type, their ids in the run's order. */
  entitiesOfType(type) {
    return entitiesOfType(this.view, type);
  }

  /** A body's model (body_model@1) as the view's binding needs it, or null where the run declares none (modelled.js, bodyModelOf). */
  bodyModel(entityId) {
    return bodyModelOf(this.view, entityId);
  }

  /** Every body model of the run, in the order written, each as bodyModel gives it. */
  bodyModels() {
    const list = Array.isArray(this.view?.body_models) ? this.view.body_models : [];
    return list.filter((model) => isObject(model) && typeof model.entity_id === "string").map((model) => bodyModelOf(this.view, model.entity_id));
  }

  /** The reader of an exchange, or the answer that says why there is none. */
  exchangeOf(trackId) {
    const found = typeof trackId === "string" ? this.exchanges.get(trackId) : undefined;
    return found ? { reader: found } : { result: { status: "unavailable", why: "no_exchange", reason: `The run has no readable exchange ${JSON.stringify(trackId)}.` } };
  }

  /**
   * What an exchange needs over a stretch of time (from, to]: { status: "exchange", resources, bytes } (the bytes of those
   * not read yet), or { status: "loading", resources } while its segments' times are not read (ExchangeReader.needs). A
   * row says what moved since the row saved before it, so a stretch holds the rows saved after `from` and at or before `to`.
   */
  exchangeNeeds(trackId, from, to) {
    const at = this.exchangeOf(trackId);
    return at.result ?? at.reader.needs(from, to);
  }

  /**
   * Read what an exchange needs over a stretch, within a budget of bytes (256 MiB unless said), as requests no seek cancels;
   * an AbortSignal (`signal`) cancels them, and nothing late is kept: resolves to { status: "read" }, { status: "over_budget",
   * bytes, budget }, { status: "cancelled" }, or why none. What it reads is kept until releaseExchange.
   */
  async prepareExchange(trackId, from, to, { budget = NAMES.grid_limits.held, signal = null } = {}) {
    const at = this.exchangeOf(trackId);
    return at.result ?? at.reader.prepare(from, to, { budget, signal });
  }

  /**
   * The cells one body (`entity`, an entity's id or a member's) or every body took from or gave to over a stretch (from,
   * to], each with its summed amount, signed as recorded: { status: "summed", cells: Uint32Array, amounts: Float64Array,
   * positive, unit, epoch_id, rows } in increasing order of cell, for one member of a field that lists members (`member`,
   * its id or its place); { status: "loading", resources } while a row is not read; or why not (ExchangeReader.cells).
   * Slots of one body that name one cell add, as every row of the stretch does; no object is made for a cell or a slot.
   */
  exchangeCells(trackId, from, to, { entity = null, member = 0 } = {}) {
    const at = this.exchangeOf(trackId);
    return at.result ?? at.reader.cells(from, to, { entity, member });
  }

  /**
   * Each body's total over a stretch (from, to], signed as recorded: { status: "summed", bodies, totals: Float64Array,
   * positive, unit, rows }, with `total` where one body is asked (ExchangeReader.totals): the track's entity ids, or a
   * population's member numbers in increasing order.
   */
  exchangeTotals(trackId, from, to, { entity = null, member = 0 } = {}) {
    const at = this.exchangeOf(trackId);
    return at.result ?? at.reader.totals(from, to, { entity, member });
  }

  /** Let go of what an exchange asked to keep: the store's own budget again (64 MiB unless said). */
  releaseExchange(trackId, { budget = 64 << 20 } = {}) {
    this.exchanges.get(trackId)?.release(budget);
  }

  /** The epoch of a domain in force at a time, on a side (its declaration, as the view gives it), or null. */
  epoch(domainId, time, side = "at") {
    return this.domains.get(domainId)?.epochAt(time, side) ?? null;
  }

  /**
   * A population at a time, on a side (populations@1): the table of its epoch in force then, as typed arrays over the
   * store's own bytes, the same object at every call within the epoch.
   *   { status: "read", population, epoch, count, of, numbers, birth_s, born, death_s, retired, parent, has_parent }
   * `count` is its number of members; `numbers` each member's number, strictly increasing (member k's id is the
   * population's id, the mark and numbers[k]); a column the epoch does not give is null. `of` is what each member is ({
   * type, label }). Or { status: "loading" } (see prepare), or unavailable with its reason. Nothing is made for a member.
   */
  population(domainId, time, side = "at", { needs = null, keep = null } = {}) {
    const population = this.populations.get(domainId);
    if (!population) return UNAVAILABLE(`The run has no readable population ${JSON.stringify(domainId)}.`);
    const epoch = population.epochAt(time, side);
    if (!epoch) return UNAVAILABLE("The population has no epoch at this time.");
    const table = population.tableOf(epoch, needs, keep);
    if (table === undefined) return LOADING;
    if (!table) return UNAVAILABLE("The population's table of this epoch cannot be read.");
    return { status: "read", population: population.id, of: population.of, joins: population.joins, fromEntity: population.fromEntity, toEntity: population.toEntity, ...table };
  }

  /**
   * One member of a population at a time, on a side, by its id (`bodies:17`): its row of the table of the epoch in force,
   * and its life read from it.
   *   { status: "read", id, population, number, label, type, epoch, row, alive, birth_s, death_s, parent }
   * `label` is what the population calls a member with its number ("Body 17"); `birth_s` and `death_s` are null where it is
   * born at the run's start or there at its end; `parent` is its parent's id, or null; `alive` whether it is alive then.
   * Unavailable where the id is no member's of a population of the run, written another way than the one, or not in the
   * table of the epoch in force (it is alive at no time of that epoch); loading while the table is not read.
   */
  member(id, time, side = "at", { needs = null, keep = null } = {}) {
    const parts = memberParts(id), population = parts ? this.populations.get(parts[0]) : undefined, number = population ? memberNumber(parts[1]) : null;
    if (number === null) return UNAVAILABLE(`${JSON.stringify(id)} is the id of no member of a population of the run, written the one way.`);
    const found = this.population(population.id, time, side, { needs, keep });
    if (found.status !== "read") return found;
    const row = standsIn(found.numbers, number);
    if (row < 0) return UNAVAILABLE(`The member ${JSON.stringify(id)} is not in its population's table at this time: it is alive at no time of the epoch ${JSON.stringify(found.epoch)}.`);
    const life = PopulationReader.lifeAt(found, row), parent = found.has_parent && found.has_parent[row] ? memberId(population.id, found.parent[row]) : null;
    const read = { status: "read", id: memberId(population.id, number), population: population.id, number, label: `${population.of.label} ${number}`, type: population.of.type, epoch: found.epoch, row, alive: population.aliveAt(number, time, side) === true, ...life, parent };
    // A junction of a large sheet (revision 2.0, step 5): its two ends, each a member's id of the population it joins or
    // the one declared entity named on the domain, and its seam's two places, or null where it has none.
    if (population.joins) {
      read.from = found.from ? memberId(population.joins, found.from[row]) : population.fromEntity;
      read.to = found.to ? memberId(population.joins, found.to[row]) : population.toEntity;
      read.seam = found.has_seam && found.has_seam[row] ? [Array.from(found.seam.subarray(6 * row, 6 * row + 3)), Array.from(found.seam.subarray(6 * row + 3, 6 * row + 6))] : null;
    }
    return read;
  }

  /** One row of an array, for `length` numbers from its start: a typed view over the store's chunk (no copy), or undefined
   *  while its resource is not read (it is put in `needs`; one read from is put in `keep`). */
  rowView(id, row, length, needs, keep) {
    const store = this.store, name = store.resourceOf(id, store.chunkOf(id, row));
    if (!store.isRead(name)) return needs?.add(name), undefined;
    keep?.add(name);
    const at = store.row(id, row);
    return at.values.subarray(at.offset, at.offset + length);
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
  /**
   * Read the run's evidence where it was left for later (openRun's `evidence: "later"`), once: resolves to
   * { status: "read" } once it is read and held as readRun holds it, its problems said in the run's list (at its end, where
   * readRun says them among the rest). A run whose evidence was read as it opened resolves at once.
   */
  readEvidence() {
    if (!this.evidenceRead) {
      this.evidenceRead = (this.evidenceLater ? this.evidenceLater() : Promise.resolve({ status: "read" })).then(
        (done) => ((this.evidenceDone = "read"), done),
        (error) => {
          this.evidenceDone = "failed";
          throw error;
        },
      );
    }
    return this.evidenceRead;
  }

  /** Where the run's evidence stands: "now" (read as the run opened), "later" (not asked yet), "reading", or "read". */
  get evidenceState() {
    if (!this.evidenceLater) return "now";
    if (!this.evidenceRead) return "later";
    return this.evidenceDone ?? "reading";
  }

  alive(entityId, time, side = "at") {
    const inRun = side === "before" ? this.start < time && time <= this.end : this.start <= time && time <= this.end;
    return inRun && this.lives(entityId, time, side);
  }

  /**
   * Each declared entity's life as an interval of the run's times, worked out once a run (the reader's speed round,
   * point 3), so that whether a body is alive at a time is a comparison its caller makes (`aliveIn`) and not a call a
   * body a frame: { start, end, ids, index: Map(id -> place), birth: Float64Array, death: Float64Array }, a null birth
   * -Infinity and a null death Infinity. A member of a population has none here (its life is its row of the table in
   * force: `alive`, or memberSpans and memberAliveIn): `aliveIn` says null of it, and of an id the run does not hold, false.
   */
  lifeSpans() {
    if (this.spans) return this.spans;
    const lives = this.read?.lives ?? new Map(), ids = [...lives.keys()], birth = new Float64Array(ids.length), death = new Float64Array(ids.length);
    for (const [k, id] of ids.entries()) {
      const life = lives.get(id);
      birth[k] = life.birth_s === null ? -Infinity : life.birth_s;
      death[k] = life.death_s === null ? Infinity : life.death_s;
    }
    this.spans = Object.freeze({ start: this.start, end: this.end, ids, index: new Map(ids.map((id, k) => [id, k])), birth, death, populations: new Set(this.populations.keys()) });
    return this.spans;
  }

  /**
   * The lives of a population's members at a time, on a side, as spans of the table of the epoch in force then (the
   * reader's speed round, again: a member's life a comparison its caller makes, memberAliveIn, and not a call a member a
   * frame): PopulationReader.spansOf that table, the same object for as long as it is in force; null where the run has
   * no such population, no epoch is in force (outside the run) or its table cannot be read; undefined while the table is
   * not read (what it needs is put in `needs`, what it reads in `keep`). A member's row of them is memberRow's.
   */
  memberSpans(populationId, time, side = "at", needs = null, keep = null) {
    const population = this.populations.get(populationId);
    const epoch = population ? population.epochAt(time, side) : null;
    if (!epoch) return null;
    const table = population.tableOf(epoch, needs, keep);
    return table ? population.spansOf(table) : table;
  }

  /**
   * Each entity of a list (a track's `entities`) by its place in the run's life spans (lifeSpans), made once for the list:
   * its place; -1 where the run records no life for it (`lives` says false of it); -2 for a member of a population of the
   * run, whose life `lives` reads from its population's table.
   */
  lifePlacesOf(entities) {
    const kept = (this.lifePlaces ??= new WeakMap());
    let places = kept.get(entities);
    if (!places) {
      const spans = this.lifeSpans();
      places = Int32Array.from(entities, (id) => {
        const parts = memberParts(id);
        return parts && this.populations.has(parts[0]) ? -2 : (spans.index.get(id) ?? -1);
      });
      kept.set(entities, places);
    }
    return places;
  }

  /**
   * The junction an entity is (junctions@1): { id, from, to, intervals }, the entity its first relationship
   * (junction_from) names, the one its second (junction_to) names, and the intervals both hold over; or null where the
   * entity is no junction, or one whose relationships are not as the contract states them (said by the validators). A
   * quantity of junctions that is `directed` from_to counts positive from `from` to `to`.
   */
  junction(entityId) {
    return this.junctions.get(entityId) ?? null;
  }

  /**
   * Whether an entity is alive at a time, on a side, as `lives` says, and for a member of a population of the run, from its
   * row of the population's table in force then: undefined while that table is not read (what it needs is put in `needs`).
   */
  liveAt(entityId, time, side, needs = null, keep = null) {
    const parts = memberParts(entityId), population = parts ? this.populations.get(parts[0]) : undefined;
    if (!population) return this.lives(entityId, time, side);
    const number = memberNumber(parts[1]);
    return number === null ? false : population.aliveAt(number, time, side, needs, keep);
  }

  /** Whether a time lies in an entity's lifetime, on a side; false for an entity whose lifetime cannot be read. A member of a
   *  population is alive where its row of the population's table in force says so (false while that table is not read). */
  lives(entityId, time, side = "at") {
    const parts = memberParts(entityId), population = parts ? this.populations.get(parts[0]) : undefined;
    if (population) return this.liveAt(entityId, time, side) === true;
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
   * Every frame of the run in the world at a time, typed (the scale round, for many bodies): each frame's place and turn
   * composed along its parents in 64-bit numbers, as `frame` composes it (the same 64 bits), each frame composed once and
   * each parent's world used by all its children, in the run's order of frames:
   *   { status: "read" | "loading", ids, count, positions: Float64Array(3 count), orientations: Float64Array(4 count),
   *     valid: Uint8Array(count) }
   * `ids` is the run's list of frame ids, the same list at every call; `valid` is 1 where the frame, and every frame it
   * hangs from, is given at the time on the side (where `frame` says available). Written into the caller's own arrays
   * where given (`positions`, `orientations`, `valid`, of those lengths at least), else into the run's own buffers, written
   * anew at each call. Each pose track is read once for all its frames (every entity at once) and each phase track once;
   * nothing is made for a frame. `loading` where something it needs is not read (put in `needs`; what is read, in `keep`).
   * `frames`, where given, names the frames wanted: a list of frame ids, or a Uint8Array over `ids` (1 for a frame
   * wanted), made once by the caller and given again at each call (what it needs is worked out once for that list). Then
   * only those frames and every frame they hang from are composed, and only the pose and phase tracks that place them are
   * read; every other frame's `valid` is 0 and its place and turn are not written. Where none are named, every frame is.
   */
  framesAt(time, side = "at", { positions = null, orientations = null, valid = null, needs = null, keep = null, frames = null } = {}) {
    const layout = (this.frameLayout ??= frameLayoutOf(this)), count = layout.ids.length;
    positions ??= this.framePositions ??= new Float64Array(3 * count);
    orientations ??= this.frameOrientations ??= new Float64Array(4 * count);
    valid ??= this.frameValid ??= new Uint8Array(count);
    const plan = frames ? framePlanOf(this, layout, frames) : null;
    let loading = false;
    const poses = layout.poseTracks.map((track, t) => {
      if (plan && !plan.poses[t]) return null;
      const at = this.posesAt(track, time, side, needs, keep);
      if (at.status === "loading") loading = true;
      return at.positions ? at : null;
    });
    const phases = layout.phaseTracks.map((id, t) => {
      if (plan && !plan.phases[t]) return null;
      const at = this.entitiesAt(id, time, side, { needs, keep });
      if (at.status === "loading") loading = true;
      return at.values ? at : null;
    });
    if (plan) for (const k of plan.others) valid[k] = 0;
    const local = layout.local, scratch = layout.scratch;
    for (const k of plan ? plan.order : layout.order) {
      const how = layout.how[k], parent = layout.parent[k];
      valid[k] = 0;
      if (how.kind === "none" || parent === -2 || (parent >= 0 && !valid[parent])) continue;
      if (how.kind === "static") {
        local.set(how.position, 0);
        local.set(how.orientation, 3);
      } else if (how.kind === "pose") {
        const at = poses[how.track];
        if (!at || !at.valid[how.entity]) continue;
        for (let n = 0; n < 3; n += 1) local[n] = at.positions[3 * how.entity + n];
        for (let n = 0; n < 4; n += 1) local[3 + n] = at.orientations[4 * how.entity + n];
      } else {
        const at = phases[how.track];
        if (!at || !at.valid[0]) continue;
        phaseAttachmentInto(how.attachment, at.values[0], local, 0, local, 3, scratch);
      }
      if (parent === -1) composeInto(WORLD_PLACE, 0, WORLD_TURN, 0, local, 0, local, 3, positions, 3 * k, orientations, 4 * k);
      else composeInto(positions, 3 * parent, orientations, 4 * parent, local, 0, local, 3, positions, 3 * k, orientations, 4 * k);
      valid[k] = 1;
    }
    return { status: loading ? "loading" : "read", ids: layout.ids, count, positions, orientations, valid };
  }

  /**
   * `framesAt` in one pass (the reader's speed round, point 2), beside it: the same arguments, the same arrays written and
   * the same answer, bit for bit, with the same rows read, the same resources put in `needs` and `keep` and the same
   * problems noted; but each phase track's value for its first entity is read in one pass (phasesOnce): each stream's
   * segment and place found once, and no call of `entitiesAt` for a track. `framesAt` stays as it was (each phase track
   * read by a call of `entitiesAt`, which the parity file counts); this is held to it bit for bit
   * (tests/spatial_reader_speed.test.mjs).
   */
  framesAtOnce(time, side = "at", { positions = null, orientations = null, valid = null, needs = null, keep = null, frames = null } = {}) {
    const layout = (this.frameLayout ??= frameLayoutOf(this)), count = layout.ids.length;
    positions ??= this.framePositions ??= new Float64Array(3 * count);
    orientations ??= this.frameOrientations ??= new Float64Array(4 * count);
    valid ??= this.frameValid ??= new Uint8Array(count);
    const plan = frames ? framePlanOf(this, layout, frames) : null, spans = this.lifeSpans();
    let loading = false;
    // Each declared entity's life compared with the run's spans, no call of `lives` (the reader's speed round, again).
    const poses = layout.poseTracks.map((track, t) => {
      if (plan && !plan.poses[t]) return null;
      const at = this.posesAt(track, time, side, needs, keep, spans);
      if (at.status === "loading") loading = true;
      return at.positions ? at : null;
    });
    // Each phase track's value for its first entity, read in one pass (phasesOnce): each stream's segment and place found
    // once, and no call of entitiesAt for a track (the reader's speed round, point 2).
    if (this.phasesOnce(layout, plan, time, side, needs, keep, spans)) loading = true;
    const phaseValue = layout.phaseValue, phaseValid = layout.phaseValid;
    if (plan) for (const k of plan.others) valid[k] = 0;
    const local = layout.local, scratch = layout.scratch;
    for (const k of plan ? plan.order : layout.order) {
      const how = layout.how[k], parent = layout.parent[k];
      valid[k] = 0;
      if (how.kind === "none" || parent === -2 || (parent >= 0 && !valid[parent])) continue;
      if (how.kind === "static") {
        local.set(how.position, 0);
        local.set(how.orientation, 3);
      } else if (how.kind === "pose") {
        const at = poses[how.track];
        if (!at || !at.valid[how.entity]) continue;
        for (let n = 0; n < 3; n += 1) local[n] = at.positions[3 * how.entity + n];
        for (let n = 0; n < 4; n += 1) local[3 + n] = at.orientations[4 * how.entity + n];
      } else {
        if (!phaseValid[how.track]) continue;
        phaseAttachmentInto(how.attachment, phaseValue[how.track], local, 0, local, 3, scratch);
      }
      if (parent === -1) composeInto(WORLD_PLACE, 0, WORLD_TURN, 0, local, 0, local, 3, positions, 3 * k, orientations, 4 * k);
      else composeInto(positions, 3 * parent, orientations, 4 * parent, local, 0, local, 3, positions, 3 * k, orientations, 4 * k);
      valid[k] = 1;
    }
    return { status: loading ? "loading" : "read", ids: layout.ids, count, positions, orientations, valid };
  }

  /**
   * Each phase track's value for its first entity at a time, for framesAtOnce, in one pass: { layout.phaseValue,
   * layout.phaseValid } written in place (1 where `entitiesAt` would give the track's first entity a value), the tracks
   * a plan leaves out not read. Each stream's segment and place (segmentAt, locate) are found once for all its tracks;
   * each track's rows are read by the reader's own row kernel (entityRow) and its value is the one `entitiesAt` gives,
   * by the same steps in the same order (entityRows): the same rows read, the same resources put in `needs` and `keep`,
   * the same problems noted, the same 64-bit number. A track this pass does not read (not on entities, of a population,
   * of more than one array, of more than one number a row, or turned along an arc) is read by `entitiesAt`, as before.
   * Its first entity's life is compared with the run's spans (`spans`, lifeSpans), as `lives` says it, with no call of it.
   * Returns whether something it needs is not read.
   */
  phasesOnce(layout, plan, time, side, needs, keep, spans = this.lifeSpans()) {
    const count = layout.phaseTracks.length, byNumber = typeof time === "number" && time === time, before = side === "before";
    const value = (layout.phaseValue ??= new Float64Array(count)), ok = (layout.phaseValid ??= new Uint8Array(count));
    const places = (layout.streamPlaces ??= new Map());
    places.clear();
    let loading = false;
    const byTrack = (t, id) => {
      const at = this.entitiesAt(id, time, side, { needs, keep });
      if (at.status === "loading") loading = true;
      if (at.values && at.valid[0]) (value[t] = at.values[0]), (ok[t] = 1);
    };
    for (let t = 0; t < count; t += 1) {
      ok[t] = 0;
      if (plan && !plan.phases[t]) continue;
      const id = layout.phaseTracks[t], track = this.tracks.get(id), role = track?.role;
      if (!(track && track.axis === "entity" && !track.population && Object.keys(track.layout).length === 1 && track.layout[role] === 1)) {
        byTrack(t, id);
        continue;
      }
      // The stream's segment, found once for every track on the stream; the place of the time among its samples, once.
      let place = places.get(track.stream);
      if (!place) places.set(track.stream, (place = { segment: this.segmentAt(track.stream, time, side), where: undefined, problem: null }));
      const segment = place.segment;
      if (!segment) continue; // nothing was recorded at this time
      const entry = track.entries.get(segment.id);
      if (!entry) continue; // the track has nothing recorded in this stretch
      const policy = entry.policy[role];
      if (policy === "slerp") {
        byTrack(t, id);
        continue;
      }
      if (place.where === undefined && !place.problem) {
        try {
          place.where = this.locate(segment, time, needs, keep);
        } catch (error) {
          if (!(error instanceof ReplayProblem)) throw error;
          place.problem = error;
        }
      }
      if (place.problem) {
        this.note(place.problem); // as entitiesAt notes it for each track (a problem is said once)
        continue;
      }
      const where = place.where;
      if (!where) {
        loading = true;
        continue;
      }
      if (where.outside) continue;
      try {
        const exact = where.next === undefined, terminal = segment.leftLimit && where.row === segment.rows - 1;
        let status, first, second = null;
        if (exact && side === "before" && policy === "hold" && where.row > 0 && !terminal) {
          status = "held";
          first = this.entityRow(track, entry, where.row - 1, needs, keep);
        } else {
          first = this.entityRow(track, entry, where.row, needs, keep);
          if (exact) status = "saved";
          else if (policy === "sample_only") continue;
          else if (policy === "hold") status = "held";
          else if (where.time1 - where.time0 > entry.policy.max_gap_s) continue;
          else {
            status = "interpolated";
            second = first ? this.entityRow(track, entry, where.next, needs, keep) : null;
          }
        }
        if (!first || (status === "interpolated" && !second)) {
          loading = true;
          continue;
        }
        // Its first entity's life by the run's spans (a member of a population, or a time that is no number, by `lives`).
        const place = byNumber ? this.lifePlacesOf(track.entities)[0] : -2;
        if (!(place === -2 ? this.lives(track.entities[0], time, side) : livesIn(spans, place, time, before))) continue;
        if ((first.mask !== null && first.mask[0] === 0) || (second !== null && second.mask !== null && second.mask[0] === 0)) continue;
        value[t] = status === "interpolated" ? first.values[0] + where.u * (second.values[0] - first.values[0]) : first.values[0];
        ok[t] = 1;
      } catch (error) {
        if (!(error instanceof ReplayProblem)) throw error;
        this.note(error);
      }
    }
    return loading;
  }

  /**
   * Every phase track of the run at a time, typed (the scale round: a turning part's angle, for many bodies): each
   * track's value for each of its entities, by its own policy as `sample` reads it, in the run's order of tracks and each
   * track's order of entities:
   *   { status: "read" | "loading", ids, starts: Uint32Array(tracks + 1), count, values: Float64Array(count),
   *     valid: Uint8Array(count) }
   * `ids` the phase tracks' ids and `starts[t]` where track t's entities begin, the same at every call. Written into the
   * caller's own arrays where given, else into the run's own buffers, written anew at each call; each track read once
   * (entitiesAt), nothing made for an entity.
   */
  phasesAt(time, side = "at", { values = null, valid = null, needs = null, keep = null } = {}) {
    const layout = (this.phaseLayout ??= phaseLayoutOf(this)), count = layout.starts[layout.ids.length];
    values ??= this.phaseValues ??= new Float64Array(count);
    valid ??= this.phaseValid ??= new Uint8Array(count);
    let loading = false;
    for (const [t, id] of layout.ids.entries()) {
      const at = this.entitiesAt(id, time, side, { needs, keep }), start = layout.starts[t], end = layout.starts[t + 1];
      if (at.status === "loading") loading = true;
      for (let n = start; n < end; n += 1) {
        const given = Boolean(at.values && at.valid[n - start]);
        valid[n] = given ? 1 : 0;
        values[n] = given ? at.values[n - start] : 0;
      }
    }
    return { status: loading ? "loading" : "read", ids: layout.ids, starts: layout.starts, count, values, valid };
  }

  /**
   * Put in `needs` the resources the state of a track at a time needs, for all its entities at once, and in `keep`
   * those already read: the sample on which the time lies (and the one before it, for a held array on the side
   * `before`), or the sample before the time and, where an array interpolates across a gap the track allows, the next.
   */
  touch(trackId, time, side, needs, keep) {
    const track = this.tracks.get(trackId), segment = track ? this.segmentAt(track.stream, time, side) : null;
    const entry = segment ? track.entries.get(segment.id) : null;
    // A member's life is read from its population's table: the table of a population's track's entry, and of the epoch in
    // force of each population a track's entities are members of (a followed member's own track).
    if (track?.population && entry) track.population.touchEpoch(track.population.epochOf(entry.epoch), needs, keep);
    for (const id of track?.entities ?? []) {
      const parts = memberParts(id), population = parts ? this.populations.get(parts[0]) : undefined;
      if (population) population.touch(time, side, needs, keep);
    }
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
    const terminal = segment.leftLimit && where.row === segment.rows - 1; // a left-limit sample is read as it is
    let rows = [where.row];
    if (where.next === undefined && side === "before" && where.row > 0 && policies.includes("hold") && !terminal) rows = policies.every((policy) => policy === "hold") ? [where.row - 1] : [where.row, where.row - 1];
    if (where.next !== undefined && policies.some((policy) => INTERPOLATED.includes(policy)) && !policies.includes("sample_only") && where.time1 - where.time0 <= entry.policy.max_gap_s) rows.push(where.next);
    for (const id of Object.values(entry.arrays)) {
      for (const row of rows) {
        const name = this.store.resourceOf(id, this.store.chunkOf(id, row));
        (this.store.isRead(name) ? keep : needs).add(name);
      }
    }
    // A static array of the entry (a curve's material coordinates) is read whole.
    for (const id of Object.values(entry.statics ?? {})) for (const chunk of this.store.descriptor(id).chunks) (this.store.isRead(chunk.resource) ? keep : needs).add(chunk.resource);
  }

  /**
   * Every track's touch and every domain's at a time, at once (the reader's speed round, point 1): what they need is put
   * in `needs` and what they read from in `keep`, as `touch` of each track and each domain's own touch would put them.
   * Returns whether nothing about the time changed since the last call: `true` where every stream stands in the segment
   * it stood in, on a saved row or between two as it stood, the rows about the time (the row it stands on or after, the
   * one before and the one after) lie in the chunks they lay in for every array of the segment's tracks (and its times),
   * on the same side, every domain is in the same epoch and holds as many static arrays read whole, and every resource
   * kept then is still read: then no track is touched, and `keep` is given the resources kept then. Else every track and
   * domain is touched, and `false`. A touch of a row's chunks reads only rows about the time, and only by which chunk
   * holds them; so two times with the same rows' chunks touch the same resources (the rule is written out in
   * touchKey). A run of populations is keyed as any other, with each population's tables read (the reader's speed round,
   * again: a population's track touches its entry's epoch's table until it is read). A time outside what a stream
   * recorded, and a time whose stream's times are not read yet, are touched whole every time. Nothing is let go here:
   * a resource kept then and let go since is touched again, and needed. `slot` names whose last call it is: "frame" (the
   * default) for the time placed; another (the view's prefetch, "ahead") keeps a last call of its own, so that asking
   * ahead of the playhead does not make the next frame touch whole.
   */
  touchAll(time, side = "at", needs = new Set(), keep = new Set(), slot = "frame") {
    const own = slot === "frame" ? null : (this.touchSlots ??= new Map()).get(slot) ?? this.touchSlots.set(slot, { last: null, keys: null }).get(slot);
    const last = own ? own.last : this.touchedLast, key = this.touchKey(time, side, last?.key ?? null, own);
    if (key !== null && last && key === last.key) {
      let held = true;
      for (const name of last.keep) if (!this.store.isRead(name)) held = false;
      if (held) {
        for (const name of last.keep) keep.add(name);
        return true;
      }
    }
    const wanted = new Set(), kept = new Set();
    for (const id of this.tracks.keys()) this.touch(id, time, side, wanted, kept);
    for (const domain of this.domains.values()) domain.touch(time, side, wanted, kept);
    for (const name of wanted) needs.add(name);
    for (const name of kept) keep.add(name);
    const stored = key !== null && !wanted.size ? { key, keep: kept } : null;
    if (own) own.last = stored;
    else this.touchedLast = stored;
    return false;
  }

  /**
   * Where the run stands at a time for `touchAll`, as one number array kept by the run and written in place (two kept,
   * one the last call's, `last`, so that nothing is made at a frame); null where it cannot be said without touching. For
   * each stream: its segment's place among its segments (-1: none), whether the time lies between two saved rows, and the
   * cell of the segment's cuts (every chunk's first row, of its times and of every array of its tracks' entries in it)
   * that holds the row before, the row, and the row after. Rows in one cell lie in one chunk of every such array, so a
   * touch that reads rows about the time reads the same chunks. For each domain: its epoch's place, how many static
   * arrays it holds read whole (a domain touches only those it does not hold), and for a population how many of its
   * epochs' tables it holds (a population's track touches its entry's epoch's table until it is held). Then the side.
   */
  touchKey(time, side, last, slot = null) {
    if (!this.store) return null;
    const plan = (this.touchPlan ??= touchPlanOf(this));
    const pair = () => [new Float64Array(plan.length), new Float64Array(plan.length)];
    const keys = slot ? (slot.keys ??= pair()) : (this.touchKeys ??= pair());
    const key = keys[0] === last ? keys[1] : keys[0];
    let at = 0;
    for (const { stream, cuts } of plan.streams) {
      const segment = this.segmentAt(stream, time, side);
      if (!segment) {
        key.fill(-1, at, at + 5);
        at += 5;
        continue;
      }
      let where;
      try {
        where = this.locate(segment, time, null, null);
      } catch (error) {
        if (!(error instanceof ReplayProblem)) throw error;
        return null; // touched whole, where the problem is said
      }
      if (!where || where.outside) return null;
      const bounds = cuts.get(segment.id);
      key[at] = this.streams.get(stream).segments.indexOf(segment);
      key[at + 1] = where.next === undefined ? 0 : 1;
      key[at + 2] = cellOf(bounds, where.row - 1);
      key[at + 3] = cellOf(bounds, where.row);
      key[at + 4] = cellOf(bounds, where.row + 1);
      at += 5;
    }
    for (const domain of this.domains.values()) {
      const epoch = domain.epochAt(time, side);
      key[at] = epoch ? domain.epochs.indexOf(epoch) : -1;
      key[at + 1] = domain.wholes.size;
      key[at + 2] = domain.tables?.size ?? 0;
      at += 3;
    }
    key[at] = side === "before" ? 1 : 0;
    // The same as the last only where every number is: compared here, so that the caller compares the arrays by identity.
    if (last && last !== key && last.length === key.length) {
      let same = true;
      for (let n = 0; n < key.length && same; n += 1) same = key[n] === last[n];
      if (same) return last;
    }
    return key;
  }

  /**
   * Read what the state at a time needs. Each call is a seek with a number of its own; requests of an older seek
   * that the newer one does not need are cancelled. Resolves to { seek, current }: `current` is false where a later
   * seek has been made meanwhile, and then the state must not be shown.
   */
  async prepare(time, { side = "at", tracks = [...this.tracks.keys()], domains = [...this.domains.keys()] } = {}) {
    const seek = ++this.seek;
    try {
      for (let round = 0; round < 8; round += 1) {
        const needs = new Set(), keep = new Set();
        for (const id of tracks) this.touch(id, time, side, needs, keep);
        for (const id of domains) this.domains.get(id)?.touch(time, side, needs, keep);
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
   * What the whole check holds of the rows of one track's entry, read whole: an unmasked direction is a unit vector, an
   * unmasked category is a number its quantity names, and no unmasked sample of an entity lies outside its lifetime (a
   * segment's left-limit sample is the state just before its time, and is judged on the side `before`). A row of a track
   * on a curve's points holds one place for each of the epoch's points, and is a sample of the curve's entity where any
   * of them is unmasked. Each is said once for each array or entity.
   */
  checkRows(track, entry, segment, times, values) {
    // A population's track holds one place for each member of its entry's epoch, named from the epoch's table where the
    // population is held (populations@1).
    const population = track.population, table = population?.held ? population.tables.get(entry.epoch) : null;
    const count = track.axis === "entity" && !population ? track.entities.length : entry.count, mask = values.validity ?? null, file = this.entry.view;
    const places = population ? { length: count } : track.axis === "entity" ? track.entities : entry.ids ?? Array.from({ length: count }, (_, place) => place);
    const nameOf = (place) => (population ? (table ? memberId(population.id, table.numbers[place]) : `the member at place ${place}`) : places[place]);
    const masked = (row, place) => mask !== null && mask[row * count + place] === 0;
    if (track.unitRole) {
      const width = track.layout[track.unitRole], rows = values[track.unitRole], bound = NAMES.unit_norm_bound.float64;
      find: for (let row = 0; row < times.length; row += 1) {
        for (let place = 0; place < count; place += 1) {
          if (masked(row, place)) continue;
          const start = (row * count + place) * width, length = norm(rows.subarray(start, start + width));
          if (Math.abs(length - 1) > bound) {
            this.note(new ReplayProblem("unit.norm", `${file}: the array ${JSON.stringify(entry.arrays[track.unitRole])} of the track ${JSON.stringify(track.id)} holds at row ${row} for ${JSON.stringify(nameOf(place))} a direction of norm ${length}, further from 1 than ${bound}.`, file, `${entry.at}.arrays.${track.unitRole}`));
            break find;
          }
        }
      }
    }
    if (track.categories) {
      const stray = values.value.find((value, n) => (mask === null || mask[n] !== 0) && !Object.hasOwn(track.categories, String(value)));
      if (stray !== undefined) this.note(new ReplayProblem("quantity.category", `${file}: the categorical array ${JSON.stringify(entry.arrays.value)} of the track ${JSON.stringify(track.id)} stores ${stray}, which its categories (${Object.keys(track.categories).join(", ")}) do not name.`, file, `${entry.at}.arrays.value`));
    }
    // Each chunk's least and most, where a scale is read from the values (revision 2.0, step 4: check.js, rangesWrong).
    if (givesRange(track.declared, "value")) {
      const id = entry.arrays.value, store = this.store;
      for (const [k, said] of rangesWrong(store.descriptor(id), values.value, mask)) this.note(new ReplayProblem("chunk.range", `${store.file}: chunk ${k} of ${JSON.stringify(id)} ${said}.`, store.file, `arrays.${id}.chunks[${k}]`));
    }
    // A member of a population's track lives as its row of the entry's epoch's table says, where the population is held
    // (rule 5): only a member born or retired within the run can be outside its life. Said once for the entry.
    if (population) {
      if (!table) return;
      const { born, birth_s: birth, retired, death_s: death } = table, last = times.length - 1;
      for (let place = 0; place < count; place += 1) {
        const b = born && born[place] ? birth[place] : null, d = retired && retired[place] ? death[place] : null;
        if (b === null && d === null) continue;
        for (let row = 0; row < times.length; row += 1) {
          if (masked(row, place)) continue;
          const before = segment.leftLimit && row === last, time = times[row];
          if (before ? (b === null || b < time) && (d === null || time <= d) : (b === null || b <= time) && (d === null || time < d)) continue;
          this.note(new ReplayProblem("lifetime.sample", `${file}: the track ${JSON.stringify(track.id)} gives the member ${JSON.stringify(nameOf(place))} an unmasked sample at ${time}${before ? " (a left-limit sample, the state just before that time)" : ""}, outside its lifetime [${b}, ${d}): there is no state outside a life.`, file, `${entry.at}.arrays.${entry.arrays.validity ? "validity" : Object.keys(track.layout)[0]}`));
          return;
        }
      }
      return;
    }
    // The lifetime of a track on a domain's elements is the domain's entity's: sampled in a row where any element is unmasked.
    const unmasked = (row, place) => {
      if (track.axis === "entity") return !masked(row, place);
      for (let element = 0; element < count; element += 1) if (!masked(row, element)) return true;
      return false;
    };
    for (const [place, entityId] of track.entities.entries()) {
      const life = this.read.lives.get(entityId);
      if (!life) continue; // its lifetime cannot be read, which is said of the entity
      // Its lifetime as the run's lives give it (a member's: its population's, once held), not the run's time: as the tools'
      // validator reads it (check_lives).
      const { birth_s: birth, death_s: death } = life;
      for (let row = 0; row < times.length; row += 1) {
        const side = segment.leftLimit && row === times.length - 1 ? "before" : "at", time = times[row];
        const inside = side === "before" ? (birth === null || birth < time) && (death === null || time <= death) : (birth === null || birth <= time) && (death === null || time < death);
        if (!unmasked(row, place) || inside) continue;
        this.note(new ReplayProblem("lifetime.sample", `${file}: the track ${JSON.stringify(track.id)} gives ${JSON.stringify(entityId)} an unmasked sample at ${times[row]}${side === "before" ? " (a left-limit sample, the state just before that time)" : ""}, outside its lifetime [${life.birth_s}, ${life.death_s}): there is no state outside a life.`, file, `${entry.at}.arrays.${entry.arrays.validity ? "validity" : Object.keys(track.layout)[0]}.${entityId}`));
        break;
      }
    }
  }

  /**
   * The whole check of the run, as the tools' validator holds it: every data file and every array (checkPackage runs it
   * for each run). Every data file is read once: those that hold only fields' rows with the rows they hold, a row at a
   * time and let go after (grid_reader.js, gridCheck: the scale round), the rest first; so what it holds does not grow
   * with a field's saved times. The work is cut into steps between which the page may be given back. Options, all
   * optional (none in Node, where it is one call that ends with its verdict): `slice`, the milliseconds the check may hold
   * the thread before it gives it back (Pacer); `pause`, how it gives it back (a macrotask by default); `turn`, asked as
   * each data file it waited for comes: null, or a promise it waits for before it goes on (what a page does first); `signal`,
   * which stops it (it rejects with the signal's reason); `atOnce`, how many data files it may have on their way at once, a
   * number or a function asked each time (1: none is asked for before the check comes to it); `onProgress({ done, total })`,
   * told at each pause: `done` is the
   * check's own work so far, in its own units (a cell of a field read, made again or compared, a value of another array
   * held, a data file read: no measure of time, nor of cells alone), `total` the cells of fields' rows it reads, so that
   * `done` passes `total`: a page may say only that it goes on. While it runs and after, `this.check` says where it
   * stands: { state: "checking" | "sound" | "refused", done, total, longest, longestAt, held, problems }
   * (RunView.fieldRowsHeld). A page may say which rows it wants held first (RunView.fieldRowsFirst): those are held as
   * soon as the check can take them, before the tracks' rows, and asked for again between the tracks' steps; then the
   * check goes on in its own order. Nothing it says, nor their order, changes for it.
   *
   * The store's budget is the page's, and stays so: the check holds beyond it only the run's data files that are not
   * fields' rows (it holds every other array at once: a track's rows against their times, lives and events, the
   * exchanges, a population's tables), the files of the rows it is reading and, where it may have several on their way, those
   * that come next (AHEAD bytes of them at most), each pinned (ArrayStore.pin) so that the page's own reads never evict
   * them. A row's files are unpinned once no row left to read needs them, and stay while the store is within its budget, so
   * that a page that comes to the row finds it read; past it they are let go, but those of a row the page asked for first,
   * which the page then reads held (its budget lets go of them in turn). A data file let go meanwhile all the same is read
   * again before it is read on, held to its digest as at first: the same bytes are checked as before, and others refuse the
   * run (resource.digest). When the check ends, is stopped or fails, it unpins what it pinned and lets go of what it alone
   * fetched, least lately used first, while the store holds more than its budget; a file still on its way then, as it comes.
   *
   * Several files on their way change nothing it says: each is read, held to its digest, and said where it cannot be, when
   * the check comes to it in its own order.
   */
  async verify({ slice = Infinity, pause = null, turn = null, signal = null, atOnce = 1, onProgress = null } = {}) {
    const store = this.store;
    if (!store) return;
    const check = (this.check = { state: "checking", done: 0, total: fieldCells(this), longest: 0, held: new Map(), problems: this.problems });
    // The evidence left for later is read first: the check says nothing before it holds every document.
    await this.readEvidence();
    const pacer = new Pacer({ slice, pause, turn, signal, onStep: (done) => onProgress?.({ done: (check.done = done), total: check.total }) });
    // A problem said refuses the run from that moment, and so does a field's row found failing (gridCheck, failed), before
    // its words are said once the field's rows are all read: a page stops drawing the run, and says why once the check ends.
    const step = pacer.step.bind(pacer);
    pacer.step = (work, at) => {
      if (check.state === "checking" && this.problems.length) check.state = "refused";
      return step(work, at);
    };
    const rowsOnly = fieldRowResources(this), names = [...(this.index?.resources?.keys() ?? [])];
    const others = names.filter((name) => !rowsOnly.has(name));
    // What this check fetched itself, what it pinned, the files of rows a page asked for first, and each data file's problems: of one read first, of one read with
    // its rows (moved at the end among the first, in the index's order, where the whole check has always said them).
    const own = new Set(), pinned = new Set(), asked = new Set(), seen = new Set(), before = new Set(this.problems), first = new Map(), late = new Map();
    const hold = (name) => {
      store.pin(name);
      pinned.add(name);
    };
    const said = (problem, name) => {
      const length = this.problems.length;
      this.note(problem);
      if (name === undefined || !rowsOnly.has(name)) return;
      seen.add(name);
      if (this.problems.length > length && !first.has(name)) late.set(name, [...(late.get(name) ?? []), this.problems[this.problems.length - 1]]);
    };
    const readFile = async (name, at) => {
      const fetching = !store.isRead(name);
      try {
        await (fetching ? pacer.wait(store.read(name), at) : store.read(name));
        if (fetching) own.add(name);
        return true;
      } catch (error) {
        if (!(error instanceof ReplayProblem)) throw error;
        said(error, name);
        return false;
      }
    };
    // The data files the check comes to next (`next`, in its order), asked for and pinned before it does: `early` those it
    // has not come to yet, with their bytes. One that cannot be read is said where the check comes to it (the store keeps why).
    const early = new Map(), coming = new Set();
    let next = [], room = AHEAD, over = false;
    const reached = (name) => {
      room += early.get(name) ?? 0;
      early.delete(name);
    };
    const fill = () => {
      const most = typeof atOnce === "function" ? atOnce() : atOnce;
      if (over || most < 2) return;
      for (const name of next) {
        if (coming.size >= most) return;
        if (store.isRead(name) || store.failed.has(name) || store.loading.has(name)) continue;
        const bytes = store.index.resources[name].byte_length;
        if (early.size && bytes > room) return;
        room -= bytes;
        early.set(name, bytes);
        coming.add(name);
        own.add(name);
        hold(name);
        const came = () => {
          coming.delete(name);
          if (over && !store.pinned.has(name) && store.bytes > store.budget) store.release(name);
          fill();
        };
        store.read(name).then(came, came);
      }
    };
    const ahead = (wanted) => {
      next = wanted;
      fill();
    };
    // A data file that is not a field's rows let go while the check reads on (a page let go of it): read again, held to its
    // digest as at first, before anything of it is read on.
    const ensure = async () => {
      for (const name of others) {
        if (store.isRead(name) || store.failed.has(name)) continue;
        if (await readFile(name, "a data file read again")) hold(name);
      }
    };
    try {
      // Every data file the index lists with a sound entry, named by a chunk or not (an entry that is not sound is said by
      // checkIndex, and its file is not read), but those that hold only the rows of fields' tracks: those are read with
      // their rows (gridCheck), and one no row reads at the end, for its length and digest.
      for (const [k, name] of others.entries()) {
        const length = this.problems.length;
        ahead(others.slice(k, k + 16));
        if (await readFile(name, "a data file read")) hold(name);
        reached(name);
        first.set(name, this.problems.slice(length));
        await pacer.step(0, "a data file read");
      }
      await this.verifyHeld(store, pacer, { rowsOnly, ensure, said, ahead,
        used: (name, fetched) => {
          if (!rowsOnly.has(name)) return;
          reached(name);
          seen.add(name);
          if (fetched) own.add(name);
          hold(name);
        },
        // A row's files no row left to read needs: unpinned, and let go where the store is over its budget, but where a row
        // the page asked for first needs them (left held, the page's budget then lets go of them as of any other it holds).
        done: (done, kept = []) => {
          for (const name of kept) asked.add(name);
          for (const name of [...done, ...kept]) {
            if (!rowsOnly.has(name)) continue;
            reached(name);
            store.unpin(name);
            pinned.delete(name);
            if (own.has(name) && !kept.includes(name) && store.bytes > store.budget) store.release(name);
          }
        },
      });
      for (const name of names) {
        if (!rowsOnly.has(name) || seen.has(name)) continue;
        if (await readFile(name, "a data file read")) store.release(name);
        await pacer.step(0, "a data file read");
      }
      pacer.account("the end of the check");
    } finally {
      check.longest = pacer.longest;
      check.longestAt = pacer.longestAt ?? null;
      check.done = pacer.done;
      over = true;
      for (const name of pinned) store.unpin(name);
      // What the check alone fetched, but a row a page asked for first, let go while the store holds more than its budget.
      const mine = [...own].filter((name) => !asked.has(name) && store.isRead(name)).sort((a, b) => store.resources.get(a).used - store.resources.get(b).used);
      for (const name of mine) {
        if (store.bytes <= store.budget) break;
        store.release(name);
      }
    }
    if (late.size) {
      // The problems of data files read with their rows, among those read first, in the index's order.
      const ours = new Set([...first.values(), ...late.values()].flat()), kept = this.problems.filter((problem) => !ours.has(problem));
      const at = kept.filter((problem) => before.has(problem)).length;
      const block = names.flatMap((name) => first.get(name) ?? late.get(name) ?? []);
      // Built as a list and put back one at a time, never spread into one call (F4 of the search).
      const ordered = [...kept.slice(0, at), ...block, ...kept.slice(at)];
      this.problems.length = 0;
      for (const item of ordered) this.problems.push(item);
      this.noted = null; // put back in another order: note() reads their keys again (F11)
    }
    check.state = this.problems.length ? "refused" : "sound";
  }

  /**
   * Whether the whole check (verify) has held the saved rows a field's drawing at a time needs (fieldRows): true once each
   * of them has passed its own checks (its chunks read and finite, its mask 0 and 1, its chunks' least and most, its
   * levels made again and equal; where a chunk holds several rows, its least and most is judged at its last row, and its
   * earlier rows are held before that), and for every row once the run is sound; false while the check has not reached them,
   * was not run, or has refused the run (this.check.state), and where the times that find those rows are not as the
   * index says (fieldRows throws it: the check says it, in its place). A page draws a field's row only where this is true.
   */
  fieldRowsHeld(fieldId, time, side = "at") {
    const check = this.check;
    if (!check || check.state === "refused") return false;
    if (check.state === "sound") return true;
    let rows;
    try {
      rows = this.fieldRows(fieldId, time, side);
    } catch (error) {
      if (!(error instanceof ReplayProblem)) throw error;
      return false;
    }
    const held = check.held.get(fieldId);
    return rows.status === "grid" && Boolean(held) && rows.rows.every((row) => held.has(`${rows.segment}\n${row}`));
  }

  /**
   * Which saved rows of fields a page wants the whole check (verify) to hold first: `wants`, a list of { fieldId, time,
   * side } (side "at" unless said), or one such, in place of the list given before; none, or an empty list, asks for
   * nothing first. It may be given before the check and while it runs (as the playhead moves): the check takes the rows
   * those times need (fieldRows) next, in the order given, as soon as it can take them (once the run's data files that
   * are not fields' rows are read: before the tracks' rows, and between their steps), then goes on in its own order. The
   * verdict, the codes, their words and order, and what "sound" means do not change: a run is sound only when every row
   * is held. A time whose rows cannot be found yet (its
   * field's saved times not read) is found once they are: the check reads them first; one whose times are not as the
   * index says is not found (the check says why, in its place). Returns the rows asked for that can be found now, those
   * of a time a field gives on a grid: [{ fieldId, segment, rows }].
   */
  fieldRowsFirst(wants = []) {
    this.firstWants = (Array.isArray(wants) ? wants : [wants]).filter(isObject).map((want) => ({ fieldId: want.fieldId, time: want.time, side: want.side ?? "at" }));
    return this.firstRowsNow().map(({ field, segment, rows }) => ({ fieldId: field, segment, rows: [...rows] }));
  }

  /**
   * The rows fieldRowsFirst asked for, as they can be found now: [{ field, segment, rows }]. A time whose rows the
   * field's times cannot find (fieldRows throws it) is left out: asking never throws, and the check says the problem.
   */
  firstRowsNow() {
    const out = [];
    for (const want of this.firstWants ?? []) {
      let rows;
      try {
        rows = this.fieldRows(want.fieldId, want.time, want.side);
      } catch (error) {
        if (!(error instanceof ReplayProblem)) throw error;
        continue;
      }
      if (rows.status === "grid") out.push({ field: want.fieldId, segment: rows.segment, rows: rows.rows });
    }
    return out;
  }

  /**
   * The rest of the whole check (verify), once every data file but those of fields' rows was read: `rowsOnly` names those
   * (read with their rows by the fields' check, gridCheck, which `used`, `said` and `done` are told of); `ensure` reads
   * again any other the page let go meanwhile, before the arrays in it are read on; `ahead` is told the files the fields'
   * check comes to next, in its order. The rows a page asked for first
   * (fieldRowsFirst) are taken first of all, and again after each track's step (gridCheck's first()); the rest of the
   * fields' rows after the tracks, as always (all()).
   */
  async verifyHeld(store, pacer, { rowsOnly, ensure, ahead, used, said, done }) {
    const touch = (id) => {
      const chunks = store.descriptor(id).chunks, parts = [];
      for (let k = 0; k < chunks.length; k += 1) {
        // A field's rows are read a row at a time (gridCheck), never whole; another array's file is read and held.
        if (rowsOnly.has(chunks[k].resource) || !store.isRead(chunks[k].resource)) return null;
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
    // An array's chunks as one run of numbers, joined once and kept with them.
    const joined = new WeakMap();
    const whole = (parts) => {
      if (parts.length === 1) return parts[0];
      if (joined.has(parts)) return joined.get(parts);
      const out = new (parts[0]?.constructor ?? Float64Array)(parts.reduce((count, part) => count + part.length, 0));
      let at = 0;
      for (const part of parts) {
        out.set(part, at);
        at += part.length;
      }
      joined.set(parts, out);
      return out;
    };
    // The fields given on a grid (revision 2.0, step 6): their arrays, present masks, least and most, and levels, a row at
    // a time; each row whose own checks pass is said held (this.check). A segment's times the tracks' loop below has not
    // touched yet are read as touch reads them but saying nothing (what cannot be read is said where the loop touches it).
    const check = this.check;
    let looped = false;
    const grids = gridCheck(this, touch, (stream, segment) => {
      const parts = timesOf.get(`${stream}\n${segment}`);
      if (parts || looped) return parts ? whole(parts) : undefined;
      const id = this.streams.get(stream)?.segments.find((one) => one.id === segment)?.timeId, chunks = id ? store.descriptor(id)?.chunks : null, found = [];
      for (let k = 0; k < (chunks?.length ?? -1); k += 1) {
        if (rowsOnly.has(chunks[k].resource) || !store.isRead(chunks[k].resource)) return undefined;
        try {
          found.push(store.chunk(id, k));
        } catch (error) {
          if (!(error instanceof ReplayProblem)) throw error;
          return undefined;
        }
      }
      return chunks ? whole(found) : undefined;
    }, {
      pacer,
      used,
      said,
      done,
      ahead,
      first: () => this.firstRowsNow(),
      held: (field, segment, row) => {
        if (!check) return;
        if (!check.held.has(field)) check.held.set(field, new Set());
        check.held.get(field).add(`${segment}\n${row}`);
      },
      failed: () => {
        if (check?.state === "checking") check.state = "refused";
      },
    });
    // Each population's tables first (revision 2.0, step 5): where it is held, its members' lives are the run's for the rows
    // below, and a member's id where an entity's is taken names a number of its tables (entity.id). Before them, the rows
    // a page asked for first.
    await ensure();
    await grids.first();
    for (const population of this.populations.values()) population.verify();
    for (const population of this.populations.values()) population.verifyJoins();
    await pacer.step(0, "a population's tables");
    await ensure();
    if (this.read) {
      const held = new Map([...this.populations].filter(([, population]) => population.held));
      for (const [field, words] of memberIdsWrong(entityPlaces(this.view), this.read.populations, held)) this.note(new ReplayProblem("entity.id", `${this.entry.view}: ${field} ${words}.`, this.entry.view, field));
      for (const [field, words] of memberIdsWrong(eventPlaces(this.declaredEvents.all), this.read.populations, held)) this.note(new ReplayProblem("entity.id", `${this.declaredEvents.file}: ${field} ${words}.`, this.declaredEvents.file, field));
    }
    for (const stream of this.streams.values()) {
      for (const segment of stream.segments) {
        const times = touch(segment.timeId);
        if (times) timesOf.set(`${stream.id}\n${segment.id}`, times);
        for (const track of this.tracks.values()) {
          const entry = track.stream === stream.id ? track.entries.get(segment.id) : null;
          const parts = {};
          for (const [role, id] of Object.entries(entry?.arrays ?? {})) {
            // Each array is a step of its own: a track of many bodies' places holds a value for each at every row.
            await pacer.step(0, "a track's array");
            await ensure();
            parts[role] = touch(id);
            if (!parts[role] || !times) continue;
            const flat = whole(times);
            for (const [k, chunk] of store.descriptor(id).chunks.entries()) {
              for (const [name, theirs] of [["time_min_s", flat[chunk.row_start]], ["time_max_s", flat[chunk.row_start + chunk.row_count - 1]]]) {
                if (!sameTime(chunk[name], theirs)) this.note(new ReplayProblem("chunk.time", `${store.file}: chunk ${k} of ${JSON.stringify(id)} gives ${name} as ${JSON.stringify(chunk[name])}, and its row's time is ${theirs}.`, store.file, `arrays.${id}.chunks[${k}].${name}`));
              }
            }
          }
          if (entry) await pacer.step(0, "a track's array"), await ensure();
          if (entry && times && Object.values(parts).every(Boolean)) {
            const rows = Object.fromEntries(Object.entries(parts).map(([role, part]) => [role, whole(part)]));
            this.checkRows(track, entry, segment, whole(times), rows);
            track.domain?.verifyRows(track, entry, rows); // what its domain holds of them (a flat surface's heights)
          }
          // The static arrays of an entry (a curve's material coordinates), read whole and held by its domain.
          if (entry && track.domain && Object.values(entry.statics ?? {}).every((id) => touch(id))) {
            try {
              track.domain.verifyEntry(track, entry);
            } catch (error) {
              if (!(error instanceof ReplayProblem)) throw error;
              this.note(error);
            }
          }
          // The arrays that are not a field's are held in slices too, an entry a step, so that the page is given back
          // between them and the check's longest hold counts them; anything let go meanwhile is read again before it is.
          if (entry) {
            await pacer.step(Object.values(parts).reduce((sum, part) => sum + (part ?? []).reduce((n, chunk) => n + chunk.length, 0), 0), "a track's rows");
            await ensure();
            await grids.first();
          }
        }
      }
    }
    // The rest of the fields' rows, those a page asks for first still first; what the rows asked first said, in its place.
    looped = true;
    await grids.all();
    // The exchanges between bodies and a field (revision 2.0, step 6): their rows, read only for an entry held against its
    // grid and its population's epoch (D490), as the tools' validator reads them (check_on_exchanges).
    await ensure();
    verifyExchanges(this, touch, (stream, segment) => {
      const parts = timesOf.get(`${stream}\n${segment}`);
      return parts ? whole(parts) : undefined;
    });
    await pacer.step(0, "the exchanges");
    await ensure();
    // No track's rows are held to times that cannot themselves be read (rule 15): what was said of a track's rows
    // against such a segment's declared times is taken back, as the tools' validator never says it there.
    for (let k = this.problems.length - 1; k >= 0; k -= 1) {
      const held = this.rowsHeld.get(this.problems[k]);
      if (held !== undefined && !timesOf.has(held)) this.problems.splice(k, 1);
    }
    this.noted = null; // problems taken out: note() reads their keys again (F11)
    // Each domain's static arrays, read whole and held by its kind (a surface: what joins what; a population's, above).
    for (const domain of this.domains.values()) if (!(domain instanceof PopulationReader)) domain.verify();
    await pacer.step(0, "a domain's arrays");
    // A track an exact event breaks is broken at the event's time: by a segment that starts there, or a held sample there.
    if (!this.read || !this.view) return;
    // A sample at the event's time breaks a track there in an entry whose every array is held or read at its samples only.
    // Each segment's times sorted once into a Float64Array and searched, a value found as includes found it (+0 and -0
    // one), NaN left out as it equals nothing (F10 of the search, 10 December 2026: each time scanned for each event; A4
    // of the bounds round's search: a Set holds no more than 2**24 values, and threw past them).
    const sortedTimes = new Map();
    const timesSorted = (key) => {
      if (!sortedTimes.has(key)) {
        const parts = timesOf.get(key);
        let values;
        if (parts !== undefined) {
          values = new Float64Array(parts.reduce((count, part) => count + part.length, 0));
          let at = 0;
          for (const part of parts) {
            values.set(part, at);
            at += part.length;
          }
          values.sort();
          let end = values.length;
          while (end > 0 && Number.isNaN(values[end - 1])) end -= 1;
          values = values.subarray(0, end);
        }
        sortedTimes.set(key, values);
      }
      return sortedTimes.get(key);
    };
    const holds = (values, time) => {
      let low = 0, high = values.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (values[middle] < time) low = middle + 1;
        else high = middle;
      }
      return low < values.length && values[low] === time;
    };
    // Each track's held entries found once for the track: each segment once, ordered by their first time beside the
    // furthest last time so far, so that a time is searched only in the segments that can hold it (B6 of the bounds
    // round's search: each break walked every entry of the track; the tools' validator's HeldSamples).
    const heldOf = new Map(); // a track -> its held segments' times, their first times and the furthest last so far
    const heldSamples = (track) => {
      // A track on no declared stream holds no samples, and no key of its stream's words is made for each of its entries
      // (the pairs of the D3 round: a stream refused for an id of a megabyte, named by a track of 4,000 entries that an
      // event breaks, made a key of a megabyte for each entry; the tools' HeldSamples is given no segments).
      if (!this.streams.has(track.stream_id)) return { held: [], firsts: [], reach: [] };
      const roles = Object.keys(TRACKS[track.kind](track).policies), seen = new Set(), held = [];
      for (const entry of Array.isArray(track.segments) ? track.segments : []) {
        if (!(isObject(entry) && typeof entry.segment_id === "string" && isObject(entry.interpolation))) continue;
        const times = timesSorted(`${track.stream_id}\n${entry.segment_id}`);
        if (!times?.length || seen.has(entry.segment_id)) continue;
        if (roles.every((role) => HELD.includes(entry.interpolation[role]))) {
          seen.add(entry.segment_id);
          held.push(times);
        }
      }
      held.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
      let furthest = -Infinity;
      return { held, firsts: held.map((times) => times[0]), reach: held.map((times) => (furthest = Math.max(furthest, times[times.length - 1]))) };
    };
    const heldAt = (track, time) => {
      if (typeof track.kind !== "string" || !own(TRACKS, track.kind) || typeof track.stream_id !== "string") return false;
      if (!heldOf.has(track)) heldOf.set(track, heldSamples(track));
      const { held, firsts, reach } = heldOf.get(track);
      let low = 0, high = firsts.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (firsts[middle] <= time) low = middle + 1;
        else high = middle;
      }
      for (let j = low - 1; j >= 0 && reach[j] >= time; j -= 1) if (holds(held[j], time)) return true;
      return false;
    };
    checkEvents((code, says, file, field) => this.note(new ReplayProblem(code, says, file, field)), this.declaredEvents.all, this.declaredEvents.file, this.view, this.read, heldAt);
  }
}

const WORLD_PLACE = new Float64Array([0, 0, 0]), WORLD_TURN = new Float64Array([0, 0, 0, 1]);

/**
 * How framesAt finds each frame of a run, made once: its ids in the run's order of frames, each one's parent (its place
 * in that order; -1 the world; -2 a parent the run has no sound frame for) and how it is placed in its parent (a static
 * transform; the pose of a pose track's entity; a phase attachment's turn by a phase track), the pose and phase tracks
 * read, and an order in which every parent comes before its children (a frame in a loop of parents is never given).
 */
function frameLayoutOf(run) {
  const ids = [...run.frames.keys()], place = new Map(ids.map((id, k) => [id, k]));
  const poseTracks = [], phaseTracks = [], poseIndex = new Map(), phaseIndex = new Map();
  const how = ids.map((id) => {
    const found = run.frames.get(id);
    if (!found?.sound) return { kind: "none" };
    const frame = found.frame;
    if (frame.static) return { kind: "static", position: Float64Array.from(frame.static.position), orientation: Float64Array.from(frame.static.orientation) };
    if (frame.pose_track_id) {
      const track = run.tracks.get(frame.pose_track_id);
      if (!track || track.kind !== "rigid_pose") return { kind: "none" };
      if (!poseIndex.has(track.id)) poseIndex.set(track.id, poseTracks.push(track) - 1);
      const entity = track.frames?.indexOf(id) ?? -1;
      return entity < 0 ? { kind: "none" } : { kind: "pose", track: poseIndex.get(track.id), entity };
    }
    const trackId = frame.phase_attachment?.track_id;
    if (!run.tracks.has(trackId)) return { kind: "none" };
    if (!phaseIndex.has(trackId)) phaseIndex.set(trackId, phaseTracks.push(trackId) - 1);
    return { kind: "phase", track: phaseIndex.get(trackId), attachment: frame.phase_attachment };
  });
  const parent = ids.map((id) => {
    const named = run.frames.get(id)?.frame?.parent_frame_id;
    return named === "world" ? -1 : place.has(named) ? place.get(named) : -2;
  });
  const order = [], state = new Uint8Array(ids.length);
  for (let k = 0; k < ids.length; k += 1) {
    const chain = [];
    for (let at = k; at >= 0 && state[at] === 0; at = parent[at]) {
      state[at] = 1;
      chain.push(at);
    }
    for (const at of chain.reverse()) order.push(at); // never spread into one call (F4 of the search)
  }
  for (const k of order) if (parent[k] >= 0 && order.indexOf(parent[k]) > order.indexOf(k)) parent[k] = -2; // a loop
  return { ids, place, how, parent, order, poseTracks, phaseTracks, local: new Float64Array(7), scratch: new Float64Array(14) };
}

/**
 * What `touchKey` reads of a run, made once: for each of its streams, each segment's cuts (an Int32Array, in increasing
 * order, of the first row of every chunk of the segment's times and of every array of every track's entry in that
 * segment); and the length of the key (five numbers a stream, three a domain, and the side).
 */
function touchPlanOf(run) {
  const streams = [];
  for (const [stream, read] of run.streams) {
    // A stream no track is on (a field's, an exchange's) is touched by no track, and is not read here.
    if (![...run.tracks.values()].some((track) => track.stream === stream)) continue;
    const cuts = new Map();
    for (const segment of read.segments) {
      const firsts = new Set();
      const ids = [segment.timeId];
      for (const track of run.tracks.values()) {
        if (track.stream !== stream) continue;
        const entry = track.entries.get(segment.id);
        if (entry) ids.push(...Object.values(entry.arrays));
      }
      for (const id of ids) for (const chunk of run.store.descriptor(id)?.chunks ?? []) firsts.add(chunk.row_start);
      cuts.set(segment.id, Int32Array.from([...firsts].sort((a, b) => a - b)));
    }
    streams.push({ stream, cuts });
  }
  return { streams, length: 5 * streams.length + 3 * run.domains.size + 1 };
}

/** Which cell of a segment's cuts holds a row: the place of the last cut at or before it (-1 before the first). */
function cellOf(cuts, row) {
  let low = 0, high = cuts.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (cuts[middle] <= row) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

/**
 * What framesAt reads for the frames a caller wants (its `frames`: a list of ids, or a Uint8Array over the layout's ids),
 * worked out once for each such list and kept by it: those frames and every frame they hang from, in the layout's order;
 * the others; and which pose and phase tracks place them.
 */
function framePlanOf(run, layout, frames) {
  const plans = (run.framePlans ??= new WeakMap());
  let plan = plans.get(frames);
  if (plan) return plan;
  const wanted = new Uint8Array(layout.ids.length);
  if (ArrayBuffer.isView(frames)) for (let k = 0; k < wanted.length; k += 1) wanted[k] = frames[k] ? 1 : 0;
  else for (const id of frames) {
    const k = layout.place.get(id);
    if (k !== undefined) wanted[k] = 1;
  }
  for (let k = 0; k < wanted.length; k += 1) if (wanted[k]) for (let at = layout.parent[k]; at >= 0 && !wanted[at]; at = layout.parent[at]) wanted[at] = 1;
  const order = layout.order.filter((k) => wanted[k]), others = [];
  for (let k = 0; k < wanted.length; k += 1) if (!wanted[k]) others.push(k);
  const poses = new Uint8Array(layout.poseTracks.length), phases = new Uint8Array(layout.phaseTracks.length);
  for (const k of order) {
    const how = layout.how[k];
    if (how.kind === "pose") poses[how.track] = 1;
    else if (how.kind === "phase") phases[how.track] = 1;
  }
  plan = { order, others: Uint32Array.from(others), poses, phases };
  plans.set(frames, plan);
  return plan;
}

/** The phase tracks of a run, in its order of tracks, and where each one's entities begin (phasesAt), made once. */
function phaseLayoutOf(run) {
  const ids = [...run.tracks.values()].filter((track) => track.kind === "phase" && track.axis === "entity" && !track.population).map((track) => track.id);
  const starts = new Uint32Array(ids.length + 1);
  for (const [t, id] of ids.entries()) starts[t + 1] = starts[t] + run.tracks.get(id).entities.length;
  return { ids, starts };
}

/**
 * The resources of a run that hold only the rows of fields' tracks (a field's values and mask, each level's): the whole
 * check lets each go once it is held to its digest, and reads its rows again one at a time (the scale round). A grid's
 * present mask, and every other array, stays held while the run is checked.
 */
function fieldRowResources(run) {
  const rows = new Set();
  for (const item of run.read?.grids?.entries ?? []) {
    for (const id of Object.values(item.arrays)) rows.add(id);
    for (const level of item.levels) rows.add(level.value).add(level.validity);
  }
  const by = new Map();
  for (const [id, d] of Object.entries(run.store?.index?.arrays ?? {})) {
    for (const chunk of Array.isArray(d?.chunks) ? d.chunks : []) {
      if (typeof chunk?.resource !== "string") continue;
      if (!by.has(chunk.resource)) by.set(chunk.resource, new Set());
      by.get(chunk.resource).add(id);
    }
  }
  return new Set([...by].filter(([, ids]) => [...ids].every((id) => rows.has(id))).map(([name]) => name));
}

/** The cells of fields' rows the whole check reads, over every entry: its measure of how far it has come. */
function fieldCells(run) {
  let total = 0;
  for (const item of run.read?.grids?.entries ?? []) total += (run.store?.descriptor(item.arrays.value)?.shape?.[0] ?? 0) * item.cells.reduce((p, n) => p * n, 1);
  return total;
}

/**
 * Check a whole play package as the tools' validator does: every document and every array. Returns
 * { readable, problems, notes }, each problem { code, file, field, says }. `options` are each run's verify's (slice,
 * pause, signal, onProgress); none in Node.
 */
export async function checkPackage(resolver, options = {}) {
  const pkg = await openPackage(resolver);
  // The document of hints, its time held against its run's view (revision 2.0, step 7): its note, where it is dropped.
  await pkg.hint();
  const problems = [...pkg.problems], notes = [...pkg.notes];
  const add = (code, says, file = null, field = null) => problems.push(problemOf(code, says, file, field));
  const seen = new Map(); // each run whose view was read on: { view, events }, for the comparisons across runs
  for (const entry of pkg.runs) {
    const run = await pkg.openRun(entry.run_id);
    await run.verify(options);
    // One at a time, not spread into one call: a run of 300,000 problems passed the stack (F4 of the search, 10
    // December 2026).
    for (const item of run.problems) problems.push(item);
    for (const item of run.notes) notes.push(item);
    if (run.read) seen.set(entry.run_id, { view: run.view, events: run.declaredEvents.all });
  }
  for (const entry of pkg.refused) await pkg.readRefusal(entry, add);
  if (pkg.level) checkComparisonRuns(add, pkg.checked, seen);
  if (pkg.level) {
    // What the packager says it did, where it is there: a JSON document of the package too. A player never reads it.
    const raw = await readDocument(resolver, NAMES.report_file, LIMITS.json, (code, ...rest) => code !== "path.missing" && add(code, ...rest));
    if (raw) parse(raw, NAMES.report_file, add, null, pkg.infinite);
  }
  // Each sentence of the report is cut, and each place and file bounded, where its problem is made (problemOf), as the
  // tools' validator's Report.add makes it (B7 of the bounds round's search; the root of D1 of the lead's review of the
  // combined head).
  finiteSaid(problems, pkg.infinite);
  return { readable: problems.length === 0, problems, notes };
}
