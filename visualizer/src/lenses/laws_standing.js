// How an engine piece or model stands, as the engine's own files state it: one resolver, which every place that shows a
// standing calls (in this step the Laws library: a piece's and a model's card, a piece's line of its models, and the
// List), so that no sentence of standing is written by hand anywhere else. It answers for the engine's IDs only, as the
// declarations write them: a drawn thing never gains a standing by sharing a name with a piece.
//
// What it reads:
// - the declarations manifest (cells.declarations@3, docs/library/DECLARATIONS_FORMAT.md): a piece's `status`, "a level
//   copied from a record that states one for this piece, or null: not stated", and `status_source`, "the record `status`
//   was copied from; required with a level". Both are empty on every piece at main 80b91d5e; a model has neither;
// - the engine's standing file, cells.standing_manifest@1, written in the same step as the manifest and copied beside it
//   into data/engine/standing.json, which tools/extract_laws.py carries as the list's `standing`: `format`, `revision`,
//   `dirty`, `origin`, `status_vocabulary` (each word the file uses, with its meaning), and `pieces` and `models`, each a
//   map from an ID to { status, status_source, scope, records? }, `records` a list of { status, status_source, scope },
//   one for each protocol or decision, which may disagree. An ID with no entry is absent: not stated.
//
// The rules: the words are the engine's (a status by the file's own word, its meaning from the file's own vocabulary, a
// word it does not hold said as written, with no meaning borrowed from anywhere); a level is never shown without its
// source and its scope (a level the manifest states with no scope from the standing file is said with why its scope is not
// given); several records are shown apart, each with its own word, scope and source, in the file's order, and no verdict
// is made of them; the entry's own status and scope are the engine's summary, said to be the engine's; a source links into
// the repository at the standing file's own revision, its tree's changes said beside it.

export const STANDING_FORMAT = "cells.standing_manifest";
export const STANDING_MAJOR = 1;
export const NOT_STATED = "not stated: the engine's declarations give no level for it";
export const NO_MEANING = "the file gives no meaning for this word";

const REVISION = /^[0-9a-f]{40}$/;
const TOP_KEYS = new Set(["format", "revision", "dirty", "origin", "status_vocabulary", "pieces", "models"]);
const ENTRY_KEYS = new Set(["status", "status_source", "scope", "records"]);
const text = (value) => (typeof value === "string" && value.trim() ? value.trim() : null);
const short = (revision) => (REVISION.test(String(revision)) ? revision.slice(0, 8) : null);

/** The standing file's major, or null where its format is not one. */
export function majorOf(format) {
  const match = /^cells\.standing_manifest@([0-9]+)$/.exec(String(format || ""));
  return match ? Number(match[1]) : null;
}

/**
 * The structural problems of a standing file, a list (empty when it holds): its format and major, its revision, its maps,
 * and, given the declarations' IDs, an entry for an ID they do not list as a piece (in `pieces`) or a model (in `models`).
 */
export function standingProblems(file, { pieces = null, models = null } = {}) {
  if (file === null || file === undefined) return [];
  const problems = [];
  if (majorOf(file.format) !== STANDING_MAJOR) problems.push(`its format is ${file.format}, not ${STANDING_FORMAT}@${STANDING_MAJOR}`);
  if (!REVISION.test(String(file.revision))) problems.push("its revision is not a full Git revision");
  for (const [key, declared] of [["pieces", pieces], ["models", models]]) {
    const map = file[key];
    if (map !== undefined && (map === null || typeof map !== "object" || Array.isArray(map))) problems.push(`its ${key} is not a map from an ID to an entry`);
    for (const id of Object.keys(map && typeof map === "object" ? map : {})) if (declared && !declared.has(id)) problems.push(`${id}: an entry of its ${key} for an ID the declarations do not list there`);
  }
  return problems;
}

/** A status word in the file's own words: the word as written, and its meaning from the file's vocabulary, or that it gives none. */
export function wordOf(word, file) {
  const meaning = text(file?.status_vocabulary?.[word]);
  return { word, meaning: meaning || NO_MEANING, known: Boolean(meaning) };
}

/** The pieces and models of the declarations by the IDs they are written with: the one join. */
const declaredIds = new WeakMap();
function declaredOf(library) {
  if (!declaredIds.has(library)) {
    const map = new Map();
    for (const piece of library.pieces.filter((item) => item.declared)) for (const id of [piece.declared.id, piece.declared.declared_id]) if (id) map.set(id, { declared: piece.declared, kind: "piece" });
    for (const frame of library.frames) for (const id of [frame.declared.id, frame.declared.declared_id]) if (id) map.set(id, { declared: frame.declared, kind: "model" });
    declaredIds.set(library, map);
  }
  return declaredIds.get(library);
}

/** The IDs the declarations write its pieces and its models with: what the standing file's two maps may name. */
export function declaredNames(library) {
  const pieces = new Set(), models = new Set();
  for (const [id, item] of declaredOf(library)) (item.kind === "piece" ? pieces : models).add(id);
  return { pieces, models };
}

/** A link into the repository at a revision, by the page's own source address (scene meta's source_base_url): a path and its heading's anchor. */
export function sourceLink(map, source, revision) {
  const base = map?.source_base_url;
  const at = /\/blob\/[^/]+\/$/;
  return base && at.test(base) && REVISION.test(String(revision)) && text(source) ? base.replace(at, `/blob/${revision}/`) + source : null;
}

/**
 * A record's source as the standing file writes it, a path and its heading's anchor, split: the path is the file that must
 * exist at the revision; the anchor belongs to the link only. `short` is what a link says: the file, and the decision's
 * number or the heading's words. A heading's words are its anchor's, without a section number at their head (an anchor
 * has lost the number's dots: "2.2" stands in it as "22") and cut after nine.
 */
export function sourceParts(source) {
  const raw = text(source);
  if (!raw) return null;
  const cut = raw.indexOf("#");
  const path = cut < 0 ? raw : raw.slice(0, cut);
  const anchor = cut < 0 ? null : raw.slice(cut + 1) || null;
  const file = path.split("/").pop();
  const decision = anchor ? /^d(\d+)(?:-|$)/i.exec(anchor) : null;
  const all = anchor ? anchor.split("-").filter(Boolean) : [];
  const named = all.length > 1 && /^\d+$/.test(all[0]) ? all.slice(1) : all;
  const heading = anchor ? named.slice(0, 9).join(" ") + (named.length > 9 ? " …" : "") : null;
  return { path, anchor, short: anchor ? `${file}, ${decision ? `D${decision[1]}` : heading}` : file, source: raw };
}

/**
 * How a piece or a model stands, by its ID as the declarations write it; null for any other ID. Returns
 * { id, kind, stated, word, words, summary, records, file, unknown }:
 * - `words`: the Status row's words: the engine's word by itself where its scope and source are given (they stand beside
 *   it, never joined to it by a word of the view's), "not stated", "not shown" with why, or the word with why its scope is
 *   not given;
 * - `summary`: the entry's own word, its meaning, its scope (the engine's sentence, unaltered) and its source, split;
 * - `records`: each record apart, in the file's order, in the same form;
 * - `file`: the standing file's revision, whether its tree had changes, and whether it is the declarations' revision.
 */
export function standingOf(id, library) {
  const found = declaredOf(library).get(id);
  if (!found) return null;
  const { declared, kind } = found;
  const file = library.raw?.standing || null;
  const map = file?.[kind === "piece" ? "pieces" : "models"];
  const entry = (map && typeof map === "object" && (map[declared.id] || map[declared.declared_id])) || null;
  const manifest = library.manifest?.revision || null;
  const revision = REVISION.test(String(file?.revision)) ? file.revision : null;
  const fileFacts = file ? { revision, dirty: file.dirty === true, same: Boolean(revision && revision === manifest), manifest } : null;
  const out = { id: declared.id, kind, stated: false, word: null, words: NOT_STATED, summary: null, records: [], file: fileFacts, manifestRevision: manifest, unknown: Object.keys(entry || {}).filter((key) => !ENTRY_KEYS.has(key)).sort() };
  const declaredLevel = text(declared.status), declaredSource = text(declared.status_source);
  const level = text(entry?.status) || declaredLevel;
  const source = text(entry?.status) ? text(entry?.status_source) : declaredSource;
  if (!level) return out;
  if (!source) return { ...out, words: "not shown: a level is given with no record it was copied from, and a level is never shown without its source" };
  const records = (Array.isArray(entry?.records) ? entry.records : []).map((record) => ({ ...wordOf(text(record?.status) || "no word given", file), scope: text(record?.scope), source: sourceParts(record?.status_source) }));
  const summary = { ...wordOf(level, file), scope: entry ? text(entry.scope) : null, source: sourceParts(source), fromFile: Boolean(entry) };
  const why = !entry ? (file ? "the standing file has no entry for it" : "the standing file is absent") : !summary.scope ? "the standing file gives none for it" : null;
  let words = why ? `${level}; its scope is not given: ${why}` : level;
  // The declarations and the standing file are both the engine's: where they give different words, both are said.
  if (entry && declaredLevel && declaredLevel !== text(entry.status)) words += `; the declarations give ${declaredLevel}`;
  return { ...out, stated: true, word: level, words, summary, records, why };
}

/**
 * How a machine the engine declares stands: the `standing` its machines manifest gives it (cells.machines_manifest@1, which the
 * engine copies from the same standing file), in the shape `signWords` reads; not stated where the manifest gives none, and
 * never a level without its source. `declared` is the manifest's entry as the Machines catalogue carries it.
 */
export function machineStanding(declared, file) {
  const given = declared?.standing, level = text(given?.status), source = text(given?.status_source), scope = text(given?.scope);
  if (!level) return { stated: false, word: null, words: NOT_STATED, summary: null, records: [], why: null };
  if (!source) return { stated: false, word: null, words: "not shown: a level is given with no record it was copied from, and a level is never shown without its source", summary: null, records: [], why: null };
  const why = scope ? null : "the machines manifest gives none for it";
  return { stated: true, word: level, words: why ? `${level}; its scope is not given: ${why}` : level, summary: { ...wordOf(level, file), scope, source: sourceParts(source) }, records: [], why };
}

/** What the standing file's revision is, beside the declarations': said apart, never joined silently. */
export function fileWords(standing) {
  const file = standing?.file;
  if (!file) return null;
  const at = file.revision ? `at ${short(file.revision)}${file.dirty ? ", from a tree with changes" : ""}` : "at no revision it states";
  return file.same ? `${at}, the revision of the declarations shown` : `${at}; the declarations shown are at ${short(file.manifest) || "a revision they do not state"}`;
}

/** A card's facts of standing: the Status row (the engine's word by itself, or why not), and the standing file's revision. */
export function standingFacts(standing) {
  if (!standing) return [];
  const facts = [["Status", standing.words]];
  const file = fileWords(standing);
  if (file) facts.push(["The standing file", file]);
  return facts;
}

/** One record, or the summary, as a line of the card: its word, its scope in the engine's words, its meaning, and its source as a short link. */
function recordItem(record, map, revision, { summary = false } = {}) {
  const url = record.source ? sourceLink(map, record.source.source, revision) : null;
  return {
    label: record.word,
    code: true,
    detail: record.scope ? `Scope, in the engine's words: ${record.scope}` : "Its scope is not given",
    lines: [record.known ? `${record.word}, in the standing file's words: ${record.meaning}` : `${record.word}: ${record.meaning}`],
    links: url ? [{ text: record.source.short, url }] : [],
    ...(url ? {} : { note: record.source ? `Its record: ${record.source.short}` : "Its record is not given" }),
    ...(summary ? { summary: true } : {}),
  };
}

/**
 * A stated standing's part of a card, first after its facts: the engine's summary (its word, its scope in the engine's
 * words, unaltered, its meaning and its record), and, where the file gives records, each apart in the file's order, in the
 * same form, with no verdict made of them. Records link at the standing file's own revision; a level the declarations state
 * with no entry links at the declarations' revision. Returns a list of sections.
 */
export function standingSections(standing, map) {
  if (!standing?.stated) return [];
  const revision = standing.summary.fromFile ? standing.file?.revision : standing.manifestRevision;
  const summary = standing.file ? standing.summary : { ...standing.summary, known: false, meaning: "the standing file is absent, so no meaning is given" };
  const out = [{
    title: "How it stands, in the engine's words",
    note: standing.why ? `Its scope is not given: ${standing.why}.` : standing.records.length ? `The engine's own summary of the ${standing.records.length} records below.` : null,
    items: [recordItem(summary, map, revision, { summary: true })],
    count: false,
  }];
  if (standing.records.length) {
    out.push({
      title: "Its records, as the standing file gives them",
      note: "Each protocol's or decision's record in the file's order, with its own word, scope and record. No verdict is made of them here.",
      items: standing.records.map((record) => recordItem(record, map, standing.file?.revision)),
      count: false,
      shown: standing.records.length,
    });
  }
  return out;
}

/** The sign's words in the List: the engine's word, its scope in the engine's words and its record, each set apart, never joined into one sentence of the view's. */
export function signWords(standing) {
  if (!standing?.stated) return null;
  const scope = standing.summary.scope ? `Scope, in the engine's words: ${standing.summary.scope}` : `Its scope is not given: ${standing.why}`;
  return [standing.words, scope, `Its record: ${standing.summary.source.short}`].join(" · ");
}
