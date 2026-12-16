// How an engine piece stands, as the engine's own files state it: one resolver, which every place that shows a piece's
// standing calls (in this step the Laws library's card, its Status row, and its List), so that no sentence of standing is
// written by hand anywhere else. It answers for the engine's IDs only, as the declarations write them: a drawn thing never
// gains a standing by sharing a name with a piece.
//
// What it reads:
// - the declarations manifest (cells.declarations@3, docs/library/DECLARATIONS_FORMAT.md): a piece's `status`, "a level
//   copied from a record that states one for this piece, or null: not stated", and `status_source`, "the record `status`
//   was copied from; required with a level". Both are empty on every piece at main 80b91d5e;
// - the engine's companion file, cells.standing_manifest@1, carried by the Laws library's list as `standing`
//   (tools/extract_laws.py): for a piece or a model, its scope, its models, one or more protocols' records and a pinned
//   revision. ITS SCHEMA IS NOT PUBLISHED YET: this reader takes the fields named below, keeps any other field as one it
//   does not know (said by name, never read for a level), and is held by fixtures of the viewer's own until the engine's
//   page for the file exists. What waits for that page is marked "(schema)" here.
//
// The rules: a level is never shown without its source, and, once the companion file is carried, never without its scope.
// Where several protocols' records are given and their outcomes differ, each is shown with its own scope, and no single
// verdict is made of them. A piece with no row reads "not stated".

export const STANDING_KIND = "cells.standing_manifest";
export const STANDING_MAJOR = 1;
export const NOT_STATED = "not stated: the engine's declarations give no level for it";

// The companion's fields this reader knows (schema): an entry's ID, its level and the record it is copied from (as the
// declarations name them, or shorter), its scope, the models it holds in, its protocols' records, and its pinned revision.
const ENTRY_KEYS = new Set(["id", "status", "level", "status_source", "source", "scope", "models", "protocols", "revision"]);
const PROTOCOL_KEYS = new Set(["id", "protocol", "outcome", "level", "status", "scope", "record", "source", "status_source", "revision", "tag", "date"]);
const REVISION = /^[0-9a-f]{40}$/;
const text = (value) => (typeof value === "string" && value.trim() ? value.trim() : null);
const first = (object, keys) => keys.map((key) => text(object?.[key])).find(Boolean) || null;

/** The companion file's major, or null where its kind is not one. */
export function majorOf(kind) {
  const match = new RegExp(`^${STANDING_KIND.replace(/\./g, "\\.")}@([0-9]+)$`).exec(String(kind || ""));
  return match ? Number(match[1]) : null;
}

/** The entries of a companion file, by ID: a list of entries or an object keyed by ID, each as written. */
export function entriesOf(companion) {
  const raw = companion?.entries ?? companion?.pieces ?? null;
  const list = Array.isArray(raw) ? raw : raw && typeof raw === "object" ? Object.entries(raw).map(([id, entry]) => ({ id, ...entry })) : [];
  return new Map(list.filter((entry) => text(entry?.id)).map((entry) => [entry.id, entry]));
}

/** The structural problems of a companion file as the list carries it, a list (empty when it holds): the tool and the view share them. */
export function standingProblems(companion, declared = null) {
  if (companion === null || companion === undefined) return [];
  const problems = [];
  if (majorOf(companion.kind) !== STANDING_MAJOR) problems.push(`its kind is ${companion.kind}, not ${STANDING_KIND}@${STANDING_MAJOR}`);
  if (companion.revision !== undefined && companion.revision !== null && !REVISION.test(String(companion.revision))) problems.push("its revision is not a full Git revision");
  if (companion.dirty === true) problems.push("it was written from a tree with changes");
  for (const [id, entry] of entriesOf(companion)) {
    if (declared && !declared.has(id)) problems.push(`${id}: an entry for an ID the declarations do not list`);
    if (entry.revision !== undefined && entry.revision !== null && !REVISION.test(String(entry.revision))) problems.push(`${id}: its pinned revision is not a full Git revision`);
  }
  return problems;
}

/** A protocol's record as the reader knows it, its other fields kept by name. */
function protocolOf(raw) {
  return {
    id: first(raw, ["id", "protocol"]),
    outcome: first(raw, ["outcome", "level", "status"]),
    scope: text(raw?.scope),
    record: first(raw, ["record", "source", "status_source"]),
    revision: REVISION.test(String(raw?.revision)) ? raw.revision : null,
    unknown: Object.keys(raw || {}).filter((key) => !PROTOCOL_KEYS.has(key)).sort(),
  };
}

/** The pieces and models of the declarations by the IDs they are written with: the one join. */
const declaredIds = new WeakMap();
function declaredOf(library) {
  if (!declaredIds.has(library)) {
    const map = new Map();
    for (const item of [...library.pieces.filter((piece) => piece.declared), ...library.frames]) for (const id of [item.declared.id, item.declared.declared_id]) if (id) map.set(id, item.declared);
    declaredIds.set(library, map);
  }
  return declaredIds.get(library);
}

/** The IDs the declarations write a piece or a model with: what an entry of the companion file may name. */
export const declaredNames = (library) => new Set(declaredOf(library).keys());

/**
 * How a piece (or a model) stands, by its ID as the declarations write it; null for any other ID. Returns
 * { id, stated, words, level, source, scope, models, protocols, differ, revision, unknown, sources }:
 * - `words`: the Status row's words, a level always with its source and, where the companion file is carried, its scope;
 * - `protocols`: each record's outcome with its own scope, never made into one verdict (`differ`: their outcomes differ);
 * - `sources`: the records linked, at the pinned revision where one is given (the panel's sources).
 */
export function standingOf(id, library) {
  const declared = declaredOf(library).get(id);
  if (!declared) return null;
  const companion = library.raw?.standing || null;
  const entry = companion ? entriesOf(companion).get(declared.id) || entriesOf(companion).get(declared.declared_id) || null : null;
  const level = text(declared.status) || first(entry, ["status", "level"]);
  const source = level && text(declared.status) ? text(declared.status_source) : first(entry, ["status_source", "source"]);
  const scope = text(entry?.scope);
  const revision = REVISION.test(String(entry?.revision)) ? entry.revision : REVISION.test(String(companion?.revision)) ? companion.revision : null;
  const protocols = (Array.isArray(entry?.protocols) ? entry.protocols : []).map(protocolOf).filter((protocol) => protocol.outcome || protocol.record);
  const differ = new Set(protocols.map((protocol) => protocol.outcome).filter(Boolean)).size > 1;
  const unknown = Object.keys(entry || {}).filter((key) => !ENTRY_KEYS.has(key)).sort();
  const models = Array.isArray(entry?.models) ? entry.models.filter(text) : [];
  const out = { id: declared.id, stated: false, words: NOT_STATED, level: null, source: null, scope, models, protocols, differ, revision, unknown, sources: [] };
  if (!level) return out;
  // A level with no source, or, where the companion file is carried, with no scope from it, is not shown.
  if (!source) return { ...out, words: "not shown: the declarations give a level with no record it was copied from, and a level is never shown without its source" };
  if (companion && !scope) return { ...out, words: "not shown: the standing manifest gives no scope for it, and a level is never shown without its scope" };
  const at = revision ? `, at ${revision.slice(0, 8)}` : "";
  const sources = [{ path: source.split("#")[0], where: `the record its status was copied from${at}`, ...(revision ? { revision } : {}) }];
  for (const protocol of protocols) if (protocol.record) sources.push({ path: protocol.record.split("#")[0], where: `${protocol.id ? `${protocol.id}'s` : "a protocol's"} record`, ...(protocol.revision || revision ? { revision: protocol.revision || revision } : {}) });
  // Where its protocols' records differ, the row says so: the level is the record's, and no verdict is made of the outcomes.
  const words = `${level} (from ${source}${at})${scope ? `, within ${scope}` : ""}${differ ? "; its protocols' records differ, each within its own scope" : ""}`;
  return { ...out, stated: true, level, source, words, sources };
}

/** A stated standing's protocols, each its own line with its outcome and scope; where they differ, a note that no verdict is made of them. */
export function protocolsSection(standing) {
  if (!standing?.stated || !standing.protocols.length) return null;
  return {
    title: "Its standing's records",
    note: standing.differ ? "The records give different outcomes, each within its own scope; no single verdict is made of them." : null,
    items: standing.protocols.map((protocol) => ({
      label: protocol.id || "A protocol",
      code: Boolean(protocol.id),
      detail: [protocol.outcome ? `${protocol.outcome}` : "no outcome stated", protocol.scope ? `within ${protocol.scope}` : "its scope not stated", protocol.record ? `recorded in ${protocol.record}` : null].filter(Boolean).join(", "),
    })),
    shown: standing.protocols.length,
  };
}
