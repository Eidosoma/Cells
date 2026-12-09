// How a part is modelled, as the run says it (docs/spatial_replay_v2/MODELLED_PARTS.md, "How the view would draw it",
// "What the view must never draw" and "A component with nothing to press"; SPECIFICATION.md, sections 10.2 and 10.3;
// VIEWER_AND_PACKAGER.md, section 15): the view's side, from what a package carries today, with no change to the
// contract.
//
//   entriesOf, applying   a run's physical approximations, and those that apply to a part: to the whole run, to the
//                         entity, to one of its tracks or to one of its shapes (each with why it applies)
//   fieldsOf              every field of an entry the contract holds, each under its own name, in the run's own words
//   modelledOf            what a part's card says of how it is modelled: an illustration first where its shape is one,
//                         each entry that applies, or that the package states nothing of it
//   entryOf, sidesOf      one entry by its id, and in a comparison the two arms' entries of one id, side by side
//   listOf                the list of what a run models (the run's card), each entry with what it applies to in words
//   sourceOf              what made the package, where the manifest's `provenance.source` has one of the recorder's three
//                         forms; null for anything else
//   leadOf, entryLead     the card's own element, made only where the page draws it (the panel's `lead`): never in Node
//
// What is never drawn. Every word here is the package's, shown as words: `says`, `model`, `equations`, `provider_ref` are
// never searched for a name, never made a link, and nothing a package names is fetched. A part no entry applies to says
// that the package states nothing of how it is modelled; a shape drawn as an illustration says so before anything else.
// Two arms' entries stand side by side, each under its own arm's name; one arm's gap is never filled from the other.
//
// The places kept for what the next round adds (MODELLED_PARTS.md, "The pieces", "A part's numbers as it ran", "What a
// component reads and what it sets"): `piecesPlace`, `numbersPlace` and `readsSetsPlace` stand where the card puts them
// and give nothing: no field the contract does not yet hold is read.

import { h, emit } from "../ui/dom.js";
import { entityId } from "./spatial_ids.js";
import { stopped } from "./spatial_words.js";

/** The fields of a physical approximation the contract holds (section 10.3), each under its own name, in the card's order. */
export const FIELDS = Object.freeze([
  ["says", "What it says"],
  ["model", "The model"],
  ["equations", "Its equations"],
  ["resolved", "What is resolved"],
  ["eliminated", "What is eliminated"],
  ["assumptions", "Its assumptions"],
  ["validity", "What it holds for"],
  ["evidence", "Its evidence"],
]);

/** The id of an entry's card: `spatial-entry:<run>:<entry>`, and `@<entity>` where it was opened from a part's card. */
export const entryCardId = (runId, entry, from = null) => `spatial-entry:${runId}:${entry}${from ? `@${from}` : ""}`;

/** An entry card's id read: { runId, entryId, from } or null. An entry's id is an id (no colon, no @). */
export function parseEntryId(id) {
  const found = /^spatial-entry:([^:]+):([^:@]+)(?:@(.+))?$/.exec(id || "");
  return found ? { runId: found[1], entryId: found[2], from: found[3] ?? null } : null;
}

const isWords = (value) => typeof value === "string" && value.trim().length > 0;
const listOfWords = (value) => (Array.isArray(value) ? value.filter(isWords) : []);

/** A run's physical approximations: each an object with an id, in the run's order. */
export function entriesOf(run) {
  const list = run.view?.detail?.physical_approximation;
  return Array.isArray(list) ? list.filter((entry) => entry && typeof entry === "object" && isWords(entry.id)) : [];
}

/** An entry of a run by its id, or null. */
export const entryOf = (run, id) => entriesOf(run).find((entry) => entry.id === id) ?? null;

/**
 * Why an entry applies to a part ({ entityId, trackIds, shapeIds }): { run: true } where it speaks of the whole run, else
 * { entity, tracks, shapes } (the part itself, which of its tracks and which of its shapes it names); null where it does not.
 */
export function why(entry, part) {
  const to = entry.applies_to;
  if (to === "run") return { run: true };
  if (!to || typeof to !== "object") return null;
  const entity = Array.isArray(to.entities) && to.entities.includes(part.entityId);
  const tracks = Array.isArray(to.tracks) ? part.trackIds.filter((id) => to.tracks.includes(id)) : [];
  const shapes = Array.isArray(to.representations) ? part.shapeIds.filter((id) => to.representations.includes(id)) : [];
  return entity || tracks.length || shapes.length ? { run: false, entity, tracks, shapes } : null;
}

/** The entries that apply to a part, each with why: [{ entry, why }]. */
export const applying = (run, part) => entriesOf(run).map((entry) => ({ entry, why: why(entry, part) })).filter((item) => item.why);

/** Every field of an entry the contract holds, each under its own name, as the run wrote it: [[name, words or [words]]]. */
export function fieldsOf(entry) {
  const out = [];
  for (const [key, name] of FIELDS) {
    const value = entry[key];
    if (Array.isArray(value)) {
      const words = listOfWords(value);
      if (words.length) out.push([name, words]);
    } else if (isWords(value)) out.push([name, value]);
  }
  return out;
}

/** Why an entry applies to the part, in words. */
function whyWords(run, said, label) {
  if (said.run) return "It speaks of the whole run.";
  const parts = [];
  if (said.entity) parts.push(label);
  if (said.tracks.length) parts.push(`its ${said.tracks.length > 1 ? "tracks" : "track"} ${said.tracks.map((id) => `“${run.tracks.get(id)?.label ?? id}”`).join(", ")}`);
  if (said.shapes.length) parts.push(`its ${said.shapes.length > 1 ? "shapes" : "shape"} ${said.shapes.map((id) => `“${id}”`).join(", ")}`);
  return `It speaks of ${parts.join(", ")}.`;
}

/**
 * What a part's card says of how it is modelled ({ entityId, trackIds, shapeIds }, and its label): { illustration, entries:
 * [{ id, why, fields }], none }. `illustration` is the words that come before anything else where the part is drawn as an
 * illustration (a shape the run declares one, or a model of the viewer's own), else null; `none` the words where no entry
 * applies.
 */
export function modelledOf(run, part, { label, illustration = null } = {}) {
  const entries = applying(run, part).map(({ entry, why: said }) => ({ id: entry.id, why: whyWords(run, said, label), whole: said.run, fields: fieldsOf(entry) }));
  return { illustration, entries, none: entries.length ? null : `The package states nothing of how ${label} is modelled.` };
}

/** What an entry applies to, in words and counts, from its `applies_to` alone: "The whole run", or parts, tracks and shapes. */
export function appliesWords(run, entry) {
  const to = entry.applies_to;
  if (to === "run") return "The whole run";
  const named = (ids, of, one, many) => (Array.isArray(ids) && ids.length ? `${ids.length} ${ids.length > 1 ? many : one} (${ids.slice(0, 4).map((id) => of(id) ?? id).join(", ")}${ids.length > 4 ? `, and ${ids.length - 4} more` : ""})` : null);
  return [named(to?.entities, (id) => run.entities.get(id)?.label, "part", "parts"), named(to?.tracks, (id) => run.tracks.get(id)?.label, "track", "tracks"), named(to?.representations, () => null, "shape", "shapes")].filter(Boolean).join("; ") || "Nothing it names is declared";
}

/**
 * The entities of a run an entry marks in the scene: those it names, those its tracks record, those its shapes draw. A
 * whole-run entry marks nothing (null). Each by its id.
 */
export function markedBy(run, entry) {
  const to = entry.applies_to;
  if (to === "run" || !to || typeof to !== "object") return null;
  const out = new Set(Array.isArray(to.entities) ? to.entities.filter((id) => run.entities.has(id)) : []);
  for (const id of Array.isArray(to.tracks) ? to.tracks : []) for (const one of run.tracks.get(id)?.entities ?? []) out.add(one);
  for (const id of Array.isArray(to.representations) ? to.representations : []) {
    const shape = run.shapes.get(id);
    if (shape?.entity_id) out.add(shape.entity_id);
  }
  return out;
}

/**
 * An entry of one id in each arm shown, side by side (a comparison of two runs; MODELLED_PARTS.md, "Two runs that model
 * one thing at different detail"): [{ arm, entry }] with `entry` null where that arm's run has none of that id. Each arm's
 * own, under its own name: one arm's gap is never filled from the other.
 */
export const sidesOf = (arms, id) => arms.map((arm) => ({ arm, entry: entryOf(arm.run, id) }));

/**
 * The list of what the runs shown model (the run's card): each entry id once, in the first arm's order and then any
 * other's, with each arm's entry of that id (or none), and what it applies to in words: [{ id, sides, words }].
 */
export function listOf(arms) {
  const ids = [];
  for (const arm of arms) for (const entry of entriesOf(arm.run)) if (!ids.includes(entry.id)) ids.push(entry.id);
  return ids.map((id) => {
    const sides = sidesOf(arms, id);
    return { id, sides, words: sides.map(({ arm, entry }) => (entry ? appliesWords(arm.run, entry) : null)) };
  });
}

/** The places kept for what the next round adds; each gives nothing: no field the contract does not yet hold is read. */
export const piecesPlace = () => null; // the pieces, each with its role, resolved in the viewer's own library (next round)
export const numbersPlace = () => null; // the part's numbers as it ran: each parameter's label, value, unit and source (next round)
export const readsSetsPlace = () => null; // what a component reads and what it sets, each with its value at the time shown (next round)

/**
 * What made the package, in words, where the manifest's `provenance.source` has one of the recorder's three forms
 * (MODELLED_PARTS.md, "The revision a run was made at"): a frozen snapshot by its identity, a checkout with no snapshot, or
 * a producer that ran no Cells engine by its code's name and revision. Anything else is passed over: null.
 */
export function sourceOf(manifest) {
  const source = manifest?.provenance?.source;
  if (!source || typeof source !== "object" || Array.isArray(source)) return null;
  const keys = Object.keys(source), only = (allowed) => keys.every((key) => allowed.includes(key));
  const hex = (value, n) => typeof value === "string" && new RegExp(`^[0-9a-f]{${n}}$`).test(value);
  const short = (value) => typeof value === "string" && value.trim().length > 0 && value.length <= 200 && !/[\n\r]/.test(value);
  if (source.frozen_snapshot === false && only(["frozen_snapshot", "says"]) && isWords(source.says)) return { form: "checkout", words: `Made from a checkout, with no frozen snapshot: the engine's source is not named. The package says: ${stopped(source.says.trim())}` };
  if (source.frozen_snapshot === true && only(["frozen_snapshot", "git_revision", "clean", "patch_sha256", "snapshot_manifest_sha256", "snapshot_name"]) && hex(source.git_revision, 40) && typeof source.clean === "boolean" && hex(source.patch_sha256, 64) && hex(source.snapshot_manifest_sha256, 64) && short(source.snapshot_name)) {
    return { form: "snapshot", words: `Made from a frozen snapshot of revision ${source.git_revision.slice(0, 12)}, “${source.snapshot_name}”, ${source.clean ? "with no change of its own" : "with changes of its own, named by their digest"}.` };
  }
  if (source.engine === false && only(["engine", "name", "revision", "clean", "patch_sha256", "says"]) && short(source.name) && short(source.revision) && typeof source.clean === "boolean" && (source.patch_sha256 === undefined || hex(source.patch_sha256, 64)) && (source.says === undefined || isWords(source.says))) {
    return { form: "producer", words: `Made by ${source.name} at revision ${source.revision}, which ran no Cells engine, ${source.clean ? "with no change of its own" : "with changes of its own"}.${source.says ? ` It says: ${stopped(source.says.trim())}` : ""}` };
  }
  return null;
}

// ------------------------------------------------------------ the card's element (only where the page draws it)

/** One entry's fields, each under its own name, as words: a list's items each its own line. Never a link. */
function fieldsElement(fields) {
  return h(
    "dl",
    { class: "sp-modelled-fields" },
    fields.map(([name, value]) => [h("dt", {}, name), h("dd", {}, Array.isArray(value) ? h("ul", { class: "sp-modelled-list" }, value.map((line) => h("li", {}, line))) : value)])
  );
}

/** One entry as the card draws it: its id (a press opens its own card, where `open` is given), why it applies, its fields, and the places kept. */
function entryElement(entry, { open = null } = {}) {
  return h(
    "section",
    { class: "sp-modelled-entry", dataset: { entry: entry.id } },
    h("h4", {}, open ? h("button", { type: "button", class: "link-button sp-modelled-open", onclick: open }, entry.id) : entry.id),
    entry.why ? h("p", { class: "sp-modelled-why" }, entry.why) : null,
    fieldsElement(entry.fields),
    piecesPlace(entry),
    numbersPlace(entry),
    readsSetsPlace(entry)
  );
}

/**
 * A part's lead on its card: its illustration first where it is one, then "How it is modelled" with each entry that
 * applies (each a press away from its own card), or that the package states nothing; and `more`, elements the caller
 * adds (a body's charts and its neighbours).
 */
export function leadOf(run, partId, modelled, more = []) {
  const opener = (id) => (event) => emit(event.currentTarget, "cells-select", { id: entryCardId(run.id, id, partId) });
  return h(
    "section",
    { class: "sp-modelled", "aria-label": "How it is modelled" },
    modelled.illustration ? h("p", { class: "sp-modelled-illustration", role: "note" }, modelled.illustration) : null,
    h("h3", {}, "How it is modelled"),
    modelled.none ? h("p", { class: "sp-modelled-none" }, modelled.none) : modelled.entries.map((entry) => entryElement(entry, { open: opener(entry.id) })),
    ...more
  );
}

/**
 * An entry's own card: in each arm shown, that arm's entry of this id under the arm's name, side by side where two runs
 * are shown; an arm with none says so, and nothing of the other's stands in its place.
 */
export function entryLead(sides, { marked }) {
  return h(
    "section",
    { class: "sp-modelled sp-modelled-sides", "aria-label": "How it is modelled" },
    h("p", { class: "sp-modelled-marked", role: "status" }, marked),
    h(
      "div",
      { class: `sp-modelled-columns${sides.length > 1 ? " is-two" : ""}` },
      sides.map((side) =>
        h(
          "div",
          { class: "sp-modelled-side", dataset: { run: side.runId } },
          sides.length > 1 ? h("h4", { class: "sp-modelled-arm" }, side.label) : null,
          side.entry ? [h("p", { class: "sp-modelled-why" }, `It applies to: ${side.applies}.`), fieldsElement(side.entry.fields), piecesPlace(side.entry), numbersPlace(side.entry), readsSetsPlace(side.entry)] : h("p", { class: "sp-modelled-none" }, side.none)
        )
      )
    )
  );
}

export const MODELLED_STYLES = `
.sp-modelled{margin:0 0 10px;display:grid;gap:6px}
.sp-modelled h3{margin:4px 0 0;font-size:13px}
.sp-modelled h4{margin:6px 0 2px;font-size:12px}
.sp-modelled-illustration{margin:0;padding:6px 8px;border-left:3px solid var(--line);font-size:12.5px}
.sp-modelled-why,.sp-modelled-none,.sp-modelled-marked{margin:0;font-size:12px;color:var(--muted)}
.sp-modelled-fields{display:grid;grid-template-columns:minmax(84px,max-content) minmax(0,1fr);gap:3px 10px;margin:0;font-size:12.5px;line-height:1.4}
.sp-modelled-fields dt{color:var(--muted)}
.sp-modelled-fields dd{margin:0;overflow-wrap:anywhere}
.sp-modelled-list{margin:0;padding-left:16px}
.sp-modelled-columns{display:grid;gap:10px}
.sp-modelled-columns.is-two{grid-template-columns:1fr 1fr}
.sp-modelled-columns.is-two .sp-modelled-fields{grid-template-columns:minmax(0,1fr);gap:0}
.sp-modelled-columns.is-two .sp-modelled-fields dd{margin:0 0 5px}
@media (max-width:520px){.sp-modelled-columns.is-two{grid-template-columns:1fr}}
.sp-modelled-side{min-width:0;overflow-wrap:anywhere}
.sp-modelled-tools{display:flex;flex-wrap:wrap;gap:6px;margin-top:4px}
.sp-modelled-tools .pill-button{font-size:12px;padding:3px 10px}
.sp-models{display:grid;gap:4px;margin:6px 0}
.sp-models-head{margin:0;font-size:12px;color:var(--muted)}
.sp-models-list{margin:0;padding-left:16px;font-size:12.5px}
.sp-models-words{color:var(--muted)}
.sp-bench-modelled{border:0;background:none;padding:0 4px;color:var(--accent);font:inherit;font-size:11.5px;text-decoration:underline;cursor:pointer}
`;

export { entityId };
