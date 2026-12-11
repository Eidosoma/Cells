// How a part is modelled, as the run says it (docs/spatial_replay_v2/MODELLED_PARTS.md, "How the view would draw it",
// "What the view must never draw" and "A component with nothing to press"; SPECIFICATION.md, sections 10.2 and 10.3;
// VIEWER_AND_PACKAGER.md, sections 15 and 17): the view's side, on the reader's own calls (src/spatial/modelled.js).
//
//   entriesOf, entryOf    a run's physical approximations as the run wrote them, and one by its id: the reader's
//                         (RunView.physical, RunView.modelledEntry), each kept with its pieces, numbers, reads and sets
//   applying              the entries that apply to a part, each with why: the reader's for its entity
//                         (RunView.modelledBy), and those that name the part's other tracks and shapes
//   fieldsOf              every field of an entry the contract holds, each under its own name, in the run's own words
//   modelledOf            what a part's card says of how it is modelled: an illustration first where its shape is one,
//                         each entry that applies with its pieces, its numbers and what it reads and sets, or that the
//                         package states nothing of it
//   libraryOf, pieceOf    the viewer's own Laws library and Engine map, from the page's scene; a piece resolved there
//                         only by its id as `pieces` writes it, or shown as its id and said not to be held
//   numbersOf             the part's numbers as it ran: each parameter the entry gives, with the manifest's declaration
//   readsSetsOf           what a component reads and sets, as the entry states it, each with its value read at the time
//                         shown, and the next component where a track it sets is one another entry reads
//   sidesOf, listOf       an entry of one id in each run shown, side by side; the list of what the runs model, by label
//   sourceWords           what made the package, in words, from the reader's `pkg.source()`
//   turningStateOf        a part a body model's `turning` port binds: its state at the time shown (its angle, its state of
//                         categories, each quantity placed at its motor), each the reader's value with how it was got
//   motorOf, machineDoor  what the picture draws at that part's foot (the model's machine, the viewer's own illustration),
//                         in words; and the door to the viewer's Machines side, where the run names the organism and the
//                         page's catalogue has its machine
//   leadOf, entryLead     the card's own element, made only where the page draws it (the panel's `lead`): never in Node
//
// What is never drawn. Every word of an entry is the run's, shown as words: `says`, `model`, `equations` and
// `provider_ref` are never searched for a name and never made a press; a piece is resolved only from `pieces`, by its id
// as written, never through a table of moves. A piece the library holds is shown with the library's words, each said to be
// the library's at the revision it was read at, never the run's; a piece it does not hold is its id and says so. A number
// as it ran is the entry's own, with its source: nothing of the library's stands for it. An arrow stands only for a
// `reads`, a `sets`, or a track one entry sets and another reads; the picture of what is read and set is no account of
// cause. A value on it is the reader's at the time shown, by its track's own policy. Two runs' entries stand side by side,
// each under its own run's name: one run's gap is never filled from the other. Nothing a package names is fetched. The motor
// at a turning part's foot is the viewer's own illustration of the organism's machine, from its own file, and is said so:
// no number of that file is said as the run's, and its door opens the viewer's Machines side, never a card of the run.

import { h, emit } from "../ui/dom.js";
import { entityId } from "./spatial_ids.js";
import { eventName, holds, number, seconds, stopped, valueWords } from "./spatial_words.js";
import { sourceOf as packageSource } from "../spatial/modelled.js";
import { Library, pageId } from "./laws_data.js";
import { describe as libraryCard, drawnIn } from "./laws_card.js";
import { pageId as machinePageId } from "./machines_data.js";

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

/** The roles of a piece (the name table's four), as the card says them. */
export const ROLES = Object.freeze({ model: "The model", kind: "A kind", law: "A law", operator: "An operator" });

/** The keys of a piece's declaration the card says, in the Laws library's own words for each (laws_card.js). */
const DECLARES = Object.freeze(["Reads", "Owns", "Writes", "Units", "Signs"]);
/** Of a model, what its declaration says of its rows; of a row with no piece of its own, its model and its role. */
const MODEL_DECLARES = Object.freeze(["Type", "Holds", "Rows"]);
const ROW_DECLARES = Object.freeze(["Model", "Role"]);

/** The words beside the picture of what a component reads and sets (MODELLED_PARTS.md, "How the view would draw it"). */
export const NO_CAUSE = "What the package states this component reads and sets, each with its recorded value at the time shown: no account of cause, and nothing of how much one moved the other.";

/** The id of an entry's card: `spatial-entry:<run>:<entry>`, and `@<entity>` where it was opened from a part's card. */
export const entryCardId = (runId, entry, from = null) => `spatial-entry:${runId}:${entry}${from ? `@${from}` : ""}`;

/** An entry card's id read: { runId, entryId, from } or null. An entry's id is an id (no colon, no @). */
export function parseEntryId(id) {
  const found = /^spatial-entry:([^:]+):([^:@]+)(?:@(.+))?$/.exec(id || "");
  return found ? { runId: found[1], entryId: found[2], from: found[3] ?? null } : null;
}

const isWords = (value) => typeof value === "string" && value.trim().length > 0;
const listOfWords = (value) => (Array.isArray(value) ? value.filter(isWords) : []);
const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

// ------------------------------------------------------------ the run's entries, as the reader keeps them

/** A run's physical approximations, each as the run wrote it, in the run's order: the reader's (RunView.physical). */
export const entriesOf = (run) => run.physical().map((item) => item.entry);

/** An entry of a run by its id, as the run wrote it, or null: the reader's (RunView.modelledEntry). */
export const entryOf = (run, id) => run.modelledEntry(id)?.entry ?? null;

/** An entry's name in a list: its label where it gives one, else its id (MODELLED_PARTS.md, answer 8). */
export const nameOf = (kept) => kept.label ?? kept.id;

/**
 * The entries that model what an event of the run names (the card's line of an event offers "How it is modelled" from
 * them): each entry that applies to one of the event's entities by name, by one of its tracks or its shapes (the
 * reader's `modelledBy`), or to one of the tracks the event breaks or keeps (`continuity`); an entry of the whole run is
 * none of them, since it speaks of every event alike. [{ id, label, from }], once each, in the run's order; `from` the
 * entity it was found by, or null. Nothing of the timeline changes by it.
 */
export function eventEntries(run, event) {
  const found = new Map(), kept = run.physical();
  for (const entity of Array.isArray(event?.entity_ids) ? event.entity_ids : []) {
    if (!run.entities?.has?.(entity)) continue;
    for (const why of run.modelledBy(entity)) if (!why.run && !found.has(why.entry.id)) found.set(why.entry.id, entity);
  }
  const tracks = (Array.isArray(event?.continuity) ? event.continuity : []).map((item) => item?.track_id).filter(isWords);
  for (const item of kept) {
    const to = item.entry.applies_to;
    if (!found.has(item.id) && isObject(to) && Array.isArray(to.tracks) && to.tracks.some((id) => tracks.includes(id))) found.set(item.id, null);
  }
  return kept.filter((item) => found.has(item.id)).map((item) => ({ id: item.id, label: nameOf(item), from: found.get(item.id) }));
}

/**
 * The entries that apply to a part ({ entityId, trackIds, shapeIds }), each with why: [{ entry, kept, why }], `entry` as
 * the run wrote it and `kept` as the reader keeps it; `why` is { run: true } where it speaks of the whole run, else { run:
 * false, entity, tracks, shapes }. The reader answers for the part's entity, its own tracks and its own shapes
 * (RunView.modelledBy); a part has tracks and shapes the reader does not count as its entity's (a member's population's,
 * the surface a cell of a sheet is a face of, a point's curve), and an entry that names one of those applies too. In the
 * run's order.
 */
export function applying(run, part) {
  const said = new Map(run.modelledBy(part.entityId).map((item) => [item.entry.id, item]));
  const out = [];
  for (const kept of run.physical()) {
    const found = said.get(kept.id);
    if (found?.run) {
      out.push({ entry: kept.entry, kept, why: { run: true } });
      continue;
    }
    const to = isObject(kept.applies) ? kept.applies : null, tracks = new Set(found?.tracks ?? []), shapes = new Set(found?.shapes ?? []);
    for (const id of part.trackIds) if (Array.isArray(to?.tracks) && to.tracks.includes(id)) tracks.add(id);
    for (const id of part.shapeIds) if (Array.isArray(to?.representations) && to.representations.includes(id)) shapes.add(id);
    const entity = Boolean(found?.entity);
    if (entity || tracks.size || shapes.size) out.push({ entry: kept.entry, kept, why: { run: false, entity, tracks: [...tracks], shapes: [...shapes] } });
  }
  return out;
}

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

/** A track's label: the reader's, or what the view declares of one the reader keeps apart (a field's samples, an exchange). */
const trackLabel = (run, id) => run.tracks.get(id)?.label ?? (Array.isArray(run.view?.tracks) ? run.view.tracks : []).find((item) => item?.track_id === id)?.label ?? null;

/** Why an entry applies to the part, in words. */
function whyWords(run, said, label) {
  if (said.run) return "It speaks of the whole run.";
  const parts = [];
  if (said.entity) parts.push(label);
  if (said.tracks.length) parts.push(`its ${said.tracks.length > 1 ? "tracks" : "track"} ${said.tracks.map((id) => `“${trackLabel(run, id) ?? id}”`).join(", ")}`);
  if (said.shapes.length) parts.push(`its ${said.shapes.length > 1 ? "shapes" : "shape"} ${said.shapes.map((id) => `“${id}”`).join(", ")}`);
  return `It speaks of ${parts.join(", ")}.`;
}

// ------------------------------------------------------------ the viewer's own Laws library and Engine map

/**
 * The viewer's own Laws library and Engine map, from the page's scene (the viewer hands it to the view: src/ui/viewer.js),
 * read once for each scene: { library, held, drawn, meta, parts, revision }, or null where the page carries no library.
 * `held` is every piece the engine's declarations list, every model, and every row of a model that has no piece of its own
 * (a fuel kind), by its id exactly as the library writes it: a piece named in a design note alone is not declared, and an
 * id the library's table of moves would turn into another is not looked up through it.
 */
const LIBRARIES = new WeakMap();
export function libraryOf(scene) {
  if (!scene?.laws?.pieces) return null;
  if (!LIBRARIES.has(scene)) {
    let library = null;
    try {
      library = new Library(scene.laws);
    } catch {
      library = null; // a list the library itself refuses: no piece is resolved in it
    }
    const held = new Map();
    for (const piece of library?.pieces ?? []) if (piece.where === "declared" && piece.declared) held.set(piece.id, { piece });
    for (const frame of library?.frames ?? []) held.set(frame.id, { frame });
    for (const row of library?.rowOnly.values() ?? []) if (!held.has(row.id)) held.set(row.id, { row });
    LIBRARIES.set(scene, library ? { library, held, drawn: drawnIn(scene), meta: scene.meta ?? null, parts: new Map((scene.entities ?? []).map((entity) => [entity.id, entity])), revision: library.manifest.revision } : null);
  }
  return LIBRARIES.get(scene);
}

/** Whose words the library's are, and at which revision it was read (beside anything the card takes from it). */
export const libraryWords = (library) => `The viewer's Laws library says this, read from the engine's declarations at revision ${String(library.revision).slice(0, 12)}: its words, not the run's. The run names the piece; that it names it does not say that the run ran this text.`;

/**
 * A piece an entry names (`pieces[]`: { id, role }), resolved in the viewer's own library by its id as written: { id, role,
 * held: true, label, eyebrow, plain, declares: [[name, words or [lines]]], card, places: [{ id, label }] } where the
 * library holds it (its label, the kind of piece it is and what it declares, as the Laws library's own card says them; its
 * card's page id; its places on the Engine map that the page draws), else { id, role, held: false }. A row of a model
 * with no piece of its own is said as the library says it: a row of that model, in its role, with no piece of its own.
 */
export function pieceOf(library, { id, role }) {
  const found = library?.held.get(id);
  if (!found) return { id, role, held: false };
  const said = libraryCard(library.library, pageId(id), { drawn: library.drawn, map: library.meta });
  if (!said || said.kind === "not shown") return { id, role, held: false };
  const declares = [];
  if (found.piece) {
    for (const name of DECLARES) {
      const section = (said.sections ?? []).find((item) => item.title === name);
      const fact = (said.facts ?? []).find(([label]) => label === name);
      if (section?.items?.length) declares.push([name, section.items.map((item) => (item.detail ? `${item.label}: ${item.detail}` : item.label))]);
      else if (fact) declares.push([name, fact[1]]);
    }
  } else for (const name of found.frame ? MODEL_DECLARES : ROW_DECLARES) for (const [label, value] of said.facts ?? []) if (label === name) declares.push([name, value]);
  const places = ((said.related ?? []).find((group) => group.title === "On the Engine view")?.ids ?? []).map((place) => ({ id: place, label: library.parts.get(place)?.label ?? place }));
  return { id, role, held: true, label: said.label, eyebrow: said.eyebrow, plain: said.plain ?? null, declares, card: pageId(id), places };
}

/** The pieces an entry names, each with its role, resolved only from `pieces` (never from `model`, `says` or `equations`). */
export const piecesOf = (kept, library) => kept.pieces.map((piece) => pieceOf(library, piece));

// ------------------------------------------------------------ the part's numbers as it ran

/** A parameter's value as the run gives it: a number as JavaScript writes it (no rounding), words as written, true or false. */
const valueText = (value) => String(value);

/**
 * The part's numbers as it ran (MODELLED_PARTS.md, "A part's numbers as it ran"): each parameter the entry gives, its
 * label and unit from the manifest's declaration, its value and its source as the entry gives them: [{ id, label, value,
 * text, unit, source }]. Nothing else: a parameter the entry does not give is not shown, and nothing stands for it.
 */
export const numbersOf = (kept) => kept.parameters.map((item) => ({ id: item.parameter_id, label: item.declaration?.label ?? item.parameter_id, value: item.value, text: valueText(item.value), unit: item.declaration?.unit ?? null, source: item.source }));

// ------------------------------------------------------------ what a component reads and what it sets

/** A track's kinds that have one value for one of its entities at a time, which the picture reads. */
const VALUED = new Set(["number", "members", "vector", "pose"]);

/** What a track of no one value is, in words, by its kind. */
function noValueWords(track) {
  if (track.kind === "exchange") return { text: "Its rows: what moved between the bodies and the field", title: "An exchange has no one value at a time: what moved over a stretch is drawn as marks (What moved, on the run's card), and a body's own amounts are on its card." };
  if (track.kind === "field") return { text: "The field's saved samples: a value at each cell", title: "A field has no one value: its value at a place is a probe's, where its slice or volume is drawn." };
  return { text: "No one value at a time", title: "Its values are in its own panel." };
}

/**
 * One track an entry reads or sets, as the picture shows it: { kind: "track", id, label, place, read(time, side) }.
 * `place` is where the part is in the track's list (its place, or a member's id), or null where the track records more
 * than one part (or a population's members) and none of them is the card's: then no number is shown, and the words say
 * whose values it holds. `read` gives the reader's value at a time, by the track's own policy: { text, title, value }
 * (`value` the number, for a track of one number).
 */
function trackItem(run, id, part) {
  const track = run.tracks.get(id);
  if (!track) {
    // A field's samples and an exchange are kept by the reader apart from the tracks of one value at a time: what the view
    // declares of them says which they are.
    const declared = (Array.isArray(run.view?.tracks) ? run.view.tracks : []).find((item) => item?.track_id === id);
    return { kind: "track", id, label: declared?.label ?? id, place: null, read: () => (declared ? noValueWords(declared) : { text: "Not recorded in this run", title: "" }) };
  }
  const what = holds(track);
  if (!VALUED.has(what)) return { kind: "track", id, label: track.label, place: null, read: () => noValueWords(track) };
  let place = null;
  if (track.population) place = part?.member && part.population === track.population.id ? part.member : null;
  else if (track.entities.length === 1) place = 0;
  else if (part?.entity && track.entities.includes(part.entity)) place = track.entities.indexOf(part.entity);
  if (place === null) {
    const words = track.population ? `One value for each member of ${track.population.of.label.toLowerCase()}: open a member's card to read its own` : `One value for each of its ${track.entities.length} parts: open a part's card to read its own`;
    return { kind: "track", id, label: track.label, place, read: () => ({ text: words, title: "" }) };
  }
  return {
    kind: "track",
    id,
    label: track.label,
    place,
    read: (time, side) => {
      const said = valueWords(run, track, time, side, place);
      if (what !== "number") return said;
      const sample = run.sample(track.id, time, side, { entity: place });
      return { ...said, value: Number.isFinite(sample.value) ? sample.value : null };
    },
  };
}

/**
 * A kind of event an entry sets: its last event at or before a time (exactly, or surely within its interval), of the part's
 * entity where the card is of one and the event names entities, in words.
 */
function eventItem(run, kind, part) {
  return {
    kind: "event",
    id: kind,
    label: kind,
    place: null,
    read: (time, side) => {
      const all = run.events.filter((event) => event.kind === kind && (!part?.entity || !Array.isArray(event.entity_ids) || !event.entity_ids.length || event.entity_ids.includes(part.entity)));
      const past = all.filter((event) => (event.time !== null ? (side === "before" ? event.time < time : event.time <= time) : event.interval.latest_s <= time));
      const last = past.at(-1);
      if (!last) return { text: `None so far (${all.length} in the run)`, title: "" };
      const when = last.time !== null ? `at ${seconds(last.time)}` : `known only between ${seconds(last.interval.earliest_s)} and ${seconds(last.interval.latest_s)}`;
      return { text: `“${eventName(last)}” ${when}, the last of ${past.length} so far`, title: `${all.length} in the run${part?.entity ? " of this part" : ""}` };
    },
  };
}

/** A field an entry reads (`reads.fields`): a field has no one value; its value at a place is a probe's. */
function fieldItem(run, id) {
  const field = run.fields?.get(id);
  return { kind: "field", id, label: field?.label ?? id, place: null, read: () =>({ text: field ? "A value at each place: no one value" : "Not given in this run", title: field ? "A field's value at a place is the reader's, where its slice or volume is pressed (a probe)." : "" }) };
}

/**
 * What a component reads and what it sets, as the entry states it (MODELLED_PARTS.md, "What a component reads and what it
 * sets"), or null where it states neither: { reads: [item], sets: [item] }, each item as trackItem, eventItem or fieldItem
 * give it, and each set track with `next`: the other entries of the run that read it ([{ id, name }]). `part` is the part
 * the card is of ({ entity } or { member, population }), or null: a track of many parts then has no one value. Nothing is
 * inferred from words: each arrow is a `reads`, a `sets`, or a track one entry sets and another reads.
 */
export function readsSetsOf(run, kept, part = null) {
  const { reads, sets } = kept;
  if (!reads.tracks.length && !reads.fields.length && !sets.tracks.length && !sets.event_kinds.length) return null;
  const others = run.physical().filter((item) => item.id !== kept.id);
  return {
    reads: [...reads.tracks.map((id) => trackItem(run, id, part)), ...reads.fields.map((id) => fieldItem(run, id))],
    sets: [
      ...sets.tracks.map((id) => ({ ...trackItem(run, id, part), next: others.filter((item) => item.reads.tracks.includes(id)).map((item) => ({ id: item.id, name: nameOf(item) })) })),
      ...sets.event_kinds.map((kind) => ({ ...eventItem(run, kind, part), next: [] })),
    ],
  };
}

/** What a part's card shows of one entry beyond its fields: its pieces, its numbers as it ran, and what it reads and sets. */
export const statedOf = (run, kept, { library = null, part = null } = {}) => ({ pieces: piecesOf(kept, library), numbers: numbersOf(kept), readsSets: readsSetsOf(run, kept, part) });

/**
 * What a part's card says of how it is modelled ({ entityId, trackIds, shapeIds }, and its label): { modelled, stated }.
 * `modelled` is the run's own words: { illustration, entries: [{ id, why, whole, fields }], none }, `illustration` the
 * words that come before anything else where the part is drawn as an illustration (a shape the run declares one, or a
 * model of the viewer's own), else null, and `none` the words where no entry applies. `stated` is, entry by entry in the
 * same order, what its fields of step 8 give: [{ id, name, pieces, numbers, readsSets }]. `library` is the viewer's own
 * (libraryOf); `who` the part as the picture of reads and sets reads it ({ entity } or { member, population }).
 */
export function partOf(run, part, { label, illustration = null, library = null, who = null } = {}) {
  const found = applying(run, part);
  const entries = found.map(({ kept, why: said }) => ({ id: kept.id, why: whyWords(run, said, label), whole: said.run, fields: fieldsOf(kept.entry) }));
  const stated = found.map(({ kept }) => ({ id: kept.id, name: nameOf(kept), ...statedOf(run, kept, { library, part: who }) }));
  return { modelled: { illustration, entries, none: entries.length ? null : `The package states nothing of how ${label} is modelled.` }, stated };
}

/** What a part's card says of how it is modelled, in the run's own words alone: partOf's `modelled`. */
export const modelledOf = (run, part, options = {}) => partOf(run, part, options).modelled;

/** What an entry applies to, in words and counts, from its `applies_to` alone: "The whole run", or parts, tracks and shapes. */
export function appliesWords(run, entry) {
  const to = entry.applies_to;
  if (to === "run") return "The whole run";
  const named = (ids, of, one, many) => (Array.isArray(ids) && ids.length ? `${ids.length} ${ids.length > 1 ? many : one} (${ids.slice(0, 4).map((id) => of(id) ?? id).join(", ")}${ids.length > 4 ? `, and ${ids.length - 4} more` : ""})` : null);
  return [named(to?.entities, (id) => run.entities.get(id)?.label, "part", "parts"), named(to?.tracks, (id) => trackLabel(run, id), "track", "tracks"), named(to?.representations, () => null, "shape", "shapes")].filter(Boolean).join("; ") || "Nothing it names is declared";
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

// ------------------------------------------------------------ two runs, and the list of what the runs model

/**
 * Two runs of a comparison of the kind `models`, as the reader pairs their entries (ReplayPackage.modelPairs): { runs,
 * paired: Set of ids, a: Set, b: Set } for the arms shown, or null where the pairing is not of those two runs (a repeat
 * of a case shown in an arm's place: each arm's own entries then stand by their ids). The ids alone: each run's entry is
 * read from that run.
 */
export function pairingOf(pairs, arms) {
  if (!pairs || arms.length !== 2 || pairs.runs[0] !== arms[0].run.id || pairs.runs[1] !== arms[1].run.id) return null;
  return { comparison: pairs.comparison, runs: pairs.runs, paired: new Set(pairs.paired.map((item) => item.id)), a: new Set(pairs.only.filter((item) => item.run === "a").map((item) => item.id)), b: new Set(pairs.only.filter((item) => item.run === "b").map((item) => item.id)) };
}

/**
 * An entry of one id in each arm shown, side by side (MODELLED_PARTS.md, "Two runs that model one thing at different
 * detail"): [{ arm, kept, entry }] with `kept` and `entry` null where that arm's run states none of that id. Each arm's
 * own, under its own name: one arm's gap is never filled from the other. Where the reader paired the two runs of a
 * comparison of the kind `models` (`pairing`), an arm states the id where the pairing says it does.
 */
export function sidesOf(arms, id, pairing = null) {
  return arms.map((arm, k) => {
    const states = !pairing || pairing.paired.has(id) || (k === 0 ? pairing.a : pairing.b).has(id);
    const kept = states ? arm.run.modelledEntry(id) : null;
    return { arm, kept, entry: kept?.entry ?? null };
  });
}

/**
 * The list of what the runs shown model (the run's card): each entry id once, in the first arm's order and then any
 * other's, with each arm's entry of that id (or none), its name in each (its label, else its id), and what it applies to
 * in words: [{ id, name, sides, names, words }].
 */
export function listOf(arms, pairing = null) {
  const ids = [];
  for (const arm of arms) for (const kept of arm.run.physical()) if (!ids.includes(kept.id)) ids.push(kept.id);
  return ids.map((id) => {
    const sides = sidesOf(arms, id, pairing), names = sides.map((side) => (side.kept ? nameOf(side.kept) : null));
    return { id, name: names.find(Boolean) ?? id, sides, names, words: sides.map(({ arm, entry }) => (entry ? appliesWords(arm.run, entry) : null)) };
  });
}

// ------------------------------------------------------------ what made the package

/**
 * What made the package, in words, from the reader's answer (ReplayPackage.source: MODELLED_PARTS.md, "The revision a run
 * was made at"): { form, words } for a frozen snapshot by its identity, a checkout with no snapshot, or a producer that ran
 * no Cells engine by its code's name and revision; null where the reader passed the package's words over.
 */
export function sourceWords(source) {
  if (!source) return null;
  if (source.form === "checkout") return { form: "checkout", words: `Made from a checkout, with no frozen snapshot: the engine's source is not named. The package says: ${stopped(source.says.trim())}` };
  if (source.form === "snapshot") return { form: "snapshot", words: `Made from a frozen snapshot of revision ${source.git_revision.slice(0, 12)}, “${source.snapshot_name}”, ${source.clean ? "with no change of its own" : "with changes of its own, named by their digest"}.` };
  if (source.form === "producer") return { form: "producer", words: `Made by ${source.name} at revision ${source.revision}, which ran no Cells engine, ${source.clean ? "with no change of its own" : "with changes of its own"}.${source.says ? ` It says: ${stopped(source.says.trim())}` : ""}` };
  return null;
}

/** The same from a manifest, through the reader's own reading of it (src/spatial/modelled.js): the view itself asks `pkg.source()`. */
export const sourceOf = (manifest) => sourceWords(packageSource(manifest));

/** What the card says beside the run's own words: that they are the run's, and what the run names as its source. */
export const runWords = (made) => `The run's own words, as it wrote them. ${made ? made.words : "The package names what made it in none of the recorder's three forms."}`;

// ------------------------------------------------------------ a turning part of a body model: its state, and the motor at its foot

/** A label of the viewer's own data inside a sentence: its first letter small where it begins a plain word ("Flagellar motor"), as it is where it is a name or initials. */
const inSentence = (label) => (/^[A-Z][a-z]/.test(String(label)) ? String(label).charAt(0).toLowerCase() + String(label).slice(1) : String(label));

/** What each line of a turning part's state is, as its card names it, and the display a quantity placed at its motor takes. */
const STATE_WORDS = Object.freeze({ angle: "Its angle", state: "Its state", motor: "At its motor" });
const DISPLAY_WORDS = Object.freeze({ beads: "drawn as beads", tint: "drawn as a tint", level: "drawn as a level" });

/** What the card says of the values of a turning part's state: whose they are, and how each is read. */
export const STATE_WHOSE = "The run's own values, each read at the time shown, with how it was got from what was saved.";

/**
 * A part a body model's `turning` port binds (a binding's turning part, src/bodies/binding.js: { entity, phase, state }),
 * and what its body's entry places where (`places`, the binding's: Map of track id -> { place, display }, or null under the
 * convention): its state at the time shown, each line the reader's value with how it was got (trackItem's `read`): its
 * angle, by its phase track; its state of categories, by its state track where one is bound; and each quantity placed at
 * `motor` that records this part, with the display it takes there. [{ role, words, kind, id, label, place, read }], in
 * that order; a track the run does not hold is not shown.
 */
export function turningStateOf(run, part, places = null) {
  const out = [];
  const add = (role, id, words) => {
    if (id && run.tracks.get(id)) out.push({ ...trackItem(run, id, { entity: part.entity }), role, words });
  };
  add("angle", part.phase, STATE_WORDS.angle);
  add("state", part.state, STATE_WORDS.state);
  for (const [id, named] of places ?? []) if (named?.place === "motor" && run.tracks.get(id)?.entities?.includes(part.entity)) add("motor", id, `${STATE_WORDS.motor}, ${DISPLAY_WORDS[named.display] ?? `drawn as ${named.display}`}`);
  return out;
}

/** Where the picture draws a motor at a part's foot: only on a body drawn whole and near (the model's own level of detail). */
export const MOTOR_WHERE = "Where its body is drawn whole and near, the picture draws at this part's foot";

/** What the picture draws at a turning part's foot, in the card's words (after MOTOR_WHERE): the viewer's own illustration, from its own file. */
export const motorWords = (machine) => `the viewer's own illustration of ${machine.species.label}'s ${inSentence(machine.label)}, from its own file: every size is the file's and none the run's; what turns turns by this part's recorded phase and by nothing else; the rest stands still.`;

/**
 * What the picture draws at a turning part's foot, from the viewer's own model, in words. `machine` is the model's
 * ({ id, label, called, file, species: { id, label }, taxon, drawn, why }: the machine its species file names at the
 * part's foot), `parts` the file's parts drawn at this part's foot (model.motorParts: { turning, still }, each by the
 * file's own label, or null where the model draws none at this foot). { drawn: true, named, where, words, turning, still }
 * where the motor is drawn; { drawn: false, named, words } with why where it is not (the model's own words, or, where it
 * draws its machine at other bodies' feet and none at this one's, that it draws it only where a body's entry names the
 * organism of its file, or where its species' file names none, that it does); null where the model gives no machine at
 * all. Not one number of the file is said here: its sizes are the file's, and a card's numbers as it ran are the run's
 * alone.
 */
export function motorOf(machine, parts = null) {
  if (!machine?.species) return null;
  const named = machine.label ? `${machine.species.label}'s ${inSentence(machine.label)}` : null, none = (why) => ({ drawn: false, named, words: `No motor is drawn at its foot: ${stopped(inSentence(String(why).trim()))}` });
  if (!machine.drawn) return none(machine.why ?? "the viewer draws none for this body");
  if (!parts) return none(`the viewer draws ${named} only at the feet of the bodies whose entries name the organism of its file`);
  return { drawn: true, named, where: MOTOR_WHERE, words: motorWords(machine), turning: [...(parts.turning ?? [])], still: [...(parts.still ?? [])] };
}

/** The kinds of a Machines catalogue that have a machine file, by their ids (a machine file's id is its kind's): found once for each catalogue. */
const MACHINE_KINDS = new WeakMap();
function machineKinds(catalogue) {
  if (!MACHINE_KINDS.has(catalogue)) MACHINE_KINDS.set(catalogue, new Map((Array.isArray(catalogue.kinds) ? catalogue.kinds : []).filter((kind) => kind?.machine_file && kind.id).map((kind) => [kind.id, kind])));
  return MACHINE_KINDS.get(catalogue);
}

/** The words of the door to the Machines side: whose the machine there is, and that it is not the run's. */
export const doorWords = (machine) => `Open ${machine.species.label}'s ${inSentence(machine.label)} in Machines: the viewer's own illustration, not the run's`;

/**
 * The door from a turning part's card to the viewer's Machines side, or null. Offered where the run's entries name the
 * organism (`machine.taxon`: where the species is the visitor's choice, its machine is no organism's of the run's, and no
 * door to it is offered), and the page's own Machines catalogue (the scene's `catalogue`, schema/MACHINE_CATALOGUE.md) has
 * a kind with a machine file whose id is the machine's (a machine file's id is its kind's), that lists the machine's
 * species among those that have it, and a bench of that species to show it on: { target, entry, words, label }, a visit
 * to the Machines tab on that species' bench with the machine chosen (`target`, its page id; `entry`, the species),
 * labelled as the viewer's own illustration of the organism's machine and not the run's. Nothing of the catalogue is
 * written out here: it is read from the page's scene.
 */
export function machineDoor(catalogue, machine) {
  if (!catalogue || !machine?.id || !machine.species?.id || machine.taxon === null || machine.taxon === undefined) return null;
  const kind = machineKinds(catalogue).get(machine.id), species = machine.species.id;
  if (!kind || !(Array.isArray(kind.species) && kind.species.includes(species))) return null;
  const bench = Boolean(catalogue.benches?.[species]) || (Array.isArray(catalogue.entries) && catalogue.entries.some((entry) => entry?.species === species));
  if (!bench) return null;
  const words = doorWords(machine);
  return { target: machinePageId(kind.id), entry: species, words, label: `${words}. It opens the Machines tab on ${machine.species.label}'s bench; the browser's back returns here.` };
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

/**
 * A press that opens something of the page's own by its id; `visit` keeps the address it leaves for the browser's back,
 * and `entry`, with it, is the entry of the page's switch the visit shows (a species' bench of machines).
 */
const press = (cls, target, words, label, { visit = false, entry = null } = {}) => h("button", { type: "button", class: `link-button ${cls}`, dataset: { target, ...(entry ? { entry } : {}) }, "aria-label": label, onclick: (event) => emit(event.currentTarget, "cells-select", { id: target, ...(visit ? { visit: true, fly: true, ...(entry ? { entry } : {}) } : {}) }) }, words);

/** The pieces an entry names, each with its role: the library's words where it holds it, said to be the library's; else its id. */
function piecesElement(pieces, library) {
  if (!pieces.length) return null;
  return h(
    "section",
    { class: "sp-pieces", "aria-label": "The pieces that compute it" },
    h("h5", {}, "The pieces that compute it, as the run names them"),
    h(
      "ul",
      { class: "sp-pieces-list" },
      pieces.map((piece) =>
        h(
          "li",
          { class: `sp-piece${piece.held ? " is-held" : " is-not-held"}`, dataset: { piece: piece.id, role: piece.role, held: String(piece.held) } },
          h("p", { class: "sp-piece-head" }, h("span", { class: "sp-piece-role" }, `${ROLES[piece.role] ?? piece.role}: `), h("code", { class: "sp-piece-id" }, piece.id)),
          piece.held
            ? h(
                "div",
                { class: "sp-library" },
                h("p", { class: "sp-library-whose", role: "note" }, libraryWords(library)),
                h("p", { class: "sp-library-label" }, `${piece.label} · ${piece.eyebrow}`),
                piece.plain ? h("p", { class: "sp-library-plain" }, piece.plain) : null,
                piece.declares.length ? h("dl", { class: "sp-library-declares" }, piece.declares.map(([name, value]) => [h("dt", {}, name), h("dd", {}, Array.isArray(value) ? (value.length > 3 ? h("details", {}, h("summary", {}, `${value.length} entries`), h("ul", {}, value.map((line) => h("li", {}, line)))) : h("ul", {}, value.map((line) => h("li", {}, line)))) : value)])) : null,
                h("p", { class: "sp-piece-doors" }, press("sp-piece-card", piece.card, "Its card in the Laws library", `The card of ${piece.id} in the Laws library`, { visit: true }), ...piece.places.map((place) => press("sp-piece-map", place.id, `Its place on the Engine map: ${place.label}`, `${place.label}, the place of ${piece.id} on the Engine map`, { visit: true })))
              )
            : h("p", { class: "sp-piece-not-held" }, library ? "This viewer's Laws library does not hold it: it is shown as the run wrote it." : "This viewer has no Laws library: it is shown as the run wrote it.")
        )
      )
    )
  );
}

/** The part's numbers as it ran, as the entry gives them: each label, value, unit and source. */
function numbersElement(numbers) {
  if (!numbers.length) return null;
  return h(
    "section",
    { class: "sp-numbers", "aria-label": "Its numbers as it ran" },
    h("h5", {}, "Its numbers as it ran, as the run gives them"),
    h(
      "dl",
      { class: "sp-numbers-list" },
      numbers.map((item) => [h("dt", {}, item.label), h("dd", { dataset: { parameter: item.id, value: item.text } }, h("span", { class: "sp-number-value" }, `${item.text}${item.unit && item.unit !== "1" ? ` ${item.unit}` : ""}`), h("span", { class: "sp-number-source" }, ` · from: ${item.source}`))])
    )
  );
}

/** The words over the picture of what is read and set: the time its values are read at. */
const timeWords = (time, side) => ({ text: `At ${seconds(time)}${side === "before" ? ", just before the event" : ""}, the time shown:` });

/**
 * The picture of what a component reads and sets: what it reads, each with its value at the time shown, an arrow from
 * each into the component, the component, an arrow from it to each thing it sets, each with its value, and from a track
 * it sets to each next component that reads it. Each value is registered in `live`, so that the card's readout says it
 * again as the playhead moves ({ element, read, arm }); `at` is the run's time and side now, in `arm`.
 */
function readsSetsElement(picture, { entryId, name, runId, from, live, at, arm }) {
  if (!picture) return null;
  // Each value with how it was got (saved, held or between two saved samples, by its track's policy), said again as the playhead moves.
  const value = (item) => {
    const said = item.read(at.time, at.side), element = h("span", { class: "sp-rs-value", dataset: { value: said.value === undefined || said.value === null ? "" : String(said.value) } }, said.text), how = h("span", { class: "sp-rs-how" }, said.title ?? "");
    live.push({ element, how, read: item.read, arm });
    return h("span", { class: "sp-rs-said" }, element, how);
  };
  const arrow = (way, fromId, to) => h("span", { class: "sp-rs-arrow", "aria-hidden": "true", dataset: { arrow: way, from: fromId, to } }, "↓");
  const named = (item) => h("span", { class: "sp-rs-name" }, item.kind === "event" ? `Events of the kind ${item.label}` : item.kind === "field" ? `The field “${item.label}”` : item.label);
  const row = (item, way) => h("li", { dataset: { kind: item.kind, id: item.id, place: item.place === null ? "" : String(item.place) } }, way === "read" ? arrow("read", item.id, entryId) : arrow("set", entryId, item.id), named(item), value(item), item.next?.length ? h("span", { class: "sp-rs-next" }, item.next.map((next) => h("span", { class: "sp-rs-next-one" }, arrow("next", item.id, next.id), "read next by ", press("sp-rs-open", entryCardId(runId, next.id, from), next.name, `${next.name}, which reads ${item.label}`)))) : null);
  const time = h("p", { class: "sp-rs-time" }, timeWords(at.time, at.side).text);
  live.push({ element: time, read: timeWords, arm });
  return h(
    "figure",
    { class: "sp-rs", "aria-label": `What ${name} reads and sets` },
    time,
    picture.reads.length ? [h("p", { class: "sp-rs-head" }, "It reads"), h("ul", { class: "sp-rs-reads", "aria-label": "What it reads" }, picture.reads.map((item) => row(item, "read")))] : null,
    h("p", { class: "sp-rs-component", dataset: { entry: entryId } }, name),
    picture.sets.length ? [h("p", { class: "sp-rs-head" }, "It sets"), h("ul", { class: "sp-rs-sets", "aria-label": "What it sets" }, picture.sets.map((item) => row(item, "set")))] : null,
    h("figcaption", { class: "sp-rs-cause" }, NO_CAUSE)
  );
}

/**
 * One entry as the card draws it: its name (a press opens its own card, where `open` is given), why it applies, its fields
 * (`entry`, the run's words), its pieces, its numbers and what it reads and sets (`stated`, partOf's).
 */
function entryElement(entry, stated, { open = null, library, runId, from, live, at, arm }) {
  const name = stated?.name ?? entry.id;
  return h(
    "section",
    { class: "sp-modelled-entry", dataset: { entry: entry.id } },
    h("h4", {}, open ? h("button", { type: "button", class: "link-button sp-modelled-open", dataset: { target: entryCardId(runId, entry.id, from) }, onclick: open }, name) : name, name !== entry.id ? h("span", { class: "sp-modelled-id" }, ` (${entry.id})`) : null),
    entry.why ? h("p", { class: "sp-modelled-why" }, entry.why) : null,
    fieldsElement(entry.fields),
    stated ? [piecesElement(stated.pieces, library), numbersElement(stated.numbers), readsSetsElement(stated.readsSets, { entryId: entry.id, name, runId, from, live, at, arm })] : null
  );
}

/**
 * A turning part's state at the time shown (turningStateOf's lines), each the run's own value with how it was got, said
 * again as the playhead moves (each registered in `live`, as the picture of what is read and set is).
 */
function turningStateElement(turning, { live, at, arm }) {
  if (!turning.state.length) return null;
  const time = h("p", { class: "sp-ts-time" }, timeWords(at.time, at.side).text);
  live.push({ element: time, read: timeWords, arm });
  const line = (item) => {
    const said = item.read(at.time, at.side), element = h("span", { class: "sp-ts-value", dataset: { value: said.value === undefined || said.value === null ? "" : String(said.value) } }, said.text), how = h("span", { class: "sp-ts-how" }, said.title ?? "");
    live.push({ element, how, read: item.read, arm });
    return [h("dt", {}, `${item.words}: ${item.label}`), h("dd", { dataset: { role: item.role, track: item.id, place: item.place === null ? "" : String(item.place) } }, element, how)];
  };
  return h(
    "section",
    { class: "sp-turning", "aria-label": "Its state at the time shown", dataset: { entity: turning.entity } },
    h("h3", {}, "Its state at the time shown"),
    h("p", { class: "sp-turning-whose" }, STATE_WHOSE),
    time,
    h("dl", { class: "sp-ts-list" }, turning.state.map(line))
  );
}

/**
 * What the picture draws at a turning part's foot (motorOf): the viewer's own illustration, said to be so, with the parts
 * that turn by the part's recorded phase and those that stand, each by its file's own label; or why no motor is drawn there.
 * And the door to the viewer's Machines side (machineDoor), where there is one: a visit, whose way back is the browser's.
 */
function motorElement(motor, door) {
  if (!motor && !door) return null;
  const listOf_ = (labels) => (labels.length ? h("ul", { class: "sp-motor-list" }, labels.map((label) => h("li", {}, label))) : "None");
  return h(
    "section",
    { class: "sp-motor", "aria-label": "What the picture draws at its foot", dataset: { drawn: String(Boolean(motor?.drawn)) } },
    h("h3", {}, "What the picture draws at its foot"),
    motor?.drawn
      ? [
          h("p", { class: "sp-motor-whose", role: "note" }, `${motor.where}: ${motor.words}`),
          h("dl", { class: "sp-motor-parts" }, h("dt", {}, "What turns, by this part's recorded phase"), h("dd", { dataset: { parts: "turning" } }, listOf_(motor.turning)), h("dt", {}, "What stands still"), h("dd", { dataset: { parts: "still" } }, listOf_(motor.still))),
        ]
      : motor
        ? h("p", { class: "sp-motor-none", role: "note" }, motor.words)
        : null,
    door ? h("p", { class: "sp-motor-doors" }, press("sp-motor-door", door.target, door.words, door.label, { visit: true, entry: door.entry })) : null
  );
}

/**
 * A part's lead on its card: its illustration first where it is one, then "How it is modelled", whose words are whose (the
 * run's, and what it names as its source), each entry that applies (each a press away from its own card) with what step
 * 8's fields give of it (`stated`, partOf's, entry by entry), or that the package states nothing; for a part a body
 * model's `turning` port binds (`turning`: { entity, state, motor, door }), its state at the time shown and what the
 * picture draws at its foot; and `more`, elements the caller adds (a body's charts and its neighbours). `live` collects the
 * values that follow the playhead; `at` is the run's time and side now, in `arm`.
 */
export function leadOf(run, partId, modelled, more = [], { stated = [], library = null, made = null, live = [], at, arm = null, turning = null } = {}) {
  const opener = (id) => (event) => emit(event.currentTarget, "cells-select", { id: entryCardId(run.id, id, partId) });
  return h(
    "section",
    { class: "sp-modelled", "aria-label": "How it is modelled" },
    modelled.illustration ? h("p", { class: "sp-modelled-illustration", role: "note" }, modelled.illustration) : null,
    h("h3", {}, "How it is modelled"),
    modelled.none ? null : h("p", { class: "sp-run-whose" }, runWords(made)),
    modelled.none ? h("p", { class: "sp-modelled-none" }, modelled.none) : modelled.entries.map((entry) => entryElement(entry, stated.find((item) => item.id === entry.id) ?? null, { open: opener(entry.id), library, runId: run.id, from: partId, live, at, arm })),
    turning ? [turningStateElement(turning, { live, at, arm }), motorElement(turning.motor, turning.door)] : null,
    ...more
  );
}

/**
 * An entry's own card: in each arm shown, that arm's entry of this id under the arm's name, side by side where two runs
 * are shown, each with its pieces, its numbers and what it reads and sets; an arm with none says so, and nothing of the
 * other's stands in its place.
 */
export function entryLead(sides, { marked, library = null, made = null, live = [], pairedBy = null } = {}) {
  return h(
    "section",
    { class: "sp-modelled sp-modelled-sides", "aria-label": "How it is modelled", dataset: pairedBy ? { paired: pairedBy } : {} },
    h("p", { class: "sp-modelled-marked", role: "status" }, marked),
    h("p", { class: "sp-run-whose" }, `${runWords(made)}${pairedBy ? ` The two runs' entries are set beside each other as the reader pairs them for the comparison “${pairedBy}”: an entry of one id in each.` : ""}`),
    h(
      "div",
      { class: `sp-modelled-columns${sides.length > 1 ? " is-two" : ""}` },
      sides.map((side) =>
        h(
          "div",
          { class: "sp-modelled-side", dataset: { run: side.runId } },
          sides.length > 1 ? h("h4", { class: "sp-modelled-arm" }, side.label) : null,
          side.entry
            ? [h("p", { class: "sp-modelled-name" }, side.entry.name), h("p", { class: "sp-modelled-why" }, `It applies to: ${side.applies}.`), fieldsElement(side.entry.fields), piecesElement(side.entry.pieces, library), numbersElement(side.entry.numbers), readsSetsElement(side.entry.readsSets, { entryId: side.entry.id, name: side.entry.name, runId: side.runId, from: side.from, live, at: side.at, arm: side.arm })]
            : h("p", { class: "sp-modelled-none" }, side.none)
        )
      )
    )
  );
}

export const MODELLED_STYLES = `
.sp-modelled{margin:0 0 10px;display:grid;gap:6px}
.sp-modelled h3{margin:4px 0 0;font-size:13px}
.sp-modelled h4{margin:6px 0 2px;font-size:12px}
.sp-modelled h5{margin:6px 0 2px;font-size:11.5px;font-weight:600;color:var(--muted)}
.sp-modelled-illustration{margin:0;padding:6px 8px;border-left:3px solid var(--line);font-size:12.5px}
.sp-modelled-why,.sp-modelled-none,.sp-modelled-marked,.sp-run-whose,.sp-modelled-id{margin:0;font-size:12px;color:var(--muted)}
.sp-modelled-name{margin:0;font-size:12.5px;font-weight:600}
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
.sp-pieces-list{margin:0;padding:0;list-style:none;display:grid;gap:6px}
.sp-piece{margin:0;padding:5px 8px;border:1px solid var(--line);border-radius:6px;font-size:12px;min-width:0;overflow-wrap:anywhere}
.sp-piece p{margin:0}
.sp-piece-id{font-size:11.5px}
.sp-piece-not-held{color:var(--muted)}
.sp-library{display:grid;gap:3px;margin-top:3px;padding-left:8px;border-left:3px dotted var(--line)}
.sp-library-whose{color:var(--muted);font-size:11.5px}
.sp-library-label{font-weight:600}
.sp-library-declares{display:grid;grid-template-columns:minmax(52px,max-content) minmax(0,1fr);gap:2px 8px;margin:0}
.sp-library-declares dt{color:var(--muted)}
.sp-library-declares dd{margin:0;min-width:0}
.sp-library-declares ul{margin:0;padding-left:14px}
.sp-numbers-list{display:grid;grid-template-columns:minmax(84px,max-content) minmax(0,1fr);gap:2px 10px;margin:0;font-size:12.5px}
.sp-numbers-list dt{color:var(--muted)}
.sp-numbers-list dd{margin:0;overflow-wrap:anywhere}
.sp-number-source{color:var(--muted)}
.sp-rs{margin:4px 0 0;padding:6px 8px;border:1px solid var(--line);border-radius:6px;display:grid;gap:3px;font-size:12px;min-width:0;overflow-wrap:anywhere}
.sp-rs ul{margin:0;padding:0;list-style:none;display:grid;gap:4px}
.sp-rs li{display:grid;grid-template-columns:1.1em minmax(0,1fr);column-gap:4px;align-items:baseline}
.sp-rs li>.sp-rs-name,.sp-rs li>.sp-rs-said,.sp-rs li>.sp-rs-next{grid-column:2}
.sp-rs-name{font-weight:600}
.sp-rs-said{display:flex;flex-wrap:wrap;gap:0 6px}
.sp-rs-value{font-variant-numeric:tabular-nums}
.sp-rs-time,.sp-rs-cause,.sp-rs-how,.sp-rs-head{color:var(--muted);margin:0}
.sp-rs-head{font-size:11px;text-transform:uppercase;letter-spacing:.04em}
.sp-rs-how{font-size:11.5px}
.sp-rs-cause{font-size:11.5px;margin-top:2px}
.sp-rs-component{margin:2px 0 2px 1.1em;padding:3px 8px;border-radius:5px;background:color-mix(in srgb,var(--accent) 14%,transparent);font-weight:600;justify-self:start}
.sp-rs-arrow{color:var(--accent);font-weight:700;text-align:center}
.sp-rs-next{display:grid;gap:2px}
.sp-rs-next-one .sp-rs-arrow{padding-right:4px}
.sp-piece-doors{display:flex;flex-direction:column;align-items:flex-start;gap:2px}
.sp-models{display:grid;gap:4px;margin:6px 0}
.sp-models-head{margin:0;font-size:12px;color:var(--muted)}
.sp-models-list{margin:0;padding-left:16px;font-size:12.5px}
.sp-models-words{color:var(--muted)}
.sp-bench-modelled{border:0;background:none;padding:0 4px;color:var(--accent);font:inherit;font-size:11.5px;text-decoration:underline;cursor:pointer}
.sp-turning,.sp-motor{display:grid;gap:4px;min-width:0;overflow-wrap:anywhere}
.sp-turning-whose,.sp-ts-time,.sp-ts-how{margin:0;font-size:11.5px;color:var(--muted)}
.sp-ts-list,.sp-motor-parts{display:grid;grid-template-columns:minmax(0,1fr);gap:1px;margin:0;font-size:12.5px;line-height:1.4}
.sp-ts-list dt,.sp-motor-parts dt{color:var(--muted)}
.sp-ts-list dd,.sp-motor-parts dd{margin:0 0 5px;padding-left:10px;min-width:0;display:flex;flex-wrap:wrap;align-items:baseline;gap:0 6px;overflow-wrap:anywhere}
.sp-ts-value{font-variant-numeric:tabular-nums;font-weight:600}
.sp-motor-whose,.sp-motor-none{margin:0;padding:6px 8px;border-left:3px solid var(--line);font-size:12.5px}
.sp-motor-list{margin:0;padding-left:16px}
.sp-motor-doors{margin:2px 0 0}
`;

export { entityId };
