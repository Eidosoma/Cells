// How a package is first shown (revision 2.0, step 7; docs/spatial_replay_v2/PRESENTATION.md, the lead's answers 19 to
// 22, and the four additions to an opening of 10 December 2026): the rules a document of hints is held to, as the
// engine's table holds them (src/cells/records/spatial_replay_contract.py: presentation_wrong, opening_wrong, chart_wrong,
// preset_wrong, hinted_time_wrong, presentation_held, series_left, opening_left), one function for each, so that both
// validators and the reader say one verdict of one document. It draws nothing, and runs in Node as in a browser.
//
// A breach of the document's meaning is the note presentation.dropped, and the document is dropped whole (the package
// stays sound): a format or version not the contract's, a field it does not name or of the wrong type, an id used twice,
// both run_ids and comparison_id, a run, a comparison or a preset that is not declared, a camera preset that fails its
// tests, a chart that is not of the one form a hint's chart has (src/charts/request.js, readCharts with a hint asking),
// and a hinted time outside the valid intervals of the run it is held against, or with no such run. What one run cannot
// give (a track, a field or an entity it does not declare; something worked out of what is neither a cumulative quantity
// nor an angle; a series spread over a population; a kind that cannot draw what it is given) is no breach: the reader
// says it for that run (seriesLeft, openingLeft), and the recorder refuses it.

import { armsOf, openingOf } from "./comparisons.js";
import { NAMES, isId, isNumber, isText, memberNumber, memberParts, own, ownValue } from "./contract.js";

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const VERSION = new RegExp(NAMES.patterns.version);
export const HINTS = NAMES.presentation;
const quoted = (value) => (typeof value === "string" ? `'${value}'` : JSON.stringify(value));

/** An entity's id as a hint names it: an id, or a member of a population (<id>:<number>, a number a uint32 holds: NB1 of
 *  the lead's review, 10 December 2026), as the charts read it (is_entity_id). */
export function isEntityId(value) {
  if (isId(value)) return true;
  if (typeof value !== "string" || !value.includes(NAMES.member_mark)) return false;
  const at = value.indexOf(NAMES.member_mark);
  return isId(value.slice(0, at)) && memberNumber(value.slice(at + NAMES.member_mark.length)) !== null;
}

const triple = (value) => Array.isArray(value) && value.length === 3 && value.every(isNumber);
/** The norm of some numbers, their squares added one by one in order (unit_norm). */
const unitNorm = (values) => {
  let total = 0;
  for (const value of values) total += value * value;
  return Math.sqrt(total);
};
/** Whether a camera's position and target are one place: half the one less half the other is nought in every part (one_place). */
export const onePlace = (position, target) => [0, 1, 2].every((k) => 0.5 * target[k] - 0.5 * position[k] === 0);
/** Whether a camera's up lies along its line of sight, either way, within rule 7's bound (along; SHAPES.md). */
export function along(up, position, target) {
  const d = [0, 1, 2].map((k) => 0.5 * target[k] - 0.5 * position[k]);
  const m = Math.max(Math.abs(d[0]), Math.abs(d[1]), Math.abs(d[2]));
  const e = [d[0] / m, d[1] / m, d[2] / m], u = up;
  const c = [u[1] * e[2] - u[2] * e[1], u[2] * e[0] - u[0] * e[2], u[0] * e[1] - u[1] * e[0]];
  return Math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) <= NAMES.unit_norm_bound.json * Math.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
}
/** The first key of an object, in its order, that `keys` does not name; else null. */
const unknownKey = (data, keys) => Object.keys(data).find((key) => !keys.includes(key)) ?? null;

/** What is wrong with one camera preset, in words, or null (preset_wrong). */
export function presetWrong(preset, seen) {
  if (!isObject(preset)) return "is not an object";
  if (!isId(preset.preset_id) || seen.has(preset.preset_id)) return "has no id of its own";
  const extra = unknownKey(preset, HINTS.preset_keys);
  if (extra !== null) return `gives ${quoted(extra)}, which a camera preset has not`;
  if (!(isText(preset.label) && isId(preset.frame_id))) return "needs a label in words and the id of a frame";
  if (!["position", "target", "up"].every((key) => triple(ownValue(preset, key)))) return "needs a position, a target and an up, each of three numbers";
  if (onePlace(preset.position, preset.target)) return `looks from ${JSON.stringify(preset.position)} at ${JSON.stringify(preset.target)}, one place`;
  if (Math.abs(unitNorm(preset.up) - 1) > NAMES.unit_norm_bound.json) return `gives an up ${JSON.stringify(preset.up)} that is not a unit vector (rule 7)`;
  if (along(preset.up, preset.position, preset.target)) return `gives an up ${JSON.stringify(preset.up)} along its line of sight`;
  return null;
}

/** What is wrong with one series of a hint's chart, in words, or null (series_wrong). */
export function seriesWrong(series) {
  if (!isObject(series)) return "is not an object with a track";
  const extra = unknownKey(series, HINTS.series_keys);
  if (extra !== null) return `gives ${quoted(extra)}, which a series has not`;
  const entity = ownValue(series, "entity_id") ?? null, member = ownValue(series, "member_id") ?? null, worked = ownValue(series, "worked") ?? null;
  if (!isId(ownValue(series, "track_id")) || (entity !== null && !isEntityId(entity))) return "does not name a track by its id, and an entity by its id where it names one";
  if (member !== null && !isId(member)) return "names a member that is not an id";
  if (worked !== null && !HINTS.worked.includes(worked)) return `asks for ${quoted(worked)} worked out: one of ${HINTS.worked.join(", ")}, and no other`;
  return null;
}

/** What is wrong with one chart of a hint, in words, or null, in the order readCharts holds a hint's chart (chart_wrong). */
export function chartWrong(chart, seen) {
  if (!isObject(chart)) return "is not a chart: an object with what it charts";
  if ((ownValue(chart, "chart_id") ?? null) === null) return "has no id: a chart of a hint names its own (chart_id)";
  if (!isId(chart.chart_id)) return `has an id that is not one (${quoted(chart.chart_id)})`;
  if (seen.has(chart.chart_id)) return `has the id ${quoted(chart.chart_id)}, which a chart before it has`;
  if (own(chart, "scale")) return "gives a scale: a scale's range is the address's and the visitor's, never a package's";
  const extra = unknownKey(chart, HINTS.chart_keys);
  if (extra !== null) return `gives ${quoted(extra)}, which a chart of a hint has not`;
  const listed = ownValue(chart, "series");
  if (!(Array.isArray(listed) && listed.length)) return "charts nothing: it names at least one track";
  for (const [k, series] of listed.entries()) {
    const said = seriesWrong(series);
    if (said) return `has a series at ${k} that ${said}`;
  }
  for (const key of ["label", "kind"]) if ((ownValue(chart, key) ?? null) !== null && typeof chart[key] !== "string") return `has a ${key} that is not words`;
  if (ownValue(chart, "kind") === "pair" && listed.length !== HINTS.pair_series) return `is a pair of ${listed.length} series: a pair takes exactly two, the first across`;
  return null;
}

/**
 * Whether a field shown first, given as an object, is wrong in the document: keys of field_entry_keys alone, a field's
 * id, and `drawn` where given (null is not given) a list of words (field_entry_wrong). A word is held against the table
 * only by a reader (the default, said) and by the recorder (refused).
 */
export function fieldEntryWrong(entry) {
  const drawn = ownValue(entry, "drawn") ?? null;
  const good = unknownKey(entry, HINTS.field_entry_keys) === null && isId(ownValue(entry, "field_id"));
  return !(good && (drawn === null || (Array.isArray(drawn) && drawn.every(isText))));
}

/**
 * Whether an opening's exchange is wrong in the document: an object of exchange_keys alone, a track's id, and an entity's
 * id or a member's where given (null is not given), O27's form (exchange_wrong).
 */
export function exchangeWrong(exchange) {
  if (!(isObject(exchange) && unknownKey(exchange, HINTS.exchange_keys) === null)) return true;
  const entity = ownValue(exchange, "entity_id") ?? null;
  return !(isId(ownValue(exchange, "track_id")) && (entity === null || isEntityId(entity)));
}

/** An opening's fields shown first, each { field_id, drawn } (drawn null where it gives none), in order (field_entries). */
export function fieldEntries(opening) {
  return (own(opening, "fields") && Array.isArray(opening.fields) ? opening.fields : []).map((entry) => (isObject(entry) ? { field_id: ownValue(entry, "field_id"), drawn: ownValue(entry, "drawn") ?? null } : { field_id: entry, drawn: null }));
}

/**
 * What is wrong with an opening, in words, or null; and what it opens on where it is sound: { comparison_id, arms,
 * run_id }, as opening_wrong works it out. `runs` and `refused` are the entries read on (ReplayPackage.runs and
 * .refused), `presets` the ids of the document's presets.
 */
export function openingWrong(opening, manifest, runs, refused, presets) {
  const no = (words) => ({ wrong: words, opened: null });
  if (!isObject(opening)) return no("the opening is not an object");
  const extra = unknownKey(opening, HINTS.opening_keys);
  if (extra !== null) return no(`the opening gives ${quoted(extra)}, which an opening has not`);
  if (own(opening, "run_ids") && own(opening, "comparison_id")) return no("the opening gives both run_ids and comparison_id");
  let arms, comparisonId = null;
  if (own(opening, "run_ids")) {
    const given = opening.run_ids;
    if (!(Array.isArray(given) && HINTS.opening_runs.includes(given.length) && given.every(isId) && new Set(given).size === given.length)) return no("the opening's run_ids are not one or two run ids, each once");
    const byId = new Map([...runs.map((entry) => [entry.run_id, { entry, picked: false }]), ...refused.map((entry) => [entry.run_id, { entry, picked: true }])]);
    const missing = given.find((id) => !byId.has(id));
    if (missing !== undefined) return no(`the opening names the run ${quoted(missing)}, which the manifest does not`);
    arms = given.map((id) => ({ case_id: byId.get(id).entry.case_id, run_id: byId.get(id).picked ? null : id, refused: byId.get(id).picked }));
  } else if (own(opening, "comparison_id")) {
    comparisonId = opening.comparison_id;
    const stated = Array.isArray(manifest?.comparisons) ? manifest.comparisons : [];
    const found = stated.find((item) => isObject(item) && item.comparison_id === comparisonId);
    if (!isId(comparisonId) || found === undefined) return no(`the opening names the comparison ${quoted(comparisonId)}, which the manifest does not`);
    arms = armsOf(found, runs, refused) ?? [];
  } else arms = openingOf(manifest, runs, refused).arms;
  if (own(opening, "time_s") && !isNumber(opening.time_s)) return no("the opening's time_s is not a finite number");
  if (own(opening, "side") && !HINTS.sides.includes(opening.side)) return no(`the opening's side is ${quoted(opening.side)}, not one of ${HINTS.sides.join(", ")}`);
  if (own(opening, "camera_preset_id") && !(typeof opening.camera_preset_id === "string" && presets.has(opening.camera_preset_id))) return no(`the opening names the preset ${quoted(opening.camera_preset_id)}, which the document does not`);
  if (own(opening, "centre_on") && !isEntityId(opening.centre_on)) return no("the opening's centre_on is not an entity's id");
  if (own(opening, "colour_by")) {
    const given = opening.colour_by, ways = Object.keys(HINTS.colour_keys).filter((key) => isObject(given) && own(given, key));
    if (!(ways.length === 1 && unknownKey(given, HINTS.colour_keys[ways[0]]) === null && Object.values(given).every(isId))) return no("the opening's colour_by is not {track_id} (with member_id) or {field_id}, of ids");
  }
  if (own(opening, "fields")) {
    const given = opening.fields, listed = Array.isArray(given) && given.every((entry) => isId(entry) || isObject(entry));
    for (const [k, entry] of (listed ? given : []).entries()) if (isObject(entry) && fieldEntryWrong(entry)) return no(`the opening's field at ${k} is not {field_id, drawn}: a field's id, and drawn a list of words`);
    const ids = listed ? fieldEntries({ fields: given }).map((entry) => entry.field_id) : [];
    if (!(listed && new Set(ids).size === ids.length)) return no("the opening's fields are not a list of field ids, each once");
  }
  if (own(opening, "exchange") && exchangeWrong(opening.exchange)) return no("the opening's exchange is not {track_id}, with an entity_id where given, of ids");
  for (const key of ["trails_of", "select"]) if (own(opening, key) && !isEntityId(opening[key])) return no(`the opening's ${key} is not an entity's id`);
  const held = arms.slice(0, 2).find((arm) => arm.run_id !== null)?.run_id ?? null;
  return { wrong: null, opened: { comparison_id: comparisonId, arms, run_id: held } };
}

/**
 * What is wrong in the meaning of a presentation document, held against the manifest and the entries read on: { wrong,
 * opened }, `wrong` the words of its first breach (format, version, the fields it names, says, the camera presets, the
 * opening, the charts) or null, `opened` what its opening opens on where it is sound (presentation_wrong).
 */
export function presentationWrong(document, manifest, runs, refused) {
  const no = (words) => ({ wrong: words, opened: null });
  if (!isObject(document)) return no("it is not a JSON object");
  if (document.format !== HINTS.format) return no(`it gives the format ${quoted(document.format ?? null)}, not ${HINTS.format}`);
  if (!(typeof document.schema_version === "string" && VERSION.test(document.schema_version))) return no(`it gives the schema version ${quoted(document.schema_version ?? null)}: a reader of revision 2.0 reads 3.x.y`);
  const extra = unknownKey(document, HINTS.keys);
  if (extra !== null) return no(`it gives ${quoted(extra)}, which the document has not`);
  if (own(document, "says") && !isText(document.says)) return no("its says is not words");
  const presets = own(document, "camera_presets") ? document.camera_presets : [];
  if (!Array.isArray(presets)) return no("its camera_presets are not a list");
  const seen = new Set();
  for (const [k, preset] of presets.entries()) {
    const said = presetWrong(preset, seen);
    if (said) return no(`the camera preset at ${k} ${said}`);
    seen.add(preset.preset_id);
  }
  const found = openingWrong(own(document, "opening") ? document.opening : {}, manifest, runs, refused, seen);
  if (found.wrong) return found;
  const charts = own(document, "charts") ? document.charts : [];
  if (!Array.isArray(charts)) return no("its charts are not a list");
  const named = new Set();
  for (const [k, chart] of charts.entries()) {
    const said = chartWrong(chart, named);
    if (said) return no(`the chart at ${k} ${said}`);
    named.add(chart.chart_id);
  }
  return found;
}

/**
 * Whether a hinted time lies outside every valid interval of the run's view, in words (on the side `at` in [start_s,
 * end_s], on the side `before` in (start_s, end_s], as RunView.alive holds a time); null where it lies in one, and where
 * the view's valid intervals cannot be read: judged from the view alone (hinted_time_wrong).
 */
export function hintedTimeWrong(view, time, side, runId) {
  const spans = isObject(view) && isObject(view.completion) ? view.completion.valid_intervals : null;
  if (!(Array.isArray(spans) && spans.every((span) => isObject(span) && isNumber(span.start_s) && isNumber(span.end_s)))) return null;
  if (spans.some((span) => (side === "before" ? span.start_s < time && time <= span.end_s : span.start_s <= time && time <= span.end_s))) return null;
  return `its time ${time} on the side ${side} lies in no valid interval of the run ${quoted(runId)}`;
}

/**
 * The whole verdict on a presentation document's meaning: its words where it is dropped, else null (presentation_held).
 * `viewOf(runId)` gives a run's view as read, or null; it is asked for the one run a hinted time is held against.
 */
export async function presentationHeld(document, manifest, runs, refused, viewOf) {
  const { wrong, opened } = presentationWrong(document, manifest, runs, refused);
  if (wrong) return wrong;
  const opening = own(document, "opening") ? document.opening : {};
  if (!own(opening, "time_s")) return null;
  if (opened.run_id === null) return "its opening gives a time and shows no run that is not refused to hold it against";
  return hintedTimeWrong(await viewOf(opened.run_id), opening.time_s, own(opening, "side") ? opening.side : "at", opened.run_id);
}

/** The objects of a view's list `key` by their `field`, the first of each id (listed). */
function listed(view, key, field) {
  const out = new Map();
  for (const item of isObject(view) && Array.isArray(view[key]) ? view[key] : []) if (isObject(item) && typeof item[field] === "string" && !out.has(item[field])) out.set(item[field], item);
  return out;
}

/** Whether a run's view declares an entity: one of its entities, or a member, by its form, of a population it declares (view_declares). */
export function viewDeclares(view, entityId) {
  if (listed(view, "entities", "id").has(entityId)) return true;
  const parts = memberParts(entityId);
  return Boolean(parts) && ownValue(listed(view, "domains", "domain_id").get(parts[0]), "kind") === "population" && memberNumber(parts[1]) !== null;
}

/**
 * The ways a run's field can be drawn, in the table's order, or null where the run gives no such field (field_ways): a
 * slice and a level surface of every field, and a volume of one with an epoch on a grid of more than one value along each
 * axis (the view's volumeOffered: a rule is never drawn as a volume).
 */
export function fieldWays(view, fieldId) {
  const field = listed(view, "fields", "field_id").get(fieldId);
  if (field === undefined) return null;
  const epochs = Array.isArray(field.epochs) ? field.epochs : [];
  const shapes = epochs.filter(isObject).map((epoch) => epoch.grid).filter((grid) => isObject(grid) && Array.isArray(grid.shape)).map((grid) => grid.shape);
  const deep = shapes.some((shape) => shape.length > 0 && shape.every((n) => isNumber(n) && n > 1));
  return HINTS.drawn.filter((way) => way !== "volume" || deep);
}

/**
 * What one run cannot give of a field shown first in the ways it names: { ways, says } (the ways of the table the run's
 * field cannot take, which fall back to the viewer's default), or null where it can take them all, where the run gives no
 * such field (openingLeft says that) or where the entry names no way (drawn_left).
 */
export function drawnLeft(entry, view) {
  const ways = fieldWays(view, entry.field_id), drawn = Array.isArray(entry.drawn) ? entry.drawn : [];
  const cannot = HINTS.drawn.filter((way) => drawn.includes(way) && ways !== null && !ways.includes(way));
  if (!cannot.length) return null;
  return { ways: cannot, says: `the field ${quoted(entry.field_id)} cannot be drawn as ${cannot.join(" or ")} in the run: it is drawn as the viewer's default` };
}

/**
 * What one run cannot give of an opening's exchange, in words, or null (exchange_left): a track it does not record, a
 * track that is not an exchange, and an entity or a member that is not one of the exchange's bodies.
 */
export function exchangeLeft(exchange, view) {
  const name = exchange.track_id, entity = ownValue(exchange, "entity_id") ?? null, track = listed(view, "tracks", "track_id").get(name);
  if (track === undefined) return `the run records no track ${quoted(name)} to show what moved`;
  if (track.kind !== "exchange") return `the track ${quoted(name)} is not an exchange`;
  if (entity === null) return null;
  const bodies = Array.isArray(track.entity_ids) ? track.entity_ids : [], parts = memberParts(entity);
  if (bodies.includes(entity) || (parts && parts[0] === ownValue(track, "population_id") && memberNumber(parts[1]) !== null)) return null;
  return `the exchange ${quoted(name)} records nothing of ${quoted(entity)}`;
}

/** Whether a declaration states that it is an illustration (origin.kind illustrative). */
const illustrative = (item) => isObject(item) && isObject(item.origin) && item.origin.kind === "illustrative";
/** The frame a track's places are in, as the reader reads it (track_frame); null where it names none. */
function trackFrame(track) {
  const quantity = isObject(track.quantity) ? track.quantity : {};
  let frame = track.frame_id || quantity.basis_frame_id || null;
  if (frame === null && track.kind === "rigid_pose" && own(track, "population_id")) frame = track.parent_frame_id ?? null;
  return frame;
}

/**
 * Whether a run records a place in the world of an entity or a member for its trail, as the view's trails find one
 * (spatial_path.js, sourceOf; places.js, placeSource), judged from the view alone (has_place).
 */
export function hasPlace(view, entityId) {
  const tracks = [...listed(view, "tracks", "track_id").values()], frames = listed(view, "frames", "frame_id"), parts = memberParts(entityId);
  if (parts && ownValue(listed(view, "domains", "domain_id").get(parts[0]), "kind") === "population") {
    if (memberNumber(parts[1]) === null) return false;
    for (const track of tracks) {
      const ids = track.entity_ids, framed = track.frame_ids;
      if (!(track.kind === "rigid_pose" && !own(track, "population_id") && Array.isArray(framed) && Array.isArray(ids) && ids.includes(entityId))) continue;
      const k = ids.indexOf(entityId), frame = k < framed.length ? frames.get(framed[k]) : undefined;
      if (frame && frame.parent_frame_id === "world" && !(illustrative(frame) || illustrative(track))) return true;
    }
    const mine = tracks.filter((track) => track.population_id === parts[0]);
    const found = mine.find((track) => track.kind === "position") ?? mine.find((track) => track.kind === "rigid_pose");
    return Boolean(found) && !illustrative(found) && [null, "world"].includes(trackFrame(found));
  }
  const entity = listed(view, "entities", "id").get(entityId);
  if (entity === undefined) return false;
  for (const track of tracks) {
    const ids = Array.isArray(track.entity_ids) ? track.entity_ids : [];
    if (track.kind === "position" && !own(track, "population_id") && ids.includes(entityId)) return !illustrative(track) && [null, "world"].includes(trackFrame(track));
  }
  const frame = frames.get(entity.frame_id), pose = frame ? listed(view, "tracks", "track_id").get(frame.pose_track_id) : undefined;
  if (!(frame && pose && pose.kind === "rigid_pose")) return false;
  return frame.parent_frame_id === "world" && !(illustrative(frame) || illustrative(pose));
}

/** What one run cannot give of the trails an opening names, in words, or null (trails_left). */
export function trailsLeft(entityId, view) {
  if (!viewDeclares(view, entityId)) return `the run declares no entity ${quoted(entityId)} to draw the trails of`;
  if (!hasPlace(view, entityId)) return `the run records no place of ${quoted(entityId)} in the world for a trail`;
  return null;
}

/** What one run cannot give of the part an opening opens the card of, in words, or null: one it does not declare (select_left). */
export function selectLeft(entityId, view) {
  return viewDeclares(view, entityId) ? null : `the run declares no entity ${quoted(entityId)} to open the card of`;
}

/** What one run cannot give of the four additions to an opening, in words, in their order (added_left). */
export function addedLeft(opening, view) {
  const said = fieldEntries(opening).map((entry) => drawnLeft(entry, view)?.says ?? null);
  if (own(opening, "exchange")) said.push(exchangeLeft(opening.exchange, view));
  if (own(opening, "trails_of")) said.push(trailsLeft(opening.trails_of, view));
  if (own(opening, "select")) said.push(selectLeft(opening.select, view));
  return said.filter((words) => words !== null);
}

/** Whether a track is kept at its saved samples only: any of its entries says so for its values (kept_at_samples). */
const keptAtSamples = (track) => (Array.isArray(track.segments) ? track.segments : []).some((entry) => isObject(entry) && isObject(entry.interpolation) && entry.interpolation.value === "sample_only");

/** What one run cannot give of one series of a hint's chart, in words, or null (series_left). */
export function seriesLeft(series, view, kind) {
  const name = series.track_id, track = listed(view, "tracks", "track_id").get(name);
  if (track === undefined) return `the run records no track ${quoted(name)}`;
  const quantity = isObject(track.quantity) ? track.quantity : {}, kindOf = track.kind;
  const onEntities = (own(quantity, "association") ? quantity.association : "entity") === "entity" && !own(quantity, "components");
  if (!(kindOf === "phase" || (kindOf === "quantity" && onEntities))) return `the track ${quoted(name)} is not one number for each part, and is not charted`;
  const members = kindOf === "quantity" ? ownValue(quantity, "members") : undefined, member = ownValue(series, "member_id") ?? null;
  if (Array.isArray(members)) {
    const ids = members.filter(isObject).map((item) => item.member_id);
    if (member === null) return `the track ${quoted(name)} lists members, and a series names one of them`;
    if (!ids.includes(member)) return `the track ${quoted(name)} lists no member ${quoted(member)}`;
  } else if (member !== null) return `the track ${quoted(name)} lists no members, and the series names one`;
  const population = ownValue(track, "population_id") ?? null, entity = ownValue(series, "entity_id") ?? null;
  const parts = entity !== null ? memberParts(entity) : null;
  if (population !== null && entity === null) return `the track ${quoted(name)} is of the population ${quoted(population)}: a series names one member`;
  if (population !== null && !(parts && parts[0] === population && memberNumber(parts[1]) !== null)) return `the track ${quoted(name)} is of the population ${quoted(population)}, and ${quoted(entity)} is none of its members`;
  const partsOf = Array.isArray(track.entity_ids) ? track.entity_ids : [];
  if (population === null && entity !== null && !partsOf.includes(entity)) return `the track ${quoted(name)} records no part ${quoted(entity)}`;
  let category = kindOf === "quantity" && quantity.role === "categorical";
  const worked = ownValue(series, "worked") ?? null;
  if (worked !== null) {
    const works = kindOf === "phase" ? HINTS.worked : quantity.role === "cumulative" ? ["rate"] : [];
    if (!works.includes(worked)) return `${worked} is worked out of ${worked === "rate" ? "a cumulative quantity or an unwrapped angle" : "an unwrapped angle alone"}, and ${quoted(name)} is not one`;
    if (keptAtSamples(track)) return `the track ${quoted(name)} is kept at its saved samples only, and nothing is worked out of it`;
    category = false;
  }
  if ((kind === "line" || kind === "pair") && category) return `a ${kind} draws no category, and ${quoted(name)} is one`;
  if (kind === "strip" && !category) return `a strip draws a category, and ${quoted(name)} is a number`;
  if (kind === "pair" && population === null && entity === null && partsOf.length !== 1) return `a pair takes one part of a track, and ${quoted(name)} records ${partsOf.length}`;
  return null;
}

/** What one run cannot give of an opening, in words (opening_left). */
export function openingLeft(document, view) {
  const opening = own(document, "opening") ? document.opening : {}, said = [];
  const colour = own(opening, "colour_by") ? opening.colour_by : {};
  if (own(colour, "track_id")) {
    const track = listed(view, "tracks", "track_id").get(colour.track_id);
    const quantity = isObject(track) && isObject(track.quantity) ? track.quantity : {};
    const members = (Array.isArray(quantity.members) ? quantity.members : []).filter(isObject).map((item) => item.member_id);
    if (track === undefined) said.push(`the run records no track ${quoted(colour.track_id)} to colour by`);
    else if (own(colour, "member_id") && !members.includes(colour.member_id)) said.push(`the track ${quoted(colour.track_id)} lists no member ${quoted(colour.member_id)}`);
  }
  const fields = listed(view, "fields", "field_id");
  for (const fieldId of [...(own(colour, "field_id") ? [colour.field_id] : []), ...fieldEntries(opening).map((entry) => entry.field_id)]) if (!fields.has(fieldId)) said.push(`the run gives no field ${quoted(fieldId)}`);
  if (own(opening, "centre_on") && !viewDeclares(view, opening.centre_on)) said.push(`the run declares no entity ${quoted(opening.centre_on)} to keep in the middle`);
  const preset = (own(document, "camera_presets") ? document.camera_presets : []).find((item) => item.preset_id === ownValue(opening, "camera_preset_id"));
  if (preset && preset.frame_id !== "world" && !listed(view, "frames", "frame_id").has(preset.frame_id)) said.push(`the run declares no frame ${quoted(preset.frame_id)} for the preset ${quoted(preset.preset_id)}`);
  return [...said, ...addedLeft(opening, view)];
}
