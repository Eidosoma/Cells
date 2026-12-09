// The words the spatial replay's view says of what a run recorded (src/lenses/spatial.js), shared by its card
// (spatial_card.js), its inspector (spatial_inspector.js) and its legend (spatial_legend.js): how a number and a time
// are written, what a track holds for each entity, and what a track says at a time, in words. Functions only: nothing
// here holds state, and nothing here draws.

import { numberOf, rowOf } from "./spatial_population.js";

/** The one formatter of five significant figures, made once: `toLocaleString` with options makes one at every call. */
const FIVE = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 5 });
/** How a number is written: up to five significant figures, and as a power of ten where it is very large or very small. */
export const number = (value) => {
  if (!Number.isFinite(value)) return "";
  if (value === 0) return "0";
  const size = Math.abs(value);
  return size >= 1e5 || size < 1e-3 ? value.toExponential(3) : FIVE.format(value);
};
export const seconds = (value) => `${number(value)} s`;
/** A sentence ended with a full stop, where it has none. */
export const stopped = (text) => String(text).replace(/\.?$/, ".");
/** How a value was got from what was saved (the reader's status), in words. */
export const STATUS = { saved: "a saved sample", held: "held from the sample before", interpolated: "between two saved samples", loading: "being read" };
/** The three declarations of detail a run makes of itself (specification, section 10.3), and the card's words for each. */
export const DETAIL = [["physical_approximation", "How it is modelled"], ["recording_reduction", "How it was recorded"], ["rendering_representation", "How it is drawn"]];
/**
 * Where a quantity's values come from, by its origin (specification, section 10.2), in words that follow the origin's own
 * word wherever the view says it ("· prescribed"): one table, so that an origin is said the same everywhere.
 */
export const ORIGIN_WORDS = Object.freeze({
  simulated: "the model worked it out",
  reconstructed: "worked out from the run's saved state by a stated mapping",
  prescribed: "the run's setup holds it at this value",
  empirical: "an empirical part of the model gives it",
  observed: "measured outside the run",
  illustrative: "drawn for context, with no state of the model behind it",
});

/** One quantity's origin in a sentence: its meaning in the run's own words, its origin's word, and what that means. */
export const originWords = (track) => {
  const kind = track.declared.origin.kind;
  return stopped(`${track.declared.quantity?.meaning ?? track.label}: ${kind}${ORIGIN_WORDS[kind] ? `, ${ORIGIN_WORDS[kind]}` : ""}`);
};

/** The tone of a mark that turns with a recorded angle: told from both arms' colours and from the grey of an illustration. */
export const MARK = "#c2478f";

/**
 * What a track holds for each entity, read from its own arrays and never from its kind alone: "number" (a phase, a
 * quantity of one number), "members" (a quantity of one number for each of its members, quantity_members@1), "vector" (a
 * position, a direction, a quantity of three components), "pose", "curve", "frames" (a curve's material frames), "along"
 * (a quantity on a curve's points), "surface" (a surface's moving vertices), "faces" (a quantity on a surface's faces or
 * vertices), or "other" (what the card gives no one value for).
 */
export function holds(track) {
  const layout = track.layout ?? { value: 1 }, roles = Object.keys(layout);
  if (track.kind === "rigid_pose") return "pose";
  if (track.kind === "curve") return "curve";
  if (track.kind === "material_frames") return "frames";
  if (track.kind === "surface") return "surface";
  if (track.axis === "face" || track.axis === "vertex") return "faces";
  if (track.onPoints || track.declared.association === "material_point") return "along";
  if (track.members) return "members"; // whatever its number of members: three members are no vector
  if (!("value" in layout) || roles.length !== 1) return "other";
  return layout.value === 1 ? "number" : layout.value === 3 ? "vector" : "other";
}

/** A list of members longer than this is cut on the card and in a panel to its first MEMBERS_SHOWN, with a way to see it all. */
export const MEMBERS_LONG = 5;
export const MEMBERS_SHOWN = 4;

/**
 * One element's members in words, from a typed row: `values` from `at`, one number for each member in the track's
 * order; the member chosen (its id, or null) first, then the rest in the track's order. { text, cut, lines }: `text`
 * names the first MEMBERS_SHOWN where there are more than MEMBERS_LONG, and says how many more; `lines()` gives every
 * member's words, one for each, for the way to see them all. Only the members named are read.
 */
export function memberWords(track, values, at, chosen = null) {
  const members = track.members, unit = track.unit && track.unit !== "1" ? ` ${track.unit}` : "", first = Math.max(0, members.findIndex((member) => member.member_id === chosen));
  const nth = (n) => (n === 0 ? first : n <= first ? n - 1 : n); // the n-th member said: the chosen one, then the others in order
  const said = (n) => `${members[nth(n)].label}: ${number(values[at + nth(n)])}${unit}`;
  const cut = members.length > MEMBERS_LONG, shown = cut ? MEMBERS_SHOWN : members.length, words = [];
  for (let n = 0; n < shown; n += 1) words.push(said(n));
  return { text: `${words.join(" · ")}${cut ? ` · and ${members.length - shown} more` : ""}`, cut, lines: () => Array.from(members, (_, n) => said(n)) };
}

/**
 * What a positive value of a junction's quantity means, by how it is `directed` (junctions@1), in words: for a flow
 * (from_to), from its first end to its second; for a difference, which end's value less which. `first` and `second` are
 * the two ends' names; null for a quantity with no direction.
 */
export function positiveWords(directed, first, second) {
  if (directed === "from_to") return `From ${first} to ${second}`;
  if (directed === "to_minus_from") return `${second}'s value less ${first}'s`;
  if (directed === "from_minus_to") return `${first}'s value less ${second}'s`;
  return null;
}

/** An event's name in words: its label, or its kind where it has none. */
export const eventName = (event) => event.label || event.kind;

/** An offset in seconds with its sign: "+0.25 s", "-1 s", "0 s". */
const signed = (value) => `${value > 0 ? "+" : ""}${seconds(value)}`;

/**
 * What the card says of runs lined up at an event (src/spatial/lineup.js): the offset of each run in
 * seconds, and its basis, in words; null where the runs are shown at equal time from each run's own start.
 */
export function lineupWords(lining, arms) {
  const choice = lining.choice;
  if (!choice || arms.length < 2) return null;
  const names = choice.events.map(eventName), same = names.every((item) => item === names[0]), offsets = lining.offsets;
  const name = same ? `“${names[0]}”` : names.map((item, k) => `“${item}” in ${arms[k].label}`).join(" and ");
  const each = arms.map((arm, k) => (k === 0 ? `${arm.label} is read at the playhead's own time (offset 0 s)` : `${arm.label} ${offsets[k] === 0 ? "at the same time" : `${seconds(Math.abs(offsets[k]))} ${offsets[k] > 0 ? "later" : "earlier"}`} (offset ${signed(offsets[k])})`));
  const own = arms.map((arm, k) => `${arm.label}'s at ${seconds(choice.events[k].time)}`);
  return `Lined up at ${name}: ${each.join(", ")}, so that each run's ${same ? name : "event"} falls at one time of the playhead (${own.join(", ")} of its own run). Nothing is stretched: a second of the playhead is a second of each run, and a run with no state at its own time shows none.`;
}

/** What the legend says of runs lined up at an event, short: each later run's offset; null at equal time. The card says the rest. */
export function lineupNote(lining, arms) {
  const choice = lining.choice;
  if (!choice || arms.length < 2) return null;
  const names = choice.events.map(eventName), offsets = lining.offsets;
  const name = names.every((item) => item === names[0]) ? `“${names[0]}”` : names.map((item, k) => `“${item}” in ${arms[k].label}`).join(" and ");
  const each = arms.slice(1).map((arm, n) => `${arm.label} is read ${offsets[n + 1] === 0 ? "at the same time" : `${seconds(Math.abs(offsets[n + 1]))} ${offsets[n + 1] > 0 ? "later" : "earlier"}`} (offset ${signed(offsets[n + 1])})`);
  return `Lined up at ${name}: ${each.join(", ")}. Nothing is stretched.`;
}

/**
 * Whether the card can chart a track: one number (of one of its members, where it lists members), of one entity. A
 * population's track lists no entities: a member of it is charted where the member is named (spatial_card.js).
 */
export const charts = (track) => (holds(track) === "number" || holds(track) === "members") && track.entities?.length === 1;

/**
 * What a track says at a time and on a side of one of its entities (its place in the track's list, or its id), in
 * words: { text, title }, its value with its unit and how it was got, or why there is none. A position, a heading and a
 * pose's place are given as (x, y, z). A quantity's members are said by their labels, `chosen` (a member's id) first,
 * and a long list is cut (memberWords): then `lines()` gives them all.
 */
export function valueWords(run, track, time, side, entity = 0, chosen = null) {
  const unit = track.unit && track.unit !== "1" ? ` ${track.unit}` : "";
  const triple = (values, suffix = "") => `(${values.map(number).join(", ")})${suffix}`;
  const what = holds(track);
  let sample, text;
  if (what === "members") {
    // Every entity's members at once, typed (RunView.entitiesAt), and this one's read from its place: only those said.
    // A member of a population is at its row of the table of the time's epoch, which the answer's numbers give.
    const found = run.entitiesAt(track.id, time, side), k = typeof entity === "number" ? entity : track.population ? (found.numbers ? rowOf(found.numbers, numberOf(entity)) : -1) : track.entities.indexOf(entity);
    if (found.status === "loading") return { text: "…", title: "Being read" };
    if (!found.values || k < 0 || found.valid[k] === 0) return { text: "No value", title: found.reason ?? "It has no value at this time." };
    const words = memberWords(track, found.values, k * found.width, chosen);
    return { text: words.text, title: `${STATUS[found.status]}${found.sampleTime !== undefined ? `, saved at ${seconds(found.sampleTime)}` : ""}`, cut: words.cut, lines: words.lines };
  }
  if (what === "pose") {
    sample = run.pose(track.id, time, side, { entity });
    text = sample.position ? triple(sample.position, ` ${run.view.coordinates.length_unit}`) : null;
  } else if (what === "vector") {
    sample = run.vector(track.id, time, side, { entity });
    text = sample.value ? triple(sample.value, track.kind === "position" ? ` ${run.view.coordinates.length_unit}` : track.kind === "direction" ? "" : unit) : null;
  } else if (what === "number") {
    sample = run.sample(track.id, time, side, { entity });
    // A category is said by its word, never as a number.
    text = sample.value === undefined ? null : track.declared.quantity?.role === "categorical" ? (sample.label ?? track.declared.quantity.categories?.[String(sample.value)] ?? `Category ${sample.value}`) : `${number(sample.value)}${unit}`;
  } else if (what === "curve") {
    // A curve has no one value: the card says how many points it has in the epoch the time lies in.
    const found = run.curve(track.id, time, side);
    if (found.status === "loading") return { text: "…", title: "Being read" };
    const given = (found.valid ?? []).filter(Boolean).length;
    return found.ids ? { text: `${given} of ${found.ids.length} points`, title: `The points of its epoch ${found.epoch}; a point that is missing at this time is not drawn.` } : { text: "No value", title: found.reason || "" };
  } else if (what === "frames") return { text: "A frame at each point", title: "How the curve's material is turned at each point, drawn as a tick on its tube." };
  else if (what === "surface" || what === "faces") {
    // A surface, and a value on its faces or at its vertices, have no one value: the card says how many faces or
    // vertices the epoch the time lies in has, from the epoch's own counts, at once, at every drawn frame. Each value
    // is in its face's panel; one missing at the time is drawn in the look of no value.
    const epoch = run.epoch(track.domain?.id, time, side);
    if (!epoch) return { text: "No value", title: "The surface has no epoch at this time." };
    if (what === "surface") return { text: `${epoch.face_count} faces`, title: `The faces of its epoch ${epoch.epoch_id}, between ${epoch.vertex_count} vertices.` };
    return track.axis === "face" ? { text: `On ${epoch.face_count} faces`, title: `On each face of its epoch ${epoch.epoch_id}: each face's value is in its panel; a face with none at this time is drawn in the look of no value.` } : { text: `At ${epoch.vertex_count} vertices`, title: `At each vertex of its epoch ${epoch.epoch_id}: each corner's value is in its face's panel; a face with a corner that has none at this time is drawn in the look of no value.` };
  }
  else return { text: "A value at each point", title: "Its values at the curve's points are in the curve's own panel." };
  if (sample.status === "unavailable") return { text: "No value", title: sample.reason };
  if (sample.status === "loading") return { text: "…", title: "Being read" };
  return { text, title: `${STATUS[sample.status]}${sample.sampleTime !== undefined ? `, saved at ${seconds(sample.sampleTime)}` : ""}` };
}
