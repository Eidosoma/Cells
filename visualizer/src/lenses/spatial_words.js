// The words the spatial replay's view says of what a run recorded (src/lenses/spatial.js), shared by its card
// (spatial_card.js), its inspector (spatial_inspector.js) and its legend (spatial_legend.js): how a number and a time
// are written, what a track holds for each entity, and what a track says at a time, in words. Functions only: nothing
// here holds state, and nothing here draws.

/** How a number is written: up to five significant figures, and as a power of ten where it is very large or very small. */
export const number = (value) => {
  if (!Number.isFinite(value)) return "";
  if (value === 0) return "0";
  const size = Math.abs(value);
  return size >= 1e5 || size < 1e-3 ? value.toExponential(3) : value.toLocaleString("en-US", { maximumSignificantDigits: 5 });
};
export const seconds = (value) => `${number(value)} s`;
/** A sentence ended with a full stop, where it has none. */
export const stopped = (text) => String(text).replace(/\.?$/, ".");
/** How a value was got from what was saved (the reader's status), in words. */
export const STATUS = { saved: "a saved sample", held: "held from the sample before", interpolated: "between two saved samples", loading: "being read" };
/** The three declarations of detail a run makes of itself (specification, section 10.3), and the card's words for each. */
export const DETAIL = [["physical_approximation", "How it is modelled"], ["recording_reduction", "How it was recorded"], ["rendering_representation", "How it is drawn"]];
/** The tone of a mark that turns with a recorded angle: told from both arms' colours and from the grey of an illustration. */
export const MARK = "#c2478f";

/**
 * What a track holds for each entity, read from its own arrays and never from its kind alone: "number" (a phase, a
 * quantity of one number), "vector" (a position, a direction, a quantity of three components), "pose", "curve",
 * "frames" (a curve's material frames), "along" (a quantity on a curve's points), "surface" (a surface's moving
 * vertices), "faces" (a quantity on a surface's faces or vertices), or "other" (what the card gives no one value for).
 */
export function holds(track) {
  const layout = track.layout ?? { value: 1 }, roles = Object.keys(layout);
  if (track.kind === "rigid_pose") return "pose";
  if (track.kind === "curve") return "curve";
  if (track.kind === "material_frames") return "frames";
  if (track.kind === "surface") return "surface";
  if (track.axis === "face" || track.axis === "vertex") return "faces";
  if (track.onPoints || track.declared.association === "material_point") return "along";
  if (!("value" in layout) || roles.length !== 1) return "other";
  return layout.value === 1 ? "number" : layout.value === 3 ? "vector" : "other";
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

/** Whether the card can chart a track: one number, of one entity. */
export const charts = (track) => holds(track) === "number" && track.entities.length === 1;

/**
 * What a track says at a time and on a side of one of its entities (its place in the track's list, or its id), in
 * words: { text, title }, its value with its unit and how it was got, or why there is none. A position, a heading and a
 * pose's place are given as (x, y, z).
 */
export function valueWords(run, track, time, side, entity = 0) {
  const unit = track.unit && track.unit !== "1" ? ` ${track.unit}` : "";
  const triple = (values, suffix = "") => `(${values.map(number).join(", ")})${suffix}`;
  const what = holds(track);
  let sample, text;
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
  else if (what === "surface") {
    // A surface has no one value: the card says how many faces it has in the epoch the time lies in.
    const found = run.surface(track.domain?.id, time, side);
    if (found.status === "loading") return { text: "…", title: "Being read" };
    return found.vertices ? { text: `${found.faceCount} faces`, title: `The faces of its epoch ${found.epoch}, between ${found.vertexCount} vertices: ${STATUS[found.status]}${found.sampleTime !== undefined ? `, saved at ${seconds(found.sampleTime)}` : ""}.` } : { text: "No value", title: found.reason || "" };
  } else if (what === "faces") {
    // A value on each face or at each vertex has no one value: the card says on how many it is given at the time.
    const found = run.onSurface(track.id, time, side), elements = track.axis === "face" ? "faces" : "vertices";
    if (found.status === "loading") return { text: "…", title: "Being read" };
    let given = 0;
    for (let k = 0; k < (found.values ? found.count : 0); k += 1) if (found.valid[k] !== 0) given += 1;
    return found.count !== undefined ? { text: `${given} of ${found.count} ${elements}`, title: `Its value ${track.axis === "face" ? "on each face is in that face's panel" : "at each vertex is in the panel of each face it is a corner of"}; an element with no value at this time is drawn in the look of no value.` } : { text: "No value", title: found.reason || "" };
  }
  else return { text: "A value at each point", title: "Its values at the curve's points are in the curve's own panel." };
  if (sample.status === "unavailable") return { text: "No value", title: sample.reason };
  if (sample.status === "loading") return { text: "…", title: "Being read" };
  return { text, title: `${STATUS[sample.status]}${sample.sampleTime !== undefined ? `, saved at ${seconds(sample.sampleTime)}` : ""}` };
}
