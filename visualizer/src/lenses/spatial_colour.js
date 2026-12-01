// Colour by value in the spatial replay's view (src/lenses/spatial.js): which quantities the runs shown can colour their
// shapes by, the scale each is drawn on, and the legend's words for it (docs/spatial_replay_v2/SPECIFICATION.md,
// section 13.2; schema/QUANTITY_LAYERS.md, rules 1, 2, 4, 5 and 8).
//
//   - A quantity is offered where it is one number for each entity that has a shape drawn, or for each point of a curve
//     that is drawn: a level, a rate, a total since the start, or a category. One of three numbers is named and not
//     offered. Colour is one channel: one quantity holds it at a time.
//   - Its scale is read from the runs shown, both arms together, so that two arms side by side can be compared: the
//     least and the most of every saved sample (src/spatial/range.js). A level is drawn on one hue from the least to the
//     most (the page's own ramp of a magnitude); a quantity whose saved samples are of both signs on two hues about a
//     neutral middle at zero, as far each way as the larger of the two; a category on tones told apart for every kind
//     of sight, each with its word.
//   - A value that is missing or masked at the time shown has no colour of the scale: the shape is drawn in the look of
//     no value (src/lenses/spatial_finish.js). A part the quantity is not recorded for is drawn as faint glass.
//
// The colours were checked with tools/lib/colour_vision.mjs against both page surfaces and against one another, for
// normal sight and the three kinds of colour-vision deficiency (tests/spatial_view.test.mjs).

import { Ramp, parse } from "../replay/ramp.js";
import { TISSUE_COLOURS } from "../ui/tissue_styles.js";
import { BLANK } from "./spatial_finish.js";

/** The page's ramp of a magnitude (--seq-0 to --seq-4), where the page gives none (a check without a page). */
const SEQUENCE = { light: ["#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"], dark: ["#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#b7d3f6"] };
/** Tones of a category, in each theme: five, each apart from the others, from the page and from the look of no value. */
export const CATEGORY = { light: ["#0072b2", "#e69f00", "#c3003c", "#8424e8", "#00c49a"], dark: ["#56b4e9", "#e69f00", "#963cff", "#e10f5a", "#c3e196"] };
/** The two hues about a neutral middle: the viewer's diverging tones (src/ui/tissue_styles.js), strong at the ends. */
export function divergingStops(dark) {
  const c = TISSUE_COLOURS[dark ? "dark" : "light"];
  return [c.below[2], c.below[1], c.below[0], c.between, c.above[0], c.above[1], c.above[2]];
}
export function sequenceStops(palette, dark) {
  const tokens = [palette?.seq0, palette?.seq1, palette?.seq2, palette?.seq3, palette?.seq4];
  return tokens.every((hex) => /^#[0-9a-f]{6}$/i.test(hex ?? "")) ? tokens : SEQUENCE[dark ? "dark" : "light"];
}

const number = (value) => {
  if (!Number.isFinite(value)) return "";
  if (value === 0) return "0";
  const size = Math.abs(value);
  return size >= 1e5 || size < 1e-3 ? value.toExponential(3) : value.toLocaleString("en-US", { maximumSignificantDigits: 5 });
};
const unitOf = (track) => (track.unit && track.unit !== "1" ? track.unit : "");

/**
 * What the runs shown can be coloured by: [{ id, label, unit, kind: "scalar" | "category", along, offered, why }], one
 * for each quantity any arm records, by its track's id. `along` is true for a quantity on a curve's points.
 */
export function colourChoices(runs) {
  const found = new Map();
  for (const run of runs) {
    const drawn = new Set([...run.shapes.values()].map((shape) => shape.entity_id));
    const curves = new Set([...run.shapes.values()].filter((shape) => shape.kind === "tube" || shape.kind === "polyline").map((shape) => shape.curve_track_id));
    for (const track of run.tracks.values()) {
      if (track.kind !== "quantity" || found.has(track.id)) continue;
      const along = Boolean(track.onPoints), scalar = track.layout?.value === 1 && Object.keys(track.layout).length === 1;
      const category = Boolean(track.categories), count = category ? Object.keys(track.categories).length : 0;
      const shown = along ? curves.has(track.curve) : track.entities.some((id) => drawn.has(id));
      const why = !scalar ? "three numbers, not one: not offered" : !shown ? (along ? "its curve is not drawn" : "none of its parts is drawn") : count > CATEGORY.light.length ? `${count} categories: more than the ${CATEGORY.light.length} told apart by colour` : null;
      found.set(track.id, { id: track.id, label: track.label, unit: unitOf(track), kind: category ? "category" : "scalar", along, offered: !why, why });
    }
  }
  return [...found.values()];
}

/**
 * The scale a quantity is drawn on, from the ranges read in each arm ({ low, high, count, codes, note }) and its
 * track's declaration: { kind: "sequential" | "diverging" | "category" | "none", low, high, at(value, out) -> out
 * (sRGB, 0 to 1) or null where the value has no colour, legend }. `dark` and `palette` are the page's.
 */
export function scaleOf(track, ranges, { dark = false, palette = null, arms = [] } = {}) {
  const counted = ranges.filter((range) => range.count > 0);
  const low = Math.min(...counted.map((range) => range.low)), high = Math.max(...counted.map((range) => range.high));
  const unit = unitOf(track), label = track.label;
  const origin = track.declared?.origin ?? {};
  const behind = [origin.kind ? `Its origin: ${origin.kind}` : "", origin.provider_ref ? ` (${origin.provider_ref})` : "", origin.says ? `. ${String(origin.says).replace(/\.$/, "")}.` : origin.kind ? "." : ""].join("");
  // An arm that did not save the quantity, or whose range could not be read, says so (rule 5).
  const lacking = arms.map((arm, k) => (!arm.run.tracks.has(track.id) ? `${arm.label}: this run did not save it.` : ranges[k]?.note ? `${arm.label}: ${ranges[k].note}` : null)).filter(Boolean);
  const many = arms.length > 1 ? `both runs shown` : "the run shown";
  if (!counted.length) return { kind: "none", label, unit, at: () => null, legend: { label, unit, gradient: "transparent", ticks: [], marks: [], said: [`No saved sample of ${many} has a value: every part it covers is drawn in the look of no value.`, ...lacking].join(" ") } };
  const rgb = (stops) => new Ramp(stops);
  if (track.categories) {
    const keys = Object.keys(track.categories), tones = CATEGORY[dark ? "dark" : "light"], parsed = tones.map(parse);
    const at = (value, out) => {
      const k = keys.indexOf(String(value));
      if (k < 0 || k >= tones.length) return null;
      out[0] = parsed[k][0];
      out[1] = parsed[k][1];
      out[2] = parsed[k][2];
      return out;
    };
    const steps = keys.map((key, k) => ({ colour: tones[k], text: track.categories[key] }));
    return { kind: "category", label, unit: "", at, legend: { label, unit: "", steps, said: [`A category: each tone stands for its word, as ${many} store it.`, behind, ...lacking].filter(Boolean).join(" ") } };
  }
  const span = `${number(low)}${unit ? ` ${unit}` : ""} to ${number(high)}${unit ? ` ${unit}` : ""}`;
  if (low < 0 && high > 0) {
    // Of both signs: two hues about a neutral middle at zero, as far each way as the larger end.
    const most = Math.max(-low, high), ramp = rgb(divergingStops(dark));
    const at = (value, out) => ramp.at(0.5 + value / (2 * most), out);
    return {
      kind: "diverging",
      low: -most,
      high: most,
      label,
      unit,
      at,
      legend: { label, unit, gradient: ramp.css(), ticks: [{ at: 0, text: number(-most) }, { at: 0.5, text: "0" }, { at: 1, text: number(most) }], marks: [], said: [`Centred on zero: the saved samples of ${many} run from ${span}, of both signs; each end of the scale is the larger of the two.`, behind, ...lacking].filter(Boolean).join(" ") },
    };
  }
  const ramp = rgb(sequenceStops(palette, dark)), flat = high === low;
  const at = (value, out) => ramp.at(flat ? 0.5 : (value - low) / (high - low), out);
  return {
    kind: "sequential",
    low,
    high,
    label,
    unit,
    at,
    legend: { label, unit, gradient: ramp.css(), ticks: flat ? [{ at: 0.5, text: number(low) }] : [{ at: 0, text: number(low) }, { at: 1, text: number(high) }], marks: [], said: [flat ? `Every saved sample of ${many} is ${number(low)}${unit ? ` ${unit}` : ""}.` : `From the least to the most of every saved sample of ${many}: ${span}.`, behind, ...lacking].filter(Boolean).join(" ") },
  };
}

/** The tones of the look of no value, for the legend's swatch. */
export const blankTones = (dark) => BLANK[dark ? "dark" : "light"];
