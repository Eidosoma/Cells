// Colour by value in the spatial replay's view (src/lenses/spatial.js): which quantities the runs shown can colour their
// shapes by, the scale each is drawn on, and the legend's words for it (docs/spatial_replay_v2/SPECIFICATION.md,
// section 13.2; schema/QUANTITY_LAYERS.md, rules 1, 2, 4, 5 and 8).
//
//   - A quantity is offered where it is one number for each entity that has a shape drawn (a cell of a sheet among
//     them), or for each point of a curve, or each face or vertex of a surface, that is drawn: a level, a rate, a total
//     since the start, or a category. One of three numbers is named and not offered. Colour is one channel: one
//     quantity holds it at a time.
//   - Its scale is read from the runs shown, both arms together, so that two arms side by side can be compared: the
//     least and the most of every saved sample (src/spatial/range.js), a quantity of one number's from the index, one
//     member's from the arrays, and past a limit of bytes its quantity's from the index, which the legend says. A
//     range has ends where a value was found (hasEnds). A level is drawn on one hue from the least to the
//     most (the page's own ramp of a magnitude); a quantity whose saved samples are of both signs on two hues about a
//     neutral middle at zero, as far each way as the larger of the two; a category on tones told apart for every kind
//     of sight, each with its word.
//   - A value that is missing or masked at the time shown has no colour of the scale: the shape is drawn in the look of
//     no value (src/lenses/spatial_finish.js). A part the quantity is not recorded for is drawn as faint glass.
//
// The colours were checked with tools/lib/colour_vision.mjs against both page surfaces and against one another, for
// normal sight and the three kinds of colour-vision deficiency (tests/spatial_view.test.mjs).

import * as T from "../three.js";
import { Ramp, parse } from "../replay/ramp.js";
import { hasEnds } from "../spatial/range.js";
import { TISSUE_COLOURS } from "../ui/tissue_styles.js";
import { BLANK } from "./spatial_finish.js";
import { kindOf } from "./spatial_kinds.js";
import { number } from "./spatial_words.js";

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

const unitOf = (track) => (track.unit && track.unit !== "1" ? track.unit : "");

/**
 * What the runs shown can be coloured by: [{ id, label, unit, kind: "scalar" | "category", along, members, offered,
 * why }], one for each quantity any arm records, by its track's id. `along` is true for a quantity on a curve's points;
 * `members` is a quantity's list of members ({ member_id, label }, quantity_members@1), of which one at a time colours
 * the picture, or null for a quantity of one number.
 */
export function colourChoices(runs) {
  const found = new Map();
  for (const run of runs) {
    const kinds = [...run.shapes.values()].map(kindOf); // what each shape drawn says it is coloured by (spatial_kinds.js)
    for (const track of run.tracks.values()) {
      if (track.kind !== "quantity" || found.has(track.id)) continue;
      const along = Boolean(track.onPoints), scalar = Boolean(track.members) || (track.layout?.value === 1 && Object.keys(track.layout).length === 1);
      const category = Boolean(track.categories), count = category ? Object.keys(track.categories).length : 0;
      const shown = kinds.some((kind) => kind.colours(track, run)), onSurface = track.axis === "face" || track.axis === "vertex";
      const why = !scalar ? "three numbers, not one: not offered" : !shown ? (along ? "its curve is not drawn" : onSurface ? "its surface is not drawn" : "none of its parts is drawn") : count > CATEGORY.light.length ? `${count} categories: more than the ${CATEGORY.light.length} told apart by colour` : null;
      found.set(track.id, { id: track.id, label: track.label, unit: unitOf(track), kind: category ? "category" : "scalar", along, members: track.members ?? null, offered: !why, why });
    }
  }
  return [...found.values()];
}

/** The steps of a scale's table of linear colours: a multiple of 4 and of 6, so that every stop of the page's ramp (five
 *  stops) and of the diverging tones (seven) is one of its entries, and between two entries the colour is all but
 *  straight. */
const TABLE = 3072;

/**
 * A ramp's colours as three.js reads a vertex's colour (linear), at TABLE + 1 places from 0 to 1: `at(t)` converted, each
 * place exactly, made once for each scale where it is first wanted.
 */
function linearTable(ramp) {
  const table = new Float32Array((TABLE + 1) * 3), rgb = [0, 0, 0], colour = new T.Color();
  for (let k = 0; k <= TABLE; k += 1) {
    ramp.at(k / TABLE, rgb);
    colour.setRGB(rgb[0], rgb[1], rgb[2], T.SRGBColorSpace);
    table[k * 3] = colour.r;
    table[k * 3 + 1] = colour.g;
    table[k * 3 + 2] = colour.b;
  }
  return table;
}

/**
 * The typed fast path of a continuous scale, for a form with many elements (a surface's faces): where a value stands
 * from 0 to 1 is `a value + b`, and its colour, linear, is read from the ramp's table. `linear(value, out, at)` writes one
 * value's colour into `out` from `at` and returns whether it has one; `colourAll(values, width, valid, count, out, blank,
 * member)` writes the colour of each of `count` elements (the number at `member`, 0 unless given, of each `width`), or
 * marks it in `blank` where `valid` (null: all) says it is not given. The colour is the scale's own to within its table's
 * straight steps (under 1e-6 of a channel), and exactly at each stop.
 */
function continuous(ramp, a, b) {
  let table = null;
  const linear = (value, out, at) => {
    table ??= linearTable(ramp);
    let t = a * value + b;
    if (!(t >= 0)) t = 0; // as the ramp takes a value that is no number
    else if (t > 1) t = 1;
    const x = t * TABLE, k = x >= TABLE ? TABLE - 1 : Math.floor(x), u = x - k, i = k * 3;
    out[at] = table[i] + (table[i + 3] - table[i]) * u;
    out[at + 1] = table[i + 1] + (table[i + 4] - table[i + 1]) * u;
    out[at + 2] = table[i + 2] + (table[i + 5] - table[i + 2]) * u;
    return true;
  };
  const colourAll = (values, width, valid, count, out, blank, member = 0) => {
    table ??= linearTable(ramp);
    for (let k = 0, at = 0; k < count; k += 1, at += 3) {
      if (valid !== null && valid[k] === 0) {
        blank[k] = 1;
        continue;
      }
      let t = a * values[k * width + member] + b;
      if (!(t >= 0)) t = 0;
      else if (t > 1) t = 1;
      const x = t * TABLE, n = x >= TABLE ? TABLE - 1 : Math.floor(x), u = x - n, i = n * 3;
      out[at] = table[i] + (table[i + 3] - table[i]) * u;
      out[at + 1] = table[i + 1] + (table[i + 4] - table[i + 1]) * u;
      out[at + 2] = table[i + 2] + (table[i + 5] - table[i + 2]) * u;
      blank[k] = 0;
    }
  };
  // And for what works a value's colour out on the graphics card (a field's slice, spatial_field.js): the same map from a
  // value to its place on the table (`map`: a value + b), and the table itself, linear, made once.
  return { linear, colourAll, map: { a, b }, table: () => (table ??= linearTable(ramp)) };
}

/** `colourAll` of a scale from its `linear`: one value at a time (a category, or no value at all). */
const oneByOne = (linear) => (values, width, valid, count, out, blank, member = 0) => {
  for (let k = 0; k < count; k += 1) blank[k] = (valid === null || valid[k] !== 0) && linear(values[k * width + member], out, k * 3) ? 0 : 1;
};

/**
 * The scale a quantity is drawn on, from the ranges read in each arm ({ low, high, count, codes, note }) and its
 * track's declaration: { kind: "sequential" | "diverging" | "category" | "none", low, high, at(value, out) -> out
 * (sRGB, 0 to 1) or null where the value has no colour, linear(value, out, at) -> whether it has one (its colour linear,
 * written into a typed array) and colourAll(values, width, valid, count, out, blank) (the colours of many elements at
 * once): the fast path of a form with many elements (continuous), legend }. `dark` and `palette` are the page's. For a
 * quantity that lists members, `member` is the one chosen ({ member_id, label }): the ranges are its own (or, past the
 * reader's limit of bytes, its quantity's, which a range's note says and the legend repeats), and the legend names it.
 * A range counts where it has ends (hasEnds), whether its values were read or its index gave them.
 */
export function scaleOf(track, ranges, { dark = false, palette = null, arms = [], member = null, stops = null } = {}) {
  const counted = ranges.filter(hasEnds);
  const low = Math.min(...counted.map((range) => range.low)), high = Math.max(...counted.map((range) => range.high));
  const unit = unitOf(track), label = member ? `${track.label}: ${member.label}` : track.label;
  const origin = track.declared?.origin ?? {};
  // What stands behind it (rule 4): its origin and who provides it, in the run's own words; the panel says the rest.
  const behind = origin.kind ? `Origin: ${origin.kind}${origin.provider_ref ? ` (${origin.provider_ref})` : ""}.` : "";
  // An arm that did not save the quantity, or its member, or whose range could not be read, says so (rule 5).
  const lists = (arm) => !member || Boolean(arm.run.tracks.get(track.id).members?.some((item) => item.member_id === member.member_id));
  const lacking = arms.map((arm, k) => (!arm.run.tracks.has(track.id) ? `${arm.label}: this run did not save it.` : !lists(arm) ? `${arm.label}: its quantity lists no member “${member.label}”.` : ranges[k]?.note ? `${arm.label}: ${ranges[k].note}` : null)).filter(Boolean);
  const many = arms.length > 1 ? "both runs" : "the run";
  if (!counted.length) return { kind: "none", label, unit, at: () => null, linear: () => false, colourAll: (values, width, valid, count, out, blank) => blank.fill(1, 0, count), legend: { label, unit, gradient: "transparent", ticks: [], marks: [], said: [`No saved sample of ${many} has a value: every part it covers is drawn in the look of no value.`, ...lacking].join(" ") } };
  const rgb = (stops) => new Ramp(stops);
  if (track.categories) {
    const keys = Object.keys(track.categories), tones = CATEGORY[dark ? "dark" : "light"], parsed = tones.map(parse);
    const place = new Map(keys.map((key, k) => [Number(key), k])); // each stored number's place among the words
    const at = (value, out) => {
      const k = place.get(value) ?? -1;
      if (k < 0 || k >= tones.length) return null;
      out[0] = parsed[k][0];
      out[1] = parsed[k][1];
      out[2] = parsed[k][2];
      return out;
    };
    // Each tone's colour, linear, for the fast path.
    const table = Float32Array.from(parsed.flatMap(([r, g, b]) => new T.Color().setRGB(r, g, b, T.SRGBColorSpace).toArray()));
    const linear = (value, out, to) => {
      const k = place.get(value) ?? -1;
      if (k < 0 || k >= tones.length) return false;
      out[to] = table[k * 3];
      out[to + 1] = table[k * 3 + 1];
      out[to + 2] = table[k * 3 + 2];
      return true;
    };
    const steps = keys.map((key, k) => ({ colour: tones[k], text: track.categories[key] }));
    return { kind: "category", label, unit: "", at, linear, colourAll: oneByOne(linear), legend: { label, unit: "", steps, said: ["Each tone stands for its word.", behind, ...lacking].filter(Boolean).join(" ") } };
  }
  const span = `${number(low)}${unit ? ` ${unit}` : ""} to ${number(high)}${unit ? ` ${unit}` : ""}`;
  if (track.directed || (low < 0 && high > 0)) {
    // Of both signs, or signed by its junctions' direction (junctions@1, `directed`) whatever signs its samples have: two
    // hues about a neutral middle at zero, as far each way as the larger end.
    const most = Math.max(-low, high, 0) || 1, ramp = rgb(divergingStops(dark));
    const at = (value, out) => ramp.at(0.5 + value / (2 * most), out);
    return {
      kind: "diverging",
      low: -most,
      high: most,
      label,
      unit,
      at,
      ...continuous(ramp, 1 / (2 * most), 0.5),
      legend: { label, unit, gradient: ramp.css(), ticks: [{ at: 0, text: number(-most) }, { at: 0.5, text: "0" }, { at: 1, text: number(most) }], marks: [], said: [`Centred on zero${track.directed ? ": positive is the way each junction's arrow points" : ""}. Saved samples of ${many}: ${span}.`, behind, ...lacking].filter(Boolean).join(" ") },
    };
  }
  // A magnitude's ramp: the page's (--seq-0 to --seq-4), or the stops a drawing asks for (a field's water, WATER).
  const ramp = rgb(stops ?? sequenceStops(palette, dark)), flat = high === low;
  const at = (value, out) => ramp.at(flat ? 0.5 : (value - low) / (high - low), out);
  return {
    kind: "sequential",
    low,
    high,
    label,
    unit,
    at,
    ...continuous(ramp, flat ? 0 : 1 / (high - low), flat ? 0.5 : -low / (high - low)),
    legend: { label, unit, gradient: ramp.css(), ticks: flat ? [{ at: 0.5, text: number(low) }] : [{ at: 0, text: number(low) }, { at: 1, text: number(high) }], marks: [], said: [flat ? `Every saved sample of ${many} is ${number(low)}${unit ? ` ${unit}` : ""}.` : `From the least to the most saved sample of ${many}: ${span}.`, behind, ...lacking].filter(Boolean).join(" ") },
  };
}

/** The tones of the look of no value, for the legend's swatch. */
export const blankTones = (dark) => BLANK[dark ? "dark" : "light"];

/**
 * One rule for everything that takes a quantity's colour from an entity's own value: a shape and a sheet's faces in an
 * arm's scene (spatial_scene.js), a body model's places (spatial_body.js) and a part's path (spatial_path.js). `track`
 * is one run's track of the quantity and `member` the member chosen ({ member_id, label }, or null). `at` is the
 * place of that member among the members this run's quantity lists: 0 for a quantity of one number, and -1 where the
 * run has no such quantity or its quantity does not list the member, and the quantity then colours nothing of that run.
 * `ask(entity)` is what the reader's `sample` is given for an entity: the member's place with it, where there are members.
 */
export function colourRead(track, member = null) {
  const at = !track ? -1 : !track.members ? 0 : track.members.findIndex((item) => item.member_id === member?.member_id);
  return { at, ask: (entity) => (track?.members ? { entity, member: at } : { entity }) };
}
