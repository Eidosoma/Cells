// A field given by a rule or on a grid, drawn in the spatial replay's view (src/lenses/spatial.js;
// docs/spatial_replay_v2/FIELDS.md, "How the view would draw it" and "What the view must never draw";
// VIEWER_AND_PACKAGER.md, sections 12 and 14): the level of a medium around the moving bodies, as the run states it,
// rule by rule or from its saved values, epoch by epoch. An epoch on a grid takes its values from spatial_field_grid.js
// (GridSource: the rows the playhead needs, read and awaited, on the card as textures, and the shader's one rule).
//
//   FieldChoice   the lens's one: the field shown ("Field" on the card, beside "Colour by"), how it is drawn, the slice's
//                 place and turn, the level surface's value, the scale's ends (the rule's own, or the visitor's), whose
//                 field is drawn in one space, and each arm's FieldGuest, kept for as long as its run is shown
//   FieldGuest    one arm's: lent to its ArmScene as a body model and a path are, placed with the shapes at each time;
//                 it holds the drawings and, at each time, the epoch the reader's own rule (src/spatial/fields.js,
//                 epochAt) puts the time in
//   DRAWINGS      each way of drawing a field, one class with the three calls every kind of shape has (build: made with
//                 the guest; place at a state: `setEpoch` and `lay`, called where the epoch or the slice changes, never
//                 at a frame that changes neither; release: `dispose`):
//                   slice   FieldSlice: a plane across the field, the visitor's to move and turn, coloured by the rule's
//                           value at each of its points, worked out by the card in 32 bits from the epoch's numbers
//                   level   FieldLevel: where the field equals a chosen value. For a gradient, the plane where it does,
//                           cut to the region; for a step, the plane of the step, shown as a jump (a face of each of its
//                           two values, hatched), never as a level; for a uniform field, none, and the card says why; on a
//                           grid, marched along the line of sight to the first crossing (MarchedBox), lit
//                   volume  FieldVolume: on a grid only, see-through, its opacity the picture's own and the visitor's
//   the words     what the card, the legend and a probe say of a rule (ruleWords, fieldLegend)
//
// What is drawn, and what never is.
//   - Nothing outside a region: the polygon of a slice or a level surface is the plane cut to the epoch's box, worked
//     out in 64 bits; a rule that holds everywhere is drawn over the scene in sight (what the run's shapes pass through,
//     with room about it: the lens's `sightOf`), and the legend says that it has no edge. Outside every epoch (or
//     outside the run) the slice is drawn over the scene in sight in the look of no value, never in a colour of the scale.
//   - Nothing between epochs: the epoch at a time is the reader's own (epochAt, on the playhead's side), so the picture
//     changes at an epoch's first instant, from one rule to the next, with no blend.
//   - No fog that passes for an amount: a volume is drawn only of a grid, and the legend says that how opaque it is is
//     the picture's own and no amount. A rule is never drawn as a volume.
//   - The picture and the number. The card works a slice's colours out in 32 bits; every number the view shows (a probe,
//     the legend's ends, the card's words) is the reader's own, `run.field`, in 64 bits. The legend says so.
//   - Nothing of a saved row its run's whole check has not held (spatial_checks.js): the look of loading stands there,
//     said "being checked", nothing of the row is read for the card, and nothing waits for it; a run the check refused
//     draws nothing of its field.
//
// The colour rule. A field shown takes the picture's one scale (spatial_colour.js, scaleOf): its unit is the field's,
// its ends are the least and the most the rule gives over the region in sight in every epoch of every arm shown, worked
// out exactly from the rule's own numbers (below, `ruleEnds`), together with the recorded range of a quantity sampled from
// that field where one colours the bodies, so that a body's colour and the slice under it agree where the run recorded
// what the rule gives. Or the visitor's own ends, as a chart's. A value past an end takes that end's colour, as on every
// scale of the view.
//
// Why the least and the most over a box are at its corners. Each operation of a form (a difference, a product by a
// fixed number, a sum) rounded on its own is monotone in each coordinate, so the value of a gradient, and the sum a
// step compares, are monotone along each axis of a box: their least and most over it stand at two of its eight
// corners. So the ends are read at the corners, by the reader's own call: exact, never sampled.
//
// What a frame costs: for each arm, the epoch at the time (a walk of the epochs), and one move of the guest's group;
// the frame's pose where the field's frame moves. A slice's polygon (at most six points) and its uniforms are written
// where its epoch, its place or its turn changes. The card's work is one rule a fragment.

import * as T from "../three.js";
import { epochAt, sampledFrom, sampledName } from "../spatial/fields.js";
import { drawnLeft, fieldWays } from "../spatial/presentation.js";
import { BLANK } from "./spatial_finish.js";
import { scaleOf } from "./spatial_colour.js";
import { hasEnds } from "../spatial/range.js";
import { fieldId as probeId, parseId } from "./spatial_ids.js";
import { exchangesWith } from "./spatial_exchange.js";
import { number, stopped } from "./spatial_words.js";
import { BUDGET, GRID_COMMON, GridSource, LEVEL_FRAGMENT, MARCH_COMMON, NONE, VOLUME_FRAGMENT, boxGeometry, gridBox, levelNote, levelWords, marchLevel, valueOffset } from "./spatial_field_grid.js";
import { CLOUD_ORDER, OVER_BODY } from "./spatial_cloud.js";
import { EATEN, EatenCells, exchangeOfField } from "./spatial_eaten.js";

export const AXES = Object.freeze(["x", "y", "z"]);
/** How far a slice may be turned from square across its axis, in degrees, either way. */
export const MOST_TURN = 80;
/** An arm's room: this many times the extent the opening view is fitted to, about its centre (half its place in a row). */
export const ROOM = 1.25;
/** The scene in sight: what the shapes pass through, with this share of the fitted extent about it on every side. */
export const SIGHT = 0.25;
/** How many places a slice's polygon has at most: a plane cut by a box. */
const MOST_POINTS = 6;
/** The entries of the colour table the card reads (spatial_colour.js: TABLE + 1). */
const TABLE = 3072;
const noRaycast = () => {};

export { sampledFrom, sampledName };

const three = (list) => `(${list.map(number).join(", ")})`;
const unitWords = (unit) => (unit && unit !== "1" ? ` ${unit}` : "");
/** A gradient's unit: the quantity's over a length. */
const perLength = (unit, length) => (unit && unit !== "1" ? `${unit}/${length}` : `1/${length}`);

/** A rule's region in words. */
export function regionWords(region, length) {
  return region?.kind === "box" ? `in the box from ${three(region.low)} to ${three(region.high)} ${length}` : "everywhere, with no edge";
}

/**
 * A rule in words, with its numbers as the run states them: its form, its numbers with their units, and its region.
 * `unit` is the field's quantity's, `length` the run's length unit.
 */
export function ruleWords(rule, unit, length) {
  if (!rule) return "no rule";
  const region = regionWords(rule.region, length);
  if (rule.form === "uniform") return `uniform: ${number(rule.value)}${unitWords(unit)}, ${region}`;
  if (rule.form === "gradient") return `a gradient: ${number(rule.value)}${unitWords(unit)} at ${three(rule.at)} ${length}, changing by ${three(rule.gradient)} ${perLength(unit, length)}, ${region}`;
  if (rule.form === "step") return `a step across the plane through ${three(rule.at)} ${length} with the normal ${three(rule.normal)}: ${number(rule.above)}${unitWords(unit)} on its side and on the plane, ${number(rule.below)}${unitWords(unit)} on the other, ${region}`;
  return `of the form ${JSON.stringify(rule.form)}`;
}

/** An origin in words: its kind, who provides it, and what it says. */
export const ruleOrigin = (origin) => (origin?.kind ? `${origin.kind}${origin.provider_ref ? ` (${origin.provider_ref})` : ""}${origin.says ? `: ${stopped(origin.says)}` : ""}` : "not stated");

/** The epoch of a field that holds a time of its run, on a side, by the reader's own rule; null outside the run or every epoch. */
export function epochOf(run, field, time, side) {
  const inside = side === "before" ? run.start < time && time <= run.end : run.start <= time && time <= run.end;
  return inside ? epochAt(field.epochs, time, side) : null;
}

/** A time inside an epoch, on the side "at", within the run: where its rule is read by the reader's call. */
const timeIn = (run, epoch) => Math.max(epoch.start_s, run.start);

/** The eight corners of a box. */
export const corners = (low, high) => [0, 1, 2, 3, 4, 5, 6, 7].map((k) => [k & 1 ? high[0] : low[0], k & 2 ? high[1] : low[1], k & 4 ? high[2] : low[2]]);

/**
 * The box an epoch is drawn in: a grid's own (spatial_field_grid.js, gridBox: to the far face of its last cell, or its
 * last node), a rule's own, or for a rule that holds everywhere, the scene in sight (`room`). `given` is an epoch's rule,
 * or an epoch on a grid.
 */
export const boxOf = (given, room) => (given?.grid ? gridBox(given.grid) : given?.region?.kind === "box" ? { low: given.region.low, high: given.region.high } : room);

/** What an epoch is drawn from: its grid (the epoch itself, for boxOf), its rule, or nothing. */
export const givenOf = (epoch) => (epoch?.grid ? epoch : (epoch?.rule ?? null));

/**
 * The least and the most a field's rules give over the boxes they are drawn in (each box's own, or `room` where a rule
 * holds everywhere), in every epoch: { low, high, count, reads }, read at each box's corners by the reader's own call
 * (`run.field`), each in its epoch. `count` is how many values were stated. A rule's least and most over a box are at its
 * corners (the module's head); a step's two values are both met where its plane crosses the box, and the corners say so.
 */
export function ruleEnds(run, field, room) {
  let low = Infinity, high = -Infinity, count = 0;
  // The epochs on a grid: the least and the most of its saved values at level 0, from the chunks' own (RunView.fieldRange),
  // read and not worked out, whichever level is drawn (`grid` says how many chunks gave them).
  const range = field.epochs.some((epoch) => epoch.grid) ? run.fieldRange?.(field.field_id, { level: 0 }) : null;
  const grid = range && range.chunks > 0 ? { low: range.low, high: range.high, chunks: range.chunks } : null;
  if (grid) (low = grid.low), (high = grid.high), (count += grid.chunks);
  for (const epoch of field.epochs) {
    if (!epoch.rule || !(epoch.end_s === null || epoch.end_s > run.start) || epoch.start_s > run.end) continue;
    const box = boxOf(epoch.rule, room), time = timeIn(run, epoch);
    for (const corner of corners(box.low, box.high)) {
      const found = run.field(field.field_id, corner, time, "at");
      if (found.status !== "stated" || found.epoch_id !== epoch.epoch_id) continue;
      count += 1;
      if (found.value < low) low = found.value;
      if (found.value > high) high = found.value;
    }
  }
  return { low, high, count, grid };
}

/**
 * The polygon where a plane (through `point`, with the unit normal `normal`) cuts a box ({ low, high }), worked out in
 * 64 bits: its places, in order counter-clockwise seen from the normal's side, or null where the plane misses the box or
 * only touches it. Each place is where the plane crosses an edge of the box, or a corner on the plane.
 */
export function cutBox(box, point, normal) {
  const list = corners(box.low, box.high), side = list.map((c) => normal[0] * (c[0] - point[0]) + normal[1] * (c[1] - point[1]) + normal[2] * (c[2] - point[2]));
  const found = [];
  const add = (p) => {
    const size = Math.max(1e-300, ...box.high.map((h, n) => Math.abs(h - box.low[n])));
    if (!found.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) <= 1e-12 * size)) found.push(p);
  };
  for (let a = 0; a < 8; a += 1) {
    if (side[a] === 0) add(list[a]);
    for (const bit of [1, 2, 4]) {
      const b = a | bit;
      if (b === a || !(side[a] * side[b] < 0)) continue;
      const share = side[a] / (side[a] - side[b]);
      add([0, 1, 2].map((n) => list[a][n] + share * (list[b][n] - list[a][n])));
    }
  }
  if (found.length < 3) return null;
  // Ordered by their angle about their middle, in the plane: u across it, v = normal x u.
  const middle = [0, 1, 2].map((n) => found.reduce((sum, p) => sum + p[n], 0) / found.length);
  const u = Math.abs(normal[0]) < 0.9 ? cross(normal, [1, 0, 0]) : cross(normal, [0, 1, 0]), size = Math.hypot(...u);
  const across = u.map((value) => value / size), up = cross(normal, across);
  const angle = (p) => Math.atan2(dot(up, minus(p, middle)), dot(across, minus(p, middle)));
  return found.sort((p, q) => angle(p) - angle(q));
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

/** A slice's unit normal: square across its axis, turned by `turn` degrees toward the next axis. */
export function sliceNormal(axis, turn) {
  const normal = [0, 0, 0], angle = (turn * Math.PI) / 180;
  normal[axis] = Math.cos(angle);
  normal[(axis + 1) % 3] = Math.sin(angle);
  return normal;
}

/**
 * What a level surface of `value` is in an epoch's rule, cut to a box: { kind: "level", point, normal, polygon } for a
 * gradient, the plane where its value is `value` (polygon null where the field is never that value in the box);
 * { kind: "jump", point, normal, polygon } for a step, the plane of the step (a jump between its two values, which no
 * level between them has); { kind: "none", why } where there is none: a uniform field, a gradient of zero.
 */
export function levelOf(rule, value, box, unit) {
  // An epoch on a grid (`rule` the epoch itself, givenOf): found by a march along the line of sight, on the card, at each frame.
  if (rule?.grid) return { kind: "march", why: null };
  if (rule.form === "uniform") return { kind: "none", why: `the field is ${number(rule.value)}${unitWords(unit)} everywhere in this epoch: a uniform field has no level surface` };
  if (rule.form === "step") return { kind: "jump", point: rule.at, normal: rule.normal, polygon: cutBox(box, rule.at, rule.normal) };
  if (rule.form === "gradient") {
    const g = rule.gradient, size = dot(g, g);
    if (!(size > 0)) return { kind: "none", why: `the gradient is zero in this epoch: the field is ${number(rule.value)}${unitWords(unit)} all through it, and has no level surface` };
    const share = (value - rule.value) / size, length = Math.sqrt(size), normal = g.map((part) => part / length);
    const point = rule.at.map((part, n) => part + share * g[n]);
    return { kind: "level", point, normal, polygon: cutBox(box, point, normal) };
  }
  return { kind: "none", why: `a rule of the form ${JSON.stringify(rule.form)} is not drawn` };
}

/** A colour of the page ("#rrggbb", sRGB) as the card reads one: linear (three.js reads a colour's words as sRGB). */
const linearOf = (hex, out = new T.Color()) => out.set(hex);

// ---------------------------------------------------------------- the card's own lines

/** The slice's colour: the rule of its epoch at each point, in 32 bits, on the scale's table; or the look of no value. */
const SLICE_COMMON = `
uniform int uSpForm;
uniform float uSpA;
uniform float uSpB;
uniform vec3 uSpVec;
uniform vec3 uSpShift;
uniform vec2 uSpMap;
uniform sampler2D uSpTable;
uniform vec3 uSpBlankA;
uniform vec3 uSpBlankB;
uniform float uSpBand;
varying vec3 vSpField;
vec3 spRamp(float value) {
  float t = clamp(uSpMap.x * value + uSpMap.y, 0.0, 1.0);
  float x = t * ${TABLE}.0;
  int k = min(int(floor(x)), ${TABLE - 1});
  return mix(texelFetch(uSpTable, ivec2(k, 0), 0).rgb, texelFetch(uSpTable, ivec2(k + 1, 0), 0).rgb, x - float(k));
}
uniform float uSpLoading;
${GRID_COMMON}
vec3 spBlank(float band) {
  return fract((vSpField.x + vSpField.y + vSpField.z) / band) < 0.5 ? uSpBlankA : uSpBlankB;
}
vec3 spField() {
  vec3 d = vSpField + uSpShift;
  // Being read: the look of loading, fine bands both ways, never a picture of another time, level or field.
  if (uSpLoading > 0.5) return fract((vSpField.x - vSpField.y) / (0.25 * uSpBand)) < 0.5 ? uSpBlankA : uSpBlankB;
  if (uSpForm == 4) {
    bool ok;
    float v = spGrid(vSpField, ok);
    return ok ? spRamp(v) : spBlank(uSpBand);
  }
  if (uSpForm == 1) return spRamp(uSpA);
  if (uSpForm == 2) return spRamp(((uSpA + uSpVec.x * d.x) + uSpVec.y * d.y) + uSpVec.z * d.z);
  if (uSpForm == 3) return spRamp(((uSpVec.x * d.x + uSpVec.y * d.y) + uSpVec.z * d.z) >= 0.0 ? uSpB : uSpA);
  // No value: broad bands of the two neutral greys, which no colour of a scale is.
  return fract((vSpField.x + vSpField.y + vSpField.z) / uSpBand) < 0.5 ? uSpBlankA : uSpBlankB;
}`;

/** A step's plane: each face in its own value's colour (the front faces the normal's side), hatched in the page's ink. */
const JUMP_COMMON = `
uniform vec3 uSpAbove;
uniform vec3 uSpBelow;
uniform vec3 uSpInk;
uniform float uSpBand;
varying vec3 vSpField;
vec3 spJump() {
  vec3 tone = gl_FrontFacing ? uSpAbove : uSpBelow;
  return fract((vSpField.x - vSpField.y + vSpField.z) / uSpBand) < 0.14 ? mix(tone, uSpInk, 0.7) : tone;
}`;

/** An unlit material of the field: outside filmic light and contact shade, so that its colours are the legend's. */
function fieldMaterial(common, colour, key) {
  const material = new T.MeshBasicMaterial({ color: 0xffffff, side: T.DoubleSide, toneMapped: false });
  material.userData.noContact = true;
  material.userData.field = {};
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, material.userData.field);
    shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vSpField;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvSpField = position;");
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", `#include <common>\n${common}`).replace("#include <color_fragment>", `#include <color_fragment>\ndiffuseColor.rgb = ${colour};`);
  };
  material.customProgramCacheKey = () => key;
  return material;
}

/** A polygon of at most MOST_POINTS places, fanned into triangles, written in place: its places about the guest's base. */
class Polygon {
  constructor() {
    this.points = new Float32Array(3 * MOST_POINTS);
    this.geometry = new T.BufferGeometry();
    this.position = new T.BufferAttribute(this.points, 3);
    this.geometry.setAttribute("position", this.position);
    const index = new Uint16Array(3 * (MOST_POINTS - 2));
    for (let k = 0; k < MOST_POINTS - 2; k += 1) index.set([0, k + 1, k + 2], 3 * k);
    this.geometry.setIndex(new T.BufferAttribute(index, 1));
    // Its edge, the same places with no index: a loop through them in order, never across the polygon.
    this.outline = new T.BufferGeometry();
    this.outline.setAttribute("position", this.position);
    this.count = 0;
    this.drawn = null; // the places drawn, in the field's frame, 64 bits: for a check, and for nothing at a frame
  }

  /** Lay the polygon (its places in the field's frame, or null for none) about `base`. Returns whether any is drawn. */
  lay(polygon, base) {
    this.drawn = polygon;
    this.count = polygon ? polygon.length : 0;
    for (let k = 0; k < this.count; k += 1) for (let n = 0; n < 3; n += 1) this.points[3 * k + n] = polygon[k][n] - base[n];
    this.position.needsUpdate = true;
    const shown = this.count >= 3;
    this.geometry.setDrawRange(0, shown ? 3 * (this.count - 2) : 0);
    this.outline.setDrawRange(0, shown ? this.count : 0);
    this.geometry.computeBoundingSphere();
    this.outline.boundingSphere = this.geometry.boundingSphere;
    return shown;
  }

  /** Its edge, in the page's ink (`material`): drawn where the polygon is cut by its box, taking no press. */
  edge(material) {
    const line = new T.LineLoop(this.outline, material);
    line.raycast = noRaycast;
    material.userData.noContact = true;
    return line;
  }

  dispose() {
    this.geometry.dispose();
    this.outline.dispose();
  }
}

/** The page's ink, in each theme: a field's edges. */
const INK = { light: "#12283a", dark: "#e6edf3" };
/** How strongly a volume's box is drawn in the page's ink (the picture's own): its edges, and its floor's plane, faint. */
const BOX_EDGE = 0.3, BOX_FLOOR = 0.05;
/**
 * Water that clears (VIEWER_AND_PACKAGER.md, section 20.10), the way a field's volume is drawn, all of it the picture's
 * own and said in the legend: amber from pale where there is little to orange where it is full (`stops`, low, half and
 * full), the same on the dark page, luminous there (`glow`); each step as opaque as the level there, a share of the
 * scale's most, to a power: 4 for a field that starts full and 2 for one that starts as a ramp or a patch (`powers`, by
 * the opening rule and its bounds, `opening`); lit from one side (`light`, in the field's frame, `lit`); thinner near the eye (`near`: from `floor` of
 * its opaqueness at the eye to all of it `length` of the box's thinnest side away), so that from inside the box the water
 * further off keeps its structure while the cells near the eye stay clear; and, close up, less of it over a body (the
 * picture's span against the box, to `power`, no less than `floor`), and no line of sight more than `most` of water.
 */
export const WATER = Object.freeze({
  stops: Object.freeze({ light: ["#ffe0a0", "#ffb45c", "#ff8c1a"], dark: ["#ffe0a0", "#ffb45c", "#ff8c1a"] }),
  glow: Object.freeze({ light: 0.4, dark: 0.7 }),
  powers: Object.freeze({ full: 4, ramp: 2, patch: 2 }),
  opening: Object.freeze({ full: 0.75, ramp: 0.25 }),
  light: Object.freeze([0.3, -0.4, 0.87]),
  lit: 0.6,
  near: Object.freeze({ floor: 0.1, power: 3, length: 0.5, most: 0.6 }),
});

/**
 * How close the picture is, for a picture that spans `span` of the box (the camera's distance from the box's middle against
 * the distance at which the box just fills it, 1 or more from the whole box): `near`, from 1 down to WATER.near.floor, and
 * the most of the cloud over a body, from OVER_BODY down to two fifths of it, and the most water any line of sight is
 * drawn with (`most`, from 0.98 down to about 64% at the closest). It thins no water: the march thins it by the distance
 * from the eye (spatial_field_grid.js, uSpNearLength).
 */
export function thinWater(span) {
  const s = Math.min(1, Math.max(0, span)), near = Math.max(WATER.near.floor, s ** WATER.near.power);
  return { near, most: WATER.near.most + (0.98 - WATER.near.most) * near, overBody: OVER_BODY * (0.4 + 0.6 * near) };
}

/**
 * The opening rule (section 20.6, waterOpening): how a field starts, from its first saved row (`values`, NONE where a cell has no
 * value): its most, and the share of its cells with a value that are at least half that most. A field whose most is
 * nothing, or with at least three quarters of its box high (WATER.opening.full), starts full and its water follows the
 * level to the 4th power; any other follows it to the 2nd, and is said to start as a ramp where at least a quarter of
 * its box is high (WATER.opening.ramp), else as a patch.
 */
export function waterOpening(values) {
  let most = -Infinity, valued = 0;
  for (const value of values) if (value > -1e38) (valued += 1), value > most && (most = value);
  if (!valued) return { starts: "none", most: null, share: null, power: WATER.powers.full };
  if (!(most > 0)) return { starts: "nothing", most, share: null, power: WATER.powers.full };
  let high = 0;
  for (const value of values) if (value > -1e38 && value >= most / 2) high += 1;
  const share = high / valued, starts = share >= WATER.opening.full ? "full" : share >= WATER.opening.ramp ? "ramp" : "patch";
  return { starts, most, share, power: WATER.powers[starts] };
}

/** A slice of the field: a plane across it, cut to the epoch's box or the scene in sight, coloured by the rule. */
export class FieldSlice {
  static id = "slice";
  static label = "Slice";

  /** Build: its polygon and its material, made once with the guest. */
  constructor(guest) {
    this.guest = guest;
    this.polygon = new Polygon();
    this.table = new T.DataTexture(new Float32Array(4 * (TABLE + 1)), TABLE + 1, 1, T.RGBAFormat, T.FloatType);
    this.table.minFilter = this.table.magFilter = T.NearestFilter;
    this.table.generateMipmaps = false;
    this.uniforms = { uSpForm: { value: 0 }, uSpA: { value: 0 }, uSpB: { value: 0 }, uSpVec: { value: new T.Vector3() }, uSpShift: { value: new T.Vector3() }, uSpMap: { value: new T.Vector2(0, 0.5) }, uSpTable: { value: this.table }, uSpBlankA: { value: new T.Color() }, uSpBlankB: { value: new T.Color() }, uSpBand: { value: 1 }, uSpLoading: { value: 0 } };
    this.material = fieldMaterial(SLICE_COMMON, "spField()", "sp-field-slice");
    // An epoch on a grid: the guest's source's textures and their place (spatial_field_grid.js), shared by every drawing.
    Object.assign(this.material.userData.field, this.uniforms, guest.source.uniforms);
    this.mesh = new T.Mesh(this.polygon.geometry, this.material);
    this.mesh.userData.pick = (hit) => guest.probe(hit.point);
    this.mesh.castShadow = this.mesh.receiveShadow = false;
    this.edge = this.polygon.edge(new T.LineBasicMaterial({ color: 0x000000, toneMapped: false }));
    guest.group.add(this.mesh, this.edge);
    this.shown = false; // whether its plane cuts the box it is drawn in
  }

  get materials() {
    return [this.material, this.edge.material];
  }

  /** Place at a state: the epoch's rule (null: no value) into the uniforms, and the plane cut to the epoch's box. */
  setEpoch(epoch) {
    const u = this.uniforms, rule = epoch?.rule ?? null, base = this.guest.base;
    u.uSpForm.value = epoch?.grid ? 4 : !rule ? 0 : rule.form === "uniform" ? 1 : rule.form === "gradient" ? 2 : rule.form === "step" ? 3 : 0;
    if (rule?.form === "uniform") u.uSpA.value = rule.value;
    if (rule?.form === "gradient") (u.uSpA.value = rule.value), u.uSpVec.value.fromArray(rule.gradient);
    if (rule?.form === "step") (u.uSpA.value = rule.below), (u.uSpB.value = rule.above), u.uSpVec.value.fromArray(rule.normal);
    // The distance from the rule's own point to the guest's base, in 64 bits, given the card once: d = (p - base) + shift.
    if (rule?.at) u.uSpShift.value.set(base[0] - rule.at[0], base[1] - rule.at[1], base[2] - rule.at[2]);
    this.lay(epoch);
  }

  /** The slice's plane cut to its box: the epoch's own, or the scene in sight where its rule holds everywhere or there is none. */
  lay(epoch = this.guest.epoch) {
    const guest = this.guest, given = givenOf(epoch), box = given ? boxOf(given, guest.room) : guest.room;
    this.shown = this.polygon.lay(box ? cutBox(box, guest.slicePoint, guest.sliceNormal) : null, guest.base);
    this.mesh.visible = this.edge.visible = this.shown;
    this.uniforms.uSpBand.value = guest.band;
  }

  /** A grid's state at the time (GridSource.draw): the look of loading while what the playhead needs is being read. */
  setGrid(state) {
    this.uniforms.uSpLoading.value = state?.status === "loading" ? 1 : 0;
  }

  /** The scale's colours (its table, linear) and the look of no value in the page's theme. */
  paint(scale, dark) {
    const table = scale?.table?.(), data = this.table.image.data;
    if (table) for (let k = 0; k <= TABLE; k += 1) (data[4 * k] = table[3 * k]), (data[4 * k + 1] = table[3 * k + 1]), (data[4 * k + 2] = table[3 * k + 2]), (data[4 * k + 3] = 1);
    this.table.needsUpdate = true;
    this.uniforms.uSpMap.value.set(scale?.map?.a ?? 0, scale?.map?.b ?? 0.5);
    const [a, b] = BLANK[dark ? "dark" : "light"];
    linearOf(a, this.uniforms.uSpBlankA.value);
    linearOf(b, this.uniforms.uSpBlankB.value);
    linearOf(INK[dark ? "dark" : "light"], this.edge.material.color);
  }

  dispose() {
    this.mesh.removeFromParent();
    this.edge.removeFromParent();
    this.polygon.dispose();
    this.material.dispose();
    this.edge.material.dispose();
    this.table.dispose();
  }
}

/**
 * A box marched along the line of sight (spatial_field_grid.js): a grid's volume or its level surface, drawn by its far
 * faces (so that a camera inside the box still sees it), the camera's place and the picture's projection given to the
 * card before each draw, in the guest's frame. `fragment` is its main; `uniforms` its own, with the source's.
 */
class MarchedBox {
  constructor(guest, fragment, uniforms, { transparent }) {
    this.guest = guest;
    this.uniforms = { uSpBoxLow: { value: new T.Vector3() }, uSpBoxHigh: { value: new T.Vector3() }, uSpEye: { value: new T.Vector3() }, uSpToClip: { value: new T.Matrix4() }, ...uniforms, ...guest.source.uniforms };
    this.material = new T.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: "varying vec3 vSpRay;\nvoid main() {\n  vSpRay = position;\n  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);\n}",
      fragmentShader: `${GRID_COMMON}\n${MARCH_COMMON}\n${fragment}`,
      side: T.BackSide,
      transparent,
      depthWrite: !transparent,
      toneMapped: false,
    });
    this.material.userData.noContact = true;
    this.mesh = new T.Mesh(new T.BufferGeometry(), this.material);
    this.mesh.castShadow = this.mesh.receiveShadow = false;
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    if (transparent) this.mesh.renderOrder = 5;
    // Before each draw: the camera's place in the guest's frame, and the frame's matrix into clip space (for a level's depth);
    // for a cloud that stops at what lies in it, clip space's matrix back into the guest's frame and the drawing buffer's size.
    const eye = new T.Vector3(), inverse = new T.Matrix4();
    this.mesh.onBeforeRender = (renderer, scene, camera) => {
      guest.source.meet(renderer); // whether its card may blend the grid's values (GridSource.meet)
      inverse.copy(this.mesh.matrixWorld).invert();
      this.uniforms.uSpEye.value.copy(eye.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(inverse));
      this.uniforms.uSpToClip.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(this.mesh.matrixWorld);
      if (this.uniforms.uSpClipToGuest) {
        this.uniforms.uSpClipToGuest.value.multiplyMatrices(inverse, camera.matrixWorld).multiply(camera.projectionMatrixInverse);
        renderer.getDrawingBufferSize(this.uniforms.uSpBuffer.value);
      }
      this.onCamera?.(camera); // what else follows the camera (a volume's thin water close up)
    };
    guest.group.add(this.mesh);
    this.grid = null;
  }

  /** Its box: the grid's of the epoch, about the guest's base; none where the epoch is no grid. */
  setEpoch(epoch) {
    const grid = epoch?.grid ?? null;
    if (grid !== this.grid) {
      this.grid = grid;
      this.mesh.geometry.dispose();
      if (grid) {
        const { geometry, low, high } = boxGeometry(grid, this.guest.base);
        this.mesh.geometry = geometry;
        this.uniforms.uSpBoxLow.value.fromArray(low);
        this.uniforms.uSpBoxHigh.value.fromArray(high);
      } else this.mesh.geometry = new T.BufferGeometry();
    }
    this.mesh.visible = Boolean(grid);
  }

  dispose() {
    this.mesh.removeFromParent();
    this.mesh.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * A see-through volume of a field on a grid (spatial_field_grid.js, VOLUME_FRAGMENT): each step along the line of sight
 * coloured by the value there, how opaque a value is drawn the picture's own (the visitor's `opacity`, an opacity for each
 * of the run's length units, no amount), and the legend says so. A field on one layer is drawn as a slice and is not
 * offered as a volume; an epoch by a rule has none. Nothing is probed in a volume: a press names no depth.
 */
export class FieldVolume {
  static id = "volume";
  static label = "Volume";

  constructor(guest) {
    this.guest = guest;
    this.table = new T.DataTexture(new Float32Array(4 * (TABLE + 1)), TABLE + 1, 1, T.RGBAFormat, T.FloatType);
    this.table.minFilter = this.table.magFilter = T.NearestFilter;
    // What the cloud stops at (spatial_cloud.js): none until the lens draws its depth (stops).
    const stops = { uSpDepth: { value: null }, uSpStops: { value: 0 }, uSpBuffer: { value: new T.Vector2(1, 1) }, uSpClipToGuest: { value: new T.Matrix4() }, uSpOverBody: { value: OVER_BODY } };
    // Water that clears (section 20.10, WATER): the level's share of the scale's most, its power, thin water close up, and
    // the light; until the power is known (the opening rule reads the first saved row), the look of loading.
    const water = { uSpFull: { value: 1 }, uSpPower: { value: 0 }, uSpNearLength: { value: 1 }, uSpNearFloor: { value: WATER.near.floor }, uSpMost: { value: 0.98 }, uSpLit: { value: 0 }, uSpGlow: { value: 0 }, uSpLight: { value: new T.Vector3(...WATER.light).normalize() } };
    // Eaten, as recorded (section 20.11, spatial_eaten.js): the way (0 water, 1 eaten), the sums' textures on the field's
    // own grid and their scales, and the way's colours.
    const linear = (hex) => new T.Color(hex);
    const eaten = {
      uSpWay: { value: 0 }, uSpEaten: { value: guest.source.empty }, uSpChosen: { value: guest.source.empty }, uSpEatLow: { value: new T.Vector3() }, uSpEatStep: { value: new T.Vector3(1, 1, 1) }, uSpEatSize: { value: new T.Vector3(1, 1, 1) }, uSpEatHalf: { value: 0.5 },
      uSpEatEnd: { value: 1 }, uSpChosenEnd: { value: 0 }, uSpEatPower: { value: EATEN.power }, uSpEatOthers: { value: EATEN.others },
      uSpEatC0: { value: linear(EATEN.stops[0]) }, uSpEatC1: { value: linear(EATEN.stops[1]) }, uSpEatC2: { value: linear(EATEN.stops[2]) }, uSpEatMine: { value: linear(EATEN.chosen) },
    };
    this.box = new MarchedBox(guest, VOLUME_FRAGMENT, { uSpOpacity: { value: 0.1 }, uSpSteps: { value: 64 }, uSpMap: { value: new T.Vector2(0, 0.5) }, uSpTable: { value: this.table }, uSpLoading: { value: 0 }, ...stops, ...water, ...eaten }, { transparent: true });
    this.box.mesh.userData.unpickable = true; // a press names no depth in a see-through volume
    this.box.mesh.raycast = noRaycast;
    this.box.mesh.renderOrder = CLOUD_ORDER; // after every body and its glass (VIEWER_AND_PACKAGER.md, section 20.3)
    this.thin = thinWater(1); // the water's thinness now ({ near, overBody }), from the camera at each draw
    const centre = new T.Vector3(), size = new T.Vector3(), scale = new T.Vector3();
    this.box.onCamera = (camera) => {
      // How much of the box the picture spans: the camera's distance from the box's middle against the distance at which
      // the box's whole (its bounding sphere) just fills the picture across its wider side; an orthographic picture by its height.
      const u = this.box.uniforms, m = this.box.mesh.matrixWorld;
      size.subVectors(u.uSpBoxHigh.value, u.uSpBoxLow.value);
      centre.addVectors(u.uSpBoxHigh.value, u.uSpBoxLow.value).multiplyScalar(0.5).applyMatrix4(m);
      const radius = (size.length() / 2) * scale.setFromMatrixScale(m).x;
      const span = !(radius > 0) ? 1 : camera.isPerspectiveCamera ? (camera.position.distanceTo(centre) * Math.sin(Math.atan(Math.tan((camera.fov * Math.PI) / 360) * Math.max(1, camera.aspect ?? 1)))) / ((camera.zoom || 1) * radius) : (camera.top - camera.bottom) / (camera.zoom || 1) / (2 * radius);
      this.thin = thinWater(span);
      u.uSpMost.value = this.thin.most; // close up, no line of sight more than this much water
      u.uSpOverBody.value = this.thin.overBody;
      u.uSpEatEnd.value = this.eatenEnd();
    };
    // The water's box (section 20.3, item 5): its twelve edges as thin lines and its floor (the least z) a faint plane, in
    // the page's ink, so that the box reads as water where the cloud is light; children of the cloud, shown with it.
    const ink = { transparent: true, depthWrite: false, toneMapped: false };
    this.edges = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ ...ink, opacity: BOX_EDGE }));
    this.edges.userData.thin = true; // over the cloud (spatial_cloud.js)
    this.floor = new T.Mesh(new T.BufferGeometry(), new T.MeshBasicMaterial({ ...ink, opacity: BOX_FLOOR, side: T.DoubleSide }));
    this.floor.renderOrder = 4; // under every body's glass and the cloud
    for (const part of [this.edges, this.floor]) {
      part.frustumCulled = false;
      part.raycast = noRaycast;
      part.userData.unpickable = true;
      this.box.mesh.add(part);
    }
  }

  /** The box's edges and floor, from the grid's box (setEpoch). */
  frame() {
    const low = this.box.uniforms.uSpBoxLow.value, high = this.box.uniforms.uSpBoxHigh.value;
    const size = new T.Vector3().subVectors(high, low), middle = new T.Vector3().addVectors(high, low).multiplyScalar(0.5);
    const solid = new T.BoxGeometry(size.x, size.y, size.z).translate(middle.x, middle.y, middle.z);
    this.edges.geometry.dispose();
    this.edges.geometry = new T.EdgesGeometry(solid);
    solid.dispose();
    this.floor.geometry.dispose();
    this.floor.geometry = new T.PlaneGeometry(size.x, size.y).translate(middle.x, middle.y, low.z);
    // Thin near the eye: to its whole opaqueness over half the box's thinnest side (WATER.near.length).
    this.box.uniforms.uSpNearLength.value = WATER.near.length * Math.min(size.x, size.y, size.z);
  }

  /**
   * The depth of what the cloud stops at, drawn before the cloud at this frame (spatial_cloud.js), or none: with it the
   * march ends at the nearest thing that stops it, and the box is drawn whatever lies in front of its far faces (the
   * march itself stops there); without it, as before, tested against the picture's depth.
   */
  stops(texture) {
    const u = this.box.uniforms, on = Boolean(texture);
    u.uSpDepth.value = texture ?? null;
    u.uSpStops.value = on ? 1 : 0;
    if (this.box.material.depthTest === on) {
      this.box.material.depthTest = !on;
      this.box.material.needsUpdate = true;
    }
  }

  get mesh() {
    return this.box.mesh;
  }

  get materials() {
    return [this.box.material];
  }

  setEpoch(epoch) {
    const grid = this.box.grid;
    this.box.setEpoch(epoch);
    if (this.box.grid && this.box.grid !== grid) this.frame();
    this.lay(epoch);
  }

  /** The steps along the line of sight: the box's diagonal in the level's cells, at most 2,048; the opacity, the visitor's. */
  lay(epoch = this.guest.epoch) {
    const grid = epoch?.grid, u = this.box.uniforms, factor = this.guest.source.factor;
    // Found again only where the grid or the level read changed: nothing is made at a frame.
    if (grid && (grid !== this.stepsOf || factor !== this.stepsAt)) {
      this.stepsOf = grid;
      this.stepsAt = factor;
      u.uSpSteps.value = Math.min(2048, Math.max(8, Math.ceil(Math.hypot(grid.shape[0] / factor, grid.shape[1] / factor, grid.shape[2] / factor) * 1.5)));
    }
    u.uSpOpacity.value = this.guest.opacity;
    // The power the water follows its level to: the visitor's, else the opening rule's; until it is known, the look of loading.
    const power = this.power();
    u.uSpPower.value = power ?? 0;
    u.uSpLoading.value = this.drawn && power !== null ? 0 : 1;
    // Eaten, as recorded: its sums and scales where the guest holds them; until it does, the look of loading.
    const eaten = this.guest.way === "eaten" ? this.guest.eaten : null;
    u.uSpWay.value = eaten ? 1 : 0;
    if (eaten) {
      u.uSpLoading.value = eaten.state.status === "drawn" ? 0 : 1;
      if (eaten.grid && eaten.all) {
        const grid = eaten.grid, base = this.guest.base;
        u.uSpEaten.value = eaten.all.texture;
        u.uSpChosen.value = eaten.own.texture;
        u.uSpEatLow.value.set(grid.low[0] - base[0], grid.low[1] - base[1], grid.low[2] - base[2]);
        u.uSpEatStep.value.fromArray(grid.spacing);
        u.uSpEatSize.value.fromArray(grid.shape);
        u.uSpEatHalf.value = valueOffset(grid); // where the grid's values stand: a cell's middle, or a node itself
      }
      // The chosen body's blue on its own scale, and on the bodies' middle while its own is being read (said).
      const ends = eaten.ends;
      u.uSpChosenEnd.value = this.guest.eatenChoice?.chosen && ends ? (ends.ownRead ? (ends.own ?? 0) : ends.body) : 0;
      u.uSpEatEnd.value = this.eatenEnd();
    }
  }

  /**
   * The end of Eaten's scale now: one body's (the middle of each body's most) where a body is chosen or the picture is
   * close (its thinness under EATEN.close), so that one body's track is seen; else every body's together (the most any cell
   * takes); 1 until the scales are read.
   */
  eatenEnd() {
    const ends = this.guest.eaten?.ends;
    if (!ends) return 1;
    return this.guest.eatenChoice?.chosen || this.thin.near < EATEN.close ? ends.body : ends.group;
  }

  /** The power the water follows its level to now: the visitor's, else the opening rule's (FieldGuest.opening), else null (not read yet). */
  power() {
    return this.guest.power ?? this.guest.opening?.power ?? null;
  }

  setGrid(state) {
    this.drawn = state?.status === "drawn";
    this.lay();
  }

  paint(scale, dark) {
    for (const part of [this.edges, this.floor]) linearOf(INK[dark ? "dark" : "light"], part.material.color);
    const table = scale?.table?.(), data = this.table.image.data;
    if (table) for (let k = 0; k <= TABLE; k += 1) (data[4 * k] = table[3 * k]), (data[4 * k + 1] = table[3 * k + 1]), (data[4 * k + 2] = table[3 * k + 2]), (data[4 * k + 3] = 1);
    this.table.needsUpdate = true;
    const u = this.box.uniforms;
    u.uSpMap.value.set(scale?.map?.a ?? 0, scale?.map?.b ?? 0.5);
    // The level is a value's share of the scale's most (a field of both signs: of the larger end); lit and glowing as the page's theme says.
    const most = Math.max(Math.abs(scale?.low ?? 0), Math.abs(scale?.high ?? 0));
    u.uSpFull.value = most > 0 ? 1 / most : 0;
    u.uSpLit.value = WATER.lit;
    u.uSpGlow.value = WATER.glow[dark ? "dark" : "light"];
  }

  dispose() {
    for (const part of [this.edges, this.floor]) part.geometry.dispose(), part.material.dispose();
    this.box.dispose();
    this.table.dispose();
  }
}

/** Where the field equals a chosen value: a gradient's level plane, a step's plane as a jump, or nothing. */
export class FieldLevel {
  static id = "level";
  static label = "Level surface";

  constructor(guest) {
    this.guest = guest;
    this.polygon = new Polygon();
    this.flat = new T.MeshBasicMaterial({ color: 0xffffff, side: T.DoubleSide, toneMapped: false });
    this.flat.userData.noContact = true;
    this.uniforms = { uSpAbove: { value: new T.Color() }, uSpBelow: { value: new T.Color() }, uSpInk: { value: new T.Color() }, uSpBand: { value: 1 } };
    this.jump = fieldMaterial(JUMP_COMMON, "spJump()", "sp-field-jump");
    Object.assign(this.jump.userData.field, this.uniforms);
    this.mesh = new T.Mesh(this.polygon.geometry, this.flat);
    this.mesh.userData.pick = (hit) => guest.probe(hit.point);
    this.mesh.castShadow = this.mesh.receiveShadow = false;
    // Its edge, in the page's ink: where it is cut by its box.
    this.edge = this.polygon.edge(new T.LineBasicMaterial({ color: 0x000000, toneMapped: false }));
    guest.group.add(this.mesh, this.edge);
    // On a grid: the first place along the line of sight where the field crosses the value, marched on the card
    // (spatial_field_grid.js, LEVEL_FRAGMENT), lit by its normal, at its own depth. A press on it is marched again on the
    // processor by the same rule (probe), since the box it is drawn on is not where the surface is.
    this.marched = new MarchedBox(guest, LEVEL_FRAGMENT, { uSpLevel: { value: 0 }, uSpColour: { value: new T.Color() }, uSpLight: { value: new T.Vector3(0.36, 0.48, 0.8).normalize() }, uSpLoading: { value: 0 } }, { transparent: false });
    this.marched.mesh.userData.pick = (hit) => guest.probeLevel(hit.point, this.marched.uniforms.uSpEye.value);
    this.found = { kind: "none", why: null }; // what the level is in the epoch shown
    this.scale = null;
  }

  get materials() {
    return [this.flat, this.jump, this.edge.material, this.marched.material];
  }

  setEpoch(epoch) {
    this.marched.setEpoch(epoch);
    this.lay(epoch);
  }

  setGrid(state) {
    this.marched.uniforms.uSpLoading.value = state?.status === "drawn" ? 0 : 1;
  }

  /** The level surface of the epoch's rule at the guest's value, cut to the epoch's box; its colour from the scale. */
  lay(epoch = this.guest.epoch) {
    const guest = this.guest, rule = givenOf(epoch);
    this.found = !rule ? { kind: "none", why: "no epoch of the field holds this time" } : guest.value === null && rule.form === "gradient" ? { kind: "none", why: "no value is chosen" } : levelOf(rule, guest.value ?? 0, boxOf(rule, guest.room), guest.unit);
    this.marched.uniforms.uSpLevel.value = guest.value ?? 0;
    this.marched.mesh.visible = this.found.kind === "march";
    const drawn = this.found.kind !== "none" && this.found.kind !== "march" && this.polygon.lay(this.found.polygon, guest.base);
    if (this.found.kind !== "none" && this.found.kind !== "march" && !drawn) this.found = { ...this.found, why: this.found.kind === "level" ? `the field is never ${number(guest.value)}${unitWords(guest.unit)} in its region in this epoch` : "the step's plane does not cross the box it is drawn in" };
    this.mesh.visible = this.edge.visible = drawn;
    this.mesh.material = this.found.kind === "jump" ? this.jump : this.flat;
    this.rule = rule;
    this.uniforms.uSpBand.value = guest.band;
    this.colour();
  }

  /** Its colour: the scale's at the level's value; a step's two faces each at its own value. */
  colour() {
    const scale = this.scale, rgb = [0, 0, 0], rule = this.rule;
    if (!scale?.linear) return;
    if (this.found.kind === "level" || this.found.kind === "march") {
      scale.linear(this.guest.value ?? 0, rgb, 0);
      this.flat.color.setRGB(rgb[0], rgb[1], rgb[2]);
      this.marched.uniforms.uSpColour.value.setRGB(rgb[0], rgb[1], rgb[2]);
    }
    if (this.found.kind === "jump") {
      scale.linear(rule.above, rgb, 0);
      this.uniforms.uSpAbove.value.setRGB(rgb[0], rgb[1], rgb[2]);
      scale.linear(rule.below, rgb, 0);
      this.uniforms.uSpBelow.value.setRGB(rgb[0], rgb[1], rgb[2]);
    }
  }

  paint(scale, dark) {
    this.scale = scale;
    linearOf(INK[dark ? "dark" : "light"], this.uniforms.uSpInk.value);
    this.edge.material.color.copy(this.uniforms.uSpInk.value);
    this.colour();
  }

  dispose() {
    this.mesh.removeFromParent();
    this.edge.removeFromParent();
    this.polygon.dispose();
    this.marched.dispose();
    for (const material of this.materials) material.dispose();
  }
}

/** The ways a field is drawn, by the name the card and the address give each. */
export const DRAWINGS = Object.freeze({ slice: FieldSlice, level: FieldLevel, volume: FieldVolume });

/**
 * One arm's field, lent to its scene (spatial_scene.js: `setField`): its drawings in one group, placed with the shapes at
 * each time. The group's places are about `base`, a place of the field's frame; at each time the group is moved to where
 * the frame and the picture's origin put it.
 */
export class FieldGuest {
  constructor(run, field) {
    this.run = run;
    this.field = field;
    this.unit = field.quantity?.unit ?? "1";
    this.group = new T.Group();
    this.group.name = `field:${field.field_id}`;
    this.drawings = new Map(); // a drawing's name -> its drawing
    this.epoch = undefined; // the epoch the picture shows (null: none); undefined until it is first placed
    this.room = null; // the scene in sight, in the field's frame: { low, high }
    this.base = [0, 0, 0];
    this.band = 1; // the width of the look of no value's bands, in the run's length unit
    this.slicePoint = [0, 0, 0];
    this.sliceNormal = [0, 0, 1];
    this.value = null; // the level surface's value
    this.opacity = 0.1; // a volume's opacity for each of the run's length units: the picture's own, the visitor's to change
    this.power = null; // the power a volume's water follows its level to, the visitor's; null: the opening rule's
    // How the field starts (the opening rule, section 20.6, waterOpening), read once from its epoch's first saved row at the
    // reader's coarsest level: { status: "read", starts, most, share, power, time, level, factor }, or null until read.
    this.opening = null;
    this.openingRead = null; // the read in flight, or null
    // How the volume is drawn (sections 20.10 and 20.11): "water" (water that clears) or "eaten" (Eaten, as recorded, from
    // the field's exchange: EatenCells, made the first time the way is drawn); Eaten's stretch, its length, the body chosen and the
    // member drawn ({ stretch: "last" | "all", length, chosen, member: its place }); the lens's charts' samples (for the
    // exchange's saved times); what tells the body chosen now, the lens's (a body of the exchange, or null); and the time
    // the guest was last placed at, where a body chosen at rest is taken up (takeEaten).
    this.way = "water";
    this.eaten = null;
    this.eatenChoice = { stretch: "last", length: EATEN.length, chosen: null, member: 0 };
    this.placedAt = null;
    this.series = null;
    this.chosen = null;
    this.pose = { position: new T.Vector3(), quaternion: new T.Quaternion() };
    // An epoch on a grid (spatial_field_grid.js): the source of its values at the playhead, shared by every drawing, and
    // what to do once a read it asked for is done (the lens's: show the playhead again).
    this.source = new GridSource(this);
    this.onRead = null;
    this.wanted = null; // what the playhead wanted at the last placing
    // The lens's runs' whole checks (spatial_checks.js), lent by the lens's choice: a saved row is drawn only once held.
    this.checks = null;
  }

  /** Which drawings are made (their names), each built once and released when it is no longer asked for. */
  draw(names) {
    for (const [name, drawing] of [...this.drawings]) if (!names.has(name)) drawing.dispose(), this.drawings.delete(name);
    for (const name of names) if (!this.drawings.has(name) && DRAWINGS[name]) this.drawings.set(name, new DRAWINGS[name](this));
  }

  /** The scene in sight, the slice's plane and the level's value, as the lens's choice now has them: each drawing laid again. */
  set({ room, point, normal, value }) {
    this.room = room;
    this.base = [0, 1, 2].map((n) => (room.low[n] + room.high[n]) / 2);
    this.band = Math.max(...[0, 1, 2].map((n) => room.high[n] - room.low[n])) / 48 || 1;
    this.slicePoint = point;
    this.sliceNormal = normal;
    this.value = value;
    this.shape();
    for (const drawing of this.drawings.values()) drawing.setEpoch(this.epoch ?? null);
  }

  paint(scale, dark) {
    for (const drawing of this.drawings.values()) drawing.paint(scale, dark);
  }

  /** The room the field is drawn in across the arms' row, in the picture: [left, right], or null for no bound (spatial_path.js, setRoom). */
  setRoom(room) {
    const planes = room ? [new T.Plane(new T.Vector3(1, 0, 0), -room[0]), new T.Plane(new T.Vector3(-1, 0, 0), room[1])] : null;
    for (const drawing of this.drawings.values())
      for (const material of drawing.materials) {
        material.clippingPlanes = planes;
        material.needsUpdate = true;
      }
  }

  /**
   * The picture's size on the screen, from the scene (spatial_scene.js: setView): where it changes the level a grid is
   * read at (spatial_field_grid.js, GridSource.levelFor), the level is chosen again at the next placing. Returns false:
   * nothing of the scene's own changes.
   */
  fit(scene) {
    // The picture's pixels to one of the run's units: the scene's pixels to one of the picture's, at the scene's scale (as a
    // body's own: spatial_body.js). Without the scale (until 11 December 2026) a grid small on the screen was read finer
    // than the document's rule asks (section 18.23).
    const pixels = (scene.pixelsPerUnit?.() ?? 0) * (scene.scale ?? 1);
    if (Math.abs(pixels - this.source.pixels) > 1e-9 * Math.max(1, pixels)) {
      this.source.pixels = pixels;
      if (this.epoch?.grid) queueMicrotask(() => this.onRead?.()); // placed again: the level may change with the size
    }
    return false;
  }

  /** Which drawings need the grid's whole box (a volume, a level surface, a turned slice), and the slice's slab otherwise. */
  shape() {
    const square = this.sliceNormal.filter((n) => Math.abs(n) > 1 - 1e-12).length === 1;
    const whole = this.drawings.has("volume") || this.drawings.has("level") || !square;
    const axis = square ? this.sliceNormal.findIndex((n) => Math.abs(n) > 1 - 1e-12) : -1;
    if (whole !== this.source.whole) this.source.whole = whole;
    const slab = whole ? null : this.source.slab?.axis === axis && this.source.slab?.at === this.slicePoint[axis] ? this.source.slab : { axis, at: this.slicePoint[axis] };
    if (slab !== this.source.slab) this.source.slab = slab;
  }

  /**
   * Ask for what the field needs at a time, on a side (the lens's `show`), and put the resources it needs in `keep`, so
   * that the lens's store keeps them. Nothing waits for it: the bodies are placed at every frame, and the field draws
   * what it holds meanwhile (GridSource.draw: the picture drawn last, said with the time it is of, or the look of
   * loading); once the read is done, `onRead`. Returns whether a read was asked for.
   */
  asks(time, side, keep) {
    const epoch = epochOf(this.run, this.field, time, side);
    if (!epoch?.grid || !this.drawings.size) return false;
    const wanted = this.source.want(epoch, time, side);
    // A saved row the run's whole check has not held is not read for the card: the check shows the playhead again once
    // it holds it. A run the check refused asks for nothing: its picture is taken down.
    // Meanwhile the newest saved row at or before the playhead the check holds is drawn (GridSource.behind): its rows kept.
    const checks = this.checks;
    if (wanted.status === "grid" && checks && !checks.held(this.run, this.field.field_id, wanted.time, wanted.side)) {
      if (this.source.behindWant) this.source.keeps(this.source.behindWant, keep);
      this.source.ahead.stop();
      return false;
    }
    this.source.keeps(wanted, keep);
    // And, while the page plays, the rows the playhead comes to next (RowsAhead), after its own: nothing is said of them.
    const asked = !this.source.held(wanted), ahead = this.source.ahead;
    ahead.plan(wanted, this.playing?.() ? this.speed?.() ?? 0 : 0, keep, asked);
    if (asked) this.source.request(wanted).then(() => this.onRead?.());
    ahead.read();
    return asked;
  }

  /**
   * Eaten, as recorded (section 20.11), brought to the time the guest was last placed at (place, at each frame drawn) for
   * the body chosen now and the member drawn: made the first time, its sums written where they changed, its volume laid
   * again. A body chosen at rest is taken up so (FieldChoice.chosenChanged), and once its scale is read (EatenCells), with
   * no frame drawn. Returns whether the volume is drawn as Eaten here.
   */
  takeEaten() {
    const epoch = this.epoch, time = this.placedAt;
    if (this.way !== "eaten" || !this.drawings.has("volume") || !epoch?.grid || time === null) return false;
    const track = this.eaten ? this.eaten.track : exchangeOfField(this.run, this.field.field_id);
    if (track && !this.eaten && this.series) this.eaten = new EatenCells(this, track, this.series);
    if (this.eaten) {
      this.eatenChoice.chosen = this.chosen?.() ?? null;
      this.eatenChoice.member = this.source.member ?? 0;
      const was = this.eaten.state.status, now = this.eaten.update(time, epoch, this.eatenChoice).status;
      if (was !== now) queueMicrotask(() => this.onSaid?.());
    }
    this.drawings.get("volume")?.lay();
    return true;
  }

  /**
   * Place at a time: the epoch the reader's own rule puts the time in, on its side (each drawing told where it changes,
   * never blended), and the group where the field's frame and the picture's origin put it, at the scene's scale.
   */
  place(time, side, origin, scene) {
    const epoch = epochOf(this.run, this.field, time, side);
    if (epoch !== this.epoch) {
      this.epoch = epoch;
      for (const drawing of this.drawings.values()) drawing.setEpoch(epoch);
      if (!epoch?.grid) for (const drawing of this.drawings.values()) drawing.setGrid?.(null);
    }
    // An epoch on a grid: its values at the playhead; while they are read (or not yet held by the run's whole check), the
    // picture drawn last, said with the time it is of, or the look of loading; never another time's as the playhead's.
    if (epoch?.grid) {
      // A volume's water follows how the field starts: its first saved row read once, where it is not yet.
      if (this.drawings.has("volume") && !this.opening && !this.openingRead) this.readOpening(epoch);
      // Eaten, as recorded: the exchange's sums by cell for the stretch at the playhead (EatenCells.update).
      this.placedAt = time;
      this.takeEaten();
      const wanted = (this.wanted = this.source.want(epoch, time, side)), state = this.source.draw(wanted);
      // Being read: asked for. Being checked (or refused): nothing of the playhead's rows is read, only the newest saved row
      // at or before it that the check holds, where the card lacks it (`reads`: GridSource.behind); the check shows the
      // playhead again as it holds more.
      if ((state.status === "loading" || state.stale) && state.why !== "checking") this.source.request(wanted).then(() => this.onRead?.());
      else if (state.why === "checking" && state.reads) this.source.request(state.reads).then(() => this.onRead?.());
      for (const drawing of this.drawings.values()) drawing.setGrid?.(state);
      // The legend and the card say the level read, a time a value was saved at, the time a picture drawn last is of, being
      // read or being checked: told where that changed.
      const said = this.said ?? (this.said = { status: null, why: null, factor: 0, shownAs: undefined, over: null, heldAt: undefined });
      const heldAt = state.stale ? state.heldAt : undefined;
      if (said.status !== state.status || said.why !== (state.why ?? null) || said.factor !== this.source.factor || said.shownAs !== state.shownAs || said.over !== this.source.over || said.heldAt !== heldAt) {
        said.status = state.status;
        said.why = state.why ?? null;
        said.factor = this.source.factor;
        said.shownAs = state.shownAs;
        said.over = this.source.over;
        said.heldAt = heldAt;
        queueMicrotask(() => this.onSaid?.());
      }
    }
    const frame = this.field.frame_id === "world" ? null : this.run.frame(this.field.frame_id, time, side);
    const scale = scene.scale, base = this.base, group = this.group;
    group.visible = !frame || frame.available;
    if (frame && !frame.available) return;
    // Where the base stands in the world: the frame's place and turn carry the field (the world's frame carries nothing).
    const turn = frame ? this.pose.quaternion.set(frame.orientation[0], frame.orientation[1], frame.orientation[2], frame.orientation[3]) : this.pose.quaternion.identity();
    const at = this.pose.position.set(base[0], base[1], base[2]).applyQuaternion(turn);
    if (frame) (at.x += frame.position[0]), (at.y += frame.position[1]), (at.z += frame.position[2]);
    group.quaternion.copy(turn);
    group.scale.setScalar(scale);
    group.position.set((at.x - origin[0]) * scale, (at.y - origin[1]) * scale, (at.z - origin[2]) * scale);
  }

  /**
   * How the field starts (the opening rule, waterOpening): its epoch's first saved row read once at the reader's coarsest level
   * (a rule of the picture, said on the card), once the run's whole check holds that row (asked of it first,
   * spatial_checks.js), into an array of its own; then the volume is laid again and the legend and the card say it.
   * Nothing waits for it: until it is read the volume draws the look of loading. A row that cannot be read leaves the
   * water at the power of a field that starts full, said.
   */
  readOpening(epoch) {
    const run = this.run, id = this.field.field_id, times = run.fieldTimes?.(id);
    if (times?.status !== "times") return;
    const time = Array.from(times.times).find((t) => t >= (epoch.start_s ?? -Infinity) - 1e-9 && (epoch.end_s == null || t < epoch.end_s));
    const done = (found) => {
      this.opening = { status: "read", time: time ?? null, ...found };
      this.openingRead = null;
      this.drawings.get("volume")?.lay();
      this.onRead?.();
      queueMicrotask(() => this.onSaid?.());
    };
    if (time === undefined) return done({ ...waterOpening([]), level: null, factor: null, why: "no saved row in the epoch" });
    if (this.checks && !this.checks.held(run, id, time, "at")) return; // asked of the check first; read once it holds it
    const levels = this.source.levelList, level = Math.max(0, levels.length - 1), shape = levels[level]?.shape ?? [1, 1, 1];
    this.openingRead = (async () => {
      await this.source.reading?.promise; // one read at a time with the playhead's own
      const read = await run.prepareField(id, time, { side: "at", level, box: null, budget: this.source.budget });
      const rows = run.fieldRows(id, time, "at"), values = new Float32Array(shape[0] * shape[1] * shape[2]);
      const found = read?.status === "read" && rows?.status === "grid" ? run.fieldRow(id, rows.segment, rows.rows[0], { level, box: null, member: this.source.member, into: values, none: NONE }) : read;
      if (found?.status !== "read") return done({ ...waterOpening([]), level, factor: levels[level]?.factor ?? 1, why: found?.reason ?? found?.why ?? found?.status ?? "unread" });
      done({ ...waterOpening(values), level, factor: levels[level]?.factor ?? 1 });
    })().catch((error) => done({ ...waterOpening([]), level, factor: null, why: String(error?.message || error) }));
  }

  /** A press on a drawing, at a point of the picture: the probe's id, by the place in the field's frame (64 bits). */
  probe(point) {
    const local = this.group.worldToLocal(point.clone());
    return probeId(this.run.id, this.field.field_id, [local.x + this.base[0], local.y + this.base[1], local.z + this.base[2]]);
  }

  /**
   * A press on a level surface marched on a grid (FieldLevel): the ray of the press (in the picture), marched again on the
   * processor by the card's rule from the same 32-bit numbers (spatial_field_grid.js, marchLevel); the probe's id at the
   * place it meets the surface, or null where it meets none.
   */
  probeLevel(point, eye) {
    if (!point || !this.epoch?.grid || this.source.state.status !== "drawn") return null;
    // The line of sight the surface was drawn along: from the camera's place in the guest's frame (the march's own) through the press.
    const local = this.group.worldToLocal(point.clone());
    const from = [eye.x + this.base[0], eye.y + this.base[1], eye.z + this.base[2]], direction = [local.x - eye.x, local.y - eye.y, local.z - eye.z];
    const place = marchLevel(this.source, from, direction, this.value ?? 0, gridBox(this.epoch.grid));
    return place ? probeId(this.run.id, this.field.field_id, place) : null;
  }

  /** What is drawn of each drawing now, for a check: { slice: polygon, level: { kind, polygon }, grid: the source's state }. */
  drawn() {
    const slice = this.drawings.get("slice"), level = this.drawings.get("level"), state = this.source.state;
    const found = { epoch: this.epoch?.epoch_id ?? null, slice: slice?.shown ? slice.polygon.drawn : null, level: level ? { kind: level.found.kind, why: level.found.why ?? null, polygon: level.mesh.visible ? level.polygon.drawn : null } : null };
    // A field with an epoch on a grid: its volume and what its source shows now (a rule's field says what it said).
    if (!this.source.readable) return found;
    return { ...found, volume: this.drawings.has("volume") ? Boolean(this.drawings.get("volume").mesh.visible) : null, grid: this.epoch?.grid ? { status: state.status, factor: this.source.factor, how: state.how ?? null, sampleTime: state.sampleTime ?? null, nextTime: state.nextTime ?? null, shownAs: state.shownAs ?? null, u: state.u ?? null, key: this.source.key, why: state.why ?? null, stale: Boolean(state.stale), heldAt: state.stale ? state.heldAt : null, heldSide: state.stale ? state.heldSide : null } : null };
  }

  dispose() {
    for (const drawing of this.drawings.values()) drawing.dispose();
    this.drawings.clear();
    this.eaten?.dispose();
    this.eaten = null;
    this.source.dispose();
    this.group.removeFromParent();
  }
}

// ---------------------------------------------------------------- the address

/**
 * What the page's address says of a field, read: { id, drawn, axis, at, turn, value, ends, of }, or null where it names
 * none. Its words: the field's id, then each choice that is not the view's own default, after a semicolon:
 * `drawn=slice+level`, `across=x` (y, z), `at=<number>` (where the slice crosses its axis, in the run's length unit),
 * `turn=<degrees>`, `value=<number>` (the level surface's), `ends=<least>:<most>` (the scale's, set by the visitor),
 * `of=<run>` (whose field, in one space). A word this viewer does not know is said (`unknown`).
 */
export function parseField(text) {
  const [id, ...rest] = String(text ?? "").split(";");
  if (!id) return null;
  // A grid's words (opacity, factor, member) are given only where the address says them: a rule's reading is as it was.
  const found = { id, drawn: null, axis: null, at: null, turn: null, value: null, ends: null, of: null, unknown: [] };
  const numberOf = (words) => (/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(words) ? Number(words) : NaN);
  for (const item of rest) {
    const [key, words = ""] = item.split("=");
    if (key === "drawn" && words.split("+").every((name) => DRAWINGS[name])) found.drawn = words.split("+");
    else if (key === "across" && AXES.includes(words)) found.axis = AXES.indexOf(words);
    else if (key === "at" && Number.isFinite(numberOf(words))) found.at = numberOf(words);
    else if (key === "turn" && Math.abs(numberOf(words)) <= MOST_TURN) found.turn = numberOf(words);
    else if (key === "value" && Number.isFinite(numberOf(words))) found.value = numberOf(words);
    else if (key === "ends" && words.split(":").length === 2 && words.split(":").map(numberOf).every(Number.isFinite) && numberOf(words.split(":")[1]) > numberOf(words.split(":")[0])) found.ends = words.split(":").map(numberOf);
    else if (key === "of" && words) found.of = words;
    else if (key === "opacity" && Number.isFinite(numberOf(words)) && numberOf(words) > 0) found.opacity = numberOf(words);
    else if (key === "factor" && /^(1|2|4|8|16|32|64)$/.test(words)) found.factor = Number(words);
    else if (key === "member" && /^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$/.test(words)) found.member = words;
    else if (key === "along" && /^[A-Za-z0-9]+([._:-][A-Za-z0-9]+)*$/.test(words)) found.along = words;
    else if (key === "between" && (words === "cells" || words === "smooth")) found.between = words;
    else if (key === "power" && /^[0-8]$/.test(words)) found.power = Number(words);
    else if (key === "way" && (words === "water" || words === "eaten")) found.way = words;
    else if (key === "stretch" && (words === "last" || words === "all")) found.stretch = words;
    else if (key === "last" && Number(words) > 0 && Number(words) <= 3600) found.last = Number(words);
    else found.unknown.push(item);
  }
  return found;
}

// ---------------------------------------------------------------- the lens's choice

export class FieldChoice {
  /** `view` is the lens: its arms, its scale and its rooms (`sightOf`), its stage's palette. */
  constructor(view) {
    this.view = view;
    this.id = null; // the field shown, or null
    this.wanted = null; // asked for before the runs were read (the page's address): parsed
    this.refusal = null; // why the field last asked for is not drawn, in words
    // What of a package's hint for this field fell back to the viewer's default (spatial_hints.js), said where its line
    // stands: { id, notes } (the reader's words), until the field or its words are chosen again.
    this.hinted = null;
    this.drawn = new Set(["slice"]); // how it is drawn: the names of DRAWINGS
    this.axis = 2; // the slice is across z, unless the visitor turns it to another axis
    this.at = null; // where it crosses its axis, in the first arm's length unit; null: the middle of the scene in sight
    this.turn = 0;
    this.value = null; // the level surface's value; null: the middle of the scale
    this.ends = null; // the visitor's ends of the scale, or null: the rule's own
    this.whose = null; // in one space, whose field is drawn (a run's id; null: the first arm's)
    this.opacity = null; // a volume's opacity for each of the run's length units, the visitor's; null: the view's own
    this.factor = null; // the level of a grid read, by its factor, the visitor's; null: chosen by size and budget
    this.member = null; // the member drawn of a field that lists members (its id); null: its first
    this.along = null; // the body whose path the field's value is charted along, worked out by the viewer (its id), or null
    // How a grid of cells is drawn between the cells' middles, the visitor's: "cells" (each cell its own value, as saved) or
    // "smooth"; null: the view's own, smoothly (section 19.11).
    this.between = null;
    // The power a volume's water follows its level to (section 20.10), the visitor's: 0 (even) to 8; null: the view's own,
    // by how the field starts (the opening rule: FieldGuest.opening).
    this.power = null;
    // How the volume is drawn (sections 20.10, 20.11), the visitor's: "eaten" (Eaten, as recorded) or null (water that
    // clears); Eaten's stretch ("all": the whole run so far; null: the last stretch, the view's own) and that stretch's
    // length in seconds (null: EATEN.length).
    this.way = null;
    this.eatStretch = null;
    this.eatLength = null;
    this.alongRead = null; // those workings out, by run, field, body and member: Map of promises, made once each
    this.guests = new Map(); // a run -> its FieldGuest
    this.scale = null; // the scale the field is drawn on, once a field is shown
    this.found = null; // { low, high, count, sampled } the rule's own ends and what joined them
    this.rooms = new Map(); // a run -> the scene in sight in its field's frame
    this.marked = { key: "", marks: [] };
  }

  /** The fields any arm shown states: [{ id, label, unit, arms: [declaration or null, one for each arm] }], in the first arm's order. */
  offered() {
    const arms = this.view.arms, found = new Map();
    // Where the runs record no shape the view traces their values on the card, and draws nothing: no field either.
    if (!arms.length || arms.every((arm) => arm.run.shapes.size === 0)) return [];
    for (const arm of arms) for (const field of arm.run.fields?.values() ?? []) if (!found.has(field.field_id)) found.set(field.field_id, { id: field.field_id, label: field.label, unit: field.quantity?.unit ?? "1", arms: arms.map((other) => other.run.fields?.get(field.field_id) ?? null) });
    return [...found.values()];
  }

  /** The field shown in an arm (its declaration), or null where it shows none: in one space, only the arm chosen shows one. */
  fieldOf(arm) {
    if (!this.id) return null;
    if (this.view.comparing?.overlaid && arm.run.id !== this.ofRun()) return null;
    return arm.run.fields?.get(this.id) ?? null;
  }

  /** In one space, the run whose field is drawn: the one chosen where it is shown, else the first arm's. */
  ofRun() {
    const arms = this.view.arms, chosen = arms.find((arm) => arm.run.id === this.whose && arm.run.fields?.has(this.id));
    return (chosen ?? arms.find((arm) => arm.run.fields?.has(this.id)))?.run.id ?? null;
  }

  /** Whether a quantity shares the field's scale: it is sampled from the field shown. */
  shares(track) {
    return Boolean(this.id && track && sampledFrom(track) === this.id);
  }

  /**
   * Show a field (its id, or an address's words: parseField), or none (null). One no arm states is not, and `refusal`
   * says why; asked before the runs are read, it is taken up once they are (`settle`). Returns whether anything changed.
   */
  choose(asked, ready = Boolean(this.view.built)) {
    const parsed = asked && typeof asked === "object" ? asked : asked ? parseField(asked) : null;
    if (!ready) {
      this.wanted = parsed;
      return false;
    }
    const before = this.key(), said = this.refusal;
    this.refusal = null;
    this.hinted = null;
    if (!parsed) this.id = null;
    else {
      const offered = this.offered().find((item) => item.id === parsed.id);
      if (!offered) {
        this.refusal = `No field is drawn: ${this.view.arms.length > 1 ? "neither run states" : "the run states no"} field ${JSON.stringify(parsed.id)}.`;
        this.id = null;
      } else {
        this.id = parsed.id;
        if (parsed.drawn) this.drawn = new Set(parsed.drawn);
        if (parsed.axis !== null) this.axis = parsed.axis;
        if (parsed.at !== null) this.at = parsed.at;
        if (parsed.turn !== null) this.turn = parsed.turn;
        if (parsed.value !== null) this.value = parsed.value;
        if (parsed.ends) this.ends = parsed.ends;
        if (parsed.of) this.whose = parsed.of;
        if (parsed.opacity != null) this.opacity = parsed.opacity;
        if (parsed.factor != null) this.factor = parsed.factor;
        if (parsed.member != null) this.member = parsed.member;
        if (parsed.along != null) this.along = parsed.along;
        if (parsed.between != null) this.between = parsed.between;
        if (parsed.power != null) this.power = parsed.power;
        if (parsed.way != null) this.way = parsed.way === "eaten" ? "eaten" : null;
        if (parsed.stretch != null) this.eatStretch = parsed.stretch === "all" ? "all" : null;
        if (parsed.last != null) this.eatLength = parsed.last;
        if (this.drawn.has("volume") && !this.volumeOffered()) this.drawn.delete("volume"), this.drawn.size || this.drawn.add("slice");
        if (parsed.unknown.length) this.refusal = `The address's ${parsed.unknown.map((item) => JSON.stringify(item)).join(", ")} ${parsed.unknown.length > 1 ? "are" : "is"} not read: the field is drawn as the view would draw it.`;
      }
    }
    if (!this.id) (this.release(), (this.along = null), (this.alongRead = null));
    return this.key() !== before || this.refusal !== said;
  }

  /** The runs shown are read (or others are shown): a field asked for meanwhile is taken up, and guests of runs no longer shown are let go. */
  settle() {
    for (const run of [...this.guests.keys()]) if (!this.view.arms.some((arm) => arm.run === run)) this.drop(run);
    const wanted = this.wanted ?? (this.id ? { id: this.id, drawn: null, axis: null, at: null, turn: null, value: null, ends: null, of: null, opacity: null, factor: null, member: null, along: null, between: null, power: null, way: null, stretch: null, last: null, unknown: [] } : null);
    this.wanted = null;
    this.id = null;
    if (wanted) this.choose(wanted, true);
  }

  key() {
    // A grid's choices are keyed only where one is made: a rule's key is as it was.
    const grid = this.opacity === null && this.factor === null && this.member === null && this.along === null && this.between === null && this.power === null && this.way === null ? "" : `|${this.opacity}|${this.factor}|${this.member}|${this.along}|${this.between}${this.power === null ? "" : `|${this.power}`}${this.way === null ? "" : `|${this.way}|${this.eatStretch}|${this.eatLength}`}`;
    return this.id ? `${this.id}|${[...this.drawn].join("+")}|${this.axis}|${this.at}|${this.turn}|${this.value}|${this.ends}|${this.whose}${grid}` : "";
  }

  /** The scene in sight in an arm, in its field's frame (the lens's `sightOf`, brought into a frame of the field's own as that frame stands at the run's start). */
  roomOf(arm, field) {
    const { low, high } = this.view.sightOf(arm);
    if (field.frame_id === "world") return { low, high };
    // A field in a frame of its own: the cube's corners in that frame, at the run's start, and the box that holds them.
    const frame = arm.run.frame(field.frame_id, arm.run.start, "at");
    if (!frame.available) return { low, high };
    const turn = new T.Quaternion(...frame.orientation).invert(), found = corners(low, high).map((corner) => new T.Vector3(corner[0] - frame.position[0], corner[1] - frame.position[1], corner[2] - frame.position[2]).applyQuaternion(turn).toArray());
    return { low: [0, 1, 2].map((n) => Math.min(...found.map((p) => p[n]))), high: [0, 1, 2].map((n) => Math.max(...found.map((p) => p[n]))) };
  }

  /** Where the slice's axis can be crossed: the least and the most of the boxes its field is drawn in, over every arm shown. */
  span() {
    let low = Infinity, high = -Infinity;
    for (const arm of this.view.arms) {
      const field = this.fieldOf(arm), room = field ? this.rooms.get(arm.run) : null, factor = this.view.unitScale?.(arm) ?? 1;
      if (!field || !room) continue;
      // Each box where the rule is drawn, or the scene in sight where it holds everywhere, in the first arm's length unit.
      const boxes = field.epochs.map((epoch) => (givenOf(epoch) ? boxOf(givenOf(epoch), room) : room));
      for (const box of boxes.length ? boxes : [room]) (low = Math.min(low, box.low[this.axis] * factor)), (high = Math.max(high, box.high[this.axis] * factor));
    }
    return Number.isFinite(low) ? [low, high] : null;
  }

  /** Where the slice crosses its axis: the visitor's place, else the middle of the field's boxes in the first arm. */
  sliceAt() {
    if (this.at !== null) return this.at;
    // The middle of every box a rule of the field is given in, in any arm shown (in the first arm's length unit); where
    // none is, the middle of the first arm's scene in sight.
    const arms = this.view.arms.filter((one) => this.fieldOf(one)), axis = this.axis;
    const boxes = arms.flatMap((arm) => this.fieldOf(arm).epochs.filter((epoch) => epoch.grid || epoch.rule?.region?.kind === "box").map((epoch) => { const box = boxOf(givenOf(epoch), null); return [box.low[axis], box.high[axis]].map((value) => value * (this.view.unitScale?.(arm) ?? 1)); }));
    const room = arms.length ? this.rooms.get(arms[0].run) : null, list = boxes.length ? boxes : room ? [[room.low[axis], room.high[axis]]] : [];
    return list.length ? (Math.min(...list.map((pair) => pair[0])) + Math.max(...list.map((pair) => pair[1]))) / 2 : 0;
  }

  /**
   * Made ready for the arms as they now stand (the lens calls it before it makes their scenes): each arm's scene in
   * sight, the scale's ends and the scale (the rule's own ends over every arm, with the range of a quantity sampled
   * from the field where one colours the bodies; or the visitor's), and each guest laid and painted. Nothing is read:
   * a rule is JSON alone, and the ranges are those the colour already read.
   */
  prepare() {
    this.rooms.clear();
    if (!this.id) return void (this.scale = null);
    const view = this.view, dark = Boolean(view.stage?.palette?.dark);
    let low = Infinity, high = -Infinity, count = 0, grid = false;
    for (const arm of view.arms) {
      const field = arm.run.fields?.get(this.id);
      if (!field) continue;
      const room = this.roomOf(arm, field);
      this.rooms.set(arm.run, room);
      // Every arm that states it sets the scale, also the one an overlay does not draw: the scale stays as the arms change places.
      const ends = ruleEnds(arm.run, field, room);
      count += ends.count;
      low = Math.min(low, ends.low);
      high = Math.max(high, ends.high);
      if (ends.grid) grid = true;
    }
    // A sampled quantity's range counts where it has ends: one of one number is read from the run's index, whose `count` of
    // values read is 0 (src/spatial/range.js), so what was found is told by its ends, never by its count.
    const colouring = view.colouring, sampled = colouring && this.shares(colouring.track) ? colouring.ranges.filter(hasEnds) : [];
    const rule = { low, high, count, grid: null };
    for (const range of sampled) (low = Math.min(low, range.low)), (high = Math.max(high, range.high)), (count += range.count);
    this.found = { rule, low, high, count, sampled: sampled.length ? colouring.track : null, grid };
    const first = view.arms.map((arm) => arm.run.fields?.get(this.id)).find(Boolean);
    const track = { id: `field:${this.id}`, label: first.label, unit: first.quantity?.unit ?? "1", declared: { origin: {} } };
    const ranges = this.ends ? [{ count: 1, low: this.ends[0], high: this.ends[1] }] : [{ count, low, high }];
    // Drawn as a volume, the field's scale is the water's amber (section 20.10), the slice's and the level's with it.
    this.scale = scaleOf(track, ranges, { dark, palette: view.stage?.palette ?? null, arms: [], stops: this.drawsAny("volume") ? WATER.stops[dark ? "dark" : "light"] : null });
    this.scale.legend = { ...this.scale.legend, said: this.scaleWords() };
    if (this.value === null && this.drawn.has("level")) this.value = this.middle();
    for (const arm of view.arms) {
      const field = this.fieldOf(arm), guest = field ? this.guestOf(arm, field) : null;
      if (!guest) continue;
      guest.draw(this.drawnIn(arm)); // the ways chosen, or the viewer's default for one this arm's field cannot take
      guest.opacity = this.opacity ?? this.opacityFor(field);
      guest.power = this.power; // the visitor's power, or null: the opening rule's (FieldGuest.opening)
      // How the volume is drawn: water that clears, or Eaten, as recorded, over its stretch, with the body chosen now.
      guest.way = this.way === "eaten" && this.eatenOffered() ? "eaten" : "water";
      guest.eatenChoice.stretch = this.eatStretch ?? "last";
      guest.eatenChoice.length = this.eatLength ?? EATEN.length;
      guest.series = view.series ?? null;
      guest.chosen = () => {
        const picked = parseId(view.selected), track = guest.eaten?.track;
        return picked?.entityId && picked.runId === arm.run.id && track && exchangesWith(track, picked.entityId) ? picked.entityId : null;
      };
      guest.source.asked = this.factor;
      guest.source.member = this.memberOf(field);
      guest.source.smooth = (this.between ?? "smooth") === "smooth"; // a grid of cells drawn smoothly, the view's own, unless the visitor asks for each cell's own
      guest.onRead = () => view.guestRead?.(); // the playhead shown again once a read is done (never waited for)
      // What the guest says of what it draws (a row being read, the time a picture is of) is the legend's: drawn again alone.
      // The field's words changed: the legend drawn again, and the card's lines of the field at the playhead written again
      // (its readout's rest), which at rest no frame writes (14 December 2026: "shown as at …, while the saved rows of the
      // time shown are being read" was left standing on the card once the read ended).
      guest.onSaid = () => (view.card?.readoutRest?.(view, view.player?.side ?? "at"), view.onLegend ? view.onLegend() : view.onChrome?.());
      guest.checks = view.checks ?? null; // a saved row is drawn only once its run's whole check holds it (spatial_checks.js)
      guest.playing = () => Boolean(view.player?.playing); // a read in flight runs to its end while the page plays (GridSource.request)
      guest.fetches = view.fetches ?? null;
      guest.speed = () => view.player?.speed ?? 0; // and the rows to come are read ahead, as many as its speed asks for
      guest.set({ room: this.rooms.get(arm.run), point: this.pointFor(arm), normal: sliceNormal(this.axis, this.turn), value: this.value });
      guest.paint(this.scale, dark);
    }
    for (const [run, guest] of [...this.guests]) if (!view.arms.some((arm) => arm.run === run && this.fieldOf(arm) === guest.field)) this.drop(run);
  }

  /**
   * The part chosen changed (SpatialLens.setSelection: a press, the card, ] and [, or none chosen): Eaten, as recorded,
   * takes it up at once in every arm that draws it, at rest as at a frame (section 20.11), and the picture is drawn again.
   */
  chosenChanged() {
    let drawn = false;
    for (const guest of this.guests.values()) drawn = guest.takeEaten() || drawn;
    if (drawn) this.view.stage?.invalidate?.();
  }

  /**
   * Whether a field on a grid is being read in some arm (a read in flight, or the look of loading or the picture drawn
   * last standing while it is read): the lens is not at rest, though nothing waits for it (section 18.9). A row its run's check has not held yet is the check's to wait for (spatial_checks.js, `pending`).
   */
  get busy() {
    for (const guest of this.guests.values()) if (guest.source.reading || guest.openingRead || guest.eaten?.reading || guest.eaten?.endsReading || ((guest.source.state.status === "loading" || guest.source.state.stale) && guest.source.state.why !== "checking")) return true;
    return false;
  }

  /**
   * The ways an arm draws the field shown: the ways chosen that its own field can take (the reader's fieldWays: a volume
   * only of a field with an epoch on a grid of more than one value along each axis), and in place of each it cannot, the
   * viewer's default for it, a slice. The choice is one for every arm (`drawn`); an arm that cannot take a way of it falls
   * back so, and its field's line says why (fallbackOf).
   */
  drawnIn(arm) {
    const ways = this.id ? fieldWays(arm.run.view, this.id) : null, out = new Set();
    for (const way of this.drawn) out.add(!ways || ways.includes(way) ? way : "slice");
    return out;
  }

  /** What an arm shown cannot take of the ways chosen, in the reader's words (drawnLeft), or null: said at its field's line. */
  fallbackOf(arm) {
    return this.id && arm.run.fields?.has(this.id) ? (drawnLeft({ field_id: this.id, drawn: [...this.drawn] }, arm.run.view)?.says ?? null) : null;
  }

  /** Whether any arm shown draws the field in a way (drawnIn): what the legend keys. */
  drawsAny(way) {
    return this.view.arms.some((arm) => this.fieldOf(arm) && this.drawnIn(arm).has(way));
  }

  /**
   * The legend's scale (spatial_legend.js): the field's own, or, drawn as Eaten, as recorded, Eaten's: its warm bar from
   * nothing to the end the cloud is drawn against now (every body's, or one body's: FieldVolume.eatenEnd), in the
   * exchange's unit; until its scale is read, the bar with no ends, said.
   */
  legendScale() {
    if (!(this.way === "eaten" && this.eatenOffered() && this.drawn.has("volume"))) return this.scale?.legend ?? null;
    const guest = [...this.guests.values()].find((one) => one.eaten), eaten = guest?.eaten, track = eaten?.track;
    const unit = track?.amount?.unit && track.amount.unit !== "1" ? track.amount.unit : "", end = guest?.drawings.get("volume")?.eatenEnd() ?? null;
    const gradient = `linear-gradient(90deg, ${EATEN.stops[0]}, ${EATEN.stops[1]}, ${EATEN.stops[2]})`;
    const label = `${track?.label ?? "Eaten, as recorded"}${eatenMember(guest)}, summed by cell`;
    const said = eaten?.ends?.unread ? "From nothing to the most met in the pictures drawn so far: the run's own scale could not be read, so the end rises as larger sums are met. The reader's sums, nothing worked out." : "From nothing to the end of the scale the cloud is drawn against now: the reader's sums, nothing worked out.";
    // An unread scale's end is marked on the key itself ("so far"), not only in the words under it.
    const most = eaten?.ends?.unread ? `${number(end)} so far` : number(end);
    return eaten?.ends && end ? { label, unit, gradient, ticks: [{ at: 0, text: "0" }, { at: 1, text: most }], marks: [], said } : { label, unit, gradient, ticks: [], marks: [], said: "Its scale is being read." };
  }

  /** Whether the field shown can be drawn as Eaten, as recorded: some arm's run records an exchange of it (section 20.11). */
  eatenOffered() {
    return Boolean(this.id) && this.view.arms.some((arm) => exchangeOfField(arm.run, this.id));
  }

  /** Whether the field shown can be drawn as a volume: an epoch of it on a grid of values on more than one layer along every axis. */
  volumeOffered() {
    return this.view.arms.some((arm) => (this.fieldOf(arm) ?? arm.run.fields?.get(this.id))?.epochs.some((epoch) => epoch.grid && epoch.grid.shape.every((n) => n > 1)));
  }

  /** Whether any arm's field shown has an epoch on a grid. */
  gridded() {
    return this.view.arms.some((arm) => this.fieldOf(arm)?.epochs.some((epoch) => epoch.grid));
  }

  /**
   * A volume's opacity where the visitor sets none, the picture's own: two over the thinnest side of its first grid's box
   * (thinnestOf), so that a line through the box across that side is about 86% opaque, and any other line through it
   * more: what is looked through decides it, not the box's diagonal, which in a thin chamber (56 by 40 by 10 um) left a
   * look down through it about a quarter opaque, and the field's range hardly seen (section 19.11).
   */
  opacityFor(field) {
    const thinnest = this.thinnestOf(field);
    return thinnest ? Number((2 / thinnest).toPrecision(3)) : 0.1;
  }

  /** The thinnest side of a field's first grid's box, in the run's length unit (a side of naught, one layer, left out); null where it has no grid. */
  thinnestOf(field) {
    const grid = field?.epochs.find((epoch) => epoch.grid)?.grid;
    if (!grid) return null;
    const box = gridBox(grid), sides = box.high.map((h, a) => h - box.low[a]).filter((side) => side > 0);
    return sides.length ? Math.min(...sides) : null;
  }

  /** The member drawn of a field that lists members: its place in the list (the visitor's, by its id), else the first. */
  memberOf(field) {
    const members = field.quantity?.members ?? [];
    return Math.max(0, members.findIndex((member) => member.member_id === this.member));
  }

  /** The middle of the scale: where a level surface is drawn until the visitor chooses its value. */
  middle() {
    const ends = this.ends ?? (hasEnds(this.found) ? [this.found.low, this.found.high] : null);
    return ends ? Number(((ends[0] + ends[1]) / 2).toPrecision(6)) : 0;
  }

  /** The slice's point in an arm's field frame: where it crosses its axis, at the middle of that arm's scene in sight in the other two. */
  pointFor(arm) {
    const room = this.rooms.get(arm.run), point = [0, 1, 2].map((n) => (room.low[n] + room.high[n]) / 2);
    point[this.axis] = this.sliceAt() / (this.view.unitScale?.(arm) ?? 1);
    return point;
  }

  guestOf(arm, field) {
    let guest = this.guests.get(arm.run);
    if (guest && guest.field !== field) this.drop(arm.run), (guest = null);
    if (!guest) this.guests.set(arm.run, (guest = new FieldGuest(arm.run, field)));
    return guest;
  }

  /** An arm's guest, for its scene: null where its run shows no field. */
  of(arm) {
    return this.fieldOf(arm) ? (this.guests.get(arm.run) ?? null) : null;
  }

  /** The slice moved or turned, or the level's value changed: each guest laid again, nothing made anew. */
  relay() {
    for (const arm of this.view.arms) {
      const guest = this.of(arm);
      guest?.set({ room: this.rooms.get(arm.run), point: this.pointFor(arm), normal: sliceNormal(this.axis, this.turn), value: this.value });
    }
  }

  drop(run) {
    this.guests.get(run)?.dispose();
    this.guests.delete(run);
  }

  release() {
    for (const run of [...this.guests.keys()]) this.drop(run);
    this.scale = null;
    this.found = null;
  }

  setTheme() {
    this.prepare();
  }

  /** How the scale's ends were found, in words, for the legend (rule 4: what stands behind it). */
  scaleWords() {
    const found = this.found, unit = this.scale?.unit ? ` ${this.scale.unit}` : "", arms = this.view.arms.length > 1 ? "of both runs" : "of the run";
    const precision = "The picture's colours are worked out by the graphics card in 32 bits; every number the view gives is the reader's own, in 64.";
    if (this.ends) return `Set by hand: ${number(this.ends[0])} to ${number(this.ends[1])}${unit}; a value past an end takes that end's colour. ${precision}`;
    if (!hasEnds(found)) return `The rule gives no value over the region in sight: it is drawn in the look of no value. ${precision}`;
    const sampled = found.sampled ? ` and the recorded ${found.sampled.label}` : "";
    // On a grid: the saved values' least and most at level 0, from the chunks' own (RunView.fieldRange), read and not
    // worked out, whichever level is drawn; of a field that lists members, every member's together.
    const members = this.view.arms.some((arm) => this.fieldOf(arm)?.quantity?.members?.length) ? " (every member's together, as the package's chunks give them)" : "";
    if (found.grid) return `From the least to the most saved at level 0${members}, read from the package's chunks and not worked out, whichever level is drawn${found.rule.count > found.rule.grid?.chunks ? ", with the least and the most the rules give over their boxes" : ""}, in every epoch ${arms}${sampled}: ${number(found.low)} to ${number(found.high)}${unit}. ${precision}`;
    return `From the least to the most the rule gives over the region in sight, in every epoch ${arms}${sampled}: ${number(found.low)} to ${number(found.high)}${unit}, read at the corners of each box by the reader's own call. ${precision}`;
  }

  /** What the page's address carries of the field: its id and each choice that is not the view's default, or null for none. */
  address() {
    if (!this.id) return null;
    const words = [this.id];
    if (!(this.drawn.size === 1 && this.drawn.has("slice"))) words.push(`drawn=${[...this.drawn].join("+")}`);
    if (this.axis !== 2) words.push(`across=${AXES[this.axis]}`);
    if (this.at !== null) words.push(`at=${this.at}`);
    if (this.turn) words.push(`turn=${this.turn}`);
    if (this.value !== null && this.drawn.has("level")) words.push(`value=${this.value}`);
    if (this.ends) words.push(`ends=${this.ends[0]}:${this.ends[1]}`);
    if (this.whose && this.view.comparing?.overlaid) words.push(`of=${this.whose}`);
    if (this.opacity !== null && this.drawn.has("volume")) words.push(`opacity=${this.opacity}`);
    if (this.power !== null && this.drawn.has("volume")) words.push(`power=${this.power}`);
    if (this.way === "eaten" && this.drawn.has("volume")) words.push("way=eaten", ...(this.eatStretch === "all" ? ["stretch=all"] : this.eatLength !== null ? [`last=${this.eatLength}`] : []));
    if (this.factor !== null) words.push(`factor=${this.factor}`);
    if (this.member !== null) words.push(`member=${this.member}`);
    if (this.along !== null) words.push(`along=${this.along}`);
    if (this.between !== null) words.push(`between=${this.between}`);
    return words.join(";");
  }

  /**
   * The timeline's marks of the field's epochs: where an epoch of the field shown begins or ends inside the run, on the
   * playhead's clock (each arm's own time lined up, where the runs are), each named by its arm and its epochs. The same
   * list while nothing of it changes, so that the timeline draws it once.
   */
  marks() {
    if (!this.id) return null;
    const view = this.view, found = [];
    for (const arm of view.arms) {
      const field = arm.run.fields?.get(this.id);
      if (!field || (view.comparing?.overlaid && arm.run.id !== this.ofRun())) continue;
      const times = new Map();
      for (const epoch of field.epochs) {
        for (const [time, words] of [[epoch.start_s, `${epoch.epoch_id} begins`], [epoch.end_s, `${epoch.epoch_id} ends`]]) {
          if (time === null || !(time > arm.run.start && time < arm.run.end)) continue;
          times.set(time, [...(times.get(time) ?? []), words]);
        }
      }
      for (const [time, words] of times) found.push({ time: view.lining.playheadOf(arm.k, time), title: `${field.label}${view.arms.length > 1 ? ` in ${arm.label}` : ""}: ${words.join(", ")} at ${number(time)} s` });
    }
    const key = JSON.stringify(found);
    if (key !== this.marked.key) this.marked = { key, marks: found };
    return this.marked.marks;
  }

  /** In an arm, the field's epoch and rule at the playhead, in words: "<epoch>: <rule> · origin: <origin>", or why there is none. */
  nowWords(arm) {
    const field = arm.run.fields?.get(this.id);
    if (!field) return `${arm.label} states no field “${this.offered().find((item) => item.id === this.id)?.label ?? this.id}”.`;
    const { time, side } = this.view.readAt(arm), epoch = epochOf(arm.run, field, time, side);
    // Read at each frame by the card: written once for each epoch of each field, and kept.
    const said = (this.said ??= new WeakMap()), key = epoch ?? field;
    if (epoch?.grid) return this.gridWords(arm, field, epoch);
    if (!said.has(key)) said.set(key, epoch ? `Epoch “${epoch.epoch_id}”: ${ruleWords(epoch.rule, field.quantity?.unit, arm.run.view.coordinates.length_unit)}. Origin: ${ruleOrigin(epoch.rule?.origin)}` : "No epoch of the field holds this time: it has no value anywhere, and the slice is drawn in the look of no value.");
    return said.get(key);
  }

  /**
   * An arm's epoch on a grid at the playhead, in words: the grid (its cells or nodes, how values lie between them), the
   * level read, the saved time or the blend between two, or why nothing is drawn, and its origin. Written again only
   * where what the picture shows changed (its key, its status, the saved times), never at a frame of a blend.
   */
  gridWords(arm, field, epoch) {
    const guest = this.of(arm), state = guest?.source.state ?? { status: "none" }, grid = epoch.grid, length = arm.run.view.coordinates.length_unit;
    const key = `${epoch.epoch_id}|${state.status}|${guest?.source.key}|${state.how}|${state.sampleTime}|${state.nextTime}|${state.shownAs}|${state.why}|${guest?.source.factor}|${state.stale ? `${state.heldAt}|${state.heldSide}` : ""}`;
    const held = (this.gridSaid ??= new WeakMap()).get(arm.run);
    if (held?.key === key) return held.words;
    const cells = `${grid.shape.join(" by ")} ${grid.values_at === "cell" ? "cells" : "nodes"} of ${grid.spacing.map(number).join(" by ")} ${length} from ${three(grid.low)} ${length}`;
    const between = grid.values_at === "cell" ? "each cell's value its own, nothing blended between cells" : grid.between === "linear" ? "blended between its nodes, as the run states (linear)" : "known at its nodes only (sample_only): each node's value drawn about it, nothing blended";
    const when = state.stale ? staleWords(state) : state.why === "checking" ? "being checked: its saved row is drawn once the reader's whole check of the run has held it" : state.why === "refused" ? "not drawn: the reader's whole check refused the run" : state.status === "loading" ? "being read" : state.status === "none" ? `no value now: ${stopped(state.reason ?? state.why ?? "none")}` : state.shownAs !== undefined ? `as saved at ${number(state.shownAs)} s, shown until its next saved time: kept at its saved samples only, it has no value between them` : state.how === "interpolated" ? `blended between its saved times ${number(state.sampleTime)} s and ${number(state.nextTime)} s by the track's policy` : state.how === "held" ? `held from its saved time ${number(state.sampleTime)} s by the track's policy` : `as saved at ${number(state.sampleTime)} s`;
    const level = guest ? levelWords(grid, guest.source.factor) : "";
    // The origin the package declares on the track that saves the field.
    const origin = (arm.run.view?.tracks ?? []).find((track) => track.kind === "field" && track.field_id === field.field_id)?.origin;
    const words = `Epoch “${epoch.epoch_id}”: on a grid of ${cells}, ${between}; ${when}; read at ${level}. Origin: ${ruleOrigin(origin)}`;
    this.gridSaid.set(arm.run, { key, words });
    return words;
  }

  /** Why an arm draws no level surface now, in words, or null where it draws one (or none is asked for). */
  levelWords(arm) {
    const guest = this.of(arm), level = guest?.drawings.get("level");
    if (!level) return null;
    if (level.found.kind === "jump") return `In a step the field jumps from ${number(level.rule.below)} to ${number(level.rule.above)} across its plane, with no level between: the plane is drawn as a jump, hatched, each face in its own value's colour.`;
    return level.found.kind === "none" || !level.mesh.visible ? `No level surface: ${level.found.why}.` : null;
  }

  dispose() {
    this.release();
  }
}

/**
 * What the legend says of a field drawn: { items, notes }, or null where none is. Its scale is the field's (the lens's
 * legend takes it), with how its ends were found.
 */
/**
 * The legend's lines of the water (section 20.10): how opaque it is drawn, by what power of its level, and why that power
 * (the visitor's, or how the field starts, read from its first saved row); and that it is drawn thinner close up. `states`
 * are the arms whose field is on a grid ({ arm, guest }).
 */
export function waterWords(fields, states) {
  const volumes = states.map(({ guest }) => guest.drawings.get("volume")).filter(Boolean), powers = [...new Set(volumes.map((volume) => volume.power()).filter((power) => power !== null))];
  const lines = [];
  if (!powers.length) lines.push("How the field starts is being read from its first saved row: the water is drawn once it is.");
  for (const power of powers) {
    const opening = fields.power === null ? volumes.find((volume) => volume.power() === power)?.guest.opening : null;
    const why = fields.power !== null
      ? "the visitor's"
      : opening?.starts === "full" || opening?.starts === "ramp" || opening?.starts === "patch"
        ? `the view's own for a field that starts ${opening.starts === "full" ? "full" : opening.starts === "ramp" ? "as a ramp" : "as a patch"}: ${Math.round(100 * opening.share)}% of its first saved row is at least half that row's most (read at ${opening.factor > 1 ? `level ${Math.log2(opening.factor)}, the coarsest the reader has` : "level 0"}, a rule of the picture)`
        : opening?.starts === "nothing"
          ? "the view's own: the field starts at nothing"
          : `the view's own${opening?.why ? `, its first saved row unread (${opening.why})` : ""}`;
    lines.push(power === 0
      ? `The water is drawn as opaque wherever it has a value, whatever its level (${why}).`
      : `The water is drawn as opaque as its level to the power ${power}, its level a value's share of the scale's most, so that where it is used it clears: where a quarter is gone it is ${Math.round(100 * 0.75 ** power)}% as opaque. The power is ${why}; the picture's own, no amount.`);
  }
  lines.push(`Near the eye the water is drawn thinner, from ${Math.round(100 * WATER.near.floor)}% of its opaqueness at the eye to all of it${nearFar(fields, states)}; close up, a line of sight takes less water, at the closest no more than ${Math.round(100 * thinWater(0).most)}%, and less of it lies over a body, so that the cells near the eye keep their own colours and the water further off its own: the picture's own.`);
  return lines;
}

/** How far from the eye the volume is drawn whole (WATER.near.length of the box's thinnest side), in the run's unit, for the legend. */
function nearFar(fields, states) {
  const field = states[0]?.guest.field, side = field ? fields.thinnestOf(field) : null, unit = states[0]?.arm.run.view?.coordinates?.length_unit ?? "";
  return side ? ` ${number(WATER.near.length * side)} ${unit} away (half the box's thinnest side)` : " some way off";
}

/**
 * The legend's lines of Eaten, as recorded (section 20.11): what is summed, from what, over what stretch, on what scale,
 * and how the chosen body's stands apart; or that it is being read. `states` as waterWords'.
 */
/** The member Eaten is drawn of, for a field that lists members, in words (", of “Second”"), else nothing. */
export function eatenMember(guest) {
  const members = guest?.field?.quantity?.members ?? [], member = members[guest?.eatenChoice?.member ?? 0];
  return members.length > 1 && member ? `, of “${member.label ?? member.member_id}”` : "";
}

export function eatenWords(fields, states) {
  const guests = states.map(({ guest }) => guest).filter((guest) => guest.eaten), guest = guests[0];
  if (!guest) return ["Eaten, as recorded: the run's exchange of this field is being read."];
  const track = guest.eaten.track, unit = track.amount?.unit && track.amount.unit !== "1" ? ` ${track.amount.unit}` : "", ends = guest.eaten.ends;
  const way = track.amount?.positive === "from_field" ? "took from" : "gave to";
  const over = guest.eatenChoice.stretch === "all" ? "the whole run so far" : `the last ${number(guest.eatenChoice.length)} s before the playhead`;
  const lines = [`Eaten, as recorded: what every body ${way} the field, the exchange “${track.label ?? track.track_id}”${eatenMember(guest)}, summed by cell over ${over}, from the run's own rows: nothing worked out and nothing spread; between two saved rows the picture holds.`];
  // Not drawn at this time, and why (a stretch the reader will not read, or cannot sum as one).
  const state = guest.eaten.state;
  if (state.status === "none" && state.reason) lines.push(`Not drawn at this time. ${state.reason}`);
  if (!ends) lines.push(`Its scale is being read (the most any cell takes over ${guest.eatenChoice.stretch === "all" ? "the whole run" : "any such stretch"}, and the most one body takes): the cloud is drawn once it is.`);
  else if (ends.unread) {
    // The run's scale unread: the picture's own most, said, never a number given as the run's.
    lines.push(`Its scale could not be read from the run (${ends.unread}), so the cloud is drawn against the most met in the pictures drawn so far (${number(ends.group)}${unit}), to the power ${EATEN.power}: the end rises as larger sums are met and does not fall, so a colour seen before it rose stood for less than the same colour now. The picture's own, no amount.`);
    const chosen = guest.eatenChoice.chosen ? (guest.run.entities.get(guest.eatenChoice.chosen)?.label ?? guest.eatenChoice.chosen) : null;
    if (chosen) lines.push(`The body chosen, ${chosen}, is drawn in blue against its own most in the pictures drawn so far (${number(ends.own ?? 0)}${unit}), every other body's lighter, in the warm scale.`);
  } else {
    const stretch = guest.eatenChoice.stretch === "all" ? "the whole run" : "any such stretch";
    lines.push(`How opaque and how deep a colour a cell is drawn follows its sum against the scale's end, to the power ${EATEN.power}: the most any cell takes over ${stretch}, every body together (${number(ends.group)}${unit}); with a body chosen or the picture close, the most one body takes (${number(ends.body)}${unit}, the middle of the ${ends.bodies} bodies' own), so that one body's track is seen. The picture's own, no amount.`);
    const chosen = guest.eatenChoice.chosen ? (guest.run.entities.get(guest.eatenChoice.chosen)?.label ?? guest.eatenChoice.chosen) : null;
    if (chosen && ends.ownUnread) lines.push(`The body chosen, ${chosen}, is drawn in blue on one body's scale (${number(ends.body)}${unit}): its own could not be read (${ends.ownUnread}). Every other body's is lighter, in the warm scale.`);
    else if (chosen && ends.ownRead) lines.push(`The body chosen, ${chosen}, is drawn in blue on its own scale (${number(ends.own ?? 0)}${unit}), every other body's lighter, in the warm scale.`);
    else if (chosen) lines.push(`The body chosen, ${chosen}, is drawn in blue on one body's scale (${number(ends.body)}${unit}) while its own is being read, every other body's lighter, in the warm scale.`);
  }
  // As the water is (section 20.10, item 5): thinner near the eye, and capped close up.
  lines.push(`Near the eye the cloud is drawn thinner, as the water is, from ${Math.round(100 * WATER.near.floor)}% of its opaqueness at the eye to all of it${nearFar(fields, states)}; close up, a line of sight takes less of it, at the closest no more than ${Math.round(100 * thinWater(0).most)}%: the picture's own.`);
  return lines;
}

export function fieldLegend(view) {
  const fields = view.fields;
  if (!fields?.id || !fields.scale) return null;
  const shown = view.arms.filter((arm) => fields.of(arm)), first = shown[0] ? fields.fieldOf(shown[0]) : null;
  if (!first) return null;
  const everywhere = shown.some((arm) => fields.fieldOf(arm).epochs.some((epoch) => epoch.rule?.region?.kind === "everywhere"));
  // The keys of a level surface by the forms the field's epochs have (the legend is built when a choice changes, not
  // at each time): a gradient's level, where one is not zero, and a step's plane.
  const forms = new Set(shown.flatMap((arm) => fields.fieldOf(arm).epochs.map((epoch) => (epoch.rule?.form === "gradient" && !epoch.rule.gradient.some((part) => part !== 0) ? "flat" : epoch.rule?.form))));
  const level = fields.drawn.has("level");
  // A field with an epoch on a grid: its own keys and notes (gridLegend), the rule's kept for its epochs by rules.
  const grids = shown.flatMap((arm) => fields.fieldOf(arm).epochs.filter((epoch) => epoch.grid).map((epoch) => ({ arm, epoch })));
  if (grids.length) return gridLegend(view, shown, first, grids, forms, everywhere);
  const items = [
    ...(fields.drawsAny("slice") ? [{ label: `${first.label}: a slice, coloured by the rule's value`, swatch: "sp-field-slice", passive: true }] : []),
    ...(level && forms.has("gradient") ? [{ label: `Where it is ${number(fields.value)}${unitWords(first.quantity?.unit)}: a level surface`, swatch: "sp-field-level", passive: true }] : []),
    ...(level && forms.has("step") ? [{ label: "A step's plane: a jump, hatched, not a level", swatch: "sp-field-jump", passive: true }] : []),
    // The look of no value, keyed once: the colour's own key says it where a quantity colours the bodies too.
    ...(view.colouring ? [] : [{ label: "No value here", swatch: "sp-blank", passive: true }]),
  ];
  const notes = [
    `${first.label} is drawn from its rule, epoch by epoch: at an epoch's first instant the picture changes to the next rule, with nothing blended between them.`,
    ...(everywhere ? ["A rule that holds everywhere has no edge: it is drawn over the scene in sight, which is all the picture shows of it."] : []),
    "A rule given in a box is drawn in its box alone; outside it, and outside every epoch, the field has no value, and is drawn in the look of no value or not at all.",
    "No volume is drawn: nothing in the picture is a fog whose opacity could pass for an amount.",
    ...(view.comparing?.overlaid ? [`In one space one run's field is drawn at a time: this is ${view.arms.find((arm) => arm.run.id === fields.ofRun())?.label}'s.`] : view.arms.length > 1 ? ["Both runs' fields are drawn on one scale."] : []),
    "A press on the slice or a level surface gives the reader's own value there.",
  ];
  return { items, notes };
}

/**
 * The legend of a field with an epoch on a grid (fieldLegend): what each drawing is, the level read (which a coarser one
 * is: the packager's, never the recording), how values lie between the grid's places and between saved times, a
 * volume's opacity said to be the picture's own and no amount, and the rule's notes for its epochs by rules. Built when a
 * choice changes or what the picture shows changes (its level, a time it was saved at): not at a frame.
 */
/**
 * A field's picture drawn last, standing while the saved rows of the time shown are read or not yet held by the run's
 * whole check (GridSource.stale): said with the time it is of, never as the time shown's. `whole`: the legend's sentence.
 */
export function staleWords(state, { whole = false } = {}) {
  const at = `${number(state.heldAt)} s${state.heldSide === "before" ? ", just before" : ""}`;
  const why = state.why === "checking" ? "not yet held by the reader's whole check" : "being read";
  return whole ? `The field shown is as at ${at}: the saved rows of the time shown are ${why}, and it is drawn at that time once they are held. The bodies are placed at the time shown meanwhile.` : `shown as at ${at}, while the saved rows of the time shown are ${why}`;
}

function gridLegend(view, shown, first, grids, forms, everywhere) {
  const fields = view.fields, unit = unitWords(first.quantity?.unit), rules = shown.some((arm) => fields.fieldOf(arm).epochs.some((epoch) => epoch.rule));
  const states = shown.map((arm) => ({ arm, guest: fields.of(arm) })).filter((item) => item.guest?.epoch?.grid);
  const cells = grids.some(({ epoch }) => epoch.grid.values_at === "cell"), linear = grids.some(({ epoch }) => epoch.grid.between === "linear"), nearest = grids.some(({ epoch }) => epoch.grid.values_at === "node" && epoch.grid.between !== "linear");
  const items = [
    // The keys take the scale in use (sections 20.10, 20.11): the water's amber where the field is drawn as a volume (its
    // slice and level surface with it), Eaten's warm scale for Eaten, the page's blue otherwise.
    ...(fields.drawsAny("slice") ? [{ label: `${first.label}: a slice, coloured by its saved values${cells && (fields.between ?? "smooth") === "smooth" ? ", blended between the cells' middles" : ""}`, swatch: fields.drawsAny("volume") ? "sp-field-slice-water" : "sp-field-slice", passive: true }] : []),
    ...(fields.drawn.has("volume") ? [fields.way === "eaten" && fields.eatenOffered() ? { label: "Eaten, as recorded: the bodies' uptake, summed by cell; how opaque is the picture's own", swatch: "sp-field-eaten", passive: true } : { label: "Water that clears: as opaque as its level to a power, the picture's own, no amount", swatch: "sp-field-water", passive: true }] : []),
    ...(fields.drawn.has("level") ? [{ label: `Where it is ${number(fields.value ?? 0)}${unit}: a level surface${cells || nearest ? ", along cell faces" : ""}`, swatch: fields.drawsAny("volume") ? "sp-field-level-water" : "sp-field-level", passive: true }] : []),
    ...(view.colouring ? [] : [{ label: "No value here", swatch: "sp-blank", passive: true }]),
    ...(states.some((item) => item.guest.source.state.status === "loading" && item.guest.source.state.why !== "checking") ? [{ label: "Being read", swatch: "sp-field-loading", passive: true }] : []),
    // A saved row its run's whole check has not held yet (spatial_checks.js): the same look of loading, said so.
    ...(states.some((item) => item.guest.source.state.why === "checking" && !item.guest.source.state.stale) ? [{ label: "Being checked: drawn once the run's check holds it", swatch: "sp-field-loading", passive: true }] : []),
    // The picture drawn last, standing while the time shown is read or checked (GridSource.stale): said with its time.
    ...(states.some((item) => item.guest.source.state.stale) ? [{ label: "Shown as at an earlier time, said below, until the time shown is held", swatch: "sp-field-slice", passive: true }] : []),
  ];
  const notes = [
    `${first.label} is drawn from its saved values${rules ? ", and from its rule in an epoch given by one" : ""}: nothing is drawn where the grid gives no value, outside it, or where the run masks a value or leaves the medium out.`,
    // A grid of cells: each cell its own value's colour (the visitor's choice), or blended between the cells' middles, the
    // view's own (section 19.11), said with what a press gives and the choice that shows each cell's own.
    ...(cells && (fields.between ?? "smooth") === "cells" ? ["Each cell is drawn in its own value's colour: nothing is blended between cells."] : []),
    ...(cells && (fields.between ?? "smooth") === "smooth" ? [`Between the cells' middles the ${fields.drawn.has("volume") && fields.drawsAny("slice") ? "slice and the volume are" : fields.drawn.has("volume") ? "volume is" : "slice is"} blended from the cells about each place: the picture's own, each value between those cells' own and never past them${fields.drawn.has("level") ? " (the level surface stays along cell faces)" : ""}. A press gives the reader's own value of the cell; each cell drawn in its own value, as saved, is one choice away (“Between cells” on the card).`] : []),
    ...(linear ? ["Between nodes the run says the field is linear: the picture blends the eight nodes about each place, on the graphics card."] : []),
    ...(nearest ? ["A value kept at its nodes only is known at its node and nowhere else: each node's value is drawn about it, nothing blended, and a probe between nodes gives none."] : []),
    ...states.map(({ arm, guest }) => `${view.arms.length > 1 ? `${arm.label}: ` : ""}${levelNote(guest.epoch.grid, guest.source.factor, guest.source.over, guest.source.asked)}`),
    ...states.filter((item) => item.guest.source.state.stale).map(({ arm, guest }) => `${view.arms.length > 1 ? `${arm.label}: ` : ""}${staleWords(guest.source.state, { whole: true })}`),
    ...states.filter((item) => item.guest.source.state.shownAs !== undefined).map(({ arm, guest }) => `${view.arms.length > 1 ? `${arm.label}: ` : ""}Kept at its saved samples only, the field has no value between them: what is shown is as saved at ${number(guest.source.state.shownAs)} s.`),
    "Between two saved times the picture follows the track's policy: blended where the run says it is linear and the times are no further apart than it allows, held where it says held, and no value past its largest gap.",
    ...(states.some((item) => item.guest.source.state.why === "checking") ? ["A saved row is drawn only once the reader's whole check of its run has held it (its chunks read and finite, its mask, its least and most, its levels made again): until then the picture drawn last of rows it held stands there, said with the time it is of, or, where none was drawn, the look of loading (the volume and the level surface then draw nothing), never the look of no value; the bodies are placed meanwhile."] : []),
    ...(fields.drawn.has("volume") ? [`How opaque each value is drawn in the volume is the picture's own, ${number(fields.opacity ?? fields.opacityFor(first))} for each ${view.arms[0].run.view.coordinates.length_unit} of the line of sight, the visitor's to change: it is no amount, and no fog the run recorded. Nothing is probed in a volume.`] : []),
    // Water that clears (section 20.10): what was strengthened, by what power, and why that power; thin water close up.
    ...(fields.drawn.has("volume") ? (fields.way === "eaten" && fields.eatenOffered() ? eatenWords(fields, states) : waterWords(fields, states)) : []),
    // Cells in a cloud (section 20.3): what the picture changed so that the bodies are seen, said.
    ...(fields.drawn.has("volume") && (fields.drawn.has("slice") || fields.drawn.has("level") || view.arms.some((arm) => arm.scene?.body?.model)) ? [`What lies in the volume is seen in it: the cloud in front of a body, a slice or a level surface is held light, at most ${Math.round(100 * OVER_BODY)}% of it, each body's envelope taken as opaque, and the threads and hairs are drawn over the cloud. The picture's own, so that what lies in it is seen.`] : []),
    // Where the visitor sets none: what it is chosen by (section 19.11).
    ...(fields.drawn.has("volume") && fields.opacity == null && fields.thinnestOf(first) ? [`Unless the visitor sets it, it is two over the box's thinnest side, ${number(fields.thinnestOf(first))} ${view.arms[0].run.view.coordinates.length_unit}, so that a line across that side is about 86% opaque and any other line through the box more.`] : []),
    ...(everywhere ? ["A rule that holds everywhere has no edge: it is drawn over the scene in sight, which is all the picture shows of it."] : []),
    ...(view.comparing?.overlaid ? [`In one space one run's field is drawn at a time: this is ${view.arms.find((arm) => arm.run.id === fields.ofRun())?.label}'s.`] : view.arms.length > 1 ? ["Both runs' fields are drawn on one scale."] : []),
    "A press on the slice or a level surface gives the reader's own value there, at level 0.",
  ];
  void forms;
  return { items, notes };
}

export const FIELD_STYLES = `
.swatch-sp-field-volume{background:radial-gradient(circle at 40% 40%,color-mix(in srgb,#256abf 70%,transparent),color-mix(in srgb,#6da7ec 25%,transparent))}
.swatch-sp-field-water{background:radial-gradient(circle at 40% 40%,color-mix(in srgb,#ff8c1a 80%,transparent),color-mix(in srgb,#ffe0a0 35%,transparent))}
.swatch-sp-field-eaten{background:radial-gradient(circle at 40% 40%,color-mix(in srgb,#d4145a 75%,transparent),color-mix(in srgb,#ff9a2e 45%,transparent) 60%,color-mix(in srgb,#ffe7b0 25%,transparent))}
.swatch-sp-field-slice-water{background:linear-gradient(90deg,#ffe0a0,#ffb45c,#ff8c1a)}
.swatch-sp-field-level-water{background:linear-gradient(90deg,transparent 0 30%,var(--fg) 30% 36%,#ff8c1a 36% 100%)}
.swatch-sp-field-loading{background:repeating-linear-gradient(45deg,#cdd2d8 0 3px,#eef1f4 3px 6px)}
.swatch-sp-field-slice{background:linear-gradient(90deg,#6da7ec,#256abf,#0d366b)}
.swatch-sp-field-level{background:linear-gradient(90deg,transparent 0 30%,var(--fg) 30% 36%,#256abf 36% 100%)}
.swatch-sp-field-jump{background:repeating-linear-gradient(135deg,var(--fg) 0 1.5px,transparent 1.5px 5px),linear-gradient(90deg,#6da7ec 0 50%,#0d366b 50%)}
.sp-field-now{margin:0;font-size:12px;line-height:1.35;color:var(--muted)}
.sp-field-drawn{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 4px}
.sp-field-drawn .pill-button{font-size:12px;padding:3px 10px}
.sp-field-drawn .pill-button[aria-pressed="true"]{background:color-mix(in srgb,var(--fg) 12%,transparent)}
.sp-field-slider{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:6px;font-size:12px}
.sp-field-slider input[type=range]{width:100%;min-width:0}
.sp-field-slider output{font-variant-numeric:tabular-nums;min-width:5.5em;text-align:right}
.sp-field-ends{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px}
.sp-field-ends input,.sp-field-value input{width:6.5em}
.sp-field-along{display:grid;gap:4px;margin:4px 0}
.sp-field-along .pill-button{font-size:12px;padding:3px 10px;justify-self:start;text-align:left}
.sp-field-along-chart{margin:0;padding:4px 6px;border:1px dashed var(--line);border-radius:6px}
.sp-field-opacity output{min-width:9em}
`;
