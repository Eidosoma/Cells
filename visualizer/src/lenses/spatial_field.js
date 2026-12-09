// A field given by a rule, drawn in the spatial replay's view (src/lenses/spatial.js; docs/spatial_replay_v2/FIELDS.md,
// "How the view would draw it" and "What the view must never draw"; VIEWER_AND_PACKAGER.md, section 12): the level of
// a medium around the moving bodies, as the run states it, rule by rule, epoch by epoch.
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
//                           two values, hatched), never as a level; for a uniform field, none, and the card says why
//   the words     what the card, the legend and a probe say of a rule (ruleWords, fieldLegend)
//
// What is drawn, and what never is.
//   - Nothing outside a region: the polygon of a slice or a level surface is the plane cut to the epoch's box, worked
//     out in 64 bits; a rule that holds everywhere is drawn over the scene in sight (what the run's shapes pass through,
//     with room about it: the lens's `sightOf`), and the legend says that it has no edge. Outside every epoch (or
//     outside the run) the slice is drawn over the scene in sight in the look of no value, never in a colour of the scale.
//   - Nothing between epochs: the epoch at a time is the reader's own (epochAt, on the playhead's side), so the picture
//     changes at an epoch's first instant, from one rule to the next, with no blend.
//   - No fog: no volume is drawn, so none of its opacity can pass for an amount.
//   - The picture and the number. The card works a slice's colours out in 32 bits; every number the view shows (a probe,
//     the legend's ends, the card's words) is the reader's own, `run.field`, in 64 bits. The legend says so.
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
import { BLANK } from "./spatial_finish.js";
import { scaleOf } from "./spatial_colour.js";
import { hasEnds } from "../spatial/range.js";
import { fieldId as probeId } from "./spatial_ids.js";
import { number, stopped } from "./spatial_words.js";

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

/** The box an epoch's rule is drawn in: its own, or for a rule that holds everywhere, the scene in sight (`room`). */
export const boxOf = (rule, room) => (rule.region?.kind === "box" ? { low: rule.region.low, high: rule.region.high } : room);

/**
 * The least and the most a field's rules give over the boxes they are drawn in (each box's own, or `room` where a rule
 * holds everywhere), in every epoch: { low, high, count, reads }, read at each box's corners by the reader's own call
 * (`run.field`), each in its epoch. `count` is how many values were stated. A rule's least and most over a box are at its
 * corners (the module's head); a step's two values are both met where its plane crosses the box, and the corners say so.
 */
export function ruleEnds(run, field, room) {
  let low = Infinity, high = -Infinity, count = 0;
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
  return { low, high, count };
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
vec3 spField() {
  vec3 d = vSpField + uSpShift;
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
    this.uniforms = { uSpForm: { value: 0 }, uSpA: { value: 0 }, uSpB: { value: 0 }, uSpVec: { value: new T.Vector3() }, uSpShift: { value: new T.Vector3() }, uSpMap: { value: new T.Vector2(0, 0.5) }, uSpTable: { value: this.table }, uSpBlankA: { value: new T.Color() }, uSpBlankB: { value: new T.Color() }, uSpBand: { value: 1 } };
    this.material = fieldMaterial(SLICE_COMMON, "spField()", "sp-field-slice");
    Object.assign(this.material.userData.field, this.uniforms);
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
    u.uSpForm.value = !rule ? 0 : rule.form === "uniform" ? 1 : rule.form === "gradient" ? 2 : rule.form === "step" ? 3 : 0;
    if (rule?.form === "uniform") u.uSpA.value = rule.value;
    if (rule?.form === "gradient") (u.uSpA.value = rule.value), u.uSpVec.value.fromArray(rule.gradient);
    if (rule?.form === "step") (u.uSpA.value = rule.below), (u.uSpB.value = rule.above), u.uSpVec.value.fromArray(rule.normal);
    // The distance from the rule's own point to the guest's base, in 64 bits, given the card once: d = (p - base) + shift.
    if (rule?.at) u.uSpShift.value.set(base[0] - rule.at[0], base[1] - rule.at[1], base[2] - rule.at[2]);
    this.lay(epoch);
  }

  /** The slice's plane cut to its box: the epoch's own, or the scene in sight where its rule holds everywhere or there is none. */
  lay(epoch = this.guest.epoch) {
    const guest = this.guest, box = epoch?.rule ? boxOf(epoch.rule, guest.room) : guest.room;
    this.shown = this.polygon.lay(box ? cutBox(box, guest.slicePoint, guest.sliceNormal) : null, guest.base);
    this.mesh.visible = this.edge.visible = this.shown;
    this.uniforms.uSpBand.value = guest.band;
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
    this.found = { kind: "none", why: null }; // what the level is in the epoch shown
    this.scale = null;
  }

  get materials() {
    return [this.flat, this.jump, this.edge.material];
  }

  setEpoch(epoch) {
    this.lay(epoch);
  }

  /** The level surface of the epoch's rule at the guest's value, cut to the epoch's box; its colour from the scale. */
  lay(epoch = this.guest.epoch) {
    const guest = this.guest, rule = epoch?.rule ?? null;
    this.found = !rule ? { kind: "none", why: "no epoch of the field holds this time" } : guest.value === null && rule.form === "gradient" ? { kind: "none", why: "no value is chosen" } : levelOf(rule, guest.value ?? 0, boxOf(rule, guest.room), guest.unit);
    const drawn = this.found.kind !== "none" && this.polygon.lay(this.found.polygon, guest.base);
    if (this.found.kind !== "none" && !drawn) this.found = { ...this.found, why: this.found.kind === "level" ? `the field is never ${number(guest.value)}${unitWords(guest.unit)} in its region in this epoch` : "the step's plane does not cross the box it is drawn in" };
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
    if (this.found.kind === "level") {
      scale.linear(this.guest.value, rgb, 0);
      this.flat.color.setRGB(rgb[0], rgb[1], rgb[2]);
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
    for (const material of this.materials) material.dispose();
  }
}

/** The ways a field is drawn, by the name the card and the address give each. */
export const DRAWINGS = Object.freeze({ slice: FieldSlice, level: FieldLevel });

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
    this.pose = { position: new T.Vector3(), quaternion: new T.Quaternion() };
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

  fit() {
    return false;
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

  /** A press on a drawing, at a point of the picture: the probe's id, by the place in the field's frame (64 bits). */
  probe(point) {
    const local = this.group.worldToLocal(point.clone());
    return probeId(this.run.id, this.field.field_id, [local.x + this.base[0], local.y + this.base[1], local.z + this.base[2]]);
  }

  /** What is drawn of each drawing now, for a check: { slice: polygon, level: { kind, polygon } }. */
  drawn() {
    const slice = this.drawings.get("slice"), level = this.drawings.get("level");
    return { epoch: this.epoch?.epoch_id ?? null, slice: slice?.shown ? slice.polygon.drawn : null, level: level ? { kind: level.found.kind, why: level.found.why ?? null, polygon: level.mesh.visible ? level.polygon.drawn : null } : null };
  }

  dispose() {
    for (const drawing of this.drawings.values()) drawing.dispose();
    this.drawings.clear();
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
    this.drawn = new Set(["slice"]); // how it is drawn: the names of DRAWINGS
    this.axis = 2; // the slice is across z, unless the visitor turns it to another axis
    this.at = null; // where it crosses its axis, in the first arm's length unit; null: the middle of the scene in sight
    this.turn = 0;
    this.value = null; // the level surface's value; null: the middle of the scale
    this.ends = null; // the visitor's ends of the scale, or null: the rule's own
    this.whose = null; // in one space, whose field is drawn (a run's id; null: the first arm's)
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
        if (parsed.unknown.length) this.refusal = `The address's ${parsed.unknown.map((item) => JSON.stringify(item)).join(", ")} ${parsed.unknown.length > 1 ? "are" : "is"} not read: the field is drawn as the view would draw it.`;
      }
    }
    if (!this.id) this.release();
    return this.key() !== before || this.refusal !== said;
  }

  /** The runs shown are read (or others are shown): a field asked for meanwhile is taken up, and guests of runs no longer shown are let go. */
  settle() {
    for (const run of [...this.guests.keys()]) if (!this.view.arms.some((arm) => arm.run === run)) this.drop(run);
    const wanted = this.wanted ?? (this.id ? { id: this.id, drawn: null, axis: null, at: null, turn: null, value: null, ends: null, of: null, unknown: [] } : null);
    this.wanted = null;
    this.id = null;
    if (wanted) this.choose(wanted, true);
  }

  key() {
    return this.id ? `${this.id}|${[...this.drawn].join("+")}|${this.axis}|${this.at}|${this.turn}|${this.value}|${this.ends}|${this.whose}` : "";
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
      const boxes = field.epochs.map((epoch) => (epoch.rule ? boxOf(epoch.rule, room) : room));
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
    const boxes = arms.flatMap((arm) => this.fieldOf(arm).epochs.filter((epoch) => epoch.rule?.region?.kind === "box").map((epoch) => [epoch.rule.region.low[axis], epoch.rule.region.high[axis]].map((value) => value * (this.view.unitScale?.(arm) ?? 1))));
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
    let low = Infinity, high = -Infinity, count = 0;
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
    }
    // A sampled quantity's range counts where it has ends: one of one number is read from the run's index, whose `count` of
    // values read is 0 (src/spatial/range.js), so what was found is told by its ends, never by its count.
    const colouring = view.colouring, sampled = colouring && this.shares(colouring.track) ? colouring.ranges.filter(hasEnds) : [];
    const rule = { low, high, count };
    for (const range of sampled) (low = Math.min(low, range.low)), (high = Math.max(high, range.high)), (count += range.count);
    this.found = { rule, low, high, count, sampled: sampled.length ? colouring.track : null };
    const first = view.arms.map((arm) => arm.run.fields?.get(this.id)).find(Boolean);
    const track = { id: `field:${this.id}`, label: first.label, unit: first.quantity?.unit ?? "1", declared: { origin: {} } };
    const ranges = this.ends ? [{ count: 1, low: this.ends[0], high: this.ends[1] }] : [{ count, low, high }];
    this.scale = scaleOf(track, ranges, { dark, palette: view.stage?.palette ?? null, arms: [] });
    this.scale.legend = { ...this.scale.legend, said: this.scaleWords() };
    if (this.value === null && this.drawn.has("level")) this.value = this.middle();
    for (const arm of view.arms) {
      const field = this.fieldOf(arm), guest = field ? this.guestOf(arm, field) : null;
      if (!guest) continue;
      guest.draw(this.drawn);
      guest.set({ room: this.rooms.get(arm.run), point: this.pointFor(arm), normal: sliceNormal(this.axis, this.turn), value: this.value });
      guest.paint(this.scale, dark);
    }
    for (const [run, guest] of [...this.guests]) if (!view.arms.some((arm) => arm.run === run && this.fieldOf(arm) === guest.field)) this.drop(run);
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
    if (!said.has(key)) said.set(key, epoch ? `Epoch “${epoch.epoch_id}”: ${ruleWords(epoch.rule, field.quantity?.unit, arm.run.view.coordinates.length_unit)}. Origin: ${ruleOrigin(epoch.rule?.origin)}` : "No epoch of the field holds this time: it has no value anywhere, and the slice is drawn in the look of no value.");
    return said.get(key);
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
  const items = [
    ...(fields.drawn.has("slice") ? [{ label: `${first.label}: a slice, coloured by the rule's value`, swatch: "sp-field-slice", passive: true }] : []),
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

export const FIELD_STYLES = `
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
`;
