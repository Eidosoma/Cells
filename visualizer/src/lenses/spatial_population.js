// A population drawn (revision 2.0, step 5; docs/spatial_replay_v2/POPULATIONS.md, "How the view would draw it" and
// "What the view must never draw"): many like bodies declared once, each a member of the population, drawn by one
// shape of the population for every member the run records at the time shown.
//
//   CrowdDrawing   one shape of a population in one arm's scene (src/lenses/spatial_scene.js): a drawing of the scene,
//                  as a curve's tube and a surface's faces are, given its kind by spatial_kinds.js (CrowdKind). Two
//                  draws however many members: the form's triangles once, with one buffer of eleven numbers for each
//                  member drawn (its place about the picture's local origin, its heading, its value, and its turn where a
//                  pose track places it), and a flat mark of two triangles for each member that covers no more than a few
//                  pixels of the screen, from a buffer of the same eleven. A place and a turn are composed in 64 bits on
//                  the processor and narrowed only as they are written.
//   LineageDrawing the picture's own lines of descent, off unless the visitor asks: from where a parent was last
//                  recorded to where each of its daughters is now, never a thing of the run (spatial_card.js offers it)
//   the viewer's own working out: `aliveCount` (how many the recorded lives give at a time) and `histogramOf` (the
//                  least, the most and a histogram of a quantity's values in one saved row), each over what the reader
//                  has read, and labelled by whoever shows it as worked out by the viewer from the saved rows only
//
// What it holds to:
//   - Nothing is made for a member, and nothing at a frame. The reader gives a whole population's state as one typed
//     array (RunView.entitiesAt); the drawing writes its two buffers from it and keeps nothing else of a member but what
//     the buffers hold (and each one's number, for a press), all made once for the population's largest epoch.
//   - Only what is recorded: a member is drawn where the reader gives its place (and its heading, for a shape that turns
//     to one) at the time, on the side: so never outside its life, where its mask is 0, or between two saved samples
//     further apart than its track allows or that its policy does not join. A daughter is there from its first sample,
//     and nothing splits, grows or fades: there is no motion here that the run did not record.
//   - A member that has a shape of its own (one of the followed few) is drawn from its own tracks by that shape, and
//     never a second time here.
//   - The flat mark is the picture's detail and not the recording's, and the legend says so (spatial_legend.js).
//   - Colour is one rule: the scale's own map from a value to its place on the scale's table (spatial_colour.js), worked
//     out on the processor in 64 bits for each member, the table read on the graphics card as a field's slice reads it.
//     No value at the time is the look of no value.
//
// It stays out of contact shade, whose passes draw each solid part again with stand-in materials that have no place for
// each member; it casts shadows through a depth material of its own that places each member as the picture does.

import * as T from "../three.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { memberId, memberParts, memberNumber } from "../spatial/contract.js";
import { levelFor, unitForm } from "./spatial_forms.js";
import { BLANK, finishMaterial, ringSpacing, setTheme } from "./spatial_finish.js";
import { entityId } from "./spatial_ids.js";

/**
 * The numbers each member drawn has in a buffer: its place (3), its heading (3), its value (1), and its turn (4): for a
 * shape placed by a pose track, the frame's turn after the member's recorded one (its heading is then its form's axis
 * so turned, for a press and the outline); for any other, no turn of its own (0, 0, 0, 1).
 */
export const STRIDE = 11;
/**
 * A member whose shape reaches across fewer than this many pixels of the screen from its place is drawn as a flat mark:
 * a disc of two triangles, of its own size on the screen and never under FLAT_FLOOR pixels in radius, so that a far
 * crowd is still seen. Both are the picture's choices, with no source.
 */
export const FLAT_PIXELS = 3;
export const FLAT_FLOOR = 1;
/** A marker's radius on the screen, in pixels: a point has no size in the run (spatial_kinds.js, MARKER_PIXELS). */
const MARKER_PIXELS = 6;
/** The entries of a scale's table (spatial_colour.js: TABLE + 1). */
const TABLE = 3072;

/** The population shapes of a run, in its order. */
export const crowdsOf = (run) => [...run.shapes.values()].filter((shape) => shape.population_id !== undefined);

/** Whether an id is of a member of the population `populationId` (its form alone: `<population>:<number>`, written the one way). */
export function isMemberOf(id, populationId) {
  const parts = memberParts(id);
  return Boolean(parts) && parts[0] === populationId && memberNumber(parts[1]) !== null;
}

/** The number of a member's id, or null. */
export function numberOf(id) {
  const parts = memberParts(id);
  return parts ? memberNumber(parts[1]) : null;
}

/** The place of `number` among strictly increasing `numbers` (a table's own column), or -1. */
export function rowOf(numbers, number) {
  let low = 0, high = numbers.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (numbers[middle] < number) low = middle + 1;
    else high = middle;
  }
  return low < numbers.length && numbers[low] === number ? low : -1;
}

/**
 * The numbers of the members of a population that have a shape of their own in a run (the followed few), in order: a
 * typed array, as few as the shapes are. The population's own shape draws none of them.
 */
export function followedOf(run, populationId) {
  const found = new Set();
  for (const shape of run.shapes.values()) if (isMemberOf(shape.entity_id, populationId)) found.add(numberOf(shape.entity_id));
  return Uint32Array.from([...found].sort((a, b) => a - b));
}

/**
 * A member's name on the page: what its population calls a member and its number ("Cell 17"), with the population's id
 * where another population of the run calls its members the same ("Junction 0 (bath-joins)"), so that no two members of
 * a run are named alike.
 */
export function memberName(run, population, number) {
  const label = population.of.label, alike = [...(run.populations?.values() ?? [])].some((other) => other !== population && other.of.label === label);
  return `${label} ${number}${alike ? ` (${population.id})` : ""}`;
}

/** The most members any epoch of a population holds, from the run's own declaration. */
export function mostOf(run, populationId) {
  const domain = (run.view?.domains ?? []).find((item) => item.domain_id === populationId);
  return Math.max(1, ...(domain?.epochs ?? []).map((epoch) => epoch.member_count ?? 0));
}

/**
 * The life rule, the view's one statement of it (section 6.2): whether row `k` of a population's table (what
 * RunView.population gives) is alive at a time, on a side. A member lives over [birth_s, death_s): one born within the
 * run is alive from its birth (just after it, on the side before), one retired within it until its death (and at it, on
 * the side before); one born at the run's start, or there at its end, has no birth or death of its own (its flag 0). The
 * viewer's count, a member's panel, a sheet's faces and its junctions each ask it. Nothing is made.
 */
export function livingAt(table, k, time, side = "at") {
  const before = side === "before";
  if (table.born && table.born[k] && !(before ? table.birth_s[k] < time : table.birth_s[k] <= time)) return false;
  return !(table.retired && table.retired[k] && !(before ? time <= table.death_s[k] : time < table.death_s[k]));
}

/** Row `k`'s birth and its death as its table gives them: a number, or null where it is born at the run's start (or there at its end). Nothing is made. */
export const birthAt = (table, k) => (table.born && table.born[k] ? table.birth_s[k] : null);
export const deathAt = (table, k) => (table.retired && table.retired[k] ? table.death_s[k] : null);

/** Row `k`'s life as its table gives it: { birth_s, death_s } (birthAt, deathAt), made where one member's is asked for. */
export function lifeOf(table, k) {
  return { birth_s: birthAt(table, k), death_s: deathAt(table, k) };
}

/** Whether a table gives any member born or retired within the run: where none is, every row is alive throughout its epoch. */
export const livesChange = (table) => Boolean((table.born && table.born.includes(1)) || (table.retired && table.retired.includes(1)));

/**
 * How many members a population's table gives alive at a time, on a side, by the life rule (livingAt): the viewer's own
 * count, of the members the run saved. `table` is what RunView.population gives. Nothing is made.
 */
export function aliveCount(table, time, side = "at") {
  let alive = 0;
  for (let k = 0; k < table.count; k += 1) if (livingAt(table, k, time, side)) alive += 1;
  return alive;
}

/**
 * The least, the most and a histogram of one number of each member given in a row (what RunView.entitiesAt gives on a
 * saved sample): { count, low, high, bins } over the members whose `valid` is 1, `bins` counts of BINS equal stretches
 * from `low` to `high`, each [low, high) but the last, which holds `high` too. Worked out by the viewer from that row
 * only; nothing is made for a member. Null where no member is given.
 */
export function histogramOf(values, valid, count, width = 1, member = 0, bins = 12) {
  let low = Infinity, high = -Infinity, given = 0;
  for (let k = 0; k < count; k += 1) {
    if (valid && !valid[k]) continue;
    const value = values[k * width + member];
    if (!Number.isFinite(value)) continue;
    given += 1;
    if (value < low) low = value;
    if (value > high) high = value;
  }
  if (!given) return null;
  const counts = new Uint32Array(bins), span = high - low;
  for (let k = 0; k < count; k += 1) {
    if (valid && !valid[k]) continue;
    const value = values[k * width + member];
    if (!Number.isFinite(value)) continue;
    const at = span > 0 ? Math.min(bins - 1, Math.floor(((value - low) / span) * bins)) : 0;
    counts[at] += 1;
  }
  return { count: given, low, high, bins: counts };
}

const COUNTS = new Int32Array(2); // the members a kernel wrote as forms and as flat marks: made once

/** Whether entry k of a buffer lies within a squared distance `most` of `eye`, in the picture. */
function nearEye(array, k, eye, most) {
  const o = k * STRIDE, dx = array[o] - eye.x, dy = array[o + 1] - eye.y, dz = array[o + 2] - eye.z;
  return dx * dx + dy * dy + dz * dz < most;
}

/** Move entry k of one of a drawing's sets to the end of the other; the last entry of the first takes its place. */
function moveMember(from, to, k) {
  const o = k * STRIDE, t = to.count * STRIDE, last = (from.count - 1) * STRIDE;
  for (let n = 0; n < STRIDE; n += 1) to.array[t + n] = from.array[o + n];
  to.numbers[to.count] = from.numbers[k];
  to.count += 1;
  for (let n = 0; n < STRIDE; n += 1) from.array[o + n] = from.array[last + n];
  from.numbers[k] = from.numbers[from.count - 1];
  from.count -= 1;
}

/** A place of a frame (x, y, z) in the picture, about `origin`, at the scale `s`, written into `out` from `o`: 64 bits, narrowed as written. */
function writePlace(q, p, origin, s, x, y, z, out, o) {
  const ux = 2 * (q[1] * z - q[2] * y), uy = 2 * (q[2] * x - q[0] * z), uz = 2 * (q[0] * y - q[1] * x);
  out[o] = (x + q[3] * ux + (q[1] * uz - q[2] * uy) + p[0] - origin[0]) * s;
  out[o + 1] = (y + q[3] * uy + (q[2] * ux - q[0] * uz) + p[1] - origin[1]) * s;
  out[o + 2] = (z + q[3] * uz + (q[0] * uy - q[1] * ux) + p[2] - origin[2]) * s;
}

/**
 * Write every member given into the two buffers: the forms' where it lies within `near2` (a squared distance from `eye`,
 * in the picture; -1: none, every member a flat mark), else the flat marks'. `place` and `head` are the reader's typed
 * answers of the time (RunView.entitiesAt; `head` null where the shape follows no heading), `values` each member's value
 * as written (null: 0), `followed` the numbers drawn by shapes of their own (left out), `q` and `p` the shape's frame,
 * `origin` and `s` the picture's, `axis` the form's axis in the picture (a member's heading where it follows none). A
 * place is composed in 64 bits and narrowed as it is written. Returns COUNTS: [forms, marks]. Nothing is made.
 */
function writeMembers(place, head, values, followed, q, p, origin, s, axis, eye, near2, forms, marks) {
  const xyz = place.values, valid = place.valid, numbers = place.numbers, count = place.count;
  const hv = head ? head.values : null, hvalid = head ? head.valid : null;
  const fa = forms.array, fn = forms.numbers, ma = marks.array, mn = marks.numbers;
  const q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], ox = p[0] - origin[0], oy = p[1] - origin[1], oz = p[2] - origin[2];
  const ex = eye.x, ey = eye.y, ez = eye.z, ax = axis[0], ay = axis[1], az = axis[2], followedCount = followed.length;
  let nf = 0, nm = 0, next = 0; // the next followed member's place in its list: both lists are in order
  for (let k = 0; k < count; k += 1) {
    if (valid[k] === 0 || (hvalid !== null && hvalid[k] === 0)) continue;
    const number = numbers[k];
    if (next < followedCount) {
      while (next < followedCount && followed[next] < number) next += 1;
      if (next < followedCount && followed[next] === number) continue; // drawn by its own shape
    }
    const at = 3 * k, x = xyz[at], y = xyz[at + 1], z = xyz[at + 2];
    // Its place in the world, in 64 bits: turned by its frame and moved to the frame's place; then about the origin, at the picture's scale.
    const ux = 2 * (q1 * z - q2 * y), uy = 2 * (q2 * x - q0 * z), uz = 2 * (q0 * y - q1 * x);
    const px = (x + q3 * ux + (q1 * uz - q2 * uy) + ox) * s, py = (y + q3 * uy + (q2 * ux - q0 * uz) + oy) * s, pz = (z + q3 * uz + (q0 * uy - q1 * ux) + oz) * s;
    let hx = ax, hy = ay, hz = az;
    if (hv !== null) {
      // Its heading in the picture: turned by the frame.
      const gx = hv[at], gy = hv[at + 1], gz = hv[at + 2];
      const vx = 2 * (q1 * gz - q2 * gy), vy = 2 * (q2 * gx - q0 * gz), vz = 2 * (q0 * gy - q1 * gx);
      hx = gx + q3 * vx + (q1 * vz - q2 * vy);
      hy = gy + q3 * vy + (q2 * vx - q0 * vz);
      hz = gz + q3 * vz + (q0 * vy - q1 * vx);
    }
    const value = values === null ? 0 : values[k];
    const dx = px - ex, dy = py - ey, dz = pz - ez;
    if (dx * dx + dy * dy + dz * dz < near2) {
      const o = nf * STRIDE;
      fa[o] = px;
      fa[o + 1] = py;
      fa[o + 2] = pz;
      fa[o + 3] = hx;
      fa[o + 4] = hy;
      fa[o + 5] = hz;
      fa[o + 6] = value;
      fa[o + 7] = fa[o + 8] = fa[o + 9] = 0;
      fa[o + 10] = 1;
      fn[nf] = number;
      nf += 1;
    } else {
      const o = nm * STRIDE;
      ma[o] = px;
      ma[o + 1] = py;
      ma[o + 2] = pz;
      ma[o + 3] = hx;
      ma[o + 4] = hy;
      ma[o + 5] = hz;
      ma[o + 6] = value;
      ma[o + 7] = ma[o + 8] = ma[o + 9] = 0;
      ma[o + 10] = 1;
      mn[nm] = number;
      nm += 1;
    }
  }
  COUNTS[0] = nf;
  COUNTS[1] = nm;
  return COUNTS;
}

/**
 * Write every member a pose track gives into the two buffers, as writeMembers does, each turned by its recorded pose:
 * `poses` is the reader's typed answer of the time (RunView.entitiesAt on a population's pose track: `positions`, three
 * numbers a member, and `orientations`, four, each in the shape's frame). A member's place is its pose's position in the
 * frame, moved by the frame; its turn the frame's turn after its own (the product q m), composed in 64 bits from all
 * four numbers as they come (a turn whose w is below naught is the same turn, and is written as it is); its heading
 * the form's own axis (`axis`, in the shape's frame) so turned. Returns COUNTS. Nothing is made.
 */
function writePosed(poses, values, followed, q, p, origin, s, axis, eye, near2, forms, marks) {
  const xyz = poses.positions, turns = poses.orientations, valid = poses.valid, numbers = poses.numbers, count = poses.count;
  const fa = forms.array, fn = forms.numbers, ma = marks.array, mn = marks.numbers;
  const q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], ox = p[0] - origin[0], oy = p[1] - origin[1], oz = p[2] - origin[2];
  const ex = eye.x, ey = eye.y, ez = eye.z, ax = axis[0], ay = axis[1], az = axis[2], followedCount = followed.length;
  let nf = 0, nm = 0, next = 0;
  for (let k = 0; k < count; k += 1) {
    if (valid[k] === 0) continue;
    const number = numbers[k];
    if (next < followedCount) {
      while (next < followedCount && followed[next] < number) next += 1;
      if (next < followedCount && followed[next] === number) continue; // drawn by its own shape
    }
    const at = 3 * k, x = xyz[at], y = xyz[at + 1], z = xyz[at + 2];
    const ux = 2 * (q1 * z - q2 * y), uy = 2 * (q2 * x - q0 * z), uz = 2 * (q0 * y - q1 * x);
    const px = (x + q3 * ux + (q1 * uz - q2 * uy) + ox) * s, py = (y + q3 * uy + (q2 * ux - q0 * uz) + oy) * s, pz = (z + q3 * uz + (q0 * uy - q1 * ux) + oz) * s;
    // Its turn in the picture: the frame's, after the member's own (the product q m).
    const t = 4 * k, m0 = turns[t], m1 = turns[t + 1], m2 = turns[t + 2], m3 = turns[t + 3];
    const r0 = q3 * m0 + q0 * m3 + q1 * m2 - q2 * m1, r1 = q3 * m1 - q0 * m2 + q1 * m3 + q2 * m0, r2 = q3 * m2 + q0 * m1 - q1 * m0 + q2 * m3, r3 = q3 * m3 - q0 * m0 - q1 * m1 - q2 * m2;
    // Its heading: the form's axis so turned.
    const vx = 2 * (r1 * az - r2 * ay), vy = 2 * (r2 * ax - r0 * az), vz = 2 * (r0 * ay - r1 * ax);
    const hx = ax + r3 * vx + (r1 * vz - r2 * vy), hy = ay + r3 * vy + (r2 * vx - r0 * vz), hz = az + r3 * vz + (r0 * vy - r1 * vx);
    const value = values === null ? 0 : values[k];
    const dx = px - ex, dy = py - ey, dz = pz - ez, near = dx * dx + dy * dy + dz * dz < near2, a = near ? fa : ma, o = (near ? nf : nm) * STRIDE;
    a[o] = px;
    a[o + 1] = py;
    a[o + 2] = pz;
    a[o + 3] = hx;
    a[o + 4] = hy;
    a[o + 5] = hz;
    a[o + 6] = value;
    a[o + 7] = r0;
    a[o + 8] = r1;
    a[o + 9] = r2;
    a[o + 10] = r3;
    if (near) (fn[nf] = number), (nf += 1);
    else (mn[nm] = number), (nm += 1);
  }
  COUNTS[0] = nf;
  COUNTS[1] = nm;
  return COUNTS;
}

// ---------------------------------------------------------------- the graphics card's own lines

/** What every member's form and its shadow share: its place, its heading and its value, its own turn, and how it is turned. */
const CROWD_COMMON = /* glsl */ `
attribute vec3 aSpPlace;
attribute vec3 aSpHead;
attribute float aSpValue;
attribute vec4 aSpTurn;
uniform vec4 uSpTurn;
uniform vec3 uSpAxis;
uniform float uSpSize;
uniform int uSpPosed;
vec3 spTurn(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
// The shortest turn from one unit vector onto another; half a turn about a line across the first where they are opposite.
vec4 spArc(vec3 a, vec3 b) {
  float d = dot(a, b);
  if (d < -0.999999) return vec4(normalize(abs(a.x) < 0.9 ? cross(a, vec3(1.0, 0.0, 0.0)) : cross(a, vec3(0.0, 1.0, 0.0))), 0.0);
  return normalize(vec4(cross(a, b), 1.0 + d));
}
`;
/** A member's colour: the finish's own tone, the scale's colour of its value, or (a value below 0) the look of no value. */
const CROWD_TINT_COMMON = /* glsl */ `
uniform int uSpMode;
uniform sampler2D uSpTable;
uniform vec3 uSpTone;
varying vec3 vSpTint;
vec3 spTint(float value) {
  if (uSpMode == 0 || value < -0.5) return uSpTone;
  if (uSpMode == 2) return texelFetch(uSpTable, ivec2(int(value + 0.5), 0), 0).rgb;
  float x = clamp(value, 0.0, 1.0) * ${TABLE}.0;
  int k = min(int(floor(x)), ${TABLE - 1});
  return mix(texelFetch(uSpTable, ivec2(k, 0), 0).rgb, texelFetch(uSpTable, ivec2(k + 1, 0), 0).rgb, x - float(k));
}
`;
// The form's own coordinates are the shape's, in its frame, turned by the frame (uSpTurn) and sized to the picture
// (uSpSize); then turned by the shortest turn from the shape's axis in the picture (uSpAxis) onto the member's heading
// (equal for a shape that follows none), and set at its place. A shape placed by a pose track (uSpPosed) is turned by
// each member's own turn in the picture (aSpTurn: the frame's after the member's recorded one), and set at its place.
const CROWD_NORMAL = /* glsl */ `
objectNormal = uSpPosed == 1 ? spTurn(aSpTurn, objectNormal) : spTurn(spArc(uSpAxis, aSpHead), spTurn(uSpTurn, objectNormal));
`;
const CROWD_PLACE = /* glsl */ `
transformed = (uSpPosed == 1 ? spTurn(aSpTurn, transformed) * uSpSize : spTurn(spArc(uSpAxis, aSpHead), spTurn(uSpTurn, transformed) * uSpSize)) + aSpPlace;
`;
const CROWD_TINT = /* glsl */ `
vSpTint = spTint(aSpValue);
vSpBlank = uSpMode > 0 && aSpValue < -0.5 ? 1.0 : 0.0;
`;

/** The flat mark: a disc of two triangles facing the eye, of the member's size on the screen, shaded as a bead. */
const MARK_VERTEX = /* glsl */ `
attribute vec2 aSpCorner;
attribute vec3 aSpPlace;
attribute float aSpValue;
uniform float uSpReach;
uniform float uSpFloor;
uniform float uSpFixed;
uniform float uSpFocal;
uniform vec2 uSpView;
${CROWD_TINT_COMMON}
varying vec2 vSpAt;
varying float vSpBlank;
void main() {
  vec4 eye = modelViewMatrix * vec4(aSpPlace, 1.0);
  float zoom = length(modelMatrix[0].xyz);
  float pixels = uSpFixed > 0.0 ? uSpFixed : max(uSpFloor, uSpReach * zoom * uSpFocal / max(1e-6, -eye.z));
  vec4 clip = projectionMatrix * eye;
  clip.xy += aSpCorner * pixels * 2.0 / uSpView * clip.w;
  gl_Position = clip;
  vSpAt = aSpCorner;
  vSpTint = spTint(aSpValue);
  vSpBlank = uSpMode > 0 && aSpValue < -0.5 ? 1.0 : 0.0;
}
`;
const MARK_FRAGMENT = /* glsl */ `
#include <common>
uniform vec3 uSpBlankA;
uniform vec3 uSpBlankB;
uniform float uSpAlpha;
varying vec2 vSpAt;
varying vec3 vSpTint;
varying float vSpBlank;
void main() {
  float r = dot(vSpAt, vSpAt);
  if (r > 1.0) discard;
  // Lit from the upper left as a bead is, so that a crowd of marks still reads as bodies.
  vec3 n = vec3(vSpAt, sqrt(1.0 - r));
  float shade = 0.62 + 0.38 * max(0.0, dot(n, normalize(vec3(-0.45, 0.55, 0.7))));
  // No value: the two greys of the look of no value, a half each, which no colour of a scale is.
  vec3 colour = vSpBlank > 0.5 ? (vSpAt.x - vSpAt.y < 0.0 ? uSpBlankA : uSpBlankB) : vSpTint;
  gl_FragColor = vec4(colour * shade, uSpAlpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

/** A quaternion as four numbers, from a turn [x, y, z, w]. */
const quaternionOf = (q) => new T.Vector4(q[0], q[1], q[2], q[3]);

/**
 * One shape of a population in one arm's scene. `recipe` is what its kind gives (spatial_kinds.js, CrowdKind.recipe):
 * { parts: [{ unit, matrix }] (the form's pieces in its frame, in the run's length unit), axis (the form's own axis in its
 * frame), turns (whether it follows a direction track), reach, thickness, mark (a point with no size of its own), half
 * and round (the line and the radius a press is taken along) }. `context` is the scene's: { finish, scale, run }.
 */
export class CrowdDrawing {
  constructor(shape, index, recipe, { finish, scale, run }) {
    this.crowd = true;
    this.shape = shape;
    this.index = index; // the shape's place in its scene's list
    this.recipe = recipe;
    this.finish = finish;
    this.scale = scale;
    this.run = run;
    this.populationId = shape.population_id;
    this.most = mostOf(run, this.populationId);
    this.followed = followedOf(run, this.populationId);
    // The two buffers, each for the population's largest epoch: the forms drawn whole, and the flat marks. Each member
    // drawn is seven numbers and its own number, for a press.
    this.sets = ["form", "mark"].map((name) => {
      const array = new Float32Array(this.most * STRIDE), buffer = new T.InstancedInterleavedBuffer(array, STRIDE).setUsage(T.DynamicDrawUsage);
      return { name, array, numbers: new Uint32Array(this.most), count: 0, buffer, place: new T.InterleavedBufferAttribute(buffer, 3, 0), head: new T.InterleavedBufferAttribute(buffer, 3, 3), value: new T.InterleavedBufferAttribute(buffer, 1, 6), turn: new T.InterleavedBufferAttribute(buffer, 4, 7) };
    });
    // What the reader gave at the time placed (its own typed answers, read through once as the buffers are written).
    this.found = { place: null, head: null, colour: null, memberAt: 0 };
    this.posed = Boolean(recipe.posed); // placed by a pose track: each member turned by its recorded pose
    this.epoch = null; // the epoch of the members placed (its id)
    this.drawn = 0; // members drawn at the time placed, forms and marks
    // The pixels under which a member is a flat mark (FLAT_PIXELS). The measuring tool sets it to 0 to time every member
    // drawn whole (tools/measure_spatial.mjs, --forms); nothing of the page changes it.
    this.detailPixels = FLAT_PIXELS;
    this.level = 0;
    this.geometries = [];
    this.uniforms = {
      uSpTurn: { value: new T.Vector4(0, 0, 0, 1) },
      uSpAxis: { value: new T.Vector3(0, 1, 0) },
      uSpSize: { value: scale },
      uSpPosed: { value: this.posed ? 1 : 0 },
      uSpMode: { value: 0 },
      uSpTable: { value: null },
      uSpTone: { value: new T.Color() },
    };
    this.table = new T.DataTexture(new Float32Array(4 * (TABLE + 1)), TABLE + 1, 1, T.RGBAFormat, T.FloatType);
    this.table.minFilter = this.table.magFilter = T.NearestFilter;
    this.table.generateMipmaps = false;
    this.uniforms.uSpTable.value = this.table;
    this.mapping = null; // how a member's value is written: { mode, a, b, place, count } (paint)
    // Scratch for a frame's own numbers, made once.
    this.eye = new T.Vector3();
    this.axisPicture = [0, 1, 0];
  }

  /** The form's triangles at a level, in the shape's frame and the run's unit, with the look each vertex needs. Made once for each level. */
  formGeometry(level) {
    if (this.geometries[level]) return this.geometries[level];
    const scale = this.scale, axis = this.recipe.axis, spacing = ringSpacing(this.recipe.thickness * scale);
    const pieces = this.recipe.parts.map(({ unit, matrix }) => {
      const made = unitForm(unit, level), piece = made.index ? made.toNonIndexed() : made;
      if (piece !== made) made.dispose();
      piece.applyMatrix4(matrix);
      return piece;
    });
    const merged = pieces.length > 1 ? mergeGeometries(pieces) : pieces[0];
    if (pieces.length > 1) for (const piece of pieces) piece.dispose();
    const p = merged.attributes.position, look = new Float32Array(p.count * 4);
    // Along the form's own axis, in the picture's units: an illustration's rings run across it, and the bands of no value along it.
    for (let v = 0; v < p.count; v += 1) {
      look[4 * v] = (p.getX(v) * axis[0] + p.getY(v) * axis[1] + p.getZ(v) * axis[2]) * scale;
      look[4 * v + 3] = spacing;
    }
    const geometry = new T.InstancedBufferGeometry();
    geometry.setAttribute("position", p);
    geometry.setAttribute("normal", merged.attributes.normal);
    geometry.setAttribute("aSpLook", new T.BufferAttribute(look, 4));
    const set = this.sets[0];
    geometry.setAttribute("aSpPlace", set.place);
    geometry.setAttribute("aSpHead", set.head);
    geometry.setAttribute("aSpValue", set.value);
    geometry.setAttribute("aSpTurn", set.turn);
    geometry.instanceCount = set.count;
    geometry.boundingSphere = new T.Sphere(new T.Vector3(), Infinity);
    this.geometries[level] = geometry;
    return geometry;
  }

  /** Its two meshes, in a group of its own: the forms in the finish's material, and the flat marks. */
  make(scene) {
    const uniforms = this.uniforms;
    this.group = new T.Group();
    this.group.userData.crowd = this.populationId;
    // The forms, unless the shape is a point (a marker is a flat mark at any size).
    if (!this.recipe.mark) {
      const material = finishMaterial(this.finish, { numbers: scene.numbers, dark: scene.dark });
      const before = material.onBeforeCompile, key = material.customProgramCacheKey();
      material.onBeforeCompile = (shader, renderer) => {
        before.call(material, shader, renderer);
        Object.assign(shader.uniforms, uniforms);
        shader.vertexShader = shader.vertexShader
          .replace("#include <common>", `#include <common>\n${CROWD_COMMON}\n${CROWD_TINT_COMMON}`)
          .replace("#include <beginnormal_vertex>", `#include <beginnormal_vertex>\n${CROWD_NORMAL}`)
          .replace("#include <project_vertex>", `${CROWD_PLACE}\n${CROWD_TINT}\n#include <project_vertex>`);
        shader.fragmentShader = shader.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vSpTint;").replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb *= vSpTint;");
      };
      material.customProgramCacheKey = () => `${key}|cells-crowd`;
      material.userData.noContact = true; // contact shade's stand-ins would not place each member
      this.material = material;
      // Its shadow: a depth material that places each member as the picture does.
      const depth = new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking });
      depth.onBeforeCompile = (shader) => {
        Object.assign(shader.uniforms, uniforms);
        shader.vertexShader = shader.vertexShader.replace("#include <common>", `#include <common>\n${CROWD_COMMON}`).replace("#include <project_vertex>", `${CROWD_PLACE}\n#include <project_vertex>`);
      };
      depth.customProgramCacheKey = () => "cells-crowd-depth";
      this.depth = depth;
      this.mesh = new T.Mesh(this.formGeometry(this.level), material);
      this.mesh.customDepthMaterial = depth;
      this.mesh.frustumCulled = false;
      this.mesh.castShadow = this.finish !== "faded";
      this.mesh.receiveShadow = this.finish !== "faded";
      this.mesh.userData.pick = (hit) => this.pickOf(hit);
      this.mesh.raycast = (caster, out) => this.raycast(this.mesh, 0, caster, out);
      this.mesh.userData.crowdDrawing = this; // outlined by its own rows (spatial_outline.js)
      this.group.add(this.mesh);
    }
    // The flat marks: a disc of two triangles each.
    const quad = new T.InstancedBufferGeometry();
    quad.setAttribute("aSpCorner", new T.BufferAttribute(new Float32Array([-1, -1, 1, -1, 1, 1, -1, 1]), 2));
    quad.setIndex([0, 1, 2, 0, 2, 3]);
    const marks = this.sets[1];
    quad.setAttribute("aSpPlace", marks.place);
    quad.setAttribute("aSpValue", marks.value);
    quad.instanceCount = 0;
    quad.boundingSphere = new T.Sphere(new T.Vector3(), Infinity);
    // A faded shape (colour carries a quantity it does not hold) is faint glass in its own tone, its marks too.
    this.markUniforms = { ...uniforms, uSpReach: { value: this.recipe.reach * this.scale }, uSpFloor: { value: FLAT_FLOOR }, uSpFixed: { value: this.recipe.mark ? MARKER_PIXELS : 0 }, uSpFocal: { value: 1 }, uSpView: { value: new T.Vector2(1, 1) }, uSpBlankA: { value: new T.Color() }, uSpBlankB: { value: new T.Color() }, uSpAlpha: { value: this.finish === "faded" ? 0.25 : 1 } };
    this.markMaterial = new T.ShaderMaterial({ uniforms: this.markUniforms, vertexShader: MARK_VERTEX, fragmentShader: MARK_FRAGMENT, transparent: this.finish === "faded", opacity: 1, depthWrite: this.finish !== "faded" });
    this.markMaterial.toneMapped = this.finish !== "mark";
    this.markMaterial.userData.noContact = true;
    this.markMesh = new T.Mesh(quad, this.markMaterial);
    this.markMesh.frustumCulled = false;
    this.markMesh.userData.pick = (hit) => this.pickOf(hit);
    this.markMesh.raycast = (caster, out) => this.raycast(this.markMesh, 1, caster, out);
    this.group.add(this.markMesh);
    // Lineage, where the visitor asked for it: the picture's own lines, in the page's ink.
    if (scene.lineage && (this.shape.position_track_id || this.shape.pose_track_id)) {
      this.lineage = new LineageDrawing(this, scene.colours?.way ?? new T.Color("#12283a"));
      this.group.add(this.lineage.line);
    }
    this.setTheme(scene.dark);
    return this.group;
  }

  /**
   * What it reads at a time: every member's place (and heading) at once, typed, from the reader; whether any member is
   * given. Nothing is copied: the reader's answers are read through once, as the buffers are written (place).
   */
  read(scene, time, side) {
    const run = scene.run, shape = this.shape;
    this.time = time;
    this.side = side;
    // Lineage reads its parents' last places first: the reader's buffers it writes are then the time's own again.
    if (this.lineage) {
      const table = run.population(this.populationId, time, side);
      if (table.status === "read") this.lineage.learn(run, table);
    }
    // A shape placed by a pose track: every member's position and turn at once (its `positions` and `orientations`).
    const place = run.entitiesAt(shape.pose_track_id ?? shape.position_track_id, time, side), head = shape.direction_track_id ? run.entitiesAt(shape.direction_track_id, time, side) : null;
    this.found.place = (this.posed ? place.positions : place.values) ? place : null;
    this.found.head = head ? (head.values && head.epoch === place.epoch ? head : null) : undefined;
    this.found.colour = null;
    this.epoch = this.found.place ? place.epoch : null;
    return Boolean(this.found.place) && this.found.head !== null;
  }

  /**
   * How each member's value is written, for the quantity that colours the scene (`scene.colouring`): its scale's own map
   * from a value to its place on its table (continuous), a category's place among its words, or none; the table is the
   * scale's, given to the graphics card once for each scale. The row of every member's value at the time is the
   * scene's (colourRow), read once.
   */
  paint(scene, time, side) {
    const colouring = scene.colouring, scale = colouring.scale;
    if (this.mapping?.scale !== scale) this.mapping = this.mappingOf(scale, colouring.track);
    const row = scene.colourRow(time, side);
    this.found.colour = row?.values && this.epoch !== null && row.epoch === this.epoch ? row : null;
    this.found.memberAt = colouring.memberAt;
  }

  /** The map from a value to what is written, and the table, for one scale. */
  mappingOf(scale, track) {
    const data = this.table.image.data;
    if (scale.kind === "category") {
      const keys = Object.keys(track.categories ?? {}), place = new Map(keys.map((key, k) => [Number(key), k])), out = [0, 0, 0];
      keys.forEach((key, k) => {
        if (!scale.linear(Number(key), out, 0)) return;
        data.set([out[0], out[1], out[2], 1], 4 * k);
      });
      this.table.needsUpdate = true;
      return { scale, mode: 2, place, count: keys.length };
    }
    if (scale.map && scale.table) {
      const table = scale.table();
      for (let k = 0; k <= TABLE; k += 1) data.set([table[3 * k], table[3 * k + 1], table[3 * k + 2], 1], 4 * k);
      this.table.needsUpdate = true;
      return { scale, mode: 1, a: scale.map.a, b: scale.map.b };
    }
    return { scale, mode: 3 }; // no value has a colour: every member in the look of no value
  }

  /**
   * Its buffers at the time read: each member given, in the picture about `origin`, its place composed in 64 bits from
   * its frame and narrowed as it is written; a form where it covers more than FLAT_PIXELS of the screen, else a flat
   * mark. A member followed by a shape of its own is left out. Nothing is made.
   */
  place(scene, origin) {
    const [forms, marks] = this.sets, i = this.index;
    forms.count = marks.count = 0;
    const found = this.found, place = scene.shown[i] ? found.place : null;
    if (place) {
      const frame = scene.frameAt[i], q = frame.orientation, p = frame.position, s = scene.scale;
      // The form's axis in the picture, which a member that heads nowhere keeps: its own turn is the identity.
      const a = this.recipe.axis, ax = a[0], ay = a[1], az = a[2];
      const tx = 2 * (q[1] * az - q[2] * ay), ty = 2 * (q[2] * ax - q[0] * az), tz = 2 * (q[0] * ay - q[1] * ax);
      const axis = this.axisPicture;
      axis[0] = ax + q[3] * tx + (q[1] * tz - q[2] * ty);
      axis[1] = ay + q[3] * ty + (q[2] * tx - q[0] * tz);
      axis[2] = az + q[3] * tz + (q[0] * ty - q[1] * tx);
      this.uniforms.uSpTurn.value.set(q[0], q[1], q[2], q[3]);
      this.uniforms.uSpAxis.value.set(axis[0], axis[1], axis[2]);
      this.uniforms.uSpSize.value = s;
      const head = found.head ?? null, colour = found.colour, mapping = scene.colouring && scene.covered[i] ? this.mapping : null;
      this.uniforms.uSpMode.value = mapping ? (mapping.mode === 3 ? 1 : mapping.mode) : 0;
      // Which members are drawn whole: the camera in the arm's own coordinates, and the pixels one picture unit covers
      // one unit away (spatial_scene.js, pixelsPerUnit, at a distance of one).
      const view = scene.view, eye = this.eyeOf(scene), focal = view ? view.height / (2 * Math.tan((view.camera.fov * Math.PI) / 360)) : 0, reach = this.recipe.reach * s;
      const whole = this.recipe.mark ? null : view ? (reach * focal) / this.detailPixels : Infinity; // within this distance a member is a form
      // Each member's value as it is written (its place on the scale's table, its category's place, or -1 for none),
      // first, into scratch of its own; then every member's place, heading and value, by one kernel (writeMembers).
      const values = mapping ? this.valuesOf(mapping, colour, place.count) : null;
      const near2 = whole === null ? -1 : whole * whole;
      const counts = this.posed ? writePosed(place, values, this.followed, q, p, origin, s, this.recipe.axis, eye, near2, forms, marks) : writeMembers(place, head, values, this.followed, q, p, origin, s, axis, eye, near2, forms, marks);
      forms.count = counts[0];
      marks.count = counts[1];
    }
    this.drawn = forms.count + marks.count;
    this.upload();
    this.lineage?.place(scene, this.time, this.side, origin);
  }

  /**
   * What each member's value is written as, in the table's order, into scratch made once for the population's largest
   * epoch (`this.scratch`): its place on the scale's table (0 to 1, by the scale's own map, in 64 bits), its category's
   * place, or -1 where it has none.
   */
  valuesOf(mapping, colour, count) {
    const out = (this.scratch ??= new Float64Array(this.most)), memberAt = this.found.memberAt;
    if (!colour || mapping.mode === 3) return out.fill(-1, 0, count);
    const values = colour.values, valid = colour.valid, width = colour.width, a = mapping.a, b = mapping.b;
    for (let k = 0; k < count; k += 1) {
      if (!valid[k]) {
        out[k] = -1;
        continue;
      }
      const value = values[k * width + memberAt];
      if (mapping.mode === 1) {
        const t = a * value + b;
        out[k] = t >= 0 ? (t > 1 ? 1 : t) : 0; // as the scale takes a value that is no number
      } else {
        const at = mapping.place.get(value);
        out[k] = at === undefined || at >= 5 ? -1 : at;
      }
    }
    return out;
  }

  /** The camera in the arm's own coordinates (its group's: moved by the arm's place and sized by its zoom). */
  eyeOf(scene) {
    const view = scene.view, eye = this.eye;
    if (!view) return eye.set(0, 0, 1e9);
    return eye.copy(view.camera.position).sub(scene.group.position).divideScalar(scene.zoom || 1);
  }

  /** Give each mesh its count, and the graphics card what was written. */
  upload() {
    const [forms, marks] = this.sets;
    for (const set of this.sets) {
      set.buffer.clearUpdateRanges();
      set.buffer.addUpdateRange(0, Math.max(1, set.count) * STRIDE);
      set.buffer.needsUpdate = true;
    }
    for (const geometry of this.geometries) if (geometry) geometry.instanceCount = forms.count;
    if (this.markMesh) this.markMesh.geometry.instanceCount = marks.count;
    if (this.mesh) this.mesh.visible = forms.count > 0;
    if (this.markMesh) this.markMesh.visible = marks.count > 0;
  }

  /**
   * Members moved between the forms and the flat marks where the camera alone moved: each set's entries read again for
   * their distance, in place, with no reading of the run. Nothing is made.
   */
  resplit(scene) {
    if (this.recipe.mark || !scene.view) return false;
    const [forms, marks] = this.sets, eye = this.eyeOf(scene), view = scene.view;
    const focal = view.height / (2 * Math.tan((view.camera.fov * Math.PI) / 360)), whole = (this.recipe.reach * scene.scale * focal) / this.detailPixels, most = whole * whole;
    let moved = false;
    const kept = marks.count; // the marks before: those that came from the forms are not looked at again
    for (let k = 0; k < forms.count; ) {
      if (nearEye(forms.array, k, eye, most)) k += 1;
      else (moveMember(forms, marks, k), (moved = true));
    }
    for (let k = 0; k < Math.min(kept, marks.count); ) {
      if (!nearEye(marks.array, k, eye, most)) k += 1;
      else (moveMember(marks, forms, k), (moved = true));
    }
    if (moved) this.upload();
    return moved;
  }

  /** Its tone where nothing colours it by value: the finish's; and lineage's, the page's ink (the scene's `way`). */
  tint(tone, colours) {
    this.uniforms.uSpTone.value.copy(tone);
    if (this.lineage && colours?.way) this.lineage.material.color.copy(colours.way);
  }

  /** The page's theme: its finish's edges, and the look of no value. */
  setTheme(dark) {
    if (this.material) setTheme(this.material, dark);
    if (this.markUniforms) {
      const [a, b] = BLANK[dark ? "dark" : "light"];
      this.markUniforms.uSpBlankA.value.set(a);
      this.markUniforms.uSpBlankB.value.set(b);
    }
  }

  /**
   * The screen it is drawn on, where one of the picture's units is `pixels` wide at the arm's middle: the forms' level of
   * tessellation, and each member's detail by its own distance. Whether anything changed.
   */
  setView(pixels, scene) {
    let changed = false;
    if (this.mesh) {
      const level = levelFor(this.recipe.reach * this.scale * pixels);
      if (level !== this.level) {
        this.level = level;
        this.mesh.geometry = this.formGeometry(level);
        this.mesh.geometry.instanceCount = this.sets[0].count;
        changed = true;
      }
    }
    if (scene?.view && this.markUniforms) {
      const view = scene.view;
      this.markUniforms.uSpFocal.value = view.height / (2 * Math.tan((view.camera.fov * Math.PI) / 360));
      this.markUniforms.uSpView.value.set(view.height * view.camera.aspect, view.height);
    }
    if (scene && this.resplit(scene)) changed = true;
    return changed;
  }

  /** The member a press on one of its meshes met: its id, by its number. */
  pickOf(hit) {
    const set = this.sets[hit?.object === this.markMesh ? 1 : 0], k = hit?.instanceId;
    return Number.isInteger(k) && k < set.count ? entityId(this.run.id, memberId(this.populationId, set.numbers[k])) : null;
  }

  /**
   * Where a ray meets a member of one of its sets, the nearest along it: a form along the line its kind gives (its axis,
   * turned to its heading) and as round as it is; a flat mark as a ball of its size on the screen. In the meshes' own
   * coordinates; nothing is made for a member.
   */
  raycast(mesh, which, caster, out) {
    const set = this.sets[which];
    if (!set.count) return;
    const inverse = (this.inverse ??= new T.Matrix4()).copy(mesh.matrixWorld).invert();
    const ray = (this.ray ??= new T.Ray()).copy(caster.ray).applyMatrix4(inverse);
    const o = ray.origin, d = ray.direction, array = set.array;
    // The caster's own stretch of its ray (a press through a see-through shape is cast between where it enters the shape
    // and where it leaves it: spatial_scene.js, takesShell), in the meshes' coordinates: their size in the world is one
    // number each way (the arm's zoom).
    const e = mesh.matrixWorld.elements, unit = Math.hypot(e[0], e[1], e[2]) || 1, nearest = caster.near / unit, farthest = caster.far / unit;
    const half = this.recipe.half * this.scale, round = this.recipe.round * this.scale, reach = this.recipe.reach * this.scale;
    // A flat mark's radius in the picture at a distance along the ray: its pixels there (as the card draws it, at least
    // FLAT_FLOOR, or a marker's own), which is `along / focal` of the picture's units each.
    const focal = this.markUniforms?.uSpFocal.value ?? 1, fixed = this.recipe.mark ? MARKER_PIXELS : 0;
    let best = Infinity, found = -1;
    for (let k = 0; k < set.count; k += 1) {
      const at = k * STRIDE, cx = array[at] - o.x, cy = array[at + 1] - o.y, cz = array[at + 2] - o.z;
      const along = cx * d.x + cy * d.y + cz * d.z;
      if (along < 0) continue;
      let radius, distanceSq;
      if (which === 1) {
        radius = fixed ? (fixed * along) / focal : Math.max(reach, (FLAT_FLOOR * along) / focal);
        distanceSq = cx * cx + cy * cy + cz * cz - along * along;
      } else if (half > 0) {
        // The nearest approach of the ray to the member's line: its axis (its heading) through its place, `half` each way.
        const hx = array[at + 3], hy = array[at + 4], hz = array[at + 5], b = d.x * hx + d.y * hy + d.z * hz, e = cx * hx + cy * hy + cz * hz;
        const denominator = 1 - b * b;
        let u = denominator > 1e-9 ? (b * along - e) / denominator : 0; // along the member's line, from its place
        u = Math.max(-half, Math.min(half, u));
        const qx = array[at] + u * hx, qy = array[at + 1] + u * hy, qz = array[at + 2] + u * hz;
        const wx = qx - o.x, wy = qy - o.y, wz = qz - o.z, t = wx * d.x + wy * d.y + wz * d.z;
        radius = round;
        distanceSq = wx * wx + wy * wy + wz * wz - t * t;
      } else {
        radius = reach;
        distanceSq = cx * cx + cy * cy + cz * cz - along * along;
      }
      if (distanceSq > radius * radius) continue;
      const enter = along - Math.sqrt(Math.max(0, radius * radius - distanceSq));
      if (enter < nearest || enter > farthest) continue;
      if (enter < best) (best = enter), (found = k);
    }
    if (found < 0) return;
    const point = ray.at(best, new T.Vector3()).applyMatrix4(mesh.matrixWorld);
    out.push({ distance: caster.ray.origin.distanceTo(point), point, object: mesh, instanceId: found });
  }

  dispose() {
    for (const geometry of this.geometries) geometry?.dispose();
    this.markMesh?.geometry.dispose();
    this.material?.dispose();
    this.depth?.dispose();
    this.markMaterial?.dispose();
    this.lineage?.dispose();
    this.table.dispose();
  }
}

/**
 * What the visitor chose of the populations shown, held by the lens and read by the card, the legend and the address:
 * whether lineage is drawn (`lineage`, off as every package opens), and which quantity of a population the viewer's own
 * histogram is of (`of`, a track's id, or null: none). The address carries both as `population=lineage;of=<track>`.
 */
export class PopulationChoice {
  constructor(view) {
    this.view = view;
    this.lineage = false;
    this.of = null;
    this.words = null; // a word of the address this viewer does not read, said on the card
    this.held = null; // the last histogram worked out: { key, result }, so that a still frame works nothing out again
  }

  /**
   * The populations drawn in the arms shown: [{ arm, population (the reader's), entity, shapes, as }], each once in each
   * arm. `as` is how its members are drawn: "shapes" (its own shapes, one for each member), "faces" (the cells of a large
   * sheet, each a face of `shapes`, the sheet's surface), or "junctions" (a large sheet's junctions, on its cells' edges
   * or by their seams, `shapes` the sheet's surface).
   */
  shown() {
    const out = [];
    for (const arm of this.view.arms) {
      const run = arm.run, seen = new Set(), add = (population, shapes, as) => {
        if (!population || seen.has(population.id)) return;
        seen.add(population.id);
        out.push({ arm, population, entity: run.entities.get(population.checked?.data?.entity_id) ?? null, shapes, as });
      };
      for (const shape of crowdsOf(run)) add(run.populations?.get(shape.population_id), crowdsOf(run).filter((item) => item.population_id === shape.population_id), "shapes");
      // A large sheet: the population its surface's faces are, and those of junctions that join it (spatial_sheet.js).
      for (const shape of run.shapes.values()) {
        if (shape.kind !== "surface") continue;
        const domain = (run.view?.domains ?? []).find((item) => item.domain_id === shape.domain_id);
        for (const id of new Set((domain?.epochs ?? []).map((epoch) => epoch?.face_population?.domain_id).filter(Boolean))) {
          add(run.populations?.get(id), [shape], "faces");
          for (const joining of run.populations?.values() ?? []) if (joining.joins === id) add(joining, [shape], "junctions");
        }
      }
    }
    return out;
  }

  /**
   * What a run records over a population (POPULATIONS.md, "Summaries"): its quantities whose `summary` names the
   * population (the reader's `track.summary`, the run's statement, read as given), in the run's order. Each is the run's,
   * never worked out again here, and never put in the place of the viewer's own.
   */
  summaries(run, population) {
    return [...run.tracks.values()].filter((track) => track.summary?.population_id === population.id);
  }

  /** The quantities of one number of the populations shown, each once: [{ id, label, unit, population }]. */
  quantities() {
    const found = new Map();
    for (const { arm, population } of this.shown()) {
      for (const track of arm.run.tracks.values()) {
        if (found.has(track.id) || track.population !== population || track.kind !== "quantity" || track.categories || track.members || !(track.layout?.value === 1 && Object.keys(track.layout).length === 1)) continue;
        found.set(track.id, { id: track.id, label: track.label, unit: track.unit && track.unit !== "1" ? track.unit : "", population: population.id });
      }
    }
    return [...found.values()];
  }

  /** Take what the address says (`lineage`, `of=<track>`, `;` between): whether anything changed. A word not read is said. */
  choose(words) {
    const before = this.address();
    this.lineage = false;
    this.of = null;
    this.words = null;
    const unread = [];
    for (const word of String(words ?? "").split(";").map((item) => item.trim()).filter(Boolean)) {
      if (word === "lineage") this.lineage = true;
      else if (word.startsWith("of=") && /^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$/.test(word.slice(3))) this.of = word.slice(3);
      else unread.push(word);
    }
    if (unread.length) this.words = `This viewer does not read ${unread.map((word) => `“${word}”`).join(", ")} in the address's population words; it reads “lineage” and “of=<a quantity>”.`;
    return this.address() !== before;
  }

  /** What the address carries: "lineage", "of=<track>", both with ";" between, or null for neither. */
  address() {
    const words = [this.lineage ? "lineage" : null, this.of ? `of=${this.of}` : null].filter(Boolean);
    return words.length ? words.join(";") : null;
  }

  /**
   * How many members of a population its table in force at an arm's time gives alive there: { count, listed, epoch,
   * time } (the viewer's count, from the run's saved lives only, of the members the run saved), or { why }.
   */
  count(arm, population) {
    const { time, side } = this.view.readAt(arm), table = arm.run.population(population.id, time, side);
    if (table.status !== "read") return { why: table.status === "loading" ? "being read" : (table.reason ?? "no table at this time") };
    return { count: aliveCount(table, time, side), listed: table.count, epoch: table.epoch, time };
  }

  /**
   * The viewer's own least, most and histogram of a quantity of a population in an arm, at the saved time shown: the
   * saved sample at or before the playhead (the reader's, on its side), read from that one row only. { time, ... } as
   * histogramOf gives, or { why }. Worked out again only where the time, the side, the arm or the quantity changed.
   */
  histogram(arm, trackId) {
    const run = arm.run, { time, side } = this.view.readAt(arm), key = `${run.id}\n${trackId}\n${time}\n${side}`;
    if (this.held?.key === key) return this.held.result;
    const result = this.histogramAt(run, trackId, time, side);
    if (!result.loading) this.held = { key, result };
    return result;
  }

  histogramAt(run, trackId, time, side) {
    const track = run.tracks.get(trackId);
    if (!track) return { why: "this run did not save it" };
    let found = run.entitiesAt(trackId, time, side);
    if (found.status === "loading") return { why: "being read", loading: true };
    // Between two saved samples the row is the reader's blend: the histogram is of the saved sample before, read alone.
    if (found.status === "interpolated" && found.sampleTime !== undefined) {
      const at = found.sampleTime;
      found = run.entitiesAt(trackId, at, "at");
      if (found.status !== "saved") return { why: found.status === "loading" ? "being read" : (found.reason ?? "no saved sample"), loading: found.status === "loading" };
    }
    if (!found.values) return { why: found.reason ?? "no member has a value then" };
    const stats = histogramOf(found.values, found.valid, found.count, found.width, 0);
    return stats ? { ...stats, time: found.sampleTime ?? null, epoch: found.epoch, unit: track.unit && track.unit !== "1" ? track.unit : "" } : { why: "no member has a value then" };
  }

  /**
   * What a run says of how it was recorded, where it applies to a population or its entity or to the whole run: the
   * words of each entry of its `recording_reduction` (section 10.3), in the run's own words. The viewer's count is of the
   * members the run saved: where a run says it saved some, the card repeats it.
   */
  thinned(run, population) {
    const entity = population.checked?.data?.entity_id, shapes = crowdsOf(run).filter((shape) => shape.population_id === population.id).map((shape) => shape.representation_id);
    const applies = (entry) => entry.applies_to === "run" || entry.applies_to?.entities?.includes(entity) || entry.applies_to?.representations?.some((id) => shapes.includes(id));
    return (run.view.detail?.recording_reduction ?? []).filter(applies).map((entry) => entry.says).filter(Boolean);
  }

  /** Each arm's lineage drawn now: [{ arm, drawn, unread, past }], from its scenes' drawings. */
  lineageNow() {
    return this.view.arms.map((arm) => {
      const lines = (arm.scene?.crowds ?? []).map((drawing) => drawing.lineage).filter(Boolean);
      return { arm, drawn: lines.reduce((sum, line) => sum + line.drawn, 0), unread: lines.reduce((sum, line) => sum + line.unread, 0), past: lines.reduce((sum, line) => sum + line.past, 0) };
    });
  }
}

/** The most times of a parent's death whose rows lineage reads: past them its lines are not drawn, and the card says so. */
export const LINEAGE_TIMES = 64;

/**
 * The picture's own lines of descent (POPULATIONS.md, "What the view must never draw": descent is no thing in space):
 * for each member drawn that has a parent, a line from where its parent was last recorded to where the member is now.
 * The parent's last place is the reader's at its death, on the side before, read only where that row is read already:
 * nothing is fetched for it, and the card says how many lines are not drawn for that. Off unless the visitor asks, and
 * labelled as lineage. Its buffers are made once for the population's largest epoch: the lines, and each row's
 * parent's last place in the world (`last`, read once for each epoch and kept while the epoch is shown). Nothing is made
 * at a frame but the reader's own answers, of at most LINEAGE_TIMES rows, only while some are still not read.
 */
export class LineageDrawing {
  constructor(drawing, tone) {
    this.drawing = drawing;
    const most = Math.max(1, drawing.most);
    this.points = new Float32Array(most * 6);
    this.last = new Float64Array(most * 3); // each row's parent's last place, in the world
    this.state = new Uint8Array(most); // 0: no parent; 1: its parent's last place read; 2: not read yet; 3: past the times read
    this.times = new Float64Array(most); // scratch: the parents' deaths, in order, each once
    this.needs = new Set(); // scratch: what a parent's last row would need read (it is never fetched)
    this.epoch = null;
    this.geometry = new T.BufferGeometry();
    this.attribute = new T.BufferAttribute(this.points, 3).setUsage(T.DynamicDrawUsage);
    this.geometry.setAttribute("position", this.attribute);
    this.geometry.setDrawRange(0, 0);
    // Over the bodies, as the marks seen through a part are (spatial_scene.js, ghost): a daughter's line begins where its
    // parent was last, often inside its own shape, and an overlay of the picture's own must read.
    this.material = new T.LineBasicMaterial({ color: tone, transparent: true, opacity: 0.85, depthTest: false, depthWrite: false, toneMapped: false });
    this.material.userData.noContact = true;
    this.line = new T.LineSegments(this.geometry, this.material);
    this.line.frustumCulled = false;
    this.line.userData.unpickable = true;
    this.line.renderOrder = 11;
    this.drawn = 0;
    this.unread = 0; // members drawn with a parent whose last place is not read: no line
    this.past = 0; // and those whose parent died at a time past the LINEAGE_TIMES read
  }

  /**
   * Each row's parent's last place, for the epoch of the table `population` (RunView.population): read again only where
   * the epoch changed or a row is still not read. The deaths' times are gathered once, each once, at most LINEAGE_TIMES.
   */
  learn(run, population) {
    const reader = run.populations.get(this.drawing.populationId), track = this.drawing.shape.position_track_id ?? this.drawing.shape.pose_track_id;
    const count = population.count, state = this.state, fresh = this.epoch !== population.epoch;
    if (!fresh && !state.subarray(0, count).includes(2)) return;
    this.epoch = population.epoch;
    let distinct = 0;
    for (let k = 0; k < count; k += 1) {
      if (!fresh && state[k] !== 2) continue;
      state[k] = 0;
      if (!population.has_parent?.[k]) continue;
      const death = deathOf(reader, population.parent[k]);
      if (death === null) continue; // a parent never retired: none of its places is its last
      state[k] = 2;
      if (Number.isNaN(death)) continue; // its table is not read yet: tried again at the next placing
      // Each death's time once, in order (an insertion among a few).
      let at = 0;
      while (at < distinct && this.times[at] < death) at += 1;
      if (at < distinct && this.times[at] === death) continue;
      if (distinct >= LINEAGE_TIMES) continue;
      this.times.copyWithin(at + 1, at, distinct);
      this.times[at] = death;
      distinct += 1;
    }
    const needs = this.needs;
    for (let n = 0; n < distinct; n += 1) {
      needs.clear();
      const death = this.times[n], before = run.entitiesAt(track, death, "before", { needs });
      const places = before.values ?? before.positions; // a pose track gives its places as `positions`
      if (needs.size || !places) continue; // not read: nothing is fetched for lineage
      for (let k = 0; k < count; k += 1) {
        if (state[k] !== 2 || deathOf(reader, population.parent[k]) !== death) continue;
        const row = rowOf(before.numbers, population.parent[k]);
        if (row < 0 || !before.valid[row]) continue;
        this.last[3 * k] = places[3 * row];
        this.last[3 * k + 1] = places[3 * row + 1];
        this.last[3 * k + 2] = places[3 * row + 2];
        state[k] = 1;
      }
    }
    // A death past the times read is said, not drawn.
    for (let k = 0; k < count; k += 1) {
      if (state[k] !== 2) continue;
      const death = deathOf(reader, population.parent[k]);
      if (Number.isNaN(death)) continue;
      let read = false;
      for (let n = 0; n < distinct && !read; n += 1) read = this.times[n] === death;
      if (!read) state[k] = 3;
    }
  }

  /**
   * The lines at the time placed, about `origin`, in the arm's scene: each member drawn now that has a parent whose last
   * place is read, from there to where the member is now, both in the shape's frame at the time.
   */
  place(scene, time, side, origin) {
    const drawing = this.drawing, run = scene.run, population = run.population(drawing.populationId, time, side), at = drawing.found.place;
    let n = 0, unread = 0, past = 0;
    if (population.status === "read" && population.has_parent && at && at.epoch === population.epoch && scene.shown[drawing.index]) {
      this.learn(run, population);
      const frame = scene.frameAt[drawing.index], q = frame.orientation, p = frame.position, s = scene.scale, points = this.points, last = this.last;
      const values = at.values ?? at.positions;
      for (let k = 0; k < population.count; k += 1) {
        if (!this.state[k] || !at.valid[k]) continue;
        if (this.state[k] === 2) unread += 1;
        if (this.state[k] === 3) past += 1;
        if (this.state[k] !== 1) continue;
        writePlace(q, p, origin, s, last[3 * k], last[3 * k + 1], last[3 * k + 2], points, 6 * n);
        writePlace(q, p, origin, s, values[3 * k], values[3 * k + 1], values[3 * k + 2], points, 6 * n + 3);
        n += 1;
      }
    }
    this.drawn = n;
    this.unread = unread;
    this.past = past;
    this.attribute.clearUpdateRanges();
    this.attribute.addUpdateRange(0, Math.max(1, n) * 6);
    this.attribute.needsUpdate = true;
    this.geometry.setDrawRange(0, 2 * n);
    this.line.visible = n > 0;
  }

  dispose() {
    this.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * A member's death, from the first table that lists it as retired: null where every table is read and none does, and
 * NaN where none read does and some table is not read yet (its death may be there).
 */
function deathOf(reader, number) {
  let unread = false;
  for (const epoch of reader?.epochs ?? []) {
    const table = reader.tables.get(epoch.epoch_id), k = table ? rowOf(table.numbers, number) : -1;
    if (table === undefined) unread = true;
    if (k >= 0 && deathAt(table, k) !== null) return deathAt(table, k);
  }
  return unread ? NaN : null;
}
