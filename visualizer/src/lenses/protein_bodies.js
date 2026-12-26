// What one protein of a species is drawn as, and how a family of them stands together (shelves_view.js, the close-up).
//
// A protein is a lumpy body of its true relative size: the volume of its own length, at one scale with the membrane it
// stands at (one unit is a nanometre). A few shapes are made here and dealt out by the protein's identifier, so that a
// crowd is not one shape many times over and a protein always has the same one. No shape is a protein's own: neither that,
// nor how many helices it has, nor what it binds is in the species' files, and the page says so (`said`).
//
//   codeOf, bodiesFrom   a body in two printable characters, as the file beside the members gives it (tools/lib/build_page.mjs)
//   geometryOf           a shape at one of the finenesses it is drawn at
//   stand                how large a body is each way, by its volume and by the side of the membrane it is on
//   heap, field, strip   where the members of a family stand among each other, those of many small ones, and families beside each other
//   Crowd                all of them drawn, a few instanced meshes however many there are, the near ones finer
//   makeForm             one protein alone, large, for whoever wants to look closer (`shaped` makes its fine shape beforehand, in pieces)

import * as THREE from "../three.js";
import { seeded } from "./parts/geometry.js";
import { acrossOf } from "./parts/proteins.js";
import { SHEET } from "./protein_parts.js";
import { matter, stands } from "./proteins_levels.js";

const HALF = SHEET / 2, GOLDEN = Math.PI * (3 - Math.sqrt(5));
/** The four sides, as the shelves' files name them. */
const SIDES = ["outside", "in", "inside", "not known"];

// ---------------------------------------------------------------- a body in two characters

export const BODIES_FILE = "bodies.json"; // beside a large catalogue's members' files
export const BODIES_FORMAT = "cells.visualizer.protein-bodies@1";
export const SHAPES = 4, TURNS = 5;
// Printable characters that JSON writes as themselves, from the space on.
const LETTERS = Array.from({ length: 95 }, (_, at) => String.fromCharCode(32 + at)).filter((letter) => letter !== '"' && letter !== "\\").join("");
const LEAST = 0.8, MOST = 22, STEPS = LETTERS.length - 2; // nanometres across: from a peptide of two residues to titin's 34,350
const PLAIN = 350; // residues of a protein whose length is not given, for its place alone: about the middle of a catalogue's

/** A number that belongs to an identifier, the same on every visit (FNV-1a). */
export function hashOf(id) {
  let hash = 0x811c9dc5;
  for (let at = 0; at < id.length; at++) hash = Math.imul(hash ^ id.charCodeAt(at), 0x01000193);
  return (hash ^ (hash >>> 15)) >>> 0;
}

/** How a protein is drawn: how wide a ball of its volume is, in nanometres; its side; and which shape it was dealt, turned which way. */
export function bodyOf({ id, length, side }) {
  const dealt = hashOf(String(id)) % (SHAPES * TURNS);
  return { across: acrossOf(length || PLAIN), sized: Boolean(length), side: SIDES.includes(side) ? side : "not known", shape: dealt % SHAPES, turn: Math.floor(dealt / SHAPES) };
}

/** That as two characters: its width on a scale of equal shares (a step is 3.7%), then its side, shape and turn. */
export function codeOf(protein) {
  const body = bodyOf(protein), step = body.sized ? 1 + Math.round((STEPS * Math.log(Math.min(MOST, Math.max(LEAST, body.across)) / LEAST)) / Math.log(MOST / LEAST)) : 0;
  return LETTERS[step] + LETTERS[(SIDES.indexOf(body.side) * TURNS + body.turn) * SHAPES + body.shape];
}

/** The bodies between two places of such a text. */
export function bodiesFrom(text, from, to) {
  const out = [];
  for (let at = from; at < to; at++) {
    const step = LETTERS.indexOf(text[2 * at]), rest = LETTERS.indexOf(text[2 * at + 1]), turns = Math.floor(rest / SHAPES);
    out.push({ across: step > 0 ? LEAST * (MOST / LEAST) ** ((step - 1) / STEPS) : acrossOf(PLAIN), sized: step > 0, side: SIDES[Math.floor(turns / TURNS)], shape: rest % SHAPES, turn: turns % TURNS });
  }
  return out;
}

// ---------------------------------------------------------------- the shapes

/**
 * The balls each shape is run together from: [x, y, z, radius]. The first four are lumps of one, two or three parts; the
 * others stand upright, for a protein that spans its membrane, with something to show on either face. The picture's own.
 */
const LUMPS = [
  [[0, 0, 0, 1], [0.34, 0.3, 0.2, 0.74], [-0.36, -0.2, 0.26, 0.7]],
  [[0.46, 0.1, 0, 0.8], [-0.5, -0.12, 0.05, 0.74], [0, 0.3, -0.3, 0.6]],
  [[0, 0.34, 0.1, 0.78], [0.5, -0.3, 0, 0.66], [-0.46, -0.28, -0.12, 0.7]],
  [[0.1, 0, 0.1, 0.92], [-0.62, 0.28, -0.05, 0.52], [0.36, -0.2, -0.5, 0.56]],
];
const COLUMNS = [
  [[0, 0, 0, 0.62], [0.12, 0.62, 0, 0.56], [-0.08, -0.6, 0.06, 0.58]],
  [[0.08, 0.05, 0, 0.6], [-0.2, 0.66, 0.08, 0.6], [0.2, -0.64, -0.06, 0.46]],
  [[-0.16, 0, 0.02, 0.56], [0.2, 0.04, -0.06, 0.52], [0.06, 0.7, 0.02, 0.46], [-0.04, -0.62, 0, 0.6]],
  [[0, -0.1, 0.08, 0.6], [0.26, 0.6, -0.04, 0.46], [-0.24, 0.52, 0.02, 0.48], [0.02, -0.68, -0.04, 0.5]],
];
/** How finely a shape is drawn: how three.js counts an icosahedron's faces (20 times the square of one more). Far off, at hand, near by, and alone in the close-up. */
const DETAIL = { speck: 0, far: 0, mid: 2, near: 5, alone: 23 };
const BLUR = 1.42; // a column two or three pixels wide loses that much of its colour at its edges, to the membrane's
const made = new Map();

/** How far from the middle the surface lies in a direction: the balls run into each other, softly. */
function reachOf(balls, x, y, z) {
  let sum = 0;
  for (const [a, b, c, r] of balls) {
    const along = a * x + b * y + c * z, off = a * a + b * b + c * c - along * along, inside = r * r - off;
    if (inside > 0) sum += Math.max(0, along + Math.sqrt(inside)) ** 8;
  }
  return Math.max(0.2, sum ** (1 / 8));
}

/** Rounds of bumps over a body, [how many, how high, how narrow], each drawn where the mesh is fine enough to hold it. They lie where they lie at every fineness. */
const BUMPS = [[22, 0.1, 18, 2], [90, 0.045, 85, 5], [300, 0.03, 300, 12]];
/** Each round as { narrow, at }, `at` holding x, y, z and height one bump after the other. */
function bumpsFor(shape, detail) {
  return BUMPS.filter(([, , , least]) => detail >= least).map(([count, high, narrow]) => {
    const random = seeded(71 + shape + count), at = new Float64Array(4 * count);
    for (let i = 0; i < count; i++) {
      const y = 1 - (2 * i + 1) / count, angle = i * GOLDEN + random() * 0.9, ring = Math.sqrt(1 - y * y);
      at.set([ring * Math.cos(angle), y, ring * Math.sin(angle), high * (0.3 + 1.2 * random())], 4 * i);
    }
    return { narrow, at };
  });
}

/** How much further out the bumps bring the surface in a direction. They lie from the top down, so that only those within reach of its height are asked. */
function bumped(rounds, x, y, z) {
  let more = 1;
  for (const { narrow, at } of rounds) {
    const count = at.length / 4, reach = Math.sqrt(12 / narrow) + 1e-6, rank = (height) => ((1 - height) * count - 1) / 2;
    const from = 4 * Math.max(0, Math.floor(rank(y + reach))), to = 4 * Math.min(count, Math.ceil(rank(y - reach)) + 1);
    let sum = 0;
    for (let k = from; k < to; k += 4) {
      const near = (at[k] * x + at[k + 1] * y + at[k + 2] * z - 1) * narrow;
      if (near > -6) sum += at[k + 3] * Math.exp(near);
    }
    more += sum;
  }
  return more;
}

/** The directions a mesh's points lie in, and its faces: { ways, index }. Every shape of one fineness is drawn out from the same ones. */
const spheres = new Map();
function* sphereOf(kind, level) {
  const cuts = DETAIL[level] + 1, name = level === "speck" ? `${level}|${kind}` : cuts;
  if (spheres.has(name)) return spheres.get(name);
  const from = (level !== "speck" ? new THREE.IcosahedronGeometry(1) : kind === "column" ? new THREE.BoxGeometry(1, 1, 1).toNonIndexed() : new THREE.OctahedronGeometry(1)).attributes.position;
  const places = new Map(), ways = [], index = [], way = new THREE.Vector3(), [a, b, c] = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], step = (value) => Math.round(value * 1e4) + 10001;
  const placeOf = () => {
    const { x, y, z } = way.normalize(), key = (step(x) * 20003 + step(y)) * 20003 + step(z);
    if (!places.has(key)) places.set(key, ways.push(x, y, z) / 3 - 1);
    return places.get(key);
  };
  // Each face is cut into rows from its first edge up to its third corner.
  for (let face = 0; face < from.count; face += 3) {
    if (cuts > 9 && face % 15 === 0) yield;
    [a, b, c].forEach((corner, k) => corner.fromBufferAttribute(from, face + k));
    const rows = Array.from({ length: cuts + 1 }, (_, up) => Array.from({ length: cuts - up + 1 }, (_, along) => placeOf(way.set(0, 0, 0).addScaledVector(a, cuts - up - along).addScaledVector(b, along).addScaledVector(c, up))));
    for (let up = 0; up < cuts; up++) for (let k = 0; k < cuts - up; k++) {
      index.push(rows[up][k], rows[up][k + 1], rows[up + 1][k]);
      if (k + 1 < cuts - up) index.push(rows[up][k + 1], rows[up + 1][k + 1], rows[up + 1][k]);
    }
  }
  const sphere = { ways: Float64Array.from(ways), index };
  spheres.set(name, sphere);
  return sphere;
}

/**
 * One shape at one fineness, of the volume of a ball of radius 1 (a column's height is 2, and its width is what gives it that
 * volume: `stand` sets both). Its underside is darkened in its own colours: a body in a crowd has little light from below.
 */
export function geometryOf(kind, shape, level = "mid") {
  const work = shaping(kind, shape, level);
  for (;;) {
    const { done, value } = work.next();
    if (done) return value;
  }
}

/** A protein's finest shape made beforehand, a few milliseconds at a time, the page's own work let in between: `makeForm` then has it at hand. */
export async function shaped(protein) {
  const body = bodyOf(protein);
  for (const _ of shaping(stand(body).kind, body.shape, "alone")) await new Promise((resolve) => setTimeout(resolve));
}

/** geometryOf's work, in pieces where the shape is a fine one: made once, and kept. */
function* shaping(kind, shape, level) {
  const name = `${kind}|${shape}|${level}`;
  if (made.has(name)) return made.get(name);
  const balls = (kind === "column" ? COLUMNS : LUMPS)[shape], detail = DETAIL[level], bumps = bumpsFor(shape, detail), { ways, index } = yield* sphereOf(kind, level), points = new Float64Array(ways.length);
  for (let at = 0; at < ways.length; at += 3) {
    if (at % 3600 === 3597) yield;
    const x = ways[at], y = ways[at + 1], z = ways[at + 2], out = reachOf(balls, x, y, z) * bumped(bumps, x, y, z);
    points[at] = x * out;
    points[at + 1] = y * out;
    points[at + 2] = z * out;
  }
  // A column stands from -1 to 1; then either has the volume of a unit ball. Of few triangles its ends would be tips, and only they stand out
  // of the membrane: they are drawn blunt, so that as much of its colour shows from far as from near.
  if (kind === "column") {
    let low = Infinity, high = -Infinity;
    for (let at = 1; at < points.length; at += 3) (low = Math.min(low, points[at])), (high = Math.max(high, points[at]));
    for (let at = 1; at < points.length; at += 3) {
      const y = (2 * (points[at] - low)) / (high - low) - 1;
      points[at] = detail ? y : Math.sign(y) * Math.sqrt(Math.abs(y));
    }
  }
  if (points.length > 3600) yield;
  const [a, b, c] = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  let volume = 0;
  for (let at = 0; at < index.length; at += 3) volume += a.fromArray(points, 3 * index[at]).dot(b.fromArray(points, 3 * index[at + 1]).cross(c.fromArray(points, 3 * index[at + 2]))) / 6;
  const grow = (4 * Math.PI) / 3 / volume, wider = kind === "column" ? Math.sqrt(grow) * (level === "speck" ? BLUR : 1) : Math.cbrt(grow);
  for (let at = 0; at < points.length; at++) if (kind !== "column" || at % 3 !== 1) points[at] *= wider;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(points), 3));
  geometry.setIndex(index);
  if (points.length > 3600) yield;
  geometry.computeVertexNormals();
  const normal = geometry.attributes.normal, shade = new Float32Array(points.length);
  for (let at = 0; at < points.length; at += 3) {
    const hollow = Math.min(1, a.fromArray(points, at).length() / (kind === "column" ? 0.8 : 1.0));
    shade.fill((0.62 + 0.38 * Math.min(1, 0.72 + 0.6 * normal.getY(at / 3))) * (0.7 + 0.3 * hollow), at, at + 3);
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(shade, 3));
  geometry.computeBoundingSphere();
  geometry.userData.shared = true;
  if (!made.has(name)) made.set(name, geometry); // two may have asked at once
  return made.get(name);
}

// ---------------------------------------------------------------- how a body stands

const OUT = 1.15; // how far, in nanometres, the least protein across a membrane shows on either face

/**
 * How large a body is each way: { kind, wide, high }, its half width and half height in nanometres. A protein across its
 * membrane is a column, long enough to show on both faces and as wide as its volume then leaves it; any other is a lump.
 */
export function stand(body) {
  if (body.size) return body.size; // worked out before, or something else stands in its place
  const round = body.across / 2, high = body.side === "in" ? Math.max(HALF + OUT, round * 1.12) : round;
  return (body.size = body.side === "in" ? { kind: "column", wide: Math.sqrt(round ** 3 / high), high } : { kind: "lump", wide: round, high });
}

/** How far the lumps of a shape stand out past `wide`: its neighbours leave it that room. */
const LUMPY = 1.06;

/** The height of a body's middle over its membrane's middle (`in` a membrane, on its face, under it), or over the floor it stands on. */
export function heightOf(body, size, floor = null) {
  if (floor !== null) return floor + size.high * 0.94;
  if (body.side === "in") return 0;
  return body.side === "inside" ? -HALF - size.high * 0.94 : HALF + size.high * 0.94;
}

// ---------------------------------------------------------------- how proteins stand together

const ROOM = 1.16; // of the ground a disc covers, how much it is given on a spiral: neighbours then just touch
const RANK = { in: 0, outside: 1, inside: 2, "not known": 3 };
const HAIR = 0.06; // what a disc in a strip is given beyond its own, in nanometres: as much as may lie between two of the lines the strip is measured on
const reachOut = (size) => size.wide * LUMPY + 0.12; // from a body's middle to its neighbour's room, in nanometres

/** Discs of the given radii on a spiral from the middle, each given the ground it covers: no search, however many. `core`: room left free in the middle. */
function spiral(radii, core = 0) {
  const x = new Float32Array(radii.length), z = new Float32Array(radii.length);
  let ground = core * core;
  for (let at = 0; at < radii.length; at++) {
    const own = ROOM * radii[at] ** 2, out = Math.max(core && core + radii[at], Math.sqrt(ground + own / 2));
    x[at] = Math.cos(at * GOLDEN) * out;
    z[at] = Math.sin(at * GOLDEN) * out;
    ground += own;
  }
  if (!core && radii.length < 12) {
    // A few stand round their own middle.
    const mx = x.reduce((sum, value) => sum + value, 0) / radii.length, mz = z.reduce((sum, value) => sum + value, 0) / radii.length;
    for (let at = 0; at < radii.length; at++) (x[at] -= mx), (z[at] -= mz);
  }
  let radius = core;
  for (let at = 0; at < radii.length; at++) radius = Math.max(radius, Math.hypot(x[at], z[at]) + radii[at]);
  return { x, z, radius };
}

/** Each body's middle over the shelf's own height, `up` from where it would stand alone; and the height of the whole. */
function heights(bodies, sizes, floor, up = null) {
  let top = 0;
  const y = new Float32Array(bodies.length);
  for (let at = 0; at < bodies.length; at++) {
    y[at] = heightOf(bodies[at], sizes[at], floor ? 0 : null) + (up && (floor || bodies[at].side !== "inside") ? up[at] : 0);
    top = Math.max(top, y[at] + sizes[at].high);
  }
  return { y, top };
}

/**
 * Where the members of a family stand among each other, told from the family's middle: { x, y, z, sizes, radius, top }.
 * At a membrane (`floor` false) what spans it stands in it as a raft, and the rest at its own face of it. On a compartment's
 * floor a family of some size is a low mound, every member on its surface, so that each is seen and none lies under another.
 * `core`: room in the middle for a unit's own form.
 */
export function heap(bodies, { floor = false, core = 0 } = {}) {
  const count = bodies.length, sizes = bodies.map(stand), x = new Float32Array(count), z = new Float32Array(count), up = new Float32Array(count);
  // What spans the membrane first, then what stands at its faces; of each, the large ones nearer the middle, not strictly.
  const order = Array.from(bodies, (_, at) => at), loose = bodies.map((body, at) => body.across * (0.8 + 0.4 * (((at * 7919) % 97) / 97)));
  order.sort((a, b) => (floor ? 0 : RANK[bodies[a].side] - RANK[bodies[b].side]) || loose[b] - loose[a] || a - b);
  const laid = spiral(order.map((at) => reachOut(sizes[at])), core), { radius } = laid;
  // The mound: the disc its members cover, laid over a low cap of the same surface.
  const lift = count > 7 && (floor || bodies[order[0]].side === "outside") ? Math.min(floor ? 16 : 8, 0.55 * radius) : 0;
  const base = lift ? Math.sqrt(radius ** 2 - lift ** 2) : radius, bend = lift ? (base ** 2 + lift ** 2) / (2 * lift) : 0;
  order.forEach((at, turn) => {
    const out = Math.hypot(laid.x[turn], laid.z[turn]), angle = lift ? Math.acos(Math.max(-1, 1 - out ** 2 / (2 * bend ** 2))) : 0, shrink = lift && out > 1e-6 ? (bend * Math.sin(angle)) / out : 1;
    x[at] = laid.x[turn] * shrink;
    z[at] = laid.z[turn] * shrink;
    up[at] = lift ? Math.max(0, bend * Math.cos(angle) - (bend - lift)) : 0;
  });
  return { x, z, sizes, ...heights(bodies, sizes, floor, up), radius: lift ? base + 1 : radius };
}

/** The room a small family of so many is given in a field, by how far it reaches: two or three do not fill the disc round them. */
const clumpOf = (radius, count) => radius * (count === 2 ? 0.91 : count === 3 ? 0.95 : 0.98) + 0.45;

/**
 * What gathers many small families, or proteins alone in theirs, is no family and stands as none: a field, `depth` from back
 * to front, strewn with them as they come, the members of each small family touching. `families` is a list of lists of bodies.
 * Told from the field's middle, as `heap` tells a family's.
 */
export function field(families, depth, { floor = false } = {}) {
  const bodies = families.flat(), sizes = bodies.map(stand), count = bodies.length, x = new Float32Array(count), z = new Float32Array(count);
  let from = 0;
  const clumps = families.map((family, turn) => {
    const own = family.length > 1 ? spiral(sizes.slice(from, from + family.length).map(reachOut)) : null, clump = { from, own, radius: own ? clumpOf(own.radius, family.length) : reachOut(sizes[from]) + 0.15, turn: (turn * 7919 + 13) % 1009 };
    from += family.length;
    return clump;
  });
  // As they come: no order of size, so that no line is seen; only the few largest first, which would leave holes later.
  const large = 2.2 * Math.sqrt(clumps.reduce((sum, clump) => sum + clump.radius ** 2, 0) / Math.max(1, clumps.length));
  clumps.sort((a, b) => (b.radius > large) - (a.radius > large) || a.turn - b.turn || a.from - b.from);
  const { places, width } = strip(clumps.map((clump) => clump.radius), depth, 0, false);
  clumps.forEach(({ from: first, own, turn }, at) => {
    const cos = Math.cos(turn), sin = Math.sin(turn); // each small family turned its own way
    for (let k = 0; k < (own ? own.x.length : 1); k++) {
      x[first + k] = places[at].x + (own ? cos * own.x[k] - sin * own.z[k] : 0) - width / 2;
      z[first + k] = places[at].z + (own ? sin * own.x[k] + cos * own.z[k] : 0);
    }
  });
  return { x, z, sizes, ...heights(bodies, sizes, floor), width, depth };
}

/** How much ground a field of such families takes, in square nanometres, before it is laid: what a layout is planned by. */
export const groundOf = (families) =>
  families.reduce((sum, family) => {
    const radii = family.map((body) => reachOut(stand(body)));
    return sum + 4 * (family.length > 1 ? clumpOf(1.1 * Math.sqrt(ROOM * radii.reduce((all, radius) => all + radius ** 2, 0)) + (family.length < 4 ? 0.25 * radii[0] : 0), family.length) : radii[0] + 0.15) ** 2;
  }, 0);

/**
 * Discs in a strip `depth` from back to front, each as far to the left as it can stand: where the middle of each stands, and
 * how wide the strip then is. The largest first, or (`sorted` false) in the order given.
 */
export function strip(radii, depth, gap = 0, sorted = true) {
  const order = radii.map((radius, at) => ({ at, radius: radius + gap / 2 })), places = new Array(radii.length);
  if (sorted) order.sort((a, b) => b.radius - a.radius || a.at - b.at);
  // How far to the right the ground is taken, at lines `step` apart from back to front: all that is asked of what stands already.
  const least = order.reduce((small, { radius }) => Math.min(small, radius), Infinity), step = Math.min(1.5, Math.sqrt(8 * HAIR * least)), lines = Math.max(1, Math.ceil(depth / step)), taken = new Float32Array(lines + 1);
  let width = 0;
  for (const { at, radius } of order) {
    const room = Math.max(0, depth / 2 - radius), tries = Math.min(sorted ? 21 : 9, 1 + 2 * Math.ceil(room / Math.max(1, 0.6 * radius))), shift = sorted || tries === 1 ? 0 : ((at * 0.618) % 1) - 0.5;
    const reach = radius + HAIR, square = reach * reach;
    let bestX = Infinity, bestZ = 0;
    for (let k = 0; k < tries; k++) {
      const z = tries === 1 ? 0 : Math.max(-room, Math.min(room, -room + (2 * room * (k + shift)) / (tries - 1))), middle = z + depth / 2;
      let x = radius;
      for (let line = Math.max(0, Math.ceil((middle - reach) / step)), last = Math.min(lines, Math.floor((middle + reach) / step)); line <= last && x < bestX; line++) {
        if (taken[line] <= x - reach) continue;
        const off = line * step - middle, held = taken[line] + Math.sqrt(Math.max(0, square - off * off));
        if (held > x) x = held;
      }
      if (x < bestX - 1e-6) (bestX = x), (bestZ = z);
    }
    places[at] = { x: bestX, z: bestZ, radius };
    width = Math.max(width, bestX + radius);
    const middle = bestZ + depth / 2;
    for (let line = Math.max(0, Math.ceil((middle - reach) / step)), last = Math.min(lines, Math.floor((middle + reach) / step)); line <= last; line++) {
      const off = line * step - middle, edge = bestX + Math.sqrt(Math.max(0, square - off * off));
      if (edge > taken[line]) taken[line] = edge;
    }
  }
  return { places, width };
}

/** The room of a unit's shape, as that of a body (`stand`). */
export const roomOf = (radius) => ({ kind: "form", wide: radius, high: HALF + 2 });

// ---------------------------------------------------------------- very many bodies, drawn

const LEVELS = ["speck", "far", "mid", "near"], KINDS = ["lump", "column"], KEPT = LEVELS.length * KINDS.length * SHAPES;
/** From how many pixels across a body is drawn finer (`LEVELS`); and the most triangles a crowd may take, over which fewer are. */
const FINER = [0, 4.5, 10, 32];
export const MOST_FACES = 520_000;
const facesOf = LEVELS.map((level) => (level === "speck" ? 12 : 20 * (DETAIL[level] + 1) ** 2));

/**
 * Many bodies as a few instanced meshes: one for each shape and fineness, whatever their number. What stands where is written
 * once, into arrays of the crowd's own; the meshes hold copies of it, dealt out by how large each body is on the screen
 * (`deal`), again only when the camera has come to stand elsewhere. Colours and places change for the bodies named, and no others.
 */
export class Crowd {
  constructor(count, material) {
    Object.assign(this, { count, material, group: new THREE.Group() });
    this.matrix = new Float32Array(count * 16);
    this.colour = new Float32Array(count * 3).fill(1);
    this.across = new Float32Array(count);
    this.form = new Uint8Array(count); // which kind and shape
    this.kept = new Int16Array(count).fill(-1); // which mesh holds it, and at which place
    this.slot = new Uint32Array(count);
    this.meshes = new Array(KEPT).fill(null);
    this.group.userData.unpickable = true;
  }

  /** Body `at`: what it is, how large (`stand`), where its middle is, and how far over to the right it leans. */
  put(at, body, size, { x, y, z }, lean = 0) {
    const turn = ((body.turn + 0.37 * ((at * 7) % 5)) / TURNS) * 2 * Math.PI, cos = Math.cos(turn), sin = Math.sin(turn), over = Math.cos(lean), aside = Math.sin(lean), m = this.matrix, o = at * 16;
    m[o] = cos * over * size.wide;
    m[o + 1] = -cos * aside * size.wide;
    m[o + 2] = -sin * size.wide;
    m[o + 4] = aside * size.high;
    m[o + 5] = over * size.high;
    m[o + 8] = sin * over * size.wide;
    m[o + 9] = -sin * aside * size.wide;
    m[o + 10] = cos * size.wide;
    m[o + 12] = x;
    m[o + 13] = y;
    m[o + 14] = z;
    m[o + 15] = 1;
    this.across[at] = body.across;
    this.form[at] = (size.kind === "column" ? SHAPES : 0) + body.shape;
  }

  /** Nothing is drawn of body `at`: something else stands in its place. */
  leave(at) {
    this.matrix.fill(0, 16 * at, 16 * at + 12);
    this.across[at] = 0;
  }

  /**
   * Deals the bodies out for a view { eye, ahead, focal, wide }: where the eye is, which way it looks, how many pixels a thing as
   * wide as its distance takes, and how far from its middle the picture reaches, as a share of the distance. The nearer ones are
   * drawn finer, as many as `most` triangles allow; what the picture does not show is drawn coarsest.
   */
  deal({ eye, ahead, focal, wide }, most = MOST_FACES) {
    const { count, matrix, across, form, kept, slot } = this, at = new Float32Array(count), counts = new Uint32Array(KEPT);
    for (let k = 0, o = 12; k < count; k++, o += 16) {
      const x = matrix[o] - eye.x, y = matrix[o + 1] - eye.y, z = matrix[o + 2] - eye.z, deep = x * ahead.x + y * ahead.y + z * ahead.z, away = x * x + y * y + z * z;
      at[k] = deep > 0 && away - deep * deep < (wide * deep) ** 2 ? (across[k] * focal) / Math.max(1, Math.sqrt(away)) : 0;
    }
    // Where finer drawing would take too much, only what is larger still is drawn so.
    let least = FINER;
    const levelOf = (size) => (size >= least[3] ? 3 : size >= least[2] ? 2 : size >= least[1] ? 1 : 0), more = at.filter((size) => size >= FINER[1]);
    for (let look = 0; look < 30; look++) {
      let faces = (count - more.length) * facesOf[0];
      for (let k = 0; k < more.length; k++) faces += facesOf[levelOf(more[k])];
      if (faces <= most) break;
      least = least.map((size) => size * 1.15);
    }
    for (let k = 0; k < count; k++) {
      const level = levelOf(at[k]);
      kept[k] = level * 2 * SHAPES + (level ? form[k] : form[k] - (form[k] % SHAPES)); // of a speck no shape is told
      slot[k] = counts[kept[k]]++;
    }
    counts.forEach((many, k) => this.room(k, many));
    for (let k = 0; k < count; k++) this.copy(k);
    for (const mesh of this.meshes) if (mesh?.count) mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
  }

  /** Room for `many` in one of the meshes, which is made when it is first wanted. */
  room(k, many) {
    let mesh = this.meshes[k];
    if (mesh && mesh.instanceMatrix.count < many) {
      this.group.remove(mesh);
      mesh.dispose();
      mesh = null;
    }
    if (!mesh) {
      if (!many) return;
      const kind = Math.floor((k % (2 * SHAPES)) / SHAPES), level = Math.floor(k / (2 * SHAPES));
      mesh = new THREE.InstancedMesh(geometryOf(KINDS[kind], k % SHAPES, LEVELS[level]), this.material, Math.ceil(many * (level ? 1.3 : 1)));
      mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(mesh.instanceMatrix.count * 3), 3);
      mesh.frustumCulled = false;
      mesh.renderOrder = this.order ?? 4;
      this.meshes[k] = stands(mesh);
      this.group.add(mesh);
    }
    mesh.count = many;
  }

  /** The bodies from one to another are gone from their places (`[from, to]`), or all are back (null): drawn at no size meanwhile. */
  send(away) {
    const before = this.away || null;
    this.away = away;
    for (const span of [before, away]) for (let k = span?.[0] ?? 0; k < (span?.[1] ?? 0); k++) {
      const mesh = this.copy(k, true, false);
      if (mesh) mesh.instanceMatrix.needsUpdate = true;
    }
  }

  copy(k, placed = true, coloured = true) {
    const mesh = this.meshes[this.kept[k]], to = this.slot[k];
    if (!mesh) return null;
    const size = this.away && k >= this.away[0] && k < this.away[1] ? 0 : 1;
    if (placed) for (let n = 0; n < 16; n++) mesh.instanceMatrix.array[to * 16 + n] = this.matrix[k * 16 + n] * (n < 12 ? size : 1);
    if (coloured) for (let n = 0; n < 3; n++) mesh.instanceColor.array[to * 3 + n] = this.colour[k * 3 + n];
    return mesh;
  }

  /** Colours the bodies from `from` to `to`: `colourOf(at)` gives each a THREE.Color. */
  paint(from, to, colourOf) {
    for (let k = from; k < to; k++) {
      const { r, g, b } = colourOf(k);
      this.colour[3 * k] = r;
      this.colour[3 * k + 1] = g;
      this.colour[3 * k + 2] = b;
      const mesh = this.copy(k, false);
      if (mesh) mesh.instanceColor.needsUpdate = true;
    }
  }

  /** Moves a body, leaning so far over to the right. The meshes alone hear of it: where it stands is as it was put. */
  move(k, x, y, z, lean = 0) {
    const mesh = this.meshes[this.kept[k]], to = this.slot[k] * 16, from = k * 16, own = this.matrix, over = Math.cos(lean), aside = Math.sin(lean);
    if (!mesh) return;
    const into = mesh.instanceMatrix.array;
    for (let n = 0; n < 12; n += 4) {
      into[to + n] = over * own[from + n] + aside * own[from + n + 1];
      into[to + n + 1] = over * own[from + n + 1] - aside * own[from + n];
      into[to + n + 2] = own[from + n + 2];
    }
    into[to + 12] = x;
    into[to + 13] = y;
    into[to + 14] = z;
    mesh.instanceMatrix.needsUpdate = true;
  }

  /** How many triangles and draws it takes as it is dealt. */
  get cost() {
    return this.meshes.reduce((sum, mesh) => (mesh?.count ? { faces: sum.faces + (mesh.count * mesh.geometry.index.count) / 3, draws: sum.draws + 1, bodies: sum.bodies + mesh.count } : sum), { faces: 0, draws: 0, bodies: 0 });
  }

  dispose() {
    for (const mesh of this.meshes) mesh?.dispose();
    this.meshes.fill(null);
    this.group.clear();
  }
}

let softDisc = null;
/** A round shade, darkest in the middle: the little light under a body, laid on what it stands on. */
export function underneath() {
  if (!softDisc) {
    const side = 32, data = new Uint8Array(side * side * 4);
    for (let at = 0; at < side * side; at++) {
      const out = Math.hypot((at % side) - side / 2 + 0.5, Math.floor(at / side) - side / 2 + 0.5) / (side / 2);
      data.set([255, 255, 255, Math.round(255 * Math.max(0, 1 - out) ** 1.4)], 4 * at);
    }
    softDisc = new THREE.DataTexture(data, side, side);
    softDisc.magFilter = softDisc.minFilter = THREE.LinearFilter;
    softDisc.needsUpdate = true;
  }
  return new THREE.MeshBasicMaterial({ map: softDisc, transparent: true, depthWrite: false, opacity: 0.5 });
}

// ---------------------------------------------------------------- one protein alone

/** How a body's shape was come by, in one sentence: the words under a protein that is looked at closely. */
export function saidOf(body, length) {
  if (!body.sized) return "A plain lump of a middling size: its length is not given here, and its own shape is not drawn.";
  return `${body.side === "in" ? "A plain body" : "A plain lump"} of the size its length gives it (${length.toLocaleString("en-US")} amino acids). Its own shape is not drawn.`;
}

/**
 * One protein as a group of its own, a unit to the nanometre: its body, its middle at its membrane's middle where it stands at
 * one and at its own where it does not. Whoever asks disposes of its material; its geometry is shared. `colour` is what its
 * side is drawn in. See ShelvesView.formOf for the rest of what the close-up is given.
 */
export function makeForm(protein, { fine = true, colour = "#888888" } = {}) {
  const body = bodyOf(protein), size = stand(body), sits = protein.side === "not known" ? "not known" : protein.side;
  const geometry = geometryOf(size.kind, body.shape, fine ? "alone" : "near");
  const material = matter("body", { color: new THREE.Color(colour), vertexColors: true });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.scale.set(size.wide, size.high, size.wide);
  mesh.rotation.y = (body.turn / TURNS) * Math.PI * 2;
  mesh.position.y = sits === "not known" ? 0 : heightOf(body, size);
  const group = new THREE.Group();
  group.add(mesh);
  const box = geometry.boundingBox || (geometry.computeBoundingBox(), geometry.boundingBox);
  const wide = Math.max(-box.min.x, box.max.x, -box.min.z, box.max.z) * size.wide;
  return {
    group,
    perNm: 1,
    reach: { top: mesh.position.y + box.max.y * size.high, bottom: mesh.position.y + box.min.y * size.high, radius: wide },
    sits,
    said: saidOf(body, protein.length),
  };
}
