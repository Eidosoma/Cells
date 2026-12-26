// Shapes for the protein atlas: the membrane, and the units' schematics. A schematic is drawn from
// counts the inventory states: how many subunits, how many repeats, which auxiliary partners. It is
// no measured structure; its size is about such a protein's and stands for nothing. Where a unit
// wears a published structure instead: protein_units.js.
//
// A unit's form (from the scene) says what to draw:
//   ring      n subunits around one pore                      (Kv, Kir, HCN)
//   chain     one chain folded into n repeats around a pore   (NaV, CaV)
//   junction  two rings of n, one in each cell's membrane      (connexin channels)
//   cage      trimers on the corners of a dodecahedron         (the engineered cage)
// and, for a generic law, a plain stand-in with no subunits:
//   pore, pump, carrier, patch, junction
//
// The builders call add(geometry, tone, position, options) and return how far the shape
// reaches (top, bottom, radius); schematic(form) gathers what they add into a surface a tone.

import * as THREE from "../three.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { NM, facing, matter, stands, tiled } from "./proteins_levels.js";

const TAU = Math.PI * 2;
const WHITE = new THREE.Color(0xffffff), BLACK = new THREE.Color(0x000000);
export const SHEET = 4.2 * NM; // thickness of a membrane, heads and all
const HALF = SHEET / 2;
export const CLEFT = 3.4; // between the two membranes of a junction
export const UPPER = SHEET + CLEFT; // height of the neighbouring cell's membrane above this one
const LIFT = 0.5; // a channel stands a little higher outside the cell than inside

let cache = null;
/** Geometries shared by every unit. */
function shapes() {
  if (cache) return cache;
  const lathe = (points, segments = 40) => new THREE.LatheGeometry(points.map(([r, y]) => new THREE.Vector2(r, y)), segments);
  cache = {
    lobe: new THREE.CapsuleGeometry(1.9, 4.6, 6, 22).translate(0, LIFT, 0), // one subunit across the membrane
    repeat: new THREE.CapsuleGeometry(1.75, 4.9, 6, 22).translate(0, LIFT, 0), // one repeat of a long chain
    core: new THREE.CapsuleGeometry(1.45, 4.4, 6, 18).translate(0, LIFT, 0),
    connexin: new THREE.CapsuleGeometry(1.3, 4.4, 6, 18),
    ball: new THREE.SphereGeometry(1, 24, 16),
    stalk: new THREE.CylinderGeometry(0.42, 0.42, 1, 12),
    // A plain barrel with a hole through it.
    pore: lathe([[1.1, -3.25], [1.9, -3.6], [2.7, -3.2], [2.9, -2.2], [2.9, 2.2], [2.7, 3.2], [1.9, 3.6], [1.1, 3.25], [0.95, 2.2], [0.95, -2.2], [1.1, -3.25]]),
    // An hourglass: a carrier that opens to one side, then the other.
    carrier: lathe([[0, -3.6], [2.2, -3.6], [2.8, -3.0], [2.65, -1.9], [1.3, 0], [2.65, 1.9], [2.8, 3.0], [2.2, 3.6], [0, 3.6]]),
    body: new THREE.CapsuleGeometry(2.5, 2.6, 6, 22),
    disc: new THREE.CylinderGeometry(3.3, 3.3, 0.16, 44),
    circle: new THREE.BufferGeometry().setFromPoints(Array.from({ length: 65 }, (_, index) => new THREE.Vector3(Math.cos((index / 64) * TAU) * 4, 0, Math.sin((index / 64) * TAU) * 4))),
  };
  return cache;
}

/** Auxiliary subunits. An unspecified pairing is drawn as a ghost; a stated one is firm. */
function auxiliary(form, add, reach) {
  const G = shapes();
  for (const item of form.aux || []) {
    const tone = item.firm ? "aux" : "ghost";
    if (item.role === "Kv-beta") {
      // Four small subunits under the channel, inside the cell.
      for (let k = 0; k < item.count; k++) {
        const angle = (k / item.count) * TAU;
        add(G.ball, tone, [Math.cos(angle) * 2.0, -5.5, Math.sin(angle) * 2.0], { scale: 1.35 });
      }
      reach.bottom = Math.min(reach.bottom, -6.9);
    } else if (item.side === "in") {
      add(G.ball, tone, [1.5, -5.7, 0.9], { scale: 1.8 });
      reach.bottom = Math.min(reach.bottom, -7.5);
    } else if (item.role === "alpha2delta") {
      // A large lobe outside the cell, held to the membrane by a thin anchor.
      add(G.ball, tone, [-0.9, 7.2, -0.5], { scale: [2.6, 2.1, 2.3] });
      add(G.stalk, tone, [-3.7, 3.9, -0.5], { scale: [1, 3.6, 1] });
      reach.top = Math.max(reach.top, 9.3);
    } else {
      // One pass through the membrane with a small domain outside.
      add(G.stalk, tone, [4.7, 0.5, 0], { scale: [1, 6.2, 1] });
      add(G.ball, tone, [4.7, 4.6, 0], { scale: 1.45 });
      reach.top = Math.max(reach.top, 6.1);
      reach.radius = Math.max(reach.radius, 6.2);
    }
  }
}

const BUILDERS = {
  ring(form, add) {
    const G = shapes();
    const count = form.subunits, radius = 2.35;
    for (let k = 0; k < count; k++) {
      const angle = (k / count) * TAU + TAU / (2 * count);
      // Neighbouring subunits alternate in shade, so separate chains read as separate.
      add(G.lobe, k % 2 ? "alt" : "main", [Math.cos(angle) * radius, 0, Math.sin(angle) * radius]);
    }
    const reach = { top: 4.7, bottom: -3.7, radius: radius + 1.9 };
    auxiliary(form, add, reach);
    return reach;
  },

  chain(form, add) {
    const G = shapes();
    const count = form.repeats, radius = 1.95;
    // One chain: the repeats share one shade and one core, and short links join them inside the cell.
    add(G.core, "main", [0, 0, 0]);
    for (let k = 0; k < count; k++) {
      const angle = (k / count) * TAU + TAU / (2 * count);
      add(G.repeat, "main", [Math.cos(angle) * radius, 0, Math.sin(angle) * radius]);
      if (k < count - 1) {
        const between = angle + TAU / (2 * count);
        add(G.ball, "alt", [Math.cos(between) * 2.5, -3.75, Math.sin(between) * 2.5], { scale: 0.72 });
      }
    }
    const reach = { top: 4.7, bottom: -4.5, radius: radius + 1.75 };
    auxiliary(form, add, reach);
    return reach;
  },

  junction(form, add) {
    const G = shapes();
    if (form.style === "plain") {
      add(G.pore, "plain", [0, 0.3, 0], { scale: [1, 0.972, 1] });
      add(G.pore, "plain", [0, 7.3, 0], { scale: [1, 0.972, 1] });
      return { top: UPPER + 3.4, bottom: -3.2, radius: 2.9 };
    }
    const count = form.subunits, radius = 2.85;
    for (const [level, tones] of [[0.3, ["main", "alt"]], [7.3, form.hetero ? ["second", "secondAlt"] : ["main", "alt"]]]) {
      for (let k = 0; k < count; k++) {
        const angle = (k / count) * TAU;
        add(G.connexin, tones[k % 2], [Math.cos(angle) * radius, level, Math.sin(angle) * radius]);
      }
    }
    return { top: UPPER + 3.4, bottom: -3.2, radius: radius + 1.3 };
  },

  cage(form, add) {
    // Twenty trimers on the corners of a dodecahedron: sixty subunits.
    const corners = [];
    const source = new THREE.DodecahedronGeometry(5.4).attributes.position;
    for (let index = 0; index < source.count; index++) {
      const point = new THREE.Vector3().fromBufferAttribute(source, index);
      if (!corners.some((other) => other.distanceTo(point) < 0.01)) corners.push(point);
    }
    for (const corner of corners.slice(0, form.trimers)) {
      const out = corner.clone().normalize();
      const side = new THREE.Vector3(0, 1, 0).cross(out);
      if (side.lengthSq() < 0.01) side.set(1, 0, 0);
      side.normalize();
      const up = out.clone().cross(side);
      for (let k = 0; k < 3; k++) {
        const angle = (k / 3) * TAU;
        add(shapes().ball, ["main", "alt", "secondAlt"][k], corner.clone().addScaledVector(side, Math.cos(angle)).addScaledVector(up, Math.sin(angle)).toArray(), { scale: 0.98 });
      }
    }
    return { top: 6.5, bottom: -6.5, radius: 6.6, floats: true };
  },

  pore(form, add) {
    const wide = form.wide ? 1.3 : 1;
    add(shapes().pore, "plain", [0, 0, 0], { scale: [wide, 1, wide] });
    return { top: 3.6, bottom: -3.6, radius: 2.9 * wide };
  },

  pump(form, add) {
    const G = shapes();
    // A body through the membrane and a larger head on the side that takes up ATP.
    add(G.body, "plain", [0, 0, 0]);
    add(G.ball, "plain", [0.6, -5.7, 0], { scale: 3.0 });
    return { top: 3.8, bottom: -8.7, radius: 3.1 };
  },

  carrier(form, add) {
    add(shapes().carrier, "plain", [0, 0, 0]);
    return { top: 3.6, bottom: -3.6, radius: 2.8 };
  },

  patch(form, add) {
    const G = shapes();
    // No protein: a marked stretch of the membrane itself.
    add(G.disc, "plainSoft", [0, HALF + 0.1, 0]);
    add(G.disc, "plainSoft", [0, -HALF - 0.1, 0]);
    add(G.circle, "dashes", [0, HALF + 0.14, 0], { line: true });
    return { top: HALF + 0.4, bottom: -HALF - 0.4, radius: 3.6 };
  },
};

const forms = new Map();
/**
 * A unit's schematic as few surfaces as it has tones, made once for each form: { surfaces: [{ tone, geometry }], lines:
 * [geometry], reach }. The geometries are shared: a clone of a mesh of one is another drawing of it.
 */
export function schematic(form) {
  const key = JSON.stringify(form);
  if (forms.has(key)) return forms.get(key);
  const builder = BUILDERS[form.shape];
  if (!builder) throw new Error(`protein atlas: no shape called ${form.shape}`);
  const parts = new Map(), lines = [], place = new THREE.Object3D(), turn = new THREE.Matrix4().makeRotationX(form.flip ? Math.PI : 0);
  const add = (geometry, tone, at, { scale = 1, line = false } = {}) => {
    place.position.fromArray(at);
    place.scale.fromArray([].concat(scale, scale, scale).slice(0, 3));
    place.updateMatrix();
    const own = (line ? geometry.clone() : geometry.index ? geometry.toNonIndexed() : geometry.clone()).applyMatrix4(place.matrix).applyMatrix4(turn);
    if (line) return lines.push(own);
    own.deleteAttribute("uv");
    parts.set(tone, [...(parts.get(tone) || []), own]);
  };
  const reach = builder(form, add);
  if (form.flip) [reach.top, reach.bottom] = [-reach.bottom, -reach.top];
  const made = { surfaces: [...parts].map(([tone, pieces]) => ({ tone, geometry: mergeGeometries(pieces) })), lines, reach };
  forms.set(key, made);
  return made;
}

/**
 * The points round a rectangle with round corners in the xz plane, one after another: { x, z, nx, nz, at }, the way each faces out
 * and how far along the edge it lies. Corners are true arcs, so a sheet twice as wide as its radius is a disc.
 */
function edgeOf(width, depth, radius) {
  const r = Math.min(radius, width / 2, depth / 2), steps = Math.max(6, Math.round(r * 1.6)), points = [];
  for (let corner = 0; corner < 4; corner++) {
    const cx = (corner === 0 || corner === 3 ? 1 : -1) * (width / 2 - r), cz = (corner < 2 ? 1 : -1) * (depth / 2 - r);
    for (let step = 0; step <= steps; step++) {
      const angle = ((corner + step / steps) * Math.PI) / 2, nx = Math.cos(angle), nz = Math.sin(angle);
      points.push({ x: cx + r * nx, z: cz + r * nz, nx, nz });
    }
  }
  points.push({ ...points[0] });
  let at = 0;
  points.forEach((point, index) => (point.at = index ? (at += Math.hypot(point.x - points[index - 1].x, point.z - points[index - 1].z)) : 0));
  return points;
}

/** The points round an opening, the other way about, as `edgeOf` has them: what is cut faces into it. */
function edgeIn({ x, z, radius }) {
  const steps = Math.max(24, Math.round(radius * 6));
  return Array.from({ length: steps + 1 }, (_, step) => {
    const angle = -(step / steps) * TAU, nx = Math.cos(angle), nz = Math.sin(angle);
    return { x: x - radius * nx, z: z - radius * nz, nx, nz, at: (step / steps) * TAU * radius };
  });
}

export function outline(width, depth, radius = 3) {
  return new THREE.BufferGeometry().setFromPoints(edgeOf(width, depth, radius).slice(0, -1).map(({ x, z }) => new THREE.Vector3(x, 0, z)));
}

// ---- the membrane: two layers of lipids, their heads out and their tails in
const HEAD = 0.44 * NM; // a head's radius; one lipid covers about 0.65 square nanometres of a face
const LIP = 0.42 * NM; // how round the cut's rims are
const FACE = [16 * NM, 19.2 * NM]; // what one copy of a face's picture covers: twenty heads by twenty-eight rows
const CUT = 8 * 0.86 * NM; // and of the cut's, along the edge: eight heads

let pictures = null;
/** The pictures of a face (heads seen from above) and of a cut (heads in two rows, tails between), as shade and as the way they face. */
function lipids() {
  if (pictures) return pictures;
  let seed = 7; // a fixed stream of chance: the same membrane every time
  const chance = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5);
  /** How high round heads ([x, y, radius, tone]) stand over a tile, `scale` points to a unit, and the tone of the one on top; a head at the tile's edge goes on at the other. */
  const domes = (width, height, scale, heads) => {
    const high = new Float32Array(width * height), tone = new Float32Array(width * height);
    for (const [cx, cy, radius, own] of heads) {
      const r = radius * scale, x0 = Math.round(cx * scale), y0 = Math.round(cy * scale), reach = Math.ceil(r);
      for (let dy = -reach; dy <= reach; dy++) for (let dx = -reach; dx <= reach; dx++) {
        const up = r * r - dx * dx - dy * dy;
        if (up <= 0) continue;
        const at = ((y0 + dy + height) % height) * width + ((x0 + dx + width) % width), stands = Math.sqrt(up);
        if (stands > high[at]) (high[at] = stands), (tone[at] = own);
      }
    }
    return { high, tone };
  };
  const shade = (width, height, value, across, along) => {
    const pixels = new Uint8Array(4 * width * height).fill(255);
    for (let at = 0; at < width * height; at++) pixels[4 * at] = pixels[4 * at + 1] = pixels[4 * at + 2] = Math.min(255, 255 * value(at));
    return tiled(new THREE.DataTexture(pixels, width, height), across, along);
  };
  // A face: heads in a loose close packing, none quite in its place.
  const [across, along] = FACE, scale = 20, w = Math.round(across * scale), h = Math.round(along * scale), rows = 28, each = 20, heads = [];
  for (let row = 0; row < rows; row++) for (let n = 0; n < each; n++) heads.push([((n + (row % 2) / 2) * across) / each + 0.16 * chance(), ((row + 0.5) * along) / rows + 0.14 * chance(), HEAD * (1.02 + 0.14 * chance()), 1 + 0.08 * chance()]);
  const face = domes(w, h, scale, heads), round = HEAD * scale;
  // A cut: at each place along it a head at the top and one at the bottom, each with two tails that end short of the middle.
  const fine = 32, cw = Math.round(CUT * fine), ch = Math.round(SHEET * fine), pairs = Array.from({ length: 8 }, (_, n) => [((n + 0.5) * CUT) / 8, 6 * chance()]);
  const ends = domes(cw, ch, fine, pairs.flatMap(([x]) => [[x + 0.1 * chance(), HEAD, HEAD, 1], [x + 0.1 * chance(), SHEET - HEAD, HEAD, 1]]));
  const tail = (at) => {
    const u = (at % cw) / fine, v = Math.floor(at / cw) / fine, deep = Math.min(v, SHEET - v);
    if (deep < HEAD || deep > SHEET / 2 - 0.12) return 0;
    let near = 1;
    for (const [place, turn] of pairs) for (const side of [-0.2, 0.2]) {
      const apart = Math.abs(u - place - side);
      if (apart > 0.22 && apart < CUT - 0.22) continue; // too far off, however it winds
      const off = Math.abs(u - place - side - 0.07 * Math.sin(5.2 * deep + turn + side * 9));
      near = Math.min(near, Math.min(off, CUT - off) / 0.15);
    }
    return near < 1 ? Math.sqrt(1 - near * near) : 0;
  };
  pictures = {
    faceShade: shade(w, h, (at) => (face.high[at] ? face.tone[at] * (0.74 + 0.26 * Math.min(1, (1.5 * face.high[at]) / round)) : 0.64), across, along),
    faceFacing: facing(face.high, w, h, 0.55, across, along),
    cutShade: shade(cw, ch, (at) => (ends.high[at] ? 0.82 + (0.18 * ends.high[at]) / (HEAD * fine) : 0.44 + 0.26 * tail(at)), CUT, SHEET),
    cutFacing: facing(ends.high, cw, ch, 0.6, CUT, SHEET),
  };
  return pictures;
}

/**
 * A stretch of membrane: a wet slab of two layers of lipids, each head a bead of its faces, and the two layers seen where it is
 * cut. Returns { group, body, faces, paint }: `body` the cut's surface and `faces` the two faces' (one mesh each, one material
 * each, to be disposed of with the group), and paint(colour, dark) which colours both by the theme. `openings` ({ x, z, radius },
 * apart from each other and from the rim) are cut through it, for what stands in them to be seen whole.
 */
export function membrane(width, depth, radius = 6, openings = []) {
  const { faceShade, faceFacing, cutShade, cutFacing } = lipids(), rim = edgeOf(width, depth, radius), count = rim.length, rims = [rim, ...openings.map(edgeIn)];
  const faces = matter("membrane", { map: faceShade, normalMap: faceFacing, transparent: true, opacity: 0.86, depthWrite: false });
  const body = matter("cut", { map: cutShade, normalMap: cutFacing, transparent: true, opacity: 0.95, depthWrite: false });
  // What stands in the slab is seen through it, and yet it is a thing: it takes contact shade (core/passes.js, solid).
  faces.userData.solidDepth = body.userData.solidDepth = true;
  // The two faces: a fan each, inside the round of the rims.
  const face = new THREE.BufferGeometry(), points = [], normals = [], places = [], index = [];
  for (const side of [1, -1]) {
    const first = points.length / 3;
    if (openings.length) {
      // Each point once: two of a rim's corners may meet in one.
      const round = rims.map((one) => one.map(({ x, z, nx, nz }) => new THREE.Vector2(x - LIP * nx, z - LIP * nz)).filter((point, at, all) => point.distanceTo(all[(at || all.length) - 1]) > 1e-6));
      for (const { x, y: z } of round.flat()) points.push(x, side * HALF, z), normals.push(0, side, 0), places.push(x, z);
      for (const [a, b, c] of THREE.ShapeUtils.triangulateShape(round[0], round.slice(1))) index.push(first + a, first + (side > 0 ? c : b), first + (side > 0 ? b : c));
      continue;
    }
    points.push(0, side * HALF, 0), normals.push(0, side, 0), places.push(0, 0);
    for (const { x, z, nx, nz } of rim) points.push(x - LIP * nx, side * HALF, z - LIP * nz), normals.push(0, side, 0), places.push(x - LIP * nx, z - LIP * nz);
    for (let n = 1; n < count; n++) index.push(first, first + (side > 0 ? n + 1 : n), first + (side > 0 ? n : n + 1));
  }
  // The cut: from the upper face over a round rim down to the lower one.
  const wall = new THREE.BufferGeometry(), wallPoints = [], wallNormals = [], wallPlaces = [], wallIndex = [], profile = [];
  for (let n = 0; n <= 4; n++) { const turn = (n / 4) * (Math.PI / 2); profile.push([LIP * (Math.sin(turn) - 1), HALF - LIP * (1 - Math.cos(turn)), Math.sin(turn), Math.cos(turn)]); }
  profile.push(...[...profile].reverse().map(([out, y, across, up]) => [out, -y, across, -up]));
  for (const one of rims) {
    const first = wallPoints.length / 3, count = one.length;
    for (const [out, y, across, up] of profile) for (const { x, z, nx, nz, at } of one) wallPoints.push(x + out * nx, y, z + out * nz), wallNormals.push(across * nx, up, across * nz), wallPlaces.push(at, y + HALF);
    for (let row = 0; row + 1 < profile.length; row++) for (let n = 0; n + 1 < count; n++) { const a = first + row * count + n, b = a + count; wallIndex.push(a, a + 1, b, a + 1, b + 1, b); }
  }
  for (const [geometry, p, n, uv, i] of [[face, points, normals, places, index], [wall, wallPoints, wallNormals, wallPlaces, wallIndex]]) {
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(n, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geometry.setIndex(i);
  }
  const group = new THREE.Group();
  for (const mesh of [new THREE.Mesh(wall, body), new THREE.Mesh(face, faces)]) {
    mesh.renderOrder = 2;
    group.add(stands(mesh));
  }
  group.userData.unpickable = true; // a click on the membrane reaches what stands in it
  const paint = (colour, dark = false) => {
    // On a dark page a membrane this large would glare, so it is drawn deeper there.
    faces.color.copy(colour).lerp(dark ? BLACK : WHITE, dark ? 0.42 : 0.24);
    body.color.copy(faces.color).lerp(dark ? BLACK : WHITE, 0.12);
  };
  return { group, body, faces, paint };
}

const marks = new Map();
/**
 * A flat ring on a membrane around a unit: what a species' atlas found, where it differs
 * from the inventory's own candidates. It is a mark beside the unit, never part of its form.
 *   band     an unbroken ring: the species builds the machine from another protein family;
 *   dashes   a broken ring: nothing was found in the species.
 * radius is the ring's inner edge. Geometries are shared between units of one size.
 */
export function findingMark(kind, radius) {
  const key = `${kind}:${radius.toFixed(2)}`;
  if (marks.has(key)) return marks.get(key);
  const outer = radius + 0.5;
  let geometry;
  if (kind === "dashes") {
    // Arcs with gaps as long as themselves, joined into one geometry.
    const count = 2 * Math.round(radius * 1.15);
    const arcs = Array.from({ length: count }, (_, index) => new THREE.RingGeometry(radius, outer, 5, 1, (index / count) * TAU, (TAU / count) * 0.5).toNonIndexed());
    const positions = new Float32Array(arcs.reduce((sum, arc) => sum + arc.attributes.position.array.length, 0));
    let offset = 0;
    for (const arc of arcs) {
      positions.set(arc.attributes.position.array, offset);
      offset += arc.attributes.position.array.length;
      arc.dispose();
    }
    geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  } else {
    geometry = new THREE.RingGeometry(radius, outer, 72, 1);
  }
  geometry.rotateX(-Math.PI / 2); // flat on the membrane
  marks.set(key, geometry);
  return geometry;
}
