// A cell's own proteins, for one drawn to scale whose species' file names them by kind (schema/SPECIES_SHAPES.md, "The
// cell's proteins by kind"): in the slab under the cut, each kind as many as its copies put there, sized from its length and
// coloured by its job; and the ribosomes that the slab touches, which they stand among. Nothing here names a species.
//
//   ribosomesTouched   where those ribosomes stand
//   proteinsByKind     which proteins stand in the slab, and where
//   drawProteins       both of these drawn (cell_dress.js, ProteinsPart), and what the page's words need to know of them
//
// The slab is a sample. It holds the share of the cell's proteins that its own volume is of the cell's, and of those in or
// on the membrane the share that its ring of membrane is of the whole; which kinds stand in it is drawn by lot, in
// proportion to their copies. A protein is a plain globule of its own volume (ACROSS below), alone, turned and placed by
// chance: neither its shape nor what it binds to is known here, and none is suggested. No two meet, and none meets a
// ribosome or a pump: every distance is between surfaces, the lumps on them counted.
//
// Everything is placed from streams of chance of its own, so the cell's other parts stand where they stood
// (tests/cell_build.test.mjs), and nothing asks which quality level is worn: a level may draw the globules finer
// (docs/FLUX_AND_LOOK.md, section 13), never more of them or elsewhere.

import * as THREE from "../../three.js";
import { seeded } from "./geometry.js";
import { SPOT, PUMP, CHANNEL } from "../cell_layout.js";
import { MANY, nucleoidOf, proteinsInMany, slabOf, wantedIn } from "./proteins_many.js";
import { crowdOn } from "./proteins_crowd.js";

/** How wide a protein of so many residues is drawn, in nanometres: a ball of its volume, at 110 Da a residue and 1.21 Å³ a dalton (textbook figures). */
export const acrossOf = (residues) => 2 * Math.cbrt((3 * residues * 110 * 1.21e-3) / (4 * Math.PI));
/** Which kinds stand in the membrane's ring: those the species' shelves place in it or on its outer face. One whose side is not known is placed inside. */
export const inMembrane = (side) => side === "in" || side === "outside";
/** How far a ribosome's middle may stand above the cut, as a share of its reach: higher, it would hide the slice it stands in. */
export const PROUD = 0.35;
const PROUD_LUMP = 0.8; // how far a ribosome's lumps stand out from its measured ellipsoids, in nanometres: its neighbours leave them that room

export const turned = (random) => new THREE.Quaternion().setFromEuler(new THREE.Euler(random() * Math.PI * 2, random() * Math.PI * 2, random() * Math.PI * 2));

// ------------------------------------------------------------------ the two surfaces

const rounds = new Map();
/** The points of a ball as three.js counts an icosahedron's (`detail`), and its faces. three.js gives each face points of its own: those at one place are one here. Made once for each `detail`. */
function round(detail) {
  if (rounds.has(detail)) return rounds.get(detail);
  const from = new THREE.IcosahedronGeometry(1, detail).attributes.position, places = new Map(), points = [], index = [];
  for (let at = 0; at < from.count; at++) {
    const way = new THREE.Vector3().fromBufferAttribute(from, at).normalize(), key = way.toArray().map((value) => Math.round(value * 1e4)).join();
    if (!places.has(key)) places.set(key, points.push(way) - 1);
    index.push(places.get(key));
  }
  const ball = { points, index };
  rounds.set(detail, ball);
  return ball;
}

/**
 * A ball with lumps on it, `detail` as three.js counts an icosahedron's: every point pushed out by the lumps near it, joined by
 * place so that the light runs smoothly over the faces. `lumps` of `[height, width]` stand evenly over the ball and a few
 * broad ones make it uneven. Its volume is a unit ball's. The picture's own: it is no protein's shape.
 */
function lumpy(seed, detail, { count, high, tight, broad = 0 }) {
  const random = seeded(seed), lumps = [];
  for (let i = 0; i < count; i++) {
    const y = 1 - (2 * i + 1) / count, angle = i * 2.39996 + random() * 0.5, s = Math.sqrt(1 - y * y);
    lumps.push([new THREE.Vector3(s * Math.cos(angle), y + (random() - 0.5) * 0.1, s * Math.sin(angle)).normalize(), high * (0.55 + random() * 0.9), tight]);
  }
  for (let i = 0; i < 6; i++) lumps.push([new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize(), broad * (0.6 + random() * 0.8), 3]);
  const reachAt = (way) => lumps.reduce((sum, [axis, height, narrow]) => sum + height * Math.exp((way.dot(axis) - 1) * narrow), 1);
  const { points: ways, index } = round(detail), points = ways.map((way) => way.clone().multiplyScalar(reachAt(way)));
  let volume = 0;
  for (let at = 0; at < index.length; at += 3) volume += points[index[at]].dot(new THREE.Vector3().crossVectors(points[index[at + 1]], points[index[at + 2]])) / 6;
  const size = Math.cbrt((4 * Math.PI) / 3 / volume), geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(points.flatMap((point) => point.multiplyScalar(size).toArray()), 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}

const reachOf = (geometry) => {
  const position = geometry.attributes.position, point = new THREE.Vector3();
  let reach = 0;
  for (let at = 0; at < position.count; at++) reach = Math.max(reach, point.fromBufferAttribute(position, at).length());
  return reach;
};

const GLOBULE = 2, SUBUNIT = 5; // 180 and 720 triangles, at Standard: a protein is about 6 pixels across at the cell's stop
const FINER = { globule: 6, subunit: 11 }; // 980 and 2,880, above it: the same lumps, with no corner to be seen in the close-up
/** `geometry`, which says how a level draws the same thing with more faces (`smoother`, cell_levels.js). */
const finerWith = (geometry, make) => ((geometry.userData.finer = make), geometry);

/** A protein's globule, of the volume of a ball of radius 1. Three of them, so that a crowd is not one shape many times over. */
const globule = (seed, detail) => lumpy(seed, detail, { count: 18, high: 0.15, tight: 11, broad: 0.13 });
export const globules = (detail = GLOBULE) => [11, 12, 13].map((seed) => finerWith(globule(seed, detail), () => globule(seed, FINER.globule)));

/**
 * A ribosome's two subunits as its species' file measures them (cell_structures.js, measuredSubunits), a little uneven so that
 * they do not stand smooth among the proteins: along each of its own three axes each is as wide as the measure to the last digit.
 * `few`: with few faces, for hundreds of them.
 */
export function unevenSubunits(shape, scale, few = false) {
  const [detail, fine] = few ? [GLOBULE, 3] : [SUBUNIT, FINER.subunit]; // 180 triangles, and 320 above Standard
  return Object.fromEntries(["large", "small"].map((name, which) => [name, finerWith(subunit(shape[name], 31 + which, scale, detail), () => subunit(shape[name], 31 + which, scale, fine))]));
}

function subunit({ across_nm, axes, centre_nm }, seed, scale, detail) {
  const geometry = lumpy(seed, detail, { count: 70, high: 0.07, tight: 48, broad: 0.03 });
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox, size = max.clone().sub(min), middle = max.clone().add(min).multiplyScalar(-0.5);
  geometry.translate(...middle.toArray()).scale(...across_nm.map((across, axis) => (across * scale) / size.getComponent(axis)));
  return geometry.applyMatrix4(new THREE.Matrix4().makeBasis(...axes.map((axis) => new THREE.Vector3(...axis)))).translate(...centre_nm.map((value) => value * scale));
}

/** How far a point is from an ellipsoid of these half-widths on its own axes; 0 within it (Eberly, "Distance from a point to an ellipsoid", 2013). */
export function fromEllipsoid(point, half) {
  const p = [Math.abs(point.x), Math.abs(point.y), Math.abs(point.z)];
  const over = (t) => p.reduce((sum, value, axis) => sum + ((half[axis] * value) / (t + half[axis] ** 2)) ** 2, -1);
  if (over(0) <= 0) return 0;
  let low = 0, high = Math.hypot(...p) * Math.max(...half);
  for (let step = 0; step < 40; step++) {
    const middle = (low + high) / 2;
    if (over(middle) > 0) low = middle;
    else high = middle;
  }
  return Math.hypot(...p.map((value, axis) => value - (half[axis] ** 2 * value) / (high + half[axis] ** 2)));
}

/** Something that stands in the slab, as what is placed after it asks: how far a point is from its surface, 0 within it. */
function measured(shape, nm, { position, turn }) {
  const back = turn.clone().invert(), at = new THREE.Vector3(), own = new THREE.Vector3();
  const parts = ["large", "small"].map((name) => ({ half: shape[name].across_nm.map((across) => (across / 2) * nm), centre: new THREE.Vector3(...shape[name].centre_nm).multiplyScalar(nm), axes: shape[name].axes.map((axis) => new THREE.Vector3(...axis)) }));
  const far = Math.max(...parts.map(({ half, centre }) => centre.length() + Math.max(...half)));
  return (point, near) => {
    const middle = point.distanceTo(position);
    if (middle > far + near) return middle - far;
    at.copy(point).sub(position).applyQuaternion(back);
    return Math.min(...parts.map(({ half, centre, axes }) => (own.copy(at).sub(centre), fromEllipsoid(own.set(...axes.map((axis) => own.dot(axis))), half))));
  };
}

// ------------------------------------------------------------------ who stands where

/**
 * The ribosomes the slab touches: of the cell's count, as many as have their middle within the slab or no farther from it than a
 * ribosome reaches. No two meet. One that would stand more than PROUD of its reach above the cut is set lower, among the rest. Where the file
 * says that they keep outside the chromosome's region (`kinds.nucleoid`), they do, the cell's count then all beyond it.
 */
export function* ribosomesTouched(env, count, reach) {
  const { nm, slab, body, outline, inside, cut } = env, random = seeded(77), placed = [];
  const core = env.parts.proteins.kinds.nucleoid?.outside.includes("ribosomes") ? nucleoidOf(env) : null, section = body.section - (core?.section(cut - slab / 2) ?? 0), volume = body.volume - (core?.volume ?? 0);
  const wanted = Math.round((count * section * (slab + 2 * reach)) / volume), apart = 2 * reach;
  const alone = (position) => {
    for (const { position: other } of placed) if (Math.abs(other.x - position.x) <= apart && other.distanceTo(position) <= apart) return false;
    return true;
  };
  for (let guard = 0; placed.length < wanted && guard < wanted * 4000; guard++) {
    const position = new THREE.Vector3((random() * 2 - 1) * outline.widest, cut + PROUD * reach - random() * (slab + (1 + PROUD) * reach), (random() * 2 - 1) * outline.apothem);
    if (!core?.holds(position) && inside(position) > reach + (env.membraneNm / 2) * nm && alone(position)) placed.push({ position, turn: turned(random) });
    if (guard % 100 === 0) yield;
  }
  return { placed, wanted };
}

/** As many ribosomes as the slab is filled at the density of: the file's count in the cell drawn, or as its proteins' own count says (`ribosomal.drawn`), in the cell that was counted. */
export function ribosomesAt(env, given) {
  const own = env.parts.proteins.kinds.ribosomal;
  return own?.drawn === "median" ? (own.median * env.body.volume) / env.nm ** 3 / slabOf(env).volume : given;
}

/** What stands in the membrane's edge where the slab's ring runs, as balls: the pumps' lobes and the channels' walls (surface.js). */
function inTheEdge({ has, outline, nm, cut }) {
  const at = (angle, along, inward, radius) => ({ position: outline.walk(angle, along * nm, -inward * nm, cut - 0.5 * nm), radius: radius * nm });
  return [
    ...(has("pumps") ? SPOT.pumps.flatMap((angle) => PUMP.lobes.map(([inward, radius]) => at(angle, 0, inward, radius))) : []),
    ...(has("channels") ? SPOT.channels.flatMap((angle) => [-1, 1].flatMap((side) => [-3, 0, 3].map((inward) => at(angle, (side * CHANNEL.apart) / 2, inward, CHANNEL.wall)))) : []),
  ];
}

/**
 * The proteins of the slab: `{ kind, position, radius, turn }` each, `kind` a row of the file's `rows`. Drawn by lot, then placed
 * the largest first, since the ring of membrane is close to full. `clear` are the ribosomes' measures. In pieces (core/making.js), one protein each.
 */
export function* proteinsByKind(env, kinds, clear, reach) {
  const { nm, slab, body, outline, inside, cut, membraneNm } = env, random = seeded(5101);
  const share = (body.section * slab) / body.volume, ring = (outline.length * slab) / body.area; // the slab's share of the cell, and of its membrane
  const side = kinds.columns.indexOf("side"), copies = kinds.columns.indexOf("copies"), length = kinds.columns.indexOf("length");
  const cell = 2 * reach * Math.max(...kinds.rows.map((row) => acrossOf(row[length]) / 2)) * nm, grid = new Map(), placed = [];
  const key = (x, y, z) => `${x},${y},${z}`, square = (point) => [point.x, point.y, point.z].map((value) => Math.floor(value / cell));
  const put = (mark) => {
    const at = key(...square(mark.position));
    grid.set(at, [...(grid.get(at) || []), mark]);
    placed.push(mark);
  };
  const edge = inTheEdge(env);
  const free = (point, radius) => {
    const [x, y, z] = square(point), room = radius * reach;
    for (let i = x - 1; i <= x + 1; i++) for (let j = y - 1; j <= y + 1; j++) for (let k = z - 1; k <= z + 1; k++) {
      for (const other of grid.get(key(i, j, k)) || []) if (other.position.distanceTo(point) < room + other.radius * reach) return false;
    }
    if (edge.some((ball) => ball.position.distanceTo(point) < room + ball.radius)) return false;
    return clear.every((from) => from(point, room + 2 * nm) > room + PROUD_LUMP * nm);
  };
  // By lot, in proportion to the copies: as many as the slab holds of them all.
  const lot = (rows, part) => {
    const upTo = [];
    let sum = 0;
    for (const row of rows) upTo.push((sum += row[copies]));
    const drawn = Array.from({ length: Math.round(sum * part) }, () => { const ticket = random() * sum; return rows[upTo.findIndex((most) => ticket < most)]; });
    return drawn.sort((a, b) => b[length] - a[length]);
  };
  const low = (radius) => cut - reach * radius - random() * Math.max(0, slab - 2 * reach * radius); // wholly in the slab
  const held = lot(kinds.rows.filter((row) => inMembrane(row[side])), ring);
  yield;
  const loose = lot(kinds.rows.filter((row) => !inMembrane(row[side])), share);
  yield;
  const place = (row, tries, find) => {
    const radius = (acrossOf(row[length]) / 2) * nm;
    for (let guard = 0; guard < tries; guard++) {
      const position = find(radius);
      if (position && free(position, radius)) return put({ kind: row, position, radius, turn: turned(random) }), true;
    }
    return false;
  };
  // In the membrane, its middle at the membrane's; on its outer face, a little sunk into it. The outline is the cut's, and the
  // membrane runs a little outside it deeper in the slab: `inside` says how far.
  for (const row of held) {
    place(row, 6000, (radius) => {
      const out = row[side] === "outside" ? (membraneNm / 2) * nm + radius * 0.6 : 0, s = random() * outline.length, y = low(radius), point = outline.spot(s, out, y);
      return outline.spot(s, out + (inside(point) + out), y);
    });
    yield;
  }
  const inRing = placed.length;
  for (const row of loose) {
    place(row, 4000, (radius) => {
      const point = new THREE.Vector3((random() * 2 - 1) * outline.widest, low(radius), (random() * 2 - 1) * outline.apothem);
      return inside(point) > radius * reach + (membraneNm / 2) * nm ? point : null;
    });
    yield;
  }
  return { placed, inRing, wanted: held.length + loose.length, share, ring };
}

// ------------------------------------------------------------------ drawn

/** The colour each job is drawn in, by its id, as a name of the page's palette (src/page.css, `--job-`): the jobs in the file's order take the five in turn, and `other` is pale. */
export function jobTokens(kinds) {
  let next = 0;
  return new Map(kinds.jobs.map(({ id }) => [id, id === "other" ? "job-other" : `job-${(next += 1)}`]));
}

/** Whether colour may say the proteins' jobs now: it says one thing at a time, so not with "Colour: Status", nor while a flux, a run or a machine's closer view shows. */
export const jobsShow = (lens) => lens.colourBy === "biology" && !lens.flux?.flowing && !lens.machine?.open && !lens.stagePlayer?.playing;

/**
 * Draw the slab's proteins, and hand back what the page says of them. `env` is what the structures' builder knows of the cell
 * (cell_structures.js), `ribosomes` what ribosomesTouched gave. Where there are tens of thousands and `env.later` says so, they are left out of what is
 * drawn now: `coming` then holds the pieces (core/making.js) that place them and say how many stand; it is gone once they do.
 */
export function* drawProteins(env, ribosomes) {
  const { ctx, parts, nm, slab } = env, { count, membrane = 0, kinds } = parts.proteins;
  if (wantedIn(env, kinds) >= MANY) {
    const part = crowdOn(ctx.proteins([], []), kinds, env), crowd = { part, ribosomes, count, inMembrane: membrane, kinds, depth: slab / nm, held: 0, many: { machines: kinds.together ?? [] } };
    const placing = (function* () {
      const made = yield* proteinsInMany(env, kinds, ribosomes, inTheEdge(env));
      yield* part.fill(made);
      delete crowd.coming;
      Object.assign(crowd, { wanted: Object.values(made.wanted).reduce((total, value) => total + value, 0), loose: made.count, kindsDrawn: new Set(made.kind).size, many: made });
    })();
    if (env.later) return Object.assign(crowd, { coming: placing });
    yield* placing;
    part.grow(true);
    return crowd;
  }
  const shapes = globules(), reach = Math.max(...shapes.map(reachOf));
  yield;
  const crowd = yield* proteinsByKind(env, kinds, ribosomes.placed.map((item) => measured(env.ribosome, nm, item)), reach);
  const job = kinds.columns.indexOf("job"), token = jobTokens(kinds);
  const part = ctx.proteins(shapes, crowd.placed.map((mark, index) => ({ ...mark, shape: index % shapes.length, held: index < crowd.inRing, token: token.get(mark.kind[job]) })));
  const drawn = new Set(crowd.placed.map((mark) => mark.kind));
  return {
    part, ribosomes, count, inMembrane: membrane, kinds, depth: slab / nm, share: crowd.share, ring: crowd.ring, wanted: crowd.wanted,
    loose: crowd.placed.length - crowd.inRing, held: crowd.inRing, kindsDrawn: drawn.size, marks: crowd.placed, reach,
  };
}
