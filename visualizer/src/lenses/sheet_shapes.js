// The shapes of the sheet of cells (sheet_parts.js draws them, sheet_levels.js dresses them): the cells' uneven outlines, their swollen tops
// and their walls, what each cell holds, and the finished cell itself as it stands in the middle. In the cell's frame, where a cell is 18.4
// across. No surface, no colour and no part of the map is here.
//
// Each shape is drawn in one of three grains (GRAIN), one for each quality level: more points on the same surface. What takes more than a
// few milliseconds is an iterator of pieces (core/making.js), so that it can be made a little in each frame; `whole` takes one to its end.

import * as THREE from "../three.js";
import { CUT, STYLE, NUCLEUS_HOME, ER_HOME, MITO_AT_SURFACE } from "./cell_layout.js";
import { organelles } from "./cell_structures.js";
import { seeded, radial } from "./parts/geometry.js";

/** The picture's choices, in units of the cell's frame: how far a cell's top swells, how far it stands above a flat one, and the room between two cells. */
const SWELL = 3.7, OVER = 0.9, GAP = 0.9;
/** How far a corner of the sheet may stand from its place in an even one, as a share of the distance between two cells; and how round a cell's corners are, as the power in the sum that joins its sides (`outlineOf`). */
const UNEVEN = 0.17, ROUND = 14;

/**
 * How fine the shapes are drawn at each level, within what a level may draw (`GRADES`, core/quality.js): points round a cell and steps from
 * the middle of its top to its edge, for the sheet's own (`cell`, and its far side `cup`) and those beyond it; and for what a cell holds,
 * segments round and along each kind. `whole`: the finished cell in the middle with every face it has in its own picture.
 */
export const GRAIN = {
  standard: { cell: { around: 20, top: [0.5, 0.8, 0.95] }, cup: 12, beyond: { around: 12, top: [0.8] }, nucleus: [11, 6], er: 6, golgi: 4, mitochondrion: [1, 5], chloroplast: [6, 3], pegs: 4, rim: [60, 5], whole: false },
  high: { cell: { around: 28, top: [0.3, 0.55, 0.75, 0.9, 0.97] }, cup: 12, beyond: { around: 20, top: [0.5, 0.85] }, nucleus: [18, 10], er: 16, golgi: 8, mitochondrion: [2, 7], chloroplast: [8, 5], pegs: 6, rim: [96, 6], whole: false },
  film: { cell: { around: 60, top: [0.14, 0.27, 0.4, 0.52, 0.63, 0.73, 0.81, 0.88, 0.93, 0.965, 0.99] }, cup: 28, beyond: { around: 28, top: [0.35, 0.65, 0.85, 0.96] }, nucleus: [28, 18], er: 36, golgi: 14, mitochondrion: [4, 12], chloroplast: [13, 8], pegs: 12, rim: [144, 10], whole: true },
};

/** Takes a list of pieces to its end at once, and gives what it gives. */
export function whole(pieces) {
  for (;;) {
    const { done, value } = pieces.next();
    if (done) return value;
  }
}

export const smooth = (from, to, x) => {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
};

/** A number from 0 to 1 for a place, the same on every load. */
export function chance(x, z, seed) {
  let h = Math.imul(Math.round(x * 10) ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(Math.round(z * 10) + 0x7f4a7c15 + seed * 7919, 0xc2b2ae35);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h ^= h >>> 13;
  return ((h >>> 0) % 65536) / 65536;
}

/** Where a cell's top, its shoulder (where the top turns into the walls) and its floor stand, for cells `height` tall. */
export const heightsOf = (height) => ({ top: height / 2, base: -height / 2, shoulder: height / 2 + OVER - SWELL, lid: height / 2 + OVER - 0.5 });
/** Half the way across a cell, from side to side, with the room to its neighbours taken off. */
export const halfOf = (pack) => pack.pitch / 2 - GAP / 2;

// ------------------------------------------------------------ outlines

/**
 * The corners of a cell's place, each moved a little: by the corner's own place, so that the three cells that meet there agree. Those of
 * the cell in the middle stay, for the finished cell stands there, and those of the cells round it move less.
 */
export function cornersOf(pack, cell) {
  const centre = pack.centre(cell), near = pack.radius * 1.2;
  return Array.from({ length: pack.sides }, (_, index) => {
    const at = radial(pack.sides === 6 ? (Math.PI / 3) * index + Math.PI / 6 : pack.corner(index)).multiplyScalar(pack.radius).add(centre), out = Math.hypot(at.x, at.z);
    if (out < near) return at;
    const far = 0.72 * UNEVEN * pack.radius * 2 * Math.sqrt(chance(at.x, at.z, 1)) * smooth(near, pack.pitch * 2.4, out), turn = 2 * Math.PI * chance(at.x, at.z, 2);
    return new THREE.Vector3(at.x + Math.cos(turn) * far, 0, at.z + Math.sin(turn) * far);
  });
}

/** A cell's sides, seen from its middle: how far each stands and which way it faces, with the room between two cells taken off. */
export function sidesOf(corners, centre, gap = GAP) {
  return corners.map((a, index) => {
    const b = corners[(index + 1) % corners.length], x = b.x - a.x, z = b.z - a.z, long = Math.hypot(x, z), nx = z / long, nz = -x / long;
    const far = (a.x - centre.x) * nx + (a.z - centre.z) * nz;
    return { far: Math.abs(far) - gap / 2, nx: far < 0 ? -nx : nx, nz: far < 0 ? -nz : nz };
  });
}

/** The outline of a cell at `around` places: where each lies from the middle, which way it faces, and how much of it a neighbour stands against (`against`, 1 or 0 for each side). */
export function outlineOf(sides, against, around) {
  const reach = (angle) => {
    let sum = 0, held = 0;
    sides.forEach(({ far, nx, nz }, index) => {
      const lean = (Math.cos(angle) * nx + Math.sin(angle) * nz) / far;
      if (lean <= 0) return;
      const part = lean ** ROUND;
      sum += part;
      held += part * against[index];
    });
    return [sum ** (-1 / ROUND), held / sum];
  };
  return Array.from({ length: around }, (_, k) => {
    const angle = (2 * Math.PI * (k + (sides.length === 4 ? 0.5 : 0))) / around, c = Math.cos(angle), s = Math.sin(angle), [r, held] = reach(angle), slope = (reach(angle + 1e-3)[0] - reach(angle - 1e-3)[0]) / 2e-3;
    const long = Math.hypot(r, slope), nx = (r * c + slope * s) / long, nz = (r * s - slope * c) / long;
    return { x: r * c, z: r * s, nx, nz, held, far: r * (c * nx + s * nz) };
  });
}

// ------------------------------------------------------------ many cells as one mesh

/**
 * The rings a cell's surface is drawn by, from the middle of its top down, each [share of the way out from the middle, height, how the
 * surface leans there (its fall for a unit of that share, or null for an upright side), how light it is where so much of it is held by a neighbour]:
 *   skin   the near side of a cell of the sheet: its swollen top and its walls;
 *   cup    the far side: walls and floor, seen from inside;
 *   bowl   the same of an opened cell, up to the cut;
 *   shell  a cell beyond the sheet: top and walls, nothing in it;
 *   slab   a flat top and upright sides, for the patch that is drawn as its edges.
 * Light that does not reach the seam between two cells is part of the shape, alike at every level, and only where a neighbour stands.
 */
export function ringsOf(kind, { around, top: steps }, { top, base, shoulder }) {
  const power = 2.8, y = (s) => shoulder + SWELL * Math.sqrt(Math.max(0, 1 - s ** power)), fall = (s) => (SWELL * power * s ** (power - 1)) / (2 * Math.sqrt(Math.max(1e-6, 1 - s ** power)));
  const seam = (s) => (held) => 1 - 0.42 * held * smooth(0.8, 1, s), wall = (low) => (held) => (held > 0.5 ? 0.55 : 1 - 0.22 * low), plain = () => 1;
  if (kind === "slab") return { rings: [[1, top, null, plain], [1, base, null, plain]], middle: [top, 1] };
  if (kind === "cup" || kind === "bowl") {
    // It leans up from the floor to the wall, so that no edge of it turns dark.
    const rim = kind === "bowl" ? CUT : shoulder + 0.6;
    return { rings: [[0.99, rim, null, plain], [0.985, base + 3.2, null, () => 0.96], [0.95, base + 0.9, -9, () => 0.92], [0.8, base + 0.14, -1.5, () => 0.96]], floor: [base + 0.1, 1.03] };
  }
  const lid = [...steps.map((s) => [s, y(s), fall(s), seam(s)]), [1, shoulder, null, seam(1)]], middle = [y(0), 1], edge = 1.3;
  if (kind === "shell") return { rings: [...lid, [1, base, null, wall(1)]], middle };
  return { rings: [...lid, [1, base + edge, null, wall(0.8)], ...(around > 24 ? [[0.985, base + edge * 0.35, null, wall(1)]] : []), [0.94, base, null, wall(1)]], middle };
}

/** Room for the surfaces of many cells, written one after another. `alpha`: each point has its own clearness (a function of its place); `placed`: each knows where its cell stands. */
class Joined {
  constructor(points, faces, { alpha = null, placed = false } = {}) {
    Object.assign(this, { alpha, place: new Float32Array(3 * points), normal: new Float32Array(3 * points), shade: new Float32Array((alpha ? 4 : 3) * points), index: points > 65535 ? new Uint32Array(3 * faces) : new Uint16Array(3 * faces), cellAt: placed ? new Float32Array(3 * points) : null, points: 0, corners: 0 });
  }

  point(x, y, z, nx, ny, nz, shade, at) {
    const k = this.points++, i = 3 * k, { place, normal, shade: light, alpha, cellAt } = this, j = alpha ? 4 * k : i;
    (place[i] = x), (place[i + 1] = y), (place[i + 2] = z), (normal[i] = nx), (normal[i + 1] = ny), (normal[i + 2] = nz);
    light[j] = light[j + 1] = light[j + 2] = shade;
    if (alpha) light[j + 3] = alpha(x, z);
    if (cellAt) (cellAt[i] = at.x), (cellAt[i + 1] = at.y), (cellAt[i + 2] = at.z);
    return k;
  }

  face(a, b, c) {
    (this.index[this.corners++] = a), (this.index[this.corners++] = b), (this.index[this.corners++] = c);
  }

  /** One cell: its `outline` at `at`, drawn by its rings, with the middle of its top and its floor where it has them; `tone`: how light all of it is. */
  add({ at, outline, tone = 1 }, { rings, middle = null, floor = null }) {
    const count = outline.length, summit = middle ? this.point(at.x, at.y + middle[0], at.z, 0, 1, 0, tone * middle[1], at) : 0, from = this.points;
    for (const [share, y, fall, light] of rings) {
      for (const place of outline) {
        let nx = place.nx, ny = 0, nz = place.nz;
        if (fall !== null) {
          const lean = Math.abs(fall) / place.far, long = Math.hypot(lean, 1);
          (nx *= lean / long), (nz *= lean / long), (ny = (fall < 0 ? -1 : 1) / long); // a fall below nothing: an underside
        }
        this.point(at.x + place.x * share, at.y + y, at.z + place.z * share, nx, ny, nz, tone * light(place.held), at);
      }
    }
    if (middle) for (let k = 0; k < count; k++) this.face(summit, from + ((k + 1) % count), from + k);
    for (let ring = 0; ring + 1 < rings.length; ring++) {
      for (let k = 0; k < count; k++) {
        const a = from + ring * count + k, b = from + ring * count + ((k + 1) % count);
        this.face(a, b, a + count);
        this.face(b, b + count, a + count);
      }
    }
    if (floor) {
      const [y, light] = floor, [share, low] = rings.at(-1), under = this.point(at.x, at.y + y, at.z, 0, -1, 0, tone * light, at);
      for (const place of outline) this.point(at.x + place.x * share, at.y + low, at.z + place.z * share, 0, -1, 0, tone * light * 0.86, at);
      for (let k = 0; k < count; k++) this.face(under, under + 1 + k, under + 1 + ((k + 1) % count));
    }
  }

  geometry() {
    const made = new THREE.BufferGeometry();
    made.setAttribute("position", new THREE.BufferAttribute(this.place, 3));
    made.setAttribute("normal", new THREE.BufferAttribute(this.normal, 3));
    made.setAttribute("color", new THREE.BufferAttribute(this.shade, this.alpha ? 4 : 3));
    if (this.cellAt) made.setAttribute("cellAt", new THREE.BufferAttribute(this.cellAt, 3));
    made.setIndex(new THREE.BufferAttribute(this.index, 1));
    return made;
  }
}

/** How many points and faces one cell drawn by these rings has. */
const sizeOf = (around, { rings, middle, floor }) => [rings.length * around + (middle ? 1 : 0) + (floor ? around + 1 : 0), around * (2 * (rings.length - 1) + (middle ? 1 : 0) + (floor ? 1 : 0))];
/** How many points are written between two pieces: one or two milliseconds' work. */
const PIECE = 4000;

/**
 * Cells as one mesh, in pieces. `cells`: each `{ at, tone, outline(around) }`; `kind`: of ringsOf. `ground`: one more surface before them, `{ at, outline, drawn }`
 * with rings of its own. The rest as `Joined` has it.
 */
export function* cellsMesh(cells, kind, { around, top }, heights, { ground = null, ...more } = {}) {
  const drawn = ringsOf(kind, { around, top }, heights), [points, faces] = sizeOf(around, drawn), [under, below] = ground ? sizeOf(ground.outline.length, ground.drawn) : [0, 0];
  const joined = new Joined(under + points * cells.length, below + faces * cells.length, more);
  if (ground) joined.add(ground, ground.drawn);
  let left = PIECE;
  for (const { at, tone, outline } of cells) {
    joined.add({ at, tone, outline: outline(around) }, drawn);
    if ((left -= points) > 0) continue;
    left = PIECE;
    yield;
  }
  return joined.geometry();
}

/** Several shapes as one, by their places, their facing and their faces; each turned and placed by `at` (a matrix for each), where given. */
export function merged(list, at = null) {
  const points = list.reduce((sum, { attributes }) => sum + attributes.position.count, 0), faces = list.reduce((sum, { index, attributes }) => sum + (index?.count ?? attributes.position.count), 0);
  const place = new Float32Array(points * 3), normal = new Float32Array(points * 3), index = points > 65535 ? new Uint32Array(faces) : new Uint16Array(faces), v = new THREE.Vector3(), turned = new THREE.Matrix3();
  let point = 0, face = 0;
  list.forEach((shape, k) => {
    const { position, normal: facing } = shape.attributes, count = position.count, own = shape.index?.array, matrix = at?.[k], many = shape.index?.count ?? count;
    if (matrix) {
      turned.getNormalMatrix(matrix);
      for (let i = 0; i < count; i++) {
        v.fromBufferAttribute(position, i).applyMatrix4(matrix).toArray(place, 3 * (point + i));
        v.fromBufferAttribute(facing, i).applyMatrix3(turned).normalize().toArray(normal, 3 * (point + i));
      }
    } else {
      place.set(position.array.subarray(0, 3 * count), 3 * point);
      normal.set(facing.array.subarray(0, 3 * count), 3 * point);
    }
    for (let i = 0; i < many; i++) index[face + i] = point + (own ? own[i] : i);
    point += count;
    face += many;
  });
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.BufferAttribute(place, 3));
  made.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
  made.setIndex(new THREE.BufferAttribute(index, 1));
  return made;
}

// ------------------------------------------------------------ what a cell holds

/** A standing wall along an arc about `at`, a little wavy and as thick as `thick`: a sheet of the reticulum, a plate of the Golgi. Its two faces and its upper edge: the lower one is never seen. */
function wallArc(at, radius, facing, span, height, steps, phase, thick = 0.42) {
  const place = [], normal = [], index = [], top = at.y + 0.35 + height / 2, foot = top - height;
  for (let k = 0; k <= steps; k++) {
    const t = k / steps - 0.5, angle = facing + t * span, r = radius + 0.16 * Math.sin(t * 13 + phase * 1.7), x = Math.cos(angle), z = Math.sin(angle), out = r + thick / 2, into = r - thick / 2;
    // Round the section: the outer face, the upper edge, the inner face.
    for (const [far, y, nx, ny] of [[out, foot, 1, 0], [out, top, 0.8, 0.6], [into, top, -0.8, 0.6], [into, foot, -1, 0]]) {
      place.push(at.x + x * far, y, at.z + z * far);
      normal.push(x * nx, ny, z * nx);
    }
    for (let j = 0; k && j < 3; j++) {
      const now = 4 * k + j, was = now - 4;
      index.push(was, was + 1, now, now, was + 1, now + 1);
    }
  }
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.Float32BufferAttribute(place, 3));
  made.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
  made.setIndex(index);
  return made;
}

/**
 * What one cell of the sheet holds, each kind as one shape in the cell's own frame: the nucleus and the organelles that the species' own
 * cell has (`parts`, as its builder reads them: cell_structures.js), fewer and plainer. `lid`: only where the cell is cut, the face of the
 * nucleus and the nucleolus on it; `hue` and `shade` as the legend and the cell itself have them. `sides`, `apothem` and `top` are the cell's.
 */
export function insidesOf(parts, { sides, apothem, top }, grain) {
  const out = [], held = organelles(parts), vacuole = held.includes("vacuole"), [round, high] = grain.nucleus, { er, nucleusRadius, golgi } = STYLE.schematic;
  const home = vacuole ? new THREE.Vector3(5.3, CUT, -4.5) : NUCLEUS_HOME, facing = vacuole ? Math.atan2(-home.z, -home.x) + 0.5 : ER_HOME;
  if (parts.nucleus) {
    out.push({ hue: "bioNucleus", solid: true, geometry: new THREE.SphereGeometry(nucleusRadius, round, high).translate(home.x, home.y, home.z) });
    out.push({ hue: "bioNucleus", shade: 0.38, lid: true, geometry: new THREE.CircleGeometry(nucleusRadius * 0.96, round * 2).rotateX(-Math.PI / 2).translate(home.x, CUT - 0.03, home.z) });
    out.push({ hue: "bioNucleus", shade: -0.12, lid: true, geometry: new THREE.SphereGeometry(1.05, round, high).translate(home.x + 0.2, CUT - 0.1, home.z + 0.2) });
  }
  if (held.includes("er")) {
    const folds = Array.from({ length: 3 }, (_, k) => wallArc(home, er.first + k * er.gap, facing, er.span - k * er.shrink - (vacuole ? 0.5 : 0), er.height * 1.25, grain.er, k));
    out.push({ hue: "bioEr", side: THREE.DoubleSide, geometry: merged(folds) });
  }
  if (held.includes("golgi") && !vacuole) {
    const at = home.clone().addScaledVector(radial(facing), nucleusRadius + 3.4);
    const plates = Array.from({ length: 4 }, (_, k) => wallArc(at.clone().addScaledVector(radial(facing), 2.2 - k * golgi.gap * 1.5), 2.6 - k * 0.1, facing + Math.PI, 1.1, 0.9, grain.golgi, 0));
    out.push({ hue: "bioGolgi", side: THREE.DoubleSide, geometry: merged(plates) });
  }
  if (held.includes("mitochondria")) {
    const lie = [...MITO_AT_SURFACE.map(([x, z, turn]) => [x, CUT - 0.3, z, turn]), [-6.1, -1.6, 0.6, 1.2], [0.6, -2.6, 3.2, 2.2]].slice(0, vacuole ? -2 : undefined);
    out.push({ hue: "bioMito", geometry: merged(lie.map(([x, y, z, turn]) => new THREE.CapsuleGeometry(0.85, 1.9, ...grain.mitochondrion).rotateZ(Math.PI / 2).rotateY(turn).translate(x, y, z))) });
  }
  if (held.includes("chloroplasts")) {
    // Along the walls and under the outer face, as they lie in the cell itself (cell_scenery.js); flat against the side they lie by.
    const wall = apothem - 1.5, discs = [], random = seeded(61);
    for (let side = 0; side < sides; side++) {
      for (const [far, y] of [[-0.5, 4.3], [0.34, 3.7]]) {
        const face = (side * 2 * Math.PI) / sides, place = radial(face).multiplyScalar(wall).addScaledVector(radial(face + Math.PI / 2), (far + (random() - 0.5) * 0.16) * wall * 0.86);
        discs.push(new THREE.SphereGeometry(1.64, ...grain.chloroplast).scale(0.52, 1, 0.86).rotateY(-face).translate(place.x, y * (top / 8.8), place.z));
      }
    }
    out.push({ hue: "bioChloroplast", geometry: merged(discs) });
  }
  return out;
}

/** Three pegs side by side, as the cell's own junction is drawn (parts/junctions.js). Their long way is up here. */
export const pegsOf = (around) => merged([-0.85, 0, 0.85].map((off) => new THREE.CylinderGeometry(0.24, 0.24, 2.2, around, 1, true).translate(off, 0, 0)));

/** The membrane of the opened cells where the cut passes through it, a cell to a piece: `cells` as in cellsMesh. */
export function* rimsOf(cells, [steps, around]) {
  const rims = [];
  for (const { at, outline } of cells) {
    rims.push(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(outline(48).map(({ x, z }) => new THREE.Vector3(at.x + x * 0.985, CUT, at.z + z * 0.985)), true), steps, 0.34, around, true));
    yield;
  }
  return merged(rims);
}

// ------------------------------------------------------------ the finished cell in the middle

/** Of the finished cell, the least size at which a shape of each part is kept in the sheet (a radius, in the cell's units). */
const KEPT = { nucleus: 0.9, er: 0.9, golgi: 0.5, mitochondria: 0.5, membrane: 0.3 };

/** A round shape of the finished cell with half its faces each way: from the sheet it covers a few pixels. Any other as it is. */
function plainer(shape) {
  const p = shape.parameters ?? {}, half = (n) => Math.max(8, Math.round(n / 2));
  const make = {
    SphereGeometry: (few) => new THREE.SphereGeometry(p.radius, few(p.widthSegments), few(p.heightSegments), p.phiStart, p.phiLength, p.thetaStart, p.thetaLength),
    CapsuleGeometry: (few) => (few === half ? new THREE.CapsuleGeometry(p.radius, p.length, Math.max(3, Math.round(p.capSegments / 3)), 9) : new THREE.CapsuleGeometry(p.radius, p.length, p.capSegments, p.radialSegments)),
  }[shape.type];
  if (!make) return shape;
  const was = shape.attributes.position.array, is = make((n) => n).attributes.position.array; // one its builder turned or squeezed is another shape
  return was.length === is.length && is.every((value, k) => Math.abs(value - was[k]) < 1e-6) ? make(half) : shape;
}

/**
 * The finished cell as it stands (`zone`, the lens's own of its schematic sizes; `plainOf`: the surface and the shape a mesh has, whatever it wears): the
 * shapes of its solid parts at the places they have there, but for what covers less than two or three pixels from the sheet's stop. All that has one
 * colour is one kind: `{ hue, opacity, clip }`, and its shape in pieces, `shape(grain)`, each point with its own shade of the colour (`shadeAt`).
 */
export function finishedCell({ zone, plainOf = (object) => object }) {
  const kinds = new Map(), parts = new Map(zone.parts.map((part) => [part.group, part])), inverse = new THREE.Matrix4(), matrix = new THREE.Matrix4();
  zone.root.updateMatrixWorld(true);
  inverse.copy(zone.root.matrixWorld).invert();
  zone.root.traverse((object) => {
    if (!object.isMesh) return;
    const { material, geometry } = plainOf(object), data = material?.userData;
    if (!material?.isMeshStandardMaterial || !material.visible) return;
    let up = object;
    while (up && up !== zone.root && !parts.has(up)) up = up.parent;
    const name = parts.get(up)?.entity?.part ?? "-", green = data.natural === "bioChloroplast";
    if (!green && !(data.hue && name in KEPT)) return;
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    if (!green && geometry.boundingSphere.radius < KEPT[name]) return;
    if (name === "membrane" && geometry.attributes.position.count > 400) return; // the wall itself: the sheet's own cell has one
    const clear = data.base < 0.9, clip = Boolean(material.clippingPlanes?.length), hue = green ? "bioChloroplast" : data.hue, key = [hue, clear, clip].join("|");
    if (!kinds.has(key)) kinds.set(key, { hue, opacity: clear ? data.base : 1, clip, list: [], at: [], shades: [] });
    const kind = kinds.get(key);
    matrix.multiplyMatrices(inverse, object.matrixWorld);
    for (let k = 0; k < (object.isInstancedMesh ? object.count : 1); k++) {
      const placed = matrix.clone();
      if (object.isInstancedMesh) object.getMatrixAt(k, placed), placed.premultiply(matrix);
      kind.list.push(geometry);
      kind.at.push(placed);
      kind.shades.push(data.shade ?? 0);
    }
  });
  return [...kinds.values()].map(({ hue, opacity, clip, list, at, shades }) => ({
    hue, opacity, clip,
    *shape(grain) {
      const lighter = new Map(), used = [];
      for (const shape of list) {
        if (!lighter.has(shape)) {
          lighter.set(shape, grain.whole ? shape : plainer(shape));
          yield;
        }
        used.push(lighter.get(shape));
      }
      const geometry = merged(used, at), tones = new Float32Array(geometry.attributes.position.count);
      let from = 0;
      used.forEach((shape, k) => tones.fill(shades[k], from, (from += shape.attributes.position.count)));
      geometry.setAttribute("shadeAt", new THREE.BufferAttribute(tones, 1));
      geometry.setAttribute("cellAt", new THREE.BufferAttribute(new Float32Array(geometry.attributes.position.count * 3), 3));
      return geometry;
    },
  }));
}
