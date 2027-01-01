// The drawing of a species' own proteins on shelves (schema/SPECIES_PROTEINS.md), for the
// protein atlas lens. The data and where everything stands come from protein_shelves.js; what a
// protein is drawn as, and how very many are, from protein_bodies.js.
//
// Every protein is one body of its true relative size, at one scale with its membrane: one unit is
// a nanometre. They stand in a cell cut open, a piece for each membrane the data tells apart:
//   the plate   a stretch of membrane. What spans it goes through it; what is outside stands on it.
//   the tray    the floor of what that membrane encloses, running back under it: what is inside.
//   apart       an outline with no floor, further to the front: what has no known side.
// The membranes of the cell's envelope stand first, outermost first; what lies in the cell stands
// before them and lower; and last, apart, what is on no shelf. A shelf's name is always shown;
// the names of its districts and of its sides only while it is the shelf in focus.
// All of it lies on one wide curve, as on a cell; along a membrane every distance stays what it is.
// A family is a cluster of its members; smaller families, and proteins alone in theirs, are strewn
// in a field with a dashed outline. Pressing either opens it: its members leave their place for a
// round piece of membrane of their own, risen over the shelves, each to where it is seen whole.
// Each body is in the colour of its own side; the cluster stands where most of its members sit.

import * as THREE from "../three.js";
import { disposeTree } from "../core/stage.js";
import { SHEET, membrane, outline } from "./protein_parts.js";
import { Crowd, MOST_FACES, heightOf, makeForm, roomOf, shaped, underneath } from "./protein_bodies.js";
import { ROOM, SIDES, layoutDish, layoutStack, plural, scattered } from "./protein_shelves.js";
import { matter, stands } from "./proteins_levels.js";
import { isPhone } from "../core/border.js";

const HALF = SHEET / 2;
const DROP = 26; // how far below the membrane's middle the floor of what it encloses lies
const LOWER = { plate: 0, tray: DROP, apart: DROP + 5 }; // the areas of one shelf, against its membrane
const ROW = 42; // how much lower each row of pieces stands than the one before
const CURVE = 1.3; // how wide a curve all of it lies on, against the width of the whole: a cell's, cut open
const GLASS = -HALF - 5; // the floor of an open family, against its piece of membrane
const OPENING = 1000, CLOSING = 420; // milliseconds
const REST = 140; // milliseconds a hand must have let the camera rest before the bodies are dealt out anew
const STAGGER = 0.4; // of that, the time between the first body to leave and the last
const NAMED = 60; // the members of an open family are named where they stand, if they are no more than this
const VEIL = 0.8; // how much of the shelves the page's own colour covers while a family is open
const RISE = HALF + 30; // how high above everything that stands an open family comes to stand, at the least
const ALONG = new THREE.Vector3(0, 0, 1), UP = new THREE.Vector3(0, 1, 0); // the way the curve's own axis lies, and the page's up
const WHITE = new THREE.Color(0xffffff), BLACK = new THREE.Color(0x000000);
// The marks whose values are an order, surest first, so that a ramp of colour can carry them: essentiality
// (essential, quasi-essential or fitness, non-essential). A further value past the third takes the third's step.
export const ORDERED_MARKS = new Set(["essential"]);
const ease = (t) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);
const settle = (t) => (t = Math.min(1, Math.max(0, t)), t * t * (3 - 2 * t));

let cache = null;
function shapes() {
  if (cache) return cache;
  const lathe = (points, segments = 40) => new THREE.LatheGeometry(points.map(([r, y]) => new THREE.Vector2(r, y)), segments);
  cache = {
    bead: new THREE.SphereGeometry(1, 18, 12),
    foot: lathe([[1, -0.5], [1.09, -0.5], [1.09, 0.2], [1.06, 0.5], [1.02, 0.5], [1, 0.2], [1, -0.5]]), // the ring round what makes a unit of the law inventory; 1 is the opening's edge
    cap: lathe([[0, -0.5], [1.09, -0.5], [1.09, 0.2], [1.02, 0.5], [0, 0.5]]), // the same filled, while what stands in it is too small to be drawn
    ring: new THREE.TorusGeometry(1, 0.02, 8, 72),
    disc: new THREE.CylinderGeometry(1, 1, 1, 72),
    flat: new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2),
    round: new THREE.CircleGeometry(1, 72).rotateX(-Math.PI / 2),
  };
  return cache;
}

/** A flat ground with rounded corners, seen from above and from below: a floor. */
function ground(width, depth, radius) {
  const rim = outline(width, depth, radius), points = [0, 0, 0, ...rim.attributes.position.array], count = points.length / 3 - 1, index = [];
  rim.dispose();
  for (let n = 0; n < count; n++) index.push(0, 1 + ((n + 1) % count), 1 + n);
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  made.setAttribute("normal", new THREE.Float32BufferAttribute(points.map((_, at) => (at % 3 === 1 ? 1 : 0)), 3));
  made.setIndex(index);
  return made;
}

/**
 * The view from a given direction that shows all of some points in the middle of the part of the screen that is free. `free`
 * gives, as shares of the screen, what is covered at each edge. `lean`: how far over to the right what is shown leans on the
 * curve; the camera then goes over with it, so that it is seen level and from straight before it, as what stands on the curve's
 * top is. The view's `up` is the camera's own up there, and `aside` how far round it went for that. `rows`: the points of the
 * whole stack these are of, on a phone: the view is then moved to the stack's head or its end, as a page is scrolled there, so that
 * no room stays empty at one edge while rows lie past the other, and no row in it is cut at its ends.
 */
export function fitView(stage, points, { polar, azimuth = 0, lean = 0, free, rows = null }) {
  const half = Math.tan((stage.camera.fov * Math.PI) / 360), aspect = stage.camera.aspect;
  const away = new THREE.Vector3(Math.sin(polar) * Math.sin(azimuth), Math.cos(polar), Math.sin(polar) * Math.cos(azimuth)).applyAxisAngle(ALONG, -lean); // from the target to the camera
  const right = new THREE.Vector3(Math.cos(azimuth), 0, -Math.sin(azimuth)).applyAxisAngle(ALONG, -lean);
  const up = new THREE.Vector3().crossVectors(away, right);
  const box = new THREE.Box3().setFromPoints(points), target = box.getCenter(new THREE.Vector3());
  // The free part of the screen, in the camera's own measure (-1 to 1 each way).
  const left = -1 + 2 * free.left, rightEdge = 1 - 2 * free.right, bottom = -1 + 2 * free.bottom, top = 1 - 2 * free.top;
  let distance = Math.max(box.max.x - box.min.x, box.max.z - box.min.z) / half;
  const offset = new THREE.Vector3();
  for (let pass = 0; pass < 8; pass++) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const point of points) {
      offset.subVectors(point, target);
      const depth = Math.max(1e-3, distance - offset.dot(away));
      const x = offset.dot(right) / (depth * half * aspect), y = offset.dot(up) / (depth * half);
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
    // Further away or nearer until it fills the free part, then moved so that it is in its middle.
    distance *= Math.max((maxX - minX) / (rightEdge - left), (maxY - minY) / (top - bottom));
    target.addScaledVector(right, ((minX + maxX) / 2 - (left + rightEdge) / 2) * distance * half * aspect);
    target.addScaledVector(up, ((minY + maxY) / 2 - (bottom + top) / 2) * distance * half);
  }
  if (rows) {
    const wide = 2 - 2 * (free.left + free.right) + 32 / stage.width; // to 6 pixels from the window's edge and from the map
    for (let pass = 0; pass < 4; pass++) {
      let minX = 0, maxX = 0, minY = Infinity, maxY = -Infinity;
      for (const point of rows) {
        offset.subVectors(point, target);
        const depth = Math.max(1e-3, distance - offset.dot(away)), x = offset.dot(right) / (depth * half * aspect), y = offset.dot(up) / (depth * half);
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
        if (Math.abs(y) < 1) (minX = Math.min(minX, x)), (maxX = Math.max(maxX, x)); // the rows in the picture
      }
      if (pass < 2) distance *= Math.min(1.15, Math.max(1, (maxX - minX) / wide));
      const spare = maxY < top ? Math.max(0, Math.min(top - maxY, bottom - minY)) : -Math.max(0, Math.min(minY - bottom, maxY - top));
      target.addScaledVector(up, -spare * distance * half);
    }
  }
  const round = Math.atan2(away.x, away.z);
  return { target, distance, azimuth: round, polar: Math.acos(away.y), up: UP.clone().applyAxisAngle(ALONG, -lean), aside: round - azimuth };
}

/**
 * What the page's own furniture covers of the screen, as shares of it: the bar above, the
 * note below, and the card, which stands at the left on a wide window and above on a narrow one.
 */
export function freeOf(stage, { panel = false, trail = true, map = false } = {}) {
  const { width, height } = stage;
  // The panel of a chosen part: the stage shifts its picture by half of what the panel covers, so each side gives that up.
  const beside = panel ? (stage.insets?.right || 0) / 2 : 0, below = panel ? (stage.insets?.bottom || 0) / 2 : 0;
  // On a narrow window the card's folded line stands above the picture, and gives way to the panel when one is open; the map of the stack at its right.
  // The trail of the species' own proteins stands under the bar (src/ui/atlas_nav.js): on a phone the card stands under it.
  // (`trail: false` gives the room as it was before the trail: the stack's shape is chosen from it, so that its layout stays.)
  const band = trail ? 52 : 0;
  if (isPhone(width)) return below || beside ? { left: (22 + beside) / width, right: (22 + beside) / width, top: (64 + band + below) / height, bottom: (12 + below) / height } : { left: 22 / width, right: (map ? 66 : 22) / width, top: Math.min(0.42 + band / 1000, ((trail ? 140 : 292) + band) / height), bottom: Math.min(0.24, 124 / height) };
  // Of several shelves, the map of the stack stands at the right edge, a column of bars.
  return { left: Math.min(0.34, 304 / width) + beside / width, right: (20 + beside + (map ? 64 : 0)) / width, top: (78 + (trail ? 40 : 0)) / height, bottom: 100 / height };
}

// How deep a stack of shelves may be for its width, to fill the free part of a screen seen from the front and above.
const SHAPES = [0.65, 0.8, 1.25, 2.4];

/** The shape of stack that suits the screen as it is: one of a few, so that a layout is made once for each. */
export function shapeFor(stage) {
  const free = freeOf(stage, { trail: false });
  const ratio = ((1 - free.top - free.bottom) * stage.height) / Math.max(1, (1 - free.left - free.right) * stage.width);
  // A phone held upright has the height for a deep one, however short it is.
  const wanted = Math.max(ratio / 0.75 - 0.1, isPhone(stage.width) && stage.height > 1.5 * stage.width ? 1.25 : 0);
  return SHAPES.reduce((best, shape) => (Math.abs(shape - wanted) < Math.abs(best - wanted) ? shape : best));
}

/** How many pieces stand beside each other in a row, where a species has several shelves: one on a narrow or tall screen. */
export function columnsFor(stage) {
  return stage.width >= 1100 && stage.width > stage.height * 1.25 ? 3 : 1;
}

/** What the page opens on, where a species has several shelves: the whole stack on a wide screen, as a map to pick a shelf from; the first shelf on a narrow one, where the whole stack does not read. */
export function opensFor(stage) {
  return isPhone(stage.width) ? "shelf" : "stack";
}

function circle(radius, steps = 96) {
  const points = Array.from({ length: steps + 1 }, (_, index) => new THREE.Vector3(Math.cos((index / steps) * Math.PI * 2) * radius, 0, Math.sin((index / steps) * Math.PI * 2) * radius));
  return new THREE.BufferGeometry().setFromPoints(points);
}

/**
 * Many closed outlines drawn as one: each is given as the geometry of its points and where
 * it lies. The distance along each outline is kept, so that dashes run round it as they do
 * round an outline drawn alone. One draw for all of them, however many shelves there are.
 * On a curve `bend` puts each of their points where it goes, and what is longer than `step` is cut.
 */
function loops(parts, material, { bend = null, step = Infinity } = {}) {
  const positions = [], distances = [];
  const a = new THREE.Vector3(), b = new THREE.Vector3(), from = new THREE.Vector3(), to = new THREE.Vector3();
  for (const { geometry, at, base = 0 } of parts) {
    const points = geometry.attributes.position;
    let along = 0;
    for (let index = 0; index < points.count; index++) {
      a.fromBufferAttribute(points, index).add(at);
      b.fromBufferAttribute(points, (index + 1) % points.count).add(at);
      const length = a.distanceTo(b), pieces = Math.ceil(Math.abs(a.x - b.x) / step) || 1;
      if (length < 1e-9) continue;
      for (let piece = 0; piece < pieces; piece++) {
        from.lerpVectors(a, b, piece / pieces);
        to.lerpVectors(a, b, (piece + 1) / pieces);
        if (bend) for (const point of [from, to]) bend(point.x, point.y, point.z, base, point);
        positions.push(from.x, from.y, from.z, to.x, to.y, to.z);
        distances.push(along, (along += length / pieces));
      }
    }
    geometry.dispose();
  }
  const merged = new THREE.BufferGeometry();
  merged.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  merged.setAttribute("lineDistance", new THREE.Float32BufferAttribute(distances, 1));
  const lines = new THREE.LineSegments(merged, material);
  lines.userData.unpickable = true;
  return lines;
}

/** A surface whose triangles are nowhere longer than `step` from left to right: what is to lie on a curve is cut so. */
function finer(geometry, step) {
  const names = Object.keys(geometry.attributes), sizes = names.map((name) => geometry.attributes[name].itemSize), values = names.map((name) => Array.from(geometry.attributes[name].array));
  const x = values[names.indexOf("position")], given = geometry.index ? geometry.index.array : Uint32Array.from({ length: x.length / 3 }, (_, at) => at), index = [], middles = new Map();
  const middle = (a, b) => {
    const key = a < b ? a * 0x1000000 + b : b * 0x1000000 + a;
    let made = middles.get(key);
    if (made === undefined) {
      middles.set(key, (made = x.length / 3));
      for (let which = 0; which < values.length; which++) for (let k = 0, size = sizes[which], list = values[which]; k < size; k++) list.push((list[a * size + k] + list[b * size + k]) / 2);
    }
    return made;
  };
  const left = Array.from(given).reverse(); // the triangles still to be looked at, the next one last
  while (left.length) {
    const a = left.pop(), b = left.pop(), c = left.pop(), ab = Math.abs(x[3 * a] - x[3 * b]), bc = Math.abs(x[3 * b] - x[3 * c]), ca = Math.abs(x[3 * c] - x[3 * a]), most = Math.max(ab, bc, ca);
    if (most <= step) index.push(a, b, c);
    else if (ab === most) { const m = middle(a, b); left.push(c, b, m, c, m, a); }
    else if (bc === most) { const m = middle(b, c); left.push(c, m, a, m, b, a); }
    else { const m = middle(c, a); left.push(c, b, m, m, b, a); }
  }
  const made = new THREE.BufferGeometry();
  names.forEach((name, which) => made.setAttribute(name, new THREE.Float32BufferAttribute(values[which], sizes[which])));
  made.setIndex(index);
  return made;
}

/** Writes, as the matrix `at` of a list, what stands at a position, of a size each way, leaning so far over to the right. */
function stood(list, at, { x, y, z }, wide, high, deep, lean) {
  const o = 16 * at, over = Math.cos(lean), aside = Math.sin(lean);
  list[o] = over * wide;
  list[o + 1] = -aside * wide;
  list[o + 4] = aside * high;
  list[o + 5] = over * high;
  list[o + 10] = deep;
  list[o + 12] = x;
  list[o + 13] = y;
  list[o + 14] = z;
  list[o + 15] = 1;
}

/** Many copies of one shape as one mesh; each place gives its position, its scale each way, and how far it leans over to the right. A list of matrices is taken as it is, `count` of them. */
function instanced(geometry, material, places, count = places.length) {
  const mesh = new THREE.InstancedMesh(geometry, material, count), list = mesh.instanceMatrix.array;
  if (places instanceof Float32Array) list.set(places.subarray(0, 16 * count));
  else places.forEach(({ position, scale: [wide, high, deep], lean = 0 }, at) => stood(list.fill(0, 16 * at, 16 * at + 16), at, position, wide, high, deep, lean));
  mesh.userData.unpickable = true;
  mesh.frustumCulled = false;
  return mesh;
}

/** What the pointer meets of a crowd: not its bodies one by one, but by `meets(ray, met)`, which says what the ray meets and how far off. */
class Met extends THREE.Object3D {
  constructor(meets) {
    super();
    this.userData.pick = (hit) => hit.key;
    this.raycast = (raycaster, hits) => {
      const found = meets(raycaster.ray);
      if (found) hits.push({ distance: found.distance, point: raycaster.ray.at(found.distance, new THREE.Vector3()), object: this, key: found.key });
    };
  }
}

/** How far along a ray it meets an upright ellipsoid (a middle, a half width, a half height), or Infinity. */
function meetsRound({ origin, direction }, x, y, z, wide, high) {
  const ox = (origin.x - x) / wide, oy = (origin.y - y) / high, oz = (origin.z - z) / wide, dx = direction.x / wide, dy = direction.y / high, dz = direction.z / wide;
  const a = dx * dx + dy * dy + dz * dz, b = ox * dx + oy * dy + oz * dz, c = ox * ox + oy * oy + oz * oz - 1, under = b * b - a * c;
  if (under < 0) return Infinity;
  const at = (-b - Math.sqrt(under)) / a;
  return at > 0 ? at : Infinity;
}

/** A little over the top of what stands at a node. */
/** Openings for one piece of membrane, each as large as leaves it clear of its neighbours and of the edge (`edgeOf` says how far that is); one with no room is left out. */
export const cleared = (openings, edgeOf) => openings.map((one) => ({ ...one, radius: Math.min(one.radius, edgeOf(one) - 1, ...openings.filter((other) => other !== one).map((other) => Math.hypot(one.x - other.x, one.z - other.z) / 2 - 0.6)) })).filter(({ radius }) => radius > 1.5);

/** Whether a place is in sight from where a view stands ({ eye, ahead, wide }). */
const inside = (place, { eye, ahead, wide }) => {
  const way = place.clone().sub(eye), far = way.dot(ahead);
  return far > 0 && way.addScaledVector(ahead, -far).length() < wide * far;
};
const over = (node, up) => node.top.clone().setY(node.top.y + up);

/** A unit's shape many times over, for the members of an open family that make it: one draw for each of its parts, and one for those of them that stand back. */
class Machines {
  constructor(proto, places, tones) {
    this.count = places.length;
    this.group = new THREE.Group();
    this.group.userData.unpickable = true;
    const own = new THREE.Matrix4(), stood = new THREE.Matrix4();
    this.parts = proto.meshes.map((mesh) => {
      mesh.updateMatrix();
      const each = mesh.isInstancedMesh ? mesh.count : 1, matrices = new Float32Array(16 * each * places.length);
      places.forEach((place, at) => {
        for (let k = 0; k < each; k++) {
          own.identity();
          if (mesh.isInstancedMesh) mesh.getMatrixAt(k, own);
          stood.makeTranslation(place).multiply(mesh.matrix).multiply(own).toArray(matrices, 16 * (at * each + k));
        }
      });
      const [lit, dim] = ["lit", "dim"].map((state) => Object.assign(new THREE.InstancedMesh(mesh.geometry, tones.get(mesh.userData.tone)?.[state] || mesh.material, each * places.length), { frustumCulled: false, renderOrder: 8, castShadow: mesh.castShadow, receiveShadow: mesh.receiveShadow }));
      this.group.add(lit, dim);
      return { each, matrices, lit, dim };
    });
  }

  /** Which of them are lit. */
  show(flags) {
    for (const { each, matrices, lit, dim } of this.parts) {
      lit.count = dim.count = 0;
      flags.forEach((shown, at) => {
        const mesh = shown ? lit : dim;
        mesh.instanceMatrix.array.set(matrices.subarray(16 * at * each, 16 * (at + 1) * each), 16 * mesh.count);
        mesh.count += each;
      });
      for (const mesh of [lit, dim]) (mesh.visible = mesh.count > 0), (mesh.instanceMatrix.needsUpdate = true);
    }
  }
}

const boundsOf = (points) => {
  const { min, max } = new THREE.Box3().setFromPoints(points);
  return { minX: min.x, maxX: max.x, minY: min.y, maxY: max.y, minZ: min.z, maxZ: max.z };
};

export class ShelvesView {
  /**
   * lens     the protein atlas lens: its stage, its tones and how it builds a unit's form
   * shelves  one species' proteins (protein_shelves.js)
   * shape    how deep a shelf may be for its width: about 1 on a wide screen, more on a tall one
   * columns  with several shelves, how many pieces stand beside each other in a row (one on a narrow screen)
   * opens    with several shelves, what the page shows first: the whole "stack", or the first "shelf"
   */
  constructor(lens, shelves, { shape = 1.15, columns = 1, opens = "stack" } = {}) {
    this.lens = lens;
    this.stage = lens.stage;
    this.shelves = shelves;
    this.shape = shape;
    this.columns = columns;
    this.opens = opens === "shelf" ? "shelf" : "stack";
    this.group = new THREE.Group();
    // key -> { item, from, to, position, radius, half, top, ringAt, area, frame, base, field, many, form, label }: `from` and `to`, its bodies in the crowd
    this.nodes = new Map();
    this.stands = []; // what the pointer looks for: a cluster, a field, or a lot of single proteins
    this.frames = []; // one for each shelf that holds anything, and one for what is on no shelf
    this.districts = [];
    this.assemblies = [];
    this.protos = new Map(); // a unit's form, made once and copied
    this.selected = null;
    this.hovered = null;
    this.focused = undefined; // the shelf in focus: its id, null for what is on no shelf, undefined for the whole stack
    this.here = null; // the district one has gone down to, of the shelf in focus
    this.aside = 0; // how far round the camera went for the lean of what it was last sent to
    this.leaning = null; // the camera's up on its way: { flight, from, to, elapsed }
    this.isolate = null; // a side
    this.basis = null; // how a side is known
    this.mark = null; // { name, value }, and `ids` where a door names some proteins of the set
    this.units = false; // only what makes a unit of the law inventory
    this.opened = null; // the family, part or gathering that is open
    this.wanted = null; // the one being fetched
    this.status = null; // what the view is doing, or why it could not
    this.failed = false; // whether that status says something could not be done
    this.dish = null;
    this.leaving = null; // the dish that is closing
    this.colours = {};
    // What colour carries (docs/ATLAS_LOOK.md, decided 16 November 2026): the side of each protein's own membrane
    // ("side", the default), how that side is known ("basis"), a measured mark with ordered values ("mark", and
    // `markName`), or Cells' law inventory ("law": one hue for what makes a unit of that inventory, as before).
    this.colourBy = "side";
    this.markName = null;
    this.build();
  }

  // ------------------------------------------------------------ building

  /**
   * The scene's part for the first of an item's units that the scene has, or null. A protein, or a
   * family, that the atlas lists with a unit only as going with its machine has none: it is drawn plain.
   */
  unitOf(item) {
    if (!this.makes(item)) return null;
    for (const id of item.units || []) {
      const entity = this.lens.model.get(this.shelves.units.get(id));
      if (entity?.form) return entity;
    }
    return null;
  }

  /**
   * Whether an item is drawn as making a unit of the law inventory: it has a unit, and not only as going with the
   * machine. Such a one takes the units' tone and its unit's form; one that only goes with it is drawn plain, in grey.
   */
  makes(item) {
    return Boolean(item.units?.length) && !this.shelves.goesWithOnly(item);
  }

  /** A unit's form, copied from one made once: { entity, group, meshes, reach, room }. */
  protoOf(entity) {
    if (!this.protos.has(entity.id)) this.protos.set(entity.id, this.lens.unitOnShelf(entity));
    return this.protos.get(entity.id);
  }

  /** The units' published shapes asked for, now that one of them is to be seen from near, and put on once they are in. Until then, and where they cannot be had, the schematics stand there. */
  clothe() {
    const { shapes } = this.lens;
    if (this.dressed || ![...this.protos.values()].some(({ entity }) => shapes.of(entity))) return Promise.resolve();
    return (this.dressing ??= shapes.load().then((got) => {
      this.dressing = null;
      if (got && !this.disposed) this.wear();
    }));
  }

  /** The published shapes put on what wears one, in the room that was kept for them: on the shelves, and in what is open. */
  wear() {
    const { shapes } = this.lens, before = [...this.protos].filter(([, { entity }]) => shapes.shapeFor(entity));
    this.dressed = true;
    for (const [id] of before) this.protos.delete(id);
    this.forms = this.forms.map((form) => {
      if (this.protos.has(form.entity.id) && !shapes.shapeFor(form.entity)) return form;
      const next = Object.assign(this.formFor(form.entity), { at: form.at });
      next.group.visible = form.group.visible;
      this.group.remove(form.group);
      this.group.add(next.group);
      this.seat(next);
      return next;
    });
    if (this.dish) this.raise(this.dish);
    for (const [, { group }] of before) group.traverse((object) => object.geometry?.dispose());
    this.lens.finery?.renew(); // of other shapes the shadow is another
    this.paint();
    this.stage.invalidate();
  }

  /** A unit's form set where its item stands: through its membrane, or on what is there. */
  seat(form) {
    const { item, node, x, z, base, ground, top } = form.at, stood = item.side === "in" ? 0 : ground - form.reach.bottom + 0.2;
    this.bend(x, stood, z, base, form.group.position);
    form.group.rotation.z = -this.lean(x);
    form.group.userData.pick = item.key;
    node.form = form;
    node.painted = null;
    this.bend(x, Math.max(top, stood + form.reach.top), z, base, node.top);
    node.label?.anchor.copy(over(node, 0.4));
  }

  formFor(entity) {
    const proto = this.protoOf(entity);
    const group = proto.group.clone(true);
    const meshes = [];
    group.traverse((object) => object.isMesh && meshes.push(object));
    return { entity, group, meshes, reach: proto.reach, room: proto.room };
  }

  build() {
    const { shelves } = this, G = shapes(), several = shelves.several, families = shelves.kind === "families";
    const unitIn = (item) => (scattered(item) ? null : this.unitOf(item));
    const stack = layoutStack(shelves, { shape: this.shape, columns: several ? this.columns : 1, coreOf: (item) => (unitIn(item) ? this.protoOf(unitIn(item)).room.radius + 0.6 : 0) });
    this.stack = stack;
    this.dressed = Boolean(this.lens.shapes?.pack); // whether the units that wear a published shape have it on

    this.curve = CURVE * stack.width;
    const step = 0.05 * this.curve, bend = (...place) => this.bend(...place), bent = (geometry, x, y, z, base) => this.onCurve(finer(geometry, step), x, y, z, base);

    // The frames: each piece with its areas, and where its membrane's middle stands. Until they are bent, places are told as
    // on a flat membrane: x along it, y from its middle, z to the front; `base` is how high the middle stands.
    this.frames = stack.shelves.map((piece) => {
      const origin = new THREE.Vector3(piece.x, -piece.row * ROW, piece.z), loose = piece.id === null && several;
      const areas = piece.areas.map((area) => ({ ...area, loose, x: origin.x, z: origin.z + area.z, y: -LOWER[area.id], base: origin.y, top: area.id === "plate" ? HALF : -LOWER[area.id], high: 0 }));
      return { id: piece.id, shelf: piece.shelf, item: shelves.shelfItems.get(piece.id) || null, origin, areas, proteins: piece.proteins, column: piece.column, row: piece.row };
    });

    this.lineMaterial = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.4, depthWrite: false });
    this.dashes = new THREE.LineDashedMaterial({ transparent: true, opacity: 0.6, dashSize: 2.4, gapSize: 1.8 });
    this.trayMaterial = matter("room", { transparent: true, opacity: 0.3, depthWrite: false, side: THREE.DoubleSide });
    // Under an open family, a sheet of the page's own colour over the shelves: they stand back,
    // and a click beside the family reaches nothing on them.
    this.veilMaterial = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false });
    this.materials = { body: matter("body", { vertexColors: true }), under: underneath(), unit: matter("standin") };

    this.sheets = [];
    const sheets = [];
    const present = this.frames.flatMap((frame) => frame.areas.map((area) => ((area.frame = frame), area)));
    const dashed = [];
    for (const area of present) {
      const { x, y, z, base } = area;
      area.openings = []; // cut through a membrane for the units' forms that go through it, once all have their places
      if (area.id === "plate") sheets.push(() => {
        const sheet = membrane(area.width, area.depth, ROOM.margin, cleared(area.openings, (opening) => Math.min(area.width / 2 - Math.abs(opening.x), area.depth / 2 - Math.abs(opening.z))));
        const made = new Map(); // a geometry two of its meshes share is bent once for each
        sheet.group.traverse((object) => {
          if (!object.isMesh) return;
          made.set(object.geometry, true);
          object.geometry = bent(object.geometry, x, y + object.position.y, z, base);
          object.position.set(0, 0, 0);
        });
        for (const geometry of made.keys()) geometry.dispose();
        this.sheets.push(sheet);
        this.group.add(sheet.group);
      });
      else if (area.id === "tray") {
        // The floor runs back under the membrane over it: what stands on it stands in the room that membrane closes.
        const over = area.frame.areas.find((other) => other.id === "plate"), back = over ? area.z - area.depth / 2 - (over.z - over.depth / 2) : 0;
        const flat = ground(area.width, area.depth + back, ROOM.margin), floor = new THREE.Mesh(bent(flat, x, y, z - back / 2, base), this.trayMaterial);
        flat.dispose();
        floor.renderOrder = 1;
        floor.userData.unpickable = true;
        this.group.add(stands(floor));
      } else dashed.push({ geometry: outline(area.width, area.depth, ROOM.margin), at: new THREE.Vector3(x, y, z), base }); // no floor under what is set apart: an outline only
    }

    // Every protein of the catalogue as one body, in the order the pieces, their districts and what stands in them come.
    const crowd = (this.crowd = new Crowd(shelves.markers.reduce((sum, item) => sum + item.count, 0), this.materials.body));
    this.sideOf = new Uint8Array(crowd.count);
    this.shadeOf = new Uint8Array(crowd.count); // neighbouring small families in a field take turns in shade, so that each reads as one
    this.forms = [];
    const shaded = new Float32Array(16 * crowd.count), feet = [], pips = []; // `shaded`: the soft shade under each body, as matrices
    const spot = new THREE.Vector3();
    let from = 0, dark = 0;
    for (const area of present) {
      const { frame, base } = area, plate = area.id === "plate", ground = plate ? 0 : area.top;
      for (const district of area.districts) {
        this.districts.push({ id: `${several ? `${frame.id ?? ""}/` : ""}${area.id}:${district.district}`, frame, area: area.id, district: district.district, label: district.label, path: shelves.districtPath(district.items[0]), count: district.count, items: district.items, anchor: bend(area.x + district.x, area.top, area.z + district.z + district.depth / 2 + 1, base), points: this.stretch(area, district), wide: district.width, lean: this.lean(area.x + district.x) });
        for (const { items, families: held, laid, field = false, x: dx, z: dz } of district.stands) {
          const x = area.x + dx, z = area.z + dz, first = from;
          held.forEach((family, turn) => {
            for (const body of family) {
              const at = from - first, size = laid.sizes[at], bx = x + laid.x[at], bz = z + laid.z[at];
              crowd.put(from, body, size, bend(bx, ground + laid.y[at], bz, base, spot), this.lean(bx));
              if (!plate || body.side !== "inside") stood(shaded, dark++, bend(bx, area.top + 0.1, bz, base, spot), size.wide * 1.7, 1, size.wide * 1.7, this.lean(bx));
              this.sideOf[from] = SIDES.indexOf(body.side);
              this.shadeOf[from] = field && family.length > 1 ? turn % 2 : 0;
              from += 1;
            }
          });
          area.high = Math.max(area.high, ground + laid.top);
          const half = field ? { x: laid.width / 2 + 1, z: laid.depth / 2 + 1 } : { x: laid.radius, z: laid.radius }, lean = this.lean(x), top = ground + laid.top, high = Math.max(3, top - area.top);
          this.stands.push({ from: first, to: from, middle: bend(x, (area.top + top) / 2, z, base), foot: bend(x, area.top, z, base), lean, high, half, field, items });
          const single = items.length > 1 || !families;
          // What makes a unit Cells has a law for keeps its machine's shape, in its ring: a protein's in its place, a family's in the middle of its members.
          const shaped = (item, node, x, z) => {
            const form = this.formFor(unitIn(item)), { radius } = form.room;
            form.at = { item, node, x, z, base, ground: area.top, top };
            feet.push({ position: bend(x, area.top + 0.12, z, base), scale: [radius, 0.5, radius], lean: this.lean(x) });
            if (plate && item.side === "in") area.openings.push({ x: x - area.x, z: z - area.z, radius });
            node.foot = true;
            this.seat(form);
            this.forms.push(form);
            this.group.add(form.group);
          };
          items.forEach((item, turn) => {
            const own = first + turn, bx = x + (single ? laid.x[turn] : 0), bz = z + (single ? laid.z[turn] : 0), size = laid.sizes[turn];
            const node = single
              ? { from: own, to: own + 1, position: bend(bx, ground + laid.y[turn], bz, base), radius: size.wide, top: bend(bx, ground + laid.y[turn] + size.high, bz, base) }
              : { from: first, to: from, position: bend(x, (area.top + top) / 2, z, base), radius: Math.max(half.x, half.z), top: bend(x, top, z, base) };
            Object.assign(node, { item, area: area.id, frame, lean: single ? this.lean(bx) : lean, field: field && !single, half: single ? { x: node.radius, z: node.radius } : half, many: !single && scattered(item) });
            node.ringAt = bend(single ? bx : x, area.top + 0.25, single ? bz : z, base);
            this.nodes.set(item.key, node);
            if (single && unitIn(item)) {
              crowd.leave(own);
              shaped(item, node, bx, bz);
            }
          });
          if (single) {
            const name = items[0].marks?.complex;
            if (!field && name) this.assemblies.push({ label: `${name.charAt(0).toUpperCase()}${name.slice(1)} · ${items.length}`, anchor: bend(x, top + 0.5, z, base), frame });
            continue;
          }
          const node = this.nodes.get(items[0].key);
          if (unitIn(items[0])) shaped(items[0], node, x, z);
          else if (items[0].units.length && node.many) pips.push({ position: bend(x, top + 2, z, base), scale: [1.6, 1.6, 1.6] });
          if (field) dashed.push({ geometry: outline(2 * half.x, 2 * half.z, 2.5), at: new THREE.Vector3(x, area.top + 0.12, z), base });
        }
      }
    }
    for (const lay of sheets) lay();
    if (dark) this.group.add(Object.assign(instanced(G.flat, this.materials.under, shaded, dark), { renderOrder: 3 }));
    if (feet.length) {
      this.caps = Object.assign(instanced(G.cap, this.materials.unit, feet), { renderOrder: 4 });
      this.capped = this.caps.instanceMatrix.array.slice(); // each where it lies; the one of a form that is drawn has no size
      this.group.add(Object.assign(instanced(G.foot, this.materials.unit, feet), { renderOrder: 4 }), this.caps);
    }
    if (pips.length) this.group.add(Object.assign(instanced(G.bead, this.materials.unit, pips), { renderOrder: 4 }));
    if (dashed.length) this.group.add(Object.assign(loops(dashed, this.dashes, { bend, step }), { renderOrder: 3 }));
    this.group.add(crowd.group, new Met((ray) => this.meets(ray)));

    // One ring marks what is in focus, a lighter one what is under the pointer.
    this.ring = new THREE.Mesh(G.ring, new THREE.MeshBasicMaterial());
    this.hoverRing = new THREE.Mesh(G.ring, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.6 }));
    for (const mark of [this.ring, this.hoverRing]) {
      mark.rotation.x = Math.PI / 2;
      mark.visible = false;
      mark.renderOrder = 8;
      mark.userData.unpickable = true;
      this.group.add(mark);
    }
    // What each piece takes, and the whole: what the camera frames (its outer points), and what the lens takes for its bounds.
    for (const frame of this.frames) {
      frame.points = frame.areas.flatMap(({ x, y, z, base, width, depth, high }) => [-0.5, -0.25, 0, 0.25, 0.5].flatMap((share) => [-0.5, 0.5].flatMap((side) => [y - 2, high + 2].map((height) => bend(x + share * width, height, z + side * depth, base)))));
      frame.bounds = boundsOf(frame.points);
    }
    this.points = this.frames.flatMap((frame) => frame.points);
    this.bounds = boundsOf(this.points);
    // The veil: above everything that stands here, below an open family, and far past both.
    const far = 6 * Math.max(this.bounds.maxX - this.bounds.minX, this.bounds.maxZ - this.bounds.minZ);
    this.veil = new THREE.Mesh(G.disc, this.veilMaterial);
    this.veil.scale.set(far, 0.05, far);
    this.veil.position.set((this.bounds.minX + this.bounds.maxX) / 2, this.bounds.maxY + 4, (this.bounds.minZ + this.bounds.maxZ) / 2);
    this.veil.renderOrder = 5;
    this.veil.visible = false;
    this.veil.userData.blocker = true;
    this.group.add(this.veil);

    // The names of the sides lie at the back of the areas they belong to, and the shelf's own on its membrane.
    this.sides = [];
    for (const frame of this.frames) {
      const words = shelves.sideWords(several ? frame.id : undefined), named = several && frame.shelf ? `${frame.shelf.label} · ${frame.proteins.toLocaleString("en-US")}` : frame.shelf?.label;
      for (const area of frame.areas) {
        const at = (up, z) => bend(area.x - area.width / 2 + 3, area.top + up, z, area.base), back = area.z - area.depth / 2, front = area.z + area.depth / 2;
        if (area.id === "plate") this.sides.push({ frame, text: words.outside.short, anchor: at(9, back + 2) });
        else if (area.id === "tray") this.sides.push({ frame, text: words.inside.short, anchor: at(3, front - 2) });
        else if (area.loose) this.sides.push({ frame, text: `No place known${this.opens === "shelf" ? "" : ": set apart from every shelf"} · ${frame.proteins.toLocaleString("en-US")}`, anchor: bend(area.x, area.top + 6, back + 1, area.base), shelf: true, id: frame.item?.key });
        else this.sides.push({ frame, text: several ? "Side not known: set apart beside its shelf" : "Side not known: set apart", anchor: at(3, front) });
      }
      // The first area carries the shelf's own name, as the file gives it: it may stand for several membranes. Of several
      // shelves each is named with what stands on it, and its name can be pressed to bring it into view.
      const [area] = frame.areas;
      if (named) this.sides.push({ frame, text: named, anchor: bend(area.x, area.top + 6, area.z - area.depth / 2 + 1, area.base), shelf: true, id: several ? frame.item?.key : null });
    }
    // With several shelves the page opens on the whole stack, or on its first shelf.
    this.focused = several && this.opens === "shelf" ? this.frames[0].id : undefined;
  }

  /** Where a place on a flat membrane lies on the curve: x along the membrane, y from its middle, z to the front; the middle stands at `base`. */
  bend(x, y, z, base = 0, into = new THREE.Vector3()) {
    const turn = x / this.curve;
    return into.set((this.curve + y) * Math.sin(turn), base + (this.curve + y) * Math.cos(turn) - this.curve, z);
  }

  /** The outer points of a district, for the camera: all of it, or as much of its middle as is twice as wide as it is deep. */
  stretch(area, district) {
    const wide = Math.max(90, Math.min(district.width, 2 * district.depth)), x = area.x + district.x, z = area.z + district.z;
    return [-0.5, 0, 0.5].flatMap((share) => [-0.5, 0.5].flatMap((side) => [area.top - 2, area.top + 12].map((height) => this.bend(x + share * wide, height, z + side * district.depth, area.base))));
  }

  /** How far over to the right what stands there leans. */
  lean(x) {
    return x / this.curve;
  }

  /** A surface laid on the curve, its middle at a place told as on a flat membrane. The geometry itself is changed. */
  onCurve(geometry, x, y, z, base) {
    const { position, normal } = geometry.attributes, at = new THREE.Vector3();
    for (let k = 0; k < position.count; k++) {
      const flat = x + position.getX(k), turn = this.lean(flat), cos = Math.cos(turn), sin = Math.sin(turn), nx = normal.getX(k), ny = normal.getY(k);
      this.bend(flat, y + position.getY(k), z + position.getZ(k), base, at);
      position.setXYZ(k, at.x, at.y, at.z);
      normal.setXYZ(k, cos * nx + sin * ny, cos * ny - sin * nx, normal.getZ(k));
    }
    geometry.computeBoundingSphere();
    return geometry;
  }

  /** What a ray meets first of what stands at rest: a family by its cluster, a field by the ground it takes, a single protein by its body. */
  meets(ray) {
    const { matrix } = this.crowd, local = new THREE.Ray(), size = (o) => Math.hypot(matrix[o], matrix[o + 1], matrix[o + 2]);
    // Two pixels more than is drawn, so that what is small on the screen can be hit.
    const more = (2 * this.stage.camera.position.distanceTo(this.stage.rig.target)) / this.focal();
    let key = null, distance = Infinity;
    const take = (at, item) => at < distance && ((distance = at), (key = item.key));
    for (const { from, to, middle, foot, lean, high, half, field, items } of this.stands) {
      const reach = Math.hypot(half.x, half.z, high) + more;
      if (meetsRound(ray, middle.x, middle.y, middle.z, reach, reach) >= distance) continue;
      if (items.length > 1 || to - from === 1) {
        for (let at = from, o = 16 * from; at < to; at++, o += 16) take(meetsRound(ray, matrix[o + 12], matrix[o + 13], matrix[o + 14], size(o) * (1.1 + more / 3), size(o + 4) * (1.1 + more / 3)), items[Math.min(items.length - 1, at - from)]);
        continue;
      }
      // Seen from where it stands, upright.
      local.copy(ray);
      local.origin.sub(foot).applyAxisAngle(ALONG, lean);
      local.direction.applyAxisAngle(ALONG, lean);
      if (!field) take(meetsRound(local, 0, 0.2 * high, 0, half.x + more, 0.85 * high + more), items[0]);
      else if (local.direction.y < 0) {
        const at = (1 - local.origin.y) / local.direction.y;
        if (at > 0 && Math.abs(local.origin.x + at * local.direction.x) <= half.x && Math.abs(local.origin.z + at * local.direction.z) <= half.z) take(at, items[0]);
      }
    }
    return key ? { key, distance } : null;
  }

  /**
   * Bodies were moved, dealt out or coloured: a frame is asked for that shows it. three.js writes a mesh's instances to the card once
   * for each count of its renders, and one that drew a shadow has already used up the count of the next: the count is moved on.
   */
  written() {
    if (this.stage.renderer) this.stage.renderer.info.render.frame++;
    this.stage.invalidate();
  }

  /** How many pixels a thing as wide as its distance from the eye takes. */
  focal() {
    return this.stage.height / (2 * Math.tan((this.stage.camera.fov * Math.PI) / 360));
  }

  /**
   * Deals the bodies out for where the camera stands, or is flying to, where that is another view than they were last dealt out
   * for. While a hand moves the camera they stay as they are, until it rests or has come much nearer. Returns whether that is
   * still to come.
   */
  look(dt = Infinity) {
    // While one of them is looked at closely the camera is the close-up's, and this picture is seen from where its own stood.
    const { near } = this.lens, rig = near?.up ? near.rig.under : this.stage.rig, to = rig.flight?.to || rig, last = this.dealt;
    const apart = (one) => !one || one.dish !== this.dish || one.height !== this.stage.height ? Infinity : Math.max(Math.abs(Math.log(to.distance / one.distance)), to.target.distanceTo(one.target) / to.distance, Math.abs(to.azimuth - one.azimuth) / 2, Math.abs(to.polar - one.polar) / 2);
    const far = apart(last);
    if (far < 0.12) return false;
    if (!rig.flight && far < 0.7) {
      const still = apart(this.seen) < 1e-4;
      this.rested = still ? this.rested + dt : 0;
      if (!still) this.seen = { target: to.target.clone(), distance: to.distance, azimuth: to.azimuth, polar: to.polar, height: this.stage.height, dish: this.dish };
      if (this.rested < REST && dt !== Infinity) return true;
    }
    this.dealt = { target: to.target.clone(), distance: to.distance, azimuth: to.azimuth, polar: to.polar, height: this.stage.height, dish: this.dish };
    const sin = Math.sin(to.polar), away = new THREE.Vector3(sin * Math.sin(to.azimuth), Math.cos(to.polar), sin * Math.cos(to.azimuth)), eye = away.clone().multiplyScalar(to.distance).add(to.target), focal = this.focal();
    // A little more than the picture's own corners, as it is shifted beside a panel and a hand moves it.
    const view = (this.view = { eye, ahead: away.negate(), focal, wide: (1.25 * Math.hypot(this.stage.width, this.stage.height)) / (2 * focal) });
    this.nameWhatHasRoom();
    // Behind a veil the shelves are seen as in a mist: the finer shapes are then the open family's.
    this.crowd.deal(view, this.dish ? MOST_FACES / 2 : MOST_FACES);
    this.dish?.crowd.deal(view, MOST_FACES / 2);
    this.lens.finery?.renew(); // of other shapes the shadow is another
    this.written();
    // A unit's own shape is drawn where it is large enough to be told; further off its ring, filled, says it is there.
    this.forms.forEach((form, at) => {
      form.group.visible = (2 * form.reach.radius * focal) / eye.distanceTo(form.group.position) > 14;
      for (let n = 16 * at; n < 16 * at + 12; n++) this.caps.instanceMatrix.array[n] = form.group.visible ? 0 : this.capped[n];
    });
    if (this.caps) this.caps.instanceMatrix.needsUpdate = true;
    if (!this.lens.shapes?.failed && this.forms.some((form) => form.group.visible && inside(form.group.position, view))) this.clothe();
    return false;
  }

  // ------------------------------------------------------------ what the lens asks

  has(key) {
    return Boolean(this.shelves.get(key));
  }

  /** The markers at rest, and the members of what is open. */
  entities() {
    const items = [...this.shelves.markers];
    if (this.opened) items.push(...(this.shelves.membersOf(this.opened) || []));
    return items.map((item) => this.shelves.listed(item));
  }

  /**
   * The list: the members of what is open, then every marker under its shelf and district.
   * A long section shows its first rows until something is typed; the smaller families,
   * which stand gathered, are found by name only.
   */
  sections() {
    const shelves = this.shelves, several = shelves.several;
    const out = [];
    if (this.opened) {
      const members = shelves.membersOf(this.opened) || [];
      out.push({ label: `Open: ${this.opened.label} · ${plural(members.length, "protein")}`, entities: members.map((item) => shelves.listed(item)), limit: 300 });
    }
    // Of several shelves, the shelves themselves come first: choosing one brings it near.
    if (several) out.push({ label: "Shelves", entities: this.frames.filter((frame) => frame.item).map((frame) => shelves.listed(frame.item)) });
    // The smaller families, which stand gathered: found by name only.
    const small = shelves.kind === "families" ? [...shelves.families, ...shelves.parts].filter((item) => item.within) : [];
    const gathered = (items, label) => out.push({ label, entities: items.map((item) => shelves.listed(item)), searchOnly: true, limit: 200 });
    // Of several shelves the list goes shelf by shelf, as the picture does: a family that stands
    // on more than one is found under each, and a section's heading says which shelf it is of.
    for (const frame of several ? this.frames : [null]) {
      for (const district of this.districts) {
        if (frame && district.frame !== frame) continue;
        // Each shelf has its own words for its sides.
        const words = shelves.sideWords(several ? district.frame.id : undefined);
        const side = district.area === "plate" ? `${words.in.short} or ${words.outside.short.toLowerCase()}` : district.area === "tray" ? words.inside.short : district.frame.id === null && several ? "No place known" : "Side not known";
        out.push({ label: `${several && district.frame.shelf ? `${district.frame.shelf.label} · ` : ""}${district.path} · ${side}`, entities: district.items.map((item) => shelves.listed(item)), limit: 200 });
      }
      if (frame && small.length) gathered(small.filter((item) => (item.shelf ?? null) === frame.id), frame.shelf ? `${frame.shelf.label} · Smaller families and groups` : "Smaller families and groups · No place known");
    }
    if (!several && shelves.kind === "families") gathered(small, "Smaller families and groups");
    return out;
  }

  describe(key) {
    return this.shelves.describe(key);
  }

  /** The node a key is drawn at: its own marker, a member's place when its family is open, or the marker that holds it. */
  nodeOf(key) {
    if (this.dish?.nodes.has(key)) return this.dish.nodes.get(key);
    if (this.nodes.has(key)) return this.nodes.get(key);
    const item = this.shelves.get(key);
    const outer = item?.within || item?.under?.within || item?.under;
    return outer ? this.nodes.get(outer.key) || null : null;
  }

  lit(item) {
    // A family is on a side if any of its members is: the legend counts proteins.
    if (this.isolate && (item.type === "p" ? item.side !== this.isolate : !(item.sides?.[this.isolate] > 0))) return false;
    // Of several shelves, a side shown alone is that side of the shelf in focus: each shelf's sides are its own
    // (the lumen, the matrix, the nucleus), and the legend names that shelf's.
    if (this.isolate && this.shelves.several && this.focused !== undefined && (item.shelf ?? null) !== this.focused) return false;
    if (this.units && !item.units.length) return false;
    if (item.type === "p") {
      if (this.basis && item.basis !== this.basis) return false;
      if (this.mark && this.shelves.kind === "proteins" && String(item.marks?.[this.mark.name] ?? false) !== this.mark.value) return false;
    }
    // In families a mark picks out a set: a marker is lit for the proteins of the set it holds, a member if it is one of them.
    if (this.mark && this.shelves.kind === "families" && !this.shelves.highlightOf(item, this.mark.name, this.mark.value, this.mark.ids || null).length) return false;
    return true;
  }

  /**
   * While a set is picked out in a catalogue in families, each marker that holds proteins of
   * it says how many, of how many in all, with its own name; the names of the families give
   * way to these. They stand back, as every name does, while a family is open.
   */
  tagSet(rest) {
    const set = this.shelves.kind === "families" ? this.mark : null, now = set ? `${set.name}=${set.value}${set.ids ? `:${[...set.ids].sort().join(",")}` : ""}` : "";
    if (this.labelLayer && now !== this.tagged) {
      for (const tag of this.setTags || []) this.labelLayer.remove(tag);
      this.setTags = [];
      this.tagged = now;
      const total = set ? this.shelves.highlightTotal(set.name, set.value, set.ids || null) : 0;
      for (const node of set ? this.nodes.values() : []) {
        const held = this.shelves.highlightOf(node.item, set.name, set.value, set.ids || null).length;
        if (held) this.setTags.push(this.labelLayer.add({ id: node.item.key, text: `${held} of the ${total} · ${node.item.type === "l" ? "families of one" : node.item.label}`, anchor: over(node, 0.4), priority: 3000 + held, kind: "part label-unit", lift: 6 }));
      }
    }
    for (const tag of this.setTags || []) tag.hidden = rest;
  }

  // ------------------------------------------------------------ opening a family

  /** What opens when a key is chosen: the family, the part or the gathering that holds it; null for a protein at rest. */
  opener(key) {
    const item = this.shelves.get(key);
    if (!item || this.shelves.kind !== "families" || item.type === "s") return null; // a shelf comes into focus; it does not open
    if (item.type === "p") return item.under ? item.under.within || item.under : null;
    return item.within || item;
  }

  /**
   * Open a family, a part or a gathering: its members' files are fetched if need be, and a
   * small set of shelves rises from its marker with every member on it. Returns, or settles
   * to, whether it is open: true, or false if it could not be.
   */
  open(key) {
    const item = this.opener(key);
    if (!item) return false;
    if (this.opened === item) return true;
    if (this.wanted === item && this.opening) return this.opening; // already on its way
    this.wanted = item;
    this.failed = false;
    const opening = this.bring(item).finally(() => {
      if (this.opening === opening) this.opening = null;
    });
    this.opening = opening;
    return opening;
  }

  /** Fetch what a family needs and build its shelves; see open(). */
  async bring(item) {
    const shelves = this.shelves;
    if (!shelves.membersOf(item)) {
      this.status = `Fetching the proteins of ${item.label}…`;
      this.lens.onChrome?.();
      try {
        await this.lens.loadMembers(shelves, shelves.filesOf(item));
      } catch (error) {
        if (this.wanted === item) {
          this.wanted = null;
          this.status = `The proteins of ${item.label} could not be loaded (${error.message}).`;
          this.failed = true;
          this.lens.onChrome?.();
        }
        return false;
      }
      if (this.wanted !== item) return false; // another one was asked for meanwhile
    }
    let members;
    try {
      members = shelves.membersOf(item);
    } catch (error) {
      this.wanted = null;
      this.status = `The proteins of ${item.label} could not be shown: ${error.message}.`;
      this.failed = true;
      this.lens.onChrome?.();
      return false;
    }
    this.status = null;
    this.wanted = null;
    this.close({ quiet: true });
    this.opened = item;
    this.buildDish(item, members);
    this.paint();
    this.lens.onOpen?.();
    return true;
  }

  buildDish(item, members) {
    const G = shapes(), node = this.nodeOf(item.key), units = members.map((member) => this.unitOf(member)), protos = units.map((entity) => entity && this.protoOf(entity));
    let first = 0;
    const held = this.shelves.bodiesOf(item).map((family) => family.map((body) => {
      const proto = protos[first++];
      return proto ? { ...body, size: roomOf(proto.room.radius) } : body; // the shape of its unit stands in its place
    })), layout = layoutDish(held);
    // Its floor lies clear of what hangs from the membrane above it.
    const floor = Math.min(GLASS, ...members.map((member, at) => (protos[at] && member.side === "in" ? protos[at].room.bottom - 1 : 0)));
    const group = new THREE.Group(), owned = []; // the piece it lies on, and what this dish alone uses, to free when it closes
    // What is see-through is drawn in this order: the veil over the shelves, the floor, the piece of membrane, then the members.
    let sheet = null;
    if (layout.plate) {
      const openings = layout.places.filter(({ at, zone }) => protos[at] && zone === "plate" && members[at].side === "in").map(({ dx, dz, size }) => ({ x: dx, z: dz, radius: size.wide }));
      sheet = membrane(2 * layout.plate, 2 * layout.plate, layout.plate, cleared(openings, ({ x, z }) => layout.plate - Math.hypot(x, z)));
      sheet.group.traverse((object) => (object.renderOrder = 7));
      group.add(sheet.group);
    }
    if (layout.tray) {
      const glass = new THREE.Mesh(G.round, this.trayMaterial);
      glass.scale.set(layout.tray, 1, layout.tray);
      glass.position.y = floor;
      glass.renderOrder = 6;
      glass.userData.unpickable = true;
      group.add(stands(glass));
    }
    if (layout.reach > Math.max(layout.plate, layout.tray) + 0.01) {
      const edge = loops([{ geometry: circle(layout.reach + 0.6), at: new THREE.Vector3(0, floor, 0) }], this.dashes);
      group.add(edge);
      owned.push(edge.geometry);
    }
    // Over everything that stands here, above its own place; the camera goes there with it.
    const from = node ? node.top.clone() : new THREE.Vector3(), to = new THREE.Vector3(from.x, this.bounds.maxY + RISE + layout.reach * 0.12, from.z);
    const crowd = new Crowd(members.length, this.materials.body), nodes = new Map(), shaded = [], feet = [], onTop = { plate: HALF, tray: floor, apart: floor };
    crowd.order = 8;
    const start = new Float32Array(3 * members.length), delay = new Float32Array(members.length);
    let high = HALF + 4;
    for (const { at, dx, dz, zone, size, body, family } of layout.places) {
      const member = members[at], proto = protos[at], ground = onTop[zone], y = proto ? 0 : heightOf(body, size, zone === "plate" ? null : floor), position = new THREE.Vector3(dx, y, dz).add(to);
      crowd.put(at, body, size, position);
      if (proto) {
        crowd.leave(at);
        high = Math.max(high, (member.side === "in" ? 0 : ground - proto.room.bottom) + proto.room.top + 1);
      } else shaded.push({ position: new THREE.Vector3(dx, ground + 0.1, dz), scale: [size.wide * 1.7, 1, size.wide * 1.7] });
      if (proto) feet.push({ position: new THREE.Vector3(dx, ground + 0.14, dz), scale: [size.wide, 0.5, size.wide] });
      // Each comes from its own place in the cluster it stood in; the middle ones leave first.
      const own = node && node.to - node.from === members.length ? node.from + at : null;
      start.set(own === null ? from.toArray() : this.crowd.matrix.subarray(16 * own + 12, 16 * own + 15), 3 * at);
      delay[at] = STAGGER * Math.min(1, Math.hypot(dx, dz) / layout.reach);
      high = Math.max(high, y + size.high + 1);
      nodes.set(member.key, { item: member, at, unit: units[at], position, radius: size.wide, half: { x: size.wide, z: size.wide }, top: new THREE.Vector3(position.x, position.y + size.high, position.z), ringAt: new THREE.Vector3(position.x, to.y + ground + 0.25, position.z), zone, size, shade: item.holds ? family % 2 : 0 });
    }
    const under = Object.assign(instanced(G.flat, this.materials.under, shaded), { renderOrder: 7 });
    group.add(under);
    if (feet.length) group.add(Object.assign(instanced(G.foot, this.materials.unit, feet), { renderOrder: 8 }));
    const met = new Met((ray) => {
      let key = null, distance = Infinity;
      for (const entry of nodes.values()) {
        const at = meetsRound(ray, entry.position.x, entry.position.y, entry.position.z, 1.15 * entry.size.wide, 1.1 * entry.size.high);
        if (at < distance) (distance = at), (key = entry.item.key);
      }
      return key && this.dish?.met === met ? { key, distance } : null;
    });
    const thread = new THREE.Line(new THREE.BufferGeometry().setFromPoints([from, from.clone()]), this.lineMaterial);
    thread.userData.unpickable = true;
    owned.push(thread.geometry);
    this.group.add(group, crowd.group, met, thread);
    this.dish = { item, group, crowd, met, thread, nodes, machines: [], floor, from, to, lean: node?.lean || 0, start, delay, away: node && node.to - node.from === members.length ? [node.from, node.to] : null, reach: layout.reach, high, sheet, under, owned, count: members.length, grown: 0 };
    this.raise(this.dish);
    this.clothe();
    // The camera goes to it with the next frame, when the panel that opens with it has its place.
    this.framing = { of: "dish", view: null, key: null };
    this.dealt = null;
    this.look();
    this.applyPalette(this.stage.palette);
    const instant = this.stage.rig.instant || this.stage.reducedMotion;
    this.dish.tween = instant ? null : { elapsed: 0, duration: OPENING };
    this.crowd.send(this.dish.away);
    this.settleDish(this.dish, instant ? 1 : 0);
    this.nameMembers();
    this.stage.invalidate();
  }

  /** The units' forms in an open family, each in its member's place, many of one unit drawn as one. */
  raise(dish) {
    for (const { group } of dish.machines) {
      dish.group.remove(group);
      group.traverse((object) => object.isInstancedMesh && object.dispose());
    }
    const shaped = new Map(); // each unit's form, where it stands, and for whom
    for (const [key, entry] of dish.nodes) {
      if (!entry.unit) continue;
      const proto = this.protoOf(entry.unit), { top, bottom } = proto.reach, y = entry.item.side === "in" ? 0 : (entry.zone === "plate" ? HALF : dish.floor) - bottom + 0.2;
      if (!shaped.has(proto)) shaped.set(proto, { places: [], keys: [] });
      shaped.get(proto).places.push(new THREE.Vector3(entry.position.x - dish.to.x, y, entry.position.z - dish.to.z));
      shaped.get(proto).keys.push(key);
      // What a pointer meets, and what its name stands over, is as high as what is drawn.
      entry.size = { ...entry.size, high: (top - bottom) / 2 };
      entry.position.y = dish.to.y + y + (top + bottom) / 2;
      entry.top.y = dish.to.y + y + top;
    }
    for (const name of dish.names || []) name.anchor.copy(over(name.entry, 0.3));
    dish.machines = [...shaped].map(([proto, { places, keys }]) => Object.assign(new Machines(proto, places, this.lens.tones), { keys }));
    for (const { group } of dish.machines) dish.group.add(group);
  }

  /** The members of a family that is not a large one have their names, once they stand still. */
  nameMembers() {
    const { dish, labelLayer: labels } = this;
    if (!labels || !dish || dish.count > NAMED) return;
    // Several of one name (a family's predicted proteins) are told apart by the ends of their identifiers, as in the close-up.
    const called = ({ item }) => item.gene || item.label, many = new Map();
    for (const entry of dish.nodes.values()) many.set(called(entry), (many.get(called(entry)) || 0) + 1);
    dish.names = [...dish.nodes.values()].map((entry) => Object.assign(labels.add({ text: many.get(called(entry)) > 1 ? `…${entry.item.id.slice(-6)}` : called(entry), anchor: over(entry, 0.3), priority: 10 + entry.size.wide, kind: "part label-unit", lift: 4 }), { entry, hidden: Boolean(dish.tween) }));
  }

  /** Place a dish along its way: 0 with every member where it stood on its shelf; 1 above the shelves, each in its own place. */
  settleDish(dish, t) {
    dish.grown = Math.min(1, Math.max(0, t));
    const k = ease(t), { crowd, start, delay } = dish, { matrix } = crowd;
    this.veil.visible = true;
    this.veilMaterial.opacity = VEIL * k;
    dish.group.position.copy(dish.to);
    dish.group.scale.setScalar(0.03 + 0.97 * ease(t * 1.3));
    dish.group.visible = t > 0;
    for (let at = 0; at < crowd.count; at++) {
      const along = t >= 1 ? 1 : settle((t - delay[at]) / (1 - STAGGER)), back = 1 - along, o = 16 * at + 12, s = 3 * at;
      crowd.move(at, start[s] * back + matrix[o] * along, start[s + 1] * back + matrix[o + 1] * along + 0.4 * dish.reach * along * back, start[s + 2] * back + matrix[o + 2] * along, dish.lean * back);
    }
    const ends = dish.thread.geometry.attributes.position;
    ends.setXYZ(1, dish.to.x, dish.from.y + (dish.to.y + dish.floor - dish.from.y) * k, dish.to.z);
    ends.needsUpdate = true;
  }

  /** Close what is open. It goes back into its marker; `quiet` when another one opens in its place. */
  close({ quiet = false } = {}) {
    if (!quiet) {
      this.wanted = this.status = null;
      this.failed = false;
    }
    const dish = this.dish;
    if (!dish) return;
    this.dish = null;
    this.opened = null;
    this.unname(dish);
    if (this.selected && !this.nodeOf(this.selected)) this.selected = null;
    this.hovered = null;
    const instant = this.stage.rig.instant || this.stage.reducedMotion;
    if (this.leaving) this.drop(this.leaving);
    if (instant) this.drop(dish);
    else {
      dish.tween = { elapsed: 0, duration: CLOSING, from: dish.grown };
      dish.group.userData.unpickable = true; // what is leaving is not picked
      this.leaving = dish;
    }
    this.paint();
    if (!quiet) {
      this.lens.onOpen?.();
      // Back to where it stood: the shelf in focus, or the whole.
      this.fly(this.here ? this.frame("district") : this.focused === undefined ? this.lens.homeView() : this.frame("shelf"), 800);
    }
    this.stage.invalidate();
  }

  unname(dish) {
    for (const name of dish.names || []) this.labelLayer.remove(name);
    dish.names = null;
  }

  /** Take a dish out of the scene and free what it alone used; its members are back in their places. */
  drop(dish) {
    this.unname(dish);
    this.group.remove(dish.group, dish.crowd.group, dish.met, dish.thread);
    dish.crowd.dispose();
    dish.group.traverse((object) => object.isInstancedMesh && object.dispose());
    for (const geometry of dish.owned) geometry.dispose();
    if (dish.sheet) {
      dish.sheet.group.traverse((object) => object.geometry?.dispose());
      dish.sheet.body.dispose();
      dish.sheet.faces.dispose();
    }
    if (this.leaving === dish) this.leaving = null;
    if (!this.dish || this.dish.away?.[0] !== dish.away?.[0]) this.crowd.send(this.dish?.away || null);
    if (!this.dish && !this.leaving) {
      this.veil.visible = false;
      this.veilMaterial.opacity = 0;
    }
  }

  update(dt) {
    let moving = false;
    // A family just opened, or the window or the panel changed: the picture is framed again,
    // unless the camera was moved by hand since it was last framed.
    const framing = this.framing;
    if (framing && framing.key !== this.frameKey()) {
      if (framing.view === null) this.fly(this.frame(framing.of), 900);
      else if (this.rigAt(framing.view)) this.fly(this.frame(framing.of), 420);
      else framing.key = this.frameKey();
      moving = true;
    }
    moving = this.level(dt) || moving;
    moving = this.look(dt) || moving;
    const { dish, leaving } = this;
    if (dish?.tween) {
      dish.tween.elapsed += dt;
      const t = dish.tween.elapsed / dish.tween.duration;
      this.settleDish(dish, t);
      if (t >= 1) {
        dish.tween = null;
        for (const name of dish.names || []) name.hidden = !name.entry.shown;
        this.lens.finery?.renew(); // what throws a shadow has come to rest
      }
      moving = true;
    }
    if (leaving) {
      leaving.tween.elapsed += dt;
      const t = leaving.tween.elapsed / leaving.tween.duration;
      // Back along the way it came, from wherever it had got to; the shelves come back as it goes, unless another one is open.
      const { opacity } = this.veilMaterial;
      this.settleDish(leaving, leaving.tween.from * (1 - Math.min(1, t)));
      if (dish) this.veilMaterial.opacity = opacity;
      if (t >= 1) {
        this.drop(leaving);
        this.lens.finery?.renew();
      }
      moving = true;
    }
    if (moving) this.written();
    return moving;
  }

  // ------------------------------------------------------------ state

  /** Back to rest: nothing chosen, nothing filtered, nothing open. */
  reset() {
    this.selected = this.hovered = null;
    this.isolate = this.basis = this.mark = null;
    this.units = false;
    this.status = this.wanted = null;
    this.failed = false;
    this.focused = this.shelves.several && this.opens === "shelf" ? this.frames[0].id : undefined;
    this.here = null;
    const dishes = [this.dish, this.leaving].filter(Boolean);
    this.dish = this.leaving = this.opened = null;
    for (const dish of dishes) this.drop(dish);
    this.paint();
  }

  /**
   * What is in focus. Choosing a family, a part or a gathering opens it; so does choosing a
   * smaller family that stands gathered, or a protein whose family is not open.
   */
  setSelection(key) {
    const item = key ? this.shelves.get(key) : null;
    this.selected = item ? key : null;
    // A shelf chosen (its name pressed) comes into focus; so does the shelf of whatever else is chosen.
    if (item && this.shelves.several) {
      const shelf = item.shelf ?? null;
      const moved = this.focused !== shelf;
      this.focused = shelf;
      if (moved || item.type === "s") this.here = null;
      if (item.type === "s") {
        if (this.opened || this.wanted) this.close({ quiet: true });
        this.fly(this.frame("shelf"), 900);
      } else if (moved) this.framing = null; // the opening family, or the fly to a protein, frames the picture
      if (moved) this.lens.onChrome?.(); // the legend's words and its row for the shelf follow
    }
    const opens = this.selected ? this.opener(this.selected) : null;
    if (opens && opens !== this.opened) this.open(opens.key);
    this.paint();
    if (item?.type === "p") this.lens.closeUp?.(key);
  }

  /**
   * Bring a shelf into focus (its id; null for what stands on no shelf), or the whole stack
   * (undefined): what is open closes, the camera frames it, and its names are shown. The
   * panel of a shelf that was chosen follows to the new one. Returns whether the focus changed.
   */
  focusOn(id) {
    if (!this.shelves.several || (id !== undefined && !this.frames.some((frame) => frame.id === id))) return false;
    const changed = id !== this.focused;
    if (this.opened || this.wanted) this.close({ quiet: true });
    this.focused = id;
    this.here = null;
    this.fly(this.frame(id === undefined ? "home" : "shelf"), 900);
    this.paint();
    this.lens.onChrome?.();
    // A shelf's own panel, if it is the one open, goes with the focus: to the new shelf, or away with the whole stack.
    if (changed && this.selected && this.shelves.get(this.selected)?.type === "s") {
      const next = id === undefined ? null : this.frames.find((frame) => frame.id === id)?.item?.key || null;
      this.stage.renderer.domElement.dispatchEvent(new CustomEvent("cells-select", { detail: { id: next }, bubbles: true, composed: true }));
    }
    return changed;
  }

  /** From the shelf in focus to the next one (1) or the one before (-1), in the stack's order; past either end, the whole stack. */
  stepShelf(direction) {
    const order = [undefined, ...this.frames.map((frame) => frame.id)];
    const at = order.indexOf(this.focused);
    return this.focusOn(order[(at + direction + order.length) % order.length]);
  }

  /** Down to a district: low over the membrane, at the height of what stands there. */
  goDown(district) {
    if (this.opened || this.wanted) this.close({ quiet: true });
    if (!this.inFocus(district.frame)) {
      this.focused = district.frame.id;
      this.lens.onChrome?.();
    }
    this.here = district;
    this.paint();
    this.fly(this.frame("district"), 900);
    return true;
  }

  /** A name of the picture was pressed (the page hands every press on one to its view first). Whether it was a district's: one goes down to it, and the keys go on from there. */
  openOnMap(id) {
    const district = id?.startsWith("district:") && this.districts.find((one) => `district:${one.id}` === id);
    if (!district) return false;
    this.stage.renderer.domElement.focus({ preventScroll: true });
    return this.goDown(district);
  }

  /** Along the piece: to the next district (1), or the one before (-1), on the membrane first and then on the floor below it. Whether there was one. */
  goAlong(direction) {
    const all = this.districts.filter((district) => this.inFocus(district.frame)), at = this.here ? all.indexOf(this.here) : direction > 0 ? -1 : all.length;
    return Boolean(all[at + direction]) && this.goDown(all[at + direction]);
  }

  /** From a district back up to the whole piece. Whether one was down there. */
  goUp() {
    if (!this.here || this.opened) return false;
    this.here = null;
    this.fly(this.frame(this.focused === undefined ? "home" : "shelf"), 900);
    return true;
  }

  /** Whether a frame's own names are shown: always with one shelf; of several, those of the shelf in focus. */
  inFocus(frame) {
    return this.frames.length === 1 || !this.shelves.several || frame.id === this.focused;
  }

  setHover(key) {
    const next = key && this.shelves.get(key) ? key : null;
    if (next === this.hovered) return;
    this.hovered = next;
    this.paint();
  }

  /**
   * One protein for the close-up (protein_stage.js): its body alone and large, how it sits, how its side is known, how its
   * shape was come by, and what stands beside it. What would make a unit that wears a published shape is drawn in it. Null for
   * what is no protein. Whoever asks lets go of the group's material.
   */
  async formOf(key, { fine = true } = {}) {
    const item = this.shelves.get(key);
    if (item?.type !== "p") return null;
    if (fine) await shaped(item);
    const colour = this.colourOf(item), unit = this.unitOf(item), worn = unit && (await this.lens.formWorn(unit, item.side));
    if (worn) this.clothe(); // the file is in: also where it could not be had when its family opened
    const beside = item.under ? this.shelves.membersOf(item.under) || [] : this.shelves.proteins?.filter((other) => other.group === item.group && other.shelf === item.shelf) || [];
    return {
      id: key,
      name: item.gene && item.gene !== item.label ? `${item.gene} · ${item.label}` : item.label,
      ...(worn || makeForm(item, { fine, colour })),
      standing: null,
      basis: this.shelves.basisWords(item.basis).sentence,
      family: beside.filter((other) => other !== item).map((other) => ({ id: other.key, name: other.gene || other.label })),
    };
  }

  /** The words of the two labels that follow the pointer and the selection. */
  hotText(key) {
    const item = this.shelves.get(key);
    if (!item) return null;
    if (item.type !== "p") return `${item.label} · ${plural(item.count, "protein")}`;
    if (item.gene && item.gene !== item.label) return `${item.gene} · ${item.label}`;
    return item.under ? `${item.label} · ${item.id}` : item.label;
  }

  buildLabels(labels) {
    this.labelLayer = labels;
    this.setTags = []; // the names of a set that is picked out are made again with the rest (tagSet)
    this.tagged = "";
    for (const district of this.districts) {
      // With many districts on a shelf, the larger ones are named first where names would collide.
      // Its name can be pressed: one goes down to it.
      district.tag = labels.add({ id: `district:${district.id}`, text: district.label, anchor: district.anchor, priority: 500 + Math.min(190, Math.sqrt(district.count) * 6), kind: "layer label-district label-shelf", lift: -8 });
      district.tag.element.title = `Go to ${district.label}`;
    }
    // A shelf's own name is always there. Of several shelves it can be pressed, so it is a
    // label of the kind that takes the pointer (a note does not); the names of its sides are notes of its frame.
    this.notes = this.sides.map((side) => Object.assign(labels.add(side.id ? { id: side.id, text: side.text, anchor: side.anchor, priority: 900, kind: "part label-shelf", lift: 6 } : { text: side.text, anchor: side.anchor, priority: side.shelf ? 900 : 700, kind: "note label-district", lift: 0 }), { side })); // on a plate: on a phone it lies over the bodies
    for (const node of this.nodes.values()) node.label = null;
    if (this.shelves.kind === "families") {
      // The largest families are named where they stand; the rest are named under the pointer.
      // Of several shelves, the largest of each, so that whichever is in focus has its names.
      const all = [...this.nodes.values()].sort((a, b) => b.item.count - a.item.count);
      // The greatest families of all are named even when the whole stack is shown: families, not what gathers many or has none.
      const greatest = all.filter((entry) => entry.item.type === "f").slice(0, 36);
      const named = this.frames.length === 1 ? all.slice(0, 64) : [...new Set([...this.frames.flatMap((frame) => all.filter((node) => node.frame === frame).slice(0, 40)), ...greatest])];
      for (const [index, node] of greatest.entries()) node.great = index + 1;
      for (const node of named) {
        // A gathering is marked by what it holds; a family by whether it makes a machine (gatherings' pips are as before).
        const held = node.many ? node.item.units.length > 0 : this.makes(node.item);
        // The only members of their families, standing together: named as a gathering is, by how many they are.
        const text = node.item.type === "l" ? plural(node.item.count, "family of one", "families of one") : node.item.label;
        node.label = labels.add({ id: node.item.key, text, anchor: over(node, 0.4), priority: 20 + Math.log2(node.item.count + 1) + (held ? 6 : 0), kind: "part label-unit", lift: 6, swatch: held ? "map-assigned" : null });
      }
      // Every family that holds a unit of the law inventory is named too.
      for (const node of this.nodes.values()) {
        if (node.label || !node.form) continue;
        node.label = labels.add({ id: node.item.key, text: node.item.label, anchor: over(node, 0.4), priority: 30, kind: "part label-unit", lift: 6, swatch: "map-assigned" });
      }
    } else {
      for (const cluster of this.assemblies) cluster.tag = labels.add({ text: cluster.label, anchor: cluster.anchor, priority: 60, kind: "part label-unit", lift: 8 });
    }
    const hot = () => labels.add({ text: "", anchor: new THREE.Vector3(), priority: 5000, kind: "part label-unit label-hot", lift: 8 });
    this.hot = { selected: hot(), hovered: hot() };
    this.hot.selected.hidden = this.hot.hovered.hidden = true;
    this.dishLabel = labels.add({ text: "", anchor: new THREE.Vector3(), priority: 4000, kind: "layer label-district label-shelf", lift: -10 });
    this.dishLabel.hidden = true;
    this.nameMembers();
    // How wide a thing must be for its name: a family's may stand out over its neighbours, what gathers many is named where the name lies within it, and a side's name lies in a corner of its piece.
    this.namedWith = [
      ...this.districts.map(({ tag: label, anchor: at, wide }) => ({ label, at, wide, least: 0.6, phone: 1.2 })), // on a phone it covers more of the few bodies there are
      ...[...this.nodes.values()].filter((node) => node.label).map((node) => ({ label: node.label, at: node.position, wide: 2 * node.radius, least: node.item.type === "f" ? 0.12 : 1 })),
      ...this.notes.filter(({ side }) => !side.shelf).map((label) => ({ label, at: label.side.anchor, wide: Math.max(...label.side.frame.areas.map((area) => area.width)), least: 4 })),
    ];
    this.paint();
    this.nameWhatHasRoom();
  }

  /** From afar a name covers more than it names: it is shown only where that is wide enough in the picture to carry it. Further off the pointer and the list give it. */
  nameWhatHasRoom() {
    if (!this.view || !this.namedWith) return;
    const { eye, focal } = this.view, narrow = isPhone(this.stage.width);
    for (const { label, at, wide, least, phone = least } of this.namedWith) label.far = (wide * focal) / eye.distanceTo(at) < (narrow ? phone : least) * label.width;
    this.hideNames();
  }

  /**
   * The names on the shelves give way to an open family's. Of several shelves a shelf's own name stays whatever is in focus; the names of
   * its districts, its sides and its families are shown with it, and the greatest families of all whatever is shown.
   */
  hideNames() {
    const rest = Boolean(this.opened);
    for (const node of this.nodes.values()) if (node.label) node.label.hidden = rest || node.label.far || !this.lit(node.item) || Boolean(this.tagged) || !(this.inFocus(node.frame) || node.great);
    for (const { tag, frame } of this.districts) if (tag) tag.hidden = rest || tag.far || !this.inFocus(frame);
    for (const { tag, frame } of this.assemblies) if (tag) tag.hidden = rest || !this.inFocus(frame);
    for (const label of this.notes || []) label.hidden = rest || !(label.side.shelf || (!label.far && this.inFocus(label.side.frame)));
  }

  /** Colour what has changed for what is lit, what is open and what is in focus, and place the rings and labels. */
  paint() {
    const colours = this.colours;
    if (!colours.plain) return;
    const tones = this.lens.tones, { crowd, sideOf, shadeOf } = this;
    const rest = Boolean(this.opened); // while a family is open, the shelves stand back
    const by = `${colours.stamp}|${this.colourBy}|${this.markName}|${this.isolate}`;
    this.tagSet(rest);
    for (const node of this.nodes.values()) {
      const lit = this.lit(node.item);
      const hot = node.item.key === this.selected || node.item.key === this.hovered || node.item === this.opened;
      const show = (!rest && lit) || hot, state = `${by}|${show}|${hot}`;
      if (node.painted !== state) {
        node.painted = state;
        // What is not shown sinks into what it stands on: the membrane's colour, or the page's. A side shown alone leaves the
        // others' bodies to sink, within a family too.
        const dim = node.area === "plate" ? colours.sunk : colours.dim, alone = hot ? null : this.isolate;
        crowd.paint(node.from, node.to, (at) => {
          const side = SIDES[sideOf[at]];
          return show && (!alone || side === alone) ? this.varied(this.colourOf(node.item, side, shadeOf[at]), at) : dim;
        });
        if (node.form) for (const mesh of node.form.meshes) mesh.material = tones.get(mesh.userData.tone)?.[show ? "lit" : "dim"] || mesh.material;
      }
    }
    this.hideNames();
    const dish = this.dish;
    if (dish) {
      // A smaller family chosen within its gathering: its members alone are lit.
      const chosen = this.selected ? this.shelves.get(this.selected) : null;
      const only = chosen && chosen.within === dish.item ? chosen : null;
      for (const entry of dish.nodes.values()) {
        const hot = entry.item.key === this.selected || entry.item.key === this.hovered;
        const show = (this.lit(entry.item) && (!only || entry.item.under === only)) || hot, state = `${by}|${show}`;
        if (entry.painted === state) continue;
        entry.painted = state;
        entry.shown = show;
        dish.crowd.paint(entry.at, entry.at + 1, (at) => (show ? this.varied(this.colourOf(entry.item, entry.item.side, entry.shade), at) : entry.zone === "plate" ? colours.sunk : colours.dim));
      }
    }
    for (const name of (!dish?.tween && dish?.names) || []) name.hidden = !name.entry.shown;
    if (dish?.machines.length) for (const made of dish.machines) made.show(made.keys.map((key) => dish.nodes.get(key).shown));
    this.place(this.ring, this.selected, this.hot?.selected);
    this.place(this.hoverRing, this.hovered && this.hovered !== this.selected ? this.hovered : null, this.hot?.hovered);
    if (this.dishLabel) {
      this.dishLabel.hidden = !dish;
      if (dish) {
        this.labelLayer.setText(this.dishLabel, `${dish.item.label} · ${plural(dish.count, "protein")}`);
        this.dishLabel.anchor.set(dish.to.x, dish.to.y + GLASS, dish.to.z + dish.reach + 2);
      }
    }
    this.written();
  }

  /** A colour a little deeper on a light page, or lighter on a dark one, body by body: a crowd of one colour is then still seen to be many. */
  varied(colour, at) {
    const more = ((at * 7919) % 101) / 101;
    return (this.scratch ||= new THREE.Color()).copy(colour).multiplyScalar(this.colours.dark ? 1 + 0.2 * more : 1 - 0.2 * more);
  }

  /**
   * A body's colour as colour is asked to carry (colourBy). The side of its membrane: the side's colour, its own whatever
   * family it stands in (a neighbour in a field or an open gathering a shade deeper). Cells' law inventory: the units' tone for
   * what makes a machine, grey for the rest. How the side is known, or a mark: a protein's own; a family's line states
   * neither, so its bodies stay grey. What makes a machine keeps the machine's form and its base, whatever colour shows.
   */
  colourOf(item, side = item.side, shade = 0) {
    const colours = this.colours;
    let set = null;
    if (this.colourBy === "law") return this.makes(item) ? colours.unit : shade ? colours.plainAlt : colours.plain;
    if (this.colourBy === "side") set = colours.side[side];
    else if (item.type === "p") set = this.colourBy === "basis" ? colours.basis[item.basis] : this.markColour(item);
    if (!set) return shade ? colours.plainAlt : colours.plain;
    return shade ? set.alt : set.base;
  }

  /** The colour of a protein by the mark colour carries: the ramp's step for an ordered mark's value, the ramp's first for any value of another. */
  markColour(item) {
    const mark = this.shelves.marks?.[this.markName];
    const value = item.marks?.[this.markName];
    if (!mark || value === undefined || value === null || value === false) return null;
    const values = Array.isArray(mark.values) ? mark.values.map(String) : [];
    if (ORDERED_MARKS.has(this.markName)) return this.colours.mark[Math.min(2, Math.max(0, values.indexOf(String(value))))];
    return this.colours.mark[0];
  }

  /** Change what colour carries ("side", "basis", "mark" with the mark's name, "law"). */
  setColourBy(mode, markName = null) {
    this.colourBy = ["side", "basis", "mark", "law"].includes(mode) ? mode : "side";
    // A mark this species does not state (a choice kept from another species) gives way to the side.
    if (this.colourBy === "mark" && !this.shelves.marks?.[markName]) this.colourBy = "side";
    this.markName = this.colourBy === "mark" ? markName : null;
    this.paint();
  }

  place(ring, key, label) {
    const node = key ? this.nodeOf(key) : null;
    // What is open is not ringed where it stood, nor is what stands within it: the open shelves say where they are.
    const item = key ? this.shelves.get(key) : null;
    const shown = Boolean(node) && !(this.dish && (item === this.dish.item || item?.within === this.dish.item));
    ring.visible = shown;
    if (label) label.hidden = !shown;
    if (!shown) return;
    ring.position.copy(node.ringAt);
    ring.scale.set(node.half.x + 0.75, node.half.z + 0.75, 1);
    ring.rotation.set(Math.PI / 2, -(node.lean || 0), 0);
    if (label) {
      this.labelLayer.setText(label, this.hotText(key) || "");
      label.anchor.copy(over(node, 0.5));
      // The name under the pointer keeps its marker clear: a name it pushes aside lets another show, and that one must
      // not come over what is pointed at (19 November 2026: the planarian's shelves, filed anew, put one there).
      if (label === this.hot?.hovered) {
        label.clear ||= { at: new THREE.Vector3(), radius: 0 };
        label.clear.at.lerpVectors(node.position, node.top, 0.5);
        label.clear.radius = node.radius;
      }
    }
  }

  /** Bring the camera to a protein that is drawn. A family is brought into view by its opening. */
  focus(key) {
    const item = this.shelves.get(key);
    const node = item?.type === "p" ? this.nodeOf(key) : null;
    if (!node || node.item !== item) return;
    const rig = this.stage.rig;
    this.fly({ target: node.position.clone(), distance: Math.min(rig.distance, this.dish ? Math.max(40, this.dish.reach * 2.2) : 90), polar: Math.min(rig.polar, 1.02), up: this.stage.camera.up.clone() }, 900);
  }

  /**
   * The view the page opens on, from the front and above, clear of the page's card and
   * notes: the whole stack; or, of several shelves where the page opens on one, the first.
   */
  home() {
    if (this.shelves.several) {
      this.focused = this.opens === "shelf" ? this.frames[0].id : undefined;
      this.paint();
    }
    this.here = null;
    return this.frame(this.focused === undefined ? "home" : "shelf");
  }

  /** The frame of the shelf in focus, or null while the whole stack is. */
  focusFrame() {
    return this.focused === undefined ? null : this.frames.find((frame) => frame.id === this.focused) || null;
  }

  /**
   * The view that shows the whole stack ("home"), the shelf in focus ("shelf"), the district one has gone down to ("district") or
   * the open family ("dish") within the part of the screen that is free. It is remembered, so that
   * the picture is framed again when the window or the panel changes while the camera still
   * stands there.
   */
  frame(of) {
    const stage = this.stage, narrow = isPhone(stage.width);
    const free = freeOf(stage, { panel: true, map: this.shelves.several });
    let view;
    if (of === "dish" && this.dish) {
      const { to, reach, high, floor } = this.dish, r = reach + 2.5;
      // As far round as a hand has turned the picture: what the camera went round for a leaning shelf is not of that.
      view = fitView(stage, [-r, r].flatMap((x) => [floor - 1, high].flatMap((y) => [-r, r].map((z) => new THREE.Vector3(x, y, z).add(to)))), { polar: narrow ? 0.62 : 0.74, azimuth: stage.rig.azimuth - this.aside, free });
      view.distance = Math.max(view.distance, 56);
    } else if (of === "district" && this.here) {
      // Low, at the height of what stands there: across it, not down on it.
      view = fitView(stage, this.here.points, { polar: narrow ? 1.0 : 1.18, lean: this.here.lean, free });
    } else if (of === "shelf" && this.focusFrame()) {
      // In the middle, and level: a shelf beside the curve's top is faced as one on it is.
      view = fitView(stage, this.focusFrame().points, { polar: narrow ? 0.75 : 0.96, lean: this.lean(this.focusFrame().origin.x), free, rows: narrow && this.shelves.several && !stage.insets?.bottom ? this.points : null });
    } else {
      of = "home";
      view = fitView(stage, this.points, { polar: narrow ? 0.7 : 0.86, free });
    }
    this.aside = of === "dish" ? 0 : view.aside;
    this.framing = { of, view, key: this.frameKey() };
    return view;
  }

  /** The camera sent to a view, its own up with it. */
  fly(view, ms) {
    const { rig, camera } = this.stage, to = view.up || UP;
    rig.flyTo(view, ms);
    this.leaning = rig.flight ? { flight: rig.flight, from: camera.up.clone(), to, elapsed: 0 } : null;
    if (this.leaning) return;
    camera.up.copy(to); // it is there at once
    rig.apply();
  }

  /** Its up is where it was going, at once: the close-up is about to take the camera (protein_stage.js), and draws this picture from where it was sent. */
  arrive() {
    if (this.leaning) this.stage.camera.up.copy(this.leaning.to);
    this.leaning = null;
  }

  /** The camera's up on its way with the camera. A view that others send it to stands upright, but for the one asked of this class (`home`). Whether it is still turning. */
  level(dt) {
    const { rig, camera } = this.stage, { flight } = rig, asked = this.framing?.view;
    if (this.lens.near?.up) return false; // the close-up has the camera
    if (flight && this.leaning?.flight !== flight) this.leaning = { flight, from: camera.up.clone(), to: (asked && this.rigAt(asked) && asked.up) || UP, elapsed: 0 };
    const { leaning } = this;
    if (leaning) {
      leaning.elapsed += dt;
      const t = Math.min(1, leaning.elapsed / leaning.flight.duration);
      camera.up.lerpVectors(leaning.from, leaning.to, ease(t)).normalize();
      if (t >= 1) this.leaning = null;
    } else if (asked?.up && !camera.up.equals(asked.up) && this.rigAt(asked)) camera.up.copy(asked.up); // sent there without a flight
    else return false;
    camera.lookAt(rig.target);
    camera.updateMatrixWorld();
    return Boolean(this.leaning);
  }

  /** What a picture was framed for: the window and what the panel covers of it. */
  frameKey() {
    const { width, height, insets } = this.stage;
    return `${width}x${height}:${insets?.right || 0}:${insets?.bottom || 0}`;
  }

  /** Whether the camera stands at a view, or is on its way there. */
  rigAt(view) {
    const rig = this.stage.rig, now = rig.flight ? rig.flight.to : rig;
    return Math.abs(now.distance - view.distance) < 1e-3 && now.target.distanceTo(view.target) < 1e-3 && Math.abs(now.polar - view.polar) < 1e-4;
  }

  applyPalette(palette) {
    const named = new THREE.Color(palette.bioProtein), generic = new THREE.Color(palette.atlasGeneric), ground = new THREE.Color(palette.bg);
    const plain = generic.clone().lerp(palette.dark ? WHITE : BLACK, palette.dark ? 0.1 : 0.06);
    this.colours = {
      plain,
      plainAlt: plain.clone().lerp(palette.dark ? WHITE : BLACK, 0.24),
      unit: named,
      dark: Boolean(palette.dark),
      stamp: (this.colours.stamp || 0) + 1, // so that what is painted is painted anew
      dim: plain.clone().lerp(ground, palette.dark ? 0.7 : 0.72),
      // On the membrane, towards the membrane's own face.
      sunk: plain.clone().lerp(new THREE.Color(palette.bioMembrane).lerp(palette.dark ? BLACK : WHITE, palette.dark ? 0.42 : 0.3), 0.8),
    };
    // The side colours and the two ramps, from the page's own tokens (src/page.css: --own-*), each with a deeper
    // form for a neighbour in an open gathering.
    const css = typeof getComputedStyle === "function" && this.stage.host ? getComputedStyle(this.stage.host) : null;
    const token = (name, fallback) => {
      const base = new THREE.Color(css?.getPropertyValue(`--${name}`).trim() || fallback);
      return { base, alt: base.clone().lerp(BLACK, 0.22) }; // made lighter, the dark theme's violet comes near the law's blue
    };
    this.colours.side = { outside: token("own-outside", "#5a2a4c"), in: token("own-in", "#6f5ae0"), inside: token("own-inside", "#e0650e") };
    this.colours.basis = { stated: token("own-basis-1", "#241133"), predicted: token("own-basis-2", "#5b327a"), "by function": token("own-basis-3", "#874db2") };
    this.colours.mark = [token("own-mark-1", "#2c1402"), token("own-mark-2", "#6b3809"), token("own-mark-3", "#9d5513")];
    this.veilMaterial.color.copy(ground);
    this.materials.unit.color.copy(named);
    this.materials.under.color.set(palette.bioMembrane).lerp(BLACK, palette.dark ? 0.86 : 0.72);
    for (const sheet of [...this.sheets, this.dish?.sheet]) sheet?.paint(new THREE.Color(palette.bioMembrane), palette.dark);
    // The inside is coloured glass like the membrane shelf, a little lighter so the plate still
    // reads as the membrane (the user, 15 November 2026). What is set apart keeps no glass.
    this.trayMaterial.color.set(palette.bioMembrane).lerp(palette.dark ? BLACK : WHITE, palette.dark ? 0.5 : 0.36);
    this.trayMaterial.opacity = palette.dark ? 0.75 : 0.7;
    this.lineMaterial.color.set(palette.edge);
    this.dashes.color.set(palette.ghost);
    this.ring.material.color.set(palette.fg);
    this.hoverRing.material.color.set(palette.fg);
    this.paint();
  }

  /** How much is drawn: for the page's own account of its cost. */
  drawn() {
    const { faces, draws, bodies } = this.crowd.cost;
    return { markers: this.nodes.size, bodies, faces, draws, forms: this.forms.length, open: this.dish ? { members: this.dish.count, forms: this.dish.machines.reduce((sum, made) => sum + made.count, 0), ...this.dish.crowd.cost } : null };
  }

  /** Out of the picture: the card gives back what it held of it. Shown again, it is sent anew. */
  release() {
    this.leaning = null;
    this.stage.camera.up.copy(UP);
    this.group.traverse((object) => {
      object.geometry?.dispose();
      if (object.isInstancedMesh) object.dispose();
    });
  }

  dispose() {
    this.disposed = true;
    for (const dish of [this.dish, this.leaving]) if (dish) this.drop(dish);
    this.crowd.dispose();
    this.group.traverse((object) => object.isInstancedMesh && object.dispose());
    disposeTree(this.group);
    for (const proto of this.protos.values()) disposeTree(proto.group);
    for (const material of [this.lineMaterial, this.dashes, this.trayMaterial, this.veilMaterial, ...Object.values(this.materials)]) material.dispose();
  }
}
