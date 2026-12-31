// Where a loose thing of the drawn cell may be (cell_walk.js moves it, cell_living.js draws it): the rooms its walls leave. They are read from what the cell's builder
// placed: the layout's own test of what is inside the cell, the nucleus, a plant's vacuole and the cut (cell_layout.js), the mitochondria (parts/mitochondria.js), and the sheets of the
// ER and the cisternae of the Golgi (cell_structures.js), which are thin, so of them it is asked whether a step leads through. All in the cell's own frame.
//
// A room is named by a number, and what begins in one stays in it: a protein in a mitochondrion too. Where the picture draws only a part of a crowd (a layer near the cut, a stretch of a
// cleft), that part's edge is open: one that leaves it is replaced by one that comes in. For things all alike, spread evenly on both sides, that is the same as one that turns
// back there, and so it is done. Which edges are open is the picture's choice; the walls are not.

import * as THREE from "../three.js";
import { CUT, SPOT } from "./cell_layout.js";
import { mirrored } from "./cell_walk.js";
import { radial } from "./parts/geometry.js";

/** How wide the boxes are in which it is kept what stands anywhere near, and half the way across one. What a box says (`boxes`): that it was looked at, and what is to be asked there; none of these: it is open. */
const BOX = 0.3, NEAR = (BOX * Math.sqrt(3)) / 2;
/** From so far off it is asked whether a step leads through a sheet: four times the longest steps there are, fuel's to scale. */
const BESIDE = 4 * NEAR;
/** Through so much of the cytoplasm's gel a thing is hardly seen. Lipid heads and what stands between them edge the cut in the schematic picture: so far in from the cell's side, so far out, and so far below the cut and above it. */
const GEL = 3, EDGE = { inner: 0.53, outer: -0.35, below: 0.14, above: 0.26 };
const LOOKED = 1, WALL = 2, NUCLEUS = 4, BODY = 8, SHEET = 16;
/** How far apart the points are at which the distance from a side is worked out beforehand, for the flat-sided cells. */
const GRID = 0.08;

/** A distance in the plane of the cut, worked out at the points of a grid and read between them: a hundredth of the time, and a few thousandths of a unit off at the worst. */
function charted(of, wide) {
  const count = Math.ceil((2 * wide) / GRID) + 2, chart = new Float32Array(count * count).fill(NaN);
  const point = (i, k) => { const n = k * count + i; return Number.isNaN(chart[n]) ? (chart[n] = of(i * GRID - wide, k * GRID - wide)) : chart[n]; };
  return (x, z) => {
    const a = (x + wide) / GRID, b = (z + wide) / GRID, i = Math.floor(a), k = Math.floor(b), s = a - i, t = b - k;
    if (!(i >= 0 && k >= 0 && i < count - 1 && k < count - 1)) return of(x, z);
    return (point(i, k) * (1 - s) + point(i + 1, k) * s) * (1 - t) + (point(i, k + 1) * (1 - s) + point(i + 1, k + 1) * s) * t;
  };
}

/** How wide the squares are of which it is kept what is the same all over them, and what it is: not the same, so that it is asked at each place; nothing loose can be there; a gap; a cleft. */
const SQUARE = 0.04, ASK = 1, NONE = 2, GAP = 3, CLEFT = 4;
/** What `of` says of the square round each place, asked once: `of(x, z, half)` is given its middle and half the way across it. */
function squared(of, wide) {
  const count = Math.ceil((2 * wide) / SQUARE), known = new Uint8Array(count * count), half = SQUARE * Math.SQRT1_2;
  return (x, z) => {
    const i = Math.floor((x + wide) / SQUARE), k = Math.floor((z + wide) / SQUARE), n = k * count + i;
    if (!(i >= 0 && k >= 0 && i < count && k < count)) return ASK;
    return known[n] || (known[n] = of((i + 0.5) * SQUARE - wide, (k + 0.5) * SQUARE - wide, half));
  };
}
// The rooms' numbers: the cytoplasm; the room above a plant's cut vacuole, where the picture draws some of what lies beside it; and from WITHIN on what is in each organelle.
const CYTOPLASM = 1, OVER = 2, WITHIN = 3;

/** A capsule, or one bent aside toward its ends, as the mitochondria are: its middle, its long way (y of its own frame), half its straight length, its radius, all as drawn. */
class Capsule {
  constructor({ position, turn, scale = 1, half, radius, bend = 0 }) {
    const m = new THREE.Matrix4().makeRotationFromQuaternion(turn.clone().invert()).elements;
    Object.assign(this, { at: position, rows: [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]], scale, half, radius, bend, reach: (half + radius + Math.abs(bend)) * scale });
  }

  /** How far outside its skin a place is, or, below nothing, how far within. */
  off(x, y, z) {
    const { at, rows: r, scale, half, radius, bend } = this, a = (x - at.x) / scale, b = (y - at.y) / scale, c = (z - at.z) / scale;
    const Y = r[3] * a + r[4] * b + r[5] * c, X = r[0] * a + r[1] * b + r[2] * c - bend * (Y / (half + radius)) ** 2, Z = r[6] * a + r[7] * b + r[8] * c, over = Math.max(0, Math.abs(Y) - half);
    return (Math.sqrt(X * X + over * over + Z * Z) - radius) * scale;
  }
}

/** The cytoplasm of one size of the cell, with what stands in it. */
export class Cytoplasm {
  constructor({ layout, mitochondria = null, arcs = [] }) {
    const { inside, vacuole, parts, NUCLEUS, style, frame } = layout, wide = frame.equator.widest, { top, base, bevel, round } = frame, side = round ? null : charted((x, z) => frame.equator.depth(x, z), wide + BOX);
    Object.assign(this, { inside, vacuole, frame, edged: Boolean(style.beads), nucleus: parts.nucleus ? NUCLEUS : null, radius: style.nucleusRadius, arcs });
    // Beside a vacuole there is little room: a wall is kept off by no more than a part of it.
    this.thin = vacuole ? vacuole.inset : Infinity;
    const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), flat = new THREE.Quaternion().setFromUnitVectors(Y, X);
    this.bodies = [
      ...(mitochondria?.lying ?? []).map(({ at, turn }) => new Capsule({ position: at, turn: new THREE.Quaternion().setFromAxisAngle(Y, turn).multiply(flat), half: 1, radius: 0.95 })),
      ...(mitochondria?.deep ?? []).map(({ position, direction }) => new Capsule({ position, turn: new THREE.Quaternion().setFromUnitVectors(Y, direction.clone().normalize()), half: 0.9, radius: 0.8 })),
      ...(mitochondria?.placed ?? []).map(({ position, turn, scale, shape }) => new Capsule({ position, turn, scale, half: shape.length / 2, radius: shape.radius, bend: shape.bend })),
    ];
    this.low = [-wide - BOX, frame.base - BOX, -wide - BOX];
    this.size = [2 * wide + 2 * BOX, CUT + 1.5 - frame.base + 2 * BOX, 2 * wide + 2 * BOX].map((long) => Math.ceil(long / BOX));
    this.boxes = new Uint8Array(this.size[0] * this.size[1] * this.size[2]);
    this.asked = 0; // what the box of the place asked for last says
    /** How far inside the cell a place is: the frame's own answer (shapes.js, `cellFrame`), with the way to a flat-sided cell's sides read from the chart. */
    this.deep = round ? (x, y, z) => inside(this.probe.set(x, y, z)) : (x, y, z) => {
      const from = side(x, z), floor = y - base, roof = top - y, low = from < bevel && floor < bevel ? bevel - Math.hypot(bevel - from, bevel - floor) : Math.min(from, floor), high = from < bevel && roof < bevel ? bevel - Math.hypot(bevel - from, bevel - roof) : Math.min(from, roof);
      return Math.min(low, high);
    };
    this.held = new Map(); // of a box: which bodies are near it
    this.probe = new THREE.Vector3();
  }

  box(x, y, z) {
    const { low, size } = this, i = Math.floor((x - low[0]) / BOX), j = Math.floor((y - low[1]) / BOX), k = Math.floor((z - low[2]) / BOX);
    return i < 0 || j < 0 || k < 0 || i >= size[0] || j >= size[1] || k >= size[2] ? -1 : (k * size[1] + j) * size[0] + i;
  }

  /** Which boxes the organelles touch, in pieces. */
  *making() {
    const { low, size } = this;
    for (const [n, body] of this.bodies.entries()) {
      const { at, reach } = body, from = ["x", "y", "z"].map((axis, d) => Math.max(0, Math.floor((at[axis] - reach - NEAR - low[d]) / BOX))), to = ["x", "y", "z"].map((axis, d) => Math.min(size[d] - 1, Math.floor((at[axis] + reach + NEAR - low[d]) / BOX)));
      for (let k = from[2]; k <= to[2]; k++) for (let j = from[1]; j <= to[1]; j++) for (let i = from[0]; i <= to[0]; i++) {
        if (body.off(low[0] + (i + 0.5) * BOX, low[1] + (j + 0.5) * BOX, low[2] + (k + 0.5) * BOX) > NEAR + 0.02) continue;
        const box = (k * size[1] + j) * size[0] + i, list = this.held.get(box);
        this.boxes[box] |= BODY;
        if (list) list.push(n);
        else this.held.set(box, [n]);
      }
      yield;
    }
  }

  /** What stands in a box or near it, beside the bodies, which have said so. */
  look(box) {
    const { low, size, nucleus, arcs } = this, [w, h] = size, x = low[0] + ((box % w) + 0.5) * BOX, y = low[1] + ((Math.floor(box / w) % h) + 0.5) * BOX, z = low[2] + (Math.floor(box / (w * h)) + 0.5) * BOX;
    const wall = this.vacuole || this.deep(x, y, z) < 0.55 + NEAR, core = nucleus && Math.hypot(x - nucleus.x, y - nucleus.y, z - nucleus.z) < this.radius + 0.25 + NEAR;
    const sheet = arcs.some(({ x: cx, z: cz, radius, low: from, high }) => y > from - BESIDE && y < high + BESIDE && Math.abs(Math.hypot(x - cx, z - cz) - radius) < BESIDE);
    return (this.boxes[box] |= LOOKED | (wall ? WALL : 0) | (core ? NUCLEUS : 0) | (sheet ? SHEET : 0));
  }

  /**
   * The cytoplasm as a room for things `clear` in radius, between two heights. `layers`: heights at which the room is parted (open edges). `stay`: { at, within, one(k) }, for things that
   * keep to a part of it, near their name.
   */
  room({ clear = 0.02, low = -Infinity, high = CUT + 0.2, stay = null } = {}) {
    const { probe, nucleus, vacuole, bodies, held } = this, off = Math.min(clear, 0.3 * this.thin, 0.5), kept = (nucleus ? this.radius + Math.min(off, 0.2) : 0) ** 2;
    const at = (x, y, z, k) => {
      if (y > high || y < low) return 0;
      if (stay && stay.one(k) && (x - stay.at.x) ** 2 + (y - stay.at.y) ** 2 + (z - stay.at.z) ** 2 > stay.within ** 2) return 0;
      const box = this.box(x, y, z);
      if (box < 0) return 0;
      let says = this.boxes[box];
      if (!(says & LOOKED)) says = this.look(box);
      this.asked = says;
      if (says === LOOKED) return CYTOPLASM;
      if (says & WALL && this.deep(x, y, z) < off) return 0;
      if (vacuole && vacuole.holds(probe.set(x, y, z))) return y > CUT ? OVER : 0;
      if (says & NUCLEUS && (x - nucleus.x) ** 2 + (y - nucleus.y) ** 2 + (z - nucleus.z) ** 2 < kept) return 0;
      if (says & BODY) for (const n of held.get(box)) if (bodies[n].off(x, y, z) < 0) return WITHIN + n;
      return CYTOPLASM;
    };
    return { at, crosses: this.arcs.length ? (x, y, z, x2, y2, z2) => this.crosses(x, y, z, x2, y2, z2) : null };
  }

  /**
   * Whether something of the cell stands between a place and the eye, so that the picture itself hides what is there or nearly: from what is outside, the cell; from what is within, the nucleus, a mitochondrion,
   * a sheet, or much of the gel (`gel`: how much of it is much); from both the beads along the cut. The cell's side is clear, and over the cut there is nothing.
   */
  hides([x, y, z], [ex, ey, ez], gel = GEL) {
    const { nucleus, bodies, held, edged, frame } = this, far = Math.hypot(ex - x, ey - y, ez - z), step = Math.min(0.2, far / 3), [a, b, c] = [ex - x, ey - y, ez - z].map((way) => (way / far) * step);
    const within = this.deep(x, y, z) > 0, top = edged ? CUT + EDGE.above : CUT, wide = frame.equator.widest + 1, room = (this.clear ??= this.room({ clear: 0, high: Infinity }).at), own = within ? room(x, y, z, -1) : 0;
    for (let n = 1; n * step < far; n++) {
      const [X, Y, Z] = [x + n * a, y + n * b, z + n * c];
      if ((Y > top && b >= 0) || (X * X + Z * Z > wide * wide && X * a + Z * c > 0)) return false;
      const deep = this.deep(X, Y, Z);
      if (edged && Y > CUT - EDGE.below && Y < top && deep > EDGE.outer && deep < EDGE.inner) return true;
      if (Y > CUT) continue;
      if (!(deep > 0)) {
        if (within) return false;
        continue;
      }
      if (!within || n * step > gel) return true;
      if (nucleus && (X - nucleus.x) ** 2 + (Y - nucleus.y) ** 2 + (Z - nucleus.z) ** 2 < this.radius ** 2) return true;
      const says = room(X, Y, Z, -1);
      if ((says >= WITHIN && says !== own) || this.crosses(X - a, Y - b, Z - c, X, Y, Z)) return true;
    }
    return false;
  }

  /** Whether the way to the place that was asked for last leads through a sheet of the ER or a cisterna: only where one is near that place, for no step is as long as that. */
  crosses(x, y, z, x2, y2, z2) {
    if (!(this.asked & SHEET)) return false;
    for (const { x: cx, z: cz, radius, from, span, low, high } of this.arcs) {
      if ((y < low && y2 < low) || (y > high && y2 > high)) continue;
      const r = Math.hypot(x - cx, z - cz) - radius, r2 = Math.hypot(x2 - cx, z2 - cz) - radius;
      if (r * r2 >= 0) continue;
      const t = r / (r - r2), high2 = y + t * (y2 - y);
      if (high2 < low || high2 > high) continue;
      const turn = Math.atan2(z + t * (z2 - z) - cz, x + t * (x2 - x) - cx) - from;
      if (turn - Math.floor(turn / (2 * Math.PI)) * 2 * Math.PI < span) return true;
    }
    return false;
  }
}

/** The sheets as `Cytoplasm` asks for them: of an arc round `centre`, its radius, from which angle to which, and between which heights. */
export const arcOf = (centre, radius, from, to, middle, height) => ({ x: centre.x, z: centre.z, radius, from: Math.min(from, to), span: Math.abs(to - from), low: middle - height / 2, high: middle + height / 2 });

/** Depths at which the crowd of ions in the gaps between cells is parted, to scale: more of them are drawn near the cut, where they are seen, and a layer keeps its share. */
const LAYERS = [0.4, 1.2, 2.8, 5.5];
/** In the schematic picture, how far under the cut the clefts are drawn. There the gaps at the corners are parted: above it clefts and gaps are one room all round the cell; what is drawn deeper in the gaps keeps its share. */
const RIM = 1.06;
/** How far out of the membrane an ion passes what stands in the cut edge there, a channel or a pump (0.4 out at the most), and half the stretch in which it is kept so far out. */
const ASIDE = 0.5, STAND = 0.34;

/**
 * The space between the cell and its neighbours, for ions `clear` in radius: the gaps where three cells meet, and in the schematic picture the clefts too, all along the cell's edge. What stands in
 * that edge is passed on its outside. Only the wound, the junction, which fills the cleft, and the stretch that the close-up of the membrane shows are kept clear.
 */
export function gapsRoom({ layout, clear }) {
  const { outline, pack, cells, style, real, BASE, taken } = layout, wide = real ? 0.7 : 1.3, corners = pack.turns.map((_, k) => pack.corner(k)), at = corners.map((angle) => radial(angle).multiplyScalar(pack.radius));
  // The builder's own ions begin clear of all of these (parts/extracellular.js), by a little more: a place out from a corner is told here by its angle alone.
  const along = (angle, stretch) => [outline.reach(angle), stretch], shut = ([angle]) => angle === SPOT.wound || angle === SPOT.junction;
  const shown = real ? [] : [...taken.filter(shut).map(([angle, stretch]) => along(angle, stretch - 0.4)), along(SPOT.channels[1], 3)], beside = real ? [] : [...taken.filter((one) => !shut(one)).map(([angle]) => angle), ...SPOT.charges].map((angle) => along(angle, STAND));
  // How far out of the cells a place is, and how far along the cell's own outline: read from charts, for it is asked at every step.
  const free = charted((x, z) => Math.min(...cells.map((one) => -outline.depth(x - one.x, z - one.z))), pack.radius + wide + 0.2), own = charted((x, z) => -outline.depth(x, z), pack.radius + wide + 0.2);
  const top = CUT + 0.1001, rim = CUT - RIM, on = (places, s) => places.some(([place, stretch]) => outline.apart(s, place) < stretch), asked = (x, y, z) => {
    if (y > top || y < BASE + 0.4) return 0;
    let corner = -1;
    for (let k = 0; k < at.length; k++) if ((x - at[k].x) ** 2 + (z - at[k].z) ** 2 < (wide + 0.001) ** 2) corner = k;
    if (corner < 0 && real) return 0; // to scale the clefts are walked by themselves (`cleft`)
    if (free(x, z) < clear) return 0;
    if (real) return 1 + LAYERS.filter((depth) => top - y > depth).length;
    if (corner >= 0 && !(y > CUT - 2.4 && Math.abs(corners[corner] - SPOT.wound) < 0.01)) return y < rim ? 1 : 2; // what leaves the wound is drawn there
    const out = own(x, z);
    if (y < rim || out > style.neighbourGap) return 0;
    const s = outline.reach(Math.atan2(z, x));
    return on(shown, s) || (out < ASIDE && on(beside, s)) ? 0 : 2;
  };
  // Most places are far enough from every edge that what holds in the middle of their square holds all over it: that is looked up, and nothing comes out otherwise than asked.
  const square = squared((x, z, half) => {
    const from = free(x, z) - clear, off = Math.SQRT2 * half + 1e-6; // a distance read from a chart changes by no more than that within the square
    if (from < -off) return NONE;
    if (from < off) return ASK;
    const away = at.map((corner) => Math.hypot(x - corner.x, z - corner.z) - wide - 0.001), corner = away.findLastIndex((one) => one < 0);
    if (away.some((one) => Math.abs(one) < off)) return ASK;
    if (corner >= 0) return !real && Math.abs(corners[corner] - SPOT.wound) < 0.01 ? ASK : GAP;
    const out = own(x, z), beyond = out - style.neighbourGap;
    if (real || beyond > off) return NONE;
    const s = outline.reach(Math.atan2(z, x)), edge = ([place, stretch]) => Math.abs(outline.apart(s, place) - stretch) < 2 * off, past = on(beside, s);
    if (beyond > -off || shown.some(edge) || beside.some(edge) || (past && Math.abs(out - ASIDE) < off)) return ASK;
    return on(shown, s) || (past && out < ASIDE) ? NONE : CLEFT;
  }, pack.radius + wide + 0.2);
  const room = (x, y, z) => {
    if (y > top || y < BASE + 0.4) return 0;
    const says = square(x, z);
    if (says === ASK) return asked(x, y, z);
    if (says === CLEFT) return y < rim ? 0 : 2;
    if (says === NONE) return 0;
    if (!real) return y < rim ? 1 : 2;
    let layer = 1;
    for (const depth of LAYERS) if (top - y > depth) layer++;
    return layer;
  };
  return { at: room, asked, corners: at, wide };
}

/**
 * The same space for one ion that somebody follows (cell_walk.js, `Alone`): all gaps and clefts between the cells as one room, at any depth, to either size. It has only walls: the cells, the cut above, the
 * floor, and in the schematic picture what fills the cleft or stands in the cut edge. No layer, rim or stretch that is kept clear for the picture's sake. Every wall is asked for itself, not read from a chart, and
 * turns back what comes to it as a mirror does: to scale a cleft is but three of its steps wide. Past the neighbours the picture ends, and its way with it.
 */
export function betweenCells({ layout, clear }) {
  const { outline, pack, cells, style, real, BASE, taken } = layout, top = CUT + 0.1, floor = BASE + 0.4, end = 2 * pack.radius, H = 1e-4;
  const round = Array.from({ length: 360 }, (_, k) => outline.at((k * outline.length) / 360)), far = (Math.max(...round.map(({ x, z }) => Math.hypot(x, z))) + clear) ** 2;
  const along = (angle, stretch) => [outline.reach(angle), stretch], on = (places, s) => places.some(([place, stretch]) => outline.apart(s, place) < stretch);
  const filled = real ? [] : taken.filter(([angle]) => angle === SPOT.junction).map(([angle, stretch]) => along(angle, stretch - 0.4)), beside = real ? [] : [...taken.map(([angle]) => angle).filter((angle) => angle !== SPOT.wound && angle !== SPOT.junction), ...SPOT.charges].map((angle) => along(angle, STAND));
  /** Which cell a place is in, or too near to, if in any. */
  const inside = (x, z) => cells.find((one) => (x - one.x) ** 2 + (z - one.z) ** 2 < far && outline.depth(x - one.x, z - one.z) > -clear);
  const stood = (x, y, z) => {
    if (real || x * x + z * z > (Math.sqrt(far) + style.neighbourGap) ** 2) return false;
    const out = -outline.depth(x, z), s = outline.reach(Math.atan2(z, x));
    return (out < style.neighbourGap && on(filled, s)) || (y > CUT - RIM && out < ASIDE && on(beside, s));
  };
  return {
    at: (x, y, z) => (y > top || y < floor || inside(x, z) || stood(x, y, z) ? 0 : 1),
    left: ([x, , z]) => x * x + z * z > end * end,
    mirror: (at, to) => {
      to[1] = mirrored(to[1], floor, top);
      for (let n = 0; n < 4; n++) {
        const cell = inside(to[0], to[2]);
        if (!cell) return !stood(...to);
        const x = to[0] - cell.x, z = to[2] - cell.z, off = 2 * (outline.depth(x, z) + clear), a = outline.depth(x + H, z) - outline.depth(x - H, z), b = outline.depth(x, z + H) - outline.depth(x, z - H), way = Math.hypot(a, b) || 1;
        to[0] -= (off * a) / way;
        to[2] -= (off * b) / way;
      }
      return false;
    },
  };
}

/** To scale, the cleft along the cell's cut edge, 40 nm wide: its places by how far along the outline they are, their height and how far out. `place(s, y, out, into, i)` writes one in the cell's frame. */
export function cleft({ layout, clear }) {
  const { outline, style } = layout, STEP = 0.02, count = Math.ceil(outline.length / STEP), step = outline.length / count, table = new Float32Array(4 * (count + 1));
  for (let k = 0; k <= count; k++) {
    const { x, z, facing } = outline.at(k * step);
    table.set([x, z, Math.cos(facing), Math.sin(facing)], 4 * k);
  }
  return {
    spans: [[CUT - 0.3, CUT + 0.05], [clear, style.neighbourGap - clear]],
    of: ({ x, y, z }) => { const s = outline.reach(Math.atan2(z, x)); return [s, y, -outline.depth(x, z)]; },
    holds: ([, y, out]) => y > CUT - 0.3 && y < CUT + 0.05 && out >= clear && out <= style.neighbourGap - clear,
    place: (s, y, out, into, i) => {
      const along = (((s / step) % count) + count) % count, k = Math.floor(along), t = along - k, a = 4 * k, b = a + 4, mix = (n) => table[a + n] + t * (table[b + n] - table[a + n]);
      into[i] = mix(0) + out * mix(2);
      into[i + 1] = y;
      into[i + 2] = mix(1) + out * mix(3);
    },
  };
}
