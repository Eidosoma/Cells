// The forms the spatial replay's view draws its shapes with (src/lenses/spatial_scene.js), made once and placed again
// at every time (docs/spatial_replay_v2/SPECIFICATION.md, sections 8.1, 8.2 and 13.3).
//
//   - Unit forms for instancing, each at three levels of tessellation (LEVELS), so that what is small on the screen is
//     cheap and what is large is round: a sphere; a hemisphere and an open cylinder whose rims meet vertex on vertex and
//     normal on normal, so that a capsule made of the three is one smooth form with no seam; and a heading's head, a
//     cone of revolution with a flat back. Every form is the same all the way round its own +y axis, and none has a
//     mark that could seem to show a turn about it. The declared forms of shape_forms@1 (docs/spatial_replay_v2/
//     SHAPES.md) are drawn with more: a drum (a cylinder closed by flat discs) and a cone, each of length 1 along +y;
//     a box of sides 1; the sphere again, sized along its three axes, for an ellipsoid; and two whose form is not one
//     form sized, named with their proportions: a ring ("ring/<tube's radius over the ring's>"), a torus about +y, and
//     a helix ("helix/<hand>/<pitch>/<length>/<tube's radius>", each over its radius), a round tube about its centreline,
//     with round ends. A name is made once for each distinct set of proportions, at each level, and shared. And the
//     mark of a junction's way, a flat dart in two plates, which is no form of revolution (`dart`).
//   - A swept tube (TubeSweep): one continuous surface through a curve's recorded points, rebuilt at each time into
//     buffers made once. Between two neighbouring points it is a straight piece of tube; at a point it is turned about
//     the point itself, so that the joint is round and the centreline still passes through the point; each run of
//     points that are there ends in a round cap. Nothing is drawn to a point that is missing, and no spline is laid
//     through the points: the centreline drawn is the recorded polyline.
//   - A body of revolution (`sweptOutline`, `revolvedForm`): what a round piece fills as it turns about an axis, made
//     once for a shape on a frame a recorded angle turns (section 13.4). Each round piece of a shape (a sphere, a
//     capsule, an arrow) is swept on its own, so that what is filled is exactly what the piece passes through.
//
// Nothing here reads a run: `toPicture` reads a frame's place as the reader gives it.

import * as T from "../three.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

/** A point of a frame (x, y, z in the frame) in the picture, about `origin` and at `scale`, written into `out`. */
export function toPicture(frame, x, y, z, origin, scale, out) {
  const q = frame.orientation, p = frame.position;
  const tx = 2 * (q[1] * z - q[2] * y), ty = 2 * (q[2] * x - q[0] * z), tz = 2 * (q[0] * y - q[1] * x);
  const wx = x + q[3] * tx + (q[1] * tz - q[2] * ty) + p[0], wy = y + q[3] * ty + (q[2] * tx - q[0] * tz) + p[1], wz = z + q[3] * tz + (q[0] * ty - q[1] * tx) + p[2];
  return out.set((wx - origin[0]) * scale, (wy - origin[1]) * scale, (wz - origin[2]) * scale);
}

/** The tessellations of a unit form: segments round its axis, and rings from pole to pole (for a sphere). */
export const LEVELS = [
  { id: "low", round: 12, rings: 8 },
  { id: "middle", round: 28, rings: 16 },
  { id: "high", round: 64, rings: 36 },
];

/** The level that fits a form whose radius covers this many pixels of the screen. */
export function levelFor(pixels) {
  return pixels < 7 ? 0 : pixels < 40 ? 1 : 2;
}

/** A heading's head, in the glyph's radii: its back at 1.2 below the end of the glyph's length, as wide as NOSE, its tip NOSE beyond. */
export const NOSE = 1.6;
export const HEAD_BACK = 1.2;

// Three.js's sphere puts its u-th vertex at the angle u - pi/2 of its cylinder's: started a quarter turn on, the two
// meet vertex on vertex at a rim.
const MEET = Math.PI / 2;

/** A cone of revolution about +y from a disc of radius `base` at `low` to its tip at `high`: its side and its base, two pieces, so that the rim stays a crease. */
function coneOf(base, low, high, round) {
  const side = new T.LatheGeometry([new T.Vector2(base, low), new T.Vector2(0, high)], round);
  const back = new T.CircleGeometry(base, round);
  back.rotateX(Math.PI / 2);
  back.translate(0, low, 0);
  side.deleteAttribute("uv");
  back.deleteAttribute("uv");
  const geometry = mergeGeometries([side.toNonIndexed(), back.toNonIndexed()]);
  side.dispose();
  back.dispose();
  return geometry;
}

/** A dart's outline in its plane, counter-clockwise from its tip: its tip, its back's two corners and the notch between them. */
const DART = Object.freeze([[0, 0.5], [-0.5, -0.5], [0, -0.2], [0.5, -0.5]]);

/**
 * The mark of a junction's way (src/lenses/spatial_junctions.js): a dart, a flat arrowhead notched at its back, its tip
 * at y = 0.5, its back's corners at (-0.5, -0.5) and (0.5, -0.5), its notch at (0, -0.2). Two flat plates of it and
 * nothing between them: one at z = 0.5 facing +z, one at z = -0.5 facing -z, so that sized along z to what it lies on
 * (a band, a rod) it lies on its top and under its bottom, and is seen from either side of the sheet.
 */
function dartOf() {
  const position = [], normal = [], [tip, left, notch, right] = DART;
  for (const side of [1, -1]) {
    // Each plate's two triangles turn counter-clockwise about its own normal.
    const triangles = side > 0 ? [[tip, left, notch], [tip, notch, right]] : [[tip, notch, left], [tip, right, notch]];
    for (const corner of triangles.flat()) {
      position.push(corner[0], corner[1], side / 2);
      normal.push(0, 0, side);
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(position, 3));
  geometry.setAttribute("normal", new T.Float32BufferAttribute(normal, 3));
  return geometry;
}

/**
 * A helix's tube about +y, its radius 1: from y = -length / 2 to length / 2, starting from +x at its low end, `pitch`
 * along the axis for each turn, the tube `tube` round, with a round cap at each end. A right hand turns as a right-handed
 * screw going along +y: from +x towards y x x = -z; a left hand the other way. Its centreline at a turn t (in radians
 * from its low end) is (cos t, pitch t / 2 pi - length / 2, -s sin t), s = 1 for a right hand and -1 for a left. Each
 * ring of the tube stands across the centreline in the frame of its normal (towards the axis) and binormal, the same at
 * every place along a helix, so that the tube neither twists nor pinches.
 */
function helixOf(hand, pitch, length, tube, { round }) {
  const s = hand === "left" ? -1 : 1;
  const around = Math.max(6, round >> 1), turns = length / pitch, steps = Math.max(8, Math.ceil(turns * round)), angle = 2 * Math.PI * turns;
  const rise = pitch / (2 * Math.PI), k = Math.hypot(1, rise), caps = 4;
  const rows = steps + 1 + 2 * caps, position = new Float32Array(rows * around * 3), normal = new Float32Array(rows * around * 3);
  let row = 0;
  // One ring: about the centreline's point at the turn t, its radius `r` across it and `lean` along it (a cap's).
  const ring = (t, r, lean) => {
    const c = Math.cos(t), n = Math.sin(t);
    const T0 = -n / k, T1 = rise / k, T2 = (-s * c) / k; // the tangent
    const N0 = -c, N1 = 0, N2 = s * n; // the normal, towards the axis
    const B0 = T1 * N2 - T2 * N1, B1 = T2 * N0 - T0 * N2, B2 = T0 * N1 - T1 * N0; // the binormal, T x N: (N, B, T) right-handed
    const x = c, y = rise * t - length / 2, z = -s * n, across = Math.sqrt(Math.max(0, 1 - lean * lean));
    for (let j = 0; j < around; j += 1) {
      const phi = (2 * Math.PI * j) / around, cp = Math.cos(phi), sp = Math.sin(phi), at = (row * around + j) * 3;
      const nx = across * (cp * N0 + sp * B0) + lean * T0, ny = across * (cp * N1 + sp * B1) + lean * T1, nz = across * (cp * N2 + sp * B2) + lean * T2;
      normal[at] = nx;
      normal[at + 1] = ny;
      normal[at + 2] = nz;
      position[at] = x + r * nx;
      position[at + 1] = y + r * ny;
      position[at + 2] = z + r * nz;
    }
    row += 1;
  };
  // From the pole of its low cap to its rim, along the tube, and from its high cap's rim to its pole: every ring after
  // the one before along the tangent, so that the faces between them face outward.
  for (let q = caps; q >= 1; q -= 1) ring(0, tube, -Math.sin((Math.PI / 2) * (q / caps)));
  for (let i = 0; i <= steps; i += 1) ring((angle * i) / steps, tube, 0);
  for (let q = 1; q <= caps; q += 1) ring(angle, tube, Math.sin((Math.PI / 2) * (q / caps)));
  const index = [];
  for (let r = 0; r + 1 < rows; r += 1) {
    for (let j = 0; j < around; j += 1) {
      const a = r * around + j, b = r * around + ((j + 1) % around), c = (r + 1) * around + j, e = (r + 1) * around + ((j + 1) % around);
      index.push(a, b, c, b, e, c);
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.BufferAttribute(position, 3));
  geometry.setAttribute("normal", new T.BufferAttribute(normal, 3));
  geometry.setIndex(rows * around > 65535 ? new T.Uint32BufferAttribute(index, 1) : new T.Uint16BufferAttribute(index, 1));
  return geometry;
}

/**
 * The unit forms by name, each a function of its level's tessellation and the numbers its name carries after "/". The
 * ring's tube goes round it about twice as finely as a sphere's segments, its tube as finely as a sphere's rings.
 */
const UNITS = {
  sphere: ({ round, rings }) => new T.SphereGeometry(1, round, rings, MEET),
  // The half with y >= 0, its rim at y = 0.
  hemisphere: ({ round, rings }) => new T.SphereGeometry(1, round, Math.max(3, rings >> 1), MEET, Math.PI * 2, 0, Math.PI / 2),
  // Open, y from -0.5 to 0.5.
  cylinder: ({ round }) => new T.CylinderGeometry(1, 1, 1, round, 1, true),
  // A heading's head: the cone's side from its back rim to its tip, and its back, a disc facing -y.
  head: ({ round }) => coneOf(NOSE, -HEAD_BACK, NOSE, round),
  // Closed by a flat disc at each end, its rims creases: y from -0.5 to 0.5.
  drum: ({ round }) => new T.CylinderGeometry(1, 1, 1, round, 1, false),
  // Its base at y = -0.5, its tip at 0.5.
  cone: ({ round }) => coneOf(1, -0.5, 0.5, round),
  box: () => new T.BoxGeometry(1, 1, 1),
  // A junction's mark of its way: two flat plates, at z = 0.5 and -0.5, the same at every level.
  dart: () => dartOf(),
  ring: ({ round, rings }, tube) => new T.TorusGeometry(1, Number(tube), Math.max(8, rings), round * 2).rotateX(Math.PI / 2),
  helix: (level, hand, pitch, length, tube) => helixOf(hand, Number(pitch), Number(length), Number(tube), level),
};

/**
 * A unit form at a level, by its name: "sphere", "hemisphere", "cylinder", "head", "drum", "cone", "box", "dart",
 * "ring/<tube>" or "helix/<hand>/<pitch>/<length>/<tube>" (UNITS).
 */
export function unitForm(name, level) {
  const [kind, ...numbers] = name.split("/");
  if (!Object.hasOwn(UNITS, kind)) throw new Error(`no unit form ${name}`);
  const geometry = UNITS[kind](LEVELS[level], ...numbers);
  if (geometry.attributes.uv) geometry.deleteAttribute("uv");
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * A unit form's triangles, at its finest level, placed by `place(x, y, z, out)` into a shape's frame: nine numbers for
 * each, its corners in order, its outward side the one they turn counter-clockwise about. For what a convex form fills
 * as it turns (hullOutline). Made anew at each call: it is called once, when a swept form is first made.
 */
export function unitTriangles(name, place) {
  const geometry = unitForm(name, LEVELS.length - 1), p = geometry.attributes.position, index = geometry.index;
  const count = index ? index.count : p.count, out = new Float64Array(count * 3), at = [0, 0, 0];
  for (let k = 0; k < count; k += 1) {
    const v = index ? index.getX(k) : k;
    place(p.getX(v), p.getY(v), p.getZ(v), at);
    out.set(at, k * 3);
  }
  geometry.dispose();
  return out;
}

const CAP = 5; // rings of a round cap, from its rim to its pole
const JOINT = 8; // most rings a joint is turned through
const STEP = Math.PI / 10; // a joint has a ring for each eighteenth of a half turn it bends through, up to JOINT

/**
 * One swept tube, its buffers sized once for the most points its curve ever has. `update` writes it for one time:
 * `points` holds x, y, z of each point in the picture's units, `valid` whether each is there, `colours` r, g, b of each
 * point (linear), `blank` whether each point has no value (drawn in the look of no value), `radius` the tube's radius.
 * Its look attribute holds, at each vertex, how far along the tube's centreline it lies (for a pattern that is the same
 * all the way round), 0 (a unit form's direction along its axis: none here), whether its point has no value, and the
 * spacing of the finish's rings (`spacing`).
 */
export class TubeSweep {
  constructor(most, level = 1, spacing = 0.1) {
    this.most = Math.max(1, most);
    this.round = LEVELS[level].round;
    this.level = level;
    this.spacing = spacing;
    // The most rings: each run of points has two caps, each link four rings (a colour steps at its middle), each joint up to JOINT.
    this.maxRings = 2 * (CAP + 1) * this.most + 4 * this.most + JOINT * this.most + 4;
    const vertices = this.maxRings * this.round;
    this.position = new Float32Array(vertices * 3);
    this.normal = new Float32Array(vertices * 3);
    this.colour = new Float32Array(vertices * 3);
    this.look = new Float32Array(vertices * 4);
    this.index = new Uint32Array(this.maxRings * this.round * 6);
    this.geometry = new T.BufferGeometry();
    const dynamic = (array, size) => new T.BufferAttribute(array, size).setUsage(T.DynamicDrawUsage);
    this.geometry.setAttribute("position", dynamic(this.position, 3));
    this.geometry.setAttribute("normal", dynamic(this.normal, 3));
    this.geometry.setAttribute("color", dynamic(this.colour, 3));
    this.geometry.setAttribute("aSpLook", dynamic(this.look, 4));
    this.geometry.setIndex(dynamic(this.index, 1));
    this.geometry.setDrawRange(0, 0);
    this.geometry.boundingSphere = new T.Sphere();
    /** The centre of each ring written, and the point each ring belongs to: for the checks, and for picking a point. */
    this.centres = new Float32Array(this.maxRings * 3);
    this.ringPoint = new Int32Array(this.maxRings);
    /** For each point, the ring that stands on it where it is drawn, else -1. */
    this.pointRing = new Int32Array(this.most).fill(-1);
    this.rings = 0;
    this.pieces = 0;
    // The frame carried along the tube, and scratch: written in place, never made anew.
    this.u = new Float64Array(3);
    this.v = new Float64Array(3);
    this.d = new Float64Array(3);
    this.a = new Float64Array(3);
    this.tmp = new Float64Array(3);
    this.box = { low: new Float64Array(3), high: new Float64Array(3) };
    this.sines = new Float64Array(this.round);
    this.cosines = new Float64Array(this.round);
    for (let j = 0; j < this.round; j += 1) {
      this.sines[j] = Math.sin((2 * Math.PI * j) / this.round);
      this.cosines[j] = Math.cos((2 * Math.PI * j) / this.round);
    }
  }

  /** One ring: its centre, its radius, the axis it runs along (d) and its frame (u, v), with its point, its colour and its look. */
  ring(cx, cy, cz, radius, along, axial, point, colours, blank) {
    const r = this.rings;
    if (r >= this.maxRings) return false;
    const { u, v, d, round, sines, cosines } = this;
    const n = r * round;
    const red = colours ? colours[point * 3] : 1, green = colours ? colours[point * 3 + 1] : 1, blue = colours ? colours[point * 3 + 2] : 1, none = blank && blank[point] ? 1 : 0;
    // `along` is how far the ring's normals lean along d: 0 for a straight piece, the sine of the cap's angle at a cap.
    const across = Math.sqrt(Math.max(0, 1 - along * along));
    for (let j = 0; j < round; j += 1) {
      const c = cosines[j], s = sines[j];
      const nx = across * (c * u[0] + s * v[0]) + along * d[0], ny = across * (c * u[1] + s * v[1]) + along * d[1], nz = across * (c * u[2] + s * v[2]) + along * d[2];
      const k = (n + j) * 3;
      this.normal[k] = nx;
      this.normal[k + 1] = ny;
      this.normal[k + 2] = nz;
      this.position[k] = cx + radius * nx;
      this.position[k + 1] = cy + radius * ny;
      this.position[k + 2] = cz + radius * nz;
      this.colour[k] = red;
      this.colour[k + 1] = green;
      this.colour[k + 2] = blue;
      const l = (n + j) * 4;
      this.look[l] = axial;
      this.look[l + 1] = 0; // the coordinate is the vertex's own: a tube's vertices are not those of a unit form
      this.look[l + 2] = none;
      this.look[l + 3] = this.spacing;
    }
    this.centres[r * 3] = cx;
    this.centres[r * 3 + 1] = cy;
    this.centres[r * 3 + 2] = cz;
    this.ringPoint[r] = point;
    const { low, high } = this.box;
    low[0] = Math.min(low[0], cx - radius);
    low[1] = Math.min(low[1], cy - radius);
    low[2] = Math.min(low[2], cz - radius);
    high[0] = Math.max(high[0], cx + radius);
    high[1] = Math.max(high[1], cy + radius);
    high[2] = Math.max(high[2], cz + radius);
    this.rings += 1;
    return true;
  }

  /** Join the rings of one run of points, from `first` to the last written, into the surface. */
  stitch(first, indices) {
    const round = this.round;
    for (let r = first; r + 1 < this.rings; r += 1) {
      for (let j = 0; j < round; j += 1) {
        const a = r * round + j, b = r * round + ((j + 1) % round), c = (r + 1) * round + j, e = (r + 1) * round + ((j + 1) % round);
        this.index[indices] = a;
        this.index[indices + 1] = b;
        this.index[indices + 2] = c;
        this.index[indices + 3] = b;
        this.index[indices + 4] = e;
        this.index[indices + 5] = c;
        indices += 6;
      }
    }
    return indices;
  }

  /** A unit vector across `d` into u, and v = d x u: the frame a run of points starts with. */
  startFrame() {
    const { u, v, d } = this;
    // The axis least along d, crossed with d.
    const ax = Math.abs(d[0]), ay = Math.abs(d[1]), az = Math.abs(d[2]);
    const ex = ax <= ay && ax <= az ? 1 : 0, ey = !ex && ay <= az ? 1 : 0, ez = !ex && !ey ? 1 : 0;
    u[0] = ey * d[2] - ez * d[1];
    u[1] = ez * d[0] - ex * d[2];
    u[2] = ex * d[1] - ey * d[0];
    const length = Math.hypot(u[0], u[1], u[2]) || 1;
    u[0] /= length;
    u[1] /= length;
    u[2] /= length;
    v[0] = d[1] * u[2] - d[2] * u[1];
    v[1] = d[2] * u[0] - d[0] * u[2];
    v[2] = d[0] * u[1] - d[1] * u[0];
  }

  /** Turn a vector in place about the unit axis a by an angle (Rodrigues). */
  turn(vector, a, cos, sin) {
    const x = vector[0], y = vector[1], z = vector[2];
    const dot = a[0] * x + a[1] * y + a[2] * z;
    const cx = a[1] * z - a[2] * y, cy = a[2] * x - a[0] * z, cz = a[0] * y - a[1] * x;
    vector[0] = x * cos + cx * sin + a[0] * dot * (1 - cos);
    vector[1] = y * cos + cy * sin + a[1] * dot * (1 - cos);
    vector[2] = z * cos + cz * sin + a[2] * dot * (1 - cos);
  }

  /** The unit direction from point i to point j into d; false where the two are one place. */
  direction(points, i, j, out = this.d) {
    const x = points[j * 3] - points[i * 3], y = points[j * 3 + 1] - points[i * 3 + 1], z = points[j * 3 + 2] - points[i * 3 + 2];
    const length = Math.hypot(x, y, z);
    if (!(length > 0)) return 0;
    out[0] = x / length;
    out[1] = y / length;
    out[2] = z / length;
    return length;
  }

  /**
   * A round cap at point p, a half ball about the point itself: from the pole behind it to its rim (`ahead` false), or
   * from its rim to the pole beyond (true). Each of its rings is centred on the point, its normals leaning along the axis.
   */
  cap(points, p, radius, axial, ahead, colours, blank) {
    const x = points[p * 3], y = points[p * 3 + 1], z = points[p * 3 + 2], sign = ahead ? 1 : -1;
    for (let k = 0; k <= CAP; k += 1) {
      const s = Math.sin((Math.PI / 2) * (ahead ? k / CAP : 1 - k / CAP));
      if (!this.ring(x, y, z, radius, sign * s, axial + sign * radius * s, p, colours, blank)) return;
    }
  }

  /**
   * Write the tube for one time. Every run of neighbouring points that are there is one piece of surface, capped round
   * at both ends; a point on its own is a ball. Returns the number of rings written.
   */
  update(points, valid, count, radius, colours = null, blank = null) {
    this.rings = 0;
    this.pieces = 0;
    this.pointRing.fill(-1);
    const { low, high } = this.box;
    low.fill(Infinity);
    high.fill(-Infinity);
    let indices = 0, axial = 0;
    const { d, u, v, a, tmp } = this;
    count = Math.min(count, this.most);
    for (let start = 0; start < count; ) {
      if (!valid[start]) {
        start += 1;
        continue;
      }
      let end = start;
      while (end + 1 < count && valid[end + 1]) end += 1;
      const first = this.rings;
      this.pieces += 1;
      // The first link that has a length gives the piece its axis; a piece with none is a ball about its point.
      let k = start;
      while (k < end && !this.direction(points, k, k + 1)) k += 1;
      if (k >= end) {
        d[0] = 0;
        d[1] = 1;
        d[2] = 0;
      }
      this.startFrame();
      this.cap(points, start, radius, axial, false, colours, blank);
      this.pointRing[start] = this.rings - 1;
      for (let i = start; i < end; i += 1) {
        const length = this.direction(points, i, i + 1, tmp);
        if (length > 0) {
          // Turned at point i from the last axis onto this link's: rings about the point itself, so the joint is round.
          const dot = Math.min(1, Math.max(-1, d[0] * tmp[0] + d[1] * tmp[1] + d[2] * tmp[2]));
          const bend = Math.acos(dot);
          if (bend > 1e-6) {
            a[0] = d[1] * tmp[2] - d[2] * tmp[1];
            a[1] = d[2] * tmp[0] - d[0] * tmp[2];
            a[2] = d[0] * tmp[1] - d[1] * tmp[0];
            let size = Math.hypot(a[0], a[1], a[2]);
            if (!(size > 1e-9)) {
              // A link straight back: turned about the frame's own u.
              a[0] = u[0];
              a[1] = u[1];
              a[2] = u[2];
              size = 1;
            }
            a[0] /= size;
            a[1] /= size;
            a[2] /= size;
            const steps = Math.min(JOINT, Math.max(1, Math.ceil(bend / STEP))), cos = Math.cos(bend / steps), sin = Math.sin(bend / steps);
            for (let step = 0; step < steps; step += 1) {
              this.turn(d, a, cos, sin);
              this.turn(u, a, cos, sin);
              this.turn(v, a, cos, sin);
              this.ring(points[i * 3], points[i * 3 + 1], points[i * 3 + 2], radius, 0, axial, i, colours, blank);
            }
            // The axis is set to the link's exactly, so that no rounding builds up along a long tube.
            d[0] = tmp[0];
            d[1] = tmp[1];
            d[2] = tmp[2];
          }
          // The link: from point i to its middle in i's colour, then from there to point i + 1 in that point's.
          const x0 = points[i * 3], y0 = points[i * 3 + 1], z0 = points[i * 3 + 2], x1 = points[i * 3 + 3], y1 = points[i * 3 + 4], z1 = points[i * 3 + 5];
          this.ring(x0, y0, z0, radius, 0, axial, i, colours, blank);
          this.ring((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, radius, 0, axial + length / 2, i, colours, blank);
          this.ring((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, radius, 0, axial + length / 2, i + 1, colours, blank);
          axial += length;
          this.ring(x1, y1, z1, radius, 0, axial, i + 1, colours, blank);
        }
        this.pointRing[i + 1] = this.rings - 1;
      }
      this.cap(points, end, radius, axial, true, colours, blank);
      indices = this.stitch(first, indices);
      start = end + 1;
    }
    const geometry = this.geometry;
    geometry.setDrawRange(0, indices);
    for (const name of ["position", "normal", "color", "aSpLook"]) geometry.attributes[name].needsUpdate = true;
    geometry.index.needsUpdate = true;
    // Its bounds, for picking and for the light's shadow: the box that holds every ring.
    const sphere = geometry.boundingSphere;
    if (this.rings) {
      sphere.center.set((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2);
      sphere.radius = Math.hypot(high[0] - low[0], high[1] - low[1], high[2] - low[2]) / 2;
    } else {
      sphere.center.set(0, 0, 0);
      sphere.radius = 0;
    }
    return this.rings;
  }

  dispose() {
    this.geometry.dispose();
  }
}

const SWEPT_ROWS = 40; // heights of a swept outline, closer together towards its ends, where it turns most
const SWEPT_SAMPLES = 64; // places along a piece's segment that its outline is taken over

/**
 * The outline of what a round piece fills as it turns about an axis through the origin: a piece is every point within
 * `radius` of the segment from `a` to `b` (a sphere where the two are one point), in the coordinates the axis is given
 * in. Returns a closed loop, counter-clockwise, of [distance from the axis, height along it], up its far side and back
 * down its near side, or null where the piece lies on the axis and is the same all the way round it already. At each
 * height the piece's slice is convex, so what it fills there is the ring from its least to its most distance from the
 * axis; both are taken over the segment's places, and at the one that stands at that height. `rows` heights are taken
 * (fewer for a short piece of many, as a helix's).
 */
export function sweptOutline(a, b, radius, axis, rows = SWEPT_ROWS) {
  const dot = (p) => p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
  const away = (p, h) => Math.hypot(p[0] - h * axis[0], p[1] - h * axis[1], p[2] - h * axis[2]);
  const ha = dot(a), hb = dot(b), size = Math.max(radius, Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]));
  if (away(a, ha) <= 1e-9 * size && away(b, hb) <= 1e-9 * size) return null;
  const low = Math.min(ha, hb) - radius, high = Math.max(ha, hb) + radius, far = [], near = [];
  const at = [0, 0, 0];
  for (let i = 0; i <= rows; i += 1) {
    const h = low + ((high - low) * (1 - Math.cos((Math.PI * i) / rows))) / 2;
    let most = -Infinity, least = Infinity;
    // The places along the segment, and the one whose own height is h, where the piece's slice is widest.
    const level = hb === ha ? 0 : Math.min(1, Math.max(0, (h - ha) / (hb - ha)));
    for (let k = 0; k <= SWEPT_SAMPLES + 1; k += 1) {
      const s = k > SWEPT_SAMPLES ? level : k / SWEPT_SAMPLES;
      for (let n = 0; n < 3; n += 1) at[n] = a[n] + s * (b[n] - a[n]);
      const centre = dot(at), dz = h - centre, wide = radius * radius - dz * dz;
      if (wide < -1e-12 * radius * radius) continue;
      const rho = Math.sqrt(Math.max(0, wide)), d = away(at, centre);
      most = Math.max(most, d + rho);
      least = Math.min(least, Math.max(0, d - rho));
    }
    far.push([most, h]);
    near.push([least, h]);
  }
  // Up the far side, and down the near side; its two ends are each one point, shared by the two sides.
  return [...far, ...near.slice(1, -1).reverse()];
}

/**
 * The outline of what a convex piece fills as it turns about an axis through the origin, as `sweptOutline` gives a round
 * piece's: the piece is the convex solid whose surface is `triangles` (nine numbers each, its corners counter-clockwise
 * about its outward side), in the coordinates the axis is given in; a drum, a cone, a box and an ellipsoid are each one.
 * At each height its slice is convex, so what it fills there is the ring from the slice's least distance from the axis
 * (none where the axis passes through the piece) to its most, which is at a corner of the slice, where an edge of the
 * surface crosses that height. A closed loop of [distance from the axis, height along it], up its far side and down its
 * near side; a flat end is crossed from its near side to its far side. The heights are taken just inside the piece's
 * ends, so that a flat end's slice is the piece's whole section there.
 */
export function hullOutline(triangles, axis) {
  const count = triangles.length / 9, heights = new Float64Array(count * 3);
  let low = Infinity, high = -Infinity, size = 0;
  for (let v = 0; v < count * 3; v += 1) {
    const x = triangles[v * 3], y = triangles[v * 3 + 1], z = triangles[v * 3 + 2], h = x * axis[0] + y * axis[1] + z * axis[2];
    heights[v] = h;
    low = Math.min(low, h);
    high = Math.max(high, h);
    size = Math.max(size, Math.abs(x), Math.abs(y), Math.abs(z));
  }
  // Each face's plane, outward: a point x is inside the piece where n . x <= n . corner for every face.
  const planes = new Float64Array(count * 4);
  for (let t = 0; t < count; t += 1) {
    const o = t * 9, ux = triangles[o + 3] - triangles[o], uy = triangles[o + 4] - triangles[o + 1], uz = triangles[o + 5] - triangles[o + 2];
    const vx = triangles[o + 6] - triangles[o], vy = triangles[o + 7] - triangles[o + 1], vz = triangles[o + 8] - triangles[o + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, length = Math.hypot(nx, ny, nz) || 1;
    planes.set([nx / length, ny / length, nz / length, (nx * triangles[o] + ny * triangles[o + 1] + nz * triangles[o + 2]) / length], t * 4);
  }
  const inset = 1e-9 * Math.max(size, high - low), far = [], near = [], p = [0, 0, 0], q = [0, 0, 0];
  const away = (x, y, z) => {
    const along = x * axis[0] + y * axis[1] + z * axis[2];
    return Math.hypot(x - along * axis[0], y - along * axis[1], z - along * axis[2]);
  };
  // The distance from the axis's point at height h (a) to the segment from p to q, all in the slice's plane.
  const toSegment = (h, p, q) => {
    const ax = h * axis[0], ay = h * axis[1], az = h * axis[2], dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2], dd = dx * dx + dy * dy + dz * dz;
    const s = dd > 0 ? Math.min(1, Math.max(0, ((ax - p[0]) * dx + (ay - p[1]) * dy + (az - p[2]) * dz) / dd)) : 0;
    return Math.hypot(p[0] + s * dx - ax, p[1] + s * dy - ay, p[2] + s * dz - az);
  };
  for (let i = 0; i <= SWEPT_ROWS; i += 1) {
    const h = Math.min(high - inset, Math.max(low + inset, low + ((high - low) * (1 - Math.cos((Math.PI * i) / SWEPT_ROWS))) / 2));
    let inside = true;
    for (let t = 0; t < count && inside; t += 1) inside = planes[t * 4] * h * axis[0] + planes[t * 4 + 1] * h * axis[1] + planes[t * 4 + 2] * h * axis[2] <= planes[t * 4 + 3] + inset;
    let most = -Infinity, least = inside ? 0 : Infinity;
    for (let t = 0; t < count; t += 1) {
      // Where the face crosses the height: two of its edges, each at the point of the height along it.
      let found = 0;
      for (let e = 0; e < 3 && found < 2; e += 1) {
        const a = t * 3 + e, b = t * 3 + ((e + 1) % 3), ha = heights[a], hb = heights[b];
        if ((ha - h) * (hb - h) > 0 || ha === hb) continue;
        const s = (h - ha) / (hb - ha), out = found ? q : p;
        for (let n = 0; n < 3; n += 1) out[n] = triangles[a * 3 + n] + s * (triangles[b * 3 + n] - triangles[a * 3 + n]);
        found += 1;
      }
      if (found < 2) continue;
      most = Math.max(most, away(p[0], p[1], p[2]), away(q[0], q[1], q[2]));
      if (!inside) least = Math.min(least, toSegment(h, p, q));
    }
    if (most === -Infinity) continue;
    far.push([most, h]);
    near.push([least, h]);
  }
  // Up the far side and down the near side; an end where the two sides meet in one point is that point once.
  const meets = (k) => Math.abs(far[k][0] - near[k][0]) <= inset, back = near.slice().reverse();
  if (meets(near.length - 1)) back.shift();
  if (meets(0)) back.pop();
  return [...far, ...back];
}

/**
 * The outline of a round piece that lies on the axis, which turning leaves as it is: its far side alone, from the pole
 * below to the pole above (a quarter circle, the straight run, a quarter circle), an open outline whose ends are on the
 * axis. `low` and `high` are the heights of its segment's ends.
 */
export function axialOutline(low, high, radius) {
  const outline = [];
  for (const [centre, from] of [[low, -Math.PI / 2], [high, 0]]) {
    for (let i = 0; i <= 8; i += 1) {
      const angle = from + (Math.PI / 2) * (i / 8), point = [Math.max(0, Math.cos(angle) * radius), centre + Math.sin(angle) * radius];
      const last = outline[outline.length - 1];
      if (!last || last[0] !== point[0] || last[1] !== point[1]) outline.push(point);
    }
  }
  outline.open = true;
  return outline;
}

/**
 * The geometry of one or more outlines turned once about +y, `round` segments about it: one surface for each, closed
 * all the way round with no seam, its normals the outline's own, outward. An outline is a closed loop, or open (`open`)
 * with its ends on the axis. Its look attribute (aSpLook, as a tube's) holds the height along +y, for the finish's
 * rings across the axis, and the spacing of those rings; its colour attribute is the shape's tone, written where it is
 * drawn.
 */
export function revolvedForm(outlines, round, spacing) {
  const count = outlines.reduce((sum, loop) => sum + loop.length, 0) * round;
  const position = new Float32Array(count * 3), normal = new Float32Array(count * 3), colour = new Float32Array(count * 3).fill(1), look = new Float32Array(count * 4), index = [];
  let base = 0;
  for (const loop of outlines) {
    const n = loop.length, open = Boolean(loop.open);
    for (let k = 0; k < n; k += 1) {
      // The outward normal of a counter-clockwise outline: its tangent turned a quarter turn clockwise (one-sided at an
      // open outline's ends, on the axis, where it points along the axis).
      const before = open && k === 0 ? loop[k] : loop[(k + n - 1) % n], after = open && k === n - 1 ? loop[k] : loop[(k + 1) % n];
      const tr = after[0] - before[0], th = after[1] - before[1], length = Math.hypot(tr, th) || 1;
      const nr = th / length, nh = -tr / length, [r, h] = loop[k];
      for (let j = 0; j < round; j += 1) {
        const phi = (2 * Math.PI * j) / round, c = Math.cos(phi), s = Math.sin(phi), v = base + k * round + j;
        position.set([r * c, h, r * s], v * 3);
        normal.set([nr * c, nh, nr * s], v * 3);
        look.set([h, 0, 0, spacing], v * 4);
        if (open && k === n - 1) continue;
        const right = base + k * round + ((j + 1) % round), up = base + ((k + 1) % n) * round + j, upRight = base + ((k + 1) % n) * round + ((j + 1) % round);
        index.push(v, up, right, up, upRight, right);
      }
    }
    base += n * round;
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.BufferAttribute(position, 3));
  geometry.setAttribute("normal", new T.BufferAttribute(normal, 3));
  geometry.setAttribute("color", new T.BufferAttribute(colour, 3).setUsage(T.DynamicDrawUsage));
  geometry.setAttribute("aSpLook", new T.BufferAttribute(look, 4).setUsage(T.DynamicDrawUsage));
  geometry.setIndex(count > 65535 ? new T.Uint32BufferAttribute(index, 1) : new T.Uint16BufferAttribute(index, 1));
  geometry.computeBoundingSphere();
  return geometry;
}
