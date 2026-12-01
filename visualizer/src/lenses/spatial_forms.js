// The forms the spatial replay's view draws its shapes with (src/lenses/spatial_scene.js), made once and placed again
// at every time (docs/spatial_replay_v2/SPECIFICATION.md, sections 8.1, 8.2 and 13.3).
//
//   - Unit forms for instancing, each at three levels of tessellation (LEVELS), so that what is small on the screen is
//     cheap and what is large is round: a sphere; a hemisphere and an open cylinder whose rims meet vertex on vertex and
//     normal on normal, so that a capsule made of the three is one smooth form with no seam; and a heading's head, a
//     cone of revolution with a flat back. Every form is the same all the way round its own +y axis, and none has a
//     mark that could seem to show a turn about it.
//   - A swept tube (TubeSweep): one continuous surface through a curve's recorded points, rebuilt at each time into
//     buffers made once. Between two neighbouring points it is a straight piece of tube; at a point it is turned about
//     the point itself, so that the joint is round and the centreline still passes through the point; each run of
//     points that are there ends in a round cap. Nothing is drawn to a point that is missing, and no spline is laid
//     through the points: the centreline drawn is the recorded polyline.
//
// Nothing here reads a run.

import * as T from "../three.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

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

/** A unit form at a level: "sphere", "hemisphere" (the half with y >= 0, its rim at y = 0), "cylinder" (open, y from -0.5 to 0.5), or "head". */
export function unitForm(kind, level) {
  const { round, rings } = LEVELS[level];
  let geometry;
  if (kind === "sphere") geometry = new T.SphereGeometry(1, round, rings, MEET);
  else if (kind === "hemisphere") geometry = new T.SphereGeometry(1, round, Math.max(3, rings >> 1), MEET, Math.PI * 2, 0, Math.PI / 2);
  else if (kind === "cylinder") geometry = new T.CylinderGeometry(1, 1, 1, round, 1, true);
  else if (kind === "head") {
    // The cone's side from its back rim to its tip, and its back, a disc facing -y: two pieces, so the rim stays a crease.
    const side = new T.LatheGeometry([new T.Vector2(NOSE, -HEAD_BACK), new T.Vector2(0, NOSE)], round);
    const back = new T.CircleGeometry(NOSE, round);
    back.rotateX(Math.PI / 2);
    back.translate(0, -HEAD_BACK, 0);
    side.deleteAttribute("uv");
    back.deleteAttribute("uv");
    geometry = mergeGeometries([side.toNonIndexed(), back.toNonIndexed()]);
    side.dispose();
    back.dispose();
  } else throw new Error(`no unit form ${kind}`);
  geometry.deleteAttribute("uv");
  geometry.computeBoundingSphere();
  return geometry;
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
