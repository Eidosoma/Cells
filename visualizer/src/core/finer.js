// The same round thing with more faces, for the levels above Standard (src/core/quality.js): a sphere, a capsule, a
// cylinder, a ring or a turned profile of three.js's own is made again by its own parameters with more segments. It is the same surface
// at the same size, drawn smoother, and says nothing more than it did.
//
// Only what still is as three.js made it: a geometry that was turned, stretched or moved after it was made carries the
// same parameters and other points, so it is made once more as it was and compared, and left alone where they differ.

import * as THREE from "../three.js";

/** For each kind: how it is made from its parameters, with `times` the segments that make it round. */
const MADE = {
  SphereGeometry: (p, times) => new THREE.SphereGeometry(p.radius, p.widthSegments * times, p.heightSegments * times, p.phiStart, p.phiLength, p.thetaStart, p.thetaLength),
  CapsuleGeometry: (p, times) => new THREE.CapsuleGeometry(p.radius, p.length ?? p.height, p.capSegments * times, p.radialSegments * times),
  CylinderGeometry: (p, times) => new THREE.CylinderGeometry(p.radiusTop, p.radiusBottom, p.height, p.radialSegments * times, p.heightSegments, p.openEnded, p.thetaStart, p.thetaLength),
  TorusGeometry: (p, times) => new THREE.TorusGeometry(p.radius, p.tube, p.radialSegments * times, p.tubularSegments * times, p.arc),
  LatheGeometry: (p, times) => new THREE.LatheGeometry(p.points, p.segments * times, p.phiStart, p.phiLength),
};
/** No rounder than this unless a level says otherwise: past it a face is smaller than a pixel at any stop. */
const MOST = 128;
const trianglesOf = (geometry) => (geometry.index ? geometry.index.count : geometry.attributes.position.count) / 3;
const roundOf = (p) => p.widthSegments ?? (p.tubularSegments ? Math.max(p.tubularSegments, p.radialSegments) : p.radialSegments ?? p.segments ?? 0);

/**
 * How many times the segments of `geometry` may be multiplied where a picture draws `copies` of it, within `most` triangles for
 * all of them and `round` segments round it: 4, 3 or 2; or 0 where it is of another kind, round enough already, or too many of it are drawn.
 */
export function finerTimes(geometry, copies = 1, most = 60_000, round = MOST) {
  const p = geometry.parameters;
  if (!MADE[geometry.type] || !p) return 0;
  return [4, 3, 2].find((times) => roundOf(p) * times <= round && trianglesOf(geometry) * times * times * copies <= most) || 0;
}

/** `geometry` with `times` the segments, or null where it was changed after it was made. */
export function finer(geometry, times) {
  const make = MADE[geometry.type], p = geometry.parameters;
  if (!make || !p || !(times > 1)) return null;
  const again = make(p, 1), was = geometry.attributes.position.array, is = again.attributes.position.array;
  const same = was.length === is.length && is.every((value, at) => value === was[at]);
  again.dispose();
  return same ? make(p, times) : null;
}

/**
 * A curved mesh of any making with four faces for each of its own, or null where that is more than `most` triangles or where nothing in
 * it is curved. For what `finer` cannot make again: the shelf's models are joined into one mesh of several parts, whose outlines
 * showed their corners. Its own points stay where they are, in their order; each new one stands at the middle of an edge, lifted
 * off the straight line as the ways its two ends face say the surface runs (the edge of a curved triangle: Vlachos and others, "Curved
 * PN triangles", 2001). An edge that two faces share is lifted alike for both, whichever part each belongs to, so none opens.
 */
export function rounder(geometry, most) {
  const { position, normal, color } = geometry.attributes;
  if (!normal || trianglesOf(geometry) * 4 > most) return null;
  const count = position.count, index = geometry.index?.array ?? Uint32Array.from({ length: count }, (_, at) => at), p = position.array, n = normal.array;
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox, size = Math.max(max.x - min.x, max.y - min.y, max.z - min.z), fine = 2 ** 17;
  // Points at one place count as one here, whichever part or side of a seam they belong to.
  const places = new Map(), step = (fine - 1) / size;
  const place = Uint32Array.from({ length: count }, (_, at) => {
    const key = (Math.round((p[3 * at] - min.x) * step) * fine + Math.round((p[3 * at + 1] - min.y) * step)) * fine + Math.round((p[3 * at + 2] - min.z) * step);
    if (!places.has(key)) places.set(key, places.size);
    return places.get(key);
  });
  // The edges between points, each with its middle's number, and between places, each with the largest lift a face asks for.
  const middles = new Map(), ends = [], shared = new Map(), edge = [], lifts = [], faces = new Uint32Array(index.length * 4);
  let highest = 0;
  const middle = (i, j) => {
    const [a, b] = i < j ? [i, j] : [j, i], key = a * count + b, known = middles.get(key);
    if (known !== undefined) return known;
    const made = count + ends.length / 2, [q, r] = place[a] < place[b] ? [place[a], place[b]] : [place[b], place[a]], both = q * count + r;
    let at = shared.get(both);
    if (at === undefined) shared.set(both, (at = lifts.length / 4)), lifts.push(0, 0, 0, 0);
    middles.set(key, made);
    ends.push(a, b);
    edge.push(at);
    const [A, B] = [3 * a, 3 * b], x = p[B] - p[A], y = p[B + 1] - p[A + 1], z = p[B + 2] - p[A + 2];
    if (n[A] * n[B] + n[A + 1] * n[B + 1] + n[A + 2] * n[B + 2] < 0.5) return made; // a fold, not a curve
    const from = -(x * n[A] + y * n[A + 1] + z * n[A + 2]) / 8, to = (x * n[B] + y * n[B + 1] + z * n[B + 2]) / 8;
    const lx = from * n[A] + to * n[B], ly = from * n[A + 1] + to * n[B + 1], lz = from * n[A + 2] + to * n[B + 2], high = Math.hypot(lx, ly, lz);
    if (high > lifts[4 * at + 3]) lifts.splice(4 * at, 4, lx, ly, lz, high);
    highest = Math.max(highest, high);
    return made;
  };
  for (let at = 0; at < index.length; at += 3) {
    const a = index[at], b = index[at + 1], c = index[at + 2], ab = middle(a, b), bc = middle(b, c), ca = middle(c, a);
    faces.set([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], 4 * at);
  }
  if (!(highest > 1e-4 * size)) return null;
  const all = count + ends.length / 2, points = new Float32Array(3 * all), facing = new Float32Array(3 * all);
  points.set(p.subarray(0, 3 * count));
  facing.set(n.subarray(0, 3 * count));
  for (let at = count; at < all; at++) {
    const A = 3 * ends[2 * (at - count)], B = 3 * ends[2 * (at - count) + 1], lift = 4 * edge[at - count], long = Math.hypot(n[A] + n[B], n[A + 1] + n[B + 1], n[A + 2] + n[B + 2]) || 1;
    for (let axis = 0; axis < 3; axis++) {
      points[3 * at + axis] = (p[A + axis] + p[B + axis]) / 2 + lifts[lift + axis];
      facing[3 * at + axis] = (n[A + axis] + n[B + axis]) / long;
    }
  }
  const made = new THREE.BufferGeometry();
  made.setAttribute("position", new THREE.BufferAttribute(points, 3));
  made.setAttribute("normal", new THREE.BufferAttribute(facing, 3));
  if (color) made.setAttribute("color", new THREE.BufferAttribute(new Float32Array(3 * all), 3));
  made.setIndex(new THREE.BufferAttribute(faces, 1));
  made.userData.ends = ends;
  recoloured(geometry, made);
  return made;
}

/** The colours of a geometry that `rounder` made, worked out again from those of the one it was made of, where these have changed since. */
export function recoloured(from, made) {
  const { color } = from.attributes, { ends, colours } = made.userData;
  if (!color || !ends || colours === color.version) return;
  const own = made.attributes.color, c = own.array, count = color.count;
  c.set(color.array.subarray(0, 3 * count));
  for (let at = 0; at < ends.length / 2; at++) for (let axis = 0; axis < 3; axis++) c[3 * (count + at) + axis] = (c[3 * ends[2 * at] + axis] + c[3 * ends[2 * at + 1] + axis]) / 2;
  own.needsUpdate = true;
  made.userData.colours = color.version;
}
