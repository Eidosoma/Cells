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
/** No rounder than this: past it a face is smaller than a pixel at any stop. */
const MOST = 128;
const trianglesOf = (geometry) => (geometry.index ? geometry.index.count : geometry.attributes.position.count) / 3;
const roundOf = (p) => p.widthSegments ?? (p.tubularSegments ? Math.max(p.tubularSegments, p.radialSegments) : p.radialSegments ?? p.segments ?? 0);

/**
 * How many times the segments of `geometry` may be multiplied where a picture draws `copies` of it, within `most` triangles for
 * all of them: 4, 3 or 2; or 0 where it is of another kind, round enough already, or too many of it are drawn.
 */
export function finerTimes(geometry, copies = 1, most = 60_000) {
  const p = geometry.parameters;
  if (!MADE[geometry.type] || !p) return 0;
  return [4, 3, 2].find((times) => roundOf(p) * times <= MOST && trianglesOf(geometry) * times * times * copies <= most) || 0;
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
