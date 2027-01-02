// A surface that is not quite even, for the levels above Standard (src/core/quality.js): light and reflections waver over it a
// little, as over anything soft and wet, instead of lying on a perfect ball.
//
// Only the way the surface is said to face is changed, at the points it is drawn from (the "normals" the light is worked out
// with), by a few slow waves worked out in code: no picture file, no shader code of ours, nothing for each frame. Every point stays
// where it was, so no size, place or outline changes; and the waves take no number from the streams of chance that place things. It
// is the picture's own and stands for nothing: the legend says so.

import * as THREE from "../three.js";

const TURN = Math.PI * (3 - Math.sqrt(5));
/** The ways the waves run: spread evenly over all directions (a Fibonacci lattice), dealt out so that each length has some of every kind. */
const WAYS = Array.from({ length: 32 }, (_, index) => {
  const at = (index * 13) % 32, y = 1 - (2 * (at + 0.5)) / 32, ring = Math.sqrt(1 - y * y);
  return [Math.cos(at * TURN) * ring, y, Math.sin(at * TURN) * ring];
});
/** How many waves there are of each length. */
const EACH = 8;
/** A wave is drawn only where the mesh is fine enough to hold it: this many of its edges to a wave at least. */
const LEAST = 4;

/** How far apart the points of a mesh stand: the long side of its middle triangle, by size, from a few hundred of them. */
export function edgeOf(geometry) {
  const { position } = geometry.attributes, index = geometry.index?.array, corners = index ? index.length : position.count;
  const triangles = Math.floor(corners / 3), step = Math.max(1, Math.floor(triangles / 400)), sides = [];
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (let at = 0; at < triangles; at += step) {
    const [i, j, k] = index ? [index[3 * at], index[3 * at + 1], index[3 * at + 2]] : [3 * at, 3 * at + 1, 3 * at + 2];
    a.fromBufferAttribute(position, i);
    b.fromBufferAttribute(position, j);
    c.fromBufferAttribute(position, k);
    sides.push(Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)));
  }
  return sides.length ? sides.sort((p, q) => p - q)[Math.floor(sides.length / 2)] : Infinity;
}

/**
 * `geometry` with an uneven surface, or null where its mesh is too coarse for any of the waves. `waves` is a list of
 * [length, slope]: the length of the waves as a share of the thing's own size (across the box it fills), and how far the
 * surface leans on them at most, as a slope (0.1 is about six degrees). `seed` sets where the waves begin, so that two
 * things of one shape do not waver alike. Its points, its faces and its colours are the first one's own, shared: `letGo` frees what
 * is new and leaves those be.
 */
export function uneven(geometry, waves, seed = 0) {
  const { position, normal } = geometry.attributes;
  if (!position || !normal) return null;
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const across = geometry.boundingBox.getSize(new THREE.Vector3()), size = Math.max(across.x, across.y, across.z), edge = edgeOf(geometry);
  const runs = [];
  waves.forEach(([length, slope], order) => {
    if (!(length * size >= LEAST * edge)) return;
    const turns = (2 * Math.PI) / (length * size);
    for (let at = 0; at < EACH; at++) {
      const [x, y, z] = WAYS[(order * EACH + at) % WAYS.length], stretch = turns * (0.8 + (0.4 * at) / (EACH - 1));
      runs.push([x, y, z, stretch, (seed + 1) * 2.399 + order * 1.7 + at * 2.1, slope / Math.sqrt(EACH / 2)]);
    }
  });
  if (!runs.length) return null;
  const out = new Float32Array(position.count * 3);
  for (let at = 0; at < position.count; at++) {
    const px = position.getX(at), py = position.getY(at), pz = position.getZ(at);
    const nx = normal.getX(at), ny = normal.getY(at), nz = normal.getZ(at);
    let gx = 0, gy = 0, gz = 0;
    for (const [x, y, z, stretch, from, slope] of runs) {
      const lean = slope * Math.cos((px * x + py * y + pz * z) * stretch + from);
      gx += lean * x;
      gy += lean * y;
      gz += lean * z;
    }
    // What of the lean runs along the surface; the rest of it would only push the surface in or out.
    const off = gx * nx + gy * ny + gz * nz;
    const lx = nx - (gx - off * nx), ly = ny - (gy - off * ny), lz = nz - (gz - off * nz), long = Math.hypot(lx, ly, lz) || 1;
    out[3 * at] = lx / long;
    out[3 * at + 1] = ly / long;
    out[3 * at + 2] = lz / long;
  }
  const made = new THREE.BufferGeometry();
  for (const [name, attribute] of Object.entries(geometry.attributes)) made.setAttribute(name, attribute);
  made.setAttribute("normal", new THREE.BufferAttribute(out, 3));
  made.setIndex(geometry.index);
  for (const { start, count, materialIndex } of geometry.groups) made.addGroup(start, count, materialIndex);
  made.boundingBox = geometry.boundingBox;
  made.boundingSphere = geometry.boundingSphere;
  return made;
}

/** Whether a shape was ever drawn itself: from then on three.js listens for the day it is let go, and frees its lists on the card. */
const wasDrawn = ({ _listeners }) => Boolean(_listeners?.dispose?.length);

/**
 * Frees an uneven surface's own part. three.js would free every list a geometry holds, and the first one, `from`, still draws with the shared ones and has them freed in its time. Where that was never drawn itself (a rounder
 * shape, or a shelf that came above Standard) the card has those lists by this one alone: then it goes whole, or they would stay there for good.
 */
export function letGo(made, from) {
  if (!made) return;
  if (!wasDrawn(from)) return void made.dispose();
  for (const name of Object.keys(made.attributes)) if (name !== "normal") made.deleteAttribute(name);
  made.setIndex(null);
  made.dispose();
}
