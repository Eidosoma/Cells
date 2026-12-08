// What joins what in one epoch of a surface, as the spatial replay's view reads it (src/lenses/spatial_surface.js, a
// sheet's slab and its seams; src/lenses/spatial_junctions.js, the junctions drawn on its edges): a face's own normal,
// each edge's twin in the face across it, each face entity's place, and the size of a sheet's cells. Each is found once
// for an epoch's arrays, which the reader gives as the same typed arrays at every call within the epoch, and held for
// them; nothing here draws, and nothing is read but through those arrays.

/** A face's own normal by Newell's rule (the sum over its edges), unnormalized, from the vertices' places; into `out`. */
export function faceNormal(faceOffsets, faceVertices, vertices, f, out) {
  let nx = 0, ny = 0, nz = 0;
  const start = faceOffsets[f], end = faceOffsets[f + 1];
  for (let c = start; c < end; c += 1) {
    const a = faceVertices[c] * 3, b = faceVertices[c + 1 < end ? c + 1 : start] * 3;
    nx += (vertices[a + 1] - vertices[b + 1]) * (vertices[a + 2] + vertices[b + 2]);
    ny += (vertices[a + 2] - vertices[b + 2]) * (vertices[a] + vertices[b]);
    nz += (vertices[a] - vertices[b]) * (vertices[a + 1] + vertices[b + 1]);
  }
  out[0] = nx;
  out[1] = ny;
  out[2] = nz;
  return out;
}

const TWINS = new WeakMap(); // an epoch's face_vertices -> each corner's twin
const PLACES = new WeakMap(); // an epoch's face_entity_ids -> each entity's face

/**
 * Each corner's twin in an epoch. Corner c of a face is the edge from its vertex to the face's next one; its twin is the
 * corner of another face whose edge joins the same two vertices, either way round, or -1 where no other face has it: an
 * edge of the rim. Where more than two faces name one edge (which the contract does not bar), the first two are twins and
 * the others are taken as rim. One pass over a typed table that holds each edge by its two vertices (open addressing,
 * twice as many places as corners), made once for each epoch's faces.
 */
export function edgeTwins(faceOffsets, faceVertices) {
  const held = TWINS.get(faceVertices);
  if (held) return held;
  const corners = faceVertices.length, faces = faceOffsets.length - 1, twin = new Int32Array(corners).fill(-1), next = new Uint32Array(corners), face = new Uint32Array(corners);
  for (let f = 0; f < faces; f += 1) {
    const start = faceOffsets[f], end = faceOffsets[f + 1];
    for (let c = start; c < end; c += 1) {
      next[c] = faceVertices[c + 1 < end ? c + 1 : start];
      face[c] = f;
    }
  }
  let size = 2;
  while (size < 2 * corners) size *= 2;
  const table = new Int32Array(size).fill(-1), mask = size - 1;
  for (let c = 0; c < corners; c += 1) {
    const a = faceVertices[c], b = next[c], lo = a < b ? a : b, hi = a < b ? b : a;
    for (let h = (Math.imul(lo, 0x9e3779b1) ^ Math.imul(hi, 0x85ebca77)) & mask; ; h = (h + 1) & mask) {
      const other = table[h];
      if (other < 0) {
        table[h] = c;
        break;
      }
      const p = faceVertices[other], q = next[other];
      if ((p === lo && q === hi) || (p === hi && q === lo)) {
        if (twin[other] < 0 && face[other] !== face[c]) {
          twin[other] = c;
          twin[c] = other;
        }
        break;
      }
    }
  }
  const out = { twin, face, next };
  TWINS.set(faceVertices, out);
  return out;
}

/** Each face entity's place among an epoch's faces: a Map from the entity's id to its face, made once for the epoch's list. */
export function facePlaces(faceEntityIds) {
  let held = PLACES.get(faceEntityIds);
  if (!held) PLACES.set(faceEntityIds, (held = new Map(Array.from(faceEntityIds, (id, f) => [id, f]))));
  return held;
}

/**
 * The size of a surface's faces at a time: the square root of their mean area, over each face whose corners are all given
 * (the reader's `valid`, null where every vertex is), in the run's length unit; 0 where none is.
 */
export function cellSize({ faceOffsets, faceVertices, vertices, valid, faceCount }) {
  const n = [0, 0, 0];
  let area = 0, counted = 0;
  for (let f = 0; f < faceCount; f += 1) {
    let given = true;
    if (valid) for (let c = faceOffsets[f]; c < faceOffsets[f + 1] && given; c += 1) given = valid[faceVertices[c]] !== 0;
    if (!given) continue;
    faceNormal(faceOffsets, faceVertices, vertices, f, n);
    area += Math.hypot(n[0], n[1], n[2]) / 2;
    counted += 1;
  }
  return counted ? Math.sqrt(area / counted) : 0;
}
