// A closed surface with fewer triangles: those that lie nearly flat on their neighbours are taken away first, so that a face or a
// hand keeps what a back does not need (tools/lib/body_files.mjs).
//
// A point is taken away by moving it onto a neighbour, never to a new place: what every point left carries (the way it faces, its
// marks) is what it was made with. What it costs is how far the surface moves there (the squared distances to the planes that met in the point) and how
// much the way it faces turns. The cheapest go first, those that would fold the surface or tear it never. Quadric error metrics after M. Garland and P. Heckbert,
// "Surface simplification using quadric error metrics", SIGGRAPH 1997; written here.

const sqrt = Math.sqrt;

/**
 * A surface's own numbers evened out. Its marks are worked out point by point, and where two parts all but touch or run into one another (an arm along a chest, the two halves of a
 * brain) they jump from one point to the next, and here and there a point faces the wrong way: specks, in porcelain and in glass. The marks become the mean of what lies round
 * them, a few steps wide; a way of facing changes only where it is far from its neighbours'.
 */
export function evened({ index, ...mesh }, { times = 4, turn = 0.03 } = {}) {
  const n = mesh.position.length / 3, normal = Float32Array.from(mesh.normal), marks = Float32Array.from(mesh.marks), sum = new Float64Array(5 * n), many = new Uint16Array(n);
  for (const corner of index) many[corner] += 1;
  for (let time = 0; time < times; time++) {
    sum.fill(0);
    for (let t = 0; t < index.length; t++) {
      const i = 5 * index[t], j = index[t % 3 === 2 ? t - 2 : t + 1]; // each edge from one end here, from the other in the next triangle
      for (let k = 0; k < 3; k++) sum[i + k] += normal[3 * j + k];
      for (let k = 0; k < 2; k++) sum[i + 3 + k] += marks[4 * j + k];
    }
    for (let i = 0; i < n; i++) if (many[i]) {
      for (let k = 0; k < 2; k++) marks[4 * i + k] = 0.5 * marks[4 * i + k] + (0.5 * sum[5 * i + 3 + k]) / many[i];
      const [x, y, z] = [0, 1, 2].map((k) => sum[5 * i + k]), long = sqrt(x * x + y * y + z * z);
      if (long && x * normal[3 * i] + y * normal[3 * i + 1] + z * normal[3 * i + 2] < (1 - turn) * long) normal.set([x / long, y / long, z / long], 3 * i);
    }
  }
  return { ...mesh, index, normal, marks };
}

/** `most`: triangles wanted; `off`: how far the surface may move, in the mesh's units; `turn`: what a turned face costs, as a share of the way between two points. */
export function thinned(mesh, { most, off, turn = 0.05 }) {
  const { position: p, normal: f } = mesh, n = p.length / 3, planes = new Float64Array(10 * n);
  let index = Uint32Array.from(mesh.index), left = index.length / 3;
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [3 * index[t], 3 * index[t + 1], 3 * index[t + 2]], ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    let x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    const long = sqrt(x * x + y * y + z * z);
    if (!long) continue;
    x /= long; y /= long; z /= long;
    const w = -(x * p[a] + y * p[a + 1] + z * p[a + 2]), own = [x * x, x * y, x * z, x * w, y * y, y * z, y * w, z * z, z * w, w * w];
    for (let k = 0; k < 3; k++) for (let q = 0; q < 10; q++) planes[10 * index[t + k] + q] += own[q];
  }
  const far = (v, at) => { const q = 10 * v, x = p[3 * at], y = p[3 * at + 1], z = p[3 * at + 2]; return planes[q] * x * x + 2 * planes[q + 1] * x * y + 2 * planes[q + 2] * x * z + 2 * planes[q + 3] * x + planes[q + 4] * y * y + 2 * planes[q + 5] * y * z + 2 * planes[q + 6] * y + planes[q + 7] * z * z + 2 * planes[q + 8] * z + planes[q + 9]; };
  const cost = (u, v) => {
    const a = 3 * u, b = 3 * v, dx = p[a] - p[b], dy = p[a + 1] - p[b + 1], dz = p[a + 2] - p[b + 2], bent = 1 - (f[a] * f[b] + f[a + 1] * f[b + 1] + f[a + 2] * f[b + 2]);
    return Math.max(0, far(u, v)) + Math.max(0, far(v, v)) + turn * bent * (dx * dx + dy * dy + dz * dz);
  };
  const mark = new Uint32Array(n), start = new Uint32Array(n + 1), limit = off * off;
  let stamp = 0;
  for (let round = 0; round < 60 && left > most; round++) {
    start.fill(0);
    for (const v of index) start[v + 1] += 1;
    for (let v = 0; v < n; v++) start[v + 1] += start[v];
    const at = start.slice(0, n), of = new Uint32Array(index.length);
    for (let i = 0; i < index.length; i++) of[at[index[i]]++] = (i / 3) | 0;
    // Every side once (a closed surface has it twice, once each way round), the cheaper way of the two.
    const count = index.length / 2, from = new Uint32Array(count), to = new Uint32Array(count), price = new Float32Array(count);
    let sides = 0;
    for (let i = 0; i < index.length && sides < count; i++) {
      const u = index[i], v = index[i % 3 === 2 ? i - 2 : i + 1];
      if (u > v) continue;
      const one = cost(u, v), other = cost(v, u), cheaper = one <= other;
      from[sides] = cheaper ? u : v; to[sides] = cheaper ? v : u; price[sides++] = Math.min(one, other);
    }
    const order = new Uint32Array(sides).map((_, i) => i).sort((a, b) => price[a] - price[b]), held = new Uint8Array(n), goes = new Int32Array(n).fill(-1);
    // Not all that could go go at once: what is dear waits until its neighbours have been looked at again.
    const wanted = Math.ceil((left - most) / 2), stop = Math.min(limit, price[order[Math.min(sides - 1, Math.max(200, Math.ceil(1.6 * wanted), Math.ceil(sides * 0.12)))]]);
    let gone = 0;
    for (const side of order) {
      if (gone >= wanted || price[side] > stop) break;
      const u = from[side], v = to[side];
      if (held[u] || held[v]) continue;
      // The two may share two neighbours and no more, or the surface would be torn or pinched.
      stamp += 1;
      for (let k = start[v]; k < start[v + 1]; k++) for (let c = 0; c < 3; c++) mark[index[3 * of[k] + c]] = stamp;
      let shared = 0, whole = true;
      const seen = new Set();
      for (let k = start[u]; k < start[u + 1] && whole; k++) {
        const t = 3 * of[k], corners = [index[t], index[t + 1], index[t + 2]];
        for (const c of corners) if (c !== u && c !== v && !seen.has(c)) { seen.add(c); if (mark[c] === stamp) shared += 1; if (held[c]) whole = false; }
        if (corners.includes(v)) continue;
        // The triangle as it would be: not turned over, nor drawn out to a needle.
        const [a, b, c] = corners.map((one) => 3 * one), [i, j, l] = corners.map((one) => 3 * (one === u ? v : one));
        const now = facing(p, a, b, c), then = facing(p, i, j, l);
        if (now[0] * then[0] + now[1] * then[1] + now[2] * then[2] <= 0.35 * now[3] * then[3] || then[3] === 0) whole = false;
        const lean = then[0] * f[3 * v] + then[1] * f[3 * v + 1] + then[2] * f[3 * v + 2];
        if (lean <= 0.2 * then[3]) whole = false;
      }
      if (!whole || shared !== 2) continue;
      goes[u] = v;
      gone += 1;
      held[u] = held[v] = 1;
      for (const c of seen) held[c] = 1;
      for (let q = 0; q < 10; q++) planes[10 * v + q] += planes[10 * u + q];
    }
    if (!gone) break;
    const next = new Uint32Array(index.length);
    let much = 0;
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [0, 1, 2].map((k) => { const v = index[t + k]; return goes[v] < 0 ? v : goes[v]; });
      if (a !== b && b !== c && a !== c) (next[much++] = a), (next[much++] = b), (next[much++] = c);
    }
    index = next.slice(0, much);
    left = much / 3;
  }
  return { ...mesh, index, triangles: left };
}

function facing(p, a, b, c) {
  const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
  const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
  return [x, y, z, sqrt(x * x + y * y + z * z)];
}
