// One net followed through a life. It is made once, on the skin of the moment where most is out, and cut down the animal's middle: the other half is its mirror.
// Every point then goes with the forms it lies on (along a loft, round it, so far out from its middle line), as much with each as it is near it, and is set
// down on the skin of the next moment. What shrinks takes its points with it; nothing is ever drawn out of a small patch.

import { Skin } from "../../src/lenses/body_field.js";
import { skinOf } from "../../src/lenses/body_mesh.js";

const { min, max, hypot, exp, sqrt, floor } = Math, STEP = 14; // body_field.js, one station of a loft

/** Where a place lies on a loft: how far off, and its station, share, side, height and how far past an end. */
const seen = { d: 0, seg: 0, t: 0, a: 0, b: 0, o: 0 };
function onLoft({ data, n }, x, y, z) {
  let best = Infinity, seg = 0, share = 0;
  for (let i = 0; i < n - 1; i++) {
    const p = i * STEP, q = p + STEP, dx = data[q] - data[p], dy = data[q + 1] - data[p + 1], dz = data[q + 2] - data[p + 2], vx = x - data[p], vy = y - data[p + 1], vz = z - data[p + 2], long = dx * dx + dy * dy + dz * dz, raw = long > 0 ? (vx * dx + vy * dy + vz * dz) / long : 0, t = raw < 0 ? 0 : raw > 1 ? 1 : raw;
    const ex = vx - t * dx, ey = vy - t * dy, ez = vz - t * dz, far = ex * ex + ey * ey + ez * ez;
    if (far < best) (best = far), (seg = i), (share = t);
  }
  const p = seg * STEP, q = p + STEP, at = (k) => data[p + k] + (data[q + k] - data[p + k]) * share, vx = x - at(0), vy = y - at(1), vz = z - at(2), a = vx * at(3) + vy * at(4) + vz * at(5), b = vx * at(6) + vy * at(7) + vz * at(8), w = max(at(9), 1e-5), h = max(b >= 0 ? at(10) : at(11), 1e-5);
  const rx = vx - a * at(3) - b * at(6), ry = vy - a * at(4) - b * at(7), rz = vz - a * at(5) - b * at(8), dx = data[q] - data[p], dy = data[q + 1] - data[p + 1], dz = data[q + 2] - data[p + 2], l = hypot(dx, dy, dz) || 1, cap = min(w, h);
  Object.assign(seen, { seg, t: share, a: a / w, b: b / h, o: (rx * dx + ry * dy + rz * dz) / l / cap });
  return (hypot(seen.a, seen.b, seen.o) - 1) * cap;
}
function fromLoft({ data }, { seg, t, a, b, o }, out) {
  const p = seg * STEP, q = p + STEP, at = (k) => data[p + k] + (data[q + k] - data[p + k]) * t, w = max(at(9), 1e-5), h = max(b >= 0 ? at(10) : at(11), 1e-5), cap = min(w, h), dx = data[q] - data[p], dy = data[q + 1] - data[p + 1], dz = data[q + 2] - data[p + 2], l = hypot(dx, dy, dz) || 1;
  for (let k = 0; k < 3; k++) out[k] = at(k) + a * w * at(3 + k) + b * h * at(6 + k) + (o * cap * [dx, dy, dz][k]) / l;
}
function onBall({ rows: r, half: [a, b, c], at }, x, y, z) {
  const vx = x - at[0], vy = y - at[1], vz = z - at[2];
  Object.assign(seen, { a: (vx * r[0] + vy * r[1] + vz * r[2]) / a, b: (vx * r[3] + vy * r[4] + vz * r[5]) / b, o: (vx * r[6] + vy * r[7] + vz * r[8]) / c });
  return (hypot(seen.a, seen.b, seen.o) - 1) * min(a, b, c);
}
function fromBall({ rows: r, half: [a, b, c], at }, { a: u, b: v, o: w }, out) { for (let k = 0; k < 3; k++) out[k] = at[k] + u * a * r[k] + v * b * r[3 + k] + w * c * r[6 + k]; }

/** Lists of the forms that count, one for each room of a grid the net lies in: asked once for all the points in it. */
class Rooms {
  constructor(skin, side) { Object.assign(this, { skin, side, lists: new Map() }); }
  of(x, y, z) {
    const { side, lists } = this, i = floor(x / side), j = floor(y / side), k = floor(z / side), key = (i + 512) * 1048576 + (j + 512) * 1024 + k + 512;
    let list = lists.get(key);
    if (!list) lists.set(key, (list = this.skin.near((i + 0.5) * side, (j + 0.5) * side, (k + 0.5) * side, side, 1.5 * side)));
    return list;
  }
}

/** The half of a mirrored net on its positive side, cut along the middle: points on the cut lie on it. */
export function halved({ position, index }) {
  const half = [], place = new Map(), cuts = new Map(), faces = [], P = (i) => [position[3 * i], position[3 * i + 1], position[3 * i + 2]];
  const EPS = 1e-3, on = (i) => position[3 * i + 2] > EPS, keep = (i) => { if (!place.has(i)) { const p = P(i); if (!on(i)) p[2] = 0; place.set(i, half.length / 3); half.push(...p); } return place.get(i); };
  const near = (i) => Math.abs(position[3 * i + 2]) <= EPS;
  const cut = (i, j) => { const key = i < j ? `${i} ${j}` : `${j} ${i}`; if (!cuts.has(key)) { const a = P(i), b = P(j), t = a[2] / (a[2] - b[2]); cuts.set(key, half.length / 3); half.push(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), 0); } return cuts.get(key); };
  for (let f = 0; f < index.length; f += 3) {
    const c = [index[f], index[f + 1], index[f + 2]], up = c.map(on), n = up.filter(Boolean).length;
    if (!n) continue;
    if (n === 3) { faces.push(...c.map(keep)); continue; }
    const ring = [];
    for (let k = 0; k < 3; k++) { const i = c[k], j = c[(k + 1) % 3]; if (up[k] || near(i)) ring.push(keep(i)); if (up[k] !== up[(k + 1) % 3] && !near(i) && !near(j)) ring.push(cut(i, j)); }
    for (let k = 1; k + 1 < ring.length; k++) if (new Set([ring[0], ring[k], ring[k + 1]]).size === 3) faces.push(ring[0], ring[k], ring[k + 1]);
  }
  return { position: Float64Array.from(half), index: Uint32Array.from(faces) };
}

/** Short edges of a net drawn together, so that no sliver is left where it was cut. */
export function welded({ position, index }, least) {
  const n = position.length / 3, to = Int32Array.from({ length: n }, (_, i) => i), root = (i) => { while (to[i] !== i) i = to[i] = to[to[i]]; return i; };
  const far = (a, b) => hypot(position[3 * a] - position[3 * b], position[3 * a + 1] - position[3 * b + 1], position[3 * a + 2] - position[3 * b + 2]), seam = (i) => position[3 * i + 2] === 0;
  for (let f = 0; f < index.length; f += 3) for (let k = 0; k < 3; k++) {
    let a = root(index[f + k]), b = root(index[f + ((k + 1) % 3)]);
    if (a === b || far(a, b) >= least) continue;
    if (seam(b) && !seam(a)) [a, b] = [b, a];
    to[b] = a;
  }
  const place = new Int32Array(n).fill(-1), out = [], faces = [];
  for (let f = 0; f < index.length; f += 3) {
    const c = [0, 1, 2].map((k) => root(index[f + k]));
    if (new Set(c).size < 3) continue;
    faces.push(...c.map((i) => { if (place[i] < 0) { place[i] = out.length / 3; out.push(position[3 * i], position[3 * i + 1], position[3 * i + 2]); } return place[i]; }));
  }
  return { position: Float64Array.from(out), index: Uint32Array.from(faces) };
}

const beside = (index, n) => { const sets = Array.from({ length: n }, () => new Set()); for (let f = 0; f < index.length; f += 3) for (let k = 0; k < 3; k++) { const a = index[f + k], b = index[f + ((k + 1) % 3)]; sets[a].add(b); sets[b].add(a); } return sets.map((s) => Uint32Array.from(s)); };

/** One net carried from the forms `was` to the forms `now` (skins of the same parts), and set down on them. */
export function carried(net, was, now, { side, even = 0.12, turns = 2, spread = 0, seam }) {
  const { position: P } = net, n = P.length / 3, out = new Float64Array(P.length), rooms = new Rooms(was, side), here = new Rooms(now, side), p = [0, 0, 0], own = new Map(now.solid.map((part, i) => [was.solid[i], part])), ds = new Float64Array(32), px = new Float64Array(96);
  for (let v = 0; v < n; v++) {
    const x = P[3 * v], y = P[3 * v + 1], z = P[3 * v + 2];
    let m = 0, least = Infinity;
    for (const { part } of rooms.of(x, y, z)) {
      if (part.press || part.carve || own.get(part) === undefined) continue;
      const d = part.type === 1 ? onBall(part, x, y, z) : onLoft(part, x, y, z);
      (part.type === 1 ? fromBall : fromLoft)(own.get(part), seen, p);
      ds[m] = d; px.set(p, 3 * m); least = min(least, d); m++;
    }
    if (!m) { out.set([x, y, z], 3 * v); continue; }
    let sum = 0, sx = 0, sy = 0, sz = 0;
    for (let k = 0; k < m; k++) { const w = exp(-(ds[k] - least) / (0.12 * side)); sum += w; sx += w * px[3 * k]; sy += w * px[3 * k + 1]; sz += w * px[3 * k + 2]; }
    out[3 * v] = sx / sum; out[3 * v + 1] = sy / sum; out[3 * v + 2] = seam[v] ? 0 : max(0, sz / sum);
  }
  settle(out, here, net, { even, turns, spread, seam, side });
  return { ...net, position: out };
}

const face = [0, 0, 0];
/** Places brought onto the skin, evened a little along it between. */
function settle(P, rooms, { round, index }, { even, turns, spread = 0, seam, side }) {
  const n = P.length / 3, { skin } = rooms, e = 0.02 * side, N = new Float32Array(P.length);
  const onto = (v, times) => {
    for (let k = 0; k < times; k++) {
      const x = P[3 * v], y = P[3 * v + 1], z = P[3 * v + 2], list = rooms.of(x, y, z), d = skin.at(x, y, z, list);
      let gx = skin.at(x + e, y, z, list) - d, gy = skin.at(x, y + e, z, list) - d, gz = seam[v] ? 0 : skin.at(x, y, z + e, list) - d;
      const g = hypot(gx, gy, gz) || 1, go = max(-0.3 * side, min(0.3 * side, d / max(g / e, 0.3)));
      gx /= g; gy /= g; gz /= g; N[3 * v] = gx; N[3 * v + 1] = gy; N[3 * v + 2] = gz;
      P[3 * v] = x - gx * go; P[3 * v + 1] = y - gy * go; P[3 * v + 2] = seam[v] ? 0 : max(0, z - gz * go);
    }
  };
  for (let v = 0; v < n; v++) onto(v, 1);
  // Where much of the net lies gathered (a tail and legs that are not there yet), it flows out along the skin until its triangles are about as large as their fellows:
  // each place goes toward the middle of the triangles round it, a larger one drawing more.
  const sum = new Float64Array(P.length), much = new Float64Array(n);
  for (let turn = 1; turn <= spread; turn++) {
    sum.fill(0); much.fill(0);
    for (let f = 0; f < index.length; f += 3) {
      const a = 3 * index[f], b = 3 * index[f + 1], c = 3 * index[f + 2], ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], wx = P[c] - P[a], wy = P[c + 1] - P[a + 1], wz = P[c + 2] - P[a + 2];
      const big = hypot(uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx) + 1e-9, mx = (big * (P[a] + P[b] + P[c])) / 3, my = (big * (P[a + 1] + P[b + 1] + P[c + 1])) / 3, mz = (big * (P[a + 2] + P[b + 2] + P[c + 2])) / 3;
      for (const v of [a, b, c]) { sum[v] += mx; sum[v + 1] += my; sum[v + 2] += mz; much[v / 3] += big; }
    }
    for (let v = 0; v < n; v++) {
      const i = 3 * v, w = much[v]; if (!w) continue;
      const x = sum[i] / w - P[i], y = sum[i + 1] / w - P[i + 1], z = seam[v] ? 0 : sum[i + 2] / w - P[i + 2], off = x * N[i] + y * N[i + 1] + z * N[i + 2];
      P[i] += 0.6 * (x - off * N[i]); P[i + 1] += 0.6 * (y - off * N[i + 1]); if (!seam[v]) P[i + 2] = max(0, P[i + 2] + 0.6 * (z - off * N[i + 2]));
    }
    if (turn % 15 === 0 || turn === spread) for (let v = 0; v < n; v++) onto(v, 1);
  }
  for (let turn = 0; turn < turns; turn++) {
    const Q = P.slice();
    for (let v = 0; v < n; v++) {
      const near = round[v]; let x = 0, y = 0, z = 0, m = 0;
      for (const u of near) { if (seam[v] && !seam[u]) continue; x += Q[3 * u]; y += Q[3 * u + 1]; z += Q[3 * u + 2]; m++; }
      if (!m) continue;
      x = x / m - Q[3 * v]; y = y / m - Q[3 * v + 1]; z = seam[v] ? 0 : z / m - Q[3 * v + 2];
      const off = x * N[3 * v] + y * N[3 * v + 1] + z * N[3 * v + 2];
      P[3 * v] += even * (x - off * N[3 * v]); P[3 * v + 1] += even * (y - off * N[3 * v + 1]); P[3 * v + 2] = seam[v] ? 0 : max(0, P[3 * v + 2] + even * (z - off * N[3 * v + 2]));
    }
    for (let v = 0; v < n; v++) onto(v, 1);
  }
  void face;
}

/** What the drawing needs at each place besides: the way the skin faces, by its slope; how shut in it is and how thin. */
export function dressed({ position: P }, skin, { side, reach, through }) {
  const n = P.length / 3, normal = new Float32Array(3 * n), marks = new Float32Array(2 * n), rooms = new Rooms(skin, side), far = reach * skin.size, deep = through * skin.size, wide = new Rooms(skin, max(far, side)), e = 0.03 * side;
  for (let v = 0; v < n; v++) {
    const x = P[3 * v], y = P[3 * v + 1], z = P[3 * v + 2], list = rooms.of(x, y, z);
    let gx = skin.at(x + e, y, z, list) - skin.at(x - e, y, z, list), gy = skin.at(x, y + e, z, list) - skin.at(x, y - e, z, list), gz = z === 0 ? 0 : skin.at(x, y, z + e, list) - skin.at(x, y, z - e, list);
    const g = hypot(gx, gy, gz) || 1; gx /= g; gy /= g; gz /= g;
    normal.set([gx, gy, gz], 3 * v);
    const all = wide.of(x, y, z); let thin = 0;
    for (let s = 1; s <= 3; s++) { const off = (deep * s) / 3; thin += max(0, min(1, (skin.at(x - gx * off, y - gy * off, z - gz * off, all) + off) / (1.4 * off))) / 3; }
    marks[2 * v] = skin.openAt(x, y, z, gx, gy, gz, far, all); marks[2 * v + 1] = thin;
  }
  return { normal, marks };
}

/** How a net fares at a moment beside the one it was made at: triangles turned over against the skin, and edges drawn out over four times or their fellows' length. */
export function fares({ position: P, index }, normal) {
  let turned = 0, turnedArea = 0, area = 0, stretched = 0;
  for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [3 * index[f], 3 * index[f + 1], 3 * index[f + 2]], u = [0, 1, 2].map((k) => P[b + k] - P[a + k]), w = [0, 1, 2].map((k) => P[c + k] - P[a + k]), m = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], big = hypot(...m) / 2;
    const up = m[0] * (normal[a] + normal[b] + normal[c]) + m[1] * (normal[a + 1] + normal[b + 1] + normal[c + 1]) + m[2] * (normal[a + 2] + normal[b + 2] + normal[c + 2]);
    area += big; if (up < 0) (turned += 1), (turnedArea += big);
    const long = max(hypot(...u), hypot(...w), hypot(...[0, 1, 2].map((k) => P[c + k] - P[b + k]))); if (long > 0 && (long * long) / (2 * big + 1e-9) > 16) stretched += 1;
  }
  return { turned, turned_share: turnedArea / area, slivers: stretched, area };
}
/** What the skin holds, from its closed half. */
export function volume({ position: P, index }) { let six = 0; for (let f = 0; f < index.length; f += 3) { const [a, b, c] = [3 * index[f], 3 * index[f + 1], 3 * index[f + 2]]; six += P[a] * (P[b + 1] * P[c + 2] - P[b + 2] * P[c + 1]) + P[a + 1] * (P[b + 2] * P[c] - P[b] * P[c + 2]) + P[a + 2] * (P[b] * P[c + 1] - P[b + 1] * P[c]); } return six / 3; }

/**
 * A skin followed through a life. `entryAt(s)`: its entry of forms at a second; `made`: the second its net is made at; `keys`: the seconds it is kept at; `steps`:
 * into how many it goes from one to the next at least; `spread(s)`: how many times it is let flow out at a step there. Gives { index, keys: [{ s, position, normal, marks, fares }] }.
 */
export function followed(entryAt, { made, keys, cells, reach, through, apart = 0.35, even, spread = () => 0, log = null }) {
  const skins = new Map(), at = (s) => { if (!skins.has(s)) { const { forms, join } = entryAt(s); skins.set(s, skinOf({ forms, join })); } return skins.get(s); };
  const first = at(made), side = (first.size / cells) * 4, whole = halved(first.mesh({ cells, reach: 0.001, through: 0.001 })), start = welded(whole, 0.32 * (first.size / cells)), n = start.position.length / 3;
  const net = { ...start, round: beside(start.index, n) }, seam = Uint8Array.from({ length: n }, (_, i) => (start.position[3 * i + 2] === 0 ? 1 : 0)), kept = new Map(), how = { side, seam, even };
  settle(net.position, new Rooms(first, side), net, { even: 0.2, turns: 3, seam, side });
  const walk = (list) => { let now = net, s0 = made; for (const s of list) { const parts = max(1, Math.ceil(Math.abs(s - s0) / apart)); for (let k = 1; k <= parts; k++) { const a = s0 + ((s - s0) * (k - 1)) / parts, b = s0 + ((s - s0) * k) / parts; now = carried(now, at(a), at(b), { ...how, spread: spread(b) }); } kept.set(s, now); s0 = s; for (const old of [...skins.keys()]) if (old !== s && old !== made) skins.delete(old); } };
  walk(keys.filter((s) => s >= made)); walk(keys.filter((s) => s < made).reverse());
  return { index: start.index, seam, keys: keys.map((s) => { const own = kept.get(s), more = dressed(own, at(s), { side, reach, through }), told = { ...fares(own, more.normal), volume: volume(own) }; log?.(s, told); return { s, position: own.position, ...more, fares: told }; }) };
}
void sqrt; void Skin;
