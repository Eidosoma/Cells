// The shapes of the frog's life, made ready: one net for each part, and its points at each key moment (src/lenses/life_file.js says what a file holds).
//
//   packLife(adult, grain)     a file's bytes, from the adult's forms (data/species/bodies/xenopus.json) and the life's (life_forms.mjs)
//
//   node tools/lib/life_files.mjs ADULT.json GRAIN OUT     makes one (what body_files.mjs runs for a life's name)

import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { meshTubes, meshWeb, skinOf } from "../../src/lenses/body_mesh.js";
import { COLUMNS, FACE, LIFE_FORMAT, MAGIC, MARK, beforeOf, readLife } from "../../src/lenses/life_file.js";
import { packedCuts, cutsOf } from "./life_cells.mjs";
import { AT, BALL, bluntOf, fleshOf, lifeOf } from "./life_forms.mjs";
import { followed } from "./life_track.mjs";

const HERE = fileURLToPath(import.meta.url), { max, min, sin, cos, PI, hypot, round, pow } = Math;
/** How fine a net is at a grain: a skin's grid, the sides and steps of a thread, a web, a fin, a ball. */
const GRAIN = {
  standard: { embryo: 150, flows: 240, body: 170, foot: 100, sides: 8, run: 2, along: 24, across: 8, fin: [44, 7], ball: 10 },
  fine: { embryo: 230, flows: 600, body: 250, foot: 170, sides: 12, run: 3, along: 40, across: 14, fin: [88, 12], ball: 16 },
};
const STEP = 0.025; // of a place, in the forms' units
const smooth = (a, b, x) => { const t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** The way a net's points face, by its triangles. */
function facing(position, index) {
  const normal = new Float32Array(position.length);
  for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [3 * index[f], 3 * index[f + 1], 3 * index[f + 2]], u = [0, 1, 2].map((k) => position[b + k] - position[a + k]), w = [0, 1, 2].map((k) => position[c + k] - position[a + k]), n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    for (const at of [a, b, c]) for (let k = 0; k < 3; k++) normal[at + k] += n[k];
  }
  for (let i = 0; i < normal.length; i += 3) { const l = hypot(normal[i], normal[i + 1], normal[i + 2]); if (l > 1e-12) for (let k = 0; k < 3; k++) normal[i + k] /= l; else normal[i + 2] = 1; }
  return normal;
}
/** A mesh of body_mesh.js as this file takes it. */
const plain = ({ position, normal, marks, index }) => ({ position, normal, index, marks: Float32Array.from({ length: marks.length / 2 }, (_, i) => marks[4 * (i >> 1) + (i & 1)]) });

/** Half a ball's surface twice over: a whole ball, its points the same at every size. */
function ballNet({ at, size }, many) {
  const position = [], index = [], cols = 2 * many, normal = [];
  for (let i = 0; i <= many; i++) for (let j = 0; j < cols; j++) { const p = (PI * i) / many, q = (2 * PI * j) / cols, v = [sin(p) * cos(q), sin(p) * sin(q), cos(p)]; position.push(...v.map((x, k) => at[k] + size[k] * x)); const n = v.map((x, k) => x / size[k]), l = hypot(...n); normal.push(...n.map((x) => x / l)); }
  for (let i = 0; i < many; i++) for (let j = 0; j < cols; j++) { const a = i * cols + j, b = i * cols + ((j + 1) % cols), c = a + cols, d = b + cols; if (i) index.push(a, c, b); if (i + 1 < many) index.push(b, c, d); }
  const n = position.length / 3;
  return { position, normal, index, marks: Float32Array.from({ length: 2 * n }, (_, i) => (i & 1 ? 0.2 : 1)) };
}

/** One edge of the tail's fin, its half on this side: from inside the tail's flesh to its rim, which lies on the middle. `up`: 1 the upper, -1 the lower. */
function finNet({ s, fin, tail }, [along, across], up) {
  const high = 0.01 + (up > 0 ? fin.top : fin.low) * smooth(27.8, 29.6, s), // from nothing: what has it is first drawn at 28 seconds
     start = fin.from + (up > 0 ? 0 : 0.1 * tail.long), end = tail.x + (1.035 - 0.07 * min(1, 3 * bluntOf(tail.tip))) * tail.long, position = [], index = [], marks = [], cols = across + 1;
  for (let i = 0; i <= along; i++) {
    const f = i / along, x = start + (end - start) * (1 - pow(1 - f, 1.25)), past = (x - tail.x) / tail.long, g = min(1, max(0, past)), flesh = fleshOf(tail, g)[1] * (1 - smooth(0.985, 1.03, past)), mid = tail.y + 0.02 * tail.long * g;
    const rise = high * smooth(0, 0.42, f) * pow(max(0, 1 - pow(f, 3.2)), 0.75), deep = min(0.4 * flesh, 0.6 * high + 0.01);
    for (let j = 0; j <= across; j++) { const v = j / across, y = mid + up * (flesh - deep + (rise + deep) * v), thick = min(1.5, 0.12 * high + 0.02) * pow(1 - v, 0.7) * (1 - 0.6 * f); position.push(x + 0.10 * rise * v, y, thick); marks.push(0.75 + 0.25 * v, 0.95); }
  }
  for (let i = 0; i < along; i++) for (let j = 0; j < across; j++) { const a = i * cols + j, b = a + 1, c = a + cols, d = c + 1; if (up > 0) index.push(a, c, b, b, c, d); else index.push(a, b, c, b, d, c); }
  return { position, index, marks: Float32Array.from(marks), normal: facing(position, index) };
}
const barbelNet = ({ barbel }, grain) => { const l = max(0.02, barbel), r = min(0.55, 0.12 * l); return plain(meshTubes([{ points: [[4.4, 7.4, 11.4, r], [3 - 0.1 * l, 6.8, 11.4 + 0.42 * l, 0.8 * r], [2 + 0.12 * l, 6.0, 11.4 + 0.82 * l, 0.55 * r], [3 + 0.4 * l, 5.4, 11.4 + 1.05 * l, 0.25 * r]], thin: 0.6 }], grain)); };

// What shows through a tadpole's clear skin. Which parts there are, and when, is from published descriptions (docs/XENOPUS.md); their places and shapes are the picture's.
const rowAt = (rows, x) => { const i = max(0, min(rows.length - 2, rows.findLastIndex((row) => row[0] <= x))), a = rows[i], b = rows[i + 1], t = min(1, max(0, (x - a[0]) / (b[0] - a[0] || 1))); return a.map((v, k) => v + (b[k] - v) * t); };
/** The flesh round a place along the animal, in its trunk or its tail: { y: its middle, w, h: half width and half height }. */
function fleshAt({ trunk, tail }, x) {
  const row = rowAt(trunk, min(x, 124)), g = min(1, max(0, (x - tail.x) / tail.long)), into = smooth(98, 122, x), [w, h] = fleshOf(tail, g), mid = tail.y + 0.02 * tail.long * g;
  return { y: (row[1] + 0.22 * row[4]) * (1 - into) + mid * into, w: row[3] * (1 - into) + w * into, h: 0.62 * row[4] * (1 - into) + h * into };
}
const endOf = ({ tail }) => max(118, tail.x + 0.975 * tail.long);
const gone = (m) => 1 - smooth(AT.out, AT.stump, m.s); // the larva's own parts go as the tail does
const rod = (points, thin = 0.5) => [{ points, thin }];
function notochord(m) { const end = endOf(m), much = gone(m); return rod(Array.from({ length: 13 }, (_, i) => { const f = i / 12, x = 27 + (end - 27) * f, { y, h } = fleshAt(m, x); return [x, y, 0, max(0.03, much * min(0.3 * h, 3.4) * pow(1 - f, 0.35) + 0.02)]; })); }
const BRAIN = [[0, 2.2], [4, 4.0], [9, 3.1], [15, 4.7], [22, 3.7], [31, 2.6]];
function cord(m) { const end = endOf(m), much = gone(m), points = BRAIN.map(([x, r]) => [9 + x, fleshAt(m, max(20, 9 + x)).y + 3.6 - (x < 5 ? 2.4 - 0.4 * x : 0), 0, max(0.03, r * much)]); for (let i = 1; i <= 10; i++) { const f = i / 10, x = 40 + (end - 40) * f, { y, h } = fleshAt(m, x); points.push([x, y + min(0.3 * h, 3.4) + min(0.24 * h, 2.2), 0, max(0.03, much * min(0.2 * h, 1.9))]); } return rod(points); }
/** The gut: first the yolk's own thick rod, then longer and thinner, laid in a double coil (NF 41 to 46). */
function gut(m) {
  const coil = smooth(34.4, AT.feeding + 0.6, m.s) * (1 - 0.5 * smooth(AT.arms, AT.tail, m.s)), much = gone(m), lean = 1 - 0.45 * smooth(AT.tadpole, 34, m.s), N = 46, tilt = 0.6 * smooth(34, 35.4, m.s) * (1 - smooth(AT.feeding, 37.4, m.s)); // it grows leaner first, and then winds, its loops laid over while they form
  return rod(Array.from({ length: N }, (_, i) => {
    const f = i / (N - 1), x = 42 + 74 * f, row = rowAt(m.trunk, x), fat = 0.56 * min(row[3], row[5]) * smooth(-0.08, 0.34, f) * (1 - 0.72 * smooth(0.55, 1, f)), low = row[1] - 0.36 * row[5] + 3 * f;
    const inward = min(1, max(0, (f - 0.1) / 0.42)), outward = min(1, max(0, (f - 0.52) / 0.38)), turn = 2.4 * 2 * PI * (f < 0.52 ? inward : 1 - outward) + (f < 0.52 ? 0 : PI) * smooth(0.49, 0.56, f) + PI, wide = f < 0.52 ? 1 - 0.8 * inward : 0.2 + 0.8 * outward, belly = rowAt(m.trunk, 66), R = 0.66 * belly[3], away = smooth(0, 0.1, f) * (1 - smooth(0.9, 1, f));
    const cx = 67 + 1.25 * R * wide * cos(turn), cz = R * wide * sin(turn), cy = belly[1] - 0.42 * belly[5] - (f > 0.5 ? 6.4 * smooth(0.49, 0.56, f) : 0), at = [cx * away + x * (1 - away), cy * away + low * (1 - away), cz * away];
    return [x + (at[0] - x) * coil, low + (at[1] - low) * coil + tilt * R * wide * away * cos(turn), at[2] * coil, max(0.03, much * max(1.5, lean * fat + (2.7 - lean * fat) * min(1, 3 * coil)))];
  }), 0.6);
}
/** The rings of a thread that winds, moment after moment: each is the last one's, turned only as far as its way has turned, so that no ring closes up between two moments. */
function rolled(nets, sides) {
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = (v) => { const l = hypot(...v) || 1; return v.map((c) => c / l); }, rows = Math.floor(nets[0].position.length / 3 / sides);
  let last = null;
  for (const net of nets) {
    const { position: P, index } = net, now = [];
    for (let r = 0; r < rows; r++) {
      const at = (j, k) => P[3 * (r * sides + (j % sides)) + k], c = [0, 1, 2].map((k) => { let sum = 0; for (let j = 0; j < sides; j++) sum += at(j, k); return sum / sides; });
      let out = Array.from({ length: sides }, (_, j) => [0, 1, 2].map((k) => at(j, k) - c[k])); const radius = hypot(...out[0]), way = unit(cross(out[0], out[Math.max(1, Math.floor(sides / 4))]));
      if (last) {
        const { way: a, out: had } = last[r], v = cross(a, way), turn = a[0] * way[0] + a[1] * way[1] + a[2] * way[2];
        out = had.map((d) => { const x = cross(v, d), y = cross(v, x); return unit(d.map((q, k) => q + x[k] + y[k] / max(1e-3, 1 + turn))).map((q) => q * radius); });
        out.forEach((d, j) => d.forEach((q, k) => { P[3 * (r * sides + j) + k] = c[k] + q; }));
      }
      now.push({ way, out: out.map(unit) });
    }
    last = now;
    net.normal = facing(P, index);
  }
  return nets;
}
function heartNets(m, grain) {
  const row = rowAt(m.trunk, 33), s = 0.24 * min(row[3], row[5]) * (0.35 + 0.65 * smooth(AT.bean, AT.tadpole, m.s)) * gone(m) + 0.02, x = 34, y = row[1] - 0.6 * row[5], loop = smooth(AT.bud, AT.tadpole, m.s);
  return [ballNet({ at: [x - 0.5 * s, y - 0.25 * s, 0.4 * s * loop], size: [1.05 * s, 0.9 * s, 0.95 * s] }, grain.ball), ballNet({ at: [x + 0.95 * s, y + 0.55 * s, -0.45 * s * loop], size: [0.72 * s, 0.66 * s, 0.8 * s] }, grain.ball), plain(meshTubes(rod([[x - 0.9 * s, y, 0.5 * s * loop, 0.42 * s], [x - 1.7 * s, y + 0.6 * s, 0.2 * s, 0.36 * s], [x - 2.0 * s, y + 1.5 * s, 0, 0.26 * s]]), { ...grain, sides: 8, run: 3 }))];
}
const BLOCKS = 24;
const blocks = (m) => { const end = endOf(m), much = gone(m), start = 37; return Array.from({ length: BLOCKS }, (_, i) => { const f = (i + 0.5) / BLOCKS, x = start + (end - start) * f, wide = (end - start) / BLOCKS, { y, w, h } = fleshAt(m, x), r = max(0.02, much * min(0.40 * wide, 0.5 * h)); return { points: [-0.84, -0.46, 0, 0.46, 0.86].map((v) => [x + 0.62 * h * Math.abs(v) - 0.2 * h, y + v * h, 0.76 * w * Math.sqrt(1 - 0.86 * v * v), r * (1 - 0.45 * v * v)]), thin: 0.6 }; }); };
const gills = (m) => [25, 29.5, 34].map((x, i) => { const row = rowAt(m.trunk, x), much = gone(m) * smooth(AT.bud, AT.tadpole + 1, m.s); return { points: [0.25, -0.05, -0.38, -0.66].map((v, k) => [x + 1.6 * k - 0.5 * k * k, row[1] + v * row[5], 0.72 * row[3] * Math.sqrt(1 - v * v) * (1 - 0.06 * i), max(0.02, 1.15 * much)]), thin: 0.8 }; });
/** Nets joined into one. */
function together(nets) {
  const out = { position: [], normal: [], marks: [], index: [] };
  for (const net of nets) { const first = out.position.length / 3; for (const key of ["position", "normal", "marks"]) for (const v of net[key]) out[key].push(v); for (const i of net.index) out.index.push(i + first); }
  return out;
}

/**
 * The parts that are the same net at every moment by the way they are made: { name, kind, of, net(m) }. `from`, `to`: the seconds between which there is
 * something of it to see. `whole`: it has no twin on the other side.
 */
const threads = (paths, thin) => paths.map((points) => ({ points, thin }));
const PARTS = [
  { name: "toes", kind: "skin", of: "organ", from: AT.feeding, net: (m, grain) => plain(meshTubes(threads(m.toes, 0.35), grain)) },
  { name: "claws", kind: "horn", of: "organ", from: AT.legs, net: (m, grain) => plain(meshTubes(threads(m.claws, 0.35), grain)) },
  { name: "fingers", kind: "skin", of: "body", from: AT.buds, net: (m, grain) => plain(meshTubes(threads(m.fingers, 0.35), grain)) },
  { name: "eyes", kind: "eye", of: "body", from: AT.closed, net: (m, grain) => ballNet({ at: m.eyes[0], size: m.eyes[1] }, grain.ball) },
  ...[0, 1, 2, 3].map((i) => ({ name: `web ${i + 1}`, kind: "blade", of: "organ", from: AT.feeding, net: (m, grain) => outward(plain(meshWeb(m.webs[i], grain))) })),
  { name: "fin", kind: "blade", of: "body", from: 28, to: AT.froglet, net: (m, grain) => finNet(m, grain.fin, 1) },
  { name: "lower fin", kind: "blade", of: "body", from: 28, to: AT.froglet, net: (m, grain) => finNet(m, grain.fin, -1) },
  { name: "barbels", kind: "skin", of: "body", from: 34, to: AT.froglet, net: barbelNet },
  { name: "notochord", kind: "inside", of: "larva", from: AT.closed, to: AT.stump, whole: true, net: (m, grain) => plain(meshTubes(notochord(m), { ...grain, sides: grain.sides + 4 })) },
  { name: "brain and cord", kind: "organ", of: "larva", from: AT.closed, to: AT.stump, whole: true, net: (m, grain) => plain(meshTubes(cord(m), { ...grain, sides: grain.sides + 4 })) },
  { name: "gut", kind: "inside", of: "larva", from: AT.closed, to: AT.stump, whole: true, winds: 2, net: (m, grain) => plain(meshTubes(gut(m), { ...grain, sides: grain.sides + 2 })) },
  { name: "heart", kind: "organ", of: "larva", from: AT.bean, to: AT.stump, whole: true, net: (m, grain) => together(heartNets(m, grain)) },
  { name: "muscle blocks", kind: "inside", of: "larva", from: AT.closed, to: AT.stump, net: (m, grain) => plain(meshTubes(blocks(m), { ...grain, run: max(1, grain.run - 1) })) },
  { name: "gills", kind: "inside", of: "larva", from: AT.bud, to: AT.stump, net: (m, grain) => plain(meshTubes(gills(m), grain)) },
];
/** A web with both faces looking outward (body_files.js, `outward`). */
function outward(mesh) {
  const { position, normal, index } = mesh, half = position.length / 2; let sum = 0;
  for (let i = 0; i < half; i++) sum += (normal[i] - normal[half + i]) * (position[i] - position[half + i]);
  if (sum >= 0) return mesh;
  const turned = index.slice(); for (let t = 0; t < turned.length; t += 3) [turned[t + 1], turned[t + 2]] = [turned[t + 2], turned[t + 1]];
  return { ...mesh, index: turned, normal: normal.map((v) => -v) };
}

/** The seconds each net is kept at. The dark embryo and the clear animal are two nets on one skin: the first is made when its tail has begun, the other when most is out, legs and long tail; the first gives way as the skin clears. */
const KEYS = { embryo: [20, 21, 22, 23.2, 24.4, 25.6, 26.3, 27, 28, 29, 30.5, 32], animal: [28, 29, 30.5, 32, 34, 35, 36, 37.5, 39, 40.8, 42.5, 43.8, 45.2, 46.4, 47.6, 48.8, 50, 51, 52, 53, 54, 57, 60] };
const MADE = { embryo: 29, animal: 48 };

/** The first moment is the egg's own ball, to the last figure: there one net takes the other's place. */
function rounded({ position, normal, marks }) {
  for (let i = 0; i < position.length; i += 3) { const v = [position[i] - BALL.x, position[i + 1] - BALL.y, position[i + 2]], l = hypot(...v) || 1; v.forEach((c, k) => { normal[i + k] = c / l; position[i + k] = (c / l) * BALL.r + [BALL.x, BALL.y, 0][k]; }); }
  for (let i = 0; i < marks.length; i += 2) (marks[i] = 1), (marks[i + 1] = 0.1);
}

/** How far a larva's parts stay under its skin, in the forms' units (less where the tail is thin). */
const UNDER = 0.7;
/** A net drawn in until it lies within the skin of its moment. */
function within(net, skin) {
  const P = net.position, e = 0.05;
  for (let i = 0; i < P.length; i += 3) for (let turn = 0; turn < 5; turn++) {
    const [x, y, z] = [P[i], P[i + 1], P[i + 2]], out = skin.at(x, y, z) + UNDER * (1 - 0.7 * smooth(120, 260, x));
    if (out <= 0.01) break;
    const g = [skin.at(x + e, y, z) - skin.at(x - e, y, z), skin.at(x, y + e, z) - skin.at(x, y - e, z), skin.at(x, y, z + e) - skin.at(x, y, z - e)], l = hypot(...g) || 1;
    for (let k = 0; k < 3; k++) P[i + k] -= (g[k] / l) * out;
  }
  return net;
}

/** The way a skin's points face, as its own triangles lie: a skin with limbs' first beginnings under it is smooth, where its field is not. `much`: how far it goes by them;
 *  `more(s, x)`: where its triangles lie gathered and the light would show each row of them, how much of a wider evening it takes there. */
function smoothed({ index, keys }, much, more = null) {
  const beside = Array.from({ length: keys[0].position.length / 3 }, () => new Set());
  for (let f = 0; f < index.length; f += 3) for (let k = 0; k < 3; k++) { beside[index[f + k]].add(index[f + ((k + 1) % 3)]); beside[index[f + ((k + 1) % 3)]].add(index[f + k]); }
  for (const key of keys) {
    const part = much(key.s); if (part <= 0) continue;
    const { position: P } = key, own = facing(P, index), N = key.normal, middle = (n) => { for (let i = 2; i < n.length; i += 3) if (P[i] === 0) n[i] = 0; return n; };
    middle(own); // the other half is this one's mirror
    const round = middle(Float32Array.from(own));
    beside.forEach((others, i) => { for (const j of others) for (let k = 0; k < 3; k++) round[3 * i + k] += own[3 * j + k] * (P[3 * i + 2] === 0 && k === 2 ? 0 : 1); });
    if (more) for (let turn = 0; turn < 8; turn++) {
      const was = Float32Array.from(round);
      beside.forEach((others, i) => { const w = more(key.s, P[3 * i]); if (w <= 0) return; const l = hypot(was[3 * i], was[3 * i + 1], was[3 * i + 2]) || 1, sum = [0, 1, 2].map((k) => was[3 * i + k] / l); for (const j of others) { const m = hypot(was[3 * j], was[3 * j + 1], was[3 * j + 2]) || 1; for (let k = 0; k < 3; k++) sum[k] += (was[3 * j + k] / m) * (P[3 * i + 2] === 0 && k === 2 ? 0 : 1); } const a = hypot(...sum) || 1; for (let k = 0; k < 3; k++) round[3 * i + k] = (was[3 * i + k] / l) * (1 - w) + (sum[k] / a) * w; });
      middle(round);
    }
    for (let i = 0; i < N.length; i += 3) { const a = hypot(round[i], round[i + 1], round[i + 2]) || 1, v = [0, 1, 2].map((k) => (round[i + k] / a) * part + N[i + k] * (1 - part)), l = hypot(...v) || 1; for (let k = 0; k < 3; k++) N[i + k] = v[k] / l; }
  }
}

/** The end of a tail that is still a bud, laid on its own form: a round end so blunt is more than the field's steps follow, and they leave a thorn on it. Each place goes along the line from the bud's middle. */
function domed({ keys }, at) {
  for (const { s, position: P } of keys) {
    const { tail } = at.get(s), end = tail.x + tail.long, f0 = 0.6, x0 = tail.x + f0 * tail.long;
    if (bluntOf(tail.tip) < 0.2 || end < 123) continue;
    const out = (x, y, z) => { const f = (x - tail.x) / tail.long; if (f >= 1) return 1; const [w, h] = fleshOf(tail, f); return hypot((y - tail.y - 0.02 * tail.long * f) / h, z / w) - 1; };
    for (let i = 0; i < P.length; i += 3) {
      const much = smooth(end - 8, end - 4, P[i]); if (!much) continue;
      const from = [x0, tail.y + 0.02 * tail.long * f0, 0], to = [0, 1, 2].map((k) => P[i + k] - from[k]); let a = 0, b = 2;
      for (let turn = 0; turn < 24; turn++) { const m = (a + b) / 2; if (out(...from.map((v, k) => v + m * to[k])) > 0) b = m; else a = m; }
      for (let k = 0; k < 3; k++) P[i + k] += much * (from[k] + a * to[k] - P[i + k]);
    }
  }
}

/** Everything of the life at a grain: { sets: [{ name, keys, pieces: [{ name, kind, of, index, keys: [{ position, normal, marks }] }] }], sizes }. */
export function lifeNets(adult, grainName, { log = null } = {}) {
  const life = lifeOf(adult), grain = GRAIN[grainName], every = [...new Set(Object.values(KEYS).flat())].sort((a, b) => a - b), at = new Map(every.map((s) => [s, life.at(s)]));
  const skin = (set, name, cells, spread = () => 0) => { const entry = life.at(life.first)[name], { index, keys } = followed((s) => life.at(s)[name], { made: MADE[set], keys: KEYS[set], cells, reach: entry.reach, through: entry.through, spread, log: (s, told) => log?.(`${set} ${name}`, s, told) }); return { index, keys }; };
  const embryo = { name: "embryo", kind: "embryo", of: "embryo", to: 32, ...skin("embryo", "body", grain.embryo, (s) => (s > 25 && s < 27.5 ? grain.flows : 60)) }; // while the tail's bud comes out of the body the net lies gathered there: evened longer, or it would fold
  domed(embryo, at);
  smoothed(embryo, () => 1, (s, x) => smooth(23.4, 25, s) * (1 - smooth(28, 30.5, s)) * smooth(78, 96, x));
  rounded(embryo.keys[0]);
  const pieces = [{ name: "body", kind: "skin", of: "body", ...skin("animal", "body", grain.body, (s) => Math.round(24 * (1 - smooth(30, 36, s)))) }, { name: "foot", kind: "skin", of: "organ", from: AT.feeding, ...skin("animal", "foot", grain.foot) }];
  smoothed(pieces[0], (s) => 1 - smooth(34, 40, s));
  const skins = KEYS.animal.map((s) => skinOf({ forms: at.get(s).body.forms, join: at.get(s).body.join }));
  for (const part of PARTS) { const nets = KEYS.animal.map((s) => part.net(at.get(s), grain)); if (part.winds) rolled(nets, grain.sides + part.winds); if (part.of === "larva") nets.forEach((net, k) => { if (KEYS.animal[k] <= part.to) within(net, skins[k]); }); pieces.push({ ...part, net: undefined, index: nets[0].index, keys: nets }); }
  return { life, at, sets: [{ name: "embryo", keys: KEYS.embryo, pieces: [embryo] }, { name: "animal", keys: KEYS.animal, pieces }], sizes: every.map((s) => { const m = at.get(s); return { s, mm: m.mm, whole: m.whole }; }) };
}

const folded = ([x, y, z]) => { const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1, a = x / l, b = y / l; return z >= 0 ? [a, b] : [(1 - Math.abs(b)) * (a < 0 ? -1 : 1), (1 - Math.abs(a)) * (b < 0 ? -1 : 1)]; };

export function packLife(adult, grainName, options) {
  const { sets, sizes } = lifeNets(adult, grainName, options), parts = [], said = sets.map((set) => packSet(set, parts));
  const cuts = packedCuts(cutsOf()), cells = [0, 1, 2, 3].flatMap((k) => { const own = Int16Array.from({ length: cuts.length / 4 }, (_, i) => cuts[4 * i + k]), all = new Uint8Array(own.buffer); return [all.filter((_, i) => !(i & 1)), all.filter((_, i) => i & 1)]; });
  parts.unshift(...cells);
  const words = Buffer.from(JSON.stringify({ format: LIFE_FORMAT, grain: grainName, step: STEP, cuts: cuts.length / 4, ball: BALL, at: AT, sizes, sets: said })), pad = Buffer.alloc((4 - (words.length % 4)) % 4, " "), head = Buffer.alloc(16), body = Buffer.concat([words, pad, ...parts]);
  head.writeUInt32LE(MAGIC, 0); head.writeUInt32LE(words.length + pad.length, 4); head.writeUInt32LE(16 + body.length, 8);
  return Buffer.concat([head, body]);
}

/** One set of nets that share their moments: its numbers added to `parts`; what is told of it returned. */
function packSet({ name, keys, pieces }, parts) {
  const told = []; let points = 0;
  const sorted = pieces.map((piece) => {
    const n = piece.keys[0].position.length / 3, place = new Int32Array(n).fill(-1), order = [], index = Uint32Array.from(piece.index, (i) => { if (place[i] < 0) (place[i] = order.length), order.push(i); return place[i]; }), count = order.length;
    const planes = [0, 8, 16].slice(0, count > 65535 ? 3 : 2).map((shift) => ({ shift, own: new Uint8Array(index.length) }));
    for (let i = 0, newest = 0; i < index.length; i++) { const behind = newest - index[i]; for (const { shift, own } of planes) own[i] = (behind >>> shift) & 0xff; if (!behind) newest += 1; }
    parts.push(...planes.map(({ own }) => own));
    told.push({ name: piece.name, kind: piece.kind, of: piece.of, from: piece.from, to: piece.to, whole: piece.whole, points: count, corners: index.length, first: points });
    points += count;
    return { order, before: beforeOf(index, count), last: Array.from({ length: COLUMNS }, () => new Int32Array(count)), keys: piece.keys };
  });
  keys.forEach((_, k) => { for (const { order, before, last, keys: own } of sorted) {
    const { position, normal, marks } = own[k], n = order.length, faces = order.map((v) => folded([normal[3 * v], normal[3 * v + 1], normal[3 * v + 2]]));
    for (let c = 0; c < COLUMNS; c++) {
      const now = Int32Array.from(order, (v, i) => (c < 3 ? round(position[3 * v + c] / STEP) : c < 5 ? round(faces[i][c - 3] * FACE) : round(min(1, max(0, marks[2 * v + c - 5])) * MARK))), step = now.map((v, i) => v - last[c][i]), low = new Uint8Array(n), high = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        let sum = 0, many = 0;
        for (let j = 4 * i; j < 4 * i + 4 && before[j] >= 0; j++) { sum += step[before[j]]; many++; }
        const left = step[i] - (many ? round(sum / many) : i ? step[i - 1] : 0), code = ((left << 1) ^ (left >> 31)) & 0xffff;
        low[i] = code & 0xff; high[i] = code >>> 8;
      }
      last[c] = now; parts.push(low, high);
    }
  } });
  return { name, points, keys, pieces: told };
}

/** A file read at once, for a test and the maker's own check. */
export function readWhole(bytes) {
  const keys = [], list = readLife(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), (set, k, room) => ((keys[set] ??= [])[k] = room));
  for (;;) { const { done, value } = list.next(); if (done) return { ...value, keys }; }
}

if (process.argv[1] === HERE) {
  const [from, grain, out] = process.argv.slice(2), bytes = packLife(JSON.parse(await readFile(from, "utf8")), grain);
  readWhole(bytes);
  await writeFile(out, bytes);
}
void path; 
