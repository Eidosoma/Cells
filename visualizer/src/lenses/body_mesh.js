// The meshes of an organ or a body from its file of forms (data/species/bodies/<species>.json):
//   skins    forms joined softly into one closed surface (body_field.js)
//   blades   thin sheets along a middle line: a leaf, a wing, a web, an ear, with veins as low ridges
//   tubes    round threads along a line, thick or thin along the way: legs, nerves, veins, whiskers; one marked `open` is a pipe cut clean
//            across at its last point, a vessel's end
// What touches a skin and is drawn by itself, another skin or tubes, may name it (`on`), and is then shaded by it; that skin's own `shades` are
// the forms that stand beside it, which shut its light out and are no part of it.
// The same numbers at every level; a level only says how finely they are followed (GRAIN). Nothing here belongs to one species.

import { Skin, spline, unit, cross, clamp, smooth, mix } from "./body_field.js";

/**
 * How finely each grain follows a form: a skin's grid is the share `cells` of what its file asks for (what lies nearly flat is thinned out afterwards, tools/lib/body_files.mjs);
 * the points along and across a blade; the sides of a tube, and its points between two of its line's. `press`: a coarse body that is never drawn, only pressed.
 */
export const GRAIN = {
  standard: { cells: 0.75, along: 40, across: 18, sides: 7, run: 3 },
  fine: { cells: 1, along: 84, across: 40, sides: 12, run: 5 },
  press: { cells: 0.4, along: 12, across: 6, sides: 4, run: 1 },
};

const { PI, abs, floor, max, min, round } = Math;
const flip = (row) => { const out = [...row]; out[2] = -out[2]; return out; };
/** A form's fellow on the other side of the body's middle plane. */
function mirrored(form) {
  const out = structuredClone(form), shape = out.ball ?? out.loft ?? out.rod;
  if (out.ball) { shape.at = flip(shape.at); if (shape.turn) shape.turn = [-shape.turn[0], -shape.turn[1], shape.turn[2]]; }
  else { shape.stations = shape.stations.map(flip); if (Array.isArray(shape.up)) shape.up = Array.isArray(shape.up[0]) ? shape.up.map(flip) : flip(shape.up); if (shape.turn) shape.turn = -shape.turn; }
  delete out.mirror;
  return out;
}

const bothOf = (forms) => forms.flatMap((form) => (form.mirror ? [form, mirrored(form)] : [form]));

const skins = new Map(); // a skin's own numbers -> its field, so that its levels share it
export function skinOf(entry) {
  if (!skins.has(entry)) skins.set(entry, new Skin(bothOf(entry.forms), { join: entry.join ?? 0, shades: bothOf(entry.shades ?? []) }));
  return skins.get(entry);
}

/** A blade's place at a share `u` of its length and `v` across it, from -1 to 1; `top`: 1 its upper face, -1 its lower. */
function bladeOf(blade, along) {
  const rows = spline(blade.middle.map(([x, y, z, w]) => [x, y, z, w]), Math.max(2, Math.ceil(along / (blade.middle.length - 1)))), n = rows.length, far = [0];
  for (let i = 1; i < n; i++) far.push(far[i - 1] + Math.hypot(rows[i][0] - rows[i - 1][0], rows[i][1] - rows[i - 1][1], rows[i][2] - rows[i - 1][2]));
  const long = far[n - 1], frames = rows.map((row, i) => {
    const a = rows[Math.max(0, i - 1)], b = rows[Math.min(n - 1, i + 1)], run = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
    const side = unit(cross(run, blade.up ?? [0, 1, 0]));
    return { side, high: unit(cross(side, run)) };
  });
  return { rows, far, long, frames, n };
}

export function meshBlade(blade, { along, across }) {
  const { rows, far, long, frames, n } = bladeOf(blade, along), widest = Math.max(...rows.map((row) => row[3])), { cup = 0, fold = 2, wave = [0, 0], thick = 0.01 * widest, teeth = null, lean = 0 } = blade;
  const wideAt = (i) => { const w = rows[i][3]; return teeth ? w * (1 + teeth.deep * (Math.abs(((far[i] / long) * teeth.count) % 1 - 0.5) * 2 - 0.5) * smooth(0, 0.15, far[i] / long) * smooth(1, 0.9, far[i] / long)) : w; };
  const cols = across + 1, one = n * cols, position = new Float32Array(one * 6), marks = new Float32Array(one * 8), way = new Float32Array(one * 4), faces = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < cols; j++) {
    const v = -Math.cos((Math.PI * j) / across) * 0.35 + ((2 * j) / across - 1) * 0.65, w = wideAt(i), { side, high } = frames[i], u = far[i] / long;
    const up = cup * w * Math.pow(Math.abs(v), fold) + wave[0] * widest * Math.sin(u * Math.PI * 2 * wave[1] + v * 2.1) * v * v + lean * v * w, body = 0.5 * thick * Math.sqrt(Math.max(0, 1 - Math.pow(Math.abs(v), 6))) * Math.sqrt(Math.max(0, 1 - Math.pow(2 * u - 1, 20)));
    for (const [face, at] of [[1, i * cols + j], [-1, one + i * cols + j]]) {
      const off = up + face * body;
      for (let k = 0; k < 3; k++) position[3 * at + k] = rows[i][k] + side[k] * v * w + high[k] * off;
      marks.set([1, 0.9, 0, u], 4 * at);
      way.set([far[i] - Math.abs(v) * w * 0.9, v], 2 * at);
    }
    if (i + 1 < n && j < across) {
      const a = i * cols + j, b = a + 1, c = a + cols, d = c + 1;
      faces.push(a, b, c, b, d, c, one + a, one + c, one + b, one + b, one + c, one + d);
    }
  }
  return finish({ position, marks, way, faces });
}

/** The veins of a species' blades as one picture, u along by v across (from -1 to 1): a byte for each place, 255 on a vein. The same at every level. */
export function veinPicture(veins, wide = 256, high = 128) {
  const data = new Uint8Array(wide * high), lines = veins.map(({ path, r = 0.02, much = 1 }) => ({ much, r, path: spline(path.map(([u, v]) => [u * 2, v, 0]), 8) })); // a blade is about as long as it is wide, twice over
  for (const { path, r, much } of lines) {
    const box = path.reduce(([a, b, c, d], [x, y]) => [Math.min(a, x), Math.max(b, x), Math.min(c, y), Math.max(d, y)], [9, -9, 9, -9]), room = 2.2 * r;
    for (let j = Math.max(0, Math.floor(((box[2] - room + 1) / 2) * high)); j < Math.min(high, ((box[3] + room + 1) / 2) * high); j++) for (let i = Math.max(0, Math.floor(((box[0] - room) / 2) * wide)); i < Math.min(wide, ((box[1] + room) / 2) * wide); i++) {
      const x = (2 * (i + 0.5)) / wide, y = (2 * (j + 0.5)) / high - 1;
      let best = Infinity, t = 0;
      for (let k = 0; k + 1 < path.length; k++) { const [ax, ay] = path[k], bx = path[k + 1][0] - ax, by = path[k + 1][1] - ay, l = bx * bx + by * by, s = l ? clamp(((x - ax) * bx + (y - ay) * by) / l, 0, 1) : 0, d = Math.hypot(x - ax - s * bx, y - ay - s * by); if (d < best) (best = d), (t = (k + s) / (path.length - 1)); }
      const own = r * (1 - 0.6 * t); // a vein thins toward its end
      data[j * wide + i] = Math.max(data[j * wide + i], Math.round(255 * much * Math.exp(-((best / own) ** 2))));
    }
  }
  return { data, wide, high };
}

/** A web between two threads [x, y, z, r] of as many points each: it hangs a little between them and its free edge is drawn back (`dip`, a share of their length). */
export function meshWeb({ web, dip = 0.2, thick, sag = 0 }, { along, across }) {
  const [a, b] = web.map((points) => spline(points, Math.max(2, Math.round(along / 10)))), n = a.length, cols = across + 1, one = n * cols, position = new Float32Array(one * 6), marks = new Float32Array(one * 8), way = new Float32Array(one * 4), faces = [];
  const place = (rows, s) => { const at = clamp(s, 0, 1) * (rows.length - 1), i = Math.min(rows.length - 2, Math.floor(at)), t = at - i; return [0, 1, 2].map((k) => mix(rows[i][k], rows[i + 1][k], t)); };
  const long = Math.hypot(a[n - 1][0] - a[0][0], a[n - 1][1] - a[0][1], a[n - 1][2] - a[0][2]);
  for (let i = 0; i < n; i++) for (let j = 0; j < cols; j++) {
    const v = j / across, bow = 4 * v * (1 - v), s = (i / (n - 1)) * (0.97 - dip * bow), p = place(a, s), q = place(b, s), wide = Math.hypot(p[0] - q[0], p[2] - q[2]), folds = 0.05 * wide * Math.sin(v * Math.PI * 6) * bow;
    for (const [face, at] of [[1, i * cols + j], [-1, one + i * cols + j]]) {
      const x = mix(p[0], q[0], v), y = mix(p[1], q[1], v) - sag * bow * s + folds + face * 0.5 * thick * (1 - 0.6 * s), z = mix(p[2], q[2], v);
      position.set([x, y, z], 3 * at); marks.set([1 - 0.3 * (1 - bow), 0.55 + 0.45 * bow * s, 0, i / (n - 1)], 4 * at); way.set([s * long, 2 * v - 1], 2 * at);
    }
    if (i + 1 < n && j < across) { const c = i * cols + j, d = c + 1, e = c + cols, f = e + 1; faces.push(c, d, e, d, f, e, one + c, one + e, one + d, one + d, one + e, one + f); }
  }
  return finish({ position, marks, way, faces });
}

const MOST_SIDES = 48; // of a pipe: rounder than this no eye tells

/**
 * Round threads along lines [x, y, z, radius], as one mesh. An `open` one is a pipe cut clean across at its last point: a wall so thick (`wall`), and
 * the way in, seen so `deep`, darker the deeper.
 */
export function meshTubes(paths, grain) {
  const position = [], marks = [], way = [], faces = [];
  for (const { points, thin = 0.35, paint = 0, open = null, round: wide = 1, each = 1 } of paths) { // `round`: so many times a thread's sides; `each`: so many times the level's steps from point to point
    const sides = min(MOST_SIDES, round(grain.sides * wide)), rows = spline(points.length > 2 ? points : [points[0], points[0].map((v, k) => (v + points[1][k]) / 2), points[1]], max(1, round(grain.run * each))), n = rows.length, first = position.length / 3;
    let side = null, far = 0;
    const put = (at, along, turn) => (position.push(...at), marks.push(1, thin, paint, 0), way.push(along, turn));
    const ways = rows.map((_, i) => { const a = rows[Math.max(0, i - 1)], b = rows[Math.min(n - 1, i + 1)]; return unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]); });
    rows.forEach((row, i) => {
      const go = ways[i];
      if (!side) side = unit(cross(go, Math.abs(go[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
      else { const d = side[0] * go[0] + side[1] * go[1] + side[2] * go[2]; side = unit(side.map((v, k) => v - d * go[k])); }
      const up = cross(go, side);
      if (i) far += Math.hypot(row[0] - rows[i - 1][0], row[1] - rows[i - 1][1], row[2] - rows[i - 1][2]);
      for (let s = 0; s < sides; s++) {
        const t = (s / sides) * Math.PI * 2, c = Math.cos(t), q = Math.sin(t);
        put([0, 1, 2].map((k) => row[k] + row[3] * (side[k] * c + up[k] * q)), far, t);
        if (i + 1 < n) { const p = first + i * sides + s, o = first + i * sides + ((s + 1) % sides); faces.push(p, o, p + sides, o, o + sides, p + sides); }
      }
    });
    if (open) {
      const end = rows[n - 1], go = ways[n - 1], up = cross(go, side), outer = first + (n - 1) * sides, half = open.wall / 2, inside = [], LIP = grain.run > 3 ? 5 : 3, DOWN = grain.run > 3 ? 5 : 3;
      for (let k = 1; k <= LIP; k++) { const t = (PI * k) / LIP; inside.push([end[3] - half + half * Math.cos(t), half * Math.sin(t), 1 - 0.25 * (k / LIP)]); } // over the lip
      for (let k = 1; k <= DOWN; k++) inside.push([end[3] - open.wall, (-open.deep * k) / DOWN, mix(0.7, 0.1, smooth(0, 0.9, k / DOWN))]);
      inside.push([0.5 * (end[3] - open.wall), -1.15 * open.deep, 0.08]);
      inside.forEach(([r, off, lit], k) => {
        const from = k ? position.length / 3 - sides : outer, to = position.length / 3;
        for (let s = 0; s < sides; s++) { const t = (s / sides) * PI * 2, c = Math.cos(t), q = Math.sin(t); position.push(...[0, 1, 2].map((v) => end[v] + go[v] * off + r * (side[v] * c + up[v] * q))); marks.push(lit, 0.6, paint, 0); way.push(far, t); }
        for (let s = 0; s < sides; s++) { const o = (s + 1) % sides; faces.push(from + s, from + o, to + s, from + o, to + o, to + s); }
      });
      const from = position.length / 3 - sides, mid = position.length / 3;
      position.push(...[0, 1, 2].map((v) => end[v] - go[v] * 1.2 * open.deep)); marks.push(0.08, 0.6, paint, 0); way.push(far, 0);
      for (let s = 0; s < sides; s++) faces.push(from + s, from + ((s + 1) % sides), mid);
    }
    for (const [i, turn] of open ? [[0, -1]] : [[0, -1], [n - 1, 1]]) { // a pipe is closed where it begins, in what it springs from, so that the whole is one closed surface
      const mid = position.length / 3;
      put([0, 1, 2].map((k) => rows[i][k] + turn * ways[i][k] * rows[i][3] * 0.8), i ? far : 0, 0);
      for (let s = 0; s < sides; s++) { const p = first + i * sides + s, o = first + i * sides + ((s + 1) % sides); turn > 0 ? faces.push(p, o, mid) : faces.push(o, p, mid); }
    }
  }
  return finish({ position: Float32Array.from(position), marks: Float32Array.from(marks), way: Float32Array.from(way), faces });
}

function finish({ position, marks, way, faces }) {
  const normal = new Float32Array(position.length), index = position.length / 3 > 65535 ? Uint32Array.from(faces) : Uint16Array.from(faces);
  for (let f = 0; f < faces.length; f += 3) {
    const [a, b, c] = [3 * faces[f], 3 * faces[f + 1], 3 * faces[f + 2]], ux = position[b] - position[a], uy = position[b + 1] - position[a + 1], uz = position[b + 2] - position[a + 2], vx = position[c] - position[a], vy = position[c + 1] - position[a + 1], vz = position[c + 2] - position[a + 2];
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    for (const at of [a, b, c]) for (let k = 0; k < 3; k++) normal[at + k] += n[k];
  }
  for (let at = 0; at < normal.length; at += 3) { const l = Math.hypot(normal[at], normal[at + 1], normal[at + 2]) || 1; for (let k = 0; k < 3; k++) normal[at + k] /= l; }
  return { position, normal, marks, way, index, triangles: index.length / 3 };
}

/** The shade of each point goes half the way to the mean of those beside it, `times` over; never lighter than the point's `own`. */
function evenShade(marks, index, own, times = 3) {
  const n = marks.length / 4, sum = new Float32Array(n), many = new Uint16Array(n);
  for (const i of index) many[i] += 1;
  for (let time = 0; time < times; time++) {
    sum.fill(0);
    for (let t = 0; t < index.length; t++) sum[index[t]] += marks[4 * index[t % 3 === 2 ? t - 2 : t + 1]];
    for (let i = 0; i < n; i++) if (many[i] && own[i] === 1) marks[4 * i] = 0.5 * (marks[4 * i] + sum[i] / many[i]);
  }
}

/**
 * What stands on a skin and is drawn by itself (`on`: the skin's name) is shut in by it, and by all that stands there, as the skin's own places are.
 * What a pipe has made darker already stays so. On a pipe the shade is evened out from point to point after, since its rings stand far apart beside a part it runs into.
 */
function shadeBy({ position, normal, marks, index }, skin, reach = 0.05, { threads = false, pipes = false } = {}) {
  const own = pipes ? Float32Array.from({ length: marks.length / 4 }, (_, i) => marks[4 * i]) : null;
  const far = reach * skin.size, side = 2 * far, lists = new Map(), list = (at) => {
    const key = at.map((v) => floor(v / side)).join();
    if (!lists.has(key)) lists.set(key, skin.near(...at.map((v) => (floor(v / side) + 0.5) * side), side, far, skin.casting));
    return lists.get(key);
  };
  for (let v = 0; v < position.length; v += 3) {
    const m = (4 * v) / 3, face = [normal[v], normal[v + 1], normal[v + 2]];
    if (threads && marks[m] !== 1) continue;
    let at = [position[v], position[v + 1], position[v + 2]];
    const near = list(at), off = skin.at(...at, near);
    if (abs(off) < 0.3 * far) at = at.map((w, k) => w - off * face[k]); // it stands there itself, as one of the skin's `shades`: taken as lying on that
    marks[m] = min(marks[m], skin.openAt(...at, ...face, far, near));
  }
  if (pipes) evenShade(marks, index, own);
}

/** Every mesh of a file of forms at a level: { name, kind, of, mesh }. A blade or a tube marked `mirror` stands on both sides. */
export function meshesOf(file, level, only = null) {
  const grain = GRAIN[level], out = [], both = (entry, turn) => (entry.mirror ? [entry, turn(entry)] : [entry]);
  const shaded = (entry, mesh) => { const on = entry.on && (file.skins ?? []).find(({ name }) => name === entry.on); if (on) shadeBy(mesh, skinOf(on), on.reach, { threads: Boolean(entry.paths), pipes: Boolean(entry.paths?.some(({ open }) => open)) }); return mesh; };
  for (const entry of file.skins ?? []) if (!only || only(entry)) out.push({ ...entry, mesh: shaded(entry, skinOf(entry).mesh({ cells: Math.round((entry.cells ?? 160) * (level === "standard" ? entry.coarse ?? grain.cells : grain.cells)), reach: entry.reach, through: entry.through, fine: entry.fine })) });
  for (const entry of file.blades ?? []) if (!only || only(entry)) for (const one of both(entry, (blade) => ({ ...blade, name: `${blade.name}, other side`, ...(blade.web ? { web: blade.web.map((points) => points.map(flip)) } : { middle: blade.middle.map(flip) }), up: blade.up ? flip(blade.up) : undefined, lean: -(blade.lean ?? 0) }))) out.push({ kind: "blade", ...one, mesh: (one.web ? meshWeb : meshBlade)(one, { along: Math.round(grain.along * (one.fine ?? 1)), across: Math.round(grain.across * (one.fine ?? 1)) }) });
  for (const entry of file.tubes ?? []) if (!only || only(entry)) out.push({ kind: "tube", ...entry, mesh: shaded(entry, meshTubes(entry.mirror ? [...entry.paths, ...entry.paths.map((path) => ({ ...path, points: path.points.map(flip) }))] : entry.paths, { ...grain, sides: entry.sides ?? grain.sides })) });
  return out;
}
