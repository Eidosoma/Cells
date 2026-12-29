// The ready-made shapes of organs and bodies (src/lenses/body_file.js says what a file holds and how a page finds it): made
// from a species' forms (data/species/bodies/<name>.json) by the code that meshes them (src/lenses/body_mesh.js, body_field.js), one file a
// species and grain. Never committed.
//
// A file is made when it is first asked for, by a process of its own, so that a server goes on answering; and it is kept under out/bodies by a name
// made of all that it is made of, the forms and the code: nothing is made twice, and a change of either makes a new one. A server that is
// never asked for a figure, and a test, pay nothing.
//
//   bodyNames()                 the figures there are forms for
//   bodyKey(name, grain)        the name a file is kept by: 32 characters of a SHA-256, as a release's store has them
//   bodyFile(name, grain)       the file, made where it is not there yet: a promise of its path
//   bodyFiles()                 all of them, as a release carries them: { files: [{ path, source }], problems }
//
//   node tools/lib/body_files.mjs NAME GRAIN OUT   makes one (what `bodyFile` runs)

import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { mkdir, readFile, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { BODY_FORMAT, FACING, GRAINS, MAGIC, PLACES, readBody } from "../../src/lenses/body_file.js";
import { meshesOf, veinPicture } from "../../src/lenses/body_mesh.js";
import { evened, thinned } from "./thin_mesh.mjs";
import { lifeGiven, lifeMaker } from "./life_names.mjs"; // an animal's life goes the same way as its figure: asked for, kept and staged by its name

const HERE = fileURLToPath(import.meta.url), ROOT = path.resolve(path.dirname(HERE), "..", "..");
export const DEFAULT_BODIES = path.join(ROOT, "data", "species", "bodies");
export const DEFAULT_MADE = path.join(ROOT, "out", "bodies");
const CODE = [HERE, path.join(ROOT, "tools", "lib", "thin_mesh.mjs"), path.join(ROOT, "src", "lenses", "body_file.js"), path.join(ROOT, "src", "lenses", "body_mesh.js"), path.join(ROOT, "src", "lenses", "body_field.js")];
const NAME = /^([a-z0-9][a-z0-9-]*)\.json$/;

export async function bodyNames({ bodiesDir = DEFAULT_BODIES } = {}) {
  return (await readdir(bodiesDir).catch(() => [])).map((name) => NAME.exec(name)?.[1]).filter(Boolean).sort();
}

export async function bodyKey(name, grain, { bodiesDir = DEFAULT_BODIES } = {}) {
  const life = lifeMaker(name), hash = createHash("sha256").update(`${BODY_FORMAT} ${name} ${grain}\n`);
  for (const file of life ? [path.join(bodiesDir, `${life.of}.json`), ...life.code] : [path.join(bodiesDir, `${name}.json`), ...CODE]) hash.update(await readFile(file)).update("\n");
  return hash.digest("hex").slice(0, 32);
}

/** What the files block of a page says of them (core/files.js): each by the path the page asks for, with its key. */
export async function bodyKeys(options = {}) {
  const names = [...(await bodyNames(options)), ...lifeGiven(options)], keys = {};
  for (const name of names) for (const grain of GRAINS) keys[`bodies/${name}.${grain}.bin`] = await bodyKey(name, grain, options);
  return keys;
}

const making = new Map(); // a file on its way, asked for again meanwhile
export function bodyFile(name, grain, { bodiesDir = DEFAULT_BODIES, madeDir = DEFAULT_MADE } = {}) {
  const asked = [bodiesDir, madeDir, name, grain].join("\n");
  if (!making.has(asked)) {
    const work = (async () => {
      const folder = path.join(madeDir, await bodyKey(name, grain, { bodiesDir })), file = path.join(folder, `${name}.${grain}.bin`);
      if (await stat(file).catch(() => null)) return file;
      await mkdir(folder, { recursive: true });
      const own = `${file}.${process.pid}-${Date.now()}`; // written whole under another name: another server may make the same
      try {
        const life = lifeMaker(name);
        await run([life?.tool ?? HERE, path.join(bodiesDir, `${life?.of ?? name}.json`), grain, own]);
        await rename(own, file);
      } finally {
        await rm(own, { force: true });
      }
      return file;
    })();
    making.set(asked, work);
    work.finally(() => making.delete(asked)).catch(() => {});
  }
  return making.get(asked);
}

const run = (args) => new Promise((resolve, reject) => {
  const child = spawn(process.execPath, args, { stdio: ["ignore", "ignore", "pipe"] });
  let said = "";
  try { os.setPriority(child.pid, 10); } catch { /* the picture that stands comes first; where that may not be said, it is as it is */ }
  child.stderr.on("data", (text) => (said += text));
  child.on("error", reject);
  child.on("close", (code) => (code === 0 ? resolve() : reject(new Error(`a figure's shape was not made: ${said.trim().split("\n").slice(-6).join(" | ") || `ended with ${code}`}`))));
});

/** Every figure at every grain, made where it is not there yet, a few at a time. */
export async function bodyFiles({ abreast = Math.max(1, Math.min(4, os.availableParallelism() - 1)), ...options } = {}) {
  const wanted = [...(await bodyNames(options)), ...lifeGiven(options)].flatMap((name) => GRAINS.map((grain) => ({ name, grain }))), files = [], problems = [];
  await Promise.all(Array.from({ length: abreast }, async () => {
    for (let one = wanted.shift(); one; one = wanted.shift()) {
      const at = `bodies/${one.name}.${one.grain}.bin`;
      await bodyFile(one.name, one.grain, options).then((source) => files.push({ path: at, source }), (error) => problems.push(`${at}: ${error.message}`));
    }
  }));
  return { files: files.sort((a, b) => (a.path < b.path ? -1 : 1)), problems };
}

// ---------------------------------------------------------------- one file made

const code = (now, was) => { const step = ((now - was + 0x8000) & 0xffff) - 0x8000; return ((step << 1) ^ (step >> 31)) & 0xffff; };

class Numbers {
  constructor() {
    this.parts = [];
  }
  /** Each kind of number for itself, as its difference from the one before: the low bytes, then the high. */
  differences(n, wide, at) {
    for (let k = 0; k < wide; k++) {
      const low = new Uint8Array(n), high = new Uint8Array(n);
      for (let i = 0, was = 0; i < n; i++) { const now = at(i, k) & 0xffff, step = code(now, was); low[i] = step & 0xff; high[i] = step >>> 8; was = now; }
      this.parts.push(low, high);
    }
  }
  bytes(n, wide, at) {
    for (let k = 0; k < wide; k++) { const own = new Uint8Array(n); for (let i = 0, was = 0; i < n; i++) { const now = at(i, k); own[i] = now - was; was = now; } this.parts.push(own); }
  }
}

/** Meshes joined into one, its vertices in the order its triangles first use them. */
function joined(meshes) {
  const total = meshes.reduce((sum, { index }) => sum + index.length, 0), order = [], index = new Uint32Array(total);
  let to = 0;
  meshes.forEach((mesh, which) => {
    const place = new Int32Array(mesh.position.length / 3).fill(-1);
    for (const corner of mesh.index) { if (place[corner] < 0) (place[corner] = order.length), order.push([which, corner]); index[to++] = place[corner]; }
  });
  return { order, index, n: order.length, read: (name, wide) => (i, k) => meshes[order[i][0]][name][wide * order[i][1] + k] };
}

function surface(numbers, meshes, { shaded = true, blade = false } = {}) {
  const { index, n, read } = joined(meshes), place = read("position", 3), low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const v = place(i, k); low[k] = Math.min(low[k], v); high[k] = Math.max(high[k], v); }
  const step = Math.max(...high.map((v, k) => v - low[k])) / PLACES || 1;
  numbers.differences(n, 3, (i, k) => Math.round((place(i, k) - low[k]) / step));
  if (shaded) {
    const facing = read("normal", 3), mark = read("marks", 4), way = read("way", 2);
    const folded = Array.from({ length: n }, (_, i) => {
      const [x, y, z] = [0, 1, 2].map((k) => facing(i, k)), l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1, [a, b] = [x / l, y / l];
      return (z >= 0 ? [a, b] : [(1 - Math.abs(b)) * (a < 0 ? -1 : 1), (1 - Math.abs(a)) * (b < 0 ? -1 : 1)]).map((v) => Math.round(v * FACING));
    });
    numbers.differences(n, 2, (i, k) => folded[i][k]);
    numbers.bytes(n, 3, (i, k) => Math.round(255 * Math.min(1, Math.max(0, mark(i, k)))));
    if (blade) numbers.differences(n, 2, (i, k) => Math.round(65535 * Math.min(1, Math.max(0, k ? 0.5 + 0.5 * way(i, 1) : mark(i, 3)))));
  }
  const planes = [0, 8, 16].slice(0, n > 65535 ? 3 : 2).map((shift) => ({ shift, own: new Uint8Array(index.length) }));
  for (let i = 0, newest = 0; i < index.length; i++) {
    const behind = newest - index[i];
    for (const { shift, own } of planes) own[i] = (behind >>> shift) & 0xff;
    if (!behind) newest += 1;
  }
  numbers.parts.push(...planes.map(({ own }) => own));
  return { vertices: n, triangles: index.length / 3, origin: low, step, ...(shaded ? { blade } : {}) };
}

/** The height at which a line straight down meets meshes, from above, or null: of the surface as it is drawn, so that what is laid on it lies on it. `within`: how far from (`x`, `z`) it will be asked. */
function heightsOf(meshes, x, z, within) {
  const near = [];
  for (const { position: p, index } of meshes) for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [3 * index[f], 3 * index[f + 1], 3 * index[f + 2]], out = (k, at) => Math.min(p[a + k], p[b + k], p[c + k]) > at + within || Math.max(p[a + k], p[b + k], p[c + k]) < at - within;
    if (out(0, x) || out(2, z)) continue;
    const ux = p[b] - p[a], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vz = p[c + 2] - p[a + 2], det = ux * vz - uz * vx;
    if (Math.abs(det) > 1e-12) near.push([p[a], p[a + 1], p[a + 2], ux, uz, vx, vz, p[b + 1] - p[a + 1], p[c + 1] - p[a + 1], det]);
  }
  return (px, pz) => {
    let best = null;
    for (const [ax, ay, az, ux, uz, vx, vz, uy, vy, det] of near) {
      const wx = px - ax, wz = pz - az, s = (wx * vz - wz * vx) / det, t = (ux * wz - uz * wx) / det;
      if (s >= -1e-6 && t >= -1e-6 && s + t <= 1 + 1e-6) best = Math.max(best ?? -Infinity, ay + s * uy + t * vy);
    }
    return best;
  };
}

/** Heights of the skin round the place the sheet lies on: rings from a ten-thousandth of the figure to a fifteenth of it, each a step wider than the last. */
const ROUND = { rows: 20, turns: 48, from: 1e-4, to: 1 / 15 };

/**
 * How far a skin may be off its own form for having fewer triangles, as a share of the figure's size, and the most a figure may take in one picture: the clear skin is drawn three
 * times, its far side, its depth and its near side (src/lenses/body_finish.js). Where it would take more, what is flattest goes too.
 */
const THIN = { standard: { off: 2.2e-4, most: 165_000 }, fine: { off: 0.8e-4, most: 400_000 }, press: { off: 3e-3, most: 9_000 } };
const drawn = (list, grain) => list.reduce((sum, { kind, of, mesh }) => sum + mesh.index.length / 3 * (kind === "skin" && of === "body" && grain !== "press" ? 3 : 1), 0);
const closed = new Set(["skin", "organ", "inside", "eye", "horn"]);

/**
 * How far the two faces of a blade look away from each other, summed: a blade's points are its upper face's and then, in the same order, its lower face's
 * (body_mesh.js). Below nothing, each is wound to look into the blade, as a web between two threads is on one of two sides.
 */
export function looksApart({ position, normal }) {
  const half = position.length / 2;
  let sum = 0;
  for (let i = 0; i < half; i++) sum += (normal[i] - normal[half + i]) * (position[i] - position[half + i]);
  return sum;
}

/** A blade with both faces looking outward: the light on it goes by that (body_finish.js). */
function outward(mesh) {
  if (looksApart(mesh) >= 0) return mesh;
  const index = mesh.index.slice();
  for (let t = 0; t < index.length; t += 3) [index[t + 1], index[t + 2]] = [index[t + 2], index[t + 1]];
  return { ...mesh, index, normal: mesh.normal.map((v) => -v) };
}

/** The figure's meshes at a grain, its skins thinned. */
function thinnedMeshes(file, grain, only = null) {
  const names = new Set((file.skins ?? []).map((skin) => skin.name)), all = meshesOf(file, grain, only), { most } = THIN[grain];
  const reach = Math.max(...all.map(({ mesh: { position } }) => { let far = 0; for (let k = 0; k < 3; k++) { let low = Infinity, high = -Infinity; for (let i = k; i < position.length; i += 3) (low = Math.min(low, position[i])), (high = Math.max(high, position[i])); far = Math.max(far, high - low); } return far; }));
  for (const one of all) if (one.kind === "blade") one.mesh = outward(one.mesh);
  if (grain !== "press") for (const one of all) if (names.has(one.name) && ["skin", "organ"].includes(one.kind)) one.mesh = evened(one.mesh);
  for (let { off } = THIN[grain], turn = 0; turn < 12; turn++, off *= 1.35) {
    for (const one of all) if (names.has(one.name) && closed.has(one.kind)) one.mesh = thinned(one.mesh, { most: 200, off: off * reach });
    if (drawn(all, grain) <= most) break;
  }
  return all;
}

export function packBody(forms, name, grain) {
  // How coarse a skin's grid is, is the grain's to say; what is flat in it is thinned out.
  const file = { ...forms, skins: (forms.skins ?? []).map(({ coarse, ...skin }) => skin) };
  const numbers = new Numbers(), kinds = new Map(), all = thinnedMeshes(file, grain);
  for (const one of all) { const key = `${one.kind}|${one.of}`; if (!kinds.has(key)) kinds.set(key, []); kinds.get(key).push(one); }
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (const { mesh: { position } } of all) for (let i = 0; i < position.length; i++) { low[i % 3] = Math.min(low[i % 3], position[i]); high[i % 3] = Math.max(high[i % 3], position[i]); }
  const size = Math.max(...high.map((v, k) => v - low[k]));
  // A blade's own veins are in the file's one picture; a web between toes has none.
  const veined = new Set(file.veins ? (file.blades ?? []).filter((blade) => !blade.web).map((blade) => blade.name.replace(/, other side$/, "")) : []);
  const pieces = [...kinds.values()].map((list) => ({ kind: list[0].kind, of: list[0].of, names: list.map((one) => one.name), ...surface(numbers, list.map((one) => one.mesh), { blade: list.some((one) => veined.has(one.name.replace(/, other side$/, ""))) }) }));
  // What is pressed: a coarse body of what is wide enough to be pressed, in two halves: the organ, and the rest.
  const coarse = thinnedMeshes(file, "press", (entry) => entry.kind !== "hair"), press = ["organ", "body"].map((of) => ({ of, list: coarse.filter((one) => one.of === of) })).filter(({ list }) => list.length).map(({ of, list }) => ({ of, ...surface(numbers, list.map((one) => one.mesh), { shaded: false }) }));
  // Where the sheet of cells lies, and the skin round it.
  const { x, y, z, on } = file.tissue_on, down = heightsOf(all.filter((one) => one.name.replace(/, other side$/, "") === on).map((one) => one.mesh), x, z, 1.01 * size * ROUND.to), rest = down(x, z) ?? y ?? 0;
  const radii = Array.from({ length: ROUND.rows }, (_, i) => size * ROUND.from * (ROUND.to / ROUND.from) ** (i / (ROUND.rows - 1))), rows = [];
  radii.forEach((radius, row) => { for (let k = 0; k < ROUND.turns; k++) {
    const turn = (k / ROUND.turns) * 2 * Math.PI, met = down(x + radius * Math.cos(turn), z + radius * Math.sin(turn)), before = row ? rows[rows.length - ROUND.turns] : 0;
    // Past the skin's own edge a ring lies as high as it did last, and hangs no lower.
    rows.push(met === null || met - rest < before - 1.2 * (radius - (row ? radii[row - 1] : 0)) ? before : met - rest);
  } });
  const least = Math.min(...rows), step = (Math.max(...rows) - least) / PLACES || 1;
  numbers.differences(rows.length, 1, (i) => Math.round((rows[i] - least) / step));
  let veins = null;
  if (file.veins) { const { data, wide, high: tall } = veinPicture(file.veins, 512, 256); numbers.parts.push(data); veins = { wide, high: tall, rise: file.vein_high ?? 0 }; }
  const told = { format: BODY_FORMAT, name, grain, note: file.note, unit_um: file.unit_um, within: Boolean(file.within), box: { min: low, max: high }, size, tissue_on: { x, y: rest, z }, pieces, press, round: { radii, turns: ROUND.turns, low: least, step }, veins };
  const words = Buffer.from(JSON.stringify(told)), pad = Buffer.alloc((4 - (words.length % 4)) % 4, " "), head = Buffer.alloc(16), body = Buffer.concat([words, pad, ...numbers.parts]);
  head.writeUInt32LE(MAGIC, 0);
  head.writeUInt32LE(words.length + pad.length, 4);
  head.writeUInt32LE(16 + body.length, 8);
  return Buffer.concat([head, body]);
}

/** A file read at once, for a test and the maker's own check. */
export function readWhole(bytes) {
  const list = readBody(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  for (;;) { const { done, value } = list.next(); if (done) return value; }
}

if (process.argv[1] === HERE) {
  const [from, grain, out] = process.argv.slice(2), bytes = packBody(JSON.parse(await readFile(from, "utf8")), path.basename(from, ".json"), grain);
  readWhole(bytes);
  await writeFile(out, bytes);
}
