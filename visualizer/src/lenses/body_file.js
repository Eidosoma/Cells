// The ready-made shape of an organ and a body, as a page reads it: one binary file for a species' figure at one grain
// (`bodies/<name>.<grain>.bin`), made by tools/lib/body_files.mjs from the forms of data/species/bodies when a page is served or a
// release is staged. The browser works out nothing from the forms: the surfaces, a coarse one to press, the place under the sheet of cells and
// the height of the skin round it, and the picture of the veins are all in the file.
//
// The page asks for a file only where its files block names it (core/files.js): the local server's and a release's do. A page for the disk or
// the artifact names none, and asks for nothing.
//
// A file: 16 bytes (MAGIC, the length of what is told, the file's own length), what is told of it (JSON), then its numbers. They lie as the
// server's compression likes them best: each vertex as its difference from the one before, the low bytes of a kind together and then the high ones; a
// triangle's corners as how far each lies behind the newest vertex so far, for the vertices stand in the order they are first used in.
//
// No three.js here, so that a test reads a file without one.

import { readFiles } from "../core/files.js";
import { loadBeside } from "./protein_shelves.js";

export const BODY_FORMAT = "cells.visualizer.body_figure@1";
export const MAGIC = 0x59444243; // "CBDY"
/** The grains a figure is made at: Standard's, and the one High and Film share. */
export const GRAINS = ["standard", "fine"];
export const grainOf = (level) => (level === "standard" ? "standard" : "fine");
/** The steps a normal's two numbers and a position's three are kept in. */
export const FACING = 2047, PLACES = 65535;
/** About how many numbers are read in one piece (core/making.js): a few milliseconds' worth. */
const PIECE = 200_000;

/** Where a species' figure at a grain is fetched, or null where the page has none. */
export function bodyPath(name, grain, root = globalThis.document) {
  const path = `bodies/${name}.${grain}.bin`;
  return readFiles(root).files?.has(path) ? path : null;
}

/** The file's bytes, told to the page's register of waits as `job`. */
export const fetchBody = (path, job, options = {}) => loadBeside(path, { as: "bytes", job, ...options });

/** What a file tells of itself, and where its numbers begin; an Error in words where it is no such file, or not all of one. */
export function toldOf(buffer) {
  const head = buffer.byteLength >= 16 ? new DataView(buffer) : null;
  if (head?.getUint32(0, true) !== MAGIC) throw new Error("it is no figure of a body");
  const from = 16 + head.getUint32(4, true);
  if (head.getUint32(8, true) !== buffer.byteLength) throw new Error("it is not whole");
  const told = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 16, from - 16)));
  if (told.format !== BODY_FORMAT) throw new Error(`its format is ${told.format}, not ${BODY_FORMAT}`);
  return { told, from };
}

const back = (code) => (code >>> 1) ^ -(code & 1); // a difference kept without a sign

/**
 * A file read, as pieces of work (core/making.js); it returns the figure: what the file tells, with `pieces` and `press` holding their numbers:
 *   position   Float32, in the file's units (`unit_um`)
 *   normal     Int16, four to a vertex, as shares of 32767
 *   marks      Uint8, four to a vertex: how open to the light a place is, how thin the body is there, a mark, nothing
 *   along      Uint16, two to a vertex, on blades alone: how far along the blade, and across it
 *   index      Uint16 or Uint32
 * and `veins`, where it has any, their picture.
 */
export function* readBody(buffer) {
  const { told, from } = toldOf(buffer), bytes = new Uint8Array(buffer);
  let at = from, done = 0;
  const take = (n) => bytes.subarray(at, (at += n));
  function* differences(n, wide, put) {
    for (let k = 0; k < wide; k++) {
      const low = take(n), high = take(n);
      let value = 0;
      for (let i = 0; i < n; i++) put(i, k, (value = (value + back(low[i] | (high[i] << 8))) & 0xffff));
      if ((done += n) > PIECE) (done = 0), yield;
    }
  }
  function* surface({ vertices: n, triangles, origin, step, blade }) {
    const position = new Float32Array(3 * n), out = { position };
    yield* differences(n, 3, (i, k, value) => (position[3 * i + k] = origin[k] + step * value));
    if (blade !== undefined) {
      const normal = (out.normal = new Int16Array(4 * n)), marks = (out.marks = new Uint8Array(4 * n)), folded = new Int16Array(2 * n);
      yield* differences(n, 2, (i, k, value) => (folded[2 * i + k] = value));
      for (let i = 0; i < n; i++) {
        let x = folded[2 * i] / FACING, y = folded[2 * i + 1] / FACING;
        const z = 1 - Math.abs(x) - Math.abs(y);
        if (z < 0) [x, y] = [(1 - Math.abs(y)) * (x < 0 ? -1 : 1), (1 - Math.abs(x)) * (y < 0 ? -1 : 1)];
        const l = 32767 / Math.sqrt(x * x + y * y + z * z);
        normal[4 * i] = x * l; normal[4 * i + 1] = y * l; normal[4 * i + 2] = z * l;
      }
      yield;
      for (let k = 0; k < 3; k++) { const own = take(n); for (let i = 0, value = 0; i < n; i++) marks[4 * i + k] = value = (value + own[i]) & 0xff; }
      if (blade) { const along = (out.along = new Uint16Array(2 * n)); yield* differences(n, 2, (i, k, value) => (along[2 * i + k] = value)); }
      yield;
    }
    const corners = 3 * triangles, index = (out.index = n > 65535 ? new Uint32Array(corners) : new Uint16Array(corners)), low = take(corners), middle = take(corners), high = n > 65535 ? take(corners) : null;
    for (let i = 0, newest = 0; i < corners; i++) {
      const behind = low[i] | (middle[i] << 8) | (high ? high[i] << 16 : 0);
      index[i] = newest - behind;
      if (!behind) newest += 1;
    }
    yield;
    return out;
  }
  const pieces = [], press = [];
  for (const one of told.pieces) pieces.push({ ...one, ...(yield* surface(one)) });
  for (const one of told.press) press.push({ ...one, ...(yield* surface(one)) });
  const rows = new Float32Array(told.round.radii.length * told.round.turns);
  yield* differences(rows.length, 1, (i, _k, value) => (rows[i] = told.round.low + told.round.step * value));
  const veins = told.veins ? { ...told.veins, data: take(told.veins.wide * told.veins.high) } : null;
  if (at !== bytes.length) throw new Error("its numbers are not as many as it tells");
  return { ...told, pieces, press, round: { ...told.round, rows }, veins };
}

/** The height of the skin beside the place the sheet of cells lies on, `radius` from it and `turn` round it: in the file's units, from that place. */
export function heightRound({ round: { radii, turns, rows } }, radius, turn) {
  const last = radii.length - 1;
  let row = 0;
  while (row < last - 1 && radii[row + 1] < radius) row += 1;
  const between = Math.min(1, Math.max(0, Math.log(Math.max(radius, 1e-12) / radii[row]) / Math.log(radii[row + 1] / radii[row]))), round = ((turn / (2 * Math.PI)) % 1 + 1) % 1 * turns, one = Math.floor(round) % turns, share = round - Math.floor(round);
  const ring = (k) => rows[k * turns + one] * (1 - share) + rows[k * turns + ((one + 1) % turns)] * share;
  const height = ring(row) * (1 - between) + ring(row + 1) * between;
  return radius < radii[0] ? height * (radius / radii[0]) : height;
}
