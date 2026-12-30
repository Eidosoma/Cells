// The ready-made shapes of an animal's life, as a page reads them: one net for each part, and where every point of it lies at each key moment (tools/lib/life_files.mjs
// makes them; docs/XENOPUS.md says what they are). Nothing is meshed in the page.
//
// A file: 16 bytes (MAGIC, the length of what is told, the file's own length), what is told of it (JSON), then its numbers. A net's points stand in the order its
// triangles first use them, and a corner is kept as how far it lies behind the newest point. A number at a key is kept as its difference from the key before, and that
// as its difference from the mean of its neighbours' that are read already: what moves together costs almost nothing.
//
// No three.js here, so that a test reads a file without one.

export const LIFE_FORMAT = "cells.visualizer.life@1";
export const MAGIC = 0x464c4243; // "CBLF"
/** How finely a facing's two numbers and the marks are kept; the columns of a point: place 3, facing 2, how open and how thin. */
export const FACE = 511, MARK = 63, COLUMNS = 7;
/** Bytes of one point at one key as the card takes it: four numbers of 16 bits for its place, two for its facing, four of 8 for its marks. */
export const STRIDE = 16;
const PIECE_MS = 4;

export function toldOf(buffer) {
  const head = buffer.byteLength >= 16 ? new DataView(buffer) : null;
  if (head?.getUint32(0, true) !== MAGIC) throw new Error("it is no file of a life");
  const from = 16 + head.getUint32(4, true);
  if (head.getUint32(8, true) !== buffer.byteLength) throw new Error("it is not whole");
  const told = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 16, from - 16)));
  if (told.format !== LIFE_FORMAT) throw new Error(`its format is ${told.format}, not ${LIFE_FORMAT}`);
  return { told, from };
}

/** For each point of a net, up to four of its neighbours that stand before it, the nearest in the order first; -1 where there are no more. */
export function beforeOf(index, n) {
  const out = new Int32Array(4 * n).fill(-1);
  const add = (a, b) => {
    for (let k = 4 * a, end = k + 4; k < end; k++) {
      if (out[k] === b) return;
      if (out[k] < b) { for (let j = end - 1; j > k; j--) out[j] = out[j - 1]; out[k] = b; return; }
    }
  };
  for (let f = 0; f < index.length; f += 3) for (let k = 0; k < 3; k++) { const a = index[f + k], b = index[f + ((k + 1) % 3)]; if (a > b) add(a, b); else if (b > a) add(b, a); }
  return out;
}

/** One column of a net's points at a key: each number's difference from the key before, by its neighbours', added to `own`. */
function columnRead(bytes, at, n, before, own) {
  const step = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0, many = 0;
    for (let k = 4 * i, end = k + 4; k < end && before[k] >= 0; k++) { sum += step[before[k]]; many++; }
    const guess = many ? Math.round(sum / many) : i ? step[i - 1] : 0, code = bytes[at + i] | (bytes[at + n + i] << 8);
    step[i] = guess + ((code >>> 1) ^ -(code & 1));
    own[i] += step[i];
  }
}

/** The same column as the card takes it, laid among the others. */
function columnLaid(c, own, first, n, short, byte) {
  if (c < 3) for (let i = 0; i < n; i++) short[8 * (first + i) + c] = own[i];
  else if (c < 5) for (let i = 0; i < n; i++) short[8 * (first + i) + c + 1] = Math.round((own[i] * 32767) / FACE);
  else for (let i = 0; i < n; i++) byte[STRIDE * (first + i) + 7 + c] = Math.round((own[i] * 255) / MARK);
}

/**
 * A file read, as pieces of work (core/making.js). It yields after every few milliseconds; `onKey(set, k, bytes)` is given each key of each set of nets as soon as it is read, as the
 * card takes it, and `onCuts(tree)` the egg's cuts, which come first. Returns { told, cuts: the tree of the egg's cuts (life_skin.js), sets: [[{ ...told, index }]] }.
 */
export function* readLife(buffer, onKey, onCuts = null) {
  const { told, from } = toldOf(buffer), bytes = new Uint8Array(buffer);
  let at = from;
  const sets = [], { cuts } = told, tree = new Int16Array(4 * cuts), halves = new Uint8Array(tree.buffer);
  for (let k = 0; k < 4; k++) for (let i = 0; i < cuts; i++) { halves[2 * (4 * i + k)] = bytes[at + 2 * k * cuts + i]; halves[2 * (4 * i + k) + 1] = bytes[at + (2 * k + 1) * cuts + i]; }
  at += 8 * cuts;
  onCuts?.(tree);
  yield;
  for (let which = 0; which < told.sets.length; which++) {
    const set = told.sets[which], pieces = [], total = set.points;
    for (const piece of set.pieces) {
      const { points: n, corners } = piece, index = new Uint32Array(corners), wide = n > 65535 ? 3 : 2;
      for (let i = 0, newest = 0; i < corners; i++) {
        let behind = bytes[at + i] | (bytes[at + corners + i] << 8);
        if (wide === 3) behind |= bytes[at + 2 * corners + i] << 16;
        index[i] = newest - behind;
        if (!behind) newest += 1;
      }
      at += wide * corners;
      yield;
      pieces.push({ ...piece, index, before: beforeOf(index, n), last: Array.from({ length: COLUMNS }, () => new Int32Array(n)) });
      yield;
    }
    let until = performance.now() + PIECE_MS; // by the clock, not by the count: the first key takes many times as long as a later one
    for (let key = 0; key < set.keys.length; key++) {
      const room = new ArrayBuffer(STRIDE * total), short = new Int16Array(room), byte = new Uint8Array(room);
      for (const { points: n, first, before, last } of pieces) for (let c = 0; c < COLUMNS; c++) {
        columnRead(bytes, at, n, before, last[c]);
        at += 2 * n;
        columnLaid(c, last[c], first, n, short, byte);
        if (performance.now() > until) { yield; until = performance.now() + PIECE_MS; }
      }
      onKey(which, key, room);
      yield;
      until = performance.now() + PIECE_MS;
    }
    sets.push(pieces.map(({ before, last, ...piece }) => piece));
  }
  return { told, cuts: tree, sets };
}
