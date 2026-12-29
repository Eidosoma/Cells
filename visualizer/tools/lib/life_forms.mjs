// The soft forms of the frog's life at any moment of it: the same forms from first to last, in the terms of body_field.js, so that the skin over them can be
// followed from moment to moment (life_track.mjs). A leg that is not there yet is there all the same, as a bud too small to rise from the skin; a tail that is
// gone has gone into the body. The last moment is the adult's own file, data/species/bodies/xenopus.json, to the number.
//
// NOTHING HERE IS MEASURED but what docs/XENOPUS.md gives a source for: which parts there are at which stage, and how long the animal is. Every outline between
// is the picture's choice, made from published descriptions in words, and traced from nothing.
//
// Lengths are shares of the animal: its snout is at x = 0 and its vent about x = 121 at every moment, whatever its size; how large it is is told beside (`mm`).

const { cos, sin, atan2, hypot, asin, min, max, pow } = Math;
const mix = (a, b, t) => a + (b - a) * t, flat = (v) => (typeof v === "number" ? [v] : Object.values(v).flatMap(flat));
const refill = (like, from) => { let i = 0; const go = (v) => (typeof v === "number" ? from[i++] : Array.isArray(v) ? v.map(go) : Object.fromEntries(Object.entries(v).map(([k, one]) => [k, go(one)]))); return go(like); };

/** The adult's own forms by what they are. */
function partsOf(adult) {
  const [foot, body, eyes] = adult.skins, [trunk, fold, bump, nostril, mouth, thigh, shin, ankle, arm, forearm] = body.forms;
  return { foot, body, eyes, trunk, fold, bump, nostril, mouth, thigh, shin, ankle, arm, forearm, tubes: Object.fromEntries(adult.tubes.map((one) => [one.name, one])), webs: adult.blades };
}
const JOINTS = { leg: [[103, 12.6, 13], [153, 12.8, 60], [185, 10.8, 35.4], [196, 9.5, 36]], arm: [[36, 9.6, 19], [45, 7.6, 34.6], [30.5, 3.8, 46.6]] };
/** A line of joints as a place, and for each length of it how long, how far turned outward and how far up (degrees). */
const turnsOf = (joints) => ({ at: joints[0], bones: joints.slice(1).map((p, i) => { const d = p.map((v, k) => v - joints[i][k]), l = hypot(...d); return [l, (atan2(d[2], d[0]) * 180) / Math.PI, (asin(d[1] / l) * 180) / Math.PI]; }) });
function jointsOf({ at, bones }) {
  const out = [at];
  for (const [l, out_, up] of bones) { const a = (out_ * Math.PI) / 180, b = (up * Math.PI) / 180, p = out[out.length - 1]; out.push([p[0] + l * cos(b) * cos(a), p[1] + l * sin(b), p[2] + l * cos(b) * sin(a)]); }
  return out;
}
/** A form that lies along one length of a limb, moved to where that length is now. `much`: how thick it is of the adult's. */
function along(stations, [a, b], [A, B], much, swell = 1) {
  const d = b.map((v, k) => v - a[k]), l2 = d.reduce((s, v) => s + v * v, 0), D = B.map((v, k) => v - A[k]), share = hypot(...D) / Math.sqrt(l2);
  return stations.map((row) => { const [x, y, z, ...wide] = row, f = ((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / l2, off = [x, y, z].map((v, k) => v - a[k] - f * d[k]); return [...A.map((v, k) => v + f * D[k] + off[k] * share * min(1, much)), ...wide.map((w) => w * much * swell)]; });
}
/** The foot, or the hand: turned as its limb's end is, and so large. */
function carried(points, from, to, much, out, up) {
  const a = (out * Math.PI) / 180, b = (up * Math.PI) / 180;
  return points.map(([x, y, z, ...wide]) => { const u = (x - from[0]) * much, v = (y - from[1]) * much, w = (z - from[2]) * much, s = u * cos(b) - v * sin(b), h = u * sin(b) + v * cos(b); return [to[0] + s * cos(a) - w * sin(a), to[1] + h, to[2] + s * sin(a) + w * cos(a), ...wide.map((r) => r * much)]; });
}

const smoother = (t) => t * t * (3 - 2 * t);
const TAIL = [0, 0.05, 0.12, 0.21, 0.32, 0.45, 0.59, 0.73, 0.85, 0.93, 0.975, 0.994, 1];
/** How much of a bud a tail still is. */
export const bluntOf = (tip) => smoother(min(1, max(0, (tip - 0.12) / 0.38)));
/** How wide and how high the tail's flesh is at a share of its length: a point drawn out, or, where its `tip` is still full, a round bud. */
export function fleshOf({ w, h, tip }, f) {
  const blunt = bluntOf(tip), round = Math.sqrt(max(4e-4, 1 - pow(f, 2.4)));
  return [w * mix(pow(1 - f, 0.8) + tip * f * 0.5, round, blunt), h * mix(pow(1 - f, 0.62) + tip * f * 0.5, round, blunt)];
}
/** Where the tail's own flesh runs: { x, y: its root; long, w, h: half width and half height at the root; tip }. */
const tailOf = (tail) => TAIL.map((f) => { const [w, h] = fleshOf(tail, f); return [tail.x + tail.long * f, tail.y + 0.02 * tail.long * f, 0, w + 1e-3, h + 1e-3, h + 1e-3]; });

const TAD = { // the trunk of a swimming tadpole with legs coming: a broad head, a round belly, a narrow root to its tail
  54: [[0, 9, 0, 5, 2.4, 2.4], [4, 9.3, 0, 13.5, 6, 6], [11, 10, 0, 20, 10, 10], [20, 11, 0, 24.5, 13.5, 13.5], [31, 12, 0, 27.5, 16.5, 17.5], [43, 12.4, 0, 29, 18.4, 21], [58, 12.6, 0, 29.6, 19.2, 24], [76, 13, 0, 27.6, 18.8, 23.6], [92, 14, 0, 21.5, 17.5, 19], [104, 15, 0, 15, 15.6, 13.6], [113, 15.6, 0, 10.5, 13.4, 10.6], [120, 16, 0, 7.4, 10.6, 8.2], [126, 16, 0, 4.4, 6.6, 5]],
};

/** The ball it begins as: 1.2 mm across, so many of the forms' units in radius, and where its middle lies. */
export const BALL = { r: 60.5, x: 60.5, y: 12.5, mm: 1.2 };
/** The seconds of the life at which something begins or ends: the page's own clock (src/lenses/life_play.js) goes by the same. */
export const AT = { ball: 20, folds: 23.2, closed: 25.6, bean: 27, bud: 29, tadpole: 32, feeding: 36, buds: 39, legs: 42.5, arms: 45.2, out: 47.6, tail: 50, stump: 52, froglet: 54, frog: 60 };

const ROWS = 13;
/** An egg-shaped trunk: half its height, half its width, how much more it hangs below than it stands above, and which way it bends. */
const rounded = ({ long = 121, h, w, low = 1, bend = 0, full = 2, y = BALL.y, nose = 0 }) => Array.from({ length: ROWS }, (_, i) => {
  const c = -cos((i * Math.PI) / (ROWS - 1)), x = (long * (1 + c)) / 2, r = pow(max(0, 1 - pow(Math.abs(c), full)), 1 / full) + 1e-3, head = 1 + nose * Math.exp(-pow((c + 0.62) / 0.3, 2));
  return [x, y + bend * (c * c - 0.33) - 0.5 * (low - 1) * h * r * 0.5, 0, w * r * head, h * r * head, h * r * low];
});
/** The height of a trunk's back over a place of it. */
function backOf(trunk, x, z) {
  const i = max(0, min(trunk.length - 2, trunk.findLastIndex((row) => row[0] <= x))), a = trunk[i], b = trunk[i + 1], t = max(0, min(1, (x - a[0]) / (b[0] - a[0] || 1))), [y, w, h] = [1, 3, 4].map((k) => mix(a[k], b[k], t));
  return y + h * Math.sqrt(max(0, 1 - pow(min(1, Math.abs(z) / w), 2)));
}
/** The two folds that rise along the back of the embryo and meet: `apart` at the middle, `more` at the head, so thick, so much above the skin. */
const foldsOn = (trunk, { apart, more, r, up, from = 12, to = 108 }) => Array.from({ length: 7 }, (_, i) => { const f = i / 6, x = mix(from, to, f), z = apart * (1 + more * pow(1 - f, 2)) * (f < 0.12 ? 0.55 : 1) * (f > 0.9 ? 0.6 : 1); return [x, backOf(trunk, x, z) + up - r * [1.3, 0.75, 0.6, 0.6, 0.6, 0.9, 1.9][i], z, r * [0.7, 0.95, 1, 1, 1, 0.9, 0.5][i]]; }); // each end sinks into the back

/** What an egg's worth of living stuff measures: until the tadpole feeds it does not grow (docs/XENOPUS.md), and its size at a moment follows from its shape. */
const EGG = (4 / 3) * Math.PI * pow(BALL.r, 3) * pow(BALL.mm / 121, 3);
function heldIn(trunk, tail) {
  const slab = (rows, square) => { let sum = 0; for (let i = 0; i + 1 < rows.length; i++) { const [a, b] = [rows[i], rows[i + 1]], of = (row) => (Math.PI / 2) * row[3] * (row[4] + row[5]) * square; sum += Math.abs(b[0] - a[0]) * (of(a) + of(b) + Math.sqrt(of(a) * of(b))) / 3; } return sum; };
  return slab(trunk, 1.03) + slab(tailOf(tail).filter((row) => row[0] > 112), 1);
}
const steady = (moment) => ({ ...moment, mm: 121 * pow(EGG / heldIn(moment.trunk, moment.tail), 1 / 3) });

/** What the animal is like at its moments. `s`: seconds of the life as it plays; `nf`: the stage of the standard table a moment is drawn from. */
function momentsOf(adult) {
  const P = partsOf(adult), leg = turnsOf(JOINTS.leg), arm = turnsOf(JOINTS.arm), grown = P.trunk.loft.stations, folded = P.fold.loft.stations;
  const between = (t, more = (row) => row) => TAD[54].map((row, i) => more(row.map((v, k) => mix(v, grown[i][k], t)), i));
  const down = (by) => folded.map(([x, y, z, r]) => [x, y + by, z, r]);
  const NOLEG = { at: [104, 6, 6], bones: [[2.4, 20, -8], [2, -4, -6], [0.8, 0, -4]], thick: 0.05, foot: 0.03, toe: 0.4, spread: 0, out: 0, up: -4 }, NOARM = { at: [40, 4, 12], bones: [[1, 60, -10], [1, 120, -30]], thick: 0.05, hand: 0.05, toe: 0.4 };
  const early = { barbel: 0, back: 0, lips: 0, nose: -14, leg: NOLEG, arm: NOARM }, nofin = { top: 0.02, low: 0.02, from: 40, rise: 0 };
  const inside = (x, y, z, r = 1.2) => ({ eyes: [[x, y, z], [r, r, r * 0.7]], bump: [[x, y, z], [r * 1.5, r * 1.5, r * 1.5]] });
  const T = {
    20: rounded({ h: BALL.r, w: BALL.r }), 22: rounded({ h: 58, w: 59 }), 23.2: rounded({ h: 53, w: 56, full: 2.1, nose: 0.05 }), 25.6: rounded({ h: 45, w: 41, full: 2.2, low: 1.04, bend: 3, nose: 0.09 }),
    27: [[0, 17, 0, 6, 8, 7], [4, 17, 0, 17, 19, 16], [12, 17, 0, 25, 27, 24], [22, 16, 0, 29, 30, 29], [33, 13, 0, 29, 29, 32], [45, 10.6, 0, 30, 28, 35], [58, 9.6, 0, 31, 27.6, 37], [73, 10, 0, 31, 28, 36.6], [87, 12.4, 0, 27.6, 28.6, 33], [99, 15.4, 0, 21.6, 26.4, 26.6], [109, 17.8, 0, 15.6, 22, 20], [117, 19.4, 0, 10.6, 16, 14], [123, 20.2, 0, 5.4, 8.4, 7.6]],
    29: [[0, 13, 0, 5, 7, 7], [4, 13, 0, 14, 16, 15], [12, 13.4, 0, 20.5, 23, 22], [22, 13.6, 0, 23.4, 25, 25], [33, 13, 0, 22.6, 24.4, 27], [45, 12.2, 0, 23.4, 24, 31.6], [58, 12, 0, 25, 24, 34.6], [73, 12.4, 0, 25, 24, 33.6], [87, 13.4, 0, 22, 23.6, 29], [99, 14.6, 0, 17.4, 22.4, 23], [109, 15.4, 0, 13.4, 20, 18], [117, 16, 0, 10, 16, 14], [124, 16.4, 0, 6, 9, 8]],
    32: [[0, 11, 0, 4.6, 5.6, 5.6], [4, 11.4, 0, 12.6, 13.4, 12.6], [12, 12.4, 0, 18.6, 19.6, 18.6], [22, 13, 0, 21, 21.6, 21.4], [33, 13, 0, 20.4, 21, 24], [45, 12.8, 0, 21, 20.8, 29], [58, 12.8, 0, 22.6, 20.8, 31.4], [73, 13, 0, 22, 20.6, 29.6], [87, 13.6, 0, 18.4, 20, 24.6], [99, 14.4, 0, 14.2, 18.8, 18.6], [109, 15, 0, 11, 16.4, 13.6], [117, 15.4, 0, 8, 13, 10.6], [124, 15.6, 0, 5, 7.6, 6.4]],
    34: [[0, 10, 0, 4.6, 4, 4], [4, 10.4, 0, 13, 10.6, 10], [12, 11.4, 0, 20.4, 16.4, 16], [22, 12.2, 0, 23.4, 18.8, 19], [33, 12.6, 0, 23.4, 19, 22], [45, 12.6, 0, 24, 19.2, 26.6], [58, 12.8, 0, 24.6, 19.4, 28.4], [73, 13, 0, 23, 19, 26.4], [87, 13.8, 0, 18.4, 18.2, 21], [99, 14.8, 0, 13.6, 17, 15.6], [109, 15.4, 0, 10.2, 14.8, 11.8], [117, 15.8, 0, 7.4, 11.6, 9.2], [124, 16, 0, 4.6, 6.8, 5.6]],
  };
  // The hind end narrows first, and the bud of the tail is a broad blunt swelling of it, not a thing set on it.
  T[26.3] = T[25.6].map((row, i) => row.map((v, k) => mix(v, T[27][i][k], 0.4 + 0.45 * smoother(i / 12))));
  T[36] = TAD[54].map((row) => row.map((v, k) => (k === 5 ? v * 1.02 : v)));
  return [
    { s: AT.ball, nf: 10, mm: BALL.mm, ...early, trunk: T[20], tail: { x: 78, y: 12.5, long: 22, w: 9, h: 9, tip: 0.1 }, fin: nofin, ...inside(24, 22, 14), fold: foldsOn(T[20], { apart: 27, more: 0.5, r: 3, up: -7 }) },
    steady({ s: 22, nf: 12, ...early, trunk: T[22], tail: { x: 78, y: 12.5, long: 24, w: 10, h: 10, tip: 0.1 }, fin: nofin, ...inside(23, 22, 14), fold: foldsOn(T[22], { apart: 28, more: 0.5, r: 3.4, up: -4 }) }),
    steady({ s: AT.folds, nf: 15, ...early, trunk: T[23.2], tail: { x: 80, y: 13, long: 26, w: 12, h: 12, tip: 0.1 }, fin: nofin, ...inside(21, 22, 15), fold: foldsOn(T[23.2], { apart: 23, more: 0.6, r: 6.2, up: 3.0 }) }),
    steady({ s: AT.closed, nf: 20, ...early, trunk: T[25.6], tail: { x: 82, y: 15, long: 30, w: 18, h: 21, tip: 0.5 }, fin: nofin, ...inside(19, 22, 17, 2), gill: [[32, 11, 22], [8, 9, 8]], fold: foldsOn(T[25.6], { apart: 3.6, more: 1.5, r: 5.2, up: 2.0 }) }),
    steady({ s: 26.3, nf: 21, ...early, trunk: T[26.3], tail: { x: 84, y: 17.4, long: 45, w: 20, h: 23, tip: 0.5 }, fin: nofin, eyes: [[17, 22, 22], [2.4, 2.4, 1.4]], bump: [[17, 22, 20], [6.6, 6.6, 6.2]], gill: [[33, 10.4, 23.6], [8.8, 10.4, 8.4]], fold: foldsOn(T[26.3], { apart: 2.2, more: 1.2, r: 4.6, up: 0 }) }),
    steady({ s: AT.bean, nf: 23, ...early, trunk: T[27], tail: { x: 88, y: 19.0, long: 58, w: 17.5, h: 21.5, tip: 0.4 }, fin: nofin, eyes: [[16, 22, 24.4], [2.8, 2.8, 1.6]], bump: [[16, 22, 21.8], [8.4, 8.4, 8]], gill: [[34, 10, 25.4], [9.5, 11.5, 8.6]], fold: foldsOn(T[27], { apart: 1.6, more: 1, r: 4, up: -2 }) }),
    steady({ s: AT.bud, nf: 28, ...early, trunk: T[29], tail: { x: 92, y: 16.6, long: 96, w: 13, h: 16.5, tip: 0.18 }, fin: { top: 6, low: 4, from: 66, rise: 1 }, eyes: [[15.6, 18.6, 21.2], [3.4, 3.4, 1.9]], bump: [[16, 18.4, 18.8], [6.8, 6.8, 5.6]], gill: [[33, 10.4, 19.4], [8.4, 10, 7]], fold: foldsOn(T[29], { apart: 2, more: 1, r: 3, up: -6 }) }),
    steady({ s: AT.tadpole, nf: 35.5, ...early, back: 0, lips: 0.05, nose: -8, trunk: T[32], tail: { x: 92, y: 15.4, long: 172, w: 11.4, h: 13.6, tip: 0.05 }, fin: { top: 14, low: 11, from: 56, rise: 1 }, eyes: [[17, 17, 18.8], [4, 4, 2.2]], bump: [[17.2, 16.8, 16.8], [5.4, 5.2, 4]], gill: [[31, 11, 15.4], [7.6, 8.4, 6.2]], fold: down(-10) }),
    steady({ s: 34, nf: 41, ...early, lips: 0.1, nose: -4, trunk: T[34], tail: { x: 92, y: 15.5, long: 188, w: 11.6, h: 13.2, tip: 0.04 }, fin: { top: 16, low: 13, from: 60, rise: 1 }, eyes: [[18.6, 17, 20], [4, 4, 2.2]], bump: [[18.8, 16.8, 18], [5.2, 4.8, 3.6]], fold: down(-10) }),
    { s: AT.feeding, nf: 46, ...early, mm: 3.4, lips: 0.15, nose: 0, barbel: 6, trunk: T[36], tail: { x: 92, y: 15.6, long: 208, w: 12, h: 13, tip: 0.04 }, fin: { top: 16.5, low: 14, from: 72, rise: 1 }, eyes: [[20.4, 17.2, 20.8], [3.8, 3.8, 2.2]], bump: [[20.4, 16.9, 18.8], [5, 4.5, 3.4]], fold: down(-9.5) },
    { s: AT.buds, nf: 54, mm: 16.7, nose: 0, trunk: TAD[54], tail: { x: 92, y: 15.6, long: 215, w: 12.5, h: 13, tip: 0.04 }, fin: { top: 15, low: 13, from: 84, rise: 1 }, barbel: 26, fold: down(-9),
      eyes: [[21, 17.5, 20.5], [3.6, 3.6, 2.2]], bump: [[21, 17, 18.6], [5, 4.4, 3.4]], back: 0, lips: 0.2,
      leg: { at: [108, 7, 9], bones: [[9, 22, -8], [8, -4, -6], [3, 0, -4]], thick: 0.3, foot: 0.3, toe: 0.55, spread: 0, out: 0, up: -4 }, arm: { at: [40, 3, 20], bones: [[4, 60, -10], [4, 120, -30]], thick: 0.22, hand: 0.3, toe: 0.5 } },
    { s: AT.legs, nf: 57, mm: 24.5, nose: 0, trunk: between(0.1), tail: { x: 92, y: 15.4, long: 222, w: 12.8, h: 13, tip: 0.04 }, fin: { top: 14, low: 12, from: 88, rise: 1 }, barbel: 24, fold: down(-7),
      eyes: [[20, 18, 19], [3.5, 3.5, 2.3]], bump: [[20.2, 17.3, 17], [5, 4.2, 3.6]], back: 0, lips: 0.4,
      leg: { at: [107, 8, 10.5], bones: [[24, 32, -8], [22, -16, -5], [8, -6, -3]], thick: 0.5, foot: 0.52, toe: 0.8, spread: 0, out: -2, up: -3 }, arm: { at: [39, 4, 21], bones: [[7, 62, -10], [7, 128, -30]], thick: 0.32, hand: 0.4, toe: 0.7 } },
    { s: AT.arms, nf: 59, mm: 24.5, nose: 0, trunk: between(0.28), tail: { x: 92, y: 15, long: 214, w: 12.6, h: 12.6, tip: 0.04 }, fin: { top: 12, low: 10, from: 92, rise: 1 }, barbel: 10, fold: down(-4),
      eyes: [[18.6, 18.2, 16.6], [3.3, 3.2, 2.4]], bump: [[18.8, 17, 14.8], [5, 4, 3.8]], back: 0, lips: 0.6,
      leg: { at: [106, 9.4, 12], bones: [[40, 40, -6], [34, -30, -4], [11, -8, -3]], thick: 0.72, foot: 0.74, toe: 0.92, spread: 0, out: -4, up: -3 }, arm: { at: [38, 6, 21], bones: [[14, 66, -8], [15, 132, -22]], thick: 0.62, hand: 0.68, toe: 0.9 } },
    { s: AT.out, nf: 61, mm: 24.5, nose: 0, trunk: between(0.5), tail: { x: 92, y: 14.6, long: 186, w: 12, h: 11.6, tip: 0.04 }, fin: { top: 7.6, low: 6, from: 98, rise: 1 }, barbel: 1, fold: down(-2),
      eyes: [[17, 17.8, 13.8], [3, 2.9, 2.4]], bump: [[17.2, 16.2, 12.4], [4.9, 3.7, 3.9]], back: 0, lips: 0.8,
      leg: { at: [105, 10.8, 12.6], bones: [[54, 42, -3], [36, -36, -4], [11.5, -4, -5]], thick: 0.86, foot: 0.88, toe: 1, spread: 0, out: -2, up: -2 }, arm: { at: [37, 8, 20], bones: [[17, 62, -7], [19, 135, -15]], thick: 0.86, hand: 0.88, toe: 1 } },
    { s: AT.tail, nf: 63, mm: 22.4, nose: 0, trunk: between(0.74), tail: { x: 92, y: 14.2, long: 118, w: 11.4, h: 9.4, tip: 0.05 }, fin: { top: 2.2, low: 1.6, from: 104, rise: 1 }, barbel: 0.4, fold: down(-0.8),
      eyes: [[15.6, 17.2, 11.4], [2.8, 2.6, 2.4]], bump: [[15.9, 15.5, 10.5], [4.8, 3.5, 4]], back: 0, lips: 0.9,
      leg: { at: [104, 11.8, 12.8], bones: [[62, 42.6, -1], [38.6, -37, -3.4], [11.2, 0, -6]], thick: 0.93, foot: 0.95, toe: 1, spread: 0, out: -1, up: -1 }, arm: { at: [36.4, 9, 19.4], bones: [[17.8, 60.6, -6.6], [19.5, 139, -11.6]], thick: 0.95, hand: 0.96, toe: 1 } },
    { s: AT.stump, nf: 65, mm: 19.6, nose: 0, trunk: between(0.9), tail: { x: 93, y: 13.8, long: 58, w: 11.6, h: 7.4, tip: 0.08 }, fin: { top: 0.3, low: 0.3, from: 108, rise: 0 }, barbel: 0.2, fold: down(-0.2),
      eyes: [[14.8, 16.8, 9.8], [2.6, 2.4, 2.4]], bump: [[15, 14.9, 9.2], [4.8, 3.3, 4.1]], back: 0, lips: 1,
      leg: { ...leg, at: [103.4, 12.3, 13], thick: 0.97, foot: 0.98, toe: 1, spread: 0, out: 0, up: 0 }, arm: { ...arm, thick: 0.98, hand: 0.99, toe: 1 } },
    { s: AT.froglet, nf: 66, mm: 18, nose: 0, trunk: grown.map((row, i) => row.map((v, k) => (k === 3 ? v * (i > 8 ? 0.97 : 1) : v))), tail: { x: 95, y: 13.2, long: 27, w: 9, h: 4.4, tip: 0.1 }, fin: { top: 0.02, low: 0.02, from: 110, rise: 0 }, barbel: 0.1, fold: folded,
      eyes: [[14.4, 16.6, 9.2], [2.55, 2.35, 2.4]], bump: [[14.7, 14.7, 8.6], [4.8, 3.2, 4.1]], back: 0, lips: 1,
      leg: { ...leg, thick: 0.98, foot: 1, toe: 1, spread: 0, out: 0, up: 0 }, arm: { ...arm, thick: 1, hand: 1, toe: 1 } },
    { s: AT.frog, nf: 0, mm: 121, nose: 0, trunk: grown, tail: { x: 97, y: 13.2, long: 22, w: 7, h: 3, tip: 0.1 }, fin: { top: 0.02, low: 0.02, from: 110, rise: 0 }, barbel: 0, fold: folded,
      eyes: [P.eyes.forms[0].ball.at, P.eyes.forms[0].ball.size], bump: [P.bump.ball.at, P.bump.ball.size], back: 0, lips: 1,
      leg: { ...leg, thick: 1, foot: 1, toe: 1, spread: 0, out: 0, up: 0 }, arm: { ...arm, thick: 1, hand: 1, toe: 1 } },
  ].map(sorted);
}
/** Every moment names its numbers in the same order. */
const ORDER = ["s", "nf", "mm", "nose", "trunk", "tail", "fin", "barbel", "fold", "eyes", "bump", "gill", "lips", "leg", "arm"], WITHIN = { tail: ["x", "y", "long", "w", "h", "tip"], fin: ["top", "low", "from", "rise"], leg: ["at", "bones", "thick", "foot", "toe", "out", "up"], arm: ["at", "bones", "thick", "hand", "toe"] };
const sorted = (own) => { const moment = { gill: [[31, 11.6, 6], [3, 3, 3]], ...own }; return Object.fromEntries(ORDER.map((key) => [key, WITHIN[key] ? Object.fromEntries(WITHIN[key].map((one) => [one, moment[key][one]])) : moment[key]])); };

/** A number between its moments: it never passes what it has at either side. */
function hermite(times, rows, s) {
  const n = times.length, at = max(0, min(n - 2, times.findLastIndex((t) => t <= s))), h = times[at + 1] - times[at], t = max(0, min(1, (s - times[at]) / h)), t2 = t * t, t3 = t2 * t;
  const slope = (i, k) => { if (i <= 0 || i >= n - 1) return 0; const a = (rows[i][k] - rows[i - 1][k]) / (times[i] - times[i - 1]), b = (rows[i + 1][k] - rows[i][k]) / (times[i + 1] - times[i]); return a * b <= 0 ? 0 : (2 * a * b) / (a + b); };
  return rows[at].map((v, k) => (2 * t3 - 3 * t2 + 1) * v + (t3 - 2 * t2 + t) * h * slope(at, k) + (3 * t2 - 2 * t3) * rows[at + 1][k] + (t3 - t2) * h * slope(at + 1, k));
}

/** How far back the farthest of its parts comes, one giving way to the next without a jolt. */
const reachOf = (...ends) => { const far = max(...ends), soft = 12; return far + soft * Math.log(ends.reduce((sum, x) => sum + Math.exp((x - far) / soft), 0) / 1); };

/** The life of an adult's file: `at(s)` gives everything there is at a second of it. */
export function lifeOf(adult) {
  const P = partsOf(adult), moments = momentsOf(adult), times = moments.map(({ s }) => s), rows = moments.map(({ s, nf, ...own }) => flat({ ...own, mm: Math.log(own.mm) })), like = (({ s, nf, ...own }) => own)(moments[0]);
  const [LEG, ARM] = [JOINTS.leg, JOINTS.arm], last = times[times.length - 1];
  const at = (s) => {
    const m = refill(like, hermite(times, rows, s)), leg = jointsOf(m.leg), arm = jointsOf(m.arm), { thick: tl, foot } = m.leg, { thick: ta, hand } = m.arm, end = s >= last;
    const on = (form, more) => ({ ...form, ...more }), lofted = (form, stations, more = {}) => on(form, { loft: { ...form.loft, stations }, ...more });
    const ofFoot = (points) => carried(points, LEG[3], leg[3], foot, m.leg.out, m.leg.up), ofHand = (points) => carried(points, ARM[2], arm[2], hand, 0, 0);
    const toed = (points, much, root = points[0]) => points.map(([x, y, z, r]) => [root[0] + (x - root[0]) * much, root[1] + (y - root[1]) * much, root[2] + (z - root[2]) * much, r]);
    const toes = P.tubes.toes.paths.map(({ points }) => ofFoot(toed(points, m.leg.toe))), claws = P.tubes.claws.paths.map(({ points }, i) => ofFoot(toed(points, m.leg.toe, P.tubes.toes.paths[i].points[0])));
    const body = [
      lofted(P.trunk, m.trunk),
      { loft: { stations: tailOf(m.tail), square: 2, smooth: 4 }, join: min(1, max(0, (m.tail.long - 22) / 12)) * mix(6, 16, max(0, 1 - Math.abs(m.tail.long - 46) / 44)), name: "tail" },
      lofted(P.fold, m.fold),
      { ball: { at: m.gill[0], size: m.gill[1] }, mirror: true, join: 5 * min(1, max(0, (m.gill[0][2] - 6) / 6)), name: "gills" },
      on(P.bump, { ball: { at: m.bump[0], size: m.bump[1] } }),
      on(P.nostril, { ball: { ...P.nostril.ball, at: [P.nostril.ball.at[0] + m.nose, P.nostril.ball.at[1], P.nostril.ball.at[2]] } }),
      on(P.mouth, { groove: P.mouth.groove * m.lips }),
      lofted(P.thigh, along(P.thigh.loft.stations, [LEG[0], LEG[1]], [leg[0], leg[1]], tl), { join: P.thigh.join * min(1, tl) }),
      lofted(P.shin, along(P.shin.loft.stations, [LEG[1], LEG[2]], [leg[1], leg[2]], tl), { join: P.shin.join * min(1, tl) }),
      lofted(P.ankle, along(P.ankle.loft.stations, [LEG[2], LEG[3]], [leg[2], leg[3]], mix(tl, foot, 0.5)), { join: P.ankle.join * min(1, tl) }),
      lofted(P.arm, along(P.arm.loft.stations, [ARM[0], ARM[1]], [arm[0], arm[1]], ta), { join: P.arm.join * min(1, ta) }),
      lofted(P.forearm, along(P.forearm.loft.stations, [ARM[1], ARM[2]], [arm[1], arm[2]], ta), { join: P.forearm.join * min(1, ta) }),
    ];
    return {
      s, mm: Math.exp(m.mm), whole: reachOf(m.tail.x + 1.035 * m.tail.long, ...claws.map((points) => points[points.length - 1][0])), end, trunk: m.trunk, fin: m.fin, tail: m.tail, barbel: m.barbel, eyes: m.eyes,
      body: { ...P.body, forms: body }, foot: { ...P.foot, join: P.foot.join * foot, forms: P.foot.forms.map((form) => lofted(form, ofFoot(form.loft.stations), { join: (form.join ?? P.foot.join) * foot })) },
      toes, claws, fingers: P.tubes.fingers.paths.map(({ points }) => ofHand(toed(points, m.arm.toe))), webs: P.webs.map((web, i) => ({ ...web, web: [toes[i], toes[i + 1]], thick: web.thick * foot, sag: web.sag * foot })),
    };
  };
  return { at, times, first: times[0], last, moments };
}
