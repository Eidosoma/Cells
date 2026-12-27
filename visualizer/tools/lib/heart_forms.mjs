// The forms of a human heart with the roots of its great vessels, for tools/build_bodies.mjs.
//
// It is drawn in a frame of its own, in millimetres, as an anatomy plate shows a heart from the front: X to the picture's right, which is the
// body's own left; Y toward the head; Z out of the chest. `heart(place)` turns it into a body by `place`: { at: the frame's origin, x, y, z: its three
// directions there }. The heart itself, without its vessels, is as large as the source of the human's outline says, measured along `HEART_AXES`
// (tests/species_levels.test.mjs); the vessels, the arteries on it and every proportion are the picture's choice, drawn by hand from general knowledge of
// the organ. No scan, drawing or model stands behind them.

import { Skin, spline } from "../../src/lenses/body_field.js";

const { hypot, sin, max, min, floor, sqrt, PI } = Math;
const FRONT = [0, 0, 1];
const unit = (a) => { const l = hypot(...a) || 1; return a.map((v) => v / l); };
const mix = (a, b, t) => a + (b - a) * t;

/** Its own three directions: from its base to its tip, across it, and through it. Along these it is 12, 9 and 6 cm. */
export const HEART_AXES = (() => { const long = unit([0.62, -0.74, 0.26]), across = unit([0.74, 0.62, 0]), through = [long[1] * across[2] - long[2] * across[1], long[2] * across[0] - long[0] * across[2], long[0] * across[1] - long[1] * across[0]]; return { long, across, through }; })();

const loft = (stations, more = {}) => { const { join, name, ...rest } = more; return { loft: { stations, up: FRONT, ...rest }, ...(join === undefined ? {} : { join }), ...(name ? { name } : {}) }; };

/** A vessel [x, y, z, radius] to a clean open cut: a pipe with a wall so thick, open so `deep`; and the same as a form, which shuts light out of what it stands on. */
function vessel(points, { wall = 1.9, deep = 9, each = 1.2, round = 5 } = {}) {
  return { pipe: { points, thin: 0.1, open: { wall, deep }, round, each }, shade: { loft: { stations: points, open: "end", smooth: 3 }, join: 1.5 } };
}
const small = { wall: 1.5, deep: 7, round: 3.4 };
/** Stations along a line from `a` to `b`, closer together toward its end, which is blunt: `wide(t)` gives what stands at each, before the end rounds it off. */
const blunt = (count, make) => Array.from({ length: count }, (_, i) => make(sin(((i / (count - 1)) * PI) / 2)));

/** The lobes of an ear: thick ridges side by side from its back to its free edge, so that furrows run down its face and the edge is scalloped. */
function lobes(back, edge, count, [first, last]) {
  const rows = [back, edge].map((line) => spline(line, 8)), on = (line, t) => { const at = t * (line.length - 1), i = min(line.length - 2, floor(at)); return line[i].map((v, c) => mix(v, line[i + 1][c], at - i)); };
  return Array.from({ length: count }, (_, i) => {
    const t = i / (count - 1), uneven = 1 + 0.09 * sin(2.4 * i + 0.6), [a, b] = rows.map((line) => on(line, t)), r = mix(first, last, t) * uneven, m = a.map((v, c) => mix(v, b[c], 0.5));
    return { loft: { stations: [[...a, 0.8 * r], [...m, r], [...b.map((v, c) => mix(m[c], v, uneven)), 0.86 * r]], smooth: 5 }, join: 2.2 };
  });
}

const LOWER = [
  // The left chamber: a blunt cone that forms the left edge and the tip.
  loft(blunt(15, (t) => { const s = t < 0.34 ? (0.34 - t) / 0.5 : (t - 0.34) / 0.66, bow = 3 * sin(PI * t); return [mix(1, 41, t) + 0.8 * bow, mix(26, -50.5, t) + 0.5 * bow, mix(-13, 9.5, t), 25.6 * (t < 0.34 ? sqrt(1 - s ** 2.3) : max(1e-4, 1 - s ** 1.75) ** 0.6)]; }), { join: 8, smooth: 3 }),
  // The right chamber: across the front, from the groove under the right ear to beside the tip.
  loft([[-24, -2, -1, 8, 5, 7], [-20, -5.5, 1, 17, 11.5, 13], [-14.5, -9.3, 2.8, 23.7, 17.4, 15.3], [-5.5, -14.5, 5, 25.3, 19.8, 14.2], [7, -23, 7, 22.1, 18.2, 12.6], [17.5, -31, 8, 16.6, 15, 11.1], [25.5, -37.2, 8.3, 11.8, 11, 9], [31, -41.4, 8, 7.6, 7.4, 6.6], [34.2, -43.8, 7.7, 4, 4, 3.8], [35.6, -44.8, 7.5, 0.6, 0.6, 0.6]], { join: 7, smooth: 10 }),
  // Its way out, narrowing upward to the lung artery.
  loft([[-1.5, -3.5, 7, 21.3, 16.6, 11.1], [0.5, 6.5, 9.5, 18.2, 14.6, 11.1], [3.5, 16, 10.5, 14.2, 12.6, 11.1], [5.2, 23.5, 11.2, 11.5, 11.2, 10.9], [6.1, 29, 10.8, 9.8, 9.9, 9.9], [6.6, 32.5, 10.4, 8, 8, 8]], { join: 10 }),
];
/** The right upper chamber: the right edge. Its ear lies over the root of the aorta. */
const RIGHT_UPPER = [
  loft([[-31.5, 30, -6.5, 8.7, 8.7, 9.5], [-30.5, 21.5, -6.5, 13.4, 15, 15], [-29, 10, -6, 15.4, 18.4, 17.4], [-27.8, -2.5, -6.3, 15.4, 18, 16.6], [-27.6, -12, -7.7, 14.1, 15.8, 14.8], [-27.8, -18, -9.4, 11.6, 12.6, 12], [-28, -22, -11, 7.4, 7.6, 7.6], [-28.1, -24, -11.7, 4, 4, 4]], { join: 3, smooth: 8 }),
  loft([[-34, 16.5, 1, 11, 9.5, 9.5], [-26.5, 20.5, 6.5, 10.6, 7.6, 8.7], [-18.5, 24, 11.5, 9, 5.8, 7.4], [-12, 26.5, 14.3, 7, 4.4, 6], [-8, 28, 15.5, 5, 3.6, 5]], { join: 2, smooth: 6 }),
  ...lobes([[-30, 22, 7.5], [-19, 26.5, 13.5], [-7.5, 30.5, 16.5]], [[-26.5, 8.5, 8], [-15, 13.5, 13.5], [-5, 23.5, 16]], 6, [6.3, 4]),
];
/** The veins from the lungs, two from each side, to the left upper chamber, which is drawn out a little toward each. */
const LUNG_VEINS = [
  [[-19.5, 28, -26, 4], [-28, 30, -26.5, 6.3], [-38, 31.8, -27, 5.9], [-53, 34, -27.5, 5.9]], [[-19, 18, -27.5, 4], [-28, 16.8, -28, 6.3], [-38, 14.8, -28.5, 5.8], [-51, 12, -28.5, 5.8]],
  [[17.5, 27.5, -26, 4], [25, 30.5, -27.5, 6.3], [33, 32.7, -28.5, 5.9], [44.5, 35, -30, 5.9]], [[18, 17.5, -27, 4], [26, 17.8, -28.5, 6.3], [34, 17, -29.5, 5.8], [45, 14.7, -31, 5.8]],
];
/** The left upper chamber, behind; its ear comes round beside the lung artery. */
const LEFT_UPPER = [
  loft([[-26, 22.5, -24.5, 9.5, 8.7, 9.5], [-16.5, 23.5, -25, 14.2, 11.9, 11.9], [-1.5, 23.5, -25, 15.8, 12.6, 12.6], [13, 23, -24, 14.2, 11.9, 11.9], [23.5, 22, -21.5, 10.3, 8.7, 8.7]], { join: 4 }),
  ...LUNG_VEINS.map(([[x, y, z], b]) => loft([[mix(b[0], x, 1.6), mix(b[1], y, 1.6), mix(b[2], z, 1.6), 9.5], [mix(b[0], x, 0.5), mix(b[1], y, 0.5), mix(b[2], z, 0.5), 7.8], [b[0], b[1], b[2], 5.6]], { join: 9 })),
  loft([[25, 21.5, -19.5, 9, 6.6], [31.5, 21, -11, 9, 5.6], [33, 20.5, -1.5, 8.4, 5.2], [29.5, 20.5, 6.5, 7.2, 4.4], [24.5, 21, 11.2, 5.6, 3.6], [22.5, 21.3, 12.6, 4.4, 3]], { up: [[0.7, 0, -0.3], [1, 0, 0.2], [0.95, 0, 0.4], [0.7, 0, 0.7], [0.5, 0, 0.9]], join: 8, smooth: 6 }),
  ...lobes([[32.5, 26, -11], [34.5, 26, -1.5], [31, 26, 7.5], [23.5, 26, 13]], [[33, 15.5, -11], [35, 14.5, -1.5], [31, 15.8, 7.5], [23, 17.8, 12.5]], 6, [5.2, 3.6]),
];
const VESSELS = [
  vessel([[-5.5, 12, -3, 11], [-8, 25, -1.5, 13.4], [-11, 35, 0, 12.4], [-14, 46, -0.5, 12.1], [-14, 56, -3, 12], [-10, 64, -7.5, 11.6], [-3, 68, -15, 11.3], [5.5, 66, -22.5, 10.7], [12.5, 59, -28.5, 10.2], [15.5, 49, -32, 9.9], [16.5, 37.5, -32.5, 9.7]], { wall: 2.3 }), // the aorta: up, over to the left and back, and a little way down
  vessel([[-10, 66, -8, 9.5], [-12, 73, -7.2, 6.6], [-14.5, 80, -6.3, 5.8], [-18.5, 87, -5, 5.6], [-22.5, 92.5, -4, 5.7]], { ...small, wall: 1.6 }), vessel([[-2.8, 69.5, -15, 7], [-3, 77, -15, 4.5], [-2.8, 83, -14.7, 4], [-2.2, 92, -13.5, 4.1]], small), vessel([[6, 66.5, -22.5, 7.6], [7.4, 74, -23.3, 5.1], [9.2, 81, -23.6, 4.5], [13.5, 89.5, -23.5, 4.5]], small), // its three branches
  vessel([[4.3, 23, 11, 9.6], [5.6, 28, 10.7, 11.4], [6.8, 33, 9.9, 12.5], [7.9, 38, 8.6, 12.7], [10, 43.5, 5.5, 12.3], [13.5, 48.5, -0.5, 11.8], [18, 51, -7, 10.6], [24.5, 51.5, -13, 9.5], [32.5, 50, -19.5, 8.8], [40.5, 47.5, -24, 8.5]], { wall: 2 }), // the lung artery, before the aorta and to the left
  vessel([[14, 47, -2, 8.5], [3.5, 45.5, -12, 9.2], [-8.5, 45, -17, 9], [-23, 45.5, -19.5, 8.6], [-38.5, 45.5, -21, 8.3], [-51, 44.5, -23, 8.2]], { wall: 1.8 }), // its right branch, behind the aorta and the vein
  vessel([[-31, 19, -5.5, 9], [-31.6, 27, -5.2, 10.6], [-32.2, 35, -4.7, 10], [-33, 46, -4, 9.3], [-34.2, 58, -3.5, 9.1], [-36, 69, -2.5, 9.4]]), vessel([[-28.5, -10, -10.5, 8], [-28.5, -19, -12, 10.2], [-28.3, -28, -13.5, 9.9], [-28, -38.5, -14.5, 10]]), // the two great veins
  ...LUNG_VEINS.map((points) => vessel(points, { ...small, each: 1 })),
];
/** Lines on the skin: grooves, and the arteries that lie in them: [x, y, z, radius], each point brought onto the skin. */
const BETWEEN = [[16, 21, 15.5], [17, 10, 20.5], [18.5, -1.5, 21.5], [21, -13, 21], [25, -24, 19], [29.5, -34, 16], [33, -41.5, 13], [35, -48, 6.5], [31.5, -48.5, -1.5]]; // before, between the lower chambers
const ROUND = [[-8.5, 21.5, 10.5], [-13.5, 13, 16], [-17.5, 5, 17], [-21.5, -4, 15.5], [-25, -13, 12.5], [-28.5, -20.5, 6], [-29.5, -25.5, -3], [-24.5, -26, -15.5], [-15.5, -20, -25]]; // round the right, between upper and lower
const grooves = [{ points: BETWEEN, deep: 2.6, wide: 13 }, { points: ROUND, deep: 3, wide: 11 }, { points: [[32.5, 12, 6.5], [35.5, 9.5, -4.5], [31.5, 7, -20], [18.5, 4.5, -31], [2.5, 0.5, -31.5], [-11, -10.5, -28.5]], deep: 2.6, wide: 11 }, { points: [[-8, -10.5, -28], [4, -21, -24.5], [16, -33.5, -16.5], [26.5, -44, -5]], deep: 2, wide: 9 }];
const BEFORE = [[16.5, 25.5, 10.5, 2.1], [15.8, 20, 16.5, 2.05], [17, 10, 20.5, 1.95], [18.5, -1.5, 21.5, 1.8], [21, -13, 21, 1.6], [25, -24, 19, 1.4], [29.5, -34, 16, 1.2], [33, -41.5, 13, 1], [35.5, -48, 6.5, 0.8], [32.5, -49.5, -1.5, 0.5]];
const ABOUT = [[-6.5, 22.5, 10.5, 2], [-9.5, 17.5, 14.5, 2], [-13.5, 12, 16, 2], [-17.5, 4, 17, 1.95], [-21, -5, 15.5, 1.9], [-25, -13.5, 12.5, 1.8], [-28.5, -20.5, 6, 1.7], [-29.5, -25.5, -3, 1.6], [-24.5, -26, -15.5, 1.5], [-15.5, -20, -25, 1.4], [-8, -10.5, -29, 1.4], [4, -21, -24.5, 1.2], [16, -33.5, -16.5, 0.9], [25.5, -43.5, -6, 0.5]];
const arteries = [
  BEFORE, [[17.2, 8, 20.5, 1.4], [22.5, 2, 20.5, 1.35], [28, -4.5, 18, 1.2], [32, -13, 15, 1], [36.5, -21, 10, 0.75], [39, -30, 5.5, 0.45]], [[27.6, -4, 18, 0.9], [33, -7, 14, 0.8], [38, -14, 8, 0.6], [40.5, -21, 3, 0.35]],
  [[19.5, -7.5, 21, 1.2], [24, -14, 20.5, 1.1], [28, -22, 18, 0.9], [33, -29, 13.5, 0.7], [36, -36.5, 8.5, 0.4]], [[18.6, -3, 21.5, 0.95], [13.5, -7, 24, 0.85], [9.5, -14, 25, 0.6], [8, -20, 24, 0.35]], [[22.3, -17, 20.5, 0.8], [17, -21, 22, 0.7], [13.5, -28, 21, 0.4]], [[16.7, 14, 19, 0.85], [11, 13, 22, 0.7], [6, 9, 24, 0.4]],
  ABOUT, [[-11.5, 14.8, 15.5, 1.15], [-6, 13.5, 20.5, 1.05], [0, 10.5, 23.5, 0.85], [3.5, 5, 25, 0.6], [7.5, 1.5, 25, 0.35]], [[-18.5, 1.5, 17, 1.25], [-13, -3, 21.5, 1.15], [-7.5, -9.5, 24, 0.95], [-3.5, -17, 24.5, 0.7], [2, -23.5, 23.5, 0.4]], [[-7.3, -9.8, 24, 0.75], [-1.5, -10.5, 25, 0.6], [3.5, -13.5, 25, 0.35]],
  [[-25.7, -15, 11.5, 1.5], [-20.5, -23, 13, 1.4], [-13.5, -28.5, 14.5, 1.25], [-4.5, -34, 14.5, 1.1], [5, -38.5, 13.5, 0.9], [14, -42, 12.5, 0.7], [21.5, -45, 10.5, 0.4]], [[-17.5, -25.5, 14, 0.85], [-12, -24, 18, 0.7], [-7, -25.5, 20.5, 0.4]],
  [[18, 24.5, 9.5, 1.7], [26, 14.5, 11.5, 1.7], [32, 11.5, 6.5, 1.65], [35.5, 9.5, -3.5, 1.6], [33.5, 7.5, -15, 1.4], [27, 5.5, -26, 1.2], [15, 3, -31.5, 0.9], [5, 0.5, -32, 0.5]], [[31, 11.5, 7.5, 1.2], [36, 3, 8, 1.1], [39.5, -6, 5, 0.9], [41.5, -15.5, 1.5, 0.6], [42.5, -24, -1.5, 0.35]], [[35, 9, -6.5, 1.2], [39, 0, -9, 1.1], [41, -10.5, -9.5, 0.9], [41.5, -21, -8.5, 0.65], [40.5, -31, -5.5, 0.35]],
  [[-1, -14.5, -28, 0.9], [8, -13, -30, 0.8], [18, -17, -28, 0.6], [26, -23, -23, 0.35]], [[8, -25, -22, 0.8], [17, -25, -24, 0.65], [26, -31, -18.5, 0.35]],
];

/** The parts of its line drawing (heart_plate.mjs): the chambers without the lobes of their ears, the vessels, and the groove between the lower chambers. */
export const LINE_PARTS = (() => {
  const pipes = (name, which, more = {}) => ({ name, forms: which.map((i) => VESSELS[i].shade), ends: which.map((i) => { const { points } = VESSELS[i].pipe, to = points.at(-1); return { from: points.at(-2).slice(0, 3), to: to.slice(0, 3), r: to[3] }; }), of: name, ...more });
  const [aorta] = VESSELS, stretch = (from, to) => [{ loft: { ...aorta.shade.loft, stations: aorta.shade.loft.stations.slice(from, to) }, join: 1.5 }];
  return [
    { name: "lower chambers", forms: LOWER, lines: [BETWEEN.slice(0, -1)], of: "lower" }, { name: "right upper chamber", forms: RIGHT_UPPER.slice(0, 2), of: "right" }, { name: "left upper chamber", forms: LEFT_UPPER.slice(0, 6), of: "left" },
    pipes("aorta and its branches", [1, 2, 3], { forms: [...stretch(0, 8), ...[1, 2, 3].map((i) => VESSELS[i].shade)] }), pipes("aorta behind the heart", [0], { forms: stretch(6), of: "aorta and its branches" }),
    pipes("lung artery", [4]), pipes("right branch of the lung artery", [5]), pipes("upper great vein", [6]), pipes("lower great vein", [7]), pipes("lung veins", [8, 9, 10, 11]),
  ];
})();

/** A form of the heart's frame set in a body. */
function placed(form, { at, x, y, z }) {
  const go = (v) => [0, 1, 2].map((k) => v[0] * x[k] + v[1] * y[k] + v[2] * z[k]), put = (p) => go(p).map((v, k) => v + at[k]), out = structuredClone(form);
  out.loft.stations = out.loft.stations.map(([a, b, c, ...rest]) => [...put([a, b, c]), ...rest]);
  if (Array.isArray(out.loft.up)) out.loft.up = Array.isArray(out.loft.up[0]) ? out.loft.up.map(go) : go(out.loft.up);
  return out;
}

/** A point brought onto a skin, `sunk` below it. */
function onto(field, point, sunk = 0) {
  let q = point.slice(0, 3);
  const e = 0.3;
  for (let k = 0; k < 16; k++) {
    const d = field.at(...q) + sunk, g = [0, 1, 2].map((i) => { const a = [...q], b = [...q]; a[i] += e; b[i] -= e; return field.at(...a) - field.at(...b); }), n = hypot(...g) || 1;
    q = q.map((v, i) => v - (g[i] / n) * d * 0.8);
  }
  return q;
}
/** An artery never runs quite straight: it swings a little from side to side, as `which` of them it is has it. */
const winding = (rows, which) => rows.map(([x, y, z, r], i) => { const s = min(1, i / 4) * (0.35 + 0.35 * r), t = 1.15 * i + 2.1 * which; return [x + s * sin(t), y + 0.6 * s * sin(t + 0.9), z, r]; });

const lines = (field, list) => list.map(({ points, deep, wide }) => ({ loft: { stations: spline(points, 3).map((p) => [...onto(field, p), 0]), smooth: 1 }, groove: deep, wide }));
/** The heart without its vessels: what its size is measured on. */
export const muscle = () => new Skin([...LOWER, ...RIGHT_UPPER, ...LEFT_UPPER], { join: 3 });

/**
 * The heart in a body: its chambers as three skins, the vessels as pipes and the arteries as threads on them. The first skin carries, as what only shuts out
 * light, all that stands beside it, and the rest is shaded by that skin (`on`): so each is as crisp where it meets another as where it is alone.
 */
export function heart(place) {
  const all = muscle(), upper = [...RIGHT_UPPER, ...LEFT_UPPER], shades = VESSELS.map(({ shade }) => shade), whole = new Skin([...LOWER, ...upper, ...lines(all, grooves)], { join: 3 }), set = (forms) => forms.map((form) => placed(form, place));
  const put = ({ points, ...rest }) => ({ ...rest, points: points.map(([x, y, z, r]) => [...placed({ loft: { stations: [[x, y, z]] } }, place).loft.stations[0], r]) });
  const skin = (name, forms, cells, coarse, more = {}) => ({ name, kind: "organ", of: "organ", cells, coarse, reach: 0.1, through: 0.08, join: 3, forms: set(forms), ...more });
  // Each artery on the skin; a branch springs from the middle of the one it leaves.
  const threads = [];
  for (const [i, points] of arteries.entries()) {
    const own = winding(spline(points, 3), i).map(([x, y, z, r]) => [...onto(whole, [x, y, z], 0.2 * r), r]), apart = (p) => hypot(p[0] - own[0][0], p[1] - own[0][1], p[2] - own[0][2]);
    const from = threads.flat().reduce((best, p) => (apart(p) < apart(best) ? p : best), [1e3, 0, 0, 0]);
    if (apart(from) < 5) own[0] = [...from.slice(0, 3), 0.8 * own[0][3]];
    threads.push(own);
  }
  return {
    skins: [
      skin("the heart's lower chambers", [...LOWER, ...lines(all, grooves)], 105, 0.55, { shades: set([...upper, ...shades]) }),
      skin("the right upper chamber", RIGHT_UPPER, 82, 0.58, { on: "the heart's lower chambers" }),
      skin("the left upper chamber", LEFT_UPPER, 92, 0.52, { on: "the heart's lower chambers" }),
    ],
    tubes: [
      { name: "the heart's own arteries", kind: "tube", of: "organ", on: "the heart's lower chambers", paths: threads.map((points) => put({ points, paint: 0.6, each: 0.7 })) },
      { name: "the great vessels", kind: "organ", of: "organ", on: "the heart's lower chambers", paths: VESSELS.map(({ pipe }) => put(pipe)) },
    ],
  };
}
