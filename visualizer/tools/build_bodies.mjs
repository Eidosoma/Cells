#!/usr/bin/env node
// Writes the finer shapes of organs and bodies, data/species/bodies/<species>.json: the forms
// that src/lenses/body_field.js joins into a skin and src/lenses/body_mesh.js makes blades and tubes of.
//
//   node tools/build_bodies.mjs [species ...]
//
// Every size that a species' own shape file gives with a source is kept (a frog's length and widths, a mouse's length, tail and ears,
// a heart's 12 by 9 by 6 cm, a body 1.7 m long). All else, every proportion and detail, is the picture's choice, drawn by hand from what
// is generally known of the animal or plant; none of it is a measurement, and each file says so. No outside shape is used.

import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Skin } from "../src/lenses/body_field.js";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "data", "species", "bodies");
const { sin, cos, PI, hypot, max, min, abs } = Math;
const rad = (deg) => (deg * PI) / 180;
const pick = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined));
const loft = (stations, { join, mirror, carve, ...rest } = {}) => ({ loft: { stations, ...rest }, ...pick({ join, mirror, carve }) });
const rod = loft;
const ball = (at, size, { turn, square, ...rest } = {}) => ({ ball: { at, size, ...pick({ turn, square }) }, ...pick(rest) });
const groove = (points, deep, wide, more = {}) => ({ loft: { stations: points.map((p) => [...p, 0]) }, groove: deep, wide, ...pick(more) });
const ridge = (points, high, wide, more = {}) => ({ loft: { stations: points.map((p) => [...p, 0]) }, ridge: high, wide, ...pick(more) });
const mix = (a, b, t) => a + (b - a) * t;
const step = (a, b, x) => { const t = max(0, min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
function widthAt(rows, x) { for (let i = 1; i < rows.length; i++) if (x <= rows[i][0]) return mix(rows[i - 1][1], rows[i][1], max(0, (x - rows[i - 1][0]) / (rows[i][0] - rows[i - 1][0]))); return rows.at(-1)[1]; }

// ---------------------------------------------------------------------------------------------------------------- planarian (µm)

function planarian() {
  // The worm lies in a slow curve behind its head; the head, its brain and the sheet over them stay where the outline has them.
  const sway = (x) => 330 * step(2200, 9800, x) * sin((x - 2200) / 1750);
  const width = [[0, 6], [70, 170], [170, 262], [320, 350], [480, 408], [640, 436], [820, 432], [1000, 410], [1250, 412], [1600, 448], [2200, 520], [3000, 596], [3900, 642], [4900, 652], [5800, 630], [6700, 574], [7600, 484], [8400, 372], [9100, 240], [9600, 128], [9880, 52], [10000, 5]];
  const forms = [
    loft(width.map(([x, w]) => [x, 0, sway(x), w, 0.335 * w + 8 * step(0, 300, x), 0.27 * w + 6]), { square: 2.15 }),
    ball([700, -18, 452], [205, 46, 118], { turn: [0, 24, 0], join: 150, mirror: true }), // the blunt lobes at the head's sides
    ridge([1500, 2600, 3800, 5200, 7000].map((x) => [x, 0.335 * widthAt(width, x), sway(x)]), 26, 210), // the back's low crest
    ridge([5300, 5700, 6200, 6700, 7050].map((x) => [x, 0.32 * widthAt(width, x), sway(x)]), 34, 260), // raised over the pharynx
  ];
  // The brain: two lobes joined in front, an arch, over two cords that run to the tail with rungs between them.
  const lobe = [[1330, -46, 262, 40, 26], [1180, -44, 252, 62, 42], [1030, -40, 238, 100, 62], [880, -34, 216, 138, 82], [740, -30, 190, 142, 88], [610, -30, 158, 118, 78], [520, -34, 104, 92, 62], [482, -36, 36, 78, 54], [478, -36, 0, 74, 52]];
  const brain = { name: "brain", kind: "organ", of: "organ", cells: 190, reach: 0.06, through: 0.06, join: 40, forms: [loft(lobe, { mirror: true }), ...[0, 1, 2, 3, 4, 5].map((i) => ball([590 + i * 118, 6, 196 + i * 11 - (i === 0 ? 24 : 0)], [52, 46, 60], { join: 46, mirror: true }))] };
  const apart = (x) => mix(262, 300, step(1300, 4200, x)) * (0.2 + 0.8 * min(1, widthAt(width, x) / 480)), low = (x) => -0.12 * widthAt(width, x) - 12;
  const cord = (s) => Array.from({ length: 24 }, (_, i) => { const x = 1280 + i * 362; return [x, low(x), sway(x) + s * apart(x), mix(34, 12, i / 23)]; });
  const rungs = Array.from({ length: 21 }, (_, i) => { const x = 1560 + i * 372, a = apart(x), y = low(x); return { points: [[x, y, sway(x) - a, 9], [x + 26, y - 8, sway(x), 7.5], [x, y, sway(x) + a, 9]] }; });
  const fan = Array.from({ length: 9 }, (_, i) => { const x = mix(560, 1190, i / 8), z = mix(200, 330, sin((PI * (i + 1)) / 10)), out = widthAt(width, x) * 0.93, lean = mix(-190, 150, i / 8); return { points: [[x, -30, z * 0.9, 19], [x + lean * 0.45, -34, mix(z, out, 0.5), 12], [x + lean, -30, out, 5]] }; });
  const twigs = Array.from({ length: 20 }, (_, i) => { const x = 1500 + i * 390, w = widthAt(width, x), a = apart(x), y = low(x); return { points: [[x, y, sway(x) + a, 9], [x + 50, y, sway(x) + mix(a, w, 0.5), 6.5], [x + 90, y + 6, sway(x) + 0.9 * w, 3]] }; });
  const across = (paths) => paths.map(({ points }) => ({ points: points.map(([x, y, z, r]) => [x, y, 2 * sway(x) - z, r]) }));
  // The gut: one branch forward, two back round the pharynx, each with side branches that fork.
  const gut = [], fork = (x, z0, s, reach, lean, r) => {
    const w = widthAt(width, x) * reach, y = 0.02 * w, m = [x + lean * 0.5, y, z0 + s * w * 0.45, r * 0.86];
    gut.push({ points: [[x, y, z0, r], m, [x + lean, y, z0 + s * w * 0.86, r * 0.5]], thin: 0.6 }, { points: [m, [x + lean * 0.5 + 95, y, z0 + s * w * 0.68, r * 0.6], [x + lean * 0.4 + 170, y, z0 + s * w * 0.84, r * 0.34]], thin: 0.6 });
  };
  gut.push({ points: [[5250, 10, 92], [4400, 12, 84], [3300, 12, 74], [2300, 14, 60], [1560, 22, 40]].map(([x, y, r]) => [x, y, sway(x), r]), thin: 0.6 });
  for (const s of [1, -1]) gut.push({ points: [[5150, 10, 0, 84], [5500, 8, 190, 76], [6200, 6, 235, 70], [7100, 4, 190, 58], [8000, 2, 130, 46], [8900, 0, 78, 30], [9400, 0, 48, 14]].map(([x, y, z, r]) => [x, y, sway(x) + s * z, r]), thin: 0.6 });
  for (let i = 0; i < 9; i++) for (const s of [1, -1]) { const x = 1880 + i * 372 + (s > 0 ? 120 : 0); fork(x, sway(x), s, 0.94, -60 + 14 * i, mix(40, 54, i / 8)); }
  for (let i = 0; i < 10; i++) for (const s of [1, -1]) { const x = 5520 + i * 352 + (s > 0 ? 90 : 0), z = 235 * (x < 7100 ? 0.95 : mix(0.8, 0.28, step(7100, 9000, x))), w = widthAt(width, x); fork(x, sway(x) + s * z, s, max(0.1, (0.94 * w - z) / w), 130 + 8 * i, mix(48, 22, i / 9)); }
  return {
    note: "A planarian flatworm: its body with two eyes, a brain of two lobes with two nerve cords, a branching gut and a pharynx. Its length, its head and the place of its brain are the outline's own (data/species/shapes/planarian.json); every other shape and size, and the curve it lies in, are the picture's choice.",
    unit_um: 1, within: true, tissue_on: { x: 790, z: 0, on: "body" },
    skins: [
      { name: "body", kind: "skin", of: "body", cells: 300, coarse: 0.72, reach: 0.02, through: 0.03, join: 60, forms, fine: { x: [[0, 1300, 0.55]] } }, brain,
      { name: "pharynx", kind: "inside", of: "body", cells: 90, forms: [loft([[5380, -6, 60, 52], [5620, -8, 112, 84], [6100, -10, 126, 90], [6600, -12, 112, 82], [6900, -14, 96, 70]].map(([x, y, w, h]) => [x, y, sway(x), w, h]))] },
      { name: "eyes", kind: "eye", of: "body", cells: 90, forms: [ball([492, 104, 176], [44, 22, 34], { turn: [18, -22, 0], mirror: true })] },
    ],
    blades: [],
    tubes: [
      { name: "nerve cords", kind: "tube", of: "organ", paths: [{ points: cord(1) }, { points: cord(-1) }, ...rungs, ...twigs, ...across(twigs), ...fan, ...across(fan)] },
      { name: "gut", kind: "inside", of: "body", paths: gut },
    ],
    natural: { skin: "#6d5138", second: "#a98c67", organ: "#e9dcc3", inside: "#7a4a33", eye: "#17120f", pattern: "speckle" },
  };
}

// ---------------------------------------------------------------------------------------------------------------- human (mm)

function human() {
  // Lying on the back: x from the crown to the feet, y toward the front of the body, z across. A body so laid has its own left at -z.
  const J = 14, both = { mirror: true };
  const trunk = [
    loft([[262, -18, 0, 58, 50, 56], [284, -14, 0, 84, 54, 70], [308, -8, 0, 132, 64, 84], [340, -4, 0, 164, 82, 94], [395, -2, 0, 169, 102, 100], [450, 0, 0, 164, 108, 100], [510, 0, 0, 153, 106, 98], [575, -2, 0, 141, 97, 92], [640, -4, 0, 137, 91, 87], [700, -5, 0, 146, 91, 92], [760, -7, 0, 160, 92, 102], [815, -8, 0, 168, 88, 110], [858, -10, 0, 158, 78, 104], [892, -12, 0, 122, 56, 82]], { square: 2.5, smooth: 3 }),
    ball([418, 66, 74], [70, 36, 80], { turn: [0, 8, 0], join: 46, ...both }), ball([470, 14, 112], [120, 78, 48], { join: 40, ...both }), ball([375, -70, 84], [80, 32, 70], { join: 40, ...both }),
    loft([[170, -24, 0, 54, 46, 50], [215, -22, 0, 55, 50, 48], [250, -18, 0, 57, 50, 50], [288, -14, 0, 70, 52, 58]], { join: 26 }),
    rod([[222, -44, 34, 26], [262, -40, 74, 30], [300, -30, 132, 33], [318, -18, 170, 34]], { join: 34, ...both }),
    ball([334, 0, 186], [58, 52, 46], { turn: [0, -14, 0], join: 34, ...both }), ball([846, -74, 68], [84, 50, 66], { join: 34, ...both }),
  ];
  const head = [
    ball([96, -14, 0], [96, 94, 75], { join: 10 }), ball([72, 24, 0], [66, 56, 61], { join: 26 }),
    loft([[96, 30, 0, 61, 48, 60], [130, 31, 0, 60, 50, 60], [165, 35, 0, 53, 48, 54], [194, 39, 0, 42, 42, 44], [212, 43, 0, 29, 32, 32]], { join: 24 }),
    rod([[150, -8, 58, 13], [188, 14, 49, 12], [209, 46, 26, 13], [214, 56, 0, 14]], { join: 20, ...both }), ball([210, 68, 0], [15, 15, 19], { join: 16 }),
  ];
  // What lies on the skin is put there by the skin's own height: `off` above its middle line's place on it.
  const face = new Skin(head, { join: J }), chest = new Skin(trunk, { join: J }), lay = (skin) => (x, z, off, ...r) => [x, skin.heightAt(x, z) + off, z, ...r], f = lay(face), c = lay(chest);
  const forms = [
    ...trunk,
    rod([c(196, 46, -7, 8), c(236, 34, -5, 8.5), c(276, 18, -4, 7)], { join: 14, ...both }), rod([c(292, 14, -4, 8), c(300, 62, -4, 7.5), c(296, 112, -5, 7.5), c(306, 156, -6, 8)], { join: 16, ...both }),
    groove([c(330, 0, 0), c(420, 0, 0), c(500, 0, 0), c(600, 0, 0), c(690, 0, 0)], 2.6, 24), ball(c(676, 0, 2), [8, 10, 6], { carve: true, join: 8 }),
    ridge([c(512, 14, 0), c(552, 58, 0), c(592, 100, 0), c(606, 124, 0)], 4, 32, both), ridge([c(708, 128, 0), c(756, 108, 0), c(806, 74, 0), c(840, 44, 0)], 3.4, 30, both),
    groove([c(530, 74, 0), c(620, 72, 0), c(700, 66, 0)], 2.2, 30, both), groove([c(490, 26, 0), c(486, 84, 0), c(462, 132, 0)], 3, 26, both),
    // Legs.
    loft([[826, -10, 86, 76, 72, 88], [880, -4, 92, 84, 82, 88], [960, 2, 95, 81, 84, 82], [1050, 4, 96, 72, 76, 70], [1140, 2, 97, 60, 64, 58], [1205, 0, 98, 53, 56, 52], [1245, 1, 98, 52, 52, 50], [1290, -2, 99, 50, 44, 56], [1350, -8, 100, 53, 42, 66], [1420, -8, 101, 48, 38, 58], [1500, -4, 101, 36, 32, 41], [1570, -2, 101, 28, 29, 33], [1616, -2, 101, 29, 30, 36], [1642, -6, 101, 28, 30, 34]], { join: 30, ...both }),
    ball([1226, 40, 98], [30, 16, 26], { join: 20, ...both }), ball([1016, 40, 118], [130, 40, 42], { join: 40, ...both }), ball([1130, 36, 74], [66, 26, 24], { join: 30, ...both }),
    ball([1340, -46, 116], [84, 34, 30], { join: 30, ...both }), ball([1350, -46, 82], [92, 36, 28], { join: 30, ...both }),
    ball([1608, 0, 130], [13, 13, 8], { join: 14, ...both }), ball([1600, 6, 73], [14, 13, 8], { join: 14, ...both }),
    // Feet: toes up and a little outward.
    loft([[1652, -40, 99, 26, 24, 27], [1650, -20, 99, 31, 32, 33], [1649, 6, 100, 32, 34, 36], [1654, 36, 103, 35, 28, 32], [1662, 68, 106, 41, 22, 25], [1670, 98, 110, 45, 17, 18], [1674, 116, 112, 43, 13, 14]], { up: [-1, 0, 0], join: 26, ...both }),
    ...[[84, 154, 13, 11], [102, 151, 9, 7.8], [117, 146, 8.6, 7.4], [131, 139, 8.2, 7], [144, 130, 8, 6.8]].map(([z, y, a, b], i) => rod([[1673, 106 - i * 4, z - 1, a], [1675, mix(106, y, 0.6), z, a * 0.94], [1675, y, z + 1, b]], { join: 5, ...both })),
    // Arms, the palms up.
    loft([[330, 0, 196, 46, 46, 46], [400, 3, 214, 47, 49, 47], [470, 5, 229, 45, 48, 46], [545, 2, 244, 40, 42, 42], [606, -1, 256, 39, 38, 40], [640, 0, 263, 41, 38, 38], [690, 3, 272, 43, 39, 38], [750, 5, 280, 38, 35, 35], [820, 5, 289, 31, 27, 27], [874, 5, 296, 27, 20, 20], [900, 5, 300, 28, 17, 18]], { join: 24, ...both }),
    ball([468, 34, 224], [78, 24, 30], { turn: [0, -12, 0], join: 30, ...both }), ball([470, -34, 234], [84, 26, 30], { turn: [0, -12, 0], join: 30, ...both }), ball([680, 14, 292], [76, 24, 22], { turn: [0, -9, 0], join: 28, ...both }), ball([690, 12, 254], [72, 24, 20], { turn: [0, -9, 0], join: 28, ...both }),
    // Hands.
    loft([[894, 4, 299, 27, 16, 16], [920, 4, 303, 35, 14, 15], [950, 5, 307, 42, 13, 14], [982, 6, 311, 43, 11, 12], [994, 7, 312, 38, 9, 10]], { square: 2.5, join: 10, ...both }),
    ball([926, 12, 281], [32, 12, 15], { turn: [0, 14, 0], join: 10, ...both }), ball([930, 11, 326], [34, 10, 13], { turn: [0, -6, 0], join: 10, ...both }),
    ...[[279, 272, 74, 9.4], [301, 298, 84, 9.8], [323, 325, 78, 9.4], [343, 350, 60, 8.2]].map(([z, tip, long, r]) => rod([[984, 6, z, r * 1.08], [990 + long * 0.34, 8, mix(z, tip, 0.4), r], [990 + long * 0.66, 18, mix(z, tip, 0.75), r * 0.94], [990 + long * 0.94, 36, tip, r * 0.8]], { join: 4, ...both })),
    rod([[914, 12, 277, 13], [944, 20, 260, 11.6], [968, 26, 250, 10.6], [990, 31, 246, 8.6]], { join: 9, ...both }),
    // Head. Closed eyes, no hair, no one's face.
    ...head,
    ball(f(140, 41, -13), [23, 15, 18], { join: 22, ...both }), ball(f(121, 31, 5), [13, 14, 18], { carve: true, join: 18, ...both }), rod([f(104, 10, -3, 7), f(101, 28, -2, 7), f(107, 48, -5, 6)], { join: 16, ...both }),
    ball(f(122, 31, -12.5), [12.5, 13, 15], { join: 6, ...both }), groove([f(126, 18, 0), f(129.5, 31, 0), f(126, 44, 0)], 1.6, 4.4, both),
    rod([f(100, 0, -5, 7), f(122, 0, 0, 7.4), f(144, 0, 9, 8.6), f(153, 0, 11, 9.6)], { join: 12 }), ball(f(156, 11, 2), [8, 10, 7.4], { join: 7, ...both }),
    rod([f(176, 22, -3.4, 4.4), f(174.5, 12, -1, 5.4), f(175.5, 0, -0.4, 5.6)], { join: 6, ...both }), rod([f(184, 20, -3.6, 4.4), f(186.5, 11, -1.4, 5.8), f(187, 0, -0.6, 6.2)], { join: 6, ...both }), groove([f(180, 25, 0), f(180.6, 12, 0), f(181, 0, 0)], 3, 5.4, both),
    ball([132, -16, 74], [31, 18, 9], { turn: [16, 14, 0], join: 6, ...both }), ball([130, -9, 83], [20, 10, 8], { turn: [16, 14, 0], carve: true, join: 6, ...both }),
  ];
  const fine = { x: [[60, 226, 0.4], [905, 1085, 0.4], [1636, 1712, 0.46]], y: [[40, 160, 0.7]], z: [[232, 364, 0.4], [-364, -232, 0.4], [-60, 60, 0.6]] };
  // The heart, by its own axes: u from its base to its tip, b across to the body's right and below, c to the front.
  const norm = (a) => a.map((v) => v / hypot(...a)), U = norm([0.72, 0.27, -0.64]), B = norm([0.66, 0, 0.7425]), C = [U[1] * B[2] - U[2] * B[1], U[2] * B[0] - U[0] * B[2], U[0] * B[1] - U[1] * B[0]].map((v) => -v), O = [430, 34, 4];
  const at = (u, b, c) => O.map((v, k) => v + u * U[k] + b * B[k] + c * C[k]), frame = (u, b, c, ...r) => [...at(u, b, c), ...r];
  /** An egg along the heart's own axis, from u0 to u1, its middle line from [b, c] to [b, c], so wide and so high, `slim` toward its tip. */
  const egg = (u0, u1, [b0, c0], [b1, c1], wide, high, slim, join) => loft(Array.from({ length: 11 }, (_, i) => { const s = -cos((PI * i) / 10), t = (s + 1) / 2, r = max(0.03, Math.sqrt(1 - s * s)) * (1 - slim * s); return frame(mix(u0, u1, t), mix(b0, b1, t), mix(c0, c1, t), wide * r, high * r); }), { up: C, join, smooth: 2 });
  const heart = {
    name: "heart", kind: "organ", of: "organ", cells: 190, reach: 0.06, through: 0.05, join: 8,
    forms: [
      egg(-8, 112, [-10, -4], [-8, 5], 35, 31, 0.2, 8), egg(-6, 96, [22, 10], [0, 11], 27, 22, 0.16, 10), // the left chamber and the right
      ball(at(-6, 33, 4), [24, 25, 24], { join: 10 }), ball(at(-12, 22, 22), [19, 9, 13], { turn: [10, 30, 0], join: 6 }), ball(at(-12, -12, -16), [25, 21, 29], { join: 9 }), ball(at(2, -40, 9), [15, 9, 12], { turn: [0, 40, 0], join: 6 }), // the two upper chambers, each with its ear
      rod([[...at(8, 4, 4), 15], [408, 50, 6, 14.5], [384, 50, 12, 14.5], [364, 40, 8, 14], [354, 22, -6, 13], [358, 0, -22, 12.5], [376, -20, -30, 12], [420, -34, -32, 11.5], [480, -38, -28, 11], [548, -38, -22, 10.5]], { join: 5 }), // the aorta: up, over to the left, and down behind
      rod([[366, 40, 10, 8], [350, 44, 18, 7.5], [330, 44, 27, 7]], { join: 4 }), rod([[357, 29, -3, 6.5], [342, 32, -6, 5.6], [322, 34, -10, 5.2]], { join: 4 }), rod([[356, 12, -15, 6.5], [340, 16, -24, 5.8], [322, 18, -34, 5.4]], { join: 4 }),
      rod([[...at(10, -6, 24), 13], [430, 62, -22, 14], [412, 52, -32, 13.5], [400, 34, -34, 12]], { join: 6 }), rod([[402, 36, -30, 10], [396, 24, 0, 9], [398, 16, 30, 8.4], [402, 12, 56, 7.4]], { join: 5 }), rod([[402, 34, -36, 10], [396, 24, -54, 9], [398, 14, -74, 7.6]], { join: 5 }), // the lung artery and its two branches
      rod([[348, 24, 36, 9.5], [385, 24, 35, 10], [428, 26, 34, 11]], { join: 6 }), rod([[468, 14, 30, 12], [500, 4, 30, 11.5], [536, -4, 26, 11]], { join: 6 }), // the two great veins
      ...[[-18, 6, 34, -14], [4, 10, 36, -20], [-20, -30, -44, -14], [2, -34, -46, -20]].map(([u, b0, b1, c]) => rod([[...at(u - 4, b0, c), 7], [...at(u - 6, (b0 + b1) / 2, c - 8), 6.4], [...at(u - 5, b1 * 1.25, c - 10), 5.6]], { join: 4 })), // lung veins
      groove([at(12, 6, 32), at(40, 3, 32), at(70, 1, 28), at(98, -1, 20)], 2.2, 7), groove([at(10, -46, 0), at(14, -20, 27), at(14, 18, 29), at(14, 46, 8)], 2.4, 8),
    ],
  };
  // Its own arteries lie on its skin: each point is brought onto it.
  const field = new Skin(heart.forms, { join: 8 }), e = 0.4;
  const onto = (p, r) => { let q = [...p]; for (let k = 0; k < 14; k++) { const d = field.at(...q), g = [0, 1, 2].map((i) => { const a = [...q], b = [...q]; a[i] += e; b[i] -= e; return field.at(...a) - field.at(...b); }), n = hypot(...g) || 1; q = q.map((v, i) => v - (g[i] / n) * (d - 0.35 * r) * 0.8); } return [...q, r]; };
  const line = (rows) => { const all = []; for (let i = 0; i + 1 < rows.length; i++) for (let k = 0; k < 4; k++) all.push(rows[i].map((v, c) => mix(v, rows[i + 1][c], k / 4))); all.push(rows.at(-1)); return { points: all.map(([u, b, c, r]) => onto(at(u, b, c), r)), paint: 0.6 }; };
  return {
    note: "A human body lying on its back, 1.7 m long, and its heart, 12 cm long, 9 cm broad and 6 cm thick, as the outline has them (data/species/shapes/human.json). The heart's tip points to the body's own left. The proportions, the muscles, the face, the hands and feet, the heart's chambers and vessels are the picture's choice, drawn by hand: no person and no scan stands behind them.",
    unit_um: 1000, within: true, tissue_on: { x: 480, z: -22, on: "body" },
    skins: [{ name: "body", kind: "skin", of: "body", cells: 260, coarse: 0.52, reach: 0.02, through: 0.016, join: J, forms, fine }, heart], blades: [],
    tubes: [{ name: "the heart's own arteries", kind: "tube", of: "organ", paths: [
      line([[10, -2, 30, 2.4], [28, 5, 32, 2.3], [55, 2, 31, 2], [84, 0, 25, 1.6], [110, -3, 14, 1]]), line([[32, 2, 32, 1.7], [48, -16, 29, 1.5], [70, -26, 18, 1]]), line([[56, 0, 30, 1.5], [70, -12, 26, 1.2], [88, -18, 16, 0.8]]),
      line([[8, 2, 30, 2.3], [10, 24, 30, 2.2], [14, 42, 16, 2.1], [22, 46, -2, 1.8]]), line([[14, 42, 14, 1.7], [40, 36, 14, 1.4], [66, 22, 14, 0.9]]), line([[13, 24, 30, 1.4], [32, 20, 31, 1.2], [50, 16, 29, 0.8]]),
    ] }],
    natural: { skin: "#a98672", second: "#c7a793", organ: "#a8403a", inside: "#8c3a34", tube: "#d9b98a", eye: "#20140f", pattern: "skin" },
  };
}

// ---------------------------------------------------------------------------------------------------------------- frog (mm)

function xenopus() {
  const base = [203, 8.6, 37], ahead = Math.atan2(6, 36), both = { mirror: true };
  const toe = ([deg, long, r], i) => { const t = ahead + rad(deg), out = [cos(t), sin(t)], from = [base[0] - 2 + 0.6 * abs(i - 2), base[1], base[2] + (i - 2) * 2.1]; return Array.from({ length: 6 }, (_, k) => { const s = k / 5; return [from[0] + out[0] * long * s - out[1] * 0.5 * sin(PI * s) * (i - 2), base[1] + 0.9 * sin(PI * s) - 1.3 * s, from[2] + out[1] * long * s, mix(r, 0.42 * r, s) * (1 + 0.16 * cos(6 * PI * s))]; }); };
  const toes = [[-33, 27, 1.35], [-16, 33, 1.4], [2, 37, 1.45], [19, 35, 1.4], [35, 28, 1.3]].map(toe);
  const finger = (deg, long) => ({ points: [0, 0.35, 0.7, 1].map((s) => [30.5 + cos(rad(deg)) * long * s, 3.6 + 1.2 * sin(PI * s) - 2.6 * s, 46.6 + sin(rad(deg)) * long * s, mix(0.95, 0.5, s)]) });
  const forms = [
    loft([[0, 7, 0, 2, 1.4, 1.4], [4, 7.3, 0, 7.2, 3.6, 3.6], [11, 8.2, 0, 12.6, 6, 5.4], [20, 9.8, 0, 16.6, 8, 7.2], [31, 11, 0, 20.4, 9.6, 8.4], [43, 12, 0, 25.3, 11.4, 9.8], [58, 13, 0, 27.2, 12.4, 10.8], [76, 13.6, 0, 29.4, 12.8, 11.4], [94, 14, 0, 31, 12.8, 11.6], [107, 14, 0, 28.6, 11.6, 10.6], [116, 13.4, 0, 20, 8.6, 8], [122, 13, 0, 9, 5, 5], [125.5, 13, 0, 2.6, 2, 2]], { square: 2.15 }),
    ball([14.6, 14.8, 8.4], [4.2, 2.9, 3.6], { join: 3, ...both }), ball([2.4, 9.6, 2.5], [0.9, 0.9, 0.7], { carve: true, join: 0.6, ...both }), // the eyes stand up on the head; the nostrils
    groove([[1.4, 6.3, 2.5], [6, 6.4, 9.2], [14, 7.2, 14.4], [24, 8.6, 18.4]], 0.9, 1.5, both), // the mouth
    ridge([[70, 26.6, 5.5], [88, 27, 7], [104, 25.6, 6]], 0.9, 4.2, both), ridge([[36, 23, 0], [60, 25.6, 0], [84, 26.8, 0]], 0.5, 5),
    // The hind legs, bent as in a kick.
    loft([[103, 12.6, 13, 14, 9, 9], [117, 12.8, 25, 17, 10.4, 9.6], [132, 13, 40, 15.8, 9.8, 9], [146, 13, 54, 11.6, 8, 7.4], [153, 12.8, 60, 9, 7, 6.6]], { join: 7, ...both }),
    loft([[152, 12.8, 60, 8.6, 7, 6.6], [158, 12.6, 56.5, 10.8, 8, 7.2], [167, 12, 50.5, 9.6, 7, 6.4], [177, 11.4, 42.4, 6.4, 5.2, 4.8], [185, 10.8, 35.4, 4.8, 4.2, 3.9]], { join: 3.5, ...both }),
    loft([[184, 10.8, 35.6, 4.8, 4.2, 3.9], [193, 9.8, 35.8, 4.3, 3.2, 3], [201, 9, 36.6, 5.4, 2.6, 2.5], [208, 8.6, 37.8, 7.4, 1.7, 1.7], [211, 8.6, 38.4, 5.4, 1.1, 1.1]], { join: 2.5, ...both }),
    // The small forelegs.
    loft([[36, 9.6, 19, 6, 5.4, 5], [41, 8.8, 27, 4.6, 4.2, 4], [45, 7.6, 34.6, 3.6, 3.4, 3.2]], { join: 4, ...both }), loft([[45, 7.6, 34.6, 3.6, 3.4, 3.2], [40, 6.2, 40, 3.4, 3, 2.8], [34.6, 4.8, 44.4, 2.2, 1.9, 1.8], [30.5, 3.8, 46.6, 2.6, 1.4, 1.3]], { join: 1.6, ...both }),
  ];
  const claw = (points) => { const [a, b] = points.slice(-2), way = [0, 1, 2].map((k) => b[k] - a[k]), n = hypot(...way), on = (d, down = 0) => b.slice(0, 3).map((v, k) => v + (way[k] / n) * d - (k === 1 ? down : 0)); return { points: [[...on(-0.4), 0.62], [...on(1.1), 0.5], [...on(2.5, 0.35), 0.12]] }; };
  return {
    note: "An adult frog seen from above, its hind legs bent as in a kick: 12.1 cm from snout to vent, 5.1 cm wide behind the forelegs, 6.2 cm in front of the hind legs, a thigh 3.4 cm wide, as the outline has them (data/species/shapes/xenopus.json, with their source). The head, the eyes, the limbs' own shapes, the toes with their webs and claws are the picture's choice.",
    unit_um: 1000, tissue_on: { x: 206, z: -37.4, on: "body" },
    skins: [
      { name: "body", kind: "skin", of: "body", cells: 260, coarse: 0.56, reach: 0.03, through: 0.03, join: 2, forms, fine: { x: [[-2, 28, 0.62], [26, 50, 0.8], [182, 214, 0.6]], y: [[0, 22, 0.8]] } },
      { name: "eyes", kind: "eye", of: "body", cells: 70, forms: [ball([14.2, 16.4, 8.9], [2.5, 2.3, 2.4], both)] },
    ],
    blades: [0, 1, 2, 3].map((i) => ({ name: `web ${i + 1}`, kind: "blade", of: "organ", mirror: true, web: [toes[i], toes[i + 1]], dip: 0.24, thick: 0.35, sag: 0.35 })),
    tubes: [
      { name: "toes", kind: "skin", of: "organ", mirror: true, paths: toes.map((points) => ({ points })) },
      { name: "claws", kind: "horn", of: "organ", mirror: true, paths: toes.slice(0, 3).map(claw) },
      { name: "fingers", kind: "skin", of: "body", mirror: true, paths: [finger(172, 9.5), finger(150, 11.5), finger(124, 11.5), finger(98, 9)] },
    ],
    natural: { skin: "#5f6548", second: "#8f8f62", organ: "#6d7050", blade: "#8b7d5e", horn: "#141414", eye: "#15120c", pattern: "mottle" },
  };
}

// ---------------------------------------------------------------------------------------------------------------- mouse (mm)

function mouse() {
  const both = { mirror: true };
  const forms = [
    loft([[0, 6.6, 0, 1, 0.9, 0.9], [2.4, 7, 0, 2.5, 2.2, 2.2], [6.5, 8, 0, 4, 3.9, 3.5], [11, 9.3, 0, 5.7, 5.3, 4.5], [16, 10.4, 0, 6.8, 5.9, 5.2], [21, 11, 0, 7, 6.2, 6], [26, 11.8, 0, 8, 7.2, 7.6], [33, 13, 0, 9.8, 9.2, 9.8], [42, 14.2, 0, 11.6, 11.4, 11.4], [52, 14.8, 0, 13.2, 12.6, 12.2], [61, 14.2, 0, 13.2, 12.4, 11.8], [69, 12.4, 0, 11, 10.4, 10], [75, 9.6, 0, 7, 7, 6.6], [78.5, 7.4, 0, 3.2, 3.4, 3], [81, 6.2, 0, 1.6, 1.7, 1.6]], { square: 2.1 }),
    ball([8, 7.4, 3.2], [4.6, 2.6, 2.4], { join: 2.4, ...both }), ball([11.4, 11.8, 5], [2.3, 2.1, 1.3], { carve: true, join: 1.4, ...both }), groove([[0.4, 5.2, 0], [3, 4.8, 2.3], [7, 4.8, 4]], 0.35, 0.8, both),
    ball([63, 9, 9.6], [12, 9, 5.8], { turn: [0, 6, -14], join: 5, ...both }), ball([34, 8.6, 7.4], [6.4, 7.4, 4.2], { join: 4, ...both }),
    rod([[35, 5.4, 8, 2.8], [33, 3.2, 8.4, 1.8], [31, 1.5, 8.4, 1.3]], { join: 2.4, ...both }), ball([29.6, 1, 8.4], [2.3, 0.85, 1.5], { join: 0.8, ...both }),
    loft([[69, 2.6, 10.6, 2.2, 1.8, 1.6], [64, 1.5, 11.4, 1.9, 1.2, 1.1], [58, 1.1, 12, 1.8, 0.9, 0.85], [53.5, 0.95, 12.4, 2.3, 0.7, 0.75]], { join: 1.8, ...both }),
  ];
  const digit = (x, z, deg, long, r) => ({ points: [0, 0.5, 1].map((s) => [x - cos(rad(deg)) * long * s, 0.95 + 0.35 * sin(PI * s) - 0.35 * s, z + sin(rad(deg)) * long * s, mix(r, 0.6 * r, s)]) });
  const tail = [[78.5, 6.6, 0, 1.75], [81.57, 5.61, 2.44, 1.5], [84.63, 5.25, 4.84, 1.38], [90.77, 4.57, 9.28, 1.26], [96.9, 3.93, 12.96, 1.14], [103.03, 3.33, 15.57, 1.03], [109.16, 2.78, 16.9, 0.93], [115.3, 2.27, 16.83, 0.84], [121.43, 1.82, 15.38, 0.75], [127.56, 1.43, 12.66, 0.66], [133.69, 1.1, 8.9, 0.57], [139.83, 0.84, 4.41, 0.48], [145.96, 0.66, -0.45, 0.4], [152.09, 0.6, -5.27, 0.26]];
  const ear = { name: "ear", kind: "blade", of: "organ", mirror: true, middle: [[14.9, 13.2, 3.4, 1.7], [15.9, 13.8, 4.8, 3], [17, 14.05, 6.4, 4.4], [18.4, 14.3, 8.3, 5.4], [19.8, 14.5, 10.4, 5.5], [21.2, 14.75, 12.4, 4.5], [22.4, 15, 14.1, 2.7], [23.11, 15.2, 15.1, 0.25]], up: [-0.12, 1, -0.06], thick: 0.42, cup: 0.3, fold: 3.2 }, earVeins = [[[0.06, 0], [0.3, 0.06], [0.6, 0.03], [0.86, 0]], [[0.12, 0.05], [0.34, 0.36], [0.62, 0.55], [0.82, 0.5]], [[0.12, -0.05], [0.32, -0.36], [0.58, -0.56], [0.8, -0.5]], [[0.3, 0.06], [0.52, 0.24], [0.74, 0.26]], [[0.3, 0.02], [0.52, -0.2], [0.72, -0.26]]].map((path) => ({ path, r: 0.04 }));
  const whisker = (i) => { const row = i % 4, col = Math.floor(i / 4), x = 5.4 + col * 1.5, y = 6 + row * 1.05, z = 3.9 + col * 0.5 + 0.2 * row, long = 12 + col * 4.4; return { points: [[x, y, z, 0.075], [x + long * 0.32, y + long * 0.12 * (row - 1.2), z + long * 0.44, 0.06], [x + long * 0.56, y + long * 0.2 * (row - 1.3) - 0.4, z + long * 0.76, 0.03]] }; };
  return {
    note: "A mouse on its feet, its ears laid back: head and body 78.5 mm, tail 85.3 mm, ears 13.3 mm, as the outline has them (data/species/shapes/mouse.json, with their source: wild house mice). Every other size, the head's shape, the limbs, the feet, the whiskers and the pose are the picture's choice.",
    unit_um: 1000, tissue_on: { x: 19.306, z: -9.653, on: "ear" }, veins: earVeins, vein_high: 0.12,
    skins: [
      { name: "body", kind: "skin", of: "body", cells: 170, coarse: 0.62, reach: 0.05, through: 0.03, join: 2, forms, fine: { x: [[-1, 16, 0.6], [27, 33, 0.7]], y: [[0, 3, 0.6]] } },
      { name: "eyes", kind: "eye", of: "body", cells: 60, forms: [ball([11.3, 11.75, 5.1], [1.5, 1.45, 1.15], both)] }, { name: "nose", kind: "horn", of: "body", cells: 40, forms: [ball([-0.15, 6.9, 0.62], [0.95, 0.85, 0.75], { join: 0.4, ...both })] },
    ],
    blades: [ear],
    tubes: [
      { name: "tail", kind: "bare", of: "body", paths: [{ points: tail }] },
      { name: "digits", kind: "bare", of: "body", mirror: true, paths: [...[-26, -8, 10, 28].map((deg, i) => digit(28, 8.4 + (i - 1.5) * 0.75, deg, 2.2, 0.42)), ...[-22, -9, 2, 13, 27].map((deg, i) => digit(53, 12.4 + (i - 2) * 0.85, deg, [2.6, 4.2, 4.5, 4.2, 2.8][i], 0.5))] },
      { name: "whiskers", kind: "hair", of: "body", mirror: true, sides: 3, paths: Array.from({ length: 16 }, (_, i) => whisker(i)) },
    ],
    natural: { skin: "#6f5a47", second: "#b3a08a", organ: "#c89a86", blade: "#b08d80", bare: "#b18e82", horn: "#c98f84", eye: "#0c0a0a", hair: "#e9e4dc", pattern: "fur" },
  };
}

// ---------------------------------------------------------------------------------------------------------------- fruit fly (µm)

function fruitfly() {
  const both = { mirror: true }, abdomen = [[1250, 30, 0, 170, 150, 160], [1360, 20, 0, 330, 280, 300], [1540, 6, 0, 432, 345, 370], [1760, -8, 0, 456, 350, 380], [1980, -26, 0, 424, 318, 340], [2180, -50, 0, 338, 250, 262], [2340, -76, 0, 220, 170, 170], [2450, -96, 0, 110, 92, 86], [2500, -104, 0, 30, 26, 26]];
  const of = (c) => (x) => widthAt(abdomen.map((r) => [r[0], r[c]]), x), [mid, wide, high, deep] = [1, 3, 4, 5].map(of);
  const body = [
    loft([[430, 60, 0, 110, 120, 120], [500, 84, 0, 270, 250, 240], [640, 110, 0, 380, 350, 330], [820, 120, 0, 420, 385, 370], [1000, 112, 0, 400, 360, 350], [1150, 92, 0, 300, 268, 280], [1270, 60, 0, 170, 160, 160]], { square: 2.1 }), // thorax
    ball([1130, 330, 0], [170, 74, 175], { join: 40 }), loft(abdomen, { square: 2.05, join: 34 }), // the shield at its back; the abdomen
    ...[1450, 1625, 1800, 1975, 2140, 2285].map((x) => groove(Array.from({ length: 17 }, (_, i) => { const t = (i / 16) * 2 * PI; return [x - 22 * sin(t), mid(x) + (sin(t) > 0 ? high(x) : deep(x)) * sin(t), wide(x) * cos(t)]; }), 16, 34)), // and its rings
    ball([210, 70, 0], [190, 262, 330], { join: 26 }), rod([[380, 62, 0, 90], [470, 70, 0, 100]], { join: 40 }), // head and neck
    ball([70, 118, 74], [60, 74, 52], { join: 24, ...both }), loft([[60, 40, 0, 60, 60], [20, -40, 0, 70, 70], [40, -170, 0, 60, 74], [60, -230, 0, 74, 40]], { join: 26 }), // face and mouth parts
  ];
  const legs = [
    [[610, -190, 190, 74], [500, -230, 270, 62], [330, -120, 470, 56], [240, -90, 590, 44], [180, -300, 640, 34], [90, -640, 700, 27], [10, -735, 730, 20], [-110, -745, 760, 16], [-190, -750, 780, 13]],
    [[860, -230, 200, 74], [870, -280, 300, 62], [850, -140, 620, 56], [860, -90, 780, 44], [900, -320, 850, 34], [960, -660, 940, 27], [1010, -738, 1010, 20], [1070, -746, 1130, 16], [1110, -750, 1210, 13]],
    [[1080, -200, 180, 76], [1130, -270, 270, 64], [1330, -130, 560, 58], [1460, -70, 720, 45], [1580, -300, 780, 35], [1760, -650, 850, 28], [1850, -738, 890, 21], [1980, -746, 950, 16], [2070, -750, 990, 13]],
  ].map((points) => ({ points }));
  // The wings at rest, laid back over the abdomen: by the pattern every fly's wing has, a stout front edge, long veins and two cross-veins.
  const wing = {
    name: "wing", kind: "blade", of: "organ", mirror: true, middle: [[930, 392, 330, 40], [1060, 430, 356, 150], [1220, 446, 380, 300], [1450, 458, 404, 408], [1750, 466, 424, 462], [2050, 470, 440, 478], [2350, 470, 448, 446], [2650, 462, 446, 344], [2850, 452, 440, 208], [2950, 444, 436, 20]], thick: 9, cup: -0.05, fold: 2, wave: [0.012, 1.5], fine: 1.3,
  }, wingVeins = [
      { path: [[0, 0.5], [0.12, 0.96], [0.35, 0.985], [0.6, 0.985], [0.8, 0.97], [0.93, 0.85]], r: 0.036 }, { path: [[0.03, 0.3], [0.2, 0.62], [0.36, 0.86], [0.47, 0.97]], r: 0.026 }, { path: [[0.05, 0.2], [0.25, 0.42], [0.5, 0.62], [0.72, 0.76], [0.86, 0.88]], r: 0.025 },
      { path: [[0.05, 0.12], [0.25, 0.2], [0.5, 0.26], [0.75, 0.28], [0.985, 0.2]], r: 0.026 }, { path: [[0.08, 0], [0.25, -0.08], [0.5, -0.16], [0.75, -0.24], [0.97, -0.5]], r: 0.026 }, { path: [[0.08, -0.12], [0.25, -0.38], [0.45, -0.62], [0.62, -0.86]], r: 0.025 },
      { path: [[0.455, 0.25], [0.46, 0.05], [0.462, -0.15]], r: 0.02 }, { path: [[0.66, -0.215], [0.63, -0.5], [0.605, -0.83]], r: 0.022 },
  ].map((vein) => ({ ...vein, r: 1.15 * vein.r }));
  const top = new Skin(body, { join: 20 }), stand = ([x, z], i) => { const y = top.heightAt(x, z) - 4, long = i > 7 ? 190 : 150, back = i > 7 ? 190 : 110, out = 0.12 * long * Math.sign(z); return { points: [[x, y, z, 7], [x + back * 0.5, y + long * 0.6, z + out * 0.5, 5], [x + back, y + long * 0.9, z + out, 1.5]] }; };
  return {
    note: "A fruit fly 2.5 mm long with its wings, 2 mm long, folded back over its body, as the outline has them (data/species/shapes/fruitfly.json). The widths, the head with its eyes, the legs, the abdomen's rings, the bristles and the course of the wing's veins, after the pattern every fruit fly's wing shows, are the picture's choice.",
    unit_um: 1, tissue_on: { x: 1950, z: -434, on: "wing" }, veins: wingVeins, vein_high: 5,
    skins: [
      { name: "body", kind: "skin", of: "body", cells: 210, coarse: 0.6, reach: 0.05, through: 0.03, join: 20, forms: body },
      { name: "eyes", kind: "eye", of: "body", cells: 110, forms: [ball([232, 106, 252], [168, 238, 126], { turn: [0, 14, 8], ...both })] },
      { name: "balancers", kind: "horn", of: "body", cells: 80, forms: [rod([[1190, 150, 300, 12], [1230, 140, 380, 12]], both), ball([1245, 132, 410], [44, 34, 34], { join: 14, ...both })] },
    ],
    blades: [wing],
    tubes: [
      { name: "legs", kind: "skin", of: "body", mirror: true, paths: legs },
      { name: "feelers", kind: "skin", of: "body", mirror: true, paths: [{ points: [[44, 176, 66, 34], [0, 150, 74, 44], [-24, 96, 78, 34], [-26, 60, 80, 16]] }, { points: [[-10, 150, 82, 7], [-70, 190, 120, 5], [-150, 200, 170, 2]] }] },
      { name: "bristles", kind: "hair", of: "body", sides: 4, paths: [[640, 90], [640, -90], [760, 150], [760, -150], [880, 90], [880, -90], [980, 170], [980, -170], [1090, 80], [1090, -80], [1200, 60], [1200, -60]].map(stand) },
    ],
    natural: { skin: "#a9793f", second: "#4a3018", organ: "#cdbb98", blade: "#d9cfb8", eye: "#9a1f1a", horn: "#d8c49a", hair: "#221710", pattern: "bands", bands: [[1560, 1640], [1735, 1815], [1910, 1990], [2080, 2160], [2230, 2520]].map((row) => row.map((v) => v / 3151)) },
  };
}

// ---------------------------------------------------------------------------------------------------------------- thale cress (mm)

function thalecress() {
  // The leaves stand where the outline has them, each turned an eighth of a circle from the last, and four young ones between, at the plant's middle.
  const spread = [[0, 17, 1], [45, 15.3, 0.9], [90, 13.4, 0.79], [135, 17.1, 1.0], [180, 14.6, 0.86], [225, 12.9, 0.76], [270, 16.2, 0.95], [315, 14, 0.82]];
  const shape = [[0, 0.1], [0.08, 0.115], [0.16, 0.16], [0.24, 0.3], [0.34, 0.58], [0.46, 0.85], [0.58, 0.985], [0.68, 1], [0.78, 0.92], [0.87, 0.72], [0.94, 0.45], [0.985, 0.18], [1, 0.02]];
  const leaf = (deg, long, size, [low, arch, turns, droop], k, from = 2) => {
    const t = rad(deg), out = [cos(t), sin(t)];
    return { name: `leaf ${k}`, kind: "blade", of: k === 1 ? "organ" : "body", middle: shape.map(([s, w]) => [out[0] * (from + long * s), low + arch * sin(PI * min(1, s * turns)) - droop * s * s, out[1] * (from + long * s), 4.5 * size * w]), thick: 0.42 * size, cup: from < 1 ? 0.45 : 0.12, fold: 2.2, wave: [0.03, 2.4 + 0.2 * k], teeth: { count: 11, deep: 0.055 } };
  };
  const veins = [{ path: [[0, 0], [0.3, 0], [0.6, 0], [0.97, 0]], r: 0.05 }];
  for (let i = 0; i < 6; i++) for (const s of [1, -1]) { const u = 0.27 + i * 0.105 + (s > 0 ? 0.03 : 0), tip = [u + 0.115, s * 0.8]; veins.push({ path: [[u, 0], [u + 0.06, s * 0.34], [u + 0.1, s * 0.62], tip], r: 0.026, much: 0.8 }, { path: [tip, [u + 0.16, s * 0.76], [u + 0.2, s * 0.62]], r: 0.014, much: 0.5 }, { path: [[u + 0.075, s * 0.45], [u + 0.125, s * 0.42], [u + 0.15, s * 0.3]], r: 0.013, much: 0.45 }); }
  return {
    note: "A rosette of thale cress seen from above: eight leaves where the outline has them (data/species/shapes/thalecress.json), the first 17 mm long and 9 mm wide, and four young ones at the middle. The leaves' shape with its stalk, its arch, its veins and its shallow teeth is the picture's choice.",
    unit_um: 1000, tissue_on: { x: 11.6, z: 0, on: "leaf 1" }, veins, vein_high: -0.16,
    skins: [{ name: "crown", kind: "skin", of: "body", cells: 60, forms: [ball([0, 0.5, 0], [1.9, 1.1, 1.9]), ...spread.map(([deg]) => rod([[0, 0.5, 0, 0.8], [2.6 * cos(rad(deg)), 0.6, 2.6 * sin(rad(deg)), 0.42]], { join: 0.5 }))] }],
    blades: [...spread.map(([deg, long, size], i) => leaf(deg, long, size, i ? [0.5 + 0.35 * (i % 3), 1.7, 1.02, 1.2 + 0.5 * (i % 2)] : [0.4, 1.9, 1, 0], i + 1)), ...[[22, 5.2, 0.42], [158, 4.6, 0.38], [246, 3.8, 0.32], [100, 3, 0.26]].map(([deg, long, size], i) => leaf(deg, long, size, [1 + 0.2 * i, 2.6 + 0.3 * i, 0.9, 0.2], 9 + i, 0.4))],
    tubes: [], natural: { skin: "#8fa558", second: "#a9c07a", organ: "#5c8038", blade: "#5c8038", eye: "#000000", pattern: "leaf" },
  };
}

/** Numbers no longer than they need be: shares and directions keep four places, lengths what a picture can show. */
const SHARES = ["up", "turn", "square", "veins", "cup", "fold", "wave", "relief", "teeth", "reach", "through", "dip", "fine", "sag", "thin", "paint", "coarse", "bands", "r", "much"];
const tidy = (value, places) => (typeof value === "number" ? Number(value.toFixed(places)) : Array.isArray(value) ? value.map((v) => tidy(v, places)) : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).map(([k, v]) => [k, tidy(v, SHARES.includes(k) ? 4 : places)])) : value);

const ALL = { human, mouse, xenopus, planarian, fruitfly, thalecress }, asked = process.argv.slice(2);
await mkdir(OUT, { recursive: true });
for (const [id, make] of Object.entries(ALL)) {
  if (asked.length && !asked.includes(id)) continue;
  const made = make(), text = JSON.stringify({ format: "cells.visualizer.body@0", ...tidy(made, made.unit_um === 1 ? 1 : 2) });
  await writeFile(path.join(OUT, `${id}.json`), text + "\n");
  console.log(id, text.length, "bytes");
}
const ids = Object.keys(ALL);
await writeFile(path.join(OUT, "index.mjs"), `// Written by tools/build_bodies.mjs: the finer shapes by the name a species' level gives them.\n${ids.map((id) => `import ${id} from "./${id}.json" with { type: "json" };`).join("\n")}\nexport default { ${ids.join(", ")} };\n`);
