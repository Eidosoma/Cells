#!/usr/bin/env node
// Writes the finer shapes of organs and bodies, data/species/bodies/<species>.json: the forms
// that src/lenses/body_field.js joins into a skin and src/lenses/body_mesh.js makes blades and tubes of.
//
//   node tools/build_bodies.mjs [species ...]
//
// Every size that a species' own shape file gives with a source is kept (a frog's length and widths, a mouse's length, tail and ears,
// a heart's 12 by 9 by 6 cm, a body 1.7 m long). All else, every proportion and detail, is the picture's choice, drawn by hand from what
// is generally known of the animal or plant; none of it is a measurement, and each file says so. No outside shape is used.

import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Skin } from "../src/lenses/body_field.js";
import { heart, muscle } from "./lib/heart_forms.mjs";
import { plate } from "./lib/heart_plate.mjs";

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
  const width = [[0, 44], [60, 156], [160, 256], [320, 350], [480, 408], [640, 436], [820, 432], [1000, 410], [1250, 412], [1600, 448], [2200, 520], [3000, 596], [3900, 642], [4900, 652], [5800, 630], [6700, 574], [7600, 484], [8400, 372], [9100, 240], [9600, 128], [9880, 52], [10000, 5]];
  const forms = [
    loft(width.map(([x, w]) => [x, 0, sway(x), w, 0.335 * w + 8 * step(0, 300, x), 0.27 * w + 6]), { square: 2.15, smooth: 8 }),
    loft([[690, -12, 300, 200, 84], [712, -12, 410, 166, 72], [746, -11, 505, 112, 58], [780, -10, 574, 66, 42], [800, -9, 604, 36, 28]], { join: 130, smooth: 6, mirror: true }), // the blunt points at the head's sides
    ridge([1500, 2600, 3800, 5200, 7000].map((x) => [x, 0.335 * widthAt(width, x), sway(x)]), 26, 210), // the back's low crest
    ridge([5300, 5700, 6200, 6700, 7050].map((x) => [x, 0.32 * widthAt(width, x), sway(x)]), 34, 260), // raised over the pharynx
  ];
  // The brain: two lobes joined in front, an arch, over two cords that run to the tail with rungs between them.
  const lobe = [[1330, -46, 262, 40, 26], [1180, -44, 252, 62, 42], [1030, -40, 238, 100, 62], [880, -34, 216, 138, 82], [740, -30, 190, 142, 88], [610, -30, 158, 118, 78], [520, -34, 104, 92, 62], [482, -36, 36, 78, 54], [478, -36, 0, 74, 52]];
  const brain = { name: "brain", kind: "organ", of: "organ", cells: 190, reach: 0.06, through: 0.06, join: 40, forms: [loft(lobe, { mirror: true }), ...[0, 1, 2, 3, 4, 5].map((i) => ball([590 + i * 112, 8 - 6 * i, 196 + i * 11 - (i === 0 ? 24 : 0)], [52, 46, 60].map((r) => r * mix(1, 0.5, i / 5)), { join: 46, mirror: true }))] };
  const apart = (x) => min(mix(262, 300, step(1300, 4200, x)) * (0.2 + 0.8 * min(1, widthAt(width, x) / 480)), 0.6 * widthAt(width, x)), low = (x) => -0.12 * widthAt(width, x) - 12;
  const cord = (s) => Array.from({ length: 24 }, (_, i) => { const x = 1280 + i * 362; return [x, low(x), sway(x) + s * apart(x), mix(34, 12, i / 23)]; });
  const rungs = Array.from({ length: 21 }, (_, i) => { const x = 1560 + i * 372, a = apart(x), y = low(x); return { points: [[x, y, sway(x) - a, 9], [x + 26, y - 8, sway(x), 7.5], [x, y, sway(x) + a, 9]] }; });
  const fan = Array.from({ length: 9 }, (_, i) => { const x = mix(560, 1190, i / 8), z = mix(200, 330, sin((PI * (i + 1)) / 10)), lean = mix(-190, 150, i / 8), out = widthAt(width, x + lean) * 0.88; return { points: [[x, -30, z * 0.9, 19], [x + lean * 0.45, -34, mix(z, out, 0.5), 12], [x + lean, -30, out, 5]] }; });
  const twigs = Array.from({ length: 20 }, (_, i) => { const x = 1500 + i * 390, w = widthAt(width, x), a = apart(x), y = low(x); return { points: [[x, y, sway(x) + a, 9], [x + 50, y, sway(x) + mix(a, w, 0.45), 6.5], [x + 90, y + 6, sway(x) + 0.84 * w, 3]] }; });
  const across = (paths) => paths.map(({ points }) => ({ points: points.map(([x, y, z, r]) => [x, y, 2 * sway(x) - z, r]) }));
  // The gut: one branch forward, two back round the pharynx, each with side branches that fork.
  const gut = [], fork = (x, z0, s, reach, lean, r) => {
    const w = widthAt(width, x) * reach, y = 0.02 * w, m = [x + lean * 0.5, y, z0 + s * w * 0.45, r * 0.86];
    gut.push({ points: [[x, y, z0, r], m, [x + lean, y, z0 + s * w * 0.86, r * 0.5]], thin: 0.6 }, { points: [m, [x + lean * 0.5 + 95, y, z0 + s * w * 0.68, r * 0.6], [x + lean * 0.4 + 170, y, z0 + s * w * 0.84, r * 0.34]], thin: 0.6 });
  };
  gut.push({ points: [[5250, 10, 92], [4400, 12, 84], [3300, 12, 74], [2300, 14, 60], [1560, 22, 40]].map(([x, y, r]) => [x, y, sway(x), r]), thin: 0.6 });
  for (const s of [1, -1]) gut.push({ points: [[5150, 10, 0, 84], [5500, 8, 190, 76], [6200, 6, 235, 70], [7100, 4, 190, 58], [8000, 2, 130, 46], [8900, 0, 78, 30], [9400, 0, 48, 14]].map(([x, y, z, r]) => [x, y, sway(x) + s * z, r]), thin: 0.6 });
  for (let i = 0; i < 9; i++) for (const s of [1, -1]) { const x = 1880 + i * 372 + (s > 0 ? 120 : 0); fork(x, sway(x), s, 0.92, -60 + 14 * i, mix(32, 44, i / 8)); }
  for (let i = 0; i < 10; i++) for (const s of [1, -1]) { const x = 5520 + i * 352 + (s > 0 ? 90 : 0), z = 235 * (x < 7100 ? 0.95 : mix(0.8, 0.28, step(7100, 9000, x))), w = widthAt(width, x); fork(x, sway(x) + s * z, s, max(0.1, (0.86 * w - z) / w), 130 + 8 * i, mix(40, 20, i / 9)); }
  return {
    note: "A planarian flatworm: its body with two eyes, a brain of two lobes with two nerve cords, a branching gut and a pharynx. Its length, its head and the place of its brain are the outline's own (data/species/shapes/planarian.json); every other shape and size, and the curve it lies in, are the picture's choice.",
    unit_um: 1, within: true, tissue_on: { x: 790, z: 0, on: "body" },
    skins: [
      { name: "body", kind: "skin", of: "body", cells: 300, coarse: 0.72, reach: 0.02, through: 0.03, join: 60, forms, fine: { x: [[0, 1300, 0.45]], y: [[-240, 260, 0.6]], z: [[-660, 660, 0.7]] } }, brain,
      { name: "pharynx", kind: "inside", of: "body", cells: 90, forms: [loft([[5380, -6, 60, 52], [5620, -8, 112, 84], [6100, -10, 126, 90], [6600, -12, 112, 82], [6900, -14, 96, 70]].map(([x, y, w, h]) => [x, y, sway(x), w, h]))] },
      { name: "eyes", kind: "eye", of: "body", cells: 90, forms: [ball([492, 104, 176], [44, 22, 34], { turn: [18, -22, 0], mirror: true })] },
    ],
    blades: [],
    tubes: [
      { name: "nerve cords", kind: "tube", of: "organ", paths: [{ points: cord(1) }, { points: cord(-1) }, ...rungs, ...twigs, ...across(twigs), ...fan, ...across(fan)] },
      { name: "gut", kind: "inside", of: "body", paths: gut },
    ],
  };
}

// ---------------------------------------------------------------------------------------------------------------- human (mm)

const lean = rad(10), CHEST = { at: [430, 44, -14], x: [0, 0, -1], y: [-cos(lean), sin(lean), 0], z: [sin(lean), cos(lean), 0] };

function human() {
  // Lying on the back: x from the crown to the feet, y toward the front of the body, z across. A body so laid has its own left at -z.
  const J = 14, both = { mirror: true };
  // How far a place of the arm is moved out from where a straight arm would lie: the elbow most, the hand less.
  const out = (x) => 27 * step(330, 660, x) - 9 * step(660, 960, x), move = ([x, y, z, ...rest]) => [x, y, z + out(x), ...rest];
  const aside = (form) => (form.ball ? { ...form, ball: { ...form.ball, at: move(form.ball.at) } } : { ...form, loft: { ...form.loft, stations: form.loft.stations.map(move) } });
  const trunk = [
    loft([[236, -8, 0, 26, 13, 37], [262, -8, 0, 56, 34, 60], [284, -8, 0, 84, 47, 74], [308, -8, 0, 132, 64, 84], [340, -8, 0, 164, 86, 90], [395, -8, 0, 166, 108, 94], [450, -8, 0, 158, 116, 92], [510, -8, 0, 148, 114, 90], [575, -8, 0, 139, 103, 86], [640, -8, 0, 137, 95, 83], [700, -8, 0, 146, 94, 89], [760, -8, 0, 160, 93, 101], [810, -8, 0, 168, 88, 110], [850, -8, 0, 160, 80, 104], [880, -8, 0, 138, 66, 88], [904, -8, 0, 100, 46, 64], [920, -8, 0, 60, 26, 38], [928, -8, 0, 26, 10, 16]], { square: 2.5, smooth: 5 }),
    ball([418, 66, 74], [70, 36, 80], { turn: [0, 8, 0], join: 46, ...both }), ball([470, 14, 108], [120, 78, 46], { join: 40, ...both }), ball([378, -66, 84], [84, 34, 72], { join: 60, ...both }),
    loft([[170, -24, 0, 54, 46, 50], [215, -22, 0, 55, 50, 48], [250, -18, 0, 57, 50, 50], [276, -10, 0, 48, 36, 36], [300, -4, 0, 16, 12, 12]], { join: 34 }),
    rod([[214, -42, 26, 26], [262, -42, 74, 32], [300, -32, 132, 36], [318, -18, 170, 36]], { join: 48, ...both }),
    ball([334, 0, 186], [58, 52, 46], { turn: [0, -14, 0], join: 44, ...both }), ball([842, -72, 68], [84, 50, 66], { join: 60, ...both }),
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
    loft([[826, -10, 86, 76, 72, 88], [880, -4, 92, 84, 82, 88], [960, 2, 95, 81, 84, 82], [1050, 4, 96, 72, 76, 70], [1140, 2, 97, 60, 64, 58], [1205, 0, 98, 53, 56, 52], [1245, 1, 98, 52, 52, 50], [1290, -2, 99, 50, 44, 56], [1350, -8, 100, 53, 42, 66], [1420, -8, 101, 48, 38, 58], [1500, -4, 101, 36, 32, 41], [1570, -2, 101, 28, 29, 33], [1616, -2, 101, 29, 30, 36], [1642, -6, 101, 28, 30, 34]], { join: 62, ...both }), ball([896, -10, 0], [58, 66, 30], { join: 84 }), // and what fills the fork between them, so that clear glass shows one soft arch there
    ball([1226, 40, 98], [30, 16, 26], { join: 20, ...both }), ball([1016, 40, 118], [130, 40, 42], { join: 40, ...both }), ball([1130, 36, 74], [66, 26, 24], { join: 30, ...both }),
    ball([1340, -46, 116], [84, 34, 30], { join: 30, ...both }), ball([1350, -46, 82], [92, 36, 28], { join: 30, ...both }),
    ball([1608, 0, 130], [13, 13, 8], { join: 14, ...both }), ball([1600, 6, 73], [14, 13, 8], { join: 14, ...both }),
    // Feet: toes up and a little outward.
    loft([[1652, -40, 99, 26, 24, 27], [1650, -20, 99, 31, 32, 33], [1649, 6, 100, 32, 34, 36], [1654, 36, 103, 35, 28, 32], [1662, 68, 106, 41, 22, 25], [1670, 98, 110, 45, 17, 18], [1674, 116, 112, 43, 13, 14]], { up: [-1, 0, 0], join: 26, ...both }),
    ...[[84, 154, 13, 11], [102, 151, 9, 7.8], [117, 146, 8.6, 7.4], [131, 139, 8.2, 7], [144, 130, 8, 6.8]].map(([z, y, a, b], i) => rod([[1673, 106 - i * 4, z - 1, a], [1675, mix(106, y, 0.6), z, a * 0.94], [1675, y, z + 1, b]], { join: 5, ...both })),
    // Arms, the palms up, held a little off the body: between two parts so near each other that the grid cannot tell them apart the skin would tear.
    ...[
      loft([[330, 0, 196, 46, 46, 46], [400, 3, 214, 45, 48, 46], [470, 5, 229, 43, 47, 45], [545, 2, 244, 40, 42, 42], [606, -1, 256, 39, 38, 40], [640, 0, 263, 41, 38, 38], [690, 3, 272, 43, 39, 38], [750, 5, 280, 38, 35, 35], [820, 5, 289, 31, 27, 27], [874, 5, 296, 27, 20, 20], [900, 5, 300, 28, 17, 18]], { join: 80, smooth: 9, ...both }),
      rod([[352, 30, 124, 44], [380, 26, 166, 46], [408, 14, 206, 40]], { join: 90, ...both }), rod([[362, -36, 120, 44], [388, -32, 164, 46], [414, -18, 206, 40]], { join: 90, ...both }), rod([[392, -2, 126, 40], [424, -2, 172, 42], [456, -2, 214, 36]], { join: 90, ...both }), // the folds before and behind the armpit, and its vault
      ball([468, 34, 226], [78, 24, 29], { turn: [0, -14, 0], join: 30, ...both }), ball([470, -34, 236], [84, 26, 29], { turn: [0, -14, 0], join: 30, ...both }), ball([680, 14, 292], [76, 24, 22], { turn: [0, -7, 0], join: 28, ...both }), ball([690, 12, 254], [72, 24, 20], { turn: [0, -7, 0], join: 28, ...both }),
      // Hands.
      loft([[894, 4, 299, 27, 16, 16], [920, 4, 303, 35, 14, 15], [950, 5, 307, 42, 13, 14], [982, 6, 311, 44, 11, 12], [994, 7, 312, 40, 9, 10]], { square: 2.5, join: 10, ...both }),
      ball([926, 12, 281], [32, 12, 15], { turn: [0, 14, 0], join: 10, ...both }), ball([930, 11, 326], [34, 10, 13], { turn: [0, -6, 0], join: 10, ...both }),
      ...[[277, 259, 74, 9.4], [301, 295, 84, 9.8], [324, 330, 78, 9.4], [345, 362, 60, 8.2]].map(([z, tip, long, r]) => rod([[984, 6, z, r * 1.08], [990 + long * 0.34, 8, mix(z, tip, 0.4), r], [990 + long * 0.66, 18, mix(z, tip, 0.75), r * 0.94], [990 + long * 0.94, 36, tip, r * 0.8]], { join: 4, ...both })),
      rod([[914, 12, 277, 13], [944, 20, 258, 11.6], [968, 26, 245, 10.6], [990, 31, 238, 8.6]], { join: 9, ...both }),
    ].map(aside),
    // Head. Closed eyes, no hair, no one's face.
    ...head,
    ball(f(140, 41, -13), [23, 15, 18], { join: 22, ...both }), ball(f(121, 31, 5), [13, 14, 18], { carve: true, join: 18, ...both }), rod([f(104, 10, -3, 7), f(101, 28, -2, 7), f(107, 48, -5, 6)], { join: 16, ...both }),
    ball(f(122, 31, -12.5), [12.5, 13, 15], { join: 6, ...both }), groove([f(126, 18, 0), f(129.5, 31, 0), f(126, 44, 0)], 1.6, 4.4, both),
    rod([f(100, 0, -5, 7), f(122, 0, 0, 7.4), f(144, 0, 9, 8.6), f(153, 0, 11, 9.6)], { join: 12 }), ball(f(156, 11, 2), [8, 10, 7.4], { join: 7, ...both }),
    rod([f(176, 22, -3.4, 4.4), f(174.5, 12, -1, 5.4), f(175.5, 0, -0.4, 5.6)], { join: 6, ...both }), rod([f(184, 20, -3.6, 4.4), f(186.5, 11, -1.4, 5.8), f(187, 0, -0.6, 6.2)], { join: 6, ...both }), groove([f(180, 25, 0), f(180.6, 12, 0), f(181, 0, 0)], 3, 5.4, both),
    ball([132, -14, 75], [31, 19, 11], { turn: [16, 14, 0], join: 9, ...both }), ball([128, -9, 87], [18, 10, 8.5], { turn: [16, 14, 0], carve: true, join: 9, ...both }),
  ];
  const fine = { x: [[60, 226, 0.4], [905, 1085, 0.4], [1636, 1712, 0.46]], y: [[40, 160, 0.7]], z: [[234, 396, 0.42], [-396, -234, 0.42], [-94, 94, 0.6]] };
  // The heart as an anatomy plate has it, set in the chest: the plate's right is the body's own left (-z), its top the head (-x), and it faces the front (y).
  // Its top leans ten degrees toward the front, so that from its stop, which lies a little below, it is seen straight on.
  const organ = heart(CHEST);
  return {
    note: "A human body lying on its back, 1.7 m long, and its heart, 12 cm long, 9 cm broad and 6 cm thick, as the outline has them (data/species/shapes/human.json). The heart lies as an anatomy plate shows it from the front: its tip down and to the body's own left, the right chamber before the left. Its top leans ten degrees toward the front, so that it is seen straight on from its stop. The proportions, the muscles, the face, the hands and feet, the shapes of the heart's chambers and the size, the course and the cut ends of its vessels are the picture's choice, drawn by hand: no person and no scan stands behind them.",
    unit_um: 1000, within: true, tissue_on: { x: 480, z: -22, on: "body" },
    skins: [{ name: "body", kind: "skin", of: "body", cells: 260, coarse: 0.52, reach: 0.02, through: 0.016, join: J, forms, fine }, ...organ.skins], blades: [], tubes: organ.tubes,
  };
}

// ---------------------------------------------------------------------------------------------------------------- frog (mm)

function xenopus() {
  const base = [203, 8.6, 37], ahead = Math.atan2(6, 36), both = { mirror: true };
  const toe = ([deg, long, r], i) => { const t = ahead + rad(deg), out = [cos(t), sin(t)], from = [base[0] - 2 + 0.6 * abs(i - 2), base[1], base[2] + (i - 2) * 2.1]; return Array.from({ length: 6 }, (_, k) => { const s = k / 5; return [from[0] + out[0] * long * s - out[1] * 0.5 * sin(PI * s) * (i - 2), base[1] + 0.9 * sin(PI * s) - 1.3 * s, from[2] + out[1] * long * s, mix(r, 0.42 * r, s) * (1 + 0.16 * cos(6 * PI * s))]; }); };
  const toes = [[-33, 27, 1.35], [-16, 33, 1.4], [2, 37, 1.45], [19, 35, 1.4], [35, 28, 1.3]].map(toe);
  const finger = (deg, long) => ({ points: [0, 0.35, 0.7, 1].map((s) => [30.5 + cos(rad(deg)) * long * s, 3.6 + 1.2 * sin(PI * s) - 2.6 * s, 46.6 + sin(rad(deg)) * long * s, mix(0.95, 0.5, s)]) });
  const trunk = loft([[0, 7, 0, 2, 1.4, 1.4], [4, 7.3, 0, 7.2, 3.6, 3.6], [11, 8.2, 0, 12.6, 6, 5.4], [20, 9.8, 0, 16.6, 8, 7.2], [31, 11, 0, 20.4, 9.6, 8.4], [43, 12, 0, 25.3, 11.4, 9.8], [58, 13, 0, 27.2, 12.4, 10.8], [76, 13.6, 0, 29.4, 12.8, 11.4], [94, 14, 0, 31, 12.8, 11.6], [107, 14, 0, 28.6, 11.6, 10.6], [116, 13.4, 0, 20, 8.6, 8], [122, 13, 0, 9, 5, 5], [125.5, 13, 0, 2.6, 2, 2]], { square: 2.15, smooth: 8 }), back = new Skin([trunk]);
  // A low fold that lies on the back: [x, z, radius], sunk so that half of it shows.
  const fold = (rows, join) => rod(rows.map(([x, z, r]) => [x, back.heightAt(x, z) - 0.55 * r, z, r]), { join, ...both });
  const forms = [
    trunk, fold([[22, 11.5, 0.5], [36, 14.5, 2], [52, 16.5, 2.6], [70, 17.5, 2.6], [88, 16, 2.4], [102, 12, 1.6], [110, 8, 0.5]], 6),
    ball([14.6, 14.6, 8.4], [4.8, 3.2, 4.1], { join: 3.4, ...both }), ball([2.9, 10.6, 2.7], [1.3, 1, 0.95], { carve: true, join: 1.5, ...both }), // the eyes stand up on the head; the nostrils
    groove([[0.4, 6.5, 0], [1.4, 6.5, 3.4], [6, 6.7, 9.2], [14, 7.5, 14.4], [22, 8.6, 17.6]], 1.1, 1.7, both), // the mouth
    // The hind legs, bent as in a kick.
    loft([[103, 12.6, 13, 14, 9, 9], [117, 12.8, 25, 17, 10.4, 9.6], [132, 13, 40, 15.8, 9.8, 9], [146, 13, 54, 11.6, 8, 7.4], [153, 12.8, 60, 9, 7, 6.6]], { join: 7, ...both }),
    loft([[152, 12.8, 60, 8.6, 7, 6.6], [158, 12.6, 56.5, 10.8, 8, 7.2], [167, 12, 50.5, 9.6, 7, 6.4], [177, 11.4, 42.4, 6.4, 5.2, 4.8], [185, 10.8, 35.4, 4.8, 4.2, 3.9]], { join: 3.5, ...both }),
    loft([[184, 10.8, 35.6, 4.8, 4.2, 3.9], [189, 10.2, 35.6, 4.6, 3.7, 3.4], [193.5, 9.7, 35.8, 4.4, 3.2, 3], [196, 9.5, 36, 3.6, 2.6, 2.4]], { join: 2.5, ...both }),
    // The small forelegs.
    loft([[36, 9.6, 19, 6, 5.4, 5], [41, 8.8, 27, 4.6, 4.2, 4], [45, 7.6, 34.6, 3.6, 3.4, 3.2]], { join: 4, ...both }), loft([[45, 7.6, 34.6, 3.6, 3.4, 3.2], [40, 6.2, 40, 3.4, 3, 2.8], [34.6, 4.8, 44.4, 2.2, 1.9, 1.8], [30.5, 3.8, 46.6, 2.6, 1.4, 1.3]], { join: 1.6, ...both }),
  ];
  const claw = (points) => { const [a, b] = points.slice(-2), way = [0, 1, 2].map((k) => b[k] - a[k]), n = hypot(...way), on = (d, down = 0) => b.slice(0, 3).map((v, k) => v + (way[k] / n) * d - (k === 1 ? down : 0)); return { points: [[...on(-0.4), 0.62], [...on(1.1), 0.5], [...on(2.5, 0.35), 0.12]] }; };
  return {
    note: "An adult frog seen from above, its hind legs bent as in a kick: 12.1 cm from snout to vent, 5.1 cm wide behind the forelegs, 6.2 cm in front of the hind legs, a thigh 3.4 cm wide, as the outline has them (data/species/shapes/xenopus.json, with their source). The head, the eyes, the two folds along the back, the limbs' own shapes, the feet, the toes with their webs and claws are the picture's choice.",
    unit_um: 1000, tissue_on: { x: 206, z: -37.4, on: "foot" },
    skins: [
      { name: "foot", kind: "skin", of: "organ", cells: 260, reach: 0.06, through: 0.05, join: 0.9, fine: { x: [[202, 214, 0.55]], y: [[5, 12, 0.6]] }, forms: [ // it runs in steeply over the toes and the web: where two skins meet at a grazing angle the line between them is ragged
        loft([[190.9, 10, 35.7, 1.2, 0.9, 0.8], [191.5, 9.9, 35.75, 2.7, 2, 1.8], [192.6, 9.8, 35.8, 3.6, 2.65, 2.45], [196, 9.5, 36, 4.3, 2.9, 2.7], [200, 9.1, 36.5, 5.3, 2.5, 2.3], [204.5, 8.8, 37.2, 6.4, 2, 1.8], [207.6, 8.6, 37.7, 6.2, 1.65, 1.5], [209.4, 8.1, 38, 5.2, 1.4, 1.2], [210.8, 7.2, 38.2, 3.4, 0.9, 0.8]], { square: 2.2, smooth: 6, ...both }),
        ...toes.map((points) => rod([points[0], points[0].map((v, k) => mix(v, points[1][k], 0.5)), points[0].map((v, k) => mix(v, points[1][k], 0.95))].map(([x, y, z, r], k) => [x, y, z, r * [1.15, 1.32, 1.2][k]]), { join: 1.8, ...both }))] },
      { name: "body", kind: "skin", of: "body", cells: 260, coarse: 0.56, reach: 0.03, through: 0.03, join: 2, forms, fine: { x: [[-2, 8, 0.45], [8, 28, 0.62], [26, 50, 0.8], [182, 214, 0.6]], y: [[0, 22, 0.8]] } },
      { name: "eyes", kind: "eye", of: "body", cells: 70, forms: [ball([14.2, 16.4, 8.9], [2.5, 2.3, 2.4], both)] },
    ],
    blades: [0, 1, 2, 3].map((i) => ({ name: `web ${i + 1}`, kind: "blade", of: "organ", mirror: true, web: [toes[i], toes[i + 1]], dip: 0.24, thick: 0.35, sag: 0.35 })),
    tubes: [
      { name: "toes", kind: "skin", of: "organ", mirror: true, sides: 12, paths: toes.map((points) => ({ points })) },
      { name: "claws", kind: "horn", of: "organ", mirror: true, paths: toes.slice(0, 3).map(claw) },
      { name: "fingers", kind: "skin", of: "body", mirror: true, paths: [finger(172, 9.5), finger(150, 11.5), finger(124, 11.5), finger(98, 9)] },
    ],
  };
}

// ---------------------------------------------------------------------------------------------------------------- mouse (mm)

function mouse() {
  const both = { mirror: true };
  const forms = [
    loft([[0, 6.6, 0, 1, 0.9, 0.9], [2.4, 7, 0, 2.5, 2.2, 2.2], [6.5, 8, 0, 4, 3.9, 3.5], [11, 9.3, 0, 5.7, 5.3, 4.5], [16, 10.4, 0, 6.8, 5.9, 5.2], [21, 11, 0, 7, 6.2, 6], [26, 11.8, 0, 8, 7.2, 7.6], [33, 13, 0, 9.8, 9.2, 9.8], [42, 14.2, 0, 11.6, 11.4, 11.4], [52, 14.8, 0, 13.2, 12.6, 12.2], [61, 14.2, 0, 13.2, 12.4, 11.8], [69, 12.4, 0, 11, 10.4, 10], [75, 9.6, 0, 7, 7, 6.6], [78.5, 7.4, 0, 3.2, 3.4, 3], [81, 6.2, 0, 1.6, 1.7, 1.6]], { square: 2.1, smooth: 8 }),
    ball([8, 7.4, 3.2], [4.6, 2.6, 2.4], { join: 2.4, ...both }), ball([11.4, 11.8, 5.2], [2.1, 1.9, 1.2], { carve: true, join: 2, ...both }), groove([[0.4, 5.2, 0], [3, 4.8, 2.3], [7, 4.8, 4]], 0.35, 0.8, both),
    ball([63, 9, 9.6], [12, 9, 5.8], { turn: [0, 6, -14], join: 5, ...both }), ball([34, 8.6, 7.4], [6.4, 7.4, 4.2], { join: 4, ...both }),
    rod([[35, 5.4, 8, 2.8], [33, 3.2, 8.4, 1.8], [31, 1.5, 8.4, 1.3]], { join: 2.4, ...both }), ball([29.6, 1, 8.4], [2.3, 0.85, 1.5], { join: 0.8, ...both }),
    loft([[69, 2.6, 10.6, 2.2, 1.8, 1.6], [64, 1.5, 11.4, 1.9, 1.2, 1.1], [58, 1.1, 12, 1.8, 0.9, 0.85], [53.5, 0.95, 12.4, 2.3, 0.7, 0.75]], { join: 1.8, ...both }),
  ];
  const digit = (x, z, deg, long, r) => ({ points: [0, 0.5, 1].map((s) => [x - cos(rad(deg)) * long * s, 0.95 + 0.35 * sin(PI * s) - 0.35 * s, z + sin(rad(deg)) * long * s, mix(r, 0.6 * r, s)]) });
  const tail = [[78.5, 6.6, 0, 1.75], [81.57, 5.61, 2.44, 1.5], [84.63, 5.25, 4.84, 1.38], [90.77, 4.57, 9.28, 1.26], [96.9, 3.93, 12.96, 1.14], [103.03, 3.33, 15.57, 1.03], [109.16, 2.78, 16.9, 0.93], [115.3, 2.27, 16.83, 0.84], [121.43, 1.82, 15.38, 0.75], [127.56, 1.43, 12.66, 0.66], [133.69, 1.1, 8.9, 0.57], [139.83, 0.84, 4.41, 0.48], [145.96, 0.66, -0.45, 0.4], [152.09, 0.6, -5.27, 0.26]];
  // The ear: from a narrow foot to its widest a little past the middle, and round from there to its tip.
  const pinna = (t) => (t < 0.56 ? mix(0.9, 5.5, sin((PI / 2) * (t / 0.56)) ** 0.72) : 5.5 * max(0.0016, 1 - ((t - 0.56) / 0.44) ** 2) ** 0.5), way = (t) => [[15.5, 23.11, 0.02], [13.9, 15.2, -0.1], [4.3, 15.1, -0.3]].map(([from, to, bow]) => mix(from, to, t) + bow * sin(PI * t));
  const ear = { name: "ear", kind: "blade", of: "organ", mirror: true, middle: Array.from({ length: 13 }, (_, i) => { const t = sin((PI / 2) * (i / 12)) ** 1.15; return [...way(t), pinna(t)]; }), up: [-0.12, 1, -0.06], thick: 0.42, cup: 0.18, fold: 2.6 }, earVeins = [[[0.06, 0], [0.3, 0.06], [0.6, 0.03], [0.86, 0]], [[0.12, 0.05], [0.34, 0.36], [0.62, 0.55], [0.82, 0.5]], [[0.12, -0.05], [0.32, -0.36], [0.58, -0.56], [0.8, -0.5]], [[0.3, 0.06], [0.52, 0.24], [0.74, 0.26]], [[0.3, 0.02], [0.52, -0.2], [0.72, -0.26]]].map((path) => ({ path, r: 0.04 }));
  const whisker = (i) => { const row = i % 4, col = Math.floor(i / 4), x = 5.4 + col * 1.5, y = 6 + row * 1.05, z = 3.9 + col * 0.5 + 0.2 * row, long = 10 + col * 3.4; return { points: [[x, y, z, 0.07], [x + long * 0.32, y + long * 0.12 * (row - 1.2), z + long * 0.44, 0.055], [x + long * 0.56, y + long * 0.2 * (row - 1.3) - 0.4, z + long * 0.76, 0.03]] }; };
  return {
    note: "A mouse on its feet, its ears laid back: head and body 78.5 mm, tail 85.3 mm, ears 13.3 mm, as the outline has them (data/species/shapes/mouse.json, with their source: wild house mice). Every other size, the head's shape, the limbs, the feet, the whiskers and the pose are the picture's choice.",
    unit_um: 1000, tissue_on: { x: 19.306, z: -9.653, on: "ear" }, veins: earVeins, vein_high: 0.12,
    skins: [
      { name: "body", kind: "skin", of: "body", cells: 170, coarse: 0.62, reach: 0.05, through: 0.03, join: 2, forms, fine: { x: [[-1, 16, 0.6], [27, 33, 0.7]], y: [[0, 3, 0.6]] } },
      { name: "eyes", kind: "eye", of: "body", cells: 110, forms: [ball([11.3, 11.75, 5.1], [1.5, 1.45, 1.15], both)] }, { name: "nose", kind: "horn", of: "body", cells: 40, forms: [ball([-0.15, 6.9, 0.62], [0.95, 0.85, 0.75], { join: 0.4, ...both })] },
    ],
    blades: [ear],
    tubes: [
      { name: "tail", kind: "bare", of: "body", paths: [{ points: tail }] },
      { name: "digits", kind: "bare", of: "body", mirror: true, paths: [...[-26, -8, 10, 28].map((deg, i) => digit(28, 8.4 + (i - 1.5) * 0.75, deg, 2.2, 0.42)), ...[-22, -9, 2, 13, 27].map((deg, i) => digit(53, 12.4 + (i - 2) * 0.85, deg, [2.6, 4.2, 4.5, 4.2, 2.8][i], 0.5))] },
      { name: "whiskers", kind: "hair", of: "body", mirror: true, sides: 3, paths: Array.from({ length: 12 }, (_, i) => whisker(i)) },
    ],
  };
}

// ---------------------------------------------------------------------------------------------------------------- fruit fly (µm)

function fruitfly() {
  const both = { mirror: true }, abdomen = [[1240, 34, 0, 130, 124, 130], [1350, 22, 0, 246, 222, 236], [1530, 6, 0, 330, 282, 300], [1750, -10, 0, 356, 296, 318], [1980, -30, 0, 338, 276, 292], [2180, -56, 0, 278, 224, 232], [2340, -82, 0, 188, 156, 156], [2450, -102, 0, 98, 86, 82], [2500, -110, 0, 28, 24, 24]];
  const of = (c) => (x) => widthAt(abdomen.map((r) => [r[0], r[c]]), x), [mid, wide, high, deep] = [1, 3, 4, 5].map(of);
  const body = [
    loft([[430, 104, 0, 92, 62, 146], [500, 104, 0, 220, 194, 228], [640, 104, 0, 312, 310, 288], [820, 104, 0, 350, 360, 314], [1000, 104, 0, 338, 336, 306], [1150, 104, 0, 254, 232, 260], [1270, 104, 0, 136, 90, 182]], { square: 2.15, smooth: 8 }), // thorax
    ball([1130, 300, 0], [165, 66, 150], { join: 40 }), loft(abdomen, { square: 2.05, smooth: 8, join: 34 }), // the shield at its back; the abdomen
    ...[1450, 1625, 1800, 1975, 2140, 2285].map((x) => groove(Array.from({ length: 17 }, (_, i) => { const t = (i / 16) * 2 * PI; return [x - 22 * sin(t), mid(x) + (sin(t) > 0 ? high(x) : deep(x)) * sin(t), wide(x) * cos(t)]; }), 16, 34)), // and its rings
    ball([215, 70, 0], [172, 240, 292], { join: 26 }), rod([[370, 62, 0, 78], [470, 70, 0, 88]], { join: 40 }), // head and neck
    ball([70, 118, 74], [60, 74, 52], { join: 24, ...both }), loft([[60, 40, 0, 60, 60], [20, -40, 0, 70, 70], [40, -170, 0, 60, 74], [60, -230, 0, 74, 40]], { join: 26 }), // face and mouth parts
  ];
  const legs = [
    [[610, -160, 160, 58], [500, -210, 236, 48], [330, -110, 430, 43], [240, -84, 545, 35], [180, -300, 600, 25], [90, -640, 670, 20], [10, -735, 730, 18], [-110, -745, 760, 15], [-190, -750, 780, 13]],
    [[860, -190, 170, 58], [870, -250, 262, 48], [850, -130, 570, 43], [860, -84, 725, 35], [900, -320, 800, 25], [960, -660, 900, 20], [1010, -738, 1010, 18], [1070, -746, 1130, 16], [1110, -750, 1210, 13]],
    [[1080, -160, 150, 60], [1130, -240, 236, 50], [1330, -120, 510, 45], [1460, -66, 670, 36], [1580, -300, 735, 26], [1760, -650, 815, 21], [1850, -738, 890, 18], [1980, -746, 950, 16], [2070, -750, 990, 13]],
  ].map(([[x, y, z, r], ...rest]) => { const [a, b, c] = rest[0], at = (t, k) => [x + t * (a - x), y + t * (b - y), z + t * (c - z), k * r]; return { points: [at(-0.12, 0.08), at(-0.04, 0.56), at(0.12, 0.86), at(0.4, 0.95), ...rest] }; }); // round where they begin: through clear glass a flat end shows
  // The wings at rest, laid back over the abdomen: by the pattern every fly's wing has, a stout front edge, long veins and two cross-veins.
  const wing = {
    name: "wing", kind: "blade", of: "organ", mirror: true, middle: [[930, 330, 262, 40], [1060, 374, 296, 140], [1220, 398, 334, 278], [1450, 414, 372, 378], [1750, 424, 402, 430], [2050, 428, 420, 446], [2350, 426, 428, 420], [2590, 418, 427, 350], [2760, 410, 423, 270], [2870, 403, 419, 188], [2932, 398, 417, 100], [2950, 396, 416, 4]], thick: 9, cup: -0.05, fold: 2, wave: [0.012, 1.5], fine: 1.3,
  }, wingVeins = [
      { path: [[0, 0.5], [0.12, 0.96], [0.35, 0.985], [0.6, 0.985], [0.8, 0.97], [0.93, 0.85]], r: 0.036 }, { path: [[0.03, 0.3], [0.2, 0.62], [0.36, 0.86], [0.47, 0.97]], r: 0.026 }, { path: [[0.05, 0.2], [0.25, 0.42], [0.5, 0.62], [0.72, 0.76], [0.86, 0.88]], r: 0.025 },
      { path: [[0.05, 0.12], [0.25, 0.2], [0.5, 0.26], [0.75, 0.28], [0.985, 0.2]], r: 0.026 }, { path: [[0.08, 0], [0.25, -0.08], [0.5, -0.16], [0.75, -0.24], [0.97, -0.5]], r: 0.026 }, { path: [[0.08, -0.12], [0.25, -0.38], [0.45, -0.62], [0.62, -0.86]], r: 0.025 },
      { path: [[0.455, 0.25], [0.46, 0.05], [0.462, -0.15]], r: 0.02 }, { path: [[0.66, -0.215], [0.63, -0.5], [0.605, -0.83]], r: 0.022 },
  ].map((vein) => ({ ...vein, r: 1.15 * vein.r }));
  const top = new Skin(body, { join: 20 }), stand = ([x, z], i) => { const y = top.heightAt(x, z) - 4, long = i > 7 ? 190 : 150, back = i > 7 ? 190 : 110, out = 0.12 * long * Math.sign(z); return { points: [[x, y, z, 7], [x + back * 0.5, y + long * 0.6, z + out * 0.5, 5], [x + back, y + long * 0.9, z + out, 1.5]] }; };
  return {
    note: "A fruit fly 2.5 mm long, its wings, 2 mm long, folded back over its body and reaching past it, as the outline has them (data/species/shapes/fruitfly.json). The widths, the head with its eyes, the legs, the abdomen's rings, the bristles and the course of the wing's veins, after the pattern every fruit fly's wing shows, are the picture's choice.",
    unit_um: 1, tissue_on: { x: 1950, z: -434, on: "wing" }, veins: wingVeins, vein_high: 5,
    skins: [
      { name: "body", kind: "skin", of: "body", cells: 210, coarse: 0.6, reach: 0.05, through: 0.03, join: 20, forms: body },
      { name: "eyes", kind: "eye", of: "body", cells: 110, forms: [ball([228, 104, 232], [146, 208, 104], { turn: [0, 14, 8], ...both })] },
    ],
    blades: [wing],
    tubes: [
      { name: "legs", kind: "skin", of: "body", mirror: true, sides: 12, paths: legs }, { name: "balancers", kind: "horn", of: "body", mirror: true, paths: [{ points: [[1170, 142, 214, 13], [1200, 136, 272, 11], [1216, 131, 302, 22], [1230, 126, 330, 38], [1243, 122, 356, 36], [1252, 119, 374, 14]] }] },
      { name: "feelers", kind: "skin", of: "body", mirror: true, paths: [{ points: [[44, 176, 66, 34], [0, 150, 74, 44], [-24, 96, 78, 34], [-26, 60, 80, 16]] }, { points: [[-10, 150, 82, 7], [-70, 190, 120, 5], [-150, 200, 170, 2]] }] },
      { name: "bristles", kind: "hair", of: "body", sides: 4, paths: [[640, 90], [640, -90], [760, 150], [760, -150], [880, 90], [880, -90], [980, 170], [980, -170], [1090, 80], [1090, -80], [1200, 60], [1200, -60]].map(stand) },
    ],
  };
}

// ---------------------------------------------------------------------------------------------------------------- thale cress (mm)

function thalecress() {
  // The leaves stand where the outline has them, each turned an eighth of a circle from the last, and four young ones between, at the plant's middle.
  const spread = [[0, 17, 1], [45, 15.3, 0.9], [90, 13.4, 0.79], [135, 17.1, 1.0], [180, 14.6, 0.86], [225, 12.9, 0.76], [270, 16.2, 0.95], [315, 14, 0.82]];
  const shape = [[0, 0.1], [0.08, 0.115], [0.16, 0.16], [0.24, 0.3], [0.34, 0.58], [0.46, 0.85], [0.58, 0.985], [0.68, 1], [0.78, 0.92], [0.87, 0.72], [0.94, 0.45], [0.985, 0.18], [1, 0.02]];
  const leaf = (deg, long, size, [low, arch, turns, droop], k, from = 2) => {
    const t = rad(deg), out = [cos(t), sin(t)];
    return { name: `leaf ${k}`, kind: "blade", of: k === 1 ? "organ" : "body", middle: shape.map(([s, w]) => [out[0] * (from + long * s), low + arch * sin(PI * min(1, s * turns)) - droop * s * s, out[1] * (from + long * s), 4.5 * size * w]), thick: 0.42 * size, ...(k === 1 ? { fine: 2 } : k < 9 ? { fine: 1.4 } : {}), cup: from < 1 ? 0.45 : 0.12, fold: 2.2, wave: [0.03, 2.4 + 0.2 * k], teeth: { count: 11, deep: 0.055 } };
  };
  const veins = [{ path: [[0, 0], [0.3, 0], [0.6, 0], [0.97, 0]], r: 0.05 }];
  for (let i = 0; i < 6; i++) for (const s of [1, -1]) { const u = 0.27 + i * 0.105 + (s > 0 ? 0.03 : 0), tip = [u + 0.115, s * 0.8]; veins.push({ path: [[u, 0], [u + 0.06, s * 0.34], [u + 0.1, s * 0.62], tip], r: 0.026, much: 0.8 }); if (u < 0.7) veins.push({ path: [tip, [u + 0.16, s * 0.76], [u + 0.2, s * 0.62]], r: 0.014, much: 0.5 }, { path: [[u + 0.075, s * 0.45], [u + 0.125, s * 0.42], [u + 0.15, s * 0.3]], r: 0.013, much: 0.45 }); }
  return {
    note: "A rosette of thale cress seen from above: eight leaves where the outline has them (data/species/shapes/thalecress.json), the first 17 mm long and 9 mm wide, and four young ones at the middle. The leaves' shape with its stalk, its arch, its veins and its shallow teeth is the picture's choice.",
    unit_um: 1000, tissue_on: { x: 11.6, z: 0, on: "leaf 1" }, veins, vein_high: -0.16,
    skins: [{ name: "crown", kind: "skin", of: "body", cells: 60, forms: [ball([0, 0.5, 0], [1.9, 1.1, 1.9]), ...spread.map(([deg]) => rod([[0, 0.5, 0, 0.8], [2.6 * cos(rad(deg)), 0.6, 2.6 * sin(rad(deg)), 0.42]], { join: 0.5 }))] }],
    blades: [...spread.map(([deg, long, size], i) => leaf(deg, long, size, i ? [0.5 + 0.35 * (i % 3), 1.7, 1.02, 1.2 + 0.5 * (i % 2)] : [0.4, 1.9, 1, 0], i + 1)), ...[[22, 5.2, 0.42], [158, 4.6, 0.38], [246, 3.8, 0.32], [100, 3, 0.26]].map(([deg, long, size], i) => leaf(deg, long, size, [1 + 0.2 * i, 2.6 + 0.3 * i, 0.9, 0.2], 9 + i, 0.4))],
    tubes: [],
  };
}

/** Numbers no longer than they need be: shares and directions keep four places, lengths what a picture can show. */
const SHARES = ["up", "turn", "square", "veins", "cup", "fold", "wave", "relief", "teeth", "reach", "through", "dip", "fine", "sag", "thin", "paint", "coarse", "bands", "round", "r", "much"];
const tidy = (value, places) => (typeof value === "number" ? Number(value.toFixed(places)) : Array.isArray(value) ? value.map((v) => tidy(v, places)) : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).map(([k, v]) => [k, tidy(v, SHARES.includes(k) ? 4 : places)])) : value);

const ALL = { human, mouse, xenopus, planarian, fruitfly, thalecress }, asked = process.argv.slice(2);
await mkdir(OUT, { recursive: true });
for (const [id, make] of Object.entries(ALL)) {
  if (asked.length && !asked.includes(id)) continue;
  const made = make(), text = JSON.stringify({ format: "cells.visualizer.body@0", ...tidy(made, made.unit_um === 1 ? 1 : 2) });
  await writeFile(path.join(OUT, `${id}.json`), text + "\n");
  console.log(id, text.length, "bytes");
}
// The outline's heart is this one, drawn in lines as it is seen from the level's own stop.
if (!asked.length || asked.includes("human")) {
  const data = path.join(OUT, ".."), file = path.join(data, "shapes", "human.json"), shape = JSON.parse(await readFile(file, "utf8")), { levels } = JSON.parse(await readFile(path.join(data, "human.json"), "utf8"));
  const parts = [...shape.parts.filter(({ group }) => group !== "heart"), ...plate(CHEST, levels.find(({ id }) => id === "organ").view, muscle())];
  const { parts: _, ...head } = shape, text = `${JSON.stringify(head).slice(0, -1)},\n "parts":[\n${parts.map((part) => "  " + JSON.stringify(part)).join(",\n")}\n ]}\n`;
  await writeFile(file, text);
  console.log("shapes/human", text.length, "bytes");
}
const ids = Object.keys(ALL);
await writeFile(path.join(OUT, "index.mjs"), `// Written by tools/build_bodies.mjs: the finer shapes by the name a species' level gives them.\n${ids.map((id) => `import ${id} from "./${id}.json" with { type: "json" };`).join("\n")}\nexport default { ${ids.join(", ")} };\n`);
