// What is loose in a living cell goes by the law of Brownian motion (src/lenses/cell_walk.js), at the paces and in the rooms the picture says (src/lenses/cell_living.js, cell_rooms.js).
// It is held to the law as an experiment would be: the mean square way on each axis grows as 2 D t, there is no drift, and what is walled stays in and stays evenly spread.
// The same judge is given a wrong pace and a drift, and has to say so.

import test from "node:test";
import assert from "node:assert/strict";
import { GateWalkers, LaneWalkers, Walkers, mirrored, seen } from "../src/lenses/cell_walk.js";
import { PACES, turnsOf } from "../src/lenses/cell_living.js";

/** The time of the cell that a picture of the page takes: at the cell's stop, at 60 pictures a second and at 10. */
const PICTURES = [[1 / 60, 1 / 30000], [1 / 10, 1 / 5000]];
const run = (walkers, dt, seconds) => { for (let n = Math.round(seconds / dt); n > 0; n--) walkers.step(dt); return walkers; };
const ready = (walkers) => { for (const _ of walkers.settle()); return walkers; };
/** Where some walkers stand against the law after `t` seconds: what is wrong, in words, on each axis: the mean square way more than 4.5 of its errors off 2 D t, or the mean way more than 4.5 of its own off nothing. */
function judged({ at, home, count }, D, t, axes = 3) {
  const wrong = [], due = 2 * D * t;
  for (let d = 0; d < axes; d++) {
    let sum = 0, square = 0;
    for (let i = d; i < 3 * count; i += 3) { const way = at[i] - home[i]; sum += way; square += way * way; }
    if (Math.abs(square / count - due) > 4.5 * due * Math.sqrt(2 / count)) wrong.push(`axis ${d}: mean square way ${(square / count / due).toFixed(3)} of 2 D t`);
    if (Math.abs(sum / count) > 4.5 * Math.sqrt(due / count)) wrong.push(`axis ${d}: drifts ${(sum / count / Math.sqrt(due)).toFixed(3)} of its spread`);
  }
  return wrong;
}
const nowhere = (count) => new Float64Array(3 * count);

test("every loose kind goes 2 D t on each axis with no drift, at any number of pictures a second; a wrong pace and a drift are found", () => {
  for (const [kind, D] of Object.entries(PACES)) for (const [, dt] of PICTURES) {
    const walkers = run(ready(new Walkers(nowhere(4000), { pace: D, reach: 0.12, seed: 3 })), dt, 0.004);
    assert.deepEqual(judged(walkers, D, 0.004), [], `${kind} at steps of ${dt} s`);
  }
  // Planted: a protein that goes at a third more than its pace, and one that is carried along by a tenth of its spread.
  const quick = run(ready(new Walkers(nowhere(4000), { pace: 1.33 * PACES.protein, seed: 3 })), 1e-4, 0.004), carried = run(ready(new Walkers(nowhere(4000), { pace: PACES.protein, seed: 3 })), 1e-4, 0.004);
  assert.equal(judged(quick, PACES.protein, 0.004).length, 3);
  for (let i = 0; i < 12000; i += 3) carried.at[i] += 0.1 * Math.sqrt(2 * PACES.protein * 0.004);
  assert.equal(judged(carried, PACES.protein, 0.004).length, 1);
  // Steps remember nothing: the way of one half of the time says nothing of the other's.
  const walkers = ready(new Walkers(nowhere(4000), { pace: 1, seed: 5 })), half = run(walkers, 0.01, 0.1).at.slice();
  run(walkers, 0.01, 0.1);
  const product = half.reduce((sum, first, i) => sum + first * (walkers.at[i] - first), 0) / half.length;
  assert.ok(Math.abs(product) < 4.5 * 0.2 / Math.sqrt(half.length), `${product}`);
});

test("they turn by the same law: after a time t a direction still points its way by exp(-2 D t), and a ribosome's pace of turning follows from its size", () => {
  const D = turnsOf(PACES.ribosome, 0.0125), t = 0.35 / D, walkers = ready(new Walkers(nowhere(6000), { pace: 1e-9, turns: D, seed: 11 }));
  for (let n = 0; n < 20; n++) walkers.step(t / 20);
  let mean = 0;
  for (let i = 0; i < walkers.turn.length; i += 4) mean += 1 - 2 * (walkers.turn[i] ** 2 + walkers.turn[i + 2] ** 2); // how much of its upright way is upright still
  assert.ok(Math.abs(mean / 6000 - Math.exp(-2 * D * t)) < 0.03, `${mean / 6000} against ${Math.exp(-2 * D * t)}`);
  assert.ok(D > 1150 && D < 1250, `${D} radians squared a second`);
});

test("what is walled stays in, leaps no wall on a long picture, and a crowd spread evenly stays so", () => {
  // Two rooms side by side, 1 and 2, in a box of 4 by 2 by 2, with a thin sheet across the first.
  const room = { at: (x, y, z) => (Math.abs(y) > 1 || Math.abs(z) > 1 || x < -2 || x > 2 ? 0 : x < 0.4 ? 1 : 2), crosses: (x, y, z, x2) => x < -1 !== x2 < -1 };
  let k = 0;
  const even = () => (k = (k * 1103515245 + 12345) % 2147483648) / 2147483648, places = Array.from({ length: 12000 }, () => [even() * 4 - 2, even() * 2 - 1, even() * 2 - 1]).flat();
  const walkers = ready(new Walkers(places, { pace: PACES.ion, reach: 0.15, seed: 7, room })), part = (x, from) => (x[from] < -1 ? 0 : x[from] < 0.4 ? 1 : 2);
  assert.equal(walkers.lost, 0);
  const before = Array.from({ length: 12000 }, (_, i) => part(walkers.at, 3 * i));
  for (const dt of [1 / 30000, 1 / 5000, 1 / 1000]) run(walkers, dt, 20 * dt); // the last: half a second of the page in one picture
  const slices = new Array(8).fill(0);
  let strayed = 0;
  for (let i = 0; i < 12000; i++) {
    if (part(walkers.at, 3 * i) !== before[i] || !room.at(...walkers.at.slice(3 * i, 3 * i + 3))) strayed++;
    slices[Math.floor((walkers.at[3 * i] + 2) * 2)]++;
  }
  assert.equal(strayed, 0);
  for (const count of slices) assert.ok(Math.abs(count - 1500) < 4.5 * Math.sqrt(1500), `${slices}`);
  // One that begins where nothing can be is counted, and stands.
  const lost = ready(new Walkers([9, 0, 0, 0, 0, 0], { pace: 1, room }));
  run(lost, 0.01, 0.1);
  assert.ok(lost.lost === 1 && lost.at[0] === 9 && lost.at[3] !== 0);
});

test("in a cleft narrower than a step the law holds along it, and at a gate along the way through; both stay between their walls", () => {
  assert.deepEqual([mirrored(1.2, 0, 1), mirrored(-0.3, 0, 1), mirrored(7.25, 0, 1), mirrored(0.5, 0, 1)].map((x) => Number(x.toFixed(9))), [0.8, 0.3, 0.75, 0.5]);
  for (const [, dt] of PICTURES) {
    const spans = [[-0.2, 0.2], [-0.02, 0.02]], lane = run(ready(new LaneWalkers(nowhere(4000), { pace: PACES.ion, reach: 0.6, seed: 13, spans, stretch: () => 1 })), dt, 0.004);
    assert.deepEqual(judged(lane, PACES.ion, 0.004, 1), []);
    for (let i = 0; i < 12000; i += 3) assert.ok(Math.abs(lane.at[i + 1]) <= 0.2 && Math.abs(lane.at[i + 2]) <= 0.02);
    const gate = run(ready(new GateWalkers(nowhere(4000), { pace: 1, reach: 0.1, seed: 17, ends: [-50, 50], width: (way) => 0.1 + Math.min(1, way * way) })), 100 * dt, 0.4);
    assert.deepEqual(judged(gate, 1, 0.4, 1), []);
    for (let i = 0; i < 12000; i += 3) assert.ok(Math.abs(gate.at[i + 1]) <= 1 && Math.abs(gate.at[i + 2]) <= 1);
  }
});

test("smoothed as a slow eye sees it, what is shown goes the same way a moment later: its mean square way grows as fast, and it gets no drift", () => {
  const D = PACES.protein, walkers = ready(new Walkers(nowhere(4000), { pace: D, seed: 19 })), shown = nowhere(4000), [real, dt] = PICTURES[0];
  const square = () => shown.reduce((sum, x) => sum + x * x, 0) / shown.length;
  for (let n = 0; n < 60; n++) walkers.step(dt), seen(shown, walkers.at, real, 0.15);
  const first = square();
  for (let n = 0; n < 120; n++) walkers.step(dt), seen(shown, walkers.at, real, 0.15);
  assert.ok(Math.abs((square() - first) / (2 * D * 120 * dt) - 1) < 0.1, `${(square() - first) / (2 * D * 120 * dt)}`);
  assert.ok(Math.abs(shown.reduce((sum, x) => sum + x, 0) / shown.length) < 4.5 * Math.sqrt((2 * D * 180 * dt) / 12000));
});
