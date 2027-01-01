// What is loose in a living cell goes by the law of Brownian motion (src/lenses/cell_walk.js), at the paces and in the rooms the picture says (src/lenses/cell_living.js, cell_rooms.js).
// It is held to the law as an experiment would be: the mean square way on each axis grows as 2 D t, there is no drift, and what is walled stays in and stays evenly spread.
// The same judge is given a wrong pace and a drift, and has to say so.

import test from "node:test";
import assert from "node:assert/strict";
import { Alone, Crowd, GateWalkers, LaneWalkers, Trail, Walkers, chanceOf, mirrored, seen } from "../src/lenses/cell_walk.js";
import * as THREE from "../src/three.js";
import { PACES, pacesOf, turnsOf, within } from "../src/lenses/cell_living.js";
import { CUT } from "../src/lenses/cell_layout.js";
import { Lipids, Near, Slice } from "../src/lenses/cell_near.js";
import { seeded } from "../src/lenses/parts/geometry.js";

/** The time of the cell that a picture of the page takes: at the cell's stop, at 60 pictures a second and at 10. */
const PICTURES = [[1 / 60, 1 / 30000], [1 / 10, 1 / 5000]];
const run = (walkers, dt, seconds) => { for (let n = Math.round(seconds / dt); n > 0; n--) walkers.step(dt); return walkers; };
/** Settled, and walked once unseen as the page has it (`tried`), which leaves all of them where they began: whatever is judged below is judged after that. */
const ready = (walkers) => {
  for (const step of ["settle", "tried"]) for (const _ of walkers[step]());
  assert.ok(walkers.only === null && walkers.at.every((x, i) => x === walkers.home[i]));
  return walkers;
};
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
  // In a cooler cell slower, by water's thickness from the tables (0.692 mPa s at 37 °C, 1.002 at 20).
  assert.ok(Math.abs(pacesOf({ celsius: 20 }).atp / (PACES.atp * (293.15 / 310.15) * (0.692 / 1.002)) - 1) < 0.01);
  assert.deepEqual(pacesOf(undefined), PACES);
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
  // A part at a time as well, as a large crowd is drawn: each by its own time, and no more.
  const crowd = new Crowd(ready(new Walkers(nowhere(6000), { pace: 1e-9, turns: D, seed: 12 }))), upright = (part) => { let sum = 0; for (let k = part; k < 6000; k += 4) sum += 1 - 2 * (crowd.walkers.turn[4 * k] ** 2 + crowd.walkers.turn[4 * k + 2] ** 2); return sum / 1500; };
  crowd.write = () => {};
  for (let n = 0; n < 40; n++) crowd.step(t / 40, 1 / 60, 0.25, 0);
  for (const [part, gone] of [37, 38, 39, 40].entries()) assert.ok(Math.abs(upright(part) - Math.exp((-2 * D * t * gone) / 40)) < 0.06, `part ${part}: ${upright(part)}`);
  // At the fastest speed it turns by some 30 degrees from one picture to the next, and is shown to turn by less.
  crowd.home();
  const per = [0, 0], was = [null, null], from = (a, b) => { let sum = 0; for (let i = 0; i < a.length; i += 4) sum += 2 * Math.acos(Math.min(1, Math.abs(a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3]))); return (sum / (a.length / 4)) * (180 / Math.PI); };
  for (let n = 0; n < 40; n++) { crowd.step(1 / 40 / 60, 1 / 60, 0.1, 0); for (const [m, turn] of [crowd.walkers.turn, crowd.turned].entries()) { if (n > 20) per[m] += from(turn, was[m]) / 19; was[m] = turn.slice(); } }
  assert.ok(per[0] > 20 && per[1] < 0.6 * per[0], `${per} degrees a picture`);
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
  // In a slice a few steps deep its floor and its lid turn back like mirrors, and cost nothing of the way along them; planted, one that refuses the whole step.
  const along = (mirrors) => {
    const deep = [0, 5.6], slice = { at: (x, y) => (y >= deep[0] && y <= deep[1] ? 1 : 0), flat: mirrors ? deep : null }, many = ready(new Walkers(Array.from({ length: 60000 }, (_, i) => (i % 3 === 1 ? (5.6 * ((i - 1) / 3 + 0.5)) / 20000 : 0)), { pace: 0.32, reach: 0.8, seed: 19, room: slice }));
    run(many, 1, 12);
    return many.at.reduce((sum, x, i) => (i % 3 === 1 ? sum : sum + x * x), 0) / 40000 / (2 * 0.32 * 12);
  };
  assert.ok(Math.abs(along(true) - 1) < 0.035 && along(false) < 0.94, `${along(true)} and ${along(false)}`);
});

/** What is wrong with each of the eight parts of a crowd of 4,000, the time of so many pictures having gone by for it. */
const told = (crowd, gone, pace, dt, axes) => gone.map((pictures, part) => judged({ at: crowd.walkers.at.filter((_, i) => Math.floor(i / 3) % 8 === part), home: nowhere(500), count: 500 }, pace, pictures * dt, axes)), ALL_WELL = [[], [], [], [], [], [], [], []];

test("a large crowd of any kind of walker that goes on a part at a time, as a crowd is drawn, keeps the law, and its dots their place in the order of drawing", () => {
  const [real, dt] = PICTURES[0], pace = PACES.protein, open = { ends: [-50, 50], width: () => 1 }, lane = { spans: [[-0.2, 0.2], [-0.02, 0.02]], stretch: () => 1 };
  for (const [walkers, axes] of [[new Walkers(nowhere(4000), { pace, seed: 23 })], [new LaneWalkers(nowhere(4000), { pace, seed: 29, ...lane }), 1], [new GateWalkers(nowhere(4000), { pace, seed: 31, ...open }), 1]]) {
    const crowd = new Crowd(ready(walkers));
    crowd.write = () => {};
    for (let n = 0; n < 121; n++) crowd.step(dt, real, 0.25, 0);
    // Two of its eight parts in each short picture: the last of 121 took the first two along, and the others stand where they were one to three pictures before.
    assert.deepEqual(told(crowd, [121, 121, 118, 118, 119, 119, 120, 120], pace, dt, axes), ALL_WELL, walkers.constructor.name);
  }
  // On the way so few go on in a long picture too, where all of them do at rest: the picture costs a quarter, at Standard an eighth, and each still goes by its own time.
  for (const [hurried, few, parts, gone] of [[true, 2, 2, [121, 121, 118, 118, 119, 119, 120, 120]], [true, 1, 1, [121, 114, 115, 116, 117, 118, 119, 120]], [false, 1, 8, new Array(8).fill(121)]]) {
    const crowd = new Crowd(ready(new Walkers(nowhere(4000), { pace, seed: 37 })));
    crowd.write = () => {};
    crowd.step(dt, 0.25, 0.25, 0, hurried, few);
    assert.equal(new Set(Array.from(crowd.walkers.at, (x, i) => (x ? Math.floor(i / 3) % 8 : -1)).filter((part) => part >= 0)).size, parts);
    for (let n = 1; n < 121; n++) crowd.step(dt, 0.25, 0.25, 0, hurried, few);
    assert.deepEqual(told(crowd, gone, pace, dt), ALL_WELL);
  }
  // The dots it carries are drawn in the order of their spheres' centres: a sphere grows about its own centre, and never moves to the middle of the cell.
  const dots = new THREE.Points(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array([4, 0, 0, 6, 0, 0]), 3)));
  within(dots, 10);
  assert.deepEqual([...dots.geometry.boundingSphere.center.toArray(), dots.geometry.boundingSphere.radius], [5, 0, 0, 15]);
});

test("one that is followed goes by itself, by the same law, while its crowd goes on without it; its time is what it has walked, and its way stays whole and bounded however long and at whatever clock", () => {
  // Its crowd, of any kind of walker, leaves it where it is; back among them it goes on from where it is, or, where they have no room for it, from its own first place.
  const box = { at: (x) => (Math.abs(x) < 1 ? 1 : 0) }, more = { pace: 1, seed: 3 }, kinds = [new Walkers(nowhere(5), { ...more, room: box }), new LaneWalkers(nowhere(5), { ...more, spans: [[-1, 1], [-1, 1]], stretch: () => 1 }), new GateWalkers(nowhere(5), { ...more, ends: [-1, 1], width: () => 1 })];
  for (const walkers of kinds) {
    const crowd = new Crowd(Object.assign(ready(walkers), { held: 2 })), stood = () => Array.from({ length: 5 }, (_, k) => walkers.at.slice(3 * k, 3 * k + 3).every((x) => x === 0));
    walkers.step(0.01);
    assert.deepEqual(stood(), [false, false, true, false, false], walkers.constructor.name);
    crowd.rejoin(2, [0.5, 0, 0]);
    assert.deepEqual([walkers.held, crowd.spot(2)], [-1, [0.5, 0, 0]]);
  }
  const [walkers] = kinds, crowd = new Crowd(walkers);
  crowd.rejoin(2, [7, 0, 0]);
  assert.deepEqual([crowd.spot(2), walkers.own[2]], [[0, 0, 0], 1]);
  // 1,500 of them, each by itself, while the eye goes nearer and another speed is chosen: pictures of 0.016 to 0.5 seconds of the page, at clocks a hundred times apart.
  const D = PACES.ion, clocks = [2e-3, 2e-3, 2e-4, 2e-5, 1e-3], all = Array.from({ length: 1500 }, (_, k) => new Alone([0, 0, 0], { pace: D, reach: 0.05, seed: k + 1 }));
  let gone = 0;
  for (const [n, clock] of clocks.entries()) for (const real of [1 / 60, 0.1, n ? 1 / 30 : 0.5]) (gone += real * clock), all.forEach((one) => one.step(real * clock));
  assert.ok(all.every(({ time, owed }) => Math.abs(time / gone - 1) < 1e-12 && owed === 0));
  assert.deepEqual(judged({ at: Float64Array.from(all.flatMap(({ at }) => [...at])), home: nowhere(1500), count: 1500 }, D, gone), []);
  // A picture that asks for more steps than one call takes: they are not made longer, and what is left is walked in the next.
  const [slow] = all, before = slow.time;
  slow.step(1);
  assert.ok(slow.time - before < 0.03 && Math.abs(slow.time - before + slow.owed - 1) < 1e-12);
  // Its way: the first place and the last are kept, times only go up, and of what is as old as so many seconds there is as much as of what is twice as old, through a change of clock too.
  const trail = new Trail(256), ages = [];
  let when = 0;
  for (let n = 0; n < 30000; n++) trail.add([n, -n, 0], (when += n % 7000 < 3500 ? 1 : 0.01));
  assert.deepEqual([trail.count, trail.when[0], trail.when[255], trail.at[765]], [256, 1, when, 29999]);
  for (let k = 1; k < trail.count; k++) assert.ok(trail.when[k] > trail.when[k - 1]);
  for (let old = 32; old < when / 2; old *= 2) ages.push([...trail.when].filter((one) => when - one >= old && when - one < 2 * old).length);
  assert.ok(ages.length > 7 && Math.min(...ages) > 10, `${ages}`);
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

test("drawn to scale near the membrane, proteins turn one another back and still get on at their measured pace over ways longer than themselves; a lipid stays by its place, and changes places as often as makes its pace", () => {
  const nm = 1e-3, random = seeded(3), along = 90 * nm, out = [-120 * nm, -5 * nm], heights = [2.7 * nm, 10.5 * nm], count = Math.round(3e6 * 2 * along * (out[1] - out[0]) * 10 * nm), radii = Float32Array.from({ length: count }, () => 2.5 * nm * (0.72 + 0.62 * random() ** 1.7));
  /** The pace they are seen to get on at, of its measured one, by somebody who looks on for 20 seconds, `looks` times over, in steps of `dt` at so many a second; `watched`: the time their steps are made right for. */
  const paceOf = (dt, rate, looks, watched = 20 * rate * dt) => {
    const room = new Slice({ along, heights, out, radii, touch: 0.92 }), making = room.places(count, random);
    let made;
    do made = making.next(); while (!made.done);
    const walkers = ready(new Walkers(made.value, { pace: PACES.protein, reach: 0.7 * nm, most: 12, seed: 5, room })), seconds = 20 * rate * dt, far = 2.5 * Math.sqrt(2 * PACES.protein * seconds);
    assert.deepEqual([walkers.count, walkers.lost], [count, 0]);
    walkers.watched = watched;
    let sum = 0, many = 0, near = 0;
    for (let look = 0; look < looks; look++) {
      const from = walkers.at.slice();
      run(walkers, dt, seconds);
      for (let k = 0; k < count; k++) for (const [d, low, high] of [[0, -along, along], [2, ...out]]) {
        if (from[3 * k + d] - low < far || high - from[3 * k + d] < far) continue; // the slice's own edges would hold it
        sum += (walkers.at[3 * k + d] - from[3 * k + d]) ** 2;
        many++;
      }
    }
    for (let k = 0; k < count; k++) for (let n = 0; n < k; n++) if (Math.hypot(...[0, 1, 2].map((d) => walkers.at[3 * k + d] - walkers.at[3 * n + d])) < 0.919 * (radii[k] + radii[n])) near++;
    assert.equal(near, 0); // none in another
    return sum / many / 2 / seconds / PACES.protein;
  };
  // At the page's own steps: at the molecules' stop, a little farther off in long pictures, where the crowd comes in, and at the fastest speed. Then, planted, steps made right for ever and not for the time somebody looks on.
  const paces = [[5.5e-11, 60, 4], [3.3e-10, 10, 24], [1.8e-8, 10, 4], [6e-8, 10, 4]].map((one) => paceOf(...one));
  for (const pace of paces) assert.ok(Math.abs(pace - 1) < 0.08, `${paces.map((one) => one.toFixed(3))} of the measured pace`);
  assert.ok(paceOf(5.5e-11, 60, 4, Infinity) > 1.1);
  // Lipids: 60 places in a row, 0.85 nm apart, each with its tail.
  const heads = { count: 60, instanceMatrix: { array: new Float32Array(16 * 60) } }, tails = { array: new Float32Array(6 * 60) };
  for (let k = 0; k < 60; k++) heads.instanceMatrix.array[16 * k + 12] = 0.85 * nm * k;
  const lipids = new Lipids({ heads, tails, pace: 5.4, unit: 1, side: { x: 1, z: 0 }, out: { x: 0, z: 1 }, chance: chanceOf(5) }), dt = 1e-10, steps = 40000;
  let held = 0;
  for (let n = 0; n < steps; n++) {
    lipids.step(dt);
    held += lipids.off.reduce((sum, x, i) => sum + (i % 3 === 2 ? x * x : 0), 0) / 60;
  }
  assert.ok(Math.abs(Math.sqrt(held / steps) / (0.12 * nm) - 1) < 0.03, `held within ${Math.sqrt(held / steps)}`);
  const due = (59 * steps * dt * 5.4) / (0.85 * nm) ** 2; // from place to place, a² times as often either way is its pace
  assert.ok(Math.abs(lipids.swaps - due) < 4.5 * Math.sqrt(due), `${lipids.swaps} changes of place, ${due} due`);
  lipids.home();
  assert.ok(heads.instanceMatrix.array[16 + 12] === Math.fround(0.85 * nm) && heads.instanceMatrix.array[13] === 0);
});

test("near the eye, to scale, no ribosome is drawn right before the channel and the pump: its picture is told where the two stand", () => {
  const spot = (along, y, out) => new THREE.Vector3(5 + out, y, along), at = (x, z, y) => spot(x, y, z), outline = { reach: () => 0, point: () => spot(0, 0, 0), spot: at }, u = 1, lens = { capabilityByPart: new Map() };
  const near = new Near(lens, { frame: { outline, u }, walls: { layout: {} } }, {}), making = near.making({ rooms: { room: () => ({ at: () => 1, within: () => true }) }, paces: pacesOf(), turnsOf, add: function* () {}, sources: {}, toward: spot(0, 0, -4), seed: 1 });
  while (!near.kinds.length && !making.next().done);
  const [{ name, balls: { uniforms: { uHole, uBefore } } }] = near.kinds;
  assert.ok(name === "ribosome" && uHole.value > 0);
  assert.deepEqual(uBefore.value.map((one) => one.toArray()), [spot(0, CUT, 0), spot(0.024, CUT, 0)].map((one) => one.toArray()));
});
