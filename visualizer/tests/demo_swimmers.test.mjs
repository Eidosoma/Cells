// The demonstration package of swimmers in a glucose field, invented numbers (docs/spatial_replay_v2/DEMO_SWIMMERS.md;
// tools/make_demo_swimmers.py), on its small make: the same bytes on every make, sound to both validators and to the
// site's staging, glucose kept, each stopped motor's angle the same number, the sense the flagella's own reader reads of
// every motor (src/bodies/filament_forms.js, through the view's BodyScene.readMotors) the toy's own at every saved
// interval, the motion by its one rule, the bundle behind each running swimmer, the written schedule's cases there, and
// the package's words that it is invented, not a result and not the engine's.
//
// About 37 s: two small makes and a pack (Python), both validators, and one lens built in Node on the packed package;
// then a row for each of the fields with depth (the patch, the full tank, the long box, the wide tank, the gradient:
// about 5, 3, 9, 7 and 10 s), each a small make, a pack and both validators. Its reason: the packages are reached by no other test, and
// what the flagella's picture reads of them, and their books, are held only here. No engine is run and no browser is
// started.
//
//   node --test tests/demo_swimmers.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { senseAt, sideOf } from "../src/bodies/filament_forms.js";
import { SpatialLens } from "../src/lenses/spatial.js";
import { openPackage, checkPackage } from "../src/spatial/package.js";
import { stagingRefusal } from "../src/spatial/staging.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "demo-swimmers-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8", maxBuffer: 1 << 26 });
const ID = "demo-swimmers-small", RUN = "swimming";
const first = path.join(scratch, "a"), second = path.join(scratch, "b"), packed = path.join(scratch, "packed", ID);
for (const folder of [first, second]) {
  const made = python(path.join(ROOT, "tools", "make_demo_swimmers.py"), folder, "--small");
  assert.equal(made.status, 0, made.stderr);
}
const source = path.join(first, ID);
const packing = python(path.join(ROOT, "tools", "pack_replay.py"), source, packed);
assert.equal(packing.status, 0, packing.stderr || packing.stdout);
const SCENE = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
const json = (file) => JSON.parse(readFileSync(file, "utf8"));
const MANIFEST = json(path.join(source, "experiment_package.json")), VIEW = json(path.join(source, "runs", RUN, "view.json"));
const EVENTS = json(path.join(source, "runs", RUN, "events.json")).events;

/** Every file under a folder, by its path from it. */
const filesOf = (folder, at = "") => readdirSync(path.join(folder, at)).sort().flatMap((name) => (statSync(path.join(folder, at, name)).isDirectory() ? filesOf(folder, path.join(at, name)) : [path.join(at, name)]));

/** The source package's arrays as the toy wrote them, read from its own index and data file: { values, shape }. */
const INDEX = json(path.join(source, "runs", RUN, "source_arrays.json"));
const TYPED = { float64: Float64Array, uint8: Uint8Array, uint32: Uint32Array };
function raw(id) {
  const entry = INDEX.arrays[id], chunk = entry.chunks[0].source, bytes = readFileSync(path.join(source, "runs", RUN, chunk.resource));
  const Kind = TYPED[entry.dtype], copy = bytes.buffer.slice(bytes.byteOffset + chunk.byte_offset, bytes.byteOffset + chunk.byte_offset + chunk.byte_length);
  return { values: new Kind(copy), shape: entry.shape };
}
const track = (id) => VIEW.tracks.find((item) => item.track_id === id);
const valueOf = (id) => raw(track(id).segments[0].arrays.value);
const times = raw("bodies-time").values, DT = times[1] - times[0];
const swimmers = track("swimmer-pose").entity_ids, motors = track("motor-state").entity_ids;
const motorsOf = Object.fromEntries(VIEW.body_models.map((model) => [model.entity_id, model.ports.turning.map((part) => part.entity_id)]));
const motorState = valueOf("motor-state").values, swimmerState = valueOf("swimmer-state").values;
const position = raw("swimmer-position").values, orientation = raw("swimmer-orientation").values;
const phaseOf = (motor) => valueOf(`${motor}-phase`).values;
/** The motion rule's numbers, as the package states them in its physical approximation. */
const motion = Object.fromEntries(VIEW.detail.physical_approximation.find((entry) => entry.id === "motion").parameters.map((item) => [item.parameter_id, item.value]));
const rotate = (q, v) => {
  const [x, y, z, w] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
};
const headingAt = (n, b) => rotate(orientation.subarray(4 * (n * swimmers.length + b), 4 * (n * swimmers.length + b) + 4), [1, 0, 0]);

/** A lens on the packed package, drawn by the model its entries name, its motors' turning read by the view. */
let viewed = null;
async function lensOn() {
  if (viewed) return viewed;
  const lens = new SpatialLens(null, null, { resolver: folderResolver(packed), document: null, species: SCENE.species, autoplay: false });
  await lens.ready;
  for (let n = 0; n < 3000 && !lens.built && !lens.failed; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  assert.ok(lens.built, lens.failed?.words ?? "the lens did not build");
  const scene = lens.bodies.of(lens.arms[0]);
  await scene.readMotors();
  viewed = { lens, scene, model: scene.model };
  return viewed;
}

test("the tool writes one source package into a folder of its own, the same bytes on every make", () => {
  for (const folder of [first, second]) assert.deepEqual(readdirSync(folder), [ID]);
  const a = filesOf(path.join(first, ID)), b = filesOf(path.join(second, ID));
  assert.deepEqual(a, b);
  for (const name of a) assert.ok(readFileSync(path.join(first, ID, name)).equals(readFileSync(path.join(second, ID, name))), name);
  // A second make into a folder that holds it already is refused, and leaves it as it was.
  const again = python(path.join(ROOT, "tools", "make_demo_swimmers.py"), first, "--small");
  assert.equal(again.status, 2);
  assert.deepEqual(filesOf(path.join(first, ID)), a);
});

test("both validators find it sound, and the site's staging would take it: public, a licence, play, only files the whole check reads", async () => {
  const tools = python(path.join(ROOT, "tools", "check_replay_package.py"), packed, "--json");
  assert.equal(tools.status, 0, tools.stdout.slice(-2000));
  assert.equal(JSON.parse(tools.stdout).readable, true);
  const read = [];
  const whole = await checkPackage(folderResolver(packed, { log: read }));
  assert.ok(whole.readable, JSON.stringify(whole.problems.slice(0, 5)));
  assert.deepEqual(whole.notes, []);
  const manifest = json(path.join(packed, "experiment_package.json"));
  assert.equal(stagingRefusal(manifest), null);
  assert.equal(manifest.level, "play");
  assert.deepEqual([...new Set(read)].sort(), filesOf(packed).sort(), "every file of the package is read by the whole check, and no other");
  // Its document of hints is read whole, not dropped, and opens where the package says.
  const hint = await (await openPackage(folderResolver(packed))).hint();
  assert.equal(hint.status, "read");
  assert.deepEqual([hint.opening.run_id, hint.opening.centre_on, hint.opening.left], [RUN, "swimmer-0", []]);
});

test("the glucose is kept: the medium's plus what the swimmers hold is constant to rounding, each row of the exchange is what the stocks gained, and the glucose left is the saved field's", () => {
  const field = valueOf("glucose-samples"), stock = valueOf("stock"), left = valueOf("glucose-left");
  const exchange = track("uptake").segments[0].arrays, amount = raw(exchange.amount), valid = raw(exchange.validity).values;
  const grid = VIEW.fields.find((item) => item.field_id === "glucose").epochs[0].grid;
  // A µM is 0.001 amol in a µm³; the grid's spacing is in nm.
  const perCell = (grid.spacing[0] / 1000) * (grid.spacing[1] / 1000) * (grid.spacing[2] / 1000) * 1e-3;
  const [rows, width] = [field.shape[0], field.shape[1] * field.shape[2] * field.shape[3]], count = swimmers.length, slots = amount.shape[2];
  const uptakeTimes = raw("uptake-time").values, fieldTimes = raw("medium-time").values;
  const sum = (values, from, to) => {
    let total = 0, carry = 0; // Kahan's sum
    for (let k = from; k < to; k += 1) {
      const y = values[k] - carry, t = total + y;
      carry = t - total - y;
      total = t;
    }
    return total;
  };
  const start = sum(field.values, 0, width) * perCell;
  for (let k = 0; k < rows; k += 1) {
    const r = uptakeTimes.indexOf(fieldTimes[k]), inField = sum(field.values, k * width, (k + 1) * width) * perCell;
    assert.ok(r >= 0);
    const held = sum(stock.values, r * count, (r + 1) * count);
    assert.ok(Math.abs(inField + held - start) <= 1e-10 * start, `at ${fieldTimes[k]} s: ${inField} + ${held} against ${start}`);
    assert.ok(Math.abs(left.values[r] - inField) <= 1e-10 * start, `the glucose left at ${fieldTimes[k]} s`);
  }
  for (let r = 0; r < uptakeTimes.length; r += 1) {
    for (let b = 0; b < count; b += 1) {
      assert.equal(valid[r * count + b], r === 0 ? 0 : 1, "only the exchange's first row is masked");
      if (r === 0) continue;
      const moved = sum(amount.values, (r * count + b) * slots, (r * count + b + 1) * slots), gained = stock.values[r * count + b] - stock.values[(r - 1) * count + b];
      assert.ok(moved > 0 && Math.abs(moved - gained) <= 1e-12 * Math.max(1, stock.values[r * count + b]), `swimmer ${b} row ${r}: ${moved} moved, ${gained} gained`);
    }
    if (r) assert.ok(left.values[r] < left.values[r - 1], "the medium's glucose only falls");
  }
  // The depletion is plain within the run: what the swimmers took is a share of the start a reader can see on a chart.
  assert.ok(left.values.at(-1) < 0.995 * left.values[0], `${left.values.at(-1)} left of ${left.values[0]}`);
  // It starts dark and is eaten clear: every cell at the start stands in the top fifth of the run's own range (the
  // legend's ramp, from the least to the most saved), and where a swimmer fed most, a cell has lost more than half by
  // the end of the small make (4 swimmers in 6 s; in the full make of 32 swimmers in 30 s the least left is under 1 uM).
  let most = -Infinity, least = Infinity;
  for (const value of field.values) (most = Math.max(most, value)), (least = Math.min(least, value));
  let startLeast = Infinity, endLeast = Infinity;
  for (let k = 0; k < width; k += 1) (startLeast = Math.min(startLeast, field.values[k])), (endLeast = Math.min(endLeast, field.values[(rows - 1) * width + k]));
  assert.ok(startLeast >= least + 0.8 * (most - least), `the start's least ${startLeast} of a ramp from ${least} to ${most}`);
  assert.ok(endLeast <= 0.5 * startLeast, `the end's least ${endLeast} against the start's ${startLeast}`);
});

test("every motor's sense, as the flagella's own reader reads it from its saved angle, is the toy's recorded state at every saved interval; a stopped motor's angle is the same number row after row; nothing breaks a phase track", async () => {
  const { scene, model } = await lensOn();
  // The view's own read: senseRuns over each part's angle read whole (BodyScene.readMotors), with the way the model takes
  // from the entry's `leaves` and the breaks the run's events give.
  const judge = (runsOf) => {
    const wrong = [];
    for (let p = 0; p < model.count; p += 1) {
      const motor = model.turning[p].entity, k = motors.indexOf(motor), runs = runsOf(p);
      for (let n = 0; n + 1 < times.length; n += 1) {
        const state = motorState[n * motors.length + k], want = state === 0 ? 1 : state === 1 ? -1 : 0;
        for (const [time, side] of [[times[n] + DT / 2, "at"], [times[n], "at"], [times[n + 1], "before"]]) if (senseAt(runs, time, side) !== want) wrong.push(`${motor} step ${n} at ${time} ${side}: ${senseAt(runs, time, side)} for ${want}`);
      }
    }
    return wrong;
  };
  assert.deepEqual(judge((p) => scene.motors.runs[p]).slice(0, 10), []);
  // Planted: the likeliest mistake, every motor's angle written the other way round, so that every motor reads as reversed.
  assert.ok(judge((p) => ({ ...scene.motors.runs[p], sense: scene.motors.runs[p].sense.map((s) => -s) })).length > 0, "planted: the sign turned");
  let stoppedRows = 0;
  const moved = [];
  for (const [k, motor] of motors.entries()) {
    const angle = phaseOf(motor);
    for (let n = 0; n + 1 < times.length; n += 1) {
      if (motorState[n * motors.length + k] !== 2) continue;
      stoppedRows += 1;
      if (!Object.is(angle[n + 1], angle[n])) moved.push(`${motor} stopped through step ${n}, yet its angle moved from ${angle[n]} to ${angle[n + 1]}`);
    }
  }
  assert.deepEqual(moved.slice(0, 10), []);
  assert.ok(stoppedRows > 0, "a motor stands still somewhere");
  // Turning the swimming way is an increasing angle: the thread leaves along +axis (the sign is the reader's, not a literal here).
  assert.ok(model.turning.every((part, p) => model.wayOf(p) === 1));
  // No break: one segment, no mask, no event that says a phase track is not continuous.
  for (const id of motors.map((motor) => `${motor}-phase`)) {
    const one = track(id);
    assert.deepEqual([one.segments.length, Object.keys(one.segments[0].arrays)], [1, ["value"]], id);
  }
  assert.ok(EVENTS.every((event) => !(event.continuity ?? []).length), "no event breaks a track");
  const keys = EVENTS.map((event) => `${event.timing.time_s}/${event.timing.sequence}`);
  assert.equal(new Set(keys).size, keys.length);
  assert.ok(EVENTS.every((event) => event.timing.kind === "exact" && Number.isInteger(Math.round(event.timing.time_s / DT)) && Math.abs(event.timing.time_s / DT - Math.round(event.timing.time_s / DT)) < 1e-9), "every event on a saved row");
});

test("the motion follows its one rule at every saved interval, from the motors' senses as the view reads them; the bundle stands behind each running swimmer", async () => {
  const { scene, model } = await lensOn();
  const least = motion.run_speed_least_um_s * 1000, most = motion.run_speed_most_um_s * 1000;
  const partOf = new Map(model.turning.map((part, p) => [part.entity, p]));
  const wrong = [];
  for (const [b, swimmer] of swimmers.entries()) {
    const mine = motorsOf[swimmer].map((motor) => scene.motors.runs[partOf.get(motor)]), total = mine.length;
    for (let n = 0; n + 1 < times.length; n += 1) {
      const senses = mine.map((runs) => senseAt(runs, times[n] + DT / 2)), ccw = senses.filter((s) => s === 1).length, cw = senses.filter((s) => s === -1).length;
      const at = 3 * (n * swimmers.length + b), next = at + 3 * swimmers.length, step = [0, 1, 2].map((a) => position[next + a] - position[at + a]);
      const heading = headingAt(n, b), along = step[0] * heading[0] + step[1] * heading[1] + step[2] * heading[2];
      const across = Math.hypot(...step.map((d, a) => d - along * heading[a])), speed = along / DT, slack = 1e-9 * least;
      const state = swimmerState[n * swimmers.length + b];
      let ok;
      if (cw) ok = state === 1 && step.every((d) => d === 0);
      else if (ccw === total) ok = state === 0 && speed >= least - slack && speed <= most + slack;
      else if (ccw === 0) ok = state === 3 && step.every((d) => d === 0);
      else ok = state === 2 && speed >= (least * ccw) / total - slack && speed <= (most * ccw) / total + slack;
      if (!ok || across > 1e-6) wrong.push(`${swimmer} step ${n}: ${ccw} of ${total} turning the swimming way and ${cw} the other, state ${state}, ${speed} nm/s along and ${across} nm across`);
    }
  }
  assert.deepEqual(wrong.slice(0, 10), []);
  // The bundle's end by the flagella's own rule (sideOf, from the swimmer's saved places over the joining time): behind
  // every swimmer that has run through the whole window, the end at -x.
  const join = model.filament.changes.join, misplaced = [];
  let held = 0;
  for (const [b, swimmer] of swimmers.entries()) {
    for (let n = 8; n < times.length; n += 1) {
      const window = Math.ceil(join / DT) + 1;
      if (![...Array(window).keys()].every((k) => swimmerState[(n - 1 - k) * swimmers.length + b] === 0)) continue;
      const end = sideOf(scene.motors.places[b], times[n], join, headingAt(n, b), model.lean[b]);
      held += 1;
      if (end !== -1) misplaced.push(`${swimmer} at ${times[n]} s: ${end}`);
    }
  }
  assert.ok(held > 100);
  assert.deepEqual(misplaced.slice(0, 5), []);
});

test("the written schedule's cases are there, and the package says that it is invented, not a result and not the engine's", async () => {
  const count = swimmers.length, found = { one: false, some: false, all: false, stopStart: false, short: 0, long: 0 };
  for (const [b, swimmer] of swimmers.entries()) {
    const mine = motorsOf[swimmer].map((motor) => motors.indexOf(motor)), total = mine.length;
    for (let n = 0; n + 1 < times.length; n += 1) {
      const cw = mine.filter((k) => motorState[n * motors.length + k] === 1).length;
      if (total >= 2 && cw === 1) found.one = true;
      if (cw > 1 && cw < total) found.some = true;
      if (total >= 2 && cw === total) found.all = true;
    }
    for (const k of mine) {
      let spell = 0;
      for (let n = 0; n + 1 < times.length; n += 1) {
        const state = motorState[n * motors.length + k], before = n ? motorState[(n - 1) * motors.length + k] : 0;
        if (before === 2 && state === 0) found.stopStart = true;
        if (state === 1) spell += 1;
        else if (spell) {
          found[spell * DT < 0.12 ? "short" : "long"] += 1;
          spell = 0;
        }
      }
    }
    void count;
  }
  assert.deepEqual([found.one, found.some, found.all, found.stopStart, found.short > 0, found.long > 0], [true, true, true, true, true, true], JSON.stringify(found));
  // The words: invented, an illustration, not a result, not a run of the engine; no piece of the engine's namespace.
  assert.equal(MANIFEST.example.says, "Invented numbers · no run of Cells' engine");
  assert.match(MANIFEST.experiment.status, /invented numbers/i);
  assert.match(MANIFEST.experiment.status, /not a run of Cells' engine and not a result/);
  assert.match(MANIFEST.experiment.description, /not a run of Cells' engine and not a result/);
  assert.match(MANIFEST.experiment.title, /invented numbers/);
  assert.deepEqual([MANIFEST.visibility, MANIFEST.licence, MANIFEST.experiment.judgement.judged], ["public", "MIT", false]);
  const approximations = VIEW.detail.physical_approximation;
  assert.match(approximations.find((entry) => entry.applies_to === "run").says, /^Invented numbers: .*not a run of Cells' engine.*not a result/);
  for (const entry of approximations) {
    assert.match(entry.says, /^Invented/, entry.id);
    for (const piece of entry.pieces ?? []) assert.match(piece.id, /^example\./, piece.id);
    for (const item of entry.parameters ?? []) assert.match(item.source, /^Invented: /, item.parameter_id);
  }
  const ids = [...VIEW.entities.map((item) => item.type), ...EVENTS.map((event) => event.kind), ...approximations.flatMap((entry) => entry.sets?.event_kinds ?? [])];
  assert.ok(ids.every((id) => id.startsWith("example.")), ids.find((id) => !id.startsWith("example.")));
  // Drawn by the viewer's model of the organism its entries name, opened so with nobody choosing.
  const { lens } = await lensOn();
  assert.deepEqual([lens.bodies.address(), lens.bodies.opening().why], ["rod-bacterium.ecoli", null]);
});

// The fields with depth: the same tool set for another world by a maker beside it (DEMO_SWIMMERS.md, "Fields with
// depth"), each on its small make. Rows of one test, the same for each world.
const WORLDS = [
  { maker: "make_demo_patch.py", id: "demo-patch-small", fields: ["glucose", "product"] },
  { maker: "make_demo_full_tank.py", id: "demo-full-tank-small", fields: ["glucose"] },
  { maker: "make_demo_long_box.py", id: "demo-long-box-small", fields: ["glucose"] },
  { maker: "make_demo_wide_tank.py", id: "demo-wide-tank-small", fields: ["glucose"], textbook: true },
  { maker: "make_demo_gradient.py", id: "demo-gradient-small", fields: ["glucose"], textbook: true, ends: true },
];
const TYPED_ALL = { ...TYPED, float32: Float32Array };
/** A source package's arrays, read from its own index and data file. */
const arraysOf = (folder) => {
  const index = json(path.join(folder, "runs", RUN, "source_arrays.json"));
  return (id) => {
    const entry = index.arrays[id], chunk = entry.chunks[0].source, bytes = readFileSync(path.join(folder, "runs", RUN, chunk.resource));
    const Kind = TYPED_ALL[entry.dtype], copy = bytes.buffer.slice(bytes.byteOffset + chunk.byte_offset, bytes.byteOffset + chunk.byte_offset + chunk.byte_length);
    return { values: new Kind(copy), shape: entry.shape, chunk: entry.chunks[0] };
  };
};
/** Kahan's sum of values[from, to). */
const kahan = (values, from = 0, to = values.length) => {
  let total = 0, carry = 0;
  for (let k = from; k < to; k += 1) {
    const y = values[k] - carry, t = total + y;
    carry = t - total - y;
    total = t;
  }
  return total;
};

for (const world of WORLDS) {
  test(`${world.id}: sound to both validators and the staging, opens on the glucose drawn as a volume at 0 s, each field with its unit and its own range, the level each body met read from the saved field, and the books kept: what the swimmers took is what the field lost, to the 32-bit rounding of its saved values`, async () => {
    const made = path.join(scratch, world.id), folder = path.join(made, world.id), play = path.join(scratch, "packed", world.id);
    const run = python(path.join(ROOT, "tools", world.maker), made, "--small");
    assert.equal(run.status, 0, run.stderr);
    assert.deepEqual(readdirSync(made), [world.id]);
    const packing = python(path.join(ROOT, "tools", "pack_replay.py"), folder, play);
    assert.equal(packing.status, 0, packing.stderr || packing.stdout);
    const tools = python(path.join(ROOT, "tools", "check_replay_package.py"), play, "--json");
    assert.equal(tools.status, 0, tools.stdout.slice(-2000));
    const said = JSON.parse(tools.stdout);
    assert.deepEqual([said.readable, said.problems, said.notes], [true, [], []]);
    const whole = await checkPackage(folderResolver(play));
    assert.ok(whole.readable, JSON.stringify(whole.problems.slice(0, 5)));
    assert.deepEqual(whole.notes, []);
    const manifest = json(path.join(play, "experiment_package.json"));
    assert.equal(stagingRefusal(manifest), null);
    const hint = await (await openPackage(folderResolver(play))).hint();
    assert.equal(hint.status, "read");
    assert.deepEqual([hint.opening.run_id, hint.opening.time_s, hint.opening.centre_on, hint.opening.fields_drawn.map((item) => [item.field_id, item.drawn])], [RUN, 0, null, [["glucose", ["volume"]]]]);

    const view = json(path.join(folder, "runs", RUN, "view.json")), raw = arraysOf(folder);
    const trackOf = (id) => view.tracks.find((item) => item.track_id === id);
    const valuesOf = (id) => raw(trackOf(id).segments[0].arrays.value);
    const names = trackOf("swimmer-pose").entity_ids, count = names.length;
    assert.deepEqual(view.fields.map((item) => item.field_id), world.fields);
    const grid = view.fields[0].epochs[0].grid, [nx, ny, nz] = grid.shape, width = nx * ny * nz;
    assert.ok(grid.shape.every((n) => n >= 16) && grid.spacing.every((h) => h === grid.spacing[0]) && [1000, 2000].includes(grid.spacing[0]), "at least 16 cells of 1 or 2 um along every axis");
    const perCell = (grid.spacing[0] / 1000) ** 3 * 1e-3; // a uM in a cell, in amol
    const uptakeTimes = raw("uptake-time").values, fieldTimes = raw("medium-time").values, place = raw("swimmer-position").values, bodyTimes = raw("bodies-time").values;
    const cellOf = (p) => [0, 1, 2].reduce((cell, a, k) => cell + Math.min(Math.floor((p[a] - grid.low[a]) / grid.spacing[a]), grid.shape[a] - 1) * [1, nx, nx * ny][k], 0);
    // Each field: its unit and its own range in the index, the level each swimmer met read from its saved values.
    for (const id of world.fields) {
      const field = view.fields.find((item) => item.field_id === id), samples = view.tracks.find((item) => item.kind === "field" && item.field_id === id);
      assert.equal(field.quantity.unit, "uM", id);
      assert.ok(field.label, id);
      const values = raw(samples.segments[0].arrays.value);
      assert.equal(values.shape.slice(1).reduce((a, b) => a * b, 1), width);
      assert.ok(Number.isFinite(values.chunk.value_min) && values.chunk.value_max > values.chunk.value_min, `${id}: its own range`);
      const met = view.tracks.find((item) => item.kind === "quantity" && item.quantity.sampled_from?.field_id === id);
      assert.ok(met, `the level met of ${id}`);
      assert.deepEqual(met.entity_ids, names);
      const metValues = raw(met.segments[0].arrays.value).values;
      let checked = 0;
      for (const [k, t] of fieldTimes.entries()) {
        const r = uptakeTimes.indexOf(t), n = bodyTimes.indexOf(t);
        for (let b = 0; b < count; b += 1) {
          const want = values.values[k * width + cellOf(place.subarray(3 * (n * count + b), 3 * (n * count + b) + 3))];
          assert.ok(Math.abs(metValues[r * count + b] - want) <= 1e-9 * Math.max(1, Math.abs(want)), `${id} met by ${names[b]} at ${t} s`);
          checked += 1;
        }
      }
      assert.ok(checked > 0);
    }
    // Each field's books: the saved field's sum is the toy's own sum of the medium (`inMedium`) to the 32-bit rounding of
    // its values, and each row of the exchange is what the swimmers' totals (`held`) gained.
    const books = (fieldId, held, inMedium, exchangeId) => {
      const field = raw(view.tracks.find((item) => item.kind === "field" && item.field_id === fieldId).segments[0].arrays.value).values;
      for (const [k, t] of fieldTimes.entries()) {
        const r = uptakeTimes.indexOf(t), saved = kahan(field, k * width, (k + 1) * width) * perCell, toy = inMedium[r];
        assert.ok(r >= 0 && Math.abs(saved - toy) <= 1e-7 * toy + 1e-12, `${fieldId}'s saved sum at ${t} s: ${saved} against ${toy}`);
      }
      const exchange = trackOf(exchangeId).segments[0].arrays, amount = raw(exchange.amount), valid = raw(exchange.validity).values, slots = amount.shape[2];
      for (let r = 0; r < uptakeTimes.length; r += 1) {
        for (let b = 0; b < count; b += 1) {
          assert.equal(valid[r * count + b], r === 0 ? 0 : 1, "only the exchange's first row is masked");
          if (r === 0) continue;
          const moved = kahan(amount.values, (r * count + b) * slots, (r * count + b + 1) * slots), gained = held.values[r * count + b] - held.values[(r - 1) * count + b];
          assert.ok(moved >= 0 && Math.abs(moved - gained) <= 1e-12 * Math.max(1, held.values[r * count + b]), `${exchangeId}: swimmer ${b} row ${r}: ${moved} moved, ${gained} gained`);
        }
      }
    };
    // The glucose: what the medium has plus what the swimmers hold is the start, to rounding of the toy's own sums;
    // where the ends are held, less what came in through the high end and plus what went out through the low.
    const left = valuesOf("glucose-left").values, stock = valuesOf("stock");
    const held = trackOf("glucose-in") ? [valuesOf("glucose-in").values, valuesOf("glucose-out").values] : null;
    assert.equal(Boolean(held), world.ends === true, "the ends' tracks where, and only where, the ends are held");
    for (let r = 0; r < uptakeTimes.length; r += 1) {
      const passed = held ? held[1][r] - held[0][r] : 0;
      assert.ok(Math.abs(left[r] + kahan(stock.values, r * count, (r + 1) * count) + passed - left[0]) <= 1e-10 * left[0], `glucose at ${uptakeTimes[r]} s`);
    }
    if (held) assert.ok(held[0].at(-1) > 0 && held[1].at(-1) > 0, "glucose came in at the high end and went out at the low");
    books("glucose", stock, left, "uptake");
    assert.ok(kahan(stock.values, (uptakeTimes.length - 1) * count, uptakeTimes.length * count) > 0, "the swimmers take some glucose");
    if (world.fields.includes("product")) {
      // The product: what the swimmers gave is what the medium has and what broke down, and nothing at the start.
      const given = valuesOf("given"), made = valuesOf("product-made").values, broken = valuesOf("product-broken").values;
      for (let r = 0; r < uptakeTimes.length; r += 1) assert.ok(Math.abs(kahan(given.values, r * count, (r + 1) * count) - made[r] - broken[r]) <= 1e-10 * Math.max(1, made[r] + broken[r]), `product at ${uptakeTimes[r]} s`);
      books("product", given, made, "release");
      assert.deepEqual([made[0], broken[0], made.at(-1) > 0, broken.at(-1) > 0], [0, 0, true, true]);
      assert.deepEqual(trackOf("release").amount.positive, "to_field");
    }
    // The words: invented, not a result, not the engine's; every piece and kind in the example namespace.
    const words = json(path.join(folder, "experiment_package.json"));
    assert.match(words.experiment.title, /invented numbers/);
    assert.match(words.experiment.description, /not a run of Cells' engine and not a result/);
    for (const entry of view.detail.physical_approximation) {
      assert.match(entry.says, /^Invented/, entry.id);
      for (const piece of entry.pieces ?? []) assert.match(piece.id, /^example\./, piece.id);
      // Every number invented, but the one rate the wide tank and the gradient take from a textbook, said to be so.
      for (const item of entry.parameters ?? []) assert.match(item.source, item.parameter_id === "spreading_um2_s" && world.textbook ? /^A textbook figure, not invented: / : /^Invented: /, item.parameter_id);
    }
  });
}
