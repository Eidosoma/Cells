// Flagella that stop, start and reverse as the run's motors do, without a browser (docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 19): how a motor's turning is read from its unwrapped angle, the forms' numbers against
// the species' file, each thread's form and its place in the bundle at a time, the thread turned by its own recorded
// angle and nothing else, the bundle's end read from the body's places, a press on a thread in the bundle, the rigid helix
// for a file with no forms, the picture's own said as such, and what a frame costs, before and after. Each "never draw"
// of section 19.8 is held here with its fault planted.
//
// What the picture must be is worked out from the variants' own rules (tools/lib/spatial_body_packages.mjs: rodMotor,
// mediumMotor), the fixtures' (tools/make_replay_fixtures.py) and the species' file (data/species/ecoli.json): never from
// the view's own answer. The packages are written and packed here, under out/. About 10 s (the fixtures and two variants
// packed, 2 s; 32 and 256 bodies' frames counted, about 4 s): its reason is that the forms, the bundle and their rules are
// reached by no other test. No engine is run and no browser is started.
//
//   node --test tests/flagella_forms.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as T from "three";
import { bindRun } from "../src/bodies/binding.js";
import { filamentOf, newThreadState, senseAt, senseRuns, sideOf, threadState } from "../src/bodies/filament_forms.js";
import { bodyChoice } from "../src/bodies/registry.js";
import { FAST, RodBacterium, SOFT_THREAD } from "../src/bodies/rod_bacterium.js";
import { SpatialLens } from "../src/lenses/spatial.js";
import { BodyScene } from "../src/lenses/spatial_body.js";
import { ArmScene } from "../src/lenses/spatial_scene.js";
import { Outline } from "../src/lenses/spatial_outline.js";
import { entityId } from "../src/lenses/spatial_ids.js";
import { openPackage } from "../src/spatial/package.js";
import { Series } from "../src/spatial/series.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { ROD_MOTOR_STEP, mediumMotor, rodMotor, writeBodyPackages } from "../tools/lib/spatial_body_packages.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "flagella-forms-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", "moving-rod", "bodies-in-medium").status, 0);
for (const name of ["moving-rod"]) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
const made = writeBodyPackages(ROOT, fixtures, path.join(scratch, "work"), packages, ["rod-motors", "medium-motors"]);
const open = async (folder, run) => (await openPackage(folderResolver(folder))).openRun(run);
const SCENE = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
const FILE = JSON.parse(readFileSync(path.join(ROOT, "data", "species", "ecoli.json"), "utf8"));
const FLAGELLUM = FILE.cell.parts.appendages.find((item) => item.kind === "flagellum");
const ID = "rod-bacterium.ecoli", CHOICE = bodyChoice(ID, SCENE.species);
const COLOURS = { simulated: new T.Color("#246"), context: new T.Color("#888"), mark: new T.Color("#c48") };
const DT = 1 / 128, ROWS = 1 / 16;
const TURN = 2 * Math.PI;

/** A lens on a package, drawn by its model, its motors' turning read. */
async function lensOn(folder, threads = "forms") {
  const lens = new SpatialLens(null, null, { resolver: folderResolver(folder), document: null, species: SCENE.species, autoplay: false });
  await lens.ready;
  for (let n = 0; n < 1500 && !lens.built && !lens.failed; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  assert.ok(lens.built, lens.failed?.words ?? "the lens did not build");
  if (threads === "rigid") lens.setBody(`${ID};threads=rigid`);
  const scene = lens.bodies.of(lens.arms[0]);
  await scene.readMotors();
  return { lens, scene, model: scene.model, run: lens.arms[0].run };
}
/** The lens shown at a time on a side, as the page shows it after a seek. */
async function at({ lens, run }, time, side = "at") {
  await run.prepare(time, { side });
  lens.seek(time, side);
  lens.show(true);
}

test("the species' file gives a flagellum's forms, its hook, the sense it swims by, the forms a reversed thread takes and the times of a change, each with a source the file holds; the species reader refuses one without", () => {
  const filament = filamentOf(FLAGELLUM, 1);
  // Each form as the file gives it: its helix's radius (or half its width across), its pitch and its hand, in µm.
  for (const [k, form] of FLAGELLUM.forms.entries()) {
    const radius = form.radius_um ?? form.across_um / 2, hand = form.hand === "right" ? 1 : -1;
    assert.deepEqual([filament.forms[k].id, filament.forms[k].radius, filament.forms[k].pitch, filament.forms[k].hand], [form.id, radius, form.pitch_um, hand]);
    assert.equal(filament.forms[k].kappa, (hand * TURN) / form.pitch_um, "the signed wavenumber: a right-handed helix turns the right-handed way as it runs out");
  }
  // The normal form left-handed and the reversed ones right-handed, as the sources say; the sense the species swims by,
  // counter-clockwise seen from the far end; the passage, semi-coiled then curly I; the times, a model's assumption.
  assert.deepEqual(filament.forms.map((form) => [form.label, form.hand]), [["normal", -1], ["semi-coiled", 1], ["curly I", 1]]);
  assert.deepEqual([filament.swims.sense, filament.forms[filament.swims.form].label, filament.reversed.forms.map((k) => filament.forms[k].label)], [1, "normal", ["semi-coiled", "curly I"]]);
  assert.deepEqual([filament.changes.leave, filament.changes.dwell, filament.changes.join, filament.changes.basis, filament.hook.nm], [FLAGELLUM.changes.leave_s, FLAGELLUM.changes.dwell_s, FLAGELLUM.changes.join_s, "assumed", FLAGELLUM.hook.length_nm]);
  // In the run's unit (nanometres: a micrometre is 1,000 of them).
  const inNm = filamentOf(FLAGELLUM, 1e-3);
  assert.ok(Math.abs(inNm.forms[0].radius - 175) < 1e-9 && Math.abs(inNm.forms[0].pitch - 2300) < 1e-9 && Math.abs(inNm.hook.length - 50) < 1e-9, "the run's unit");
  // Every size with a source the file holds, of the permissive class (D173).
  for (const key of filament.sources) assert.equal(FILE.sources[key]?.class, "permissive", key);
  // A file that gives no forms gives none to draw: the rigid helix.
  const { forms, swims, reversed, changes, hook, ...plain } = FLAGELLUM;
  void forms, swims, reversed, changes, hook;
  assert.equal(filamentOf(plain, 1), null);
  // The species reader refuses a form with no source, a swimming form among the reversed ones, and one key without the rest.
  const check = (item) => JSON.parse(python("-c", `import json, sys; sys.path.insert(0, ${JSON.stringify(path.join(ROOT, "tools", "lib"))}); import species; print(json.dumps(species.turning_problems(json.loads(sys.argv[1]), "f", json.loads(sys.argv[2]))))`, JSON.stringify(item), JSON.stringify(FILE.sources)).stdout);
  assert.deepEqual(check(FLAGELLUM), []);
  assert.ok(check({ ...FLAGELLUM, forms: FLAGELLUM.forms.map((form, k) => (k ? form : { ...form, sources: [] })) }).length > 0, "planted: a form with no source");
  assert.ok(check({ ...FLAGELLUM, reversed: { ...FLAGELLUM.reversed, forms: ["normal"] } }).length > 0, "planted: the swimming form among the reversed");
  assert.ok(check({ ...plain, forms: FLAGELLUM.forms }).length > 0, "planted: forms without the rest");
});

test("a motor's turning is read from its unwrapped angle between saved rows: its sense seen from the thread's far end, standing still where the angle does not change, nothing across a break; never from the frames the reader composes", async () => {
  // By hand: rows a tenth of a second apart, the angle forwards 1 a row, then still, then back, then forwards again.
  const t = Float64Array.from({ length: 10 }, (_, n) => n / 10), v = Float64Array.of(0, 1, 2, 2, 2, 1, 0, -1, 0, 1);
  const series = { n: 10, t, v, ok: null, segs: Int32Array.of(0, 10) };
  const runs = senseRuns(series, 1);
  assert.deepEqual([[...runs.start], [...runs.sense]], [[0, 0.2, 0.4, 0.7], [1, 0, -1, 1]]);
  // A thread that leaves along -axis: the same angle is the other sense, seen from its own far end.
  assert.deepEqual([...senseRuns(series, -1).sense], [-1, 0, 1, -1]);
  // On a saved row, the interval it begins; on the side before, the one it ends. Between two, the interval's.
  assert.deepEqual([senseAt(runs, 0.4), senseAt(runs, 0.4, "before"), senseAt(runs, 0.45), senseAt(runs, 0.95)], [-1, 0, -1, 1]);
  // Within the rounding of numbers of their size, a motor stands still; a whole turn in a row is a turn.
  assert.deepEqual([...senseRuns({ ...series, v: Float64Array.of(1e6, 1e6 + 1e-10, 1e6, 1e6, 1e6 + TURN, 1e6 + 2 * TURN, 0, 0, 0, 0) }, 1).sense], [0, 1, -1, 0]);
  // A break: a segment's boundary, a masked row, an event that says the track is not continuous. Each interval across
  // one says nothing and begins no change.
  assert.deepEqual([...senseRuns({ ...series, segs: Int32Array.of(0, 4, 10) }, 1).start], [0, 0.2, 0.4, 0.7], "the boundary between rows 3 and 4: still on both sides, nothing new");
  assert.deepEqual([...senseRuns({ ...series, v: Float64Array.of(0, 1, 2, 2, 50, 51, 52, 53, 54, 55), segs: Int32Array.of(0, 4, 10) }, 1).sense], [1, 0, 1], "a jump across a boundary is no turning");
  assert.deepEqual([...senseRuns({ ...series, v: Float64Array.of(0, 1, 2, 2, 50, 51, 52, 53, 54, 55) }, 1, [0.4]).sense], [1, 0, 1], "nor across an event that breaks the track");
  assert.deepEqual([...senseRuns({ ...series, ok: Uint8Array.of(1, 1, 1, 1, 0, 1, 1, 1, 1, 1) }, 1).start], [0, 0.2, 0.5, 0.7], "a masked row: the intervals beside it say nothing");

  // rod-motors, each part's angle read whole as the view reads it: at every saved interval, the variant's own rule.
  const rodRun = await open(made["rod-motors"], "rates-1"), every = new Series();
  const judge = (read) => {
    const wrong = [];
    for (let k = 0; k < 5; k += 1) for (let n = 0; n < 256; n += 1) {
      const want = rodMotor(k, n);
      for (const [time, side] of [[(n + 0.5) * DT, "at"], [n * DT, "at"], [(n + 1) * DT, "before"]]) if (read(k, time, side) !== want) wrong.push(`part ${k} step ${n} at ${time} ${side}`);
    }
    return wrong;
  };
  const read = [];
  for (let k = 0; k < 5; k += 1) read.push(senseRuns(await every.read(rodRun, `part-${k}-phase`, 0), 1));
  assert.deepEqual(judge((k, time, side) => senseAt(read[k], time, side)), []);
  // Planted: the sense read from the turn of the part's frame as the reader composes it, which knows the angle only within
  // a turn. On the fixture moving-rod itself (part 4 turns one whole turn a step, part 0 three quarters), it finds part 4
  // standing still and part 0 turning back where the run records them turning forwards.
  const rod = await open(path.join(packages, "moving-rod"), "rates-1"), framed = (k, time) => {
    const turnOf = (at) => {
      const frame = rod.framesAtOnce(at, "at").orientations, ids = rod.framesAtOnce(at, "at").ids, i = ids.indexOf(`part-${k}-frame`), body = ids.indexOf("rod-frame");
      const q = new T.Quaternion(...frame.subarray(4 * body, 4 * body + 4)).invert().multiply(new T.Quaternion(...frame.subarray(4 * i, 4 * i + 4)));
      return 2 * Math.atan2(q.z, q.w);
    };
    const n = Math.floor(time / DT), d = (((turnOf((n + 1) * DT) - turnOf(n * DT)) % TURN) + 3 * Math.PI) % TURN - Math.PI;
    return Math.abs(d) < 1e-9 ? 0 : Math.sign(d);
  };
  await rod.prepare(0);
  for (let n = 0; n < 4; n += 1) await rod.prepare(n * DT);
  // The fixture's own rule: part k forwards (12 + k)/16 of a turn a step, part 1 back from step 96 to 128.
  assert.ok([0, 4].some((k) => framed(k, 0.5 * DT) !== 1), "planted: a stop or a reversal the run does not record, read from the frames");
  // Planted: a change placed half an interval early (between two saved rows), found by the judge on the saved rows.
  const early = read.map((runs) => ({ ...runs, start: runs.start.map((time) => time - DT / 2) }));
  assert.ok(judge((k, time, side) => senseAt(early[k], time, side)).length > 0, "planted: a change between two saved rows");
});

test("each thread's form follows its motor's recorded turning: never in its normal form nor in the bundle past the leaving time while its motor turns the other way, never reversed while it turns the way the species swims; standing still, it stands as it was", async () => {
  const view = await lensOn(made["rod-motors"]), { model } = view, filament = model.filament, { leave, dwell, join } = filament.changes;
  const swim = filament.swims.form, [semi, curly] = filament.reversed.forms;
  assert.ok(model.formsLive, "drawn in its forms once its motors' turning is read");
  // The judge, by the variant's rule alone: at each time, each part's last change of sense before it (rodMotor), and how
  // long it has turned since; past the change's time, the whole thread is in the settled form, and in the bundle or out.
  const lastChange = (k, n) => {
    let m = n;
    while (m > 0 && rodMotor(k, m - 1) === rodMotor(k, n)) m -= 1;
    return m;
  };
  const wrongOf = (stateAt) => {
    const wrong = [];
    for (let n = 1; n < 256; n += 3) {
      const time = (n + 0.5) * DT;
      for (let k = 0; k < 5; k += 1) {
        const sense = rodMotor(k, n), since = (n + 0.5 - lastChange(k, n)) * DT, state = stateAt(k, time), forms = new Set(state.forms);
        if (sense === -1 && since > leave + 1e-9 && (forms.has(swim) || state.join > 1e-9)) wrong.push(`part ${k} at ${time}: reversed ${since} s, yet ${[...forms]} join ${state.join}`);
        if (sense === -1 && since > leave + dwell + leave + 1e-9 && !(forms.size === 1 && forms.has(curly))) wrong.push(`part ${k} at ${time}: not curly I after the passage`);
        if (sense === 1 && since > join + 1e-9 && lastChange(k, n) > 0 && (forms.has(semi) || forms.has(curly) || state.join < 1 - 1e-9)) wrong.push(`part ${k} at ${time}: forwards ${since} s, yet ${[...forms]} join ${state.join}`);
      }
    }
    return wrong;
  };
  const scene = view.scene, own = (k, time) => threadState(scene.motors.runs[k], time, filament, model.filamentLength, newThreadState());
  assert.deepEqual(wrongOf(own), []);
  // In the page: the model's own states after each placing are the same.
  for (const time of [0.4, 0.8, 1.1, 1.9]) {
    await at(view, time);
    for (let k = 0; k < 5; k += 1) assert.deepEqual([...model.formStates[k].forms, model.formStates[k].join], [...own(k, time).forms, own(k, time).join], `part ${k} at ${time}`);
  }
  // Standing still, a thread stands as it was: part 1 still from step 64 (0.5 s) to 96, in its normal form, relaxed out
  // of the bundle over the joining time; part 3 still to step 32 at the start, in the form its first turning sense settles in.
  assert.deepEqual([own(1, 0.6).sense, own(1, 0.6).forms, own(1, 0.6).join], [0, [swim, swim, swim], 0]);
  assert.deepEqual([own(3, 0.1).sense, own(3, 0.1).forms, own(3, 0.1).join], [0, [swim, swim, swim], 0]);
  // A change part way along, with its front: part 1 turns back from step 96 (0.75 s); half the leaving time on, semi-coiled
  // from its foot to half its length, normal beyond.
  const half = own(1, 0.75 + leave / 2);
  assert.deepEqual([half.forms[0], half.forms[2], half.changing, half.toward], [semi, swim, true, semi]);
  assert.ok(Math.abs(half.fronts[0] - model.filamentLength / 2) < 1e-6 * model.filamentLength);
  // A reversal shorter than the change takes (part 4, two steps from 100): begun, never settled, and the thread is
  // turning forwards again and rejoining after it.
  const brief = own(4, 103 * DT);
  assert.ok(brief.changing && brief.forms.includes(semi) && brief.forms.includes(swim) && brief.join > 0 && brief.join < 1);
  // Planted: the form taken from the state's words (the fixture's part-state, which no longer says what rod-motors'
  // angles do): found by the same judge.
  const stateRun = view.run, words = (k, time) => {
    const word = stateRun.sample("part-state", time, "at", { entity: k }).label, state = newThreadState();
    state.forms.fill(word === "reverse" ? curly : swim);
    state.join = word === "reverse" ? 0 : 1;
    return state;
  };
  assert.ok(wrongOf(words).length > 0, "planted: the form from the state's words");
  // Planted: the leaving time doubled in the drawing.
  const slow = { ...filament, changes: { ...filament.changes, leave: 2 * leave } };
  assert.ok(wrongOf((k, time) => threadState(scene.motors.runs[k], time, slow, model.filamentLength, newThreadState())).length > 0, "planted: the leaving time doubled");
  // A pure function of the time: played forwards frame by frame, then each time sought afresh, the same states.
  const played = [];
  for (let n = 0; n < 30; n += 1) {
    await at(view, 0.7 + n / 240);
    played.push(model.formStates.map((state) => [...state.forms, ...state.fronts, state.join]));
  }
  for (let n = 29; n >= 0; n -= 1) {
    await at(view, 0.7 + n / 240);
    assert.deepEqual(model.formStates.map((state) => [...state.forms, ...state.fronts, state.join]), played[n], `the same at ${0.7 + n / 240} s, sought back`);
  }
});

test("each thread is turned by its own part's recorded angle and by nothing else: the turn drawn is the part's angle, within a turn; the bundle stands behind the body as its places say", async () => {
  const view = await lensOn(made["medium-motors"]), { model, run } = view;
  const wrongTurns = (turnOf) => {
    const wrong = [];
    for (const p of [0, 7, 13, 24, 41, 159]) {
      const part = model.turning[p], sample = run.sample(part.phase, view.lens.player.time, "at").value, way = model.wayOf(p);
      const want = Math.atan2(Math.sin(way * sample), Math.cos(way * sample)), got = turnOf(p);
      if (Math.abs(Math.atan2(Math.sin(got - want), Math.cos(got - want))) > 1e-5) wrong.push(`${part.entity}: ${got} for ${want}`);
    }
    return wrong;
  };
  const drawnTurn = (p) => model.threadForm.stateData[16 * p];
  for (const time of [0.3, 0.55, 0.9, 1.6]) {
    await at(view, time);
    assert.deepEqual(wrongTurns(drawnTurn), [], `at ${time} s`);
  }
  // Planted: part p turned by part p + 1's angle.
  assert.ok(wrongTurns((p) => model.threadForm.stateData[16 * ((p + 1) % model.count)]).length > 0, "planted: another part's angle");
  // Each body moves along its own +x at 6,000 nm/s and its parts lean back: its bundle behind it, at the -x end, wholly.
  assert.ok([...model.bodyEnd].every((end) => end === -1), [...model.bodyEnd].join(","));
  // medium-motors' rule, every body alike, each at a time past its change: all in the bundle; part 2 alone out and
  // reversed; all out and reversed; all standing still, relaxed out; all back in.
  const inBundle = (b, k) => model.formStates[model.partOf(b, k)].join * Math.abs(model.bodyEnd[b]);
  for (const [time, want] of [[0.4, [1, 1, 1, 1, 1]], [0.7, [1, 1, 0, 1, 1]], [0.95, [0, 0, 0, 0, 0]], [1.2, [0, 0, 0, 0, 0]], [1.6, [1, 1, 1, 1, 1]]]) {
    await at(view, time);
    for (const b of [0, 9, 31]) assert.deepEqual([0, 1, 2, 3, 4].map((k) => inBundle(b, k)), want, `body ${b} at ${time} s`);
    assert.deepEqual([0, 1, 2, 3, 4].map((k) => model.formStates[model.partOf(9, k)].sense), [0, 1, 2, 3, 4].map((k) => mediumMotor(9, k, time)), `body 9's senses at ${time} s`);
  }
});

test("the bundle's end by rule, from the body's places alone: behind its motion, where its mounts lean while it stands, and through no bundle where its motion turns round, never a flicker", () => {
  // A body along +x: a saved place every tenth of a second, at 1 a step, standing from 0.5 s, back from 1 s.
  const n = 16, t = Float64Array.from({ length: n }, (_, k) => k / 10), xyz = new Float64Array(3 * n);
  for (let k = 1; k < n; k += 1) xyz[3 * k] = xyz[3 * k - 3] + (k <= 5 ? 1 : k <= 10 ? 0 : -1);
  const places = { n, t, xyz, ok: null, segs: Int32Array.of(0, n) }, axis = [1, 0, 0];
  assert.equal(sideOf(places, 0.4, 0.04, axis, 0), -1, "moving towards +x: behind, the -x end");
  assert.equal(sideOf(places, 0.8, 0.04, axis, 0), 0, "standing, with mounts that lean to neither: no bundle");
  assert.equal(sideOf(places, 0.8, 0.04, axis, -1), -1, "standing: where its mounts lean");
  assert.equal(sideOf(places, 1.4, 0.04, axis, 0), 1, "moving back: the bundle at the other end");
  // Moving across its axis says nothing of its ends.
  assert.equal(sideOf(places, 0.4, 0.04, [0, 1, 0], 0), 0);
  // Through every time a thousandth of a second apart, never a jump: the motion turning round passes through naught.
  let most = 0, last = sideOf(places, 0, 0.04, axis, 0);
  for (let k = 1; k <= 1500; k += 1) {
    const now = sideOf(places, k / 1000, 0.04, axis, 0);
    most = Math.max(most, Math.abs(now - last));
    last = now;
  }
  assert.ok(most <= 0.0251, `the largest step of the bundle's end is ${most}`);
});

test("a press on a thread in the bundle answers with its own turning part, by the room its helix turns in about its own centreline; a species whose file gives no forms keeps the rigid helix and says why; the picture's own is said as the picture's own", async () => {
  const view = await lensOn(made["medium-motors"]), { model, scene, run } = view;
  await at(view, 0.3);
  const arm = view.lens.arms[0], group = arm.scene.group;
  group.updateMatrixWorld(true);
  // A point of body 9's part 1's thread in the bundle as it is drawn, 6,000 nm along it, in the world: its helix about its
  // centreline there (thread_forms.js, pointAt: the shader's own rule); a ray onto it from above. The bundle's threads share
  // its room: the one drawn nearest the press is what was pressed.
  const p = model.partOf(9, 1), data = model.threadForm.stateData;
  const foot = new T.Matrix4().fromArray(Array.from(model.bodyMatrices.subarray(16 * 9, 16 * 9 + 16))).multiply(new T.Matrix4().fromArray(Array.from(model.footLocal.subarray(16 * p, 16 * p + 16))));
  const point = model.threadForm.pointAt(p, 6000, new T.Vector3()).applyMatrix4(foot).applyMatrix4(group.matrixWorld);
  assert.ok(data[16 * p + 1] > 0.99, "it is in the bundle");
  const pick = (origin, direction) => {
    for (const hit of new T.Raycaster(origin, direction.normalize()).intersectObject(group, true)) {
      let id = null, shown = true;
      for (let node = hit.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (shown && id) return id;
    }
    return null;
  };
  const from = point.clone().add(new T.Vector3(0, 0, 0.001));
  assert.equal(pick(from, new T.Vector3(0, 0, -1)), entityId(run.id, model.turning[p].entity));
  // Planted: the room left about the part's axis at its mount, as for the rigid helix: the thread in the bundle is missed.
  const formsRaycast = model.formsRaycast;
  model.formsRaycast = function (object, caster, out) {
    return T.InstancedMesh.prototype.raycast.call(object, caster, out);
  };
  assert.notEqual(pick(from, new T.Vector3(0, 0, -1)), entityId(run.id, model.turning[p].entity), "planted: the room about the axis");
  model.formsRaycast = formsRaycast;
  // The hit stands on the ray (as one on the room about a part's axis does), so that the room gives way to a machine on
  // the same ray by the rigid threads' rule (roomGivesWay); and a thread lies on a ray only by its own helix (threadOnRay),
  // not by its room: a ray through the room a thread's radius and more off its helix does not meet it.
  const caster = new T.Raycaster(from, new T.Vector3(0, 0, -1)), hits = [];
  model.formsRaycast(model.rooms, caster, hits);
  const onRay = (hit) => caster.ray.distanceSqToPoint(hit.point) < 1e-18;
  assert.ok(hits.length === 1 && hits[0].instanceId === p && onRay(hits[0]), JSON.stringify(hits.map((hit) => [hit.instanceId, caster.ray.distanceSqToPoint(hit.point)])));
  assert.equal(model.threadOnRay(model.rooms, p, from, new T.Vector3(0, 0, -1), Infinity), true);
  const unit = new T.Vector3().setFromMatrixScale(new T.Matrix4().copy(model.rooms.matrixWorld).multiply(foot)).x;
  const aside = from.clone().add(new T.Vector3(1, 0, 0).multiplyScalar(4 * model.thread.radius * unit));
  assert.ok(model.formsMeet(model.rooms, p, new T.Ray(aside, new T.Vector3(0, 0, -1))).distance < Infinity, "the ray beside it is in its room");
  assert.equal(model.threadOnRay(model.rooms, p, aside, new T.Vector3(0, 0, -1), Infinity), false, "beside its helix, in its room, the thread is not on the ray");
  // Outlined as it is drawn: its own form, moved onto it by the outline's own shader (thread_forms.js, hullVertex), at
  // whatever level its body is drawn; never the room about its part's axis it has left.
  const outline = new Outline({ palette: {} }, new T.Group());
  outline.set(view.lens.arms, { hover: entityId(run.id, model.turning[p].entity), chosen: null, marked: null });
  const shown = outline.state().shown;
  assert.deepEqual(shown, [{ own: "thread", drawn: true }], JSON.stringify(shown));
  assert.match([...outline.hulls.values()][0].material.vertexShader, /spForm\(\);/);
  outline.dispose();
  // The picture's own said as the picture's own, and the motor's turning as the run's.
  const says = model.says(), legend = says.threads;
  assert.equal(legend, "Each thread's form, hook, bundle, blur: the picture's own.");
  assert.match(says.moved, /The run records .* the angle .* each thread is turned by its part's angle, by the amount recorded and no more\./);
  assert.ok(says.choices.some((line) => /the run records none of them/.test(line)) && says.unrecorded.some((item) => /each thread's form, the bend at its hook, the bundle/.test(item)));
  const said = (text) => /picture's own/.test(text) && !/forms? (?:is|are) (?:the run's|recorded)/.test(text);
  assert.ok(said(legend));
  assert.ok(!said("Each thread's form and the bundle follow its motor: the forms are recorded by the run."), "planted: the forms said as recorded");
  void scene;
  // A species whose file gives no forms: the rigid helix, and the words say why.
  const { forms, swims, reversed, changes, hook, ...plain } = CHOICE.params.flagellum;
  void forms, swims, reversed, changes, hook;
  const bound = bindRun(run).bodies.slice(0, 1), none = new RodBacterium({ params: { ...CHOICE.params, flagellum: plain }, bindings: bound });
  /** Whether a model draws forms its species' file does not give. */
  const formsWithout = (one) => !filamentOf(one.params.flagellum, 1) && (one.formsLive || Boolean(one.threadForm));
  assert.equal(none.threadForm, null);
  assert.match(none.says().threads, /^Threads: rigid: the species' file of E\. coli gives no forms for its flagella/);
  none.goLive();
  assert.equal(formsWithout(none), false, "never drawn in forms the file does not give");
  // Planted: the forms drawn regardless (the model handed forms all the same), found.
  none.formsLive = true;
  assert.equal(formsWithout(none), true, "planted: forms drawn regardless");
  none.formsLive = false;
  none.dispose();
});

test("what a frame of 32 and 256 bodies costs, before and after: draws and triangles of the model's own objects, every level built, with the threads rigid and in their forms; nothing made at a frame; the state sent a frame", async () => {
  const run = await open(made["medium-motors"], "swimming"), bound = bindRun(run);
  const counted = (root) => {
    let draws = 0, triangles = 0;
    root.traverse((object) => {
      for (let node = object; node; node = node.parent) if (!node.visible) return;
      const geometry = object.geometry, instances = object.isInstancedMesh ? object.count : geometry?.isInstancedBufferGeometry ? geometry.instanceCount : 1;
      if (!(object.isMesh || object.isLine || object.isPoints) || instances <= 0) return;
      const per = object.isMesh ? (geometry.index ? geometry.index.count : (geometry.attributes.position?.count ?? 0)) / 3 : 0;
      if (object.isMesh && per === 0) return;
      draws += 1;
      triangles += instances * per;
    });
    return { draws, triangles };
  };
  const frameOf = (n, near, threads) => {
    const bindings = Array.from({ length: n }, (_, b) => {
      const from = bound.bodies[b % 32], tag = `-${Math.floor(b / 32)}`;
      return { ...from, body: { ...from.body, entity: from.body.entity + tag }, turning: from.turning.map((part) => ({ ...part, entity: part.entity + tag })), entities: from.entities.map((entity) => entity + tag) };
    });
    const model = new RodBacterium({ params: CHOICE.params, bindings, threads });
    if (threads === "forms") model.goLive();
    model.setLevel(2);
    model.bodyShown.fill(1);
    model.partShown.fill(1);
    for (let b = 0; b < n; b += 1) model.bodyAt.set([(b % 16) * 3, Math.floor(b / 16) * 3, 0], 3 * b);
    model.wantedLevel.fill(0);
    if (near !== null) (model.wantedLevel[near] = 2), (model.bodyPixels[near] = 1);
    model.assignLevels(2);
    model.apply(0.001);
    return { ...counted(model.root), model };
  };
  const rows = [];
  for (const n of [32, 256]) for (const near of [null, 9]) {
    const rigid = frameOf(n, near, "rigid"), shaped = frameOf(n, near, "forms");
    rows.push(`${n} ${near === null ? "far" : "near"}: rigid ${rigid.draws} draws ${rigid.triangles} triangles; forms ${shaped.draws} draws ${shaped.triangles} triangles`);
    // The same draws: the forms' line and tube in place of the rigid ones, one each whatever the bodies.
    assert.equal(shaped.draws, rigid.draws, rows.at(-1));
    for (const one of [rigid, shaped]) one.model.dispose();
  }
  console.log(`# a frame of the models' own objects: ${rows.join("; ")}`);
  // Nothing made at a frame, in their forms: 30 frames placed, the same arrays and textures, the state sent each frame.
  const view = await lensOn(made["medium-motors"]), { model } = view;
  await at(view, 0.25);
  const held = () => [model.bodyMatrices, model.partMatrices, model.threads.data, model.threadForm.stateData, model.threadForm.states, model.threadForm.spines, model.scratch, ...model.formStates];
  const before = held();
  let version = model.threadForm.states.version;
  for (let k = 1; k <= 30; k += 1) await at(view, 0.25 + k / 240);
  assert.ok(held().every((item, k) => item === before[k]), "the same arrays and textures");
  assert.ok(model.threadForm.states.version >= version + 30, "the state sent at each frame");
  version = model.threadForm.spines.version;
  for (let k = 1; k <= 5; k += 1) await at(view, 0.5 + k / 240);
  assert.equal(model.threadForm.spines.version, version, "the centrelines, written once, are not sent again");
  console.log(`# in their forms a frame sends ${model.threadForm.stateData.byteLength} bytes of state for ${model.count} threads; the centrelines, once, ${model.threadForm.spineData.byteLength} bytes`);
});

test("a thread in its forms that turns too fast to be followed is drawn as the room its helix turns in about its own centreline, in place of the view's swept form about its part's axis, and the room is spared, as the swept form is, for a body none of whose turns can be seen", async () => {
  const view = await lensOn(made["medium-motors"]), { lens, model } = view, scene = lens.arms[0].scene;
  await at(view, 0.4);
  // Every part's frame held at the sharpness 0 (its thread wholly what it sweeps), as the browser check holds it.
  lens.sharpen = function (arm) {
    for (const [id, found] of arm.run.frames) if (found.frame.phase_attachment) arm.scene.setSharpness(id, 0);
  };
  lens.show(true);
  const viewSwept = () => scene.body.swept.filter((one) => one?.mesh.visible).length;
  assert.deepEqual([model.sheaths.count, model.sheaths.visible, viewSwept(), Math.max(...model.partShare)], [model.count, true, 0, 0], "every thread's room drawn, none of the view's swept forms");
  // Each room in its thread's row: its foot's frame, as the thread's own.
  const rows = model.sheathRows.data, foot = new Float64Array(16), p = model.sheathPart.array[7], b = model.partBody[p];
  for (let c = 0; c < 4; c += 1) for (let r = 0; r < 4; r += 1) foot[4 * c + r] = [0, 1, 2, 3].reduce((sum, k) => sum + model.bodyMatrices[16 * b + 4 * k + r] * model.footLocal[16 * p + 4 * c + k], 0);
  assert.ok([...foot].every((value, n) => Math.abs(value - rows[16 * 7 + n]) <= 1e-6 * Math.max(1, Math.abs(value))), "a room stands in its thread's foot's frame");
  // Too fast to follow, the thread itself stays drawn softly at its angle at that instant (VIEWER_AND_PACKAGER.md, section
  // 19.11, 19.13): its opacity never below the model's least (`fast.thread`) of its own, its shell's the rest of the sharpness; from followed to too fast,
  // nothing jumps (each by at most the step of sharpness taken). Planted: the thread let fade to nothing (a still at true
  // speed then shows the shells alone, no cell with its bundle behind it).
  const drawnAt = (sharp) => {
    model.partShare.fill(sharp);
    model.painted();
    return { thread: model.shares.array[7], shell: 1 - sharp };
  };
  const steps = Array.from({ length: 41 }, (_, k) => drawnAt(1 - k / 40));
  const soft = (list) => list.at(-1).thread >= model.fast.thread && model.fast.thread > 0 && list.every((one, k) => k === 0 || (Math.abs(one.thread - list[k - 1].thread) <= 1 / 40 + 1e-6 && Math.abs(one.shell - list[k - 1].shell) <= 1 / 40 + 1e-6));
  assert.ok(soft(steps), JSON.stringify(steps.filter((_, k) => k % 10 === 0)));
  const painted = model.painted;
  model.painted = function () {
    painted.call(this);
    for (let p = 0; p < this.count; p += 1) this.shares.array[p] = this.partShare[p];
  };
  assert.equal(soft(Array.from({ length: 41 }, (_, k) => drawnAt(1 - k / 40))), false, "planted: the thread let fade to nothing at true speed");
  model.painted = painted;
  // The strength drawn is a whisper (section 19.13, FAST.held): the thread at a tenth of its own opacity at least, its
  // shell 0.06 where the line of sight grazes it; the strength of before (0.4 and 0.18) and a lighter one are kept for a
  // picture beside it, and setting one writes the shell's material and every thread's least share at once.
  assert.deepEqual([FAST.held, model.fast, model.sheathMaterial.userData.base], ["whisper", { thread: 0.1, shell: 0.06 }, 0.06]);
  model.setFast("before");
  assert.deepEqual([model.fast, model.sheathMaterial.userData.base, Math.fround(drawnAt(0).thread)], [{ thread: 0.4, shell: 0.18 }, 0.18, Math.fround(0.4)]);
  model.setFast(FAST.held);
  // A thread lit in the outline's ink (chosen, under the pointer or marked, where thinner on the screen than the outline's
  // band) is drawn no fainter than SOFT_THREAD at true speed, however faint the others, so that a chosen thread is found
  // as before. Planted: the lit mark lost (the chosen thread as faint as the others), found.
  model.litPart[7] = 1;
  const litDrawn = () => ({ lit: drawnAt(0).thread, other: model.shares.array[8] });
  const found = litDrawn(), holds = (one) => one.lit >= SOFT_THREAD && Math.abs(one.other - model.fast.thread) < 1e-6;
  assert.ok(holds(found), JSON.stringify({ found, fast: model.fast }));
  const marks = model.litPart;
  model.litPart = new Uint8Array(model.count);
  assert.equal(holds(litDrawn()), false, "planted: the lit mark lost, found");
  model.litPart = marks;
  model.litPart[7] = 0;
  model.partShare.fill(0);
  model.painted();
  // Far off, as far as makes every body's room under a pixel: no angle read, nothing swept, every thread drawn as itself.
  const camera = new T.PerspectiveCamera(45, 1440 / 900, 1e-4, 1e9);
  camera.position.set(0, 0, 1e6);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
  scene.setView({ camera, height: 900 });
  lens.show(true);
  assert.deepEqual([model.sheaths.count, Math.min(...model.partShare)], [0, 1], "spared far off");
  delete lens.sharpen;
});

test("the threads rigid, the way back: by the model's word of the address, every thread the one helix of before, turned by its part's recorded angle", async () => {
  const view = await lensOn(made["rod-motors"], "rigid"), { model, lens } = view;
  assert.deepEqual([model.threadForm, model.formsLive, lens.bodies.address(), lens.bodies.threadsOf().mode], [null, false, `${ID};threads=rigid`, "rigid"]);
  // As before: each thread's frame its part's own, turned by its recorded angle (rodMotor's 32nd of a turn a step).
  await at(view, 10 * DT);
  const thread = model.threadMatrix(1), side = new T.Vector3(1, 0, 0).transformDirection(thread), foot = new T.Matrix4().fromArray(Array.from(model.bodyMatrices.subarray(0, 16))).multiply(new T.Matrix4().fromArray(Array.from(model.footLocal.subarray(16, 32))));
  const x = new T.Vector3(1, 0, 0).transformDirection(foot), z = new T.Vector3(0, 0, 1).transformDirection(foot), turn = Math.atan2(-side.dot(z), side.dot(x));
  let want = 0;
  for (let n = 0; n < 10; n += 1) want += rodMotor(1, n) * ROD_MOTOR_STEP;
  assert.ok(Math.abs(Math.atan2(Math.sin(turn - want), Math.cos(turn - want))) < 1e-6, `${turn} for ${want}`);
  // And back: the standard picture by the card's choice, the address's word gone.
  lens.setThreads("forms");
  assert.deepEqual([lens.bodies.address(), lens.bodies.threadsOf().mode], [ID, "forms"]);
  void ArmScene, BodyScene, COLOURS, ROWS;
});
