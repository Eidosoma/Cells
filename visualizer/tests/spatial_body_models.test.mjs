// Bodies drawn by the models their package names, and a population turned by its poses, without a browser
// (docs/spatial_replay_v2/BODY_MODELS.md; VIEWER_AND_PACKAGER.md, section 17): the binding read from each `body_models`
// entry and never guessed where one is given, every body of a run drawn by one drawing of each kind of part, a press
// answered with the entity a port binds or with the picture's own, and a population's shape placed by a pose track;
// a package opened by its model where it names an organism this viewer holds, each body at its own level of detail,
// every display a place takes with its never-draws, and a member placed by its pose track alone.
//
// What the picture must be is worked out here from each fixture's own rule (tools/make_replay_fixtures.py,
// bodies-in-medium and moving-rod) and each variant's (tools/lib/spatial_body_packages.mjs): never from the view's own
// answer. The packages are written and packed here, under out/. No engine is run and no browser is started. About 9
// seconds (8.7 s by the test runner's own report, 9 December 2026, beside other jobs): it packs three fixtures and ten
// variants of them (the packager's validators each time), builds the whole cell for 32 bodies three times and for 32
// and 256 bodies once each, opens six lenses and plays 32 bodies with five turning parts each for 30 frames in one; it
// compiles and runs no world. Its reason: the binding read from the entries, the opening, the many bodies' drawing and
// its levels, the displays, a press on the picture's own and a population turned by its poses are reached by no other
// test.
//
//   node --test tests/spatial_body_models.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as T from "three";
import { bindByConvention, bindRun, placeOf } from "../src/bodies/binding.js";
import { bodyChoice, modelOfKind } from "../src/bodies/registry.js";
import { RodBacterium, WHOLE_SLOTS } from "../src/bodies/rod_bacterium.js";
import { MOST_BEADS } from "../src/bodies/body_model.js";
import { SpatialLens } from "../src/lenses/spatial.js";
import { BodyScene, GUESSED, parseOwnId } from "../src/lenses/spatial_body.js";
import { StoodFor, undrawnCrowd } from "../src/lenses/spatial_kinds.js";
import { ArmScene } from "../src/lenses/spatial_scene.js";
import { Outline } from "../src/lenses/spatial_outline.js";
import { STRIDE } from "../src/lenses/spatial_population.js";
import { entityId } from "../src/lenses/spatial_ids.js";
import { openPackage } from "../src/spatial/package.js";
import { readPlaces } from "../src/spatial/places.js";
import { sourceOf } from "../src/lenses/spatial_path.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { BODY_FIXTURES, posedTurn, writeBodyPackages } from "../tools/lib/spatial_body_packages.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-body-models-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...BODY_FIXTURES).status, 0);
for (const name of BODY_FIXTURES) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
writeBodyPackages(ROOT, fixtures, path.join(scratch, "work"), packages);
const open = async (name, run) => (await openPackage(folderResolver(path.join(packages, name)))).openRun(run);
const SCENE = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
const ID = "rod-bacterium.ecoli", CHOICE = bodyChoice(ID, SCENE.species);
const COLOURS = { simulated: new T.Color("#246"), context: new T.Color("#888"), mark: new T.Color("#c48") };
const near = (found, wanted, bound = 1e-9) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify([...found])} is not ${JSON.stringify(wanted)}`);
async function built(lens) {
  await lens.ready;
  for (let n = 0; n < 1500 && !lens.built && !lens.failed; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  assert.ok(lens.built, lens.failed?.words ?? "the lens did not build");
  return lens;
}

// The moving rod's mounts, from the fixture's words (part 0 at the rear end along -x; the others on its side, each
// axis leaning an eighth turn back from the way out): its place, and the turn of +z onto its axis. bodies-in-medium's
// bodies stand on the same mounts.
const S = Math.SQRT1_2;
function mountOf(k) {
  if (k === 0) return { position: [-1250, 0, 0], orientation: [0, -S, 0, S] };
  const [along, around] = [[-500, 0], [-250, (2 * Math.PI) / 3], [250, (4 * Math.PI) / 3], [500, Math.PI]][k - 1];
  const normal = [0, Math.cos(around), Math.sin(around)], axis = new T.Vector3(-Math.sin(Math.PI / 4), normal[1] * Math.cos(Math.PI / 4), normal[2] * Math.cos(Math.PI / 4));
  return { position: [along, 500 * normal[1], 500 * normal[2]], orientation: new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 0, 1), axis).toArray() };
}
// bodies-in-medium, by hand: body b in row b mod 8 and layer floor(b / 8), from x = -12,000 nm at 6,000 nm/s, y =
// (row - 3.5) 2,000 and z = (layer - 1.5) 2,000, rolling about its own x by pi t.
const bodyAt = (b, t) => ({ position: [-12000 + 6000 * t, ((b % 8) - 3.5) * 2000, (Math.floor(b / 8) - 1.5) * 2000], turn: new T.Quaternion().setFromAxisAngle(new T.Vector3(1, 0, 0), Math.PI * t) });

/** Whether bindings read the rod-contrary variant's entry as written: what the convention would each time have guessed otherwise. */
const readsEntry = (bound, run) => {
  const body = bound.bodies?.[0];
  return Boolean(body) && body.declared && !body.guessed && body.body.capsule?.representation_id === "rod-envelope" && body.body.standsFor === "outer_surface" && body.turning.length === 4 && body.turning.every((part) => part.leaves === -1 && part.state === "part-state") && placeOf(body, run.tracks.get("rod-path")) === null && placeOf(body, run.tracks.get("rod-level")) === "body";
};

test("the binding reads each body_models entry, where a run lists any, in place of every guess of the convention; the convention binds only a run that lists none, and says so", async () => {
  const run = await open("rod-contrary", "rates-1");
  const bound = bindRun(run), by = bindByConvention(run);
  assert.ok(readsEntry(bound, run), JSON.stringify(bound.bodies?.[0], (key, value) => (value instanceof Map ? [...value] : value)));
  // What the convention would have guessed, each a field the entry answers otherwise.
  assert.deepEqual([by.guessed, by.body.capsule.representation_id, by.turning.length, by.turning[0].state, by.turning[0].leaves, placeOf(by, run.tracks.get("rod-path"))], [true, "rod-shape", 5, "part-mode", null, "body"]);
  // A planted fault: the entries dropped, as a binding that went back to guessing would drop them. The reading fails.
  const guessing = bindRun(Object.assign(Object.create(Object.getPrototypeOf(run)), run, { bodyModels: () => [] }));
  assert.ok(!readsEntry(guessing, run), "a binding that guesses where an entry is given is caught");
  // Drawn: each of the four bound threads leaves along -axis; the cell membrane lies inside the declared envelope by
  // the envelope the species' file measures (the outer membrane's middle, 27.345 nm out); no size bound is asked of a
  // run that names no organism but this viewer's own, and the rod fits.
  assert.equal(RodBacterium.misfit(bound.bodies[0], CHOICE.params), null);
  const model = new RodBacterium({ params: CHOICE.params, bindings: bound.bodies });
  model.out.forEach((out) => near(out.toArray(), [0, 0, -1], 1e-12));
  near([model.forms[0].shape.inside_um * 1000, model.forms[0].shape.across_um * 1000, model.forms[0].shape.length_um * 1000], [27.345, 1060 - 2 * 27.345, 2560 - 2 * 27.345], 1e-6);
  assert.match(model.says().sizes[0][1], /^2,560 nm long and 1,060 nm across: the run's own capsule, its outer surface, as the run's entries say: the cell membrane is drawn 27\.3 nm inside it/);
  model.dispose();
  // A run that lists no entries is bound by the convention, and is marked a guess, which the page then says.
  const plain = bindRun(await open("moving-rod", "rates-1"));
  assert.deepEqual([plain.declared, plain.bodies[0].declared, plain.bodies[0].id], [true, true, "rod-0-model"]);
  const shaft = bindRun(await open("bodies-in-medium", "swimming"));
  assert.deepEqual([shaft.bodies.length, shaft.bodies.every((one) => one.declared), shaft.bodies.reduce((n, one) => n + one.turning.length, 0)], [32, true, 160]);
  assert.ok(GUESSED.startsWith("The run names no model of its body: the viewer bound it by its own convention, a guess"));
  // The registry maps the contract's kind to the viewer's model, whose id the address keeps.
  assert.deepEqual([modelOfKind("rod_bacterium"), modelOfKind("no_such_kind"), RodBacterium.id], [RodBacterium, null, "rod-bacterium"]);
});

test("what a viewer holds and a validator does not: a foot not on the declared shape, an organism with no file, a foot the model places; each said in words, and the declared shapes drawn", async () => {
  const lensOf = async (name) => built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, name)), document: null, species: SCENE.species, autoplay: false }));
  // A foot on its mount, 100 nm off the shape its entry names: listed, not offered, with why; the declared shapes drawn.
  const off = await lensOf("rod-off-foot");
  const [offer] = off.bodies.choices();
  assert.deepEqual([offer.id, offer.offered], [ID, false]);
  assert.match(offer.why, /^At the full rates: the mount of its part “part-2” stands 100 nm off the shape its entry names, where the entry says the part stands on its mount/);
  off.setBody(ID);
  assert.deepEqual([off.bodies.id, off.arms[0].scene.body], [null, null]);
  off.dispose();
  // The same mount with its foot the model's to place: the entry fits (the convention would refuse a stated mount off the
  // rod), and the foot stands on the rod's surface, 100 nm from the declared mount.
  const placed = await lensOf("rod-placed");
  placed.setBody(ID);
  const model = placed.arms[0].scene.body.model;
  assert.deepEqual([placed.bodies.id, placed.bodies.refusal, [...model.moved]], [ID, null, [0, 0, 1, 0, 0]]);
  near([model.footMoved(2)], [100], 1e-9);
  assert.match(RodBacterium.misfit(bindByConvention(placed.arms[0].run), CHOICE.params), /stands 100 nm off the rod's surface/);
  assert.match(placed.describe("spatial:rates-1:part-2").sections[0].items.find((item) => item.label === "Where its foot stands").lines[0], /^The run's entry says this part's foot is the model's to place/);
  placed.dispose();
  // An organism named: offered with that organism's file only, and no bound of the viewer's own on its size.
  const named = await lensOf("rod-taxon");
  assert.deepEqual(named.bodies.choices().map((item) => [item.id, item.offered]), [[ID, true]]);
  named.dispose();
  const unheld = await lensOf("rod-taxon-none");
  assert.deepEqual(unheld.bodies.choices(), [{ id: "taxon:562", label: "the organism the run names (taxon 562)", offered: false, why: "this viewer holds no file for the organism of the taxon 562, so the run's own recorded shapes are drawn" }]);
  unheld.dispose();
  // Many bodies, one of them with a foot off its rod: the 31 others are drawn by their models, body 4 by its declared
  // shape, and the card says which and why.
  const mixed = await lensOf("medium-mixed");
  mixed.setBody(ID);
  const scene = mixed.arms[0].scene;
  assert.deepEqual([scene.body.model.bodies, scene.body.binds("body-3"), scene.body.binds("body-4")], [31, false, true]);
  assert.ok(!(scene.kinds[scene.shapeIndex.get("body-3-shape")] instanceof StoodFor) && scene.kinds[scene.shapeIndex.get("body-4-shape")] instanceof StoodFor);
  assert.match(mixed.bodies.refusal, /^One body is drawn with its own recorded shapes, not the model: Body 4: the mount of its part “body-3-part-1” stands 100 nm off the shape its entry names/);
  mixed.dispose();
});

test("32 bodies with five turning parts each, drawn by their models: one drawing for each kind of part, each body and part an instance where its reader puts it; a press by instance", async () => {
  const run = await open("bodies-in-medium", "swimming"), bound = bindRun(run), scale = 0.001, t = 0.25;
  const body = new BodyScene(run, CHOICE, bound.bodies), scene = new ArmScene(run, { scale, colours: COLOURS, body }), model = body.model;
  // Each body's declared capsule stands for nothing drawn: 32 of the run's 32 shapes.
  assert.deepEqual([model.bodies, model.count, scene.modelled.filter(Boolean).length, scene.shapes.length], [32, 160, 32, 32]);
  await run.prepare(t);
  scene.place(t, "at", [0, 0, 0]);
  // One drawing of each kind of part, however many bodies: what a level draws is as many objects for 32 bodies as for one.
  const drawnOf = (of) => {
    let count = 0;
    of.root.traverse((object) => (object.isMesh || object.isLine || object.isPoints) && (count += 1));
    return count;
  };
  const drawn = () => drawnOf(model);
  // (A whole cell is drawn for each of at most WHOLE_SLOTS bodies near the camera, each slot a drawing of its own.)
  const one = new RodBacterium({ params: CHOICE.params, bindings: bound.bodies.slice(0, 1) });
  for (const level of [0, 1, 2]) {
    model.setLevel(level);
    one.setLevel(level);
    assert.equal(drawn(), drawnOf(one) + (WHOLE_SLOTS - 1) * one.forms[0].wholeSets[0].length, `at the level ${model.levelId}, 32 bodies are drawn with as many objects as one, and a whole cell for each of ${WHOLE_SLOTS} slots`);
  }
  assert.ok(drawn() <= 16 + (WHOLE_SLOTS - 1) * one.forms[0].wholeSets[0].length, `${drawn()} objects in all`);
  one.dispose();
  model.setLevel(0); // far: what a press meets is the envelope and a thread's room
  scene.place(t, "at", [0, 0, 0]);
  // Each body where its recorded pose puts it, and each thread on its mount, turned by its part's recorded angle.
  for (const [b, k] of [[0, 0], [5, 3], [31, 4]]) {
    const { position, turn } = bodyAt(b, t), mount = mountOf(k), p = model.partOf(b, k);
    near(new T.Vector3().setFromMatrixPosition(model.bodyMatrix(b)).toArray(), position.map((value) => value * scale), 1e-9);
    const thread = model.threadMatrix(p), foot = new T.Vector3(...mount.position).applyQuaternion(turn).add(new T.Vector3(...position)).multiplyScalar(scale);
    near(new T.Vector3().setFromMatrixPosition(thread).toArray(), foot.toArray(), 1e-9);
    // Its +y the way out: +axis of its part, (0, 0, 1) in the mount, which the part's own turn leaves where it is.
    const out = new T.Vector3(0, 1, 0).transformDirection(thread), wanted = new T.Vector3(0, 0, 1).applyQuaternion(new T.Quaternion(...mount.orientation)).applyQuaternion(turn);
    near(out.toArray(), wanted.toArray(), 1e-9);
    // Its turn about that axis is the recorded phase, 4 + k turns a second for 0.25 s: its +x, the mount's +x at no
    // turn, turned that far about the mount's +z.
    const side = new T.Vector3(1, 0, 0).transformDirection(thread), phase = 2 * Math.PI * (4 + k) * t;
    const inPicture = new T.Vector3(1, 0, 0).applyAxisAngle(new T.Vector3(0, 0, 1), phase).applyQuaternion(new T.Quaternion(...mount.orientation)).applyQuaternion(turn);
    near(side.toArray(), inPicture.toArray(), 1e-9);
  }
  // A press, by instance: a ray along the bodies' way of moving, at body 9's middle (no other body stands in its row and
  // layer), meets its envelope and chooses body 9; a ray across part 3 of body 20, 3,000 nm out along its thread, meets
  // the room it turns in and chooses that part.
  scene.group.updateMatrixWorld(true);
  const pick = (origin, direction) => {
    for (const hit of new T.Raycaster(origin, direction.normalize()).intersectObject(scene.group, true)) {
      let id = null, shown = true;
      for (let node = hit.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (shown && id) return id;
    }
    return null;
  };
  const middle = new T.Vector3().setFromMatrixPosition(model.bodyMatrix(9));
  assert.equal(pick(middle.clone().add(new T.Vector3(5, 0, 0)), new T.Vector3(-1, 0, 0)), "spatial:swimming:body-9");
  const thread = model.threadMatrix(model.partOf(20, 3)), along = new T.Vector3(0, 3000, 0).applyMatrix4(thread), axis = new T.Vector3(0, 1, 0).transformDirection(thread), across = new T.Vector3().crossVectors(axis, new T.Vector3(1, 0, 0)).normalize();
  assert.equal(pick(along.clone().addScaledVector(across, 3 * 215 * scale), across.clone().negate()), "spatial:swimming:body-20-part-3");
  // Pressed again after the bodies moved 9,000 nm: what a press meets is tested where its instances are now. A ray down
  // the world's -z onto body 31 (the top layer) there passes far from where every body stood at 0.25 s.
  await run.prepare(1.75);
  scene.place(1.75, "at", [0, 0, 0]);
  scene.group.updateMatrixWorld(true);
  const moved = new T.Vector3().setFromMatrixPosition(model.bodyMatrix(31));
  near(moved.toArray(), bodyAt(31, 1.75).position.map((value) => value * scale), 1e-9);
  assert.match(pick(moved.clone().add(new T.Vector3(0, 0, 5)), new T.Vector3(0, 0, -1)) ?? "", /^spatial:swimming:body-31(-part-\d)?$/);
  // Nothing made at a frame: the arrays and the matrices placed into are those the model was made with.
  const held = () => [model.bodyMatrices, model.partMatrices, model.threads.data, model.forms[0].placings.data, model.rooms.instanceMatrix.array, model.tints.array, model.shares.array, model.scratch];
  const before = held(), objects = drawn();
  for (let n = 1; n <= 30; n += 1) {
    await run.prepare(t + n / 240);
    scene.place(t + n / 240, "at", [0, 0, 0]);
  }
  assert.ok(held().every((item, k) => item === before[k]) && drawn() === objects);
  scene.dispose();
  body.dispose();
});

test("a press on a part of the picture that no port binds says that it is the picture's own, and opens no card of the run; 32 bodies played with their models cost the reader one pose a body and at most two readings a part", async () => {
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "bodies-in-medium")), document: null, species: SCENE.species, autoplay: false }));
  // Opened as every package opens: the run's own shapes; "Drawn as" offers the model the run names.
  assert.deepEqual([lens.bodies.id, lens.bodies.choices().map((item) => [item.id, item.offered])], [null, [[ID, true]]]);
  lens.setBody(ID);
  const scene = lens.arms[0].scene, model = scene.body.model;
  assert.deepEqual([lens.bodies.id, lens.follow, model.bodies], [ID, null, 32], "many bodies: none is kept in the middle for the visitor");
  await lens.arms[0].run.prepare(0.25);
  lens.seek(0.25);
  lens.show(true);
  model.setLevel(1);
  lens.show(true);
  // A hair of body 2, pressed across its middle, along the way round the cell (a line that passes the envelope by): the
  // picture's own, never the body.
  const form = model.forms[0], hairs = form.hairs, n = 17, cell = model.cellMatrix(2);
  const tip = new T.Vector3(hairs[7 * n + 3], hairs[7 * n + 4], hairs[7 * n + 5]).applyMatrix4(cell), base = new T.Vector3(hairs[7 * n], hairs[7 * n + 1], hairs[7 * n + 2]).applyMatrix4(cell);
  scene.group.updateMatrixWorld(true);
  const mid = tip.clone().add(base).multiplyScalar(0.5), long = new T.Vector3(1, 0, 0).transformDirection(cell), round = tip.clone().sub(base).normalize().cross(long).normalize(), world = scene.group.matrixWorld;
  const from = mid.clone().addScaledVector(round, 10 * hairs[7 * n + 6] * new T.Vector3().setFromMatrixScale(cell).x);
  const pressed = () => {
    for (const hit of new T.Raycaster(from.clone().applyMatrix4(world), round.clone().negate().transformDirection(world)).intersectObject(scene.group, true)) {
      let id = null, shown = true;
      for (let node = hit.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (shown && id) return id;
    }
    return null;
  };
  const saysOwn = () => {
    const id = pressed(), named = parseOwnId(id), panel = lens.bodies.pictured(id)?.describe();
    return named?.what === "hairs" && named.entity === "body-2" && !id.startsWith("spatial:") && /^The picture's own: the viewer's model of E\. coli draws \d+ hairs on each cell/.test(panel?.sections[0].items[0].lines[0] ?? "") && panel.facts.some(([label, words]) => label === "Bound by" && /^No port of the run/.test(words));
  };
  assert.ok(saysOwn(), pressed());
  // Planted: the hairs answering with their body's id, a card of the run. The reading fails, and holds again.
  const own = model.own;
  model.own = (what, entity) => entityId(lens.arms[0].run.id, entity);
  assert.ok(!saysOwn(), "a part of the picture that no port binds, opening a card of the run, is caught");
  model.own = own;
  assert.ok(saysOwn());
  // Played: what one drawn frame asks of the reader, counted.
  model.setLevel(0);
  const run = lens.arms[0].run, counts = new Map();
  for (const name of ["pose", "frame", "sample", "entitiesAt"]) {
    const real = run[name];
    run[name] = function (...args) {
      counts.set(name, (counts.get(name) ?? 0) + 1);
      return real.apply(this, args);
    };
  }
  lens.player.playing = true;
  const seen = [];
  for (let k = 1; k <= 30; k += 1) {
    lens.player.time = 0.25 + k / 60;
    await run.prepare(lens.player.time);
    counts.clear();
    lens.show();
    seen.push(Object.fromEntries(counts));
  }
  lens.player.playing = false;
  const most = (name) => Math.max(...seen.map((one) => one[name] ?? 0));
  // Each body's pose once, each part's angle at most twice, and each row the picture shows read once for every entity
  // at once (the parts' state among them), however many bodies.
  assert.ok(most("pose") <= 32 && most("sample") <= 2 * 160 && most("entitiesAt") <= 8, JSON.stringify(seen.slice(0, 3)));
  lens.dispose();
});

test("a population's shape placed by a pose track: each member turned by its recorded pose in the one draw, a turn whose w is below naught kept as written, and its outline's hull from the same row", async () => {
  const run = await open("populations-posed", "bodies-a"), boxes = run.shapes.get("body-boxes");
  assert.equal(undrawnCrowd(boxes), null, "drawn, no longer named and refused");
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS }), t = 0.25, n = 2; // saved sample 2 of epoch p0
  await run.prepare(t);
  scene.place(t, "at", [0, 0, 0]);
  const drawing = scene.crowds.find((item) => item.shape.representation_id === "body-boxes"), table = run.population("bodies", t, "at");
  assert.equal(STRIDE, 11);
  const rows = [];
  for (const set of drawing.sets) for (let m = 0; m < set.count; m += 1) rows.push({ number: set.numbers[m], row: Array.from(set.array.subarray(STRIDE * m, STRIDE * m + STRIDE)) });
  const places = run.entitiesAt("places", t, "at");
  assert.ok(rows.length >= 4);
  let below = 0;
  for (const { number, row } of rows) {
    const k = [...table.numbers].indexOf(number), turn = posedTurn(k, n);
    // Its place, the fixture's own; its turn, as written (the world's frame adds none), all four numbers and their sign.
    near(row.slice(0, 3), Array.from(places.values.subarray(3 * k, 3 * k + 3)), 1e-5);
    near(row.slice(7, 11), turn, 1e-6);
    if (turn[3] < 0) below += 1;
    // Its heading, for a press: the box's own axis so turned, by hand, a turn a about z.
    const a = ((k + 1) * (n + 1) * Math.PI) / 5, [ax, ay] = drawing.recipe.axis;
    near(row.slice(3, 6), [ax * Math.cos(a) - ay * Math.sin(a), ax * Math.sin(a) + ay * Math.cos(a), 0], 1e-6);
  }
  assert.ok(below >= 2, "members whose turn's w is below naught are among those drawn");
  // The graphics card's turn (spatial_population.js, CROWD_PLACE: v + 2 q x (q x v + w v)) is the same for q and -q: a
  // corner of the box turned so, by hand.
  const spTurn = (q, v) => {
    const c = new T.Vector3(q[0], q[1], q[2]), u = c.clone().cross(new T.Vector3(...v)).addScaledVector(new T.Vector3(...v), q[3]);
    return new T.Vector3(...v).addScaledVector(c.cross(u), 2).toArray();
  };
  const turn = posedTurn(1, n), corner = [1.5, 0.5, 0.25], a = (2 * 3 * Math.PI) / 5;
  near(spTurn(turn, corner), [1.5 * Math.cos(a) - 0.5 * Math.sin(a), 1.5 * Math.sin(a) + 0.5 * Math.cos(a), 0.25], 1e-12);
  near(spTurn(turn.map((value) => -value), corner), spTurn(turn, corner), 1e-12);
  // The outline of a member: its hull from the member's own row, its turn among it.
  const outline = new Outline({ palette: {} }, new T.Group()), member = rows.find(({ number }) => posedTurn([...table.numbers].indexOf(number), n)[3] < 0);
  outline.set([{ run, scene }], { hover: `spatial:bodies-a:bodies:${member.number}`, chosen: null, marked: null });
  const hull = [...outline.hulls.values()].find((item) => item.crowd === drawing);
  assert.ok(hull && hull.mesh.material.uniforms.uSpPosed.value === 1);
  near(Array.from(hull.row.subarray(7, 11)), member.row.slice(7, 11), 0);
  outline.dispose();
  scene.dispose();
});

test("a package whose entries name an organism this viewer holds a file for opens drawn by its model; one that names none opens with its own shapes, and the card says why; the address keeps a word for the shapes", async () => {
  const lensOf = async (name) => built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, name)), document: null, species: SCENE.species, autoplay: false }));
  const named = await lensOf("medium-taxon");
  assert.deepEqual([named.bodies.id, named.bodies.refusal, named.address().body, named.arms[0].scene.body?.model.bodies], [ID, null, ID, 32]);
  named.setBody(null);
  assert.deepEqual([named.bodies.id, named.address().body, named.arms[0].scene.body], [null, "shapes", null], "the run's own shapes asked for, by a word the address keeps");
  named.setBody(ID);
  assert.equal(named.address().body, ID);
  named.dispose();
  const asked = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "medium-taxon")), document: null, species: SCENE.species, autoplay: false });
  asked.setBody("shapes");
  await built(asked);
  assert.deepEqual([asked.bodies.id, asked.address().body], [null, "shapes"], "a link that asks for the shapes opens with them");
  asked.dispose();
  const none = await lensOf("bodies-in-medium");
  assert.deepEqual([none.bodies.id, none.address().body, none.bodies.refusal], [null, null, "The run names a model of the kind “rod_bacterium” for its bodies, and no organism whose sizes the picture could take: it opens with its own recorded shapes. “Drawn as” offers the model."]);
  none.dispose();
  const unheld = await lensOf("rod-taxon-none");
  assert.match(unheld.bodies.refusal, /and an organism \(taxon 562\) this viewer holds no file for: it opens with its own recorded shapes/);
  unheld.dispose();
});

test("a level of detail for each body by its size on the screen: near one body the others are not whole, far none is; a frame's draws and triangles counted at 32 and at 256 bodies, and the outline of a part of the picture's own", async () => {
  const run = await open("bodies-in-medium", "swimming"), bound = bindRun(run);
  /** The draws and the triangles of what a model would draw now, as a renderer counts them (instances times triangles). */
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
  /** A model of `n` bodies (bodies-in-medium's, copied under other names) with every level built, body `near` near the camera, or none. */
  const frameOf = (n, near) => {
    const bindings = Array.from({ length: n }, (_, b) => {
      const from = bound.bodies[b % 32], tag = `-${Math.floor(b / 32)}`;
      return { ...from, body: { ...from.body, entity: from.body.entity + tag }, turning: from.turning.map((part) => ({ ...part, entity: part.entity + tag })), entities: from.entities.map((entity) => entity + tag) };
    });
    const model = new RodBacterium({ params: CHOICE.params, bindings });
    model.setLevel(2);
    model.bodyShown.fill(1);
    model.partShown.fill(1);
    for (let b = 0; b < n; b += 1) model.bodyAt.set([(b % 16) * 3, Math.floor(b / 16) * 3, 0], 3 * b);
    model.wantedLevel.fill(0);
    if (near !== null) (model.wantedLevel[near] = 2), (model.bodyPixels[near] = 1);
    model.assignLevels(2);
    model.apply(0.001);
    // What is built for the bodies: each form's geometry once, whatever their number (its vertices counted).
    const geometries = new Set();
    model.root.traverse((object) => object.geometry && geometries.add(object.geometry.attributes?.position ?? object.geometry));
    const vertices = [...geometries].reduce((sum, position) => sum + (position.count ?? 0), 0);
    return { ...counted(model.root), whole: model.forms[0].slots.filter((b) => b >= 0).length, tubes: model.tubes.count, drums: model.drums.count, geometries: geometries.size, vertices, model };
  };
  const far32 = frameOf(32, null), near32 = frameOf(32, 9), far256 = frameOf(256, null), near256 = frameOf(256, 9);
  assert.deepEqual([far32.whole, far32.tubes, far32.drums, near32.whole, near32.tubes, near32.drums], [0, 0, 0, 1, 5, 5], "far none is whole; near one body, that one alone, its five threads tubes and its five drums");
  assert.deepEqual([far256.whole, near256.whole, near256.tubes], [0, 1, 5]);
  // What one near body adds is the same whatever the number of bodies: its whole cell, its tubes and its drums, in place of its silhouette.
  assert.equal(near256.triangles - far256.triangles, near32.triangles - far32.triangles);
  assert.ok(far256.draws === far32.draws && near256.draws === near32.draws, "the same draws at 256 bodies as at 32");
  assert.equal(far256.triangles, 8 * far32.triangles, "far, each body costs its silhouette alone: eight times the bodies, eight times the triangles");
  assert.deepEqual([far256.geometries, far256.vertices], [far32.geometries, far32.vertices], "what is built for each form is built once, for 256 bodies as for 32");
  console.log(`# a frame of the models, draws and triangles: 32 far ${far32.draws}, ${far32.triangles}; 32 near ${near32.draws}, ${near32.triangles}; 256 far ${far256.draws}, ${far256.triangles}; 256 near ${near256.draws}, ${near256.triangles}; built: ${far32.geometries} geometries, ${far32.vertices} vertices`);
  // The outline of a part of the picture's own (a body's hairs), as a press finds it: its hull from the hairs' own form,
  // placed on the processor. Planted: the model saying it draws no such part.
  const body = new BodyScene(run, CHOICE, bound.bodies), scene = new ArmScene(run, { scale: 0.001, colours: COLOURS, body });
  await run.prepare(0.25);
  body.model.setLevel(1);
  scene.place(0.25, "at", [0, 0, 0]);
  // The model's swept forms in the scene's batches: every part's shown at once is drawn in two draws (solid and clear).
  for (const swept of body.swept) swept?.show(0, true);
  body.batch.update();
  assert.ok(body.swept.filter(Boolean).length === 160 && body.batch.draws >= 1 && body.batch.draws <= 2, `${body.batch.draws} draws for 160 swept forms`);
  for (const swept of body.swept) swept?.show(1, true);
  body.batch.update();
  // As many hairs as the model draws for that body (the species file's number, read from the model, not written here).
  const hairs = (() => {
    const b = body.model.bindings.findIndex((binding) => binding.body.entity === "body-2"), object = body.model.forms[body.model.formOf[b]].hairObjects?.[0];
    return object ? (object.isInstancedMesh ? object.count : 1) : 0;
  })();
  const outlined = () => {
    const outline = new Outline({ palette: {} }, new T.Group());
    outline.set([{ run, scene }], { hover: "spatial-model:swimming:hairs:body-2", chosen: null, marked: null });
    const state = outline.state(), hull = [...outline.hulls.values()][0];
    outline.dispose();
    return state.shown.length === 1 && state.shown[0].own === "hairs" && state.shown[0].drawn && hairs > 0 && hull.mesh.count === hairs;
  };
  assert.ok(outlined(), `a body's hairs outlined, every one of the ${hairs} drawn`);
  const own = body.model.ownHull;
  body.model.ownHull = () => null;
  assert.ok(!outlined(), "planted: no hull where the model says it draws no such part");
  body.model.ownHull = own;
  scene.dispose();
  body.dispose();
  for (const one of [far32, near32, far256, near256]) one.model.dispose();
});

test("a member of a population placed by its pose track alone: its path, every member's trail and lineage read from the pose's places, the same as from the position track they copy", async () => {
  // populations-pose-only keeps the fixture's places as its pose's positions (tools/lib/spatial_body_packages.mjs): what
  // each reading gives is what the fixture's own position track gives (populations), place for place.
  const posed = await open("populations-pose-only", "bodies-a"), plain = await open("populations", "bodies-a");
  for (const member of ["bodies:2", "bodies:10", "bodies:15"]) {
    const from = sourceOf(posed, member), wanted = sourceOf(plain, member);
    assert.deepEqual([from.track?.id, from.role, wanted.track?.id, wanted.role], ["poses", "position", "places", "value"], member);
    const [got, own] = [await readPlaces(posed, from), await readPlaces(plain, wanted)];
    assert.ok(got.n > 0 && got.n === own.n && got.xyz.every((value, k) => Number.isNaN(value) ? Number.isNaN(own.xyz[k]) : value === own.xyz[k]), `${member}: ${got.n} places`);
  }
  // Lineage: at 0.75 s, the lines from where each parent was last to its daughters, as many as from the position track.
  const lines = async (run, shape) => {
    const scene = new ArmScene(run, { scale: 1, colours: COLOURS, lineage: true });
    await run.prepare(0.75);
    scene.place(0.75, "at", [0, 0, 0]);
    await run.prepare(0.5, { side: "before" });
    scene.place(0.75, "at", [0, 0, 0]);
    const drawn = scene.crowds.find((item) => item.shape.representation_id === shape)?.lineage?.drawn ?? -1;
    scene.dispose();
    return drawn;
  };
  const [byPose, byPlaces] = [await lines(posed, "body-boxes"), await lines(plain, "body-arrows")];
  assert.ok(byPose > 0 && byPose === byPlaces, `${byPose} lines of descent, ${byPlaces} from the position track`);
  // Every member's trail, in a lens.
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "populations-pose-only")), document: null, autoplay: false }));
  lens.setTrails("whole@bodies:2");
  for (let n = 0; n < 400 && lens.trails.busy; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  const trails = [...lens.trails.held.values()][0]?.trails;
  assert.ok(trails && trails.bodies.length > 0 && trails.places > 0, JSON.stringify({ bodies: trails?.bodies.length, places: trails?.places }));
  lens.dispose();
});

test("every display a place may take is drawn: a level fills each cell to its share of the scale, beads cross at each motor as many as the scale says and the way the sign goes; never a level past its scale, a rate counted, or a direction the package does not state (each held with its fault planted)", async () => {
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "medium-displays")), document: null, species: SCENE.species, autoplay: false }));
  const run = lens.arms[0].run, entity = (b) => body.bindings[b].body.entity;
  let scene, body, model;
  const chosen = async (id) => {
    await lens.setColour(id);
    lens.show(true);
    [scene, body, model] = [lens.arms[0].scene, lens.arms[0].scene.body, lens.arms[0].scene.body.model];
  };
  assert.equal(lens.bodies.id, ID, "it opens drawn by its model");
  lens.seek(1);
  await run.prepare(1);
  // A level: the level each body met fills its cytoplasm to the value's share of the scale; the envelope stays glass.
  await chosen("level-met");
  const scale = scene.colouring.scale, value = (track, id) => run.sample(track, 1, "at", { entity: id }).value;
  for (const b of [0, 7, 31]) assert.ok(Math.abs(model.fill[b] - (value("level-met", entity(b)) - scale.low) / (scale.high - scale.low)) < 1e-6, `body ${b}'s level`);
  assert.deepEqual([model.carrier, model.forms[0].skins?.valued.visible ?? false, model.forms[0].fills.count, model.forms[0].fills.visible], ["body", false, 32, true]);
  assert.match(JSON.stringify(lens.chrome().legend), /“[^”]+” fills each cell along its length to its value's share of the scale, in its colour; the envelope stays glass\./);
  // Never a level past its scale: on the scale's middle half, each body whose value lies past it has no level, and no
  // level fills past its cell. Planted: a level not held to its scale.
  const narrowed = { ...scale, low: scale.low + (scale.high - scale.low) / 4, high: scale.high - (scale.high - scale.low) / 4 }, colouring = scene.colouring;
  const levelHeld = () => {
    scene.colouring = { ...colouring, scale: narrowed };
    body.paint(1, "at", scene);
    scene.colouring = colouring;
    let past = 0;
    for (let b = 0; b < model.bodies; b += 1) {
      const v = value("level-met", entity(b)), outside = v < narrowed.low || v > narrowed.high;
      past += outside ? 1 : 0;
      if (outside ? model.fill[b] !== -1 : !(model.fill[b] >= 0 && model.fill[b] <= 1)) return false;
    }
    return past > 0 && body.display.past === past;
  };
  assert.ok(levelHeld(), "a value past the scale draws no level");
  model.fillFor = (v, s) => (v - s.low) / (s.high - s.low);
  assert.ok(!levelHeld(), "planted: a level not held to its scale is caught");
  delete model.fillFor;
  // Beads: the rate of each motor, as many as its share of the scale's largest magnitude (MOST_BEADS there), signed as
  // its value; its threads keep their own dress, and every bead is drawn.
  await chosen("motor-rate");
  const rates = scene.colouring.scale, most = Math.max(-rates.low, rates.high), part = (k) => model.turning[k].entity;
  const beadsHeld = (largest) => {
    let total = 0;
    for (let k = 0; k < model.count; k += 1) {
      const v = value("motor-rate", part(k)), wanted = Math.sign(v) * Math.round(Math.min(1, Math.abs(v) / largest) * MOST_BEADS);
      if (model.beadCount[k] !== wanted || model.tintKind[k] !== 0) return false;
      total += Math.abs(wanted);
    }
    return total > 0 && model.beads.count === total;
  };
  assert.ok(beadsHeld(most), "each motor's beads as its share of the scale says");
  assert.ok([...model.beadCount].some((count) => count > 0) && [...model.beadCount].some((count) => count < 0), "both ways");
  assert.match(JSON.stringify(lens.chrome().legend), /“Motor rate” is drawn as beads crossing the envelope at each motor: 8 at 100 Hz either way, fewer in proportion; a bead is a share of the scale, not a particle\. They move out where the value is positive and in where it is negative: the picture's own way of showing the sign, not a direction the run records; what the sign means is the run's: “Positive where the motor turns counter-clockwise, seen from outside the cell”\./);
  // They move with the playhead, and stand still when it does: where they are is the time's alone (a lap in a fortieth of the run).
  const at = () => Array.from(model.beads.instanceMatrix.array.slice(0, 16 * model.beads.count)), first = at(), clock = model.beadClock;
  assert.equal(clock, (1 - run.start) / ((run.end - run.start) / 40));
  model.placed();
  assert.deepEqual(at(), first, "the same time, the same places");
  model.beadClock = clock + 0.1;
  model.placed();
  assert.notDeepEqual(at(), first, "a later time, further along");
  model.beadClock = clock;
  // Never a rate drawn as a count: on a scale twice as wide the same values draw half the beads, so a bead stands for a
  // share of the scale and never for a number of things. Planted: the value counted.
  const countHeld = () => {
    scene.colouring = { ...scene.colouring, scale: { ...rates, low: 2 * rates.low, high: 2 * rates.high } };
    body.paint(1, "at", scene);
    model.placed();
    scene.colouring = { ...scene.colouring, scale: rates };
    return beadsHeld(2 * most);
  };
  assert.ok(countHeld(), "a bead is a share of the scale");
  model.beadsFor = (v) => Math.round(Math.abs(v));
  assert.ok(!countHeld(), "planted: a rate counted is caught");
  delete model.beadsFor;
  // Never a direction the package does not state: the same quantity with no sign in words draws no beads, and the
  // legend says why. Planted: beads drawn whatever the quantity states.
  const quantity = run.tracks.get("motor-rate").declared.quantity, sign = quantity.sign;
  const unsignedHeld = () => {
    delete quantity.sign;
    body.paint(1, "at", scene);
    model.placed();
    quantity.sign = sign;
    return model.beadCount.every((count) => count === 0) && model.beads.count === 0 && body.display.unsigned;
  };
  assert.ok(unsignedHeld(), "no sign stated, no beads");
  body.signOf = () => "planted";
  assert.ok(!unsignedHeld(), "planted: beads drawn with no sign stated are caught");
  delete body.signOf;
  lens.dispose();
});
