// The spatial replay's view without a browser (docs/spatial_replay_v2/SPECIFICATION.md, section 13): where the scene
// puts each shape (src/lenses/spatial_scene.js), the playhead with its side and its steps (src/spatial/playhead.js),
// and the local server's way to a package (tools/serve.mjs).
//
// Where a shape is drawn is held to places written down by hand from the contract's formulas, never to the reader's
// own answer. The packages are the conformance fixtures, whose numbers are invented; they are written and packed
// here, under out/. No engine is run and no browser is started.
//
//   node --test tests/spatial_view.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as T from "three";
import { SpatialLens } from "../src/lenses/spatial.js";
import { ArmScene, boundsOf, extentOf } from "../src/lenses/spatial_scene.js";
import { openPackage } from "../src/spatial/package.js";
import { SpatialPlayer, neighbourSample, timelineRun } from "../src/spatial/playhead.js";
import { MANIFEST_FILE } from "../src/spatial/contract.js";
import { filesOfFolder, filesResolver, httpResolver } from "../src/spatial/resolver.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { createServer, listPackages } from "../tools/serve.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-view-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures).status, 0);
const PACKED = ["body-with-part", "curve", "driven-shaft", "gaps", "heading", "interval", "lives", "many-turns", "two-clocks"];
for (const name of PACKED) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
// The same run cut into resources of at most 4096 bytes, kept outside the folder the server lists.
const small = path.join(scratch, "small");
assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "many-turns"), small, "--target", "4096").status, 0);
const open = async (name, run) => (await openPackage(folderResolver(path.join(packages, name)))).openRun(run);
const COLOURS = { simulated: new T.Color("#246"), context: new T.Color("#888"), mark: new T.Color("#c48") };
const near = (found, wanted, bound = 1e-6) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify(found)} is not ${JSON.stringify(wanted)}`);

test("the scene draws each shape where its frame puts it, and draws nothing that has no state", async () => {
  const run = await open("many-turns", "turns-a"), DT = 1 / 1024;
  await run.prepare(DT);
  // On sample 1 the shaft's frame has turned a quarter turn about +z on a mount at (10, 0, 0), from a rest at (1, 0, 0):
  // its origin is at (10, 1, 0), its +x points along the world's +y, its +z along +z. In the picture, at half a unit
  // for each nanometre and about the world's origin:
  //   the body, a sphere of radius 8 at the origin, is at (0, 0, 0) with radius 4;
  //   the shaft, a capsule of length 6 and radius 0.5 along the frame's +z, has its straight part centred at
  //   (5, 0.5, 0) along +z, 3 long and 0.25 across, with a cap at (5, 0.5, 1.5) and one at (5, 0.5, -1.5);
  //   the mark, at (0.5, 0, 0) in the frame, is at (10, 1.5, 0), drawn at (5, 0.75, 0).
  const scene = new ArmScene(run, { scale: 0.5, colours: COLOURS });
  assert.equal(scene.place(DT), 0);
  const matrix = new T.Matrix4(), position = new T.Vector3(), turn = new T.Quaternion(), size = new T.Vector3();
  const placed = (kind) => scene.parts[kind].map((item, k) => {
    scene.meshes[kind].getMatrixAt(k, matrix);
    matrix.decompose(position, turn, size);
    return { name: `${item.shape.representation_id}:${item.part}${item.end ?? ""}`, at: position.toArray(), size: size.toArray(), up: new T.Vector3(0, 1, 0).applyQuaternion(turn).toArray() };
  });
  const spheres = Object.fromEntries(placed("sphere").map((item) => [item.name, item])), [shaft] = placed("cylinder");
  near(spheres["body-shape:ball"].at, [0, 0, 0]);
  near(spheres["body-shape:ball"].size, [4, 4, 4]);
  near(spheres["shaft-shape:cap1"].at, [5, 0.5, 1.5]);
  near(spheres["shaft-shape:cap-1"].at, [5, 0.5, -1.5]);
  near(spheres["shaft-mark:marker"].at, [5, 0.75, 0]);
  near(shaft.at, [5, 0.5, 0]);
  near(shaft.up, [0, 0, 1]);
  near(shaft.size, [0.25, 3, 0.25]);
  // The picture's reach at that time: the far cap of the shaft, at (10, 1, 3) and half a nanometre round.
  near([extentOf(run, DT)], [Math.hypot(10, 1) + 3.5]);
  // The middle of the picture: the box that holds the body (8 round the origin) and the shaft (its marker at (10, 1.5, 0),
  // its capsule 3.5 round (10, 1, 0)) runs from -8 to 13.5 along x, -8 to 8 along y and z: its middle is (2.75, 0, 0).
  // From there the body's far side is 2.75 + 8 = 10.75 away, and the capsule's is further: its centre is 7.25 along x
  // and 1 along y from the middle, and it reaches 3.5 beyond.
  const bounds = boundsOf(run, DT);
  near(bounds.centre, [2.75, 0, 0]);
  near([bounds.radius], [Math.hypot(7.25, 1) + 3.5]);
  // About another origin every place moves by it, and no size changes: the body's own frame followed is the same picture.
  scene.place(DT, "at", [10, 1, 0]);
  near(placed("sphere").find((item) => item.name === "shaft-mark:marker").at, [0, 0.25, 0]);
  // The mark's swept form is a ring about the mount's axis through where the mark goes: 1.5 nm from the axis, in the
  // mount's own plane, which does not turn. It shows only as the mark fades.
  const { ring } = scene.rings[0];
  scene.place(DT);
  assert.equal(ring.visible, false);
  scene.setSharpness("shaft-frame", 0.25);
  scene.place(DT);
  assert.equal(ring.visible, true);
  near(ring.position.toArray(), [5, 0, 0]);
  near(new T.Vector3(0, 0, 1).applyQuaternion(ring.quaternion).toArray(), [0, 0, 1]);
  near([ring.geometry.parameters.radius, ring.material.opacity], [0.75, 0.75 * 0.75]);
  // A press on any part of a shape chooses its entity; outside the recorded time what the phase turns is not drawn.
  assert.equal(scene.meshes.sphere.userData.pick({ instanceId: 3 }), "spatial:turns-a:shaft-0");
  // Outside the run's time nothing is alive, so nothing is drawn.
  assert.deepEqual([scene.place(run.end + 1), scene.absent], [0, 3]);
  near(placed("sphere").find((item) => item.name === "shaft-mark:marker").size, [0, 0, 0]);
  scene.dispose();
});

test("a heading is drawn the same all the way round, a point follows its recorded place, and nothing is drawn outside a life", async () => {
  const matrix = new T.Matrix4(), position = new T.Vector3(), turn = new T.Quaternion(), size = new T.Vector3();
  const read = (scene, kind) => scene.parts[kind].map((item, k) => {
    scene.meshes[kind].getMatrixAt(k, matrix);
    matrix.decompose(position, turn, size);
    return { name: `${item.shape.representation_id}:${item.part}`, at: position.toArray(), size: size.toArray(), up: new T.Vector3(0, 1, 0).applyQuaternion(turn).toArray() };
  });
  // The heading fixture, by hand: at 1/64 s the entity is at (4, 0, 0) and heads along +y. Its glyph is 3 long and 0.5
  // in radius, centred on the entity: the rod at (4, 0, 0) along +y, its nose at (4, 1.5, 0), wider than the rod, and
  // its tail at (4, -1.5, 0). One picture unit for each nanometre here.
  const heading = await open("heading", "heading-a"), DT = 1 / 64, H = Math.SQRT1_2;
  const glyph = new ArmScene(heading, { scale: 1, colours: COLOURS });
  await heading.prepare(DT);
  assert.equal(glyph.place(DT), 0);
  const parts = Object.fromEntries([...read(glyph, "sphere"), ...read(glyph, "cylinder")].map((item) => [item.name, item]));
  near(parts["entity-heading:rod"].at, [4, 0, 0]);
  near(parts["entity-heading:rod"].up, [0, 1, 0]);
  near(parts["entity-heading:rod"].size, [0.5, 3, 0.5]);
  near(parts["entity-heading:nose"].at, [4, 1.5, 0]);
  near(parts["entity-heading:tail"].at, [4, -1.5, 0]);
  assert.ok(parts["entity-heading:nose"].size[0] > parts["entity-heading:tail"].size[0], "the nose tells which way it points");
  // Half way to that sample it is at (2, 0, 0), heading half way along the great arc from +x to +y: (H, H, 0).
  await heading.prepare(DT / 2);
  glyph.place(DT / 2);
  near(read(glyph, "sphere").find((item) => item.name === "entity-heading:nose").at, [2 + 1.5 * H, 1.5 * H, 0]);
  // At sample 3 it is at rest and has no heading: the glyph is not drawn, and is counted as having no state.
  await heading.prepare(3 * DT);
  assert.equal(glyph.place(3 * DT), 1);
  near(read(glyph, "cylinder")[0].size, [0, 0, 0]);
  // Its reach at the first sample: the entity at the origin, half the glyph's length and its nose beyond.
  await heading.prepare(0);
  near([extentOf(heading, 0)], [1.5 + 0.5 * 1.6]);
  glyph.dispose();

  // The lives fixture, by hand: samples 1/8 s apart; entity-0 at (n, 0, 0) throughout, entity-1 at (n, 10, 0) from
  // 0.25 s, entity-2 at (n, 20, 0) until 0.75 s, entity-3 at (n, 30, 0) until it divides at 0.5 s into entity-4 and
  // entity-5, which start at (4, 30, 0). Each is a point at its recorded place.
  const lives = await open("lives", "lives-a");
  const points = new ArmScene(lives, { scale: 1, colours: COLOURS });
  const drawn = async (time, side = "at") => {
    await lives.prepare(time, { side });
    const unplaced = points.place(time, side);
    return { unplaced, absent: points.absent, at: Object.fromEntries(read(points, "sphere").filter((item) => item.size[0] > 0).map((item) => [item.name.replace("-mark:marker", ""), item.at])) };
  };
  assert.deepEqual(await drawn(1 / 8), { unplaced: 0, absent: 3, at: { "entity-0": [1, 0, 0], "entity-2": [1, 20, 0], "entity-3": [1, 30, 0] } });
  // Just before the division the one that divides is still there; at it, the two new ones are, where it ended.
  assert.deepEqual(await drawn(0.5, "before"), { unplaced: 0, absent: 2, at: { "entity-0": [4, 0, 0], "entity-1": [4, 10, 0], "entity-2": [4, 20, 0], "entity-3": [4, 30, 0] } });
  assert.deepEqual(await drawn(0.5), { unplaced: 0, absent: 1, at: { "entity-0": [4, 0, 0], "entity-1": [4, 10, 0], "entity-2": [4, 20, 0], "entity-4": [4, 30, 0], "entity-5": [4, 30, 0] } });
  // At the last sample the retired one is gone and the two have parted: (4, 30 + 4, 0) and (4, 30 - 4, 0).
  assert.deepEqual(await drawn(1), { unplaced: 0, absent: 2, at: { "entity-0": [8, 0, 0], "entity-1": [8, 10, 0], "entity-4": [4, 34, 0], "entity-5": [4, 26, 0] } });
  points.dispose();

  // A body placed by a recorded pose, with its parts: every shape has a place at a sample.
  const body = await open("body-with-part", "body-a");
  await body.prepare(1 / 64);
  const posed = new ArmScene(body, { scale: 1, colours: COLOURS });
  assert.deepEqual([posed.place(1 / 64), posed.absent], [0, 0]);
  // The mark off the body's long axis, at (0, 2, 0) in the body, which stands at (100, 0, 0) turned a quarter turn about
  // +z (y goes to -x): (98, 0, 0).
  near(read(posed, "sphere").find((item) => item.name === "body-mark:marker").at, [98, 0, 0]);
  posed.dispose();
});

test("a curve is drawn through its recorded points and no smoother, never across a change of epoch or a missing point", async () => {
  const matrix = new T.Matrix4(), position = new T.Vector3(), turn = new T.Quaternion(), size = new T.Vector3();
  const read = (scene, kind) => Object.fromEntries(scene.parts[kind].map((item, k) => {
    scene.meshes[kind].getMatrixAt(k, matrix);
    matrix.decompose(position, turn, size);
    return [`${item.shape.representation_id}:${item.part}${item.k}`, { at: position.toArray(), size: size.toArray(), up: new T.Vector3(0, 1, 0).applyQuaternion(turn).toArray() }];
  }));
  const gone = (part) => part.size.every((value) => value === 0);
  // The curve fixture, by hand: until 0.5 s five points, point i at (2i, 16 t i, 0); from 0.5 s nine new points on a
  // quarter circle of radius 8 about z, point j at (8 cos(j pi/16), 8 sin(j pi/16), 8 (t - 0.5)). Its tube is 0.5 in
  // radius; one picture unit for each nanometre here.
  const run = await open("curve", "curve-a"), R2 = Math.SQRT2;
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  const drawn = async (time, side = "at") => {
    await run.prepare(time, { side });
    const unplaced = scene.place(time, side);
    return { unplaced, links: read(scene, "cylinder"), joints: read(scene, "sphere") };
  };
  // At 1/8 s point i is at (2i, 2i, 0): four links, each from one point to the next, 2 sqrt 2 long along (1, 1, 0),
  // centred half way; five joints on the points. The tube has room for nine points, and the other four are not drawn.
  let now = await drawn(1 / 8);
  assert.equal(now.unplaced, 0);
  for (let k = 0; k < 4; k += 1) {
    near(now.links[`curve-0-tube:link${k}`].at, [2 * k + 1, 2 * k + 1, 0]);
    near(now.links[`curve-0-tube:link${k}`].up, [1 / R2, 1 / R2, 0]);
    near(now.links[`curve-0-tube:link${k}`].size, [0.5, 2 * R2, 0.5]);
    near(now.links[`curve-0-line:link${k}`].at, [2 * k + 1, 2 * k + 1, 0]); // the polyline through the same points, thinner
  }
  for (let k = 0; k < 5; k += 1) near(now.joints[`curve-0-tube:joint${k}`].at, [2 * k, 2 * k, 0]);
  assert.ok([4, 5, 6, 7].every((k) => gone(now.links[`curve-0-tube:link${k}`])) && [5, 6, 7, 8].every((k) => gone(now.joints[`curve-0-tube:joint${k}`])));
  assert.ok(now.links["curve-0-line:link0"].size[0] < now.links["curve-0-tube:link0"].size[0]);
  // Its material frames as ticks: at 1/4 s point 2 is at (4, 8, 0) and its frame is turned a quarter turn about +x, so
  // its own +y points along +z. The tick is three radii long from the point: centred at (4, 8, 0.75).
  now = await drawn(1 / 4);
  near(now.links["curve-0-tube:tick2"].at, [4, 8, 0.75]);
  near(now.links["curve-0-tube:tick2"].up, [0, 0, 1]);
  near(now.links["curve-0-tube:tick2"].size, [0.15, 1.5, 0.15]);
  near(now.links["curve-0-tube:tick0"].up, [0, 1, 0]); // point 0 is never turned
  // Just before 0.5 s: still the five points, the last at (8, 32, 0). At 0.5 s: the nine new ones, from (8, 0, 0) to
  // (0, 8, 0), each link a chord of 16 sin(pi/32).
  now = await drawn(0.5, "before");
  near(now.joints["curve-0-tube:joint4"].at, [8, 32, 0]);
  assert.ok(gone(now.joints["curve-0-tube:joint5"]));
  now = await drawn(0.5);
  near(now.joints["curve-0-tube:joint0"].at, [8, 0, 0]);
  near(now.joints["curve-0-tube:joint8"].at, [0, 8, 0]);
  near(now.joints["curve-0-tube:joint4"].at, [4 * R2, 4 * R2, 0]);
  for (let k = 0; k < 8; k += 1) near([now.links[`curve-0-tube:link${k}`].size[1]], [16 * Math.sin(Math.PI / 32)]);
  // At 0.75 s the middle point is missing: its joint, its tick and the two links to it are not drawn; its neighbours are, at z = 2.
  now = await drawn(0.75);
  assert.ok(gone(now.joints["curve-0-tube:joint4"]) && gone(now.links["curve-0-tube:link3"]) && gone(now.links["curve-0-tube:link4"]) && gone(now.links["curve-0-tube:tick4"]));
  near(now.joints["curve-0-tube:joint3"].at, [8 * Math.cos((3 * Math.PI) / 16), 8 * Math.sin((3 * Math.PI) / 16), 2]);
  assert.ok(!gone(now.links["curve-0-tube:link2"]) && !gone(now.links["curve-0-tube:link5"]));
  // The picture's middle at the start, when the five points lie from (0, 0, 0) to (8, 0, 0): (4, 0, 0), reaching 4.5 with the tube's radius.
  await run.prepare(0);
  const bounds = boundsOf(run, 0);
  near(bounds.centre, [4, 0, 0]);
  near([bounds.radius], [4.5]);
  scene.dispose();
});

test("the playhead has a side, steps along saved samples through an event's left limit, and compares times exactly", async () => {
  const pkg = await openPackage(folderResolver(path.join(packages, "driven-shaft")));
  const run = await pkg.openRun("drag-1"), other = await pkg.openRun("drag-2");
  // The mechanics stream has a sample every 1/64 s, and at 2 s two: the earlier segment's last (the left limit) and the later one's first.
  const walk = async (from, direction, steps) => {
    const seen = [];
    for (let place = from, k = 0; k < steps; k += 1) {
      place = await neighbourSample(run, "mechanics", place.time, direction, place.side);
      seen.push([place.time, place.side]);
    }
    return seen;
  };
  assert.deepEqual(await walk({ time: 2 - 2 / 64, side: "at" }, 1, 4), [[2 - 1 / 64, "at"], [2, "before"], [2, "at"], [2 + 1 / 64, "at"]]);
  assert.deepEqual(await walk({ time: 2 + 1 / 64, side: "at" }, -1, 3), [[2, "at"], [2, "before"], [2 - 1 / 64, "at"]]);
  assert.equal(await neighbourSample(run, "mechanics", 3.5, 1), null);
  assert.equal(await neighbourSample(run, "mechanics", 0, -1), null);
  assert.deepEqual(await neighbourSample(run, "control", 0.5, 1), { time: 2, side: "at" }); // the torque's own samples: its changes

  // What the page's timeline reads of two arms: the time both cover, and each event once.
  const line = timelineRun([run, other]);
  assert.deepEqual([line.start, line.end, line.validity, line.intervals], [0, 3.5, null, []]);
  assert.deepEqual(line.events.map((event) => [event.time, event.label, event.exact]), [[2, "The torque is reversed", true], [3, "The torque is taken away", true]]);
  assert.deepEqual([0, 2, 2.5, 3.5].map((time) => line.eventsBy(time)), [0, 1, 1, 2]);
  // A run that stopped half way: the stretch with no state is marked as not valid, and its edge still has state.
  const stopped = timelineRun([await (await openPackage(folderResolver(path.join(packages, "gaps")))).openRun("stopped")]);
  assert.deepEqual([stopped.start, stopped.end], [0, 1]);
  assert.deepEqual([0.25, 0.5, 0.75].map((time) => stopped.isValid(stopped.indexAt(time))), [true, true, false]);
  // A run that failed at its start, with no valid interval: its whole time, 0 s to 1 s, is without state.
  const none = timelineRun([await (await openPackage(folderResolver(path.join(packages, "gaps")))).openRun("no-state")]);
  assert.deepEqual([none.start, none.end, none.validity, [0, 0.5, 1].map((time) => none.isValid(none.indexAt(time)))], [0, 1, [false, false], [false, false, false]]);

  // An event known only within an interval is no stop and no point of time: it is given as the stretch it lies in.
  const unsure = timelineRun([await (await openPackage(folderResolver(path.join(packages, "interval")))).openRun("interval-a")]);
  assert.deepEqual([unsure.events, unsure.intervals.map((span) => [span.earliest, span.latest])], [[], [[0.25, 0.375]]]);
  assert.ok(unsure.intervals[0].label);

  const player = new SpatialPlayer();
  player.load(line);
  let moved = 0;
  player.addEventListener("time", () => (moved += 1));
  player.seek(2);
  player.seek(2, "before"); // a change of side alone is a move: the state shown is another
  player.seek(2, "before");
  assert.deepEqual([moved, player.time, player.side], [2, 2, "before"]);
  assert.deepEqual([player.toEvent(1), player.time, player.side], [true, 3, "at"], "the next event after 2 s is the one at 3 s, with no slack");
  assert.deepEqual([player.toEvent(-1, { before: true }), player.time, player.side], [true, 3, "before"]);
  assert.deepEqual([player.toEvent(-1), player.time, player.side], [true, 2, "at"]);
  player.play();
  assert.equal(player.side, "at", "playing is always after every event at the time");
  player.neighbour = (time, direction, side) => neighbourSample(run, "mechanics", time, direction, side);
  await player.step(-1);
  assert.deepEqual([player.playing, player.time, player.side], [false, 2, "before"]);
});

test("the local server gives a page its packages and their files, and nothing through a link or outside a package", async () => {
  symlinkSync(path.join(packages, "gaps", "experiment_package.json"), path.join(packages, "many-turns", "linked.json"));
  assert.deepEqual((await listPackages(packages)).map((item) => [item.id, item.level, item.example]), PACKED.map((id) => [id, "play", "Invented numbers · no run of Cells' engine"]));
  const server = createServer({ packages, log: () => {} });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    assert.ok((await (await fetch(`${base}/`)).text()).includes('<meta name="cells-packages" content="/packages/">'), "the page is told where its server keeps packages");
    const listed = await (await fetch(`${base}/packages/index.json`)).json();
    assert.deepEqual(listed.packages.map((item) => item.id), PACKED);
    const data = await fetch(`${base}/packages/many-turns/runs/turns-a/data/segment-0000-0000.bin`);
    assert.deepEqual([data.status, data.headers.get("content-type"), Number(data.headers.get("content-length"))], [200, "application/octet-stream", 1201 * 16]);
    for (const bad of ["many-turns/linked.json", "many-turns/..%2Fgaps/experiment_package.json", "nothing/experiment_package.json", "many-turns/runs"]) assert.equal((await fetch(`${base}/packages/${bad}`)).status, 404, bad);
    // The same package read over HTTP as from its folder: the same state at the same time.
    const DT = 1 / 1024, time = 300.5 * DT;
    const served = await (await openPackage(httpResolver(`${base}/packages/many-turns`))).openRun("turns-a"), local = await open("many-turns", "turns-a");
    await Promise.all([served.prepare(time), local.prepare(time)]);
    assert.deepEqual(served.sample("shaft-phase", time), local.sample("shaft-phase", time));
    assert.deepEqual(served.frame("shaft-frame", time), local.frame("shaft-frame", time));
    near([served.sample("shaft-phase", time).value], [300.5 * (Math.PI / 2)], 1e-12); // half way between samples 300 and 301
  } finally {
    server.close();
  }
});

test("a folder the visitor chose is read as the same package, from the folder that holds its manifest", async () => {
  // What a folder input lists: every file under the chosen folder, each with its path from that folder's own name. Here
  // the visitor chose the folder above the package, so other things lie beside it.
  const listed = (folder, under = "") => readdirSync(path.join(folder, under), { withFileTypes: true }).flatMap((item) => (item.isDirectory() ? listed(folder, path.join(under, item.name)) : [path.join(under, item.name)]));
  const chosen = (folder, prefix) => listed(folder).map((file) => Object.defineProperty(new File([readFileSync(path.join(folder, file))], path.basename(file)), "webkitRelativePath", { value: `${prefix}/${file.split(path.sep).join("/")}` }));
  const files = filesOfFolder([...chosen(path.join(packages, "driven-shaft"), "chosen/driven-shaft"), new File(["not a package"], "notes.txt")], MANIFEST_FILE);
  assert.ok(files.has(MANIFEST_FILE) && files.has("runs/drag-1/view.json") && !files.has("notes.txt"));
  const picked = await (await openPackage(filesResolver(files))).openRun("drag-2"), local = await open("driven-shaft", "drag-2");
  for (const [time, side] of [[1, "at"], [2, "before"], [2, "at"]]) {
    await Promise.all([picked.prepare(time, { side }), local.prepare(time, { side })]);
    for (const id of picked.tracks.keys()) assert.deepEqual(picked.sample(id, time, side), local.sample(id, time, side), `${id} at ${time} (${side})`);
  }
  // Just before the reversal the speed's left-limit sample is masked (the run saves the speed of the step that starts at
  // 2 s, not of the one that ends there), and the torque, held, is still 64; inside the last step the speed is 64 over
  // drag 2, held.
  assert.deepEqual([picked.sample("shaft-speed", 2, "before").status, picked.sample("shaft-torque", 2, "before").value], ["unavailable", 64]);
  await picked.prepare(2 - 1 / 128);
  assert.deepEqual([picked.sample("shaft-speed", 2 - 1 / 128).status, picked.sample("shaft-speed", 2 - 1 / 128).value], ["held", 32]);
  // A folder with no manifest is no package, and a path that leaves the folder is not read.
  assert.equal(filesOfFolder([new File(["x"], "notes.txt")], MANIFEST_FILE).size, 0);
  await assert.rejects(filesResolver(files).read("../notes.txt"), { code: "path.form" });
  await assert.rejects(filesResolver(files).read("runs/drag-1/nothing.json"), { code: "path.missing" });
});

test("a package marked private is played on its own server's page and refused on any other", async () => {
  // The view with no stage: it reads the package and makes its scene, and draws nothing.
  const kept = path.join(scratch, "kept");
  cpSync(path.join(packages, "many-turns"), kept, { recursive: true });
  const manifest = JSON.parse(readFileSync(path.join(kept, MANIFEST_FILE), "utf8"));
  writeFileSync(path.join(kept, MANIFEST_FILE), JSON.stringify({ ...manifest, visibility: "private" }));
  const opened = async (folder, local) => {
    const lens = new SpatialLens(null, null, { resolver: folderResolver(folder), local, document: null });
    await lens.ready;
    await new Promise((resolve) => setTimeout(resolve, 60)); // the first state is read after the package is
    return lens;
  };
  const refused = await opened(kept, false);
  assert.match(refused.failed.words, /^This package is marked private: only a package marked public is staged, and a private one is played through the local server only\.$/);
  assert.equal(refused.arms.length, 0, "nothing of it is read on");
  assert.match(refused.chrome().status, /marked private/);
  const local = await opened(kept, true);
  assert.deepEqual([local.failed, local.built, local.arms.length], [null, true, 1]);
  const open_ = await opened(path.join(packages, "many-turns"), false); // a public package plays on any page
  assert.deepEqual([open_.failed, open_.built], [null, true]);
  // Its card says what it plays in the package's own words, and that its numbers are invented.
  const chrome = open_.chrome();
  assert.deepEqual([chrome.card.heading, chrome.legend.example, chrome.timeline.slack], ["Many turns (conformance fixture)", "Invented numbers · no run of Cells' engine", 0]);
  assert.match(chrome.legend.note.text, /^Invented numbers · no run of Cells' engine\./);
  for (const lens of [refused, local, open_]) lens.dispose();
  // A run that stopped or failed says so on the card, with its own reason and the stretch it has state for; a complete
  // run says nothing. The first two of the three runs are shown: one complete, one that stopped at half its time.
  const gaps = await opened(path.join(packages, "gaps"), false);
  assert.deepEqual(gaps.arms.map((arm) => arm.run.id), ["masked", "stopped"]);
  assert.deepEqual(gaps.completionWords(), ["Stopped at half its time: the run is not complete (The run was stopped before its planned end). It has state from 0 s to 0.5 s, of 1 s."]);
  gaps.setArms(["failed"]);
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual(gaps.completionWords(), ["Failed at a quarter of its time: the run failed (An invented numerical failure: the state after 0.25 s is not valid). It has state from 0 s to 0.25 s, of 1 s."]);
  // A run that failed before it saved any state is still opened and says so: it has state from no time at all.
  gaps.setArms(["no-state"]);
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual([gaps.failed, gaps.built], [null, true]);
  assert.deepEqual(gaps.completionWords(), ["Failed before any state: the run failed (An invented failure at the start: the run stopped before its first state was saved). It has state from no time at all, of 1 s."]);
  // The pick a check refused is no run: the card gives its reason, in the package's own words, and shows nothing of it.
  assert.deepEqual(gaps.refusedWords(), ["refused: a check refused this pick before it ran (An invented check refused this pick: its invented time step is longer than the check allows). It is no run, and nothing of it is shown."]);
  gaps.dispose();
  // What a run declares of its own detail is shown for the part it speaks of, in the run's words (section 10.3). The
  // driven shaft's fixture says of the body: one entry for the whole run (its numbers are invented), none of how it was
  // recorded (only the shaft is), and one of how it is drawn, which is for context only. Of the shaft it says how its
  // tracks were kept, with their precision.
  const shaft = await opened(path.join(packages, "driven-shaft"), false);
  const said = (entity) => shaft.describe(`spatial:drag-1:${entity}`).facts.filter(([label]) => label.startsWith("How it "));
  assert.deepEqual(said("body-0"), [
    ["How it is modelled", "Invented numbers: no model was solved. The speed is the torque over the drag; the angle, the work and the heat follow from it."],
    ["How it is drawn", "The body is a sphere drawn for context: no state of a model is behind it. Shown for context only."],
  ]);
  assert.deepEqual(said("shaft-0").map(([label]) => label), ["How it is modelled", "How it was recorded", "How it is drawn"]);
  assert.ok(said("shaft-0")[1][1].startsWith("The mechanics are kept at every step of 0.015625 s in 64-bit numbers, and cut at each change of the torque. Precision: 64-bit numbers. As the engine saves a rotor's speed:"));
  assert.ok(said("shaft-0")[1][1].endsWith("Only the shaft is recorded: the body it is on is drawn for context."));
  assert.deepEqual(shaft.refusedWords(), []);
  shaft.dispose();
});

test("a server made without packages tells its page of none, as a published page is told", async () => {
  const server = createServer({ log: () => {} });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    for (const file of ["index.json", "many-turns/experiment_package.json"]) assert.equal((await fetch(`${base}/packages/${file}`)).status, 404, file);
    const page = await (await fetch(`${base}/`)).text();
    assert.ok(page.includes("<cells-viewer"), "the page was built");
    assert.ok(!page.includes('<meta name="cells-packages"'), "no word of packages in its head");
  } finally {
    server.close();
  }
});

test("seeking through a run holds no more than the budget, and a seek never cancels what another reader asked for", async () => {
  const run = await (await openPackage(folderResolver(small, { delay: 5 }))).openRun("turns-a"), DT = 1 / 1024;
  const sizes = Object.values(run.store.index.resources).map((entry) => entry.byte_length), largest = Math.max(...sizes);
  assert.ok(sizes.length >= 5 && largest <= 4096 + 8);
  run.store.budget = 2 * largest;
  // A reader that is no seek (a chart) asks for the first resource; two seeks elsewhere follow before it answers.
  const first = run.store.descriptor("shaft-time").chunks[0].resource;
  const charted = run.store.read(first);
  await Promise.all([run.prepare(700 * DT, { tracks: ["shaft-phase"] }), run.prepare(1100 * DT, { tracks: ["shaft-phase"] })]);
  await charted; // not cancelled by either seek
  assert.ok(run.store.isRead(first));
  // Forty seeks, there and back across every resource: never more held than the budget and what one state needs.
  for (let k = 0; k < 40; k += 1) {
    const time = ((k * 487) % 1200 + 0.5) * DT;
    await run.prepare(time, { tracks: ["shaft-phase"] });
    assert.equal(run.sample("shaft-phase", time).status, "interpolated");
    assert.ok(run.store.held().bytes <= run.store.budget + 2 * largest, `${run.store.held().bytes} bytes held after seek ${k}`);
  }
  assert.ok(run.store.held().fetched > sizes.length, "what was let go was read again when it was needed");
  assert.ok(run.store.held().views <= 6);
});
