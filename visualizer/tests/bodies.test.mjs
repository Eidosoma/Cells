// The figures of organs and bodies (src/lenses/body_*.js): their ready-made shapes, from a species' forms to what a page reads.
//
// The shapes are made here of forms of the test's own (a ball with a ball in it, a blade with a vein, a tube), in a second or so.

import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { bodyFile, bodyFiles, bodyKey, packBody, readWhole } from "../tools/lib/body_files.mjs";
import { evened } from "../tools/lib/thin_mesh.mjs";
import { bodyPath, fetchBody, grainOf, heightRound, readBody } from "../src/lenses/body_file.js";
import { OrbitRig } from "../src/core/controls.js";
import { Waits, waits } from "../src/core/waits.js";

const FORMS = {
  format: "cells.visualizer.body@0", note: "A test's own.", unit_um: 100, within: true, tissue_on: { x: 0, z: 0, on: "body" },
  skins: [
    { name: "body", kind: "skin", of: "body", cells: 44, forms: [{ ball: { at: [0, 0, 0], size: [20, 10, 12] } }] },
    { name: "heart", kind: "organ", of: "organ", cells: 26, forms: [{ ball: { at: [2, -1, 0], size: [4, 3, 3] } }] },
  ],
  blades: [{ name: "ear", kind: "blade", of: "body", mirror: true, middle: [[14, 8, 6, 1], [18, 9, 9, 3], [22, 9.5, 12, 0.3]], up: [0, 1, 0], thick: 0.4 }, { name: "web", kind: "blade", of: "body", mirror: true, web: [[[4, 12, 2, 0.5], [6, 12, 5, 0.5], [9, 12, 9, 0.5]], [[6, 12, 1, 0.5], [9, 12, 2, 0.5], [14, 12, 4, 0.5]]], thick: 1 }],
  tubes: [{ name: "vessel", kind: "tube", of: "organ", paths: [{ points: [[2, 1, 0, 0.6], [3, 4, 0, 0.5], [5, 6, 0, 0.4]] }] }],
  veins: [{ path: [[0.06, 0], [0.9, 0]], r: 0.05 }], vein_high: 0.1,
};
const quiet = () => {};
async function folder() {
  const own = await mkdtemp(path.join(process.env.TMPDIR || tmpdir(), "bodies-")), bodiesDir = path.join(own, "forms"), madeDir = path.join(own, "made");
  await mkdir(bodiesDir);
  await writeFile(path.join(bodiesDir, "thing.json"), JSON.stringify(FORMS));
  return { own, bodiesDir, madeDir, done: () => rm(own, { recursive: true, force: true }) };
}
const facingOf = ({ normal }, i) => [normal[4 * i], normal[4 * i + 1], normal[4 * i + 2]].map((v) => v / 32767);

test("a figure's file holds its surfaces, a coarse body to press, the place under the sheet and the veins, and reads back as they were made", () => {
  const bytes = packBody(FORMS, "thing", "standard"), figure = readWhole(bytes), of = (kind) => figure.pieces.find((piece) => piece.kind === kind);
  assert.deepEqual(figure.pieces.map(({ kind, of }) => `${kind} ${of}`), ["skin body", "organ organ", "blade body", "tube organ"]);
  assert.deepEqual([figure.name, figure.grain, figure.unit_um, figure.within], ["thing", "standard", 100, true]);
  for (const piece of [...figure.pieces, ...figure.press]) {
    assert.equal(piece.position.length, 3 * piece.vertices);
    assert.ok(piece.index.length === 3 * piece.triangles && piece.index.every((corner) => corner < piece.vertices), "every corner is one of its points");
  }
  // On an ellipsoid each point lies on it and faces out of it.
  const { position, vertices } = of("skin");
  for (let i = 0; i < vertices; i++) {
    const p = [0, 1, 2].map((k) => position[3 * i + k]), out = [p[0] / 400, p[1] / 100, p[2] / 144], long = Math.hypot(...out), off = Math.abs(Math.hypot(p[0] / 20, p[1] / 10, p[2] / 12) - 1);
    assert.ok(off < 0.02, `a point is off its form by ${off}`);
    assert.ok(facingOf(of("skin"), i).reduce((sum, v, k) => sum + (v * out[k]) / long, 0) > 0.985, "it faces out");
  }
  // The sheet lies on the skin as it is drawn, at the top of the ball; the skin falls away round it.
  assert.ok(Math.abs(figure.tissue_on.y - 10) < 0.1);
  assert.ok(Math.abs(heightRound(figure, 2, 0) - (10 * Math.sqrt(1 - 4 / 400) - 10)) < 0.1 && heightRound(figure, 0, 1) === 0, "its height round the place");
  assert.ok(of("blade").along.some((v) => v > 65000) && of("skin").along === undefined, "a blade says where along and across it a point lies");
  // Both faces of a blade look out of it, on either side of the body: there is as much room between them left and right, and not less than none.
  const { position: at, index } = of("blade"), room = [0, 0];
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => [0, 1, 2].map((v) => at[3 * index[t + k] + v]));
    room[a[2] > 0 ? 1 : 0] += ((a[1] + b[1] + c[1]) / 6) * ((b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]));
  }
  assert.ok(room[0] > 1 && Math.abs(room[0] / room[1] - 1) < 0.02, `the room in the blades: ${room}`);
  assert.ok(figure.veins.data.length === figure.veins.wide * figure.veins.high && figure.veins.data.some((v) => v > 200));
  assert.deepEqual(figure.press.map((one) => one.of), ["organ", "body"]);
  assert.ok(figure.press.every((one) => one.triangles < 3000 && one.normal === undefined));
  assert.ok(packBody(FORMS, "thing", "fine").length > bytes.length, "the fine grain has more");
  // One point of a flat sheet that faces the wrong way and is marked as shut in: evened out, while a slope of marks stays a slope.
  const side = 9, spots = Array.from({ length: side * side }, (_, i) => i), wrong = 40, flat = { position: Float32Array.from(spots.flatMap((i) => [i % side, 0, Math.floor(i / side)])), normal: Float32Array.from(spots.flatMap((i) => (i === wrong ? [1, 0, 0] : [0, 1, 0]))), marks: Float32Array.from(spots.flatMap((i) => [i === wrong ? 0 : 0.5 + (0.4 * (i % side)) / 8, 0, 0, 0])), index: Uint32Array.from(spots.filter((i) => i % side < 8 && i < side * 8).flatMap((i) => [i, i + side, i + 1, i + 1, i + side, i + side + 1])) }, even = evened(flat);
  assert.ok(even.normal[3 * wrong + 1] > 0.99 && even.marks[4 * wrong] > 0.55 && Math.abs(even.marks[4 * 14] - 0.75) < 0.05 && flat.marks[4 * wrong] === 0, JSON.stringify([even.normal[3 * wrong + 1], even.marks[4 * wrong], even.marks[4 * 14]]));
  // Not a file of ours, or not all of one: said, never drawn.
  const read = (buffer) => { for (const list = readBody(buffer); !list.next().done; ); }, whole = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
  assert.throws(() => read(new TextEncoder().encode("<!doctype html><title>404</title>").buffer), /no figure of a body/);
  assert.throws(() => read(whole.slice(0, whole.byteLength - 40)), /not whole/);
});

test("a figure's file is made when it is first asked for, once, and kept by what it is made of; a page asks for it only where its files block names it", async () => {
  const { bodiesDir, madeDir, done } = await folder();
  try {
    const at = { bodiesDir, madeDir }, [one, other] = await Promise.all([bodyFile("thing", "standard", at), bodyFile("thing", "standard", at)]), key = await bodyKey("thing", "standard", at);
    assert.equal(one, other);
    assert.equal(one, path.join(madeDir, key, "thing.standard.bin"));
    assert.deepEqual(await readdir(path.join(madeDir, key)), ["thing.standard.bin"], "nothing is left beside it");
    // Served from there as the page asks for it, told to the register of waits.
    const { createServer } = await import("../tools/serve.mjs"), server = createServer({ log: quiet, bodies: at });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const page = { getElementById: () => ({ getAttribute: () => "application/json", textContent: JSON.stringify({ format: "cells.visualizer.files@1", store: "/made/", files: { "bodies/thing.standard.bin": key } }) }) };
    try {
      const register = new Waits({ now: () => 0 }), job = register.begin("a body", { ahead: true }), asked = bodyPath("thing", "standard", page);
      assert.deepEqual([asked, bodyPath("thing", "fine", page), bodyPath("other", "standard", page), bodyPath("thing", "standard", { getElementById: () => null })], ["bodies/thing.standard.bin", null, null, null]);
      const fetcher = (address) => fetch(`http://127.0.0.1:${server.address().port}${address}`), got = await fetchBody(asked, job, { root: page, fetcher });
      assert.deepEqual(Buffer.from(got), await readFile(one));
      assert.equal((await fetcher(`/made/${"0".repeat(32)}/thing.standard.bin`)).status, 404, "an address that is not this file's");
    } finally {
      server.close();
    }
    // Other forms: another file. A file of forms that cannot be made is said, and leaves nothing.
    await writeFile(path.join(bodiesDir, "thing.json"), JSON.stringify({ ...FORMS, unit_um: 1 }));
    assert.notEqual(await bodyKey("thing", "standard", at), key);
    await writeFile(path.join(bodiesDir, "thing.json"), "{}");
    const { files, problems } = await bodyFiles(at);
    assert.ok(!files.length && problems.length === 2 && /bodies\/thing\.standard\.bin: a figure's shape was not made/.test(problems.join()), problems.join());
  } finally {
    await done();
  }
  assert.deepEqual(["standard", "high", "film"].map(grainOf), ["standard", "fine", "fine"]);
  // What makes a surface of the forms is no part of the page.
  const lenses = new URL("../src/lenses/", import.meta.url), takes = [];
  for (const name of (await readdir(lenses)).filter((one) => one.endsWith(".js"))) if (/from "\.\/body_(field|mesh)\.js"/.test(await readFile(new URL(name, lenses), "utf8"))) takes.push(name);
  assert.deepEqual(takes, ["body_mesh.js"]);
});

test("the words beside a figure stand off it, clear of the page's cards, and the line to the ring crosses as little of it as can be", async () => {
  const { drawnOn, placeFor, viewOf, whole } = await import("../src/lenses/body_words.js"), width = 1200, height = 800;
  const { seen, at } = viewOf({ target: { x: 3, y: 0, z: 1 }, distance: 10, azimuth: 0.4, polar: 0.9 }, 34, width, height);
  for (const [x, y] of [[600, 400], [100, 700], [1100, 60]]) assert.ok(seen(at([x, y])).every((v, k) => Math.abs(v - [x, y][k]) < 1e-6), "a place on the page and back");
  assert.deepEqual(seen([3, 0, 1]).map(Math.round), [600, 400], "what the stop looks at is the picture's middle");
  assert.deepEqual(viewOf({ target: { x: 3, y: 0, z: 1 }, distance: 10, azimuth: 0.4, polar: 0.9 }, 34, width, height, { right: 300, bottom: 60 }).seen([3, 0, 1]).map(Math.round), [450, 370], "and beside a panel, of the room it leaves");
  // A square of 300 by 300 pixels in the middle, a ring near its lower edge.
  const position = [[450, 250], [750, 250], [750, 550], [450, 550]].flatMap(at), drawn = whole(drawnOn([{ position, index: [0, 1, 2, 0, 2, 3], weight: 1 }], seen, width, height));
  assert.deepEqual([drawn.at(600, 400), drawn.at(460, 540), drawn.at(400, 400), drawn.at(600, 600)], [1, 1, 0, 0]);
  assert.ok(Math.abs(drawn.sum({ left: 0, top: 0, right: width, bottom: height }) - 25 * 25) <= 52 && drawn.sum({ left: 0, top: 0, right: 440, bottom: height }) === 0);
  const line = whole(drawnOn([{ lines: [[-900, 400], [600, 400], [600, 400], [600, 7000]].flatMap(at), weight: 1 }], seen, width, height));
  assert.deepEqual([[6, 400], [594, 400], [600, 790], [612, 400], [600, 380]].map((place) => line.at(...place)), [1, 1, 1, 0, 0], "a drawing's lines, as far as they are in the picture");
  const wide = (from) => whole(drawnOn([{ position: [[from, 0], [1200, 0], [1200, 800], [from, 800]].flatMap(at), index: [0, 1, 2, 0, 2, 3], weight: 0.4 }], seen, width, height)).at(1190, 400);
  assert.ok(Math.abs(wide(1080) - 0.36) < 0.01 && wide(0) < 0.01, "what lies round the drawing is kept clear of the less, the more of the picture it fills");
  const cards = [{ left: 0, top: 0, right: 300, bottom: 800 }, { left: 450, top: 740, right: 750, bottom: 800 }], free = { left: 0, top: 60, right: width, bottom: height }, away = (a, b) => a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top;
  const what = whole(placeFor({ wide: 320, tall: 24, drawn, free, clear: cards, near: [600, 700] })), ring = whole(placeFor({ wide: 320, tall: 24, drawn, free, clear: [...cards, what], to: { x: 600, y: 500, r: 20 } }));
  for (const box of [what, ring]) assert.ok([...cards, { left: 450, top: 250, right: 750, bottom: 550 }].every((other) => away(box, other)), JSON.stringify(box));
  assert.ok(away(what, ring) && ring.top > 550, "under the ring, the shorter way out");
  assert.equal(whole(placeFor({ wide: 1300, tall: 24, drawn, free })), null, "where there is no room there is no place");
  const [lower, upper] = [{ left: 0, top: 0, right: width, bottom: 107 }, { left: 0, top: 160, right: width, bottom: height }];
  assert.equal(whole(placeFor({ wide: 320, tall: 30, drawn, free, clear: [lower, upper] }))?.top, 117, "room for just the words between two cards is found, between the steps of the search");
});

test("the way out in every species: the outline until the figure has come, then the figure from the sheet to the whole body, at every level; and the outline again wherever there is none", async () => {
  const { bodiesDir, madeDir, done } = await folder(), scene = JSON.parse(await readFile(new URL("../data/architecture/architecture.scene.json", import.meta.url), "utf8"));
  const file = await readFile(await bodyFile("thing", "standard", { bodiesDir, madeDir })), entities = new Map(scene.entities.map((entity) => [entity.id, entity])), had = { document: globalThis.document, fetch: globalThis.fetch, matchMedia: globalThis.matchMedia, warn: console.warn };
  const model = { raw: scene, get: (id) => entities.get(id) || null, ofKind: (kind) => scene.entities.filter((entity) => entity.kind === kind) }, asked = [];
  const names = (await readdir(new URL("../data/species/bodies/", import.meta.url))).filter((name) => name.endsWith(".json")).map((name) => name.slice(0, -5)), files = Object.fromEntries(names.flatMap((name) => ["standard", "fine"].map((grain, k) => [`bodies/${name}.${grain}.bin`, String(k).repeat(32)])));
  const pen = new Proxy({}, { get: (_, name) => (name === "getImageData" ? () => ({ data: new Uint8ClampedArray(4), width: 1, height: 1 }) : () => ({ width: 1 })), set: () => true });
  const page = { createElement: () => ({ getContext: () => pen }), getElementById: () => ({ getAttribute: () => "application/json", textContent: JSON.stringify({ format: "cells.visualizer.files@1", store: "/s/", files }) }) };
  // A renderer that draws nothing.
  const properties = new WeakMap(), renderer = {
    autoClear: true, info: { programs: [] }, toneMapping: 0, properties: { get: (thing) => properties.get(thing) ?? (properties.set(thing, {}), properties.get(thing)) }, getContext: () => ({ getExtension: () => ({}), isContextLost: () => false }),
    getPixelRatio: () => 1, getDrawingBufferSize: (into) => into.set(1500, 1000), getRenderTarget: () => null, getClearColor: (into) => into, getClearAlpha: () => 0, setClearColor() {}, setRenderTarget() {}, render() {}, compile() {}, initTexture() {}, clear() {},
  };
  globalThis.document = page;
  globalThis.fetch = async (address) => (asked.push(address), { ok: !address.includes("broken"), status: 404, arrayBuffer: async () => file.buffer.slice(file.byteOffset, file.byteOffset + file.length) });
  console.warn = () => {};
  globalThis.matchMedia = () => ({ matches: false });
  try {
    const { Bodies, ringOn, ringSays, roundOn } = await import("../src/lenses/body_stops.js"), { CellLens } = await import("../src/lenses/cell.js"), { apart, drawnOn, viewOf, whole } = await import("../src/lenses/body_words.js"), { UNDER } = await import("../src/lenses/outline_parts.js"), { hasStages, speciesAt } = await import("../src/scene/life_stages.js"), { lookNumbers } = await import("../src/core/materials.js"), THREE = await import("three");
    assert.ok(names.length >= 6);
    // The ring is round on any skin, and lies as it does: level on a level one, aslant on a slope, and over a bump as if it were none.
    for (const [height, slope] of [[() => 4, 0], [(turn) => 4 + 50 * Math.cos(turn - 1), 0.5], [(turn) => (Math.abs(turn - 3) < 0.4 ? 60 : 0), null]]) {
      const ring = roundOn(height, 100).map((point) => new THREE.Vector3(...point)), middle = ring.reduce((sum, point) => sum.add(point), new THREE.Vector3()).divideScalar(ring.length), across = ring.map((point) => point.distanceTo(middle)), heights = ring.map(({ y }) => y);
      assert.ok(Math.max(...across) - Math.min(...across) < 1e-6 && Math.abs(across[0] - 100) < 1e-6);
      if (slope !== null) assert.ok(Math.abs((Math.max(...heights) - Math.min(...heights)) / 2 - (100 * slope) / Math.hypot(1, slope)) < 0.1 && Math.abs(middle.y - 5) < 1e-6);
    }
    for (const id of names) {
      const camera = new THREE.PerspectiveCamera(34, 1.5, 0.1, 5e7), stage = { canvas: { ownerDocument: page }, level: "standard", numbers: lookNumbers(), palette: { dark: false }, look: { on: () => true }, scene: new THREE.Scene(), sky: new THREE.HemisphereLight(), camera, renderer, beforeDraw: new Set(), width: 1500, height: 1000, invalidate() {}, meanwhile(pieces) { const turn = () => { for (const until = performance.now() + 5; performance.now() < until; ) if (pieces.next().done) return; timer = setTimeout(turn); }; let timer = setTimeout(turn); const off = () => clearTimeout(timer); this.lose = () => (off(), (off.gone = true)); return off; }, rig: { distance: 1, limits: {}, view() { return { target: new THREE.Vector3(), distance: this.distance, azimuth: this.azimuth, polar: this.polar }; } } };
      const lens = Object.assign(Object.create(CellLens.prototype), {
        active: true, stage, model, root: new THREE.Group(), zones: [], byEntity: new Map(), sceneryLooks: new Map(), colourBy: "biology", sizeMode: "schematic", dustFade: 1, runs: new Map(), pictureWeight: 1, capabilityByPart: new Map(model.ofKind("capability").map((entity) => [entity.part, entity])), leftOut: new Set(),
        flux: { flowing: false, build() {}, clear() {} }, machine: { open: false, fade: 0, clear() {} }, stagePlayer: { playing: false }, labels: { blocked: () => [{ left: 0, top: 0, right: 280, bottom: 1000 }], setText: (label, text) => Object.assign(label, { text }) }, finery: { ground() {}, clear() {}, inkOf: () => 1 }, file: scene.species.find((species) => species.id === id),
      });
      const stages = hasStages(lens.file), show = (at) => { lens.species = stages ? speciesAt(lens.file, at) : lens.file; lens.clear(); lens.plan(); lens.build(); };
      lens.bodies = new Bodies(lens);
      show(stages ? lens.file.stages.list.at(-1).id : null);
      const write = (name, item) => lens.zones.find((zone) => zone.name === name).labels.push({ ...item, width: 7 * item.text.length, height: 18 });
      lens.bodies.label(lens.labels, write);
      const { bodies } = lens, draw = () => { for (const callback of stage.beforeDraw) callback(); }, distanceOf = (stop) => lens.stopView(lens.currentStops.find((one) => one.id === stop)).distance;
      const go = (distance) => { stage.rig.distance = distance; camera.position.set(0, distance, distance); camera.updateMatrixWorld(); for (const zone of lens.zones) zone.fade = lens.reachOf(zone); bodies.fades(); draw(); };
      const ready = async () => { for (let k = 0; k < 400 && !bodies.stands; k++) await new Promise((resolve) => setTimeout(resolve, 5)); };
      const seen = () => ({ figure: Boolean(bodies.figure?.group.visible), outline: bodies.stops.map(({ outline }) => outline.drawn.some((object) => object.visible)) });
      asked.length = 0;
      go(distanceOf("cell"));
      assert.deepEqual([asked, seen().figure], [[], false], `${id}: at the cell nothing is asked for before the page rests`);
      go(distanceOf("organ"));
      assert.deepEqual(seen(), { figure: false, outline: [true, true] }, `${id}: the outline until it has come`);
      // The card is lost under it, twice: begun anew at the next picture.
      for (let k = 0; k < 2; k++) { await new Promise((resolve) => setTimeout(resolve, 8)); stage.lose(); bodies.fades(); }
      await ready();
      assert.ok(bodies.stands && asked.length === 1 && asked[0].endsWith(`${id}.standard.bin`), `${id}: ${asked}`);
      while (bodies.update(100));
      // Gone to a finer level and back before that was made: nobody waits for its shape any more.
      stage.level = "high";
      bodies.wake();
      const waited = [...waits.names];
      stage.level = "standard";
      bodies.wake();
      assert.deepEqual([waited, waits.names], [["the shape of a body"], []], id);
      for (const level of ["standard", "high", "film"]) {
        stage.level = level;
        bodies.settle();
        for (let k = 0; k < 400 && bodies.figure.worn.level !== level; k++) await new Promise((resolve) => setTimeout(resolve, 5));
        assert.equal(bodies.figure.worn.level, level);
        // From the sheet outward there is always something: the figure stands before the sheet has gone, with its ring.
        const [from, to] = lens.ranges.tissue.out, far = distanceOf("organism");
        for (let distance = from; distance < 1.2 * far; distance *= 1.3) {
          go(distance);
          assert.ok(lens.reachOf(lens.zones.find(({ name }) => name === "tissue")) + bodies.depth() > 0.6, `${id} at ${level}: hardly anything is seen ${distance} µm away`);
          assert.ok(bodies.group.visible && bodies.ring.ink.material.opacity > 0.99);
        }
        go(far);
        assert.ok(to < far && bodies.near < 0.01 && seen().outline.every((there) => !there), `${id} at ${level}: ${JSON.stringify([to, far, bodies.near, bodies.here, seen(), bodies.range, lens.ranges.organism])}`);
        go(distanceOf("organ"));
        assert.ok(bodies.near > 0.9 && bodies.depth() > 0.99, `${id}: ${bodies.near}`);
        for (const { name, own, pressed } of bodies.stops) if (own) assert.ok(pressed.group.visible && pressed.group.userData.pick === `scale.${name}` && pressed.shape === bodies.figure.worn.shape, `${id} ${name}: what is pressed is what is seen`);
      }
      assert.equal(asked.length, 2, `${id}: High and Film are drawn from one file: ${asked}`);
      // The view left: the figure keeps what it wears but for its large pictures, and its first picture on the way back is whole. Of Standard's choice meanwhile it keeps nothing above that.
      const { figure } = bodies, { worn, shade } = figure;
      assert.ok(shade.target && worn.span.stop.width > 4, id);
      bodies.leave();
      assert.ok(figure.worn === worn && figure.dresses.size === 3 && !shade.target && worn.span.stop.width === 4, `${id}: left`);
      bodies.settle();
      draw();
      assert.ok(figure.worn === worn && shade.target && !shade.due && worn.span.stop.width > 4, `${id}: back`);
      // Where the cell is come back to, its lamps are drawn before it is seen.
      bodies.leave();
      go(distanceOf("cell"));
      for (let k = 0; k < 400 && figure.left; k++) await new Promise((resolve) => setTimeout(resolve, 5));
      assert.ok(shade.target && !shade.due && worn.span.stop.width === 4, `${id}: ahead`);
      go(distanceOf("organ"));
      bodies.leave();
      bodies.letGo();
      assert.deepEqual([[...figure.dresses.values()].map(({ level }) => level), figure.shade], [["standard"], null], id);
      bodies.settle();
      for (let k = 0; k < 400 && figure.worn?.level !== "film"; k++) await new Promise((resolve) => setTimeout(resolve, 5));
      // Beside the page's cards a body stands whole, and an organ as far as it can without giving way to the body; where they cover nothing, a stop has its own place.
      const own = { ...stage, aspect: camera.aspect }, spoken = new Set(), plain = (name) => lens.stopView.call({ stage }, lens.currentStops.find((one) => one.id === name));
      for (const [width, height, right] of [[1280, 800, 0], [1920, 1080, 0], [1100, 800, 392], [1280, 800, 392], [1440, 900, 392], [1000, 700, 392]]) {
        Object.assign(stage, { width, height, insets: { right, bottom: 0 }, cardsLeft: 268 });
        camera.aspect = width / height;
        for (const stop of bodies.stops) {
          const { name, outline, zone } = stop;
          const at = lens.stopView(lens.currentStops.find((one) => one.id === name)), { seen } = viewOf(at, camera.fov, width, height, stage.insets), back = at.distance / plain(name).distance;
          const across = outline.sketch.filter(({ lines, weight }) => lines && weight === UNDER).flatMap(({ lines, by }) => Array.from({ length: lines.length / 3 }, (_, i) => seen([0, 1, 2].map((k) => lines[3 * i + k] + by[k]))[0]));
          const from = across.reduce((least, x) => Math.min(least, x), Infinity), to = across.reduce((most, x) => Math.max(most, x), -Infinity), said = `${id} ${name} at ${width}, ${right}: ${[from, to].map(Math.round)}, x${back.toFixed(2)}`;
          // What is said of the ring stays true where a stop had to stand farther back.
          bodies.roomOf(stop, stop.said.outline);
          const says = ringSays(stop.level.sheet_mark.note, lens.sheet.reach * lens.u, bodies.perPixel(at.distance));
          assert.equal(stop.said.outline.ring.text, says, said);
          spoken.add(`${id} ${name}: ${/not to scale/.test(says)}`);
          if (width === 1000) continue; // a room too small for all of a body
          if (name === "organism") assert.ok(from > 268 && to < width - right, said);
          else assert.ok(back === 1 || (back <= 1.2501 && lens.reachOf(zone, at.distance) > 0.99), said);
          if (!right && width === 1920) assert.ok(back === 1 && at.target.equals(plain(name).target), said);
        }
      }
      Object.assign(stage, { width: own.width, height: own.height, insets: own.insets, cardsLeft: own.cardsLeft });
      camera.aspect = own.aspect;
      // The way in leads to the cells, where the ring is, from a body's middle and from an organ's, by the wheel and in a flight, and the way out back to the body: they never leave the window.
      const rig = new OrbitRig(camera, { style: {}, addEventListener() {} }, () => {}), cells = () => (camera.updateMatrixWorld(), new THREE.Vector3().project(camera)), inside = (said) => { const { x, y } = cells(); assert.ok(Math.max(Math.abs(x), Math.abs(y)) < 0.92, `${id}, ${said}: the cells at ${x.toFixed(2)}, ${y.toFixed(2)}`); };
      Object.assign(rig, { limits: { minDistance: 0.03, maxDistance: lens.maxDistance, minPolar: 0.1, maxPolar: 2.35 }, scales: () => lens.wayIn() });
      const { home, near, middle, far } = lens.wayIn(), viewOfStop = (name) => lens.stopView(lens.currentStops.find((one) => one.id === name));
      for (const sizes of Object.keys(lens.cells).reverse()) for (const { name } of bodies.stops) {
        lens.sizeMode = sizes;
        const from = viewOfStop(name);
        rig.setView(from);
        inside(name);
        let steps = 0;
        for (; rig.distance > near; steps++) (rig.zoom(0.85), rig.apply(), inside(`${steps + 1} in from ${name}`));
        assert.ok(steps < 62 && rig.target.distanceTo(home) < 0.03 * rig.distance, `${id}: ${steps} steps in from ${name}, ${rig.target.distanceTo(home)} µm aside`);
        assert.deepEqual([rig.azimuth, rig.polar], [from.azimuth, from.polar], "turned by nobody");
        for (; rig.distance < far; ) (rig.zoom(1 / 0.85), rig.apply(), inside(`out again to ${rig.distance}`));
        assert.ok(rig.target.distanceTo(middle) < 0.03 * far, `${id}: back out, the body is ${rig.target.distanceTo(middle)} µm aside`);
        for (const [one, other] of [[name, "cell"], ["cell", name], ["tissue", name], ["organ", "organism"], ["organism", "organ"]]) {
          rig.setView(viewOfStop(one));
          rig.flyTo(viewOfStop(other), 1700);
          while (rig.flight) (rig.update(50), inside(`in flight from ${one} to ${other}`));
          assert.ok(rig.target.distanceTo(viewOfStop(other).target) < 1e-6 * rig.distance, `${id}: from ${one} to ${other}`);
        }
      }
      // An aim moved by hand just outside the sheet does not jump; nearer than the sheet's stop, and in a view that says nothing of it, only the distance changes.
      const { x } = home, aside = near / 3;
      for (const [distance, scales, most] of [[1.1 * near, rig.scales, 0.45 * aside], [near, rig.scales, 0], [far, null, 0]]) {
        rig.scales = scales;
        rig.setView({ target: home.clone().setX(x + aside), distance });
        rig.zoom(0.85);
        assert.ok(Math.abs(rig.target.x - x - aside) <= most && Math.abs(rig.distance / distance - 0.85) < 1e-9, `${id}: ${distance}, ${rig.target.x - x} of ${aside}`);
      }
      if (id === "thalecress") assert.ok(spoken.has(`${id} organism: true`) && spoken.has(`${id} organism: false`), "a plant's ring is to scale in a large window and not in a small one");
      // The words are given places as the stop is come to, and others once the figure has been turned and stands still.
      const { said: { figure: said } } = bodies.stops.find(({ name }) => name === "organ"), placed = async (from) => { for (let k = 0; k < 400 && !(said.of && !said.laying && (said.from?.azimuth ?? null) === from); k++) await new Promise((resolve) => setTimeout(resolve, 5)); return said.of && !said.laying && [...said.what, said.ring].filter(Boolean).map(({ anchor }) => anchor.toArray().map(Math.round).join()).join(" "); };
      const { azimuth, polar } = lens.stopView(lens.currentStops.find((one) => one.id === "organ")), first = await placed(null), turned = azimuth + 1.2;
      Object.assign(stage.rig, { azimuth: turned, polar });
      draw();
      const rested = !bodies.laying;
      bodies.stilled();
      assert.ok(rested && bodies.laying, `${id}: words on their way are said to be`);
      const then = await placed(turned);
      draw();
      assert.ok(!bodies.laying, `${id}: and their line stands with them`);
      assert.ok(first && then && first !== then, `${id}: ${first} | ${then}`);
      // What is said of the ring is how it is drawn at that stop.
      for (const { name, level } of bodies.stops) {
        const sheet = lens.sheet.reach * lens.u, perPixel = bodies.perPixel(distanceOf(name));
        assert.equal(/not to scale/.test(ringSays(level.sheet_mark.note, sheet, perPixel)), ringOn(sheet, perPixel) > sheet, `${id} ${name}`);
      }
      // A colour that says a status, and a stage of life without a figure: the outline, at once.
      lens.colourBy = "status";
      draw();
      assert.deepEqual(seen(), { figure: false, outline: [true, true] }, `${id}: a status is said by the outline`);
      assert.ok(bodies.stops.every(({ pressed }) => !pressed?.group.visible), `${id}: and pressed there`);
      // The outline's words stand off its lines and its ring, clear of the card and of each other, with a line from the ring to what is said of it; and so on a page that has no figure.
      const outlined = async (at) => {
        for (const stop of at.stops) {
          const { outline: words, figure } = stop.said, all = [...words.what, words.ring];
          go(distanceOf(stop.name));
          for (let k = 0; k < 400 && (!words.of || words.laying); k++) await new Promise((resolve) => setTimeout(resolve, 5));
          draw();
          const view = viewOf(at.viewAt(stop), camera.fov, stage.width, stage.height), lines = whole(drawnOn(stop.outline.sketch.filter((one) => one.lines), view.seen, stage.width, stage.height)), radius = at.ring.radius / at.perPixel(distanceOf(stop.name)), [x, y] = view.seen([0, 0, 0]);
          const boxes = all.map(({ anchor, width, height }) => { const [middle, bottom] = view.seen(anchor.toArray()); return { left: middle - width / 2, right: middle + width / 2, top: bottom - height, bottom }; }), taken = [{ left: 0, top: 0, right: 280, bottom: stage.height }, { left: x - radius, right: x + radius, top: y - radius, bottom: y + radius }];
          boxes.forEach((box, i) => {
            assert.equal(lines.sum(box), 0, `${id} ${stop.name}: "${all[i].text}" lies on the outline`);
            assert.ok([...taken, ...boxes.slice(0, i)].every((other) => box.right <= other.left || other.right <= box.left || box.bottom <= other.top || other.bottom <= box.top), `${id} ${stop.name}: "${all[i].text}" lies on something`);
          });
          assert.ok(all.every(({ hidden }) => !hidden) && !figure?.what.some(({ hidden }) => !hidden) && at.leader.visible && at.saying() === words && !at.laying, `${id} ${stop.name}: they show, and their line`);
          // What the page then puts over them, as a flux its statement, sends them elsewhere once the camera stands still.
          const over = words.plates[0];
          lens.labels.under = () => [over];
          at.stilled();
          assert.ok(at.laying, `${id} ${stop.name}: covered words are placed again`);
          for (let k = 0; k < 400 && words.laying; k++) await new Promise((resolve) => setTimeout(resolve, 5));
          assert.ok(words.plates.length && words.plates.every((plate) => apart(plate, over, 0)), `${id} ${stop.name}: clear of what covered them`);
          at.stilled();
          assert.ok(!words.laying, `${id} ${stop.name}: and there they stay`);
          delete lens.labels.under;
        }
      };
      await outlined(bodies);
      go(distanceOf("organism"));
      lens.colourBy = "biology";
      draw();
      assert.ok(seen().figure);
      const other = stages && lens.file.stages.list.find((one) => speciesAt(lens.file, one.id)?.levels?.some((level) => level.id === "organism") && one.id !== lens.file.stages.list.at(-1).id);
      if (other) {
        show(other.id);
        go(distanceOf("organism"));
        assert.ok(!bodies.stands && !seen().figure && !lens.root.children.some((child) => child === bodies.figure?.group && child.visible), `${id}: ${other.id}`);
        show(lens.file.stages.list.at(-1).id);
        go(distanceOf("organism"));
        assert.ok(bodies.stands && seen().figure, `${id}: back to the last stage, its figure is at hand`);
      }
      if (id === names[0]) {
        stage.canvas = { ownerDocument: { getElementById: () => null } };
        lens.bodies = new Bodies(lens);
        show(stages ? lens.file.stages.list.at(-1).id : null);
        lens.bodies.label(lens.labels, write);
        const before = asked.length;
        await outlined(lens.bodies);
        assert.ok(lens.bodies.figure === null && asked.length === before, "without a figure's file none is asked for");
        lens.bodies.dispose();
      }
      lens.active = false;
      bodies.dispose();
    }
  } finally {
    Object.assign(globalThis, { fetch: had.fetch, matchMedia: had.matchMedia });
    if (had.document === undefined) delete globalThis.document;
    else globalThis.document = had.document;
    console.warn = had.warn;
    await done();
  }
});
