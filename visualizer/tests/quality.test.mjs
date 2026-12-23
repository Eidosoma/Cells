// The quality levels (src/core/quality.js; docs/FLUX_AND_LOOK.md, "Quality levels"): their rules with made-up facts and
// frame times, the light and the shadows a level lays over a view, and the grounds it may stand on. No browser and no
// graphics card: what the levels look like is not tested here.
//
//   node --test tests/quality.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { ROOT } from "../tools/lib/build_page.mjs";
import { LEVELS, GRADES, GROUNDS, RULES, CHOICES, Quality, ruledOut, pixelsFor, contactFor } from "../src/core/quality.js";
import { GpuTimer } from "../src/core/gpu_timer.js";
import { finer, finerTimes } from "../src/core/finer.js";
import { Look } from "../src/core/look.js";
import { lookNumbers } from "../src/core/materials.js";
import { Stage } from "../src/core/stage.js";
import { fitShadow, keepSun } from "../src/core/shadow.js";
import { MACHINES_LEVELS, Finery } from "../src/lenses/machines_levels.js";

const text = (file) => readFileSync(path.join(ROOT, file), "utf8");

test("Standard is drawn with the pixels it always was; the levels above it with more, and never with more than a very large window can bear", () => {
  for (const [ratio, was] of [[undefined, 1], [0.5, 0.5], [1, 1], [1.5, 1.5], [2, 2], [3, 2]]) for (const [w, h] of [[390, 844], [1400, 900], [3840, 2160]]) assert.equal(pixelsFor("standard", ratio, w, h), was);
  for (const level of LEVELS.slice(1)) {
    const { least, most, total } = GRADES[level].pixels;
    assert.equal(pixelsFor(level, 1, 1400, 900), least, level);
    assert.equal(pixelsFor(level, 4, 390, 844), most, level);
    const large = pixelsFor(level, 2, 3840, 2160);
    assert.ok(large >= 1 && large * large * 3840 * 2160 <= Math.max(total, 3840 * 2160) * 1.0001, `${level}: ${large}`);
  }
  assert.equal(pixelsFor("no such level", 3, 1400, 900), 2);
});

test("the grounds: each a little darker than the last in both themes, and the page's words on them read", () => {
  const css = text("src/page.css"), blocks = css.split("--is-dark:");
  const light = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((sum, v, at) => sum + v * [0.2126, 0.7152, 0.0722][at], 0);
  const token = (block, name) => block.match(new RegExp(`--${name}: (#[0-9a-f]{6});`))[1];
  const contrast = (a, b) => (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
  const styles = text("src/ui/styles.js");
  for (const block of blocks.slice(0, 3)) {
    let last = [light(token(block, "bg")), light(token(block, "bg-glow"))];
    const ink = light(token(block, "fg"));
    for (const name of GROUNDS.slice(1)) {
      const now = [light(token(block, `ground-${name}`)), light(token(block, `ground-${name}-glow`))];
      assert.ok(now[0] < last[0] && now[1] < last[1], `${name}: darker than the one before`);
      for (const ground of now) assert.ok(contrast(ink, ground) >= 4.5, `${name}: ${contrast(ink, ground)}`);
      assert.match(styles, new RegExp(`data-ground="${name}"\\] \\{ --ground: var\\(--ground-${name}\\)`));
      last = now;
    }
  }
  assert.match(styles, /\.stage \{ position: absolute; inset: 0; background: radial-gradient\(ellipse 75% 70% at 50% 46%, var\(--bg-glow\), var\(--bg\) 78%\); \}/, "the page's own ground is as it was");
});

test("the sun's shadow holds the room looked at and what stands between it and the sun, and all that was changed is given back", () => {
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  sun.position.set(40, 90, 55);
  sun.shadow.mapSize.set(2048, 2048);
  const kept = () => JSON.stringify([sun.castShadow, sun.position, sun.target.position, sun.shadow.mapSize, sun.shadow.bias, sun.shadow.normalBias, sun.shadow.radius, sun.shadow.intensity, sun.shadow.autoUpdate, sun.shadow.camera.left, sun.shadow.camera.far]);
  const before = kept(), giveBack = keepSun(sun);
  const region = new THREE.Box3(new THREE.Vector3(-300, 0, -600), new THREE.Vector3(500, 200, -100)), scene = new THREE.Box3(new THREE.Vector3(-1500, -1, -1900), new THREE.Vector3(1500, 1000, 10));
  const direction = new THREE.Vector3(-1.6, 2.1, 1.95);
  let freed = 0;
  sun.shadow.map = { dispose: () => (freed += 1) };
  const across = fitShadow(sun, { region, scene, direction, map: 4096, soft: 0.003 });
  assert.equal(freed, 1, "a map of another size is made anew");
  assert.ok(sun.position.clone().sub(sun.target.position).normalize().distanceTo(direction.clone().normalize()) < 1e-9);
  // As three.js looks along the light: every corner of the room lies within the picture, every corner of the scene within its depth.
  const camera = sun.shadow.camera;
  camera.position.copy(sun.position);
  camera.lookAt(sun.target.position);
  camera.updateMatrixWorld(true);
  const corners = ({ min, max }) => [min.x, max.x].flatMap((x) => [min.y, max.y].flatMap((y) => [min.z, max.z].map((z) => new THREE.Vector3(x, y, z).project(camera))));
  for (const at of corners(region)) assert.ok(Math.abs(at.x) <= 1 + 1e-9 && Math.abs(at.y) <= 1 + 1e-9, JSON.stringify(at));
  for (const at of [...corners(region), ...corners(scene)]) assert.ok(Math.abs(at.z) <= 1 + 1e-9, JSON.stringify(at));
  assert.ok(across < 1100 && sun.shadow.radius > 10, "no more than the room, with a soft edge");
  giveBack();
  assert.equal(kept(), before);
});

test("the shelves' shadows are laid where the camera rests, fade over a change of place, and are drawn again only when something changes", () => {
  const sun = new THREE.DirectionalLight(0xffffff, 1.8), sky = new THREE.HemisphereLight(0xffffff, 0x9fb0c0, 1.3);
  sun.position.set(33, 120, 90);
  const rig = { target: new THREE.Vector3(0, 0, -40), distance: 186, instant: false };
  const bounds = { minX: -55, maxX: 55, minZ: -92, maxZ: 10, maxY: 9 }, far = { minX: -1540, maxX: 1540, minZ: -1937, maxZ: -397, maxY: 1000 };
  const shelf = { root: { visible: false }, layout: { bounds: far }, holders: new Map() };
  const lens = { root: new THREE.Group(), materials: {}, layout: { bounds }, shelf, stage: { level: "high", sun, sky, rig, camera: { fov: 34 }, width: 1400, height: 900, reducedMotion: false } };
  const finery = new Finery(lens), row = MACHINES_LEVELS.high;
  assert.deepEqual([finery.tick(16, true), finery.reach(5000, 186, 0.5), sun.castShadow], [false, 0.5, false], "at Standard it does nothing");
  finery.wear(row);
  finery.light({ sun: 1.8, sky: 1.3, dark: false });
  assert.deepEqual([sun.castShadow, sun.shadow.intensity], [true, 0]);
  let frames = 0;
  while (finery.tick(16, true)) assert.ok((frames += 1) < 60);
  assert.ok(sun.shadow.intensity === row.shadow.strength && frames >= 14, "it fades in, and then asks for no more frames");
  sun.shadow.needsUpdate = false; // as three.js leaves it once drawn
  rig.target.x += 3;
  assert.equal(finery.tick(16, true), false);
  assert.equal(sun.shadow.needsUpdate, false, "a turn or a small move draws no shadow again");
  // Out to the shelf: gone on the way, laid over the shelf where the camera comes to rest.
  Object.assign(rig, { target: new THREE.Vector3(0, 300, -1000), distance: 5091 });
  shelf.root.visible = true;
  for (let at = 0; at < 30; at++) finery.tick(16, false);
  assert.equal(sun.shadow.intensity, 0);
  frames = 0;
  while (finery.tick(16, true)) assert.ok((frames += 1) < 60);
  assert.ok(sun.shadow.intensity === row.shadow.strength && sun.shadow.needsUpdate && sun.shadow.camera.right > 1000);
  assert.ok(finery.reach(5091, 186, 0.5) > 60 && finery.reach(186, 186, 0.5) === 0.5, "contact shade reaches out with the camera, and at the bench as at Standard");
  finery.wear(null);
  assert.deepEqual([sun.castShadow, sun.shadow.mapSize.x, sun.shadow.intensity, sun.position.toArray()], [false, 512, 1, [33, 120, 90]]);
});

/** A quality with a made-up store and clock. `facts` is what the machine says of itself. */
function made({ kept = {}, driven = false, at = 1e12, refuses = false } = {}) {
  const shelf = new Map(Object.entries(kept).map(([key, value]) => [key, JSON.stringify(value)]));
  const store = () => {
    if (refuses) throw new Error("the browser keeps nothing");
    return { getItem: (key) => shelf.get(key) ?? null, setItem: (key, value) => shelf.set(key, value) };
  };
  const clock = { at }, quality = new Quality({ store, now: () => clock.at, driven });
  return { quality, clock, kept: () => JSON.parse(shelf.get("cells-quality") || "null") };
}
const CARD = { renderer: "ANGLE (A graphics card)", slow: false, floats: true, samples: 8, touch: false, side: 1080 };
/** So many frames of the same length; returns how often the page went down. */
const frames = (quality, milliseconds, count) => Array.from({ length: count }, () => quality.frame(milliseconds)).filter(Boolean).length;

test("what is ruled out: a browser with no graphics card, one that lacks what is needed, a phone, one that saves data, one a program drives", () => {
  assert.equal(ruledOut(CARD), null);
  assert.equal(ruledOut({ ...CARD, renderer: "Apple M1, or similar" }), null);
  for (const renderer of ["ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))", "llvmpipe (LLVM 17.0.6, 256 bits)", "Microsoft Basic Render Driver", "GDI Generic"]) assert.equal(ruledOut({ ...CARD, renderer }), "software", renderer);
  assert.deepEqual([{ slow: true }, { floats: false }, { samples: 2 }, { touch: true, side: 390 }, { saveData: true }, { driven: true }].map((fact) => ruledOut({ ...CARD, ...fact })), ["software", "lacking", "lacking", "phone", "saving", "driven"]);
  assert.equal(ruledOut({ ...CARD, touch: true, side: 1000 }), null, "a large screen pressed with a finger is no phone");
});

test("left to the page: Standard first, then High; down at once and for good where frames are slow; up to Film once, and only where the card's own time shows room", () => {
  assert.equal(RULES.measured, false, "no threshold has been measured: when one is, this row and the table's words change together");
  const { quality, kept, clock } = made();
  quality.open(null);
  assert.deepEqual([quality.level, quality.wondering, quality.says()], ["standard", true, null], "the first picture waits for nothing");
  assert.equal(frames(quality, 200, 200), 0, "nothing is judged at Standard: the look's own rule holds there");
  quality.meet(CARD);
  assert.deepEqual([quality.level, quality.says()], ["high", "Drawn at High."]);
  // Frames that keep up say nothing of room to spare: with no word from the card the page stays at High.
  assert.equal(frames(quality, 16.7, 500), 0);
  assert.equal(quality.level, "high");
  for (let at = 0; at < 200; at++) quality.drew(at % 2 ? 0 : NaN); // a timer that answers nothing
  assert.equal(quality.level, "high");
  for (let at = 0; at < 200; at++) quality.drew(RULES.roomMs + 1);
  assert.equal(quality.level, "high", "a card that is nearly full");
  for (let at = 0; at < RULES.roomFrames; at++) quality.drew(RULES.roomMs / 2);
  assert.deepEqual([quality.level, quality.timing], ["film", false], "room to spare: up, and the card is asked no more");
  // A hitch decides nothing; a window of slow frames does.
  frames(quality, 16.7, RULES.settle);
  for (let at = 0; at < 90; at++) quality.frame(at % 10 ? 16.7 : 400);
  assert.equal(quality.level, "film");
  assert.equal(frames(quality, 40, RULES.settle + RULES.window), 1);
  assert.deepEqual([quality.level, kept().down], ["high", { to: "high", at: clock.at }]);
  assert.match(quality.says(), /^Drawn at High: this device could not keep the picture moving smoothly at Film\.$/);
  for (let at = 0; at < 200; at++) quality.drew(1), quality.frame(8);
  assert.equal(quality.level, "high", "never back up after a step down");
  assert.equal(frames(quality, 40, 200), 1);
  assert.equal(quality.level, "standard");
  assert.equal(frames(quality, 5, 500) + frames(quality, 90, 500), 0, "from there the look's own steps go on");
  // Seconds a frame: judged by time, not after minutes.
  const crawl = made().quality;
  crawl.open();
  crawl.meet(CARD);
  assert.equal(frames(crawl, 3000, 6), 1);
  // The next visit starts where this one came down to, for a while.
  for (const [days, level] of [[1, "standard"], [RULES.rememberDays + 1, "high"], [-1, "high"]]) {
    const again = made({ kept: { "cells-quality": kept() }, at: clock.at + days * 86_400_000 }).quality;
    again.open();
    again.meet(CARD);
    assert.equal(again.level, level, `${days} days later`);
    if (level === "standard") assert.match(again.says(), /on an earlier visit/);
  }
});

test("chosen by hand: held whatever the frames take, with a note; kept for the next visit; the address wins and is not kept; a refused store holds it for the page", () => {
  const { quality, kept } = made();
  quality.open();
  quality.meet(CARD);
  assert.equal(quality.choose("best"), false);
  quality.choose("film");
  assert.deepEqual([quality.level, kept().choice, frames(quality, 90, 300), quality.level, quality.says()], ["film", "film", 0, "film", "The picture moves slowly at Film on this device."]);
  frames(quality, 12, 100);
  assert.equal(quality.says(), null, "no longer slow, no longer said");
  const next = (word, store = kept()) => {
    const again = made({ kept: { "cells-quality": store } });
    again.quality.open(word);
    assert.equal(again.quality.level, "standard", "the first picture is Standard by any choice");
    assert.equal(again.quality.wondering, again.quality.choice === "auto");
    again.quality.meet(again.quality.wondering ? CARD : null);
    return again;
  };
  assert.equal(next(null).quality.level, "film");
  const named = next("standard");
  assert.deepEqual([named.quality.level, named.kept().choice], ["standard", "film"], "the address's word is not kept");
  assert.equal(next("no such word").quality.level, "film");
  assert.equal(next(null, "nonsense").quality.level, "high");
  // A software browser, or a phone, stays at Standard by itself; a level chosen there by name is drawn.
  const poor = made().quality;
  poor.open();
  poor.meet({ ...CARD, renderer: "SwiftShader" });
  assert.deepEqual([poor.level, poor.says()], ["standard", "Drawn at Standard: this browser draws without a graphics card."]);
  poor.choose("high");
  assert.equal(poor.level, "high");
  poor.choose("auto");
  assert.equal(poor.level, "standard");
  const refused = made({ refuses: true }).quality;
  refused.open();
  refused.meet(CARD);
  assert.deepEqual([refused.choose("film"), refused.level, refused.keep({})], [true, "film", false]);
  // A lost context: Standard, until a level is chosen again.
  refused.lost();
  assert.deepEqual([refused.level, /was lost for a moment/.test(refused.says())], ["standard", true]);
  refused.choose("high");
  assert.deepEqual([refused.level, refused.says()], ["high", null]);
});

test("a browser that a program drives stays at Standard unless its address says otherwise, and every tool that starts one is such a program", () => {
  const pinned = made({ driven: true, kept: { "cells-quality": { choice: "film" } } }).quality;
  pinned.open(null);
  assert.deepEqual([pinned.choice, pinned.wondering], ["auto", false], "it reads no kept choice, and the machine is not looked at");
  pinned.meet(null);
  assert.deepEqual([pinned.level, pinned.says()], ["standard", null]);
  for (const [word, level] of [["high", "high"], ["film", "film"], ["auto", "high"]]) {
    const asked = made({ driven: true }).quality;
    asked.open(word);
    asked.meet(asked.wondering ? CARD : null);
    assert.equal(asked.level, level, word);
  }
  // Chrome says it is driven where it is started headless or with a debugging port of its own choosing (MDN, Navigator.webdriver).
  const files = ["tools", "tools/lib"].flatMap((folder) => readdirSync(path.join(ROOT, folder)).filter((name) => name.endsWith(".mjs")).map((name) => `${folder}/${name}`));
  const starts = files.filter((file) => /google-chrome/.test(text(file)) && /spawn\(/.test(text(file)));
  assert.ok(starts.length >= 15, `${starts.length} tools start a browser`);
  for (const file of starts) assert.ok(/"--headless=new"/.test(text(file)), `${file} must start its browser headless, or name a level in its address`);
});

test("every view's table of levels keeps within the budget of its level, and no table offers what Standard is", () => {
  for (const [view, table] of Object.entries({ machines: MACHINES_LEVELS })) {
    assert.deepEqual(Object.keys(table), LEVELS.slice(1), `${view}: what the page says is drawn is what it draws`);
    for (const [level, row] of Object.entries(table)) {
      assert.ok(level !== "standard" && LEVELS.includes(level), `${view}: ${level}`);
      if (row.ceiling) assert.ok(row.ceiling.draws <= GRADES[level].budget.draws && row.ceiling.triangles <= GRADES[level].budget.triangles, `${view} at ${level}`);
      assert.ok(!row.ground || GROUNDS.includes(row.ground));
    }
  }
  for (const [lower, higher] of [["standard", "high"], ["high", "film"]]) assert.ok(GRADES[higher].shadow > GRADES[lower].shadow && GRADES[higher].contact.samples > GRADES[lower].contact.samples && GRADES[higher].budget.triangles > GRADES[lower].budget.triangles);
  assert.equal(contactFor("standard", 1, 9999, 9999), 1);
  assert.equal(contactFor("standard", 0.5, 9999, 9999), 0.5);
  assert.equal(contactFor("film", 0, 1400, 900), 0, "off stays off");
});

test("the stage: a view opens at Standard, changes once the camera is still, goes down at once, and is Standard with the plain look", () => {
  const { quality } = made(), calls = [], table = { high: {} };
  const camera = new THREE.PerspectiveCamera();
  const stage = Object.assign(Object.create(Stage.prototype), {
    look: new Look(), quality, levels: null, level: "standard", levelListeners: new Set([(level) => calls.push(level)]), shownAbove: new WeakSet(), waiting: null, stillFor: 0, cover: null, warming: null,
    camera, rig: { instant: false, pointers: new Map() }, reducedMotion: true, width: 1400, height: 900, fit: {}, finish: null, numbers: lookNumbers(), afterRender: new Set(),
    renderer: { ratio: 1, getPixelRatio() { return this.ratio; }, setPixelRatio(ratio) { this.ratio = ratio; } }, invalidate() {}, facts: () => CARD,
  });
  stage.look.onChange(() => stage.applyLook());
  quality.onChange(() => stage.applyLook());
  const had = { idle: globalThis.requestIdleCallback, window: globalThis.window };
  let idle = null;
  globalThis.requestIdleCallback = (callback) => (idle = callback);
  globalThis.window = { devicePixelRatio: 1 };
  try {
    quality.open();
    stage.dress({ rich: true });
    stage.watchLevel(16);
    assert.equal(idle, null, "a view with Standard alone: the machine is not looked at");
    stage.dress({ rich: true }, table);
    stage.watchLevel(16);
    idle();
    assert.deepEqual([quality.level, stage.level, stage.waiting, stage.settled], ["high", "standard", "high", false]);
    // Turned meanwhile: the change waits for the camera to be still.
    for (let at = 0; at < 40; at++) {
      camera.position.x += 1;
      assert.equal(stage.watchLevel(16), true);
    }
    assert.equal(stage.level, "standard");
    let count = 0;
    while (stage.watchLevel(16)) assert.ok((count += 1) < 40);
    assert.ok(count >= 10);
    assert.deepEqual([stage.level, stage.waiting, stage.renderer.ratio, stage.settled, calls], ["high", null, GRADES.high.pixels.least, true, ["high"]]);
    // Film reached where the view has no Film: it stays at the highest it has.
    quality.reach("film");
    assert.deepEqual([stage.level, stage.waiting], ["high", null]);
    // Another view, and back: that view opens where it was, without being called back.
    stage.dress({ rich: false });
    assert.deepEqual([stage.level, stage.renderer.ratio], ["standard", 1]);
    stage.dress({ rich: true }, table);
    assert.deepEqual([stage.level, calls.length], ["high", 1]);
    // The plain look is Standard, at once.
    stage.look.choose("plain");
    assert.deepEqual([stage.level, calls], ["standard", ["high", "standard"]]);
    stage.look.choose("rich");
    stage.rig.instant = true; // transitions off: no wait
    stage.watchLevel(16);
    assert.equal(stage.level, "high");
    // Slow frames while it moves: down in the same frame.
    quality.reach("high");
    assert.equal(frames(quality, 60, 60), 1);
    assert.deepEqual([stage.level, stage.waiting], ["standard", null]);
  } finally {
    for (const [key, value] of [["requestIdleCallback", had.idle], ["window", had.window]]) if (value === undefined) delete globalThis[key]; else globalThis[key] = value;
  }
});

test("a finer round shape is the same shape: made by its own parameters, and never one that was changed after it was made", () => {
  const ball = new THREE.SphereGeometry(0.5, 8, 6);
  assert.deepEqual([finerTimes(ball, 1), finerTimes(ball, 100, 60_000), finerTimes(ball, 5000), finerTimes(new THREE.BoxGeometry(1, 1, 1)), finerTimes(new THREE.SphereGeometry(1, 128, 64))], [4, 2, 0, 0, 0]);
  const smooth = finer(ball, 4), at = new THREE.Vector3();
  assert.equal(smooth.parameters.widthSegments, 32);
  for (let index = 0; index < smooth.attributes.position.count; index++) assert.ok(Math.abs(at.fromBufferAttribute(smooth.attributes.position, index).length() - 0.5) < 1e-6);
  for (const changed of [new THREE.SphereGeometry(0.5, 8, 6).scale(2, 1, 1), new THREE.CapsuleGeometry(1, 2, 4, 8).rotateZ(1)]) assert.equal(finer(changed, 2), null);
  const cut = finer(new THREE.SphereGeometry(1, 36, 20, 1, 4), 2);
  assert.deepEqual([cut.parameters.phiStart, cut.parameters.phiLength], [1, 4]);
});

test("the card's own timer: one frame at a time, and a void answer is none", () => {
  let ready = false, disturbed = false, nanoseconds = 4_000_000;
  const gl = {
    QUERY_RESULT_AVAILABLE: 1, QUERY_RESULT: 2, open: 0, made: 0, isContextLost: () => false, getExtension: (name) => (name === "EXT_disjoint_timer_query_webgl2" ? { TIME_ELAPSED_EXT: 3, GPU_DISJOINT_EXT: 4 } : null),
    createQuery() { this.made += 1; return {}; }, beginQuery() { this.open += 1; }, endQuery() { this.open -= 1; }, deleteQuery() {}, getParameter: () => disturbed, getQueryParameter: (_, what) => (what === 1 ? ready : nanoseconds),
  };
  const timer = new GpuTimer(gl), draw = () => (timer.begin(), timer.end());
  draw();
  draw();
  assert.deepEqual([gl.made, gl.open, timer.read()], [1, 0, null], "while one is asked for, no other is");
  ready = true;
  assert.equal(timer.read(), 4);
  draw();
  disturbed = true;
  assert.equal(timer.read(), null);
  assert.equal(new GpuTimer({ getExtension: () => null }).available, false);
});

test("the switch stands beside the look's, on a view with levels, and says what is drawn", () => {
  const viewer = text("src/ui/viewer.js");
  assert.match(viewer, /this\.stage\.quality\.open\(query\.get\("quality"\)\)/);
  assert.match(viewer, /this\.segmented\("Graphics", CHOICES, quality\.choice, \(word\) => this\.setQuality\(word\)\)/);
  assert.deepEqual(CHOICES.map(([, name]) => name), ["Auto", "Standard", "High", "Film"]);
  const styles = text("src/ui/styles.js");
  for (const rule of [/\.graphics-switch \.seg button \{[^}]*font-size: (\d+)px/, /\.graphics-note \{[^}]*font-size: (\d+)px/]) assert.ok(Number(rule.exec(styles)[1]) >= 12);
});
