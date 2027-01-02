// The quality levels (src/core/quality.js; docs/FLUX_AND_LOOK.md, "Quality levels"): their rules with made-up facts and
// frame times, the light and the shadows a level lays over a view, and the grounds it may stand on. No browser and no
// graphics card: what the levels look like is not tested here.
//
//   node --test tests/quality.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { setFlagsFromString } from "node:v8";
import * as THREE from "three";
import { ROOT } from "../tools/lib/build_page.mjs";
import { LEAST, declaredSizes } from "../tools/lib/seen_text.mjs";
import { LEVELS, GRADES, GROUNDS, RULES, CHOICES, Quality, ruledOut, pixelsFor, contactFor } from "../src/core/quality.js";
import { GpuTimer } from "../src/core/gpu_timer.js";
import { OrbitRig } from "../src/core/controls.js";
import { finer, finerTimes } from "../src/core/finer.js";
import { Decoration, Look } from "../src/core/look.js";
import { lookNumbers } from "../src/core/materials.js";
import { Stage } from "../src/core/stage.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { LATER, PIECES_MS, sheetOf, shadersOf } from "../src/core/making.js";
import { fitShadow, keepSun } from "../src/core/shadow.js";
import { hazeBetween, liquidOf, WATER } from "../src/core/liquid.js";
import { waits } from "../src/core/waits.js";
import { Bodies } from "../src/lenses/body_stops.js";
import { CELL_LEVELS, CellFinery } from "../src/lenses/cell_levels.js";
import { SPEEDS, Living, lengthWords, livingAsked, timeWords } from "../src/lenses/cell_living.js";
import { Crowd, Walkers } from "../src/lenses/cell_walk.js";
import { Field, ORDER } from "../src/lenses/cell_field.js";
import { lampsOf, surfacesOf } from "../src/lenses/body_finish.js";
import { Pace, Road, besides, counted } from "../src/lenses/cell_road.js";
import { SheetFinery } from "../src/lenses/sheet_levels.js";
import { turns } from "../src/lenses/cell_dress.js";
import { CellLens } from "../src/lenses/cell.js";
import { showZone } from "../src/lenses/cell_dress.js";
import { proteinKey, proteinPanel } from "../src/lenses/protein_words.js";
import { MACHINES_LEVELS, Finery } from "../src/lenses/machines_levels.js";
import { PROTEINS_LEVELS } from "../src/lenses/proteins_levels.js";

setFlagsFromString("--allow-natives-syntax");
/** Whether V8 holds two things as of one kind: its own word. */
const sameKind = new Function("one", "other", "return %HaveSameMap(one, other)");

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
  // The planks and the bench's floor (machines_levels.js, room): the figure of the bench's scale is written on them in the ink, out of a shadow.
  for (const { room } of Object.values(MACHINES_LEVELS)) for (const [block, theme] of [[blocks[0], "light"], [blocks[1], "dark"], [blocks[2], "dark"]]) assert.ok(contrast(light(token(block, "fg")), light(room[theme])) >= 4.5, `${theme}: ${contrast(light(token(block, "fg")), light(room[theme]))}`);
  // The liquid's ground (src/core/liquid.js): the page's words read on it too, and it is lighter above.
  for (const block of blocks.slice(0, 3)) {
    const [low, high] = [light(token(block, "ground-liquid")), light(token(block, "ground-liquid-glow"))];
    assert.ok(high > low && Math.min(contrast(light(token(block, "fg")), low), contrast(light(token(block, "fg")), high)) >= 4.5);
  }
  // The Cell view's deep ground, and the deeper one of Film's figures of organs and bodies: no one ink reads on all of it, so each word on it has a plate, of the page's own ground (24 December 2026: "Generic cell" nearly vanished, notes stood at 2.4).
  const [, plated, plate] = styles.match(/\.frame:is\(\[data-ground="deep"\], \[data-ground="deeper"\]\) :is\(([^{]*)\) \{ --plate: color-mix\(in srgb, var\(--bg\) (\d+)%, transparent\); color: var\(--fg\)/), notes = Number(styles.match(/\n\.look-note \{[^}]*var\(--bg\) (\d+)%/)[1]);
  for (const word of [".brand", ".label-note", ".hint", ".species-state"]) assert.ok(plated.includes(word), word);
  for (const block of blocks.slice(0, 3)) {
    const over = (share, ground) => light(`#${[1, 3, 5].map((at) => Math.round([token(block, "bg"), ground].reduce((sum, hex, own) => sum + parseInt(hex.slice(at, at + 2), 16) * (own ? 1 - share : share), 0)).toString(16).padStart(2, "0")).join("")}`);
    for (const name of ["deep", "deeper"]) for (const part of ["", "-mid", "-glow"]) for (const share of [plate, notes, 66]) assert.ok(contrast(light(token(block, "fg")), over(share / 100, token(block, `ground-${name}${part}`))) >= 4.5, `${name}${part}, a plate of ${share}%`);
    for (const part of ["", "-mid"]) assert.ok(light(token(block, `ground-deeper${part}`)) < light(token(block, `ground-deep${part}`)), `deeper${part}`);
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
/** So many windows' frames of the same length, the card telling its own time for each, as a browser with a timer does; returns how often the page went down. */
const told = (quality, milliseconds, card, windows = 4) => {
  quality.timer = true;
  return Array.from({ length: RULES.settle + windows * RULES.window }, () => (quality.drew(card), quality.frame(milliseconds))).filter(Boolean).length;
};

test("what is ruled out: a browser with no graphics card, one that lacks what is needed, a phone, one that saves data, one a program drives", () => {
  assert.equal(ruledOut(CARD), null);
  assert.equal(ruledOut({ ...CARD, renderer: "Apple M1, or similar" }), null);
  for (const renderer of ["ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))", "llvmpipe (LLVM 17.0.6, 256 bits)", "Microsoft Basic Render Driver", "GDI Generic"]) assert.equal(ruledOut({ ...CARD, renderer }), "software", renderer);
  assert.deepEqual([{ slow: true }, { floats: false }, { samples: 2 }, { touch: true, side: 390 }, { saveData: true }, { driven: true }].map((fact) => ruledOut({ ...CARD, ...fact })), ["software", "lacking", "lacking", "phone", "saving", "driven"]);
  assert.equal(ruledOut({ ...CARD, touch: true, side: 1000 }), null, "a large screen pressed with a finger is no phone");
});

test("left to the page: Standard first, then High; down at once and for good where frames are slow; up to Film once, and only where the card's own time shows room", () => {
  // What the thresholds rest on is said in the table and in the document, with the same date; and Film, which takes the card up to 4.6 times High's time, still fits a 60 Hz screen.
  const [date] = RULES.measured.match(/^\d+ \w+ \d{4}/), section = text("docs/FLUX_AND_LOOK.md").split("## 13. Quality levels")[1];
  assert.ok(section.includes(`Measured on ${date}`) && 4.6 * RULES.roomMs <= 16.7 && RULES.slowCardMs === 16.7);
  const { quality, kept, clock } = made();
  quality.open(null);
  assert.deepEqual([quality.level, quality.wondering, quality.says()], ["standard", true, null], "the first picture waits for nothing");
  assert.equal(frames(quality, 200, 200), 0, "nothing is judged at Standard: the look's own rule holds there");
  quality.meet(CARD);
  assert.deepEqual([quality.level, quality.says()], ["high", "Drawn at High."]);
  assert.deepEqual([quality.short(), quality.noted], [["Auto", "High"], false], "on the folded switch");
  // Frames that keep up say nothing of room to spare: with no word from the card the page stays at High.
  assert.equal(frames(quality, 16.7, 500), 0);
  assert.equal(quality.level, "high");
  for (let at = 0; at < 200; at++) quality.drew(at % 2 ? 0 : NaN); // a timer that answers nothing
  assert.equal(quality.level, "high");
  for (let at = 0; at < 200; at++) quality.drew(RULES.roomMs + 1);
  assert.equal(quality.level, "high", "a card that is nearly full");
  for (let at = 0; at < RULES.roomFrames; at++) quality.drew(RULES.roomMs / 2);
  assert.deepEqual([quality.level, quality.climbing, quality.timing], ["film", false, true], "room to spare: up, once; the card is asked on, since what is slow is judged by it");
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

test("slow frames are the level's fault only where the card's own timer says so: a busy processor, or a card that dozes, brings up no note and no step down", () => {
  // [the time between frames, the card's own for one, whether the card is what they wait for]
  const cases = [
    [16.7, 6, false], // all is well
    [45, 6, false], // a busy processor: the frames come late, the card is idle most of the time
    [45, 21, false], // a card that runs slowly because little is asked of it
    [33.4, 17.5, true], // a card just too slow for a 60 Hz screen: every other frame
    [45, 40, true],
    [400, 390, true],
  ];
  for (const [gap, card, slow] of cases) {
    const words = `${gap} ms between frames, ${card} ms of the card's`;
    const chosen = made().quality, left = made().quality;
    chosen.open("film");
    chosen.meet();
    assert.equal(told(chosen, gap, card), 0, words);
    assert.deepEqual([chosen.level, chosen.says()], ["film", slow ? "The picture moves slowly at Film on this device." : null], words);
    left.open();
    left.meet(CARD);
    assert.equal(told(left, gap, card, 1), slow ? 1 : 0, words);
    assert.equal(left.level, slow ? "standard" : "high", words);
  }
  // Slow frames show no room to go up either, however idle the card is.
  const idle = made().quality;
  idle.open();
  idle.meet(CARD);
  told(idle, 45, RULES.roomMs / 4, 6);
  assert.equal(idle.level, "high");
  // A timer that answers nothing is waited for a few windows; then, as where there is none, the time between frames decides alone.
  const mute = made().quality;
  mute.open();
  mute.meet(CARD);
  mute.timer = true;
  assert.equal(frames(mute, 45, RULES.settle + (RULES.cardWindows - 1) * RULES.window), 0);
  assert.equal(frames(mute, 45, RULES.window), 1);
  // A card so slow that a window holds one answer: it is kept, and the next window decides.
  const crawl = made().quality;
  crawl.open();
  crawl.meet(CARD);
  crawl.timer = true;
  crawl.frame(2500);
  let after = 0;
  for (let at = 0; at < 9 && crawl.level === "high"; at++) {
    if (at % 3 === 2) crawl.drew(1500);
    crawl.frame(1600);
    after += 1;
  }
  assert.deepEqual([crawl.level, after <= 8], ["standard", true]);
});

test("chosen by hand: held whatever the frames take, with a note; kept for the next visit; the address wins and is not kept; a refused store holds it for the page", () => {
  const { quality, kept } = made();
  quality.open();
  quality.meet(CARD);
  assert.equal(quality.choose("best"), false);
  quality.choose("film");
  assert.deepEqual([quality.level, kept().choice, frames(quality, 90, 300), quality.level, quality.says()], ["film", "film", 0, "film", "The picture moves slowly at Film on this device."]);
  assert.deepEqual([quality.short(), quality.noted], [["Film", "slow"], true]);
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
  // The tools start theirs in one place (tools/lib/browser_page.mjs); the one other start lets Chrome take the picture itself.
  const files = ["tools", "tools/lib"].flatMap((folder) => readdirSync(path.join(ROOT, folder)).filter((name) => name.endsWith(".mjs")).map((name) => `${folder}/${name}`));
  const starts = files.filter((file) => /google-chrome/.test(text(file)) && /spawn\(/.test(text(file)));
  assert.deepEqual(starts, ["tools/screenshot.mjs", "tools/lib/browser_page.mjs"], "a tool that needs a browser asks tools/lib/browser_page.mjs for one");
  for (const file of starts) assert.ok(/^ +"--headless=new",/m.test(text(file)), `${file} must start its browser headless, or name a level in its address`);
  const users = files.filter((file) => /acquireBrowser\(/.test(text(file)) && file !== "tools/lib/browser_lock.mjs" && !starts.includes(file));
  assert.ok(users.length >= 21, `${users.length} tools use a browser`);
  for (const file of users) assert.ok(/launchPage\(\{/.test(text(file)), `${file} takes a browser's place and starts its browser another way`);
});

test("every view's table of levels keeps within the budget of its level, and no table offers what Standard is", () => {
  for (const [view, table] of Object.entries({ machines: MACHINES_LEVELS, cell: CELL_LEVELS, proteins: PROTEINS_LEVELS })) {
    assert.deepEqual(Object.keys(table), LEVELS.slice(1), `${view}: what the page says is drawn is what it draws`);
    for (const [level, row] of Object.entries(table)) {
      assert.ok(level !== "standard" && LEVELS.includes(level), `${view}: ${level}`);
      if (row.ceiling) assert.ok(row.ceiling.draws <= GRADES[level].budget.draws && row.ceiling.triangles <= GRADES[level].budget.triangles, `${view} at ${level}`);
      assert.ok(!row.ground || row.ground === WATER.ground || GROUNDS.includes(row.ground));
      assert.equal(Boolean(row.shadow), view !== "cell", `${view}: this decides which way contact shade is worked out (core/stage.js, asked)`);
    }
  }
  for (const [lower, higher] of [["standard", "high"], ["high", "film"]]) assert.ok(GRADES[higher].contact.samples > GRADES[lower].contact.samples && GRADES[higher].budget.triangles > GRADES[lower].budget.triangles);
  // The shadows' pictures, of all the sun's lamps together: more at each level, and never more than the card's memory should be asked for (eight bytes a texel).
  const texels = (level) => GRADES[level].shadow ** 2 * (MACHINES_LEVELS[level]?.shadow.lamps ?? 1);
  assert.ok(texels("standard") < texels("high") && texels("high") < texels("film") && texels("film") * 8 <= 400e6, String(texels("film")));
  assert.equal(contactFor("standard", 1, 9999, 9999), 1);
  assert.equal(contactFor("standard", 0.5, 9999, 9999), 0.5);
  assert.equal(contactFor("film", 0, 1400, 900), 0, "off stays off");
});

// ------------------------------------------------------------ the feeling of being in a liquid

test("the haze is what its table says where it says so, nothing before it begins, and nothing at all where there is none", () => {
  const smooth = ({ near, far }, depth) => {
    const t = Math.min(1, Math.max(0, (depth - near) / (far - near)));
    return t * t * (3 - 2 * t); // three.js's fog (fog_fragment)
  };
  for (const most of [0.05, 0.2, 0.45, 0.9]) {
    const haze = hazeBetween(40, 65, most);
    assert.ok(Math.abs(smooth(haze, 65) - most) < 1e-9 && smooth(haze, 40) === 0 && smooth(haze, 52) < most, String(most));
  }
  for (const none of [hazeBetween(40, 65, 0), hazeBetween(65, 40, 0.2), hazeBetween(undefined, undefined, NaN)]) assert.equal(smooth(none, 1e9), 0);
  assert.equal(liquidOf({ liquid: { on: true } }, "off"), null);
  assert.equal(liquidOf({ liquid: { on: false } }), null);
  assert.deepEqual([liquidOf({ liquid: { on: false } }, "on"), liquidOf(undefined, "on")], [{ on: false }, null]);
  for (const row of Object.values(MACHINES_LEVELS)) assert.equal(liquidOf(row), null, "off on the shelves unless the address asks");
});

test("the Cell view's dress above Standard: its surfaces over the cell's own, its shadows drawn only when a caster changes, off while a colour says anything else, and taken off whole", () => {
  const scene = JSON.parse(text("data/architecture/architecture.scene.json")), entities = new Map(scene.entities.map((entity) => [entity.id, entity]));
  const model = { raw: scene, get: (id) => entities.get(id) || null, ofKind: (kind) => scene.entities.filter((entity) => entity.kind === kind) };
  const trianglesOf = (geometry) => (geometry.index ? geometry.index.count : geometry.attributes.position.count) / 3;
  for (const id of ["human", "ecoli", "thalecress"]) {
    const grounds = [], drawn = [];
    // A renderer that draws nothing and says what it was asked to.
    const renderer = { autoClear: true, getContext: () => ({ getExtension: () => ({}) }), getPixelRatio: () => lens.ratio, getDrawingBufferSize: (into) => into.set(1500, 1000), getRenderTarget: () => null, setRenderTarget() {}, getClearColor: (into) => into, getClearAlpha: () => 0, setClearColor() {}, render: (what) => drawn.push(what) };
    const camera = new THREE.PerspectiveCamera(34, 1.5, 0.1, 50000), sun = new THREE.DirectionalLight(0xffffff, 1.2), rig = { distance: 1, target: new THREE.Vector3(), limits: {} };
    sun.position.set(55, 100, 80);
    const palette = (dark) => ({ dark, bioMembrane: "#3fc7ab", bioCyto: "#8fb8c4" });
    const stage = { level: "standard", numbers: lookNumbers(), palette: palette(false), scene: new THREE.Scene(), sky: new THREE.HemisphereLight(), sun, camera, rig, renderer, beforeDraw: new Set(), afterRender: new Set(), width: 1500, height: 1000, setGround: (name, depth) => grounds.push([name, depth]) };
    const lens = Object.assign(Object.create(CellLens.prototype), {
      active: true, stage, model, labels: null, root: new THREE.Group(), zones: [], byEntity: new Map(), sceneryLooks: new Map(), colourBy: "biology", sizeMode: "schematic", dustFade: 1, runs: new Map(), pictureWeight: 1, fill: new THREE.DirectionalLight(0xffffff, 0.6),
      capabilityByPart: new Map(model.ofKind("capability").map((entity) => [entity.part, entity])), leftOut: new Set(), flux: { flowing: false, build() {}, clear() {} }, machine: { open: false, clear() {} }, stagePlayer: { playing: false },
      species: scene.species.find((species) => species.id === id),
    });
    lens.bodies = new Bodies(lens);
    lens.plan();
    // The painted dots and signs want a canvas: one that draws nothing.
    const pen = new Proxy({}, { get: (_, name) => (name === "getImageData" ? () => ({ data: new Uint8ClampedArray(4), width: 1, height: 1 }) : () => ({ width: 1 })), set: () => true }), had = globalThis.document;
    globalThis.document = { createElement: () => ({ getContext: () => pen }) };
    try {
      lens.build();
      otherSizeWaits(id, lens);
    } finally {
      if (had === undefined) delete globalThis.document;
      else globalThis.document = had;
    }
    for (const zone of lens.zones) zone.fade = 1;
    rig.distance = lens.stopView(lens.currentStops.find((stop) => stop.id === "cell")).distance;
    const beads = new THREE.Mesh(new THREE.SphereGeometry(), new THREE.MeshBasicMaterial()); // a mark of the flux layer, whose colour is an amount
    lens.root.add(beads);
    // What every mesh is, and the light.
    const now = () => {
      const all = [];
      lens.root.traverse((object) => all.push([object, object.material, object.geometry, object.castShadow, object.receiveShadow, object.visible]));
      return { all, light: [sun.castShadow, ...sun.position, sun.color.getHex(), ...lens.fill.position], hooks: stage.beforeDraw.size };
    };
    // And V8 still has them in as few kinds as they were: a thing lent as a prototype is one of its own from then on, and every later picture's walk over them is slower for it (`likeness`, core/making.js).
    const kinds = () => now().all.flatMap(([object, , shape]) => (shape ? [object, shape] : [object])).reduce((found, one) => (found.some((other) => sameKind(other, one)) ? found : [...found, one]), []).length, few = kinds();
    const before = now(), finery = new CellFinery(lens), dress = () => (finery.dress(), finery.light()), frame = () => ((drawn.length = 0), stage.beforeDraw.forEach((callback) => callback()), drawn.length);
    const whole = (what) => {
      const { all, ...rest } = now(), { all: was, ...had } = before;
      assert.ok(all.length === was.length && all.every((one, index) => one.every((value, at) => value === was[index][at])), `${id}: ${what}`);
      assert.deepEqual(rest, had, `${id}: ${what}`);
    };
    dress();
    whole("nothing of it at Standard");
    assert.deepEqual([finery.worn.size, grounds.at(-1)], [0, [null, 1]]);
    for (const level of LEVELS.slice(1)) {
      const { look } = CELL_LEVELS[level], film = Boolean(look.gel);
      stage.level = level;
      dress();
      assert.ok(grounds.at(-1)[0] === "deep" && grounds.at(-1)[1] > 0.99 && finery.row === look && Boolean(finery.gel) === film, `${id}: ${JSON.stringify(grounds.at(-1))}`);
      let changed = 0, plainly = 0, finely = 0;
      for (const [object, material, geometry] of before.all) {
        const zone = lens.zones.find((item) => object === item.root || (object.traverseAncestors((up) => up === item.root && (object.zoneOf = item)), object.zoneOf === item));
        assert.ok(!object.castShadow && !object.receiveShadow, "nothing of the scene casts or takes a shadow of three.js's own: none can fall on a ground");
        if (object.material === material) {
          assert.ok(!object.isMesh || !material.isMeshStandardMaterial || !["cell", "studs", "molecules"].includes(zone?.name) || material.visible === false, `${id}: ${object.type}`);
          continue;
        }
        changed += 1;
        const worn = object.material;
        // The same colour, clearness, cut and marks: what a colour or a part says is the same at every level, whatever the view does to it next.
        assert.ok(["cell", "studs", "molecules"].includes(zone.name) && worn.color === material.color && worn.opacity === material.opacity && worn.transparent === material.transparent && worn.side === material.side && worn.clippingPlanes === material.clippingPlanes && worn.userData.hue === material.userData.hue);
        if (object.isMesh) [plainly, finely] = [plainly + trianglesOf(geometry) * (object.count ?? 1), finely + trianglesOf(object.geometry) * (object.count ?? 1)];
      }
      assert.ok(changed > 30 && beads.material === before.all.find(([object]) => object === beads)[1], `${id}: ${changed} dressed`);
      // Seen near, in the close-up, the heads of the membrane's lipids are round, not twelve-sided.
      for (const [object, { material, geometry }] of finery.had) if (object.count > 100 && material.userData.hue === "bioMembrane" && geometry.type === "SphereGeometry") assert.ok(object.geometry.parameters.widthSegments >= 20, `${id}: ${object.count} beads`);
      assert.ok(finely < 3.2 * plainly && finely < 2_600_000, `${id} at ${level}, both sizes: ${finely} triangles where Standard has ${plainly}`);
      // The shaders: the key light's shadow and, at Film, the gel, beside what the look had written there; every piece found its place.
      for (const [plain, worn] of finery.worn) {
        const shader = { uniforms: {}, ...(plain.isMeshStandardMaterial ? THREE.ShaderLib.physical : THREE.ShaderLib.points) }, { vertexShader, fragmentShader } = shader, own = { uniforms: {}, vertexShader, fragmentShader };
        Object.assign(shader, own, { uniforms: {} });
        worn.onBeforeCompile(shader);
        plain.onBeforeCompile(own);
        assert.equal(shader.vertexShader, own.vertexShader);
        assert.equal(/keyLit\(-vViewPosition/.test(shader.fragmentShader) && /directLight\.color \*= keyShade/.test(shader.fragmentShader), Boolean(plain.isMeshStandardMaterial));
        if (plain.isMeshStandardMaterial) assert.ok(/#if 0\s+diffuseColor\.a = 1\.0;/.test(shader.fragmentShader) && (worn.forceSinglePass || !(plain.userData.base > 0.9)), "a solid part steps back by the shader it has");
        assert.equal(/gelAt\((-vViewPosition|gelEye\(\))/.test(shader.fragmentShader), film);
        assert.doesNotMatch(shader.fragmentShader, /\$\{|sin\(dot\(p, vec3\(127\.1/, "whole numbers for the texture's lattice, so that it leaves no lines on a surface that shines");
        assert.equal(/if \(inner\)/.test(shader.fragmentShader), Boolean(plain.userData.look?.shimmer), "the far side of the cell's wall has no shine of its own");
      }
      // Shadows are drawn for the first picture, and again only when what throws one has changed: not for a turn, a fade or a name hovered.
      const sides = film ? 1 : 0, lamps = look.shadow.lamps;
      assert.equal(frame(), lamps + sides);
      camera.position.set(3, 40, 60);
      finery.casts();
      assert.equal(frame(), sides, "a turn of the camera");
      const cast = finery.casting.length, moving = new Set(lens.cells[lens.sizeMode].streams.flatMap((stream) => stream.drops));
      assert.ok(cast > 5 && !finery.casting.some((object) => moving.has(object)));
      const part = finery.zone.parts.find((one) => finery.casting.some((object) => one.materials.includes(finery.had.get(object).material)));
      part.dim = true;
      finery.casts();
      assert.ok(finery.casting.length < cast && frame() === lamps + sides, "a part that steps back throws none");
      part.dim = false;
      finery.casts();
      assert.ok(finery.casting.length === cast && frame() === lamps + sides);
      // The deep ground goes on under the cell's sheet; past it, where an outline stands and no figure, it gives way to the pale one.
      const { distance } = rig, sheet = lens.currentStops.find((stop) => stop.id === "tissue");
      if (sheet) {
        rig.distance = lens.stopView(sheet).distance;
        finery.ground();
        assert.ok(grounds.at(-1)[0] === "deep" && grounds.at(-1)[1] > 0.99, id);
      }
      rig.distance = 300 * distance;
      finery.ground();
      assert.deepEqual(grounds.at(-1), ["deep", lens.levels.tissue ? 0 : 1], id);
      [lens.change, rig.flight] = [{}, { to: { distance } }];
      finery.ground();
      assert.deepEqual(grounds.at(-1), ["deep", 1], "a stage giving way to another: the ground of the cell it goes to, not of the tissue passed on the way");
      [lens.change, rig.flight] = [null, null];
      rig.distance = distance;
      // And the lines of its sheet, a pixel wide, have as much more ink as the level's pixels are finer; an outline's are as broad at every level.
      stage.finerBy = 1.5;
      for (const zone of lens.zones) {
        showZone(zone, 1, 1, finery.inkOf(zone));
        for (const { isLineBasicMaterial, opacity, userData: { base } } of zone.neutrals) assert.equal(opacity, isLineBasicMaterial && zone.name === "tissue" ? Math.min(1, 1.5 * base) : base, `${id}: ${zone.name}`);
        showZone(zone, 1);
      }
      // While any colour says an amount or a status, or a run plays, it is off, whole; and on again as it was, with nothing made anew.
      const made = [...finery.worn.values()];
      for (const [on, off] of [[() => (lens.flux.flowing = true), () => (lens.flux.flowing = false)], [() => (lens.colourBy = "status"), () => (lens.colourBy = "biology")], [() => (lens.machine.open = true), () => (lens.machine.open = false)], [() => (lens.stagePlayer.playing = true), () => (lens.stagePlayer.playing = false)]]) {
        assert.equal(finery.due, false);
        on();
        assert.equal(finery.due, true, String(on));
        finery.dress();
        whole(String(on));
        assert.deepEqual([grounds.at(-1), finery.due], [["liquid", 1], false]);
        off();
        assert.equal(finery.due, true);
        dress();
        assert.ok(finery.row === look && [...finery.worn.values()].every((material, index) => material === made[index]));
      }
      // The view left: all of it off, and what is large on the card gone. On the way back it is put on with nothing made anew, and the light's pictures are drawn with the first.
      finery.leave();
      whole("left");
      assert.ok(grounds.at(-1)[0] === null && finery.kits.size && [...finery.kits.values()].every(({ shade, gel }) => !shade.target && !(gel?.target.width > 2)), id);
      dress();
      assert.ok(finery.row === look && finery.worn.size === made.length && [...finery.worn.values()].every((material, index) => material === made[index]) && frame() === lamps + sides && finery.shade.target, `${id} at ${level}: back`);
      // The other of the two sizes: the gel and the shadows in the cell drawn there.
      lens.sizeMode = "real";
      dress();
      assert.ok(finery.zone.mode === "real" && finery.wall && frame() === lamps + sides);
      // Its dots, faint and a few pixels wide. Ribosomes are there on every screen. What the cut leaves nothing of is not drawn. While another part is chosen each cloud keeps its pixels and is fainter: until now all went out. And a surface worn over one is cut as it is.
      const clouds = lens.zones.filter(({ mode }) => mode !== "schematic").flatMap(({ parts }) => parts.flatMap((part) => part.materials.filter(({ isPointsMaterial }) => isPointsMaterial).map((material) => ({ part, material }))));
      for (const ratio of [1, 2, 3]) for (const dim of [false, true]) {
        lens.ratio = ratio;
        for (const { part } of clouds) part.dim = dim;
        for (const zone of lens.zones) showZone(zone, 1);
        const without = clouds.filter(({ material }) => !material.visible).map(({ material: { userData: { hue } } }) => hue);
        assert.equal(without.sort().join(), { 1: "bioCyto,bioFuel", 2: "bioCyto", 3: "" }[ratio], `${id} at ${level}, ${ratio} pixels to one of the page's`);
        assert.ok(lens.zones.every(({ parts }) => parts.every((part) => part.materials.every(({ isPointsMaterial, alphaTest, visible }) => isPointsMaterial || (visible && !alphaTest)))), "and nothing but dots is cut, also of what gives way with them");
        for (const { material } of clouds) {
          const { alphaTest, opacity, userData: { base, byShape } } = material;
          assert.ok(Math.abs(alphaTest / opacity - 0.35 / (byShape ? 1 : base)) < 1e-9 && opacity === base * (dim ? 0.14 : 1) && (finery.worn.get(material)?.alphaTest ?? alphaTest) === alphaTest, `${id} at ${level}: ${material.userData.hue}`);
        }
      }
      lens.sizeMode = "schematic";
      dress();
      // Of a cell just built, all that it is to wear is made in pieces; putting it on then makes nothing (cell_hold.js).
      finery.clear();
      const pieces = [...finery.prepare()].length, all = () => [...finery.worn.values(), ...finery.kit.smooth.values()], ahead = all();
      assert.ok(pieces > 60 && ahead.length > 60 && !finery.had.size, `${id}: ${pieces} pieces`);
      dress();
      assert.ok(all().length === ahead.length && all().every((one) => ahead.includes(one)), `${id} at ${level}: ${all().length} where ${ahead.length} were made`);
      stage.palette = palette(!stage.palette.dark);
      finery.light();
    }
    stage.liquidAsked = "off";
    finery.strip();
    dress();
    assert.ok(finery.row && !finery.gel && grounds.at(-1)[0] === null, `${id}: without the feeling of a liquid the light stays`);
    stage.level = "standard";
    dress();
    whole("taken off");
    assert.ok(kinds() < few + 6, `${id}: ${few} kinds of things, and now ${kinds()}`); // a field written for the first time makes one or two
    assert.deepEqual([finery.worn.size, finery.shade, finery.gel], [0, null, null]);
    if (lens.sheet) sheetDressed(id, lens, finery, drawn);
  }
});

/** Of the cell's two Sizes the one shown is drawn, and the other as soon as anything of it is asked for (cell_sizes.js); half drawn, it takes no dress; and it is then what it is where it is drawn first. */
function otherSizeWaits(id, lens) {
  const parts = (one) => [...one.byEntity].map(([entity, list]) => [entity, list.map(({ zone, anchor }) => [zone.name, zone.mode, anchor?.toArray()])]);
  const waiting = (one, mode) => one.unmade?.mode === mode && one.unmade.zones.every((zone) => !zone.parts.length && !zone.root.children.length);
  const { zones, stage } = lens, dressed = new CellFinery(lens), stops = JSON.stringify(lens.stops), far = lens.maxDistance, known = Object.keys(lens.cells.real).sort();
  assert.ok(waiting(lens, "real") && lens.closestApproach() > 0 && lens.sizeNote.call({ ...lens, sizeWords: lens.sizeWords, sizeMode: "real" }) !== undefined && waiting(lens, "real"), `${id}: its stops, its ranges and the card's words ask for nothing of it`);
  // Made in the time the frames leave over too, for as long as the view is shown.
  const idle = [], had = globalThis.requestIdleCallback, spare = (pieces) => idle.shift()({ timeRemaining: () => (pieces-- > 0 ? 9 : 0) });
  globalThis.requestIdleCallback = (callback) => idle.push(callback);
  Object.assign(stage, { meanwhile: () => () => {} });
  lens.aheadOfSize();
  spare(1);
  assert.equal(idle.length, 1);
  lens.leaveSize();
  spare(1e3);
  assert.ok(lens.unmade && !idle.length, id);
  globalThis.requestIdleCallback = had;
  assert.ok(lens.unmade.zones.some((zone) => zone.parts.length) && dressed.zones.every(({ mode }) => mode === "schematic") && dressed.zones.length === 3, `${id}: half drawn, nothing is put on it`);
  // Opened to scale: the other way round, with the same stops, the same reach and every part in the same order.
  const turned = Object.assign(Object.create(CellLens.prototype), lens, { sizeMode: "real", root: new THREE.Group(), zones: [], byEntity: new Map(), sceneryLooks: new Map() });
  turned.bodies = new Bodies(turned);
  turned.build();
  assert.ok(turned.unmade ? waiting(turned, "schematic") : id === "ecoli", id); // its threads are as long as each size draws them, and the camera goes as far out as they reach
  assert.ok(turned.maxDistance === far && JSON.stringify(turned.stops) === stops, id);
  turned.finery = { *prepare() {}, *making() { yield assert.ok(!turned.unmade, `${id}: a level on its way makes it first`); } };
  for (const making = turned.making("high"); turned.unmade && !making.next().done; );
  assert.ok(lens.cells.real.probes.nucleus && !lens.unmade && !turned.unmade, `${id}: asked for a place in it, all of it is there`);
  assert.deepEqual([zones.map(({ parts }) => parts.length), parts(lens)], [turned.zones.map(({ parts }) => parts.length), parts(turned)], id);
  assert.deepEqual(Object.keys(lens.cells.real).sort(), known, `${id}: all that a cell hands on can be asked for before it is drawn`);
  for (const { cells } of [lens, turned]) for (const cell of Object.values(cells)) assert.ok(Object.values(Object.getOwnPropertyDescriptors(cell)).every(({ get }) => !get), `${id}: nothing of a cell that is drawn is still to come`);
  if (id === "ecoli") proteinsComeLater(lens, turned, far);
}

/** The page's first picture of a crowded cell (`build(true)`): all of it but its proteins, which come after it, the same ones at the same places; the page says that it waits for them, and calls them off with the view or the cell. */
function proteinsComeLater(lens, drawnAtOnce, far) {
  const { stage } = lens, had = { meanwhile: stage.meanwhile, reducedMotion: stage.reducedMotion, invalidate: stage.invalidate, renderer: stage.renderer, look: stage.look }, listed = [];
  let frames = 0; // asked for
  Object.assign(stage, { look: new Look(), reducedMotion: true, renderer: { getContext: () => ({ isContextLost: () => true }), getPixelRatio: () => 1 }, invalidate: () => (frames += 1), meanwhile: (pieces) => (listed.push(pieces), Object.assign(() => listed.splice(listed.indexOf(pieces), 1), { first: (share) => (pieces.share = share) })) });
  const opened = Object.assign(Object.create(CellLens.prototype), lens, { sizeMode: "real", root: new THREE.Group(), zones: [], byEntity: new Map(), sceneryLooks: new Map(), onPanel: () => (opened.told = true) });
  opened.bodies = new Bodies(opened);
  opened.build(true);
  const { crowd } = opened.cells.real, { crowd: whole } = drawnAtOnce.cells.real, [mesh] = crowd.part.meshes, size = opened.unmade, said = () => proteinPanel(crowd, opened.species.cell.parts, opened.species.sources);
  assert.ok(crowd.coming && !mesh.visible && size.zones.every((zone) => !zone.parts.length), "neither the proteins nor the other size are waited for");
  crowd.part.colour(stage.palette);
  assert.equal(proteinKey(opened).words, proteinKey(Object.assign(Object.create(drawnAtOnce), { cells: { real: { crowd: { ...whole, part: crowd.part } } } })).words, "their key is there from the first picture");
  assert.equal(said().length, 1);
  opened.selected = "scale.cell";
  opened.aheadOfCrowd();
  opened.aheadOfCrowd();
  assert.ok(listed.length === 1 && listed[0].share > PIECES_MS && waits.waiting, "made before all else, and waited for");
  opened.leaveSize();
  assert.ok(!listed.length && !waits.waiting && opened.crowdDue, "the view is left: nobody waits, and nothing is lost");
  opened.aheadOfCrowd();
  frames = 0;
  while (opened.crowdDue.pieces) opened.crowdDue.pieces.next();
  assert.ok(!crowd.coming && !opened.crowdDue.pieces && frames, "all of them are placed, though the card was lost meanwhile, and the frame in which they begin to grow is asked for");
  opened.aheadOfCrowd();
  assert.ok(mesh.visible && opened.told && !opened.crowdDue && !waits.waiting && said().length > 1, "with less motion they stand at once, and the open panel says how many");
  assert.ok(whole.loose === crowd.loose && whole.many.at.every((value, index) => value === crowd.many.at[index]), "the same proteins at the same places");
  opened.finishSize();
  assert.equal(opened.maxDistance, far, "the camera goes as far out as both sizes ask");
  Object.assign(stage, had);
}

/** The same of the cell's tissue (sheet_levels.js), whose dress is made in pieces and put on whole: what stands where, how large and how clear is Standard's, and its finer shapes wait until the finished cell has gone. */
function sheetDressed(id, lens, finery, drawn) {
  const { stage, sheet } = lens, { renderer, rig } = stage, sheetFinery = new SheetFinery(lens), root = lens.sheetZone.root, trianglesOf = ({ geometry, count = 1 }) => ((geometry.index?.count ?? geometry.attributes.position.count) / 3) * count;
  const asked = new Map(), ask = ({ material } = {}) => material && asked.set(material, [...(asked.get(material) ?? []), material.transparent]);
  Object.assign(renderer, { info: { programs: [] }, properties: { get: () => ({}) }, compile: ({ traverse }) => traverse(ask) });
  Object.assign(stage, { look: new Look(), liquidAsked: undefined });
  Object.assign(lens, { finery, sheetFinery });
  const stop = (name) => lens.stopView(lens.currentStops.find((one) => one.id === name)).distance, [start, end] = lens.ranges.cell.out;
  const now = () => { const all = []; root.traverse((object) => object.isMesh && all.push([object, object.material, object.geometry])); return all; };
  const at = (distance) => ((rig.distance = distance), lens.standSheet(1)), shown = () => now().reduce((sum, [object, { visible }]) => sum + (visible && object.visible ? trianglesOf(object) : 0), 0);
  assert.ok(!sheet.drawn && now().every(([, { visible }]) => !visible), `${id}: where the page opens on its cell nothing of the sheet is drawn yet, and a press is answered all the same`);
  // A visitor who is there before it is made waits for it, and the page says so: until then the finished cell stands and nothing half made is seen.
  const ahead = [], cell = lens.cellZone, seen = () => (lens.fades(true), lens.aheadOfSheet(), [lens.late, root.visible, cell.fade > 0.99]);
  Object.assign(stage, { asked: null, meanwhile: (pieces) => (ahead.push(pieces), () => ahead.pop()), changeWhenMade: (change) => (stage.asked = change) });
  Object.assign(lens.machine, { veil: () => 0, watch() {} });
  lens.redress = lens.dress = () => {};
  rig.distance = stop("cell");
  assert.deepEqual([seen(), ahead.length, stage.asked], [[false, false, true], 1, null], `${id}: made ahead at the cell`);
  ahead[0].next();
  rig.distance = stop("tissue");
  assert.deepEqual([seen(), ahead.length, typeof stage.asked], [[true, false, true], 0, "function"], `${id}: there too early`);
  rig.distance = stop("cell");
  assert.deepEqual([seen(), ahead.length, stage.asked], [[false, false, true], 1, null], `${id}: back before it is made, nobody waits`);
  rig.distance = stop("tissue");
  seen();
  const { remake } = stage, own = (lens.finery.making = function* () {}, lens.making("standard"));
  stage.remake = () => assert.fail("the change that draws it is not begun anew for it");
  while (!own.next().done);
  Object.assign(stage, { remake });
  delete lens.finery.making;
  assert.deepEqual(seen(), [true, false, true], `${id}: not before the change itself`);
  stage.asked();
  assert.deepEqual([seen(), sheet.ready, cell.fade], [[false, true, false], true, 0], `${id}: there`);
  // Where the picture stands while the sheet is waited for, or comes, no distance tells it to change: it does all the same.
  const stood = [true, false].map((late) => (Object.defineProperty(lens, "late", { value: late, configurable: true }), lens.fades(), root.visible));
  assert.deepEqual([stood, delete lens.late], [[false, true], true], id);
  rig.distance = stop("cell");
  assert.deepEqual(seen(), [false, false, true], `${id}: and back`);
  delete lens.redress;
  delete lens.dress;
  asked.clear();
  // The finished cell's solid parts have, before anybody goes, the shaders they are seen through with; and each surface is left as it was, the one it wears asked for last.
  for (const pieces = lens.holdWay(); !pieces.next().done; );
  const parts = [...asked].filter(([material]) => turns(material));
  assert.ok(parts.length > 8 && parts.every(([material, states]) => !material.transparent && states.includes(true) && !states.at(-1)) && lens.wayOut === lens.pictured, `${id}: ${parts.length} surfaces`);
  // The way out: the shells first; what stands in them as the finished cell goes; all of it once it has gone.
  at(stop("cell"));
  const shells = shown();
  at(start + 0.2 * (end - start));
  assert.equal(shown(), shells, `${id}: the shells alone while the finished cell is nearly whole`);
  at(end);
  const whole = shown(), plain = now();
  assert.ok(sheet.inner.every(({ visible }) => visible) && sheet.copy.every(({ visible }) => visible) && whole > 1.6 * shells && whole < 240_000, `${id}: ${shells} triangles of shells, ${whole} in all`);
  const same = () => now().every((one, k) => one.every((value, part) => value === plain[k][part]));
  for (const level of LEVELS.slice(1)) {
    stage.level = level;
    finery.dress();
    sheetFinery.dress();
    assert.ok(sheetFinery.due && same(), `${id} at ${level}: not put on before it is made`);
    asked.clear();
    for (const pieces = sheetFinery.making(level); !pieces.next().done; );
    assert.ok(asked.size > 25 && [...asked].every(([material, states]) => states.at(-1) === material.transparent && (!turns(material) || new Set(states).size === 2)), `${id} at ${level}: shaders for the fade and for the rest`);
    at(start);
    sheetFinery.dress();
    assert.ok(!sheetFinery.due && now().every(([, , geometry], k) => geometry === plain[k][2]), `${id} at ${level}: Standard's shapes while the finished cell is there`);
    at(end);
    let finely = 0, dressed = 0;
    for (const [k, [object, worn]] of now().entries()) {
      const [, material, geometry] = plain[k];
      finely += material.visible ? trianglesOf(object) : 0;
      if (worn === material) continue;
      dressed += 1;
      assert.ok(["color", "userData", "opacity", "transparent", "side", "depthWrite", "vertexColors"].every((name) => worn[name] === material[name]) && worn.clippingPlanes === material.clippingPlanes, `${id} at ${level}: ${material.userData.hue}`);
      const [was, is] = [geometry, object.geometry].map((shape) => (shape.computeBoundingBox(), shape.boundingBox));
      for (const side of ["min", "max"]) assert.ok(was[side].distanceTo(is[side]) < 0.03 * was.max.distanceTo(was.min), `${id} at ${level}: a ${material.userData.hue} of another size`);
      const shader = { uniforms: {}, vertexShader: THREE.ShaderLib.physical.vertexShader, fragmentShader: THREE.ShaderLib.physical.fragmentShader };
      worn.onBeforeCompile(shader, renderer);
      assert.ok(/keyLit\(-vViewPosition/.test(shader.fragmentShader) && /#if 0\s+diffuseColor\.a = 1\.0;/.test(shader.fragmentShader) && /directLight\.color \*= keyShade/.test(shader.fragmentShader), `${id} at ${level}: the light's shadows, and a fade by the shader it has`);
      assert.equal(/onIt = vec3\(1/.test(shader.fragmentShader), level === "film" && material.userData.wear === "near", "Film's light on the swollen tops");
    }
    assert.ok(dressed > 25 && finely > 1.3 * whole && finely < (level === "film" ? 1_400_000 : 480_000), `${id} at ${level}: ${dressed} dressed, ${finely} triangles`);
    // The light's own pictures were drawn with the rest; a turn of the camera draws none.
    drawn.length = 0;
    sheetFinery.follow();
    assert.equal(drawn.length, 0, `${id} at ${level}`);
    // Off, whole, while a colour says anything else; on again with nothing made anew.
    lens.colourBy = "status";
    finery.dress();
    sheetFinery.dress();
    assert.ok(same() && !sheetFinery.kit, `${id} at ${level}: off while colour says a status`);
    lens.colourBy = "biology";
    finery.dress();
    sheetFinery.dress();
    assert.ok(sheetFinery.kit && !sheetFinery.due && !same());
    // Left and come back to: the same, and its light's pictures, let go meanwhile, drawn with the first.
    for (const one of [sheetFinery, finery]) one.leave();
    assert.ok(same() && !sheetFinery.shade.target, `${id} at ${level}: left`);
    finery.dress();
    assert.ok(!sheetFinery.due && sheetFinery.unlit);
    sheetFinery.dress();
    drawn.length = 0;
    root.visible = true;
    sheetFinery.follow();
    assert.ok(!same() && drawn.length === sheetFinery.shade.places.length, `${id} at ${level}: ${drawn.length} pictures`);
    // Or ahead, one after another, where nobody has come to it yet: the first picture then has none to draw.
    sheetFinery.leave();
    sheetFinery.dress();
    for (const piece of sheetFinery.making(level)) void piece;
    drawn.length = 0;
    sheetFinery.follow();
    assert.ok(!sheetFinery.unlit && sheetFinery.kit && !drawn.length, `${id} at ${level}: ${drawn.length} still to draw`);
  }
  // Out of sight it is kept for as long as the page is to be drawn above Standard.
  for (const [active, reached, choice, goes] of [[true, "standard", "rich", 0], [false, "film", "rich", 0], [false, "standard", "rich", 3], [false, "high", "plain", 3]]) {
    let gone = 0;
    const kept = { letGo: () => (gone += 1) };
    CellLens.prototype.undress.call({ active, stage: { quality: { level: reached }, look: { choice } }, sheetFinery: kept, finery: kept, bodies: kept });
    assert.equal(gone, goes, `${active} ${reached} ${choice}`);
  }
  // The page's colours changed meanwhile: it is come back to at the stop it was left at, wherever that other view's camera stands.
  for (const active of [false, true]) {
    const left = { active, activeStop: "cell", zones: [], bodies: { tint() {} }, light() {}, refresh() {}, fades: () => (left.activeStop = "tissue") };
    CellLens.prototype.applyPalette.call(left, {});
    assert.equal(left.activeStop, active ? "tissue" : "cell");
  }
  sheetFinery.strip();
  finery.strip();
  assert.ok(same() && !sheetFinery.kits.size, `${id}: taken off`);
}

test("a living cell (`living=1`): who has one, how it says its time, and its road, which leads through every mark", () => {
  assert.deepEqual([livingAsked(""), livingAsked("?species=human"), livingAsked("?living=0"), livingAsked("?living=1").slower, livingAsked("?living=3000&species=human"), livingAsked("?living=500").slower, livingAsked("?living=20").slower], [null, null, null, 5000, { slower: 3000, shutter: null }, 500, 40]);
  // A speed chosen on the page is in its address at once, in the same entry of the browser's history with all that entry keeps, and is read from there again.
  const kept = [globalThis.location, globalThis.history], written = [];
  try {
    globalThis.location = { href: "http://localhost/?living=1&species=human&stage=egg" };
    globalThis.history = { state: { cells: { place: 1 } }, replaceState: (state, _, url) => { written.push(state); globalThis.location = { href: String(url), search: url.search }; } };
    const living = new Living({ stage: { invalidate() {} } }, livingAsked("?living=1"));
    assert.deepEqual(living.speeds.map(({ slower }) => (living.hasten(slower), [new URL(location.href).search, livingAsked().slower === slower])), [20000, 1, 1000, 200, 40].map((word) => [`?living=${word}&species=human&stage=egg`, true]));
    assert.ok(written.length === 5 && written.every((state) => state === history.state));
    globalThis.location = { search: "?living=1" };
    living.heed();
    assert.equal(living.slower, 5000);
  } finally {
    [globalThis.location, globalThis.history] = kept;
  }
  // Whichever species is chosen has its road; its cell lives only where its file says how warm that is kept, from which the paces follow. Of any other nothing walks, no sentence says so, there is no switch, and what is said of its look is what is said without the word.
  // From the sheet outward nothing of a living cell is seen to move: no note says that anything does.
  const walks = [];
  for (const file of readdirSync(path.join(ROOT, "data/species")).filter((name) => name.endsWith(".json"))) {
    const species = JSON.parse(text(`data/species/${file}`)), stage = { level: "film", height: 900, camera: { fov: 35 }, rig: { distance: 50 }, look: { rich: true, on: () => true, says: () => null }, decoration: { still: false } };
    const lens = Object.assign(Object.create(CellLens.prototype), { species, stage, colourBy: "biology", flux: {}, finery: { row: {} }, zones: [], u: 1 }), notes = (activeStop) => Object.assign(lens, { activeStop }).lookChrome().notes.map((note) => note.textContent ?? note).join(" ");
    const without = ["cell", "tissue"].map(notes), living = (lens.living = Object.assign(new Living(lens, livingAsked("?living=1")), { says: {} })), [cell, tissue] = ["cell", "tissue"].map(notes);
    assert.match(without[0], /jostling/);
    const facts = [living.on, Boolean(living.motion), !living.stands, living.walks({ userData: { moves: "atp" } }), /at measured paces/.test(cell), !/jostling|shimmer|paces/.test(tissue)];
    if (facts[0]) walks.push(species.id);
    else assert.deepEqual([facts.join(), cell, tissue], ["false,false,true,false,false,false", ...without], species.id);
    assert.ok(new Set(facts).size === 1 || !facts[0], `${species.id}: ${facts}`);
  }
  assert.deepEqual(walks.sort(), ["fruitfly", "human", "mouse", "planarian", "thalecress"]);
  // The page's own words for how fast time goes there: one figure, two where one would be off by more than a tenth, and one of a thing is one.
  for (const [seconds, words] of [[2e-3, "2 milliseconds"], [1e-3, "1 millisecond"], [9.7e-4, "1 millisecond"], [2.5e-4, "250 microseconds"], [3.3e-9, "3 nanoseconds"], [1.2e-8, "12 nanoseconds"], [9.6e-10, "1 nanosecond"], [3e-10, "300 picoseconds"]]) assert.equal(timeWords(seconds), words);
  // Standard has no dress and lives too, but where a device gave its crowd's drift up or a colour says a status. A level taken sets the look's own drift going again: before each picture it is off while all walks, and already while the walk is made; where nothing walks it is as the look has it, and so when the view is left.
  for (const [level, drifts, colourBy, lives] of [["standard", true, "biology", true], ["standard", false, "biology", false], ["standard", true, "status", false], ["high", true, "biology", false]]) for (const roaming of [{ crowds: [] }, null]) {
    const stage = { level, look: { on: () => drifts }, numbers: { drift: { value: 1 } }, rig: {}, decoration: { pause() {}, resume() {} } }, lens = { active: true, species: { levels: [{ id: "cell", kept: {} }] }, cells: {}, colourBy, flux: {}, finery: { row: null }, stage };
    const living = (lens.living = Object.assign(new Living(lens, livingAsked("?living=1")), { roaming, field: { follow() {} } }));
    living.follow();
    const shown = stage.numbers.drift.value;
    lens.active = false;
    living.leave();
    assert.deepEqual([living.dressed, shown, stage.numbers.drift.value], [lives, Number(drifts && !lives && !roaming), Number(drifts)], `${level}, ${colourBy}`);
  }
  // Only what moved is drawn anew, but not at Standard while its membranes shimmer: there no step is small enough to stand out.
  for (const [level, shimmer, named] of [["standard", 1, false], ["standard", 0, true], ["high", 1, true], ["film", 1, true]]) {
    const stage = { level, look: { on: () => true }, numbers: { shimmer: { value: shimmer } }, rig: {} }, roaming = { crowds: [] }, schematic = {}, lens = { species: { levels: [{ id: "cell", kept: {} }] }, cells: { schematic }, sizeMode: "schematic", colourBy: "biology", flux: {}, finery: { row: {} }, stage };
    const living = Object.assign(new Living(lens, livingAsked("?living=1")), { roaming, alone: true });
    living.sets.set(schematic, roaming);
    assert.equal(Boolean(living.movers), named, `${level}, shimmer ${shimmer}`);
    // A cloud of dots of which this screen shows nothing does not walk, and nobody asks where it is; but one of its own that was pressed is drawn, and goes on.
    const walked = [], crowds = [["seen", 1, true, 9], ["cut", 1, false, 9], ["none left", 1, true, 0], ["far", 0, true, 9]].map(([name, fade, visible, count]) => ({ zone: { fade }, object: { geometry: { drawRange: { count } }, material: { visible } }, things: [name], step: () => walked.push(name) }));
    Object.assign(roaming, { crowds, ready: true });
    Object.assign(schematic, { frame: { u: 1 } });
    Object.assign(stage, { camera: { fov: 35 }, height: 900, rig: { distance: 50 } });
    Object.assign(living, { sight() {} }).step(16);
    assert.deepEqual([walked, named && living.movers, named && Object.assign(living, { marked: { crowd: crowds[1] } }).movers], [["seen"], named && ["seen"], named && ["seen", "cut"]]);
  }
  // The road, on the human cell's own stops: at each mark it looks where the stop does, a distance and its place are one, and the nearer mark is never out of the window.
  const at = (id, distance, ...target) => ({ id, distance, target: new THREE.Vector3(...target) });
  const road = new Road([at("cell", 50.7, 0.8, -1, 0.2), at("molecule", 5.89, 2.41, 1.6, 8.69), at("organism", 3.03e6, 144000, -111000, 76500), at("tissue", 390, 0, -6, 0), at("organ", 402000, -70000, -68800, 11000)]);
  assert.deepEqual(road.marks.map(({ id }) => id), ["molecule", "cell", "tissue", "organ", "organism"]);
  for (const { id, distance, target } of road.marks) assert.ok(road.at(distance).distanceTo(target) < 1e-6 * distance && road.nearest(distance) === id && road.holds(target, distance), id);
  for (let place = 0; place <= 4; place += 0.01) {
    const distance = road.distanceAt(place);
    assert.ok(Math.abs(road.placeOf(distance) - place) < 1e-9 && road.at(distance).distanceTo(road.marks[Math.min(3, Math.floor(place))].target) < Math.tan((17.5 * Math.PI) / 180) * distance, `at ${place.toFixed(2)}`);
  }
  // The knob stands beside the name of the mark the camera is at, also where the card names a place that is not on the road (a bacterium's motor), and leads back to the same place.
  for (const [names, marks, spots] of [[["molecule", "motor", "cell"], ["molecule", "cell"], [0, 2]], [["molecule", "organelle", "cell", "tissue"], ["molecule", "organelle", "cell", "tissue"], [0, 1, 2, 3]]]) {
    const beside = besides(names, marks.map((id) => ({ id }))), own = beside.map((_, k) => k);
    assert.deepEqual(beside, spots);
    for (let place = 0; place <= marks.length - 1; place += 0.125) assert.ok(Math.abs(counted(counted(place, own, beside), beside, own) - place) < 1e-9 && (place % 1 || counted(place, own, beside) === names.indexOf(marks[place])), `${names} ${place}`);
  }
  // The field of cells: on the way between the sheet and an organ there is always some of it where nothing else is, and at the stops none. Distances like those of the human cell and heart.
  const stops = [["cell", 50.7], ["tissue", 390], ["organ", 402000], ["organism", 3.03e6]].map(([id, distance]) => ({ id, distance })), field = new Field({ sheet: {}, bodies: { stops: [{}] }, currentStops: stops, stopView: (stop) => stop, ranges: { tissue: { out: [1200, 3600] }, organ: { in: [72000, 144000] } } });
  for (const { distance } of stops) assert.equal(field.shareAt(distance), 0, `${distance}`);
  for (let distance = 1300; distance < 72000; distance *= 1.2) assert.ok(field.shareAt(distance) > 0.95, `${distance}`);
  // It is drawn over the organ it lies on, and before the body's glass, which writes its depth: that cut it along a straight line.
  const laid = (order) => ["standard", "high", "film"].every((level) => [["organ", "organ"], ["organ", "tube"], ["organ", "blade"], ["body", "skin"], ["body", "blade"]].every(([of, kind]) => surfacesOf(level, { of, kind, lamps: lampsOf(), shade: { defines: {}, uniforms: {} } }).every((one) => (of === "organ" ? one.order < order : one.order > order))));
  assert.ok(laid(ORDER) && !laid(5.5));
  // The camera on it: after a drag has moved the aim aside at the organ, the wheel still leads into the cell and stops at the road's end; and the first frame after a rest, which has no time in it, does not end the way.
  const had = globalThis.matchMedia;
  globalThis.matchMedia = () => ({ matches: false });
  try {
    const rig = new OrbitRig(new THREE.PerspectiveCamera(35, 1.6), { addEventListener() {}, removeEventListener() {}, style: {} }, () => {});
    rig.limits = { ...rig.limits, minDistance: 0.03, maxDistance: 1e7 };
    rig.road = () => road;
    rig.setView({ distance: 402000, target: road.at(402000).add(new THREE.Vector3(60000, 20000, 0)), azimuth: 0.5, polar: 0.8 });
    rig.travel = 40; // what a drag leaves behind
    for (let k = 0; k < 90; k++) rig.zoom(0.82), rig.update(0), rig.update(16), rig.update(200);
    assert.ok(Math.abs(rig.distance / road.end - 1) < 0.01 && rig.goal === null && rig.target.distanceTo(road.at(rig.distance)) < 0.05 * rig.distance, `${rig.distance}, ${rig.target.toArray()}`);
  } finally {
    if (had) globalThis.matchMedia = had;
    else delete globalThis.matchMedia;
  }
});

test("a living cell: one of its molecules, pressed, has its own way and time told; the eye that goes with it comes to it softly, stands for a level on its way, and stays where it is at the first touch, at Escape and at all that ends its way", () => {
  const had = [globalThis.matchMedia, globalThis.document], node = () => ({ append(...all) { this.all = all; }, remove() { this.gone = true; }, setAttribute() {}, addEventListener(what, does) { this[what] = does; } });
  Object.assign(globalThis, { matchMedia: () => ({ matches: false }), document: { createElement: node } });
  try {
    const camera = new THREE.PerspectiveCamera(35, 1.6, 0.1, 1000), rig = new OrbitRig(camera, { addEventListener() {}, removeEventListener() {}, style: {} }, () => {}), held = [];
    const stage = { rig, camera, width: 1440, height: 900, level: "high", levels: {}, quality: { choice: "auto", wondering: false }, waiting: null, asked: null, warming: false, cover: null, afterRender: new Set(), invalidate() {}, decoration: { pause() {}, resume() {} } };
    const lens = { stage, u: 1, sizeMode: "real", selected: null, colourBy: "biology", flux: { hold: (id) => held.push(id) }, capabilityByPart: new Map([["cytoplasm", { id: "cap.open" }]]), species: { levels: [{ id: "cell", kept: {} }] }, finery: { row: {} } };
    const walkers = new Walkers([0, 0, 0, 6, 0, 0], { pace: 1, reach: 0.1, seed: 2 });
    for (const _ of walkers.settle());
    const crowd = Object.assign(new Crowd(walkers), { part: "cap.a", zone: { fade: 1 }, alone: () => ({ room: null, reach: 0.1 }), put() {}, half: () => 0.2 }), living = (lens.living = new Living(lens, livingAsked("?living=1"))), set = { crowds: [crowd], zone: { fade: 1 } };
    const press = (k = 0) => { living.roaming = set; living.mark({ id: "cap.a", one: { crowd, k } }); living.choose("cap.a"); return living.marked; }, view = () => Object.values(rig.view()).flatMap((one) => one.toArray?.() ?? one).join();
    rig.setView({ target: new THREE.Vector3(3, 0, 0), distance: 50, azimuth: 0.5, polar: 0.8 });

    // What a press meets: a thing where it is drawn, by a finger also a little beside it; but beside the cell, with a card open, hardly beside it, for there a press closes the card.
    camera.updateMatrixWorld();
    const [x, y] = [0.5, -0.5].map((half, n) => [1440, 900][n] * (0.5 + half * new THREE.Vector3(0, 0, 0).project(camera).getComponent(n))), wide = (0.2 * 0.5 * 900 * camera.projectionMatrix.elements[5]) / camera.position.length(), at = (off, touch, card = null, hit = null) => { lens.selected = card; living.roaming = set; return living.meets(hit, { x: x + wide + off, y }, touch)?.id ?? null; };
    assert.deepEqual([at(-1, false), at(3, false), at(8, true), at(12, true), at(8, true, "cap.b"), at(4, true, "cap.b")], ["cap.a", null, "cap.a", null, null, "cap.a"]);
    const open = { id: "cap.open", point: new THREE.Vector3(0, -5, 0) }, before = { id: "cap.b", point: camera.position.clone().multiplyScalar(0.5) };
    assert.deepEqual([at(-1, false, null, before), at(8, true, null, open), at(8, true, null, { ...open, id: "cap.b" }), at(-1, false, null, { ...before, object: { isLine: true } })], ["cap.b", "cap.a", "cap.b", "cap.a"]); // something stands before it; the open cytoplasm; another part beside it; a line is met from far off
    // Deep in the gel and seen through it: a press on it marks it where its own card opens anyhow, and takes no other part's.
    const deep = (id) => ((living.roaming = { ...set, rooms: { hides: (_, eye, gel) => gel !== Infinity } }), Boolean(living.meets({ id, point: open.point, object: { material: { transparent: true, opacity: 0.3 } } }, { x: x + wide - 1, y })?.one));
    assert.deepEqual([deep("cap.a"), deep("cap.b")], [true, false]);
    living.roaming = set;

    // Its words: its own way and time, summed as the clock changes under it.
    const one = press(), told = () => (one.element(), one.line.textContent);
    assert.deepEqual([held, walkers.held, told()], [["cap.a"], 0, "Where it goes from here is drawn as a line."]);
    for (const dt of [2e-6, 2e-6, 1e-9]) one.step(dt, 0.25);
    const way = Math.hypot(...one.shown);
    assert.ok(Math.abs(one.walker.time - 4.001e-6) < 1e-15 && told() === `${lengthWords(way)} from where you pressed it,\n4.0 microseconds later in the cell.`, told());
    // Seen from near, those of a large crowd in the window go on in every picture, and those out of it too, each once in sixty; a view with no large crowd has none to look for.
    const eye = Object.create(living, { near: { value: 0.1 } }), broad = new Crowd(new Walkers(Array.from({ length: 6000 }, (_, i) => (i % 3 ? 0 : i / 10 - 300)), { pace: 1, reach: 0.1, seed: 3 })), stood = () => broad.walkers.home.filter((x, i) => i % 3 === 0 && x === broad.walkers.at[i]).length, few = { crowds: [crowd] }, both_ = { crowds: [broad, crowd] }, left = [];
    for (const _ of broad.walkers.settle());
    broad.write = () => {};
    for (let n = 0; n < 20; n++) eye.sight(few, 1);
    for (let n = 0; n < 60; n++) eye.sight(both_, 1), broad.step(1e-6, 1 / 60, 0.25, 0), left.push(stood());
    assert.ok(left[12] > 1000 && left[59] === 0, `${left}`);
    // At the fastest speed its line has as many more places as makes it no more angular, and as many in long pictures as in short ones.
    const { slower } = living, many = [[SPEEDS[1].slower, 60], [SPEEDS[4].slower, 60], [SPEEDS[4].slower, 15]].map(([times, rate]) => { const { count } = one.trail; living.slower = times; for (let n = 0; n < rate; n++) one.step(1e-9 / rate, 1 / rate); return one.trail.count - count; });
    living.slower = slower;
    assert.ok(Math.abs(many[0] - 20) < 2 && many[1] > 55 && many[2] > 55, `${many} places in a second`);
    assert.deepEqual([0.42, 1.04, 12.3, 0.038, 4e-4, 2e-5].map(lengthWords), ["0.42 µm", "1.0 µm", "12 µm", "38 nm", "0.40 nm", "less than 0.1 nm"]);

    // With its card open the Scale card is away: it has the motion's switch and its speed too, one setting, and whichever is moved, or the browser's back, both say the same.
    living.knob = { pace: new Pace(lens) };
    const paces = [living.knob.pace, one.pace], say = () => paces.map(({ word, input }) => `${word.textContent}, ${input.disabled ? "off" : "on"}`), both = (words) => assert.deepEqual([...say(), one.motion.textContent], [words, words, `Motion: ${words.endsWith("on") ? "on" : "off"}`]);
    living.knob.pace.tell();
    both("Speed: normal, on"); // as the card opens
    for (const [k, value, words] of [[0, 2, "Speed: fast, on"], [1, 0, "Speed: slow, on"], [1, 1, "Speed: normal, on"]]) (paces[k].input.value = value), paces[k].input.input(), both(words);
    for (const [search, words] of [["?living=500", "Speed: 500 times slowed, on"], ["?living=40", "Speed: fastest, on"]]) (globalThis.location = { search }), living.heed(), both(words);
    one.motion.onclick();
    both("Speed: fastest, off");
    one.motion.onclick();
    living.hasten(5000);
    both("Speed: normal, on");
    delete globalThis.location;

    // Its crowd goes to the card anew only where it was written, or where one sees that this one has gone.
    const puts = [], put = crowd.put, moved = (dt, least) => (puts.splice(0), one.step(dt, 0.25, least), puts.length);
    crowd.put = (k) => puts.push(k);
    assert.deepEqual([moved(1e-12, 1), moved(1e-12, 0), ((crowd.wrote = true), moved(1e-12, 1)), moved(1e-12, 1)], [0, 1, 1, 0]);
    crowd.put = put;

    // The canvas its line is drawn on lies over all of the line that is in the window and no farther, and is not made anew for each step the thing takes.
    const pen = { setTransform(...to) { this.to = to; }, clearRect() {} }, holder = { insertBefore: (one) => (one.parentNode = holder), querySelector: () => null };
    stage.canvas = { parentNode: holder };
    one.canvas = { parentNode: holder, style: {}, getContext: () => pen, remove() { this.away = true; } };
    const lies = (least, most) => {
      assert.equal(one.pen(least, most), pen);
      const [x, y] = [-pen.to[4], -pen.to[5]], { width, height, style } = one.canvas;
      assert.ok(x >= 0 && y >= 0 && x + width <= 1440 && y + height <= 900 && x <= Math.max(0, least[0]) && y <= Math.max(0, least[1]) && x + width >= Math.min(1440, most[0]) && y + height >= Math.min(900, most[1]), `${[x, y, width, height]} for ${[least, most]}`);
      assert.deepEqual([style.transform, style.width], [`translate(${x}px, ${y}px)`, `${width}px`]);
      return [width, height].join();
    };
    assert.deepEqual([lies([700.4, 400], [760, 430]), lies([700.4, 400], [835, 430]), lies([700.4, 400], [780, 430]), lies([-50, 860], [20, 990]), lies([-900, -900], [2000, 2000]), lies([1400, 5], [1500, 20])], ["128,128", "256,128", "256,128", "128,128", "1440,900", "128,128"]);
    assert.deepEqual([one.pen([1441, 5], [1500, 20]), one.canvas.away], [null, true]);
    delete one.canvas;

    // The eye goes with it: there within a few seconds, never past it, and not while a level is on its way or fades in.
    let least = Infinity;
    one.go();
    for (let n = 0; n < 240; n++) one.follow(1 / 60), (least = Math.min(least, rig.target.x - one.shown[0]));
    assert.ok(rig.target.distanceTo(new THREE.Vector3(...one.shown)) < 0.01 && least > -1e-6 && living.led(20, 50), `${rig.target.toArray()}`);
    for (const [what, on, off] of [["waiting", "film", null], ["cover", {}, null], ["warming", true, false], ["asked", () => {}, null]]) {
      one.shown[0] += 1;
      stage[what] = on;
      const stood = view();
      for (let n = 0; n < 5; n++) assert.ok(one.follow(1 / 60) && view() === stood, what);
      stage[what] = off;
      one.follow(1 / 60);
      assert.ok(view() !== stood && one.led, what);
    }
    // What ends that leaves the eye where it is, and an eye that was led into the cell's middle is not thrown out of it until it has gone as far off by itself.
    for (const [what, end] of Object.entries({ drag: () => (rig.azimuth += 0.01), wheel: () => (rig.goal = 40), flight: () => rig.flyTo({ distance: 40 }), escape: () => living.escape(), "the same part again": () => living.choose("cap.a"), another: () => press(1), closed: () => living.choose(null), "sent home": () => living.go(null) })) {
      const { marked } = living.marked ? living : { marked: press() };
      marked.go();
      marked.follow(1 / 60);
      end();
      const stood = view();
      for (let n = 0; n < 3; n++) living.marked?.follow(1 / 60), (rig.flight = rig.goal = null);
      assert.ok(!marked.led && view() === stood && !living.escape(), what);
      assert.equal(living.marked === marked, !["another", "closed", "sent home"].includes(what), what);
      if (living.marked !== marked) assert.ok(marked.said === undefined || marked.said.gone, what);
    }
    assert.deepEqual([walkers.held, stage.afterRender.size, living.led(60, 50), living.led(40, 50), living.led(60, 50)], [-1, 0, true, false, false]);
  } finally {
    for (const [n, name] of ["matchMedia", "document"].entries()) if (had[n]) globalThis[name] = had[n]; else delete globalThis[name];
  }
});

test("a change of species above Standard goes from one whole picture to the other: the old one stands until all the new one wears is made, and anybody who cannot wait meets the new one", () => {
  const done = [], timers = [], touched = new Map(), had = { set: globalThis.setTimeout, clear: globalThis.clearTimeout, add: globalThis.addEventListener, remove: globalThis.removeEventListener };
  Object.assign(globalThis, { setTimeout: (step) => timers.push(step), clearTimeout() {}, addEventListener: (name, over) => touched.set(name, over), removeEventListener: (name) => touched.delete(name) });
  try {
    const say = (name) => () => void done.push(name), domElement = { width: 1440, height: 900 };
    const stage = { renderer: { domElement }, rig: {}, beforeDraw: new Set([say("gel")]), palette: {} };
    const lens = Object.assign(Object.create(CellLens.prototype), {
      active: true, built: true, activeStop: "cell", stage, machine: { open: false }, stops: { schematic: [{ id: "cell" }, { id: "tissue" }] }, sizeMode: "schematic", modes: ["schematic", "real"], root: "the cell",
      zones: [{ parts: [{ colour: say("coloured") }], neutrals: [] }], dress() {}, light() {}, sheetFinery: { dress() {} },
      finery: { row: {}, due: false, dress: say("worn"), *prepare() { for (let piece = 0; piece < 3; piece++) yield void done.push("a piece"); } },
      ...Object.fromEntries(["plan", "clear", "build", "pose", "applyPalette", "enter", "onChrome"].map((name) => [name, say(name)])),
      refresh() { return this.held ? CellLens.prototype.refresh.call(this) : void done.push("what is chosen"); },
    });
    const change = () => ((done.length = timers.length = 0), (stage.needsRender = true), lens.rebuild({ hold: true }), done.splice(0).join()), told = () => [done.splice(0).join(), Boolean(lens.held), stage.beforeDraw.size, touched.size, waits.waiting];
    const making = "plan,clear,build,coloured,pose,onChrome", shown = "applyPalette,pose,worn,onChrome,enter,what is chosen,onChrome", over = [shown, false, 1, 0, false];
    // Made a little at a time; until then no frame is drawn, and nothing under the pointer is the new cell's.
    assert.equal(change(), making);
    assert.deepEqual([lens.update(16, 0), stage.needsRender, lens.pickRoots, lens.fades(), lens.refresh(), ...told()], [false, false, [], false, undefined, "", true, 2, 3, false]);
    timers.shift()();
    assert.deepEqual(told(), [`a piece,a piece,a piece,${shown}`, ...over.slice(1)], "all at once, when the last piece is made");
    // Another choice while it waits: the first is never seen. And the page's bar is told only of a wait that is a long one.
    change();
    assert.equal(change(), making);
    assert.deepEqual(told(), ["", true, 2, 3, false]);
    const { wait } = lens.held, bar = [], off = waits.onChange(() => bar.push(waits.waiting));
    wait.since -= 1e3;
    timers.pop()();
    off();
    assert.deepEqual(bar, [true, false]);
    // A press, a key, a turn of the wheel; a call from the page; a canvas of another size, which is empty.
    const press = (name) => () => touched.get(name)();
    for (const end of [press("pointerdown"), press("keydown"), press("wheel"), () => lens.redress(), () => CellLens.prototype.applyPalette.call(lens, {}), () => { domElement.width += 1; assert.equal(lens.held.stands(), false); lens.showNow(); }]) {
      change();
      end();
      assert.deepEqual(told(), over, String(end));
    }
    // A picture drawn all the same: of the new cell, with what is done before every picture done for it.
    change();
    for (const callback of stage.beforeDraw) callback();
    assert.deepEqual(told(), [`gel,${shown},gel`, ...over.slice(1)]);
    // At once, as ever: at Standard, with transitions off, while the camera flies or another change is on its way, and away from the cell.
    for (const [on, off] of [[() => (lens.finery.row = null), () => (lens.finery.row = {})], [() => (stage.rig.instant = true), () => (stage.rig.instant = false)], [() => (stage.rig.flight = {}), () => (stage.rig.flight = null)], [() => (stage.asked = () => {}), () => (stage.asked = null)], [() => (lens.activeStop = "tissue"), () => (lens.activeStop = "cell")]]) {
      on();
      assert.equal(change(), `plan,clear,build,${shown.replace("what is chosen,", "")}`, String(on)); // the page tells it what is chosen after this
      off();
    }
    assert.ok(!lens.held && !waits.waiting);
    // Opened to scale, where both sizes are drawn at once (E. coli): the schematic cell's beads stand as in a view that opens on them, before any shape is made for them.
    Object.assign(lens, { built: false, sizeMode: "real", stops: { real: lens.stops.schematic }, cells: { schematic: "the schematic cell" }, animate: (...at) => done.push(at.join(" ")) });
    lens.draw();
    assert.equal(done.splice(0).join(), "clear,build,0 0.35 the schematic cell,applyPalette,pose,worn,onChrome,enter");
  } finally {
    Object.assign(globalThis, { setTimeout: had.set, clearTimeout: had.clear, addEventListener: had.add, removeEventListener: had.remove });
  }
});

test("a size chosen before it is drawn: the one shown stands and moves on until it is, the switch says at once what was chosen, and what is chosen next is met by it", () => {
  const done = [], shares = [], say = (name) => () => void done.push(name);
  const lens = Object.assign(Object.create(CellLens.prototype), {
    active: true, built: true, activeStop: "cell", machine: null, modes: ["schematic", "real"], stops: { schematic: [{ id: "cell" }], real: [{ id: "cell" }] }, zones: [], cells: { schematic: {}, real: {} }, sheet: null, flux: { frame: () => false }, finery: { due: false }, model: { get: () => null },
    stage: { rig: {}, invalidate: say("a frame"), meanwhile: () => Object.assign(() => {}, { first: (share) => shares.push(share) }) }, sizeWords: () => ({ card: { schematic: "enlarged", real: "to scale" } }),
    ...Object.fromEntries(["redress", "buildLabels", "refresh", "clear", "build", "show", "onChrome"].map((name) => [name, say(name)])), fades: () => (done.push("fades"), false),
  });
  const pressed = (mode = "real") => {
    lens.leaveSize();
    Object.assign(lens, { sizeMode: "schematic", unmade: { mode: "real", pieces: (function* () { yield; yield; lens.unmade = null; })() } });
    lens.update(16, 0);
    lens.setSizeMode(mode);
    done.length = 0;
  };
  const now = () => [lens.sizeMode, lens.sizeAsked ?? null, Boolean(lens.unmade), waits.waiting], made = "redress,buildLabels,fades,refresh,onChrome";
  pressed();
  lens.update(16, 0);
  assert.deepEqual([now(), lens.sizeNote().text, done.splice(0).join(), shares.length, shares[0], shares[1] > PIECES_MS], [["schematic", "real", true, false], "to scale", "fades", 2, undefined, true], "no block: the picture goes on, and more of each frame is the size's");
  lens.unmade.pieces.next();
  lens.sizeWait.since -= 1e3;
  lens.update(16, 0);
  assert.deepEqual(now(), ["schematic", "real", true, true], "the page's bar is told of a long wait");
  while (!lens.unmade.pieces.next().done && lens.unmade);
  done.length = 0;
  lens.update(16, 0);
  assert.deepEqual([now(), done.splice(0).join()], [["real", null, false, false], `${made},fades`], "there in the frame after its last piece");
  // Back before it was there: called off, and drawn in its own time.
  pressed();
  lens.setSizeMode("schematic");
  assert.deepEqual([now(), done.splice(0).join(), shares.at(-1), lens.sizeNote().text], [["schematic", null, true, false], "onChrome", undefined, "enlarged"]);
  for (let at = 0; at < 3; at++) lens.unmade?.pieces.next(), lens.update(16, 0);
  assert.deepEqual(now(), ["schematic", null, false, false]);
  // Another cell chosen meanwhile is drawn in it; an act that goes by the places in it, and a picture without transitions, have it at once.
  for (const [act, then] of [[() => lens.draw(), "real,true"], [() => lens.focus("a part"), "real,false"], [() => (pressed("schematic"), (lens.stage.rig.instant = true), lens.setSizeMode("real")), "real,false"]]) {
    pressed();
    act();
    const [size, asked, unmade, waiting] = now();
    assert.deepEqual([`${size},${unmade}`, asked, waiting], [then, null, false], String(act));
  }
  assert.ok(!waits.waiting);
  // The proteins that the page's first picture did not wait for (`crowdOf`): it is drawn, stands while they are put in their places, and moves on with them.
  const poses = [];
  lens.stage.rig.instant = false;
  Object.assign(lens, { zones: [{ mode: lens.sizeMode, fade: 1 }], animate: (...at) => poses.push(at), flux: { frame: () => false, still: () => false }, crowdDue: { pieces: [], crowd: { part: { grow: () => true } } } });
  const moves = [lens.update(16, 0), lens.update(16, 0)];
  lens.crowdDue.pieces = null;
  assert.deepEqual([...moves, lens.update(16, 0)], [true, false, true]);
  // In a picture asked to stand (`still=1`) all is in its first place and the page rests, as with less motion. A living cell that stands has a pose of its own, and rests too; of one that stands by its switch the same is asked.
  poses.length = 0;
  const living = { stands: true, step: () => true }, rests = (instant, reducedMotion, one) => (Object.assign(lens, { living: one, clock: 3, resting: 2, crowdDue: null }), (lens.stage.rig.instant = instant), (lens.stage.reducedMotion = reducedMotion), [lens.update(16, 0), ...poses.splice(0).flat()]);
  assert.deepEqual([rests(true, false), rests(false, true), rests(true, false, { ...living, stands: false }), rests(true, false, living), rests(false, false, living)], [[false, 0.35], [false, 0.35], [false, 0.35], [false, 3, 2], [false, 3, 2]]);
  assert.equal(rests(false, false)[0], true);
  // And the look's own drift and shimmer are held from its first picture on, so that two pictures of one address stand at one moment; another view has them as before.
  const named = (...names) => Object.fromEntries(names.map((name) => [name, () => {}]));
  const shown = Object.assign(Object.create(CellLens.prototype), { built: true, root: null, bodies: named("settle", "rest", "leave"), flux: named("shine"), stagePlayer: named("pause"), labels: named("clear"), finery: named("leave"), sheetFinery: named("leave") }, named("dress", "redress", "enter", "refresh", "showNow", "leaveSheet", "leaveSize", "settleColours"));
  shown.stage = { rig: { instant: true }, look: {}, scene: named("add", "remove"), sun: new THREE.DirectionalLight(), decoration: new Decoration(), ...named("dress", "applyPalette") };
  assert.deepEqual([shown.activate(), shown.stage.decoration.tick(16), shown.deactivate(), shown.stage.decoration.tick(16), Object.assign(shown.stage.rig, { instant: false }) && shown.activate(), shown.stage.decoration.tick(16)], [undefined, false, undefined, true, undefined, true]);
  lens.leaveSize();
});

test("the stage: a view opens at Standard, changes once the camera is still, goes down at once, and is Standard with the plain look", () => {
  const { quality } = made(), calls = [], table = { high: {} };
  const camera = new THREE.PerspectiveCamera();
  const stage = Object.assign(Object.create(Stage.prototype), {
    look: new Look(), quality, levels: null, level: "standard", levelListeners: new Set([(level) => calls.push(level)]), shownAbove: new WeakSet(), waiting: null, stillFor: 0, cover: null, warming: null,
    camera, rig: { instant: false, pointers: new Map() }, reducedMotion: true, width: 1400, height: 900, fit: {}, finish: { bloom: { strength: 0 }, setContact(size, asked) { this.asked = asked; }, *making() {} }, numbers: lookNumbers(), afterRender: new Set(),
    renderer: { ratio: 1, getPixelRatio() { return this.ratio; }, setPixelRatio(ratio) { this.ratio = ratio; }, getContext: () => ({ isContextLost: () => true, getExtension: () => null, getParameter: () => null }) }, invalidate() {},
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
    // The card is lost in the page's first seconds: it says nothing of itself then, and is asked again once it is back. (It was held to be one that lacks what High needs, for as long as the page was open.)
    idle();
    assert.deepEqual([quality.met, quality.out, quality.level], [false, null, "standard"]);
    stage.facts = () => CARD;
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
    assert.deepEqual([stage.finish.asked.corners, stage.finish.asked.samples], [true, GRADES.high.contact.samples]);
    // Neighbours work the shade out between them where the view's level has lamps that cast shadows (core/stage.js, `asked`).
    const { levels } = stage;
    for (const [row, shared] of [[{}, false], [{ shadow: { lamps: 1 } }, true]]) {
      stage.levels = { high: row };
      stage.applyLook();
      assert.equal(stage.finish.asked.shared, shared);
    }
    stage.levels = levels;
    stage.applyLook();
    // Film reached where the view has no Film: it stays at the highest it has.
    quality.reach("film");
    assert.deepEqual([stage.level, stage.waiting], ["high", null]);
    // Another view, and back: that view opens where it was, without being called back.
    stage.dress({ rich: false });
    assert.deepEqual([stage.level, stage.renderer.ratio], ["standard", 1]);
    assert.deepEqual([stage.finish.asked.corners, stage.finish.asked.samples], [false, 12], "Standard's contact shade is what it always was");
    stage.dress({ rich: true }, table);
    assert.deepEqual([stage.level, calls.length], ["high", 1]);
    // What a view makes beforehand is made in pieces, a few in each frame, while the picture that stands is drawn; and the change waits for all of it.
    const pieces = [], renderer = Object.assign(stage.renderer, { getContext: () => ({ isContextLost: () => false }) }), maker = function* (level) { for (let at = 0; at < 30; at++) yield (pieces.push(level), LATER); };
    quality.reach("standard");
    while (stage.watchLevel(16)) assert.ok(renderer);
    stage.dress({ rich: true }, table, maker);
    quality.reach("high");
    for (let at = 0; at < 20; at++) assert.ok(stage.watchLevel(16) && stage.level === "standard" && !stage.settled);
    camera.position.x += 1;
    assert.ok(stage.watchLevel(16) && pieces.length === 20, "none while the camera is moved");
    stage.remake(); // another cell: begun anew
    for (count = 0; stage.watchLevel(16); ) count += 1;
    assert.deepEqual([stage.level, count, pieces.length, stage.making], ["high", 30, 50, null]);
    // Called off in the middle: the view is told, so that it lets go of what was made; and nothing is left to do.
    quality.reach("standard");
    while (stage.watchLevel(16)) assert.ok(renderer);
    quality.reach("high");
    assert.ok(stage.watchLevel(16) && stage.making);
    const told = calls.length;
    quality.reach("standard");
    assert.deepEqual([stage.watchLevel(16), stage.level, stage.waiting, stage.making, calls.slice(told)], [false, "standard", null, null, ["standard"]]);
    // A view's own change: made once its pieces are, whether the camera moves or not. One asked for later takes its place, and it can be called back.
    const changed = [];
    for (const [first, then] of [["status", "biology"], ["status", null], ["status", undefined]]) {
      stage.changeWhenMade(() => changed.push(first));
      for (let at = 0; at < 5; at++) assert.ok((camera.position.x += 1) && stage.watchLevel(16) && !stage.settled);
      assert.deepEqual(waits.names, ["the picture"], "waited for: the page's bar");
      if (then !== undefined) stage.changeWhenMade(then && (() => changed.push(then)));
      for (count = 0; stage.watchLevel(16); ) assert.ok((count += 1) < 40);
      stage.tellWait(); // as the frame does after it
      assert.deepEqual([stage.settled, stage.asked, waits.names], [true, null, []], "made or called off, nobody waits");
    }
    assert.deepEqual(changed, ["biology", "status"]);
    // What a view makes ahead, in the page's own time: a list at a time in the order they came, also while the camera moves; one that is needed goes before the others.
    const done = [], list = function* (name, many = 3) { for (let at = 0; at < many; at++) yield (done.push(name), LATER); };
    stage.aside = new Set();
    const [, second, third] = ["a", "b", "c"].map((name) => stage.meanwhile(list(name)));
    for (count = 0; count < 3; count++) assert.ok((camera.position.x += 1) && stage.watchLevel(16));
    assert.deepEqual(done, ["a", "a"], "the first after a frame that is the picture's own, and nothing of the others");
    third.first();
    second();
    for (count = 0; stage.watchLevel(16); ) assert.ok((count += 1) < 40);
    assert.deepEqual([done.join(""), third.first(), stage.aside.size], ["aaccca", false, 0]);
    // The card is lost: nothing is made and no frame is asked for until it is back; whoever had something made can tell that it has gone.
    const { getContext } = stage.renderer, held = stage.meanwhile(list("e"));
    stage.renderer.getContext = () => ({ ...getContext?.(), isContextLost: () => true });
    done.length = 0;
    assert.deepEqual([stage.watchLevel(16), stage.watchLevel(16), done.length, held.gone], [false, false, 0, false]);
    stage.renderer.getContext = getContext;
    stage.aside.clear();
    assert.ok(held.gone);
    // And a mark set before that is answered with nothing, for good: there is nothing to wait for.
    for (const [answer, over] of [[2, true], [null, true], [0, false]]) {
      const program = { isReady: () => true, getUniforms() {} }, programs = [], surface = new THREE.MeshBasicMaterial(), pieces = shadersOf({
        info: { programs }, getRenderTarget: () => null, setRenderTarget() {}, render() {}, compile() { if (!programs.length) programs.push(program); }, properties: { get: () => ({ programs }) },
        getContext: () => ({ isContextLost: () => false, fenceSync: () => ({}), SIGNALED: 2, getSyncParameter: () => answer }),
      }, [new THREE.Mesh(new THREE.BufferGeometry(), surface)], { scene: new THREE.Scene(), camera });
      let left = 20;
      while (left && !pieces.next().done) left -= 1;
      assert.equal(left > 0, over, `${answer}`);
    }
    // three.js knows a shader by the facts of the shape too: a sheet is of the kind the passes draw with, and one surface on two kinds of shape has two.
    const surface = new THREE.MeshBasicMaterial(), asks = [], { attributes } = new FullScreenQuad(surface)._mesh.geometry, facts = (shape) => Object.entries(shape).map(([name, { itemSize }]) => `${name} ${itemSize}`).join();
    assert.equal(facts(sheetOf(surface).geometry.attributes), facts(attributes));
    const cards = { info: { programs: [] }, getRenderTarget: () => null, setRenderTarget() {}, render() {}, compile: ({ traverse }) => traverse((thing) => asks.push(Boolean(thing.geometry.attributes.normal))), properties: { get: () => ({}) }, getContext: () => ({ isContextLost: () => true }) };
    assert.ok([...shadersOf(cards, [sheetOf(surface), sheetOf(surface), new THREE.Mesh(new THREE.PlaneGeometry(2, 2), surface)], { scene: new THREE.Scene(), camera })].length);
    assert.deepEqual(asks, [false, true]);
    const said = (level) => level === "high" && done.push(level);
    stage.levelListeners.add(said);
    // A level the page goes to by itself comes after them; one the visitor chose, and a change of the view's own, before; and what somebody has come to wait for, before those.
    for (const [ask, order] of [[() => quality.reach("high"), "ddhigh"], [() => { quality.choice = "high"; quality.reach("high"); }, "highdd"], [() => stage.changeWhenMade(() => done.push("own")), "owndd"], [(ahead) => { ahead.first(40); quality.choice = "high"; quality.reach("high"); }, "ddhigh"]]) {
      quality.reach("standard");
      while (stage.watchLevel(16)) assert.ok(renderer);
      [done.length, calls.length] = [0, 0];
      ask(stage.meanwhile(list("d", 2)));
      for (count = 0; stage.watchLevel(16); ) assert.ok((count += 1) < 60);
      while (stage.aside.size) stage.watchLevel(16);
      assert.equal(done.join(""), order);
    }
    stage.levelListeners.delete(said);
    quality.choice = "auto";
    quality.reach("standard");
    while (stage.watchLevel(16)) assert.ok(renderer);
    stage.dress({ rich: true }, table);
    quality.reach("high");
    while (stage.watchLevel(16)) assert.ok(renderer);
    calls.length = 1;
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

test("a change of level comes to rest whenever its shaders are ready, at once in the frame that began it or later: a frame asked for within a frame is given", () => {
  // The page's own frame loop, with a browser that gives a frame only where one is asked for. Until 24 December 2026 a change whose
  // shaders all stood already ended within its own frame: the old picture stayed on the new one, with no names, until the next touch.
  for (const [ready, still] of [[true, false], [false, false], [true, true]]) {
    const { quality } = made(), asked = [], later = [], table = { high: {} }, drawn = [];
    let covers = 0, laid = 0, clock = 0, compiled = ready;
    const surface = () => ({ style: {}, getContext: () => ({ drawImage() {} }), setAttribute() {}, remove: () => (covers -= 1), getBoundingClientRect: () => ({}) });
    const canvas = { width: 10, height: 10, parentNode: {}, ownerDocument: { createElement: surface }, after: () => (covers += 1) };
    const globals = { requestAnimationFrame: (callback) => asked.push(callback), document: { visibilityState: "visible" }, window: { devicePixelRatio: 1 }, getComputedStyle: () => ({}), setTimeout: (callback, ms) => (later.push({ callback, at: clock + ms }), later.length), clearTimeout: (id) => id && (later[id - 1].callback = null) };
    const had = Object.fromEntries(Object.keys(globals).map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]));
    const stage = Object.assign(Object.create(Stage.prototype), {
      canvas, look: new Look(), quality, levels: null, level: "standard", levelListeners: new Set(), listeners: new Set(), shownAbove: new WeakSet(), waiting: null, stillFor: 0, cover: null, warming: null, needsRender: false, running: false, last: 0,
      scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(), rig: { instant: false, pointers: new Map(), update: () => false }, reducedMotion: still, width: 1400, height: 900, fit: {}, finish: null, numbers: lookNumbers(), afterRender: new Set([() => (laid = drawn.length)]),
      decoration: { tick: () => false }, facts: () => CARD, draw() { drawn.push(this.level); },
      renderer: {
        getPixelRatio: () => 1, setPixelRatio() {}, getRenderTarget: () => null, setRenderTarget() {}, render() {}, info: { programs: [] },
        // The card says of a mark it was given whether it has come as far; a browser that says so of a shader itself is asked that too.
        getContext: () => ({ isContextLost: () => false, flush() {}, fenceSync: () => ({}), SYNC_STATUS: 1, SIGNALED: 2, getSyncParameter: () => (compiled ? 2 : 0) }),
        properties: { get: () => ({ programs: stage.renderer.info.programs }) },
        compile() { this.info.programs.push({ isReady: () => compiled, getUniforms: () => assert.ok(compiled, "asked before it is there, the page would stand still for it") }); },
      },
    });
    stage.scene.add(new THREE.Mesh());
    for (const [name, value] of Object.entries(globals)) Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
    try {
      quality.onChange(() => stage.applyLook());
      quality.open("high");
      stage.dress({ rich: true }, table);
      quality.meet(null);
      for (let step = 0; step < 400; step++) {
        clock += 16;
        if (clock > 1000) compiled = true;
        for (const callback of asked.splice(0)) callback(clock);
        for (const wait of later) if (wait.callback && wait.at <= clock) [wait.callback, wait.done] = [null, wait.callback()];
      }
      const said = JSON.stringify({ ready, still });
      assert.deepEqual([stage.level, stage.settled, covers, stage.running, stage.needsRender], ["high", true, 0, false, false], said);
      assert.ok(drawn.at(-1) === "high" && laid === drawn.length, `${said}: the names are laid out over the picture that stands`);
    } finally {
      for (const [name, was] of Object.entries(had)) if (was) Object.defineProperty(globalThis, name, was); else delete globalThis[name];
    }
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
  // Folded (graphicsPlace), its list offers the same four through the same call; the button is named and says what it opens.
  assert.match(viewer, /CHOICES\.map\(\(\[word, name\]\) => h\("button", \{[^\n]*this\.setQuality\(word\)\)/);
  assert.match(viewer, /class: "graphics-toggle card"[^\n]*"aria-expanded": "false", "aria-controls": "cells-graphics"/);
  assert.match(viewer, /this\.graphicsToggle\.setAttribute\("aria-label", `Graphics: /);
  const styles = text("src/ui/styles.js");
  for (const rule of [/\.graphics-switch \.seg button \{[^}]*font-size: (\d+)px/, /\.graphics-note \{[^}]*font-size: (\d+)px/]) assert.ok(Number(rule.exec(styles)[1]) >= 12);
});

// How large the page's words are seen is a browser's to say (tools/lib/seen_text.mjs, seenRow: a row in each family of
// views). Here: that no size is written under the least, and that no size hangs on something else, but those named.
test(`no word of the page is written under ${LEAST} px`, () => {
  const LET_BY = [
    // [the file, the size as written, why]
    ["src/charts/scene.js", "fix(item.size)", "a scene's text as an SVG element: its size is the scene's own, read where each is given"],
    ["src/charts/scene.js", "${item.size}px", "the same, painted for a saved picture"],
  ];
  const files = readdirSync(path.join(ROOT, "src"), { recursive: true }).filter((file) => /\.(js|css|html)$/.test(file)).map((file) => `src/${file.split(path.sep).join("/")}`);
  const underIn = (file, source) => declaredSizes(source).filter((one) => one.size !== null && !(one.size >= LEAST)).filter((one) => !LET_BY.some(([where, words]) => where === file && one.words === words)).map((one) => `${file}:${one.line}: ${one.words}`);
  const read = files.map((file) => [file, text(file)]);
  assert.ok(read.flatMap(([, source]) => declaredSizes(source)).length > 300, "the page's sizes are read");
  assert.deepEqual(read.flatMap(([file, source]) => underIn(file, source)), []);
  for (const [file, words] of LET_BY) assert.ok(declaredSizes(text(file)).some((one) => one.words === words), `${file} still writes ${words}`);
  // Planted: each way a size can be written, a little too small, is caught; the same at the least is not.
  for (const [plant, least] of [
    [".a { font-size: 11.5px; }", ".a { font-size: 12px; }"],
    [".a{font-size:11px}", ".a{font-size:12px}"],
    [".a { font: 600 10.5px/1.2 var(--font-mono); }", ".a { font: 600 12px/1.2 var(--font-mono); }"],
    [".a { font: italic 500 11px var(--font-body); }", ".a { font: italic 500 12px var(--font-body); }"],
    [".labels { --label: 11.5px; }", ".labels { --label: 12px; }"],
    [".labels { --label-least: 0px; }", ".labels { --label-least: 12px; }"],
    [".a { font-size: calc(11 * var(--label-px)); }", ".a { font-size: max(var(--label-least), calc(11 * var(--label-px))); }"],
    [".a { font-size: clamp(11px, 2vw, 16px); }", ".a { font-size: clamp(12px, 2vw, 16px); }"],
    [".a { font-size: .8em; }", ".a { font-size: inherit; }"],
    [".a { font-size: 85%; }", ".a { font: inherit; }"],
    [".a { font-size: smaller; }", ".a { font-size: 13px; }"],
    ['h("div", { style: "height: 22px; font-size: 10.5px; line-height: 1.2" })', 'h("div", { style: "height: 22px; font-size: 12px; line-height: 1.2" })'],
    ['svg("tspan", { dy: -4, "font-size": "0.8em" }, words)', 'svg("tspan", { dy: -4, "font-size": "12" }, words)'],
    ['Object.assign(box.style, { font: "11px/1.3 var(--font-body)" });', 'Object.assign(box.style, { font: "12px/1.3 var(--font-body)" });'],
    ['box.style.fontSize = "11px";', 'box.style.fontSize = "12px";'],
    ["export const SMALL = 10.5;", "export const SMALL = 12;"],
    ['items.push(text(4, y, words, ink, { size: 11, cls: "ch-row-name" }));', 'items.push(text(4, y, words, ink, { size: 12, cls: "ch-row-name" }));'],
  ]) assert.deepEqual([underIn("src/a.js", plant).length, underIn("src/a.js", least).length], [1, 0], plant);
});
