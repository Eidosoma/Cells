// The quality levels (src/core/quality.js; docs/FLUX_AND_LOOK.md, "Quality levels"): their rules with made-up facts and
// frame times, the light and the shadows a level lays over a view, and the grounds it may stand on. No browser and no
// graphics card: what the levels look like is not tested here.
//
//   node --test tests/quality.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { ROOT } from "../tools/lib/build_page.mjs";
import { LEVELS, GRADES, GROUNDS, Quality, pixelsFor } from "../src/core/quality.js";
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

test("the address asks for a level; a word that is none is passed over", () => {
  const quality = new Quality();
  let heard = 0;
  quality.onChange(() => (heard += 1));
  assert.deepEqual([quality.level, quality.ask("best"), quality.ask(null), heard], ["standard", false, false, 0]);
  assert.deepEqual([quality.ask("high"), quality.level, heard], [true, "high", 1]);
  assert.match(text("src/ui/viewer.js"), /this\.stage\.quality\.ask\(query\.get\("quality"\)\)/);
});
