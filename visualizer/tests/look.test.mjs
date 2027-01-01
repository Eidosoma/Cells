// The resting look of the Cell view (src/core/look.js, passes.js, materials.js): which
// effects are drawn, what a device that cannot keep up gives up and in what order, the
// clock of decoration, what takes part in contact shade, and what the shader hooks add.
// The drawing itself is checked with real input by tools/check_look.mjs.

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import * as THREE from "three";
import { Look, Decoration, EFFECTS, STEPS, SLOW_MS, WINDOW, SETTLE, WINDOW_MS, SETTLE_MS, WINDOW_LEAST, SETTLE_LEAST, stepFor } from "../src/core/look.js";
import { soften, enrich, jostle, lookNumbers, roundedSlab, TEXTURES } from "../src/core/materials.js";
import { solid, Finish, IN_SHADER } from "../src/core/passes.js";
import { Partly } from "../src/core/partly.js";
import { ShadowPatches } from "../src/core/shadow_patches.js";
import { PATCH, PATCHES, PATCHES_ACROSS } from "../src/core/settled/light.js";
import { makeEnvironment, makeStudio } from "../src/core/environment.js";
import { Stage, disposeTree } from "../src/core/stage.js";
import { CellLens, LOOK } from "../src/lenses/cell.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (file) => readFileSync(path.join(ROOT, file), "utf8");
const SEVEN = ["reflections", "filmic", "translucency", "contact", "texture", "drift", "shimmer"];

/** Feed a look frames of one length: the frames it lets pass first, then full windows. */
function frames(look, milliseconds, windows = 1) {
  let stepped = 0;
  for (let index = 0; index < SETTLE + WINDOW * windows; index++) if (look.frame(milliseconds)) stepped += 1;
  return stepped;
}

test("the seven effects the user chose, and no bloom among them", () => {
  assert.deepEqual(EFFECTS.map((effect) => effect.id), SEVEN);
  for (const effect of EFFECTS) assert.ok(effect.label && effect.cost, `${effect.id} says what it is and what a frame pays for it`);
  assert.ok(!EFFECTS.some((effect) => /bloom/i.test(effect.id + effect.label)), "bloom is kept for flux");
});

test("a view that does not ask keeps the look it had; one that asks gets all seven", () => {
  const look = new Look();
  assert.equal(look.choice, "rich", "rich is the default choice");
  assert.deepEqual(look.drawn(), [], "but nothing is drawn for a view that has not asked");
  assert.equal(look.contact, 0);
  look.want(true);
  assert.deepEqual(look.drawn(), SEVEN);
  assert.equal(look.contact, 1);
  assert.equal(look.says(), null, "all that was chosen is drawn: nothing to say");
  look.want(false);
  assert.deepEqual(look.drawn(), []);
});

test("plain is the look as it was; choosing is told to whoever listens", () => {
  const look = new Look();
  let told = 0;
  look.onChange(() => (told += 1));
  look.want(true);
  assert.equal(look.choose("plain"), true);
  assert.deepEqual(look.drawn(), []);
  assert.equal(look.says(), null);
  assert.equal(look.choose("rich"), true);
  assert.deepEqual(look.drawn(), SEVEN);
  assert.equal(look.choose("gaudy"), false, "an unknown word changes nothing");
  assert.deepEqual(look.drawn(), SEVEN);
  assert.equal(told, 3);
});

test("a device that cannot keep up gives up contact shade at half size, then all of it, then the rest; never the other way", () => {
  const look = new Look();
  look.want(true);
  assert.equal(frames(look, 12, 4), 0, "fast frames: nothing is given up");
  assert.equal(look.step, 0);
  // Slow frames, a window at a time.
  assert.equal(frames(look, 60), 1);
  assert.equal(look.contact, 0.5, "first, contact shade at half size");
  assert.deepEqual(look.drawn(), SEVEN, "every effect is still drawn");
  assert.match(look.says(), /half size/);
  assert.equal(frames(look, 60), 1);
  assert.equal(look.contact, 0, "then contact shade off");
  assert.deepEqual(look.drawn(), SEVEN.filter((id) => id !== "contact"));
  assert.match(look.says(), /Contact shade is off/);
  assert.equal(frames(look, 60), 1);
  assert.deepEqual(look.drawn(), ["reflections", "filmic"], "then the rest of what costs something in each frame");
  assert.match(look.says(), /Only studio reflections and filmic light/);
  assert.equal(frames(look, 60, 3), 0, "there is no further step");
  assert.equal(look.step, STEPS.length - 1);
  assert.equal(frames(look, 5, 6), 0, "and fast frames never bring anything back by themselves");
  assert.deepEqual(look.drawn(), ["reflections", "filmic"]);
  // The visitor choosing the look again starts afresh.
  look.choose("rich");
  assert.deepEqual(look.drawn(), SEVEN);
  assert.equal(look.contact, 1);
});

test("the judgement is the middle frame of a window, after the frames that are let pass", () => {
  const look = new Look();
  look.want(true);
  // At ten frames a second or faster the frames come first: SETTLE of them are let pass. (Slower, SETTLE_MS of them:
  // see the next test. Until 5 December 2026 this row let pass 30 frames of 400 ms, twelve seconds, which the rule
  // now bounds in time.)
  for (let index = 0; index < SETTLE; index++) assert.equal(look.frame(SETTLE_MS / SETTLE), false, "the first frames after a change are let pass: shaders compile");
  for (let index = 0; index < WINDOW - 1; index++) assert.equal(look.frame(SLOW_MS * 1.5), false);
  assert.equal(look.frame(SLOW_MS * 1.5), true, "a full window of slow frames steps down");
  // A single slow frame among fast ones does not.
  const steady = new Look();
  steady.want(true);
  for (let index = 0; index < SETTLE + WINDOW * 3; index++) steady.frame(index % WINDOW === 3 ? 100 : 14);
  assert.equal(steady.step, 0);
  // Nor a burst of long frames while a part is built or its shaders compile: fewer than half the window.
  const hitched = new Look();
  hitched.want(true);
  for (let index = 0; index < SETTLE + WINDOW * 3; index++) hitched.frame(index % WINDOW < 20 ? 100 : 14);
  assert.equal(hitched.step, 0, "twenty long frames in forty-five say nothing of the device");
  // A browser that holds the page to thirty frames a second is not a device that cannot keep up.
  const capped = new Look();
  capped.want(true);
  for (let index = 0; index < SETTLE + WINDOW * 4; index++) capped.frame(1000 / 30 + (index % 2 ? 0.4 : -0.4));
  assert.equal(capped.step, 0);
  // One that manages twenty does step down.
  const slow = new Look();
  slow.want(true);
  for (let index = 0; index < SETTLE + WINDOW; index++) slow.frame(50);
  assert.equal(slow.step, 1);
  assert.equal(SLOW_MS, 40, "not smooth means under twenty-five frames a second");
});

// What the stage told the look, frame by frame, while the spatial replay's view played in software (SwiftShader, one
// core, 1440 by 900; 5 December 2026), in milliseconds: from the first moving frame of ten openings in the whole look
// (nine with the look held, so that nothing stepped; the fourth up to its first step), and after each step of the
// fourth. The short gaps among the
// long are real: the browser lets the page hand over two or three frames before it has drawn the first, and the gap
// after them pays for all; after a step, the frames already handed over still come, at the old cost.
const OPENINGS = [
  [6633, 33.4, 7016.4, 3266.5, 100.1, 6233, 3149.9, 6333.1, 250, 83.2, 3183.3, 9499.6, 100, 3383.2],
  [6549.7, 33.4, 6733, 333.4, 3149.9, 6266.4, 2999.9, 3349.8, 3583.2, 3199.9, 3466.5, 2999.8],
  [6583, 16.7, 6966.4, 100, 3266.5, 3199.9, 3149.8, 3133.2, 3283.2, 3499.9, 3333.2, 3416.6],
  [5149.8, 50, 5616.4, 3116.6, 216.6, 6233.1],
  [6499.8, 16.7, 3816.5, 3216.5, 6266.4, 6049.8, 3133.1, 233.3, 83.4, 3516.5, 3283.2],
  [6466.4, 16.7, 6983, 33.3, 3183.2, 3149.9, 3216.5, 3149.9, 9999.6, 233.3, 3166.6, 3149.9],
  [5133.1, 50, 5749.7, 16.7, 3216.5, 3166.6, 3166.5, 3133.2, 3149.9, 6566.4, 3233.2, 66.7, 3199.9],
  [9599.6, 16.8, 6899.6, 66.8, 3249.9, 3149.8, 3149.9, 3133.2, 3566.5, 6566.4],
  [5183.1, 50, 5416.4, 333.4, 3149.8, 3149.9, 3199.8, 3149.9, 3133.3, 3133.1, 3516.6, 3216.5, 3116.5],
  [6466.4, 50, 6883.1, 100, 3216.5, 3149.9, 3133.2, 3116.6, 3133.1, 3499.9, 3183.2],
];
const AFTER_STEP = {
  2: [3016.6, 233.3, 3149.8, 150.1, 150, 166.6, 183.3, 150, 166.7, 250, 66.6, 266.7, 83.3, 250, 150, 150, 200, 216.6, 200, 183.3, 233.3, 150.1, 83.3, 250, 200, 216.6, 350, 83.4, 283.3, 200, 83.3, 250, 66.7, 233.3, 83.4, 233.3],
  3: [166.6, 150, 166.7, 149.9, 150.1, 149.9, 83.3, 150.1, 183.3, 166.7, 149.9, 166.8, 150, 250, 150, 166.6, 66.7, 233.2, 166.7, 150.1],
};

/**
 * A device whose frames take `gaps(step, k)` milliseconds, k counted from when the look took that step, played for
 * `seconds` or until the last step. Returns each step reached: the frames, and the seconds from the first frame that
 * moved, until it was judged (the first gap is the time before that frame).
 */
function play(look, gaps, seconds = 120) {
  const reached = [];
  let elapsed = 0, frames = 0, k = 0;
  while (elapsed < seconds * 1000 && look.step < STEPS.length - 1) {
    const gap = gaps(look.step, k++);
    if (frames > 0) elapsed += gap;
    frames += 1;
    if (look.frame(gap)) {
      reached.push({ step: look.step, frames, seconds: elapsed / 1000 });
      k = 0;
    }
  }
  return reached;
}

test("the judgement keeps pace with the device: a window ends at its frames or at its time, never short of its least frames", () => {
  // The bounds, and the paces at which the time comes before the frames.
  assert.equal(SETTLE_MS / SETTLE, 100, "frames are let pass by the time only below ten frames a second");
  assert.equal(WINDOW_MS / WINDOW, 200, "and a window is ended by its time only below five frames a second");
  assert.ok(WINDOW_LEAST >= 3 && WINDOW_LEAST % 2 === 1, "the middle of three or more: one long frame decides nothing");
  assert.ok(SETTLE_LEAST >= 2, "the frame on its way when the look changed, and the one that compiles");
  // How far one judgement steps: to the first step that could bring the middle frame under SLOW_MS.
  assert.equal(stepFor(0, 60), 1, "a little too slow: contact shade at half size");
  assert.equal(stepFor(0, SLOW_MS * 4), 1, "four times too slow: half size could still do it, were contact shade all of the frame");
  assert.equal(stepFor(0, SLOW_MS * 4 + 1), 2, "slower: a quarter of the pixels cannot help, so contact shade goes");
  assert.equal(stepFor(0, 3200), 2, "a device eighty times too slow does not try half size first");
  assert.equal(stepFor(1, 3200), 2);
  assert.equal(stepFor(2, 41), 3);
  assert.equal(stepFor(3, 3200), 3, "and nothing lies below the last step");

  // A device at 16 ms keeps everything.
  const card = new Look();
  card.want(true);
  assert.deepEqual(play(card, () => 1000 / 60, 120), [], "two minutes at sixty frames a second: nothing is given up");
  assert.equal(card.step, 0);

  // One at 60 ms steps as it always did: SETTLE frames let pass, a WINDOW judged, one step each time.
  const near = new Look();
  near.want(true);
  assert.deepEqual(play(near, () => 60).map(({ step, frames }) => [step, frames]), [[1, SETTLE + WINDOW], [2, 2 * (SETTLE + WINDOW)], [3, 3 * (SETTLE + WINDOW)]]);
  // One at 100 ms, the slowest that the frames alone judge, tries half size first too.
  const tenth = new Look();
  tenth.want(true);
  assert.deepEqual(play(tenth, () => 100).map(({ step, frames }) => [step, frames]), [[1, SETTLE + WINDOW], [2, 2 * (SETTLE + WINDOW)], [3, 3 * (SETTLE + WINDOW)]]);
  // One at 200 ms skips half size, which could not help it; three seconds are let pass and nine judged.
  const fifth = new Look();
  fifth.want(true);
  assert.deepEqual(play(fifth, () => 200).map(({ step, frames }) => [step, frames]), [[2, SETTLE_MS / 200 + WINDOW_MS / 200], [3, 2 * (SETTLE_MS / 200 + WINDOW_MS / 200)]]);
  // At 400 ms the time ends what is let pass (2.8 s after seven frames, 3.2 s after eight) and then the window (23 frames, 9.2 s).
  const slow = new Look();
  slow.want(true);
  for (let index = 0; index < 8 + 22; index++) assert.equal(slow.frame(400), false, `frame ${index + 1}`);
  assert.equal(slow.frame(400), true, "eight let pass and twenty-three judged, not thirty and forty-five");
  assert.equal(slow.step, 2);

  // The page drawn in software, as recorded: from each opening, contact shade goes (a picture that plays, five or six
  // frames a second there) within sixteen seconds of the first moving frame, half size never tried, and the lowest step
  // within thirty. The first frame drawn with a step comes one to three frames later: about three seconds a frame before
  // contact shade goes.
  OPENINGS.forEach((opening, n) => {
    const software = new Look();
    software.want(true);
    const told = [];
    software.onChange(() => told.push(software.step));
    const reached = play(software, (step, k) => (step === 0 ? opening : AFTER_STEP[step] ?? [SLOW_MS])[k % (step === 0 ? opening : AFTER_STEP[step] ?? [SLOW_MS]).length]);
    const said = `opening ${n + 1}: ${JSON.stringify(reached)}`;
    assert.deepEqual(reached.map((item) => item.step), [2, 3], said);
    assert.ok(!told.includes(1), `contact shade at half size is never drawn (${said})`);
    assert.ok(reached[0].seconds < 16, `contact shade off within sixteen seconds (${said})`);
    assert.ok(reached[1].seconds < 30, `the lowest step within thirty (${said})`);
  });
  // Where frames came every 3.1 s, judged by frames alone, the first step took 75 frames: almost four minutes.
  assert.ok((SETTLE + WINDOW) * 3100 > 230000);
});

test("a burst of long frames among fast ones, or a pause, steps nothing", () => {
  const fast = 1000 / 60;
  const run = (pattern, frames) => {
    const look = new Look();
    look.want(true);
    let stepped = 0;
    for (let index = 0; index < frames; index++) if (look.frame(pattern(index))) stepped += 1;
    return [stepped, look.step];
  };
  // A compile when a part is built: two frames of two and a half seconds in a row, every 45 frames, wherever a window begins.
  for (let offset = 0; offset < WINDOW; offset += 4) assert.deepEqual(run((index) => ((index + offset) % WINDOW < 2 ? 2500 : fast), 2000), [0, 0], `hitches at ${offset}`);
  // Right after a change: what compiles is let pass, however long.
  assert.deepEqual(run((index) => (index < 2 ? 20000 : fast), 600), [0, 0]);
  // Two stalls in a row of four seconds each, as the first frames of a window: the window still ends at its frames.
  assert.deepEqual(run((index) => (index === SETTLE || index === SETTLE + 1 ? 4000 : fast), 600), [0, 0]);
  // A window hidden for ten minutes: the frame that follows it is one frame, among fast ones.
  for (const at of [0, 1, SETTLE, SETTLE + 1, SETTLE + 2, SETTLE + 20]) assert.deepEqual(run((index) => (index === at ? 600000 : fast), 600), [0, 0], `a pause at frame ${at}`);
  // Twenty frames of a tenth of a second in forty-five, as before: nothing.
  assert.deepEqual(run((index) => (index % WINDOW < 20 ? 100 : 14), SETTLE + WINDOW * 6), [0, 0]);
  // But a device that stalls nine seconds in more than half of a window's frames is slow, whatever its other frames.
  assert.deepEqual(run((index) => (index >= SETTLE && index < SETTLE + 2 ? 4600 : fast), SETTLE + 3), [1, 2]);
});

test("the stage tells the look each frame's whole time, while the playhead's step still stops at a tenth of a second", () => {
  const had = { document: Object.getOwnPropertyDescriptor(globalThis, "document"), frame: globalThis.requestAnimationFrame };
  if (!had.document) globalThis.document = { visibilityState: "visible" };
  globalThis.requestAnimationFrame = () => 0;
  try {
    const seen = [], steps = [];
    const stage = {
      last: 0,
      moving: false,
      needsRender: false,
      listeners: new Set(),
      afterRender: new Set(),
      rig: { update: (dt) => (steps.push(dt), true) }, // a picture that moves
      decoration: { tick: () => false },
      numbers: { time: { value: 0 } },
      draw() {},
      renderer: { getContext: () => ({ isContextLost: () => false }) },
      look: { frame: (milliseconds) => seen.push(milliseconds) },
    };
    for (const time of [3100, 6200, 9300, 12400]) Stage.prototype.frame.call(stage, time);
    assert.deepEqual(steps, [100, 100, 100, 100], "what glides moves by a tenth of a second at most, as before");
    assert.deepEqual(seen, [3100, 3100, 3100], "the look hears 3.1 s for each frame that followed a moving one");
  } finally {
    if (!had.document) delete globalThis.document;
    if (had.frame) globalThis.requestAnimationFrame = had.frame;
    else delete globalThis.requestAnimationFrame;
  }
});

test("held: every effect stays on whatever the frame rate (the word 'full', and a switch set by hand)", () => {
  const full = new Look();
  full.want(true);
  full.choose("full");
  assert.equal(frames(full, 200, 5), 0);
  assert.deepEqual(full.drawn(), SEVEN);
  assert.equal(full.says(), null);
  const tried = new Look();
  tried.want(true);
  tried.set("contact", false);
  assert.deepEqual(tried.drawn(), SEVEN.filter((id) => id !== "contact"));
  assert.equal(tried.contact, 0);
  assert.equal(frames(tried, 200, 5), 0, "the visitor is judging: the fallback rests");
  tried.set("contact", true);
  assert.equal(tried.contact, 1);
  tried.set("sparkle", true);
  assert.deepEqual(tried.drawn(), SEVEN, "an unknown effect is not one");
  tried.choose("rich");
  assert.equal(tried.held, false, "choosing the look again hands the judging back");
});

test("decoration stands still for reduced motion and while anything holds it", () => {
  const clock = new Decoration();
  assert.equal(clock.tick(500), true);
  assert.equal(clock.time, 0.5);
  clock.pause("flux");
  clock.pause("flux");
  assert.equal(clock.moving, false);
  assert.equal(clock.tick(500), false);
  assert.equal(clock.time, 0.5, "held: the clock does not run");
  clock.pause("another");
  clock.resume("flux");
  assert.equal(clock.moving, false, "still held by the other");
  clock.resume("another");
  assert.equal(clock.tick(250), true);
  assert.equal(clock.time, 0.75);
  const still = new Decoration({ still: true });
  assert.equal(still.tick(1000), false);
  assert.equal(still.time, 0);
});

test("what takes part in contact shade: solid parts only", () => {
  const part = (options, data = {}) => Object.assign(new THREE.MeshStandardMaterial(options), { userData: data });
  assert.equal(solid(part({}, { solidDepth: true })), true, "a solid part");
  assert.equal(solid(part({ transparent: true, opacity: 0.78 }, { solidDepth: true })), true, "the nucleus: a little clear, made to hide what lies behind it");
  assert.equal(solid(part({ transparent: true, opacity: 0.44, depthWrite: false }, { solidDepth: false })), false, "glass takes no part");
  assert.equal(solid(part({ transparent: true, opacity: 0.14 }, { solidDepth: true })), false, "nor a part dimmed while another is in focus");
  assert.equal(solid(part({}, { solidDepth: true, sketch: true })), false, "nor a sketch");
  assert.equal(solid(part({}, { solidDepth: true, noContact: true })), false, "nor what drifts");
  assert.equal(solid(new THREE.MeshBasicMaterial({ colorWrite: false })), false, "nor a body that is only there to be clicked");
  assert.equal(solid(new THREE.MeshBasicMaterial({ wireframe: true })), false);
  assert.equal(solid(part({ depthWrite: true, transparent: true, opacity: 0.8 })), true, "scenery made solid counts by what it was made to be");
  assert.equal(solid(null), false);
  assert.equal(solid([part({})]), false);
});

test("the finishing passes cost nothing until asked for, and bloom shines only from what was marked", () => {
  const finish = new Finish({});
  assert.equal(finish.active, false);
  finish.setContact(0.5, { reach: 2 });
  assert.equal(finish.active, true);
  assert.equal(finish.contact.reach, 2);
  finish.setContact(0);
  assert.equal(finish.active, false);
  finish.setBloom(0.6, { radius: 0.4 });
  assert.equal(finish.active, true);
  assert.equal(finish.bloom.radius, 0.4);
  const bead = new THREE.Group(), child = new THREE.Mesh(), other = new THREE.Mesh();
  bead.add(child);
  finish.glow(bead);
  assert.equal(finish.shines(child), true, "what a marked thing holds shines with it");
  assert.equal(finish.shines(other), false);
  finish.glow(bead, false);
  assert.equal(finish.shines(child), false);
  finish.setBloom(0);
  assert.equal(finish.active, false);
});

/** Run a material's hook on a stand-in for a shader, as the renderer would. */
function compiled(material) {
  const shader = {
    uniforms: {},
    vertexShader: "#include <common>\nvoid main() {\n#include <begin_vertex>\n#include <project_vertex>\n}",
    fragmentShader: "#include <common>\nvoid main() {\n#include <color_fragment>\n#include <normal_fragment_begin>\n#include <normal_fragment_maps>\n#include <opaque_fragment>\n}",
  };
  material.onBeforeCompile(shader, null);
  return shader;
}

test("the soft rim is as it was: the other views' materials compile to the same shader", () => {
  const material = soften(new THREE.MeshStandardMaterial(), { rim: 0.3, alphaRim: 0.2 });
  const shader = compiled(material);
  assert.equal(material.customProgramCacheKey(), "cells-soft-rim");
  assert.deepEqual(Object.keys(shader.uniforms), ["uRimColor", "uRimStrength", "uRimPower", "uAlphaRim"]);
  assert.ok(!/uLook|vLookPos/.test(shader.vertexShader + shader.fragmentShader), "nothing of the look is in it");
  assert.equal(shader.vertexShader, "#include <common>\nvoid main() {\n#include <begin_vertex>\n#include <project_vertex>\n}", "its vertex shader is untouched");
});

test("an enriched material: light through thin parts, a texture, a shimmer, each switched by a shared number", () => {
  const numbers = lookNumbers();
  assert.deepEqual(Object.keys(numbers), ["time", "translucency", "texture", "shimmer", "drift"]);
  for (const value of Object.values(numbers)) assert.equal(value.value, 0, "all off until a view asks");
  const nucleus = enrich(new THREE.MeshStandardMaterial(), numbers, { rim: 0.55, thin: 0.9, texture: "pores", unit: 2 });
  const shader = compiled(nucleus);
  assert.equal(shader.uniforms.uLookTranslucency, numbers.translucency, "the switch is the stage's own number, not a copy");
  assert.equal(shader.uniforms.uLookTexture, numbers.texture);
  assert.equal(shader.uniforms.uLookShimmer, numbers.shimmer);
  assert.equal(shader.uniforms.uLookTime, numbers.time);
  assert.equal(shader.uniforms.uLookThin.value, 0.9);
  assert.equal(shader.uniforms.uLookUnit.value, 2);
  assert.equal(shader.uniforms.uRimStrength.value, 0.55, "the soft rim is kept");
  assert.equal(nucleus.userData.rim.uRimColor, shader.uniforms.uRimColor, "the lens still finds the rim's colour");
  assert.match(shader.fragmentShader, /#define LOOK_TEXTURE 3\n#define LOOK_THIN\n/);
  assert.ok(!shader.fragmentShader.includes("#define LOOK_SHIMMER"));
  assert.match(shader.vertexShader, /vLookPos = position;/);
  // With every shared number at 0, nothing of the look changes the picture: each term is behind its switch.
  assert.match(shader.fragmentShader, /if \(uLookTexture > 0\.0\)/);
  assert.match(shader.fragmentShader, /if \(lookOn > 0\.0\)/);
  assert.match(shader.fragmentShader, /if \(uLookTranslucency > 0\.0\)/);
  // The pieces stand where the renderer's own pieces were, each of which is kept.
  for (const piece of ["#include <common>", "#include <color_fragment>", "#include <normal_fragment_maps>", "#include <opaque_fragment>"]) assert.ok(shader.fragmentShader.includes(piece), piece);
  assert.ok(shader.fragmentShader.indexOf("lookThrough") < shader.fragmentShader.indexOf("#include <opaque_fragment>"), "light is added before the colour is written out");

  const membrane = enrich(new THREE.MeshStandardMaterial(), numbers, { shimmer: true });
  assert.match(compiled(membrane).fragmentShader, /#define LOOK_TEXTURE 0\n#define LOOK_SHIMMER\n/);
  const keys = new Set([nucleus, membrane, enrich(new THREE.MeshStandardMaterial(), numbers, { thin: 0.5 }), enrich(new THREE.MeshStandardMaterial(), numbers, { texture: "folds", thin: 0.7 })].map((material) => material.customProgramCacheKey()));
  assert.equal(keys.size, 4, "materials that differ in what they ask for do not share a shader");
  assert.equal(enrich(new THREE.MeshStandardMaterial(), numbers, { texture: "grain", thin: 0.8 }).customProgramCacheKey(), enrich(new THREE.MeshStandardMaterial(), numbers, { texture: "grain", thin: 0.2 }).customProgramCacheKey(), "and those that ask for the same do");
  assert.deepEqual(TEXTURES, ["grain", "folds", "pores"]);
  assert.equal(enrich(new THREE.MeshStandardMaterial(), numbers, { texture: "marble" }).userData.look.texture, null, "an unknown texture is none");
});

test("the membrane's shimmer flickers in place: its pace depends on the place, never the place on the time", () => {
  const source = read("src/core/materials.js");
  const beat = /#define LOOK_BEAT\(o\) (.*)/.exec(source)[1];
  assert.match(beat, /sin\(t \* \(.*lookHash\(i \+ o.*\)\) \+ .*lookHash\(i \+ o\)\)/, "each lattice point: a sine of the time, at its own pace and phase");
  assert.ok(!/p\s*[+-]\s*t|t\s*\*\s*p|p\.[xyz]\s*[+-]\s*uLookTime/.test(source), "no term moves the pattern across the sheet as a wave would");
});

test("crowd drift: bounded, with no net direction, and out of contact shade", () => {
  const numbers = lookNumbers();
  const points = jostle(new THREE.PointsMaterial(), numbers, { reach: 0.1 });
  const shader = compiled(points);
  assert.equal(shader.uniforms.uLookDrift, numbers.drift);
  assert.equal(shader.uniforms.uLookTime, numbers.time);
  assert.equal(shader.uniforms.uLookReach.value, 0.1);
  assert.match(shader.vertexShader, /if \(uLookDrift > 0\.0\) transformed \+= uLookDrift \* uLookReach \* lookJostle\(lookSeed, uLookTime\);/);
  assert.equal(points.userData.noContact, true);
  // The jostle is sines of the time alone: each has mean nothing, so the crowd goes nowhere.
  const jostled = /vec3 lookJostle\(vec3 seed, float t\) \{\s*return (.*);/.exec(read("src/core/materials.js"))[1];
  const terms = jostled.match(/sin\([^)]*\)/g);
  assert.equal(terms.length, 6);
  for (const term of terms) assert.match(term, /^sin\(t \* [0-9.]+ \+ seed\.[xyz] \* [0-9.]+\)$/, `${term}: a sine of the time, set off by the place`);
  assert.ok(!/[^a-z]t\s*\*\s*[0-9.]+\s*[;,)]/.test(jostled.replace(/sin\([^)]*\)/g, "S")), "no term grows with the time");
  // In numbers: over a long while, the mean displacement of a point is next to nothing beside its reach.
  const rates = terms.map((term) => Number(/t \* ([0-9.]+)/.exec(term)[1]));
  let sum = 0, peak = 0;
  for (let step = 0; step < 200000; step++) {
    const t = step * 0.01, x = Math.sin(t * rates[0] + 1.3) + Math.sin(t * rates[1] + 0.4);
    sum += x;
    peak = Math.max(peak, Math.abs(x));
  }
  assert.ok(Math.abs(sum / 200000) < 0.01 && peak <= 2, `a point's mean is ${sum / 200000} and it never leaves its reach (${peak})`);

  // A material that already has a soft rim keeps it: the drift runs after it.
  const numbersTwo = lookNumbers();
  const speck = jostle(soften(new THREE.MeshStandardMaterial(), { rim: 0.3 }), numbersTwo, { reach: 0.13 });
  const both = compiled(speck);
  assert.ok(both.uniforms.uRimColor && both.uniforms.uLookDrift, "both hooks ran");
  assert.equal(speck.customProgramCacheKey(), "cells-soft-rim|cells-jostle");
  assert.match(both.vertexShader, /instanceMatrix\[3\]\.xyz/, "a copy of an instanced shape is set off by where the copy stands");
});

test("the cell's parts ask for the look where the user chose it, and for nothing where no data would excuse it", () => {
  const parts = ["src/lenses/cell_parts.js", ...readdirSync(path.join(ROOT, "src", "lenses", "parts")).filter((name) => name.endsWith(".js")).sort().map((name) => `src/lenses/parts/${name}`)].map(read).join("\n"), structures = read("src/lenses/cell_structures.js"); // the builder and its part modules
  const asks = (pattern) => assert.match(parts, pattern);
  asks(/membrane\.material\(\{ hue: "bioMembrane", opacity: style\.shellOpacity,[^}]*shimmer: true \}\)/); // the membrane shimmers
  assert.match(structures, /envelope\.material\(\{ hue: "bioNucleus", opacity: 0\.74,[^}]*texture: "pores" \}\)/); // pores on the nucleus
  assert.match(structures, /er\.material\(\{ hue: "bioEr",[^}]*texture: "grain" \}\)/); // grain on the ER's sheets
  assert.equal((parts.match(/texture: "folds"/g) || []).length, 1, "folds on a mitochondrion left whole");
  // One cut open shows its shelves themselves; its shell stays out of contact shade, so the rim keeps its light.
  asks(/const outer = mitochondria\.material\(\{ hue: "bioMito", clip: true, side: THREE\.DoubleSide,[^}]*contact: false \}\)/);
  // What a part wears is the lens's own code, kept in src/lenses/cell_dress.js since a cell drawn whole in a replay wears it too.
  assert.match(read("src/lenses/cell_dress.js"), /if \(!contact\) material\.userData\.noContact = true;/);
  asks(/chemistry\.material\(\{ hue: "bioCyto", shade: -0\.3, drift: [0-9.]+ \}\)/); // the cytosol's crowd drifts
  asks(/chemistry\.points\(\{ hue: "bioCyto",[^}]*drift: [0-9.]+ \}\)/);
  // A planned part is drawn whole where colour shows the kind of part, with the look, and is a sketch where colour
  // shows status (the user, 16 November 2026): each of its materials has a twin, a wire mesh, that colour() swaps in.
  const lens = read("src/lenses/cell_dress.js");
  assert.match(lens, /get sketching\(\) \{\s*return this\.status === "planned" && this\.lens\.colourBy === "status";/);
  assert.match(lens, /if \(!sketch && this\.status === "planned"\) \{\s*\/\/[^\n]*\n\s*const twin = new THREE\.MeshBasicMaterial\(\{ wireframe: true,/);
  assert.match(lens, /this\.group\.userData\.seeThrough = sketching;/, "picked through only while it is a sketch");
  assert.match(structures, /golgi\.material\(\{ hue: "bioGolgi",[^}]*texture: "grain" \}\)/, "the Golgi, planned, takes the look like any part");
  // A sketch asked for in so many words, and a data mark, get none of it.
  for (const source of [parts, structures]) {
    for (const [use] of source.matchAll(/\.material\(\{[^}]*\b(?:line|wire): true[^}]*\}\)/g)) assert.ok(!/thin|texture|shimmer|drift/.test(use), `${use}: a sketch stays a sketch`);
  }
  // What drifts is the crowd, never what enters or leaves the cell.
  for (const flowing of ["water.material", "secretion.material", "outside.material", "medium.material", "fuel.points", "fuel.material"]) {
    for (const use of parts.match(new RegExp(`${flowing.replace(".", "\\.")}\\([^)]*\\)`, "g")) || []) assert.ok(!/drift/.test(use), `${use}: not part of the drifting crowd`);
  }
});

test("the Cell view and the Laws library ask for the look; the page says what is scenery and what is given up", () => {
  const asking = ["proteins.js", "shelves_view.js", "stack.js", "replay.js"].filter((name) => /\.dress\(|enrich\(|jostle\(|makeStudio\(/.test(read(path.join("src", "lenses", name))));
  assert.deepEqual(asking, [], "the other views keep the look they had");
  // The Proteins tab has a look of its own, asked for in one place whichever of its pictures is drawn, and hands the stage back as well.
  const proteins = read("src/lenses/proteins_levels.js");
  assert.match(proteins, /stage\.dress\?\.\(\{ \.\.\.PROTEINS_LOOK,/);
  assert.match(proteins, /leave\(\) \{[^}]*\} = this\.lens[^]*?stage\.dress\?\.\(\{ rich: false \}\);/, "and the Proteins tab hands the stage back as it found it");
  const lens = read("src/lenses/cell.js");
  assert.match(lens, /this\.stage\.dress\(\{ rich: false \}\)/, "and the Cell view hands the stage back as it found it");
  // The Laws library asks too (src/lenses/laws.js, LAWS_LOOK), and hands the stage back as it found it.
  const laws = read("src/lenses/laws.js");
  assert.match(laws, /stage\.dress\?\.\(LAWS_LOOK\)/);
  assert.match(laws, /stage\.dress\?\.\(\{ rich: false \}\)/, "and the Laws library hands the stage back as it found it");
  assert.match(lens, /filmic: this\.colourBy === "biology"/, "filmic light is for natural colours: status colours stay as the legend shows them");
  assert.match(read("src/lenses/cell_dress.js"), /material\.toneMapped = !data\.sketch && !\(data\.emissive > 0\);/, "a sketch's grey says planned: it stays out too, and so does what gives off its own light");
  const viewer = read("src/ui/viewer.js");
  // The switch stands by the scale bar, where it takes no room from the labels' column; the card and the legend are as they were.
  assert.match(viewer, /h\("div", \{ class: "look-switch card" \}, this\.segmented\("Look", \[\["rich", "Rich"\], \["plain", "Plain"\]\]/);
  assert.match(viewer, /this\.scaleBar = h\("div", \{ class: "scalebar", hidden: true \}, this\.lookBox, this\.scaleLine, this\.scaleText\);/);
  assert.equal((viewer.match(/this\.segmented\("Look"/g) || []).length, 1, "one switch, and not a row of the view's card");
  assert.match(viewer, /note = \{ swatch: "illustration", text \};/, "the legend's note is as it was");
  assert.match(viewer, /query\.get\("look"\)/);
  assert.match(viewer, /query\.get\("fps"\)/);
  const styles = read("src/ui/styles.js");
  assert.match(styles, /\.look-switch \{[^}]*pointer-events: auto;/, "the scale bar lets the pointer through to the picture; the switch takes it");
  assert.ok(!/\.look-(box|note) \{[^}]*pointer-events/.test(styles), "and the words beside it do not: a drag may start on them");
  for (const step of STEPS.slice(1)) assert.match(step.says, /this device could not keep the picture moving smoothly/, "each step says why, in plain words");
});

test("what the page says beside the switch: scenery in the legend's own word, what was given up, and motion held still", () => {
  const look = new Look(), decoration = new Decoration();
  const notes = () => CellLens.prototype.lookChrome.call({ stage: { look, decoration } });
  assert.deepEqual(notes(), { active: "rich", notes: [] }, "a view that has not asked says nothing");
  look.want(true);
  assert.deepEqual(notes().notes, ["Surface texture, the crowd's slow jostling and the membrane's shimmer are scenery."]);
  decoration.still = true;
  assert.deepEqual(notes().notes, ["Surface texture is scenery.", "The crowd and the membrane are held still: this device asks for less motion."], "what does not move is not called motion");
  decoration.still = false;
  const worn = (finery) => CellLens.prototype.lookChrome.call({ stage: { look, decoration }, finery }).notes[0];
  assert.equal(worn({ row: {}, gel: null }), "Surface texture, the light, its shadows, the crowd's slow jostling and the membrane's shimmer are scenery.", "at High");
  assert.equal(worn({ row: {}, gel: {} }), "Surface texture, the light, its shadows, the gel, the crowd's slow jostling and the membrane's shimmer are scenery.", "at Film");
  look.set("texture", false);
  assert.deepEqual(notes().notes, ["The crowd's slow jostling and the membrane's shimmer are scenery."]);
  look.set("drift", false);
  assert.deepEqual(notes().notes, ["The membrane's shimmer is scenery."]);
  look.choose("rich");
  frames(look, 60);
  assert.equal(notes().notes.length, 2);
  assert.match(notes().notes[1], /^Contact shade is drawn at half size: this device could not keep/);
  frames(look, 60);
  frames(look, 60);
  assert.deepEqual(notes().notes.map((text) => text.slice(0, 44)), ["Only studio reflections and filmic light are"], "a texture that is no longer drawn is no longer named");
  look.choose("plain");
  assert.deepEqual(notes(), { active: "plain", notes: [] });
  for (const lens of ["cell.js"]) assert.ok(!/So are the texture/.test(read(path.join("src", "lenses", lens))));
});

test("contact shade reaches a little way only, and never shades from far behind: the pass follows the scene's scale", () => {
  const finish = new Finish({});
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(34, 4 / 3, 0.1, 5000);
  finish.setSize(800, 600);
  finish.setContact(1, { reach: 0.3, strength: 0.5 });
  const pass = finish.contactPass(scene, camera);
  assert.deepEqual([finish.contact.picture.width, finish.contact.picture.height], [800, 600], "its pictures are the page's size");
  assert.ok(finish.contact.picture.depthTexture, "with the solid parts' depth beside their facing");
  const numbers = pass.gtaoMaterial.uniforms;
  assert.equal(numbers.radius.value, 0.3, "it reaches as far as the view says");
  assert.equal(numbers.thickness.value, 0.3, "and a thing farther behind than that is another part in front, not a part touching");
  assert.equal(numbers.scale.value, 1, "the shade is as worked out, not deepened");
  assert.equal(pass.pdMaterial.uniforms.depthPhi.value, 0.6, "the smoothing stays on one surface at the scene's own scale");
  // A small cell: every length follows.
  finish.setContact(0.5, { reach: 0.011 });
  finish.contactPass(scene, camera);
  assert.deepEqual([finish.contact.picture.width, finish.contact.picture.height], [400, 300], "at half size its pictures are half the page's each way");
  assert.equal(numbers.radius.value, 0.011);
  assert.equal(numbers.thickness.value, 0.011);
  assert.ok(Math.abs(pass.pdMaterial.uniforms.depthPhi.value - 0.022) < 1e-12);
  assert.equal(finish.contact.strength, 0.5, "what was not said again stays");
  // The view's own numbers: gentle, and bounded on the screen.
  assert.ok(LOOK.reach > 0.2 && LOOK.reach < 0.9 && LOOK.shade > 0.3 && LOOK.shade < 0.8, "under a micrometre, and well under full strength");
  const lens = { u: 1, sizeMode: "schematic", stage: { rig: { distance: 52 } } };
  assert.equal(CellLens.prototype.reachNow.call(lens), LOOK.reach, "at the cell's own distance: the reach in micrometres");
  lens.sizeMode = "real";
  assert.equal(CellLens.prototype.reachNow.call(lens), LOOK.reachToScale, "to scale, where parts are smaller and closer, a shorter reach");
  assert.ok(LOOK.reachToScale < LOOK.reach / 2);
  lens.sizeMode = "schematic";
  lens.stage.rig.distance = 4;
  assert.equal(CellLens.prototype.reachNow.call(lens), LOOK.reachOnScreen * 4, "close up: a share of the distance, so that it never grows on the screen");
  lens.u = 0.02;
  lens.stage.rig.distance = 1.04;
  assert.equal(CellLens.prototype.reachNow.call(lens), LOOK.reach * 0.02, "a small cell: a share of its own size");
  finish.dispose();
});

test("the stage draws the picture as before and lays the passes over it; a view that asks for nothing changes nothing", () => {
  const calls = [];
  const renderer = { toneMapping: THREE.NoToneMapping, toneMappingExposure: 1, info: { autoReset: true, reset: () => calls.push("count afresh") }, render: () => calls.push("picture") };
  const stage = { look: new Look(), numbers: lookNumbers(), renderer, finish: null, fit: {}, scene: {}, camera: {}, width: 640, height: 400, invalidate: () => {} };
  stage.applyLook = Stage.prototype.applyLook;
  stage.look.onChange(() => stage.applyLook()); // as the stage itself listens
  const dress = (fit) => Stage.prototype.dress.call(stage, fit);
  const draw = () => {
    calls.length = 0;
    Stage.prototype.draw.call(stage);
    return calls.join(", ");
  };
  // A view that never asks: no passes are even made, and the renderer is left as it was.
  dress({ rich: false });
  assert.equal(stage.finish, null);
  assert.equal(renderer.toneMapping, THREE.NoToneMapping);
  assert.equal(renderer.toneMappingExposure, 1);
  assert.deepEqual(Object.values(stage.numbers).map((item) => item.value), [0, 0, 0, 0, 0]);
  assert.equal(draw(), "picture", "one picture, drawn as it always was");
  // The Cell view asks.
  dress({ rich: true, filmic: true, exposure: 1.08, contact: true, reach: 0.4, shade: 0.6 });
  assert.equal(renderer.toneMapping, THREE.NeutralToneMapping, "filmic light is three.js's neutral curve");
  assert.equal(renderer.toneMappingExposure, 1.08);
  assert.deepEqual([stage.numbers.translucency.value, stage.numbers.texture.value, stage.numbers.shimmer.value, stage.numbers.drift.value], [1, 1, 1, 1]);
  assert.deepEqual([stage.finish.contact.size, stage.finish.contact.reach, stage.finish.contact.strength], [1, 0.4, 0.6]);
  stage.finish.before = () => calls.push("contact shade worked out");
  stage.finish.after = () => calls.push("laid over");
  assert.equal(draw(), "count afresh, contact shade worked out, picture, laid over", "the picture itself is still drawn straight to the screen, between the two");
  assert.equal(renderer.info.autoReset, true);
  // Status colours: filmic light is left out, the rest stays.
  dress({ rich: true, filmic: false, exposure: 1.08, contact: true, reach: 0.4, shade: 0.6 });
  assert.equal(renderer.toneMapping, THREE.NoToneMapping);
  assert.equal(renderer.toneMappingExposure, 1);
  assert.equal(stage.finish.contact.size, 1);
  // Nothing solid near: no contact shade is worked out, and the picture is drawn alone again.
  dress({ rich: true, contact: false });
  assert.equal(stage.finish.active, false);
  assert.equal(draw(), "picture");
  // A device that cannot keep up: half size, then off.
  dress({ rich: true, contact: true, reach: 0.4 });
  frames(stage.look, 60);
  assert.equal(stage.finish.contact.size, 0.5);
  frames(stage.look, 60);
  assert.equal(stage.finish.active, false);
  frames(stage.look, 60);
  assert.deepEqual([stage.numbers.translucency.value, stage.numbers.texture.value, stage.numbers.shimmer.value, stage.numbers.drift.value], [0, 0, 0, 0]);
  assert.equal(renderer.toneMapping, THREE.NeutralToneMapping, "filmic light costs nothing in a frame: it stays");
  // The view left: all is as it was found.
  dress({ rich: false });
  assert.equal(renderer.toneMapping, THREE.NoToneMapping);
  assert.equal(renderer.toneMappingExposure, 1);
  assert.equal(stage.finish.active, false);
  // Bloom, for flux: off at rest; on, the passes run even where there is no contact shade.
  Stage.prototype.setBloom.call(stage, 0.6);
  assert.equal(stage.finish.bloom.strength, 0.6);
  assert.equal(draw(), "count afresh, contact shade worked out, picture, laid over");
  Stage.prototype.setBloom.call(stage, 0);
  assert.equal(draw(), "picture");
});

test("a texture fades away before it could break up into speckle, and each texture is gentle", () => {
  const source = read("src/core/materials.js");
  assert.match(source, /lookFoot = length\(fwidth\(vLookPos\)\);/, "how much of the part a pixel covers is measured once for each pixel");
  assert.match(source, /float lookFade\(float size\) \{ return 1\.0 - smoothstep\(0\.25 \* size, 0\.6 \* size, lookFoot\); \}/);
  const heights = [...source.matchAll(/float lookHeight\(vec3 p\) \{([^]*?)\n#(?:elif|else|endif)/g)].map((match) => match[1]);
  assert.equal(heights.length, 4, "grain, folds, pores, and none");
  for (const height of heights.slice(0, 3)) assert.match(height, /lookFade\(/, "every texture fades with distance");
  // How far each stands out, in micrometres of a cell twenty across: a few hundredths at most.
  const depths = heights.slice(0, 3).map((height) => Number(/return -?(0\.[0-9]+) \*/.exec(height)[1]));
  for (const depth of depths) assert.ok(depth >= 0.02 && depth <= 0.04, `a relief of ${depth}`);
  assert.match(source, /diffuseColor\.rgb \*= 1\.0 \+ uLookTexture \* 2\.0 \* \(lookHeight\(vLookPos\) - LOOK_LEVEL\);/, "and its tint is a few parts in a hundred");
});

test("the build bundles three.js's own passes into the page and adds no host", async () => {
  const { buildPage } = await import("../tools/lib/build_page.mjs");
  const page = await buildPage({});
  const hosts = [...new Set([...page.matchAll(/^import [^;]* from "(https?:\/\/[^"/]+)/gm)].map((match) => match[1]))];
  assert.deepEqual(hosts, ["https://cdnjs.cloudflare.com"], "three.js alone is loaded, from the host the page already used");
  assert.ok(!/from "three\//.test(page), "the add-ons are inside the page, not fetched");
  for (const piece of ["GTAOShader", "PoissonDenoiseShader", "LuminosityHighPassShader"]) assert.ok(page.includes(piece), `${piece} is in the page`);
  assert.ok(!/EffectComposer|OutputPass|RenderPass\b/.test(page), "no more of the add-ons than the two passes need");
});

/** A stand-in for the renderer that keeps what it is asked to do, for the passes' own order of work. */
function recorder() {
  const log = [];
  const renderer = {
    log,
    autoClear: true,
    shadowMap: { autoUpdate: true },
    clearColor: new THREE.Color(0x123456),
    clearAlpha: 0,
    target: null,
    getClearColor(into) {
      return into.copy(this.clearColor);
    },
    getClearAlpha() {
      return this.clearAlpha;
    },
    setClearColor(colour, alpha) {
      this.clearColor.set(colour);
      if (alpha !== undefined) this.clearAlpha = alpha;
    },
    setClearAlpha(alpha) {
      this.clearAlpha = alpha;
    },
    setRenderTarget(target) {
      this.target = target;
    },
    clears: [],
    clear(colour = true, depth = true, stencil = true) {
      this.clears.push({ target: this.target, clear: [colour, depth, stencil] });
    },
    render(scene, camera) {
      log.push({ target: this.target, scene, layers: camera.layers?.mask, during: renderer.during?.() });
    },
  };
  return renderer;
}

test("the extra pictures swap materials only for the while, and leave the scene and the renderer as they were", () => {
  const renderer = recorder();
  const finish = new Finish(renderer);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
  const shape = new THREE.BoxGeometry(1, 1, 1);
  const part = (options, data = {}) => Object.assign(new THREE.MeshStandardMaterial(options), { userData: { solidDepth: options.depthWrite ?? true, ...data } });
  const cut = [new THREE.Plane(new THREE.Vector3(0, -1, 0), 1)];
  const solidPart = new THREE.Mesh(shape, part({}));
  const cutPart = new THREE.Mesh(shape, Object.assign(part({ side: THREE.DoubleSide }), { clippingPlanes: cut }));
  const glass = new THREE.Mesh(shape, part({ transparent: true, opacity: 0.4, depthWrite: false }));
  const crowd = new THREE.Mesh(shape, part({}, { noContact: true }));
  const dots = new THREE.Points(shape, new THREE.PointsMaterial());
  const hidden = new THREE.Mesh(shape, part({}));
  hidden.visible = false;
  // A mark that carries data says itself that it stays out (core/look.js): an opaque thing that does not say so counts as a solid part.
  const bead = new THREE.Mesh(shape, Object.assign(new THREE.MeshBasicMaterial({ color: 0xffcc00 }), { userData: { noContact: true } }));
  scene.add(solidPart, cutPart, glass, crowd, dots, hidden, bead);
  const own = [solidPart, cutPart, glass, crowd, dots, hidden, bead].map((object) => object.material);
  const mask = camera.layers.mask;
  const drawn = (layer) => [solidPart, cutPart, glass, crowd, dots, hidden, bead].map((object) => object.layers.isEnabled(layer));

  // Contact shade's picture: the solid parts alone, each as its facing, cut where its own material is cut.
  renderer.during = () => ({ materials: [solidPart.material, cutPart.material], shown: drawn(29), auto: renderer.autoClear, shadows: renderer.shadowMap.autoUpdate, clear: renderer.clearColor.getHex() });
  const picture = {};
  finish.redraw(scene, camera, picture, 29, (object) => (object.isMesh && solid(object.material) ? finish.facing.for(object.material) : null), 0x7777ff, 1);
  const first = renderer.log.at(-1);
  assert.equal(first.target, picture);
  assert.equal(first.layers, 1 << 29, "the camera looks at that picture's layer alone");
  assert.deepEqual(first.during.shown, [true, true, false, false, false, false, false], "solid parts only: no glass, no drifting crowd, no dots, nothing hidden, no mark that says it stays out");
  assert.ok(first.during.materials.every((material) => material.isMeshNormalMaterial), "each drawn as its facing");
  assert.equal(first.during.materials[1].clippingPlanes, cut, "a part cut open is cut in this picture too");
  assert.equal(first.during.materials[1].side, THREE.DoubleSide);
  assert.notEqual(first.during.materials[0], first.during.materials[1], "a cut part and an uncut one do not share a stand-in");
  // A part cut by a corner (the nucleus's opening): above Standard its stand-in is cut by the corner too, not by each plane alone.
  const corner = part({ clippingPlanes: cut, clipIntersection: true });
  assert.deepEqual([finish.facing.for(corner), finish.facing.for(corner, true), finish.facing.for(cutPart.material, true)].map((stand) => [stand.clippingPlanes === cut, stand.clipIntersection]), [[true, false], [true, true], [true, false]]);
  assert.equal(finish.contact.corners, false, "and at Standard as it was");
  assert.equal(first.during.clear, 0x7777ff);
  assert.equal(first.during.shadows, false, "the scene's shadows are not worked out again for it");
  // The scene goes to three.js under another name, by which it keeps these pictures' lamps (none) apart from the page's picture's. It holds nothing of its own.
  assert.ok(first.scene !== scene && first.scene.isScene && first.scene.children === scene.children);
  scene.updateMatrixWorld();
  first.scene.matrixWorldNeedsUpdate = true;
  assert.deepEqual([scene.matrixWorldNeedsUpdate, Object.keys(first.scene)], [true, []], "what is written to it is written to the scene");
  first.scene.updateMatrixWorld();
  assert.equal(scene.matrixWorldNeedsUpdate, false);
  // Afterwards all is as it was.
  assert.deepEqual([solidPart, cutPart, glass, crowd, dots, hidden, bead].map((object) => object.material), own, "every part has its own material back");
  assert.equal(camera.layers.mask, mask);
  assert.equal(renderer.autoClear, true);
  assert.equal(renderer.shadowMap.autoUpdate, true);
  assert.equal(renderer.clearColor.getHex(), 0x123456);
  assert.equal(renderer.clearAlpha, 0);

  // The glow's picture: what was marked, as itself; solid parts in front of it, black; nothing else.
  finish.glow(bead);
  renderer.during = () => ({ materials: [solidPart.material, bead.material], shown: drawn(30) });
  finish.redraw(scene, camera, picture, 30, (object) => (finish.shines(object) ? true : object.isMesh && solid(object.material) ? finish.dark.for(object.material) : null), 0x000000, 0);
  const second = renderer.log.at(-1);
  assert.deepEqual(second.during.shown, [true, true, false, false, false, false, true], "the marked thing and the solid parts that may hide it");
  assert.equal(second.scene, first.scene, "under the same other name each time");
  assert.ok(second.during.materials[0].isMeshBasicMaterial && second.during.materials[0].color.getHex() === 0, "a solid part hides the glow behind it, and gives none");
  assert.equal(second.during.materials[1], own[6], "the marked thing shines as itself");
  assert.deepEqual([solidPart, cutPart, glass, crowd, dots, hidden, bead].map((object) => object.material), own);
});

test("a lit surface whose shader is to be another is told of, whether or not the view says so, and no other is: three.js no longer sets every one up again in every picture", () => {
  const renderer = recorder(), finish = new Finish(renderer), scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100), box = new THREE.BoxGeometry(1, 1, 1);
  const part = new THREE.MeshPhysicalMaterial(), other = new THREE.MeshStandardMaterial(), ink = new THREE.MeshBasicMaterial();
  scene.add(new THREE.Mesh(box, part), new THREE.Mesh(box, [other, ink]));
  finish.setContact(1);
  /** How many times each was told of in the next picture, after `change`. */
  const told = (change = () => {}) => {
    change();
    const had = [part, other, ink].map(({ version }) => version);
    finish.before(scene, camera);
    return [part, other, ink].map(({ version }, at) => version - had[at]);
  };
  assert.deepEqual(told(), [1, 1, 0], "the first time each lit one is, for nothing is known of it; what no lamp lights never was");
  assert.deepEqual([told(), told(() => ((part.opacity = 0.5), part.color.set(0xff0000), (ink.transparent = true)))], [[0, 0, 0], [0, 0, 0]], "a picture like the last, or with other numbers: none");
  // A view fades a part and does not say so (lenses/cell_dress.js, look): without this it would stay whole.
  let word = "a";
  const another = (value) => (typeof value === "function" ? () => {} : typeof value === "boolean" ? !value : typeof value === "number" ? value + 1 : "another"), each = (names, to) => names.map((name) => [name, () => (part[name] = to(part[name]))]);
  for (const [name, change] of [
    ...each(IN_SHADER.whole, another), ...each(IN_SHADER.maps, () => new THREE.Texture()), ["the same map by other places", () => (part.map.channel = 1)], ...each(IN_SHADER.above, () => 0.3), ...each(IN_SHADER.above, () => 0),
    ["a define", () => (part.defines.NEW = 1)], ["and its value", () => (part.defines.NEW = 2)], ["a word of its own", () => (part.customProgramCacheKey = () => word)], ["the same function, another word", () => (word = "b")],
  ])
    assert.deepEqual([told(change), told()], [[1, 0, 0], [0, 0, 0]], name);
  part.clearcoat = 0.3;
  told();
  assert.deepEqual([told(() => (part.clearcoat = 0.4)), told(() => (renderer.shadowMap.type = THREE.VSMShadowMap)), told()], [[0, 0, 0], [1, 1, 0], [0, 0, 0]], "another strength is a number; another kind of shadow is another shader for all");
  // After a time without these passes, when three.js drew on with what it had, all are told of once.
  finish.setContact(0);
  finish.setContact(1);
  assert.deepEqual([told(), told()], [[1, 1, 0], [0, 0, 0]]);
  finish.dispose();
});

test("what three.js makes a lit surface's shader from is what it looks at itself and what the stage looks at for it, name by name: another version that reads another thing fails here", async () => {
  const { THREE_VERSION } = await import("../tools/lib/build_page.mjs");
  const text = readFileSync(path.join(ROOT, "node_modules", "three", "build", "three.module.js"), "utf8"), sorted = (names) => [...new Set(names)].sort();
  const body = (name) => text.match(new RegExp(`\\n(\\t*)function ${name}\\(.*\\{\\n[\\s\\S]*?\\n\\1\\}`))?.[0] ?? assert.fail(`three.js has no ${name}`), read = (from, pattern) => sorted([...body(from).matchAll(pattern)].map((found) => found[1]));
  assert.ok(THREE.REVISION === THREE_VERSION.split(".")[1] && JSON.parse(readFileSync(path.join(ROOT, "node_modules", "three", "package.json"), "utf8")).version === THREE_VERSION, "the text read is the version the page is served with");
  // Of the surface. What is left out of the stage's list: fixed for its life; no lit surface has it (shown below); not in the shader's key, by which three.js finds a shader; or compared by three.js.
  const FIXED = ["type", "isMeshStandardMaterial", "isMeshPhysicalMaterial", "isMeshLambertMaterial", "isMeshPhongMaterial", "isRawShaderMaterial"], UNLIT = ["matcap", "sizeAttenuation", "depthPacking", "index0AttributeName", "extensions", "glslVersion"], KEYLESS = ["name"], COMPARED = ["toneMapped"], OWN = ["defines", "customProgramCacheKey"];
  assert.deepEqual(read("getParameters", /\bmaterial\.(\w+)/g), sorted([...IN_SHADER.whole, ...IN_SHADER.maps, ...IN_SHADER.above, ...FIXED, ...UNLIT, ...KEYLESS, ...COMPARED, ...OWN].filter((name) => !["forceSinglePass", "clipIntersection", "onBeforeCompile"].includes(name))));
  for (const Kind of [THREE.MeshStandardMaterial, THREE.MeshPhysicalMaterial, THREE.MeshLambertMaterial, THREE.MeshPhongMaterial, THREE.MeshToonMaterial, THREE.ShadowMaterial]) assert.deepEqual(UNLIT.filter((name) => name in new Kind()), []);
  assert.deepEqual(read("materialNeedsLights", /\bmaterial\.(\w+)/g), ["isMeshLambertMaterial", "isMeshPhongMaterial", "isMeshStandardMaterial", "isMeshToonMaterial", "isShaderMaterial", "isShadowMaterial", "lights"]);
  // Of the thing drawn, its shape, the scene, the lamps, the cuts and the picture drawn into: three.js compares each before it draws, or it is set once for the page. The kind of shadow is the stage's to look for.
  assert.deepEqual(read("getParameters", /\b((?:object|geometry|scene|shadows|clipping|renderer)\.\w+)/g), ["clipping.numIntersection", "clipping.numPlanes", "geometry.attributes", "geometry.morphAttributes", "object.geometry", "object.instanceColor", "object.isBatchedMesh", "object.isInstancedMesh", "object.isPoints", "object.isSkinnedMesh", "object.morphTexture", "object._colorsTexture", "renderer.getRenderTarget", "renderer.outputColorSpace", "renderer.shadowMap", "renderer.state", "renderer.toneMapping", "scene.environment", "scene.fog", "shadows.length"].sort());
  assert.deepEqual(read("setProgram", /materialProperties\.(\w+) [!=]==/g), ["batching", "batchingColor", "envMap", "fog", "instancing", "instancingColor", "instancingMorph", "lightsStateVersion", "morphColors", "morphNormals", "morphTargets", "morphTargetsCount", "numClippingPlanes", "numIntersection", "numLightProbeGrids", "outputColorSpace", "receiveShadow", "skinning", "toneMapping", "vertexAlphas", "vertexTangents"].sort());
  // One row of numbers for the lamps of all scenes: the same scene under its other name (`bare`) never has the same.
  assert.match(text, /^let nextVersion = 0;$/m);
  assert.match(text, /state\.version = nextVersion \+\+;/);
  // The shader's key: every word of it.
  const key = ["getProgramCacheKey", "getProgramCacheKeyParameters", "getProgramCacheKeyBooleans"].flatMap((name) => read(name, /\bparameters\.(\w+)/g)), uvs = IN_SHADER.maps.filter((name) => !["envMap", "gradientMap"].includes(name)).map((name) => `${name}Uv`);
  assert.deepEqual(sorted(key), sorted([
    ...uvs, "alphaHash", "alphaTest", "alphaToCoverage", "anisotropy", "clearcoat", "combine", "customProgramCacheKey", "defines", "diffuseRoughness", "dispersion", "dithering", "doubleSided", "flatShading", "flipSided", "iridescence", "normalMapObjectSpace", "normalMapTangentSpace", "opaque", "precision", "premultipliedAlpha", "retroreflection", "sheen", "shadowMapEnabled", "shadowMapType", "transmission", "useFog", "vertexColors", "vertexUv1s", "vertexUv2s", "vertexUv3s", // the stage's
    "batching", "batchingColor", "envMap", "envMapMaxLod", "envMapPMREM", "envMapSize", "envMapMode", "fog", "fogExp2", "hasPositionAttribute", "instancing", "instancingColor", "instancingMorph", "morphColors", "morphNormals", "morphTargets", "morphTargetsCount", "numClipIntersection", "numClippingPlanes", "outputColorSpace", "skinning", "toneMapping", "vertexAlphas", "vertexNormals", "vertexTangents", // three.js's
    "numDirLights", "numPointLights", "numSpotLights", "numSpotLightMaps", "numHemiLights", "numRectAreaLights", "numDirLightShadows", "numPointLightShadows", "numSpotLightShadows", "numSpotLightShadowsWithMaps", "numLightProbeGrids", "numSunLights", "numSunLightShadows", // and by the lamps' count of changes
    "gradientMap", "packedNormalMap", "customFragmentShaderID", "customVertexShaderID", "decodeVideoTexture", "decodeVideoTextureEmissive", "depthPacking", "isRawShaderMaterial", "logarithmicDepthBuffer", "matcap", "pointsUvs", "reversedDepthBuffer", "shaderID", "sizeAttenuation", "useDepthPacking", // fixed, or no lit surface's here
  ]));
});

test("every text of three.js's that a surface's hook looks for stands in the version the page is served with: a hook that finds nothing draws on without its change and says nothing", () => {
  const files = readdirSync(path.join(ROOT, "src"), { recursive: true }).map(String).filter((name) => name.endsWith(".js") && !name.includes("settled")).map((name) => [name, read(path.join("src", name))]);
  const theirs = [...Object.values(THREE.ShaderLib).flatMap((lib) => [lib.vertexShader, lib.fragmentShader]), ...Object.values(THREE.ShaderChunk)].join("\n");
  // What is looked for: what `.replace` is given first, and the first of a pair in a list of such, where it is a shader's words.
  const LOOKED = /(?:\.replace\(\s*|\[\s*(?=["'`]#include))("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\$]|\\.)*`)\s*,/g, SHADER = /#include|#ifdef|gl_|void main|\bvec[234]\b|[a-z]\w* = .*;|\w\(.*\);/;
  const lookedFor = ([name, text]) => [...text.matchAll(LOOKED)].map((found) => ({ name, words: Function(`return ${found[1]}`)(), written: found[1] })).filter(({ words }) => SHADER.test(words));
  // Or it is a text of our own, which another hook put there: then it stands in our files beside where it is looked for.
  const all = files.flatMap(lookedFor), ours = files.map(([, text]) => text).join("\n"), times = (text, part) => text.split(part).length - 1;
  const missing = (list) => list.filter(({ words }) => !theirs.includes(words) && times(ours, words) <= list.filter((other) => other.words === words).length).map(({ name, words }) => `${name}: ${words}`);
  assert.ok(all.length > 60, `${all.length} looked for: the way they are found has gone`);
  assert.deepEqual(missing(all), []);
  // And each piece a shader of ours takes in by name is one of three.js's.
  assert.deepEqual(files.flatMap(([name, text]) => [...text.matchAll(/#include <(\w+)>/g)].filter((found) => !(found[1] in THREE.ShaderChunk)).map((found) => `${name}: ${found[1]}`)), []);
  // Planted: a name three.js gave up after 0.170.
  assert.deepEqual(missing([...all, ...lookedFor(["planted.js", 'shader.fragmentShader.replace("#include <lightprobes_fragment>", more)'])]), ["planted.js: #include <lightprobes_fragment>"]);
});

test("a press reaches a line and a point as far as it always did, however small or large the group they stand in is drawn", () => {
  const caster = new THREE.Raycaster(), hits = (Kind, scale, threshold, up) => {
    const group = new THREE.Group().add(new Kind(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-1, 0, 0), new THREE.Vector3(1, 0, 0)])));
    group.scale.setScalar(scale); group.updateMatrixWorld(true);
    caster.params.Line.threshold = caster.params.Points.threshold = threshold;
    caster.set(new THREE.Vector3(Kind === THREE.Points ? scale : 0, up, 5), new THREE.Vector3(0, 0, -1));
    return caster.intersectObject(group, true).length > 0;
  };
  // [what, the group's scale, the threshold, how far beside it the press is, whether it is found]; at a scale of 1 every version agrees.
  for (const [Kind, scale, threshold, up, found] of [[THREE.Line, 1, 1, 0.9, true], [THREE.Line, 1, 1, 1.1, false], [THREE.Line, 0.05, 1, 0.04, true], [THREE.LineSegments, 0.05, 1, 0.5, false], [THREE.LineLoop, 0.05, 1, 0.5, false], [THREE.Points, 2.5, 0.15, 0.3, true], [THREE.Points, 0.05, 0.15, 0.1, false]])
    assert.equal(hits(Kind, scale, threshold, up), found, `${Kind.name} at ${scale}, ${up} beside it`);
});

test("a slab's edges begin at the corner they always began at: the dashes along them are counted from there", () => {
  const edges = new THREE.EdgesGeometry(roundedSlab(6, 4, 0.6), 30).attributes.position.array;
  assert.deepEqual([...edges.slice(0, 6)].map((value) => Number(value.toFixed(3))), [2.402, 0.021, 2.049, 2.594, 0.021, 2.032]);
});

test("what a view held on the card is let go with it, the copies' places and colours among it, and is sent again to whatever still draws with them", async () => {
  const { WebGLAttributes } = await import("three/src/renderers/webgl/WebGLAttributes.js"), { WebGLObjects } = await import("three/src/renderers/webgl/WebGLObjects.js");
  let held = 0;
  const gl = { createBuffer: () => ((held += 1), {}), deleteBuffer: () => (held -= 1), bindBuffer() {}, bufferData() {}, FLOAT: 1 }, info = { render: { frame: 0 } };
  const objects = WebGLObjects(gl, { get: (object, geometry) => geometry, update() {} }, WebGLAttributes(gl), { releaseStatesOfObject() {} }, info);
  const draw = (...drawn) => ((info.render.frame += 1), drawn.forEach((object) => objects.update(object)));
  const root = new THREE.Group(), copies = new THREE.InstancedMesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial(), 3), caster = new THREE.InstancedMesh(copies.geometry, new THREE.MeshBasicMaterial(), 0);
  copies.setColorAt(0, new THREE.Color());
  root.add(new THREE.Group().add(copies));
  caster.instanceMatrix = copies.instanceMatrix; // as what casts the key light's shadow does (core/key_shade.js)
  draw(copies, caster);
  assert.equal(held, 2);
  disposeTree(root);
  assert.equal(held, 0);
  draw(caster);
  assert.equal(held, 1);
});

test("one studio and one plain room for each renderer, whoever asks and however often; both made again when a lost context comes back", () => {
  // What three.js's generator asks of a renderer beside what the passes do; what it draws is kept in the log.
  const page = () => Object.assign(recorder(), { domElement: new EventTarget(), xr: { enabled: false }, toneMapping: THREE.NoToneMapping, getActiveCubeFace: () => 0, getActiveMipmapLevel: () => 0, compile() {}, getRenderTarget() { return this.target; } });
  const one = page(), other = page(), studio = makeStudio(one), room = makeEnvironment(one);
  assert.ok(studio?.isTexture && room?.isTexture && studio !== room);
  // Each replay package opened makes a lens of its own, which asks again. Found with the sharing taken out: each kept
  // two textures of its own on the card (12 MB) after it was left.
  one.log.length = 0;
  for (let visit = 0; visit < 4; visit += 1) assert.ok(makeStudio(one) === studio && makeEnvironment(one) === room, "asked for again, the same texture");
  assert.equal(one.log.length, 0, "and nothing more is drawn on the card for it");
  assert.notEqual(makeStudio(other), studio, "another renderer's are its own");
  // Each is drawn once more into the texture the views hold, and nothing of the other renderer's.
  one.domElement.dispatchEvent(new Event("webglcontextrestored"));
  const into = (texture) => one.log.filter((entry) => entry.target?.texture === texture).length;
  assert.deepEqual([into(studio), into(room)], [1, 1]);
  // They are the renderer's: no view disposes of them.
  const lenses = path.join("src", "lenses"), views = readdirSync(path.join(ROOT, lenses), { recursive: true }).filter((name) => name.endsWith(".js"));
  assert.deepEqual(views.filter((name) => /\b(?:studio|environment)(?:\?\.|\.)dispose/.test(read(path.join(lenses, name)))), []);
});

test("a frame with the passes: contact shade is worked out first, then laid over the picture at its strength; bloom only for what is marked", () => {
  const renderer = recorder();
  const finish = new Finish(renderer);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(34, 4 / 3, 0.1, 100);
  scene.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), Object.assign(new THREE.MeshStandardMaterial(), { userData: { solidDepth: true } })));
  finish.setSize(640, 480);
  finish.setContact(1, { reach: 0.5, strength: 0.65 });
  finish.before(scene, camera);
  const pass = finish.contact.pass;
  assert.deepEqual(renderer.log.map((entry) => entry.target), [finish.contact.picture, pass.gtaoRenderTarget, pass.pdRenderTarget], "the solid parts' picture, the shade from it, the shade smoothed");
  assert.equal(renderer.target, null, "and the renderer is handed back looking at the screen");
  // The shade is one number for a pixel: no picture of it takes room for four, or for a depth. Where it is smoothed it is spread by a factor the compiler does not know, or its weights were rounded otherwise.
  for (const { texture, depthBuffer } of [pass.gtaoRenderTarget, pass.pdRenderTarget]) assert.deepEqual([texture.format, texture.type, depthBuffer], [THREE.RedFormat, THREE.HalfFloatType, false]);
  assert.deepEqual([pass.pdMaterial.uniforms.grey.value.toArray(), pass.pdMaterial.fragmentShader.match(/exel\.r\b.*/g), /texel\.rgb/.test(pass.blendMaterial.fragmentShader)], [[1, 1, 1], Array(3).fill("exel.r * grey;"), false]);
  renderer.log.length = 0;
  finish.after();
  assert.equal(renderer.log.length, 1, "one more pass lays the shade over the picture");
  assert.equal(renderer.log[0].target, null);
  assert.equal(pass.blendMaterial.uniforms.intensity.value, 0.65);
  assert.equal(pass.blendMaterial.uniforms.tDiffuse.value, pass.pdRenderTarget.texture);
  assert.equal(pass.blendMaterial.blendSrc, THREE.DstColorFactor, "the picture times the shade");
  assert.equal(pass.blendMaterial.blendSrcAlpha, THREE.DstAlphaFactor, "its cover kept");
  assert.equal(renderer.autoClear, true);
  // Bloom switched on with nothing marked: no pass runs for it.
  finish.setBloom(0.6);
  renderer.log.length = 0;
  finish.before(scene, camera);
  assert.equal(renderer.log.length, 3, "nothing marked: nothing more is drawn");
  // Something marked: its picture, the blurs, and one pass that adds the glow. With contact shade on, the solid parts'
  // depth is already in the contact picture: what was marked is drawn alone against that depth (its colour cleared, its
  // depth kept), and the solid parts are not drawn a second time.
  const bead = new THREE.Mesh(new THREE.SphereGeometry(0.1), new THREE.MeshBasicMaterial({ color: 0xffcc00 }));
  scene.add(bead);
  finish.glow(bead);
  const box = scene.children[0];
  renderer.during = () => ({ box: box.layers.isEnabled(30), bead: bead.layers.isEnabled(30) });
  renderer.log.length = 0;
  finish.before(scene, camera);
  const drawn = renderer.log;
  assert.equal(drawn[3].target, finish.bloom.over, "what was marked, in a picture of its own");
  assert.equal(finish.bloom.over.depthTexture, finish.contact.picture.depthTexture, "over the solid parts' depth, the contact picture's");
  assert.deepEqual([finish.bloom.over.width, finish.bloom.over.height], [finish.contact.picture.width, finish.contact.picture.height]);
  assert.deepEqual(drawn[3].during, { box: false, bead: true }, "the marked thing alone: no solid part drawn again");
  assert.deepEqual(renderer.clears.find((entry) => entry.target === finish.bloom.over).clear, [true, false, false], "its colour cleared, the depth kept");
  assert.ok(drawn.length > 4 + 10, "then the high pass and five blurs each way");
  renderer.during = null;
  assert.equal(finish.bloom.pass.strength, 0.6);
  renderer.log.length = 0;
  finish.after();
  assert.equal(renderer.log.length, 2, "the shade, then the glow");
  assert.equal(finish.add.material.uniforms.tDiffuse.value, finish.bloom.pass.renderTargetsHorizontal[0].texture);
  assert.equal(finish.add.material.blendDst, THREE.OneFactor, "added as light");
  // Contact shade off (a device that gave it up, or the plain look) while flux glows: only the glow's passes run, and the
  // solid parts are drawn black in front of what was marked, in the glow's own picture.
  finish.setContact(0);
  renderer.during = () => ({ box: box.layers.isEnabled(30), boxDark: box.material.isMeshBasicMaterial === true && box.material.color.getHex() === 0 });
  renderer.log.length = 0;
  finish.before(scene, camera);
  const alone = renderer.log;
  assert.equal(alone[0].target, finish.bloom.picture);
  assert.deepEqual(alone[0].during, { box: true, boxDark: true });
  renderer.during = null;
  finish.setBloom(0);
  assert.equal(finish.active, false);
  finish.dispose();
});

test("the shade neighbours work out between them has a point for every pixel of the solids' picture, and is laid on in the picture's own pass; a browser that cannot draw it has Standard's way", () => {
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(34, 4 / 3, 0.1, 100), box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), Object.assign(new THREE.MeshStandardMaterial(), { userData: { solidDepth: true } }));
  scene.add(box);
  const drawn = (able, asked) => {
    const renderer = Object.assign(recorder(), { extensions: new Set(able ? ["EXT_color_buffer_float"] : []), getDrawingBufferSize: (into) => into.set(1283, 963) }), finish = new Finish(renderer);
    finish.setSize(641, 481);
    finish.setContact(2, { reach: 0.5, strength: 0.6, samples: 24, ...asked });
    finish.before(scene, camera);
    const targets = renderer.log.map((entry) => entry.target);
    renderer.log.length = 0;
    finish.after();
    assert.deepEqual([renderer.log.length, renderer.log[0].target, renderer.autoClear], [1, null, true]);
    return { finish, targets };
  };
  const { finish, targets } = drawn(true, { shared: true }), { fine, picture } = finish.contact, u = fine.uniforms;
  assert.deepEqual(targets, [picture, fine.sizes, fine.shade]);
  assert.deepEqual([picture.width, picture.height, fine.shade.width, fine.shade.height, fine.shading.defines.STEPS], [1282, 962, 1282, 962, 8]);
  assert.deepEqual([fine.laying.blendSrc, fine.laying.blendDst, fine.laying.blendSrcAlpha, u.uStrength.value], [THREE.DstColorFactor, THREE.ZeroFactor, THREE.DstAlphaFactor, 0.6]);
  assert.equal(finish.contact.pass, null, "Standard's own pass is not made for it");
  // A page opened here, and another level pressed: what that one's shade is drawn with is asked for beforehand, whichever of the two it is.
  const asks = [], made = { properties: { get: () => ({}) }, info: { programs: [] }, getContext: () => ({ isContextLost: () => true }), getRenderTarget: () => null, compile: ({ traverse }) => traverse(({ material }) => asks.push(material)) };
  const ahead = (samples, shared) => ([...Object.assign(Object.create(finish), { renderer: Object.assign(Object.create(finish.renderer), made) }).making(scene, camera, { samples, shared })], asks.splice(0).filter((surface) => surface.isShaderMaterial));
  assert.deepEqual(ahead(16, true), [fine.sizing, fine.shadingFor(16), fine.laying, fine.layingApart, fine.stretching]);
  assert.equal(finish.contact.pass, null);
  const plainly = ahead(12, false), { pass } = finish.contact;
  assert.deepEqual([plainly[0] === pass.blendMaterial, ...plainly.slice(1).map(({ defines }) => defines.SAMPLES)], [true, 12, 12]);
  finish.before(scene, camera);
  assert.equal(finish.ready.contact, fine, "and the shade that stands is still its own");
  // Each smaller size of the depth has a place of its own in their one picture, with a texel for every place of the whole.
  const boxes = [0, 1, 2].map((k) => [...u.uSizes.value.slice(4 * k, 4 * k + 4)]);
  for (const [k, [x, y, w, h]] of boxes.entries()) {
    assert.ok(w * 2 ** (k + 2) >= 1282 && h * 2 ** (k + 2) >= 962 && x + w <= fine.sizes.width && y + h <= fine.sizes.height, `size ${k + 1}`);
    for (const [a, b, c, d] of boxes.slice(k + 1)) assert.ok(x + w <= a || a + c <= x || y + h <= b || b + d <= y, `size ${k + 1} lies over another`);
  }
  // A pixel of the solids' picture and its depth give back the place it shows, also where the camera's middle lies to one side.
  camera.setViewOffset(800, 600, 120, -40, 800, 600);
  fine.set(camera, finish.contact);
  const place = new THREE.Vector3(1.3, -0.7, -9), seen = place.clone().applyMatrix4(camera.projectionMatrix), slope = u.uSlope.value, at = [((seen.x + 1) / 2) * 1282, ((seen.y + 1) / 2) * 962];
  assert.ok(Math.abs((at[0] * slope.x + slope.z) * 9 - 1.3) < 1e-9 && Math.abs((at[1] * slope.y + slope.w) * 9 + 0.7) < 1e-9);
  camera.clearViewOffset();
  // On a canvas finer than the solids' picture (High on a screen of two pixels for one) the shade is laid on in a picture of that size, and stretched softly: else each rim has steps.
  const { renderer } = finish;
  renderer.getDrawingBufferSize = (into) => into.set(1923, 1443);
  // That picture is drawn before the canvas is begun, with the others: a card that draws in tiles would have to put the canvas by for it.
  renderer.log.length = 0;
  finish.before(scene, camera);
  assert.deepEqual(renderer.log.splice(0).map((entry) => entry.target), [picture, fine.sizes, fine.shade, fine.laid]);
  finish.after();
  assert.deepEqual(renderer.log.map((entry) => entry.target), [null]);
  assert.equal(fine.quad.material, fine.stretching);
  assert.deepEqual([fine.laid.width, fine.laid.height, fine.laid.texture.magFilter, fine.layingApart.blending, fine.layingApart.depthTest, fine.stretching.blendDst, fine.stretching.depthTest], [1282, 962, THREE.LinearFilter, THREE.NoBlending, false, THREE.ZeroFactor, false]);
  assert.deepEqual([...u.uPicture.value], [1923, 1443]);
  finish.dispose();
  for (const [able, asked] of [[false, { shared: true }], [true, { shared: false }], [true, {}]]) {
    const { finish: plain, targets: three } = drawn(able, asked);
    assert.deepEqual([three.length, three[1] === plain.contact.pass.gtaoRenderTarget, plain.contact.fine], [3, true, null]);
    plain.dispose();
  }
});

test("one look before seventeen: a lamp's patches are known only while its shadow stands, and blank in the picture that draws it anew", () => {
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(), renderer = Object.assign(recorder(), { extensions: new Set(["EXT_color_buffer_float"]), getRenderTarget() { return this.target; }, shadowMap: { enabled: true, autoUpdate: false, needsUpdate: false, type: THREE.BasicShadowMap } });
  const lamps = [0, 1].map(() => Object.assign(new THREE.DirectionalLight(), { castShadow: true })), patches = new ShadowPatches(renderer);
  scene.add(...lamps, new THREE.DirectionalLight()); // the last casts none, and has no place among them
  const update = () => (patches.update(scene, camera), patches.tiles.map(Boolean).join()), draws = () => renderer.log.splice(0).length;
  assert.deepEqual([update(), draws()], ["false,false", 0], "no shadow yet");
  for (const { shadow } of lamps) {
    shadow.mapSize.set(2048, 2048);
    shadow.radius = 10;
    shadow.map = new THREE.WebGLRenderTarget(2048, 2048, { depthTexture: new THREE.DepthTexture(2048, 2048) });
    shadow.updateMatrices(lamps[0]);
  }
  assert.deepEqual([update(), draws(), PATCHES.width, PATCHES.height], ["true,true", 4, 128 * PATCHES_ACROSS, 128], "two passes for each");
  assert.deepEqual([update(), draws()], ["true,true", 0], "and nothing more while they stand");
  // three.js made each with four bytes of colour that nobody reads. One byte stands in their place, as soon as it makes one (for a new kind of shadow too), and the depth belongs to that; the kind that is read from its colour keeps it.
  const pictured = ({ map: { texture, depthTexture, width } }) => [texture.format, texture.type, width, Boolean(depthTexture)];
  const thin = [THREE.RedFormat, THREE.UnsignedByteType, 2048, true];
  for (const [format, type, is] of [[THREE.RGBAFormat, THREE.UnsignedByteType, thin], [THREE.RGFormat, THREE.HalfFloatType, [THREE.RGFormat, THREE.HalfFloatType, 2048, true]], [THREE.RGBAFormat, THREE.UnsignedByteType, thin]]) {
    const { shadow } = lamps[0], depth = new THREE.DepthTexture(2048, 2048);
    assert.deepEqual(pictured(lamps[1].shadow), thin);
    shadow.map = new THREE.WebGLRenderTarget(2048, 2048, { depthTexture: depth, format, type });
    shadow.updateMatrices(lamps[0]);
    assert.deepEqual(pictured(shadow), is);
    assert.ok(shadow.map.depthTexture === depth && depth.renderTarget === shadow.map, "its own depth, which goes with it");
  }
  assert.deepEqual([update(), draws()], ["true,true", 2]);
  lamps[1].shadow.updateMatrices(lamps[1]); // drawn anew since, as three.js does it
  assert.deepEqual([update(), draws()], ["true,true", 2]);
  renderer.shadowMap.needsUpdate = true;
  lamps[0].shadow.autoUpdate = false; // the picture that comes will draw the second's alone
  assert.deepEqual([update(), draws()], ["true,false", 1], "blank");
  assert.equal(patches.owes(), false, "one drawn in every picture is waited for by none");
  // One that is kept is drawn anew: the picture after it is asked for, once, or the first turn at rest would make its patches.
  lamps[1].shadow.autoUpdate = false;
  assert.deepEqual([lamps[0].shadow.needsUpdate = true, update(), patches.owes()], [true, "false,true", false], "not drawn yet");
  update();
  lamps[0].shadow.needsUpdate = false; // three.js, once it is drawn
  assert.deepEqual([patches.owes(), patches.owes(), update(), patches.owes()], [true, false, "true,true", false]);
  draws();
  renderer.shadowMap.needsUpdate = false;
  lamps[0].shadow.radius = PATCH + 1; // looks farther than the patches round its own reach
  assert.deepEqual([update(), draws()], ["false,true", 1]);
  patches.dispose();
});

test("a picture drawn only where something moved: whole is the rule, and anything that the view did not name makes it whole again", () => {
  const thing = (at) => Object.assign(new THREE.Mesh(new THREE.SphereGeometry(1, 8, 6), new THREE.MeshStandardMaterial()), { name: at }), still = thing("still"), ball = thing("ball"), copies = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 8, 6), new THREE.MeshStandardMaterial(), 3);
  // Squares that a shader of their own puts in their places, and lines from point to point.
  const held = (array, size) => new THREE.InstancedBufferAttribute(new Float32Array(array), size), at = held([0, 0, 0, 1, 0, 0], 3), turn = held([0, 0, 0, 1, 0, 0, 0, 1], 4), squares = Object.assign(new THREE.Mesh(new THREE.InstancedBufferGeometry().setAttribute("iAt", at).setAttribute("iTurn", turn), new THREE.ShaderMaterial()), { userData: { squares: { at, turn, wide: new Float32Array([1, 2]), least: 0.75 } } });
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3)), new THREE.LineBasicMaterial());
  const scene = new THREE.Scene().add(still, ball, copies, squares, lines), camera = new THREE.PerspectiveCamera(), numbers = lookNumbers();
  const known = squares.userData.squares;
  let kept = true, bits = 24, movers = [ball, copies, squares, lines];
  const renderer = { toneMapping: 0, toneMappingExposure: 1, getContext: () => ({ getContextAttributes: () => ({ preserveDrawingBuffer: kept }), getParameter: () => bits }), getPixelRatio: () => 1, getDrawingBufferSize: (size) => size.set(640, 400) };
  const stage = { scene, camera, renderer, numbers, needsRender: false, cover: null, warming: false, finish: null, decoration: { time: 0 }, sky: {}, sun: {}, level: "high", names: () => movers }, partly = new Partly(stage);
  /** One picture as the stage goes about it (`draw`), told whether it was drawn partly and in how many places. */
  const picture = () => {
    const may = partly.may(true), as = partly.look();
    if (may && as) {
      partly.tell();
      const { was, now, count } = partly.places;
      return Array.from({ length: count }, (_, k) => k).filter((k) => [0, 1, 2, 3].some((n) => was[4 * k + n] !== now[4 * k + n])).length;
    }
    partly.drawnWhole(as);
    return "whole";
  };
  assert.deepEqual([picture(), picture(), picture(), picture()], ["whole", "whole", "whole", 0], "the eye is to rest and all to stand as it stood: that picture is noted, and the next is drawn into it");
  ball.position.x = 1;
  copies.setMatrixAt(1, new THREE.Matrix4().makeRotationX(1));
  copies.instanceMatrix.needsUpdate = true;
  assert.equal(picture(), 2, "one that went, and a copy that turned on its spot");
  assert.equal(picture(), 0);
  for (const [attribute, many, what] of [[at, 1, "one square that went"], [turn, 2, "squares that turned on their spots"], [lines.geometry.attributes.position, 1, "a line that went"]]) {
    attribute.setX(1, 0.5).needsUpdate = true;
    assert.equal(picture(), many, what);
    assert.equal(picture(), 0);
  }
  ball.visible = false;
  assert.deepEqual([picture(), picture(), picture()], ["whole", "whole", 0], "another thing in the picture, or one less");
  for (const [what, change] of Object.entries({
    "a thing that is not named went": () => (still.position.y += 1),
    "one is fainter": () => (still.material.opacity = 0.5),
    "one has another colour": () => still.material.color.set(0x123456),
    "a named one has another colour": () => copies.material.color.set(0x123456),
    "the eye": () => (camera.position.z += 1),
    "the level": () => (stage.level = "film"),
    "the light": () => (renderer.toneMappingExposure = 1.1),
    "more is named": () => (movers = [copies, still, squares]),
  })) {
    change();
    assert.equal(picture(), "whole", what);
    for (let k = 0; k < 2; k++) picture();
    assert.equal(picture(), 0, `${what}: and then partly again`);
  }
  for (const [what, change, back] of [
    ["a frame that was asked for", () => (stage.needsRender = true), () => (stage.needsRender = false)],
    ["an old picture giving way", () => (stage.cover = {}), () => (stage.cover = null)],
    ["something moves that has no name", () => (movers = null), () => (movers = [copies, still, squares])],
    ["a surface that asks for no depth", () => (still.material.depthTest = false), () => (still.material.depthTest = true)],
    ["one that passes at the very depth that is there", () => (still.material.depthFunc = THREE.EqualDepth), () => (still.material.depthFunc = THREE.LessEqualDepth)],
    ["the crowd's own drift", () => (numbers.drift.value = 1), () => (numbers.drift.value = 0)],
    ["one that cannot be told where it is", () => (squares.userData = {}), () => (squares.userData = { squares: known })],
    ["the shimmer's turn", () => ((numbers.shimmer.value = 1), (stage.decoration.time = 0.2)), () => (stage.shimmerStands = () => 250)],
    ["its turn where the view lets it stand longer", () => (stage.decoration.time = 0.3), () => (numbers.shimmer.value = 0)],
  ]) {
    change();
    assert.deepEqual([picture(), picture(), picture(), picture()], Array(4).fill("whole"), `${what}: for as long as it lasts`);
    back();
    for (let k = 0; k < 3; k++) picture();
    assert.equal(picture(), 0, `${what}: and then partly again`);
  }
  partly.forget();
  assert.deepEqual([picture(), picture()], ["whole", 0], "a card that was lost");
  kept = false;
  assert.equal(new Partly(stage).may(true), false, "a canvas that lets go of its picture has none to draw into");
  (kept = true), (bits = 16);
  assert.equal(new Partly(stage).kept, false, "nor one whose depth is too coarse");
});
