// A frame that fails because its WebGL context was just lost does not stop the page's frames, and any other failure
// is still thrown (src/core/frame_guard.js, used by the stage's frame loop), and leaves the page able to draw again.
//
//   node --test tests/frame_guard.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { drawGuarded } from "../src/core/frame_guard.js";
import { Stage } from "../src/core/stage.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("a frame that is drawn is drawn once, and says so", () => {
  let drawn = 0;
  assert.equal(drawGuarded(() => drawn++, () => false), true);
  assert.equal(drawn, 1);
});

test("a frame that fails while the context is lost is let go; one that fails with the context in hand is thrown on", () => {
  // What three.js throws when it reads a program's log from a lost context.
  const fail = () => {
    throw new TypeError("Cannot read properties of null (reading 'trim')");
  };
  assert.equal(drawGuarded(fail, () => true), false);
  assert.throws(() => drawGuarded(fail, () => false), /reading 'trim'/);
  // A context that cannot even be asked is not taken as lost: the failure is the page's to hear of.
  assert.throws(() => drawGuarded(fail, () => { throw new Error("no context"); }), /reading 'trim'/);
});

test("the stage draws every frame through the guard, and leaves the renderer's counts as it found them", () => {
  const stage = readFileSync(path.join(ROOT, "src", "core", "stage.js"), "utf8");
  assert.match(stage, /import \{ drawGuarded \} from "\.\/frame_guard\.js";/);
  assert.match(stage, /drawGuarded\(\(\) => this\.draw\(\), \(\) => this\.renderer\.getContext\(\)\.isContextLost\(\)\)/);
  assert.match(stage, /finally \{\s*info\.autoReset = true;/);
  // No other place of the frame loop calls draw unguarded.
  const frame = stage.slice(stage.indexOf("  frame(time) {"), stage.indexOf("  /** One picture:"));
  const draws = frame.split("\n").filter((line) => line.includes("this.draw()"));
  assert.ok(draws.length > 0 && draws.every((line) => line.includes("drawGuarded(() =>")), draws.join("\n"));
});

test("an error thrown in a frame reaches the browser as it is, and the page draws again when next asked: no frame follows by itself", () => {
  // Until 24 December 2026 the stage still thought a frame was running after such an error, and asked the browser for none ever again.
  const asked = [], globals = { requestAnimationFrame: (callback) => asked.push(callback), document: { visibilityState: "visible" } };
  const had = Object.keys(globals).map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]);
  for (const [name, value] of Object.entries(globals)) Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  try {
    for (const place of ["tick", "draw", "afterRender", "watchLevel", "the draw after a new level"]) {
      const fault = new TypeError(`a fault in ${place}`);
      let broken = false, lost = false, moving = false, drawn = 0, changing = false;
      // (Asked for within the frame as well, just before the fault: that must bring no frame either.)
      const fail = (where) => { if (broken && where === place) { stage.invalidate(); throw fault; } };
      const stage = Object.assign(Object.create(Stage.prototype), {
        level: "standard", needsRender: false, running: false, last: 0, moving: false, warming: null, timed: null, quality: null, look: { frame() {} }, numbers: { time: {} }, decoration: { tick: () => false }, rig: { update: () => false },
        listeners: new Set([() => (fail("tick"), moving)]), afterRender: new Set([() => fail("afterRender")]), renderer: { getContext: () => ({ isContextLost: () => lost }) },
        watchLevel() { fail("watchLevel"); if (changing) this.level = this.level === "high" ? "standard" : "high"; return false; },
        draw() { if (lost) throw new Error("reading 'trim'"); fail("draw"); drawn += 1; if (changing && drawn % 2 === 0) fail("the draw after a new level"); },
      });
      const give = () => { assert.equal(asked.length, 1, `${place}: one frame asked for`); asked.shift()(performance.now()); };
      changing = place === "the draw after a new level";
      stage.invalidate();
      give();
      const whole = drawn;
      assert.deepEqual([asked.length, stage.running, whole], [0, false, changing ? 2 : 1], `${place}: a sound frame, and the page at rest`);
      [broken, moving] = [true, true];
      for (let time = 0; time < 3; time++) {
        drawn = 0;
        stage.invalidate();
        stage.invalidate();
        assert.throws(give, (error) => error === fault, `${place}: the very error, thrown on`);
        assert.deepEqual([asked.length, stage.running], [0, false], `${place}: none runs, and none was asked for`);
      }
      [broken, moving, drawn] = [false, false, 0];
      stage.invalidate();
      give();
      assert.deepEqual([asked.length, stage.running, stage.needsRender, drawn], [0, false, false, whole], `${place}: drawn again once the fault is gone`);
      // A lost context is no such error: nothing is thrown, and what moves keeps its frames coming.
      [lost, moving, changing] = [true, true, false];
      stage.invalidate();
      give();
      assert.deepEqual([asked.splice(0).length, stage.running], [1, true], `${place}: the frames go on over a lost context`);
    }
  } finally {
    for (const [name, was] of had) if (was) Object.defineProperty(globalThis, name, was); else delete globalThis[name];
  }
});
