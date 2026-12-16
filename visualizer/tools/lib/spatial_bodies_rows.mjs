// The browser check's rows of bodies drawn by the models their package names, and of a population turned by its poses
// (tools/check_spatial.mjs, which runs them on the card with the packages it serves; docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 17): the fixtures bodies-in-medium (32 bodies, each with five turning parts and a
// model), moving-rod and schematic-mounts (tools/make_replay_fixtures.py), and the variants made from them and from
// populations by tools/lib/spatial_body_packages.mjs. Each place a row holds the picture to is the reader's own
// (`run.frame`), each count the run's declaration, and each turn the variant's own rule (posedTurn). Every "never draw"
// row has a fault planted in the page, which it must catch, and then hold again with the fault taken away.
//
// The packages it opens, by the names the check serves them under (BODY_ROW_PACKAGES; the check may give others):
// medium (the fixture bodies-in-medium), rod (moving-rod), schematic (schematic-mounts), plain (populations), and the
// variants rod-contrary, rod-taxon-none, medium-mixed, medium-taxon, medium-displays, medium-boxed, populations-posed and
// populations-pose-only.

import { MOST_BEADS } from "../../src/bodies/body_model.js";
import { MOTOR_LEVEL } from "../../src/bodies/rod_bacterium.js";
import { posedTurn } from "./spatial_body_packages.mjs";
import { formsRows } from "./spatial_forms_rows.mjs";
import { placeOf } from "./spatial_population_rows.mjs";

// `many`, a package of bodies-in-medium at 256 bodies (the fixture tool's --medium-bodies 256: packing it takes about 40
// s), is served only where the check is given one; its row says it is skipped where it is not.
export const BODY_ROW_PACKAGES = Object.freeze({ boxed: "medium-boxed", medium: "bodies-in-medium", rod: "moving-rod", schematic: "schematic-mounts", contrary: "rod-contrary", unheld: "rod-taxon-none", mixed: "medium-mixed", posed: "populations-posed", taxon: "medium-taxon", displays: "medium-displays", poseOnly: "populations-pose-only", plain: "populations", many: null });
const MODEL = "rod-bacterium.ecoli";
/** The model with its threads rigid, the way back (VIEWER_AND_PACKAGER.md, section 19.7), as the address's word writes it. */
const RIGID = encodeURIComponent(`${MODEL};threads=rigid`);

/**
 * Bring the camera to the machine drawn at a turning part's foot (src/bodies/rod_bacterium.js), for a row of the check
 * (`t`: { evaluate, atRest, VIEWER }), on a package opened drawn by its model whose bodies name their organism
 * (medium-taxon, medium-displays) once the machine's file is read: the camera looks at the machine's middle across its
 * axis, a little (15 degrees) from outside the cell, from as far as makes its widest part `pixels` across on the screen,
 * as near as the camera's rig lets it. `body` and `part` are the body's and the part's number in the model (part 0, at the
 * rear pole, stands on the body's long axis, which a body's roll leaves where it is). It does not wait for the machine's
 * level to be drawn (motorPress does). Returns { entity, distance, held, least }: the part's entity, the distance asked,
 * the one the rig holds and its least; or null where no machine is drawn.
 */
export async function bringToMotor(t, { body = 9, part = 0, pixels = 280 } = {}) {
  const { evaluate, atRest, VIEWER } = t, LENS = `${VIEWER}.current`;
  const view = await evaluate(`(() => {
    const lens = ${LENS}, arm = lens.arms[0], model = arm?.scene?.body?.model;
    if (!model?.motor) return null;
    const p = model.partOf(${body}, ${part}), V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor, camera = lens.stage.camera;
    lens.stage.scene.updateMatrixWorld(true);
    const frame = new M4().fromArray(model.scratch, model.footRow(p)).premultiply(arm.scene.group.matrixWorld);
    const { lo, hi, widest } = model.motor, middle = new V3(0, (lo + hi) / 2, 0).applyMatrix4(frame), axis = new V3(0, 1, 0).transformDirection(frame);
    const width = widest * new V3().setFromMatrixColumn(frame, 1).length(), distance = (width * camera.projectionMatrix.elements[5] * lens.stage.height) / (2 * ${pixels}); // by the projection, as the picture is drawn (a preset's drawn into the room: VIEWER_AND_PACKAGER.md, section 18.28)
    const side = camera.position.clone().sub(middle);
    side.addScaledVector(axis, -side.dot(axis));
    if (side.lengthSq() < 1e-16) side.set(0, 1, 0).cross(axis);
    side.normalize().multiplyScalar(Math.cos(0.26)).addScaledVector(axis, Math.sin(0.26)).normalize();
    lens.stage.rig.setView({ target: middle, distance, azimuth: Math.atan2(side.x, side.z), polar: Math.acos(Math.max(-1, Math.min(1, side.y))) });
    lens.stage.invalidate();
    return { entity: model.turning[p].entity, distance, held: lens.stage.rig.distance, least: lens.stage.rig.limits.minDistance };
  })()`);
  await atRest();
  return view;
}

/**
 * Where a press lands on the machine at a turning part's foot, for a row of the check (`t`: { evaluate, until, atRest,
 * VIEWER }): the camera is brought to it (bringToMotor, with the same options), the model is waited for until it draws the
 * machine there, and each place is found by the page's own press (`stage.pick`) on a grid over the machine on the
 * screen: of the places that the press answers with a part of that machine (the model's own form met, `motorMet`), the
 * one nearest the machine's middle on the screen whose four neighbours, `steady` pixels round, answer the same.
 * Returns { entity, distance, held, least, still, turning }: `still` where a press chooses a part that stands, the
 * picture's own (`spatial-model:<run>:motor:<entity>`), `turning` where it chooses a part that turns, the turning part's
 * own card (`spatial:<run>:<entity>`), each { x, y, id, label } in the page's pixels with the label of the machine's part
 * met (its file's), or null where none is found; null where no machine is drawn. The run is left as it was (paused or
 * playing): a row that presses pauses it first.
 */
export async function motorPress(t, { body = 9, part = 0, pixels = 280, grid = 19, steady = 3 } = {}) {
  const { evaluate, until, atRest, VIEWER } = t, LENS = `${VIEWER}.current`, MODEL_ = `${LENS}.arms[0].scene.body.model`;
  if (!(await until(`Boolean(${MODEL_}?.machine?.drawn)`, 30000))) return null;
  const view = await bringToMotor(t, { body, part, pixels });
  if (!view || !(await until(`${MODEL_}.bodyLevel[${body}] === ${MOTOR_LEVEL} && ${MODEL_}.motorsDrawn > 0`, 30000))) return null;
  await atRest();
  const found = await evaluate(`(() => {
    const lens = ${LENS}, v = ${VIEWER}, arm = lens.arms[0], model = arm.scene.body.model, runId = arm.run.id, p = model.partOf(${body}, ${part}), entity = model.turning[p].entity;
    const V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor;
    lens.stage.scene.updateMatrixWorld(true);
    const frame = new M4().fromArray(model.scratch, model.footRow(p)).premultiply(arm.scene.group.matrixWorld), { lo, hi, widest } = model.motor;
    // The machine's box on the screen, and its middle there.
    const corners = [];
    for (const x of [-widest / 2, widest / 2]) for (const y of [lo, hi]) for (const z of [-widest / 2, widest / 2]) corners.push(v.stage.project(new V3(x, y, z).applyMatrix4(frame), new V3()));
    const middle = v.stage.project(new V3(0, (lo + hi) / 2, 0).applyMatrix4(frame), new V3());
    const left = Math.max(2, Math.min(...corners.map((c) => c.x))), right = Math.min(innerWidth - 2, Math.max(...corners.map((c) => c.x))), up = Math.max(2, Math.min(...corners.map((c) => c.y))), down = Math.min(innerHeight - 2, Math.max(...corners.map((c) => c.y)));
    const answer = (x, y) => {
      if (v.shadowRoot.elementFromPoint(x, y) !== v.canvas) return null; // a real press there lands on the picture
      const hit = v.stage.pick(x, y, lens.pickRoots), met = model.motorMet;
      if (!hit || hit.object !== model.ownProxy || !met.found || met.part !== p) return null;
      if (hit.id === "spatial-model:" + runId + ":motor:" + entity && !met.turns) return { kind: "still", id: hit.id, label: met.label };
      if (hit.id === "spatial:" + runId + ":" + entity && met.turns) return { kind: "turning", id: hit.id, label: met.label };
      return null;
    };
    const places = [];
    for (let i = 0; i < ${grid}; i += 1) for (let j = 0; j < ${grid}; j += 1) {
      const x = Math.round(left + ((i + 0.5) / ${grid}) * (right - left)), y = Math.round(up + ((j + 0.5) / ${grid}) * (down - up)), one = answer(x, y);
      if (one) places.push({ ...one, x, y, from: Math.hypot(x - middle.x, y - middle.y) });
    }
    places.sort((a, b) => a.from - b.from);
    const steadyAt = (one) => [[${steady}, 0], [-${steady}, 0], [0, ${steady}], [0, -${steady}]].every(([dx, dy]) => answer(one.x + dx, one.y + dy)?.id === one.id && answer(one.x + dx, one.y + dy)?.kind === one.kind);
    const first = (kind) => {
      const one = places.find((item) => item.kind === kind && steadyAt(item));
      if (!one) return null;
      answer(one.x, one.y); // the press's own reading, last: what the page holds of it (motorMet) is this place's
      return { x: one.x, y: one.y, id: one.id, label: one.label };
    };
    return { still: first("still"), turning: first("turning"), tried: ${grid} * ${grid}, met: places.length };
  })()`);
  return { ...view, ...found };
}

/**
 * Run the rows. `t` is what the check gives: { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT };
 * `named` the packages' names where the check serves them under others; `sizes`, the sizes whose rows are run: at 32,
 * rows 1 to 11, row 13 at 32 and row 12 (the machines); at 256, row 13 at 256 and row 14 (the check's parts run the rows
 * at 256 bodies in a part of their own: tools/lib/spatial_parts.mjs). Both, as the whole runs them.
 */
export async function bodiesRows(t, named = BODY_ROW_PACKAGES, { sizes = [32, 256] } = {}) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT } = t;
  const P = { ...BODY_ROW_PACKAGES, ...named };
  /**
   * A window whose room draws a hinted package's preset at least as large on the screen as the whole 1440 by 900 did
   * (VIEWER_AND_PACKAGER.md, section 18.28): 2560 by 1440 beside the charts (0.65 of 1440 pixels high), 3200 by 1440 beside
   * the charts and a part's panel (0.64); and the check's own window again.
   */
  const roomy = (width = 2560) => page("Emulation.setDeviceMetricsOverride", { width, height: 1440, deviceScaleFactor: 1, mobile: false });
  const usual = () => page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`bodies: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  const press = async (at) => {
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
  };
  /** A pixel of the picture at a point of an arm's group (its own coordinates), drawn with only `keep` (an expression of an object) shown, or everything. */
  const pixelAt = (point, keep = null) =>
    evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, keep = ${keep ?? "null"}, hidden = [];
      if (keep) {
        const under = (o) => { for (let p = o; p; p = p.parent) if (p === keep) return true; return false; };
        stage.scene.traverse((o) => { if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible && !under(o)) (hidden.push(o), (o.visible = false)); });
      }
      stage.scene.updateMatrixWorld(true);
      const p = new (lens.root.position.constructor)(${point[0]}, ${point[1]}, ${point[2]}).applyMatrix4(lens.arms[0].scene.group.matrixWorld).project(stage.camera);
      const gl = stage.renderer.getContext(), x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight), out = new Uint8Array(4);
      stage.draw();
      stage.renderer.setRenderTarget(null);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out);
      for (const o of hidden) o.visible = true;
      stage.invalidate?.();
      return [out[0], out[1], out[2]];
    })()`);
  const differs = (a, b) => Boolean(a && b) && a.some((value, n) => Math.abs(value - b[n]) > 12);

  // ---- 13 (played where it stood, after row 11, at the sizes asked; the part of the rows at 256 bodies plays it alone).
  const framesRows = async (sizesHere) => {
    // ---- 13. Every body and turning part placed from one read of the frames the scene places (RunView.framesAt with its
    // list; VIEWER_AND_PACKAGER.md, sections 18 and 18.16), bit for bit where the reader's frame() puts it: 30 frames played by their models, counted (not timed),
    // stepped a sixtieth of a second of the run apart as a playing page places them (each drawn on the card), after ten
    // that make each part's swept form the first time it is shown. The package's field and its body kept in the middle let
    // go first (the bodies and parts alone are held here; a field waits for its rows to be held). Each placing reads every
    // frame once; the scene and its body model ask the reader for no frame of a body or part, no pose and no phase alone
    // (the lens's sharpness still reads the parts' angles, at most twice a part); every frame placed then is the reader's
    // frame(), bit for bit, every one; nothing is made on the card. At 32 bodies (the fixture), and at 256 where the check
    // serves a package of them (`many`), said to be skipped where it does not.
    const framesPlayed = () =>
      evaluate(`(async () => {
        const lens = ${LENS}, arm = lens.arms[0], run = arm.run, info = lens.stage.renderer.info, frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
        lens.player.pause();
        await lens.setField?.(null);
        lens.setFollow?.(null);
        for (let k = 0; k < 5; k += 1) await frame();
        const scene = arm.scene, body = scene.body, model = body.model;
        // What the view asks (not what the reader asks of itself); and a frame of a body or a turning part asked alone by the
        // scene or its body model (the lens and its guests may ask other frames for their own ends).
        const names = ["frame", "framesAt", "framesAtOnce", "phasesAt", "pose", "sample"], counts = new Map(), own = new Set(names.filter((name) => Object.hasOwn(run, name))), real = new Map(names.map((name) => [name, run[name]]));
        const bound = new Set([...model.bindings.map((binding) => binding.body.frame), ...model.turning.map((part) => part.frame)]);
        let depth = 0, places = 0, inScene = 0;
        for (const name of names) run[name] = function (...args) { if (!depth) { counts.set(name, (counts.get(name) ?? 0) + 1); if (inScene && name === "frame" && bound.has(args[0])) counts.set("frame of a body or part", (counts.get("frame of a body or part") ?? 0) + 1); } depth += 1; try { return real.get(name).apply(this, args); } finally { depth -= 1; } };
        const within = (object, name) => { const call = object[name]; object[name] = function (...args) { inScene += 1; try { return call.apply(this, args); } finally { inScene -= 1; } }; };
        within(scene, "frameOf");
        within(body, "place");
        const place = scene.place;
        scene.place = function (...args) { places += 1; return place.apply(this, args); };
        const step = async (k) => {
          const time = 0.25 + k / 60;
          await run.prepare(time);
          lens.player.playing = true;
          lens.player.time = time;
          lens.show();
          lens.player.playing = false;
          await frame();
        };
        for (let k = 1; k <= 10; k += 1) await step(k);
        const geometries = info.memory.geometries;
        counts.clear();
        places = 0;
        for (let k = 11; k <= 40; k += 1) await step(k);
        const asked = Object.fromEntries(counts), placed = places;
        for (const name of names) own.has(name) ? (run[name] = real.get(name)) : delete run[name];
        delete scene.place;
        delete scene.frameOf;
        delete body.place;
        // Every frame placed at the time shown, against the reader's own frame(): bit for bit.
        lens.show(true);
        const time = lens.timeOf(arm), side = lens.player.side, same = (a, b) => a.length === b.length && Array.prototype.every.call(a, (value, n) => Object.is(value, b[n]));
        let differ = 0;
        for (const id of run.frames.keys()) {
          const slot = scene.frameOf(id, time, side), read = run.frame(id, time, side);
          if (slot.available !== read.available || (read.available && !(same(slot.position, read.position) && same(slot.orientation, read.orientation)))) differ += 1;
        }
        return { bodies: scene.body?.model.bodies ?? 0, frames: run.frames.size, typed: scene.typedFrames, placed, asked, differ, made: info.memory.geometries - geometries };
      })()`);
    // Each placing reads the frames at once, in one pass (framesAtOnce; framesAt before the view's third speed round).
    const framesHeld = (found, n) => Boolean(found) && found.bodies === n && found.typed && found.placed >= 30 && found.asked.framesAtOnce === found.placed && !found.asked.framesAt && !found.asked["frame of a body or part"] && !found.asked.pose && !found.asked.phasesAt && (found.asked.sample ?? 0) <= 2 * 5 * n * found.placed && found.differ === 0 && found.made === 0;
    for (const [name, n] of [[P.medium, 32], [P.many, 256]].filter(([, n]) => sizesHere.includes(n))) {
      if (!name) {
        console.log(`  skipped: bodies: 13. at ${n} bodies, the check serves no package of ${n} bodies (it is given one by CELLS_MEDIUM_256)`);
        continue;
      }
      // The viewer's own opening: bodies-in-medium's hints would show its field, whose rows the play waits for (section 18).
      await open(`opening=viewer&package=${name}&body=${MODEL}&time=0.25`);
      const found = await framesPlayed();
      check(`bodies: 13. ${n} bodies with five turning parts each, played by their models: each placing reads the frames the scene places once (framesAtOnce with its list) and asks for no body's or part's frame, no pose and no phase alone; every frame placed is the reader's frame(), bit for bit; nothing made after the first frames`, framesHeld(found, n), JSON.stringify(found));
      console.log(`  counts, ${n} bodies by their models, 30 playing frames: ${found.placed} placings; asked of the reader ${JSON.stringify(found.asked)}; ${found.frames} frames, ${found.differ} unlike the reader's frame()`);
      if (n === 32) await caught("every frame read one saved step (1/16 s) off the time placed", async () => framesHeld(await framesPlayed(), n), `(() => { const run = ${LENS}.arms[0].run, real = Object.getPrototypeOf(run).framesAtOnce; run.framesAtOnce = function (time, side, options) { return real.call(this, Math.min(this.end, time + 1 / 16), side, options); }; return true; })()`, `(() => { delete ${LENS}.arms[0].run.framesAtOnce; ${LENS}.show(true); return true; })()`);
      // As their own shapes (section 18.16): each placing reads the frames the scene places at once (framesAt, with the
      // scene's list made once: the pose track alone), asks for no frame alone, and places each shape where the reader's
      // frame() puts it, bit for bit. Planted: the list given up (every frame and every phase track read).
      await open(`opening=viewer&package=${name}&body=shapes&time=0.25`);
      const shapesPlayed = () =>
        evaluate(`(async () => {
          const lens = ${LENS}, arm = lens.arms[0], run = arm.run, frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
          lens.player.pause();
          await lens.setField?.(null);
          lens.setFollow?.(null);
          for (let k = 0; k < 3; k += 1) await frame();
          const scene = arm.scene;
          // What the scene asks of the reader as it places (the lens and its guests may ask frames for their own ends).
          const counts = new Map(), names = ["frame", "framesAt", "framesAtOnce", "pose", "sample", "entitiesAt"], own = new Set(names.filter((name) => Object.hasOwn(run, name))), real = new Map(names.map((name) => [name, run[name]]));
          let depth = 0, places = 0, inScene = 0;
          // And each read of the frames that carries the scene's own list (frameWant: the frames it places, no phase track).
          for (const name of names) run[name] = function (...args) { if (inScene) counts.set(depth ? "inner." + name : name, (counts.get(depth ? "inner." + name : name) ?? 0) + 1); if (inScene && !depth && name.startsWith("framesAt") && args[2]?.frames === scene.frameWant) counts.set("with the scene's list", (counts.get("with the scene's list") ?? 0) + 1); depth += 1; try { return real.get(name).apply(this, args); } finally { depth -= 1; } };
          const place = scene.place;
          scene.place = function (...args) { places += 1; inScene += 1; try { return place.apply(this, args); } finally { inScene -= 1; } };
          for (let k = 1; k <= 20; k += 1) {
            const time = 0.25 + k / 60;
            await run.prepare(time);
            lens.player.playing = true;
            lens.player.time = time;
            lens.show();
            lens.player.playing = false;
            await frame();
          }
          const asked = Object.fromEntries(counts), placed = places;
          for (const name of names) own.has(name) ? (run[name] = real.get(name)) : delete run[name];
          delete scene.place;
          lens.show(true);
          const time = lens.timeOf(arm), side = lens.player.side;
          let differ = 0, shapes = 0;
          scene.shapes.forEach((shape, i) => {
            const mine = scene.frameAt[i], read = run.frame(shape.frame_id, time, side);
            if (!mine || !read.available) return;
            shapes += 1;
            if (!(mine.available && [0, 1, 2].every((n) => Object.is(mine.position[n], read.position[n])) && [0, 1, 2, 3].every((n) => Object.is(mine.orientation[n], read.orientation[n])))) differ += 1;
          });
          return { typed: scene.typedFrames, wanted: scene.frameWant.length, placed, asked, shapes, differ };
        })()`);
      // The list held as asked: framesAtOnce reads every phase track in one pass, with no entitiesAt inside it to show it
      // (the view's third speed round), so a read without the scene's list is found by the list it carries.
      const shapesHeld = (found) => Boolean(found) && found.typed && found.placed >= 20 && found.asked.framesAtOnce === found.placed && found.asked["with the scene's list"] === found.placed && !found.asked.framesAt && !found.asked.frame && !found.asked.pose && !found.asked.sample && !found.asked["inner.entitiesAt"] && found.shapes >= n && found.differ === 0;
      const plain = await shapesPlayed();
      check(`bodies: 13. ${n} bodies as their own shapes, played: each placing reads the frames the scene places at once (the reader's framesAtOnce with the scene's list, no phase track), asks for no frame alone, and places each shape where the reader's frame() puts it, bit for bit`, shapesHeld(plain), JSON.stringify(plain));
      console.log(`  counts, ${n} bodies as their own shapes, 20 playing frames: ${plain.placed} placings; asked of the reader ${JSON.stringify(plain.asked)}; ${plain.wanted} frames wanted, ${plain.shapes} shapes placed, ${plain.differ} unlike the reader's frame()`);
      if (n === 32) await caught("the scene's list of frames given up (every frame and every phase track read)", async () => shapesHeld(await shapesPlayed()), `(() => { const scene = ${LENS}.arms[0].scene; scene.realAsk = scene.frameAsk; scene.frameAsk = { ...scene.frameRead }; return true; })()`, `(() => { const scene = ${LENS}.arms[0].scene; scene.frameAsk = scene.realAsk; return true; })()`);
    }
  };

  // The part of the rows at 256 bodies (tools/lib/spatial_parts.mjs): row 13 at 256 bodies and row 14, alone.
  if (!sizes.includes(32)) {
    await framesRows([256]);
    await unseenRows(t, P);
    // And the threads in their forms at 256 bodies (tools/lib/spatial_forms_rows.mjs, row 17).
    await formsRows(t, { many: P.many }, [256]);
    return;
  }

  // ---- 0. A see-through box about the whole medium (medium-boxed: the medium's own recorded shape, every body inside it),
  // opened as a visitor opens it, its field drawn as a volume: a press and a hover meet each body under the pointer,
  // and the box only where nothing else lies there; the box under the pointer is outlined by its rim, never a wash of
  // the ink over all it holds (spatial_outline.js, GLASS_VERTEX). Planted: the box taking every press it meets, as before
  // (the bodies inside it never met); the box's hull drawn with no mask of its own near side (the whole of it in the ink).
  if (P.boxed) {
    // Its hint's preset is drawn into the room the charts and a part's panel leave (section 18.28): read where that room
    // draws it at least as large on the screen as the whole window did, and the outline's share of the picture as drawn.
    await roomy(3200);
    await open(`package=${P.boxed}&field=level%3Bdrawn%3Dvolume&time=1`);
    const boxRead = () => evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, rect = stage.canvas.getBoundingClientRect(), scene = lens.arms[0].scene, model = scene.body?.model;
      const pick = (x, y) => stage.pick(x, y, lens.pickRoots)?.id ?? null, box = "spatial:" + lens.arms[0].run.id + ":medium";
      let bodies = 0, met = 0, boxed = 0;
      const p = new stage.camera.position.constructor();
      for (let b = 0; model && b < model.bodies; b += 1) {
        p.setFromMatrixPosition(model.bodyMatrix(b)).applyMatrix4(scene.group.matrixWorld).project(stage.camera);
        if (!(Math.abs(p.x) < 0.9 && Math.abs(p.y) < 0.9 && p.z < 1)) continue;
        bodies += 1;
        const id = pick(rect.left + ((p.x + 1) / 2) * rect.width, rect.top + ((1 - p.y) / 2) * rect.height);
        if (id === box) boxed += 1;
        else if (id && id.includes(":body-")) met += 1;
      }
      // And twenty places across the picture: where nothing else lies under the pointer, the box (as its glass is drawn).
      let alone = 0;
      for (let j = 1; j <= 4; j += 1) for (let i = 1; i <= 5; i += 1) if (pick(rect.left + (i * rect.width) / 6, rect.top + (j * rect.height) / 5) === box) alone += 1;
      return { model: Boolean(model), bodies, met, boxed, alone };
    })()`);
    const boxFound = await boxRead();
    const pressesHold = (found) => found.model && found.bodies >= 16 && found.met >= found.bodies - 1 && found.boxed === 0 && found.alone > 0 && found.alone < 20;
    check("bodies: 0. inside a see-through box about the whole medium, a press and a hover meet each body under the pointer, and the box only where nothing else lies there", pressesHold(boxFound), JSON.stringify(boxFound));
    await caught(
      "the see-through box taking every press it meets (the bodies inside it never met)",
      async () => pressesHold(await boxRead()),
      `(() => { const scene = ${LENS}.arms[0].scene; scene.realTakes = scene.takesShell; scene.takesShell = () => true; return true; })()`,
      `(() => { const scene = ${LENS}.arms[0].scene; scene.takesShell = scene.realTakes; delete scene.realTakes; return true; })()`
    );
    // The box under the pointer: the share of the picture's pixels its outline changes, a rim's few.
    const hoverRead = () => evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, gl = stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      const shot = () => { stage.draw(); stage.renderer.setRenderTarget(null); const out = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); return out; };
      lens.setHover(null);
      const bare = shot();
      lens.setHover("spatial:" + lens.arms[0].run.id + ":medium");
      const lit = shot();
      lens.setHover(null);
      stage.invalidate();
      let changed = 0;
      for (let k = 0; k < bare.length; k += 4) if (Math.abs(bare[k] - lit[k]) + Math.abs(bare[k + 1] - lit[k + 1]) + Math.abs(bare[k + 2] - lit[k + 2]) > 24) changed += 1;
      // The share of the picture's own pixels: drawn into the room the cards leave (a preset's: VIEWER_AND_PACKAGER.md, section
      // 18.28) the picture covers that share of the window's, squared.
      const drawn = stage.drawn ?? 1;
      return { changed, drawn, share: +(changed / (w * h * drawn * drawn)).toFixed(4), masks: lens.outline ? [...lens.outline.hulls.values()].filter((hull) => hull.mask).length : 0 };
    })()`);
    const rimOnly = (found) => found.changed > 50 && found.share < 0.03;
    const hovered = await hoverRead();
    check("bodies: 0. the see-through box under the pointer is outlined by its rim alone, never a wash of the ink over what it holds, its field drawn as a volume", rimOnly(hovered) && hovered.masks > 0, JSON.stringify(hovered));
    await caught(
      "the see-through box's outline drawn with no mask of its own near side (the whole of it in the ink)",
      async () => rimOnly(await hoverRead()),
      `(() => { const o = ${LENS}.outline; for (const hull of o.hulls.values()) if (hull.mask) hull.mask.material.colorWrite = hull.mask.material.depthWrite = false; return true; })()`,
      `(() => { const o = ${LENS}.outline; for (const hull of o.hulls.values()) if (hull.mask) (hull.mask.material.depthWrite = true); return true; })()`
    );
    await picture("spatial-bodies-boxed");
    await usual();
  }

  // ---- 1. The opening (BODY_MODELS.md, answer 1): a package whose entries name a model and an organism this viewer holds
  // a file for opens drawn by its model, the legend saying which sizes are the run's and which the file's (medium-taxon);
  // one whose entries name no organism opens with its own recorded shapes, the card says why, and "Drawn as" offers the
  // model (bodies-in-medium). A link asks for the run's own shapes by a word the address keeps (`body=shapes`).
  await open(`package=${P.medium}&time=0.25`);
  const opened = await evaluate(`({ body: ${LENS}.bodies.id, modelled: Boolean(${LENS}.arms[0].scene.body), shapes: ${LENS}.arms[0].scene.forms.size, offered: [...${ROOT_}.querySelectorAll('select[aria-label="Drawn as"] option')].map((option) => [option.value, option.disabled]), why: ${ROOT_}.querySelector(".sp-refused")?.textContent ?? "" })`);
  check("bodies: 1. a package whose entries name no organism opens with its own recorded shapes, the card says why, and “Drawn as” offers the model it names", opened.body === null && !opened.modelled && opened.shapes > 0 && same(opened.offered, [["", false], [MODEL, false]]) && opened.why.includes("The run names a model of the kind “rod_bacterium” for its bodies, and no organism whose sizes the picture could take: it opens with its own recorded shapes. “Drawn as” offers the model."), JSON.stringify(opened));
  await open(`opening=viewer&package=${P.taxon}&time=0.25`); // the viewer's own opening: the package's hints are another row's (spatial_hints_rows.mjs)
  const taxonOpened = await evaluate(`({ body: ${LENS}.bodies.id, bodies: ${LENS}.arms[0].scene.body?.model.bodies ?? 0, address: ${LENS}.address().body, why: ${ROOT_}.querySelector(".sp-refused")?.textContent ?? null, legend: JSON.stringify(${LENS}.chrome().legend) })`);
  check("bodies: 1. a package whose entries name an organism this viewer holds a file for opens drawn by its model, the address naming it, and the legend says which sizes are the run's and which the file's", taxonOpened.body === MODEL && taxonOpened.bodies === 32 && taxonOpened.address === MODEL && taxonOpened.why === null && taxonOpened.legend.includes("The rods' length and width are the run's too") && taxonOpened.legend.includes("its other sizes are the species' file's"), JSON.stringify({ ...taxonOpened, legend: taxonOpened.legend.length }));
  await open(`package=${P.taxon}&body=shapes&time=0.25`);
  const asked = await evaluate(`({ body: ${LENS}.bodies.id, modelled: Boolean(${LENS}.arms[0].scene.body), address: ${LENS}.address().body, url: new URL(location.href).searchParams.get("body") })`);
  check("bodies: 1. a link that asks for the run's own shapes (body=shapes) opens with them, and the address keeps the word", asked.body === null && !asked.modelled && asked.address === "shapes" && asked.url === "shapes", JSON.stringify(asked));

  // ---- 2. 32 bodies drawn by their models, by the address: one drawing for each kind of part, each body and each turning
  // part an instance at the place its reader gives (each body's frame from run.frame, at the picture's scale about the
  // arm's origin); the stage's draw calls a frame no more than with one body. With the threads rigid, the way back
  // (VIEWER_AND_PACKAGER.md, section 19.7), as these rows were written for: a thread pressed by the room it turns in about
  // its part's axis. The threads in their forms, the standard picture, are rows 15 to 17 (spatial_forms_rows.mjs).
  await open(`opening=viewer&package=${P.medium}&body=${RIGID}&time=0.25`);
  await until(`${LENS}.arms[0].scene.body?.model.root.visible === true`, 20000);
  await atRest();
  const placedRight = () =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[0], model = arm.scene.body.model, time = lens.timeOf(arm), origin = lens.originOf(arm, time, lens.player.side), s = arm.scene.scale, out = [];
      let drawn = 0;
      model.root.traverse((o) => (o.isMesh || o.isLine || o.isPoints) && (drawn += 1));
      for (let b = 0; b < model.bodies; b += 1) {
        const frame = arm.run.frame(model.bindings[b].body.frame, time, lens.player.side), m = model.bodyMatrix(b).elements;
        out.push(Math.max(...[0, 1, 2].map((n) => Math.abs(m[12 + n] - (frame.position[n] - origin[n]) * s))));
      }
      // Each row of placings the graphics card reads: the body's frame and its cell's place in it (body 0's row of its
      // silhouettes, or of its whole cell where it is drawn whole: VIEWER_AND_PACKAGER.md, section 19.11).
      const form = model.forms[0], slot0 = model.bodySlot[0], rows = slot0 >= 0 ? form.wholePlacings.data : form.placings.data, at = 16 * (slot0 >= 0 ? slot0 : model.rowOf[0]), cell = model.cellMatrix(0).elements;
      // A whole cell is held at its two levels of detail, the whole level's lighter drawings beside the near level's, and
      // shown at one (VIEWER_AND_PACKAGER.md, section 19.12): light, the lighter ones of a slot; shown, those of body 0's slot shown.
      const set = form.wholeSets[Math.max(0, slot0)];
      return { bodies: model.bodies, parts: model.count, drawn, slot: form.wholeSets[0].length, light: set.filter((o) => o.userData.lod === "whole").length, shown: set.filter((o) => o.visible).length, slots: form.slots.length, worst: Math.max(...out) / s, row: Math.max(...[12, 13, 14].map((n) => Math.abs(rows[at + n] - cell[n]))) / s };
    })()`);
  const many = await placedRight();
  check("bodies: 2. 32 bodies, each with its five turning parts, drawn by their models: one drawing for each kind of part (at most 16 objects for all, and for each body of a form drawn whole a whole cell, held at its two levels of detail and shown at one, at most 64), each body where its recorded pose puts it, within a nanometre", many.bodies === 32 && many.parts === 160 && many.drawn <= 16 + many.slots * many.slot && many.shown <= many.slot - many.light && many.worst < 1 && many.row < 1, JSON.stringify(many));
  // The body in front where the screen shows it (the first whose middle a press there would find), and a thread, 4,000 nm
  // out along it, that a press would find: what is read and pressed below, whatever the camera's opening view.
  const front = await evaluate(`(() => {
    const lens = ${LENS}, v = ${VIEWER}, model = lens.arms[0].scene.body.model, group = lens.arms[0].scene.group.matrixWorld, V3 = lens.root.position.constructor, at = (point) => { const p = point.applyMatrix4(group); v.stage.project(p, p); return p; };
    lens.stage.scene.updateMatrixWorld(true);
    let body = null, part = null;
    for (let b = 0; b < model.bodies && !body; b += 1) {
      const m = model.bodyMatrix(b).elements, middle = new V3(m[12], m[13], m[14]), p = at(middle.clone());
      if (p.z < 1 && v.stage.pick(p.x, p.y, lens.pickRoots)?.id === "spatial:swimming:" + model.bindings[b].body.entity) body = { b, entity: model.bindings[b].body.entity, middle: middle.toArray(), x: p.x, y: p.y };
    }
    for (let p = 0; p < model.count && !part; p += 1) {
      const point = new V3(0, 4000, 0).applyMatrix4(model.threadMatrix(p)), s = at(point);
      if (s.z < 1 && s.x > 20 && s.y > 20 && s.x < innerWidth - 20 && s.y < innerHeight - 20 && v.stage.pick(s.x, s.y, lens.pickRoots)?.id === "spatial:swimming:" + model.turning[p].entity) part = { p, entity: model.turning[p].entity, x: s.x, y: s.y };
    }
    return { body, part };
  })()`);
  // Seen on the card: the pixel at that body's middle is the model's, drawn with everything but that body's instances
  // hidden (every other body's row of placings made naught for the reading), and the background where its own row is.
  const keep = `${LENS}.arms[0].scene.body.model.root`, middle = front.body?.middle ?? [0, 0, 0];
  const alone = `(() => { const model = ${LENS}.arms[0].scene.body.model, form = model.forms[0]; form.bodies.forEach((b, j) => { if (b === ${front.body?.b ?? -1}) return; form.placings.hide(j); if (model.bodySlot[b] >= 0) form.wholePlacings.hide(model.bodySlot[b]); }); form.placings.upload(); form.wholePlacings.upload(); return true; })()`;
  const bare = await evaluate(`(() => { ${LENS}.arms[0].scene.body.model.root.visible = false; return true; })()`).then(() => pixelAt(middle, keep));
  await evaluate(`(${LENS}.arms[0].scene.body.model.root.visible = true, ${LENS}.show(true), true)`);
  const drawnHere = async () => {
    await evaluate(alone);
    const now = await pixelAt(middle, keep);
    await evaluate(`(${LENS}.show(true), true)`);
    return differs(now, bare);
  };
  check("bodies: 2. the model is drawn where the body in front is, on the graphics card, by its instance", Boolean(front.body) && (await drawnHere()), JSON.stringify({ front, bare, now: await pixelAt(middle, keep) }));
  await caught("a body's instance with its row of placings made naught", drawnHere, `(() => { const model = ${LENS}.arms[0].scene.body.model; model.placed = function () { Object.getPrototypeOf(model).placed.call(this); const b = ${front.body?.b ?? 0}, form = this.forms[0]; form.placings.hide(this.rowOf[b]); form.placings.upload(); if (this.bodySlot[b] >= 0) { form.wholePlacings.hide(this.bodySlot[b]); form.wholePlacings.upload(); } }; ${LENS}.show(true); return true; })()`, `(() => { delete ${LENS}.arms[0].scene.body.model.placed; ${LENS}.show(true); return true; })()`);
  await picture("spatial-bodies-medium");

  // ---- 3. A press on a drawn part answers with the entity its port binds, and the part is outlined as it is pressed: the
  // body by its envelope, a thread by the room it turns in; each one instance of a form that draws nothing.
  await evaluate(`${VIEWER}.select(null)`);
  await press(front.body ?? { x: 0, y: 0 });
  const bodyPressed = await evaluate(`({ selected: ${VIEWER}.state.selected, outline: ${LENS}.outline.state() })`);
  check("bodies: 3. a press on a body chooses the run's own body, outlined by its one instance of the envelope's form", Boolean(front.body) && bodyPressed.selected === `spatial:swimming:${front.body.entity}` && bodyPressed.outline.shown.some((hull) => hull.instances === 1 && hull.drawn), JSON.stringify({ front: front.body, ...bodyPressed }));
  await evaluate(`${VIEWER}.select(null)`);
  await press(front.part ?? { x: 0, y: 0 });
  // The thread chosen: thinner on the screen than the outline's band (its width the model's, threadPixels), it is lit in
  // the outline's ink itself and marked in it, its form pushed out a pixel each side (two pixels wide at least: `mark`,
  // `markPx`), and its room is not outlined; wider, it is outlined by its one instance of the room's form
  // (VIEWER_AND_PACKAGER.md, section 19.12). What it sweeps where it turns too fast to follow is outlined as before.
  const threadChosen = () => evaluate(`(() => {
    const lens = ${LENS}, model = lens.arms[0].scene.body.model, entity = ${JSON.stringify(front.part?.entity ?? "")}, k = model.turning.findIndex((part) => part.entity === entity);
    const ink = lens.outline.uniforms.uInk.value, tint = k >= 0 ? [0, 1, 2].map((n) => model.tints.array[3 * k + n]) : null, across = (model.keptThreadPixels ?? model.threadPixels).call(model, entity), state = lens.outline.state();
    return { selected: ${VIEWER}.state.selected, across, lit: Boolean(tint) && Math.abs(tint[0] - ink.r) < 1e-4 && Math.abs(tint[1] - ink.g) < 1e-4 && Math.abs(tint[2] - ink.b) < 1e-4, room: state.shown.some((hull) => hull.instances === 1 && hull.drawn), mark: state.shown.filter((hull) => hull.lit && hull.drawn).length, markPx: lens.outline.litUniforms.uPx.value, state };
  })()`);
  const threadHolds = (found) => found.selected === `spatial:swimming:${front.part?.entity}` && found.across !== null && (found.across < 5 ? found.lit && !found.room && found.mark === 1 && found.across + 2 * found.markPx >= 2 : !found.lit && found.room && found.mark === 0);
  const partPressed = await threadChosen();
  check("bodies: 3. a press on a thread, 4,000 nm out along it, chooses its turning part: thinner on the screen than the outline's band it is lit in the outline's ink and marked in it two pixels wide at least, its room not outlined; wider, outlined by its one instance of the room's form", Boolean(front.part) && threadHolds(partPressed), JSON.stringify({ front: front.part, ...partPressed }));
  await caught("a thread thinner than the band banded, not lit (its width on the screen not known)", async () => threadHolds(await threadChosen()), `(() => { const lens = ${LENS}, model = lens.arms[0].scene.body.model; model.keptThreadPixels = model.threadPixels; model.threadPixels = () => null; lens.outline.key = null; lens.outlined(); lens.stage.invalidate(); return true; })()`, `(() => { const lens = ${LENS}, model = lens.arms[0].scene.body.model; model.threadPixels = model.keptThreadPixels; delete model.keptThreadPixels; lens.outline.key = null; lens.outlined(); lens.stage.invalidate(); return true; })()`);
  await evaluate(`${VIEWER}.select(null)`);

  // ---- 4. A part the model draws that no port binds (a body's hairs) says that it is the picture's own, and opens no
  // card of the run. Near one body (the whole cell drawn), a hair of that body is found on the screen, where a real press
  // lands on the picture, and pressed. (The camera now comes to the 0.5 of the picture asked, where its rig held it at
  // 1.5 before (row 12): the neighbours drawn whole stand nearer, and the page's own bars cover more of what is drawn.)
  const near9 = front.body?.b ?? 9, near9Entity = front.body?.entity ?? "body-9";
  await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], m = arm.scene.body.model.bodyMatrix(${near9}).elements, at = new (lens.root.position.constructor)(m[12], m[13], m[14]).applyMatrix4(arm.scene.group.matrixWorld); lens.stage.rig.setView({ target: at, distance: 0.5, azimuth: 0.4, polar: 1.1 }); lens.stage.invalidate(); return true; })()`);
  await atRest();
  await until(`${LENS}.arms[0].scene.body.model.levelId !== "far"`, 20000);
  await atRest();
  const hairAt = () =>
    evaluate(`(() => {
      const lens = ${LENS}, v = ${VIEWER}, model = lens.arms[0].scene.body.model, form = model.forms[0], hairs = form.hairs, cell = model.cellMatrix(${near9}), group = lens.arms[0].scene.group.matrixWorld, V3 = lens.root.position.constructor;
      lens.stage.scene.updateMatrixWorld(true);
      for (let n = 0; n < hairs.length / 7; n += 1) {
        const mid = new V3((hairs[7 * n] + hairs[7 * n + 3]) / 2, (hairs[7 * n + 1] + hairs[7 * n + 4]) / 2, (hairs[7 * n + 2] + hairs[7 * n + 5]) / 2).applyMatrix4(cell).applyMatrix4(group);
        v.stage.project(mid, mid);
        // Below the band under the bar where the page's first-look line and the picture's words stand, or stand a frame
        // later (the words over the picture keep clear of the cards on the left since section 19.12, and stand further right).
        if (mid.z > 1 || mid.x < 20 || mid.y < 150 || mid.x > innerWidth - 20 || mid.y > innerHeight - 20) continue;
        // A real press there lands on the picture (no card, bar or line of the page over it), and finds this body's hair.
        if (v.shadowRoot.elementFromPoint(mid.x, mid.y) !== v.canvas) continue;
        const hit = v.stage.pick(mid.x, mid.y, lens.pickRoots);
        if (hit?.id === "spatial-model:swimming:hairs:${near9Entity}") return { x: mid.x, y: mid.y, id: hit.id };
      }
      return null;
    })()`);
  const ownSaid = async () => {
    await evaluate(`${VIEWER}.select(null)`);
    // The page at rest first: with nothing chosen, the page's first-look line (src/ui/about.js, its press "About") takes
    // its place under the bar a frame later, and a hair found where it will stand would be pressed through it.
    await atRest();
    const at = await hairAt();
    if (!at) return false;
    await press(at);
    const said = await evaluate(`(() => { const panel = ${ROOT_}.querySelector("cells-panel"); return { selected: ${VIEWER}.state.selected, text: panel?.textContent ?? "" }; })()`);
    return said.selected === at.id && said.selected === `spatial-model:swimming:hairs:${near9Entity}` && said.text.includes("The picture's own") && said.text.includes("No port of the run");
  };
  check("bodies: 4. a press on a hair, which no port of the run binds, says that it is the picture's own and chooses no part of the run", await ownSaid(), JSON.stringify(await hairAt()));
  // Outlined as it is pressed: the hull of the body's hairs, from their own form, drawn (spatial_outline.js).
  const ownOutlined = async () => {
    const state = await evaluate(`${LENS}.outline.state()`);
    return state.shown.some((hull) => hull.own === "hairs" && hull.drawn);
  };
  check("bodies: 4. the hairs pressed are outlined as they are drawn, as a part of the picture's own", await ownOutlined(), JSON.stringify(await evaluate(`${LENS}.outline.state()`)));
  await caught("the model saying it draws no such part (no hull for the hairs)", ownOutlined, `(() => { const lens = ${LENS}; lens.arms[0].scene.body.model.ownHull = () => null; lens.outline.key = null; lens.outlined(); return true; })()`, `(() => { const lens = ${LENS}; delete lens.arms[0].scene.body.model.ownHull; lens.outline.key = null; lens.outlined(); return true; })()`);
  await caught("a hair, which no port binds, answering a press with its body's own id (a card of the run)", ownSaid, `(() => { const model = ${LENS}.arms[0].scene.body.model; model.ownWas = model.own; model.own = (what, entity) => "spatial:swimming:" + entity; return true; })()`, `(() => { const model = ${LENS}.arms[0].scene.body.model; model.own = model.ownWas; return true; })()`);
  await picture("spatial-bodies-near");
  await evaluate(`${VIEWER}.select(null)`);

  // ---- 5. body_model@1, drawn as declared (DRAWS holds it): the variant rod-contrary's entry says what the convention
  // would not guess, and the picture is the entry's. Its four bound threads each leave along -axis (the reader's own
  // part frame's +z, turned back), its cell membrane lies inside the envelope its entry names (530 nm round, less the
  // species' file's 27.345 nm), and the threads' tones are named by the state its entry binds (forward, reverse), not
  // by the first quantity with categories (calm, busy).
  await open(`package=${P.contrary}&body=${MODEL}&time=0.25`);
  const asDeclared = () =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[0], model = arm.scene.body?.model;
      if (!model) return { model: false };
      const time = lens.timeOf(arm), worst = [];
      for (let p = 0; p < model.count; p += 1) {
        const frame = arm.run.frame(model.turning[p].frame, time, lens.player.side), q = frame.orientation, V3 = lens.root.position.constructor;
        const axis = new V3(0, 0, 1).applyQuaternion({ x: q[0], y: q[1], z: q[2], w: q[3], isQuaternion: true }), out = new V3(0, 1, 0).transformDirection(model.threadMatrix(p));
        worst.push(out.distanceTo(axis.negate()));
      }
      const legend = lens.chrome().legend;
      return { model: true, parts: model.count, across: model.forms[0].shape.across_um, worst: Math.max(...worst), words: (legend.scale?.steps ?? []).map((step) => step.text) };
    })()`);
  const declared = await asDeclared();
  check("bodies: 5. body_model@1 drawn as the run's entry declares it, never as the convention guesses: four threads, each leaving along -axis, a cell membrane inside the named envelope, and the state it binds", declared.model && declared.parts === 4 && declared.worst < 1e-6 && Math.abs(declared.across - (1.06 - 2 * 0.027345)) < 1e-9 && same(declared.words, ["forward", "reverse"]), JSON.stringify(declared));
  const readsEntry = async () => {
    const now = await asDeclared();
    return now.model && now.parts === 4 && now.worst < 1e-6 && Math.abs(now.across - (1.06 - 2 * 0.027345)) < 1e-9 && same(now.words, ["forward", "reverse"]);
  };
  await caught("the binding gone back to guessing where an entry is given (the run's entries hidden from it)", readsEntry, `(() => { const lens = ${LENS}, run = lens.arms[0].run; run.bodyModels = () => []; lens.bodies.bindings.clear(); lens.bodies.forget(); lens.makeScenes(); lens.show(true); return true; })()`, `(() => { const lens = ${LENS}, run = lens.arms[0].run; delete run.bodyModels; lens.bodies.bindings.clear(); lens.bodies.forget(); lens.makeScenes(); lens.show(true); return true; })()`);

  // ---- 6. The moving rod's entry names the one shape of its body the model stands in place of, the capsule, and binds
  // each turning part whole to the model's turning port: the model stands in place of the capsule and of every shape of
  // the turning parts, and the rod's own mark is still drawn. schematic-mounts' entry leaves each part's foot to the model (on frames the
  // run declares illustrations), which puts it 225 nm from the declared mount, and the legend says the mounts are schematic.
  await open(`package=${P.rod}&body=${MODEL}&time=0.25`);
  const kept = await evaluate(`(() => { const scene = ${LENS}.arms[0].scene; return { model: Boolean(scene.body), stood: scene.shapes.filter((shape, i) => scene.modelled[i]).map((shape) => shape.representation_id), forms: scene.forms.size }; })()`);
  check("bodies: 6. the moving rod's model stands in place of the capsule its entry names and of every shape of its turning parts, and of no other: the rod's own mark is still drawn", kept.model && same(kept.stood, ["rod-shape", ...[0, 1, 2, 3, 4].flatMap((k) => [`part-${k}-pointer`, `part-${k}-mark`])]) && kept.forms > 0, JSON.stringify(kept));
  await open(`package=${P.schematic}&body=${MODEL}&time=0.25`);
  const left = await evaluate(`(() => { const model = ${LENS}.arms[0].scene.body.model; return { moved: [0, 1, 2, 3, 4].map((p) => Math.round(model.footMoved(p) * 1000) / 1000), legend: ${ROOT_}.querySelector("cells-legend")?.textContent ?? "" }; })()`);
  check("bodies: 6. schematic-mounts: its entries leave each foot, on a mount the run declares an illustration, to the model, which stands it 225 nm from that mount, and the legend says the mounts are schematic", same(left.moved, [225, 225, 225, 225, 225]) && left.legend.includes("The run's mounts are schematic: the model puts each such thread's foot on the rod's surface, at the point nearest its mount."), JSON.stringify({ moved: left.moved }));

  // ---- 7. What a viewer holds and a validator does not, said in words on the card, on a phone's window in the dark
  // theme where the card changes: medium-mixed (body 4's foot off its rod: 31 bodies drawn by their models, body 4 by its
  // shape, and the card says why) and rod-taxon-none (an organism this viewer holds no file for: listed, not offered).
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await open(`package=${P.mixed}&body=${MODEL}&time=0.25`);
  await evaluate(`${ROOT_}.querySelector(".view-toggle")?.click()`);
  await atRest();
  const seen = `(selector) => { const found = ${ROOT_}.querySelector(selector); if (!found) return null; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return { text: found.textContent, inside: box.width > 0 && box.left >= 0 && box.right <= innerWidth }; }`;
  const mixed = await evaluate(`(() => { const seen = ${seen}; return { bodies: ${LENS}.arms[0].scene.body?.model.bodies ?? 0, refused: seen(".sp-refused"), dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("bodies: 7. on a phone in the dark theme: 31 bodies drawn by their models, and the card says, inside the window, that body 4 is drawn with its own shape and why", mixed.bodies === 31 && mixed.refused?.inside && /^One body is drawn with its own recorded shapes, not the model: Body 4: the mount of its part “body-3-part-1” stands 100 nm off the shape its entry names/.test(mixed.refused.text) && mixed.dark && mixed.wide, JSON.stringify(mixed));
  await picture("spatial-bodies-phone-card");
  // The opening's words (row 1), on the phone in the dark: why a package whose entries name no organism opens with its shapes.
  await open(`package=${P.medium}&time=0.25`);
  await evaluate(`${ROOT_}.querySelector(".view-toggle")?.click()`);
  await atRest();
  const plainOpening = await evaluate(`(() => { const seen = ${seen}; return { refused: seen(".sp-refused"), wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("bodies: 7. on a phone in the dark theme: the card says, inside the window, why a package whose entries name no organism opens with its own shapes", plainOpening.refused?.inside && plainOpening.refused.text.includes("it opens with its own recorded shapes") && plainOpening.wide, JSON.stringify(plainOpening));
  // Beads' words in the legend, inside the window (row 10).
  await open(`package=${P.displays}&time=1`);
  await evaluate(`${LENS}.setColour("motor-rate")`);
  await atRest();
  const beadWords = await evaluate(`(() => { const legend = ${ROOT_}.querySelector("cells-legend"), box = legend?.getBoundingClientRect(); return { text: legend?.textContent ?? "", inside: Boolean(box) && box.width > 0 && box.left >= 0 && box.right <= innerWidth, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("bodies: 7. on a phone in the dark theme: the legend says, inside the window, what a bead stands for and what the sign means", beadWords.text.includes("a bead is a share of the scale, not a particle") && beadWords.text.includes("what the sign means is the run's") && beadWords.inside && beadWords.wide, JSON.stringify({ ...beadWords, text: beadWords.text.slice(0, 300) }));
  await picture("spatial-bodies-phone-beads");
  await open(`package=${P.unheld}&time=0.25`);
  await evaluate(`${ROOT_}.querySelector(".view-toggle")?.click()`);
  await atRest();
  const unheld = await evaluate(`({ options: [...${ROOT_}.querySelectorAll('select[aria-label="Drawn as"] option')].map((option) => [option.value, option.disabled, option.title]), wide: document.documentElement.scrollWidth <= innerWidth })`);
  check("bodies: 7. an organism the viewer holds no file for: listed under “Drawn as”, not offered, with why, and the run's own shapes drawn", unheld.options.some(([value, disabled, title]) => value === "taxon:562" && disabled && /this viewer holds no file for the organism of the taxon 562/.test(title)) && unheld.wide, JSON.stringify(unheld));
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

  // ---- 8. A population's shape placed by a pose track: each member turned by its recorded pose in the one draw, its
  // turn written as the variant writes it (w below naught for each odd member), and seen turned on the card: the point
  // 1.3 along a member's turned long axis is drawn, with everything but its drawing hidden.
  await open(`package=${P.posed}&time=0.25`);
  const posed = () =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[0], scene = arm.scene, drawing = scene.crowds.find((item) => item.shape.representation_id === "body-boxes"), table = arm.run.population("bodies", lens.timeOf(arm), "at"), out = [];
      if (!drawing) return null;
      const stride = drawing.sets[0].array.length / drawing.most;
      for (const set of drawing.sets) for (let m = 0; m < set.count; m += 1) out.push({ number: set.numbers[m], row: [...table.numbers].indexOf(set.numbers[m]), at: Array.from(set.array.subarray(stride * m, stride * m + 3)), turn: Array.from(set.array.subarray(stride * m + 7, stride * m + 11)), axis: drawing.recipe.axis, scale: scene.scale });
      return { stride, members: out };
    })()`);
  const members = await posed();
  const turnsRight = members && members.stride === 11 && members.members.length > 3 && members.members.every((one) => posedTurn(one.row, 2).every((value, n) => Math.abs(value - one.turn[n]) < 1e-6)) && members.members.some((one) => one.turn[3] < 0);
  check("bodies: 8. a population placed by a pose track: eleven numbers a member, each member's turn as recorded, a turn whose w is below naught kept as written", turnsRight, JSON.stringify(members?.members.slice(0, 3)));
  // Member 1 (its row), turned by 6 pi / 5 at the saved sample 2: the point 1.3 of the run's lengths along its turned axis.
  const one = members?.members.find((item) => item.row === 1), angle = (2 * 3 * Math.PI) / 5, s = one?.scale ?? 1;
  const tip = one ? [one.at[0] + 1.3 * s * (one.axis[0] * Math.cos(angle) - one.axis[1] * Math.sin(angle)), one.at[1] + 1.3 * s * (one.axis[0] * Math.sin(angle) + one.axis[1] * Math.cos(angle)), one.at[2]] : [0, 0, 0];
  const boxes = `${LENS}.arms[0].scene.crowds.find((item) => item.shape.representation_id === "body-boxes").group`;
  const turnedSeen = async () => differs(await pixelAt(tip, boxes), await evaluate(`(() => { ${boxes}.visible = false; return true; })()`).then(() => pixelAt(tip, null)).finally(() => evaluate(`(${boxes}.visible = true, true)`)));
  check("bodies: 8. seen on the card: the box is drawn 1.3 along its member's turned long axis", await turnedSeen());
  await caught("each member's turn written as no turn at all", turnedSeen, `(() => { const drawing = ${LENS}.arms[0].scene.crowds.find((item) => item.shape.representation_id === "body-boxes"); drawing.placeWas = drawing.place; drawing.place = function (...args) { drawing.placeWas.apply(this, args); for (const set of this.sets) { for (let m = 0; m < set.count; m += 1) set.array.set([0, 0, 0, 1], 11 * m + 7); } this.upload(); }; ${LENS}.show(true); return true; })()`, `(() => { const drawing = ${LENS}.arms[0].scene.crowds.find((item) => item.shape.representation_id === "body-boxes"); drawing.place = drawing.placeWas; ${LENS}.show(true); return true; })()`);
  await picture("spatial-bodies-posed");

  // ---- 9. Thirty-two bodies drawn by their models while playing (the round's point 2): a playing frame's draw calls
  // and triangles as the renderer counts them (renderer.info, autoReset off, read inside stage.draw while the player
  // plays, after a warm play), far from every body (the opening's view, four times as far) and near one. Far, no body is
  // drawn whole; near body 9 (kept in the middle, the camera close), it is, and so is every body whose size on the screen
  // asks for it (at most WHOLE_SLOTS of a form, 64: VIEWER_AND_PACKAGER.md, section 19.11; four before). Counts, not
  // times: they do not depend on the machine's load.
  // The hint's preset is drawn into the room the card and the charts leave (VIEWER_AND_PACKAGER.md, section 18.28): at 1440
  // by 900 at about two fifths of the window's size, its bodies too small on the screen to be drawn whole. These rows hold
  // the levels at the sizes they were written for: at 2560 by 1440 the room draws the picture at least as large on the
  // screen (0.65 of 1440 pixels high) as the whole window of 1440 by 900 did, so the bodies ask for the same levels.
  await roomy();
  await open(`package=${P.taxon}&time=0`);
  const playing = () =>
    evaluate(`(async () => {
      const lens = ${LENS}, stage = lens.stage, info = stage.renderer.info, frame = () => new Promise((resolve) => requestAnimationFrame(resolve)), model = () => lens.arms[0].scene.body.model;
      lens.player.seek(0, "at");
      lens.player.play();
      for (let k = 0; k < 3000 && lens.player.playing; k += 1) await frame();
      lens.player.seek(0, "at");
      await new Promise((resolve) => setTimeout(resolve, 300));
      const draw = stage.draw, calls = [], triangles = [], whole = new Set(), motors = [], memory = [info.memory.geometries, info.memory.textures, info.programs?.length ?? 0];
      info.autoReset = false;
      stage.draw = function () {
        info.reset();
        draw.call(this);
        if (!lens.player.playing) return;
        calls.push(info.render.calls);
        triangles.push(info.render.triangles);
        motors.push(model().motorsDrawn ?? 0);
        const m = model(), top = m.level ?? 0, wanting = [...m.wantedLevel].filter((level, b) => m.bodyShown[b] && Math.min(level, top) >= 1).length;
        whole.add([...m.bodyLevel].filter((level) => level > 0).length + " of " + wanting + (m.bodyLevel[9] > 0 ? " with body 9" : ""));
      };
      lens.player.play();
      while (lens.player.playing) await frame();
      stage.draw = draw;
      info.autoReset = true;
      const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
      // What the renderer holds after the play against before it, and the machines drawn in a frame (medians).
      return { frames: calls.length, calls: middle(calls), callsMost: Math.max(...calls), triangles: middle(triangles), trianglesMost: Math.max(...triangles), whole: [...whole], motors: middle(motors), motorsMost: Math.max(...motors), memory: [memory, [info.memory.geometries, info.memory.textures, info.programs?.length ?? 0]] };
    })()`);
  // At the opening's own view, still: every body whose size on the screen asks to be drawn whole is (31 or 32 of the 32,
  // all of one form), not four of them and the rest silhouettes. Planted: the bound of four put back.
  const wholeNow = () => evaluate(`(() => { const m = ${LENS}.arms[0].scene.body.model, top = m.level ?? 0; return { whole: [...m.bodyLevel].filter((level) => level > 0).length, wanting: [...m.wantedLevel].filter((level, b) => m.bodyShown[b] && Math.min(level, top) >= 1).length }; })()`);
  const everyWhole = async () => { const now = await wholeNow(); return now.whole > 4 && now.whole === Math.min(now.wanting, 64); };
  check("bodies: 9. at the opening's view of 32 bodies of one form, every body whose size on the screen asks to be drawn whole is drawn whole, not four of them", await everyWhole(), JSON.stringify(await wholeNow()));
  await caught("the bound of four bodies of a form drawn whole put back", everyWhole, `(() => { const lens = ${LENS}, m = lens.arms[0].scene.body.model; for (const form of m.forms) { form.keptSlots = form.slots; form.slots = form.slots.slice(0, 4).fill(-1); } m.bodySlot.fill(-1); lens.show(true); return true; })()`, `(() => { const lens = ${LENS}, m = lens.arms[0].scene.body.model; for (const form of m.forms) { form.slots = form.keptSlots; form.slots.fill(-1); delete form.keptSlots; } m.bodySlot.fill(-1); lens.show(true); return true; })()`);
  await evaluate(`(() => { const rig = ${LENS}.stage.rig; rig.setView({ target: rig.target.clone(), distance: rig.distance * 4, azimuth: rig.azimuth, polar: rig.polar }); ${LENS}.stage.invalidate(); return true; })()`);
  await atRest();
  const far = await playing();
  await evaluate(`(() => { const lens = ${LENS}; lens.setFollow("body-9"); lens.show(true); const arm = lens.arms[0], m = arm.scene.body.model.bodyMatrix(9).elements, at = new (lens.root.position.constructor)(m[12], m[13], m[14]).applyMatrix4(arm.scene.group.matrixWorld); lens.stage.rig.setView({ target: at, distance: 0.5, azimuth: 0.4, polar: 1.1 }); lens.stage.invalidate(); return true; })()`);
  await atRest();
  const near = await playing();
  const allWhole = (seen) => { const [whole, wanting] = seen.match(/^(\d+) of (\d+)/).slice(1).map(Number); return whole === Math.min(wanting, 64); };
  check("bodies: 9. playing, far from all 32 bodies none is drawn whole, and near body 9 it is, with every other body whose size on the screen asks for it, on every frame counted", far.frames > 0 && near.frames > 0 && same(far.whole, ["0 of 0"]) && near.whole.every((seen) => / with body 9$/.test(seen) && allWhole(seen)), JSON.stringify({ far, near }));
  // Near body 9 the camera now comes as near as it is asked (0.5 of the picture: the opening by the model sets the rig's
  // least distance, row 12), so the bodies drawn whole there have the machine at their feet: the same view with the
  // machines withheld (no body names its organism, for the reading) gives their cost, and the renderer holds no more
  // geometries, textures or programs after the play than before it, once the machines were first shown.
  const withheld = async (on) => {
    await evaluate(`(() => { const model = ${LENS}.arms[0].scene.body.model; if (${on}) { model.keptMotorOf = model.motorOf.slice(); model.motorOf.fill(0); } else model.motorOf.set(model.keptMotorOf); ${LENS}.show(true); return true; })()`);
    await atRest();
  };
  await withheld(true);
  const bare9 = await playing();
  await withheld(false);
  check("bodies: 9. near body 9, playing, the bodies drawn whole have the machine at their feet in every frame counted, and nothing more is held by the renderer after the play than before it", near.motors > 0 && bare9.motorsMost === 0 && same(near.memory[0], near.memory[1]), JSON.stringify({ near: { motors: near.motors, memory: near.memory }, withheld: { motors: bare9.motorsMost } }));
  console.log(`  counts, a playing frame of 32 bodies drawn by their models: far ${far.calls} draws (at most ${far.callsMost}), ${far.triangles} triangles (at most ${far.trianglesMost}); near body 9 ${near.calls} draws (at most ${near.callsMost}), ${near.triangles} triangles (at most ${near.trianglesMost}), with ${near.motors} machines drawn (at most ${near.motorsMost}); the same with the machines withheld ${bare9.calls} draws (at most ${bare9.callsMost}), ${bare9.triangles} triangles (at most ${bare9.trianglesMost}); ${far.frames}, ${near.frames} and ${bare9.frames} frames; the renderer's geometries, textures and programs before and after the near play ${JSON.stringify(near.memory)}`);
  await evaluate(`${LENS}.setFollow(null)`);
  await usual();

  // ---- 9b. A package's preset placed without a flight (VIEWER_AND_PACKAGER.md, section 19.12): from the camera moved
  // four times as far, the package's own preset ("above") chosen at once, and three frames: every body is at the level
  // its size from that camera asks, as the lens told again where the camera stands judges it (some of them whole).
  // Before, the lens's own step ran before the preset placed the camera, and no frame came after: every body stayed at
  // the level the camera before asked for, the large ones silhouettes. Planted: the preset's placing not told to the lens.
  const presetLevels = (plant = "") =>
    evaluate(`(async () => {
      const lens = ${LENS}, stage = lens.stage, rig = stage.rig, frame = () => new Promise((done) => requestAnimationFrame(done));
      ${plant}
      lens.hints.camera.leave();
      rig.setView({ target: rig.target.clone(), distance: rig.distance * 4, azimuth: rig.azimuth, polar: rig.polar });
      stage.invalidate();
      for (let k = 0; k < 3; k += 1) await frame();
      const id = lens.hints.camera.offered().find((item) => item.id.endsWith("/above"))?.id ?? null;
      lens.hints.camera.choose(id, { fly: false });
      for (let k = 0; k < 3; k += 1) await frame();
      const scene = lens.arms[0].scene, m = scene.body.model, before = Array.from(m.bodyLevel);
      scene.setView({ camera: stage.camera, height: stage.height, ratio: stage.renderer?.getPixelRatio?.() });
      const after = Array.from(m.bodyLevel);
      return { id, same: before.every((level, b) => level === after[b]), whole: after.filter((level) => level >= 1).length, drawnWhole: before.filter((level) => level >= 1).length };
    })()`);
  const presetRight = (found) => Boolean(found?.id) && found.same && found.whole > 0;
  await roomy(); // as row 9: the preset's picture drawn into the room at least as large on the screen as before
  await open(`package=medium-motors&time=0.4`);
  const fromPreset = await presetLevels();
  check("bodies: 9b. a package's preset placed without a flight: every body is at once at the level its size from the preset's camera asks (some of them whole), never at the level of the camera before", presetRight(fromPreset), JSON.stringify(fromPreset));
  await open(`package=medium-motors&time=0.4`);
  const untold = presetRight(await presetLevels(`const C = lens.hints.camera, aim = C.aim; C.aim = function (dt) { const watch = this.view.watch; this.view.watch = () => {}; try { return aim.call(this, dt); } finally { this.view.watch = watch; } };`));
  await open(`package=medium-motors&time=0.4`);
  const toldAgain = presetRight(await presetLevels());
  check("bodies: a planted fault is caught: a preset's placing of the camera not told to the lens (every body at the level of the camera before)", !untold && toldAgain, JSON.stringify({ failedWithTheFault: !untold, heldAgain: toldAgain }));
  await usual();

  // ---- 10. Every display a place may take, drawn (the round's point 3; the never-draws are held with their faults
  // planted in tests/spatial_body_models.test.mjs): medium-displays' entries show the level each body met as a level of
  // its cytoplasm and a rate of each motor as beads there. Each body's level is its value's share of the scale, as the
  // reader gives the value; each motor's beads as many as its share of the scale's largest magnitude, signed as it is;
  // each seen on the card, drawn with everything else hidden.
  await open(`package=${P.displays}&time=1`);
  await evaluate(`${LENS}.setColour("level-met")`);
  await atRest();
  /** A point of the first instance of a model's object (an expression) in the arm's group's coordinates: its form's middle, or its own place. */
  const middleOf = (object, k = 0, own = false) =>
    evaluate(`(() => {
      const lens = ${LENS}, object = ${object}, V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor, g = object.geometry;
      g.computeBoundingBox();
      const p = (${own} ? new V3() : g.boundingBox.getCenter(new V3())).applyMatrix4(new M4().fromArray(object.instanceMatrix.array, 16 * ${k})).applyMatrix4(object.matrixWorld).applyMatrix4(lens.arms[0].scene.group.matrixWorld.clone().invert());
      return p.toArray();
    })()`);
  const levels = () =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[0], scene = arm.scene, model = scene.body.model, scale = scene.colouring.scale, time = lens.timeOf(arm), out = [];
      for (let b = 0; b < model.bodies; b += 1) {
        const value = arm.run.sample("level-met", time, lens.player.side, { entity: model.bindings[b].body.entity }).value;
        out.push(Math.abs(model.fill[b] - (value - scale.low) / (scale.high - scale.low)));
      }
      const fills = model.forms[0].fills;
      return { worst: Math.max(...out), count: fills?.count ?? 0, visible: Boolean(fills?.visible), most: Math.max(...model.fill) };
    })()`);
  const level = await levels();
  // The fullest body's cell, at a point a tenth of its length from the end it fills from.
  const fullest = await evaluate(`(() => { const model = ${LENS}.arms[0].scene.body.model; let j = 0; for (let k = 0; k < model.forms[0].fills.count; k += 1) if (model.forms[0].fills.geometry.attributes.aSpFill.array[k] > model.forms[0].fills.geometry.attributes.aSpFill.array[j]) j = k; return j; })()`);
  const fillsOf = `${LENS}.arms[0].scene.body.model.forms[0].fills`;
  const fillPoint = await middleOf(fillsOf, fullest);
  const fillSeen = async () => differs(await pixelAt(fillPoint, fillsOf), await evaluate(`(() => { ${fillsOf}.visible = false; return true; })()`).then(() => pixelAt(fillPoint, fillsOf)).finally(() => evaluate(`(${LENS}.show(true), true)`)));
  check("bodies: 10. a level: each of the 32 bodies' cytoplasm filled to its value's share of the scale, as the reader gives it, and seen on the card", level.count === 32 && level.visible && level.worst < 1e-6 && (await fillSeen()), JSON.stringify(level));
  await caught("every level drawn as empty", fillSeen, `(() => { const lens = ${LENS}; lens.arms[0].scene.body.model.fillFor = () => 0; lens.show(true); return true; })()`, `(() => { const lens = ${LENS}; delete lens.arms[0].scene.body.model.fillFor; lens.show(true); return true; })()`);
  await picture("spatial-bodies-level");
  await evaluate(`${LENS}.setColour("motor-rate")`);
  await atRest();
  const beads = await evaluate(`(() => {
    const lens = ${LENS}, arm = lens.arms[0], scene = arm.scene, model = scene.body.model, scale = scene.colouring.scale, time = lens.timeOf(arm), most = Math.max(-scale.low, scale.high), wrong = [];
    let total = 0, both = new Set();
    for (let p = 0; p < model.count; p += 1) {
      const value = arm.run.sample("motor-rate", time, lens.player.side, { entity: model.turning[p].entity }).value, wanted = Math.sign(value) * Math.round(Math.min(1, Math.abs(value) / most) * ${MOST_BEADS});
      if (model.beadCount[p] !== wanted) wrong.push([p, value, model.beadCount[p]]);
      total += Math.abs(wanted);
      both.add(Math.sign(wanted));
    }
    return { total, drawn: model.beads?.count ?? 0, wrong: wrong.slice(0, 3), both: [...both].sort() };
  })()`);
  const beadsOf = `${LENS}.arms[0].scene.body.model.beads`;
  // Read near the camera: the camera brought to the first bead.
  await evaluate(`(() => { const lens = ${LENS}, beads = ${beadsOf}, V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor, at = new V3().applyMatrix4(new M4().fromArray(beads.instanceMatrix.array, 0)).applyMatrix4(beads.matrixWorld); lens.stage.rig.setView({ target: at, distance: 0.5, azimuth: 0.4, polar: 1.1 }); lens.stage.invalidate(); return true; })()`);
  await atRest();
  const beadPoint = await middleOf(beadsOf, 0, true);
  const beadSeen = async () => differs(await pixelAt(beadPoint, beadsOf), await evaluate(`(() => { ${beadsOf}.visible = false; return true; })()`).then(() => pixelAt(beadPoint, beadsOf)).finally(() => evaluate(`(${LENS}.show(true), true)`)));
  check("bodies: 10. beads: at each of the 160 motors as many as its rate's share of the scale, signed as the rate is, every one drawn, and seen on the card", beads.total > 0 && beads.drawn === beads.total && beads.wrong.length === 0 && beads.both.includes(-1) && beads.both.includes(1) && (await beadSeen()), JSON.stringify(beads));
  await caught("no bead drawn at any motor", beadSeen, `(() => { const lens = ${LENS}; lens.arms[0].scene.body.model.beadsFor = () => 0; lens.show(true); return true; })()`, `(() => { const lens = ${LENS}; delete lens.arms[0].scene.body.model.beadsFor; lens.show(true); return true; })()`);
  await picture("spatial-bodies-beads");

  // ---- 11. A member of a population placed by its pose track alone (populations-pose-only: no position track): its
  // path, every member's trail and the lineage read from the pose's places, each as the fixture's own rule places it
  // (placeOf, as the population rows write it) and as the population package with its position track draws them.
  await open(`package=${P.poseOnly}&time=0.75`);
  await evaluate(`${VIEWER}.select("spatial:bodies-a:bodies:15")`);
  await atRest();
  await evaluate(`${LENS}.setPath("sofar@bodies:15")`);
  await until(`${LENS}.paths.trails.size > 0 && !${LENS}.paths.busy`, 20000);
  await atRest();
  const pathRead = () => evaluate(`(() => { const held = [...${LENS}.paths.trails.values()][0], places = held?.trail?.places; if (!places) return null; const rows = []; for (let row = 0; row < places.n; row += 1) if (!places.ok || places.ok[row]) rows.push([places.t[row], ...places.xyz.subarray(3 * row, 3 * row + 3)]); return { rows, track: held.source?.track?.id ?? held.trail?.source?.track?.id ?? null }; })()`);
  const nearly = (a, b) => a.every((value, n) => Math.abs(value - b[n]) < 1e-9);
  const pathOk = async () => {
    const read = await pathRead();
    return Boolean(read) && read.rows.length === 5 && read.rows.every((row) => nearly(row.slice(1), placeOf(15, row[0]))) && same(read.rows.map((row) => row[0]), [0.5, 0.625, 0.75, 0.875, 1]);
  };
  check("bodies: 11. a member placed by its pose track alone: its path, its saved places from the pose, each where the run saved it", await pathOk(), JSON.stringify(await pathRead()));
  await caught("a place between two saved places put in", pathOk, `(() => { const places = [...${LENS}.paths.trails.values()][0].trail.places; places.keptXyz = places.xyz; const xyz = Float64Array.from(places.xyz); const row = places.n - 2; for (let a = 0; a < 3; a += 1) xyz[3 * row + a] = (xyz[3 * row + a - 3] + xyz[3 * row + a + 3]) / 2 + 0.5; places.xyz = xyz; })()`, `(() => { const places = [...${LENS}.paths.trails.values()][0].trail.places; places.xyz = places.keptXyz; })()`);
  await evaluate(`${LENS}.setPath(null)`);
  // Kept in the middle by its pose's place: the picture's origin is where the pose puts it.
  await evaluate(`${LENS}.setFollow("bodies:15")`);
  await atRest();
  const keptMember = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0]; return { follow: lens.follow, origin: lens.originOf(arm, lens.timeOf(arm), lens.player.side) }; })()`);
  check("bodies: 11. a member placed by its pose track alone kept in the middle: the picture's origin is its pose's place", keptMember.follow === "bodies:15" && nearly(keptMember.origin, placeOf(15, 0.75)), JSON.stringify(keptMember));
  await evaluate(`${LENS}.setFollow(null)`);
  const trailsOf = async (name) => {
    await open(`package=${name}&time=0.75&trails=whole@bodies:15`);
    await until(`!${LENS}.trails.busy && ${LENS}.trails.held.size > 0`, 20000);
    await atRest();
    return evaluate(`(() => { const trails = [...${LENS}.trails.held.values()][0]?.trails; return trails ? { bodies: trails.bodies.length, places: trails.places } : null; })()`);
  };
  const [poseTrails, plainTrails] = [await trailsOf(P.poseOnly), await trailsOf(P.plain)];
  check("bodies: 11. every member's trail read from the pose's places: as many members and places as the position track gives", Boolean(poseTrails) && poseTrails.bodies > 1 && poseTrails.places > 0 && same(poseTrails, plainTrails), JSON.stringify({ poseTrails, plainTrails }));

  await framesRows(sizes);
  if (sizes.includes(256)) await unseenRows(t, P);
  await motorRows(t, P);
  // Flagella that stop, start and reverse as the run's motors do (tools/lib/spatial_forms_rows.mjs, rows 15 and 16; and 17
  // where 256 bodies are asked for here too).
  await formsRows(t, { many: P.many }, sizes);
}

/**
 * The rows of bodies a few pixels on the screen, or wholly off it (src/lenses/spatial_body.js, judge and UNSEEN_PIXELS;
 * VIEWER_AND_PACKAGER.md, section 18, "256 bodies by their models"): at 256 bodies by their models where the check serves
 * a package of them (`many`), and at 32 (`medium`) where it does not, opened with the viewer's own opening and played 30
 * frames, each drawn on the card, at the opening's view, far off (as far as makes every body's room under half a pixel,
 * past the rig's own limit where it must be) and near body 9, and far with body 5 chosen. At each frame: every body placed exactly where the scene's one read of its frames
 * holds it (framesAt's `valid`), its place that read's, bit for bit; each thread of a body whose room (its helix across,
 * worked out here from the model's thread and the camera's own numbers, at the body's nearest reach) is under the bound,
 * not drawn whole and not chosen, drawn whole (its share 1) with no angle read and nothing swept; each body over it and in
 * view, near or chosen, read; and no sweep shown or placed of a part whose angle was not read for the frame drawn. Counted,
 * not timed: the lens's readings of an angle, the parts read, the sweeps shown and placed, and the draws and triangles.
 * Planted: a body placed though the read of its frames does not hold it (the scene's own `valid` not looked at, with one
 * body's frame not held); and a far body's sweep drawn from an unread phase. And the card's table of values while it
 * plays: only rows on the screen written, and every row once paused (planted: no row written while it plays).
 */
export async function unseenRows(t, P = BODY_ROW_PACKAGES) {
  const { page, evaluate, check, until, atRest, base, VIEWER } = t, LENS = `${VIEWER}.current`;
  const [name, n] = P.many ? [P.many, 256] : [P.medium, 32];
  const caught = async (what, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`bodies: a planted fault is caught: ${what}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  if (!P.many) console.log("  bodies: 14. at 32 bodies: the check serves no package of 256 bodies (it is given one by CELLS_MEDIUM_256)");
  // With the threads rigid, the way back (section 19.7): these rows count the view's own swept forms about the parts' axes.
  // In their forms the model's room about each thread is spared by the same rule (tests/flagella_forms.test.mjs).
  await page("Page.navigate", { url: `${base}?lens=experiments&still=1&opening=viewer&package=${name}&body=${RIGID}&time=0.25` });
  await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
  await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
  await atRest();
  // 30 frames played from 0.25 s, each a sixtieth of a second of the run on and drawn on the card, counted.
  const played = () =>
    evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0], run = arm.run, stage = lens.stage, info = stage.renderer.info, frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
      lens.player.pause();
      const scene = arm.scene, body = scene.body, model = body.model, V3 = lens.root.position.constructor, camera = stage.camera;
      const perUnit = (camera.projectionMatrix.elements[5] * stage.height) / 2, room = 2 * (model.thread.wave.reach + model.thread.radius) * scene.scale, reach = model.reach * scene.scale; // by the projection (section 18.28)
      const index = new Map(run.framesAt(0.25).ids.map((id, k) => [id, k])), bodyFrame = model.bindings.map((binding) => index.get(binding.body.frame));
      const bits = (a, b) => a.length === b.length && Array.prototype.every.call(a, (value, k) => Object.is(value, b[k]));
      const sweptTurns = lens.sweptTurns, placedOf = body.swept.map((one) => one && one.place);
      let readings = 0;
      const placedNow = new Set(), tracksRead = new Set(), trackOf = model.turning.map((part) => run.frames.get(part.frame).frame.phase_attachment.track_id);
      lens.sweptTurns = function (...args) { readings += 1; tracksRead.add(args[1]); return sweptTurns.apply(this, args); };
      body.swept.forEach((one, k) => one && (one.place = function (...args) { placedNow.add(k); return placedOf[k].apply(this, args); }));
      const draw = stage.draw, counts = [];
      info.autoReset = false;
      stage.draw = function () { info.reset(); draw.call(this); counts.push([info.render.calls, info.render.triangles]); };
      const frames = [];
      try {
        lens.player.time = 0.25;
        await run.prepare(0.25);
        lens.show(true);
        await frame();
        for (let k = 1; k <= 30; k += 1) {
          const time = 0.25 + k / 60;
          await run.prepare(time);
          readings = 0;
          placedNow.clear();
          tracksRead.clear();
          lens.player.playing = true;
          lens.player.time = time;
          lens.show();
          lens.player.playing = false;
          // What the scene's one read of its frames holds, and what the model placed: each body shown exactly where it holds
          // the body's frame, at the place it read, bit for bit.
          const read = scene.frameRead, scale = scene.scale, origin = lens.originOf(arm, lens.timeOf(arm), lens.player.side);
          let placedRight = true;
          for (let b = 0; b < model.bodies && placedRight; b += 1) {
            const k = bodyFrame[b], held = read.valid[k] === 1, alive = !run.alive || run.alive(model.bindings[b].body.entity, lens.timeOf(arm), lens.player.side);
            placedRight = model.bodyShown[b] === (held && alive ? 1 : 0) && (!model.bodyShown[b] || bits(model.bodyAt.subarray(3 * b, 3 * b + 3), Array.from(read.positions.subarray(3 * k, 3 * k + 3), (value, m) => (value - origin[m]) * scale)));
          }
          // Each body's room on the screen at its nearest reach to the camera, worked out here; and what was read and swept.
          const rooms = [], inView = [], readParts = [], swept = [];
          for (let b = 0; b < model.bodies; b += 1) {
            const at = new V3().setFromMatrixPosition(model.bodyMatrix(b)).multiplyScalar(scene.zoom ?? 1).add(scene.group.position), near = camera.position.distanceTo(at) - reach, ndc = at.clone().project(camera);
            rooms.push(near > 0 ? (room * perUnit) / near : 1e9); // the camera within its reach: as wide as can be (a number, which the page's answer keeps)
            inView.push(ndc.z <= 1 && Math.abs(ndc.x) <= 1 && Math.abs(ndc.y) <= 1 ? 1 : 0);
          }
          for (let p = 0; p < model.count; p += 1) {
            if (tracksRead.has(trackOf[p])) readParts.push(p);
            if (body.swept[p]?.mesh.visible) swept.push(p);
          }
          frames.push({ readings, placedRight, rooms, inView, readParts, swept, placed: [...placedNow], shares: Array.from(model.partShare), whole: Array.from(model.bodySlot).filter((slot) => slot >= 0).length, held: Array.from(body.held) });
          await frame();
        }
      } finally {
        stage.draw = draw;
        info.autoReset = true;
        delete lens.sweptTurns;
        body.swept.forEach((one) => one && delete one.place);
      }
      return { bodies: model.bodies, parts: model.count, partBody: Array.from(model.partBody), slots: Array.from(model.bodySlot), frames, counts: counts.slice(1) };
    })()`);
  const UNDER = 0.9, OVER = 1.1; // the bound (UNSEEN_PIXELS, one pixel) with a tenth's room either way, where judgment and reckoning may part
  /** Whether a play held: every body placed as read; a body under the bound, not whole and not held, read and swept not at all and drawn whole; one over it, in view, read; nothing swept unread; and `must` (body numbers) read. */
  const held = (found, must = []) =>
    Boolean(found?.frames?.length) &&
    found.frames.every((one) => {
      if (!one.placedRight) return false;
      for (let p = 0; p < found.parts; p += 1) {
        const b = found.partBody[p], room = one.rooms[b], read = one.readParts.includes(p), free = !one.held[b] && found.slots[b] < 0;
        if (free && room < UNDER && (read || one.swept.includes(p) || one.placed.includes(p) || one.shares[p] !== 1)) return false;
        if ((must.includes(b) || (room > OVER && one.inView[b])) && !read) return false;
      }
      return one.swept.every((p) => one.readParts.includes(p)) && one.placed.every((p) => one.readParts.includes(p));
    });
  const said = (found) => found && { frames: found.frames.length, readings: Math.max(...found.frames.map((one) => one.readings)), read: Math.max(...found.frames.map((one) => one.readParts.length)), swept: Math.max(...found.frames.map((one) => one.swept.length)), placed: Math.max(...found.frames.map((one) => one.placed.length)), under: Math.max(...found.frames.map((one) => one.rooms.filter((room) => room < UNDER).length)), over: Math.max(...found.frames.map((one) => one.rooms.filter((room) => room > OVER).length)), whole: Math.max(...found.frames.map((one) => one.whole)), draws: found.counts.length ? Math.max(...found.counts.map((one) => one[0])) : null, triangles: found.counts.length ? Math.max(...found.counts.map((one) => one[1])) : null, placedRight: found.frames.every((one) => one.placedRight) };
  const camera = (expression) => evaluate(`(() => { const lens = ${LENS}, rig = lens.stage.rig; ${expression}; lens.stage.invalidate(); return true; })()`).then(() => atRest());
  const opening = await played();
  check(`bodies: 14. ${n} bodies by their models at the opening's view, played: every body placed where the scene's one read of the frames it places holds it, at its place there, bit for bit; no part under the bound read or swept; nothing swept of a part not read at the frame drawn`, held(opening), JSON.stringify(said(opening)));
  // Far: as far as makes every body's room under half a pixel (worked out from the opening's own rooms), past the rig's own
  // limit where it must be (the limit given back once the far views are done).
  const most = Math.max(...opening.frames.flatMap((one) => one.rooms.filter((room) => room < 1e9)));
  await camera(`{ rig.keptMost = rig.limits.maxDistance; const distance = rig.distance * Math.max(1, 2.4 * ${most}); rig.limits.maxDistance = Math.max(rig.limits.maxDistance, distance); rig.setView({ target: rig.target.clone(), distance, azimuth: rig.azimuth, polar: rig.polar }); }`);
  const far = await played();
  check(`bodies: 14. ${n} bodies by their models far off: each body whose threads' room is under a pixel drawn as itself, sharp, with no angle read and nothing swept; every body placed where the read holds it`, held(far) && said(far).under === n, JSON.stringify(said(far)));
  // Far, with body 5 chosen: its parts read (and swept where they turn too fast), however small it is.
  await evaluate(`${VIEWER}.select("spatial:" + ${LENS}.arms[0].run.id + ":" + ${LENS}.arms[0].scene.body.model.bindings[5].body.entity)`);
  await atRest();
  const chosen = await played();
  check(`bodies: 14. ${n} bodies far, body 5 chosen: its parts read and swept however small it is, and no other under the bound`, held(chosen, [5]) && said(chosen).swept > 0, JSON.stringify(said(chosen)));
  await evaluate(`${VIEWER}.select(null)`);
  await atRest();
  // Planted: a far body's sweep drawn from an unread phase (the lens leaves its angle unread, and the model draws its sweep
  // anyway, from no reading: as if swept to the full).
  const plant = `(() => { const scene = ${LENS}.arms[0].scene, body = scene.body, judge = Object.getPrototypeOf(body).judge, unseen = Object.getPrototypeOf(body).turnUnseen; body.judge = function (s) { const r = judge.call(this, s); this.judged = this.unseen.slice(); this.unseen.fill(0); return r; }; body.turnUnseen = function (id) { const p = this.frameParts.get(id); return p !== undefined && Boolean(this.judged?.[this.model.partBody[p]]) && !this.held[this.model.partBody[p]]; }; scene.skipSharpness = function (id) { this.sharp.set(id, 0); }; return true; })()`;
  const undo = `(() => { const scene = ${LENS}.arms[0].scene; delete scene.body.judge; delete scene.body.turnUnseen; delete scene.skipSharpness; ${LENS}.show(true); return true; })()`;
  await evaluate(plant);
  const planted = await played();
  await evaluate(undo);
  await atRest();
  const again = await played();
  check("bodies: a planted fault is caught: a far body's sweep drawn from an unread phase", !held(planted) && said(planted).swept > 0 && held(again), JSON.stringify({ failedWithTheFault: !held(planted), swept: said(planted).swept, heldAgain: held(again) }));
  // Planted: a body placed though the read of its frames does not hold it (body 3's frame not held at any time; the scene
  // made to take every frame as held, never looking at the read's `valid`).
  const unheld = `(() => { const lens = ${LENS}, scene = lens.arms[0].scene, run = lens.arms[0].run, model = scene.body.model, real = Object.getPrototypeOf(run).framesAtOnce, k = run.framesAt(0.25).ids.indexOf(model.bindings[3].body.frame); run.framesAtOnce = function (...args) { const found = real.apply(this, args); found.valid[k] = 0; return found; }; const frameOf = Object.getPrototypeOf(scene).frameOf; scene.frameOf = function (...args) { const slot = frameOf.apply(this, args); if (slot.k >= 0) slot.available = true; return slot; }; return true; })()`;
  const unheldUndo = `(() => { const lens = ${LENS}; delete lens.arms[0].run.framesAtOnce; delete lens.arms[0].scene.frameOf; lens.show(true); return true; })()`;
  await evaluate(unheld);
  const placedUnheld = await played();
  await evaluate(unheldUndo);
  await atRest();
  const placedAgain = await played();
  check("bodies: a planted fault is caught: a body placed though the scene's read of the frames it places does not hold it", !said(placedUnheld).placedRight && said(placedAgain).placedRight, JSON.stringify({ failedWithTheFault: !said(placedUnheld).placedRight, heldAgain: said(placedAgain).placedRight }));
  // Near body 9: the camera at it, as near as the rig lets it come (most bodies then off the screen); body 9 read. The rig's
  // own limit given back first.
  await camera(`{ rig.limits.maxDistance = rig.keptMost; delete rig.keptMost; const arm = lens.arms[0], m = arm.scene.body.model.bodyMatrix(9).elements, at = new (lens.root.position.constructor)(m[12], m[13], m[14]).multiplyScalar(arm.scene.zoom ?? 1).add(arm.scene.group.position); rig.setView({ target: at, distance: 0.5, azimuth: 0.4, polar: 1.1 }); }`);
  const near = await played();
  check(`bodies: 14. ${n} bodies by their models near body 9: its parts read and swept, every body placed where the read holds it, nothing swept unread`, held(near, [9]) && said(near).swept > 0, JSON.stringify(said(near)));
  for (const [view, found] of [["the opening's view", opening], ["as far as the camera goes", far], ["far, body 5 chosen", chosen], ["near body 9", near]]) console.log(`  counts, ${n} bodies by their models, ${view}, the most of 30 playing frames: ${JSON.stringify(said(found))}`);

  // The card's table of values while the run plays (spatial_card.js, readout and rowsShown): a row for each track, 1,536
  // and more at 256 bodies. Over 30 frames of play, the rows written (each a change the page sees) are rows on the screen
  // (within the card and the window, a few pixels' give at their edges), and some of those are written; paused, every row
  // is written at the playhead, those off the screen among them. Planted: no row written while it plays.
  // The table stands in the card's fold "Values at the time shown" (VIEWER_AND_PACKAGER.md, section 20.12), closed as the
  // card opens; closed, none of its rows is on the screen and none is written while it plays. Opened first by a real press
  // on its heading, as a visitor opens it (its heading brought to the column's head, clear of what is held at its foot).
  const openValues = async () => {
    const at = await evaluate(`(() => { const fold = ${VIEWER}.shadowRoot.querySelector("details.sp-fold-values"); if (!fold || fold.open) return null; const summary = fold.querySelector(":scope > summary"); summary.scrollIntoView({ block: "start" }); const r = summary.getBoundingClientRect(); return { x: r.left + Math.min(r.width / 2, 40), y: r.top + r.height / 2 }; })()`);
    if (at) for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    return until(`${VIEWER}.shadowRoot.querySelector("details.sp-fold-values")?.open === true`, 10000);
  };
  const tableRead = async () => {
    await openValues();
    // From 0.25 s, the page at rest (every row written there, paused), the table's first rows brought into the card's view.
    await evaluate(`(() => { const lens = ${LENS}, rows = ${VIEWER}.shadowRoot.querySelectorAll(".sp-values .sp-row:not(.sp-head)"); lens.player.seek(0.25, "at"); rows[0]?.scrollIntoView({ block: "start" }); return rows.length; })()`);
    await atRest();
    return evaluate(`(async () => {
      const v = ${VIEWER}, lens = ${LENS}, table = v.shadowRoot.querySelector(".sp-values"), frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
      if (!table) return null;
      const changed = new Set(), watch = new MutationObserver((records) => { for (const record of records) { const at = record.target.nodeType === 1 ? record.target : record.target.parentElement, row = at?.closest(".sp-row"); if (row && !row.classList.contains("sp-head")) changed.add(row); } });
      const onScreen = (row) => { const r = row.getBoundingClientRect(), c = v.viewCard.getBoundingClientRect(); return r.height > 0 && r.bottom > Math.max(0, c.top) - 4 && r.top < Math.min(innerHeight, c.bottom) + 4; };
      for (let k = 0; k < 3; k += 1) await frame();
      watch.observe(table, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["title"] });
      // Played up to 30 frames, and never to the run's end (where the player stops, and every row is written as paused).
      lens.player.play();
      for (let k = 0; k < 30 && lens.player.playing && lens.player.time < 0.75 * lens.player.end; k += 1) await frame();
      await new Promise((resolve) => setTimeout(resolve, 0));
      const stillPlaying = lens.player.playing, rows = [...table.querySelectorAll(".sp-row:not(.sp-head)")], played = [...changed], seen = rows.filter(onScreen);
      changed.clear();
      lens.player.pause();
      for (let k = 0; k < 3; k += 1) await frame();
      await new Promise((resolve) => setTimeout(resolve, 0));
      const paused = [...changed];
      watch.disconnect();
      return { stillPlaying, rows: rows.length, onScreen: seen.length, written: played.length, writtenOff: played.filter((row) => !onScreen(row)).length, writtenOn: played.filter(onScreen).length, pausedWritten: paused.length, pausedOff: paused.filter((row) => !onScreen(row)).length };
    })()`);
  };
  const tableHeld = (found) => Boolean(found) && found.stillPlaying && found.rows > 16 && found.writtenOff === 0 && found.writtenOn > 0 && found.pausedOff > 0;
  const table = await tableRead();
  check(`bodies: 14. the card's table of ${n} bodies' values while it plays: only rows on the screen written, some of them; paused, every row written at the playhead, those off the screen among them`, tableHeld(table), JSON.stringify(table));
  console.log(`  counts, the card's table of ${n} bodies' values, 30 playing frames: ${JSON.stringify(table)}`);
  await caught("no row of the card's table written while it plays", async () => tableHeld(await tableRead()), `(() => { const card = ${LENS}.card; card.rowsShown = () => new Set(); return true; })()`, `(() => { delete ${LENS}.card.rowsShown; return true; })()`);
}

/**
 * The rows of the machine at a turning part's foot (src/bodies/rod_bacterium.js, foot_machine.js; the round's points 1,
 * 2, 3, 5, 6 and 7), on medium-taxon (and medium-displays for the beads), each with its fault planted: the camera comes as
 * near as the model asks on a package opened by its model; the machine is drawn at the feet of a body near enough, in
 * place of the drums, every size its file's; what turns turns by the recorded angle and nothing else, what stands stands;
 * a press on what stands is the picture's own and its card names the turning part a press away, a press on what turns
 * is that part's card, each outlined as pressed; beads stand beside the machine as drawn; and the legend says it on a
 * phone in the dark, and why the drum stays where it does. Run by bodiesRows, last; `P` the packages' names it serves.
 */
export async function motorRows(t, P = BODY_ROW_PACKAGES) {
  const { page, evaluate, check, until, atRest, base, VIEWER, WIDTH, HEIGHT } = t;
  // As bodiesRows': a window whose room draws the hinted package's preset at least as large on the screen as the whole 1440
  // by 900 did (VIEWER_AND_PACKAGER.md, section 18.28), and the check's own window again.
  const roomy = (width = 2560) => page("Emulation.setDeviceMetricsOverride", { width, height: 1440, deviceScaleFactor: 1, mobile: false });
  const usual = () => page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`, MODEL_ = `${LENS}.arms[0].scene.body.model`, PROTO = `Object.getPrototypeOf(${MODEL_})`;
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`bodies: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  const press = async (at) => {
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
  };
  /** A pixel of the picture at a point of the world, drawn with only `keep` (an expression of an object) shown, or everything. */
  const pixelAt = (point, keep = null) =>
    evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, keep = ${keep ?? "null"}, hidden = [];
      if (keep) {
        const under = (o) => { for (let p = o; p; p = p.parent) if (p === keep) return true; return false; };
        stage.scene.traverse((o) => { if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible && !under(o)) (hidden.push(o), (o.visible = false)); });
      }
      stage.scene.updateMatrixWorld(true);
      const p = new (lens.root.position.constructor)(${point[0]}, ${point[1]}, ${point[2]}).project(stage.camera);
      const gl = stage.renderer.getContext(), x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight), out = new Uint8Array(4);
      stage.draw();
      stage.renderer.setRenderTarget(null);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out);
      for (const o of hidden) o.visible = true;
      stage.invalidate?.();
      return [out[0], out[1], out[2]];
    })()`);
  const differs = (a, b) => Boolean(a && b) && a.some((value, n) => Math.abs(value - b[n]) > 12);
  const T_ = { evaluate, until, atRest, VIEWER };

  // ---- 12. (point 5) A package opened drawn by its model lets the camera come as near as the model asks (last round it
  // kept the least distance of a package opened with its shapes, 1.5 of the picture: the opening's choice did not pass
  // through setBody), and the machine's level is reached at a distance the rig holds.
  await open(`opening=viewer&package=${P.taxon}&time=0.25`);
  await evaluate(`${LENS}.player.pause()`);
  const least = await evaluate(`({ least: ${LENS}.stage.rig.limits.minDistance, closest: ${LENS}.bodies.closest(), body: ${LENS}.bodies.id })`);
  check("bodies: 12. a package opened drawn by its model lets the camera come as near as the model asks, as “Drawn as” does", least.body === MODEL && least.closest !== null && least.least === least.closest, JSON.stringify(least));
  const machineRead = await until(`Boolean(${MODEL_}?.machine?.drawn)`, 30000);
  const reached = async () => {
    const view = await bringToMotor(T_, { body: 9, part: 0 });
    await until(`${MODEL_}.bodyLevel[9] === ${MOTOR_LEVEL}`, 8000);
    await atRest();
    const now = await evaluate(`({ level: ${MODEL_}.bodyLevel[9], motors: ${MODEL_}.motorsDrawn, held: ${LENS}.stage.rig.distance, least: ${LENS}.stage.rig.limits.minDistance })`);
    return { ...view, ...now, ok: Boolean(view) && now.level === MOTOR_LEVEL && now.motors > 0 && Math.abs(now.held - view.distance) < 1e-9 };
  };
  const first = await reached();
  check("bodies: 12. the machine's file read once the model is shown, and its level reached with the camera at the distance asked, which the rig holds", machineRead && first.ok, JSON.stringify(first));
  await caught("the camera held at the least distance of a package opened with its shapes (1.5 of the picture)", async () => (await reached()).ok, `(${LENS}.stage.rig.limits.minDistance = 1.5, true)`, `(${LENS}.stage.rig.limits.minDistance = ${LENS}.bodies.closest(), true)`);

  // ---- 12. (points 1 and 2) Drawn at the feet of the bodies at the machine's level, in place of their drums: one form for
  // each way its parts are drawn, an instance for each foot, a nanometre of its file a nanometre of the run (unscaled),
  // and seen on the card.
  const drawn = await evaluate(`(() => {
    const lens = ${LENS}, arm = lens.arms[0], model = arm.scene.body.model, nm = (arm.scene.scale * model.perMicron) / 1000, V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor, sizes = [];
    for (let k = 0; k < model.motorsDrawn; k += 1) for (const rows of [model.motorFeet, model.motorTurns]) sizes.push(Math.abs(new V3().setFromMatrixColumn(new M4().fromArray(rows.data, 16 * k), 1).length() / nm - 1));
    const atMotor = [...Array(model.bodies).keys()].filter((b) => model.atMotor(b)), whole = [...Array(model.bodies).keys()].filter((b) => model.bodySlot[b] >= 0);
    const feet = (list) => list.reduce((sum, b) => sum + model.firstPart[b + 1] - model.firstPart[b], 0);
    return { motors: model.motorsDrawn, atMotor: atMotor.length, feet: feet(atMotor), drums: model.drums?.count ?? 0, drumsWanted: feet(whole) - feet(atMotor), forms: model.motorMeshes.map((mesh) => mesh.count), groups: model.motor.groups.length, worst: Math.max(...sizes) };
  })()`);
  check("bodies: 12. the machine drawn at each foot of the bodies at its level, in place of their drums: one form for each way its parts are drawn, an instance for each foot, its sizes its file's, unscaled", drawn.motors > 0 && drawn.motors === drawn.feet && drawn.drums === drawn.drumsWanted && drawn.forms.length === drawn.groups && drawn.forms.every((count) => count === drawn.motors) && drawn.worst < 1e-3, JSON.stringify(drawn));
  const motorPoint = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], model = arm.scene.body.model, M4 = lens.root.matrix.constructor; lens.stage.scene.updateMatrixWorld(true); return new (lens.root.position.constructor)(0, model.motor.lo / 2, 0).applyMatrix4(new M4().fromArray(model.scratch, model.footRow(model.partOf(9, 0))).premultiply(arm.scene.group.matrixWorld)).toArray(); })()`);
  const motors = `${MODEL_}.layers.get("motors").groups[0]`;
  const motorSeen = async () => differs(await pixelAt(motorPoint, motors), await evaluate(`(() => { ${motors}.visible = false; return true; })()`).then(() => pixelAt(motorPoint, motors)).finally(() => evaluate(`(${LENS}.show(true), true)`)));
  check("bodies: 12. the machine seen on the card at body 9's rear foot", await motorSeen());
  await caught("every machine's rows made naught", motorSeen, `(() => { const model = ${MODEL_}; model.placed = function () { ${PROTO}.placed.call(this); this.motorFeet.data.fill(0); this.motorTurns.data.fill(0); this.motorFeet.upload(); this.motorTurns.upload(); }; ${LENS}.show(true); return true; })()`, `(() => { delete ${MODEL_}.placed; ${LENS}.show(true); return true; })()`);
  await t.picture("spatial-bodies-motor");

  // ---- 12. (point 1, motion) What turns is placed by the part's recorded angle and nothing else, what stands by the
  // foot: at two times, for every machine drawn, the parts that turn stand turned from those that stand about the axis by
  // the angle the reader gives for the part (run.sample of its phase), and the parts that stand stay where they were on
  // the body.
  const motionAt = (time) =>
    evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0];
      lens.seek(${time});
      await arm.run.prepare(${time});
      lens.show(true);
      const model = arm.scene.body.model, M4 = lens.root.matrix.constructor, side = lens.player.side, now = lens.timeOf(arm), out = [];
      for (let k = 0; k < model.motorsDrawn; k += 1) {
        const p = model.motorRowPart[k], part = model.turning[p], still = new M4().fromArray(model.motorFeet.data, 16 * k), turning = new M4().fromArray(model.motorTurns.data, 16 * k);
        const angle = arm.run.sample(part.phase, now, side, { entity: part.entity }).value, wanted = new M4().makeRotationY(angle).elements;
        const relative = still.clone().invert().multiply(turning).elements, inBody = model.bodyMatrix(model.partBody[p]).invert().multiply(still).elements;
        out.push({ p, turn: Math.max(...[0, 1, 2, 4, 5, 6, 8, 9, 10].map((n) => Math.abs(relative[n] - wanted[n]))), from: Math.max(...[12, 13, 14].map((n) => Math.abs(turning.elements[n] - still.elements[n]))) / (arm.scene.scale * model.perMicron / 1000), inBody: Array.from(inBody) });
      }
      return out;
    })()`);
  const motionHeld = async () => {
    const [a, b] = [await motionAt(0.25), await motionAt(0.3125)];
    const moved = a.filter((one) => b.some((other) => other.p === one.p)).map((one) => {
      const other = b.find((item) => item.p === one.p);
      // Its turn in the body's frame to a thousandth, and its place to 5 nm (the rows are held in 32 bits on the graphics card).
      return Math.max(...[0, 1, 2, 4, 5, 6, 8, 9, 10].map((n) => Math.abs(one.inBody[n] - other.inBody[n])), ...[12, 13, 14].map((n) => Math.abs(one.inBody[n] - other.inBody[n]) / 5000));
    });
    return a.length > 0 && moved.length > 0 && [...a, ...b].every((one) => one.turn < 1e-3 && one.from < 2) && Math.max(...moved) < 1e-3;
  };
  check("bodies: 12. what turns turns by the part's recorded angle and nothing else, and what stands stays where it was on the body, for every machine drawn at two times", await motionHeld());
  await caught("a part that stands turned by the recorded angle", motionHeld, `(() => { const model = ${MODEL_}; model.footRow = model.turnRow; ${LENS}.show(true); return true; })()`, `(() => { delete ${MODEL_}.footRow; ${LENS}.show(true); return true; })()`);
  await caught("the parts that turn turned by more than the recorded angle", motionHeld, `(() => { const model = ${MODEL_}, M4 = ${LENS}.root.matrix.constructor, twist = new M4().makeRotationY(0.4), m = new M4(); model.turnRow = function (p) { const o = ${PROTO}.turnRow.call(this, p); m.fromArray(this.scratch, o).multiply(twist).toArray(this.scratch, o); return o; }; ${LENS}.show(true); return true; })()`, `(() => { delete ${MODEL_}.turnRow; ${LENS}.show(true); return true; })()`);
  await evaluate(`(${LENS}.seek(0.25), true)`);
  await atRest();

  // ---- 12. (point 3 and the press of point 6) Paused, a press on a part of the machine that stands chooses the picture's
  // own, whose card names it as the picture's own, says that no port binds it, and gives the turning part it stands at a
  // press away; a press on a part that turns chooses that turning part, whose card it opens; each outlined as pressed.
  await evaluate(`${LENS}.player.pause()`);
  const at = await motorPress(T_, { body: 9, part: 0 });
  check("bodies: 12. on the screen, a place of a part of the machine that stands and one of a part that turns, each found by the page's own press", Boolean(at?.still && at?.turning), JSON.stringify(at));
  const partLabel = await evaluate(`${LENS}.arms[0].run.entities.get(${JSON.stringify(at?.entity ?? "")})?.label ?? null`);
  const stillPressed = async (place = at?.still) => {
    if (!place) return false;
    await evaluate(`${VIEWER}.select(null)`);
    await press(place);
    const said = await evaluate(`(() => { const panel = ${ROOT_}.querySelector("cells-panel"); return { lens: ${LENS}?.id ?? null, selected: ${VIEWER}.state.selected, text: panel?.textContent ?? "", door: [...(panel?.querySelectorAll("button") ?? [])].some((button) => button.textContent.includes(${JSON.stringify(partLabel ?? "")})), outline: ${LENS}?.outline?.state?.() ?? null }; })()`);
    return said.lens === "spatial" && said.selected === place.id && said.text.includes("The picture's own") && said.text.includes("No port of the run binds them") && said.door && Boolean(said.outline?.shown.some((hull) => hull.own === "motor" && hull.drawn));
  };
  check("bodies: 12. a press on a part of the machine that stands is the picture's own: its card says so, names no part of the run as what was pressed, and gives the turning part it stands at a press away; outlined as pressed", await stillPressed(), JSON.stringify(at?.still));
  // The door: the turning part's own card, a press away.
  const door = await evaluate(`(() => { const button = [...(${ROOT_}.querySelector("cells-panel")?.querySelectorAll("button") ?? [])].find((one) => one.textContent.includes(${JSON.stringify(partLabel ?? "")})); button?.click(); return Boolean(button); })()`);
  await atRest();
  check("bodies: 12. from the card of what stands, the turning part's own card, a press away", door && (await evaluate(`${VIEWER}.state.selected`)) === at?.turning?.id);
  const turningPressed = async () => {
    if (!at?.turning) return false;
    await evaluate(`${VIEWER}.select(null)`);
    await press(at.turning);
    const said = await evaluate(`({ selected: ${VIEWER}.state.selected, outline: ${LENS}.outline.state() })`);
    return said.selected === at.turning.id && said.outline.shown.some((hull) => hull.own === "rotor" && hull.drawn) && said.outline.shown.some((hull) => hull.own === "thread" && hull.drawn);
  };
  check("bodies: 12. a press on a part of the machine that turns chooses its turning part, whose card it opens, outlined with the machine's parts that turn with it and its thread as drawn there", await turningPressed(), JSON.stringify(at?.turning));
  await caught("a part of the machine that stands answering with its body's card", stillPressed, `(() => { const model = ${MODEL_}; model.ownWas = model.own; model.own = (what, entity) => what === "motor" ? "spatial:" + ${LENS}.arms[0].run.id + ":" + model.bindings[9].body.entity : model.ownWas(what, entity); return true; })()`, `(() => { const model = ${MODEL_}; model.own = model.ownWas; return true; })()`);
  await caught("a part of the machine that turns answering with its body's card", turningPressed, `(() => { const model = ${MODEL_}; model.pickWas = model.pick; model.pick = (entity) => model.pickWas(entity === ${JSON.stringify(at?.entity ?? "")} ? model.bindings[9].body.entity : entity); return true; })()`, `(() => { const model = ${MODEL_}; model.pick = model.pickWas; return true; })()`);
  await caught("the model saying it draws no such part (no hull for what turns or what stands)", async () => (await stillPressed()) && (await turningPressed()), `(() => { const lens = ${LENS}; lens.arms[0].scene.body.model.ownHull = () => null; lens.outline.key = null; lens.outlined(); return true; })()`, `(() => { const lens = ${LENS}; delete lens.arms[0].scene.body.model.ownHull; lens.outline.key = null; lens.outlined(); return true; })()`);
  await t.picture("spatial-bodies-motor-pressed");
  await evaluate(`${VIEWER}.select(null)`);
  // Planted last of these: a part that stands answering with an id of the Machines side, which the page then opens there
  // (its view owns such ids), as if it were the run's. Caught; the package opened again, and its press found again, holds.
  await evaluate(`(() => { const model = ${MODEL_}; model.own = (what, entity) => (what === "motor" ? "machine:" + model.motor.data.id + ":" + model.motor.parts.find((part) => !part.turns).id : "spatial-model:" + ${LENS}.arms[0].run.id + ":" + what + ":" + entity); return true; })()`);
  const machinesSide = !(await stillPressed().catch(() => false));
  // Opened again hinted, as before the four additions to an opening (the hint's camera frames the press on body 9's rings
  // for the sweep's row that follows), with what the hint's four now add let go as a visitor would: its level drawn as the
  // slice it was drawn as before (the address's `field`), no exchange, no trails, no part chosen (section 18.19).
  // With the threads rigid, the way back (section 19.7): the sweep's row holds the view's own swept form about the part's
  // axis, which a thread in its forms leaves for the room about its own centreline (rows 15 to 17).
  // Where the room draws the hint's preset at least as large on the screen as the whole window did (section 18.28; as rows
  // 9 and 9b): the sweep's row reads the machines' rows against the tubes' rows in order, which holds where every body whose
  // thread is a tube is drawn at the machine's level, as it was at the whole window's size.
  await roomy();
  await open(`package=${P.taxon}&time=0.25&field=level&body=${RIGID}`);
  await evaluate(`(() => { const lens = ${LENS}; lens.setExchange(null); lens.setTrails(null); ${VIEWER}.select(null); return true; })()`);
  await atRest();
  await evaluate(`${LENS}.player.pause()`);
  const again = await motorPress(T_, { body: 9, part: 0 });
  const heldAgain = Boolean(again?.still) && (await stillPressed(again.still));
  check("bodies: a planted fault is caught: a part of the machine that stands answering with a card of the Machines side", machinesSide && heldAgain, JSON.stringify({ failedWithTheFault: machinesSide, heldAgain }));
  await evaluate(`${VIEWER}.select(null)`);

  // ---- 12. (point 4 of the last round) While a part turns too fast to be followed, what its thread sweeps begins where
  // its thread begins: at a foot where the machine is drawn, where the machine's turning line ends (its tube's row), so
  // that it never stands over the machine's rings. Each part's frame held at the sharpness 0 (its thread wholly what it
  // sweeps), the camera at body 9's rear foot as above: every sweep at a machine where its thread begins, and a press by
  // the page's own pick on each ring that stands outside the cell membrane (its span above the machine's zero), on its
  // face towards the camera, is the picture's own (the machine), never the turning part. Planted: the sweep begun at the
  // mount, over the rings.
  await evaluate(`(() => { const lens = ${LENS}; lens.sharpen = function (arm) { for (const [id, found] of arm.run.frames) if (found.frame.phase_attachment) arm.scene.setSharpness(id, 0); }; lens.show(true); return true; })()`);
  await atRest();
  const sweptRead = () =>
    evaluate(`(() => {
      const lens = ${LENS}, v = ${VIEWER}, arm = lens.arms[0], scene = arm.scene, body = scene.body, model = body.model, runId = arm.run.id, V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor;
      lens.stage.scene.updateMatrixWorld(true);
      const nm = (model.perMicron / 1000) * scene.scale;
      let worst = 0, atMachine = 0;
      for (let k = 0; k < model.motorsDrawn; k += 1) {
        const swept = body.swept[model.motorRowPart[k]];
        if (!swept?.mesh.visible) continue;
        atMachine += 1;
        worst = Math.max(worst, swept.mesh.position.distanceTo(new V3().fromArray(model.tubeRows.data, 16 * k + 12)) / nm);
      }
      const p = model.partOf(9, 0), entity = model.turning[p].entity, frame = new M4().fromArray(model.scratch, model.footRow(p)).premultiply(arm.scene.group.matrixWorld);
      const eye = lens.stage.camera.position.clone().applyMatrix4(frame.clone().invert()), way = new V3(eye.x, 0, eye.z).normalize(), presses = [];
      for (const part of model.motor.parts) {
        const span = model.motor.spans.get(part.id);
        if (part.turns || !span || span.lo < 0) continue;
        const at = v.stage.project(new V3(way.x * span.radius * 0.97, span.mid, way.z * span.radius * 0.97).applyMatrix4(frame), new V3());
        const hit = v.shadowRoot.elementFromPoint(at.x, at.y) === v.canvas ? v.stage.pick(at.x, at.y, lens.pickRoots) : null;
        presses.push({ label: part.label, id: hit?.id ?? null, own: hit?.id === "spatial-model:" + runId + ":motor:" + entity && model.motorMet.found && !model.motorMet.turns });
      }
      return { motors: model.motorsDrawn, atMachine, worst, presses };
    })()`);
  const sweptHeld = (found) => found.motors > 0 && found.atMachine === found.motors && found.worst < 1e-2 && found.presses.length > 0 && found.presses.every((one) => one.own);
  const swept = await sweptRead();
  check("bodies: 12. while a part turns too fast to be followed, what its thread sweeps begins where its thread begins, above the machine at its foot; a press on each ring that stands outside the cell membrane is the picture's own, never the turning part", sweptHeld(swept), JSON.stringify(swept));
  await t.picture("spatial-bodies-motor-sweep");
  await caught("what a part sweeps begun at the mount, over the machine's rings", async () => sweptHeld(await sweptRead()), `(() => { ${MODEL_}.sweptFrom = () => 0; ${LENS}.show(true); return true; })()`, `(() => { delete ${MODEL_}.sweptFrom; ${LENS}.show(true); return true; })()`);
  await evaluate(`(() => { delete ${LENS}.sharpen; ${LENS}.show(true); return true; })()`);
  await atRest();
  await usual();

  // ---- 12. (point 7) Beads stand on the machine as drawn: medium-displays' rate of each motor, at body 9's rear foot near
  // enough for its machine, on a path along the machine's axis over its drawn span, beside it, each a tenth of that span
  // across (the model's own sizes of the machine, read from the model), and seen on the card.
  await open(`package=${P.displays}&time=1`);
  await evaluate(`${LENS}.player.pause()`);
  await evaluate(`${LENS}.setColour("motor-rate")`);
  await atRest();
  await until(`Boolean(${MODEL_}?.machine?.drawn)`, 30000);
  await bringToMotor(T_, { body: 9, part: 0, pixels: 200 });
  await until(`${MODEL_}.bodyLevel[9] === ${MOTOR_LEVEL}`, 20000);
  await atRest();
  const beadsRead = () =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[0], model = arm.scene.body.model, M4 = lens.root.matrix.constructor, V3 = lens.root.position.constructor, { lo, hi, widest } = model.motor, r = (hi - lo) / 20, out = [];
      let k = 0, first = null;
      for (let p = 0; p < model.count; k += Math.abs(model.beadCount[p]), p += 1) {
        if (!model.beadCount[p] || !model.atMotor(model.partBody[p])) continue;
        const frame = new M4().fromArray(model.scratch, model.footRow(p)).invert();
        for (let n = 0; n < Math.abs(model.beadCount[p]); n += 1) {
          const bead = new M4().fromArray(model.beads.instanceMatrix.array, 16 * (k + n)), local = bead.clone().premultiply(frame), place = new V3().setFromMatrixPosition(local), size = new V3().setFromMatrixScale(local);
          out.push(Math.max(Math.abs(place.x - (widest / 2 + r)), Math.abs(place.z), Math.max(0, lo - place.y, place.y - hi), Math.abs(size.x - r)));
          if (p === model.partOf(9, 0) && !first) first = new V3().setFromMatrixPosition(bead).applyMatrix4(model.beads.matrixWorld).toArray();
        }
      }
      return { beads: out.length, worst: out.length ? Math.max(...out) : null, first };
    })()`);
  const beadsAt = await beadsRead();
  const beadsOf = `${MODEL_}.beads`;
  const beadSeen = async () => Boolean(beadsAt.first) && differs(await pixelAt(beadsAt.first, beadsOf), await evaluate(`(() => { ${beadsOf}.visible = false; return true; })()`).then(() => pixelAt(beadsAt.first, beadsOf)).finally(() => evaluate(`(${LENS}.show(true), true)`)));
  check("bodies: 12. beads at a machine drawn stand beside it along its axis over its drawn span, each a tenth of that span across, and are seen on the card", beadsAt.beads > 0 && beadsAt.worst < 1e-3 && (await beadSeen()), JSON.stringify(beadsAt));
  await caught("the beads at a machine drawn on the drum's path, the rod's width", async () => {
    const now = await beadsRead();
    return now.beads > 0 && now.worst < 1e-3;
  }, `(() => { const model = ${MODEL_}; model.placeBeads = function () { const kept = this.motor; this.motor = null; ${PROTO}.placeBeads.call(this); this.motor = kept; }; ${LENS}.show(true); return true; })()`, `(() => { delete ${MODEL_}.placeBeads; ${LENS}.show(true); return true; })()`);
  await t.picture("spatial-bodies-motor-beads");

  // ---- 12. The legend, on a phone in the dark: with the machine drawn, that its sizes are its file's and none the run's,
  // what turns and what stands, and how far its rings stand from the drawn shells; with the model chosen for runs that
  // name no organism (bodies-in-medium), why the drum stays. Each inside the window.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  // The legend opened (on a phone it is folded under its toggle), and its words that scroll with the keys, where the
  // machine's are, brought into view: read from what is shown, inside the window.
  const legendSays = async () => {
    await evaluate(`(() => { const toggle = ${ROOT_}.querySelector("cells-legend")?.querySelector(".legend-toggle"); if (toggle?.getAttribute("aria-expanded") === "false") toggle.click(); return true; })()`);
    await atRest();
    return evaluate(`(() => { const legend = ${ROOT_}.querySelector("cells-legend"), rest = [...(legend?.querySelectorAll(".legend-note-rest, .legend-key-note") ?? [])].find((one) => one.textContent.includes("At each thread's foot")); rest?.scrollIntoView({ block: "nearest" }); const box = rest?.getBoundingClientRect(); return { text: rest?.textContent ?? "", inside: Boolean(box) && box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top < innerHeight && box.bottom > 0, wide: document.documentElement.scrollWidth <= innerWidth, dark: matchMedia("(prefers-color-scheme: dark)").matches, machine: ${MODEL_}?.machine ?? null, against: (${MODEL_}?.envelopeAgainst?.() ?? []).map((one) => one.part + " " + Number(Math.abs(one.apart).toPrecision(3)).toLocaleString("en-US") + " nm " + (one.apart >= 0 ? "outside" : "inside") + " the drawn " + one.shell) }; })()`);
  };
  await open(`opening=viewer&package=${P.taxon}&time=0.25`);
  await until(`Boolean(${MODEL_}?.machine?.drawn)`, 30000);
  await atRest();
  const drawnWords = await legendSays();
  check("bodies: 12. on a phone in the dark theme: the legend says, inside the window, that the machine at each foot is drawn from its own file, every size that file's and none the run's, what turns with the thread and what stands, and how far its rings stand from the drawn shells", drawnWords.machine?.drawn && drawnWords.text.includes("Every size is that file's, none the run's") && drawnWords.text.includes("turn with the thread by the part's recorded angle, and the rest stand still") && drawnWords.against.length > 0 && drawnWords.against.every((words) => drawnWords.text.includes(words)) && drawnWords.inside && drawnWords.wide && drawnWords.dark, JSON.stringify({ ...drawnWords, text: drawnWords.text.slice(0, 200) }));
  await t.picture("spatial-bodies-motor-phone-legend");
  await open(`opening=viewer&package=${P.medium}&body=${MODEL}&time=0.25`);
  const drumWords = await legendSays();
  check("bodies: 12. on a phone in the dark theme: with the model chosen for runs that name no organism, the legend says, inside the window, why the drum stays", drumWords.machine && !drumWords.machine.drawn && drumWords.text.includes(`At each thread's foot the machine is drawn as a plain drum: ${drumWords.machine.why}.`) && drumWords.inside && drumWords.wide, JSON.stringify({ machine: drumWords.machine, inside: drumWords.inside, wide: drumWords.wide }));
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
}
