// The browser check's rows of flagella that stop, start and reverse as the run's motors do (docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 19), run with the bodies' rows (tools/lib/spatial_bodies_rows.mjs) on the card: one rod
// (rod-motors), 32 bodies (medium-motors) and, where the check serves a package of them, 256 bodies (the fixture's own
// reversals). What each thread must be is worked out here from the variants' own rules (rodMotor, mediumMotor: written by
// hand in tools/lib/spatial_body_packages.mjs) and the species' file's times as the page holds them, never from the page's
// answer; each turn from the page's reader's own sample of the part's angle. Every "never draw" row has a fault planted in
// the page, which it must catch, and then hold again with the fault taken away.

import { mediumMotor, rodMotor } from "./spatial_body_packages.mjs";

export const FORMS_ROW_PACKAGES = Object.freeze({ rod: "rod-motors", medium: "medium-motors", many: null });
const MODEL = "rod-bacterium.ecoli";
const DT = 1 / 128;

/** The rule's judge of the threads' states read from the page ({ senses: [...], forms: [[...]], joins: [...], ends: [...], swim, reversed: [...], leave, dwell, join }): the faults, or []. */
function wrongOf(read, rule, partsOf, changeOf, onlyDrawn = false) {
  const wrong = [], { swim, reversed, leave, dwell, join } = read, last = reversed.at(-1);
  for (const [p, [b, k]] of partsOf.entries()) {
    if (onlyDrawn && !read.drawn[p]) continue;
    const sense = rule(b, k, read.time), since = read.time - changeOf(b, k, read.time), forms = new Set(read.forms[p]), weight = read.joins[p] * Math.abs(read.ends[b]);
    if (read.senses[p] !== sense) wrong.push(`${b}.${k}: sense ${read.senses[p]} for ${sense}`);
    if (sense === -1 && since > leave + 1e-6 && (forms.has(swim) || weight > 1e-6)) wrong.push(`${b}.${k}: reversed ${since.toFixed(3)} s, yet ${[...forms]} weight ${weight.toFixed(2)}`);
    if (sense === -1 && since > leave + dwell + leave + 1e-6 && !(forms.size === 1 && forms.has(last))) wrong.push(`${b}.${k}: not in the last reversed form after the passage`);
    if (sense === 1 && since > join + 1e-6 && (reversed.some((form) => forms.has(form)) || read.joins[p] < 1 - 1e-6)) wrong.push(`${b}.${k}: forwards ${since.toFixed(3)} s, yet ${[...forms]} join ${read.joins[p]}`);
  }
  return wrong;
}

export async function formsRows(t, named = FORMS_ROW_PACKAGES, sizes = [32]) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER } = t;
  const P = { ...FORMS_ROW_PACKAGES, ...named }, LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`, MODEL_ = `${LENS}.arms[0].scene.body.model`;
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&opening=viewer&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await until(`(() => { const s = ${LENS}.arms[0]?.scene?.body; return !s || !s.model.threadForm || ["read", "failed"].includes(s.motors?.state); })()`, 60000);
    await atRest();
  };
  const at = async (time, side = "at") => {
    await evaluate(`(async () => { const lens = ${LENS}; lens.player.pause(); await lens.arms[0].run.prepare(${time}, { side: "${side}" }); lens.seek(${time}, "${side}"); lens.show(true); return true; })()`);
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
  /** What the page's model holds of its threads at the time shown: each part's sense, forms and place in the bundle, each body's end, and the file's times as the page holds them. */
  const states = () =>
    evaluate(`(() => {
      const lens = ${LENS}, model = ${MODEL_}, f = model.filament;
      const scene = lens.arms[0].scene.body;
      return { time: lens.player.time, live: model.formsLive, drawn: Array.from(model.partShown, (shown, p) => shown === 1 && model.bodyShown[model.partBody[p]] === 1), unseen: Array.from(scene.unseen, (one, b) => one === 1 && scene.held[b] === 0), senses: model.formStates.map((s) => s.sense), forms: model.formStates.map((s) => [...s.forms]), joins: model.formStates.map((s) => s.join), ends: [...model.bodyEnd], swim: f.swims.form, reversed: [...f.reversed.forms], leave: f.changes.leave, dwell: f.changes.dwell, join: f.changes.join };
    })()`);
  /** A point of thread p's helix as it is drawn now, `s` along it, on the screen and in the arm's group: { x, y, point }. */
  const helixOnScreen = (p, s) =>
    evaluate(`(() => {
      const lens = ${LENS}, v = ${VIEWER}, arm = lens.arms[0], model = ${MODEL_}, V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor;
      lens.stage.scene.updateMatrixWorld(true);
      const row = new Float64Array(16), b = model.partBody[${p}];
      for (let c = 0; c < 4; c += 1) for (let r = 0; r < 4; r += 1) { let sum = 0; for (let k = 0; k < 4; k += 1) sum += model.bodyMatrices[16 * b + 4 * k + r] * model.footLocal[16 * ${p} + 4 * c + k]; row[4 * c + r] = sum; }
      const local = model.threadForm.pointAt(${p}, ${s}, new V3()).applyMatrix4(new M4().fromArray(row)), world = local.clone().applyMatrix4(arm.scene.group.matrixWorld), screen = world.clone();
      v.stage.project(screen, screen);
      return { x: screen.x, y: screen.y, z: screen.z, point: local.toArray() };
    })()`);
  /** The pixel at a point of the arm's group, drawn with only `keep` shown (or the model hidden: `bare`). */
  const pixelAt = (point, keep) =>
    evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, keep = ${keep}, hidden = [];
      const under = (o) => { for (let p = o; p; p = p.parent) if (p === keep) return true; return false; };
      stage.scene.traverse((o) => { if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible && !under(o)) (hidden.push(o), (o.visible = false)); });
      stage.scene.updateMatrixWorld(true);
      const p = new (lens.root.position.constructor)(${point[0]}, ${point[1]}, ${point[2]}).applyMatrix4(lens.arms[0].scene.group.matrixWorld).project(stage.camera);
      const gl = stage.renderer.getContext(), x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight), out = new Uint8Array(4 * 25);
      stage.draw();
      stage.renderer.setRenderTarget(null);
      // The 5 by 5 pixels about the point, each with its alpha (the canvas is clear where nothing is drawn): a thread a few
      // pixels wide is met where its helix passes.
      gl.readPixels(x - 2, y - 2, 5, 5, gl.RGBA, gl.UNSIGNED_BYTE, out);
      for (const o of hidden) o.visible = true;
      stage.invalidate?.();
      return Array.from(out);
    })()`);
  /** Whether any of the pixels about a point differs from the same pixel drawn bare (every channel and alpha). */
  const differs = (a, b) => Boolean(a && b) && a.some((value, n) => Math.abs(value - b[n]) > 12);
  /** Bring the camera to body b's middle, `distance` picture units off, from its side (its own +z, turned with it). */
  const near = async (b, distance, lift = 0.5) => {
    await evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[0], model = ${MODEL_}, V3 = lens.root.position.constructor;
      lens.setFollow?.(null);
      lens.stage.scene.updateMatrixWorld(true);
      const m = model.bodyMatrix(${b}), middle = new V3().setFromMatrixPosition(m).applyMatrix4(arm.scene.group.matrixWorld), behind = new V3(-1, 0, 0).transformDirection(m).applyMatrix4(new (lens.root.matrix.constructor)().extractRotation(arm.scene.group.matrixWorld)).normalize();
      lens.stage.rig.setView({ target: middle.addScaledVector(behind, ${distance} * 0.35), distance: ${distance}, azimuth: 0.0, polar: Math.PI / 2 - ${lift} });
      lens.stage.invalidate();
      return true;
    })()`);
    await atRest();
  };

  if (sizes.includes(32)) {
    // ---- 15. One rod whose motors stop, reverse and start again (rod-motors), opened drawn by its model (its entry names
    // the organism of the viewer's own file): its threads in their forms once its motors' turning is read.
    await open(`package=${P.rod}&time=0.47`);
    const opened = await evaluate(`({ body: ${LENS}.bodies.id, live: ${MODEL_}.formsLive, threads: ${ROOT_}.querySelector('select[aria-label="Threads"]')?.value ?? null, address: ${LENS}.address().body, legend: JSON.stringify(${LENS}.chrome().legend) })`);
    check("bodies: 15. a rod whose motors stop, reverse and start again opens drawn by its model with its threads in their forms once its motors' turning is read, “Threads” on the card says so, and the legend says the forms, the hook and the bundle are the picture's own and the motor's turning the run's", opened.body === MODEL && opened.live && opened.threads === "forms" && opened.address === MODEL && opened.legend.includes("Each thread's form, hook, bundle, blur: the picture's own.") && opened.legend.includes("each thread is turned by its part's angle, by the amount recorded and no more"), JSON.stringify({ ...opened, legend: opened.legend.length }));
    // Opened paused, with nothing played or sought since: once the motors' turning is read the picture is placed again, and
    // every thread drawn has its state worked out at the time shown (none left as it stood before the turning was read).
    // Planted: the view told only to draw again when the turning is read, the states set back as they stand before it.
    const unworked = () => evaluate(`(() => { const m = ${MODEL_}, out = []; for (let p = 0; p < m.count; p += 1) if (m.partShown[p] && m.bodyShown[m.partBody[p]] && m.formStates[p].sense === null) out.push(p); return out; })()`);
    const workedOut = async () => (await unworked()).length === 0;
    check("bodies: 15. opened paused, once its motors' turning is read the picture is placed again: every thread drawn has its sense, form and place in the bundle worked out at the time shown, with nothing played or sought", await workedOut(), JSON.stringify(await unworked()));
    const readAgain = (changed) => `(async () => { const lens = ${LENS}, scene = lens.arms[0].scene.body; ${changed} scene.motors = null; for (const s of scene.model.formStates) Object.assign(s, { sense: null, swimming: false, forms: [0, 0, 0], fronts: [0, 0], join: 0, changing: false, toward: -1, done: 1 }); await scene.readMotors(); return true; })()`;
    await caught(
      "the view told only to draw again once the motors' turning is read",
      workedOut,
      readAgain("scene.keptChanged = scene.changed; scene.changed = () => lens.stage.invalidate();"),
      readAgain("scene.changed = scene.keptChanged; delete scene.keptChanged;")
    );
    // Opened with a thread chosen (its card open) before its motor's turning is read: once it is, the thread is outlined by
    // its own form alone, never by the view's swept form about its part's axis, which it has left (the outline found
    // again); thinner on the screen than the outline's band, it is lit in the outline's ink itself and marked by its own
    // form pushed out a pixel each side, in the ink, and nothing else of it is outlined (VIEWER_AND_PACKAGER.md, section
    // 19.12). Planted: the outline found before the turning is read, kept once it is.
    const chosenId = await evaluate(`"spatial:" + ${LENS}.arms[0].run.id + ":" + ${MODEL_}.turning[1].entity`);
    await open(`package=${P.rod}&time=0.47&select=${encodeURIComponent(chosenId)}`);
    // What the outline draws: its hulls shown and drawn (a hull it keeps for the machine at the foot is not drawn while the
    // body is not near enough for the machine to be drawn).
    const outlinedNow = () => evaluate(`(() => { const lens = ${LENS}, model = ${MODEL_}, ink = lens.outline.uniforms.uInk.value, tint = [0, 1, 2].map((n) => model.tints.array[3 + n]); return JSON.stringify({ shown: lens.outline.state().shown, across: model.threadPixels(model.turning[1].entity), lit: Math.abs(tint[0] - ink.r) < 1e-4 && Math.abs(tint[1] - ink.g) < 1e-4 && Math.abs(tint[2] - ink.b) < 1e-4 }); })()`);
    const ownOnly = async () => {
      const found = JSON.parse(await outlinedNow()), drawn = JSON.stringify(found.shown.filter((hull) => hull.drawn));
      return found.across !== null && (found.across < 5 ? found.lit && drawn === JSON.stringify([{ own: "thread", drawn: true, lit: true }]) : !found.lit && drawn === JSON.stringify([{ own: "thread", drawn: true }]));
    };
    check("bodies: 15. opened with a thread chosen before its motor's turning is read: once it is, the thread is outlined by its own form alone, or lit in the outline's ink and marked by its own form where it is thinner on the screen than the band, never by the swept form about its part's axis that it has left", await ownOnly(), await outlinedNow());
    const outlineAgain = (changed) => `(async () => { const lens = ${LENS}, scene = lens.arms[0].scene.body, model = scene.model; ${changed} model.formsLive = false; for (const swept of scene.swept) if (swept) swept.mesh.userData.unpickable = false; lens.outline.again(); lens.outlined(); scene.motors = null; await scene.readMotors(); return true; })()`;
    await caught(
      "the outline found before the motors' turning is read, kept once it is",
      ownOnly,
      outlineAgain("scene.keptChanged = scene.changed; scene.changed = () => { lens.show(true); lens.stage.invalidate(); };"),
      outlineAgain("scene.changed = scene.keptChanged; delete scene.keptChanged;")
    );
    await open(`package=${P.rod}&time=0.47`);
    // At times past each recorded change, by the variant's rule (rodMotor): each part's sense, its forms and its weight in
    // the bundle. The rod moves along its +x and stands while it turns; its parts lean back: its bundle at its -x end.
    const rodParts = [0, 1, 2, 3, 4].map((k) => [0, k]), rodRule = (b, k, time) => rodMotor(k, Math.floor(time / DT + 1e-9));
    const rodChange = (b, k, time) => {
      let n = Math.floor(time / DT + 1e-9);
      while (n > 0 && rodMotor(k, n - 1) === rodMotor(k, Math.floor(time / DT + 1e-9))) n -= 1;
      return n * DT;
    };
    const rodTimes = [0.2, 0.3, 0.47, 0.6, 0.73, 0.8, 0.9, 1.05, 1.3, 1.62, 1.8];
    // The file's times as the page holds them before any fault is planted: the judge's, kept (a fault planted in the
    // page's own times must not move the judge with it).
    const fileTimes = await evaluate(`(() => { const c = ${MODEL_}.filament.changes; return { leave: c.leave, dwell: c.dwell, join: c.join }; })()`);
    const rodRead = async () => {
      const wrong = [];
      for (const time of rodTimes) {
        await at(time + DT / 2);
        const read = { ...(await states()), ...fileTimes };
        wrong.push(...wrongOf(read, rodRule, rodParts, rodChange).map((line) => `${time}: ${line}`));
        if (read.ends[0] !== -1) wrong.push(`${time}: the bundle's end ${read.ends[0]}`);
      }
      return wrong;
    };
    const rodWrong = await rodRead();
    check("bodies: 15. at eleven times, each thread's sense read from its recorded angle and its form and place in the bundle by the rule for its motor (the variant's): past the leaving time a reversed thread out of the bundle and in no swimming form, past the passage in the last reversed form, past the joining time a forwards thread in the swimming form and in the bundle; the bundle behind the rod as it moves and as its parts lean", rodWrong.length === 0, rodWrong.slice(0, 4).join("; "));
    await caught("the leaving time doubled in the drawing", async () => (await rodRead()).length === 0, `(() => { const f = ${MODEL_}.filament; f.changes.keptLeave = f.changes.leave; f.changes.leave *= 2; return true; })()`, `(() => { const f = ${MODEL_}.filament; f.changes.leave = f.changes.keptLeave; return true; })()`);
    // Each thread turned by its own part's recorded angle: the turn drawn (its row of the forms' state) is the angle the page's
    // reader samples for the part, within a turn.
    const turnsRead = () =>
      evaluate(`(() => {
        const lens = ${LENS}, model = ${MODEL_}, run = lens.arms[0].run, out = [];
        for (let p = 0; p < model.count; p += 1) {
          const angle = model.wayOf(p) * run.sample(model.turning[p].phase, lens.player.time, lens.player.side).value, drawn = model.threadForm.stateData[16 * p];
          out.push(Math.abs(Math.atan2(Math.sin(drawn - angle), Math.cos(drawn - angle))));
        }
        return out;
      })()`);
    await at(0.9 + DT / 2);
    const turns = await turnsRead();
    check("bodies: 15. each thread is turned by its own part's recorded angle and by nothing else: the turn drawn is the angle the page's reader samples for the part, within a turn", turns.every((off) => off < 1e-5), JSON.stringify(turns));
    await caught("a thread turned by another part's angle", async () => (await turnsRead()).every((off) => off < 1e-5), `(() => { const model = ${MODEL_}; model.placed = function () { Object.getPrototypeOf(model).placed.call(this); this.threadForm.stateData[16] = this.threadForm.stateData[32]; }; ${LENS}.show(true); return true; })()`, `(() => { delete ${MODEL_}.placed; ${LENS}.show(true); return true; })()`);
    // Drawn where its helix is: at 0.47 s every motor turns forwards and every thread is in the bundle; a point of part 1's
    // helix 6,000 nm along it, with the threads alone shown, is the thread's colour, and not where its part's own axis runs.
    await at(0.47);
    await near(0, 4.5);
    const helix = await helixOnScreen(1, 6000), keep = `(${MODEL_}.formTubes?.visible ? ${MODEL_}.formTubes : ${MODEL_}.formLines)`;
    const bare = await evaluate(`(${MODEL_}.root.visible = false, true)`).then(() => pixelAt(helix.point, "null"));
    await evaluate(`(${MODEL_}.root.visible = true, ${LENS}.show(true), true)`);
    const threadHere = async () => differs(await pixelAt(helix.point, keep), bare);
    check("bodies: 15. a thread in the bundle is drawn where its helix is: with the threads alone shown, the pixel at a point of its helix 6,000 nm along it is the thread's", await threadHere(), JSON.stringify({ helix, bare, now: await pixelAt(helix.point, keep) }));
    await caught("every thread drawn out of the bundle while its motor turns forwards", threadHere, `(() => { const model = ${MODEL_}, write = model.threadForm.write; model.threadForm.keptWrite = write; model.threadForm.write = function (p, turn, weight, ...rest) { return write.call(this, p, turn, 0, ...rest); }; ${LENS}.show(true); return true; })()`, `(() => { const form = ${MODEL_}.threadForm; form.write = form.keptWrite; ${LENS}.show(true); return true; })()`);
    await picture("spatial-forms-rod-bundle");
    // A real press on that point of the thread chooses its own turning part; its card says its motor's turning as the run's
    // (read from its angle) and its thread's form as the picture's own.
    const pressAt = async (where) => {
      await evaluate(`${VIEWER}.select(null)`);
      for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: where.x, y: where.y, button: "left", buttons: 1, clickCount: 1, ...extra });
      await atRest();
      return evaluate(`(() => { const root = ${ROOT_}; return { selected: ${VIEWER}.state?.selected ?? ${LENS}.selected ?? null, lines: [...root.querySelectorAll(".sp-turning dt")].map((dt) => dt.textContent + " = " + dt.nextElementSibling?.textContent) }; })()`);
    };
    const pressed = await pressAt(helix), partId = await evaluate(`"spatial:" + ${LENS}.arms[0].run.id + ":" + ${MODEL_}.turning[1].entity`);
    const motorLine = pressed.lines.find((line) => line.startsWith("Its motor, read from its recorded angle: the run's")), threadLine = pressed.lines.find((line) => line.startsWith("Its thread: the picture's own"));
    check("bodies: 15. a real press on a thread in the bundle chooses its own turning part, and its card says its motor's turning, read from its angle, as the run's and its thread's form as the picture's own", pressed.selected === partId && Boolean(motorLine?.includes("Turning counter-clockwise seen from its thread's far end: the way its species swims")) && Boolean(threadLine?.includes("in the bundle")), JSON.stringify(pressed));
    await caught("a press on a thread in the bundle met by the room about its part's axis", async () => (await pressAt(helix)).selected === partId, `(() => { const model = ${MODEL_}; model.keptRaycast = model.formsRaycast; model.formsRaycast = function (object, caster, out) { return Object.getPrototypeOf(object).raycast.call(object, caster, out); }; return true; })()`, `(() => { const model = ${MODEL_}; model.formsRaycast = model.keptRaycast; return true; })()`);
    await evaluate(`${VIEWER}.select(null)`);
    // The forms at the times that matter, pictured near: one reversed (part 2, 0.3 s), a change under way (part 1, half the
    // leaving time after 0.75 s), and the last reversed form with the others in the bundle (part 1, 0.9 s).
    for (const [name, time] of [["one-reversed", 0.3], ["changing", 0.77], ["reversed", 0.9]]) {
      await at(time);
      await near(0, 4.5);
      await picture(`spatial-forms-rod-${name}`);
    }
    // ---- The way back: "Threads" set to rigid, every thread the one helix of before, turned by the same recorded angle;
    // the address keeps it in the model's word, and a link with that word opens so.
    await evaluate(`(() => { const select = ${ROOT_}.querySelector('select[aria-label="Threads"]'); select.value = "rigid"; select.dispatchEvent(new Event("change", { bubbles: true })); return true; })()`);
    await atRest();
    const rigid = () => evaluate(`({ forms: Boolean(${MODEL_}.threadForm), live: ${MODEL_}.formsLive, address: ${LENS}.address().body, url: new URL(location.href).searchParams.get("body"), threads: ${ROOT_}.querySelector('select[aria-label="Threads"]')?.value ?? null, rigidShown: Boolean(${MODEL_}.lines?.visible || ${MODEL_}.tubes?.visible) })`);
    const back = await rigid();
    await picture("spatial-forms-rod-rigid");
    await open(`package=${P.rod}&time=0.9&body=${encodeURIComponent(`${MODEL};threads=rigid`)}`);
    const linked = await rigid();
    check("bodies: 15. the way back: “Threads” set to rigid draws every thread as the one helix of before, the address keeps it in the model's word (;threads=rigid), and a link with that word opens so", !back.forms && !back.live && back.address === `${MODEL};threads=rigid` && back.rigidShown && !linked.forms && linked.threads === "rigid" && linked.address === `${MODEL};threads=rigid`, JSON.stringify({ back, linked }));

    // ---- 16. 32 bodies whose motors stop, reverse and start again (medium-motors), every body alike by the variant's rule.
    await open(`package=${P.medium}&time=0.4`);
    const mediumParts = Array.from({ length: 160 }, (_, p) => [Math.floor(p / 5), p % 5]);
    const mediumChange = (b, k, time) => {
      const steps = [0, 0.5, 0.75, 1, 1.25];
      let start = 0;
      for (const edge of steps) if (edge <= time + 1e-9 && mediumMotor(b, k, edge) !== mediumMotor(b, k, Math.max(0, edge - 1e-6))) start = edge;
      return start;
    };
    const mediumRead = async () => {
      const wrong = [];
      for (const time of [0.4, 0.7, 0.95, 1.2, 1.6]) {
        await at(time);
        const read = await states();
        wrong.push(...wrongOf(read, mediumMotor, mediumParts, mediumChange).map((line) => `${time}: ${line}`));
        // Standing still (1 to 1.25 s): relaxed out of the bundle, each as it stood (the last reversed form).
        if (time === 1.2) for (const [p, forms] of read.forms.entries()) if (read.joins[p] * Math.abs(read.ends[Math.floor(p / 5)]) > 1e-6 || forms.some((form) => form !== read.reversed.at(-1))) wrong.push(`${time}: part ${p} not relaxed as it stood`);
        if (read.ends.some((end) => end !== -1)) wrong.push(`${time}: a bundle not behind its body`);
      }
      return wrong;
    };
    const mediumWrong = await mediumRead();
    check("bodies: 16. 32 bodies whose motors stop, reverse and start again: at five times, every thread's sense, form and place in the bundle by the rule for its motor (all forwards in the bundle; one reversed and out of it; all reversed; all standing still, relaxed out as they stood; all forwards again), each bundle behind its body", mediumWrong.length === 0, mediumWrong.slice(0, 4).join("; "));
    await caught("every body's bundle given no end", async () => (await mediumRead()).length === 0, `(() => { const scene = ${LENS}.arms[0].scene.body; scene.keptForms = scene.formsAt; scene.formsAt = function (...args) { scene.keptForms.apply(this, args); this.model.bodyEnd.fill(0); }; return true; })()`, `(() => { const scene = ${LENS}.arms[0].scene.body; scene.formsAt = scene.keptForms; return true; })()`);
    for (const [name, time] of [["bundle", 0.4], ["one-reversed", 0.7], ["changing", 0.77], ["reversed", 0.95], ["stopped", 1.2]]) {
      await at(time);
      await picture(`spatial-forms-medium-${name}`);
    }
    // A playing frame of 32 bodies in their forms, against the rigid helix: as many draws, and nothing made while it plays.
    const played = () =>
      evaluate(`(async () => {
        const lens = ${LENS}, info = lens.stage.renderer.info, frame = () => new Promise((resolve) => requestAnimationFrame(resolve)), run = lens.arms[0].run;
        lens.player.pause();
        for (let k = 0; k < 4; k += 1) await frame();
        // Forty frames played first, which make what a part's sweep needs the first time it is shown and in which the threads
        // fade into their swept forms at true speed (VIEWER_AND_PACKAGER.md, section 19.13: about half a second); then 30 counted.
        const calls = [], triangles = [];
        let before = null;
        info.autoReset = false;
        for (let k = -39; k <= 30; k += 1) {
          if (k === 1) before = { geometries: info.memory.geometries, textures: info.memory.textures };
          const time = 0.7 + k / 60;
          await run.prepare(time);
          info.reset();
          lens.player.playing = true;
          lens.player.time = time;
          lens.show();
          lens.stage.draw();
          lens.player.playing = false;
          if (k >= 1) (calls.push(info.render.calls), triangles.push(info.render.triangles));
          await frame();
        }
        info.autoReset = true;
        const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
        return { calls: middle(calls), triangles: middle(triangles), made: info.memory.geometries - before.geometries, textures: info.memory.textures - before.textures };
      })()`);
    await at(0.6);
    const formsFrame = await played();
    await open(`package=${P.medium}&time=0.6&body=${encodeURIComponent(`${MODEL};threads=rigid`)}`);
    const rigidFrame = await played();
    check("bodies: 16. a playing frame of 32 bodies with their threads in their forms asks for as many draws as with the rigid helix, and makes nothing on the card while it plays (counted, not timed)", formsFrame.calls === rigidFrame.calls && formsFrame.made === 0 && formsFrame.textures === 0 && rigidFrame.made === 0, JSON.stringify({ forms: formsFrame, rigid: rigidFrame }));
  }

  if (sizes.includes(256)) {
    // ---- 17. 256 bodies drawn by their models, in their forms (the fixture's own reversals: every part of body b turned
    // back from 0.5 + (b mod 4)/8 s to 1.25 + (b mod 4)/8 s), where the check serves a package of them.
    if (!P.many) {
      console.log("  skipped: bodies: 17. at 256 bodies, the check serves no package of 256 bodies (it is given one by CELLS_MEDIUM_256)");
      return;
    }
    await open(`package=${P.many}&time=1&body=${MODEL}`);
    const fixtureRule = (b, k, time) => (time >= 0.5 + (b % 4) / 8 - 1e-9 && time < 1.25 + (b % 4) / 8 - 1e-9 ? -1 : 1);
    const fixtureChange = (b, k, time) => (fixtureRule(b, k, time) === -1 ? 0.5 + (b % 4) / 8 : time >= 1.25 + (b % 4) / 8 ? 1.25 + (b % 4) / 8 : 0);
    // Every thread drawn is judged, those of bodies so small on the screen that no turn of theirs can be seen too (most
    // of the 256 here: the view leaves their angles unread, and their threads' forms and bundles are still drawn).
    const counted = [];
    const manyRead = async () => {
      const wrong = [];
      counted.length = 0;
      for (const time of [0.45, 1.0, 1.7]) {
        await at(time + 1 / 64);
        const read = await states(), parts = Array.from({ length: read.senses.length }, (_, p) => [Math.floor(p / 5), p % 5]);
        const drawn = read.drawn.filter(Boolean).length, small = read.drawn.filter((one, p) => one && read.unseen[Math.floor(p / 5)]).length;
        counted.push({ time, drawn, small });
        if (!read.live) wrong.push(`${time}: not in their forms`);
        if (drawn < 5 || small < 5) wrong.push(`${time}: ${drawn} threads drawn, ${small} of them on bodies whose turn cannot be seen`);
        wrong.push(...wrongOf(read, fixtureRule, parts, fixtureChange, true).map((line) => `${time}: ${line}`));
      }
      return wrong;
    };
    const manyWrong = await manyRead();
    check("bodies: 17. 256 bodies drawn by their models with their threads in their forms: at three times, every thread drawn, on a body whose turn can be seen or not, takes its sense, form and place in the bundle by the rule for its motor as its angle records it (the fixture's)", manyWrong.length === 0, manyWrong.length ? manyWrong.slice(0, 4).join("; ") : JSON.stringify(counted));
    await caught(
      "the threads of bodies whose turn cannot be seen left in their forms of the time the fault is planted",
      async () => (await manyRead()).length === 0,
      `(() => { const scene = ${LENS}.arms[0].scene.body, model = scene.model, kept = model.formStates.map((one) => JSON.parse(JSON.stringify(one))); scene.keptForms = scene.formsAt; scene.formsAt = function (...args) { scene.keptForms.apply(this, args); for (let p = 0; p < model.count; p += 1) { const b = model.partBody[p]; if (scene.unseen[b] === 1 && scene.held[b] === 0) Object.assign(model.formStates[p], JSON.parse(JSON.stringify(kept[p]))); } }; return true; })()`,
      `(() => { const scene = ${LENS}.arms[0].scene.body; scene.formsAt = scene.keptForms; delete scene.keptForms; return true; })()`
    );
    await picture("spatial-forms-256");
  }
}
