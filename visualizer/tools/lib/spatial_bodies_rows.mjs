// The browser check's rows of bodies drawn by the models their package names, and of a population turned by its poses
// (tools/check_spatial.mjs, which runs them on the card with the packages it serves; docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 17): the fixtures bodies-in-medium (32 bodies, each with five turning parts and a
// model), moving-rod and schematic-mounts (tools/make_replay_fixtures.py), and the variants made from them and from
// populations by tools/lib/spatial_body_packages.mjs. Each place a row holds the picture to is the reader's own
// (`run.frame`), each count the run's declaration, and each turn the variant's own rule (posedTurn). Every "never draw"
// row has a fault planted in the page, which it must catch, and then hold again with the fault taken away.
//
// The packages it opens, by the names the check serves them under (BODY_ROW_PACKAGES; the check may give others):
// medium (the fixture bodies-in-medium), rod (moving-rod), schematic (schematic-mounts), and the variants rod-contrary,
// rod-taxon-none, medium-mixed and populations-posed.

import { posedTurn } from "./spatial_body_packages.mjs";

export const BODY_ROW_PACKAGES = Object.freeze({ medium: "bodies-in-medium", rod: "moving-rod", schematic: "schematic-mounts", contrary: "rod-contrary", unheld: "rod-taxon-none", mixed: "medium-mixed", posed: "populations-posed" });
const MODEL = "rod-bacterium.ecoli";

/**
 * Run the rows. `t` is what the check gives: { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT };
 * `named` the packages' names where the check serves them under others.
 */
export async function bodiesRows(t, named = BODY_ROW_PACKAGES) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT } = t;
  const P = { ...BODY_ROW_PACKAGES, ...named };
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

  // ---- 1. The opening: a package whose views list body_models opens as every package does, drawn with its own recorded
  // shapes; "Drawn as" offers the model the run names. (The lane's choice: the fixtures name no organism, so drawing at
  // once would have the viewer choose the species; and the run's own shapes are the record.)
  await open(`package=${P.medium}&time=0.25`);
  const opened = await evaluate(`({ body: ${LENS}.bodies.id, modelled: Boolean(${LENS}.arms[0].scene.body), shapes: ${LENS}.arms[0].scene.forms.size, offered: [...${ROOT_}.querySelectorAll('select[aria-label="Drawn as"] option')].map((option) => [option.value, option.disabled]) })`);
  check("bodies: 1. a package that names its bodies' models opens with its own recorded shapes, and “Drawn as” offers the model it names", opened.body === null && !opened.modelled && opened.shapes > 0 && same(opened.offered, [["", false], [MODEL, false]]), JSON.stringify(opened));

  // ---- 2. 32 bodies drawn by their models, by the address: one drawing for each kind of part, each body and each turning
  // part an instance at the place its reader gives (each body's frame from run.frame, at the picture's scale about the
  // arm's origin); the stage's draw calls a frame no more than with one body.
  await open(`package=${P.medium}&body=${MODEL}&time=0.25`);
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
      // Each row of placings the graphics card reads: the body's frame and its cell's place in it.
      const rows = model.forms[0].placings.data, cell = model.cellMatrix(0).elements;
      return { bodies: model.bodies, parts: model.count, drawn, worst: Math.max(...out) / s, row: Math.max(...[12, 13, 14].map((n) => Math.abs(rows[n] - cell[n]))) / s };
    })()`);
  const many = await placedRight();
  check("bodies: 2. 32 bodies, each with its five turning parts, drawn by their models: one drawing for each kind of part (at most 16 objects for all), each body where its recorded pose puts it, within a nanometre", many.bodies === 32 && many.parts === 160 && many.drawn <= 16 && many.worst < 1 && many.row < 1, JSON.stringify(many));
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
  const alone = `(() => { const model = ${LENS}.arms[0].scene.body.model, form = model.forms[0]; form.bodies.forEach((b, j) => b !== ${front.body?.b ?? -1} && form.placings.hide(j)); form.placings.upload(); return true; })()`;
  const bare = await evaluate(`(() => { ${LENS}.arms[0].scene.body.model.root.visible = false; return true; })()`).then(() => pixelAt(middle, keep));
  await evaluate(`(${LENS}.arms[0].scene.body.model.root.visible = true, ${LENS}.show(true), true)`);
  const drawnHere = async () => {
    await evaluate(alone);
    const now = await pixelAt(middle, keep);
    await evaluate(`(${LENS}.show(true), true)`);
    return differs(now, bare);
  };
  check("bodies: 2. the model is drawn where the body in front is, on the graphics card, by its instance", Boolean(front.body) && (await drawnHere()), JSON.stringify({ front, bare, now: await pixelAt(middle, keep) }));
  await caught("a body's instance with its row of placings made naught", drawnHere, `(() => { const model = ${LENS}.arms[0].scene.body.model; model.placed = function () { Object.getPrototypeOf(model).placed.call(this); this.forms[0].placings.hide(this.rowOf[${front.body?.b ?? 0}]); this.forms[0].placings.upload(); }; ${LENS}.show(true); return true; })()`, `(() => { delete ${LENS}.arms[0].scene.body.model.placed; ${LENS}.show(true); return true; })()`);
  await picture("spatial-bodies-medium");

  // ---- 3. A press on a drawn part answers with the entity its port binds, and the part is outlined as it is pressed: the
  // body by its envelope, a thread by the room it turns in; each one instance of a form that draws nothing.
  await evaluate(`${VIEWER}.select(null)`);
  await press(front.body ?? { x: 0, y: 0 });
  const bodyPressed = await evaluate(`({ selected: ${VIEWER}.state.selected, outline: ${LENS}.outline.state() })`);
  check("bodies: 3. a press on a body chooses the run's own body, outlined by its one instance of the envelope's form", Boolean(front.body) && bodyPressed.selected === `spatial:swimming:${front.body.entity}` && bodyPressed.outline.shown.some((hull) => hull.instances === 1 && hull.drawn), JSON.stringify({ front: front.body, ...bodyPressed }));
  await evaluate(`${VIEWER}.select(null)`);
  await press(front.part ?? { x: 0, y: 0 });
  const partPressed = await evaluate(`({ selected: ${VIEWER}.state.selected, outline: ${LENS}.outline.state() })`);
  check("bodies: 3. a press on a thread, 4,000 nm out along it, chooses its turning part, outlined by its one instance of the room's form", Boolean(front.part) && partPressed.selected === `spatial:swimming:${front.part.entity}` && partPressed.outline.shown.some((hull) => hull.instances === 1 && hull.drawn), JSON.stringify({ front: front.part, ...partPressed }));
  await evaluate(`${VIEWER}.select(null)`);

  // ---- 4. A part the model draws that no port binds (a body's hairs) says that it is the picture's own, and opens no
  // card of the run. Near one body (the whole cell drawn), a hair is found on the screen and pressed.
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
        if (mid.z > 1 || mid.x < 20 || mid.y < 20 || mid.x > innerWidth - 20 || mid.y > innerHeight - 20) continue;
        const hit = v.stage.pick(mid.x, mid.y, lens.pickRoots);
        if (hit?.id?.startsWith("spatial-model:")) return { x: mid.x, y: mid.y, id: hit.id };
      }
      return null;
    })()`);
  const ownSaid = async () => {
    await evaluate(`${VIEWER}.select(null)`);
    const at = await hairAt();
    if (!at) return false;
    await press(at);
    const said = await evaluate(`(() => { const panel = ${ROOT_}.querySelector("cells-panel"); return { selected: ${VIEWER}.state.selected, text: panel?.textContent ?? "" }; })()`);
    return said.selected === at.id && said.selected === `spatial-model:swimming:hairs:${near9Entity}` && said.text.includes("The picture's own") && said.text.includes("No port of the run");
  };
  check("bodies: 4. a press on a hair, which no port of the run binds, says that it is the picture's own and chooses no part of the run", await ownSaid(), JSON.stringify(await hairAt()));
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
}
