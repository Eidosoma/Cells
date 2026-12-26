// The browser check's rows of a field given by a rule (tools/check_spatial.mjs, which runs them on the card with the
// packages it serves; docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 12): the fixture `field-rule` and its
// variants (tools/lib/spatial_field_packages.mjs). Each number a row holds the picture to is the reader's own
// (`run.field`), or written down by hand from the fixture's rule; a colour is the scale's own for that number. Every
// "never draw" row has a fault planted in the page, which it must catch, and then hold again with the fault taken away.
//
// Its own module, beside the check, so that the rows are read in one place: the check gives it its page, its waits and
// its `check`, and they run in its order, under its one browser.

import { seenRow } from "./seen_text.mjs";

/** The packages the rows need, by the names the check serves them under. */
export const FIELD_PACKAGE = "field-rule";
export const fieldPackage = (variant) => `${FIELD_PACKAGE}-${variant}`;

/**
 * Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER,
 * WIDTH, HEIGHT }.
 */
export async function fieldRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT } = t;
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`, F = `${LENS}.fields`;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  /** A fault planted in the page must make `reading` fail; with it taken away, `reading` must hold again. */
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`fields: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  const seek = async (time, side = "at") => {
    await evaluate(`(${LENS}.seek(${time}, ${JSON.stringify(side)}), true)`);
    await atRest();
  };
  const chooseOn = async (label, value) => {
    await evaluate(`(() => { const select = ${ROOT_}.querySelector('select[aria-label=${JSON.stringify(label)}]'); select.value = ${JSON.stringify(value)}; select.dispatchEvent(new Event("change")); })()`);
    await atRest();
  };
  const pressOn = async (selector) => {
    await evaluate(`${ROOT_}.querySelector(${JSON.stringify(selector)}).click()`);
    await atRest();
  };
  const cardText = (selector) => evaluate(`[...${ROOT_}.querySelectorAll(${JSON.stringify(selector)})].map((item) => item.textContent)`);
  const address = () => evaluate(`new URL(location.href).searchParams.get("field")`);
  /**
   * The pixel of the picture where a place of an arm's field (in its frame) is drawn, and the colour the scale gives the
   * reader's own value there: { pixel, wanted, value, why, screen, blank } (`blank`: the two tones of no value, in the
   * page's theme). `hide` reads it with the field's group hidden: what stands there without the field.
   */
  const pixelOf = (k, place, { hide = false } = {}) =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[${k}], guest = arm.scene.field, V3 = lens.root.position.constructor;
      if (!guest) return null;
      const shown = guest.group.visible;
      if (${hide}) guest.group.visible = false;
      lens.stage.scene.updateMatrixWorld(true);
      const p = new V3(${place[0]} - guest.base[0], ${place[1]} - guest.base[1], ${place[2]} - guest.base[2]).applyMatrix4(guest.group.matrixWorld).project(lens.stage.camera);
      const gl = lens.stage.renderer.getContext(), x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight), out = new Uint8Array(4);
      lens.stage.draw();
      lens.stage.renderer.setRenderTarget(null);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out);
      guest.group.visible = shown;
      lens.stage.invalidate?.();
      const found = arm.run.field(guest.field.field_id, [${place.join(",")}], lens.timeOf(arm), lens.player.side);
      const wanted = found.status === "stated" && lens.fields.scale ? lens.fields.scale.at(found.value, [0, 0, 0]).map((v) => Math.round(v * 255)) : null;
      const hex = (words) => [1, 3, 5].map((at) => parseInt(words.slice(at, at + 2), 16));
      const dark = Boolean(lens.stage.palette?.dark), blank = (dark ? ["#7a828a", "#a7aeb5"] : ["#5f666d", "#8e959c"]).map(hex);
      return { pixel: [out[0], out[1], out[2]], wanted, value: found.value ?? null, why: found.why ?? null, screen: [x, y], blank };
    })()`);
  const near = (a, b, most = 3) => Boolean(a && b) && a.every((value, n) => Math.abs(value - b[n]) <= most);
  /** A pixel the colour of the reader's own value there. */
  const valued = (found) => Boolean(found) && found.wanted !== null && near(found.pixel, found.wanted);
  /** A pixel in one of the two tones of no value. */
  const blanked = (found) => Boolean(found) && found.wanted === null && found.blank.some((tone) => near(found.pixel, tone, 4));
  const drawn = () => evaluate(`${LENS}.arms.map((arm) => arm.scene.field?.drawn() ?? null)`);
  const legend = () => evaluate(`(() => { const l = ${LENS}.chrome().legend; return { items: l.items.map((item) => item.label), scale: l.scale ? { label: l.scale.label, unit: l.scale.unit, ticks: l.scale.ticks?.map((tick) => tick.text), said: l.scale.said } : null, note: [l.note?.text, l.note?.more].flat().filter(Boolean).join(" ") }; })()`);
  const marks = () => evaluate(`[...${ROOT_}.querySelectorAll("cells-timeline .tl-extra")].map((mark) => [mark.dataset.time, mark.textContent])`);
  const panelFacts = () => evaluate(`(() => { const terms = [...${ROOT_}.querySelectorAll("cells-panel .facts dt")]; return { head: ${ROOT_}.querySelector("cells-panel h2")?.textContent || "", facts: Object.fromEntries(terms.map((term) => [term.textContent, term.nextElementSibling?.textContent || ""])) }; })()`);
  /** The screen point (CSS pixels) where a place of an arm's field is drawn. */
  const screenOf = (k, place) =>
    evaluate(`(() => { const lens = ${LENS}, guest = lens.arms[${k}].scene.field, V3 = lens.root.position.constructor, rect = lens.stage.renderer.domElement.getBoundingClientRect(); lens.stage.scene.updateMatrixWorld(true); const p = new V3(${place[0]} - guest.base[0], ${place[1]} - guest.base[1], ${place[2]} - guest.base[2]).applyMatrix4(guest.group.matrixWorld).project(lens.stage.camera); return { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height }; })()`);
  const pressAt = async (at) => {
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
  };

  // ---- the page with no field chosen: as it was. Nothing of a field is drawn, keyed, marked or written in the address,
  // and choosing the field and letting it go again leaves the same picture, pixel for pixel.
  await open(`package=${FIELD_PACKAGE}&time=0.25`);
  const none = async () => {
    const [d, l, m, a, card] = [await drawn(), await legend(), await marks(), await address(), await cardText(".sp-field, .sp-field-now, .sp-field-drawn")];
    return { ok: d.every((one) => one === null) && !l.scale && !l.items.some((item) => /slice|level surface|jump/i.test(item)) && m.length === 0 && a === null && card.length === 1 && card[0].startsWith("Field") && (await evaluate(`${ROOT_}.querySelector('select[aria-label="Field"]').value`)) === "", d, l, m, a, card };
  };
  // The picture: every pixel the stage draws, read back and summed in the page (two sums, so that no two pictures that
  // differ could easily give one), with the card's and the legend's words.
  const shot = () => evaluate(`(() => { const lens = ${LENS}, gl = lens.stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, out = new Uint8Array(w * h * 4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); let a = 0, b = 0; for (let k = 0; k < out.length; k += 1) { a = (a + out[k]) % 4294967291; b = (b + a) % 4294967291; } return [a, b, ${ROOT_}.querySelector(".sp-controls")?.textContent ?? "", JSON.stringify(lens.chrome().legend)].join("|"); })()`);
  const plain = await none(), before = await shot();
  await chooseOn("Field", "level");
  const chosen = (await drawn()).every((one) => one !== null);
  await chooseOn("Field", "");
  const after = await none(), again = await shot();
  check("fields: with no field chosen the page is as it was: nothing of a field drawn, keyed, marked on the timeline or in the address; one chosen and let go leaves the same picture, card and legend", plain.ok && chosen && after.ok && before === again, JSON.stringify({ plain: { ...plain, l: plain.l.items }, chosen, samePicture: before.split("|").slice(0, 2).join() === again.split("|").slice(0, 2).join(), sameWords: before.split("|").slice(2).join() === again.split("|").slice(2).join() }));
  await open("package=driven-shaft&time=1.25");
  check("fields: a package that states no field offers none on the card", (await evaluate(`!${ROOT_}.querySelector('select[aria-label="Field"]') && ${LENS}.fields.offered().length === 0`)) === true);

  // ---- 1. Offered on the card, by its label with its unit; the epoch at the playhead, its form and its origin; the
  // choice in the address, and a link that opens on it.
  await open(`package=${FIELD_PACKAGE}&time=0.25`);
  const options = await evaluate(`[...${ROOT_}.querySelectorAll('select[aria-label="Field"] option')].map((option) => option.textContent)`);
  await chooseOn("Field", "level");
  const nowAt = async () => cardText(".sp-field-now:not(.sp-field-level-why)");
  const said = await nowAt();
  const origin = "Origin: prescribed (fixture): Invented numbers, written as a stated setting would be.";
  const offeredRead = same(options, ["None", "The level of the medium (no unit)"]) && same(said, ["A level medium", `Epoch “level”: uniform: 2, everywhere, with no edge. ${origin}`, "A level that rises along x, then steps", `Epoch “gradient”: a gradient: 2 at (0, 0, 0) nm, changing by (0.03125, 0, 0) 1/nm, in the box from (-64, -64, -16) to (64, 64, 16) nm. ${origin}`]) && (await address()) === "level";
  check("fields: 1. offered on the card by its label with its unit; chosen, each run's epoch at the playhead with its form, its numbers and its origin, and the address carries it", offeredRead, JSON.stringify({ options, said, address: await address() }));
  await seek(0.75);
  const later = await nowAt();
  check("fields: 1. at 0.75 s the card says the rising run's epoch is the step, with its numbers", later[3] === `Epoch “step”: a step across the plane through (0, 0, 0) nm with the normal (0.6, -0.8, 0): 3 on its side and on the plane, 1 on the other, everywhere, with no edge. ${origin}`, JSON.stringify(later));
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=level%3Bdrawn%3Dslice%2Blevel%3Bvalue%3D2.5`);
  const linked = await evaluate(`${F}.key()`);
  await open(`package=${FIELD_PACKAGE}&time=0.25`);
  check("fields: 1. a link opens on the field it names, drawn as it says; the same address without field= opens on none (the planted fault)", linked === "level|slice+level|2|null|0|2.5|null|null" && (await evaluate(`${F}.key()`)) === "", JSON.stringify({ linked }));

  // ---- 2. A slice: coloured by the rule's value at each place, inside a box only the box, a rule that holds everywhere
  // over the scene in sight with the legend saying it has no edge; and the look of no value where there is none.
  await chooseOn("Field", "level");
  // Places on the slice (z = 0) away from the bodies: in the rising run's box, by its gradient, 2 + x/32; in the level run, 2.
  const places = [[-48, -40, 0], [0, 40, 0], [40, -48, 0], [56, 30, 0]];
  const slicePixels = [];
  for (const place of places) slicePixels.push(await pixelOf(1, place));
  const levelPixel = await pixelOf(0, [-20, 30, 0]);
  const box = (await drawn())[1].slice;
  const inBox = box.length === 4 && box.every((p) => Math.abs(Math.abs(p[0]) - 64) < 1e-9 && Math.abs(Math.abs(p[1]) - 64) < 1e-9 && p[2] === 0);
  check("fields: 2. the slice is the rule's colour at each place, the reader's value on the scale: 2 + x/32 in the rising run's box, 2 all through the level run", slicePixels.every(valued) && same(slicePixels.map((found) => found.value), [0.5, 2, 3.25, 3.75]) && valued(levelPixel) && levelPixel.value === 2, JSON.stringify({ slicePixels, levelPixel }));
  check("fields: 2. inside a box only the box: the rising run's slice is the plane z = 0 cut to the box's four edges at x and y = ±64", inBox, JSON.stringify(box));
  // Just outside the box on the slice's plane: nothing of the field is drawn there (what stands there is what stands without it).
  const outsideRead = async () => {
    const [shown, hidden] = [await pixelOf(1, [70, 10, 0]), await pixelOf(1, [70, 10, 0], { hide: true })];
    return shown.why === "outside_region" && same(shown.pixel, hidden.pixel);
  };
  check("fields: 2. outside the box nothing of the rule is drawn: a place 6 nm past its face shows what stands there without the field", await outsideRead());
  await caught(
    "a slice laid past its box, as if the rule held everywhere",
    outsideRead,
    `(() => { const d = ${LENS}.arms[1].scene.field.drawings.get("slice"); d.kept = d.lay; d.lay = function (epoch = this.guest.epoch) { const rule = epoch?.rule, region = rule?.region; if (rule) rule.region = { kind: "everywhere" }; d.kept.call(this, epoch); if (rule) rule.region = region; }; d.lay(); })()`,
    `(() => { const d = ${LENS}.arms[1].scene.field.drawings.get("slice"); d.lay = d.kept; d.lay(); })()`
  );
  const legendAt = await legend();
  check("fields: 2. a rule that holds everywhere is drawn over the scene in sight, and the legend says it has no edge", (await drawn())[0].slice?.length >= 3 && legendAt.note.includes("A rule that holds everywhere has no edge: it is drawn over the scene in sight"), legendAt.note.slice(0, 400));
  // Moved and turned on the card: across y, at a place the slider gives, turned 30 degrees toward z. The plane through
  // (middle, at, middle) with the normal (0, cos 30°, sin 30°): each place of the rising run's polygon on it and in the
  // box, a pixel on it the reader's value there, and the address that carries it opens on the same slice.
  await chooseOn("Slice across", "1");
  await evaluate(`(() => { const input = ${ROOT_}.querySelector(".sp-field-at input"); input.value = "20"; input.dispatchEvent(new Event("input")); input.dispatchEvent(new Event("change")); })()`);
  await atRest();
  await evaluate(`(() => { const input = ${ROOT_}.querySelector(".sp-field-turn input"); input.value = "30"; input.dispatchEvent(new Event("input")); input.dispatchEvent(new Event("change")); })()`);
  await atRest();
  const turned = async () => {
    const state = await evaluate(`({ at: ${F}.at, axis: ${F}.axis, turn: ${F}.turn, point: ${F}.pointFor(${LENS}.arms[1]) })`), polygon = (await drawn())[1].slice ?? [];
    const angle = (30 * Math.PI) / 180, normal = [0, Math.cos(angle), Math.sin(angle)], on = (p) => Math.abs(normal[1] * (p[1] - state.point[1]) + normal[2] * (p[2] - state.point[2])) < 1e-9;
    // A place on the plane: 40 nm along x from its point, where the gradient gives 2 + 40/32.
    const found = await pixelOf(1, [40, state.point[1], state.point[2]]);
    return { state, polygon, found, ok: state.axis === 1 && state.turn === 30 && Math.abs(state.at - 20) < 1 && polygon.length >= 3 && polygon.every((p) => on(p) && p.every((value, n) => Math.abs(value) <= [64, 64, 16][n] + 1e-9)) && valued(found) && found.value === 3.25 };
  };
  const turnedRead = await turned(), turnedAddress = await address();
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=${encodeURIComponent(turnedAddress ?? "")}`);
  const relinked = await turned();
  check("fields: 2. the card moves the slice across y and turns it 30 degrees toward z: each place of its polygon on that plane and in the box, a pixel on it the reader's value, and the address that carries it opens on the same slice", turnedRead.ok && turnedAddress === `level;across=y;at=${turnedRead.state.at};turn=30` && relinked.ok, JSON.stringify({ turnedRead, turnedAddress, relinked: relinked.ok }));
  // A gradient with no edge: drawn over the scene in sight, its ends the rule's own at that scene's corners.
  await open(`package=${fieldPackage("everywhere")}&time=0.25&field=level`);
  const edgeless = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[1], room = lens.fields.rooms.get(arm.run), values = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => arm.run.field("level", [k & 1 ? room.high[0] : room.low[0], k & 2 ? room.high[1] : room.low[1], k & 4 ? room.high[2] : room.low[2]], 0.25, "at").value); return { low: Math.min(...values, 1, 2), high: Math.max(...values, 3, 2), scale: [lens.fields.scale.low, lens.fields.scale.high], room }; })()`);
  const past = await pixelOf(1, [90, 10, 0]);
  check("fields: 2. a gradient that holds everywhere is drawn past where its box was, over the scene in sight, its ends read at that scene's corners by the reader's call", same(edgeless.scale, [edgeless.low, edgeless.high]) && edgeless.high > 4 && valued(past) && past.value === 2 + 90 / 32, JSON.stringify({ edgeless, past }));
  // The look of no value, where no epoch holds the time: the rising run's first epoch begins at 0.25 s in this variant.
  await open(`package=${fieldPackage("late")}&time=0.125&field=level`);
  const blankRead = async () => {
    const found = await pixelOf(1, [0, 40, 0]);
    return found.why === "outside_epochs" && blanked(found);
  };
  const blankAt = await pixelOf(1, [0, 40, 0]);
  check("fields: 2. where no epoch holds the time the slice is drawn in the look of no value, never in a colour of the scale, and the card says why", (await blankRead()) && (await nowAt())[3]?.startsWith("No epoch of the field holds this time"), JSON.stringify({ blankAt, said: (await nowAt())[3] }));
  await caught(
    "a field that keeps its last epoch's rule where no epoch holds the time",
    blankRead,
    `(() => { const g = ${LENS}.arms[1].scene.field, rule = g.field.epochs[0]; g.kept = g.place; g.place = function (...args) { g.kept.apply(this, args); if (!this.epoch) for (const d of this.drawings.values()) d.setEpoch(rule); }; ${LENS}.show(true); })()`,
    `(() => { const g = ${LENS}.arms[1].scene.field; g.place = g.kept; g.epoch = undefined; ${LENS}.show(true); })()`
  );
  await picture("spatial-field-no-epoch");

  // ---- 3. A level surface: a gradient's plane where the field is the value chosen, cut to its box; a step's plane as a
  // jump; none for a uniform field, and the card says why; none for a gradient of zero.
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=level%3Bdrawn%3Dslice%2Blevel%3Bvalue%3D2.5`);
  const level = (await drawn())[1].level, whyNot = await cardText(".sp-field-level-why");
  // 2 + x/32 = 2.5 at x = 16: the plane x = 16, cut to the box (y from -64 to 64, z from -16 to 16).
  const levelRead = level.kind === "level" && level.polygon.length === 4 && level.polygon.every((p) => p[0] === 16 && Math.abs(p[1]) === 64 && Math.abs(p[2]) === 16);
  // The opening view looks along the plane x = 16 (its azimuth is 0): turned, the plane is seen face on enough to read.
  await evaluate(`(() => { const rig = ${LENS}.stage.rig; rig.setView({ target: rig.target.clone(), distance: rig.distance, azimuth: 0.9, polar: 1.0 }); })()`);
  await atRest();
  const levelPixel25 = await pixelOf(1, [16, -40, 6]);
  check("fields: 3. a level surface of a gradient is the plane where the field is the value chosen, x = 16 nm for 2.5, cut to the box, in that value's colour", levelRead && near(levelPixel25.pixel, levelPixel25.wanted) && levelPixel25.value === 2.5, JSON.stringify({ level, levelPixel25 }));
  check("fields: 3. a uniform field has no level surface, and the card says why", (await drawn())[0].level.kind === "none" && whyNot.includes("A level medium: No level surface: the field is 2 everywhere in this epoch: a uniform field has no level surface."), JSON.stringify(whyNot));
  // Moved by the card's slider: laid again at the new value, nothing made anew.
  await evaluate(`(() => { const input = ${ROOT_}.querySelector('.sp-field-value input'); input.value = "3"; input.dispatchEvent(new Event("input")); input.dispatchEvent(new Event("change")); })()`);
  await atRest();
  const moved = (await drawn())[1].level;
  check("fields: 3. the card's slider moves the level surface: at 3 it is the plane x = 32 nm, and the address carries the value", moved.polygon?.every((p) => p[0] === 32) && (await address()) === "level;drawn=slice+level;value=3", JSON.stringify({ moved, address: await address() }));
  await seek(0.75);
  const jump = (await drawn())[1].level, jumpWords = await cardText(".sp-field-level-why");
  check("fields: 3. a step's plane is drawn as a jump, through its point across its normal, and the card says it is no level", jump.kind === "jump" && jump.polygon.length >= 3 && jump.polygon.every((p) => Math.abs(0.6 * p[0] - 0.8 * p[1]) < 1e-9) && jumpWords.some((words) => words.includes("In a step the field jumps from 1 to 3 across its plane, with no level between")) && (await legend()).items.includes("A step's plane: a jump, hatched, not a level"), JSON.stringify({ jump, jumpWords }));
  await open(`package=${fieldPackage("flat")}&time=0.25&field=level%3Bdrawn%3Dslice%2Blevel`);
  check("fields: 3. a gradient of zero has no level surface, and the card says why", (await drawn())[1].level.kind === "none" && (await cardText(".sp-field-level-why")).some((words) => words.includes("the gradient is zero in this epoch")), JSON.stringify(await cardText(".sp-field-level-why")));

  // ---- 4. The scale: the field's unit, one for both runs, its ends the least and the most the rule gives over the
  // region in sight (0 and 4: 2 + x/32 over x from -64 to 64; the step's 1 and 3; the level's 2), shared by the
  // quantity sampled from the field; and the visitor's own ends.
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=level`);
  const scaleAt = (await legend()).scale;
  check("fields: 4. one scale for both runs, named and in the unit of the field, from the least to the most its rule gives over the region in sight, read at the corners by the reader's own call", scaleAt.label === "The level of the medium" && same(scaleAt.ticks, ["0", "4"]) && scaleAt.said.startsWith("From the least to the most the rule gives over the region in sight, in every epoch of both runs: 0 to 4"), JSON.stringify(scaleAt));
  await chooseOn("Colour by", "level-met");
  // At 0.125 s every body is inside the box and none on its faces (body-2 is on the face x = 64 at 0.25 s).
  await seek(0.125);
  const shared = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[1], t = lens.timeOf(arm); return { same: lens.colouring?.scale === lens.fields.scale, bodies: ["body-0", "body-1", "body-2"].map((entity) => { const at = arm.run.vector("places", t, "at", { entity }).value, met = arm.run.sample("level-met", t, "at", { entity }), rule = arm.run.field("level", at, t, "at"); return { entity, at, met: met.value ?? null, rule: rule.value ?? null }; }) }; })()`);
  // Beside each body on the slice, 12 nm along y where the gradient (along x) gives the same value: the slice's colour is the body's.
  const beside = [];
  for (const body of shared.bodies) beside.push({ ...(await pixelOf(1, [body.at[0], body.at[1] + 12, 0])), met: body.met });
  const agree = shared.same && shared.bodies.every((body) => body.met !== null && body.met === body.rule) && beside.every((found) => valued(found) && found.value === found.met);
  check("fields: 4. coloured by the level each body met, sampled from the field, the bodies and the slice share one scale: each body's recorded level is the rule's value at its place, and the slice beside it is that colour", agree, JSON.stringify({ shared, beside }));
  await chooseOn("Scale of the field", "set");
  await evaluate(`(() => { const box = ${ROOT_}.querySelector(".sp-field-ends"); box.querySelector(".sp-field-least").value = "1"; box.querySelector(".sp-field-most").value = "3"; box.querySelector(".sp-field-most").dispatchEvent(new Event("change")); })()`);
  await atRest();
  const setScale = (await legend()).scale, setPixel = await pixelOf(1, [0, 40, 0]);
  check("fields: 4. the visitor sets the ends, as a chart's: the legend says so and the address carries them, and the colours follow", same(setScale.ticks, ["1", "3"]) && setScale.said.startsWith("Set by hand: 1 to 3") && (await address()) === "level;ends=1:3" && valued(setPixel), JSON.stringify({ setScale, setPixel, address: await address() }));

  // ---- 5. The picture and the number: the legend says the colours are the card's at 32 bits and every number the reader's.
  check("fields: 5. the legend says the picture's colours are worked out in 32 bits and every number shown is the reader's own", setScale.said.includes("worked out by the graphics card in 32 bits; every number the view gives is the reader's own, in 64."), setScale.said);

  // ---- 6. A probe: a press on the slice gives the reader's value with its unit, the place, the epoch and its form, the
  // origin; a place outside the region, or a time outside the epochs, says there is no value and the reader's reason.
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=level`);
  await pressAt(await screenOf(1, [40, -48, 0]));
  const probed = await evaluate(`${VIEWER}.state.selected`), probe = await panelFacts();
  const probedAt = /^spatial-field:rising:level:([^,]+),([^,]+),([^,]+)$/.exec(probed ?? "");
  const exact = probedAt ? await evaluate(`${LENS}.arms[1].run.field("level", [${probedAt.slice(1, 4).join(",")}], 0.25, "at").value`) : null;
  check("fields: 6. a press on the slice probes it: the reader's own value there in full, the place in the field's frame, the epoch with its form, and the origin", Boolean(probedAt) && Math.abs(Number(probedAt[1]) - 40) < 2 && probe.head === "The level of the medium" && probe.facts["Its value"]?.endsWith(`(as read, in full: ${exact})`) && probe.facts["The place"]?.includes("in the field's frame (the world's)") && probe.facts["Its epoch"]?.startsWith("gradient, a gradient") && probe.facts["Its form"] === "gradient" && probe.facts["Its origin"]?.startsWith("prescribed (fixture)"), JSON.stringify({ probed, probe, exact }));
  await evaluate(`${VIEWER}.select("spatial-field:rising:level:70,0,0")`);
  await atRest();
  const outside = await panelFacts();
  await open(`package=${fieldPackage("late")}&time=0.125&field=level`);
  await evaluate(`${VIEWER}.select("spatial-field:rising:level:0,40,0")`);
  await atRest();
  const before25 = await panelFacts();
  check("fields: 6. a place outside the box, and a time no epoch holds, have no value: the panel says so with the reader's reason", outside.facts["Its value"] === "No value: The place is outside the region of the epoch's rule: the field has none there. The reader's reason: outside_region." && before25.facts["Its value"] === "No value: No epoch of the field holds this time. The reader's reason: outside_epochs.", JSON.stringify({ outside: outside.facts["Its value"], before25: before25.facts["Its value"] }));
  // In a frame of its own: the place probed is the field's, not the world's.
  await open(`package=${fieldPackage("framed")}&time=0.25&field=level`);
  await pressAt(await screenOf(1, [-20, 30, 0]));
  const framed = await panelFacts(), framedId = await evaluate(`${VIEWER}.state.selected`);
  check("fields: 6. a field in a frame of its own is probed in that frame: the panel names the frame, and the value is the rule's at the place in it", /^spatial-field:rising:level:/.test(framedId ?? "") && framed.facts["The place"]?.includes("in the field's frame (“medium-frame”)") && framed.facts["Its value"]?.startsWith(String(Number((2 + Number(framedId.split(":")[3].split(",")[0]) / 32).toPrecision(5)))), JSON.stringify({ framedId, framed: framed.facts }));

  // ---- 7. Time: at the change of epoch the picture changes at that instant, with nothing blended; the timeline marks it.
  await open(`package=${FIELD_PACKAGE}&time=0.5&field=level`);
  const atChange = async () => {
    await seek(0.5, "before");
    const left = await pixelOf(1, [40, -48, 0]);
    await seek(0.5, "at");
    const right = await pixelOf(1, [40, -48, 0]);
    // Just before: the gradient's 2 + 40/32 = 3.25; at the change: the step's 3 (0.6 * 40 + 0.8 * 48 > 0).
    return valued(left) && left.value === 3.25 && valued(right) && right.value === 3 && !near(left.pixel, right.pixel, 1);
  };
  check("fields: 7. at the change of epoch the picture is the gradient's just before it and the step's at it, each the reader's value, nothing between", await atChange());
  await caught(
    "a picture that changes its rule a step late, read on the side before",
    atChange,
    `(() => { const g = ${LENS}.arms[1].scene.field; g.kept = g.place; g.place = function (time, side, origin, scene) { return g.kept.call(this, time, "before", origin, scene); }; ${LENS}.show(true); })()`,
    `(() => { const g = ${LENS}.arms[1].scene.field; g.place = g.kept; ${LENS}.show(true); })()`
  );
  check("fields: 7. the timeline marks where the field's epochs change, apart from the run's events", same(await marks(), [["0.5", "The level of the medium in A level that rises along x, then steps: gradient ends, step begins at 0.5 s"]]), JSON.stringify(await marks()));

  // ---- 8. The field as a body met it: the quantity sampled from it is charted as recorded, named with its field.
  await evaluate(`${LENS}.setCharts("rows(level-met@body-0)")`);
  await until(`!${LENS}.workbench.busy`, 20000);
  await atRest();
  const chartTitle = await evaluate(`${LENS}.workbench.drawn.map((d) => d.pic.querySelector(".ch-chart-title")?.textContent || "").join(" | ")`);
  check("fields: 8. the level a body met is charted as recorded, named with the field it is sampled from", chartTitle.includes("The level each body met, sampled from The level of the medium"), chartTitle);
  // Where the runs do not say the level was sampled from the field, it is charted under its own name, and does not
  // share the field's scale: while the field is shown it is not offered to colour by, and the card says why.
  await open(`package=${fieldPackage("unsampled")}&time=0.25&field=level`);
  await evaluate(`${LENS}.setCharts("rows(level-met@body-0)")`);
  await until(`!${LENS}.workbench.busy`, 20000);
  await atRest();
  const plainTitle = await evaluate(`${LENS}.workbench.drawn.map((d) => d.pic.querySelector(".ch-chart-title")?.textContent || "").join(" | ")`);
  const notOffered = await evaluate(`(() => { const option = ${ROOT_}.querySelector('select[aria-label="Colour by"] option[value="level-met"]'); return option ? [option.disabled, option.textContent] : null; })()`);
  check("fields: 8. a quantity not sampled from the field is charted under its own name, and while the field is shown it is not offered to colour by, with why", plainTitle.includes("The level each body met") && !plainTitle.includes("sampled from") && notOffered?.[0] === true && notOffered[1].includes("only a quantity sampled from that field shares it"), JSON.stringify({ plainTitle, notOffered }));

  // ---- 9. In a comparison: one scale for both arms; the change names the rule's parameter, and the card's words of each
  // arm's rule say the same; in one space one arm's field is drawn at a time, and the legend and the card say whose.
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=level`);
  const changeLine = (await cardText(".sp-compare-line")).find((line) => line.startsWith("The rise of the medium's level")), rules = await nowAt();
  // The parameter's two values, here and in the control, and the gradient each arm's rule gives along x.
  const rise = /: (\S+) 1\/nm here, (\S+) 1\/nm in the control/.exec(changeLine ?? "");
  const gradientOf = (words) => /changing by \((\S+), 0, 0\) 1\/nm/.exec(words ?? "")?.[1] ?? (words?.includes("uniform:") ? "0" : null);
  check("fields: 9. both arms on one scale; the change names the rule's rise, and the card's words of each arm's rule give the same: 0.03125 1/nm in the rising run, none in the control", same((await legend()).scale.ticks, ["0", "4"]) && Boolean(rise) && gradientOf(rules[3]) === rise[1] && gradientOf(rules[1]) === rise[2], JSON.stringify({ changeLine, rules }));
  // And the two pictures: in each arm, two places 32 nm apart along x, each pixel the scale's colour of the reader's
  // value there; their values differ by 32 times the arm's rise, 1 in the rising run and 0 in the control.
  const apart = [];
  for (const k of [0, 1]) apart.push([await pixelOf(k, [0, 40, 0]), await pixelOf(k, [32, 40, 0])]);
  const rises = rise ? [Number(rise[2]), Number(rise[1])] : [];
  check("fields: 9. the two pictures say what the change says: 32 nm along x the rising run's slice rises by 1 and the control's by 0, each pixel the reader's value on the one scale", apart.every((pair) => pair.every(valued)) && apart.every((pair, k) => pair[1].value - pair[0].value === 32 * rises[k]) && !near(apart[1][0].pixel, apart[1][1].pixel, 2) && near(apart[0][0].pixel, apart[0][1].pixel, 1), JSON.stringify({ apart, rises }));
  await evaluate(`${LENS}.setSpace("one")`);
  await atRest();
  const overlaid = async () => ({ drawn: (await drawn()).map((one) => (one ? one.epoch : null)), note: (await legend()).note, address: await address(), of: await evaluate(`${ROOT_}.querySelector('select[aria-label="Field of"]')?.value ?? null`) });
  const firstOne = await overlaid();
  await chooseOn("Field of", "rising");
  const secondOne = await overlaid();
  check("fields: 9. in one space one run's field is drawn at a time: the legend says whose, and the card's choice changes it", same(firstOne.drawn, ["level", null]) && firstOne.note.includes("this is A level medium's") && same(secondOne.drawn, [null, "gradient"]) && secondOne.note.includes("this is A level that rises along x, then steps's") && secondOne.address === "level;of=rising", JSON.stringify({ firstOne: { ...firstOne, note: firstOne.note.slice(0, 200) }, secondOne: { ...secondOne, note: secondOne.note.slice(0, 200) } }));
  await picture("spatial-field-one-space");

  // ---- 10. What the view must never draw (the rows above hold the region and the epochs). No fog: no volume is drawn,
  // and every drawing of the field is opaque, so that no opacity can pass for an amount.
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=level%3Bdrawn%3Dslice%2Blevel`);
  const noFog = () => evaluate(`${LENS}.arms.every((arm) => [...(arm.scene.field?.drawings.values() ?? [])].every((drawing) => drawing.constructor.id !== "volume" && drawing.materials.every((material) => !material.transparent && material.opacity === 1)))`);
  check("fields: 10. no fog: no volume is drawn, and every drawing of the field is opaque", await noFog());
  await caught("a slice drawn half see-through", noFog, `(() => { const m = ${LENS}.arms[1].scene.field.drawings.get("slice").material; m.transparent = true; m.opacity = 0.5; })()`, `(() => { const m = ${LENS}.arms[1].scene.field.drawings.get("slice").material; m.transparent = false; m.opacity = 1; })()`);
  // Nothing between saved times but by the track's policy: the level a body met is kept at its saved samples only once
  // the level steps. At a saved time (0.75 s) each body's mark is drawn in its recorded level's colour on the field's
  // scale; between two (0.8 s) each is drawn in the look of no value, as the scene paints it.
  await chooseOn("Colour by", "level-met");
  const marksPainted = () => evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[1], scene = arm.scene, t = lens.timeOf(arm); return scene.shapes.map((shape, i) => { const met = arm.run.sample("level-met", t, "at", { entity: shape.entity_id }); return { entity: shape.entity_id, blank: scene.blankAt[i], met: met.value ?? null, colour: scene.blankAt[i] ? null : "#" + scene.valueColour[i].getHexString(), wanted: met.value === undefined ? null : "#" + lens.fields.scale.at(met.value, [0, 0, 0]).map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("") }; }); })()`);
  await seek(0.75);
  const atSaved = await marksPainted();
  await seek(0.8);
  const betweenRead = async () => (await marksPainted()).every((mark) => mark.blank === 1 && mark.met === null);
  const hexNear = (a, b) => Boolean(a && b) && near([1, 3, 5].map((at) => parseInt(a.slice(at, at + 2), 16)), [1, 3, 5].map((at) => parseInt(b.slice(at, at + 2), 16)), 1);
  check("fields: 10. nothing between saved times but by the track's policy: at a saved time each body is its recorded level's colour on the field's scale; between two, where the level met is kept at its saved samples only, each has the look of no value", atSaved.every((mark) => mark.blank === 0 && hexNear(mark.colour, mark.wanted)) && (await betweenRead()), JSON.stringify({ atSaved, between: await marksPainted() }));
  await caught(
    "a scene that colours the bodies between two saved samples from the one before",
    betweenRead,
    `(() => { const scene = ${LENS}.arms[1].scene; scene.keptRow = scene.colourRow; scene.colourRow = function (time, side) { return scene.keptRow.call(this, 0.75, side); }; ${LENS}.show(true); })()`,
    `(() => { const scene = ${LENS}.arms[1].scene; scene.colourRow = scene.keptRow; ${LENS}.show(true); })()`
  );
  await picture("spatial-field-level");

  // ---- 11. On a phone's window in the dark theme: the card's field section and the legend's keys stand in the window.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await open(`package=${FIELD_PACKAGE}&time=0.25&field=level%3Bdrawn%3Dslice%2Blevel`);
  // Off the level surface's plane (x = 0 for the middle of the scale), which the opening view sees edge on.
  const darkPixel = await pixelOf(1, [-30, 40, 0]);
  await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
  await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
  await atRest();
  const seen = `(selector) => { const found = ${ROOT_}.querySelector(selector); if (!found) return false; const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight; }`;
  const narrow = await evaluate(`(() => { const seen = ${seen}; return { choice: seen('select[aria-label="Field"]'), now: seen(".sp-field-now"), drawn: seen(".sp-field-drawn"), place: seen(".sp-field-at"), turn: seen(".sp-field-turn"), level: seen(".sp-field-value"), ends: seen(".sp-field-ends"), dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("fields: on a phone's window in the dark theme, the card's field section stands in the window, and the slice is the scale's colour in that theme", Object.values(narrow).every(Boolean) && valued(darkPixel), JSON.stringify({ narrow, darkPixel }));
  await picture("spatial-field-phone-card");
  await seenRow({ check, evaluate, where: "on a phone, a field's choices", plant: false });
  // The legend, opened: the field's scale with its words, and its keys, each read whole in the window.
  await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
  await atRest();
  await evaluate(`${ROOT_}.querySelector(".legend-toggle").click()`);
  await atRest();
  const narrowLegend = await evaluate(`(() => { const legend = ${ROOT_}.querySelector("cells-legend"), box = legend.getBoundingClientRect(), keys = [...legend.querySelectorAll(".legend-item")].filter((item) => /a slice, coloured by the rule's value|a jump, hatched/.test(item.textContent)); return { keys: keys.map((item) => { const at = item.getBoundingClientRect(); return [item.textContent.trim(), at.height > 0 && at.left >= 0 && at.right <= innerWidth && at.top >= box.top - 0.5]; }), scale: legend.textContent.includes("The level of the medium") && legend.textContent.includes("32 bits"), wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("fields: on a phone's window in the dark theme, the opened legend gives the field's scale with its words and its key, read whole", narrowLegend.keys.length >= 1 && narrowLegend.keys.every((key) => key[1]) && narrowLegend.scale && narrowLegend.wide, JSON.stringify(narrowLegend));
  await picture("spatial-field-phone-legend");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
}
