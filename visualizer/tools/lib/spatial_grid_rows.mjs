// The browser check's rows of a field given on a grid (tools/check_spatial.mjs, which runs them on the card with the
// packages it serves; docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 14): the fixture `field-grid`, packed with
// bricks of 4 cells, and its variants (tools/lib/spatial_grid_packages.mjs). Each number a row holds the picture to is
// the reader's own (`run.field`, at the level the row names), and a colour is the scale's own for that number; a pixel is
// read with everything but the field hidden, so that no body stands in front of it. Every "never draw" row has a fault
// planted in the page, which it must catch, and then hold again with the fault taken away.
//
// Its own module, beside the check, so that the rows are read in one place: the check gives it its page, its waits and
// its `check`, and they run in its order, under its one browser.

import { GRID_PACKAGE, gridPackage } from "./spatial_grid_packages.mjs";

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT }. */
export async function gridRows(t) {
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
    check(`grids: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  const seek = async (time, side = "at") => {
    await evaluate(`(${LENS}.seek(${time}, ${JSON.stringify(side)}), true)`);
    await atRest();
  };
  const chooseOn = async (label, value) => {
    await evaluate(`(() => { const select = ${ROOT_}.querySelector('select[aria-label=${JSON.stringify(label)}]'); select.value = ${JSON.stringify(value)}; select.dispatchEvent(new Event("change")); })()`);
    await atRest();
  };
  const cardText = (selector) => evaluate(`[...${ROOT_}.querySelectorAll(${JSON.stringify(selector)})].map((item) => item.textContent)`);
  const address = () => evaluate(`new URL(location.href).searchParams.get("field")`);
  const drawn = () => evaluate(`${LENS}.arms.map((arm) => arm.scene.field?.drawn() ?? null)`);
  const legend = () => evaluate(`(() => { const l = ${LENS}.chrome().legend; return { items: l.items.map((item) => item.label), scale: l.scale ? { label: l.scale.label, unit: l.scale.unit, ticks: l.scale.ticks?.map((tick) => tick.text), said: l.scale.said } : null, note: [l.note?.text, l.note?.more].flat().filter(Boolean).join(" ") }; })()`);
  const marks = () => evaluate(`[...${ROOT_}.querySelectorAll("cells-timeline .tl-extra")].map((mark) => [mark.dataset.time, mark.textContent])`);
  const panelFacts = () => evaluate(`(() => { const terms = [...${ROOT_}.querySelectorAll("cells-panel .facts dt")]; return { head: ${ROOT_}.querySelector("cells-panel h2")?.textContent || "", facts: Object.fromEntries(terms.map((term) => [term.textContent, term.nextElementSibling?.textContent || ""])) }; })()`);
  /** The card's words of the first arm's epoch at the playhead (each arm's line under its label). */
  const nowAt = async () => (await cardText(".sp-field-now:not(.sp-field-level-why)")).filter((line) => line.startsWith("Epoch") || line.startsWith("No epoch"));
  const near = (a, b, most = 3) => Boolean(a && b) && a.every((value, n) => Math.abs(value - b[n]) <= most);

  /**
   * The pixel where a place of an arm's field (in its frame) is drawn, read with everything but the field hidden, and the
   * colour the scale gives the reader's own value there: at the level drawn (or `level`), at the playhead (or `time`, for
   * a field kept at its saved samples, shown as saved then). { pixel, wanted, value, status, why, mine, blank, bare }:
   * `mine` the value the view's own rule gives from its 32-bit rows; `blank` the two tones of no value; `bare` the pixel
   * with the field hidden too (what stands there without it).
   */
  const gridPixel = (k, place, { level = null, time = null } = {}) =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[${k}], guest = arm.scene.field, V3 = lens.root.position.constructor;
      if (!guest) return null;
      const hidden = [], under = (o) => { for (let p = o; p; p = p.parent) if (p === guest.group) return true; return false; };
      lens.stage.scene.traverse((o) => { if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible && !under(o)) (hidden.push(o), (o.visible = false)); });
      lens.stage.scene.updateMatrixWorld(true);
      const p = new V3(${place[0]} - guest.base[0], ${place[1]} - guest.base[1], ${place[2]} - guest.base[2]).applyMatrix4(guest.group.matrixWorld).project(lens.stage.camera);
      const gl = lens.stage.renderer.getContext(), x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight);
      const read = () => { const out = new Uint8Array(4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out); return [out[0], out[1], out[2]]; };
      const pixel = read();
      guest.group.visible = false;
      const bare = read();
      guest.group.visible = true;
      for (const o of hidden) o.visible = true;
      lens.stage.invalidate?.();
      const level = ${level === null ? "Math.round(Math.log2(guest.source.factor))" : level}, time = ${time === null ? "lens.timeOf(arm)" : time};
      const found = arm.run.field(guest.field.field_id, [${place.join(",")}], time, ${time === null ? "lens.player.side" : '"at"'}, { level, member: guest.source.member });
      const wanted = found.value !== undefined && lens.fields.scale ? lens.fields.scale.at(found.value, [0, 0, 0]).map((v) => Math.round(v * 255)) : null;
      const hex = (words) => [1, 3, 5].map((at) => parseInt(words.slice(at, at + 2), 16));
      const dark = Boolean(lens.stage.palette?.dark), blank = (dark ? ["#7a828a", "#a7aeb5"] : ["#5f666d", "#8e959c"]).map(hex);
      return { pixel, wanted, value: found.value ?? null, status: found.status, why: found.why ?? null, level, mine: guest.source.valueAt([${place.join(",")}]), blank, bare, screen: [x, y] };
    })()`);
  /** A pixel the colour of the reader's own value there. */
  const valued = (found) => Boolean(found) && found.wanted !== null && near(found.pixel, found.wanted);
  /** A pixel in one of the two tones of no value. */
  const blanked = (found) => Boolean(found) && found.wanted === null && found.blank.some((tone) => near(found.pixel, tone, 4));
  /** The screen point (CSS pixels) where a place of an arm's field is drawn. */
  const screenOf = (k, place) =>
    evaluate(`(() => { const lens = ${LENS}, guest = lens.arms[${k}].scene.field, V3 = lens.root.position.constructor, rect = lens.stage.renderer.domElement.getBoundingClientRect(); lens.stage.scene.updateMatrixWorld(true); const p = new V3(${place[0]} - guest.base[0], ${place[1]} - guest.base[1], ${place[2]} - guest.base[2]).applyMatrix4(guest.group.matrixWorld).project(lens.stage.camera); return { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height }; })()`);
  const pressAt = async (at) => {
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
  };
  // Drawn again from the reader: the rows on the card forgotten (their keys), so that each is read anew.
  const redraw = `${LENS}.arms.forEach((arm) => { const source = arm.scene.field?.source; if (source) { source.key = null; source.textures.forEach((held) => held && (held.rowKey = null)); } }); ${LENS}.show(true); ${LENS}.stage.invalidate?.();`;

  // The run `solved`'s level that is solved: 10 by 7 by 5 cells of 10 nm from (-50, -35, -25) nm, saved every 0.25 s from
  // 0 to 1 s, linear between saved times with a largest gap of 0.25 s, with a medium that leaves some cells out and a
  // mask. Its slice across z at 0 crosses the middle layer of cells. Places at the cells' middles, four rows of five.
  const SOLVED = `package=${GRID_PACKAGE}&field=solved-level%3Bacross%3Dz%3Bat%3D0`;
  const middles = [-45, -25, -5, 15, 35].flatMap((x) => [-30, -10, 10, 30].map((y) => [x, y, 0]));

  // ---- 1. The slice: each cell in its own value's colour at level 0, the reader's; no value (the look of no value) where
  // the medium is left out or the mask is 0; nothing drawn outside the grid.
  await open(`${SOLVED}&time=0.25`);
  const cellPixels = [];
  for (const place of middles) cellPixels.push(await gridPixel(0, place));
  const valuedCells = cellPixels.filter((found) => found.value !== null), blankCells = cellPixels.filter((found) => found.value === null);
  const slicesRead = () => cellPixels.every((found) => (found.value !== null ? valued(found) : blanked(found)));
  check("grids: 1. the slice at a saved time: each cell's pixel the scale's colour of the reader's own value at level 0, and the look of no value where the reader gives none (the medium left out, or masked)", valuedCells.length >= 10 && blankCells.length >= 1 && blankCells.every((found) => ["not_present", "masked"].includes(found.why)) && slicesRead() && (await drawn())[0].grid.factor === 1, JSON.stringify({ valued: valuedCells.length, blank: blankCells.map((found) => found.why), wrong: cellPixels.filter((found) => !(found.value !== null ? valued(found) : blanked(found))).slice(0, 3) }));
  const blankRead = async () => {
    const found = [];
    for (const place of middles) found.push(await gridPixel(0, place));
    return found.every((one) => (one.value !== null ? valued(one) : blanked(one)));
  };
  await caught("a value drawn where the medium is left out or the mask is 0 (every place given to the card as valid)", blankRead, `(() => { const source = ${LENS}.arms[0].scene.field.source; source.realUpload = source.upload; source.upload = function (slot, found, ...more) { return source.realUpload.call(this, slot, { ...found, valid: new Uint8Array(found.valid.length).fill(1), values: found.values.map((v) => (Number.isFinite(v) ? v : 0)) }, ...more); }; ${redraw} })()`, `(() => { const source = ${LENS}.arms[0].scene.field.source; source.upload = source.realUpload; ${redraw} })()`);
  // Outside the grid (6 nm past its face at x = 50 nm, on the slice's plane) nothing of the field is drawn.
  const outsideRead = async () => {
    const found = await gridPixel(0, [56, 0, 0]);
    return found.status === "unavailable" && found.why === "outside_grid" && near(found.pixel, found.bare, 1);
  };
  check("grids: 1. outside the grid nothing is drawn: a place 6 nm past its face shows what stands there without the field", await outsideRead(), JSON.stringify(await gridPixel(0, [56, 0, 0])));
  await caught("a slice drawn past the grid's face", outsideRead, `(() => { const guest = ${LENS}.arms[0].scene.field, slice = guest.drawings.get("slice"); slice.realLay = slice.polygon.lay.bind(slice.polygon); slice.polygon.lay = (polygon, base) => slice.realLay(polygon && polygon.map((p) => [p[0] > 0 ? p[0] + 20 : p[0], p[1], p[2]]), base); ${LENS}.fieldChanged({ moved: true }); })()`, `(() => { const slice = ${LENS}.arms[0].scene.field.drawings.get("slice"); slice.polygon.lay = slice.realLay; ${LENS}.fieldChanged({ moved: true }); })()`);
  // Cells are not blended: two places in one cell, 4 nm either side of its middle along x, each its cell's own colour.
  const oneCell = async () => {
    const a = await gridPixel(0, [-29, -10, 0]), b = await gridPixel(0, [-21, -10, 0]);
    return valued(a) && valued(b) && a.value === b.value && near(a.pixel, b.pixel, 1);
  };
  check("grids: 1. each cell drawn in one colour, nothing blended between cells: 4 nm either side of a cell's middle, the same pixel, its own value's", await oneCell());
  await caught("cells blended between their middles (the shader's rule for nodes given to cells)", oneCell, `(() => { ${LENS}.arms[0].scene.field.source.uniforms.uSpGridMode.value = 2; ${LENS}.stage.invalidate?.(); })()`, `(() => { ${LENS}.arms[0].scene.field.source.uniforms.uSpGridMode.value = 0; ${LENS}.stage.invalidate?.(); })()`);
  // A texture's filter left at the card's own (linear) would blend what it samples; the view samples none: it reads each
  // value by its index (texelFetch), so that the filter set to linear on both rows' textures changes no pixel, and the
  // rule that could blend (the shader's, by the grid's `between`) is what the row above holds with its plant.
  const filtered = async (linear) => {
    await evaluate(`(() => { const lens = ${LENS}; for (const held of lens.arms[0].scene.field.source.textures.filter(Boolean)) { held.texture.minFilter = held.texture.magFilter = ${linear} ? 1006 : 1003; held.texture.needsUpdate = true; } lens.stage.invalidate?.(); return true; })()`);
    await atRest();
    const found = [];
    for (const place of [[-29, -10, 0], [-21, -10, 0], [-25, -14, 0], [-25, -6, 0]]) found.push((await gridPixel(0, place)).pixel);
    return found;
  };
  const nearest = await filtered(false), linear = await filtered(true);
  await filtered(false);
  check("grids: 1. a texture's filter set to the card's linear changes no pixel: each value is read by its index, never through the filter", same(nearest, linear), JSON.stringify({ nearest, linear }));
  // The slice moved to another layer (z = -20 nm), across x (at x = -25 nm) and turned 30 degrees: each a new read of its
  // own slab (or the whole box, turned), each pixel the reader's own value there.
  const movedRead = async (places) => {
    const found = [];
    for (const place of places) found.push(await gridPixel(0, place));
    return { ok: found.filter((one) => one.value !== null).length >= 3 && found.every((one) => (one.value !== null ? valued(one) : blanked(one))), key: (await drawn())[0].grid.key, wrong: found.filter((one) => !(one.value !== null ? valued(one) : blanked(one))).slice(0, 2) };
  };
  await open(`package=${GRID_PACKAGE}&field=solved-level%3Bacross%3Dz%3Bat%3D-20&time=0.25`);
  const lowLayer = await movedRead([-45, -25, -5, 15, 35].flatMap((x) => [-30, 10].map((y) => [x, y, -20])));
  await open(`package=${GRID_PACKAGE}&field=solved-level%3Bacross%3Dx%3Bat%3D-25&time=0.25`);
  const acrossX = await movedRead([-30, -10, 10, 30].flatMap((y) => [-20, 0, 20].map((z) => [-25, y, z])));
  await open(`package=${GRID_PACKAGE}&field=solved-level%3Bacross%3Dz%3Bat%3D0%3Bturn%3D30&time=0.25`);
  const turnedPlaces = await evaluate(`(() => { const guest = ${LENS}.arms[0].scene.field, n = guest.sliceNormal, p = guest.slicePoint; return [-35, -15, 5, 25].flatMap((x) => [-20, 0, 20].map((y) => [x, y, p[2] - (n[0] * (x - p[0]) + n[1] * (y - p[1])) / n[2]])).filter((q) => Math.abs(q[2]) < 24); })()`);
  const turned = await movedRead(turnedPlaces);
  check("grids: 1. the slice moved to another layer, across x, and turned 30 degrees: each read anew, each pixel the reader's own value there", lowLayer.ok && acrossX.ok && turned.ok && new Set([lowLayer.key, acrossX.key, turned.key]).size === 3 && turned.key.includes("|null|"), JSON.stringify({ lowLayer, acrossX, turned }));
  await picture("spatial-grid-slice-turned");
  await open(`${SOLVED}&time=0.25`);
  await picture("spatial-grid-slice");

  // ---- 2. Between two saved times, by the track's policy: linear within its largest gap, blended on the card, the
  // reader's own blend at each place; the card says the two saved times.
  await seek(0.375);
  const blended = [];
  for (const place of middles.slice(0, 8)) blended.push(await gridPixel(0, place));
  const blendState = (await drawn())[0].grid, blendWords = (await nowAt())[0] ?? "";
  check("grids: 2. between two saved times the slice is the reader's own blend by the track's policy (linear, 0.25 s apart, within its largest gap), and the card says the two saved times", blended.filter((found) => found.value !== null).length >= 4 && blended.every((found) => (found.value !== null ? valued(found) && found.status === "interpolated" : blanked(found))) && blendState.how === "interpolated" && blendState.u === 0.5 && blendWords.includes("blended between its saved times 0.25 s and 0.5 s by the track's policy"), JSON.stringify({ blendState, blendWords, wrong: blended.filter((found) => !(found.value !== null ? valued(found) : blanked(found))).slice(0, 2) }));
  // Past the largest gap (the variant `gapped`: 0.2 s) there is no value between two saved times.
  await open(`package=${gridPackage("gapped")}&field=solved-level%3Bacross%3Dz%3Bat%3D0&time=0.375`);
  const gapRead = async () => {
    const found = [];
    for (const place of middles.slice(0, 8)) found.push(await gridPixel(0, place));
    const state = (await drawn())[0].grid;
    return found.every((one) => blanked(one) && one.why === "gap") && state.status === "none" && state.why === "gap";
  };
  check("grids: 2. past the track's largest gap there is no value between two saved times: the slice in the look of no value, and the reader says why", await gapRead(), JSON.stringify({ state: (await drawn())[0].grid, words: (await nowAt())[0] }));
  await caught("a value between two saved times past the largest gap (the earlier saved time held)", gapRead, `(() => { const source = ${LENS}.arms[0].scene.field.source; source.realWant = source.want; source.want = function (epoch, time, side) { const found = source.realWant.call(this, epoch, time, side); return found.status === "none" && found.why === "gap" ? source.wantAt(epoch, found.sampleTime, "at", {}) : found; }; ${redraw} })()`, `(() => { const source = ${LENS}.arms[0].scene.field.source; source.want = source.realWant; ${redraw} })()`);
  // Kept at its saved samples only (the variant `sampled`): between two saved times the picture keeps the earlier one,
  // the reader's value then, and the legend and the card say the time it was saved at.
  await open(`package=${gridPackage("sampled")}&field=solved-level%3Bacross%3Dz%3Bat%3D0&time=0.375`);
  const keptRead = async () => {
    const found = [];
    for (const place of middles.slice(0, 8)) found.push(await gridPixel(0, place, { time: 0.25 }));
    const state = (await drawn())[0].grid, words = (await legend()).note;
    return found.every((one) => (one.value !== null ? valued(one) : blanked(one))) && found.some((one) => one.value !== null) && state.shownAs === 0.25 && words.includes("Kept at its saved samples only, the field has no value between them: what is shown is as saved at 0.25 s.");
  };
  const probeKept = await evaluate(`${LENS}.arms[0].run.field("solved-level", [-25, -10, 0], 0.375, "at").why`);
  check("grids: 2. a field kept at its saved samples only stays on the screen as saved at 0.25 s, its values then, the legend saying that time; the reader gives no value between, and nothing is blended", (await keptRead()) && probeKept === "between_samples", JSON.stringify({ state: (await drawn())[0].grid, probeKept }));
  await caught("a field kept at its saved samples drawn with its next saved time's values", keptRead, `(async () => { const run = ${LENS}.arms[0].run; await run.prepareField("solved-level", 0.5, { side: "at", level: 0 }); const a = run.fieldRows("solved-level", 0.25, "at"), b = run.fieldRows("solved-level", 0.5, "at"); run.realRow = run.fieldRow; run.fieldRow = (id, segment, row, more) => (segment === a.segment && row === a.rows[0] ? run.realRow(id, b.segment, b.rows[0], more) : run.realRow(id, segment, row, more)); ${redraw} return true; })()`, `(() => { const run = ${LENS}.arms[0].run; run.fieldRow = run.realRow; ${redraw} return true; })()`);

  // ---- 3. Nodes: linear ones blended between the eight about a place, as the reader blends them; nodes known at their
  // node only (the variant `apart`) each drawn about its node, nothing blended, and the reader gives no value between.
  // On a scale of 2 to 14 set by hand (the fixture's first member rises by 1 to 3 a node here, its second is near 100).
  await open(`package=${GRID_PACKAGE}&field=node-level%3Bacross%3Dz%3Bat%3D0%3Bends%3D2%3A14&time=0.25`);
  const linearNodes = [];
  for (const place of [[-30, -20, 0], [-10, 0, 0], [10, 20, 0], [25, -5, 0]]) linearNodes.push(await gridPixel(0, place));
  const nodeOf = await gridPixel(0, [-20, -10, 0]), between = linearNodes[0];
  check("grids: 3. linear nodes are blended between the nodes about each place: each pixel the reader's own blend there, told from its nearest node's", linearNodes.every(valued) && linearNodes.every((found) => found.status === "saved") && !near(between.pixel, nodeOf.wanted) && (await legend()).note.includes("Between nodes the run says the field is linear"), JSON.stringify(linearNodes.map((found) => ({ pixel: found.pixel, wanted: found.wanted, value: found.value }))));
  // On a scale of 2 to 14 set by hand (the fixture's first member rises by 2 a node along x here, its second is near 100).
  await open(`package=${gridPackage("apart")}&field=node-level%3Bacross%3Dz%3Bat%3D0%3Bends%3D2%3A14&time=0.25`);
  const nodeAbout = async () => {
    const node = await gridPixel(0, [0, 10, 0]), left = await gridPixel(0, [-8, 10, 0]), right = await gridPixel(0, [8, 10, 0]);
    return valued(node) && near(left.pixel, node.wanted) && near(right.pixel, node.wanted) && left.why === "between_nodes" && right.why === "between_nodes";
  };
  check("grids: 3. nodes known at their node only are not blended: 8 nm either side of a node, its own value's colour, and the reader gives none between nodes", (await nodeAbout()) && (await legend()).note.includes("A value kept at its nodes only is known at its node and nowhere else"));
  await caught("nodes known at their node only blended between them", nodeAbout, `(() => { ${LENS}.arms[0].scene.field.source.uniforms.uSpGridMode.value = 2; ${LENS}.stage.invalidate?.(); })()`, `(() => { ${LENS}.arms[0].scene.field.source.uniforms.uSpGridMode.value = 1; ${LENS}.stage.invalidate?.(); })()`);

  // ---- 4. The level read: level 0 by default at this size; a coarser one when the visitor asks, each pixel the reader's
  // own value at that level, and the legend and the card say it is the packager's mean, never the recording. The scale's
  // ends stay level 0's, from the chunks (RunView.fieldRange at level 0), whichever level is drawn.
  await open(`${SOLVED}&time=0.25`);
  const ends0 = await evaluate(`(() => { const r = ${LENS}.arms[0].run.fieldRange("solved-level", { level: 0 }), r1 = ${LENS}.arms[0].run.fieldRange("solved-level", { level: 1 }); return [r.low, r.high, r1.low, r1.high]; })()`);
  await chooseOn("Level read", "2");
  const coarse = [];
  for (const place of middles.slice(0, 10)) coarse.push(await gridPixel(0, place));
  const coarseRead = async () => {
    const state = (await drawn())[0].grid, words = (await legend()).note, card = (await nowAt())[0] ?? "";
    return state.factor === 2 && words.includes("Read at the packager's level of factor 2: each value the mean of the saved values of 2 by 2 by 2 cells, never the recording: the visitor's choice.") && card.includes("read at the packager's level of factor 2");
  };
  check("grids: 4. a coarser level asked for is drawn as the reader gives it (each pixel its value at level 1), and the legend and the card say it is the packager's mean of 2 by 2 by 2 cells, never the recording", coarse.filter((found) => found.value !== null).length >= 4 && coarse.every((found) => (found.value !== null ? valued(found) && found.level === 1 : blanked(found))) && (await coarseRead()) && (await address()).includes("factor=2"), JSON.stringify({ state: (await drawn())[0].grid, address: await address(), wrong: coarse.filter((found) => !(found.value !== null ? valued(found) : blanked(found))).slice(0, 2) }));
  await caught("a coarser level drawn and said to be level 0", coarseRead, `(() => { const source = ${LENS}.arms[0].scene.field.source; source.realDraw = source.draw; source.draw = function (wanted) { const state = source.realDraw.call(this, wanted); this.factor = 1; return state; }; ${LENS}.fieldChanged(); })()`, `(() => { const source = ${LENS}.arms[0].scene.field.source; source.draw = source.realDraw; ${LENS}.fieldChanged(); })()`);
  const endsRead = async () => {
    const found = await evaluate(`(() => { const f = ${F}.found; return [f.low, f.high, ${LENS}.chrome().legend.scale?.said ?? ""]; })()`);
    return found[0] === ends0[0] && found[1] === ends0[1] && found[2].includes("saved at level 0") && found[2].includes("whichever level is drawn");
  };
  check("grids: 4. the scale's ends are level 0's least and most, read from the chunks, while level 1 is drawn, and the legend says so", (await endsRead()) && !(ends0[2] === ends0[0] && ends0[3] === ends0[1]), JSON.stringify({ ends0, said: (await legend()).scale }));
  await caught("the scale's ends taken from the level drawn", endsRead, `(() => { const run = ${LENS}.arms[0].run; run.realRange = run.fieldRange; run.fieldRange = (id, more = {}) => run.realRange(id, { ...more, level: Math.round(Math.log2(${LENS}.arms[0].scene.field.source.factor)) }); ${LENS}.fields.prepare(); ${LENS}.fieldChanged(); })()`, `(() => { const run = ${LENS}.arms[0].run; run.fieldRange = run.realRange; ${LENS}.fields.prepare(); ${LENS}.fieldChanged(); })()`);
  await picture("spatial-grid-coarser");

  // ---- 5. Bricks read and awaited: a late read never paints over the playhead. With the reads made slow, the playhead
  // goes to 0.75 s (whose rows are not held) and at once back to 0.5 s (whose are): once every read has ended, the picture
  // is 0.5 s's, each pixel the reader's own then.
  await open(`${SOLVED}&time=0.5`);
  const away = [0.75, 1, 0.25];
  let round = 0;
  const lateRead = async () => {
    const far = away[round++ % away.length];
    // The store's own hook slows each read (the reader's `store.delay`), so that a read ends after the playhead moved on.
    await evaluate(`(() => { const store = ${LENS}.arms[0].run.store; store.delay = () => new Promise((done) => setTimeout(done, 1200)); ${LENS}.seek(${far}, "at"); ${LENS}.seek(0.5, "at"); return true; })()`);
    await atRest();
    await until(`!${F}.busy`, 20000);
    await evaluate(`(() => { ${LENS}.arms[0].run.store.delay = null; return true; })()`);
    await atRest();
    const state = (await drawn())[0].grid, found = [];
    for (const place of middles.slice(0, 6)) found.push(await gridPixel(0, place));
    return state.sampleTime === 0.5 && state.status === "drawn" && found.every((one) => (one.value !== null ? valued(one) : blanked(one)));
  };
  check("grids: 5. a read that ends after the playhead has moved on is never painted: the picture is the playhead's time, each pixel the reader's own then", await lateRead());
  await caught("a read painted when it ends, whatever the playhead (the time it was asked for)", lateRead, `(() => { const guest = ${LENS}.arms[0].scene.field, source = guest.source; source.realRequest = source.request; guest.realOnRead = guest.onRead; guest.onRead = () => {}; source.request = function (wanted) { const read = source.realRequest.call(this, wanted); read.then(() => { this.key = null; this.textures.forEach((held) => held && (held.rowKey = null)); this.draw(wanted); ${LENS}.stage.invalidate?.(); }); return read; }; return true; })()`, `(() => { const guest = ${LENS}.arms[0].scene.field, source = guest.source; source.request = source.realRequest; guest.onRead = guest.realOnRead; ${redraw} return true; })()`);

  // ---- 6. The reader's budget: what is held stays flat over a long play. Played through the run three times, the
  // reader keeps no more than the playhead's rows each time, and the store holds no more on the third time than the first.
  await open(`${SOLVED}%3Bdrawn%3Dslice%2Bvolume&time=0`);
  const flatRead = async () => {
    // Nothing held to begin with: the store and the reader's kept set emptied, so that every row is read again.
    await evaluate(`(() => { const run = ${LENS}.arms[0].run, budget = run.store.budget; run.releaseField("solved-level", { budget: 0 }); run.releaseField("solved-level", { budget }); return true; })()`);
    const kept = [];
    for (let round = 0; round < 3; round += 1)
      for (const time of [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]) {
        await seek(time);
        kept.push(await evaluate(`(() => { const run = ${LENS}.arms[0].run; return [run.fieldHeld("solved-level").resources.length, run.store.held().bytes]; })()`));
      }
    const first = kept.slice(0, 9), last = kept.slice(18);
    return Math.max(...last.map((one) => one[0])) <= Math.max(...first.map((one) => one[0])) && Math.max(...last.map((one) => one[1])) <= Math.max(...first.map((one) => one[1])) && Math.max(...kept.map((one) => one[0])) < 3 * Math.min(...kept.map((one) => one[0]).filter(Boolean));
  };
  check("grids: 6. what the reader keeps for the field stays flat over a long play: the rows no longer needed are let go", await flatRead());
  await caught("rows no longer needed kept (nothing let go)", flatRead, `(() => { const run = ${LENS}.arms[0].run; run.realRelease = run.releaseField; run.releaseField = () => {}; return true; })()`, `(() => { const run = ${LENS}.arms[0].run; run.releaseField = run.realRelease; return true; })()`);

  // ---- 7. The see-through volume: offered for a grid more than one layer deep; its opacity the picture's own and the
  // visitor's, said so, and no amount; nothing probed in it.
  await open(`package=${GRID_PACKAGE}&field=solved-level%3Bdrawn%3Dvolume&time=0.25`);
  const volumeRead = async () => {
    const l = await legend(), card = (await cardText(".sp-field-opacity output"))[0] ?? "";
    return (await drawn())[0].volume === true && l.items.includes("A see-through volume: how opaque is the picture's own, no amount") && /How opaque each value is drawn in the volume is the picture's own, [0-9.]+ for each nm of the line of sight, the visitor's to change: it is no amount, and no fog the run recorded\. Nothing is probed in a volume\./.test(l.note) && /^[0-9.]+ each nm: the picture's own$/.test(card);
  };
  check("grids: 7. the volume is drawn and offered on the card; the legend and the card say its opacity is the picture's own, the visitor's to change, and no amount", (await volumeRead()) && (await evaluate(`Boolean(${ROOT_}.querySelector(".sp-field-volume"))`)), JSON.stringify({ legend: await legend(), card: await cardText(".sp-field-opacity output") }));
  await caught("a volume's opacity said as an amount", volumeRead, `(() => { const lens = ${LENS}; lens.realChrome = lens.chrome; lens.chrome = function () { const c = lens.realChrome.call(this); if (c.legend?.note) c.legend.note = { ...c.legend.note, text: c.legend.note.text.map((line) => line.replace(/is the picture's own, ([0-9.]+) for each nm of the line of sight, the visitor's to change: it is no amount, and no fog the run recorded/, "is $1 uM for each nm of the line of sight: the amount of the medium along it")) }; return c; }; return true; })()`, `(() => { const lens = ${LENS}; lens.chrome = lens.realChrome; return true; })()`);
  // The visitor's opacity: the slider sets it, the picture follows, and the address carries it.
  const volumeShot = () => evaluate(`(() => { const lens = ${LENS}, gl = lens.stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, out = new Uint8Array(w * h * 4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); let a = 0; for (let k = 0; k < out.length; k += 1) a = (a + out[k] * (k % 7 + 1)) % 4294967291; return a; })()`);
  const thin = await volumeShot();
  await evaluate(`(() => { const input = ${ROOT_}.querySelector(".sp-field-opacity input"); input.value = "0.2"; input.dispatchEvent(new Event("input")); input.dispatchEvent(new Event("change")); })()`);
  await atRest();
  const thick = await volumeShot();
  check("grids: 7. the visitor's opacity changes the picture, and the address carries it", thin !== thick && (await address()) === "solved-level;drawn=volume;opacity=0.2", JSON.stringify({ address: await address() }));
  const middle = await screenOf(0, [-20, 0, 0]);
  await pressAt(middle);
  check("grids: 7. nothing is probed in a volume: a press on it chooses no place of the field", !/^spatial-field:/.test((await evaluate(`${VIEWER}.state.selected`)) ?? ""));
  await picture("spatial-grid-volume");

  // ---- 8. The level surface: along cell faces for cells, marched on the card; the probe's march on the processor, by
  // the same rule from the same 32-bit numbers, meets it where the card draws it and nowhere else.
  await open(`package=${GRID_PACKAGE}&field=solved-level%3Bdrawn%3Dlevel%3Bvalue%3D1.5&time=0.25`);
  const marched = await evaluate(`(() => {
    const lens = ${LENS}, arm = lens.arms[0], guest = arm.scene.field, level = guest.drawings.get("level"), V3 = lens.root.position.constructor;
    const hidden = [], under = (o) => { for (let p = o; p; p = p.parent) if (p === guest.group) return true; return false; };
    lens.stage.scene.traverse((o) => { if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible && !under(o)) (hidden.push(o), (o.visible = false)); });
    lens.stage.draw();
    const gl = lens.stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, shown = new Uint8Array(w * h * 4), bare = new Uint8Array(w * h * 4);
    lens.stage.renderer.setRenderTarget(null);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, shown);
    guest.group.visible = false;
    lens.stage.draw();
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bare);
    guest.group.visible = true;
    for (const o of hidden) o.visible = true;
    lens.stage.invalidate?.();
    const eye = level.marched.uniforms.uSpEye.value, grid = guest.epoch.grid, out = { both: 0, neither: 0, cardOnly: 0, marchOnly: 0, offFace: 0 };
    // Over the grid's box on the screen: its eight corners' least and most, 24 places each way.
    const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((c) => new V3(...[0, 1, 2].map((a) => ((c >> a) & 1 ? grid.low[a] + grid.shape[a] * grid.spacing[a] : grid.low[a]) - guest.base[a])).applyMatrix4(guest.group.matrixWorld).project(lens.stage.camera));
    const xs = corners.map((c) => ((c.x + 1) / 2) * w), ys = corners.map((c) => ((c.y + 1) / 2) * h), x0 = Math.max(1, Math.min(...xs)), x1 = Math.min(w - 2, Math.max(...xs)), y0 = Math.max(1, Math.min(...ys)), y1 = Math.min(h - 2, Math.max(...ys));
    for (let j = 0; j < 24; j += 1)
      for (let i = 0; i < 24; i += 1) {
        const x = Math.round(x0 + ((i + 0.5) / 24) * (x1 - x0)), y = Math.round(y0 + ((j + 0.5) / 24) * (y1 - y0)), n = 4 * (y * w + x);
        const card = Math.abs(shown[n] - bare[n]) + Math.abs(shown[n + 1] - bare[n + 1]) + Math.abs(shown[n + 2] - bare[n + 2]) > 6;
        const point = new V3((x / w) * 2 - 1, (y / h) * 2 - 1, 0.5).unproject(lens.stage.camera);
        const id = guest.probeLevel(point, eye), at = id ? id.split(":").pop().split(",").map(Number) : null;
        if (card && at) out.both += 1;
        else if (!card && !at) out.neither += 1;
        else if (card) out.cardOnly += 1;
        else out.marchOnly += 1;
        if (at && ![0, 1, 2].some((a) => Math.abs((at[a] - grid.low[a]) / grid.spacing[a] - Math.round((at[a] - grid.low[a]) / grid.spacing[a])) < 1e-6)) out.offFace += 1;
      }
    return { ...out, kind: level.found.kind };
  })()`);
  check("grids: 8. the level surface of cells is marched along cell faces, and the probe's march meets it at the pixels the card draws it and at no other (at most 4 of 576 over the grid's box, at an edge)", marched.kind === "march" && marched.both >= 20 && marched.cardOnly + marched.marchOnly <= 4 && marched.offFace === 0 && (await legend()).items.some((item) => item.includes("a level surface, along cell faces")), JSON.stringify(marched));
  await picture("spatial-grid-level");

  // ---- 9. The probe: a press on the slice gives what the reader answers at level 0, whichever level is drawn: the value
  // with its unit, the place, the cell, the saved time or the blend, the level, the origin.
  await open(`${SOLVED}%3Bfactor%3D2&time=0.375`);
  await evaluate(`(() => { ${LENS}.arms[0].run.store.delay = () => new Promise((done) => setTimeout(done, 2500)); return true; })()`);
  // Pressed, and the panel read at once, without waiting for the page to rest (the probe's read is its own, not the view's).
  const at = await screenOf(0, [-25, -10, 0]);
  for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
  await until(`Boolean(${ROOT_}.querySelector("cells-panel .facts dt"))`, 10000);
  const whileRead = await panelFacts();
  await until(`(${ROOT_}.querySelector("cells-panel .facts")?.textContent ?? "").includes("Level 0, the values as saved")`, 20000).catch(() => {});
  await evaluate(`(() => { ${LENS}.arms[0].run.store.delay = null; return true; })()`);
  const probed = await evaluate(`${VIEWER}.state.selected`), probe = await panelFacts();
  check("grids: 9. while level 0's brick is on its way the probe gives the coarser level's value, said to be the packager's mean, and that level 0 is being read", /Level 0 is being read: this is the packager's level of factor 2, a mean over its saved cells, never the recording/.test(whileRead.facts["Its value"] ?? "") && /factor 2/.test(whileRead.facts["The level read"] ?? ""), JSON.stringify(whileRead.facts));
  const probedAt = /^spatial-field:solved:solved-level:([^,]+),([^,]+),([^,]+)$/.exec(probed ?? "");
  const exact = probedAt ? await evaluate(`${LENS}.arms[0].run.field("solved-level", [${probedAt.slice(1, 4).join(",")}], 0.375, "at", { level: 0 })`) : null;
  check("grids: 9. a press on the slice probes it at level 0 while level 1 is drawn: the reader's value in full with its unit, the place, the cell, the blend between two saved times, the level read and the origin", Boolean(exact) && exact.status === "interpolated" && probe.facts["Its value"]?.endsWith(` uM (as read, in full: ${exact.value})`) && probe.facts["Its cell"]?.includes(`(${[...exact.cells[0]].reverse().join(", ")})`) && probe.facts.When === "blended between its saved times 0.25 s and 0.5 s by the track's policy" && probe.facts["The level read"] === "Level 0, the values as saved" && probe.facts["Its origin"]?.length > 0, JSON.stringify({ probed, probe: probe.facts, exact }));
  await evaluate(`${VIEWER}.select("spatial-field:solved:solved-level:56,0,0")`);
  await atRest();
  const outsideProbe = await panelFacts();
  check("grids: 9. a place outside the grid has no value: the panel says so with the reader's reason", outsideProbe.facts["Its value"]?.endsWith("The reader's reason: outside_grid."), JSON.stringify(outsideProbe.facts));

  // ---- 10. A grid's epoch among a rule's: the run `switching` states its level by a rule until 0.5 s and on a grid after;
  // each is drawn in its time, the timeline marks the change, and the card and the legend say which.
  await open(`package=${GRID_PACKAGE}&field=level&time=0.25`);
  const ruled = { drawn: (await drawn())[1], words: (await nowAt()).find((line) => line.startsWith("Epoch")) ?? "" };
  await seek(0.75);
  const gridded = { drawn: (await drawn())[1], words: (await nowAt()).find((line) => line.startsWith("Epoch")) ?? "", legend: (await legend()).note };
  const switchMarks = await marks();
  check("grids: 10. a field by a rule, then on a grid: each drawn in its time, the card says which, the legend speaks of both, and the timeline marks the change at 0.5 s", ruled.drawn.grid?.status !== "drawn" && ruled.words.includes("uniform") && gridded.drawn.grid?.status === "drawn" && gridded.words.includes("on a grid of 4 by 3 by 2 cells") && gridded.legend.includes("and from its rule in an epoch given by one") && switchMarks.some(([time]) => time === "0.5"), JSON.stringify({ ruled, gridded: { ...gridded, legend: undefined }, switchMarks }));
  // In one space the field is drawn for the run that states it.
  await evaluate(`${LENS}.setSpace("one")`);
  await atRest();
  const oneSpace = (await drawn()).map((one) => one?.grid?.status ?? null);
  check("grids: 10. in one space the grid is drawn for the run that states it", oneSpace.includes("drawn"), JSON.stringify(oneSpace));

  // ---- 11. A quantity sampled from the field: coloured by it, the bodies share the field's one scale.
  await open(`${SOLVED}&time=0.25`);
  await chooseOn("Colour by", "level-met");
  const shared = await evaluate(`(() => { const lens = ${LENS}, track = lens.arms[0].run.tracks.get("level-met"); return { shares: lens.fields.shares(track), sampled: lens.fields.found.sampled?.id ?? lens.fields.found.sampled ?? null, ticks: lens.chrome().legend.scale?.ticks?.map((tick) => tick.text) ?? null }; })()`);
  check("grids: 11. the level each body met, sampled from the field, is coloured on the field's one scale", shared.shares === true && Boolean(shared.sampled), JSON.stringify(shared));

  // ---- 12. The field along a chosen body's path: as recorded where the run recorded it; worked out by the viewer, and
  // said to be, where it did not (the levels at the nodes, which no quantity is sampled from).
  await evaluate(`${LENS}.setSelection("spatial:solved:body-0")`);
  await atRest();
  const recordedOffer = await cardText(".sp-field-along");
  await open(`package=${GRID_PACKAGE}&field=node-level%3Balong%3Dbody-0&time=0.25`);
  await until(`[...${ROOT_}.querySelectorAll(".sp-field-along-chart figcaption")].some((caption) => / · /.test(caption.textContent))`, 20000).catch(() => {});
  const worked = await cardText(".sp-field-along");
  check("grids: 12. a body's path: where the run records what it met, that is charted as recorded; where it does not, the field along its path is worked out by the viewer, charted apart and said to be", recordedOffer.some((words) => words.includes("as recorded")) && worked.some((words) => words.includes("Worked out by the viewer, not recorded") && words.includes("along Body 0's path")) && (await address()) === "node-level;along=body-0", JSON.stringify({ recordedOffer, worked, address: await address() }));

  // ---- 13. The address carries the whole state: the way drawn, the level read, the opacity, the member.
  await open(`package=${GRID_PACKAGE}&field=node-level%3Bdrawn%3Dslice%2Bvolume%3Bopacity%3D0.05%3Bfactor%3D2%3Bmember%3Dm1&time=0.25`);
  const carried = { address: await address(), state: await evaluate(`[${F}.opacity, ${F}.factor, ${F}.member, [...${F}.drawn].join("+"), ${LENS}.arms[0].scene.field.source.member, ${LENS}.arms[0].scene.field.source.factor]`) };
  check("grids: 13. a link opens on the way drawn, the level read, the volume's opacity and the member it names, and the address carries them", same(carried.state, [0.05, 2, "m1", "slice+volume", 1, 2]) && carried.address === "node-level;drawn=slice+volume;opacity=0.05;factor=2;member=m1", JSON.stringify(carried));

  // ---- 14. On a phone's window in the dark theme: the grid's controls stand in the window, and the slice is the scale's
  // colour in that theme.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await open(`${SOLVED}%3Bdrawn%3Dslice%2Bvolume&time=0.25`);
  const darkCells = [];
  for (const place of middles.slice(0, 6)) darkCells.push(await gridPixel(0, place));
  await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
  await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
  await atRest();
  const seen = `(selector) => { const found = ${ROOT_}.querySelector(selector); if (!found) return false; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight; }`;
  const narrow = await evaluate(`(() => { const seen = ${seen}; return { drawn: seen(".sp-field-drawn"), volume: seen(".sp-field-volume"), opacity: seen(".sp-field-opacity"), level: seen(".sp-field-factor"), dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("grids: on a phone's window in the dark theme, the grid's controls stand in the window, and each cell of the slice is the scale's colour in that theme", Object.values(narrow).every(Boolean) && darkCells.every((found) => (found.value !== null ? valued(found) : blanked(found))), JSON.stringify({ narrow, wrong: darkCells.filter((found) => !(found.value !== null ? valued(found) : blanked(found))).slice(0, 2) }));
  await picture("spatial-grid-phone-card");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
}
