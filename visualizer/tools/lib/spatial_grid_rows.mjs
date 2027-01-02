// The browser check's rows of a field given on a grid (tools/check_spatial.mjs, which runs them on the card with the
// packages it serves; docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 14): the fixture `field-grid`, packed with
// bricks of 4 cells, and its variants (tools/lib/spatial_grid_packages.mjs). Each number a row holds the picture to is
// the reader's own (`run.field`, at the level the row names), and a colour is the scale's own for that number; a pixel is
// read with everything but the field hidden, so that no body stands in front of it. Every "never draw" row has a fault
// planted in the page, which it must catch, and then hold again with the fault taken away.
//
// Its own module, beside the check, so that the rows are read in one place: the check gives it its page, its waits and
// its `check`, and they run in its order, under its one browser.

import { GRID_PACKAGE, WRONG_ROW, gridPackage } from "./spatial_grid_packages.mjs";

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT }. */
export async function gridRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT } = t;
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`, F = `${LENS}.fields`;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  // The rows written for each cell's own value (before section 19.11 made the smooth way the view's own) open the solved
  // level with it, as they were written for (`between=cells`); `own` opens it as the view would.
  const cellsOwn = (query) => query.replace(/field=(solved-level(?:%3B[^&]*)?)/, (all, words) => (words.includes("between") ? all : `field=${words}%3Bbetween%3Dcells`));
  const open = async (query, { own = false } = {}) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${own ? query : cellsOwn(query)}` });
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
  const legend = () => evaluate(`(() => { const l = ${LENS}.chrome().legend; return { items: l.items.map((item) => item.label), swatches: l.items.map((item) => item.swatch), scale: l.scale ? { label: l.scale.label, unit: l.scale.unit, ticks: l.scale.ticks?.map((tick) => tick.text), said: l.scale.said } : null, note: [l.note?.text, l.note?.more].flat().filter(Boolean).join(" ") }; })()`);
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
  await caught("a value drawn where the medium is left out or the mask is 0 (every place given to the card as valid)", blankRead, `(() => { const run = ${LENS}.arms[0].run; run.realRow = run.fieldRow; run.fieldRow = (id, segment, row, more) => run.realRow(id, segment, row, { ...more, none: 0 }); ${redraw} })()`, `(() => { const run = ${LENS}.arms[0].run; run.fieldRow = run.realRow; ${redraw} })()`);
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

  // ---- 1b. A slice drawn smoothly between the cells' middles, the view's own (VIEWER_AND_PACKAGER.md, section 19.11): the
  // field opened with no word of how; at the face between two cells with values (in the slice's plane, at the cells' middle
  // across the other axis) the pixel is the scale's colour of the two cells' own values blended half and half, strictly
  // between them, as the view's own rule gives it on the processor; the legend says it is the picture's own and the card
  // offers each cell's own value; the address says nothing of it. Planted: the mosaic drawn while the legend says smooth.
  const smoothAt = (place, left, right) =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[0], guest = arm.scene.field, V3 = lens.root.position.constructor, hidden = [];
      const under = (o) => { for (let p = o; p; p = p.parent) if (p === guest.group) return true; return false; };
      lens.stage.scene.traverse((o) => { if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible && !under(o)) (hidden.push(o), (o.visible = false)); });
      lens.stage.scene.updateMatrixWorld(true);
      const p = new V3(${place[0]} - guest.base[0], ${place[1]} - guest.base[1], ${place[2]} - guest.base[2]).applyMatrix4(guest.group.matrixWorld).project(lens.stage.camera);
      const gl = lens.stage.renderer.getContext(), x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight), out = new Uint8Array(4);
      lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out);
      for (const o of hidden) o.visible = true;
      lens.stage.invalidate?.();
      const t = lens.timeOf(arm), of = (at) => arm.run.field(guest.field.field_id, at, t, lens.player.side, { level: 0, member: guest.source.member }).value ?? null;
      const mine = guest.source.valueAt([${place.join(",")}]), colour = mine === null ? null : lens.fields.scale.at(mine, [0, 0, 0]).map((v) => Math.round(v * 255));
      return { pixel: [out[0], out[1], out[2]], mine, colour, a: of([${left.join(",")}]), b: of([${right.join(",")}]) };
    })()`);
  const faces = [[-40, -10, 0], [-20, 10, 0], [0, -10, 0], [20, 10, 0], [-25, -15, 0], [15, 5, 0]].map((place, k) => (k < 4 ? [place, [place[0] - 5, place[1], 0], [place[0] + 5, place[1], 0]] : [place, [place[0], place[1] - 5, 0], [place[0], place[1] + 5, 0]]));
  const smoothRead = async () => {
    const found = [];
    for (const [place, left, right] of faces) found.push(await smoothAt(place, left, right));
    const blended = found.filter((one) => one.a !== null && one.b !== null && one.a !== one.b);
    return { found, ok: blended.length >= 3 && blended.every((one) => one.mine !== null && Math.abs(one.mine - (one.a + one.b) / 2) <= 1e-4 * Math.abs(one.b - one.a) + 1e-6 && near(one.pixel, one.colour)) };
  };
  await open(`package=${GRID_PACKAGE}&field=solved-level%3Bacross%3Dz%3Bat%3D0&time=0.25`, { own: true });
  const smoothNow = await smoothRead(), smoothWords = await legend(), smoothCard = await evaluate(`${ROOT_}.querySelector('select[aria-label="Between cells"]')?.value ?? null`);
  check("grids: 1b. a slice of cells is drawn smoothly between the cells' middles, the view's own: at the face between two cells the scale's colour of their own values blended half and half, as the view's rule gives it; the legend says it is the picture's own, the card offers each cell's own value, and the address says nothing of it", smoothNow.ok && smoothWords.note.includes("Between the cells' middles the slice is blended from the cells about each place: the picture's own") && smoothCard === "smooth" && !/between=/.test((await address()) ?? ""), JSON.stringify({ found: smoothNow.found.slice(0, 3), card: smoothCard, address: await address() }));
  await caught("the mosaic drawn while the legend says the slice is blended", async () => (await smoothRead()).ok, `(() => { for (const arm of ${LENS}.arms) { const source = arm.scene.field?.source; if (!source) continue; source.keptMode = source.modeFor; source.modeFor = (grid) => (grid.values_at === "cell" ? 0 : source.keptMode(grid)); } ${LENS}.show(true); return true; })()`, `(() => { for (const arm of ${LENS}.arms) { const source = arm.scene.field?.source; if (!source?.keptMode) continue; source.modeFor = source.keptMode; delete source.keptMode; } ${LENS}.show(true); return true; })()`);
  await chooseOn("Between cells", "cells");
  check("grids: 1b. each cell its own value is one choice away: “Between cells” set to the cells' own draws the face between two cells in one cell's colour, and the address carries it", (await address()) === "solved-level;at=0;between=cells" && !(await smoothRead()).ok, JSON.stringify({ address: await address() }));
  await picture("spatial-grid-smooth");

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
  // goes to 0.75 s (whose rows are let go of first, as the rows either side of a playhead at rest are read: RowsAhead) and
  // at once back to 0.5 s (whose are held): once every read has ended, the picture
  // is 0.5 s's, each pixel the reader's own then.
  await open(`${SOLVED}&time=0.5`);
  const away = [0.75, 1, 0.25];
  let round = 0;
  const lateRead = async () => {
    const far = away[round++ % away.length];
    // The store's own hook slows each read (the reader's `store.delay`), so that a read ends after the playhead moved on.
    await evaluate(`(() => { const run = ${LENS}.arms[0].run, store = run.store, filesAt = (time) => run.fieldNeeds("solved-level", time, { side: "at", level: 0, box: null }).resources; store.delay = () => new Promise((done) => setTimeout(done, 1200)); const own = filesAt(0.5); for (const name of filesAt(${far})) if (!own.includes(name)) store.release(name); ${LENS}.seek(${far}, "at"); ${LENS}.seek(0.5, "at"); return true; })()`);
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
  // reader keeps no more than the playhead's rows and those read ahead of it each time, and the store holds no more on the
  // third time than the first.
  await open(`${SOLVED}%3Bdrawn%3Dslice%2Bvolume&time=0`);
  const flatRead = async () => {
    // Nothing held to begin with: the store and the reader's kept set emptied, so that every row is read again.
    await evaluate(`(() => { const run = ${LENS}.arms[0].run, budget = run.store.budget; run.releaseField("solved-level", { budget: 0 }); run.releaseField("solved-level", { budget }); return true; })()`);
    const kept = [];
    for (let round = 0; round < 3; round += 1)
      for (const time of [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]) {
        await seek(time);
        kept.push(await evaluate(`(() => { const run = ${LENS}.arms[0].run; const held = run.fieldHeld("solved-level").resources, source = ${LENS}.arms[0].scene.field.source, wanted = new Set([...source.ahead.names, ...source.ahead.coming.keys()]); source.keeps(source.want(${LENS}.arms[0].scene.field.epoch, ${time}, "at"), wanted); return [held.length, run.store.held().bytes, held.filter((name) => !wanted.has(name)).length]; })()`));
      }
    const first = kept.slice(0, 9), last = kept.slice(18);
    return kept.every((one) => one[2] === 0) && Math.max(...last.map((one) => one[0])) <= Math.max(...first.map((one) => one[0])) && Math.max(...last.map((one) => one[1])) <= Math.max(...first.map((one) => one[1])) && Math.max(...kept.map((one) => one[0])) < 3 * Math.min(...kept.map((one) => one[0]).filter(Boolean));
  };
  check("grids: 6. what the reader keeps for the field stays flat over a long play: the rows no longer needed are let go", await flatRead());
  await caught("rows no longer needed kept (nothing let go)", flatRead, `(() => { const run = ${LENS}.arms[0].run; run.realRelease = run.releaseField; run.releaseField = (id, options = {}) => (options.keep ? undefined : run.realRelease(id, options)); return true; })()`, `(() => { const run = ${LENS}.arms[0].run; run.releaseField = run.realRelease; return true; })()`);

  // ---- 7. The see-through volume: offered for a grid more than one layer deep; its opacity the picture's own and the
  // visitor's, said so, and no amount; nothing probed in it.
  await open(`package=${GRID_PACKAGE}&field=solved-level%3Bdrawn%3Dvolume&time=0.25`);
  const volumeRead = async () => {
    const l = await legend(), card = (await cardText(".sp-field-opacity output"))[0] ?? "";
    return (await drawn())[0].volume === true && l.items.includes("Water that clears: as opaque as its level to a power, the picture's own, no amount") && l.swatches.includes("sp-field-water") && !l.swatches.includes("sp-field-volume") && /How opaque each value is drawn in the volume is the picture's own, [0-9.]+ for each nm of the line of sight, the visitor's to change: it is no amount, and no fog the run recorded\. Nothing is probed in a volume\./.test(l.note) && /^[0-9.]+ each nm: the picture's own$/.test(card);
  };
  check("grids: 7. the volume is drawn and offered on the card; the legend and the card say its opacity is the picture's own, the visitor's to change, and no amount", (await volumeRead()) && (await evaluate(`Boolean(${ROOT_}.querySelector(".sp-field-volume"))`)), JSON.stringify({ legend: await legend(), card: await cardText(".sp-field-opacity output") }));
  await caught("a volume's opacity said as an amount", volumeRead, `(() => { const lens = ${LENS}; lens.realChrome = lens.chrome; lens.chrome = function () { const c = lens.realChrome.call(this); if (c.legend?.note) c.legend.note = { ...c.legend.note, text: c.legend.note.text.map((line) => line.replace(/is the picture's own, ([0-9.]+) for each nm of the line of sight, the visitor's to change: it is no amount, and no fog the run recorded/, "is $1 uM for each nm of the line of sight: the amount of the medium along it")) }; return c; }; return true; })()`, `(() => { const lens = ${LENS}; lens.chrome = lens.realChrome; return true; })()`);
  // The visitor's opacity: the slider sets it, the picture follows, and the address carries it.
  const volumeShot = () => evaluate(`(() => { const lens = ${LENS}, gl = lens.stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, out = new Uint8Array(w * h * 4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); let a = 0; for (let k = 0; k < out.length; k += 1) a = (a + out[k] * (k % 7 + 1)) % 4294967291; return a; })()`);
  const thin = await volumeShot();
  await evaluate(`(() => { const input = ${ROOT_}.querySelector(".sp-field-opacity input"); input.value = "0.2"; input.dispatchEvent(new Event("input")); input.dispatchEvent(new Event("change")); })()`);
  await atRest();
  const thick = await volumeShot();
  check("grids: 7. the visitor's opacity changes the picture, and the address carries it", thin !== thick && (await address()) === "solved-level;drawn=volume;opacity=0.2;between=cells", JSON.stringify({ address: await address() }));
  const middle = await screenOf(0, [-20, 0, 0]);
  await pressAt(middle);
  check("grids: 7. nothing is probed in a volume: a press on it chooses no place of the field", !/^spatial-field:/.test((await evaluate(`${VIEWER}.state.selected`)) ?? ""));
  await picture("spatial-grid-volume");

  // ---- 7. Cells in a cloud (VIEWER_AND_PACKAGER.md, section 20.3): bodies inside a volume are seen, dimmed by the cloud
  // in front of them and by no more than the picture's limit of cloud over what stops it (OVER_BODY, 35%); before, a body
  // inside the cloud was drawn over it whole. Read on the whole picture's medium (32 bodies each drawn by its model, the
  // level on a grid four cells deep): its pixels with the cloud, without it, and with neither the cloud nor the bodies,
  // at one camera, what is thin (drawn over the cloud) left out of all three. A body's pixel dimmed past the limit is
  // rightly one of a body behind the box (seen through its whole column) or of a body's edge (the canvas smooths its
  // edges, the depth does not): a twentieth of them at most. On 13 December 2026: 0.4% to 0.7% with the limit, 14% without,
  // in the blue scale; 2.6% in the water's amber (section 20.10: a body behind the box, seen through the whole column of an
  // orange unlike its blue-grey, is changed by more).
  // Its hint's preset is drawn into the room the charts and a part's panel leave (VIEWER_AND_PACKAGER.md, section 18.28): at
  // 1440 by 900 a fifth of the window's size, its bodies' edges then most of their pixels. Read at 3200 by 1440, where that
  // room draws the picture at least as large on the screen (0.64 of 1440 pixels high) as the whole window of 1440 by 900 did.
  await page("Emulation.setDeviceMetricsOverride", { width: 3200, height: 1440, deviceScaleFactor: 1, mobile: false });
  await open("package=medium-models&body=rod-bacterium.ecoli&field=level%3Bdrawn%3Dvolume&time=1");
  const cloudOverBodies = async () => {
    const found = await evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, gl = stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      const shot = () => { stage.draw(); stage.renderer.setRenderTarget(null); const out = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); return out; };
      const volumes = [...lens.fields.guests.values()].map((guest) => guest.drawings.get("volume")).filter((volume) => volume?.mesh.visible);
      const bodies = lens.arms.flatMap((arm) => arm.scene.group.children.filter((child) => child !== arm.scene.field?.group && child.visible));
      const thin = [];
      lens.root.traverse((o) => (o.isLine || o.isPoints || o.userData?.thin) && o.visible && thin.push(o));
      for (const o of thin) o.visible = false;
      const cloud = shot();
      for (const volume of volumes) volume.mesh.visible = false;
      const bare = shot();
      for (const body of bodies) body.visible = false;
      const empty = shot();
      for (const body of bodies) body.visible = true;
      for (const volume of volumes) volume.mesh.visible = true;
      for (const o of thin) o.visible = true;
      stage.invalidate();
      let n = 0, dimmed = 0, over = 0;
      for (let k = 0; k < w * h; k += 1) {
        const i = 4 * k, own = Math.abs(bare[i] - empty[i]) + Math.abs(bare[i + 1] - empty[i + 1]) + Math.abs(bare[i + 2] - empty[i + 2]);
        if (own < 40) continue;
        n += 1;
        const by = Math.max(Math.abs(cloud[i] - bare[i]), Math.abs(cloud[i + 1] - bare[i + 1]), Math.abs(cloud[i + 2] - bare[i + 2]));
        if (by > 6) dimmed += 1;
        if (by > 0.35 * 255 + 8) over += 1;
      }
      return { volumes: volumes.length, models: lens.arms.filter((arm) => arm.scene?.body?.model?.cloud).length, body: n, dimmed, over };
    })()`);
    return { found, holds: found.volumes > 0 && found.models > 0 && found.body > 2000 && found.dimmed > 0.3 * found.body && found.over < 0.05 * found.body };
  };
  const overBodies = await cloudOverBodies();
  check("grids: 7. bodies inside a volume are seen, dimmed by the cloud in front of them and by no more than the picture's limit of cloud over what stops it", overBodies.holds, JSON.stringify(overBodies.found));
  const volumesOf = `[...${LENS}.fields.guests.values()].map((guest) => guest.drawings.get("volume")).filter(Boolean)`;
  await caught(
    "the cloud's march not stopping at the bodies (as before: a body inside the cloud drawn over it whole)",
    async () => (await cloudOverBodies()).holds,
    `(() => { const lens = ${LENS}; lens.realDepthNow = lens.cloudDepthNow; lens.cloudDepthNow = function () { lens.realDepthNow.call(this); for (const volume of ${volumesOf}) volume.stops(null); }; lens.stage.invalidate(); return true; })()`,
    `(() => { const lens = ${LENS}; delete lens.cloudDepthNow; delete lens.realDepthNow; lens.stage.invalidate(); return true; })()`
  );
  await caught(
    "no limit to the cloud over a body (the whole column in front of it)",
    async () => (await cloudOverBodies()).holds,
    `(() => { for (const volume of ${volumesOf}) { volume.realCamera = volume.box.onCamera; volume.box.onCamera = (camera) => { volume.realCamera(camera); volume.box.uniforms.uSpOverBody.value = 1; }; } ${LENS}.stage.invalidate(); return true; })()`,
    `(() => { for (const volume of ${volumesOf}) { volume.box.onCamera = volume.realCamera; delete volume.realCamera; } ${LENS}.stage.invalidate(); return true; })()`
  );
  await picture("spatial-grid-cloud-bodies");
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  await atRest();

  // ---- 7. Water that clears (VIEWER_AND_PACKAGER.md, section 20.10), on the same medium: how the field starts is read
  // from its first saved row (asked of the run's check right after the playhead's own) and gives the water its power;
  // the picture is still when still (the march's start jittered by the pixel alone: two pictures at rest are the same);
  // and close up the water is drawn thinner and less of it lies over a body. Planted: a start jittered at each picture;
  // the water as thick close up as from the whole box.
  const waterRead = async () => evaluate(`(() => {
    const lens = ${LENS}, run = lens.arms[0].run, guest = [...lens.fields.guests.values()][0], volume = guest?.drawings.get("volume"), times = run.fieldTimes("level");
    return { opening: guest?.opening ? { status: guest.opening.status, starts: guest.opening.starts, power: guest.opening.power } : null, power: volume?.power() ?? null, uniform: volume?.box.uniforms.uSpPower.value ?? null, loading: volume?.box.uniforms.uSpLoading.value ?? null, first: times?.status === "times" ? times.times[0] : null, asked: (run.firstWants ?? []).map((want) => want.time) };
  })()`);
  const water = await waterRead();
  check("grids: 7. a volume's water follows how its field starts: its first saved row asked of the check right after the playhead's, read, and the power drawn by", water.opening?.status === "read" && [2, 4].includes(water.opening.power) && water.power === water.opening.power && water.uniform === water.power && water.loading === 0 && water.asked.length > 1 && water.asked[1] === water.first, JSON.stringify(water));
  const twoPictures = (plant = "") => evaluate(`(() => {
    const lens = ${LENS}, stage = lens.stage, gl = stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const shot = () => { ${plant} stage.draw(); stage.renderer.setRenderTarget(null); const out = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); return out; };
    const a = shot(), b = shot();
    let differ = 0;
    for (let k = 0; k < a.length; k += 1) if (a[k] !== b[k]) differ += 1;
    return differ;
  })()`);
  const still = await twoPictures();
  check("grids: 7. a paused picture of a volume is still: two pictures at rest are the same", still === 0, JSON.stringify({ differ: still }));
  const boiled = await twoPictures(`for (const guest of lens.fields.guests.values()) { const u = guest.drawings.get("volume")?.box.uniforms; if (u) u.uSpOpacity.value *= 1 + 0.2 * Math.random(); }`);
  check("grids: a planted fault is caught: a volume's picture changing at each picture at rest", boiled > 0, JSON.stringify({ differ: boiled }));
  await evaluate(`(() => { for (const guest of ${LENS}.fields.guests.values()) guest.drawings.get("volume")?.lay(); ${LENS}.stage.invalidate(); return true; })()`);
  // ---- 7. The card's own filter in the volume's march (spatial_field_grid.js, spGridMarch, GridSource.cardBlends): one
  // picture either way. Each volume drawn twice at rest, its values blended by the card's filter and then by hand as the
  // slice's are: no pixel more than 2 levels of 255 apart, and at most one in 10,000 by 2. What is left is the filter's
  // own: it takes each value's weight in 256 steps (measured on 22 December 2026 on thirteen views of 5.2 million pixels
  // each: never more than 2, and by 2 at one pixel in 70,000 at most). On cells drawn smoothly at a saved time (this
  // medium) and between two (the fixture's run that is solved from 0.5 s), and on nodes blended between. Where a cell has
  // no value, and where each cell is drawn in its own value, the card is not asked. Planted: the half cell from a
  // texture's edge to its first value left out.
  const blendRead = () => evaluate(`(() => {
    const lens = ${LENS}, stage = lens.stage, gl = stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const guests = [...lens.fields.guests.values()].filter((guest) => guest.drawings.get("volume")?.mesh.visible && guest.epoch?.grid), ways = guests.map((guest) => guest.source.uniforms);
    const shot = () => { stage.draw(); stage.renderer.setRenderTarget(null); const out = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); return out; };
    const apart = (a, b) => { let most = 0, two = 0, any = 0; for (let k = 0; k < a.length; k += 4) { const d = Math.max(Math.abs(a[k] - b[k]), Math.abs(a[k + 1] - b[k + 1]), Math.abs(a[k + 2] - b[k + 2])); if (d > most) most = d; if (d) any += 1; if (d > 1) two += 1; } return { most, two, any }; };
    const filters = Boolean(gl.getExtension("OES_texture_float_linear")), card = shot(), asked = ways.map((u) => u.uSpGridCard.value);
    for (const u of ways) u.uSpGridCard.value = 0;
    const hand = shot();
    for (const guest of guests) guest.drawings.get("volume").mesh.visible = false;
    const bare = shot();
    for (const guest of guests) guest.drawings.get("volume").mesh.visible = true;
    ways.forEach((u, k) => (u.uSpGridCard.value = asked[k]));
    lens.stage.invalidate();
    return { filters, asked, mode: ways.map((u) => u.uSpGridMode.value), rows: ways.map((u) => 1 + u.uSpGridTwo.value), pixels: w * h, water: apart(hand, bare).any, ...apart(card, hand) };
  })()`);
  const blendHeld = (found) => found.asked.length > 0 && found.asked.every((one) => one === (found.filters ? 1 : 0)) && found.water > 2000 && found.most <= 2 && found.two <= found.pixels / 10000;
  const blends = { cells: await blendRead() };
  await caught(
    "the half cell from a texture's edge to its first value left out of the card's reads",
    async () => blendHeld(await blendRead()),
    `(() => { for (const { box: { material } } of ${volumesOf}) { material.keptShader = material.fragmentShader; material.fragmentShader = material.fragmentShader.replace("(g - vec3(uSpGridFrom)) / vec3(uSpGridSize)", "(g - 0.5 - vec3(uSpGridFrom)) / vec3(uSpGridSize)"); material.needsUpdate = true; } ${LENS}.stage.invalidate(); return true; })()`,
    `(() => { for (const { box: { material } } of ${volumesOf}) { material.fragmentShader = material.keptShader; delete material.keptShader; material.needsUpdate = true; } ${LENS}.stage.invalidate(); return true; })()`
  );
  const thinRead = async () => {
    const from = await evaluate(`(() => { const v = [...${LENS}.fields.guests.values()][0].drawings.get("volume"); ${LENS}.stage.draw(); return { ...v.thin }; })()`);
    await evaluate(`(() => { const lens = ${LENS}; lens.hints?.camera?.leave?.(); lens.stage.rig.instant = true; lens.stage.rig.setView({ distance: lens.stage.rig.distance * 0.2 }); lens.stage.invalidate(); return true; })()`);
    await atRest();
    const close = await evaluate(`(() => { const v = [...${LENS}.fields.guests.values()][0].drawings.get("volume"); ${LENS}.stage.draw(); return { ...v.thin }; })()`);
    await evaluate(`(() => { const lens = ${LENS}; lens.stage.rig.setView({ distance: lens.stage.rig.distance / 0.2 }); lens.stage.invalidate(); return true; })()`);
    await atRest();
    return { from, close, holds: close.near < from.near && close.near < 0.5 && close.overBody < from.overBody && close.most < from.most };
  };
  const thinner = await thinRead();
  check("grids: 7. close up the water is drawn thinner, and less of it lies over a body", thinner.holds, JSON.stringify(thinner));
  await caught(
    "the water as thick close up as from the whole box",
    async () => (await thinRead()).holds,
    `(() => { for (const v of ${volumesOf}) { v.realCamera = v.box.onCamera; v.box.onCamera = (camera) => { v.realCamera(camera); v.thin = { near: 1, most: 0.98, overBody: 0.35 }; v.box.uniforms.uSpMost.value = 0.98; v.box.uniforms.uSpOverBody.value = 0.35; }; } return true; })()`,
    `(() => { for (const v of ${volumesOf}) { v.box.onCamera = v.realCamera; delete v.realCamera; } return true; })()`
  );

  // ---- 7. From inside the box (section 20.10, item 5): the eye moved along its line of sight to the box's middle, the
  // water near the eye is thin and the water further off keeps its opaqueness, so the picture is still plainly the water's:
  // its pixels with the cloud and without it differ, on the mean, by at least a set amount. Planted: the water thinned
  // everywhere from inside (as the picture's span, measured from the box's middle, once thinned it).
  const insideRead = async () => {
    const found = await evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, gl = stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, v = [...lens.fields.guests.values()][0].drawings.get("volume");
      const m = v.mesh.matrixWorld, u = v.box.uniforms, lo = u.uSpBoxLow.value.clone().applyMatrix4(m), hi = u.uSpBoxHigh.value.clone().applyMatrix4(m), rig = stage.rig, cam = stage.camera;
      const middle = lo.clone().add(hi).multiplyScalar(0.5), was = { distance: rig.distance, target: rig.target.clone() };
      lens.hints?.camera?.leave?.();
      rig.instant = true;
      rig.target.copy(middle);
      rig.setView({ distance: 0.05 * lo.distanceTo(hi) });
      lens.update?.(0, lens.player.time);
      const shot = () => { stage.draw(); stage.renderer.setRenderTarget(null); const out = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); return out; };
      const bodies = lens.arms.flatMap((arm) => arm.scene.group.children.filter((child) => child !== arm.scene.field?.group && child.visible));
      for (const body of bodies) body.visible = false;
      const cloud = shot();
      v.mesh.visible = false;
      const bare = shot();
      v.mesh.visible = true;
      for (const body of bodies) body.visible = true;
      rig.target.copy(was.target);
      rig.setView({ distance: was.distance });
      stage.invalidate();
      let sum = 0;
      for (let k = 0; k < cloud.length; k += 4) sum += (Math.abs(cloud[k] - bare[k]) + Math.abs(cloud[k + 1] - bare[k + 1]) + Math.abs(cloud[k + 2] - bare[k + 2])) / 3;
      return { mean: +(sum / (w * h)).toFixed(2), length: u.uSpNearLength.value };
    })()`);
    await atRest();
    return { found, holds: found.mean > 40 };
  };
  const inside = await insideRead();
  check("grids: 7. from inside the box the water further from the eye is still plainly seen, thin only near the eye", inside.holds, JSON.stringify(inside.found));
  let thinned = null; // the planted picture's mean, said in the log, so that the bound is seen to fall between the two
  await caught(
    "the water thinned everywhere from inside the box",
    async () => {
      const read = await insideRead();
      thinned ??= read.found.mean;
      return read.holds;
    },
    `(() => { for (const v of ${volumesOf}) { v.nearWas = v.box.uniforms.uSpNearLength.value; v.box.uniforms.uSpNearLength.value = 1e12; } return true; })()`,
    `(() => { for (const v of ${volumesOf}) { v.box.uniforms.uSpNearLength.value = v.nearWas; delete v.nearWas; } return true; })()`
  );
  console.log(`  from inside the box, the mean change the cloud makes: ${inside.found.mean} as drawn, ${thinned} thinned everywhere (the bound 40)`);

  // ---- 7. Eaten, as recorded (VIEWER_AND_PACKAGER.md, section 20.11), on the same medium: the card offers it where the run
  // records the field's exchange; drawn, its cloud is the bodies' uptake over the last seconds, each cell the reader's own
  // sum, and the picture is not the water's; the address carries it. Planted: the sums left at nothing (nothing drawn):
  // every body's and the chosen body's both, since the medium opens with a body chosen, whose own sums are drawn apart
  // (in blue, on its own scale) and alone would still draw its track.
  await evaluate(`(${LENS}.setFieldWay("eaten"), true)`);
  await until(`(() => { const g = [...${LENS}.fields.guests.values()][0]; return g?.eaten?.state.status === "drawn" && !g.eaten.endsReading; })()`, 60000).catch(() => {});
  await atRest();
  const eatenShot = async () => evaluate(`(() => {
    const lens = ${LENS}, stage = lens.stage, gl = stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, g = [...lens.fields.guests.values()][0], e = g?.eaten;
    const shot = () => { stage.draw(); stage.renderer.setRenderTarget(null); const out = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); return out; };
    // What the march itself draws: the same picture with its opacity at nothing (the cloud still shown, so that its box and
    // what a shown cloud changes about the bodies are in both).
    const v = g.drawings.get("volume"), u = v.box.uniforms, opacity = u.uSpOpacity.value;
    const with_ = shot();
    u.uSpOpacity.value = 0;
    const without = shot();
    u.uSpOpacity.value = opacity;
    let changed = 0;
    for (let k = 0; k < with_.length; k += 4) if (Math.abs(with_[k] - without[k]) + Math.abs(with_[k + 1] - without[k + 1]) + Math.abs(with_[k + 2] - without[k + 2]) > 12) changed += 1;
    const run = lens.arms[0].run, s = e?.state ?? {}, found = e ? run.exchangeCells(e.track.track_id, s.from, s.to) : null;
    let matches = Boolean(found?.status === "summed");
    if (matches) { const sums = new Float64Array(e.all.data.length); for (let k = 0; k < found.cells.length; k += 1) sums[found.cells[k]] += found.amounts[k]; matches = sums.every((x, k) => Math.abs(x - e.all.data[k]) <= 1e-6 * Math.max(1, Math.abs(x))); }
    return { way: g.way, status: s.status ?? null, from: s.from ?? null, to: s.to ?? null, chosen: g.eatenChoice.chosen, cells: found?.cells?.length ?? null, matches, changed, key: lens.chrome().legend.items.some((item) => item.swatch === "sp-field-eaten"), card: Boolean(${ROOT_}.querySelector(".sp-field-way")), address: new URL(location.href).searchParams.get("field") };
  })()`);
  const eatenDrawn = await eatenShot();
  check("grids: 7. a volume drawn as Eaten, as recorded: offered on the card, each cell the reader's own sum over the last seconds, the cloud drawn, and the address carries it", eatenDrawn.way === "eaten" && eatenDrawn.status === "drawn" && eatenDrawn.matches && eatenDrawn.cells > 0 && eatenDrawn.changed > 200 && eatenDrawn.key && eatenDrawn.card && /;way=eaten/.test(eatenDrawn.address ?? ""), JSON.stringify(eatenDrawn));
  await caught(
    "Eaten's sums left at nothing",
    async () => { const found = await eatenShot(); return found.changed > 200; },
    `(() => { const e = [...${LENS}.fields.guests.values()][0].eaten; e.realData = [e.all.data.slice(), e.own.data.slice()]; for (const one of [e.all, e.own]) { one.data.fill(0); one.texture.needsUpdate = true; } ${LENS}.stage.invalidate(); return true; })()`,
    `(() => { const e = [...${LENS}.fields.guests.values()][0].eaten; [e.all, e.own].forEach((one, k) => { one.data.set(e.realData[k]); one.texture.needsUpdate = true; }); delete e.realData; ${LENS}.stage.invalidate(); return true; })()`
  );
  // A body chosen with the run paused, through the page's own choice (the viewer's select, as a press, the card, ] and [
  // give it), no clock moved and no frame drawn by the check: Eaten's chosen body's sums, its scale and the legend's words
  // are that body's, two bodies in turn, the first again, and with none chosen nothing of one (finding 1 of a review of
  // main at 22af73fce). The cloud is never taken away for a choice: drawn, and every body's scales held, from the moment
  // of the choice; the reader asked for a body's own scale the first time it is chosen only (S + 2 questions, the S
  // stretches' and the textures' two), and for none of the group's or the bodies' (2 for a body chosen again, 1 for
  // none). Planted: the choice not told to the field; the scales dropped at a choice, as they were.
  const chosenAtRest = () => evaluate(`(async () => {
    const v = ${VIEWER}, lens = ${LENS}, g = [...lens.fields.guests.values()][0], e = g.eaten, u = g.drawings.get("volume").box.uniforms, run = lens.arms[0].run;
    const bodies = e.track.entity_ids, time = lens.player.time, out = [], cells = run.exchangeCells, group = e.ends?.group, middle = e.ends?.body;
    let asked = 0;
    run.exchangeCells = (...args) => ((asked += 1), cells.apply(run, args));
    try {
      for (const body of [bodies[1], bodies[2], bodies[1], null]) {
        asked = 0;
        v.select(body ? "spatial:" + run.id + ":" + body : null);
        const atOnce = { status: e.state.status, loading: u.uSpLoading.value, held: e.ends?.group === group && e.ends?.body === middle, blue: u.uSpChosenEnd.value };
        for (let k = 0; k < 600 && (e.reading || e.endsReading); k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
        await new Promise((resolve) => setTimeout(resolve, 50));
        const questions = asked, s = e.state, found = body ? cells.call(run, e.track.track_id, s.from, s.to, { entity: body, member: g.eatenChoice.member }) : null, sums = new Float64Array(e.own.data.length);
        if (found?.status === "summed") for (let k = 0; k < found.cells.length; k += 1) sums[found.cells[k]] += found.amounts[k];
        const words = [].concat(lens.chrome().legend.note?.text ?? []).join(" "), at = words.indexOf("The body chosen"), said = at >= 0 ? words.slice(at, at + 48) : null;
        out.push({ body, chosen: g.eatenChoice.chosen, mine: e.own.data.every((x, k) => Math.abs(x - sums[k]) <= 1e-6 * Math.max(1, Math.abs(sums[k]))), any: sums.some((x) => x !== 0), end: u.uSpChosenEnd.value, ownEnd: e.ends?.own ?? null, status: s.status, said, atOnce, questions });
      }
    } finally {
      run.exchangeCells = cells;
    }
    return { out, still: lens.player.time === time && !lens.player.playing, S: e.want.stretch === "all" ? 1 : e.saved.times.length };
  })()`);
  // `fresh`: the first time these bodies are chosen (each body's own scale then read once: S + 2 questions; else 2), or
  // null where either may be (after a plant that dropped what was read).
  const asked = (one, k, S, fresh) => (!one.body ? one.questions === 1 : k >= 2 || fresh === false ? one.questions === 2 : fresh ? one.questions === S + 2 : [S + 2, 2].includes(one.questions));
  const chosenHeld = (found, fresh) => found.still && found.out.every((one, k) => one.chosen === one.body && one.mine && one.status === "drawn" && one.atOnce.status === "drawn" && one.atOnce.loading === 0 && one.atOnce.held && (one.body ? one.any && one.ownEnd > 0 && one.end === one.ownEnd && Boolean(one.said) : one.end === 0 && one.said === null) && asked(one, k, found.S, fresh));
  const chosenFound = await chosenAtRest();
  check("grids: 7. a body chosen with the run paused, through the page's own choice and nothing else: Eaten's own sums, its scale and the legend's words are that body's, two bodies in turn, the first again, and with none chosen nothing of one; the cloud drawn and every body's scales held throughout, a body's own scale read the first time it is chosen only", chosenHeld(chosenFound, true), JSON.stringify(chosenFound));
  await caught(
    "Eaten not told of a choice made at rest",
    async () => chosenHeld(await chosenAtRest(), false),
    `(() => { const f = ${LENS}.fields; f.chosenWas = f.chosenChanged; f.chosenChanged = () => {}; return true; })()`,
    `(() => { const f = ${LENS}.fields; f.chosenChanged = f.chosenWas; delete f.chosenWas; return true; })()`
  );
  await caught(
    "Eaten's scales dropped at a choice, every one read again",
    async () => chosenHeld(await chosenAtRest(), null),
    `(() => { const f = ${LENS}.fields; f.chosenWas = f.chosenChanged; f.chosenChanged = () => { for (const g of f.guests.values()) if (g.eaten) (g.eaten.scales.clear(), g.eaten.owns.clear()); f.chosenWas(); }; return true; })()`,
    `(() => { const f = ${LENS}.fields; f.chosenChanged = f.chosenWas; delete f.chosenWas; return true; })()`
  );
  await evaluate(`(${LENS}.setFieldWay(null), true)`);
  await atRest();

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
  // Every level's files of the time shown let go but the drawn level's (factor 2, level 1), so that the probe must read
  // level 0 again and finds only the drawn level held, as the page alone left it: the run's check holds the rows shown
  // first, at every level, and reads them with the picture (section 18.15), so they are all held by now.
  await evaluate(`(() => { const run = ${LENS}.arms[0].run, needs = (level) => { try { const found = run.fieldNeeds("solved-level", 0.375, { side: "at", level }); return found.status === "grid" ? found.resources : null; } catch { return null; } }; const drawn = new Set(needs(1) ?? []); for (let level = 0; level < 8; level += 1) { if (level === 1) continue; const found = needs(level); if (!found) break; for (const name of found) if (!drawn.has(name)) run.store.release(name); } run.store.delay = () => new Promise((done) => setTimeout(done, 2500)); return true; })()`);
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

  // The other grids of row 7's two ways: these nodes; cells between two saved times; and a grid with cells of no value,
  // smoothly and each cell its own, where the card is never asked.
  blends.nodes = await blendRead();
  await open(`package=${GRID_PACKAGE}&field=level%3Bdrawn%3Dvolume%3Bopacity%3D0.05&time=0.6`, { own: true });
  blends.between = await blendRead();
  await open(`${SOLVED}%3Bdrawn%3Dvolume&time=0.25`, { own: true });
  blends.holed = await blendRead();
  await open(`package=${GRID_PACKAGE}&field=level%3Bdrawn%3Dvolume%3Bopacity%3D0.05%3Bbetween%3Dcells&time=0.6`, { own: true });
  blends.apart = await blendRead();
  check("grids: 7. a volume blended by the card's own filter is the picture blended by hand, to 2 levels of 255 and by 2 at one pixel in 10,000 at most, on cells at a saved time, on cells between two and on nodes; where a cell has no value, and where each cell is drawn in its own, the card is not asked", ["cells", "nodes", "between"].every((name) => blendHeld(blends[name])) && same([blends.cells.mode, blends.nodes.mode, blends.between.mode, blends.between.rows], [[3], [2], [3], [2]]) && same([blends.holed.asked, blends.holed.mode, blends.apart.asked, blends.apart.mode], [[0], [3], [0], [0]]) && blends.holed.water > 2000 && blends.apart.water > 2000, JSON.stringify(blends));

  // ---- 14. On a phone's window in the dark theme: the grid's controls stand in the window, and the slice is the scale's
  // colour in that theme.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await open(`${SOLVED}%3Bdrawn%3Dslice%2Bvolume&time=0.25`);
  // The slice's own colours, read with the water hidden (since section 20.10 the water in front of the slice is lit and
  // glows on the dark page, so it is not the slice's colour over it).
  const waterShown = (shown) => evaluate(`(() => { for (const guest of ${LENS}.fields.guests.values()) { const v = guest.drawings.get("volume"); if (v) v.mesh.visible = ${shown}; } ${LENS}.stage.invalidate(); return true; })()`);
  await waterShown(false);
  const darkCells = [];
  for (const place of middles.slice(0, 6)) darkCells.push(await gridPixel(0, place));
  await waterShown(true);
  await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
  await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
  await atRest();
  const seen = `(selector) => { const found = ${ROOT_}.querySelector(selector); if (!found) return false; const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight; }`;
  const narrow = await evaluate(`(() => { const seen = ${seen}; return { drawn: seen(".sp-field-drawn"), volume: seen(".sp-field-volume"), opacity: seen(".sp-field-opacity"), level: seen(".sp-field-factor"), dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("grids: on a phone's window in the dark theme, the grid's controls stand in the window, and each cell of the slice is the scale's colour in that theme", Object.values(narrow).every(Boolean) && darkCells.every((found) => (found.value !== null ? valued(found) : blanked(found))), JSON.stringify({ narrow, wrong: darkCells.filter((found) => !(found.value !== null ? valued(found) : blanked(found))).slice(0, 2) }));
  await picture("spatial-grid-phone-card");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

  // ---- 16. A field's read never holds the bodies (VIEWER_AND_PACKAGER.md, section 18.9). Its check ended, 0.25 s drawn,
  // the field's own row files slowed (the store's hook holds each 1.5 s once read) and let go, so that each saved row is
  // read again: the run plays 40 frames. Every frame places the bodies at the playhead from their own rows (never a frame
  // held for the field); the field, while its rows are read, shows the picture drawn last, said on the card and in the
  // legend with the time it is of, never as the playhead's (its textures still that picture's), or the look of loading.
  await open(`${SOLVED}&time=0.25`);
  const slowPlay = () =>
    evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0], run = arm.run, guest = arm.scene.field, source = guest.source, frame = () => new Promise((done) => requestAnimationFrame(done));
      // The field's own row files (none a body's rows are in), let go: each is read again, slowly, as play needs it.
      const files = new Set(), bodies_ = new Set();
      for (const time of [0, 0.25, 0.5, 0.75, 1]) {
        const need = run.fieldNeeds("solved-level", time, { side: "at", level: 0, box: null });
        if (need.status === "grid") for (const name of need.resources) files.add(name);
        for (const id of run.tracks.keys()) run.touch(id, time, "at", bodies_, bodies_);
      }
      for (const name of bodies_) files.delete(name);
      for (const name of files) run.store.release(name);
      run.store.delay = (name) => (files.has(name) ? new Promise((done) => setTimeout(done, 1500)) : null);
      const bodies = ["body-0", "body-1", "body-2"].map((id) => lens.inspector.find("spatial:solved:" + id)).filter(Boolean);
      const frames = [], read = (state) => (state.stale ? "stale" : state.status), scene = arm.scene, place = scene.place;
      let placings = 0;
      scene.place = function (...args) { placings += 1; return place.apply(this, args); };
      lens.player.speed = 0.25;
      lens.player.play();
      for (let k = 0; k < 40; k += 1) {
        await frame();
        const state = source.state, at = lens.shown.time, words = lens.chrome().legend.note;
        // Each body's place at the time placed is the reader's own, read (never a row not read): every body, each frame.
        const placed = bodies.filter((body) => Boolean(body.place(at, "at")?.at)).length;
        frames.push({ shown: at, placings, waiting: Boolean(lens.waiting), reading: Boolean(source.reading), field: read(state), heldAt: state.stale ? state.heldAt : null, key: source.key, said: state.stale ? [lens.fields.gridWords(arm, guest.field, guest.epoch).includes("shown as at " + state.heldAt + " s"), [words?.text, words?.more].flat().filter(Boolean).join(" ").includes("The field shown is as at " + state.heldAt + " s")] : null, placed });
      }
      lens.player.pause();
      scene.place = place;
      run.store.delay = null;
      return { bodies: bodies.length, placings, frames };
    })()`);
  const heldNot = (found) => {
    const reading = found.frames.filter((one) => one.reading), shown = new Set(found.frames.map((one) => one.shown));
    return found.bodies === 3 && found.placings >= 30 && reading.length >= 10 && shown.size >= 30 && found.frames.every((one) => !one.waiting && one.placed === found.bodies) && reading.every((one) => one.field === "stale" || one.field === "loading") && found.frames.some((one) => one.field === "stale");
  };
  const unheld = await slowPlay();
  await atRest();
  check("grids: 16. a field's read never holds the bodies: with the field's rows slowed, 40 frames of play place every body at the playhead from its own rows at each (at least 30 times apart), none held for the field, while the field shows the picture drawn last or the look of loading", heldNot(unheld), JSON.stringify({ bodies: unheld.bodies, frames: unheld.frames.filter((_, k) => k % 8 === 0) }));
  const timeSaid = (found) => found.frames.filter((one) => one.field === "stale").every((one) => one.said?.[0] && one.said?.[1]) && found.frames.some((one) => one.field === "stale");
  check("grids: 16. while the field's rows are read, the picture drawn last is said with the time it is of, on the card and in the legend", timeSaid(unheld), JSON.stringify(unheld.frames.filter((one) => one.field === "stale").slice(0, 3)));
  // A field keeps up with the play a read behind (VIEWER_AND_PACKAGER.md, section 19.11): each row read slower than the
  // play passes a saved time (0.8 s a read; a saved time every 0.25 s of the run, played from 0 s at half speed: one
  // every 0.5 s) and none read ahead (RowsAhead, set aside here: it would hide the lag), the read in flight is not stopped
  // by each new time, and what it read is drawn, said with its time: over the play the picture
  // shown moves on (at least two times it is of, each later than the one before, none past the playhead), never standing
  // at the first. Planted: the read in flight stopped at each new saved time (the rule before), so that none ever ends.
  const keepUp = () =>
    evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0], run = arm.run, guest = arm.scene.field, source = guest.source, frame = () => new Promise((done) => requestAnimationFrame(done));
      const files = new Set(), bodies_ = new Set();
      for (const time of [0, 0.25, 0.5, 0.75, 1]) {
        const need = run.fieldNeeds("solved-level", time, { side: "at", level: 0, box: null });
        if (need.status === "grid") for (const name of need.resources) files.add(name);
        for (const id of run.tracks.keys()) run.touch(id, time, "at", bodies_, bodies_);
      }
      for (const name of bodies_) files.delete(name);
      for (const name of files) run.store.release(name);
      run.store.delay = (name) => (files.has(name) ? new Promise((done) => setTimeout(done, 800)) : null);
      source.ahead.read = () => {};
      const frames = [], began = performance.now();
      lens.player.speed = 0.5;
      lens.player.play();
      while (performance.now() - began < 3000 && lens.player.playing) {
        await frame();
        const state = source.state;
        // The line in view under the field's scale (VIEWER_AND_PACKAGER.md, section 19.12): what the picture is of while it is
        // not the time shown's, nothing once it is; in view without scrolling the legend.
        const status = lens.chrome().legend.scale?.status ?? null, line = ${ROOT_}.querySelector("cells-legend .legend-scale-status"), box = line?.getBoundingClientRect(), legendBox = ${ROOT_}.querySelector("cells-legend")?.getBoundingClientRect();
        const inView = !line || (box.top >= legendBox.top && box.bottom <= Math.min(legendBox.bottom, innerHeight) && box.height > 0);
        frames.push({ shown: lens.shown.time, heldAt: state.stale ? state.heldAt : state.status === "drawn" ? lens.shown.time : null, stale: Boolean(state.stale), said: state.stale ? lens.fields.gridWords(arm, guest.field, guest.epoch).includes("shown as at " + state.heldAt + " s") : true, status, inView });
      }
      lens.player.pause();
      run.store.delay = null;
      return frames;
    })()`);
  const keptUp = (frames) => {
    const times = [...new Set(frames.filter((one) => one.stale).map((one) => one.heldAt))];
    const statusRight = (one) => (one.stale ? one.status === "Shown as at " + one.heldAt + " s: the time shown is being read" && one.inView : one.status === null || one.status === "Being read");
    return times.length >= 2 && times.every((time, k) => k === 0 || time > times[k - 1]) && frames.every((one) => one.heldAt === null || one.heldAt <= one.shown + 1e-9) && frames.every((one) => one.said) && frames.every(statusRight);
  };
  await open(`${SOLVED}&time=0`);
  const keeping = await keepUp();
  await atRest();
  check("grids: 16. a field keeps up with the play a read behind: each row read slower than the play passes a saved time, the picture shown moves on over the play, each time it is of later than the one before and none past the playhead, each said with its time, and in view under the field's scale", keptUp(keeping), JSON.stringify([...new Set(keeping.map((one) => `${one.shown.toFixed(3)}:${one.heldAt}`))].slice(0, 24)));
  await open(`${SOLVED}&time=0`);
  await evaluate(`(${LENS}.arms[0].scene.field.playing = () => false, true)`);
  const keptPlanted = keptUp(await keepUp());
  await open(`${SOLVED}&time=0`);
  const keptAgain = keptUp(await keepUp());
  check("grids: a planted fault is caught: the read in flight stopped at each new saved time while the page plays (the picture shown standing at the first)", !keptPlanted && keptAgain, JSON.stringify({ failedWithTheFault: !keptPlanted, heldAgain: keptAgain }));
  await open(`${SOLVED}&time=0`);
  await evaluate(`(() => { const lens = ${LENS}; lens.keptChrome = lens.chrome; lens.chrome = function () { const c = lens.keptChrome.call(this); if (c.legend?.scale) c.legend = { ...c.legend, scale: { ...c.legend.scale, status: null } }; return c; }; return true; })()`);
  const statusPlanted = keptUp(await keepUp());
  await open(`${SOLVED}&time=0`);
  const statusAgain = keptUp(await keepUp());
  check("grids: a planted fault is caught: the line under the field's scale left out while the picture shown is of an earlier time", !statusPlanted && statusAgain, JSON.stringify({ failedWithTheFault: !statusPlanted, heldAgain: statusAgain }));
  // The picture drawn last stands only where it covers what is drawn now: the slice moved (across z at 10 nm) while the
  // field's rows are read stands in the look of loading, never the picture of the slice before (whose textures hold no
  // value of the new one: the rule would draw it as no value, said as a held picture). Planted: the shape not compared.
  const movedSlice = () =>
    evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0], run = arm.run, guest = arm.scene.field, source = guest.source, frame = () => new Promise((done) => requestAnimationFrame(done));
      const files = new Set(), bodies_ = new Set();
      for (const time of [0, 0.25, 0.5, 0.75, 1]) {
        for (let level = 0; level < source.levels; level += 1) { const need = run.fieldNeeds("solved-level", time, { side: "at", level, box: null }); if (need.status === "grid") for (const name of need.resources) files.add(name); }
        for (const id of run.tracks.keys()) run.touch(id, time, "at", bodies_, bodies_);
      }
      for (const name of bodies_) files.delete(name);
      for (const name of files) run.store.release(name);
      run.store.delay = (name) => (files.has(name) ? new Promise((done) => setTimeout(done, 1500)) : null);
      lens.setField("solved-level;across=z;at=10");
      for (let k = 0; k < 6; k += 1) await frame();
      const state = source.state, on = guest.drawings.get("slice").uniforms.uSpLoading.value, reading = Boolean(source.reading);
      run.store.delay = null;
      return { status: state.status, stale: Boolean(state.stale), on, reading };
    })()`);
  const coveredOnly = (found) => found.reading && !found.stale && found.status === "loading" && found.on === 1;
  await open(`${SOLVED}&time=0.25`);
  const moved = await movedSlice();
  await atRest();
  check("grids: 16. the picture drawn last stands only where it covers what is drawn now: the slice moved while the field's rows are read stands in the look of loading, never the slice before's picture", coveredOnly(moved), JSON.stringify(moved));
  await open(`${SOLVED}&time=0.25`);
  await evaluate(`(${LENS}.arms[0].scene.field.source.sameShape = () => true, true)`);
  const movedPlanted = coveredOnly(await movedSlice());
  await open(`${SOLVED}&time=0.25`);
  const movedAgain = coveredOnly(await movedSlice());
  check("grids: a planted fault is caught: the picture drawn last standing for a slice moved since (its shape not compared)", !movedPlanted && movedAgain, JSON.stringify({ failedWithTheFault: !movedPlanted, heldAgain: movedAgain }));

  // Planted: the bodies held while the field reads (the rule before section 18.9); the picture drawn last said as the
  // playhead's (its stale mark dropped).
  const replay = async () => {
    await open(`${SOLVED}&time=0.25`);
    return slowPlay();
  };
  const heldPlant = `(() => { const lens = ${LENS}; lens.realShow = lens.show; lens.show = function (jumped) { if (this.arms.some((arm) => arm.scene?.field?.source.reading)) { this.waiting = true; return; } return this.realShow.call(this, jumped); }; return true; })()`;
  const unsaidPlant = `(() => { const source = ${LENS}.arms[0].scene.field.source, real = Object.getPrototypeOf(source).stale; source.stale = function (wanted, why) { const ok = real.call(this, wanted, why); if (ok) this.state.stale = false; return ok; }; return true; })()`;
  for (const [name, plant, reading] of [["the bodies held while the field's rows are read", heldPlant, heldNot], ["the field's picture drawn last said as the time shown's (its time not said)", unsaidPlant, timeSaid]]) {
    await open(`${SOLVED}&time=0.25`);
    await evaluate(plant);
    const failed = !reading(await slowPlay());
    const again = reading(await replay());
    check(`grids: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  }
  await atRest();

  await checkRows({ ...t, gridPixel, valued, blanked, near, drawn, legend, nowAt, panelFacts, cardText, seek, caught, middles, LENS, ROOT_ });
}

/**
 * 15. Each run's whole check, paced on the page (src/lenses/spatial_checks.js; FIELDS.md, "Built" of the scale round; the
 * contract's text, "When a field's rows are held"). A row holds a check part way at a gate it releases (RunChecks.gate,
 * the browser check's alone: a check waiting there is not pending, so that the page is read at rest), with a slice of 0
 * so that the check gives the thread back at every step. Each package is opened in the page (the viewer's showPackage),
 * the gate set on the class before the package's lens is made, so that its check is held from before its first step.
 * Every number held is the reader's own: its `run.check` (state, total, held rows), `fieldRowsHeld`, `run.field` and its
 * problems' codes. `t` is the grid rows' own, with their helpers.
 */
async function checkRows(t) {
  const { page, evaluate, check, until, atRest, picture, VIEWER, WIDTH, HEIGHT, gridPixel, valued, blanked, near, drawn, legend, nowAt, panelFacts, seek, caught, middles, LENS, ROOT_ } = t;
  const cellsOwn = (query) => query.replace(/field=(solved-level(?:%3B[^&]*)?)/, (all, words) => (words.includes("between") ? all : `field=${words}%3Bbetween%3Dcells`));
  const open = async (query) => {
    await page("Page.navigate", { url: `${t.base}?lens=experiments&still=1&${cellsOwn(query)}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  const ROW = "window.cellsCheckRow";
  /** Open a package in the page with a gate on its checks (`hold`: a function (run, check) of the page's, true where a check waits), its field and its time. */
  const heldOpen = async (pkg, field, time, hold, before = "") => {
    await open(`package=${gridPackage("sampled")}&time=0`); // a package's lens: the class its checks are made of
    await evaluate(`(() => {
      const v = ${VIEWER};
      ${ROW} = { hold: null, waiting: [], gate(run, check) { if (!this.hold?.(run, check)) return null; return new Promise((resolve) => this.waiting.push(resolve)); }, release() { const waiting = this.waiting; this.waiting = []; for (const resolve of waiting) resolve(); return waiting.length; } };
      ${ROW}.hold = ${hold};
      const C = v.current.checks.constructor;
      C.slice = 0;
      C.gate = (run, check) => ${ROW}.gate(run, check);
      ${before}
      v.showPackage(v.pagePackage(${JSON.stringify(pkg)}));
      v.current.setField(${JSON.stringify(field)});
      v.current.seek(${time});
      return true;
    })()`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
  };
  /** Release what waits at the gate, now held where `hold` says. */
  const holdAt = async (hold) => {
    await evaluate(`(${ROW}.hold = ${hold}, ${ROW}.release(), true)`);
    await atRest();
  };
  const unhold = () => holdAt("null");
  const ungate = `(() => { const C = ${LENS}.checks.constructor; C.gate = null; C.slice = 8; ${ROW}.hold = null; ${ROW}.release(); return true; })()`;
  /** The reader's own record of an arm's run's check. */
  // The reader's own record of an arm's run's check: its state, the saved rows of its fields (each entry's, as the reader's
  // test counts them) and those its check has held, its problems' codes, and the store's budget.
  const reader = (k = 0) => evaluate(`(() => { const run = ${LENS}.arms[${k}].run, c = run.check; return c ? { state: c.state, rows: run.read.grids.entries.reduce((sum, item) => sum + run.store.descriptor(item.arrays.value).shape[0], 0), held: [...c.held.values()].reduce((n, rows) => n + rows.size, 0), problems: run.problems.map((p) => p.code), budget: run.store.budget } : null; })()`);
  const lines = () => evaluate(`[...${ROOT_}.querySelectorAll(".sp-check")].map((line) => ({ run: line.dataset.run, state: line.dataset.state, text: line.textContent }))`);
  const lineOf = async (runId) => (await lines()).find((line) => line.run === runId) ?? null;
  /** The card's progress, in its words: [held, rows]. */
  const progress = (line) => (/([\d,]+) of the ([\d,]+) saved rows of its fields held so far/.exec(line?.text ?? "") ?? [null, NaN, NaN]).slice(1).map((n) => Number(String(n).replace(/,/g, "")));
  /** The slice of arm k in the look of loading at its cells' middles: its state "being checked", nothing on the card, and each pixel one of the two neutral tones, never the colour of the reader's value there. */
  const loadingAt = async (k = 0) => {
    const found = [];
    for (const place of middles.slice(0, 8)) found.push(await gridPixel(k, place));
    const state = (await drawn())[k].grid, on = await evaluate(`${LENS}.arms[${k}].scene.field.drawings.get("slice").uniforms.uSpLoading.value`);
    return { ok: state?.status === "loading" && state.why === "checking" && state.key === null && on === 1 && found.every((one) => one.blank.some((tone) => near(one.pixel, tone, 4)) && !(one.wanted && near(one.pixel, one.wanted))), state, on, found: found.slice(0, 2).map((one) => ({ pixel: one.pixel, wanted: one.wanted })) };
  };
  /**
   * The slice of arm k showing the picture drawn last, of `heldAt`, while the playhead's saved rows are not held by the
   * run's check (section 18.9): its state stale, "checking", said with that time on the card and in the legend; its
   * textures still that picture's (`key`); each pixel the one `pixels` held when that time was drawn; never the look of loading.
   */
  const staleAt = async (k, heldAt, key, pixels) => {
    const found = [];
    for (const place of middles.slice(0, 8)) found.push(await gridPixel(k, place));
    const state = (await drawn())[k].grid, words = (await nowAt())[k] ?? "", notes = (await legend()).note, on = await evaluate(`${LENS}.arms[${k}].scene.field.drawings.get("slice").uniforms.uSpLoading.value`);
    const same = pixels.length === found.length && found.every((one, n) => near(one.pixel, pixels[n], 3));
    return { ok: state?.status === "drawn" && state.stale && state.heldAt === heldAt && state.why === "checking" && state.key === key && on === 0 && same && words.includes(`shown as at ${heldAt} s`) && notes.includes(`The field shown is as at ${heldAt} s`), state, words, same };
  };
  /**
   * The slice of arm k showing, while the playhead's saved rows are not held by the run's check, the newest saved row at or
   * before the playhead that the check holds, of `heldAt`, as saved (section 19.12): its state stale, "checking", said
   * with that time on the card and in the legend; each pixel the scale's colour of the reader's own value at that time.
   */
  const behindAt = async (k, heldAt) => {
    const found = [];
    for (const place of middles.slice(0, 8)) found.push(await gridPixel(k, place, { time: heldAt }));
    const state = (await drawn())[k].grid, words = (await nowAt())[k] ?? "", notes = (await legend()).note, on = await evaluate(`${LENS}.arms[${k}].scene.field.drawings.get("slice").uniforms.uSpLoading.value`);
    return { ok: state?.status === "drawn" && state.stale && state.heldAt === heldAt && state.why === "checking" && on === 0 && found.some((one) => one.value !== null) && found.every((one) => (one.value !== null ? valued(one) : blanked(one))) && words.includes(`shown as at ${heldAt} s`) && notes.includes(`The field shown is as at ${heldAt} s`), state, words, wrong: found.filter((one) => !(one.value !== null ? valued(one) : blanked(one))).slice(0, 2) };
  };
  const pixelsAt = async (k) => {
    const found = [];
    for (const place of middles.slice(0, 8)) found.push((await gridPixel(k, place)).pixel);
    return found;
  };
  /** The slice of arm k drawn at its cells' middles: each pixel the scale's colour of the reader's own value, or the look of no value where it gives none. */
  const drawnAt = async (k = 0) => {
    const found = [];
    for (const place of middles.slice(0, 8)) found.push(await gridPixel(k, place));
    const state = (await drawn())[k].grid;
    return { ok: state?.status === "drawn" && found.some((one) => one.value !== null) && found.every((one) => (one.value !== null ? valued(one) : blanked(one))), state, wrong: found.filter((one) => !(one.value !== null ? valued(one) : blanked(one))).slice(0, 2) };
  };
  const visible = () => evaluate(`${LENS}.arms.map((arm) => ({ run: arm.run.id, visible: arm.scene.group.visible }))`);
  const PROBE = "spatial-field:solved:solved-level:-25,-10,0";
  const probe = async () => {
    await evaluate(`${VIEWER}.select(${JSON.stringify(PROBE)})`);
    await atRest();
    const found = await panelFacts();
    await evaluate(`${VIEWER}.select(null)`);
    return found.facts;
  };
  const SOLVED_FIELD = "solved-level;across=z;at=0";
  // Holds of the run `solved` (the other run, `switching`, is checked on, unheld): at its first pause, nothing of its
  // fields held; with the rows of 0 and 0.25 s held and not that of 0.5 s; the variant's rows before 0.75 s held, its check
  // still on; and the first pause after the variant's check refused the run, before the reader says its words.
  const FIRST = `(run, check) => run.id === "solved" && Boolean(check) && check.held.size === 0`;
  const TWO = `(run, check) => run.id === "solved" && Boolean(check) && run.fieldRowsHeld("solved-level", 0.25) && !run.fieldRowsHeld("solved-level", 0.5)`;
  // (The rows of 0.25 and 0.5 s and of 0 s: with 0.25 s shown, the check holds its row, then those of the times after and
  // before it, first: section 18.15.)
  const BEFORE_WRONG = `(run, check) => run.id === "solved" && Boolean(check) && check.state === "checking" && run.fieldRowsHeld("solved-level", ${WRONG_ROW.time - 0.25}) && run.fieldRowsHeld("solved-level", 0)`;
  const REFUSED = `(run, check) => run.id === "solved" && Boolean(check) && check.state === "refused" && run.problems.length === 0`;

  // ---- 15.1 While the check runs (held at its first pause): the card says that the run is being checked, with the
  // reader's own count of its fields' values, and never that it is sound; the saved row at 0.25 s stands in the look of
  // loading, said "being checked" on the card and in the legend; a probe there gives no value at any level.
  await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, FIRST);
  const first = { reader: await reader(), line: await lineOf("solved"), loading: await loadingAt(0), legend: (await legend()).items, words: (await nowAt())[0] ?? "" };
  check("grids: 15.1 while a run's check runs (held at its first pause, nothing of its fields held), the card says it is being checked, with its progress in the reader's own count of its fields' saved rows held, and never that it is sound; the saved row at 0.25 s stands in the look of loading (the slice's fine bands, nothing on the card's textures), said \"being checked\" on the card and in the legend", first.reader?.state === "checking" && first.reader.held === 0 && first.line?.state === "checking" && first.line.text.includes("being checked whole by the reader") && JSON.stringify(progress(first.line)) === JSON.stringify([first.reader.held, first.reader.rows]) && first.reader.rows > 0 && !/no problem was said/.test(first.line.text) && first.loading.ok && first.legend.some((label) => label.startsWith("Being checked")) && first.words.includes("being checked"), JSON.stringify(first));
  await picture("spatial-check-meanwhile");
  const probeFirst = await probe();
  check("grids: 15.1 a probe of that row while the check has not held it gives no value at any level, says \"being checked\", and its card says the run is being checked", /^Being checked: /.test(probeFirst["Its value"] ?? "") && /^Being checked whole by the reader/.test(probeFirst["The run's check"] ?? "") && !/uM/.test(probeFirst["Its value"] ?? ""), JSON.stringify(probeFirst));
  await caught("a field's saved row drawn before its run's check has held it (the check's `held` said true)", async () => (await loadingAt(0)).ok, `(() => { const checks = ${LENS}.checks; checks.held = () => true; ${LENS}.show(true); return true; })()`, `(() => { delete ${LENS}.checks.held; ${LENS}.show(true); return true; })()`);
  const notSound = async () => {
    const line = await lineOf("solved");
    return line?.state === "checking" && !/no problem was said/.test(line.text) && (await reader()).state === "checking";
  };
  await caught("a run said sound while its check runs (its words those of a check that ended)", notSound, `(() => { const checks = ${LENS}.checks; checks.realSaid = checks.said; checks.said = function (run, more) { const found = checks.realSaid.call(this, run, more); return found?.state === "checking" ? { state: "sound", words: "Checked whole by the reader: every data file and array of the run was read and held to the contract, and no problem was said.", problems: [] } : found; }; ${LENS}.onChrome?.(); return true; })()`, `(() => { const checks = ${LENS}.checks; checks.said = checks.realSaid; ${LENS}.onChrome?.(); return true; })()`);
  // The store's budget while the check runs is the page's own: the reader sets no limit and keeps what it reads on in
  // pinned (section 18.15; before, the view held the budget at no limit itself). The page letting its field go (the
  // reader's default budget asked again, and what is over it evicted) takes nothing the check still reads on in.
  const kept = await evaluate(`(() => { const run = ${LENS}.arms[0].run, store = run.store, pinned = [...(store.pinned ?? [])].filter((name) => store.isRead(name)); run.releaseField("solved-level"); store.evict(); return { pinned: pinned.length, still: pinned.filter((name) => store.isRead(name)).length, unlimited: store.budget === Infinity, budget: store.budget }; })()`);
  check("grids: 15.1 while the check runs the store's budget is the page's own (no limit set), and the page letting the field go evicts nothing the check reads on in (the reader keeps it pinned)", !kept.unlimited && Number.isFinite(kept.budget) && kept.pinned > 0 && kept.still === kept.pinned, JSON.stringify(kept));

  // ---- 15.9 (section 18.12) While the run's check is held before any of its rows, the run plays: every frame places its
  // bodies at the playhead, never held for the check or the field; the card says how far the check is (the run's data
  // files its store has fetched since the check began, of all of them, while no row is held) and that a field is drawn at
  // a time once the check has held that time's rows, the bodies playing meanwhile; the field stands in the look of loading.
  const meanwhile = await evaluate(`(async () => {
    const lens = ${LENS}, arm = lens.arms[0], scene = arm.scene, place = scene.place, frame = () => new Promise((done) => requestAnimationFrame(done)), shown = new Set();
    let placings = 0, waiting = 0;
    scene.place = function (...args) { placings += 1; return place.apply(this, args); };
    lens.player.speed = 0.25;
    lens.player.play();
    for (let k = 0; k < 30; k += 1) { await frame(); shown.add(lens.shown.time); waiting += lens.waiting ? 1 : 0; }
    lens.player.pause();
    scene.place = place;
    return { placings, shown: shown.size, waiting, held: lens.arms[0].run.check?.held.size ?? null };
  })()`);
  const meanLine = await lineOf("solved");
  await seek(0.25);
  const meanLoading = await loadingAt(0);
  check("grids: 15.9 while a run's check is held before any of its rows, the run plays: 30 frames place its bodies at the playhead (at least 20 times apart, none held); the card says the rows of the time shown are held first, and that the check reads the run's other data files first and the rows of the time shown before the tracks' rows, with its store's own count of the run's data files fetched since the check began, of all of them, and that a field is drawn at a time once its rows are held, the newest row held before it meanwhile, the bodies playing meanwhile; the field stands in the look of loading", meanwhile.placings >= 20 && meanwhile.shown >= 20 && meanwhile.waiting === 0 && meanwhile.held === 0 && /held so far, those of the time shown first \(the check reads the run's other data files first, and the rows of the time shown before the tracks' rows; its store has fetched \d+ of the run's \d+ data files since the check began\)/.test(meanLine?.text ?? "") && (meanLine?.text ?? "").includes("until then the newest saved row it holds before that time is drawn") && (meanLine?.text ?? "").includes("the bodies play meanwhile") && meanLoading.ok, JSON.stringify({ meanwhile, line: meanLine?.text, loading: meanLoading.ok }));

  // ---- 15.2 Part way (the rows of 0 and 0.25 s held, not that of 0.5 s): 0.25 s is drawn, each pixel the reader's own;
  // at 0.5 s, and at the blend between 0.25 and 0.5 s, the picture of 0.25 s stands, said as 0.25 s's (section 18.9:
  // before it, the look of loading stood there), nothing of 0.5 s's row on the card; the probe at 0.25 s gives the
  // reader's value. The time shown 0 s while the check goes on to them: the check holds the rows shown first (section
  // 18.15), so 0 s's row, then 0.25 s's (the time after it), and the playhead is then sent back to 0.25 s.
  await seek(0);
  await holdAt(TWO);
  await seek(0.25);
  const two = { reader: await reader(), line: await lineOf("solved"), at025: await drawnAt(0) };
  const key025 = (await drawn())[0].grid?.key, pixels025 = await pixelsAt(0);
  await seek(0.375);
  two.between = await staleAt(0, 0.25, key025, pixels025);
  await seek(0.5);
  two.later = await staleAt(0, 0.25, key025, pixels025);
  await seek(0.25);
  const probeTwo = await probe(), exact = await evaluate(`${LENS}.arms[0].run.field("solved-level", [-25, -10, 0], 0.25, "at", { level: 0 })`);
  check("grids: 15.2 part way (the reader holds the rows of 0 and 0.25 s, not that of 0.5 s): 0.25 s is drawn, each pixel the scale's colour of the reader's own value; at 0.5 s and at the blend between 0.25 and 0.5 s the picture of 0.25 s stands, said with its time on the card and in the legend, nothing of 0.5 s's row on the card; the card's progress is the reader's count of rows held now; the probe at 0.25 s gives the reader's value in full", two.reader?.state === "checking" && two.at025.ok && two.between.ok && two.later.ok && JSON.stringify(progress(two.line)) === JSON.stringify([two.reader.held, two.reader.rows]) && two.reader.held >= 2 && probeTwo["Its value"]?.endsWith(` uM (as read, in full: ${exact.value})`) && /^Being checked whole/.test(probeTwo["The run's check"] ?? ""), JSON.stringify({ two, probeTwo, exact: exact.value }));

  // ---- 15.3 Once the check ends: the run said checked in the reader's own words, every saved row drawn, the probe's card
  // no longer speaking of a check, and the store's budget finite again.
  await unhold();
  const ended = { reader: await reader(), line: await lineOf("solved") };
  await seek(0.5);
  ended.at05 = await drawnAt(0);
  const probeEnd = await probe();
  check("grids: 15.3 once its check ends the run is said checked whole by the reader, with no problem said (the reader's state \"sound\"); every saved row is drawn (0.5 s, each pixel the reader's own); the probe's card no longer speaks of a check; the store's budget is finite again", ended.reader?.state === "sound" && ended.reader.held === ended.reader.rows && ended.reader.problems.length === 0 && ended.line?.state === "sound" && ended.line.text.includes("no problem was said") && ended.at05.ok && !("The run's check" in probeEnd) && Number.isFinite(ended.reader.budget), JSON.stringify({ ended, probeEnd: probeEnd["The run's check"] ?? null }));

  // ---- 15.4 The field along a body's path, worked out by the viewer, waits for the check: while it is held nothing is
  // charted (the working out still waits, in a window of 400 ms the row watches); once it ends, each saved time's value is
  // the reader's own.
  await heldOpen(GRID_PACKAGE, "node-level;along=body-0", 0.25, FIRST);
  const alongNow = () => evaluate(`(() => { const read = ${LENS}.fields.alongRead; const p = read && [...read.values()][0]; if (!p) return "none"; return Promise.race([p.then((found) => (found.series ? "charted" : "why: " + found.why)), new Promise((done) => setTimeout(() => done("waiting"), 400))]); })()`);
  const alongHeld = await alongNow();
  await unhold();
  await until(`(() => { const read = ${LENS}.fields.alongRead; return Boolean(read && read.size); })()`, 10000);
  const alongEnded = await evaluate(`(async () => { const lens = ${LENS}, found = await [...lens.fields.alongRead.values()][0], run = lens.arms[0].run, body = lens.inspector.find("spatial:solved:body-0"); if (!found.series) return { why: found.why }; let compared = 0, same = true; for (let k = 0; k < found.series.n; k += 1) { if (!found.series.ok[k]) continue; const time = found.series.t[k], value = run.field("node-level", body.place(time, "at").at, time, "at", { level: 0 }).value; if (value === undefined) continue; compared += 1; if (value !== found.series.v[k]) same = false; } return { n: found.series.n, compared, same }; })()`);
  check("grids: 15.4 the field along a body's path, worked out by the viewer, waits for the run's check: nothing is charted while the check is held before any row; once it ends, each saved time's value charted is the reader's own", alongHeld === "waiting" && alongEnded.same === true && alongEnded.compared >= 3, JSON.stringify({ alongHeld, alongEnded }));

  // ---- 15.5 The planted fault (spatial_grid_packages.mjs, level-wrong: a level of the saved row at 0.75 s made wrong, by
  // the reader test's recipe). Before the check reaches that row, the rows before it are drawn and that row is not; at the
  // first pause after it fails, before the reader says its words, the run is refused and its picture taken down (and kept
  // down when its scene is made again), the other run's still drawn; once the check ends, the reader's words and code.
  await heldOpen(gridPackage("level-wrong"), SOLVED_FIELD, 0.25, BEFORE_WRONG);
  const wrong = { reader: await reader(), at025: await drawnAt(0) };
  await seek(WRONG_ROW.time);
  wrong.atWrong = await behindAt(0, WRONG_ROW.time - 0.25);
  check("grids: 15.5 a planted fault in the level of the saved row at 0.75 s: before the check reaches that row, the rows before it are drawn (0.25 s, each pixel the reader's own), and at 0.75 s the newest row the check holds before it, 0.5 s's, is drawn as saved, each pixel the reader's own value then, said with its time, nothing of that row drawn", wrong.reader?.state === "checking" && wrong.reader.held >= 3 && wrong.at025.ok && wrong.atWrong.ok, JSON.stringify(wrong));
  // A body of the run chosen before the refusal: outlined (the outline stands apart from the arm's scene).
  const outlined = () => evaluate(`(${LENS}.outline?.state().shown ?? []).filter((hull) => hull.drawn).length`);
  await evaluate(`${VIEWER}.select("spatial:solved:body-0")`);
  await atRest();
  const outlinedBefore = await outlined();
  /** Nothing of the refused arm's field on the picture: at its cells' middles the pixel is what stands there without it. */
  const fieldGone = async () => {
    const found = [];
    for (const place of middles.slice(0, 6)) found.push(await gridPixel(0, place));
    return found.every((one) => near(one.pixel, one.bare, 1));
  };
  await holdAt(REFUSED);
  const refusedNow = { reader: await reader(), line: await lineOf("solved"), visible: await visible(), grid: (await drawn())[0].grid, outlinedBefore, outlined: await outlined(), fieldGone: await fieldGone() };
  check("grids: 15.5 from the moment the check finds that row failing (before the reader says its words) the run is refused: the card says so, that what is wrong is said once the field's rows are all read, and its picture is taken down (its arm hidden, nothing of its field on the picture, the outline of its body chosen before taken down too); the other run is still drawn", refusedNow.reader?.state === "refused" && refusedNow.reader.problems.length === 0 && refusedNow.line?.state === "refused" && refusedNow.line.text.includes("what is wrong is said once that field's rows are all read") && refusedNow.visible[0].visible === false && refusedNow.visible[1].visible === true && refusedNow.grid?.status !== "drawn" && refusedNow.fieldGone && refusedNow.outlinedBefore > 0 && refusedNow.outlined === 0, JSON.stringify(refusedNow));
  const keptDown = async () => {
    await evaluate(`(${LENS}.recolour(), true)`);
    await atRest();
    return (await visible())[0].visible === false && (await fieldGone()) && (await outlined()) === 0;
  };
  check("grids: 15.5 its picture stays down when its scene is made again (a recolour makes the scenes anew)", await keptDown(), JSON.stringify(await visible()));
  await caught("a refused run's picture put up again when its scene is made anew", keptDown, `(() => { const checks = ${LENS}.checks; checks.refused = () => false; return true; })()`, `(() => { delete ${LENS}.checks.refused; ${LENS}.checks.keepDown(); ${LENS}.stage.invalidate?.(); return true; })()`);
  await picture("spatial-check-refused");
  await unhold();
  const refusedEnd = { reader: await reader(), line: await lineOf("solved"), codes: await evaluate(`[...${ROOT_}.querySelectorAll('.sp-check-problems[data-run="solved"] code')].map((code) => code.textContent)`), visible: await visible(), other: await lineOf("switching") };
  check("grids: 15.5 once the check ends, the card gives the reader's words with their code (field.level, the planted fault's), the picture still down; the other run is checked whole and drawn", refusedEnd.reader?.state === "refused" && refusedEnd.reader.problems.includes("field.level") && refusedEnd.codes.includes("field.level") && refusedEnd.line?.text.includes("each below with its code") && refusedEnd.visible[0].visible === false && refusedEnd.visible[1].visible === true && refusedEnd.other?.state === "sound", JSON.stringify(refusedEnd));

  // ---- 15.6 A late check never paints. The check of `solved` held part way (the rows of 0 and 0.25 s held, 0.25 s
  // drawn), the arms change (the two runs side by side the other way about): that check is let go (its signal), and the
  // next is begun only once it has stopped, held before it begins. Released, the check let go stops and says nothing: the
  // card is not made again and the picture not placed again; and the rows it held count for nothing (0.25 s in the look of
  // loading until the check under way holds it).
  await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, TWO);
  const drawnBefore = await drawnAt(0);
  await evaluate(`(() => { ${ROW}.hold = (run, check) => run.id === "solved" && !check; ${LENS}.setArms(["switching", "solved"]); return true; })()`);
  await until(`${LENS}.built && ${LENS}.arms[1]?.run.id === "solved" && Boolean(${LENS}.checks.of(${LENS}.arms[1].run)?.waiting)`, 20000);
  const counted = `(() => { const lens = ${LENS}; ${ROW}.chromes = 0; ${ROW}.shows = 0; lens.realChrome ??= lens.onChrome; lens.onChrome = () => ((${ROW}.chromes += 1), lens.realChrome?.()); lens.realShow ??= lens.show; lens.show = function (...args) { ${ROW}.shows += 1; return lens.realShow.apply(this, args); }; return true; })()`;
  const uncounted = `(() => { const lens = ${LENS}; lens.onChrome = lens.realChrome; lens.show = lens.realShow; return true; })()`;
  await evaluate(counted);
  await evaluate(`(${ROW}.waiting.splice(0).forEach((resolve) => resolve()), true)`); // the check let go goes on, and stops at its next step
  await until(`Boolean(${LENS}.checks.of(${LENS}.arms[1].run)?.atGate)`, 20000);
  await atRest();
  const late = { said: await evaluate(`({ chromes: ${ROW}.chromes, shows: ${ROW}.shows })`), at025: await loadingAt(1), line: await lineOf("solved") };
  await evaluate(uncounted);
  check("grids: 15.6 a late check never paints: a check let go when the arms changed stops without making the card or placing the picture again, and the rows it held count for nothing (0.25 s, drawn before, now in the look of loading until the check under way holds it)", drawnBefore.ok && late.said.chromes === 0 && late.said.shows === 0 && late.at025.ok && late.line?.state === "checking", JSON.stringify({ drawnBefore: drawnBefore.ok, late }));
  await caught("the rows a check let go held, drawn", async () => (await loadingAt(1)).ok, `(() => { const checks = ${LENS}.checks; checks.held = (run, field, time, side) => run.check?.state === "sound" || run.fieldRowsHeld(field, time, side); ${LENS}.show(true); return true; })()`, `(() => { delete ${LENS}.checks.held; ${LENS}.show(true); return true; })()`);
  await unhold();
  const after = { reader: await reader(1), at025: await drawnAt(1) };
  check("grids: 15.6 the check under way then holds the run whole, and 0.25 s is drawn again", after.reader?.state === "sound" && after.at025.ok, JSON.stringify(after));
  // The same with the check's own test of a late check broken (every check taken as the arms'): the check let go, stopping,
  // is said and paints (the card is made again), which the row above must catch.
  await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, TWO);
  await evaluate(`(() => { ${ROW}.hold = (run, check) => run.id === "solved" && !check; const checks = ${LENS}.checks; checks.current = () => !checks.disposed; ${LENS}.setArms(["switching", "solved"]); return true; })()`);
  await until(`${LENS}.built && ${LENS}.arms[1]?.run.id === "solved" && Boolean(${LENS}.checks.of(${LENS}.arms[1].run)?.waiting)`, 20000);
  await evaluate(counted);
  await evaluate(`(${ROW}.waiting.splice(0).forEach((resolve) => resolve()), true)`);
  await until(`Boolean(${LENS}.checks.of(${LENS}.arms[1].run)?.atGate)`, 20000);
  await atRest();
  const planted = await evaluate(`({ chromes: ${ROW}.chromes, shows: ${ROW}.shows })`);
  await evaluate(uncounted);
  await evaluate(`(() => { delete ${LENS}.checks.current; return true; })()`);
  check("grids: a planted fault is caught: a check let go taken as the arms' (its stop makes the card again)", planted.chromes > 0, JSON.stringify(planted));
  await unhold();

  // ---- 15.7 The visitor leaves while a check runs: the check is stopped (its signal); coming back begins it again (a new
  // check of the reader's), which holds the run whole.
  await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, FIRST);
  const firstCheck = await evaluate(`(() => { const lens = ${LENS}, entry = lens.checks.of(lens.arms[0].run); ${ROW}.first = { entry, check: entry.check }; return entry.state; })()`);
  await evaluate(`(${VIEWER}.setLens("engine"), true)`);
  const left = await evaluate(`(() => { const lens = ${VIEWER}.lenses.get("package:${GRID_PACKAGE}"); return { aborted: Boolean(${ROW}.first.entry.stop?.signal.aborted), pending: lens.checks.pending, active: lens.active }; })()`);
  await evaluate(`(${ROW}.hold = null, ${ROW}.release(), true)`);
  await evaluate(`(${VIEWER}.setLens("experiments"), true)`);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await atRest();
  const back = await evaluate(`(() => { const run = ${LENS}.arms[0].run; return { state: run.check?.state, anew: run.check !== ${ROW}.first.check, entry: ${LENS}.checks.of(run)?.state }; })()`);
  check("grids: 15.7 a visitor who leaves while a check runs stops it (the reader's signal), and nothing of it is pending; coming back begins it again, and the new check holds the run whole", firstCheck === "checking" && left.aborted && !left.pending && !left.active && back.state === "sound" && back.anew && back.entry === "sound", JSON.stringify({ firstCheck, left, back }));

  // ---- 15.10 The rows a check holds first (section 18.15; the reader's `run.fieldRowsFirst`). The field shown, solved-level,
  // at 0.75 s: the run's check is asked before it begins to hold that time's row first, then those of the saved times
  // either side; the first row the check holds is 0.75 s's. Held there (one row of the field held), the playhead goes to
  // 0.25 s: the next row the check holds is 0.25 s's, the ask moved with the playhead. Planted: the ask left out (the
  // check's own order); the ask not moved with the playhead.
  const rowKey = (time) => `(() => { const rows = ${LENS}.arms[0].run.fieldRows("solved-level", ${time}, "at"); return rows.segment + "\\n" + rows.rows[0]; })()`;
  const ONE = `(run, check) => run.id === "solved" && Boolean(check) && (check.held.get("solved-level")?.size ?? 0) === 1`;
  const heldOrder = () => evaluate(`[...(${LENS}.arms[0].run.check?.held.get("solved-level") ?? [])]`);
  const firstRows = async ({ leftOut = false, notMoved = false } = {}) => {
    // Left out: the class's own ask made to do nothing on this page before the package's lens is made (a new page each time).
    await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.75, ONE, leftOut ? "C.prototype.ask = function () {};" : "");
    const at075 = await evaluate(rowKey(0.75)), at025 = await evaluate(rowKey(0.25)), line = await lineOf("solved");
    const first = await heldOrder();
    // Not moved: the page's checks' own ask made to do nothing from here (the lens's show and the line's ticker both ask by it).
    if (notMoved) await evaluate(`(${LENS}.checks.ask = () => {}, true)`);
    await seek(0.25);
    await unhold();
    const order = await heldOrder(), reader_ = await reader();
    return { ok: first.length === 1 && first[0] === at075 && order[0] === at075 && order[1] === at025 && reader_?.state === "sound" && /held so far, those of the time shown first/.test(line?.text ?? ""), first, order: order.slice(0, 4), at075, at025, state: reader_?.state, line: line?.text };
  };
  const shownFirst = await firstRows();
  check("grids: 15.10 the rows a check holds first: the field shown at 0.75 s, its check asked before it begins, the first row it holds is 0.75 s's, and the card says the time shown is held first; held there, the playhead sent to 0.25 s, the next row it holds is 0.25 s's (the ask moved with the playhead); the check then ends sound", shownFirst.ok, JSON.stringify(shownFirst));
  const leftOut = await firstRows({ leftOut: true }), again = await firstRows();
  check("grids: a planted fault is caught: the rows shown not asked for first (the check's own order)", !leftOut.ok && again.ok, JSON.stringify({ failedWithTheFault: !leftOut.ok, heldAgain: again.ok, leftOut: leftOut.order }));
  const notMoved = await firstRows({ notMoved: true }), againMoved = await firstRows();
  check("grids: a planted fault is caught: the ask not moved with the playhead", !notMoved.ok && againMoved.ok, JSON.stringify({ failedWithTheFault: !notMoved.ok, heldAgain: againMoved.ok, notMoved: notMoved.order }));

  // ---- 15.11 A run played while its check runs (VIEWER_AND_PACKAGER.md, section 19.12). The check paced at the row's own
  // gate (each row it holds, then 0.7 s), the run played from 0.25 s at a quarter speed while the check goes on: (a) the
  // check is asked for the playhead's own rows first, then only rows ahead of it (the reader's `firstWants`), never the
  // time before it as at rest; (b) each frame the field shows the newest saved row at or before the playhead the check
  // holds (as of that frame or within a read of it, 300 ms), as saved, said with its time and "being checked", the look of loading only
  // where it holds none, the playhead's own drawn level once held, never a time past the playhead; (c) the line under the
  // field's scale says what the picture is of, in view. Planted, each caught: the rows at rest asked while it plays; the
  // row behind the playhead left out (the picture drawn last, or the look of loading, stands); the line left out.
  const PACED = `${ROW}.paced = 0; C.gate = (run, check) => { if (run.id !== "solved" || !check) return null; const n = check.held.get("solved-level")?.size ?? 0; if (n === ${ROW}.paced) return null; ${ROW}.paced = n; return new Promise((done) => setTimeout(done, 700)); };`;
  const playedChecking = async (plant = "") => {
    await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, "null", PACED);
    if (plant) await evaluate(plant);
    return evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0], run = arm.run, source = arm.scene.field.source, frame = () => new Promise((done) => requestAnimationFrame(done));
      const keyOf = new Map([0, 0.25, 0.5, 0.75, 1].map((time) => { const rows = run.fieldRows("solved-level", time, "at"); return [rows.segment + "\\n" + rows.rows[0], time]; }));
      const frames = [], began = performance.now();
      lens.player.speed = 0.25;
      lens.player.play();
      while (performance.now() - began < 6000 && lens.player.playing && lens.timeOf(arm) < 0.95) {
        await frame();
        const t = lens.timeOf(arm), held = [...(run.check?.held.get("solved-level") ?? [])].map((key) => keyOf.get(key)).filter((time) => time !== undefined);
        const state = source.state, line = ${ROOT_}.querySelector("cells-legend .legend-scale-status"), box = line?.getBoundingClientRect(), legendBox = ${ROOT_}.querySelector("cells-legend")?.getBoundingClientRect();
        frames.push({ at: performance.now(), t, checking: run.check?.state === "checking", wants: (run.firstWants ?? []).map((want) => want.time), newest: held.filter((time) => time <= t + 1e-9).reduce((a, b) => Math.max(a, b), -1), status: state.status, stale: Boolean(state.stale), why: state.why ?? null, heldAt: state.stale ? state.heldAt : null, said: lens.chrome().legend.scale?.status ?? null, line: line?.textContent ?? null, inView: Boolean(line) && box.height > 0 && box.top >= legendBox.top && box.bottom <= Math.min(legendBox.bottom, innerHeight) });
      }
      lens.player.pause();
      return frames;
    })()`);
  };
  const playedRight = (frames) => {
    const during = frames.filter((one) => one.checking);
    // (a) After the playhead's own, only rows ahead of where it was when the check was asked.
    const asked = during.every((one) => one.wants.length >= 1 && one.wants.slice(1).every((time) => time > one.wants[0]));
    // (b) The newest row held at or before the playhead, or one held since a read ago (300 ms: a row the check held is read
    // for the picture once, unless the check left its files held), never older; or the playhead's own drawn level.
    const shows = during.map((one, k) => {
      if (one.status === "drawn" && !one.stale) return true;
      if (one.newest < 0) return one.status === "loading" && one.why === "checking";
      const then = [...during.slice(0, k + 1)].reverse().find((other) => other.at <= one.at - 300) ?? during[0];
      return one.stale && one.why === "checking" && one.heldAt <= one.newest && one.heldAt >= then.newest;
    });
    const behind = during.filter((one) => one.stale && one.why === "checking").length;
    const neverPast = frames.every((one) => one.heldAt === null || one.heldAt <= one.t + 1e-9);
    // (c) The line, in view, of this frame's state or the one before.
    const lineRight = during.every((one, k) => {
      const words = one.stale ? `Shown as at ${one.heldAt} s: the time shown is being checked` : one.status === "loading" ? "Being checked: drawn once the run's check holds it" : null;
      if (one.said !== words) return false;
      return words === null || ((one.line === words || one.line === during[k - 1]?.said) && one.inView);
    });
    return { ok: during.length >= 20 && behind >= 5 && asked && shows.every(Boolean) && neverPast && lineRight, during: during.length, behind, asked, shows: shows.filter(Boolean).length, neverPast, lineRight };
  };
  const playedFrames = await playedChecking();
  const played = playedRight(playedFrames);
  check("grids: 15.11 a run played while its check runs, the check paced: it is asked for the playhead's own rows first, then only rows ahead of the playhead; each frame the field shows the newest saved row at or before the playhead the check holds, as saved, said with its time and \"being checked\" (the look of loading only where it holds none, the playhead's own drawn once held, never a time past the playhead); the line under the field's scale says it, in view", played.ok, JSON.stringify({ played, frames: playedFrames.filter((_, k) => k % 6 === 0).slice(0, 12).map((one) => [one.t.toFixed(3), one.wants.join("/"), one.newest, one.stale ? one.heldAt : one.status]) }));
  const atRestPlayed = `(() => { const checks = ${LENS}.checks, real = checks.firstWants; checks.firstWants = function (run, shown) { const player = this.view.player, was = player.playing; player.playing = false; try { return real.call(this, run, shown); } finally { player.playing = was; } }; return true; })()`;
  const behindLeftOut = `(() => { ${LENS}.arms[0].scene.field.source.behind = () => null; return true; })()`;
  const lineLeftOut = `(() => { const lens = ${LENS}; lens.keptChrome = lens.chrome; lens.chrome = function () { const c = lens.keptChrome.call(this); if (c.legend?.scale) c.legend = { ...c.legend, scale: { ...c.legend.scale, status: null } }; return c; }; return true; })()`;
  for (const [name, plant] of [["the rows at rest (the times either side) asked of a run's check while the run plays", atRestPlayed], ["the newest row the check holds at or before the playhead left out while the run plays (the picture drawn last, or the look of loading, stands)", behindLeftOut], ["the line under the field's scale left out while the run plays during its check", lineLeftOut]]) {
    const failed = !playedRight(await playedChecking(plant)).ok, again = playedRight(await playedChecking()).ok;
    check(`grids: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  }
  await evaluate(ungate);

  // ---- 15.8 On a phone's window in the dark theme: the card's line of a check under way, and of a run refused with its
  // reader's codes, stand whole in the window.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  const whole = `(selector) => { const found = ${ROOT_}.querySelector(selector); if (!found) return false; const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight; }`;
  const cardOpen = async () => {
    await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
    await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    await atRest();
  };
  // And the line of what the field shows (section 19.12) on the legend's toggle, the legend folded: in view, unscrolled.
  const toggled = `(() => { const toggle = ${ROOT_}.querySelector("cells-legend .legend-toggle"), status = toggle?.querySelector(".legend-toggle-status"), box = status?.getBoundingClientRect(), folded = !${ROOT_}.querySelector("cells-legend")?.classList.contains("is-open"); return { folded, words: status?.textContent ?? null, inView: Boolean(box) && box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight }; })()`;
  const toggleRight = (found) => found.folded && found.words === "Being checked: drawn once the run's check holds it" && found.inView;
  await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, FIRST);
  await cardOpen();
  const narrowChecking = await evaluate(`(() => { const whole = ${whole}; return { line: whole('.sp-check[data-run="solved"][data-state="checking"]'), dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  narrowChecking.toggle = toggleRight(await evaluate(toggled));
  await picture("spatial-check-phone-checking");
  await unhold();
  await heldOpen(gridPackage("level-wrong"), SOLVED_FIELD, 0.25, "null");
  await cardOpen();
  const narrowRefused = await evaluate(`(() => { const whole = ${whole}; return { line: whole('.sp-check[data-run="solved"][data-state="refused"]'), codes: whole('.sp-check-problems[data-run="solved"]'), wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  await picture("spatial-check-phone-refused");
  check("grids: 15.8 on a phone's window in the dark theme, the card's line of a check under way, and of a run refused with the reader's codes, each stand whole in the window; while the check runs the line of what the field shows stands on the legend's toggle, the legend folded, in the window", Object.values(narrowChecking).every(Boolean) && Object.values(narrowRefused).every(Boolean), JSON.stringify({ narrowChecking, narrowRefused }));
  await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, FIRST, `const realChrome = v.current.constructor.prototype.chrome; v.current.constructor.prototype.chrome = function () { const c = realChrome.call(this); if (c.legend?.scale) c.legend = { ...c.legend, scale: { ...c.legend.scale, status: null } }; return c; };`);
  const togglePlanted = toggleRight(await evaluate(toggled));
  await heldOpen(GRID_PACKAGE, SOLVED_FIELD, 0.25, FIRST);
  const toggleAgain = toggleRight(await evaluate(toggled));
  check("grids: a planted fault is caught: the line of what the field shows left off the legend's toggle on a phone", !togglePlanted && toggleAgain, JSON.stringify({ failedWithTheFault: !togglePlanted, heldAgain: toggleAgain }));
  await unhold();
  await evaluate(ungate);
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
}
