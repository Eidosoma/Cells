// The browser check's rows of an exchange's marks, every body's trails, a body's card among many and 32 bodies played
// (tools/check_spatial.mjs, which runs them on the card with the packages it serves; docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 16): the fixture field-exchange (its bodies have no place: the marks alone) and the
// check's own exchange-many (32 bodies side by side, each with a pose, a shape and an exchange; tools/lib/
// spatial_test_packages.py), members-one and rods-many. Each number a row holds the picture to is the reader's own
// (`run.exchangeCells`, `run.exchangeTotals`), and a colour is the scale's own for that number; a pixel is read with
// everything but the marks (or the trails) hidden. Every "never draw" row has a fault planted in the page, which it must
// catch, and then hold again with the fault taken away.

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT }. */
export async function exchangeRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER } = t;
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const near = (a, b, most = 3) => Boolean(a && b) && a.every((value, n) => Math.abs(value - b[n]) <= most);
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  const seek = async (time) => {
    await evaluate(`(${LENS}.seek(${time}, "at"), true)`);
    await atRest();
  };
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`exchanges: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  // Marks forgotten (their keys), so that each is drawn anew from what the guest asks.
  const redraw = `${LENS}.arms.forEach((arm) => { const guest = ${LENS}.exchanges.guests.get(arm.run); if (guest) guest.key = null; }); ${LENS}.show(true); ${LENS}.stage.invalidate?.();`;

  /**
   * The pixels where cells' marks stand in an arm (`k`), read with everything but the marks hidden, and the colour the scale
   * gives the reader's own sum there over the stretch shown (every body's, or the one body's): [{ cell, pixel, wanted,
   * amount, bare }], `wanted` null where the reader names no such cell (no mark), `bare` the pixel with the marks hidden.
   */
  const markPixels = (k, cells) =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[${k}], guest = lens.exchanges.guests.get(arm.run), V3 = lens.root.position.constructor;
      if (!guest || !guest.grid) return null;
      const hidden = [], under = (o) => { for (let p = o; p; p = p.parent) if (p === guest.group) return true; return false; };
      lens.stage.scene.traverse((o) => { if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible && !under(o)) (hidden.push(o), (o.visible = false)); });
      lens.stage.scene.updateMatrixWorld(true);
      const gl = lens.stage.renderer.getContext(), out = [], want = guest.want;
      const found = arm.run.exchangeCells(guest.track.track_id, want.from, want.to, { entity: lens.exchanges.whose, member: guest.memberPlace(lens.exchanges.member) });
      const read = (x, y) => { const o = new Uint8Array(4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, o); return [o[0], o[1], o[2]]; };
      for (const cell of ${JSON.stringify(cells)}) {
        const place = [0, 0, 0], [nx, ny] = guest.grid.shape, half = guest.grid.values_at === "cell" ? 0.5 : 0;
        place[0] = guest.grid.low[0] + ((cell % nx) + half) * guest.grid.spacing[0];
        place[1] = guest.grid.low[1] + ((Math.floor(cell / nx) % ny) + half) * guest.grid.spacing[1];
        place[2] = guest.grid.low[2] + (Math.floor(cell / (nx * ny)) + half) * guest.grid.spacing[2];
        const p = new V3(place[0] - guest.base[0], place[1] - guest.base[1], place[2] - guest.base[2]).applyMatrix4(guest.group.matrixWorld).project(lens.stage.camera);
        const x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight);
        const at = found.status === "summed" ? [...found.cells].indexOf(cell) : -1, amount = at >= 0 ? found.amounts[at] : null;
        // Only this cell's mark drawn: every other instance shrunk to nothing for the read, so that no mark in front of it
        // is read in its place; then all as they were.
        const matrix = guest.mesh.instanceMatrix, kept = matrix.array.slice(), k = guest.cells ? [...guest.cells.cells].indexOf(cell) : -1;
        for (let n = 0; n < guest.mesh.count; n += 1) if (n !== k) for (let e = 0; e < 16; e += 1) matrix.array[16 * n + e] = e === 15 ? 1 : 0;
        matrix.needsUpdate = true;
        const pixel = read(x, y);
        matrix.array.set(kept);
        matrix.needsUpdate = true;
        guest.group.visible = false;
        const bare = read(x, y);
        guest.group.visible = true;
        out.push({ cell, pixel, bare, amount, wanted: amount === null ? null : lens.exchanges.scale().at(amount, [0, 0, 0]).map((v) => Math.round(v * 255)) });
      }
      for (const o of hidden) o.visible = true;
      lens.stage.invalidate?.();
      return out;
    })()`);
  /** Every mark the colour of the reader's own sum, and no mark where the reader names none. */
  const marksHold = (found, most = 3) => Array.isArray(found) && found.length > 0 && found.every((one) => (one.wanted === null ? near(one.pixel, one.bare, 2) : near(one.pixel, one.wanted, most)));
  const nowWords = () => evaluate(`${ROOT_}.querySelector(".sp-exchange-now")?.textContent ?? ""`);
  const readerCells = (k, from, to, entity = null) => evaluate(`(() => { const arm = ${LENS}.arms[${k}], guest = ${LENS}.exchanges.guests.get(arm.run); const f = arm.run.exchangeCells(guest.track.track_id, ${from}, ${to}, { entity: ${JSON.stringify(entity)} }); return { cells: [...f.cells], amounts: [...f.amounts] }; })()`);

  // ---- 1. Marks on the cells: 32 bodies side by side, each taking 0.01 (b + 1) amol from each cell it passes. Over the
  // whole run so far at 0.75 s, every mark is the reader's sum on its cell, in that sum's colour.
  await open("package=exchange-many&exchange=uptake&time=0.75");
  const some = await evaluate(`(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run); return [...g.cells.cells].filter((c, k) => k % 41 === 0).slice(0, 8); })()`);
  const atThree = await markPixels(0, some);
  const counted = await evaluate(`(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run), f = ${LENS}.arms[0].run.exchangeCells("uptake", -1, 0.75); return [g.mesh.count, f.cells.length, g.state.status]; })()`);
  check("exchanges: 1. each mark over the whole run so far is the reader's own sum on its cell, in its colour, one mark for each cell the reader names", marksHold(atThree) && counted[0] === counted[1] && counted[2] === "drawn", JSON.stringify({ counted, atThree: atThree?.slice(0, 3) }));
  check("exchanges: 1. the card says what is drawn: every body together, over which stretch, from which saved rows, how many cells", /what every body together took and gave over \(0, 0\.75\] s, its saved rows from 0 s to 0\.75 s: \d+ cells marked\./.test(await nowWords()), await nowWords());
  // Between two saved rows the stretch holds the same rows: the picture is the same, the reader's (0, 0.8] sums.
  const between = async () => {
    await seek(0.8);
    const found = await markPixels(0, some), rows = await evaluate(`${LENS}.exchanges.guests.get(${LENS}.arms[0].run).state.last`);
    return marksHold(found) && rows === 6;
  };
  check("exchanges: 1. between two saved rows nothing is drawn between them: the marks are the reader's sums of the rows saved so far", await between());
  await caught("an amount spread over the time between two saved rows", between, `(() => { const lens = ${LENS}, g = lens.exchanges.guests.get(lens.arms[0].run); g.realAsked = g.asked; g.asked = function (want) { const f = g.realAsked.call(g, want); if (f.status !== "summed") return f; const t = g.saved.times, u = Math.min(1, (want.to - t[want.last]) / 0.125); return { ...f, amounts: f.amounts.map((a) => a * (1 + u)) }; }; ${redraw} return true; })()`, `(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run); g.asked = g.realAsked; ${redraw} return true; })()`);
  // The last stretch, of the length set on the card: the reader's (0.5, 0.75] sums, and the address carries it.
  await seek(0.75);
  await evaluate(`(${LENS}.setExchangeWay({ stretch: "last", length: 0.25 }), true)`);
  await atRest();
  const lastCells = await readerCells(0, 0.5, 0.75), lastPixels = await markPixels(0, lastCells.cells.slice(0, 5));
  check("exchanges: 1. the last stretch before the playhead, of the length on the card: each mark the reader's sum over (0.5, 0.75], and the address carries it", marksHold(lastPixels) && new URL(await evaluate("location.href")).searchParams.get("exchange") === "uptake;last=0.25", JSON.stringify(lastPixels?.slice(0, 2)));
  await evaluate(`(${LENS}.setExchangeWay({ stretch: "sofar" }), true)`);
  await atRest();
  // A mark or a trail taken from the field's values: drawing the marks reads nothing of the field.
  const noField = async () => {
    const counts = await evaluate(`(() => { const run = ${LENS}.arms[0].run, seen = { n: 0 }; for (const name of ["field", "fieldRow", "fieldBox", "fieldRows", "prepareField"]) { run["real_" + name] ??= run[name]; run[name] = function (...args) { seen.n += 1; return run["real_" + name].apply(this, args); }; } ${redraw} for (const name of ["field", "fieldRow", "fieldBox", "fieldRows", "prepareField"]) run[name] = run["real_" + name]; return seen.n; })()`);
    return counts === 0;
  };
  check("exchanges: 5. the marks are drawn from the exchange alone: nothing of the field's values is read for them", await noField());
  await caught("a mark taken from the field's values", noField, `(() => { const lens = ${LENS}, g = lens.exchanges.guests.get(lens.arms[0].run); g.realAsked = g.asked; g.asked = function (want) { g.run.fieldRows("level", want.to, "at"); return g.realAsked.call(g, want); }; return true; })()`, `(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run); g.asked = g.realAsked; return true; })()`);
  // With the field's slice drawn under the marks: both scales in the legend, the marks as before.
  await open("package=exchange-many&exchange=uptake&field=level%3Bacross%3Dz%3Bat%3D-5&time=0.75");
  const both = await evaluate(`(() => { const l = ${LENS}.chrome().legend; return { scale: l.scale?.unit ?? null, more: (l.scales ?? []).map((s) => [s.unit, s.ticks.map((tick) => tick.text)]) }; })()`);
  const under = await markPixels(0, some);
  // With the field shown the stage is dressed without its filmic light: a mark's colour is read within 5 of 255 there.
  check("exchanges: 1. with the field's slice under them the marks are the reader's sums, and the legend holds the field's scale and the marks' own, which says which way is taking", marksHold(under, 5) && both.scale === "uM" && both.more.length === 1 && both.more[0][0] === "amol" && /\(given\)$/.test(both.more[0][1][0]) && /\(taken\)$/.test(both.more[0][1][2]), JSON.stringify({ both, under: under?.filter((one) => !(one.wanted === null ? near(one.pixel, one.bare, 2) : near(one.pixel, one.wanted))) }));
  await picture("exchanges-field");
  // As the playhead moves, the card's words are written in place: what the marks show and what the field shows change, and
  // nothing is put into the card or taken from it, so that the browser need not look through all it holds again for the
  // page's rules that ask it (spatial_card.js, sayIn). Planted, for each of the two lines: a new text put in at each change.
  let inPlace = null;
  const saidInPlace = async () => {
    const read = () => evaluate(`[...${ROOT_}.querySelectorAll(".sp-controls :is(.sp-exchange-now, .sp-field-now)")].map((line) => line.textContent)`);
    await seek(0.5);
    const was = await read();
    await evaluate(`(() => { const card = ${ROOT_}.querySelector(".sp-controls"), seen = (window.putAnew = { card, n: 0 }); seen.watch = new MutationObserver((records) => (seen.n += records.length)); seen.watch.observe(card, { childList: true, subtree: true }); return true; })()`);
    await seek(0.75);
    const now = await read(), seen = await evaluate(`(() => { const seen = window.putAnew; seen.n += seen.watch.takeRecords().length; seen.watch.disconnect(); return { anew: seen.n, stands: seen.card.isConnected }; })()`);
    inPlace = { ...seen, changed: now.filter((words, k) => words !== was[k]).length };
    return seen.stands && seen.anew === 0 && inPlace.changed === 2;
  };
  check("exchanges: 1. as the playhead moves the card's words of the marks and of the field change in place: nothing is put into the card and nothing taken from it", await saidInPlace(), JSON.stringify(inPlace));
  const nowLine = `${ROOT_}.querySelector(".sp-exchange-now")`;
  await caught("the card's words of the marks put in as a new text at each change", saidInPlace, `(${LENS}.exchanges.nowElement = ${nowLine}, true)`, `(${LENS}.exchanges.nowElement = ${nowLine}.firstChild, true)`);
  await caught("the card's words of the field put in as a new text at each change", saidInPlace, `(Object.defineProperty(${LENS}.card.fieldLines[0].line, "lastChild", { configurable: true, get: () => null }), true)`, `delete ${LENS}.card.fieldLines[0].line.lastChild`);

  // ---- 1. One body's own share, every body's added: the fixture's body-0 and body-1 both name cell 186 at 0.625 and
  // 0.75 s, one taking and one giving. The run `taken` has no body with a place: the marks are drawn alone.
  await open("package=field-exchange&exchange=level-exchange&time=0.75");
  const all = await markPixels(0, [186, 128]);
  const share = async () => {
    const one = await markPixels(0, [186]), words = await nowWords(), reader = await readerCells(0, -1, 0.75, "body-1");
    return marksHold(one) && one[0].amount === reader.amounts[reader.cells.indexOf(186)] && /what Body 1's own share took and gave/.test(words);
  };
  await evaluate(`(${LENS}.setExchangeWay({ whose: "body-1" }), true)`);
  await atRest();
  check("exchanges: 1. every body's marks add the bodies' shares on a cell two bodies met; one body's are its own share, and the card says whose", marksHold(all) && all[0].wanted !== null && all[1].wanted === null && (await share()), JSON.stringify(all));
  await caught("one body's marks holding another body's share (every body's drawn for one)", share, `(() => { const lens = ${LENS}, g = lens.exchanges.guests.get(lens.arms[0].run); g.realAsked = g.asked; g.asked = (want) => g.run.exchangeCells(g.track.track_id, want.from, want.to, { entity: null }); ${redraw} return true; })()`, `(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run); g.asked = g.realAsked; ${redraw} return true; })()`);
  await evaluate(`(${LENS}.setExchangeWay({ whose: null }), true)`);
  await atRest();
  const allWords = async () => /what every body together took and gave/.test(await nowWords());
  check("exchanges: 5. every body's marks are said to be every body's", await allWords(), await nowWords());
  await caught("every body's marks said to be one body's", allWords, `(() => { const ex = ${LENS}.exchanges; ex.realWhose = ex.whoseWords; ex.whoseWords = () => "Body 1's own share"; ex.guests.forEach((g) => (g.saidKey = "x")); ${LENS}.show(true); return true; })()`, `(() => { const ex = ${LENS}.exchanges; ex.whoseWords = ex.realWhose; ex.guests.forEach((g) => (g.saidKey = "x")); ${LENS}.show(true); return true; })()`);
  // A slot not used: body-1's name the cell (8, 5, 1), 128, where the medium is not, with the amount 0: no mark there.
  const unused = async () => (await markPixels(0, [128]))?.[0]?.wanted === null && near((await markPixels(0, [128]))[0].pixel, (await markPixels(0, [128]))[0].bare, 2);
  check("exchanges: 5. no mark on a cell named only by a slot not used", await unused());
  await caught("a mark on a cell from a slot not used", unused, `(() => { const lens = ${LENS}, g = lens.exchanges.guests.get(lens.arms[0].run); g.realAsked = g.asked; g.asked = function (want) { const f = g.realAsked.call(g, want); if (f.status !== "summed") return f; const cells = Uint32Array.from([...f.cells, 128]).sort(), amounts = Float64Array.from(cells, (c) => (c === 128 ? 0.5 : f.amounts[[...f.cells].indexOf(c)])); return { ...f, cells, amounts }; }; lens.arms[0].run.realCells ??= lens.arms[0].run.exchangeCells; ${redraw} return true; })()`, `(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run); g.asked = g.realAsked; ${redraw} return true; })()`);
  // The sign as recorded: what body-0 gave to the two levels at the nodes, positive to the field.
  await open("package=field-exchange&exchange=two-levels-exchange%3Bmember%3Dm1&time=0.5");
  const signed = async () => {
    const cells = (await readerCells(0, -1, 0.5)).cells.slice(0, 4), found = await markPixels(0, cells), ticks = await evaluate(`${LENS}.exchanges.legend().scale.ticks.map((tick) => tick.text)`);
    return marksHold(found) && found.every((one) => one.amount > 0) && /\(given\)$/.test(ticks[2]) && /\(taken\)$/.test(ticks[0]);
  };
  check("exchanges: 1. an exchange positive to the field: each node's mark the reader's sum, its colour on the side the legend says is given", await signed());
  await caught("the sign turned against `positive`", signed, `(() => { const lens = ${LENS}, g = lens.exchanges.guests.get(lens.arms[0].run); g.realAsked = g.asked; g.asked = function (want) { const f = g.realAsked.call(g, want); return f.status === "summed" ? { ...f, amounts: f.amounts.map((a) => -a) } : f; }; ${redraw} return true; })()`, `(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run); g.asked = g.realAsked; ${redraw} return true; })()`);
  // A late read is never painted: each read slowed by the store's own hook; the playhead sent to a stretch whose rows are
  // not held and at once back; once every read has ended the marks are the playhead's own.
  await open("package=field-exchange&exchange=level-exchange%3Blast%3D0.25&time=0.5");
  const late = async () => {
    await evaluate(`(() => { const lens = ${LENS}; lens.arms[0].run.store.delay = () => new Promise((done) => setTimeout(done, 1200)); lens.arms[0].run.releaseExchange("level-exchange"); lens.seek(1, "at"); lens.seek(0.5, "at"); return true; })()`);
    await atRest();
    await until(`!${LENS}.exchanges.busy`, 20000);
    await evaluate(`(${LENS}.arms[0].run.store.delay = null, true)`);
    await atRest();
    const reader = await readerCells(0, 0.25, 0.5), found = await markPixels(0, reader.cells.slice(0, 4));
    return marksHold(found) && (await evaluate(`${LENS}.exchanges.guests.get(${LENS}.arms[0].run).want.to`)) === 0.5;
  };
  check("exchanges: 5. a read that ends after the playhead has moved on is never painted: the marks are the playhead's own stretch", await late());
  await caught("a late read painted (the read's stretch drawn when it ends)", late, `(async () => { const lens = ${LENS}, g = lens.exchanges.guests.get(lens.arms[0].run); await g.run.prepareExchange(g.track.track_id, 0.75, 1); g.realPlace = g.place; g.place = function (time, side, origin, scene) { g.draw({ ...g.want, from: 0.75, to: 1, key: "late" }); g.carry(time, side, origin, scene); }; return true; })()`, `(() => { const g = ${LENS}.exchanges.guests.get(${LENS}.arms[0].run); if (g.realPlace) g.place = g.realPlace; ${redraw} return true; })()`);

  // ---- 1. A body's card: what it took over the stretch, as the reader's total with its unit and way; and row by row.
  await open("package=exchange-many&exchange=uptake&time=0.75&select=spatial%3Aside-by-side%3Abody-5");
  await until(`Boolean(${ROOT_}.querySelector("cells-panel .sp-exchange-total[data-total]"))`, 20000).catch(() => {});
  const card = await evaluate(`(() => { const p = ${ROOT_}.querySelector("cells-panel .sp-exchange-total"); return { text: p?.textContent ?? "", total: Number(p?.dataset.total), reader: ${LENS}.arms[0].run.exchangeTotals("uptake", -1, 0.75, { entity: "body-5" }).total, chart: Boolean(${ROOT_}.querySelector("cells-panel .sp-exchange-chart svg")) }; })()`);
  check("exchanges: 1. a body's card says what it took over the stretch, the reader's total with its unit and way, and charts its rows as marks", card.total === card.reader && /^Over the whole run so far: [\d.,]+ amol taken from the field \(its own share, the reader's total of \d+ saved rows: [\d.,]+ amol, positive taken from the field\)\.$/.test(card.text) && card.chart, JSON.stringify(card));
  // A body's chart of its rows tells a masked row from one that moved nothing (the reader's `rows_read`): a row the body's
  // mask leaves out while it lives is no mark, never a mark at nought, and each row the reader read of the body's own is
  // a mark. Body 6's row at 3/8 s is masked (it has no pose then). On a phone in the dark, the chart's words say so,
  // inside the window. Planted: a masked row drawn as nought (the reader's count of rows read not looked at).
  const chartRead = () =>
    evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0], run = arm.run, body = "body-5";
      const series = await lens.exchanges.seriesOf(arm, body);
      // The reader's own (its own call, whatever the page was given), row by row as the chart takes them: each row of the
      // body's own read, and each masked one, in its life.
      const totals = Object.getPrototypeOf(run).exchangeTotals;
      let read = 0, masked = 0;
      for (let g = 0; g + 1 < series.segs.length; g += 1) {
        for (let r = series.segs[g] + 1; r < series.segs[g + 1]; r += 1) {
          const side = series.limits[g] && r === series.segs[g + 1] - 1 ? "before" : "at";
          if (!run.lives(body, series.t[r], side)) continue;
          const found = totals.call(run, "uptake", series.t[r - 1], series.t[r], { entity: body });
          if (found.status === "summed") found.rows_read > 0 ? (read += 1) : (masked += 1);
        }
      }
      const figure = ${ROOT_}.querySelector("cells-panel .sp-exchange-chart"), d = figure?.querySelector("path.sp-marks")?.getAttribute("d") ?? "", box = figure?.getBoundingClientRect();
      return { read, masked, drawn: (d.match(/M/g) ?? []).length, charted: series.ok.reduce((sum, ok) => sum + ok, 0), words: figure?.textContent ?? "", inside: Boolean(box) && box.width > 0 && box.left >= 0 && box.right <= innerWidth, dark: matchMedia("(prefers-color-scheme: dark)").matches };
    })()`);
  const chartHeld = (found) => found.masked >= 1 && found.read >= 4 && found.drawn === found.read && found.charted === found.read && found.words.includes("a row its mask leaves out has no mark");
  const reselect = `(() => { const v = ${VIEWER}, lens = ${LENS}; lens.exchanges.charted?.clear(); v.select(null); v.select("spatial:side-by-side:body-5"); return true; })()`;
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await evaluate(reselect);
  await atRest();
  await until(`Boolean(${ROOT_}.querySelector("cells-panel .sp-exchange-chart path.sp-marks"))`, 20000).catch(() => {});
  await evaluate(`(() => { ${ROOT_}.querySelector("cells-panel .sp-exchange-chart")?.scrollIntoView({ block: "nearest" }); return true; })()`);
  const rowsCharted = await chartRead();
  check("exchanges: 1. on a phone in the dark theme, a body's chart of its rows draws no mark for a row its mask leaves out (never a mark at nought) and a mark for each row the reader read of its own, and says so inside the window", chartHeld(rowsCharted) && rowsCharted.inside && rowsCharted.dark, JSON.stringify({ ...rowsCharted, words: rowsCharted.words.slice(0, 160) }));
  await picture("exchanges-rows-phone");
  await caught("a masked row drawn as nought", async () => {
    await until(`Boolean(${ROOT_}.querySelector("cells-panel .sp-exchange-chart path.sp-marks"))`, 20000).catch(() => {});
    return chartHeld(await chartRead());
  }, `(() => { const run = ${LENS}.arms[0].run, real = Object.getPrototypeOf(run).exchangeTotals; run.exchangeTotals = function (...args) { const found = real.apply(this, args); return found.status === "summed" && args[3]?.entity ? { ...found, rows_read: Math.max(1, found.rows_read ?? 0) } : found; }; return ${reselect}; })()`, `(() => { delete ${LENS}.arms[0].run.exchangeTotals; return ${reselect}; })()`);
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: t.WIDTH, height: t.HEIGHT, deviceScaleFactor: 1, mobile: false });

  // ---- 2. Every body's trail at once: 32 bodies, body-5 chosen. Each joined only within its body's unbroken stretches
  // (body-5's pose masked at 0.375 s, the stream cut at 0.5 s, 0.5 to 0.75 s past the largest gap).
  await open("package=exchange-many&trails=whole%40body-5&time=1&select=spatial%3Aside-by-side%3Abody-5");
  await until(`Boolean(${LENS}.trails.held.get(${LENS}.arms[0].run)?.trails)`, 20000).catch(() => {});
  const joined = () => evaluate(`(() => { const tr = ${LENS}.trails.held.get(${LENS}.arms[0].run).trails; return { five: tr.drawn(5), seven: tr.drawn(7), zero: tr.drawn(0), own: [tr.own.drawRange.start, tr.own.drawRange.count, 2 * tr.pairStart[5]], words: ${ROOT_}.querySelector(".sp-trails-says")?.textContent ?? "" }; })()`);
  const trails = await joined();
  const rightly = (found) => same(found.five, [[0, 1], [1, 2], [6, 7], [7, 8]]) && same(found.seven, [[3, 4], [6, 7], [7, 8]]) && found.zero.length === 6;
  check("trails: 2. every body's trail in one draw, each joined only where the run has its body between two saved places (never across a masked place, a segment's edge or a gap), the chosen body's drawn in full", rightly(trails) && trails.own[0] === trails.own[2] && trails.own[1] === 8 && /^The trails of 32 bodies of the kind of Body 6: each whole path, 288 saved places in one draw, [\d.]+ KiB on the card\./.test(trails.words), JSON.stringify(trails));
  await caught("a trail joined across a gap, a masked place and a segment's edge", async () => rightly(await joined()), `(() => { const lens = ${LENS}, held = lens.trails.held.get(lens.arms[0].run); const Trails = held.trails.constructor; held.realTrails = held.trails; held.trails = new Trails(held.trails.run, held.trails.bodies.map((one) => ({ id: one.id, places: { ...one.places, stretches: Int32Array.from([0, one.places.n]) } }))); held.trails.choice = lens.trails; lens.trail(); lens.show(true); return true; })()`, `(() => { const lens = ${LENS}, held = lens.trails.held.get(lens.arms[0].run); held.trails.dispose(); held.trails = held.realTrails; lens.trail(); lens.show(true); return true; })()`);
  // The last stretch: the places in (0.625, 0.875], as long as the exchange's stretch; coloured by the level each met.
  await open("package=exchange-many&trails=last%40body-5&exchange=uptake%3Blast%3D0.25&time=0.875&select=spatial%3Aside-by-side%3Abody-0");
  await evaluate(`(${LENS}.setColour("level-met"), true)`);
  await atRest();
  await until(`Boolean(${LENS}.trails.held.get(${LENS}.arms[0].run)?.trails?.valued)`, 20000).catch(() => {});
  const last = await evaluate(`(() => { const lens = ${LENS}, tr = lens.trails.held.get(lens.arms[0].run).trails, run = lens.arms[0].run, n = tr.n; const row = 7, value = run.sample("level-met", tr.rows.t[row], "at", { entity: "body-0" }).value, rgb = lens.colouring ? lens.colouring.scale.at(value, [0, 0, 0]).map((v) => Math.round(v * 255)) : null; return { zero: tr.drawn(0), colour: [...tr.colours.subarray(3 * row, 3 * row + 3)], rgb, own: tr.own.drawRange.start === 0 }; })()`);
  check("trails: 2. the last stretch before the playhead, as long as the exchange's, each stretch in the colour of the level its body met at the saved place it ends at", same(last.zero, [[6, 7]]) && near(last.colour, last.rgb, 1) && last.own, JSON.stringify(last));
  await picture("trails-last");

  // ---- 4. A body's card charts a quantity that lists members: the member chosen, as the workbench does.
  await open("package=members-one&time=0.5");
  const memberButton = await evaluate(`(() => { const lens = ${LENS}, body = [...lens.arms[0].run.entities.values()].find((e) => lens.workbench.offeredMembers().some((item) => item.entity_id === e.id)); if (!body) return null; ${VIEWER}.select("spatial:" + lens.arms[0].run.id + ":" + body.id); return body.id; })()`);
  await atRest();
  const charted = await evaluate(`(() => { const button = ${ROOT_}.querySelector("cells-panel .sp-part-member"); if (!button) return null; const said = button.textContent, member = button.dataset.member; button.click(); const chart = ${LENS}.workbench.charts.at(-1); return { said, member, series: chart?.series.map((s) => [s.track_id, s.member_id]) }; })()`);
  check("charts: 4. a body's card charts a quantity of it that lists members, the member chosen, as the workbench starts one", Boolean(memberButton) && Boolean(charted) && charted.series?.[0]?.[1] === charted.member && /^Chart its .+: .+$/.test(charted.said), JSON.stringify({ memberButton, charted }));

  // ---- 32 bodies with five turning parts, played: over 30 drawn frames, what the page does is counted (not timed): the
  // card's values are written at most four times a second, no geometry is made after the first frames, and the page's
  // layout is read once a frame at most.
  await open("package=rods-many&time=0");
  const played = await evaluate(`(async () => {
    const v = ${VIEWER}, lens = ${LENS}, info = lens.stage.renderer.info.memory, frames = [];
    // The frames in which the card's table of values is written (not how many of its values: a frame writes many).
    let writes = 0, reads = 0, wrote = false;
    const watch = new MutationObserver(() => (wrote = true));
    watch.observe(v.viewCard.querySelector(".sp-values") ?? v.viewCard, { subtree: true, childList: true, characterData: true });
    const real = v.blockedRects;
    v.blockedRects = function () { reads += 1; return real.call(this); };
    lens.player.play();
    // The first frames (ten at least) make what a part's sweep needs; and the threads fade into their swept forms at true
    // speed over about half a second (VIEWER_AND_PACKAGER.md, section 19.13): counted once every part is wholly where its
    // judgement stands (sixty frames at most), so that its sweep's first wholly swept frame is among the first frames.
    const settled = () => lens.arms.every((arm) => [...(arm.sharpShown?.values() ?? [])].every((value) => value === 0 || value === 1));
    for (let k = 0; k < 60 && (k < 10 || !settled()); k += 1) await new Promise((resolve) => requestAnimationFrame(resolve));
    const geometries = info.geometries, began = performance.now();
    writes = 0;
    wrote = false;
    reads = 0;
    for (let k = 0; k < 30; k += 1) {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      await new Promise((resolve) => setTimeout(resolve, 0));
      if (wrote) (writes += 1), (wrote = false);
    }
    const seconds = (performance.now() - began) / 1000;
    lens.player.pause?.();
    watch.disconnect();
    v.blockedRects = real;
    return { writes, reads, seconds, made: info.geometries - geometries, playing: true };
  })()`);
  check("rods: 32 bodies with five turning parts played for 30 frames: no geometry made after the first frames, the card's table of many values written in at most four frames a second, the page's layout read at most once a frame", played.made === 0 && played.writes <= Math.ceil(4 * played.seconds) + 1 && played.reads <= 31, JSON.stringify(played));

  // ---- 6. The whole picture, as one address (section 17): the fixture bodies-in-medium (served as `t.MEDIUM`) opened with
  // its field as a see-through volume, every body drawn by its model and coloured by the level it met on the field's
  // scale, what moved marked over the last stretch, every body's trail, body-0 chosen with its card open on how it is
  // modelled. Read against the reader's own numbers.
  if (t.MEDIUM) {
    const WHOLE = `package=${t.MEDIUM}&body=rod-bacterium.ecoli&field=level%3Bdrawn%3Dvolume&colour=level-met&exchange=uptake%3Blast%3D0.25&trails=last%40body-0&select=spatial%3Aswimming%3Abody-0&time=1`;
    await open(WHOLE);
    await until(`Boolean(${LENS}.trails.held.get(${LENS}.arms[0].run)?.trails) && ${LENS}.exchanges.guests.get(${LENS}.arms[0].run)?.state.status === "drawn"`, 30000).catch(() => {});
    await atRest();
    const whole = await evaluate(`(() => {
      const lens = ${LENS}, v = ${VIEWER}, arm = lens.arms[0], run = arm.run, guest = lens.exchanges.guests.get(run), trails = lens.trails.held.get(run)?.trails;
      const shown = lens.fields.of(arm)?.drawn?.() ?? null, reader = run.exchangeCells("uptake", 0.75, 1);
      const met = run.sample("level-met", lens.timeOf(arm), "at", { entity: "body-0" });
      return {
        body: lens.bodies?.id ?? null, guessed: Boolean(lens.bodies?.guessed),
        field: lens.fields.id, volume: shown?.volume ?? null,
        colour: lens.colouring?.trackId ?? null, shared: Boolean(lens.colouring && lens.fields.scale && lens.colouring.scale === lens.fields.scale), met: met.value ?? null,
        marks: guest ? [guest.state.status, guest.cells?.cells.length ?? 0, reader.cells?.length ?? -1] : null,
        trails: trails ? [trails.bodies.length, trails.drawn(0).length] : null,
        selected: v.state.selected, card: v.shadowRoot.querySelector("cells-panel")?.textContent.includes("How it is modelled") ?? false,
        address: Object.fromEntries(["package", "body", "field", "colour", "exchange", "trails", "select", "time"].map((key) => [key, new URL(location.href).searchParams.get(key)])),
      };
    })()`);
    const marked = whole.marks && whole.marks[1] > 0 ? await markPixels(0, (await readerCells(0, 0.75, 1)).cells.slice(0, 4)) : null;
    check("whole: 6. the whole picture, one address: the field a see-through volume, every body drawn by its model (no guess), coloured by the level it met on the field's scale, what moved marked over the last stretch (each mark the reader's sum), every body's trail, body-0 chosen with its card on how it is modelled; the address keeps every word", whole.body === "rod-bacterium.ecoli" && !whole.guessed && whole.field === "level" && whole.volume === true && whole.colour === "level-met" && whole.shared && whole.marks?.[0] === "drawn" && whole.marks[1] === whole.marks[2] && whole.marks[1] > 0 && marksHold(marked) && whole.trails?.[0] === 32 && whole.trails[1] > 0 && whole.selected === "spatial:swimming:body-0" && whole.card && whole.address.exchange === "uptake;last=0.25" && whole.address.trails === "last@body-0" && whole.address.colour === "level-met" && whole.address.body === "rod-bacterium.ecoli", JSON.stringify({ whole, marked: marked?.slice(0, 2) }));
    await picture("whole-picture");
  }
}
