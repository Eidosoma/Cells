// The browser check's rows of a large sheet and of a recorded summary (tools/check_spatial.mjs, which runs them on the
// card with the packages it serves; docs/spatial_replay_v2/POPULATIONS.md, "A large sheet", "Summaries", "How the view
// would draw it" and "What the view must never draw"; VIEWER_AND_PACKAGER.md, section 13): the fixture
// `junctions-compact`, the sheet of the fixture `junctions` stated through populations; the check's own
// `junctions-recorded`, the fixture `junctions` with its one seam stated as recorded rather than as an illustration, as
// the compact form's seam column is; the check's own `sheet-renumbered`, the compact sheet with its cells numbered 10, 13,
// 17 and 20 in place of 0 to 3 (tools/lib/spatial_test_packages.py); and the fixture `populations`, whose three summaries
// are its members' own (a count in a box, a mean size, five bins of the sizes). Every number a row holds the page to is
// written by hand from the fixtures' rules, or is the reader's own; every "never draw" row has a fault planted in the
// page, which it must catch, and then hold again with the fault taken away.

/** The packages the rows need, by the names the check serves them under. */
export const SHEET_COMPACT = "junctions-compact";
export const SHEET_EXPLICIT = "junctions";
export const SHEET_RECORDED = "junctions-recorded";
export const SHEET_RENUMBERED = "sheet-renumbered";
export const SUMMARY_PACKAGE = "populations";

/** The times the two pictures of one sheet are held the same at: its saved samples, 1/4 s apart, and between two. */
const TIMES = [0, 0.25, 0.375, 0.5, 1];

/**
 * Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER,
 * WIDTH, HEIGHT }.
 */
export async function sheetRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER } = t;
  const LENS = `${VIEWER}.current`;
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  /**
   * A package opened for a picture to be held against another page's: in the rich look held whole (`look=full`), so that
   * neither page's look steps down on its own frames' times (src/core/look.js), and with contact shade off, whose noise
   * three.js makes anew at random in each page (GTAOPass): what is left of the look is the same at every opening.
   */
  const openHeld = async (query) => {
    await open(`${query}&look=full`);
    await evaluate(`(${VIEWER}.stage.look.set("contact", false), true)`);
    await atRest();
  };
  /** A fault planted in the page must make `reading` fail; with it taken away, `reading` must hold again. */
  const caught = async (name, reading, plant, undo, of = "a large sheet") => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`${of}: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  /**
   * The picture the stage draws, every pixel, read back from the graphics card: { w, h, data } (RGBA, bottom row first).
   */
  const pixels = async () => {
    const shot = await evaluate(`(() => { const lens = ${LENS}, gl = lens.stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, out = new Uint8Array(w * h * 4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); let s = ""; for (let k = 0; k < out.length; k += 32768) s += String.fromCharCode.apply(null, out.subarray(k, k + 32768)); return { w, h, data: btoa(s) }; })()`);
    return { w: shot.w, h: shot.h, data: Buffer.from(shot.data, "base64") };
  };
  /** Where two pictures differ: how many pixels, and the box that holds them { x0, y0, x1, y1 } (y down), or null. */
  const differ = (a, b) => {
    if (a.w !== b.w || a.h !== b.h) return { count: Infinity, box: null, size: [a.w, a.h, b.w, b.h] };
    let count = 0, x0 = Infinity, y0 = Infinity, x1 = -1, y1 = -1;
    for (let p = 0; p < a.w * a.h; p += 1) {
      const k = 4 * p;
      if (a.data[k] === b.data[k] && a.data[k + 1] === b.data[k + 1] && a.data[k + 2] === b.data[k + 2] && a.data[k + 3] === b.data[k + 3]) continue;
      count += 1;
      const x = p % a.w, y = a.h - 1 - Math.floor(p / a.w);
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
    return { count, box: count ? { x0, y0, x1, y1 } : null };
  };
  /** The two pictures of `one` and `other`, each opened at `time` (and coloured by `colour`, where given) as openHeld opens them: where they differ. */
  const pair = async (one, other, time, colour = null, only = null) => {
    const query = (name) => `package=${name}&time=${time}${colour ? `&colour=${colour}` : ""}`;
    await openHeld(query(one));
    if (only) {
      // The one run of `one` shown alone, as the other package's one run is.
      await evaluate(`(${LENS}.setArms(${JSON.stringify(only)}), true)`);
      await until(`${LENS}.arms.length === 1 && ${LENS}.arms[0].run.id === ${JSON.stringify(only[0])} && ${LENS}.built`, 30000);
      await atRest();
    }
    const a = await pixels();
    await openHeld(query(other));
    const b = await pixels();
    return differ(a, b);
  };

  // ---- 1. One sheet stated two ways is one picture. The fixture junctions-compact states the sheet of the fixture
  // junctions through populations; the check's own junctions-recorded is that fixture with its one seam stated as what
  // the run records, as the compact form's seam column is (the fixture states it as an illustration, drawn in another
  // finish and tone). At each time, uncoloured and coloured by the cells' amounts (one track of one id in both), every
  // pixel of the two pictures is the same; and so is the compact sheet with its cells numbered apart from their places.
  const held = [];
  const twice = await pair(SHEET_COMPACT, SHEET_COMPACT, 0.25);
  check("a large sheet: one package opened twice is one picture, pixel for pixel (what the rows below rest on)", twice.count === 0, JSON.stringify(twice));
  for (const time of TIMES) {
    for (const colour of [null, "cell-amount"]) {
      held.push({ time, colour, recorded: await pair(SHEET_RECORDED, SHEET_COMPACT, time, colour), renumbered: await pair(SHEET_RENUMBERED, SHEET_COMPACT, time, colour) });
    }
  }
  check("a large sheet: the sheet stated through populations is the picture of the same sheet stated entity by entity, pixel for pixel, at five times, saved and between two, uncoloured and coloured by the cells' amounts; and so is it with its cells numbered apart from their places", held.every((item) => item.recorded.count === 0 && item.renumbered.count === 0), JSON.stringify(held.filter((item) => item.recorded.count || item.renumbered.count)));

  // ---- The fixture junctions itself states its seam as an illustration: the two pictures differ there alone. Every
  // pixel that differs lies within the box of the seam's rod on the screen (its two ends, (1, 1, 0.5) and (3, 3, 0.5) nm,
  // projected, and a few pixels round them for its width and its shading).
  const seamBox = () =>
    evaluate(`(() => { const lens = ${LENS}, stage = lens.stage, camera = stage.camera, arm = lens.arms[0], origin = lens.originOf(arm, lens.timeOf(arm), lens.player.side), s = arm.scene.scale, rect = stage.renderer.domElement, w = rect.width, h = rect.height; const ends = [[1, 1, 0.5], [3, 3, 0.5]].map(([x, y, z]) => { const v = new camera.position.constructor((x - origin[0]) * s, (y - origin[1]) * s, (z - origin[2]) * s).project(camera); return [(v.x + 1) / 2 * w, (1 - v.y) / 2 * h]; }); return { x0: Math.min(ends[0][0], ends[1][0]), y0: Math.min(ends[0][1], ends[1][1]), x1: Math.max(ends[0][0], ends[1][0]), y1: Math.max(ends[0][1], ends[1][1]) }; })()`);
  const real = await pair(SHEET_EXPLICIT, SHEET_COMPACT, 0.25, null, ["junctions-a"]);
  const rod = await seamBox(), pad = 12;
  const inside = real.box && real.box.x0 >= rod.x0 - pad && real.box.x1 <= rod.x1 + pad && real.box.y0 >= rod.y0 - pad && real.box.y1 <= rod.y1 + pad;
  check("a large sheet: against the fixture junctions, which states its seam as an illustration, the two pictures differ only within the box of that seam on the screen", real.count > 0 && inside, JSON.stringify({ real, rod }));

  // ---- Planted: the compact sheet's bands found by entity id, as a sheet whose faces are entities finds them (none: its
  // junctions are rows, not entities), and its junctions drawn between the wrong two cells (each junction's second end the
  // next junction's). Each makes the two pictures differ.
  await openHeld(`package=${SHEET_RECORDED}&time=0.25`);
  const explicit = await pixels();
  await openHeld(`package=${SHEET_COMPACT}&time=0.25`);
  const compactSame = async () => differ(explicit, await pixels()).count === 0;
  const redraw = `lens.arms.forEach((arm) => { const d = arm.scene.surfaces[0]; d.edges.clear(); for (const list of d.rods.values()) for (const rods of list) rods.dispose(); d.rods.clear(); d.joined = null; }); lens.show(true)`;
  await caught(
    "the compact sheet's bands found by entity id, as an explicit sheet's are",
    compactSame,
    `(() => { const lens = ${LENS}, d = lens.arms[0].scene.surfaces[0]; d.planted = d.joining; d.joining = []; ${redraw}; })()`,
    `(() => { const lens = ${LENS}, d = lens.arms[0].scene.surfaces[0]; d.joining = d.planted; ${redraw}; })()`
  );
  await caught(
    "a junction of the compact form drawn between the wrong two cells (each one's second end the next one's)",
    compactSame,
    `(() => { const lens = ${LENS}, d = lens.arms[0].scene.surfaces[0], run = d.run, real = run.population.bind(run); run.planted = real; run.population = (id, time, side, more) => { const found = real(id, time, side, more); if (id !== "joins" || found.status !== "read") return found; const to = Uint32Array.from(found.to, (v, k) => found.to[(k + 1) % found.to.length]); return { ...found, to }; }; ${redraw}; })()`,
    `(() => { const lens = ${LENS}, run = lens.arms[0].run; run.population = run.planted; delete run.planted; ${redraw}; })()`
  );
  const ROOT_ = `${VIEWER}.shadowRoot`;
  const textOf = (selector) => evaluate(`[...${ROOT_}.querySelectorAll(${JSON.stringify(selector)})].map((item) => item.textContent)`);
  const pressOn = async (selector) => {
    await evaluate(`${ROOT_}.querySelector(${JSON.stringify(selector)}).click()`);
    await atRest();
  };
  const chooseOn = async (label, value) => {
    await evaluate(`(() => { const select = ${ROOT_}.querySelector(${JSON.stringify(`select[aria-label=${JSON.stringify(label)}]`)}); select.value = ${JSON.stringify(value)}; select.dispatchEvent(new Event("change")); })()`);
    await atRest();
  };
  /** Where a place of the run's world (nm) stands on the screen, in the picture's pixels from the window's top left. */
  const screenOf = (place) =>
    evaluate(`(() => { const lens = ${LENS}, stage = lens.stage, camera = stage.camera, arm = lens.arms[0], origin = lens.originOf(arm, lens.timeOf(arm), lens.player.side), s = arm.scene.scale, rect = stage.renderer.domElement.getBoundingClientRect(); const v = new camera.position.constructor((${place[0]} - origin[0]) * s, (${place[1]} - origin[1]) * s, (${place[2]} - origin[2]) * s).project(camera); return { x: rect.left + ((v.x + 1) / 2) * rect.width, y: rect.top + ((1 - v.y) / 2) * rect.height }; })()`);
  /** A press of the mouse at a place of the window, as a visitor's. */
  const pressAt = async (at) => {
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
  };
  const facts = () => evaluate(`(() => { const v = ${VIEWER}, panel = v.current.describe(v.state.selected); return panel ? Object.fromEntries(panel.facts) : null; })()`);

  // ---- 2. A sheet's cells have what a population's members have. A press on a cell's face picks it as a member: its
  // panel says it is drawn as a face of the sheet, its life and its values, and each quantity of its junctions at each of
  // them with which way it counts positive (by hand: cell 1 at 0.25 s is joined by joins:0 from cell 0 and joins:2 to
  // cell 3, each with a flow of 0.5 amol/s). A press on a band picks its junction, with its two ends by name.
  async function memberRows() {
    await open(`package=${SHEET_COMPACT}&time=0.25`);
    await pressAt(await screenOf([3, 1, 0.5]));
    const cell = { selected: await evaluate(`${VIEWER}.state.selected`), facts: await facts() };
    await pressAt(await screenOf([2, 0.6, 0.5]));
    const band = { selected: await evaluate(`${VIEWER}.state.selected`), facts: await facts() };
    check(
      "a large sheet: 2. a press on a face picks its cell as a member, its panel its face, its life, its values and its junctions' quantities with their way; a press on a band its junction, with its two ends",
      cell.selected === "spatial:junctions-a:cells:1" && cell.facts?.["Drawn as"] === "a face of the surface of A sheet of cells: the face its population's table puts it at, its row" && cell.facts?.["Its life in the run"]?.startsWith("From the start to the end · alive at the time shown") && cell.facts?.["Amounts in each cell"]?.startsWith("First: 2 amol") && cell.facts?.["The flow through each junction, at its junctions"] === "Junction 0 (joins), with Cell 0: 0.5 amol/s, counted positive from Cell 0 to Cell 1 · Junction 2 (joins), with Cell 3: 0.5 amol/s, counted positive from Cell 1 to Cell 3 · simulated" && band.selected === "spatial:junctions-a:joins:0" && band.facts?.["Its first end"] === "Cell 0" && band.facts?.["Its second end"] === "Cell 1",
      JSON.stringify({ cell, band })
    );
    await picture("spatial-sheet-cell");
    // The list of parts: one line for the cells and one for the junctions (in three tables), each with the viewer's count;
    // a cell found by its number, in the list and on the card (the renumbered sheet, whose cell 17 is face 2).
    const listed = await evaluate(`${VIEWER}.current.sections("")[0].entities.slice(0, 2).map((item) => item.label)`);
    await open(`package=${SHEET_RENUMBERED}&time=0.25`);
    await evaluate(`(() => { const box = ${ROOT_}.querySelector('.sp-crowd-number[aria-label^="Find a cell"]'); box.value = "17"; })()`);
    await evaluate(`${ROOT_}.querySelector('.sp-crowd-number[aria-label^="Find a cell"]').closest(".sp-crowd-find").querySelector(".sp-crowd-go").click()`);
    await atRest();
    const found = await evaluate(`${VIEWER}.state.selected`);
    check("a large sheet: 2. the list has one line for its cells and one for its junctions, each with the viewer's count, and the card finds a cell by its number", JSON.stringify(listed) === JSON.stringify(["A sheet of cells: 4 alive at 0.25 s (the viewer's count)", "The sheet's junctions: 5 (joins), 1 (bath-joins), 1 (node-joins) alive at 0.25 s (the viewer's count)"]) && found === "spatial:junctions-a:cells:17", JSON.stringify({ listed, found }));
    // A chart of a junction's quantity names it (`track@joins:0`), and the viewer's own count and histogram of the
    // junctions are labelled as its own (by hand: five junctions' flows at 0.25 s, 0.5 four times and 0.25 once).
    await open(`package=${SHEET_COMPACT}&time=0.25&charts=${encodeURIComponent("line(joins-flow@joins:0)")}&population=${encodeURIComponent("of=joins-flow")}`);
    await until(`${LENS}.workbench.open && !${LENS}.workbench.busy`, 30000);
    await atRest();
    const chart = await evaluate(`${ROOT_}.querySelector(".sp-bench")?.textContent ?? ""`);
    const counts = await textOf(".sp-crowd-count"), histogram = (await textOf(".sp-crowd-histogram figcaption"))[0] ?? "";
    check(
      "a large sheet: 2. a chart of a junction's quantity names the junction, and the viewer's own count of each population and histogram of the junctions' flow are labelled as the viewer's",
      chart.includes("Junction 0") && counts.length === 4 && counts[0].startsWith("4 alive at 0.25 s, of the 4 its table (epoch c0) lists: worked out by the viewer") && histogram === "Worked out by the viewer from the saved row at 0.25 s only, not recorded: The flow through each junction, least 0.25 amol/s, most 0.5 amol/s, over 5, in 12 equal bins.",
      JSON.stringify({ chart, counts, histogram })
    );
    await picture("spatial-sheet-card");
  }

  // ---- 3. A recorded summary said as what it is (the fixture populations at 0.75 s): each one's statistic, what it is a
  // statistic of, where, and its origin, under the population's name; the recorded count beside the viewer's own count
  // and the recorded distribution beside the viewer's own histogram, each labelled, never merged. The recorded numbers
  // are the reader's own; the viewer's count is by hand (7 alive at 0.75 s, of the 8 its table lists).
  async function summaryRows() {
    await open(`package=${SUMMARY_PACKAGE}&time=0.75&population=${encodeURIComponent("of=sizes")}`);
    const read = () =>
      evaluate(`(() => { const lens = ${VIEWER}.current, run = lens.arms[0].run, root = ${ROOT_}, all = (selector) => [...root.querySelectorAll(selector)].map((item) => item.textContent); const count = run.sample("count-in-box", 0.75), bins = run.sample("size-bins", 0.75); return { said: all(".sp-crowd-summary"), viewer: all(".sp-crowd-count"), recorded: all(".sp-crowd-recorded"), caption: all(".sp-recorded-distribution figcaption"), bins: all(".sp-recorded-bins"), bars: root.querySelectorAll(".sp-recorded-bar").length, own: all(".sp-crowd-histogram figcaption"), count: count.value, counts: Array.from(bins.values ?? []), members: run.tracks.get("size-bins").members.map((member) => [member.low, member.high]) }; })()`);
    const now = await read();
    const binsWords = now.members.map(([low, high], k) => `[${low}, ${high}) nm: ${now.counts[k]}`).join(" · ");
    const recordedHeld = (seen) => seen.recorded.length === 2 && seen.recorded[0] === `Recorded by the run: Bodies in the box, ${seen.count} at 0.75 s (a saved sample, saved at 0.75 s). The run's own number, not worked out by the viewer.` && seen.viewer.length === 1 && seen.viewer[0].startsWith("7 alive at 0.75 s, of the 8 its table (epoch p1) lists: worked out by the viewer") && seen.count !== 7;
    const binsHeld = (seen) => seen.bins.length === 1 && seen.bins[0] === binsWords && seen.bars === seen.members.length && seen.members.every(([low, high], k) => low === k + 1 && high === k + 2);
    check(
      "summaries: 3. each recorded summary is said as what it is (its statistic, of what, where, its origin) under the population's name; the recorded count stands beside the viewer's own, each labelled, and the recorded distribution beside the viewer's own histogram, its bins half open in their recorded order, each labelled",
      now.said.length === 3 &&
        now.said[0] === "Bodies in the box: recorded by the run, the count of the bodies in a box from (-16, -1, -1) to (0, 9, 1) nm in the frame “world” · simulated (Invented numbers, written as a model's output would be)." &&
        now.said[1].startsWith("The bodies' mean size: recorded by the run, the mean of “The bodies' sizes” over the bodies · simulated") &&
        now.said[2].startsWith("The bodies' sizes, in bins: recorded by the run, the distribution of “The bodies' sizes” over the bodies, in 5 bins, each from its low edge up to and not including its high edge, in the order the run records them") &&
        recordedHeld(now) && binsHeld(now) && now.caption[0]?.startsWith("Recorded by the run at 0.75 s, not worked out by the viewer: The bodies' sizes, in bins, 5 bins") && now.own[0]?.startsWith("Worked out by the viewer from the saved row at 0.75 s only, not recorded"),
      JSON.stringify(now)
    );
    await picture("spatial-summaries");
    // ---- 4. Never drawn: a recorded count replaced by the viewer's; the two merged into one number; a bin drawn closed at
    // its high edge. Each planted in the card's own words, each caught.
    await caught(
      "a recorded count replaced by the viewer's",
      async () => recordedHeld(await read()),
      `(() => { const card = ${LENS}.card; card.keptRecorded = card.recordedWords; card.recordedWords = function (arm, track) { const found = this.view.crowd.count(arm, arm.run.populations.get(track.summary.population_id)); return this.keptRecorded(arm, track).replace(/, [^ ]+ at /, \`, \${found.count} at \`); }; card.readout(); })()`,
      `(() => { const card = ${LENS}.card; card.recordedWords = card.keptRecorded; card.readout(); })()`,
      "summaries"
    );
    await caught(
      "the recorded count and the viewer's merged into one number",
      async () => recordedHeld(await read()),
      `(() => { const card = ${LENS}.card; card.keptReadout = card.crowdReadout; card.crowdReadout = function () { card.keptReadout.call(this); const line = this.crowdLines[0].line, recorded = this.recordedLines[0].line; line.textContent = line.textContent.replace(/^\\d+ alive/, (words) => \`\${Number(words.split(" ")[0]) + Number(recorded.textContent.match(/, (\\d+) at /)[1])} alive\`); recorded.remove(); this.recordedLines = this.recordedLines.slice(1); }; card.readout(); })()`,
      `(() => { const card = ${LENS}.card; card.crowdReadout = card.keptReadout; ${VIEWER}.current.onChrome?.(); })()`,
      "summaries"
    );
    await caught(
      "a bin drawn closed at its high edge",
      async () => binsHeld(await read()),
      `(() => { const card = ${LENS}.card; card.keptBin = card.binWords; card.binWords = (member, unit) => card.keptBin(member, unit).replace(")", "]"); card.readout(); })()`,
      `(() => { const card = ${LENS}.card; card.binWords = card.keptBin; card.readout(); })()`,
      "summaries"
    );
  }

  // ---- 6. On a phone's window in the dark theme: the card's sheet and summaries, and the legend's junctions, in the window.
  async function narrowRows() {
    const inWindow = async (selector, words = null) => {
      const found = await page("Runtime.evaluate", { expression: `(() => { const found = [...${ROOT_}.querySelectorAll(${JSON.stringify(selector)})].find((item) => ${words === null} || item.textContent.includes(${JSON.stringify(words ?? "")})); const fold = found?.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found?.scrollIntoView({ block: "nearest" }); return found; })()` });
      if (!found.result?.objectId) return false;
      const box = await page("DOM.getBoxModel", { objectId: found.result.objectId }).catch(() => null);
      const size = await evaluate("({ width: innerWidth, height: innerHeight })");
      const quad = box?.model?.border ?? [];
      const xs = [quad[0], quad[2], quad[4], quad[6]], ys = [quad[1], quad[3], quad[5], quad[7]];
      return quad.length === 8 && Math.min(...xs) >= -0.5 && Math.max(...xs) <= size.width + 0.5 && Math.min(...ys) >= -0.5 && Math.max(...ys) <= size.height + 0.5 && Math.max(...xs) > Math.min(...xs);
    };
    await page("DOM.enable");
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    const opened = async (query) => {
      await open(query);
      await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
      await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
      await atRest();
    };
    await opened(`package=${SUMMARY_PACKAGE}&time=0.75&population=${encodeURIComponent("of=sizes")}`);
    const summaries = { said: await inWindow(".sp-crowd-summary"), recorded: await inWindow(".sp-crowd-recorded"), distribution: await inWindow(".sp-recorded-distribution"), own: await inWindow(".sp-crowd-histogram"), dark: await evaluate(`matchMedia("(prefers-color-scheme: dark)").matches`), wide: await evaluate("document.documentElement.scrollWidth <= innerWidth") };
    await picture("spatial-summaries-phone");
    await opened(`package=${SHEET_COMPACT}&time=0.25`);
    const sheet = { head: await inWindow(".sp-crowd-head", "drawn as the faces of"), junctions: await inWindow(".sp-crowd-head", "each as a band on the edge"), find: await inWindow(".sp-crowd-find"), wide: await evaluate("document.documentElement.scrollWidth <= innerWidth") };
    await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
    await atRest();
    await evaluate(`${ROOT_}.querySelector(".legend-toggle").click()`);
    await atRest();
    const legend = { junctions: await inWindow("cells-legend .legend-item", "A junction"), wide: await evaluate("document.documentElement.scrollWidth <= innerWidth") };
    await picture("spatial-sheet-phone-legend");
    check("a large sheet and summaries: 6. on a phone's window in the dark theme, the card's summaries (said, recorded beside the viewer's, the distribution beside the viewer's histogram), its sheet's two populations, and the legend's junctions stand in the window", [summaries, sheet, legend].every((group) => Object.values(group).every(Boolean)), JSON.stringify({ summaries, sheet, legend }));
    await page("Emulation.setEmulatedMedia", { features: [] });
    await page("Emulation.setDeviceMetricsOverride", { width: t.WIDTH, height: t.HEIGHT, deviceScaleFactor: 1, mobile: false });
  }

  await memberRows();
  await summaryRows();
  await narrowRows();
}
