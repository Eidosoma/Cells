// The browser check's rows of how a part is modelled (tools/check_spatial.mjs, which runs them on the card with the
// packages it serves; docs/spatial_replay_v2/MODELLED_PARTS.md, "How the view would draw it" and "What the view must never
// draw"; VIEWER_AND_PACKAGER.md, section 15): the fixture driven-shaft and its variants (tools/lib/spatial_modelled_packages.mjs),
// a run of 32 rods (rods-many), and the engine's own run, the one package whose entries a real run wrote. Every words a row
// holds the card to are the package's own, read from its view in the page; every "never draw" row has a fault planted in
// the page, which it must catch, and then hold again with the fault taken away.

import { MODELLED_PACKAGE, modelledPackage } from "./spatial_modelled_packages.mjs";

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, ROTOR }. */
export async function modelledRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, ROTOR } = t;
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
    check(`modelled: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  const select = async (id) => {
    await evaluate(`${VIEWER}.select(${JSON.stringify(id)})`);
    await atRest();
  };
  /** The panel's lead as drawn: its words in order, each entry's id and fields, its anchors, and the panel's facts' labels. */
  const card = () =>
    evaluate(`(() => {
      const panel = ${ROOT_}.querySelector("cells-panel"), lead = panel?.querySelector(".sp-modelled");
      const entries = [...(lead?.querySelectorAll(".sp-modelled-entry") ?? [])].map((entry) => ({ id: entry.dataset.entry, fields: Object.fromEntries([...entry.querySelectorAll(".sp-modelled-fields > dt")].map((dt) => [dt.textContent, dt.nextElementSibling.querySelector("ul") ? [...dt.nextElementSibling.querySelectorAll("li")].map((li) => li.textContent) : dt.nextElementSibling.textContent])) }));
      const sides = [...(lead?.querySelectorAll(".sp-modelled-side") ?? [])].map((side) => ({ run: side.dataset.run, arm: side.querySelector(".sp-modelled-arm")?.textContent ?? null, fields: Object.fromEntries([...side.querySelectorAll(".sp-modelled-fields > dt")].map((dt) => [dt.textContent, dt.nextElementSibling.querySelector("ul") ? [...dt.nextElementSibling.querySelectorAll("li")].map((li) => li.textContent) : dt.nextElementSibling.textContent])), none: side.querySelector(".sp-modelled-none")?.textContent ?? null }));
      return { first: lead?.firstElementChild?.className ?? null, firstWords: lead?.firstElementChild?.textContent ?? null, heading: lead?.querySelector("h3")?.textContent ?? null, none: lead?.querySelector(":scope > .sp-modelled-none")?.textContent ?? null, entries, sides, marked: lead?.querySelector(".sp-modelled-marked")?.textContent ?? null, anchors: lead ? lead.querySelectorAll("a").length : -1, buttons: [...(lead?.querySelectorAll("button") ?? [])].map((button) => button.className.split(" ").find((name) => name.startsWith("sp-")) + ":" + button.textContent), facts: [...panel.querySelectorAll(".facts > dt")].map((dt) => dt.textContent), text: lead?.textContent ?? "" };
    })()`);
  /** Each run's own entries of how it is modelled, as its view holds them: { run: { id: entry } }. */
  const declared = () => evaluate(`Object.fromEntries(${LENS}.arms.map((arm) => [arm.run.id, Object.fromEntries((arm.run.view.detail?.physical_approximation ?? []).map((entry) => [entry.id, entry]))]))`);
  /** An entry's fields as the card must show them: each field the run gives, under its own name, as written. */
  const wanted = (entry) => Object.fromEntries([["says", "What it says"], ["model", "The model"], ["equations", "Its equations"], ["resolved", "What is resolved"], ["eliminated", "What is eliminated"], ["assumptions", "Its assumptions"], ["validity", "What it holds for"], ["evidence", "Its evidence"]].filter(([key]) => entry[key] !== undefined).map(([key, name]) => [name, entry[key]]));
  const outline = () => evaluate(`${LENS}.outline?.state() ?? null`);
  /** The screen point (CSS pixels) of an entity's place at the playhead: its frame's origin. */
  const screenOfEntity = (k, entity) =>
    evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[${k}], V3 = lens.root.position.constructor, rect = lens.stage.renderer.domElement.getBoundingClientRect(); lens.stage.scene.updateMatrixWorld(true); let at = null; arm.scene.group.traverse((node) => { if (at || !node.isInstancedMesh || typeof node.userData.pick !== "function") return; for (let i = 0; i < node.count && !at; i += 1) if (node.userData.pick({ object: node, instanceId: i }) === ${JSON.stringify(`spatial:`)} + arm.run.id + ":" + ${JSON.stringify(entity)}) { const m = new node.matrixWorld.constructor(); node.getMatrixAt(i, m); at = new V3().setFromMatrixPosition(m.premultiply(node.matrixWorld)); } }); if (!at) return null; const p = at.project(lens.stage.camera); return { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height }; })()`);
  /** Every pixel the stage draws, summed: two sums, so that no two pictures that differ could easily give one. */
  const shot = () => evaluate(`(() => { const lens = ${LENS}, gl = lens.stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, out = new Uint8Array(w * h * 4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); let a = 0, b = 0; for (let k = 0; k < out.length; k += 1) { a = (a + out[k]) % 4294967291; b = (b + a) % 4294967291; } return a + ":" + b; })()`);

  // ---- 1. What can be pressed shows that it can: the pointer over the body outlines it on the card, by its own shapes'
  // instances only; let go, the picture is as it was; a press outlines what it chose (a touch's first press chooses).
  await open(`package=${MODELLED_PACKAGE}&time=1.25`);
  const plain = await shot(), at = await screenOfEntity(0, "body-0");
  await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: at.x, y: at.y, button: "none", buttons: 0 });
  await until(`${LENS}.hovered === "spatial:drag-1:body-0"`, 5000).catch(() => {});
  await atRest();
  const hovered = { id: await evaluate(`${LENS}.hovered`), state: await outline(), shot: await shot() };
  // Only the meshes a press would choose the body by: each hull's instances are the body's own.
  const own = () => evaluate(`(() => { const lens = ${LENS}, out = []; for (const [mesh, hull] of lens.outline.hulls) if (hull.mesh.visible) { if (hull.rows) for (let j = 0; j < hull.n; j += 1) out.push(mesh.userData.pick({ object: mesh, instanceId: hull.rows[j] })); else out.push(mesh.userData.pick({ object: mesh })); } return out.every((id) => id === lens.hovered || id === lens.selected) && out.length > 0; })()`);
  check("modelled: 1. the pointer over a body outlines it, on the card, by its own shapes alone", hovered.id === "spatial:drag-1:body-0" && hovered.state.shown.length > 0 && hovered.shot !== plain && (await own()), JSON.stringify({ hovered: hovered.id, state: hovered.state }));
  await caught("every mesh outlined, whatever the pointer is over", own, `(() => { const lens = ${LENS}, o = lens.outline; o.realFind = o.find; o.find = (arms, id, wanted) => { for (const arm of arms) arm.scene.group.traverse((node) => node.isInstancedMesh && node.userData.pick && !node.userData.unpickable && wanted.set(node, { rows: new Set(Array.from({ length: node.count }, (_, k) => k)) })); }; o.key = ""; lens.outlined(); return true; })()`, `(() => { const lens = ${LENS}, o = lens.outline; o.find = o.realFind; o.key = ""; lens.outlined(); return true; })()`);
  // While it plays, the outline moves with what it outlines: each hull's matrices are its instances' own after each placing.
  const follows = () => evaluate(`(() => { const lens = ${LENS}; for (const [mesh, hull] of lens.outline.hulls) if (hull.mesh.visible && hull.rows) for (let j = 0; j < hull.n; j += 1) for (let e = 0; e < 16; e += 1) if (Math.abs(hull.mesh.instanceMatrix.array[j * 16 + e] - mesh.instanceMatrix.array[hull.rows[j] * 16 + e]) > 1e-6) return false; return true; })()`);
  await select("spatial:drag-1:shaft-0");
  for (const time of [1.5, 2]) await evaluate(`(${LENS}.seek(${time}, "at"), true)`);
  await atRest();
  check("modelled: 1. what is chosen is outlined too, and the outline moves with it as the playhead moves", (await follows()) && (await outline()).shown.length > 0);
  await caught("an outline that stays where it was drawn", async () => {
    await evaluate(`(${LENS}.seek(2.5, "at"), true)`);
    await atRest();
    return follows();
  }, `(() => { const o = ${LENS}.outline; o.realFollow = o.follow; o.follow = () => {}; return true; })()`, `(() => { const o = ${LENS}.outline; o.follow = o.realFollow; o.follow(); return true; })()`);
  await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: 4, y: HEIGHT - 4, button: "none", buttons: 0 });
  await select(null);
  await evaluate(`(${LENS}.seek(1.25, "at"), ${LENS}.setHover(null), true)`);
  await atRest();
  check("modelled: 1. with the pointer gone and nothing chosen, the picture is as it was, pixel for pixel", (await shot()) === plain && (await outline()).shown.length === 0);

  // A member of a population is outlined by its own row; a part a body model of the viewer's draws, by that model's mesh.
  await open(`package=populations&time=0.25`);
  await evaluate(`(${LENS}.setHover("spatial:bodies-a:bodies:0"), true)`);
  await atRest();
  const member = await outline();
  await open(`package=moving-rod&time=0.25&body=rod-bacterium.ecoli`);
  await evaluate(`(${LENS}.setHover("spatial:rates-1:rod-0"), true)`);
  await atRest();
  const modelled = { body: await evaluate(`${LENS}.bodies.id`), state: await outline(), own: await own() };
  check("modelled: 1. a member of a population is outlined by its own row, and a body drawn with one of the viewer's models by the model's own mesh", same(member.shown, [{ member: 0, all: false, drawn: true }]) && modelled.body === "rod-bacterium.ecoli" && modelled.state.shown.length > 0 && modelled.state.shown.every((one) => one.drawn) && modelled.own, JSON.stringify({ member, modelled }));

  // ---- 2. A part's card: how it is modelled first (its illustration before anything else), every field of each entry
  // that applies under its own name and as the run wrote it; then how it was recorded and drawn, its state, and what
  // of it is drawn for context last.
  await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial:drag-1:shaft-0`);
  const shaft = await card(), runs = await declared();
  const fieldsRead = (said, run, of = runs) => said.entries.length > 0 && said.entries.every((entry) => same(entry.fields, wanted(of[run][entry.id])));
  check("modelled: 2. a part's card says how it is modelled first, its illustration before anything, every field of each entry that applies under its own name, as the run wrote it", shaft.first === "sp-modelled-illustration" && shaft.heading === "How it is modelled" && same(shaft.entries.map((entry) => entry.id), ["invented", "speed-rule"]) && fieldsRead(shaft, "drag-1"), JSON.stringify({ first: shaft.first, entries: shaft.entries }));
  check("modelled: 2. then how it was recorded and how it is drawn, its state at the time shown, and what of it is drawn for context last", same(shaft.facts.slice(4, 7), ["How it was recorded", "How it is drawn", "Drawn as"]) && shaft.facts.at(-1).endsWith(": illustrations") && shaft.facts.includes("Angular speed"), JSON.stringify(shaft.facts));
  // Never a link or a name made from words: the card has no anchor, and its only presses open the run's own entries.
  const wordsOnly = async () => {
    const said = await card();
    return said.anchors === 0 && said.buttons.every((one) => one.startsWith("sp-modelled-open:") || one.startsWith("sp-part-"));
  };
  check("modelled: 2. the run's words are words: no anchor, and no press but each entry's own card", await wordsOnly(), JSON.stringify((await card()).buttons));
  await caught("a model's words made a link", wordsOnly, `(() => { const lead = ${ROOT_}.querySelector("cells-panel .sp-modelled"), dd = lead.querySelector(".sp-modelled-fields dd"); const a = document.createElement("a"); a.href = "#" + dd.textContent; a.textContent = dd.textContent; dd.replaceChildren(a); return true; })()`, `(() => { ${VIEWER}.renderPanel(); return true; })()`);
  // A press on an entry's id opens its own card.
  await evaluate(`${ROOT_}.querySelector('cells-panel .sp-modelled-entry[data-entry="speed-rule"] .sp-modelled-open').click()`);
  await atRest();
  check("modelled: 2. a press on an entry's id opens its own card, said to be opened from the part", (await evaluate(`${VIEWER}.state.selected`)) === "spatial-entry:drag-1:speed-rule@shaft-0");
  // A part no entry applies to: the package states nothing of how it is modelled, and no entry is shown.
  await open(`package=${modelledPackage("unmodelled")}&time=1.25&select=spatial:drag-1:body-0`);
  const noneRead = async () => {
    const said = await card();
    return said.none === "The package states nothing of how Body is modelled." && said.entries.length === 0;
  };
  check("modelled: 2. a part no entry applies to says that the package states nothing of how it is modelled", await noneRead(), JSON.stringify(await card()));
  await caught("a model said for a part no entry applies to", noneRead, `(() => { const entry = ${LENS}.arms[0].run.view.detail.physical_approximation[0]; entry.realTo = entry.applies_to; entry.applies_to = "run"; ${VIEWER}.renderPanel(); return true; })()`, `(() => { const entry = ${LENS}.arms[0].run.view.detail.physical_approximation[0]; entry.applies_to = entry.realTo; ${VIEWER}.renderPanel(); return true; })()`);
  // A shape drawn as an illustration says so before anything of how the run models it.
  await open(`package=${MODELLED_PACKAGE}&time=1.25&select=spatial:drag-1:body-0`);
  const illustrationFirst = async () => {
    const said = await card();
    return said.first === "sp-modelled-illustration" && said.firstWords.startsWith("Its shape is an illustration");
  };
  check("modelled: 2. a shape drawn as an illustration says so before anything of how the run models it", await illustrationFirst());
  await caught("an illustration's card that reads as a model of the run", illustrationFirst, `(() => { const lens = ${LENS}, real = lens.inspector.find.bind(lens.inspector); lens.inspector.realFind = real; lens.inspector.find = (id) => { const found = real(id); if (!found) return found; const d = found.describe.bind(found); found.describe = () => { const said = d(); said.modelled.illustration = null; return said; }; return found; }; ${VIEWER}.renderPanel(); return true; })()`, `(() => { const lens = ${LENS}; lens.inspector.find = lens.inspector.realFind; ${VIEWER}.renderPanel(); return true; })()`);
  // The places kept for the pieces, the numbers as it ran and what it reads and sets give nothing while the package gives none.
  check("modelled: 6. no row of pieces, of numbers as it ran, or of what is read and set, while the package gives none", !/pieces|as it ran|reads and|it sets/i.test((await card()).text));

  // ---- 3. What made the package, where the manifest says it in one of the recorder's three forms; anything else passed over.
  const madeOf = async (name) => {
    await open(`package=${name}&time=0`);
    return evaluate(`(() => { const found = ${ROOT_}.querySelector(".sp-made-from"); return found ? [found.dataset.form, found.textContent] : null; })()`);
  };
  const made = { snapshot: await madeOf(modelledPackage("snapshot")), producer: await madeOf(modelledPackage("producer")), odd: await madeOf(modelledPackage("odd")), engine: await madeOf(ROTOR) };
  check("modelled: 3. the card says what made the package in the recorder's three forms (a frozen snapshot, a checkout, a producer that ran no engine), and passes over anything else", made.snapshot?.[0] === "snapshot" && made.producer?.[0] === "producer" && made.producer[1].startsWith("Made by an invented producer at revision v0.1.2") && made.engine?.[0] === "checkout" && made.odd === null, JSON.stringify(made));

  // ---- 4. Three ways to a component: from the list of what the run models on the card (a press opens it and marks what
  // it applies to; one of the whole run marks nothing, and says so), from the colour's legend, and from a chart's series.
  await open(`package=${modelledPackage("apart")}&time=1.25`);
  const listed = await evaluate(`[...${ROOT_}.querySelectorAll(".sp-models-list > li")].map((item) => [item.dataset.entry, item.textContent])`);
  await evaluate(`${ROOT_}.querySelector('.sp-models-list > li[data-entry="speed-rule"] button').click()`);
  await atRest();
  const marking = { selected: await evaluate(`${VIEWER}.state.selected`), state: await outline(), marked: (await card()).marked };
  await evaluate(`${ROOT_}.querySelector('.sp-models-list > li[data-entry="invented"] button').click()`);
  await atRest();
  const whole = { state: await outline(), marked: (await card()).marked };
  check("modelled: 4. the card lists what the runs model, each with what it applies to in each run; a press opens one and marks what it applies to in the scene; one of the whole run marks nothing and says so", same(listed.map(([id]) => id), ["invented", "speed-rule", "one-only", "two-only"]) && listed[2][1].includes("Drag 2 pN nm s/rad: states none of this id") && marking.selected === "spatial-entry:drag-1:speed-rule" && marking.state.shown.length > 0 && marking.marked.startsWith("What it applies to is marked in the scene (1 part)") && whole.state.shown.length === 0 && whole.marked === "It speaks of the whole run: nothing in the scene is marked for it.", JSON.stringify({ listed, marking, whole }));
  await picture("spatial-modelled-list");
  await evaluate(`(${LENS}.setColour("shaft-speed"), true)`);
  await atRest();
  const keyed = await evaluate(`[...${ROOT_}.querySelectorAll("cells-legend .legend-scale-more")].map((item) => item.dataset.select)`);
  await evaluate(`${ROOT_}.querySelector("cells-legend .legend-scale-more").click()`);
  await atRest();
  const fromLegend = await evaluate(`${VIEWER}.state.selected`);
  await evaluate(`(() => { const bench = ${LENS}.workbench; bench.add({ kind: "line", series: [{ track_id: "shaft-speed", entity_id: "shaft-0", member_id: null, worked: null }] }); bench.toggle(true); return true; })()`);
  await atRest();
  await until(`Boolean(${ROOT_}.querySelector(".sp-bench-modelled"))`, 10000).catch(() => {});
  await select(null);
  await evaluate(`${ROOT_}.querySelector(".sp-bench-modelled")?.click()`);
  await atRest();
  const fromChart = await evaluate(`${VIEWER}.state.selected`);
  check("modelled: 4. from what it gives: a press on the colour's legend and on a chart's series opens the entry that applies to that quantity", same(keyed, ["spatial-entry:drag-1:speed-rule"]) && fromLegend === "spatial-entry:drag-1:speed-rule" && fromChart === "spatial-entry:drag-1:speed-rule", JSON.stringify({ keyed, fromLegend, fromChart }));

  // ---- 5. Two runs side by side: an entry's card sets each run's own entry of that id under its own name; an entry one
  // run alone states is that run's, and the other says it states none. Never the other's in its place.
  await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial-entry:drag-1:speed-rule`);
  const sideRead = async () => {
    const said = await card(), runs = await declared(), labels = await evaluate(`Object.fromEntries(${LENS}.arms.map((arm) => [arm.run.id, arm.label]))`);
    return said.sides.length === 2 && said.sides.every((side) => side.arm === labels[side.run] && same(side.fields, wanted(runs[side.run]["speed-rule"]))) && !same(said.sides[0].fields, said.sides[1].fields);
  };
  check("modelled: 5. in two runs an entry's card sets each run's own entry of that id side by side, each under its run's name", await sideRead(), JSON.stringify((await card()).sides));
  await caught("one run's entry shown under the other run's name", sideRead, `(() => { const lens = ${LENS}, real = lens.inspector.find.bind(lens.inspector); lens.inspector.realFind = real; lens.inspector.find = (id) => { const found = real(id); if (!found || !id.startsWith("spatial-entry:")) return found; const d = found.describe.bind(found); found.describe = () => { const said = d(), sides = said.modelled.sides; [sides[0].entry, sides[1].entry] = [sides[1].entry, sides[0].entry]; return said; }; return found; }; ${VIEWER}.renderPanel(); return true; })()`, `(() => { const lens = ${LENS}; lens.inspector.find = lens.inspector.realFind; ${VIEWER}.renderPanel(); return true; })()`);
  await select("spatial-entry:drag-1:one-only");
  const alone = await card();
  check("modelled: 5. an entry one run alone states is that run's: the other says it states none, and nothing of the first stands in its place", alone.sides[0].fields["What it says"] === "Invented words of drag-1 alone: the body is held still." && alone.sides[1].none?.startsWith("Drag 2 pN nm s/rad states no entry “one-only”") && Object.keys(alone.sides[1].fields).length === 0, JSON.stringify(alone.sides));
  await picture("spatial-modelled-sides");

  // ---- 7. The address carries the part chosen and the time it was chosen at: a link opens the same card at that time.
  await select("spatial-entry:drag-1:speed-rule@shaft-0");
  const link = await evaluate(`location.search`);
  await page("Page.navigate", { url: `${base}${link}&still=1` });
  await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await atRest();
  const back = { selected: await evaluate(`${VIEWER}.state.selected`), time: await evaluate(`${LENS}.player.time`) };
  // The address written again once the link is open still says that time; a seek while paused moves it.
  await evaluate(`(${LENS}.onAddress?.(), true)`);
  const rewritten = await evaluate(`location.search`);
  await evaluate(`(${LENS}.seek(1.5, "at"), true)`);
  await atRest();
  const moved = await evaluate(`location.search`);
  check("modelled: 7. the address carries the entry chosen, the part it was opened from and the time: a link opens the same card at the same time, the address keeps it, and a seek while paused moves it", /select=spatial-entry%3Adrag-1%3Aspeed-rule%40shaft-0/.test(link) && /time=1\.25/.test(link) && back.selected === "spatial-entry:drag-1:speed-rule@shaft-0" && back.time === 1.25 && /time=1\.25/.test(rewritten) && /time=1\.5(&|$)/.test(moved), JSON.stringify({ link, back, rewritten, moved }));

  // ---- 2a. A body among 32: its card charts each of its quantities by a press, a second body is added to a chart of
  // the first, each named by its body; the next and the one before among its type by a control and by the keyboard.
  await open(`package=rods-many&time=0.5&select=spatial:rates-1:rod-3`);
  const tools = await evaluate(`[...${ROOT_}.querySelectorAll("cells-panel .sp-modelled-tools button")].map((button) => button.className.split(" ").find((name) => name.startsWith("sp-part-")) + ":" + button.textContent)`);
  await evaluate(`${ROOT_}.querySelector('cells-panel .sp-part-chart[data-track="rod-speed"]').click()`);
  await atRest();
  await select("spatial:rates-1:rod-7");
  await evaluate(`${ROOT_}.querySelector("cells-panel .sp-part-add")?.click()`);
  await atRest();
  const charted = await evaluate(`(() => { const bench = ${LENS}.workbench; return { charts: bench.charts.map((chart) => chart.series.map((one) => one.track_id + "@" + one.entity_id)), names: [...${ROOT_}.querySelectorAll(".sp-bench-series li > span")].map((span) => span.textContent) }; })()`);
  check("modelled: 2a. a body's card charts each of its quantities by a press, and a second body is added to the chart of the first, each series named by its body", tools.some((one) => one === "sp-part-chart:Chart its speed along the path") && tools.some((one) => one.startsWith("sp-part-everything")) && same(charted.charts, [["rod-speed@rod-3", "rod-speed@rod-7"]]) && charted.names.length === 2 && charted.names[0] !== charted.names[1] && charted.names.some((name) => name.includes("Rod 4")) && charted.names.some((name) => name.includes("Rod 8")), JSON.stringify({ tools, charted }));
  await evaluate(`${ROOT_}.querySelector("cells-panel .sp-part-next").click()`);
  await atRest();
  const next = await evaluate(`${VIEWER}.state.selected`);
  await evaluate(`${VIEWER}.canvas.focus()`);
  await page("Input.dispatchKeyEvent", { type: "keyDown", key: "[", code: "BracketLeft", text: "[" });
  await page("Input.dispatchKeyEvent", { type: "keyUp", key: "[", code: "BracketLeft" });
  await atRest();
  const before = await evaluate(`${VIEWER}.state.selected`);
  check("modelled: 2a. the next and the one before among the bodies of its type, by the card's control and by the keyboard", next === "spatial:rates-1:rod-8" && before === "spatial:rates-1:rod-7", JSON.stringify({ next, before }));
  await picture("spatial-modelled-many");

  // ---- 9. The engine's own run: its entry is shown as the engine wrote it, each field under its own name, the model's
  // words (which name pieces of the engine) shown as words and no link.
  await open(`package=${ROTOR}&time=1&select=spatial:drag-1x:rotor`);
  const rotor = await card(), rotorRuns = await declared();
  check("modelled: the engine's run: the rotor's card shows the entry the engine wrote, every field under its own name, its model's words as words", fieldsRead(rotor, "drag-1x", rotorRuns) && same(rotor.entries.map((entry) => entry.id), ["overdamped-rotor"]) && rotor.anchors === 0 && rotor.entries[0].fields["The model"] === rotorRuns["drag-1x"]["overdamped-rotor"].model, JSON.stringify(rotor.entries));
  await picture("spatial-modelled-engine");

  // ---- On a phone's window in the dark theme: the card's lead stands whole in the window, and two runs' columns stack.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial-entry:drag-1:speed-rule`);
  const narrow = await evaluate(`(() => { const lead = ${ROOT_}.querySelector("cells-panel .sp-modelled"); if (!lead) return null; lead.scrollIntoView({ block: "nearest" }); const box = lead.getBoundingClientRect(), sides = [...lead.querySelectorAll(".sp-modelled-side")].map((side) => side.getBoundingClientRect()); return { inside: box.left >= 0 && box.right <= innerWidth, stacked: sides.length === 2 && sides[1].top >= sides[0].bottom - 1, dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
  check("modelled: on a phone's window in the dark theme, an entry's card stands in the window, two runs' columns one under the other", narrow && Object.values(narrow).every(Boolean), JSON.stringify(narrow));
  await picture("spatial-modelled-phone");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
}
