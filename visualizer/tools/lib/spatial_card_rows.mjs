// The browser check's rows of the experiments card's choices first and its long words folded (VIEWER_AND_PACKAGER.md,
// section 20.12; src/lenses/spatial_card.js: own, choices, fold), on the demonstration full tank (FULL_TANK, made by
// tools/make_demo_full_tank.py and packed by the check) and the fixture bodies-in-medium (MEDIUM): every choice in the
// window of 813 pixels without scrolling the column, above the long words; each fold closed at first, opened and closed
// by a press, kept open across the card's builds; the address carrying every choice made on the card, and a link opening
// the card on them; and every value taken read whole in its select, on a wide window and on a phone's. Each row has a
// fault planted in the page, which it must catch, and then hold again with the fault taken away.

/** The demonstration the rows open, as the check serves it. */
export const FULL_TANK = "demo-full-tank";

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED_MEDIUM, COMPARED_MODELS }. */
export async function cardRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED_MEDIUM, COMPARED_MODELS } = t;
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed || Boolean(${LENS}.idle))`, 120000);
    // The full tank's whole check reads 32 MB: the page comes to rest once it has ended.
    if (await evaluate(`${LENS}.built`)) await until(`${LENS}.arms.every((arm) => ["sound", "refused", "error"].includes(arm.run.check?.state))`, 240000);
    if (await evaluate(`${LENS}.built`)) await atRest();
  };
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`card: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  const size = (width, height) => page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });

  /**
   * Where the card's choices stand, as laid out with nothing scrolled: each control the card's own part shows (a select,
   * a checkbox, a slider, a number) with its top and bottom in the window as if the column (or, in a layout without one,
   * the card) were not scrolled; whether each is among the choices and above the first fold; the folds, each closed; and
   * the room the column leaves above the legend's blocks held at its foot.
   */
  const layout = () =>
    evaluate(`(() => {
      const root = ${ROOT_}, card = root.querySelector("#cells-view"), own = card?.querySelector(".sp-controls"), group = own?.querySelector(".sp-choices");
      if (!own || !group) return { ok: false, why: "no choices" };
      const column = card.closest(".cards-left"), scrolled = (column?.scrollTop ?? 0) + card.scrollTop;
      const folds = [...own.querySelectorAll(":scope > details.sp-fold")], first = folds[0] ?? null;
      const y = (el, edge) => el.getBoundingClientRect()[edge] + scrolled;
      // What stands held at the column's foot: every block of the legend whose place is sticky there, wherever the legend
      // marks it; each choice is held against each of them by its box, and they against each other.
      const legend = root.querySelector("cells-legend"), held = [...(legend?.querySelectorAll("*") ?? [])].filter((el) => getComputedStyle(el).position === "sticky" && el.checkVisibility());
      const boxOf = (el) => el.getBoundingClientRect(), meet = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
      const foot = Math.min(innerHeight, ...held.map((el) => boxOf(el).top));
      const blocks = held.map((el) => [String(el.className).split(" ").slice(0, 3).join("."), Math.round(boxOf(el).top), Math.round(boxOf(el).bottom)]);
      const stacked = held.every((el, k) => held.every((other, j) => j <= k || el.contains(other) || other.contains(el) || !meet(boxOf(el), boxOf(other))));
      const controls = [...own.querySelectorAll("select, input")].filter((el) => el.checkVisibility()).map((el) => ({ name: el.getAttribute("aria-label") || el.closest("label")?.textContent.trim().slice(0, 30) || el.className, top: Math.round(y(el, "top")), bottom: Math.round(y(el, "bottom")), chosen: group.contains(el), above: !first || y(el, "bottom") <= y(first, "top"), covered: held.some((block) => meet(boxOf(el), boxOf(block))) }));
      return { ok: true, controls, folds: folds.map((fold) => [fold.dataset.fold, fold.open]), foot: Math.round(foot), blocks, stacked, height: innerHeight, whole: card.scrollHeight };
    })()`);

  /**
   * "Copy link" in the card's head (VIEWER_AND_PACKAGER.md, section 18.27), as the card opens: in the window with the column
   * and the card at their heads, at the right end of the subjects' line or of the unlisted line, above every choice, a press
   * at its middle reaching it, its short words and its whole name; on a phone as large as a thumb.
   */
  const headControl = (phone = false) =>
    evaluate(`(() => {
      const root = ${ROOT_}, card = root.querySelector("#cells-view"), column = card?.closest(".cards-left"), control = card?.querySelector(".sp-link-copy"), group = card?.querySelector("[data-choices]");
      if (!control || !group) return { ok: false, why: "no control, or no choices" };
      const b = control.getBoundingClientRect(), g = group.getBoundingClientRect(), line = control.closest(".card-organism-end, .sp-unlisted-line"), at = root.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
      const ok = (column?.scrollTop ?? 0) === 0 && card.scrollTop === 0 && control.checkVisibility() && b.top >= 0 && b.bottom <= innerHeight && b.right <= card.getBoundingClientRect().right && b.bottom <= g.top && Boolean(line) && Boolean(at) && control.contains(at) && control.textContent === "Copy link" && control.getAttribute("aria-label") === "Copy a link to this view" && (!${phone} || b.height >= 44);
      return { ok, top: Math.round(b.top), bottom: Math.round(b.bottom), height: Math.round(b.height), choices: Math.round(g.top), line: line ? String(line.className) : null };
    })()`);
  const putBack = `(() => { const root = ${ROOT_}, control = root.querySelector("#cells-view .sp-link-copy"), standing = root.querySelector("#cells-view .sp-experiment-standing"); standing.after(control); return true; })()`;

  // ---- 1. Every choice in the window of 813 pixels on the full tank, without scrolling the column, above the long words.
  await size(WIDTH, 813);
  await open(`package=${FULL_TANK}`);
  const WANTED = ["Look from", "Field", "How the volume is drawn", "Colour by", "Drawn as", "Threads", "What moved", "Path", "Keep in the middle"];
  const inWindow = async (wanted = WANTED) => {
    const found = await layout();
    const names = found.controls?.map((item) => item.name) ?? [];
    const ok = found.ok && wanted.every((name) => names.includes(name)) && found.folds.length >= 4 && found.folds.every(([, open]) => !open) && found.stacked && found.controls.every((item) => item.chosen && item.above && !item.covered && item.top >= 0 && item.bottom <= found.foot);
    return { ok, found };
  };
  const tank = await inWindow();
  check("card: on the full tank in a window 813 pixels high, every choice of the card stands in the window above the legend's blocks held at the column's foot, without scrolling the column, among the choices and above the long words, each fold closed", tank.ok, JSON.stringify(tank.found).slice(0, 1500));
  await picture("spatial-card-choices-tank");
  await caught("a choice held below the window (the choices pushed down by 400 pixels)", async () => (await inWindow()).ok, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = "400px"; return true; })()`, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = ""; return true; })()`);
  const tankHead = await headControl();
  check("card: on the full tank (a public package, with no unlisted line) at 813 pixels, as the card opens, “Copy link” stands in the window at the right end of the subjects' line, above every choice, and a press at its middle reaches it", tankHead.ok && /card-organism-end/.test(tankHead.line ?? ""), JSON.stringify(tankHead));
  await caught("“Copy link” put back below the standing lines", async () => (await headControl()).ok, putBack, `(() => { ${LENS}.onChrome(); return true; })()`);

  // ---- 1b. What an example's note and the model's key say stands in view elsewhere (sections 20.12, point 6, 20.13 and
  // 20.14): the picture's words that the numbers are invented and that the bodies' form is the viewer's model, an
  // illustration, and the page's stamp, each drawn in the window; the note in its place in the legend (the key is held at
  // the foot only where it leaves every choice in view).
  const elsewhere = () =>
    evaluate(`(() => {
      const root = ${ROOT_}, shown = (el) => { if (!el || !el.checkVisibility({ visibilityProperty: true, opacityProperty: true })) return false; const box = el.getBoundingClientRect(); return !el.classList.contains("is-off") && box.width > 0 && box.height > 0 && box.top >= 0 && box.bottom <= innerHeight && box.left >= 0 && box.right <= innerWidth; };
      const label = [...root.querySelectorAll(".label-example")].find((el) => /^Invented numbers/.test(el.textContent)), model = [...root.querySelectorAll(".label-model")].find((el) => /an illustration/.test(el.textContent)), stamp = root.querySelector(".stamp");
      const note = root.querySelector("cells-legend .legend-note.is-marked");
      return { invented: shown(label), model: shown(model), stamp: shown(stamp) && /invented numbers/i.test(stamp.textContent), noteLetGo: Boolean(note) && !note.classList.contains("is-held") };
    })()`);
  const said = await elsewhere();
  check("card: on the full tank at 813 pixels the example's note lies in its place in the legend, and what it and the model's key say stands in view elsewhere: the picture's words that the numbers are invented and that the bodies' form is an illustration, and the stamp, each drawn in the window", Object.values(said).every(Boolean), JSON.stringify(said));
  await caught("the picture's words that the numbers are invented hidden", async () => Object.values(await elsewhere()).every(Boolean), `(() => { const label = [...${ROOT_}.querySelectorAll(".label-example")].find((el) => /^Invented numbers/.test(el.textContent)); label.style.visibility = "hidden"; label.dataset.planted = "1"; return true; })()`, `(() => { const label = ${ROOT_}.querySelector('.label-example[data-planted="1"]'); label.style.visibility = ""; delete label.dataset.planted; return true; })()`);

  // ---- 1c. The same on two-run comparisons opened as an unlisted experiment's (the lens's `unlisted`, as an unlisted page
  // opens its one package): COMPARED_MEDIUM, and COMPARED_MODELS, its bodies drawn by the viewer's model with their
  // threads and its walls drawn for context, so that the legend has keys to hold: every choice in the window of 813 pixels,
  // none covered by what is held at the column's foot, while the runs' checks are under way (each held at the checks'
  // gate) and once they ended, and the choices standing where they stood (sections 20.13 and 20.14).
  const pause = (ms) => evaluate(`new Promise((done) => setTimeout(() => done(true), ${ms}))`);
  for (const [name, wanted, tag] of [[COMPARED_MEDIUM, ["Comparison", "Look from", "Field", "How the volume is drawn", "Colour by", "Drawn as", "Trails", "What moved", "Path", "Keep in the middle"], ""], [COMPARED_MODELS, ["Comparison", "Look from", "Field", "How the volume is drawn", "Colour by", "Drawn as", "Threads", "Trails", "What moved", "Path", "Keep in the middle"], " (its bodies drawn by the viewer's model, its walls for context)"]]) {
    await open(`package=${FULL_TANK}`); // a lens, for the class its checks are made of
    await evaluate(`(() => { const v = ${VIEWER}; window.cardHeld = []; v.current.checks.constructor.gate = () => new Promise((done) => window.cardHeld.push(done)); v.showPackage({ ...v.pagePackage(${JSON.stringify(name)}), unlisted: true }); return true; })()`);
    await until(`Boolean(${LENS}?.built && ${LENS}.unlisted && ${LENS}.arms.length === 2 && ${ROOT_}.querySelectorAll("#cells-view .sp-check-checking").length === 2)`, 120000);
    await pause(2500);
    const comparedFits = async () => {
      const found = await inWindow(wanted), unlistedLine = await evaluate(`(() => { const line = ${ROOT_}.querySelector("#cells-view .sp-unlisted"); return Boolean(line) && line.checkVisibility() && /^Unlisted/.test(line.querySelector("summary")?.textContent ?? ""); })()`);
      return { ok: found.ok && unlistedLine, found, tops: found.found.controls?.map((item) => [item.name, item.top]) ?? [] };
    };
    const whileChecked = await comparedFits(), checking = await evaluate(`${ROOT_}.querySelectorAll("#cells-view .sp-check-checking").length`), headed = await headControl();
    check(`card: on a two-run comparison opened as an unlisted experiment's${tag}, at 813 pixels as the card opens, “Copy link” stands in the window at the right end of the unlisted line, above every choice, and a press at its middle reaches it`, headed.ok && /sp-unlisted-line/.test(headed.line ?? ""), JSON.stringify(headed));
    check(`card: on a two-run comparison opened as an unlisted experiment's${tag}, in a window 813 pixels high, while its runs are being checked, every choice stands in the window above the legend's blocks held at the column's foot, without scrolling the column, the unlisted line in view`, whileChecked.ok && checking === 2, JSON.stringify({ checking, ...whileChecked.found }).slice(0, 1500));
    await picture(`spatial-card-choices-unlisted${name === COMPARED_MODELS ? "-models" : ""}-checking`);
    // Planted: the lines of a check under way put back above the choices, as they stood.
    await evaluate(`(() => { const own = ${ROOT_}.querySelector("#cells-view .sp-controls"); own.prepend(...own.querySelectorAll(":scope > .sp-check")); return true; })()`);
    const checkedAbove = await comparedFits();
    await evaluate(`(${LENS}.onChrome(), true)`);
    await pause(800);
    const checkedAgain = await comparedFits();
    check(`card: a planted fault is caught: the lines of a check under way put back above the choices${tag}`, !checkedAbove.ok && checkedAgain.ok, JSON.stringify({ failedWithTheFault: !checkedAbove.ok, heldAgain: checkedAgain.ok }));
    await evaluate(`(() => { const v = ${VIEWER}; v.current.checks.constructor.gate = null; for (const done of window.cardHeld.splice(0)) done(); return true; })()`);
    await until(`${LENS}.arms.every((arm) => ["sound", "refused", "error"].includes(arm.run.check?.state))`, 240000);
    await atRest();
    const ended = await comparedFits();
    check(`card: once the checks of that comparison${tag} ended, every choice still stands in the window above the held foot, each where it stood while they ran`, ended.ok && same(ended.tops, checkedAgain.tops), JSON.stringify({ ended: ended.tops, before: checkedAgain.tops, blocks: ended.found.blocks, foot: ended.found.foot }).slice(0, 1500));
    await picture(`spatial-card-choices-unlisted${name === COMPARED_MODELS ? "-models" : ""}`);
    await caught(`the choices moved down when the checks ended (120 pixels)${tag}`, async () => { const now = await comparedFits(); return now.ok && same(now.tops, checkedAgain.tops); }, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = "120px"; return true; })()`, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = ""; return true; })()`);
    // The foot's rule (viewer.js, liftCards): nothing held there covers a choice. Planted: a key of the legend forced held
    // just over the last choice, as a key held in spite of the room was.
    if (name === COMPARED_MODELS)
      await caught(
        "a key forced held at the column's foot over a choice",
        async () => (await comparedFits()).ok,
        `(() => { const root = ${ROOT_}, column = root.querySelector(".cards-left"), last = [...root.querySelectorAll(".sp-choices select")].filter((el) => el.checkVisibility()).pop(), key = root.querySelector("cells-legend .legend-item"); key.dataset.planted = "1"; Object.assign(key.style, { position: "sticky", zIndex: "2", bottom: Math.round(column.getBoundingClientRect().bottom - last.getBoundingClientRect().bottom + 6) + "px" }); return true; })()`,
        `(() => { const key = ${ROOT_}.querySelector('cells-legend .legend-item[data-planted="1"]'); delete key.dataset.planted; Object.assign(key.style, { position: "", zIndex: "", bottom: "" }); ${VIEWER}.liftCards(); return true; })()`
      );
    // A real press on "Copy link": what it did (copied or not, the link's text, what it does not carry, folded) stands under
    // the choices, out of the window with the column at its head, and the column is brought to it. Planted: no bringing.
    if (name === COMPARED_MODELS) {
      const pressedLink = async (plant = null) => {
        await evaluate(`(() => { const root = ${ROOT_}, column = root.querySelector(".cards-left"); if (column) column.scrollTop = 0; ${LENS}.card.linked = null; ${LENS}.onChrome(); return true; })()`);
        if (plant) await evaluate(plant);
        const at = await evaluate(`(() => { const box = ${ROOT_}.querySelector("#cells-view .sp-link-copy").getBoundingClientRect(); return { x: box.left + box.width / 2, y: box.top + box.height / 2 }; })()`);
        for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
        await until(`Boolean(${ROOT_}.querySelector("#cells-view .sp-link-href")?.textContent)`, 10000);
        await pause(400);
        return evaluate(`(() => { const root = ${ROOT_}, said = root.querySelector("#cells-view .sp-link"), group = root.querySelector("[data-choices]"), b = said.getBoundingClientRect(), at = root.elementFromPoint(b.left + 8, b.top + 6), leaves = said.querySelector("details.sp-link-leaves"); return { ok: b.top >= 0 && b.bottom <= innerHeight && Boolean(at) && said.contains(at) && b.top >= group.getBoundingClientRect().bottom && Boolean(leaves) && !leaves.open && leaves.querySelectorAll("li").length >= 7, top: Math.round(b.top), bottom: Math.round(b.bottom), scrolled: root.querySelector(".cards-left")?.scrollTop ?? null }; })()`);
      };
      const brought = await pressedLink();
      check("card: a press on “Copy link” brings what it did into the column's view, under the choices: the link's text, and what the link does not carry folded under it", brought.ok, JSON.stringify(brought));
      const notBrought = await pressedLink(`(() => { const own = Element.prototype.scrollIntoView; Element.prototype.keptScroll = own; Element.prototype.scrollIntoView = function () {}; return true; })()`);
      await evaluate(`(() => { Element.prototype.scrollIntoView = Element.prototype.keptScroll; delete Element.prototype.keptScroll; return true; })()`);
      const broughtAgain = await pressedLink();
      check("card: a planted fault is caught: a press on “Copy link” whose words stay out of view (the column not brought to them)", !notBrought.ok && broughtAgain.ok, JSON.stringify({ failedWithTheFault: !notBrought.ok, heldAgain: broughtAgain.ok }));
    }
  }
  await open(`package=${FULL_TANK}`); // the rows that follow, on the full tank as before

  // ---- 2. A choice put back below the long words is caught: the card's choices are its first controls, all of them.
  const below = async () => {
    const found = await layout();
    return found.ok && found.controls.every((item) => item.chosen && item.above);
  };
  await caught(
    "a choice put back below the long words (“Path” after the last fold)",
    below,
    `(() => { const own = ${ROOT_}.querySelector(".sp-controls"), path = own.querySelector("label.sp-path"); own.append(path); return Boolean(path); })()`,
    `(() => { ${LENS}.onChrome(); return true; })()`
  );

  // ---- 3. Each fold closed at first, opened and closed by a press on its heading, and kept open across the card's builds.
  const pressOn = async (selector) => {
    const at = await evaluate(`(() => { const found = ${ROOT_}.querySelector(${JSON.stringify(selector)}); if (!found) return null; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return { x: box.left + Math.min(box.width / 2, 40), y: box.top + box.height / 2 }; })()`);
    if (!at) return false;
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
    return true;
  };
  const foldState = (id) => evaluate(`(() => { const fold = ${ROOT_}.querySelector('details.sp-fold[data-fold="${id}"]'), body = fold?.querySelector(".sp-fold-body"); return fold ? { open: fold.open, shown: body.checkVisibility() && body.getBoundingClientRect().height > 0 } : null; })()`);
  const folding = async () => {
    const ids = await evaluate(`[...${ROOT_}.querySelectorAll("details.sp-fold")].map((fold) => fold.dataset.fold)`), said = [];
    for (const id of ids) {
      const closed = await foldState(id);
      await pressOn(`details.sp-fold[data-fold="${id}"] > summary`);
      const opened = await foldState(id);
      await evaluate(`(${LENS}.onChrome(), true)`);
      await atRest();
      const kept = await foldState(id);
      await pressOn(`details.sp-fold[data-fold="${id}"] > summary`);
      const shut = await foldState(id);
      said.push({ id, ok: Boolean(closed && !closed.open && !closed.shown && opened.open && opened.shown && kept.open && kept.shown && !shut.open && !shut.shown), closed, opened, kept, shut });
    }
    return { ok: said.length >= 4 && said.every((item) => item.ok), said };
  };
  const folded = await folding();
  check("card: each fold of the long words is closed at first, opened by a press on its heading with its words then shown, kept open when the card is built again, and closed by a second press", folded.ok, JSON.stringify(folded).slice(0, 1500));
  await pressOn(`details.sp-fold[data-fold="values"] > summary`);
  await picture("spatial-card-values-open");
  await pressOn(`details.sp-fold[data-fold="values"] > summary`);
  await caught("a fold that forgets it was opened when the card is built again", async () => (await folding()).ok, `(() => { const card = ${LENS}.card; card.keptFolds = card.folds; card.folds = { has: () => false, add() {}, delete() {} }; return true; })()`, `(() => { const card = ${LENS}.card; card.folds = card.keptFolds; delete card.keptFolds; return true; })()`);

  // ---- 4. The address carries every choice made on the card, and a link opens the card on them.
  const choices = () =>
    evaluate(`(() => { const group = ${ROOT_}.querySelector(".sp-choices"), out = {}; for (const el of group.querySelectorAll("select, input")) { if (!el.checkVisibility()) continue; const name = el.getAttribute("aria-label") || el.className; out[name] = el.type === "checkbox" ? el.checked : el.value; } return out; })()`);
  const choose = (label, pick) => evaluate(`(() => { const select = ${ROOT_}.querySelector('.sp-choices select[aria-label=${JSON.stringify(label)}]'); if (!select) return null; const option = [...select.options].filter((item) => !item.disabled && item.value !== select.value)[${pick}]; if (!option) return null; select.value = option.value; select.dispatchEvent(new Event("change")); return option.value; })()`);
  const tick = (cls) => evaluate(`(() => { const box = ${ROOT_}.querySelector(".sp-choices input.${cls}"); if (!box || box.disabled) return null; box.click(); return box.checked; })()`);
  await open(`package=${FULL_TANK}`);
  const made = {};
  made.slice = await tick("sp-field-slice");
  await atRest();
  for (const [label, pick] of [["How opaque the water is by its level", 1], ["How the volume is drawn", 0], ["Colour by", 0], ["Drawn as", 0], ["Path", 0], ["What moved", 0]]) {
    made[label] = await choose(label, pick);
    await atRest();
  }
  const chosen = await choices(), address = await evaluate("location.search");
  const linked = async (search) => {
    await page("Page.navigate", { url: `${base}${search}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 120000);
    await until(`${LENS}.arms.every((arm) => ["sound", "refused", "error"].includes(arm.run.check?.state))`, 240000);
    await atRest();
    const again = await choices(), keys = Object.keys(chosen).filter((key) => !["Look from", "Keep in the middle"].includes(key));
    const field = await evaluate(`new URLSearchParams(location.search).get("field")`);
    return { ok: keys.length >= 8 && keys.every((key) => same(again[key], chosen[key])) && field === new URLSearchParams(address).get("field"), again, field };
  };
  const carried = await linked(address);
  check("card: the address carries every choice made on the card (the field's ways, the water, the volume's way, the colour, the bodies, the path, what moved), and a link opens the card on them", Object.values(made).every((value) => value !== null) && carried.ok, JSON.stringify({ made, address, chosen, again: carried.again }).slice(0, 1500));
  const dropped = new URLSearchParams(address);
  dropped.delete("path");
  const lost = await linked(`?${dropped}`);
  check("card: a planted fault is caught: an address that lost a choice made on the card (its path)", !lost.ok && (await linked(address)).ok, JSON.stringify({ address: `?${dropped}` }));
  // A colour chosen on the card is in the address at once, not only once the next choice writes it (VIEWER_AND_PACKAGER.md,
  // section 18.26). Planted: the choice writing no address, as before.
  const colourWritten = async (plant = null) => {
    await open(`package=${FULL_TANK}`);
    if (plant) await evaluate(plant);
    const value = await choose("Colour by", 0);
    await atRest();
    const written = new URLSearchParams(await evaluate("location.search")).get("colour");
    return { ok: Boolean(value) && written === value, value, written };
  };
  const colourNow = await colourWritten();
  check("card: a colour chosen on the card is written into the address at once", colourNow.ok, JSON.stringify(colourNow));
  const colourLate = await colourWritten(`(() => { ${LENS}.onAddress = () => {}; return true; })()`);
  check("card: a planted fault is caught: a colour chosen on the card that writes no address", !colourLate.ok && (await colourWritten()).ok, JSON.stringify(colourLate));

  // ---- 5. Every value taken reads whole in its select, at the card's width on a wide window and on a phone's.
  const whole = () =>
    evaluate(`(() => {
      const card = ${ROOT_}.querySelector("#cells-view"), canvas = document.createElement("canvas").getContext("2d");
      const cut = [...card.querySelectorAll(".sp-choices select")].filter((el) => el.checkVisibility()).map((el) => {
        const style = getComputedStyle(el), text = el.options[el.selectedIndex]?.label ?? "";
        canvas.font = style.font;
        // The room for the words: the select's width less its padding and its arrow (20 pixels).
        return [el.getAttribute("aria-label"), text, Math.ceil(canvas.measureText(text).width), Math.floor(el.offsetWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 20)];
      });
      return { ok: cut.length > 0 && cut.every(([, , width, room]) => width <= room), cut };
    })()`);
  const widths = {}, phoneHead = {};
  for (const [name, query] of [["tank", `package=${FULL_TANK}`], ["medium", `package=${MEDIUM}`]]) {
    await open(query);
    widths[`${name}-wide`] = await whole();
  }
  await caught("a select too narrow for the value it shows (60 pixels)", async () => (await whole()).ok, `(() => { ${ROOT_}.querySelector('.sp-choices select[aria-label="Drawn as"]').style.width = "60px"; return true; })()`, `(() => { ${ROOT_}.querySelector('.sp-choices select[aria-label="Drawn as"]').style.width = ""; return true; })()`);
  await size(390, 844);
  for (const [name, query] of [["tank", `package=${FULL_TANK}`], ["medium", `package=${MEDIUM}`]]) {
    await open(query);
    await evaluate(`${ROOT_}.querySelector(".view-toggle")?.click()`);
    await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    await atRest();
    widths[`${name}-phone`] = await whole();
    phoneHead[name] = await headControl(true);
    if (name === "tank") await picture("spatial-card-choices-phone");
  }
  check("card: every value taken reads whole in its select, at the card's width on a wide window and on a phone's (the full tank and bodies in a medium)", Object.values(widths).every((item) => item.ok), JSON.stringify(widths).slice(0, 1500));
  check("card: on a phone's window, the card opened, “Copy link” stands at the right end of the subjects' line above every choice, as large as a thumb, and a press at its middle reaches it (the full tank and bodies in a medium)", Object.values(phoneHead).every((item) => item.ok), JSON.stringify(phoneHead));
  await size(WIDTH, HEIGHT);
}
