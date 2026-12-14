// The browser check's rows of the experiments card's choices first and its long words folded (VIEWER_AND_PACKAGER.md,
// section 20.12; src/lenses/spatial_card.js: own, choices, fold), on the demonstration full tank (FULL_TANK, made by
// tools/make_demo_full_tank.py and packed by the check) and the fixture bodies-in-medium (MEDIUM): every choice in the
// window of 813 pixels without scrolling the column, above the long words; each fold closed at first, opened and closed
// by a press, kept open across the card's builds; the address carrying every choice made on the card, and a link opening
// the card on them; and every value taken read whole in its select, on a wide window and on a phone's. Each row has a
// fault planted in the page, which it must catch, and then hold again with the fault taken away.

/** The demonstration the rows open, as the check serves it. */
export const FULL_TANK = "demo-full-tank";

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED_MEDIUM }. */
export async function cardRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED_MEDIUM } = t;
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
      const held = [...root.querySelectorAll("cells-legend .legend-scale-block, cells-legend .legend-item.is-held, cells-legend .legend-note.is-held")].filter((el) => el.checkVisibility());
      const foot = Math.min(innerHeight, ...held.map((el) => el.getBoundingClientRect().top));
      const controls = [...own.querySelectorAll("select, input")].filter((el) => el.checkVisibility()).map((el) => ({ name: el.getAttribute("aria-label") || el.closest("label")?.textContent.trim().slice(0, 30) || el.className, top: Math.round(y(el, "top")), bottom: Math.round(y(el, "bottom")), chosen: group.contains(el), above: !first || y(el, "bottom") <= y(first, "top") }));
      return { ok: true, controls, folds: folds.map((fold) => [fold.dataset.fold, fold.open]), foot: Math.round(foot), height: innerHeight, whole: card.scrollHeight };
    })()`);

  // ---- 1. Every choice in the window of 813 pixels on the full tank, without scrolling the column, above the long words.
  await size(WIDTH, 813);
  await open(`package=${FULL_TANK}`);
  const WANTED = ["Look from", "Field", "How the volume is drawn", "Colour by", "Drawn as", "Threads", "What moved", "Path", "Keep in the middle"];
  const inWindow = async (wanted = WANTED) => {
    const found = await layout();
    const names = found.controls?.map((item) => item.name) ?? [];
    const ok = found.ok && wanted.every((name) => names.includes(name)) && found.folds.length >= 4 && found.folds.every(([, open]) => !open) && found.controls.every((item) => item.chosen && item.above && item.top >= 0 && item.bottom <= found.foot);
    return { ok, found };
  };
  const tank = await inWindow();
  check("card: on the full tank in a window 813 pixels high, every choice of the card stands in the window above the legend's blocks held at the column's foot, without scrolling the column, among the choices and above the long words, each fold closed", tank.ok, JSON.stringify(tank.found).slice(0, 1500));
  await picture("spatial-card-choices-tank");
  await caught("a choice held below the window (the choices pushed down by 400 pixels)", async () => (await inWindow()).ok, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = "400px"; return true; })()`, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = ""; return true; })()`);

  // ---- 1b. What an example's note and the model's key said at the column's foot stands in view elsewhere (sections 20.12,
  // point 6, and 20.13): the picture's words that the numbers are invented and that the bodies' form is the viewer's model,
  // an illustration, and the page's stamp, each drawn in the window; the note and the key in their places in the legend.
  const elsewhere = () =>
    evaluate(`(() => {
      const root = ${ROOT_}, shown = (el) => { if (!el || !el.checkVisibility({ visibilityProperty: true, opacityProperty: true })) return false; const box = el.getBoundingClientRect(); return !el.classList.contains("is-off") && box.width > 0 && box.height > 0 && box.top >= 0 && box.bottom <= innerHeight && box.left >= 0 && box.right <= innerWidth; };
      const label = [...root.querySelectorAll(".label-example")].find((el) => /^Invented numbers/.test(el.textContent)), model = [...root.querySelectorAll(".label-model")].find((el) => /an illustration/.test(el.textContent)), key = [...root.querySelectorAll("cells-legend .legend-item")].find((el) => /an illustration of the form, not recorded by the run/.test(el.textContent)), stamp = root.querySelector(".stamp");
      const note = root.querySelector("cells-legend .legend-note.is-marked");
      return { invented: shown(label), model: shown(model), stamp: shown(stamp) && /invented numbers/i.test(stamp.textContent), keyLetGo: Boolean(key) && !key.classList.contains("is-held"), noteLetGo: Boolean(note) && !note.classList.contains("is-held") };
    })()`);
  const said = await elsewhere();
  check("card: on the full tank at 813 pixels the example's note and the model's key lie in their places in the legend, and what they say stands in view elsewhere: the picture's words that the numbers are invented and that the bodies' form is an illustration, and the stamp, each drawn in the window", Object.values(said).every(Boolean), JSON.stringify(said));
  await caught("the picture's words that the numbers are invented hidden", async () => Object.values(await elsewhere()).every(Boolean), `(() => { const label = [...${ROOT_}.querySelectorAll(".label-example")].find((el) => /^Invented numbers/.test(el.textContent)); label.style.visibility = "hidden"; label.dataset.planted = "1"; return true; })()`, `(() => { const label = ${ROOT_}.querySelector('.label-example[data-planted="1"]'); label.style.visibility = ""; delete label.dataset.planted; return true; })()`);

  // ---- 1c. The same on a two-run comparison opened as an unlisted experiment's (COMPARED_MEDIUM, the lens's `unlisted`, as
  // an unlisted page opens its one package): every choice in the window of 813 pixels while the runs' checks are under way
  // (each held at the checks' gate) and once they ended, and the choices standing where they stood (section 20.13).
  const COMPARED_WANTED = ["Comparison", "Look from", "Field", "How the volume is drawn", "Colour by", "Drawn as", "Trails", "What moved", "Path", "Keep in the middle"];
  const pause = (ms) => evaluate(`new Promise((done) => setTimeout(() => done(true), ${ms}))`);
  await open(`package=${FULL_TANK}`); // a lens, for the class its checks are made of
  await evaluate(`(() => { const v = ${VIEWER}; window.cardHeld = []; v.current.checks.constructor.gate = () => new Promise((done) => window.cardHeld.push(done)); v.showPackage({ ...v.pagePackage(${JSON.stringify(COMPARED_MEDIUM)}), unlisted: true }); return true; })()`);
  await until(`Boolean(${LENS}?.built && ${LENS}.unlisted && ${LENS}.arms.length === 2 && ${ROOT_}.querySelectorAll("#cells-view .sp-check-checking").length === 2)`, 120000);
  await pause(2500);
  const comparedFits = async () => {
    const found = await inWindow(COMPARED_WANTED), unlistedLine = await evaluate(`(() => { const line = ${ROOT_}.querySelector("#cells-view .sp-unlisted"); return Boolean(line) && line.checkVisibility() && /^Unlisted/.test(line.querySelector("summary")?.textContent ?? ""); })()`);
    return { ok: found.ok && unlistedLine, found, tops: found.found.controls?.map((item) => [item.name, item.top]) ?? [] };
  };
  const whileChecked = await comparedFits(), checking = await evaluate(`${ROOT_}.querySelectorAll("#cells-view .sp-check-checking").length`);
  check("card: on a two-run comparison opened as an unlisted experiment's, in a window 813 pixels high, while its runs are being checked, every choice stands in the window above the legend's blocks held at the column's foot, without scrolling the column, the unlisted line in view", whileChecked.ok && checking === 2, JSON.stringify({ checking, ...whileChecked.found }).slice(0, 1500));
  await picture("spatial-card-choices-unlisted-checking");
  // Planted: the lines of a check under way put back above the choices, as they stood.
  await evaluate(`(() => { const own = ${ROOT_}.querySelector("#cells-view .sp-controls"); own.prepend(...own.querySelectorAll(":scope > .sp-check")); return true; })()`);
  const checkedAbove = await comparedFits();
  await evaluate(`(${LENS}.onChrome(), true)`);
  await pause(800);
  const checkedAgain = await comparedFits();
  check("card: a planted fault is caught: the lines of a check under way put back above the choices", !checkedAbove.ok && checkedAgain.ok, JSON.stringify({ failedWithTheFault: !checkedAbove.ok, heldAgain: checkedAgain.ok }));
  await evaluate(`(() => { const v = ${VIEWER}; v.current.checks.constructor.gate = null; for (const done of window.cardHeld.splice(0)) done(); return true; })()`);
  await until(`${LENS}.arms.every((arm) => ["sound", "refused", "error"].includes(arm.run.check?.state))`, 240000);
  await atRest();
  const ended = await comparedFits();
  check("card: once the checks of that comparison ended, every choice still stands in the window above the held foot, each where it stood while they ran", ended.ok && same(ended.tops, checkedAgain.tops), JSON.stringify({ ended: ended.tops, before: checkedAgain.tops }).slice(0, 1500));
  await picture("spatial-card-choices-unlisted");
  await caught("the choices moved down when the checks ended (120 pixels)", async () => { const now = await comparedFits(); return now.ok && same(now.tops, checkedAgain.tops); }, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = "120px"; return true; })()`, `(() => { ${ROOT_}.querySelector(".sp-choices").style.marginTop = ""; return true; })()`);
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
  const widths = {};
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
    if (name === "tank") await picture("spatial-card-choices-phone");
  }
  check("card: every value taken reads whole in its select, at the card's width on a wide window and on a phone's (the full tank and bodies in a medium)", Object.values(widths).every((item) => item.ok), JSON.stringify(widths).slice(0, 1500));
  await size(WIDTH, HEIGHT);
}
