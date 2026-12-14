// The browser check's rows of the view's fetch: a fetch that did not arrive is not a check that failed
// (src/lenses/spatial_fetch.js; VIEWER_AND_PACKAGER.md, section 18, "A fetch that did not arrive"). tools/check_spatial.mjs
// runs them on the card with the packages it serves: the packed fixture field-grid, and its two variants made by
// tools/lib/spatial_fetch_packages.mjs (a data file taken away; a data file's bytes changed).
//
// A request of the page's is dropped by the browser itself: the DevTools protocol's Fetch domain pauses the page's
// requests of one data file alone (Fetch.enable with that file's address), and the row fails one as a connection reset
// (Fetch.failRequest, ConnectionReset: the page's `fetch` rejects as it does for a connection lost), holds it while it
// reads the card, or lets it go (Fetch.continueRequest). The rows hear the protocol's events through the check's `hear`
// (a function that takes a listener of every message and gives back its letting go). The file is ROW_FILE's, a data file
// of the run `solved`'s field's rows that the run's whole check reads and the opening does not, found from the package's
// own documents as the page's server serves them. Every value a row holds the page to is the page's own: the reader's
// check (`run.check`, `run.problems`), the view's waits (`lens.fetches`) and the card's line as drawn. Each "never draw"
// row has a fault planted in the page (`FetchWaits.plant`, set on the class once the package's lens is made and before
// the row's file is answered), which it must catch, and then hold again with the fault taken away.
//
// While a fetch waits for the visitor, nothing of the page is read at rest: the rows wait on the page's own state
// (`until`), as the view's choice on rest is the lead's (VIEWER_AND_PACKAGER.md, section 18).
//
// `t.only`, where given, is a list of the sections to run (SECTIONS), for a run of some rows alone; the check runs all.

import { FETCH_SOURCE, ROW_FILE, fetchPackage, rowFileOf } from "./spatial_fetch_packages.mjs";

export const SECTIONS = Object.freeze(["once", "press", "refused", "phone"]);

/**
 * The page's requests of one address paused at the browser, each handed to `decide({ id, url, n })` as it comes (n: its
 * place among them, from 1): "fail" (a connection reset), "pass" (let go) or "hold" (kept for the row: `held`, then
 * `answer`). `close` lets every held one go and ends the pausing.
 */
async function intercept(page, hear, url, decide) {
  const held = [], waiting = [], count = { n: 0 };
  const answer = (item, how) => (how === "fail" ? page("Fetch.failRequest", { requestId: item.id, errorReason: "ConnectionReset" }) : page("Fetch.continueRequest", { requestId: item.id })).catch(() => {});
  const off = hear((message) => {
    if (message.method !== "Fetch.requestPaused") return;
    const item = { id: message.params.requestId, url: message.params.request.url, n: ++count.n };
    const how = decide(item);
    if (how !== "hold") return void answer(item, how);
    const waiter = waiting.shift();
    if (waiter) waiter(item);
    else held.push(item);
  });
  await page("Fetch.enable", { patterns: [{ urlPattern: url, requestStage: "Request" }] });
  return {
    count,
    answer,
    /** The next request held, or null once `ms` runs out. */
    held: (ms) =>
      new Promise((resolve) => {
        if (held.length) return resolve(held.shift());
        const waiter = (item) => {
          clearTimeout(timer);
          resolve(item);
        };
        const timer = setTimeout(() => {
          waiting.splice(waiting.indexOf(waiter), 1);
          resolve(null);
        }, ms);
        waiting.push(waiter);
      }),
    async close() {
      off();
      for (const item of held.splice(0)) await answer(item, "pass");
      await page("Fetch.disable").catch(() => {});
    },
  };
}

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, picture, base, VIEWER, WIDTH, HEIGHT, hear }. */
export async function fetchRows(t) {
  const { page, evaluate, check, until, picture, base, VIEWER, WIDTH, HEIGHT, hear } = t;
  const runs = (name) => !t.only || t.only.includes(name);
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`;
  if (typeof hear !== "function") {
    check("fetches: the rows hear the browser's events", false, "the check gives no `hear`: no request of the page's can be dropped by the browser");
    return;
  }
  // The data file the rows drop and the variants touch, from the package's own documents as the page's server serves them.
  const served = async (name, file) => (await fetch(`${base}packages/${name}/${file}`)).json();
  const manifest = await served(FETCH_SOURCE, "experiment_package.json"), entry = manifest.runs.find((run) => run.run_id === ROW_FILE.run);
  const FILE = rowFileOf(manifest, await served(FETCH_SOURCE, entry.view), await served(FETCH_SOURCE, entry.replay));
  const urlOf = (name) => `${base}packages/${name}/${FILE}`;
  const open = (name) => page("Page.navigate", { url: `${base}?lens=experiments&still=1&package=${name}` });
  /**
   * Each reading begins on a blank page, before its pausing: a page of an earlier reading (one left waiting with a fault
   * planted, or a check still reading its rows) asks for the file no more, and no request of its counts as the new page's.
   */
  const intercepted = async (url, decide) => {
    await page("Page.navigate", { url: "about:blank" });
    await until(`location.href === "about:blank"`, 10000);
    return intercept(page, hear, url, decide);
  };
  const plant = (word) => evaluate(`(${LENS}.fetches.constructor.plant = ${JSON.stringify(word)}, true)`);
  const RUN = `${LENS}.arms?.find((arm) => arm.run.id === ${JSON.stringify(ROW_FILE.run)})?.run`;
  /** The card's line of the waits, as drawn: its state, its words and its press. */
  const line = () => evaluate(`(() => { const found = ${ROOT_}.querySelector(".sp-fetch"); return found ? { state: found.dataset.state ?? null, words: found.querySelector(".sp-fetch-words")?.textContent ?? "", press: found.querySelector(".sp-fetch-again")?.textContent ?? null } : null; })()`);
  const lineIs = (state) => `${ROOT_}.querySelector(".sp-fetch")?.dataset.state === ${JSON.stringify(state)}`;
  /** The view's waits: made, ended (with how and the reasons said), the requests made for the file, those waiting now. */
  const waits = () =>
    evaluate(`(() => { const w = ${LENS}?.fetches; return w ? { made: w.made, size: w.size, ended: w.ended.map((e) => ({ path: e.path, tries: e.tries, how: e.how, reasons: [...e.reasons] })), asked: w.asked.get(${JSON.stringify(FILE)}) ?? 0, list: w.list().map((x) => ({ path: x.path, tries: x.tries, state: x.state, reason: x.reason })) } : null; })()`);
  /** The run's check as the reader and the page hold it, its problems, the package's refusal, and whether its picture stands. */
  const reader = () =>
    evaluate(`(() => { const lens = ${LENS}, run = ${RUN}, arm = lens?.arms?.find((item) => item.run === run); return { check: run?.check?.state ?? null, page: run ? (lens.checks.of(run)?.state ?? null) : null, settled: run ? Boolean(lens.checks.of(run)?.settled) : false, problems: (run?.problems ?? []).map((p) => ({ code: p.code, file: p.file })), failed: lens?.failed?.words ?? null, shown: Boolean(arm?.scene?.group.visible) }; })()`);
  const ended = `(() => { const run = ${RUN}, entry = run && ${LENS}.checks.of(run); return Boolean(${LENS}?.failed) || Boolean(entry && entry.settled && ["sound", "refused", "error"].includes(entry.state)); })()`;
  const refused = `(() => { const lens = ${LENS}, run = ${RUN}, state = run && lens.checks.of(run)?.state; return Boolean(lens?.failed) || state === "refused" || state === "error"; })()`;
  const refusedOrWaited = `(${refused} || (${LENS}?.fetches?.made ?? 0) > 0)`;
  /** A press on what `selector` finds in the card, by the pointer at its middle (null where nothing is found). */
  const pressOn = async (selector) => {
    const at = await evaluate(`(() => { const found = ${ROOT_}.querySelector(${JSON.stringify(selector)}); if (!found) return null; const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return { x: box.left + box.width / 2, y: box.top + box.height / 2 }; })()`);
    if (!at) return false;
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    return true;
  };
  const caught = (name, failed, again, detail) => check(`fetches: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again, ...detail }).slice(0, 2400));

  /**
   * The row's file dropped once by the browser: its first request held until the page's lens is made (a fault planted
   * then, where one is), then failed; the card read in the pause; the try again held while the card is read, then let go;
   * the run's check to its end, and the run played.
   */
  const dropOnce = async (planted = null) => {
    const io = await intercepted(urlOf(FETCH_SOURCE), (item) => (item.n <= 2 ? "hold" : "pass"));
    try {
      await open(FETCH_SOURCE);
      const first = await io.held(60000);
      if (!first) return { ok: false, why: "the page never asked for the row's file" };
      if (planted) await plant(planted);
      await io.answer(first, "fail");
      await until(`${lineIs("paused")} || ${refused}`, 15000);
      const paused = await line();
      // Its try again, held while the card is read: waited for unless the run was refused (a pause missed by the poll is
      // never a wait of a minute).
      const second = (await evaluate(refused)) ? null : await io.held(15000);
      if (second) await until(lineIs("trying"), 5000);
      const trying = second ? await line() : null;
      if (second) await io.answer(second, "pass");
      await until(ended, 60000);
      const after = await reader(), w = await waits(), lineAfter = await line();
      // The run plays: the playhead moves on, and the picture with it.
      const from = await evaluate(`${LENS}.player.time`);
      await evaluate(`${LENS}.player.play()`);
      const played = await until(`${LENS}.player.time > ${from}`, 10000);
      await evaluate(`${LENS}.player.pause()`);
      const reason = w?.ended?.[0]?.reasons?.[0] ?? "";
      const ok = Boolean(
        reason &&
          paused?.state === "paused" &&
          paused.words.startsWith(`A file of the package could not be fetched (${FILE}: ${reason}): tried 1 time; tried again in `) &&
          paused.words.endsWith(" s. Nothing is refused for it while it is waited for.") &&
          paused.press === "Try again" &&
          trying?.state === "trying" &&
          trying.words === `A file of the package could not be fetched (${FILE}: ${reason}): tried 1 time; being tried again now. Nothing is refused for it while it is waited for.` &&
          after.check === "sound" &&
          after.page === "sound" &&
          after.problems.length === 0 &&
          !after.failed &&
          after.shown &&
          played &&
          !lineAfter &&
          w.made === 1 &&
          w.size === 0 &&
          w.ended.length === 1 &&
          w.ended[0].how === "arrived" &&
          w.ended[0].tries === 1 &&
          w.ended[0].path === FILE
      );
      return { ok, paused, trying, after, waits: w, played, lineAfter, requests: io.count.n };
    } finally {
      await io.close();
    }
  };

  /** The row's file dropped at every request until the press: the card read while it waits, then the press. */
  const untilPressed = async ({ phone = false } = {}) => {
    let pressed = false;
    const io = await intercepted(urlOf(FETCH_SOURCE), (item) => (item.n === 1 ? "hold" : pressed ? "pass" : "fail"));
    try {
      await open(FETCH_SOURCE);
      const first = await io.held(60000);
      if (!first) return { ok: false, why: "the page never asked for the row's file" };
      await io.answer(first, "fail");
      const held = await until(lineIs("held"), 30000); // past its pauses, 1, 2 and 4 s
      const said = await line(), before = await reader(), w = await waits(), asked = io.count.n;
      // While the file waits for the visitor the page is at rest, the card saying the wait (VIEWER_AND_PACKAGER.md, 18.10:
      // the lens's `pending` and the checks' let go of what waits for the visitor): what the page says it is busy with, and
      // the lens's own `pending`.
      const busy = await evaluate(`${VIEWER}.busy?.() ?? null`), rest = await evaluate(`!${VIEWER}.current.pending`);
      let whole = null;
      if (phone) {
        // On a phone the card is folded until its head is pressed.
        if ((await evaluate(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded")`)) !== "true") await evaluate(`${ROOT_}.querySelector(".view-toggle")?.click()`);
        await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
        whole = await evaluate(`(() => {
          const found = ${ROOT_}.querySelector(".sp-fetch"), press = found?.querySelector(".sp-fetch-again"), words = found?.querySelector(".sp-fetch-words");
          if (!found || !press || !words) return null;
          found.scrollIntoView({ block: "nearest" });
          const box = (item) => item.getBoundingClientRect(), r = box(found), p = box(press), w = box(words), card = found.closest(".sp-controls") ? box(found.closest(".sp-controls")) : null;
          const inWindow = (b) => b.width > 0 && b.height > 0 && b.left >= 0 && b.right <= innerWidth && b.top >= 0 && b.bottom <= innerHeight;
          const inside = (b, o) => Boolean(o) && b.left >= o.left - 0.5 && b.right <= o.right + 0.5 && b.top >= o.top - 0.5 && b.bottom <= o.bottom + 0.5;
          return { line: inWindow(r), press: inWindow(p), words: inWindow(w), inCard: inside(r, card), pressInLine: inside(p, r), wordsInLine: inside(w, r), uncut: words.scrollWidth <= Math.ceil(w.width) + 1 && found.scrollWidth <= Math.ceil(r.width) + 1, dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: innerWidth };
        })()`);
        await picture("spatial-fetch-phone-dark");
      }
      pressed = true;
      const pressedOn = phone ? await evaluate(`(${ROOT_}.querySelector(".sp-fetch-again")?.click(), true)`) : await pressOn(".sp-fetch-again");
      await until(ended, 60000);
      const after = await reader(), lineAfter = await line(), w2 = await waits();
      const reason = w?.list?.[0]?.reason ?? "";
      const ok = Boolean(
        held &&
          reason &&
          said?.state === "held" &&
          said.words === `A file of the package could not be fetched (${FILE}: ${reason}): tried 4 times; it waits to be tried again: press “Try again”, or it is tried again when the browser is online again. Nothing is refused for it while it is waited for.` &&
          said.press === "Try again" &&
          rest &&
          before.page === "checking" &&
          before.check === "checking" &&
          before.problems.length === 0 &&
          !before.failed &&
          asked === 4 &&
          pressedOn &&
          after.page === "sound" &&
          after.problems.length === 0 &&
          !lineAfter &&
          w2.ended.at(-1)?.how === "arrived" &&
          w2.ended.at(-1)?.tries === 4 &&
          w2.made === 1 &&
          (!phone || (whole && Object.entries(whole).every(([key, value]) => (key === "wide" ? value === 390 : value === true))))
      );
      return { ok, said, before, waits: w, asked, busy, rest, after, lineAfter, ended: w2.ended.at(-1), requests: io.count.n, whole };
    } finally {
      await io.close();
    }
  };

  /** A variant whose row's file the server answers otherwise: refused at once by the reader, as `code`, never waited for. */
  const refusedAtOnce = async (variant, code, planted = null) => {
    const name = fetchPackage(variant);
    const io = await intercepted(urlOf(name), (item) => (item.n === 1 ? "hold" : "pass"));
    try {
      await open(name);
      const first = await io.held(60000);
      if (!first) return { ok: false, why: "the page never asked for the row's file" };
      if (planted) await plant(planted);
      await io.answer(first, "pass");
      await until(refusedOrWaited, 60000);
      const waited = (await waits())?.made > 0;
      if (!waited) await until(`[...${ROOT_}.querySelectorAll(".sp-check-problems li code")].some((item) => item.textContent === ${JSON.stringify(code)})`, 30000);
      const after = await reader(), w = await waits(), lineNow = await line();
      const listed = await evaluate(`[...${ROOT_}.querySelectorAll(".sp-check-problems li code")].map((item) => item.textContent)`);
      const ok = Boolean(after.page === "refused" && after.problems.some((problem) => problem.code === code && problem.file === FILE) && !after.shown && listed.includes(code) && w.made === 0 && !lineNow && w.asked === 1 && io.count.n === 1);
      return { ok, after, waits: w, line: lineNow, listed, requests: io.count.n };
    } finally {
      await io.close();
    }
  };

  // ---- 1. A fetch of a field's row file the browser drops once: tried again by itself, said on the card, the run's check
  // ending sound and the run playing. Planted first: the view's fetch handing a dropped fetch on at once, as before this
  // round, refuses the run (caught); then the row, with the fault taken away.
  if (runs("once")) {
    const planted = await dropOnce("hand on");
    const once = await dropOnce();
    check("fetches: a fetch of a field's row file the browser drops once is tried again by itself: the card says so in words with the browser's reason, in its pause and as it is tried again, the run's check ends sound, the run plays, and nothing is refused", once.ok, JSON.stringify(once).slice(0, 2400));
    caught("a run refused for a fetch that only failed to arrive (the view's fetch handing a dropped fetch on at once)", !planted.ok, once.ok, { planted: { after: planted.after, waits: planted.waits }, ...(once.ok ? {} : { again: once }) });
  }

  // ---- 2. Dropped until “Try again” is pressed: the card says it in words, with the reason; the run is not refused; the
  // press brings it, and its check ends sound.
  if (runs("press")) {
    const pressed = await untilPressed();
    check("fetches: a fetch dropped at every try waits past its pauses, said on the card with the browser's reason and “Try again”; the run is not refused (its check still under way, no problem said), and the press brings the file and the check ends sound", pressed.ok, JSON.stringify(pressed).slice(0, 2400));
  }

  // ---- 3. A file the server says is not there, and a file whose bytes are wrong: each refuses the run at once, as the
  // reader says it, never waited for and asked for once. Planted: a 404 tried again as a fetch that did not arrive (caught).
  if (runs("refused")) {
    const gone = await refusedAtOnce("file-gone", "path.missing");
    check("fetches: a package with a data file taken away is refused at once as a file not there (path.missing, the server asked once), never waited for", gone.ok, JSON.stringify(gone).slice(0, 2400));
    const wrong = await refusedAtOnce("bytes-wrong", "resource.digest");
    check("fetches: a package with a data file's bytes changed is refused as wrong bytes (resource.digest), never waited for", wrong.ok, JSON.stringify(wrong).slice(0, 2400));
    const hidden = await refusedAtOnce("file-gone", "path.missing", "not there again");
    const again = await refusedAtOnce("file-gone", "path.missing");
    caught("a retry that hides a file that is not there (a 404 tried again as a fetch that did not arrive)", !hidden.ok, again.ok, { planted: { waits: hidden.waits, after: hidden.after }, ...(again.ok ? {} : { again }) });
  }

  // ---- 4. On a phone's window in the dark theme: the card's line of a waiting fetch, with its press, stands whole.
  if (runs("phone")) {
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    try {
      const phone = await untilPressed({ phone: true });
      check("fetches: on a phone's window in the dark theme, the card's line of a waiting fetch and its press “Try again” stand whole in the window, inside the card, and the press brings the file", phone.ok, JSON.stringify({ whole: phone.whole, said: phone.said, after: phone.after }).slice(0, 2400));
    } finally {
      await page("Emulation.setEmulatedMedia", { features: [] });
      await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
    }
  }
}
