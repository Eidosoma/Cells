// The browser check's rows of the whole picture's speed (VIEWER_AND_PACKAGER.md, section 18.23): what a playing frame
// asks of the page and of the reader, counted (never timed), and the first picture waiting for nothing but the bodies.
// tools/check_spatial.mjs runs them on the card with the fixture bodies-in-medium's variant drawn by its models (TAXON,
// 32 bodies) and, where it is given one, the same at 256 bodies (MANY).
//
//   frame   Over a play of the whole picture opened by its hint alone, its field's rows let go first (so that the field's
//           words change as it plays): the page's chrome is built at no playing frame (a field's words are the legend's,
//           drawn again alone; a read that ends asks for the chrome once, after the next frame), and the reader's tracks
//           are touched again only where the chunks about the time changed. The counts are
//           said in the row's detail: frames, chromes built, legends drawn, the reader's touches, the placings that touched
//           nothing, the layout read. Planted: a field's guest that asks for the whole chrome where its words change. And
//           at rest after the play, the chrome built again at once says what the page says, word for word (`rest`).
//   first   The first picture waits for nothing but the bodies (at 32 bodies and at 256): held at the browser in turn, the
//           field's bricks, then every
//           data file but the opening's own rows (what a whole touch keeps at the time the hint opens at: the marks'
//           whole-run sum, the trails, the charts' series, the field and the check all wait), and the bodies drawn while
//           they are held, each held thing said as being read meanwhile, never as absent; then let go. And the run's
//           evidence held (read later since the view's third speed round): the bodies drawn, the check's line saying the
//           evidence is being read, never that the run is sound (planted: a check said sound while it is held).
//           Planted: a field said absent while its bricks are being read.
//
// The rows hear the protocol's events through the check's `hear` (as tools/lib/spatial_fetch_rows.mjs does) to hold a file
// (Fetch.enable with its address). `t.only`, where given, is a list of the sections to run; the check runs all.

export const SECTIONS = Object.freeze(["frame", "first"]);

/**
 * Run the rows. `t` is what the check gives: { page, evaluate, check, until, atRest, VIEWER, base, TAXON, MANY, hear }, and
 * `sizes`, the sizes whose rows are run (the check's parts run the rows at 256 bodies in a part of their own).
 */
export async function speedRows(t) {
  const { page, evaluate, check, until, atRest, VIEWER, base, TAXON, MANY = null, hear, sizes = [32, 256] } = t;
  const runs = (name) => !t.only || t.only.includes(name);
  const LENS = `${VIEWER}.current`;
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 180000);
  };
  /** Until every arm's check has ended, the marks and the trails the hint asked for drawn, and the page at rest. */
  const readied = async () => {
    // The whole check of 256 bodies takes minutes on a loaded machine: waited for up to a quarter of an hour.
    await until(`${LENS}.built && ${LENS}.arms.every((arm) => arm.run.check && arm.run.check.state !== "checking")`, 900000).catch(() => {});
    await until(`(() => { const lens = ${LENS}; return lens.arms.every((arm) => (!lens.trails.mode || lens.trails.held.get(arm.run)?.trails || lens.trails.held.get(arm.run)?.note) && (!lens.exchanges.trackOf(arm) || lens.exchanges.guests.get(arm.run)?.state.status === "drawn")); })()`, 60000).catch(() => {});
    await atRest();
  };

  // ---- frame: what a playing frame asks, counted.
  if (runs("frame")) {
    /** One play of about a second and a half from 0.25 s, counted: { frames, chromes, legends, touches, placings, spared, layout }. */
    const play = () =>
      evaluate(`(async () => {
        const v = ${VIEWER}, lens = ${LENS}, run = lens.arms[0].run, undo = [];
        lens.player.seek(0.25, "at");
        for (let k = 0; k < 6; k += 1) await new Promise((resolve) => requestAnimationFrame(resolve));
        const count = { frames: 0, chromes: v.chromesBuilt ?? 0, asked: v.chromesAsked ?? 0, legends: 0, touches: 0, placing: 0, placings: 0, spared: lens.touchesSpared ?? 0, layout: 0, tracks: run.tracks.size, checking: lens.arms.some((arm) => arm.run.check?.state === "checking") };
        const wrap = (target, key, bump) => { const real = target[key]; target[key] = function (...args) { bump(); return real.apply(this, args); }; undo.push(() => (target[key] = real)); };
        wrap(v, "renderLegend", () => (count.legends += 1));
        // The reader's touches: all of them, and those a placing makes (the read ahead's, section 18.11, are its own).
        let placing = false;
        wrap(run, "touch", () => ((count.touches += 1), placing && (count.placing += 1)));
        const touched = lens.touched;
        lens.touched = function (...args) {
          count.placings += 1;
          placing = true;
          try {
            return touched.apply(this, args);
          } finally {
            placing = false;
          }
        };
        undo.push(() => (lens.touched = touched));
        wrap(Element.prototype, "getBoundingClientRect", () => (count.layout += 1));
        const stage = lens.stage, draw = stage.draw;
        stage.draw = function () { if (lens.player.playing) count.frames += 1; return draw.call(this); };
        undo.push(() => (stage.draw = draw));
        // The field's rows let go first (the reader's own letting go of a field: RunView.releaseField), so that the play
        // meets them being read: the field's words change (a picture of an earlier time, then the time shown) as it plays.
        if (lens.fields.id) for (const arm of lens.arms) {
          const budget = arm.run.store.budget;
          arm.run.releaseField(lens.fields.id, { budget: 0 });
          arm.run.releaseField(lens.fields.id, { budget });
        }
        lens.player.play();
        await new Promise((resolve) => setTimeout(resolve, 1500));
        lens.player.pause();
        for (const one of undo.reverse()) one();
        count.chromes = (v.chromesBuilt ?? 0) - count.chromes;
        count.asked = (v.chromesAsked ?? 0) - count.asked;
        count.spared = (lens.touchesSpared ?? 0) - count.spared;
        return count;
      })()`);
    // The field's words changed as it played (the legend drawn again), and no chrome was built but one asked for soon by a
    // read that ended meanwhile (a check, the marks, the trails ending while it played, as on a loaded machine), each once
    // after the next frame. A placing touches every track or none; and where the frames come often (ten and more in the
    // play), half the placings and more touch none (on a page starved of frames each frame's time stands in other chunks).
    const good = (said) => said.frames >= 2 && said.legends >= 1 && said.chromes <= said.asked && said.placing <= (said.placings - said.spared) * said.tracks && (said.frames < 10 || said.spared >= said.placings / 2);
    for (const [name, n] of [[TAXON, 32], [MANY, 256]].filter(([, n]) => sizes.includes(n))) {
      if (!name) {
        check(`speed: frame: skipped at ${n} bodies: the check serves no package of ${n} bodies (it is given one by CELLS_MEDIUM_256)`, true);
        continue;
      }
      await open(`package=${name}`);
      await readied();
      const said = await play();
      // At rest after the play (the field's rows read again while it played, and every chrome asked for soon built): the
      // chrome built again at once says what the page says, word for word (the card, the legend, the bar), and its parts
      // stand where they stood, to a thousandth of a pixel (the cards, the legend, the bar, the button back to the list):
      // nothing the whole chrome once wrote or fitted at a field's change is left unsaid or unfitted.
      // At rest means the field's rows of the time shown read too: a field's read never holds the bodies, so the lens does
      // not wait for it, and one that ends between the page's words and the chrome built again changes the field's words
      // between the two (seen once at 256 bodies at a load of about 35, the view's third speed round: "while the saved rows
      // of the time shown are being read", then "blended between its saved times"), which is no fault of the page. Waited
      // for up to 30 s; the comparison stays word for word, and a legend left unsaid after a read ends is still found.
      const rest = await evaluate(`(async () => {
        const v = ${VIEWER};
        // The page's own test of a field being read (spatial_field.js, busy): a read in flight, the look of loading, or the
        // picture drawn last standing as at an earlier time while the rows of the time shown are read.
        const reading = () => Boolean(v.current.fields?.busy);
        for (let k = 0; k < 3000 && (v.chromeLater || v.current.waiting || reading()); k += 1) await new Promise((resolve) => setTimeout(resolve, 10));
        for (let k = 0; k < 3; k += 1) await new Promise((resolve) => requestAnimationFrame(resolve));
        const text = () => [...v.shadowRoot.querySelectorAll("cells-legend, cells-panel, .card")].map((element) => element.textContent).join("\\n");
        const places = () => [...v.shadowRoot.querySelectorAll("cells-legend, cells-panel, .card, .bar, .switch, .exp-back")].map((element) => { const r = element.getBoundingClientRect(); return [element.tagName, r.left, r.top, r.width, r.height].map((n) => (typeof n === "number" ? n.toFixed(3) : n)).join(","); }).join(" | ");
        const before = text(), stood = places();
        v.renderChrome();
        // The card's cells and lines are filled once it stands (its readout, after the build), as the page's were.
        for (let k = 0; k < 3; k += 1) await new Promise((resolve) => requestAnimationFrame(resolve));
        const after = text(), stands = places();
        let at = 0;
        while (at < before.length && before[at] === after[at]) at += 1;
        return { same: before === after && stood === stands, words: before === after, places: stood === stands, length: before.length, at, before: before.slice(Math.max(0, at - 60), at + 80), after: after.slice(Math.max(0, at - 60), at + 80), stood: stood === stands ? null : stood.slice(0, 400), stands: stood === stands ? null : stands.slice(0, 400) };
      })()`);
      check(`speed: rest: at ${n} bodies, after the play, the chrome built again at once says what the page says, word for word, its parts where they stood (nothing the whole chrome wrote or fitted at a field's change is left undone)`, rest.same, JSON.stringify(rest));
      check(`speed: frame: at ${n} bodies, over a play of the whole picture opened by its hint (its field's rows let go first, so that its words change as it plays), the page's chrome is built at no playing frame but once for each read that ended (the field's words are the legend's, drawn again alone), and the reader's tracks are touched again only where the chunks about the time changed`, good(said), JSON.stringify(said));
      if (n === 32) {
        // Planted: a field's guest that asks for the whole chrome where its words change, as before this round.
        await evaluate(`(() => { const lens = ${LENS}; for (const guest of lens.fields.guests.values()) (guest.realSaid = guest.onSaid), (guest.onSaid = () => lens.onChrome?.()); return true; })()`);
        const planted = await play();
        await evaluate(`(() => { for (const guest of ${LENS}.fields.guests.values()) guest.onSaid = guest.realSaid; return true; })()`);
        check("speed: a planted fault is caught: a field's guest that asks for the whole chrome where its words change (the chrome built at playing frames)", !good(planted) && planted.chromes > planted.asked, JSON.stringify(planted));
      }
    }
  }

  // ---- first: the first picture waits for nothing but the bodies.
  if (runs("first") && TAXON) {
    /** The page's requests matching a pattern paused at the browser: each passed where `pass(url)`, else held until `close`. */
    const holding = async (pattern, pass = () => false) => {
      const held = [], passed = [];
      const off = hear((message) => {
        if (message.method !== "Fetch.requestPaused") return;
        const url = message.params.request.url;
        if (pass(url)) return void (passed.push(url), page("Fetch.continueRequest", { requestId: message.params.requestId }).catch(() => {}));
        held.push({ id: message.params.requestId, url });
      });
      await page("Fetch.enable", { patterns: [{ urlPattern: pattern, requestStage: "Request" }] });
      return {
        held,
        passed,
        async close() {
          off();
          for (const item of held.splice(0)) await page("Fetch.continueRequest", { requestId: item.id }).catch(() => {});
          await page("Fetch.disable").catch(() => {});
        },
      };
    };
    /** What stands now: the bodies placed and drawn, and what the field, the marks and the trails say of themselves. */
    const standing = () =>
      evaluate(`(() => {
        const v = ${VIEWER}, lens = ${LENS}, arm = lens?.arms?.[0], scene = arm?.scene, model = scene?.body?.model;
        const shown = scene ? (model ? model.bodies : [...(scene.shown ?? [])].filter(Boolean).length) : 0;
        const guest = arm ? lens.fields.guests.get(arm.run) : null, state = guest?.source?.state ?? null;
        // The legend as the page draws it (its element's words) and as the view gives it (its chrome's items).
        const drawnLegend = v.shadowRoot.querySelector("cells-legend")?.textContent ?? "", items = lens?.built ? (lens.chrome()?.legend?.items ?? []).map((item) => item.label).join(" | ") : "";
        const reading = /Being read|Being checked|being read/;
        const marks = arm ? lens.exchanges.guests.get(arm.run)?.state ?? null : null, trails = arm ? lens.trails.held.get(arm.run) ?? null : null;
        return {
          built: Boolean(lens?.built), placed: lens?.shown?.time != null, bodies: shown, failed: lens?.failed ? String(lens.failed.words ?? lens.failed) : null,
          status: lens?.built ? null : (lens?.chrome?.()?.status ?? null),
          // The field: said being read (or being checked) in the view's legend and on the page; and the card's line of it,
          // where the card shows one, the field's words now.
          field: state ? state.status : null, fieldSaid: Boolean(guest) && reading.test(items) && reading.test(drawnLegend),
          cardSaid: (lens?.card?.fieldLines ?? []).every(({ arm, line }) => line.textContent === lens.fields.nowWords(arm)),
          // The marks: drawn, or being read (their legend's item says so), never failed while their rows are asked.
          marks: marks ? marks.status : null, marksSaid: !marks || marks.status === "drawn" || (marks.status !== "failed" && /Marks: being read/.test(items)),
          // The trails: read, or still being read (no note of a failure).
          trails: trails ? (trails.trails ? "drawn" : trails.note ? "note" : "reading") : null, trailsSaid: !trails || !trails.note || !/could not be read/.test(trails.note),
          // The run's evidence: its state, and the check's line on the card (being read until it is, never sound before).
          evidence: arm ? arm.run.evidenceState : null, evidenceSaid: (() => { const lines = [...v.shadowRoot.querySelectorAll(".sp-check")].map((line) => line.dataset.state + ": " + line.textContent); return lines.some((line) => /evidence[^.]*being read/.test(line)) && !lines.some((line) => /^sound/.test(line)); })(),
        };
      })()`).catch((error) => ({ error: error.message }));
    // The opening's own rows: what a whole touch of each arm's tracks and domains keeps at the time the hint opens at, as
    // paths in the package, read from the page once it stands whole (opened with nothing held).
    for (const [name, n] of [[TAXON, 32], [MANY, 256]].filter(([, n]) => sizes.includes(n))) {
      if (!name) continue; // the frame rows say where it is skipped
      await open(`package=${name}`);
      await readied();
      const own = await evaluate(`(() => {
        const lens = ${LENS}, side = lens.shown.side, paths = new Set();
        for (const arm of lens.arms) {
          const needs = new Set(), keep = new Set(), at = lens.timeOf(arm), base = arm.run.store.base;
          for (const id of arm.run.tracks.keys()) arm.run.touch(id, at, side, needs, keep);
          for (const domain of arm.run.domains.values()) domain.touch(at, side, needs, keep);
          for (const name of keep) paths.add(base ? base + "/" + name : name);
        }
        return [...paths];
      })()`);
      const ownRows = (url) => own.some((one) => new URL(url).pathname.endsWith("/" + one));
      // Each case: the pattern held, what it passes, and what it holds the page to while held. The run's evidence is read
      // later (openRun's evidence "later", the view's third speed round; before it, the bodies waited for it): held, the
      // bodies are drawn, and the check's line says it is being read.
      const cases = [
        ["the field's bricks", "*/data/field-*", () => false, (now) => now.built && now.placed && now.bodies > 0 && now.fieldSaid && now.cardSaid],
        ["every data file but the opening's own rows (the marks' whole-run sum, the trails, the charts' series, the field, the check)", "*/data/*", ownRows, (now) => now.built && now.placed && now.bodies > 0 && now.fieldSaid && now.cardSaid && now.marksSaid && now.trailsSaid],
        ["the run's evidence", "*/evidence.json", () => false, (now) => now.built && now.placed && now.bodies > 0 && (now.evidence === "later" || now.evidence === "reading") && now.evidenceSaid],
      ];
      for (const [what, pattern, pass, holds] of cases) {
        const hold = await holding(pattern, pass);
        await page("Page.navigate", { url: `${base}?lens=experiments&package=${name}` });
        await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
        const reader = false; // no read the bodies wait for (the evidence too is read later since the view's third speed round)
        const drawnWhileHeld = await until(`(() => { const lens = ${LENS}; return lens?.id === "spatial" && lens.built && lens.shown?.time != null; })()`, reader ? 6000 : 90000).catch(() => false);
        // Until a request of what is held is paused (the field's bricks are asked once the run's check holds them, and the
        // check is itself asked once the first picture is drawn), then a moment for the page's words to follow.
        for (let k = 0; k < 300 && !hold.held.length; k += 1) await new Promise((resolve) => setTimeout(resolve, 100));
        await new Promise((resolve) => setTimeout(resolve, 400));
        const now = await standing(), heldNow = hold.held.length;
        const words = reader ? `with ${what} held, the page says it is reading, and the bodies wait (written down for the reader)` : `with ${what} held, the bodies are drawn, and what is held is said as being read meanwhile, never as absent`;
        check(`speed: first: at ${n} bodies, ${words}`, heldNow > 0 && !now.failed && holds(now, heldNow > 0), JSON.stringify({ held: heldNow, passed: hold.passed.length, own: own.length, drawnWhileHeld: Boolean(drawnWhileHeld), now }));
        if (what === "the run's evidence" && heldNow && n === 32) {
          // Planted: the check said sound while the run's evidence is held (its entry's state set so, the card made again).
          await evaluate(`(() => { const lens = ${LENS}, entry = lens.checks.of(lens.arms[0].run); entry.realState = entry.state; entry.state = "sound"; ${VIEWER}.renderChrome(); return true; })()`);
          const planted = await standing();
          await evaluate(`(() => { const lens = ${LENS}, entry = lens.checks.of(lens.arms[0].run); entry.state = entry.realState; ${VIEWER}.renderChrome(); return true; })()`);
          check("speed: a planted fault is caught: the run said sound while its evidence is being read", !holds(planted, true) && holds(await standing(), true), JSON.stringify(planted));
        }
        if (what === "the field's bricks" && heldNow && n === 32) {
          // Planted: the field said absent while its bricks are being read (its source's state given to the legend as none,
          // the legend drawn again), judged as above; then its state given back and the legend drawn again.
          await evaluate(`(() => { const lens = ${LENS}, guest = lens.fields.guests.get(lens.arms[0].run); guest.source.realState = guest.source.state; guest.source.state = { status: "none", why: null }; ${VIEWER}.renderLegend(); return true; })()`);
          const planted = await standing();
          await evaluate(`(() => { const lens = ${LENS}, guest = lens.fields.guests.get(lens.arms[0].run); guest.source.state = guest.source.realState; ${VIEWER}.renderLegend(); return true; })()`);
          check("speed: a planted fault is caught: a field said absent while its bricks are being read (no word of being read)", !holds(planted, true) && holds(await standing(), true), JSON.stringify(planted));
        }
        await hold.close();
        const after = await until(`(() => { const lens = ${LENS}; return lens?.built && lens.shown?.time != null; })()`, 60000).catch(() => false);
        check(`speed: first: at ${n} bodies, ${what} let go, the picture stands`, Boolean(after), String(after));
        await readied();
      }
    }
  }
}
