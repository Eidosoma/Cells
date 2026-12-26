// The browser check's rows of a package's hints (tools/check_spatial.mjs runs them on the card with the packages it
// serves; docs/spatial_replay_v2/PRESENTATION.md, "How the line is kept", "How the view would draw it" and "What the view
// must never draw"; VIEWER_AND_PACKAGER.md, section 18): the fixtures bodies-in-medium (served as MEDIUM) and comparisons
// (COMPARED), each with its document of hints, the second wrong against one of its runs; medium-taxon (TAXON, the
// fixture's bodies naming the organism of the viewer's own file, with the fixture's hint); and the hinted packages made
// from the fixtures (tools/lib/spatial_hints_packages.mjs: a dropped document, one that could not be read). Every value a
// row holds the page to is read from the reader's own document in the page (the package's `presentation`) or worked out
// here by hand from it, never written out; each "never draw" row has a fault planted in the page, which it must catch,
// and then hold again with the fault taken away.
//
// The four additions to an opening (PRESENTATION.md, "Added on 9 December 2026"; VIEWER_AND_PACKAGER.md, section 18.19):
// the rows that begin "four:", on bodies-in-medium (its hint names all four), comparisons (wrong against its runs in three
// of them), rule-drawn (RULE: a field shown first in ways it cannot take), exchange-pair (PAIR: two runs, each giving
// alone what the document names) and the dropped document; and the whole picture
// opened by the hint alone against the address that spells it out, at 32 bodies (TAXON) and at 256 (MANY, where served).
//
// The address says the view (VIEWER_AND_PACKAGER.md, section 18.26): the rows that begin "link:", on bodies-in-medium and
// comparisons: the charts closed by `charts=none`, the part kept in the middle by `centre`, both written back, and the link
// to the view as it stands ("Copy a link to this view") opened cold, with every thing the hint set let go or changed.
//
// `t.only`, where given, is a list of the sections to run (SECTIONS), for a run of some rows alone; the check runs all.

export const SECTIONS = Object.freeze(["opens", "camera", "address", "own", "once", "back", "dropped", "four", "whole", "link", "phone"]);

import { seenRow } from "./seen_text.mjs";

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED, TAXON, DROPPED, UNREAD, RULE, PAIR, LEVELS, MANY }, and `sizes`, the sizes whose rows of the whole picture are run (the check's parts run those at 256 bodies in a part of their own). */
export async function hintsRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED, TAXON, DROPPED = "medium-dropped", UNREAD = "medium-unread", RULE = "rule-drawn", PAIR = "exchange-pair", LEVELS = "level-pair", MANY = null, sizes = [32, 256] } = t;
  const runs = (name) => !t.only || t.only.includes(name);
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed || Boolean(${LENS}.idle))`, 60000);
    if (await evaluate(`${LENS}.built`)) await atRest();
  };
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`hints: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  /** The card's section of the hints as drawn: its lines by class, its press, its presets. */
  const section = () =>
    evaluate(`(() => {
      const box = ${ROOT_}.querySelector(".sp-hints"), text = (selector) => [...(box?.querySelectorAll(selector) ?? [])].map((item) => item.textContent);
      return box ? { status: box.dataset.status, declined: box.dataset.declined, head: text(".sp-hint-head")[0] ?? null, says: text(".sp-hint-says q")[0] ?? null, kept: text(".sp-hint-kept")[0] ?? null, left: text(".sp-hint-left"), listed: text(".sp-hint-listed"), note: text(".sp-hint-note")[0] ?? null, problems: text(".sp-hint-problems li"), own: Boolean(box.querySelector(".sp-hint-own")), presets: [...${ROOT_}.querySelectorAll('select[aria-label="Look from"] option[data-preset]')].map((option) => [option.dataset.preset, option.textContent, String(option.selected)]), camera: ${ROOT_}.querySelector(".sp-hint-camera")?.textContent ?? null } : null;
    })()`);
  /** A preset chosen on the card's "Look from", as the visitor chooses it (it was a press on its button until 13 December 2026). */
  const lookFrom = (id) => evaluate(`(() => { const select = ${ROOT_}.querySelector('select[aria-label="Look from"]'); select.value = ${JSON.stringify(id)}; select.dispatchEvent(new Event("change")); return select.value; })()`);
  /** The package's own document of hints, as the reader read it in the page (never a copy). */
  const documentOf = () => evaluate(`JSON.parse(JSON.stringify(${LENS}.pkg.presentation?.document ?? null))`);
  /** What the view holds that a hint may set. */
  const state = () => evaluate(`(() => { const lens = ${LENS}; return { arms: lens.arms.map((arm) => arm.run.id), comparison: lens.comparing.id, time: lens.player.time, side: lens.player.side, playing: lens.player.playing, follow: lens.follow, colour: lens.colouring?.trackId ?? null, field: lens.fields.id, charts: lens.workbench.charts.map((chart) => chart.chart_id), scales: lens.workbench.charts.map((chart) => chart.scale), window: lens.workbench.window, bench: lens.workbench.open && !(lens.workbench.box?.hidden ?? true), preset: lens.hints.camera.chosen?.preset.preset_id ?? null, address: location.search }; })()`);
  /**
   * Where the camera stands, against where the document's preset puts it, worked out here from the preset's own numbers:
   * with a part kept in the middle, about the arm's middle along the preset's own line, at its distance times the
   * picture's scale (within the rig's limits); with none, at the preset's place. Its up is the preset's.
   */
  const cameraHeld = (presetId) =>
    evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, camera = stage.camera, rig = stage.rig, preset = (lens.pkg.presentation.document.camera_presets ?? []).find((item) => item.preset_id === ${JSON.stringify(presetId)});
      const chosen = lens.hints.camera.chosen;
      if (!preset || !chosen) return { ok: false, why: "no preset chosen", chosen: chosen?.id ?? null };
      const arm = chosen.arm, scale = lens.scale, line = [0, 1, 2].map((n) => (preset.position[n] - preset.target[n]) * scale), length = Math.hypot(...line);
      const far = Math.min(rig.limits.maxDistance, Math.max(rig.limits.minDistance, length));
      const origin = lens.originOf(arm, lens.timeOf(arm), lens.player.side), up = preset.up, near = (a, b) => Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(b));
      const target = lens.follow ? [arm.offset, 0, 0] : preset.target.map((value, n) => (n ? 0 : arm.offset) + (value - origin[n]) * scale);
      const position = target.map((value, n) => value + (line[n] / length) * far);
      const at = [camera.position.x, camera.position.y, camera.position.z], aim = [rig.target.x, rig.target.y, rig.target.z], upNow = [camera.up.x, camera.up.y, camera.up.z];
      const ok = at.every((value, n) => near(value, position[n])) && aim.every((value, n) => near(value, target[n])) && upNow.every((value, n) => near(value, up[n]));
      return { ok, at, position, aim, target, up: upNow, wanted: up };
    })()`);
  const drag = async () => {
    const box = await evaluate(`(() => { const r = ${VIEWER}.stage.canvas.getBoundingClientRect(); return { x: r.left + r.width * 0.4, y: r.top + r.height * 0.45 }; })()`);
    await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: box.x, y: box.y, button: "none", buttons: 0 });
    await page("Input.dispatchMouseEvent", { type: "mousePressed", x: box.x, y: box.y, button: "left", buttons: 1, clickCount: 1 });
    for (let k = 1; k <= 6; k += 1) await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: box.x + 9 * k, y: box.y + 3 * k, button: "left", buttons: 1 });
    await page("Input.dispatchMouseEvent", { type: "mouseReleased", x: box.x + 54, y: box.y + 18, button: "left", buttons: 0, clickCount: 1 });
    await atRest();
  };

  /**
   * What the view holds of the four additions to an opening, and their lines on the card: the field's ways (and whether
   * each arm's guest draws a volume), what moved (its stretch and its length, never a hint's) and each arm's marks, the
   * trails and each arm's trails, the part chosen (the page's and the lens's) and its card's words.
   */
  const four = () =>
    evaluate(`(() => {
      const lens = ${LENS}, root = ${ROOT_}, lines = (cls) => [...root.querySelectorAll("." + cls)].map((item) => item.textContent);
      const arms = lens.arms.map((arm) => {
        const guest = lens.exchanges.guests.get(arm.run), trails = lens.trails.held.get(arm.run)?.trails;
        return { run: arm.run.id, label: arm.label, own: trails ? (trails.bodies[trails.chosen]?.id ?? null) : null, volume: lens.fields.of(arm)?.drawn?.()?.volume ?? null, marks: guest?.cells?.cells.length ?? 0, sum: guest?.cells ? Array.from(guest.cells.amounts ?? [], Number).reduce((a, b) => a + b, 0) : 0, trails: trails ? trails.bodies.length : 0 };
      });
      return { traced: Boolean(lens.traced), field: lens.fields.id, drawn: [...lens.fields.drawn].sort(), exchange: lens.exchanges.id, whose: lens.exchanges.whose, stretch: lens.exchanges.stretch, length: lens.exchanges.length, trails: lens.trails.mode, trailsOf: lens.trails.entity, selected: ${VIEWER}.state.selected, lensSelected: lens.selected, card: root.querySelector("cells-panel")?.textContent ?? "", arms, fieldLines: lines("sp-hint-field"), exchangeLines: lines("sp-hint-exchange"), trailsLines: lines("sp-hint-trails") };
    })()`);
  /** Until the marks and the trails the view chose are read and drawn (each where it chose one), then at rest. */
  const readied = async () => {
    await until(`(() => { const lens = ${LENS}; return lens.arms.every((arm) => (!lens.trails.mode || lens.trails.held.get(arm.run)?.trails || lens.trails.held.get(arm.run)?.note) && (!lens.exchanges.trackOf(arm) || lens.exchanges.guests.get(arm.run)?.state.status === "drawn")); })()`, 30000).catch(() => {});
    await atRest();
  };
  /** The reader's own hint in the page (pkg.hint()), as the view read it. */
  const hintOf = () => evaluate(`JSON.parse(JSON.stringify(${LENS}.hints.found))`);

  // ---- 1. A hinted package opens as its hint asks, and says so: the runs or the comparison, the time and its side, the
  // camera, the part kept in the middle, the colour, the field and the charts in their order on the workbench.
  if (runs("opens")) {
    for (const name of [MEDIUM, COMPARED]) {
      await open(`package=${name}`);
      const doc = await documentOf(), opening = doc.opening, s = await state(), said = await section();
      const hint = await evaluate(`JSON.parse(JSON.stringify(${LENS}.hints.found))`);
      const ok = same(s.arms, hint.opening.arms.map((arm) => arm.run_id).filter(Boolean)) && s.comparison === (opening.comparison_id ?? null) && s.time === opening.time_s && s.side === (opening.side ?? "at") && !s.playing && s.follow === opening.centre_on && s.colour === opening.colour_by.track_id && s.field === (hint.opening.fields[0] ?? null) && same(s.charts, doc.charts.map((chart) => chart.chart_id)) && s.scales.every((scale) => scale === null) && s.window === null && s.bench && s.preset === opening.camera_preset_id;
      const words = Boolean(said) && said.status === "read" && /^Opened as the package suggests: /.test(said.head) && said.says === doc.says && said.own && said.presets.some(([id, , pressed]) => id.endsWith(`/${opening.camera_preset_id}`) && pressed === "true");
      check(`hints: ${name} opens as its hint asks, with no word in the address: its ${opening.comparison_id ? "comparison" : "run"}, its time and side, the part kept in the middle, the colour, the field, the charts in their order (no scale, no stretch of time) and the camera's preset; the card says “Opened as the package suggests” with the package's own words and one press to the viewer's own opening`, ok && words, JSON.stringify({ s, said }));
      if (name === COMPARED) {
        // Wrong against one of its runs: left out for that run, and said there in the reader's words.
        const left = await evaluate(`(() => { const lens = ${LENS}; return lens.arms.filter((arm) => !arm.run.tracks.has(${JSON.stringify(opening.colour_by.track_id)})).map((arm) => arm.label); })()`);
        check("hints: a hint wrong against one of the runs shown is left out for that run, and said on the card by the run's name", left.length === 1 && said.left.some((line) => line.startsWith(`Left out for “${left[0]}”: `)), JSON.stringify({ left, lines: said.left }));
      }
      await picture(`spatial-hints-${name}`);
    }
  }

  // ---- 2. The camera's preset: placed where the preset puts it, with its up; the card offers each preset by its label in
  // each run shown that declares its frame; a move of the camera by the visitor leaves it, and the card says so.
  if (runs("camera")) {
    await open(`package=${COMPARED}`);
    const doc = await documentOf(), presetId = doc.opening.camera_preset_id;
    const held = await cameraHeld(presetId);
    check("hints: the camera stands where the comparison's preset puts it about the part kept in the middle, at the preset's distance times the picture's scale, its up the preset's (not the page's)", held.ok, JSON.stringify(held));
    await caught("the camera's up turned back to the page's while the preset is held", async () => (await cameraHeld(presetId)).ok, `(() => { const chosen = ${LENS}.hints.camera.chosen; chosen.real = chosen.preset; chosen.preset = { ...chosen.preset, up: [0, 1, 0] }; ${VIEWER}.stage.invalidate(); })()`, `(() => { const chosen = ${LENS}.hints.camera.chosen; chosen.preset = chosen.real; ${VIEWER}.stage.invalidate(); })()`);
    const offered = await section(), arms = await evaluate(`${LENS}.arms.map((arm) => [arm.run.id, arm.label])`);
    check("hints: the card offers each preset by its label in each run shown that declares its frame, named by its run beside another", same(offered.presets.map(([id, label]) => [id, label]), arms.flatMap(([id, label]) => doc.camera_presets.map((preset) => [`${id}/${preset.preset_id}`, `${preset.label} · ${label}`]))), JSON.stringify(offered.presets));
    await drag();
    const left = await section(), up = await evaluate(`[${VIEWER}.stage.camera.up.x, ${VIEWER}.stage.camera.up.y, ${VIEWER}.stage.camera.up.z]`), preset = doc.camera_presets.find((item) => item.preset_id === presetId);
    check("hints: a drag by the visitor leaves the preset: the card says the camera no longer looks from it, no preset stands pressed, and the camera's up is the page's again", left.camera === `The camera no longer looks from “${preset.label}”: the camera was moved.` && left.presets.every(([, , pressed]) => pressed === "false") && same(up, [0, 1, 0]), JSON.stringify({ camera: left.camera, presets: left.presets, up }));
    // Pressed on the card: the camera is placed there again, and the card marks it.
    await lookFrom(`${arms[1][0]}/${presetId}`);
    await atRest();
    const again = await section(), there = await evaluate(`(() => { const lens = ${LENS}; return { arm: lens.hints.camera.chosen?.arm.run.id ?? null, up: [lens.stage.camera.up.x, lens.stage.camera.up.y, lens.stage.camera.up.z] }; })()`);
    check("hints: a preset pressed on the card is looked from again, in the run it is offered for, and the card marks it pressed", there.arm === arms[1][0] && same(there.up, preset.up) && again.presets.find(([id]) => id === `${arms[1][0]}/${presetId}`)?.[2] === "true", JSON.stringify({ there, presets: again.presets }));
    await picture("spatial-hints-preset-pressed");
    // A preset given in the world's frame, pressed on the card while a part is kept in the middle (the comparison's
    // opening keeps one), shows the place it was made to show: the part let go, the camera at the preset's own place and
    // target, and the card says so (VIEWER_AND_PACKAGER.md, section 19.11). Planted: the part kept (the rule before: the
    // preset a way and a distance about it).
    const worldPress = async () => {
      await open(`package=${COMPARED}`);
      await drag();
      const keptBefore = await evaluate(`${LENS}.follow`);
      await lookFrom(`${arms[0][0]}/${presetId}`);
      await atRest();
      const now = await section(), follow = await evaluate(`${LENS}.follow`), placed = await cameraHeld(presetId);
      return { ok: Boolean(keptBefore) && follow === null && placed.ok && /the part kept in the middle was let go/.test(now.camera ?? ""), keptBefore, follow, placed: placed.ok, camera: now.camera };
    };
    const pressedWorld = await worldPress();
    check("hints: a preset in the world's frame pressed while a part is kept in the middle shows the place it was made to show: the part let go, the camera at the preset's own place and target, and the card says so", pressedWorld.ok, JSON.stringify(pressedWorld));
    const plantedWorld = (await (async () => {
      await open(`package=${COMPARED}`);
      await evaluate(`(() => { const lens = ${LENS}; lens.keptSetFollow = lens.setFollow; lens.setFollow = () => {}; return true; })()`);
      await drag();
      await lookFrom(`${arms[0][0]}/${presetId}`);
      await atRest();
      const follow = await evaluate(`${LENS}.follow`), placed = await cameraHeld(presetId);
      return { ok: follow === null && placed.ok };
    })()).ok;
    await evaluate(`(() => { const lens = ${LENS}; lens.setFollow = lens.keptSetFollow; delete lens.keptSetFollow; return true; })()`);
    const againWorld = (await worldPress()).ok;
    check("hints: a planted fault is caught: a preset in the world's frame pressed with the part kept in the middle (a way and a distance about it)", !plantedWorld && againWorld, JSON.stringify({ failedWithTheFault: !plantedWorld, heldAgain: againWorld }));
  }

  // ---- 3. The address wins word by word: what it names stands, the hint gives the rest, and the card says which.
  if (runs("address")) {
    await open(`package=${MEDIUM}&time=0.25&colour=stock&azimuth=0.5`);
    const doc = await documentOf(), s = await state(), said = await section(), rig = await evaluate(`({ azimuth: ${VIEWER}.stage.rig.azimuth, polar: ${VIEWER}.stage.rig.polar })`);
    check("hints: an address with a time, a colour and a camera keeps its own: the time and the colour are the address's, the camera stands at the address's azimuth (not the opening view's, which the first fit would put in its place), no preset is placed, the field is not shown over the address's colour, and the card says what the address chose itself", s.time === 0.25 && s.colour === "stock" && Math.abs(rig.azimuth - 0.5) < 1e-9 && s.preset === null && s.field === null && s.follow === doc.opening.centre_on && /^The address chose the time, the camera and the colour itself: the package's are not applied\.$/.test(said.kept ?? "") && said.left.some((line) => line.includes("the address's colour")), JSON.stringify({ s, said, rig }));
    await open(`package=${COMPARED}&compare=held-against-changed&time=0.75`);
    const c = await state(), cSaid = await section(), stated = await evaluate(`${LENS}.comparing.list().find((item) => item.comparison.comparison_id === "held-against-changed").arms.map((arm) => arm.run_id)`);
    const cDoc = await documentOf();
    check("hints: an address with a comparison shows that comparison's arms at the address's time, the card saying so; the hint's centre and colour are applied where these runs give them", c.comparison === "held-against-changed" && same(c.arms, stated) && c.time === 0.75 && /^The address chose the runs and the time itself: the package's are not applied\.$/.test(cSaid.kept ?? "") && c.follow === cDoc.opening.centre_on && c.colour === cDoc.opening.colour_by.track_id, JSON.stringify({ c, cSaid, stated }));
  }

  // ---- 4. The viewer's own opening: one press, and the address's word; the same picture, kept by a reload.
  if (runs("own")) {
    await open(`package=${MEDIUM}&opening=viewer`);
    const asked = await state(), fitted = await evaluate(`({ azimuth: ${VIEWER}.stage.rig.azimuth, polar: ${VIEWER}.stage.rig.polar, up: [${VIEWER}.stage.camera.up.x, ${VIEWER}.stage.camera.up.y, ${VIEWER}.stage.camera.up.z] })`), saidAsked = await section();
    await open(`package=${MEDIUM}`);
    await evaluate(`${ROOT_}.querySelector(".sp-hint-own").click()`);
    await until(`${LENS}.built`, 30000);
    await atRest();
    const pressed = await state(), fittedPressed = await evaluate(`({ azimuth: ${VIEWER}.stage.rig.azimuth, polar: ${VIEWER}.stage.rig.polar, up: [${VIEWER}.stage.camera.up.x, ${VIEWER}.stage.camera.up.y, ${VIEWER}.stage.camera.up.z] })`), saidPressed = await section();
    const picture_ = (s) => ({ ...s, address: undefined });
    check("hints: the viewer's own opening: the press and the address's opening=viewer give the same picture (the runs, the start, nothing kept in the middle or colouring, no field, no chart, no preset, the opening view), and the address carries the word", same(picture_(asked), picture_(pressed)) && asked.time === 0 && asked.follow === null && asked.colour === null && asked.field === null && asked.charts.length === 0 && asked.preset === null && same(fitted, fittedPressed) && same(fitted.up, [0, 1, 0]) && /[?&]opening=viewer(&|$)/.test(pressed.address) && saidAsked.declined === "address" && saidPressed.declined === "press" && !saidPressed.own, JSON.stringify({ asked, pressed, fitted, fittedPressed, saidAsked, saidPressed }));
    await open(pressed.address.replace(/^\?/, "").replace(/(^|&)lens=[^&]*/, "").replace(/(^|&)still=[^&]*/, ""));
    const reloaded = await state();
    check("hints: a reload of that address keeps the viewer's own opening", same(picture_(reloaded), picture_(asked)), JSON.stringify(reloaded));
  }

  // ---- 5. Applied once: a visitor's change stands through a comparison chosen and a rebuild of the arms.
  if (runs("once")) {
    await open(`package=${COMPARED}`);
    await evaluate(`${LENS}.setColour(null)`);
    await atRest();
    await evaluate(`${LENS}.setComparison("across-drag")`);
    await until(`${LENS}.built && ${LENS}.comparing.id === "across-drag"`, 20000);
    await atRest();
    await evaluate(`${LENS}.setArms(${LENS}.arms.map((arm) => arm.run.id))`);
    await until(`${LENS}.built`, 20000);
    await atRest();
    const s = await state();
    check("hints: applied once: a colour let go by the visitor stays let go through a comparison chosen and the arms built again, and no preset is placed again", s.colour === null && s.comparison === "across-drag" && s.preset === null, JSON.stringify(s));
  }

  // ---- 6. The way back from the Laws library: the lens is kept, its hint spent; the kept time and the visitor's own stand.
  if (runs("back")) {
    await open(`package=${MEDIUM}`);
    await evaluate(`(() => { const lens = ${LENS}; lens.kept = "this lens"; lens.setColour(null); lens.seek(0.375); return true; })()`);
    await atRest();
    const piece = await evaluate(`${VIEWER}.model.raw.laws?.pieces?.find((item) => item.where === "declared")?.id ?? null`);
    await evaluate(`(${VIEWER}.select(${JSON.stringify(`laws:${piece}`)}, { visit: true }), true)`);
    const arrived = await until(`${VIEWER}.state.lens === "laws"`, 30000);
    await evaluate(`(history.back(), true)`);
    const returned = await until(`${VIEWER}.state.lens === "experiments" && ${LENS}.id === "spatial" && ${LENS}.built`, 30000);
    await atRest();
    const s = await state(), kept = await evaluate(`${LENS}.kept ?? null`), said = await section();
    check("hints: the way back from the Laws library: the same lens, its hint not applied again: the visitor's time and colour stand, the preset is said to be left, and the camera's up is the page's", Boolean(piece) && arrived && returned && kept === "this lens" && s.time === 0.375 && s.colour === null && s.preset === null && /^The camera no longer looks from “.+”: the view was left/.test(said.camera ?? ""), JSON.stringify({ piece, arrived, returned, kept, s, camera: said.camera }));

    // The browser's back to an entry of another package: its view is made anew, and the entry's own words keep the hint's
    // from being applied, as at the page's start (src/ui/viewer.js, followAddress and packageWords). The page shows the
    // comparisons, visits the Laws library (its address kept), and the entry it left is made one of bodies-in-medium asking
    // for the viewer's own opening; the back then reads that entry.
    const backHeld = async (planted) => {
      await open(`package=${COMPARED}&opening=viewer`);
      if (planted) await evaluate(`(${VIEWER}.packageWords = () => {}, true)`);
      await evaluate(`(${VIEWER}.select(${JSON.stringify(`laws:${piece}`)}, { visit: true }), true)`);
      const visited = await until(`${VIEWER}.state.lens === "laws"`, 30000);
      await evaluate(`(() => { history.replaceState(null, "", "?lens=experiments&still=1&package=${MEDIUM}&opening=viewer"); history.pushState(null, "", "?lens=laws&still=1"); history.back(); return true; })()`);
      const shown = await until(`${VIEWER}.state.lens === "experiments" && ${VIEWER}.state.package?.id === ${JSON.stringify(MEDIUM)} && ${LENS}.id === "spatial" && ${LENS}.built`, 30000);
      await atRest();
      const s = await state(), said = await section();
      return { ok: visited && shown && s.field === null && s.colour === null && s.preset === null && s.follow === null && s.charts.length === 0 && said?.declined === "address", visited, shown, s, declined: said?.declined ?? null };
    };
    const other = await backHeld(false);
    check("hints: the browser's back to an entry of another package makes its view anew with that entry's own words: its opening=viewer keeps the hint from being applied (no field, colour, preset, part kept in the middle or chart), and the card says the address asked for the viewer's own opening", other.ok, JSON.stringify(other));
    const otherPlanted = await backHeld(true), otherAgain = await backHeld(false);
    check("hints: a planted fault is caught: the entry's words not told to a view made anew on the way back (the hint applied over the address)", !otherPlanted.ok && otherAgain.ok, JSON.stringify({ failedWithTheFault: !otherPlanted.ok, heldAgain: otherAgain.ok }));
  }

  // ---- 7. A dropped document, and one that could not be read: said, with the note or the problem; opened as with none.
  if (runs("dropped")) {
    for (const [name, status] of [[DROPPED, "dropped"], [UNREAD, "unread"]]) {
      await open(`package=${name}`);
      const s = await state(), said = await section(), note = await evaluate(`${LENS}.pkg.notes.find((item) => item.code === "presentation.dropped")?.says ?? null`);
      const words = status === "dropped" ? said?.note === `presentation.dropped ${note}` : said?.problems.some((line) => line.startsWith("document.digest "));
      check(`hints: a ${status === "dropped" ? "dropped document is said with its note" : "document that could not be read is said with its problem"}, and the package opens as the viewer opens any: its first run from its start, nothing kept in the middle or colouring, no field, no chart, no preset`, said?.status === status && words && !said.own && s.time === 0 && s.follow === null && s.colour === null && s.field === null && s.charts.length === 0 && s.preset === null, JSON.stringify({ s, said, note }));
    }
    // The planted fault: what the dropped document names, applied (its part kept in the middle, its colour).
    await open(`package=${DROPPED}`);
    const opensAsAny = async () => {
      const s = await state();
      return s.time === 0 && s.follow === null && s.colour === null && s.field === null && s.charts.length === 0 && s.preset === null;
    };
    await caught("a dropped document applied", opensAsAny, `(() => { const lens = ${LENS}, opening = lens.pkg.presentation.document.opening; lens.setFollow(opening.centre_on); lens.setColour(opening.colour_by.track_id); return true; })()`, `(() => { const lens = ${LENS}; lens.setFollow(null); lens.setColour(null); return true; })()`);
  }

  // ---- 7b. The four additions to an opening (section 18.19): each applied once in the viewer's one form, the address
  // winning word by word, what a run cannot give left out for it and said where it would stand, and each "never draw"
  // with its fault planted.
  if (runs("four")) {
    // bodies-in-medium, with no word in the address: its level seen through, what every body took over the viewer's own
    // stretch, every body's trail of its first body's kind in the viewer's own way, and that body's card open.
    await open(`package=${MEDIUM}`);
    await readied();
    const hint = await hintOf(), f = await four(), said = await section(), run = hint.opening.run_id, entry = hint.opening.fields_drawn[0];
    const label = await evaluate(`${LENS}.arms[0].run.entities.get(${JSON.stringify(hint.opening.select.entity_id)})?.label ?? ${JSON.stringify(hint.opening.select.entity_id)}`), written = await evaluate("location.search");
    const whole = f.field === entry.field_id && same(f.drawn, [...entry.drawn].sort()) && f.arms[0].volume === true && f.exchange === hint.opening.exchange.track_id && f.whose === hint.opening.exchange.entity_id && f.stretch === "sofar" && f.length === null && f.arms[0].marks > 0 && f.trails === "last" && f.trailsOf === hint.opening.trails_of.entity_id && f.arms[0].trails > 0 && f.arms[0].own === hint.opening.trails_of.entity_id && f.selected === `spatial:${run}:${hint.opening.select.entity_id}` && f.lensSelected === f.selected && f.card.includes(label);
    const headed = /^Opened as the package suggests: /.test(said.head ?? "") && said.head.includes(`shown as a volume`) && said.head.includes("what moved, “") && said.head.includes("of every body") && said.head.includes("the trails of every body of the kind of “") && said.head.includes(`the card of “`);
    const unwritten = !/[?&](field|exchange|trails|select|time)=/.test(written);
    check("four: bodies-in-medium opens with no word in the address on what its hint names of the four: its level seen through (a volume, drawn), what every body took (marks drawn, over the viewer's own stretch: so far, no length of the hint's), every body's trail of its first body's kind (the viewer's own way: the last stretch), and that body's card open, chosen as the page chooses a part; the card says each, and the hint writes nothing into the address by itself", whole && headed && unwritten, JSON.stringify({ f: { ...f, card: f.card.slice(0, 80) }, head: said.head, written }));
    await picture("spatial-four-by-itself");
    // The hint's part writes no address by itself; once the visitor's first change writes it, the part's time follows the
    // playhead as any chosen part's does.
    await evaluate(`(${LENS}.setTrails("whole@" + ${JSON.stringify(hint.opening.trails_of.entity_id)}), true)`); // the visitor's first change
    await atRest();
    await evaluate(`(${LENS}.seek(0.5), true)`);
    await atRest();
    const afterChange = await evaluate("location.search");
    check("four: once the visitor's first change writes the address, the hint's part stands in it and its time follows a seek, as a chosen part's does", /[?&]select=spatial%3A/.test(afterChange) && /[?&]trails=whole/.test(afterChange) && /[?&]time=0\.5(&|$)/.test(afterChange), afterChange);

    // The address wins word by word: a field without ways (the viewer's default), what moved of another body, another way
    // of drawing the trails of another body's kind, and another part chosen; the card says the address chose them itself.
    const ADDRESS = `package=${MEDIUM}&field=${entry.field_id}&exchange=${hint.opening.exchange.track_id}%3Bwhose%3Dbody-1&trails=whole%40body-2&select=spatial%3A${run}%3Abody-3`;
    const byAddress = async () => {
      const g = await four(), s = await section();
      return { ok: same(g.drawn, ["slice"]) && g.exchange === hint.opening.exchange.track_id && g.whose === "body-1" && g.trails === "whole" && g.trailsOf === "body-2" && g.arms[0].own === "body-3" && g.selected === `spatial:${run}:body-3` && /The address chose the field, what moved, the trails and the part chosen itself/.test(s.kept ?? ""), g: { ...g, card: undefined }, kept: s.kept };
    };
    await open(ADDRESS);
    await readied();
    const kept = await byAddress();
    check("four: an address that names the field (no ways), what moved (another body's), the trails (another way, another body's kind) and the part chosen keeps each of its own: the hint's ways, body, trails and card are not laid over it, and the card says the address chose them itself", kept.ok, JSON.stringify(kept));
    // Planted: the four applied over the address (the hint's once spent anew, with nothing the address gave).
    await evaluate(`(() => { const hints = ${LENS}.hints; hints.spent = false; hints.given = () => ({ runs: true, time: true, preset: true, colour: true, field: false, exchange: false, trails: false, select: false, charts: true }); hints.settle(); ${LENS}.onChrome?.(); ${LENS}.show(true); return true; })()`);
    await readied();
    const over = await byAddress();
    await open(ADDRESS);
    await readied();
    const keptAgain = await byAddress();
    check("four: a planted fault is caught: one of the four applied over the visitor's address", !over.ok && keptAgain.ok, JSON.stringify({ failedWithTheFault: !over.ok, heldAgain: keptAgain.ok }));

    // comparisons: wrong against its runs in three of the four. Nothing of them is applied, and each run's words are said
    // on the card by its name, in the reader's words.
    await open(`package=${COMPARED}`);
    const cHint = await hintOf(), c = await four(), cSaid = await section(), names = new Map(c.arms.map((arm) => [arm.run, arm.label]));
    const saidFor = (left) => left.every((item) => !names.has(item.run_id) || cSaid.left.some((line) => line.startsWith(`Left out for “${names.get(item.run_id)}”: `) && line.includes(item.says)));
    const comparedOk = c.exchange === null && c.trails === null && c.selected === null && c.arms.every((arm) => arm.marks === 0 && arm.trails === 0) && [cHint.opening.exchange, cHint.opening.trails_of, cHint.opening.select].every((item) => item && item.left.length > 0 && saidFor(item.left));
    check("four: comparisons, wrong against its runs in three of the four, shows none of them (no exchange chosen nor marks, no trails, no card) and says each run's reason on the card by its name, in the reader's words", comparedOk, JSON.stringify({ c: { ...c, card: undefined }, left: cSaid.left }));
    // Planted, each on that page: marks of a track no run shown records as an exchange; trails of an entity with no recorded
    // place; a card opened on a part the run does not declare.
    const honest = async () => {
      const g = await four(), offered = await evaluate(`${LENS}.exchanges.offered().map((item) => item.id)`), declared = await evaluate(`(() => { const id = ${VIEWER}.state.selected; return id === null || ${LENS}.has(id); })()`);
      const noPlace = cHint.opening.trails_of.left.map((item) => item.run_id);
      return (g.exchange === null || offered.includes(g.exchange)) && !(g.trails && g.trailsOf === cHint.opening.trails_of.entity_id && g.arms.every((arm) => noPlace.includes(arm.run))) && declared;
    };
    const plants = [
      ["marks of a track the run does not declare as an exchange", `(${LENS}.exchanges.id = ${JSON.stringify(cHint.opening.exchange.track_id)}, ${LENS}.show(true), true)`, `(${LENS}.exchanges.id = null, ${LENS}.show(true), true)`],
      ["a trail of an entity with no recorded place", `(${LENS}.trails.mode = "last", ${LENS}.trails.entity = ${JSON.stringify(cHint.opening.trails_of.entity_id)}, true)`, `(${LENS}.trails.mode = null, ${LENS}.trails.entity = null, true)`],
      ["a card opened on a part the run does not have", `(() => { const id = "spatial:" + ${LENS}.arms[0].run.id + ":" + ${JSON.stringify(cHint.opening.select.entity_id)}; ${VIEWER}.state.selected = id; ${LENS}.selected = id; ${VIEWER}.renderPanel(); return true; })()`, `(${VIEWER}.select(null), true)`],
    ];
    for (const [name, plant, undo] of plants) {
      await evaluate(plant);
      const failed = !(await honest());
      await evaluate(undo);
      await atRest();
      check(`four: a planted fault is caught: ${name}`, failed && (await honest()), JSON.stringify({ failedWithTheFault: failed }));
    }

    // rule-drawn: its level shown first as a volume (a rule takes none) and as "glow" (no word a reader knows): drawn as the
    // viewer's default, and both said where the field's line stands, in the reader's words, and the word in the card's list.
    await open(`package=${RULE}`);
    const rHint = await hintOf(), r = await four(), rSaid = await section(), rEntry = rHint.opening.fields_drawn[0];
    const fieldLabel = await evaluate(`${LENS}.fields.offered().find((item) => item.id === ${JSON.stringify(rEntry.field_id)})?.label ?? null`);
    const wantedLines = [...rEntry.said, ...rEntry.left.map((item) => `Left out for “${r.arms.find((arm) => arm.run === item.run_id)?.label}”: ${item.says}.`)].map((words) => `The package's opening: ${words}`);
    const ruleOk = r.field === rEntry.field_id && same(r.drawn, ["slice"]) && r.arms.every((arm) => arm.volume !== true) && rEntry.said.length === 1 && rEntry.left.length === 1 && same(r.fieldLines, wantedLines) && rSaid.listed.includes(`The package's field “${fieldLabel}”: ${rEntry.said[0]}`);
    check("four: a field shown first in ways it cannot take (a volume of a rule) and in a word no reader knows is drawn as the viewer's default (a slice), and the page says both where the field's line stands, in the reader's words", ruleOk, JSON.stringify({ r: { ...r, card: undefined }, wantedLines, listed: rSaid.listed }));
    await picture("spatial-four-rule-drawn");
    // Planted: a volume the reader left out, drawn all the same (the view's choice made to hold it; read at once).
    const noVolume = async () => {
      const g = await four(), cannot = rEntry.left.filter((item) => item.ways.includes("volume")).map((item) => item.run_id);
      return !(g.drawn.includes("volume") && g.arms.some((arm) => cannot.includes(arm.run)));
    };
    await evaluate(`(${LENS}.fields.drawn.add("volume"), true)`);
    const drawnFailed = !(await noVolume());
    await evaluate(`(${LENS}.fields.drawn.delete("volume"), true)`);
    check("four: a planted fault is caught: a way of drawing a field that the reader left out, drawn all the same", drawnFailed && (await noVolume()), JSON.stringify({ failedWithTheFault: drawnFailed }));

    // The viewer's own opening: by the address's word (opening=viewer) none of the four is applied, and by the card's press
    // all four are let go: the same picture.
    const noneOf = (g) => g.field === null && g.exchange === null && g.trails === null && g.selected === null;
    await open(`package=${MEDIUM}&opening=viewer`);
    const ownAsked = await four();
    await open(`package=${MEDIUM}`);
    await readied();
    await evaluate(`${ROOT_}.querySelector(".sp-hint-own").click()`);
    await until(`${LENS}.built`, 30000);
    await atRest();
    const ownPressed = await four();
    check("four: the viewer's own opening applies none of the four, by the address's word (opening=viewer) and by the card's press, which lets go of all four: no field, no exchange, no trails, no part chosen", noneOf(ownAsked) && noneOf(ownPressed), JSON.stringify({ ownAsked: { ...ownAsked, card: undefined }, ownPressed: { ...ownPressed, card: undefined } }));

    // exchange-pair: two runs shown, each giving one alone what the document names: what moved of body-1 (the second's), the
    // trails of the swarm's member 0 and the card of its member 1 (the first's). Each applied where a run gives it, and left
    // out for the other run, said where its line stands (the exchange's; the trails' where the card shows trails) in the
    // reader's words, and the part's in the card's section.
    await open(`package=${PAIR}`);
    await readied();
    const pHint = await hintOf(), p2 = await four(), pSaid = await section(), [first, second] = p2.arms;
    const leftOf = (item, run) => item.left.find((one) => one.run_id === run)?.says;
    const pairOk = p2.arms.length === 2 && p2.exchange === pHint.opening.exchange.track_id && p2.whose === pHint.opening.exchange.entity_id && p2.trails === "last" && p2.trailsOf === pHint.opening.trails_of.entity_id && p2.selected === `spatial:${first.run}:${pHint.opening.select.entity_id}`
      && same(p2.exchangeLines, [`The package's opening: Left out for “${first.label}”: ${leftOf(pHint.opening.exchange, first.run)}.`])
      && (p2.traced || same(p2.trailsLines, [`The package's opening: Left out for “${second.label}”: ${leftOf(pHint.opening.trails_of, second.run)}.`]))
      && pSaid.left.some((line) => line.startsWith(`Left out for “${second.label}”: `) && line.includes(leftOf(pHint.opening.select, second.run)));
    check("four: two runs shown, each giving alone what the document names: what moved, the trails and the part's card are each applied where a run gives them, and left out for the other run, said where the exchange's and the trails' lines stand and in the card's section, in the reader's words", pairOk, JSON.stringify({ p2: { ...p2, card: undefined }, left: pSaid.left }));
    await picture("spatial-four-pair");
    await seenRow({ check, evaluate, where: "the whole picture of a pair", plant: false });

    // Two arms and a volume one alone can take (LEVELS, level-pair: bodies-in-medium's swimming, its level on a grid, beside
    // field-rule's level, given by a rule; section 18.21): the volume chosen, the first arm draws it and the second its
    // slice, the viewer's default for a way its field cannot take, said at its field's line in the reader's words. Planted:
    // the arms given the choice as it is (as before this round): the second draws none of the field.
    const levelPair = async () => {
      await open(`package=${LEVELS}&opening=viewer`);
      await evaluate(`(${LENS}.setArms(["swimming", "level"]), true)`);
      await until(`${LENS}.built && ${LENS}.arms.length === 2 && ${LENS}.arms[1].run.id === "level"`, 30000);
      await evaluate(`(${LENS}.setField("level;drawn=volume"), true)`);
      await atRest();
    };
    const twoArms = () =>
      evaluate(`(() => {
        const lens = ${LENS}, root = ${ROOT_}, [a, b] = lens.arms, da = lens.fields.of(a)?.drawn?.() ?? null, db = lens.fields.of(b)?.drawn?.() ?? null;
        return { chosen: [...lens.fields.drawn], first: { volume: da?.volume ?? null, slice: Boolean(da?.slice) }, second: { slice: Boolean(db?.slice), volume: db?.volume ?? null }, lines: [...root.querySelectorAll(".sp-field-fallback")].map((line) => line.textContent), label: b.label };
      })()`);
    await levelPair();
    const pairState = await twoArms(), pairSays = await evaluate(`(() => { const lens = ${LENS}; return lens.fields.fallbackOf(lens.arms[1]); })()`);
    const levelsOk = (s) => same(s.chosen, ["volume"]) && s.first.volume === true && !s.first.slice && s.second.slice && !s.second.volume;
    check("four: two arms and a volume chosen that one alone can take: the first draws the volume, the second its slice (the viewer's default for a way its field cannot take), and its field's line says so in the reader's words", levelsOk(pairState) && Boolean(pairSays) && same(pairState.lines, [`In “${pairState.label}”, t${pairSays.slice(1)}.`]), JSON.stringify({ pairState, pairSays }));
    await picture("spatial-four-level-pair");
    await evaluate(`(() => { const fields = ${LENS}.fields; fields.drawnIn = () => new Set(fields.drawn); fields.prepare(); ${LENS}.show(true); return true; })()`);
    const pairPlanted = await twoArms();
    await levelPair();
    const pairAgain = await twoArms();
    check("four: a planted fault is caught: an arm whose field cannot take the way chosen draws none of it (no default in its place)", !levelsOk(pairPlanted) && levelsOk(pairAgain), JSON.stringify({ failedWithTheFault: !levelsOk(pairPlanted), heldAgain: levelsOk(pairAgain), planted: pairPlanted }));

    // A dropped document: none of its four applied (its field, what moved, the trails, a card).
    await open(`package=${DROPPED}`);
    const noFour = async () => {
      const g = await four();
      return g.field === null && g.exchange === null && g.trails === null && g.selected === null;
    };
    check("four: a dropped document's four are not applied: no field, no exchange, no trails, no card", await noFour(), JSON.stringify(await four()));
    await caught("a dropped document's four applied", noFour, `(() => { const lens = ${LENS}, o = lens.pkg.presentation.document.opening, entry = o.fields[0], run = lens.arms[0].run.id; lens.setField(entry.field_id + ";drawn=" + entry.drawn.join("+")); lens.setExchange(o.exchange.track_id); lens.setTrails("last@" + o.trails_of); ${VIEWER}.select("spatial:" + run + ":" + o.select); return true; })()`, `(() => { const lens = ${LENS}; lens.setField(null); lens.setExchange(null); lens.setTrails(null); ${VIEWER}.select(null); return true; })()`);

    // Applied once: the visitor lets go of all four; a seek, the run shown anew, and a second arm opened bring none back.
    const twice = async (planted) => {
      await open(`package=${MEDIUM}`);
      await readied();
      await evaluate(`(() => { const lens = ${LENS}; lens.setField(null); lens.setExchange(null); lens.setTrails(null); ${VIEWER}.select(null); return true; })()`);
      await atRest();
      const none = (g) => g.field === null && g.exchange === null && g.trails === null && g.selected === null;
      const seen = [];
      await evaluate(`(${LENS}.seek(0.5), true)`);
      await atRest();
      seen.push(none(await four()));
      if (planted) await evaluate(`(${LENS}.hints.spent = false, true)`);
      await evaluate(`(${LENS}.setArms(${LENS}.arms.map((arm) => arm.run.id)), true)`);
      await until(`${LENS}.built`, 30000);
      await atRest();
      seen.push(none(await four()));
      await evaluate(`(${LENS}.setArms([${LENS}.arms[0].run.id, ${LENS}.arms[0].run.id]), true)`);
      await until(`${LENS}.built && ${LENS}.arms.length === 2`, 30000);
      await readied();
      seen.push(none(await four()));
      return { ok: seen.every(Boolean), seen };
    };
    const once = await twice(false);
    check("four: applied once: the four let go by the visitor stay let go through a seek, the run shown anew and a second arm opened", once.ok, JSON.stringify(once));
    const onceFault = await twice(true), onceAgain = await twice(false);
    check("four: a planted fault is caught: the four applied twice (the hint's once spent anew as the arms change)", !onceFault.ok && onceAgain.ok, JSON.stringify({ failedWithTheFault: !onceFault.ok, heldAgain: onceAgain.ok, seen: onceFault.seen }));

    // On a phone's window in the dark look: the card's head with the four, and the field's lines of what fell back.
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    const standing = (selector) =>
      evaluate(`(() => { const root = ${ROOT_}, toggle = root.querySelector(".view-toggle"); if (toggle && toggle.getAttribute("aria-expanded") !== "true") toggle.click(); return [...root.querySelectorAll(${JSON.stringify(selector)})].map((found) => { const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(), top = root.elementFromPoint(box.left + box.width / 2, box.top + Math.min(box.height / 2, 8)); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight && Boolean(top) && found.contains(top); }); })()`);
    await open(`package=${MEDIUM}`);
    await readied();
    const phoneHead = await standing(".sp-hint-head"), dark = await evaluate(`matchMedia("(prefers-color-scheme: dark)").matches`);
    await picture("spatial-four-phone-dark");
    await open(`package=${RULE}`);
    const phoneLines = await standing(".sp-hint-field");
    await picture("spatial-four-phone-dark-rule");
    await levelPair();
    const phoneFallback = await standing(".sp-field-fallback");
    await picture("spatial-four-phone-dark-level-pair");
    const all = (list) => list.length > 0 && list.every(Boolean);
    check("four: on a phone's window in the dark look, the card's head with the four, the lines of a field's ways that fell back, and an arm's line of the default it draws, each stand in the window with nothing over them", dark && all(phoneHead) && all(phoneLines) && all(phoneFallback), JSON.stringify({ dark, phoneHead, phoneLines, phoneFallback }));
    await page("Emulation.setEmulatedMedia", { features: [] });
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  }

  // ---- 8. The whole picture by itself (point 5): medium-taxon with no word, as far as the hints reach, drawn by its
  // models; then the whole picture's address, which adds what the four open additions would: the volume, the marks of
  // what moved, every body's trail, and a body's card.
  // The rows at 32 bodies, or the one at 256 alone where the check's part of the rows at 256 bodies asks (`t.sizes`).
  if (runs("whole") && sizes.includes(32)) {
    await open(`package=${TAXON}`);
    const doc = await documentOf(), opening = doc.opening, s = await state();
    const drawn = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0]; return { model: lens.bodies.id, bodies: arm.scene.body?.model.bodies ?? 0, scale: lens.scale, whole: lens.whole, volume: lens.fields.of(arm)?.drawn?.()?.volume ?? null }; })()`);
    const held = await cameraHeld(opening.camera_preset_id);
    const hinted = await hintOf();
    check("whole: medium-taxon opens by itself, with no word in the address: its run and time, the camera above the medium, its first body kept in the middle at the model's scale, coloured by the level it met, the level shown, its charts, every body drawn by its model", s.time === opening.time_s && s.follow === opening.centre_on && s.colour === opening.colour_by.track_id && s.field === hinted.opening.fields[0] && s.preset === opening.camera_preset_id && held.ok && Boolean(drawn.model) && drawn.bodies > 0 && drawn.scale > drawn.whole, JSON.stringify({ s, drawn, held }));
    await picture("spatial-hints-whole-by-itself");
    // Nothing is left for the address to add (section 18.19): the hint alone draws the level seen through, the marks of
    // what moved, every body's trail and a body's card. (Before, the address had to add those four.)
    await readied();
    const alone = await four();
    const nothingLeft = alone.field === hinted.opening.fields_drawn[0].field_id && alone.arms[0].volume === true && alone.exchange === hinted.opening.exchange.track_id && alone.arms[0].marks > 0 && alone.trails !== null && alone.arms[0].trails > 0 && alone.selected === `spatial:${hinted.opening.run_id}:${hinted.opening.select.entity_id}` && alone.card.includes("How it is modelled");
    check("whole: nothing is left for the address to add: with no word in it, the hint alone draws the level seen through, the marks of what moved, every body's trail and a body's card (by its model), beside the run, the time, the camera, the centre and the colour", nothingLeft, JSON.stringify({ ...alone, card: alone.card.slice(0, 80) }));
    await picture("spatial-hints-whole-by-itself-four");
  }
  if (runs("whole")) {
    // The same picture by the hint alone and by the address that spells its four out (the same field drawn the same ways,
    // the same marks, the same trails, the same card), at 32 bodies and at 256 where the check serves them.
    const picturesOf = (g) => ({ field: g.field, drawn: g.drawn, exchange: g.exchange, whose: g.whose, stretch: g.stretch, length: g.length, trails: g.trails, trailsOf: g.trailsOf, selected: g.selected, arms: g.arms.map((arm) => ({ volume: arm.volume, marks: arm.marks, sum: arm.sum, trails: arm.trails })) });
    for (const [name, n] of [[TAXON, 32], [MANY, 256]].filter(([, n]) => sizes.includes(n))) {
      if (!name) {
        check(`whole: skipped: at ${n} bodies, the check serves no package of ${n} bodies (it is given one by CELLS_MEDIUM_256)`, true);
        continue;
      }
      await open(`package=${name}`);
      await readied();
      const own = await hintOf(), byHint = await four(), entryOf = own.opening.fields_drawn[0];
      const spelled = `package=${name}&field=${entryOf.field_id}${entryOf.drawn ? `%3Bdrawn%3D${entryOf.drawn.join("%2B")}` : ""}&exchange=${own.opening.exchange.track_id}${own.opening.exchange.entity_id ? `%3Bwhose%3D${own.opening.exchange.entity_id}` : ""}&trails=last%40${own.opening.trails_of.entity_id}&select=spatial%3A${own.opening.run_id}%3A${own.opening.select.entity_id}`;
      await open(spelled);
      await readied();
      const byAddress = await four(), spelledSaid = await section();
      const alike = same(picturesOf(byHint), picturesOf(byAddress)) && byHint.arms[0].marks > 0 && byHint.arms[0].sum !== 0 && byHint.arms[0].trails > 0 && byHint.selected !== null && /The address chose the field, what moved, the trails and the part chosen itself/.test(spelledSaid.kept ?? "");
      check(`whole: at ${n} bodies, the picture the hint alone opens is the one the address that spells out its four opens: the same field drawn the same ways, the same marks (their count and sum in each arm), the same trails, the same card`, alike, JSON.stringify({ byHint: picturesOf(byHint), byAddress: picturesOf(byAddress), kept: spelledSaid.kept }));
    }
  }

  // ---- 10. The address says the view (VIEWER_AND_PACKAGER.md, section 18.26): `charts=none` and `centre`, read and written,
  // and the link to the view as it stands opened cold.
  if (runs("link")) {
    // A fault of the page's own planted before its scripts run: a word of its address it does not read (its reading of the
    // query passes the word by), so that the view is made as if the address had not said it.
    const ignoring = async (word, reading) => {
      await page("Page.enable"); // a script is given to new documents only while the protocol's Page domain is on
      const { identifier } = await page("Page.addScriptToEvaluateOnNewDocument", { source: `(() => { const get = URLSearchParams.prototype.get; URLSearchParams.prototype.get = function (name) { return name === ${JSON.stringify(word)} ? null : get.call(this, name); }; })()` });
      try {
        return await reading();
      } finally {
        await page("Page.removeScriptToEvaluateOnNewDocument", { identifier });
        await page("Page.disable");
      }
    };
    const search = () => evaluate("location.search");
    const choose = (label, value) => evaluate(`(() => { const select = ${ROOT_}.querySelector('.sp-choices select[aria-label=${JSON.stringify(label)}]'); if (!select) return null; select.value = ${JSON.stringify(value)}; select.dispatchEvent(new Event("change")); return select.value; })()`);
    const benchDoor = async () => {
      await evaluate(`${ROOT_}.querySelector(".sp-bench-open").click()`);
      await atRest();
    };

    // The charts closed by the address, over a hint that asks for charts; planted: the word not read.
    const closedRead = async () => {
      await open(`package=${MEDIUM}&charts=none`);
      const s = await state(), said = await section(), doc = await documentOf();
      return { ok: !s.bench && s.charts.length === 0 && doc.charts.length > 0 && s.field === doc.opening.fields[0]?.field_id && s.follow === doc.opening.centre_on && /^The address chose the charts itself: the package's is not applied\.$/.test(said.kept ?? ""), s, kept: said.kept };
    };
    const closed = await closedRead();
    check("link: an address with charts=none opens with the charts closed although the package's hint asks for two, the rest of the hint applied, and the card says the address chose the charts itself", closed.ok, JSON.stringify(closed));
    const closedIgnored = (await ignoring("charts", closedRead)).ok, closedAgain = (await closedRead()).ok;
    check("link: a planted fault is caught: charts=none not read (the hint's charts opened over it)", !closedIgnored && closedAgain, JSON.stringify({ failedWithTheFault: !closedIgnored, heldAgain: closedAgain }));
    // The bench closed by the visitor over the hint's charts says so in the address; opened again, its charts are written.
    await open(`package=${MEDIUM}`);
    await benchDoor();
    const shut = new URLSearchParams(await search()).get("charts");
    await benchDoor();
    const reopened = new URLSearchParams(await search()).get("charts");
    check("link: the bench closed by the visitor over the hint's charts writes charts=none, and opened again writes its charts", shut === "none" && /^line\(/.test(reopened ?? ""), JSON.stringify({ shut, reopened }));

    // The part kept in the middle by the address, over the hint's: the picture centred on it, the card's choice showing it,
    // and said; planted: the word not read. One no run shown declares: said under the choices, and not applied.
    const centred = async (id) => {
      await open(`package=${MEDIUM}&centre=${id}`);
      const s = await state(), said = await section();
      const place = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], entity = arm.run.entities.get(${JSON.stringify(id)}), at = lens.timeOf(arm), frame = entity?.frame_id ? arm.run.frame(entity.frame_id, at, lens.player.side) : null; return { origin: lens.originOf(arm, at, lens.player.side), frame: frame?.available ? frame.position : null, chosen: ${ROOT_}.querySelector('.sp-choices select[aria-label="Keep in the middle"]')?.value ?? null }; })()`);
      return { ok: s.follow === id && same(place.origin, place.frame) && place.chosen === id && /the part kept in the middle/.test(said.kept ?? ""), s, place, kept: said.kept };
    };
    const centre = await centred("body-3");
    check("link: an address with centre=body-3 opens with that part kept in the middle, over the hint's body-0: the picture's middle at its recorded place, the card's choice showing it, and the card saying the address chose it", centre.ok, JSON.stringify(centre));
    const centreIgnored = (await ignoring("centre", () => centred("body-3"))).ok, centreAgain = (await centred("body-3")).ok;
    check("link: a planted fault is caught: centre not read (the hint's part kept in the middle over it)", !centreIgnored && centreAgain, JSON.stringify({ failedWithTheFault: !centreIgnored, heldAgain: centreAgain }));
    await open(`package=${MEDIUM}&centre=no-such-body`);
    const strange = await evaluate(`(() => { const root = ${ROOT_}, line = root.querySelector(".sp-address-refused"), group = root.querySelector("[data-choices]"); return { follow: ${LENS}.follow, words: line?.textContent ?? null, inside: Boolean(line && group.contains(line)), below: Boolean(line) && line.getBoundingClientRect().top >= group.getBoundingClientRect().bottom }; })()`);
    check("link: an address with a centre no run shown declares is said in words under the choices, never among them, and not applied (nor the hint's in its place)", strange.follow === null && /“no-such-body” in the middle, which no run shown declares: it is not applied\.$/.test(strange.words ?? "") && !strange.inside && strange.below, JSON.stringify(strange));
    // Written where the visitor chooses one; the run's own origin written `origin`, where the hint would keep one.
    await open(`package=${MEDIUM}`);
    await choose("Keep in the middle", "body-5");
    await atRest();
    const kept5 = new URLSearchParams(await search()).get("centre");
    await choose("Keep in the middle", "");
    await atRest();
    const origin = new URLSearchParams(await search()).get("centre");
    check("link: a part chosen on the card under “Keep in the middle” is written as centre=<its id>, and the run's own origin as centre=origin where the hint keeps a part there", kept5 === "body-5" && origin === "origin", JSON.stringify({ kept5, origin }));

    // The link to the view as it stands, opened cold: the same runs, time, camera (where it stands, what it looks at, its
    // up, each to the number), part kept in the middle, colour, field, what moved, trails, part chosen and bench; and the
    // picture itself: where two known points of the scene land on the screen (to a thousandth of a pixel), so that a
    // picture drawn into the room the cards leave (a preset's: VIEWER_AND_PACKAGER.md, section 18.28) is held as drawn, not
    // by the rig's numbers alone.
    const view = () =>
      evaluate(`(() => { const lens = ${LENS}, stage = ${VIEWER}.stage, c = stage.camera, r = stage.rig, V3 = c.position.constructor, o = lens.arms[0]?.offset ?? 0; c.updateMatrixWorld(); const screen = [new V3(o, 0, 0), new V3(o + 1, 0.5, 0.25)].map((p) => { const s = stage.project(p, new V3()); return [Math.round(s.x * 1000) / 1000, Math.round(s.y * 1000) / 1000]; }); return { arms: lens.arms.map((arm) => arm.run.id), comparison: lens.comparing.id, space: lens.comparing.space, lineup: lens.lining.choice?.id ?? null, time: lens.player.time, side: lens.player.side, playing: lens.player.playing, follow: lens.follow, scale: lens.scale, body: lens.bodies.id, colour: lens.colourChoice, field: lens.fields.address(), exchange: lens.exchanges.address(), trails: lens.trails.address(), path: lens.paths.address(), selected: ${VIEWER}.state.selected, bench: lens.workbench.open, charts: lens.workbench.open ? lens.workbench.address() : null, camera: { position: [c.position.x, c.position.y, c.position.z], target: [r.target.x, r.target.y, r.target.z], up: [c.up.x, c.up.y, c.up.z] }, drawn: stage.drawn, screen }; })()`);
    const copied = async () => {
      await evaluate(`${ROOT_}.querySelector(".sp-link-copy").click()`);
      await until(`Boolean(${ROOT_}.querySelector(".sp-link-href")?.textContent)`, 10000);
      await atRest();
      return evaluate(`${ROOT_}.querySelector(".sp-link-href").textContent`);
    };
    const openCold = async (href) => {
      await page("Page.navigate", { url: href });
      await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
      await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
      await atRest();
      return view();
    };
    const noCamera = (href) => {
      const url = new URL(href);
      for (const key of ["azimuth", "polar", "distance", "target", "up"]) url.searchParams.delete(key);
      return url.href;
    };
    // bodies-in-medium: everything its hint set let go or changed: no field, no colour, nothing moved, no trails, no part
    // chosen, the bench closed, another part kept in the middle, the time moved, the camera turned and moved aside.
    await open(`package=${MEDIUM}`);
    await choose("Field", "");
    await atRest();
    await choose("Colour by", "");
    await choose("What moved", "");
    await choose("Trails", "");
    await atRest();
    await evaluate(`(${VIEWER}.select(null), true)`);
    await choose("Keep in the middle", "body-2");
    await benchDoor();
    await evaluate(`(() => { const lens = ${LENS}, rig = ${VIEWER}.stage.rig; lens.player.pause(); lens.seek(0.75, "at"); rig.setView({ target: rig.target.clone().set(0.4, -0.25, 0.125), azimuth: 0.9, polar: 0.7, distance: rig.distance * 0.8 }); return true; })()`);
    await atRest();
    // Where the control stands, at 1440 by 813 with the column at its head: in the card's head, above the choices
    // (VIEWER_AND_PACKAGER.md, section 18.27; said in the row's detail).
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: 813, deviceScaleFactor: 1, mobile: false });
    await atRest();
    const control = await evaluate(`(() => { const root = ${ROOT_}, box = root.querySelector(".sp-link-copy").getBoundingClientRect(), group = root.querySelector("[data-choices]").getBoundingClientRect(), held = [...root.querySelector("cells-legend").querySelectorAll("*")].filter((el) => getComputedStyle(el).position === "sticky" && el.checkVisibility()).map((el) => Math.round(el.getBoundingClientRect().top)); return { top: Math.round(box.top), bottom: Math.round(box.bottom), choicesStart: Math.round(group.top), choicesEnd: Math.round(group.bottom), foot: held.length ? Math.min(...held) : null }; })()`);
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
    await atRest();
    const letGo = await view(), letGoHref = await copied(), letGoLink = new URL(letGoHref).searchParams;
    const letGoCold = await openCold(letGoHref);
    check("link: on bodies-in-medium with everything its hint set let go or changed, the link copied from the card (the viewer's own opening, every choice stated) opens cold on the same view: the same run, time, part kept in the middle, no field, colour, what moved, trails, part chosen or chart, and the camera where it stood, what it looked at and its up, each to the number", same(letGoCold, letGo) && letGoLink.get("opening") === "viewer" && !letGoLink.has("field") && !letGoLink.has("charts") && letGoLink.get("centre") === "body-2" && control.bottom <= control.choicesStart, JSON.stringify({ control, letGo, letGoCold, link: letGoHref }));
    await picture("spatial-link-let-go");
    const plantedCamera = await openCold(noCamera(letGoHref)), againCamera = await openCold(letGoHref);
    check("link: a planted fault is caught: the link with the camera's words left out (the camera not where it stood)", !same(plantedCamera.camera, letGo.camera) && same(againCamera, letGo), JSON.stringify({ failedWithTheFault: !same(plantedCamera.camera, letGo.camera), heldAgain: same(againCamera, letGo) }));
    // comparisons: another run chosen by hand under "Run", the hint's preset (whose up is the package's, not the page's)
    // looked from again, the hint's charts kept open with a stretch of time.
    await open(`package=${COMPARED}`);
    const doc = await documentOf(), presetId = doc.opening.camera_preset_id;
    const second = await evaluate(`${LENS}.arms[1].run.id`), other = await evaluate(`${LENS}.runs.map((run) => run.id).find((id) => !${LENS}.arms.some((arm) => arm.run.id === id) && id !== ${JSON.stringify(second)})`);
    await choose("Run", other);
    await until(`${LENS}.built && ${LENS}.arms[0].run.id === ${JSON.stringify(other)}`, 30000);
    await atRest();
    await lookFrom(`${other}/${presetId}`);
    await atRest();
    await evaluate(`(${LENS}.workbench.setWindow([0.25, 0.75]), true)`);
    await atRest();
    const byHand = await view(), byHandHref = await copied(), byHandLink = new URL(byHandHref).searchParams;
    const byHandCold = await openCold(byHandHref);
    check("link: on comparisons with a run chosen by hand, its preset's own up held and the hint's charts open over a stretch of time, the link copied opens cold on the same runs (runs=), comparison, time and side, the camera to the number with the preset's up, and the same charts and stretch", same(byHandCold, byHand) && byHandLink.get("runs") === `${other},${second}` && same(byHand.camera.up, doc.camera_presets.find((item) => item.preset_id === presetId).up) && /t\(0\.25,0\.75\)$/.test(byHand.charts ?? ""), JSON.stringify({ byHand, byHandCold, link: byHandHref }));
    // The preset's picture is drawn into the room the cards leave (section 18.28): the link says so (picture=room), and
    // opened cold the two known points land where they did. Planted: the word left out (the picture drawn at its size).
    const noRoom = (href) => {
      const url = new URL(href);
      url.searchParams.delete("picture");
      return url.href;
    };
    const plantedRoom = await openCold(noRoom(byHandHref)), againRoom = await openCold(byHandHref);
    check("link: a planted fault is caught: the link with picture=room left out (the preset's picture opened cold at its size, two known points elsewhere on the screen)", byHandLink.get("picture") === "room" && byHand.drawn < 1 && !same(plantedRoom.screen, byHand.screen) && same(againRoom, byHand), JSON.stringify({ word: byHandLink.get("picture"), failedWithTheFault: !same(plantedRoom.screen, byHand.screen), heldAgain: same(againRoom, byHand), planted: plantedRoom.screen, held: byHand.screen }));
    // The address's up is held until the visitor moves the camera, then turned back to the page's, as at a preset left.
    await drag();
    const upAfter = await evaluate(`[${VIEWER}.stage.camera.up.x, ${VIEWER}.stage.camera.up.y, ${VIEWER}.stage.camera.up.z]`);
    check("link: the up a link gives is held until the visitor moves the camera, and then is the page's again", same(upAfter, [0, 1, 0]), JSON.stringify({ upAfter }));
    // medium-taxon (its bodies drawn by the viewer's model): what its hint set changed rather than let go: the field drawn
    // a second way, the trails over the whole run, what moved of one body's share, a path, and another part chosen with
    // its card open; the hint's preset held.
    await open(`package=${TAXON}`);
    await readied();
    await evaluate(`${ROOT_}.querySelector(".sp-choices input.sp-field-slice")?.click()`);
    await atRest();
    await choose("Trails", "whole");
    await choose("Whose", "body-1");
    await atRest();
    await evaluate(`(${VIEWER}.select("spatial:swimming:body-4"), true)`);
    await atRest();
    await choose("Path", "sofar");
    await readied();
    const changed = await view(), changedHref = await copied();
    const changedCold = await openCold(changedHref);
    await readied();
    const changedAgain = await view();
    check("link: on medium-taxon with what its hint set changed (the field drawn a second way, the trails over the whole run, one body's share of what moved, a path, another part chosen with its card open) and its preset held, the link copied opens cold on the same view: the same body model, field and ways, colour, exchange, trails, path, part chosen, scale and camera to the number", same(changedAgain, changed) && changed.selected === "spatial:swimming:body-4" && /drawn=/.test(changed.field ?? "") && /whose=body-1/.test(changed.exchange ?? "") && changed.body !== null, JSON.stringify({ changed, changedAgain, cold: changedCold, link: changedHref }));
    // A camera moved aside alone (a pan from the opening view: its azimuth, polar angle and distance the fitted ones), on a
    // package with no hint: the link's target stands through a change of the picture's room (the bench opened), which
    // fits the opening view again only where the camera still stands as fitted. Planted: the fit's old test, which looked
    // at the three numbers alone.
    const panned = async (plant = null) => {
      await open(`package=driven-shaft`);
      await evaluate(`(() => { const rig = ${VIEWER}.stage.rig; rig.pan(70, -35); rig.apply(); rig.onChange(); return true; })()`);
      await atRest();
      const before = await view(), href = await copied();
      await openCold(href);
      if (plant) await evaluate(plant);
      await benchDoor();
      const after = await view();
      return { ok: same(after.camera.target, before.camera.target) && same(after.camera.position, before.camera.position) && before.camera.target.some((value) => value !== 0), before: before.camera, after: after.camera };
    };
    const pan = await panned();
    check("link: a link to a camera moved aside alone keeps what it looks at, also once the picture's room changes (the bench opened)", pan.ok, JSON.stringify(pan));
    const panPlanted = await panned(`(() => { const lens = ${LENS}, own = lens.watch; lens.watch = function () { const rig = this.stage.rig; if (this.fitted && this.fitted.room !== this.room() && Math.abs(rig.distance - this.fitted.distance) < 1e-6 && rig.azimuth === 0 && rig.polar === 1.12) this.fit(); return own.call(this); }; return true; })()`), panAgain = await panned();
    check("link: a planted fault is caught: the opening view fitted again over a camera moved aside (the fit's test of the three numbers alone)", !panPlanted.ok && panAgain.ok, JSON.stringify({ failedWithTheFault: !panPlanted.ok, heldAgain: panAgain.ok }));
  }

  // ---- 9. On a phone's window in the dark look: the card's lines of the hints, its press and its presets, each in the window.
  if (runs("phone")) {
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    const fits = () =>
      evaluate(`(() => { const root = ${ROOT_}, seen = (selector) => [...root.querySelectorAll(selector)].map((found) => { const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(), top = root.elementFromPoint(box.left + box.width / 2, box.top + Math.min(box.height / 2, 8)); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight && Boolean(top) && found.contains(top); }); return { head: seen(".sp-hint-head"), says: seen(".sp-hint-says"), left: seen(".sp-hint-left"), own: seen(".sp-hint-own"), presets: seen('select[aria-label="Look from"]'), note: seen(".sp-hint-note"), dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
    const unfold = async () => {
      if ((await evaluate(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded")`)) === "true") return;
      await evaluate(`${ROOT_}.querySelector(".view-toggle")?.click()`);
      await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    };
    await open(`package=${COMPARED}`);
    await unfold();
    const hinted = await fits(), bench = await evaluate(`({ charts: ${LENS}.workbench.charts.length, open: ${LENS}.workbench.open, door: ${ROOT_}.querySelector(".sp-bench-open")?.textContent ?? null, head: ${ROOT_}.querySelector(".sp-hint-head")?.textContent ?? "" })`);
    await picture("spatial-hints-phone-dark");
    await open(`package=${DROPPED}`);
    await unfold();
    const dropped = await fits();
    const all = (list) => list.length > 0 && list.every(Boolean);
    check("hints: on a phone's window in the dark look, the card's lines of the hints, the package's words, what was left, the press and the presets, and a dropped document's note, each stand in the window with nothing over them; the hint's charts wait on the bench, a press away, and the card says so", all(hinted.head) && all(hinted.says) && all(hinted.left) && all(hinted.own) && all(hinted.presets) && all(dropped.note) && hinted.dark && hinted.wide && dropped.wide && bench.charts > 0 && !bench.open && bench.door === `Open the charts (${bench.charts})` && bench.head.includes("a press away on a phone's window"), JSON.stringify({ hinted, dropped, bench }));
    await page("Emulation.setEmulatedMedia", { features: [] });
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  }
}
