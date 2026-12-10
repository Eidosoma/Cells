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
// `t.only`, where given, is a list of the sections to run (SECTIONS), for a run of some rows alone; the check runs all.

export const SECTIONS = Object.freeze(["opens", "camera", "address", "own", "once", "back", "dropped", "whole", "phone"]);

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED, TAXON, DROPPED, UNREAD }. */
export async function hintsRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM, COMPARED, TAXON, DROPPED = "medium-dropped", UNREAD = "medium-unread" } = t;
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
      return box ? { status: box.dataset.status, declined: box.dataset.declined, head: text(".sp-hint-head")[0] ?? null, says: text(".sp-hint-says q")[0] ?? null, kept: text(".sp-hint-kept")[0] ?? null, left: text(".sp-hint-left"), listed: text(".sp-hint-listed"), note: text(".sp-hint-note")[0] ?? null, problems: text(".sp-hint-problems li"), own: Boolean(box.querySelector(".sp-hint-own")), presets: [...box.querySelectorAll(".sp-hint-preset")].map((button) => [button.dataset.preset, button.textContent, button.getAttribute("aria-pressed")]), camera: text(".sp-hint-camera")[0] ?? null } : null;
    })()`);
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

  // ---- 1. A hinted package opens as its hint asks, and says so: the runs or the comparison, the time and its side, the
  // camera, the part kept in the middle, the colour, the field and the charts in their order on the workbench.
  if (runs("opens")) {
    for (const name of [MEDIUM, COMPARED]) {
      await open(`package=${name}`);
      const doc = await documentOf(), opening = doc.opening, s = await state(), said = await section();
      const hint = await evaluate(`JSON.parse(JSON.stringify(${LENS}.hints.found))`);
      const ok = same(s.arms, hint.opening.arms.map((arm) => arm.run_id).filter(Boolean)) && s.comparison === (opening.comparison_id ?? null) && s.time === opening.time_s && s.side === (opening.side ?? "at") && !s.playing && s.follow === opening.centre_on && s.colour === opening.colour_by.track_id && s.field === ((opening.fields ?? [])[0] ?? null) && same(s.charts, doc.charts.map((chart) => chart.chart_id)) && s.scales.every((scale) => scale === null) && s.window === null && s.bench && s.preset === opening.camera_preset_id;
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
    await evaluate(`${ROOT_}.querySelector('.sp-hint-preset[data-preset="${arms[1][0]}/${presetId}"]').click()`);
    await atRest();
    const again = await section(), there = await evaluate(`(() => { const lens = ${LENS}; return { arm: lens.hints.camera.chosen?.arm.run.id ?? null, up: [lens.stage.camera.up.x, lens.stage.camera.up.y, lens.stage.camera.up.z] }; })()`);
    check("hints: a preset pressed on the card is looked from again, in the run it is offered for, and the card marks it pressed", there.arm === arms[1][0] && same(there.up, preset.up) && again.presets.find(([id]) => id === `${arms[1][0]}/${presetId}`)?.[2] === "true", JSON.stringify({ there, presets: again.presets }));
    await picture("spatial-hints-preset-pressed");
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

  // ---- 8. The whole picture by itself (point 5): medium-taxon with no word, as far as the hints reach, drawn by its
  // models; then the whole picture's address, which adds what the four open additions would: the volume, the marks of
  // what moved, every body's trail, and a body's card.
  if (runs("whole")) {
    await open(`package=${TAXON}`);
    const doc = await documentOf(), opening = doc.opening, s = await state();
    const drawn = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0]; return { model: lens.bodies.id, bodies: arm.scene.body?.model.bodies ?? 0, scale: lens.scale, whole: lens.whole, volume: lens.fields.of(arm)?.drawn?.()?.volume ?? null }; })()`);
    const held = await cameraHeld(opening.camera_preset_id);
    check("whole: medium-taxon opens by itself, with no word in the address: its run and time, the camera above the medium, its first body kept in the middle at the model's scale, coloured by the level it met, the level shown, its charts, every body drawn by its model", s.time === opening.time_s && s.follow === opening.centre_on && s.colour === opening.colour_by.track_id && s.field === opening.fields[0] && s.preset === opening.camera_preset_id && held.ok && Boolean(drawn.model) && drawn.bodies > 0 && drawn.scale > drawn.whole, JSON.stringify({ s, drawn, held }));
    await picture("spatial-hints-whole-by-itself");
    const WHOLE = `package=${TAXON}&field=level%3Bdrawn%3Dvolume&exchange=uptake%3Blast%3D0.25&trails=last%40body-0&select=spatial%3Aswimming%3Abody-0`;
    await open(WHOLE);
    await until(`Boolean(${LENS}.trails.held.get(${LENS}.arms[0].run)?.trails) && ${LENS}.exchanges.guests.get(${LENS}.arms[0].run)?.state.status === "drawn"`, 30000).catch(() => {});
    await atRest();
    const w = await state(), more = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], guest = lens.exchanges.guests.get(arm.run), trails = lens.trails.held.get(arm.run)?.trails; return { model: lens.bodies.id, volume: lens.fields.of(arm)?.drawn?.()?.volume ?? null, marks: guest?.cells?.cells.length ?? 0, trails: trails ? trails.bodies.length : 0, selected: ${VIEWER}.state.selected, card: ${ROOT_}.querySelector("cells-panel")?.textContent.includes("How it is modelled") ?? false }; })()`);
    const wHeld = await cameraHeld(opening.camera_preset_id), said = await section();
    check("whole: the whole picture's address adds only what the hints cannot name yet (the volume, the marks, the trails, the card): the hint gives the run, the time, the camera, the centre and the colour, and the card says the address chose the field", w.time === opening.time_s && w.follow === opening.centre_on && w.colour === opening.colour_by.track_id && w.field === "level" && more.volume === true && more.marks > 0 && more.trails > 0 && more.selected === "spatial:swimming:body-0" && more.card && Boolean(more.model) && wHeld.ok && /The address chose the field itself/.test(said.kept ?? ""), JSON.stringify({ w, more, wHeld, kept: said.kept }));
    await picture("spatial-hints-whole-address");
  }

  // ---- 9. On a phone's window in the dark look: the card's lines of the hints, its press and its presets, each in the window.
  if (runs("phone")) {
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    const fits = () =>
      evaluate(`(() => { const root = ${ROOT_}, seen = (selector) => [...root.querySelectorAll(selector)].map((found) => { found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(), top = root.elementFromPoint(box.left + box.width / 2, box.top + Math.min(box.height / 2, 8)); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight && Boolean(top) && found.contains(top); }); return { head: seen(".sp-hint-head"), says: seen(".sp-hint-says"), left: seen(".sp-hint-left"), own: seen(".sp-hint-own"), presets: seen(".sp-hint-preset"), note: seen(".sp-hint-note"), dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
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
