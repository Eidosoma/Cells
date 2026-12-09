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
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`a large sheet: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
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
}
