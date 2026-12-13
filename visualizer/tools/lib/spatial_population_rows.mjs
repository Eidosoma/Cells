// The browser check's rows of a population drawn (tools/check_spatial.mjs, which runs them on the card with the packages
// it serves; docs/spatial_replay_v2/POPULATIONS.md, "How the view would draw it" and "What the view must never draw";
// VIEWER_AND_PACKAGER.md, section 13): the fixture `populations`, the same at 2,000 bodies (its maker's --members), the
// variants made from it (tools/lib/spatial_population_packages.mjs) and the check's own package of bodies in a medium in
// two runs (tools/lib/spatial_test_packages.py, bodies-in-medium). Each number a row holds the picture to is written by
// hand from the fixture's rule (make_replay_fixtures.py, populations: body n at (2n - 16 + 16t, 2 (n mod 5), 0) nm, each
// daughter of body 6 from (4, 2, 0) at 0.5 s moving 8 nm a second along +y or -y; a size of 1 + (n mod 4) + t nm), or is
// the reader's own. Every "never draw" row has a fault planted in the page, which it must catch, and then hold again
// with the fault taken away.
//
// Its own module, beside the check, so that the rows are read in one place: the check gives it its page, its waits and
// its `check`, and they run in its order, under its one browser.

/** The packages the rows need, by the names the check serves them under. */
export const POPULATION_PACKAGE = "populations";
export const POPULATION_MANY = "populations-2000";
export const POPULATION_MEDIUM = "bodies-in-medium";

/** By hand, the fixture's rule: where body n is at t, which way it heads, and its size. */
export const placeOf = (n, t) => (n === 13 || n === 15 ? [4, 2 + (n === 13 ? 8 : -8) * (t - 0.5), 0] : [2 * n - 16 + 16 * t, 2 * (n % 5), 0]);
const headingOf = (n) => (n === 13 ? [0, 1, 0] : n === 15 ? [0, -1, 0] : [1, 0, 0]);
const sizeOf = (n, t) => 1 + (n % 4) + t;

/**
 * Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER,
 * WIDTH, HEIGHT }.
 */
export async function populationRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT } = t;
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const near = (a, b, most = 1e-4) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((value, n) => Math.abs(value - b[n]) <= most);
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  const seek = async (time, side = "at") => {
    await evaluate(`(${LENS}.seek(${time}, ${JSON.stringify(side)}), true)`);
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
    check(`populations: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  const chooseOn = async (label, value) => {
    await evaluate(`(() => { const select = ${ROOT_}.querySelector(${JSON.stringify(`select[aria-label=${JSON.stringify(label)}]`)}); select.value = ${JSON.stringify(value)}; select.dispatchEvent(new Event("change")); })()`);
    await atRest();
  };
  const pressOn = async (selector) => {
    await evaluate(`${ROOT_}.querySelector(${JSON.stringify(selector)}).click()`);
    await atRest();
  };
  const textOf = (selector) => evaluate(`[...${ROOT_}.querySelectorAll(${JSON.stringify(selector)})].map((item) => item.textContent)`);
  await page("DOM.enable"); // the boxes of the page's elements (inWindow)
  /**
   * What an arm's population's shape draws at the time shown: each member in its buffers, by its number, its place and
   * heading back in the world (the picture's place over the picture's scale, about the arm's origin), its value as
   * written, and whether it is a form or a flat mark; the meshes the drawing has and the stage's draw calls.
   */
  const drawnOf = (k = 0, shape = null) =>
    evaluate(`(() => {
      const lens = ${LENS}, arm = lens.arms[${k}], scene = arm.scene, drawing = scene.crowds.find((item) => ${shape === null} || item.shape.representation_id === ${JSON.stringify(shape)});
      const origin = lens.originOf(arm, lens.timeOf(arm), lens.player.side), s = scene.scale, out = [];
      const stride = drawing.sets[0].array.length / drawing.most; drawing.sets.forEach((set, which) => { for (let m = 0; m < set.count; m += 1) { const a = set.array.subarray(stride * m, stride * m + stride); out.push({ n: set.numbers[m], at: [a[0] / s + origin[0], a[1] / s + origin[1], a[2] / s + origin[2]], head: [a[3], a[4], a[5]], value: a[6], mark: which === 1 }); } });
      out.sort((a, b) => a.n - b.n);
      const meshes = drawing.group.children.filter((child) => child.isMesh);
      return { members: out, meshes: meshes.length, visible: meshes.filter((mesh) => mesh.visible).length, size: drawing.uniforms.uSpSize.value, scale: s, mode: drawing.uniforms.uSpMode.value, stride: drawing.sets[0].array.length / drawing.most };
    })()`);
  /** The place of a member in the picture's pixels, where its population's shape draws it (its buffer's place). */
  const screenOf = (number, k = 0) =>
    evaluate(`(() => {
      const v = ${VIEWER}, lens = v.current, scene = lens.arms[${k}].scene, drawing = scene.crowds[0];
      for (const [which, set] of drawing.sets.entries()) for (let m = 0; m < set.count; m += 1) if (set.numbers[m] === ${number}) {
        lens.stage.scene.updateMatrixWorld(true);
        const stride = drawing.sets[0].array.length / drawing.most, at = new (lens.root.position.constructor)(set.array[stride * m], set.array[stride * m + 1], set.array[stride * m + 2]).applyMatrix4((which ? drawing.markMesh : drawing.mesh).matrixWorld);
        v.stage.project(at, at);
        return { x: at.x, y: at.y };
      }
      return null;
    })()`);
  /** A member's place in the buffers, in the drawing's own coordinates (the picture's, about the arm's origin). */
  const localOf = (number) => evaluate(`(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; for (const set of drawing.sets) for (let m = 0; m < set.count; m += 1) if (set.numbers[m] === ${number}) return Array.from(set.array.subarray(11 * m, 11 * m + 3)); return null; })()`);
  /**
   * The pixel of the picture where a point of the first arm's population drawing (its own coordinates) is drawn, read
   * after a frame drawn: [r, g, b]; `hide`: with the drawing hidden, what stands there without it.
   */
  const pixelAt = (point, hide = false) =>
    evaluate(`(() => {
      const lens = ${LENS}, stage = lens.stage, drawing = lens.arms[0].scene.crowds[0], shown = drawing.group.visible;
      if (${hide}) drawing.group.visible = false;
      stage.scene.updateMatrixWorld(true);
      const p = new (lens.root.position.constructor)(${point[0]}, ${point[1]}, ${point[2]}).applyMatrix4(drawing.group.matrixWorld).project(stage.camera);
      const gl = stage.renderer.getContext(), x = Math.round(((p.x + 1) / 2) * gl.drawingBufferWidth), y = Math.round(((p.y + 1) / 2) * gl.drawingBufferHeight), out = new Uint8Array(4);
      stage.draw();
      stage.renderer.setRenderTarget(null);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out);
      drawing.group.visible = shown;
      stage.invalidate?.();
      return [out[0], out[1], out[2]];
    })()`);
  const pressAt = async (at) => {
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
  };
  const facts = () => evaluate(`(() => { const panel = ${LENS}.describe(${VIEWER}.state.selected); return panel ? Object.fromEntries(panel.facts) : null; })()`);
  /**
   * Whether an element stands whole in the window, by the box the browser's own protocol gives it (DOM.getBoxModel):
   * the first that `selector` matches in the page's shadow root, or, given `words`, the first of them whose text holds them.
   */
  const inWindow = async (selector, words = null) => {
    const found = await page("Runtime.evaluate", { expression: `(() => { const found = [...${ROOT_}.querySelectorAll(${JSON.stringify(selector)})].find((item) => ${words === null} || item.textContent.includes(${JSON.stringify(words ?? "")})); const fold = found?.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found?.scrollIntoView({ block: "nearest" }); return found; })()` });
    if (!found.result?.objectId) return false;
    const box = await page("DOM.getBoxModel", { objectId: found.result.objectId }).catch(() => null);
    const size = await evaluate("({ width: innerWidth, height: innerHeight })");
    const quad = box?.model?.border ?? [];
    const xs = [quad[0], quad[2], quad[4], quad[6]], ys = [quad[1], quad[3], quad[5], quad[7]];
    return quad.length === 8 && Math.min(...xs) >= -0.5 && Math.max(...xs) <= size.width + 0.5 && Math.min(...ys) >= -0.5 && Math.max(...ys) <= size.height + 0.5 && Math.max(...xs) > Math.min(...xs);
  };

  // ---- 1. One draw for each shape, however many bodies: the fixture at 0.75 s, each body given where its rule puts it.
  await open(`package=${POPULATION_PACKAGE}&time=0.75`);
  // Given at 0.75 s, by hand: p1 lists 0, 2, 4, 8, 10, 13, 15, 17; body 2 is retired at 0.75 s; bodies 4 and 13 are each
  // followed by a shape of their own, and are not drawn again by the population's.
  const wanted = [0, 8, 10, 15, 17];
  const placedRight = (drawn, time) => same(drawn.members.map((item) => item.n), wanted) && drawn.members.every((item) => near(item.at, placeOf(item.n, time), 1e-4) && near(item.head, headingOf(item.n), 1e-6));
  const first = await drawnOf();
  const own = await evaluate(`(() => { const scene = ${LENS}.arms[0].scene; return ["body-4-capsule", "body-13-capsule"].map((id) => Boolean(scene.placeOf(id))); })()`);
  check("populations: 1. one draw for each shape however many bodies: the form's triangles once and eleven numbers a body in one buffer (its place, its heading, its value and a turn of its own), each body given drawn where the fixture's rule puts it, heading where it points", first.meshes === 2 && first.visible >= 1 && first.stride === 11 && placedRight(first, 0.75), JSON.stringify(first));
  check("populations: 7. a body followed at a finer step is drawn by its own shape from its own tracks, and never a second time by its population's", own.every(Boolean) && !first.members.some((item) => item.n === 4 || item.n === 13), JSON.stringify({ own, numbers: first.members.map((item) => item.n) }));
  await picture("spatial-population");
  // Never outside its life: body 2 is retired at 0.75 s (its mask is 0 there, as the run says it is not alive).
  const livesHeld = async () => {
    const drawn = await drawnOf();
    return same(drawn.members.map((item) => item.n), wanted);
  };
  await caught(
    "a body drawn outside its life (the reader's answers of who is given replaced by every member of the table)",
    livesHeld,
    `(() => { const run = ${LENS}.arms[0].run; run.keptRows = run.entitiesAt; run.entitiesAt = function (...args) { const found = run.keptRows.apply(this, args); if (found.valid) found.valid.fill(1); return found; }; ${LENS}.show(true); })()`,
    `(() => { const run = ${LENS}.arms[0].run; run.entitiesAt = run.keptRows; ${LENS}.show(true); })()`
  );

  // Read off the picture: body 10 is drawn where its buffer places it (the pixel there changes with the population's
  // drawing hidden), and nothing is drawn 2 nm beside it, where no body is (the pixel there does not change).
  const at10 = await localOf(10), unit = first.scale, beside10 = [at10[0], at10[1] + 2 * unit, at10[2]];
  const onIt = [await pixelAt(at10), await pixelAt(at10, true)], besideIt = [await pixelAt(beside10), await pixelAt(beside10, true)];
  check("populations: 1. read off the picture, a body is drawn where its buffer places it, and nothing 2 nm beside it", !same(onIt[0], onIt[1]) && same(besideIt[0], besideIt[1]), JSON.stringify({ onIt, besideIt }));

  // ---- 3. Only what is recorded: a division, no process. Just before 0.5 s body 6 is drawn and its daughters are not;
  // at 0.5 s its daughters are there from their first sample, where it was (4, 2, 0), and it is not; nothing grows.
  const division = async () => {
    await seek(0.5, "before");
    const before = await drawnOf();
    await seek(0.5);
    const at = await drawnOf();
    await seek(0.4375);
    const earlier = await drawnOf();
    const has = (drawn, n) => drawn.members.some((item) => item.n === n);
    const daughter = at.members.find((item) => item.n === 15);
    return { holds: has(before, 6) && !has(before, 15) && !has(earlier, 15) && !has(at, 6) && Boolean(daughter) && near(daughter.at, [4, 2, 0]) && near(before.members.find((item) => item.n === 6)?.at, [4, 2, 0]) && before.size === at.size && at.size === earlier.size, before, at, earlier };
  };
  const split = await division();
  check("populations: 3. a division is drawn as recorded and never as a process: the parent just before, its daughters from their first sample at its last place, nothing between and nothing growing", split.holds, JSON.stringify(split));
  await caught(
    "a division drawn as a process (the parent kept on past its division, read always on the side before)",
    async () => (await division()).holds,
    `(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; drawing.keptRead = drawing.read; drawing.read = function (scene, time, side) { return drawing.keptRead.call(this, scene, time, "before"); }; })()`,
    `(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; drawing.read = drawing.keptRead; ${LENS}.show(true); })()`
  );
  // Between two saved samples further apart than the places allow (gap), and kept at their samples only (samples): no
  // body has a place, so none is drawn; at a saved sample each is.
  for (const variant of ["gap", "samples"]) {
    await open(`package=${POPULATION_PACKAGE}-${variant}&time=0.3125`);
    const between = await drawnOf();
    await seek(0.375);
    const saved = await drawnOf();
    check(`populations: 3. only what is recorded: with places ${variant === "gap" ? "further apart than their max_gap_s" : "kept at their saved samples only"}, no body is drawn between two saved samples, and each given is at a saved one`, between.members.length === 0 && same(saved.members.map((item) => item.n), [0, 2, 6, 8, 10]), JSON.stringify({ between: between.members.length, saved: saved.members.map((item) => item.n) }));
    if (variant !== "gap") continue;
    await caught(
      "a body drawn between two saved samples past its places' max_gap_s (its saved place before held on across the gap)",
      async () => {
        await seek(0.3125);
        return (await drawnOf()).members.length === 0;
      },
      `(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; drawing.keptRead = drawing.read; drawing.read = function (scene, time, side) { const read = drawing.keptRead.call(this, scene, time, side); return read || drawing.keptRead.call(this, scene, Math.floor(time * 8) / 8, "at"); }; })()`,
      `(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; drawing.read = drawing.keptRead; ${LENS}.show(true); })()`
    );
  }

  // ---- 2. Detail by size on the screen, at 2,000 bodies: from the opening view, each covers a few pixels and is a flat
  // mark; nearer, those that cover more are forms; one mark or one form for each body given, never merged.
  await open(`package=${POPULATION_MANY}&time=0.75`);
  const detail = () => evaluate(`(() => { const lens = ${LENS}, drawing = lens.arms[0].scene.crowds[0], given = lens.arms[0].run.entitiesAt("places", lens.player.time, lens.player.side); let alive = 0; for (let k = 0; k < given.count; k += 1) alive += given.valid[k]; return { forms: drawing.sets[0].count, marks: drawing.sets[1].count, given: alive - drawing.followed.length }; })()`);
  const far = await detail();
  const legendWords = await evaluate(`${ROOT_}.querySelector("cells-legend")?.textContent ?? ""`);
  await picture("spatial-population-many");
  // Nearer than the page lets a visitor come by the wheel (its least distance held aside for this row, and given back):
  // a few bodies at the picture's middle cover more than a few pixels there.
  await evaluate(`(() => { const rig = ${VIEWER}.stage.rig; rig.keptLimits = { ...rig.limits }; rig.limits.minDistance = 0.001; rig.setView({ target: rig.target.clone(), distance: 0.02, azimuth: rig.azimuth, polar: rig.polar }); ${LENS}.watch(); ${VIEWER}.stage.invalidate(); })()`);
  await atRest();
  const close = await detail();
  await picture("spatial-population-many-near");
  check("populations: 2. detail by size on the screen: far, every body a flat mark of two triangles; near, those that cover more than a few pixels their form; one for each body given, and the legend says that this is the picture's detail and not the recording's", far.forms === 0 && far.marks === far.given && close.forms > 0 && close.forms + close.marks === close.given && /the picture's detail, not the recording's/.test(legendWords), JSON.stringify({ far, close }));
  const unmerged = async () => {
    const found = await detail();
    return found.forms + found.marks === found.given;
  };
  await caught(
    "bodies merged into fewer marks and counted as drawn (every other flat mark dropped)",
    unmerged,
    `(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; drawing.keptUpload = drawing.upload; drawing.upload = function () { this.sets[1].count = Math.floor(this.sets[1].count / 2); return drawing.keptUpload.call(this); }; ${LENS}.show(true); })()`,
    `(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; drawing.upload = drawing.keptUpload; ${LENS}.show(true); })()`
  );
  await evaluate(`(() => { const rig = ${VIEWER}.stage.rig; rig.limits = rig.keptLimits; })()`);

  // ---- 4. Colour by a body's quantity: each body's value written as its place on the scale's own map, read on the card.
  await open(`package=${POPULATION_PACKAGE}&time=0.75`);
  await chooseOn("Colour by", "sizes");
  await until(`Boolean(${LENS}.colouring)`, 20000);
  await atRest();
  const coloured = await drawnOf();
  const scale = await evaluate(`(() => { const scale = ${LENS}.colouring.scale; return { kind: scale.kind, low: scale.low, high: scale.high, a: scale.map.a, b: scale.map.b }; })()`);
  check("populations: 4. colour by a body's quantity: each body drawn takes its recorded value's place on the scale both arms share, by the scale's own map", coloured.mode === 1 && coloured.members.every((item) => Math.abs(item.value - Math.min(1, Math.max(0, scale.a * sizeOf(item.n, 0.75) + scale.b))) < 1e-6), JSON.stringify({ scale, values: coloured.members.map((item) => [item.n, item.value]) }));
  await picture("spatial-population-coloured");
  // Read off the picture: each body held a flat mark by this check (the page's own threshold is a few pixels), body 10's
  // disc at its middle is the scale's colour of its recorded size, 4.75 nm, lit as a bead is there (0.887 of it: the disc's
  // light from the upper left, at its middle); with its size given no value, it is one of the two greys of no value.
  await evaluate(`(() => { const lens = ${LENS}; lens.arms[0].scene.crowds[0].detailPixels = 1e9; lens.show(true); })()`);
  await atRest();
  const middleOf10 = await localOf(10);
  const markWanted = await evaluate(`(() => {
    const lens = ${LENS}, scale = lens.colouring.scale, Color = lens.arms[0].scene.crowds[0].uniforms.uSpTone.value.constructor, out = [0, 0, 0], shade = 0.62 + 0.38 * (0.7 / Math.hypot(0.45, 0.55, 0.7));
    const bytes = (colour) => [(colour.getHex() >> 16) & 255, (colour.getHex() >> 8) & 255, colour.getHex() & 255];
    scale.linear(${sizeOf(10, 0.75)}, out, 0);
    const mark = new Color().setRGB(out[0] * shade, out[1] * shade, out[2] * shade);
    const blank = ${JSON.stringify(["#5f666d", "#8e959c"])}.map((hex) => { const grey = new Color(hex); return bytes(grey.setRGB(grey.r * shade, grey.g * shade, grey.b * shade)); });
    return { mark: bytes(mark), blank };
  })()`);
  const markPixel = await pixelAt(middleOf10);
  await evaluate(`(() => { const run = ${LENS}.arms[0].run; run.keptRows = run.entitiesAt; run.entitiesAt = function (...args) { const found = run.keptRows.apply(this, args); if (found.valid && args[0] === "sizes") found.valid.fill(0); return found; }; ${LENS}.show(true); })()`);
  const blankPixel = await pixelAt(middleOf10);
  await evaluate(`(() => { const lens = ${LENS}, run = lens.arms[0].run; run.entitiesAt = run.keptRows; lens.arms[0].scene.crowds[0].detailPixels = 3; lens.show(true); })()`);
  await atRest();
  const close4 = (a, b) => Boolean(a && b) && a.every((value, n) => Math.abs(value - b[n]) <= 4);
  check("populations: 4. read off the picture, a body's flat mark is the scale's colour of its recorded value, and where it has none one of the two greys of no value", close4(markPixel, markWanted.mark) && markWanted.blank.some((grey) => close4(blankPixel, grey)), JSON.stringify({ markPixel, markWanted, blankPixel }));
  await chooseOn("Colour by", "");

  // ---- 5. A press picks a body: its panel gives its id, its life, its parent and its daughters, each a press away, and
  // each of its values at the time; the camera keeps it in the middle; its path is its saved places, joined.
  await pressAt(await screenOf(15));
  const picked = await evaluate(`${VIEWER}.state.selected`);
  const fifteen = await facts();
  check("populations: 5. a press on a body picks it: its id, its life, its parent and its values at the time shown, in its panel", picked === "spatial:bodies-a:bodies:15" && fifteen?.["Its id"] === "bodies:15" && /^From 0\.5 s to the end · alive at the time shown/.test(fifteen?.["Its life in the run"] ?? "") && fifteen?.["Its parent"] === "Body 6" && /^4\.75 nm · simulated · a saved sample, saved at 0\.75 s/.test(fifteen?.["The bodies' sizes"] ?? ""), JSON.stringify({ picked, fifteen }));
  await picture("spatial-population-picked");
  // Its parent, a press away in the panel; and the parent's daughters.
  await evaluate(`${VIEWER}.select("spatial:bodies-a:bodies:6")`);
  await atRest();
  const six = await facts();
  check("populations: 5. its parent is a press away, and the parent's panel names its daughters, each a press away", /^From the start until 0\.5 s · not alive at the time shown/.test(six?.["Its life in the run"] ?? "") && six?.["Its daughters"] === "Body 13, Body 15", JSON.stringify(six));
  await evaluate(`${VIEWER}.select("spatial:bodies-a:bodies:15")`);
  await atRest();
  await pressOn(".sp-crowd-follow");
  const middle = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0]; return { follow: lens.follow, origin: lens.originOf(arm, lens.timeOf(arm), lens.player.side) }; })()`);
  check("populations: 5. the camera keeps the body chosen in the middle: the picture's origin is its recorded place", middle.follow === "bodies:15" && near(middle.origin, placeOf(15, 0.75), 1e-9), JSON.stringify(middle));
  await evaluate(`${LENS}.setPath("sofar@bodies:15")`);
  await until(`${LENS}.paths.trails.size > 0 && !${LENS}.paths.busy`, 20000);
  await atRest();
  const pathRead = () => evaluate(`(() => { const held = [...${LENS}.paths.trails.values()][0], places = held?.trail?.places; if (!places) return null; const rows = []; for (let row = 0; row < places.n; row += 1) if (!places.ok || places.ok[row]) rows.push([places.t[row], ...places.xyz.subarray(3 * row, 3 * row + 3)]); return { rows, stretches: [...places.stretches] }; })()`);
  const pathOk = async () => {
    const read = await pathRead();
    return Boolean(read) && read.rows.length === 5 && read.rows.every((row) => near(row.slice(1), placeOf(15, row[0]), 1e-9)) && same(read.rows.map((row) => row[0]), [0.5, 0.625, 0.75, 0.875, 1]);
  };
  check("populations: 5. a body chosen may show its path: its saved places, each where it was saved, joined only where its policy joins them", (await pathOk()) && (await evaluate(`new URL(location.href).searchParams.get("path")`)) === "sofar@bodies:15", JSON.stringify(await pathRead()));
  await caught(
    "a smoothed path (a place between two saved places put in)",
    pathOk,
    `(() => { const places = [...${LENS}.paths.trails.values()][0].trail.places; places.keptXyz = places.xyz; const xyz = Float64Array.from(places.xyz); const row = places.n - 2; for (let a = 0; a < 3; a += 1) xyz[3 * row + a] = (xyz[3 * row + a - 3] + xyz[3 * row + a + 3]) / 2 + 0.5; places.xyz = xyz; })()`,
    `(() => { const places = [...${LENS}.paths.trails.values()][0].trail.places; places.xyz = places.keptXyz; })()`
  );
  await evaluate(`(${LENS}.setPath(null), ${LENS}.setFollow(null))`);
  await atRest();

  // ---- 6. The list of parts: one line for the population, its count at the playhead; a body found by its number.
  await evaluate(`${VIEWER}.toggleIndex(true)`);
  await atRest();
  const listed = await evaluate(`[...${VIEWER}.index.querySelectorAll(".index-row .index-name")].map((item) => item.textContent)`);
  await evaluate(`(() => { const box = ${VIEWER}.index.querySelector("input"); box.value = "17"; box.dispatchEvent(new Event("input", { bubbles: true })); })()`);
  await atRest();
  const found = await evaluate(`[...${VIEWER}.index.querySelectorAll(".index-row .index-name")].map((item) => item.textContent)`);
  await evaluate(`[...${VIEWER}.index.querySelectorAll(".index-row")].find((row) => row.textContent === "Body 17")?.click()`);
  await atRest();
  // The parts, then what the run models (spatial_modelled.js), each its own line.
  check("populations: 6. the list of parts has one line for the population with its count at the playhead, the viewer's, and finds a body by its number", same(listed, ["The bodies: 7 alive at 0.75 s (the viewer's count)", "invented: The whole run"]) && found.includes("Body 17") && (await evaluate(`${VIEWER}.state.selected`)) === "spatial:bodies-a:bodies:17", JSON.stringify({ listed, found }));
  await evaluate(`(() => { const box = ${VIEWER}.index.querySelector("input"); box.value = ""; box.dispatchEvent(new Event("input", { bubbles: true })); ${VIEWER}.toggleIndex(false); })()`);
  // And on the card, by its number.
  await evaluate(`(() => { const box = ${ROOT_}.querySelector(".sp-crowd-number"); box.value = "10"; })()`);
  await pressOn(".sp-crowd-go");
  check("populations: 6. the card finds a body by its number, as the list does", (await evaluate(`${VIEWER}.state.selected`)) === "spatial:bodies-a:bodies:10");

  // ---- 9. The viewer's own working out, each said to be the viewer's: the count at the playhead from the recorded
  // lives, and the least, the most and a histogram of a quantity at the saved time shown.
  await chooseOn("The viewer's own histogram of", "sizes");
  const own9 = { count: (await textOf(".sp-crowd-count"))[0], histogram: (await textOf(".sp-crowd-histogram figcaption"))[0], bars: await evaluate(`[...${ROOT_}.querySelectorAll(".sp-crowd-bar")].map((bar) => bar.style.height)`), address: await evaluate(`new URL(location.href).searchParams.get("population")`) };
  const countHeld = async () => /^7 alive at 0\.75 s, of the 8 its table \(epoch p1\) lists: worked out by the viewer from the run's saved lives only, of the bodies the run saved\. Not the run's own count\.$/.test((await textOf(".sp-crowd-count"))[0] ?? "");
  // By hand at 0.75 s: the sizes of the seven given, bodies 0, 4, 8, 10, 13, 15, 17 (2 retired), 1.75 to 4.75 nm.
  check("populations: 9. the viewer's own working out, each labelled as the viewer's from the saved rows only: the count alive at the playhead, the least, the most and a histogram at the saved time shown, carried by the address", (await countHeld()) && own9.histogram === "Worked out by the viewer from the saved row at 0.75 s only, not recorded: The bodies' sizes, least 1.75 nm, most 4.75 nm, over 7, in 12 equal bins." && own9.bars.length === 12 && own9.address === "of=sizes", JSON.stringify(own9));
  await picture("spatial-population-own");
  await caught(
    "the viewer's count shown as the run's (a bare number in its line)",
    countHeld,
    `(() => { const card = ${LENS}.card; card.keptReadout = card.crowdReadout; card.crowdReadout = function () { card.keptReadout.call(this); for (const item of this.crowdLines) item.line.textContent = "7 bodies"; }; card.readout(); })()`,
    `(() => { const card = ${LENS}.card; card.crowdReadout = card.keptReadout; card.readout(); })()`
  );
  // A run that says it saved only some of them: the card repeats its words, and the count is of those saved.
  await open(`package=${POPULATION_PACKAGE}-thinned&time=0.75`);
  const thinned = await textOf(".sp-crowd-thinned");
  check("populations: 9. where the run says it saved only some bodies, the card repeats its words and says the viewer's count is of those saved", thinned.length === 1 && thinned[0] === "How the run says it recorded them: “Only every other body of the run is saved”. The viewer's count is of the bodies it saved.", JSON.stringify(thinned));

  // ---- 8. Charts: a chart of a body's quantity names the body by its id, in the address; one on a population's track
  // that names none is left out and said.
  await open(`package=${POPULATION_PACKAGE}&time=0.75&charts=${encodeURIComponent("line(sizes@bodies:15);line(sizes)")}`);
  await until(`${LENS}.workbench.open && !${LENS}.workbench.busy`, 30000);
  await atRest();
  const bench = await evaluate(`${ROOT_}.querySelector(".sp-bench")?.textContent ?? ""`);
  check("populations: 8. a chart of a body's quantity names the body (track@bodies:15 in the address), and one on the population's track that names none is left out and said, never spread over the bodies", bench.includes("Body 15") && bench.includes("It is never spread over a population's members") && !bench.includes("this viewer reads no population"), bench.slice(0, 400));
  await picture("spatial-population-chart");

  // ---- 10. Lineage: off as the package opens; asked for, the picture's own lines, labelled so in the legend and on the card.
  await open(`package=${POPULATION_PACKAGE}&time=0.75`);
  const off = await evaluate(`(() => { const drawing = ${LENS}.arms[0].scene.crowds[0]; return { lineage: Boolean(drawing.lineage), key: (${ROOT_}.querySelector("cells-legend")?.textContent ?? "").includes("Lineage") }; })()`);
  await pressOn(".sp-crowd-lineage");
  const lineageRead = () => evaluate(`(() => { const lens = ${LENS}, drawing = lens.arms[0].scene.crowds[0], legend = ${ROOT_}.querySelector("cells-legend")?.textContent ?? ""; return { drawn: drawing.lineage?.drawn ?? 0, visible: Boolean(drawing.lineage?.line.visible), key: legend.includes("Lineage: the picture's own, not recorded"), note: legend.includes("Lineage lines are the picture's own"), card: (${ROOT_}.querySelector(".sp-crowd-lineage-says")?.textContent ?? ""), address: new URL(location.href).searchParams.get("population") }; })()`);
  const on = await lineageRead();
  const labelled = async () => {
    const read = await lineageRead();
    return read.drawn === 0 || (read.key && read.note && read.card.startsWith("Lineage, the picture's own"));
  };
  check("populations: 10. lineage is off as the package opens; asked for, a line from the parent's last place to each daughter, labelled in the legend and on the card as the picture's own, carried by the address", !off.lineage && !off.key && on.drawn === 2 && on.visible && (await labelled()) && on.address === "lineage", JSON.stringify({ off, on }));
  await picture("spatial-population-lineage");
  await caught(
    "lineage drawn unlabelled (its key and its words taken from the legend)",
    labelled,
    `(() => { ${LENS}.crowd.lineage = false; ${LENS}.onChrome(); })()`,
    `(() => { ${LENS}.crowd.lineage = true; ${LENS}.onChrome(); })()`
  );

  // ---- 11. In a comparison and with a field: two arms each with a population, side by side and in one space; a field
  // drawn under them, and the level each body met coloured on the field's own scale.
  await open(`package=${POPULATION_MEDIUM}&time=0.5`);
  const sides = await evaluate(`(() => { const lens = ${LENS}; return lens.arms.map((arm) => ({ run: arm.run.id, offset: arm.scene.group.position.x, drawn: arm.scene.crowds[0]?.drawn ?? null })); })()`);
  await evaluate(`${LENS}.setSpace("one")`);
  await atRest();
  const one = await evaluate(`(() => { const lens = ${LENS}; return { overlaid: lens.comparing.overlaid, arms: lens.arms.map((arm) => ({ offset: arm.scene.group.position.x, drawn: arm.scene.crowds[0]?.drawn ?? null, tone: "#" + arm.scene.crowds[0].uniforms.uSpTone.value.getHexString() })) }; })()`);
  check("populations: 11. two arms each with a population, side by side and in one space, each run's bodies all drawn, in one space each in its run's tone", sides.length === 2 && sides.every((arm) => arm.drawn === 24) && sides[0].offset !== sides[1].offset && one.overlaid && one.arms.every((arm) => arm.offset === 0 && arm.drawn === 24) && one.arms[0].tone !== one.arms[1].tone, JSON.stringify({ sides, one }));
  await picture("spatial-population-one-space");
  await open(`package=${POPULATION_MEDIUM}&time=0.5&field=level`);
  await chooseOn("Colour by", "level-met");
  await until(`Boolean(${LENS}.colouring)`, 20000);
  await atRest();
  const medium = await evaluate(`(() => { const lens = ${LENS}, scale = lens.colouring.scale, out = []; for (const arm of lens.arms) { const drawing = arm.scene.crowds[0], met = arm.run.entitiesAt("level-met", lens.timeOf(arm), "at"); for (const set of drawing.sets) for (let m = 0; m < set.count; m += 1) { const k = met.numbers.indexOf(set.numbers[m]); out.push([arm.run.id, set.numbers[m], set.array[11 * m + 6], Math.min(1, Math.max(0, scale.map.a * met.values[k] + scale.map.b))]); } } return { shared: scale === lens.fields.scale, slices: lens.arms.map((arm) => Boolean(arm.scene.field)), out }; })()`);
  check("populations: 11. a field drawn under a population, and the level each body met coloured on the field's own scale, one scale for both runs", medium.shared && medium.slices.every(Boolean) && medium.out.length === 48 && medium.out.every((item) => Math.abs(item[2] - item[3]) < 1e-6), JSON.stringify({ shared: medium.shared, slices: medium.slices, some: medium.out.slice(0, 4) }));
  await picture("spatial-population-field");
  // A density is never drawn as a field: the fields offered and drawn are those the runs record, and no other.
  const fieldsRecorded = () => evaluate(`(() => { const lens = ${LENS}, offered = lens.fields.offered().map((item) => item.id); return offered.every((id) => lens.arms.some((arm) => (arm.run.view.fields ?? []).some((field) => field.field_id === id))); })()`);
  await caught(
    "a density shown as a field (a field of the viewer's own binning offered beside the recorded one)",
    fieldsRecorded,
    `(() => { const run = ${LENS}.arms[0].run, level = run.fields.get("level"); run.fields.set("density", { ...level, field_id: "density", label: "How many bodies lie where" }); })()`,
    `(() => { ${LENS}.arms[0].run.fields.delete("density"); })()`
  );

  // ---- 1. Every form a population's shape may have is drawn, each with one draw however many bodies; and a shape the
  // viewer cannot draw yet is named, with why, and the package not played.
  await open(`package=${POPULATION_PACKAGE}-every-form&time=0.75`);
  const forms = await evaluate(`(() => { const scene = ${LENS}.arms[0].scene; return scene.crowds.map((drawing) => [drawing.shape.kind, drawing.drawn, drawing.group.children.filter((child) => child.isMesh).length]); })()`);
  check("populations: 1. every form a population's shape may have (a marker, a sphere, a capsule, a heading, an ellipsoid, a cylinder, a ring, a cone, a box, a helix) drawn for each body, each in at most two draws", forms.length === 10 && forms.every((item) => item[1] === 5 && item[2] <= 2), JSON.stringify(forms));
  await picture("spatial-population-every-form");
  await open(`package=${POPULATION_PACKAGE}-glass`);
  const glass = await evaluate(`${LENS}.failed?.words ?? null`);
  check("populations: 1. a population's shape the viewer does not draw yet (see-through) is named with why, and the package is not played", glass === "Bodies born, retired and divided: this viewer does not draw a population's shape see-through yet (body-arrows): its glass would want an order among every member.", glass);

  // ---- 13. On a phone's window in the dark theme: the card's population section and the legend's words stand in the window.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await open(`package=${POPULATION_PACKAGE}&time=0.75&population=lineage%3Bof%3Dsizes`);
  await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
  await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
  await atRest();
  const narrow = { count: await inWindow(".sp-crowd-count"), find: await inWindow(".sp-crowd-find"), histogram: await inWindow(".sp-crowd-histogram"), lineage: await inWindow(".sp-crowd-lineage"), dark: await evaluate(`matchMedia("(prefers-color-scheme: dark)").matches`), wide: await evaluate("document.documentElement.scrollWidth <= innerWidth") };
  check("populations: 13. on a phone's window in the dark theme, the card's population section (the viewer's count, the finding by number, its histogram, lineage) stands in the window", Object.values(narrow).every(Boolean), JSON.stringify(narrow));
  await picture("spatial-population-phone-card");
  await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
  await atRest();
  await evaluate(`${ROOT_}.querySelector(".legend-toggle").click()`);
  await atRest();
  const narrowLegend = { key: await evaluate(`(${ROOT_}.querySelector("cells-legend")?.textContent ?? "").includes("Lineage: the picture's own, not recorded")`), keyInWindow: await inWindow("cells-legend .legend-item", "Lineage: the picture's own, not recorded"), wide: await evaluate("document.documentElement.scrollWidth <= innerWidth") };
  check("populations: 13. on a phone's window in the dark theme, the opened legend keys lineage as the picture's own, in the window", Object.values(narrowLegend).every(Boolean), JSON.stringify(narrowLegend));
  await picture("spatial-population-phone-legend");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
}
