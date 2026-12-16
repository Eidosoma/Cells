// The browser check's rows of a camera preset's picture drawn into the room the page's cards leave (VIEWER_AND_PACKAGER.md,
// section 18.28; core/stage.js, setDrawInto; src/lenses/spatial_presets.js): the camera stands exactly where the preset
// says, and what it frames across the whole window is drawn smaller into the room the card, the legend and the charts
// leave, by the projection alone. On the demonstration full tank opened from the front with two charts (TANK:
// tools/lib/spatial_tank_front.mjs; invented numbers), the fixture bodies-in-medium (MEDIUM: a part kept in the middle)
// and the fixture comparisons (COMPARED: two runs side by side). Every number a row holds the page to is worked out here
// from the preset's own numbers, the stage's insets and the window, or by the projection the stage drew before (its view
// offset moved the picture and kept its size), never read back from what the row holds; each row whose number can be
// held has a fault planted in the page, which it must catch, and then hold again with the fault taken away.
//
//   rule      when the picture is drawn into the room: as the preset is placed, still after the visitor's first move, the
//             room changing under it with the camera unmoved, and let go where the view is fitted again
//   address   the camera's bare words open as they always did: where two known points of the scene land, by the
//             projection the stage drew before, to the millionth of a pixel
//   link      the copied link says the picture is drawn into the room (`picture=room`), and opened cold the two points land
//             where they did
//   measures  the scale bar, a press, the size of a unit of the picture on the screen (what marks and the bodies' levels
//             of detail read) and the pan, each by the picture as drawn
//   leave     the stage's own projection given back to the other views, the landing and another package
//   cases     a phone's window (not drawn into the room), two runs side by side, a part's panel, a part kept in the middle,
//             the window resized with the preset held, and the dark page

export const SECTIONS = Object.freeze(["rule", "address", "link", "measures", "leave", "cases"]);

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, TANK, MEDIUM, COMPARED }; `t.only`, where given, the sections to run. */
export async function drawnRows(t) {
  const { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, TANK, MEDIUM, COMPARED } = t;
  /** At rest in a view other than the experiments one (the Laws library, the Engine map, the Scope view, the landing). */
  const restOther = () => settled({ moving: "auto" }).catch(() => {});
  const runs = (name) => !t.only || t.only.includes(name);
  const LENS = `${VIEWER}.current`, ROOT_ = `${VIEWER}.shadowRoot`;
  /**
   * Press a control of the page once it stands. The landing lists the server's packages a moment after it opens, and a
   * press before that found nothing to press: under a heavy load the check stopped there and lost every row after it.
   */
  const pressOnceThere = async (selector) => {
    await until(`Boolean(${ROOT_}.querySelector(${JSON.stringify(selector)}))`, 60000);
    await evaluate(`(() => { ${ROOT_}.querySelector(${JSON.stringify(selector)}).click(); return true; })()`);
  };
  const size = (width, height) => page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
  const theme = (dark) => page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: dark ? "dark" : "light" }] });
  /** Open a package by its address, and wait until it is at rest with its preset (where its hint gives one) placed. */
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 120000);
    // The full tank's whole check reads 32 MB: the page comes to rest once it has ended.
    await until(`${LENS}.arms.every((arm) => ["sound", "refused", "error"].includes(arm.run.check?.state))`, 240000);
    await until(`!${LENS}.hints.camera.pending`, 30000);
    await atRest();
  };
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`drawn: a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };

  // What every reading shares, in the page: the stage, the window, the insets; how large the picture is drawn into the room
  // (`into`: worked out here from the insets, as the rule says: only where cards stand at the picture's side); the
  // projection the stage drew before (`before`: its view offset moved the picture to the room's middle and kept its size);
  // where a point lands on the screen by a camera; the tank's two far corners in the picture (`corners`), and all eight.
  const PRE = `const v = ${VIEWER}, lens = v.current, stage = v.stage, camera = stage.camera, rig = stage.rig, V3 = camera.position.constructor;
    const W = stage.width, H = stage.height, ins = { left: 0, right: 0, bottom: 0, ...(stage.insets || {}) };
    // Never smaller than a fifth of the window's (core/stage.js, LEAST_DRAWN).
    const into = ins.left || ins.right ? Math.max(0.2, Math.min(1, (W - ins.left - ins.right) / W, (H - ins.bottom) / H)) : 1;
    // Where a point lands in the whole window's picture drawn into the room: at the room's middle, as many times smaller.
    const plain = () => { const c = new camera.constructor(camera.fov, camera.aspect, camera.near, camera.far); c.position.copy(camera.position); c.quaternion.copy(camera.quaternion); c.updateProjectionMatrix(); c.updateMatrixWorld(); return c; };
    const inRoom = (p) => { const [x, y] = onScreen(p, plain()), across = Math.max(0, W - ins.left - ins.right), tall = Math.max(1, H - ins.bottom); return [ins.left + across / 2 + into * (x - W / 2), tall / 2 + into * (y - H / 2)]; };
    const before = () => { const c = new camera.constructor(camera.fov, camera.aspect, camera.near, camera.far); c.position.copy(camera.position); c.quaternion.copy(camera.quaternion); c.up.copy(camera.up); if (ins.left || ins.right || ins.bottom) c.setViewOffset(W, H, (ins.right - ins.left) / 2, ins.bottom / 2, W, H); c.updateProjectionMatrix(); c.updateMatrixWorld(); return c; };
    const onScreen = (p, c = camera) => { camera.updateMatrixWorld(); const s = p.clone().project(c); return [(s.x * 0.5 + 0.5) * W, (-s.y * 0.5 + 0.5) * H]; };
    const arm = lens.arms[0], time = lens.timeOf(arm), origin = lens.originOf(arm, time, lens.player.side), k = lens.scale * lens.unitScale(arm), offset = arm.offset ?? 0;
    const inPicture = (w) => new V3(offset + (w[0] - origin[0]) * k, (w[1] - origin[1]) * k, (w[2] - origin[2]) * k);
    const eight = []; for (const x of [-24000, 24000]) for (const y of [-16000, 16000]) for (const z of [-12000, 12000]) eight.push(inPicture([x, y, z]));
    const corners = [eight[0], eight[7]];
    const far = (a, b) => Math.max(...a.map((p, n) => Math.hypot(p[0] - b[n][0], p[1] - b[n][1])));`;
  /**
   * The camera against where the preset chosen puts it, worked out here from the preset's own numbers (pictureOf's rule):
   * with a part kept in the middle, about the arm's middle along the preset's line at its distance times the picture's
   * scale; with none, at the preset's place looking at its target; its up the preset's. Each to rounding.
   */
  const PRESET = `const chosen = lens.hints.camera.chosen, preset = chosen?.preset ?? null, parm = chosen?.arm ?? arm;
    const pk = lens.scale * lens.unitScale(parm), po = lens.originOf(parm, lens.timeOf(parm), lens.player.side), poff = parm.offset ?? 0;
    const placedAt = !preset ? null : lens.follow ? { target: [poff, 0, 0], position: [poff + (preset.position[0] - preset.target[0]) * pk, (preset.position[1] - preset.target[1]) * pk, (preset.position[2] - preset.target[2]) * pk] } : { target: preset.target.map((q, n) => (n ? 0 : poff) + (q - po[n]) * pk), position: preset.position.map((p, n) => (n ? 0 : poff) + (p - po[n]) * pk) };
    // Within the rig's limits: past them, at the limit on the preset's line (spatial_presets.js).
    const line = placedAt ? placedAt.position.map((x, n) => x - placedAt.target[n]) : null, length = line ? Math.hypot(...line) : 1, reach = Math.min(rig.limits.maxDistance, Math.max(rig.limits.minDistance, length));
    const asked = placedAt ? { target: placedAt.target, position: placedAt.target.map((x, n) => x + (line[n] / length) * reach) } : null;
    const upLength = preset ? Math.hypot(...preset.up) : 1;
    const exact = Boolean(asked) && [camera.position.x, camera.position.y, camera.position.z].every((x, n) => Math.abs(x - asked.position[n]) <= 1e-9 * Math.max(1, Math.abs(asked.position[n]))) && [rig.target.x, rig.target.y, rig.target.z].every((x, n) => Math.abs(x - asked.target[n]) <= 1e-12 * Math.max(1, Math.abs(asked.target[n]))) && [camera.up.x, camera.up.y, camera.up.z].every((x, n) => Math.abs(x - preset.up[n] / upLength) <= 1e-12);`;
  /** The picture as it stands: whether and how large it is drawn into the room, the room's own share, the camera, and the screen. */
  const state = () =>
    evaluate(`(() => { ${PRE} ${PRESET}
      const screen = eight.map((p) => onScreen(p)), inside = screen.every(([x, y]) => x >= ins.left - 0.5 && x <= W - ins.right + 0.5 && y >= -0.5 && y <= H + 0.5);
      return { size: [W, H], insets: ins, drawInto: Boolean(stage.drawInto), drawn: stage.drawn, into, whole: camera.view ? [camera.view.fullWidth / W, camera.view.fullHeight / H] : null, preset: chosen?.id ?? null, exact, follow: lens.follow, position: [camera.position.x, camera.position.y, camera.position.z], corners: corners.map((p) => onScreen(p)), inside, m: [...camera.projectionMatrix.elements] };
    })()`);
  const near = (a, b, bound = 1e-12) => Math.abs(a - b) <= bound;
  const drawnRight = (s) => s.drawInto && near(s.drawn, s.into) && s.drawn < 1 && near(s.whole?.[0] ?? 1, s.into) && near(s.whole?.[1] ?? 1, s.into);
  const samePlace = (a, b) => a.every((x, n) => x === b[n]);
  const drag = async () => {
    const at = await evaluate(`(() => { const s = ${VIEWER}.stage, i = { left: 0, right: 0, ...(s.insets || {}) }, r = s.canvas.getBoundingClientRect(); return { x: r.left + (i.left + (s.width - i.right)) / 2, y: r.top + s.height * 0.45 }; })()`);
    await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: at.x, y: at.y, button: "none", buttons: 0 });
    await page("Input.dispatchMouseEvent", { type: "mousePressed", x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1 });
    for (let n = 1; n <= 6; n += 1) await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: at.x + 9 * n, y: at.y + 3 * n, button: "left", buttons: 1 });
    await page("Input.dispatchMouseEvent", { type: "mouseReleased", x: at.x + 54, y: at.y + 18, button: "left", buttons: 0, clickCount: 1 });
    await atRest();
  };
  const press = async (selector) => {
    await evaluate(`(() => { const el = ${ROOT_}.querySelector(${JSON.stringify(selector)}); if (!el) throw new Error("nothing matches ${selector}"); el.click(); return true; })()`);
    await atRest();
  };
  // The stage's own setDrawInto, kept, so that a plant may stand in its place and be taken away.
  const KEEP = `(() => { const s = ${VIEWER}.stage; s.keptDrawInto ??= s.setDrawInto; return true; })()`;
  const UNPLANT = `(() => { const s = ${VIEWER}.stage; if (s.keptDrawInto) s.setDrawInto = s.keptDrawInto; s.invalidate(); return true; })()`;

  // ---- 1. When the picture is drawn into the room.
  if (runs("rule")) {
    await size(WIDTH, 813);
    await open(`package=${TANK}`);
    const opened = await state();
    check("drawn: 1. the full tank opened by its hint on its preset with two charts: the camera where the preset puts it, to rounding, and what it frames across the window drawn into the room the card and the charts leave, as large as the room's share of the window (the projection's whole that share of the window); every corner of the tank between the cards", drawnRight(opened) && opened.exact && opened.inside && opened.preset !== null, JSON.stringify(opened));
    await picture("spatial-drawn-opened");
    await evaluate(KEEP);
    await caught("the preset's picture moved to the room at its size, as before (the cards over the tank's ends)", async () => { const s = await state(); return drawnRight(s) && s.inside; }, `(() => { const s = ${VIEWER}.stage; s.setDrawInto = function () { return this.keptDrawInto(false); }; s.setDrawInto(false); s.invalidate(); return true; })()`, UNPLANT);
    // The visitor's first move: the preset is let go, and the picture keeps its size in the room (nothing jumps).
    const placed = await state();
    await drag();
    const moved = await state();
    check("drawn: 2. the visitor's first move lets the preset go and the picture stays drawn into the room, as large as before: nothing jumps", moved.preset === null && drawnRight(moved) && near(moved.drawn, placed.drawn), JSON.stringify({ placed: placed.drawn, moved }));
    // The room changes under it (the bench closed): the picture follows the room, the camera does not move.
    await press(".sp-bench-close");
    const closed = await state();
    check("drawn: 3. the bench closed after the move: the picture is drawn into the larger room, as large as its share, and the camera has not moved", drawnRight(closed) && closed.drawn > moved.drawn && samePlace(closed.position, moved.position), JSON.stringify({ moved: [moved.drawn, moved.position], closed }));
    // Fitted again (the viewer's own opening): the picture let go of the room, drawn as every view's is.
    await press(".sp-hint-own");
    await until(`!${VIEWER}.stage.drawInto`, 20000).catch(() => false);
    const own = await state();
    check("drawn: 4. the view fitted again (the viewer's own opening): the picture is no longer drawn into the room; the projection is the one the stage drew before, to rounding", !own.drawInto && own.drawn === 1 && (await evaluate(`(() => { ${PRE} const b = before(); return camera.projectionMatrix.elements.every((x, n) => Math.abs(x - b.projectionMatrix.elements[n]) <= 1e-12 * Math.max(1, Math.abs(x))); })()`)), JSON.stringify(own));
  }

  // ---- 2. The camera's bare words open as they always did.
  if (runs("address")) {
    await size(WIDTH, 813);
    const bare = async (words) => {
      await open(`package=${TANK}&${words}`);
      return evaluate(`(() => { ${PRE} const b = before(); return { drawInto: Boolean(stage.drawInto), drawn: stage.drawn, preset: lens.hints.camera.chosen?.id ?? null, landed: corners.map((p) => onScreen(p)), before: corners.map((p) => onScreen(p, b)), apart: far(corners.map((p) => onScreen(p)), corners.map((p) => onScreen(p, b))) }; })()`);
    };
    for (const [name, words] of [["azimuth, polar and distance", "azimuth=0.4&polar=1&distance=14"], ["with target and up", "azimuth=0.4&polar=1&distance=14&target=0.25,0,-0.5&up=0,0,1"]]) {
      const found = await bare(words);
      check(`drawn: 5. an address that gives the camera's words alone (${name}), naming no preset, opens as it always did: no preset placed, the picture not drawn into the room, and two known points of the tank landing where the projection the stage drew before puts them, to a millionth of a pixel`, found.preset === null && !found.drawInto && found.drawn === 1 && found.apart <= 1e-6, JSON.stringify(found));
    }
    const reading = async () => (await evaluate(`(() => { ${PRE} const b = before(); return far(corners.map((p) => onScreen(p)), corners.map((p) => onScreen(p, b))) <= 1e-6 && !stage.drawInto; })()`));
    await caught("the camera's bare words drawn into the room (the two points moved)", reading, `(() => { ${VIEWER}.stage.setDrawInto(true); return true; })()`, `(() => { ${VIEWER}.stage.setDrawInto(false); return true; })()`);
  }

  // ---- 3. The copied link says the picture is drawn into the room.
  if (runs("link")) {
    await size(WIDTH, 813);
    const landed = () => evaluate(`(() => { ${PRE} return { drawInto: Boolean(stage.drawInto), drawn: stage.drawn, landed: corners.map((p) => onScreen(p)), position: [camera.position.x, camera.position.y, camera.position.z] }; })()`);
    const copied = async () => {
      await pressOnceThere(".sp-link-copy");
      await until(`Boolean(${ROOT_}.querySelector(".sp-link-href")?.textContent)`, 10000);
      await atRest();
      return evaluate(`${ROOT_}.querySelector(".sp-link-href").textContent`);
    };
    const cold = async (href) => {
      await page("Page.navigate", { url: href });
      await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
      await until(`${LENS}.id === "spatial" && ${LENS}.built`, 120000);
      await until(`${LENS}.arms.every((arm) => ["sound", "refused", "error"].includes(arm.run.check?.state))`, 240000);
      await atRest();
      return landed();
    };
    await open(`package=${TANK}`);
    const from = await landed(), href = await copied(), word = new URL(href).searchParams.get("picture");
    const opened = await cold(href);
    const apart = Math.max(...from.landed.map((p, n) => Math.hypot(p[0] - opened.landed[n][0], p[1] - opened.landed[n][1])));
    check("drawn: 6. the link copied while the preset's picture is drawn into the room says so (picture=room), and opened cold draws it so: two known points of the tank land where they did in the picture copied from, to a thousandth of a pixel", word === "room" && opened.drawInto && near(opened.drawn, from.drawn) && apart <= 1e-3, JSON.stringify({ word, from, opened, apart, link: href }));
    const without = new URL(href);
    without.searchParams.delete("picture");
    const planted = await cold(without.href), again = await cold(href);
    const off = (b) => Math.max(...from.landed.map((p, n) => Math.hypot(p[0] - b.landed[n][0], p[1] - b.landed[n][1])));
    check("drawn: a planted fault is caught: the link with picture=room left out (the two points not where they were)", off(planted) > 1 && off(again) <= 1e-3, JSON.stringify({ failedWithTheFault: off(planted) > 1, heldAgain: off(again) <= 1e-3, planted: planted.landed, again: again.landed }));
  }

  // ---- 4. What measures by the picture, by the picture as drawn.
  if (runs("measures")) {
    await size(WIDTH, 813);
    await open(`package=${TANK}`);
    // The scale bar: its length against two points a micrometre apart across the screen at the depth it measures at.
    const bar = () =>
      evaluate(`(() => { ${PRE}
        const info = lens.scaleInfo(), right = new V3().setFromMatrixColumn(camera.matrixWorld, 0), a = onScreen(rig.target.clone()), b = onScreen(rig.target.clone().addScaledVector(right, 1 / info.micronsPerUnit));
        const perMicron = Math.hypot(b[0] - a[0], b[1] - a[1]), line = v.shadowRoot.querySelector(".scalebar-line"), text = v.shadowRoot.querySelector(".scalebar-text")?.textContent ?? "";
        const m = /([0-9.]+)\\s*(nm|µm|mm)/.exec(text), microns = m ? Number(m[1]) * (m[2] === "nm" ? 1e-3 : m[2] === "mm" ? 1e3 : 1) : null, pixels = parseFloat(line?.style.width ?? "");
        return { drawn: stage.drawn, text, microns, pixels, perMicron, ok: stage.drawn < 1 && microns > 0 && Math.abs(pixels - microns * perMicron) <= 0.5 };
      })()`);
    const measured = await bar();
    check("drawn: 7. the scale bar is as long as its length is in the picture as drawn into the room: within the half pixel its rounding takes, against two points a micrometre apart at the depth it measures at, projected", measured.ok, JSON.stringify(measured));
    await caught("the scale bar worked out from the field of view (as long as the whole window's picture would draw it)", async () => (await bar()).ok, `(() => { const v = ${VIEWER}, stage = v.stage; v.fovBar = () => { const info = v.current.scaleInfo(), line = v.shadowRoot.querySelector(".scalebar-line"), text = v.shadowRoot.querySelector(".scalebar-text").textContent, m = /([0-9.]+)\\s*(nm|µm|mm)/.exec(text), microns = Number(m[1]) * (m[2] === "nm" ? 1e-3 : m[2] === "mm" ? 1e3 : 1); line.style.width = Math.round(microns * stage.height / (2 * stage.rig.distance * Math.tan((stage.camera.fov * Math.PI) / 360)) / info.micronsPerUnit) + "px"; }; stage.afterRender.add(v.fovBar); stage.invalidate(); return true; })()`, `(() => { const v = ${VIEWER}; v.stage.afterRender.delete(v.fovBar); v.scaleKey = null; v.stage.invalidate(); return true; })()`);
    // A press: at the screen place of the swimmer nearest the camera among those in the room (its recorded place, projected).
    const pressed = () =>
      evaluate(`(() => { ${PRE}
        const r = v.canvas.getBoundingClientRect(), seen = [];
        for (const [id, at] of arm.scene.placed) {
          if (!/^swimmer-[0-9]+-shape$/.test(id)) continue;
          const world = arm.scene.group.localToWorld(at.clone()), [x, y] = onScreen(world);
          if (x > ins.left + 4 && x < W - ins.right - 4 && y > 4 && y < H - 4) seen.push({ id: id.replace(/-shape$/, ""), x, y, d: world.distanceTo(camera.position) });
        }
        seen.sort((a, b) => a.d - b.d);
        const one = seen[0], hit = one ? stage.pick(one.x + r.left, one.y + r.top, lens.pickRoots) : null, tail = String(hit?.id ?? "").split(":").pop();
        return { drawn: stage.drawn, swimmer: one?.id ?? null, at: one ? [one.x, one.y] : null, named: hit?.id ?? null, ok: stage.drawn < 1 && Boolean(one) && (tail === one.id || tail.startsWith(one.id + "-motor-")) };
      })()`);
    const press1 = await pressed();
    check("drawn: 8. a press at the screen place of the swimmer nearest the camera, its recorded place projected in the picture drawn into the room, names that swimmer", press1.ok, JSON.stringify(press1));
    await caught("a press read through the projection of the whole window's picture (the ray sent where the picture is not drawn)", async () => (await pressed()).ok, `(() => { const s = ${VIEWER}.stage; s.keptPick = s.pick; s.pick = function (...args) { const i = { left: 0, right: 0, bottom: 0, ...(this.insets || {}) }; this.camera.setViewOffset(this.width, this.height, (i.right - i.left) / 2, i.bottom / 2, this.width, this.height); this.camera.updateProjectionMatrix(); try { return this.keptPick(...args); } finally { this.applyInsets(); } }; return true; })()`, `(() => { const s = ${VIEWER}.stage; s.pick = s.keptPick; return true; })()`);
    // A unit of the picture on the screen, as the scene measures it for a mark's size and a body's level of detail
    // (spatial_scene.js, pixelsPerUnit; spatial_body.js, judge): against two points across the screen at that place.
    const unit = () =>
      evaluate(`(() => { ${PRE}
        let best = null;
        for (const [id, at] of arm.scene.placed) { if (!/^swimmer-[0-9]+-shape$/.test(id)) continue; const world = at.clone().add(arm.scene.group.position), d = world.distanceTo(camera.position); if (!best || d < best.d) best = { at, world, d }; }
        const right = new V3().setFromMatrixColumn(camera.matrixWorld, 0), forward = new V3().setFromMatrixColumn(camera.matrixWorld, 2).negate(), depth = best.world.clone().sub(camera.position).dot(forward), step = 1e-3;
        const a = onScreen(best.world), b = onScreen(best.world.clone().addScaledVector(right, step)), focal = (Math.hypot(b[0] - a[0], b[1] - a[1]) / step) * depth;
        const scene = arm.scene, said = (scene.pixelsPerUnit(best.at) * best.d) / (scene.zoom ?? 1);
        return { drawn: stage.drawn, focal, said, ok: stage.drawn < 1 && Math.abs(said - focal) <= 1e-6 * focal };
      })()`);
    const unit1 = await unit();
    check("drawn: 9. a unit of the picture on the screen as the scene measures it (what a mark's size on the screen and a body's level of detail read) is the picture's as drawn into the room: its focal length the projection's, against two points across the screen at the nearest swimmer, to a millionth", unit1.ok, JSON.stringify(unit1));
    await caught("a unit of the picture measured from the field of view (marks and levels as large as the whole window's picture would draw them)", async () => (await unit()).ok, `(() => { const scene = ${LENS}.arms[0].scene; scene.keptPixels = scene.pixelsPerUnit; scene.pixelsPerUnit = function (place = null) { const { camera, height } = this.view; this.tip.copy(this.group.position); if (place) this.tip.add(place); const distance = Math.max(1e-6, camera.position.distanceTo(this.tip)); return (this.zoom * height) / (2 * distance * Math.tan((camera.fov * Math.PI) / 360)); }; return true; })()`, `(() => { const scene = ${LENS}.arms[0].scene; scene.pixelsPerUnit = scene.keptPixels; return true; })()`);
    // The pan: a point at the depth the camera looks at moves on the screen with the pointer, pixel for pixel.
    const panned = () =>
      evaluate(`(() => { ${PRE}
        const held = rig.target.clone(), a = onScreen(held);
        rig.pan(60, -30); rig.apply(); camera.updateMatrixWorld();
        const b = onScreen(held), moved = [b[0] - a[0], b[1] - a[1]];
        return { drawn: stage.drawn, moved, ok: stage.drawn < 1 && Math.abs(moved[0] - 60) <= 0.01 && Math.abs(moved[1] + 30) <= 0.01 };
      })()`);
    const pan1 = await panned();
    check("drawn: 10. the pan follows the pointer in the picture drawn into the room: a point at the depth the camera looks at moves 60 pixels across and 30 up for a pan of as many, to a hundredth of a pixel", pan1.ok, JSON.stringify(pan1));
    await caught("the pan worked out from the field of view (the picture moving faster than the pointer)", async () => (await panned()).ok, `(() => { const rig = ${VIEWER}.stage.rig; rig.keptPan = rig.pan; rig.pan = function (dx, dy) { const height = this.element.getBoundingClientRect().height || 1, scale = (2 * this.distance * Math.tan((this.camera.fov * Math.PI) / 360)) / height, right = this.camera.position.clone().setFromMatrixColumn(this.camera.matrix, 0), up = this.camera.position.clone().setFromMatrixColumn(this.camera.matrix, 1); this.target.addScaledVector(right, -dx * scale).addScaledVector(up, dy * scale); }; return true; })()`, `(() => { const rig = ${VIEWER}.stage.rig; rig.pan = rig.keptPan; return true; })()`);
  }

  // ---- 5. The stage is every view's: leaving gives it back its own projection.
  if (runs("leave")) {
    await size(WIDTH, 813);
    const own = () => evaluate(`(() => { ${"const v = " + VIEWER}, stage = v.stage, camera = stage.camera, W = stage.width, H = stage.height, ins = { left: 0, right: 0, bottom: 0, ...(stage.insets || {}) };
      const c = new camera.constructor(camera.fov, camera.aspect, camera.near, camera.far); if (ins.left || ins.right || ins.bottom) c.setViewOffset(W, H, (ins.right - ins.left) / 2, ins.bottom / 2, W, H); c.updateProjectionMatrix();
      return { lens: v.state.lens, landing: Boolean(v.state.landing), drawInto: Boolean(stage.drawInto), drawn: stage.drawn, same: camera.projectionMatrix.elements.every((x, n) => Math.abs(x - c.projectionMatrix.elements[n]) <= 1e-12 * Math.max(1, Math.abs(x))) }; })()`);
    const left = [];
    for (const [tab, name] of [["laws", "the Laws library"], ["engine", "the Engine map"], ["cell", "the Scope view"]]) {
      await open(`package=${TANK}`);
      const was = await evaluate(`${VIEWER}.stage.drawn`);
      await pressOnceThere(`button[data-lens="${tab}"]`);
      await until(`${VIEWER}.state.lens === "${tab}" && ${LENS}?.id !== "spatial"`, 60000);
      await restOther();
      left.push({ name, was, ...(await own()) });
    }
    const ok = left.every((item) => item.was < 1 && !item.drawInto && item.drawn === 1 && item.same);
    check("drawn: 11. after a package drawn into the room, the Laws library, the Engine map and the Scope view each draw the stage's own picture: not drawn into the room, the projection the stage draws for their room, to rounding", ok, JSON.stringify(left));
    // The landing, then another package from it, in the page (no new page).
    await open(`package=${TANK}`);
    await pressOnceThere(".exp-back");
    await until(`Boolean(${VIEWER}.state.landing)`, 30000);
    await restOther();
    const landing = await own();
    await pressOnceThere('.landing-local-open[data-package="driven-shaft"]');
    await until(`${LENS}?.id === "spatial" && ${LENS}.built && ${LENS}.pkg?.experiment?.id !== undefined`, 60000);
    await atRest();
    const other = await own();
    check("drawn: 12. from a package drawn into the room, the landing and then another package opened from it draw the stage's own picture: not drawn into the room, the projection the stage draws for their room", landing.landing && !landing.drawInto && landing.drawn === 1 && landing.same && !other.drawInto && other.drawn === 1 && other.same, JSON.stringify({ landing, other }));
    const leaving = async () => {
      await open(`package=${TANK}`);
      await pressOnceThere('button[data-lens="laws"]');
      await until(`${VIEWER}.state.lens === "laws"`, 60000);
      await restOther();
      const s = await own();
      return !s.drawInto && s.drawn === 1 && s.same;
    };
    // Planted on each page made (a navigation makes the page anew): the stage keeps the projection it was asked for.
    const plantLeft = async () => {
      await open(`package=${TANK}`);
      await evaluate(`(() => { const s = ${VIEWER}.stage; s.keptDrawInto = s.setDrawInto; s.setDrawInto = function (on) { return on ? this.keptDrawInto(true) : undefined; }; return true; })()`);
      await pressOnceThere('button[data-lens="laws"]');
      await until(`${VIEWER}.state.lens === "laws"`, 60000);
      await restOther();
      const s = await own();
      return !s.drawInto && s.drawn === 1 && s.same;
    };
    const failed = !(await plantLeft()), again = await leaving();
    check("drawn: a planted fault is caught: the projection left as it was when the view is left (the Laws library drawn into the room)", failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  }

  // ---- 6. The cases: a phone, two runs, a part's panel, a part kept in the middle, a resize with the preset held, the dark page.
  if (runs("cases")) {
    // A phone's window: no card stands at the picture's side; the sheet a part's panel makes along the foot comes and goes
    // with every press, so the picture is moved up by it as before and never drawn smaller into the band above it.
    await size(390, 844);
    await open(`package=${TANK}`);
    const onPhone = () => evaluate(`(() => { ${PRE} const b = before(); return { preset: lens.hints.camera.chosen?.id ?? null, drawInto: Boolean(stage.drawInto), drawn: stage.drawn, insets: ins, apart: far(corners.map((p) => onScreen(p)), corners.map((p) => onScreen(p, b))) }; })()`);
    const phone = await onPhone();
    // A part chosen there: its panel a sheet along the foot, the picture moved up by it, as before.
    await evaluate(`(${VIEWER}.select("spatial:swimming:swimmer-3"), true)`);
    await until(`(${VIEWER}.stage.insets?.bottom ?? 0) > 0`, 20000).catch(() => false);
    await atRest();
    const sheet = await onPhone();
    check("drawn: 13. on a phone's window the preset is placed and its picture is not drawn into a room, with no part chosen and with one chosen (its panel a sheet along the foot): no card stands at its side, and two known points land where the projection the stage drew before puts them, moved up by the sheet", phone.preset !== null && phone.drawn === 1 && phone.apart <= 1e-6 && sheet.insets.bottom > 0 && sheet.drawn === 1 && sheet.apart <= 1e-6, JSON.stringify({ phone, sheet }));
    // The window resized with the preset held: the camera stays where the preset puts it, and the picture follows the room.
    await size(WIDTH, 813);
    await open(`package=${TANK}`);
    const wide = await state();
    await size(1280, 720);
    await atRest();
    const resized = await state();
    check("drawn: 14. the window resized from 1440 by 813 to 1280 by 720 with the preset held: the camera where the preset puts it, unmoved, and the picture drawn into the new room as large as its share", resized.preset !== null && resized.exact && samePlace(resized.position, wide.position) && drawnRight(resized) && !near(resized.drawn, wide.drawn, 1e-6) && resized.inside, JSON.stringify({ wide: [wide.drawn, wide.position], resized }));
    // A part's panel at the right, opened with the preset held: the room narrower, the camera unmoved, the preset kept.
    await size(WIDTH, 813);
    await open(`package=${TANK}`);
    const unpanelled = await state();
    await evaluate(`(${VIEWER}.select("spatial:swimming:swimmer-3"), true)`);
    await until(`!${VIEWER}.shadowRoot.querySelector("cells-panel")?.hidden`, 20000).catch(() => false);
    await atRest();
    const panelled = await state();
    check("drawn: 15. a part's panel opened at the right with the preset held: the picture drawn into the room the panel and the charts leave, as large as its share, the camera unmoved and the preset still held", panelled.preset !== null && panelled.exact && samePlace(panelled.position, unpanelled.position) && drawnRight(panelled) && panelled.insets.right !== unpanelled.insets.right, JSON.stringify({ unpanelled: [unpanelled.drawn, unpanelled.insets], panelled }));
    // The dark page: the same picture.
    await theme(true);
    await atRest();
    const dark = await state();
    await theme(false);
    await atRest();
    check("drawn: 16. the dark page draws the same picture into the room: the same share, projection and camera as the light page's", dark.drawInto && near(dark.drawn, panelled.drawn) && samePlace(dark.position, panelled.position) && dark.m.every((x, n) => x === panelled.m[n]), JSON.stringify({ dark: [dark.drawn, dark.position], light: [panelled.drawn, panelled.position] }));
    // Narrower still (1280 by 720 and 1024 by 720, a part's panel and the charts side by side): the room's own share under a
    // fifth (none at all at 1024), the picture drawn at a fifth of the window's size, centred where the room is, never
    // smaller; the camera unmoved. Planted: no least share (the picture shrunk to the room's own share).
    const narrowRead = async () => {
      const found = [];
      for (const [width, height] of [[1280, 720], [1024, 720]]) {
        await size(width, height);
        await atRest();
        found.push(await evaluate(`(() => { ${PRE} ${PRESET} const own = (W - ins.left - ins.right) / W, middle = onScreen(rig.target.clone()); return { size: [W, H], insets: ins, own, drawn: stage.drawn, whole: camera.view ? camera.view.fullWidth / W : null, preset: chosen?.id ?? null, exact, middle, room: [ins.left, W - ins.right] }; })()`));
      }
      await size(WIDTH, 813);
      await atRest();
      return found;
    };
    const leastRight = (found) => found.length === 2 && found.every((one) => one.preset !== null && one.exact && one.own < 0.2 && one.drawn === 0.2 && near(one.whole ?? 1, 0.2)) && found[1].own <= 0;
    const narrow = await narrowRead();
    check("drawn: 15b. a part's panel and the charts side by side on a narrower window (1280 by 720, and 1024 by 720 where they leave no room at all): the picture drawn at a fifth of the window's size, never smaller, the camera where the preset puts it", leastRight(narrow), JSON.stringify(narrow));
    await caught("no least share (the picture shrunk to the room's own share, to nothing at 1024)", async () => leastRight(await narrowRead()), `(() => { const s = ${VIEWER}.stage; s.keptInsets = s.applyInsets; s.applyInsets = function () { const i = { left: 0, right: 0, bottom: 0, ...(this.insets || {}) }; if (!this.drawInto || !(i.left || i.right)) return this.keptInsets(); const w = this.width, h = this.height, across = Math.max(1, w - i.left - i.right), tall = Math.max(1, h - i.bottom), whole = Math.min(1, across / w, tall / h); this.camera.setViewOffset(whole * w, whole * h, -(i.left + across / 2 - (whole * w) / 2), -(tall / 2 - (whole * h) / 2), w, h); this.drawn = whole; this.camera.updateProjectionMatrix(); }; return true; })()`, `(() => { const s = ${VIEWER}.stage; s.applyInsets = s.keptInsets; s.applyInsets(); s.invalidate(); return true; })()`);
    // A part kept in the middle (bodies-in-medium's hint keeps body-0 there, looked at from its preset "above").
    const middled = async (name) => {
      await open(`package=${name}`);
      // Each run's middle and a point a unit across from it, where they land, against where the whole window's picture puts
      // them drawn into the room as one (inRoom): their places relative to each other kept.
      return evaluate(`(() => { ${PRE} ${PRESET} const points = lens.arms.flatMap((one) => [new V3(one.offset ?? 0, 0, 0), new V3(one.offset ?? 0, 1, 0.5)]), middles = lens.arms.map((one) => onScreen(new V3(one.offset ?? 0, 0, 0))); return { preset: chosen?.id ?? null, follow: lens.follow, arms: lens.arms.length, space: lens.comparing?.space ?? null, chosenArm: lens.arms.indexOf(parm), exact, drawInto: Boolean(stage.drawInto), drawn: stage.drawn, into, size: [W, H], insets: ins, middles, asOne: far(points.map((p) => onScreen(p)), points.map((p) => inRoom(p))), inside: middles.every(([x, y]) => x >= ins.left && x <= W - ins.right && y >= 0 && y <= H) }; })()`);
    };
    await size(WIDTH, HEIGHT);
    const kept = await middled(MEDIUM);
    check("drawn: 17. a part kept in the middle (bodies-in-medium, its hint's body-0 and preset): the camera on the preset's line about the middle, at its distance times the picture's scale, and the picture drawn into the room as large as its share", kept.preset !== null && kept.follow !== null && kept.exact && kept.drawInto && near(kept.drawn, kept.into) && kept.drawn < 1 && kept.inside, JSON.stringify(kept));
    // Two runs side by side (comparisons, its hint's preset in the first run's world): the whole picture, both runs, is
    // drawn into the room as one, the camera where the preset puts it in its run: each run's middle and a point beside it
    // land where the whole window's picture puts them, made as much smaller at the room's middle, so that the runs keep their
    // places relative to each other. (This preset looks along the row of runs: their middles land at one place.)
    const two = await middled(COMPARED);
    const chosenIn = (s) => { const [x, y] = s.middles[s.chosenArm] ?? [-1, -1]; return x >= s.insets.left && x <= s.size[0] - s.insets.right && y >= 0 && y <= s.size[1]; };
    check("drawn: 18. two runs side by side (comparisons): the preset placed in its run, the camera where it puts it, and the whole picture with both runs drawn into the room as one, as large as its share: each run's middle and a point beside it where the whole window's picture puts them, made as much smaller at the room's middle, to a thousandth of a pixel", two.preset !== null && two.arms === 2 && two.exact && two.drawInto && near(two.drawn, two.into) && two.drawn < 1 && chosenIn(two) && two.asOne <= 1e-3, JSON.stringify(two));
  }
}
