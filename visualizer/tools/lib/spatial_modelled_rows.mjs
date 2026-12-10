// The browser check's rows of how a part is modelled (tools/check_spatial.mjs, which runs them on the card with the
// packages it serves; docs/spatial_replay_v2/MODELLED_PARTS.md, "How the view would draw it" and "What the view must never
// draw"; VIEWER_AND_PACKAGER.md, sections 15 and 17): the fixture driven-shaft and its variants
// (tools/lib/spatial_modelled_packages.mjs), a run of 32 rods (rods-many), the fixture comparisons (two models paired by
// the reader), the fixture bodies-in-medium (served as MEDIUM), and the engine's own run, the one package whose entries a
// real run wrote and whose rotor names two real pieces of the engine. Every words a row holds the card to are the
// package's own, read from its view in the page, or the viewer's own Laws library's, read from the page's scene; every
// value on the picture of what is read and set is held to the reader's own call at the time shown, and the driven
// shaft's by hand from the fixture's rule (speed = torque / drag). Every "never draw" row has a fault planted in the page,
// which it must catch, and then hold again with the fault taken away.
//
// `t.only`, where given, is a list of the sections to run (SECTIONS), for a run of some rows alone; the check runs all.

import { MEDIUM_PACKAGE, MODELLED_PACKAGE, WORDED_PIECE, modelledPackage } from "./spatial_modelled_packages.mjs";

export const SECTIONS = Object.freeze(["outline", "card", "source", "list", "sides", "address", "many", "engine", "plants", "values", "medium", "pairs", "back", "phone", "follow"]);

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, ROTOR, MEDIUM, COMPARED }. */
export async function modelledRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, ROTOR, MEDIUM = MEDIUM_PACKAGE, COMPARED = "comparisons" } = t;
  const runs = (name) => !t.only || t.only.includes(name);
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
  const seek = async (time, side = "at") => {
    await evaluate(`(${LENS}.seek(${time}, ${JSON.stringify(side)}), true)`);
    await atRest();
  };
  /** The panel's lead as drawn: its words in order, each entry's id and fields, its anchors, and the panel's facts' labels. */
  const card = () =>
    evaluate(`(() => {
      const panel = ${ROOT_}.querySelector("cells-panel"), lead = panel?.querySelector(".sp-modelled");
      const fields = (root) => Object.fromEntries([...root.querySelectorAll(".sp-modelled-fields > dt")].map((dt) => [dt.textContent, dt.nextElementSibling.querySelector("ul") ? [...dt.nextElementSibling.querySelectorAll("li")].map((li) => li.textContent) : dt.nextElementSibling.textContent]));
      const entries = [...(lead?.querySelectorAll(".sp-modelled-entry") ?? [])].map((entry) => ({ id: entry.dataset.entry, fields: fields(entry) }));
      const sides = [...(lead?.querySelectorAll(".sp-modelled-side") ?? [])].map((side) => ({ run: side.dataset.run, arm: side.querySelector(".sp-modelled-arm")?.textContent ?? null, fields: fields(side), none: side.querySelector(".sp-modelled-none")?.textContent ?? null }));
      return { first: lead?.firstElementChild?.className ?? null, firstWords: lead?.firstElementChild?.textContent ?? null, heading: lead?.querySelector("h3")?.textContent ?? null, none: lead?.querySelector(":scope > .sp-modelled-none")?.textContent ?? null, entries, sides, marked: lead?.querySelector(".sp-modelled-marked")?.textContent ?? null, whose: lead?.querySelector(".sp-run-whose")?.textContent ?? null, paired: lead?.dataset.paired ?? null, anchors: lead ? lead.querySelectorAll("a").length : -1, buttons: [...(lead?.querySelectorAll("button") ?? [])].map((button) => button.className.split(" ").find((name) => name.startsWith("sp-")) + ":" + button.textContent), facts: [...panel.querySelectorAll(".facts > dt")].map((dt) => dt.textContent), text: lead?.textContent ?? "" };
    })()`);
  /** Each run's own entries of how it is modelled, as its view holds them: { run: { id: entry } }. */
  const declared = () => evaluate(`Object.fromEntries(${LENS}.arms.map((arm) => [arm.run.id, Object.fromEntries((arm.run.view.detail?.physical_approximation ?? []).map((entry) => [entry.id, entry]))]))`);
  /** An entry's fields as the card must show them: each field the run gives, under its own name, as written. */
  const wanted = (entry) => Object.fromEntries([["says", "What it says"], ["model", "The model"], ["equations", "Its equations"], ["resolved", "What is resolved"], ["eliminated", "What is eliminated"], ["assumptions", "Its assumptions"], ["validity", "What it holds for"], ["evidence", "Its evidence"]].filter(([key]) => entry[key] !== undefined).map(([key, name]) => [name, entry[key]]));
  const outline = () => evaluate(`${LENS}.outline?.state() ?? null`);
  /** The screen point (CSS pixels) of an entity's place at the playhead: its frame's origin. */
  const screenOfEntity = (k, entity) =>
    evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[${k}], V3 = lens.root.position.constructor, rect = lens.stage.renderer.domElement.getBoundingClientRect(); lens.stage.scene.updateMatrixWorld(true); let at = null; arm.scene.group.traverse((node) => { if (at || !node.isInstancedMesh || typeof node.userData.pick !== "function") return; for (let i = 0; i < node.count && !at; i += 1) if (node.userData.pick({ object: node, instanceId: i }) === ${JSON.stringify(`spatial:`)} + arm.run.id + ":" + ${JSON.stringify(entity)}) { const m = new node.matrixWorld.constructor(); node.getMatrixAt(i, m); at = new V3().setFromMatrixPosition(m.premultiply(node.matrixWorld)); } }); if (!at) return null; const p = at.project(lens.stage.camera); return { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height }; })()`);
  /**
   * A fault planted in what a part's card says: each card the inspector describes is edited by `edit(stated, entry)`, the
   * second what the run's words say of an entry (its fields) and the first what its fields of step 8 give (its pieces, its
   * numbers, what it reads and sets); `unwrap` takes it away. Each is drawn again at once.
   */
  const wrap = (edit) => `(() => { const lens = ${LENS}, real = lens.inspector.find.bind(lens.inspector); lens.inspector.realFind = real; lens.inspector.find = (id) => { const found = real(id); if (!found || !found.describe) return found; const d = found.describe.bind(found); found.describe = () => { const said = d(); (said.modelled?.entries ?? []).forEach((entry, k) => said.stated?.[k] && (${edit})(said.stated[k], entry)); return said; }; return found; }; ${VIEWER}.renderPanel(); return true; })()`;
  const unwrap = `(() => { const lens = ${LENS}; lens.inspector.find = lens.inspector.realFind; ${VIEWER}.renderPanel(); return true; })()`;
  /** Every pixel the stage draws, summed: two sums, so that no two pictures that differ could easily give one. */
  const shot = () => evaluate(`(() => { const lens = ${LENS}, gl = lens.stage.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, out = new Uint8Array(w * h * 4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out); let a = 0, b = 0; for (let k = 0; k < out.length; k += 1) { a = (a + out[k]) % 4294967291; b = (b + a) % 4294967291; } return a + ":" + b; })()`);

  /**
   * What the card draws of the pieces, the numbers as it ran and what is read and set, entry by entry (a part's card) or
   * side by side (an entry's own card): each block's run (the part's, or its column's), its entry, its pieces (id, role,
   * whether drawn as held, the library's label and whose words, each press's target), its numbers (label, value, words,
   * source) and its picture (arrows, values with their track, place, number and words, and the words that it is no
   * account of cause).
   */
  const stated = () =>
    evaluate(`(() => {
      const lens = ${LENS}, lead = ${ROOT_}.querySelector("cells-panel .sp-modelled"), selected = ${VIEWER}.state.selected || "";
      if (!lead) return [];
      const partRun = /^spatial(?:-entry)?:([^:]+):/.exec(selected)?.[1] ?? null;
      const blocks = [...lead.querySelectorAll(".sp-modelled-entry, .sp-modelled-side")].filter((block) => !block.matches(".sp-modelled-side") || !block.querySelector(".sp-modelled-none"));
      return blocks.map((block) => {
        const entry = block.dataset.entry ?? block.querySelector(".sp-rs-component")?.dataset.entry ?? (/^spatial-entry:[^:]+:([^:@]+)/.exec(selected)?.[1] ?? null);
        const pieces = [...block.querySelectorAll(".sp-piece")].map((piece) => ({ id: piece.dataset.piece, role: piece.dataset.role, held: piece.dataset.held === "true", label: piece.querySelector(".sp-library-label")?.textContent ?? null, whose: piece.querySelector(".sp-library-whose")?.textContent ?? null, notHeld: piece.querySelector(".sp-piece-not-held")?.textContent ?? null, presses: [...piece.querySelectorAll("button")].map((button) => [button.className.split(" ").find((name) => name.startsWith("sp-")), button.dataset.target]) }));
        const numbers = [...block.querySelectorAll(".sp-numbers-list dd")].map((dd) => ({ id: dd.dataset.parameter, value: dd.dataset.value, label: dd.previousElementSibling.textContent, words: dd.querySelector(".sp-number-value").textContent, source: dd.querySelector(".sp-number-source").textContent }));
        const figure = block.querySelector(".sp-rs");
        const picture = figure ? { arrows: [...figure.querySelectorAll("[data-arrow]")].map((arrow) => [arrow.dataset.arrow, arrow.dataset.from, arrow.dataset.to]), values: [...figure.querySelectorAll("li")].map((item) => ({ kind: item.dataset.kind, id: item.dataset.id, place: item.dataset.place, value: item.querySelector(".sp-rs-value")?.dataset.value ?? "", words: item.querySelector(".sp-rs-value")?.textContent ?? "" })), time: figure.querySelector(".sp-rs-time")?.textContent ?? "", cause: figure.querySelector(".sp-rs-cause")?.textContent ?? "", presses: [...figure.querySelectorAll("button")].map((button) => button.dataset.target) } : null;
        return { run: block.dataset.run ?? partRun, entry, pieces, numbers, picture };
      });
    })()`);
  /**
   * The viewer's own Laws library, read from the page's scene: the ids it holds (each declared piece, each model, and each
   * row of a model that is no piece of the list, a fuel kind, with its model and its role in `rows`), its revision, and
   * each one's places on the Engine map the page draws (a row has none). The library's data moves at every engine refresh:
   * the rows hold the card to what it says now, never to a copy of it.
   */
  const library = () =>
    evaluate(`(() => {
      const v = ${VIEWER}, raw = v.model.raw.laws, drawn = (id) => { const part = v.model.get(id); return Boolean(part) && v.model.lensOf(part) === "engine"; };
      const held = {}, rows = {}, listed = new Set(raw.pieces.map((piece) => (piece.id.split("@")[0].includes(".") ? piece.id : "cells." + piece.id)));
      for (const piece of raw.pieces) if (piece.where === "declared" && piece.declared) held[piece.id] = [piece.box?.id, piece.declared.piece === "operator" ? "op." + piece.id : null].filter((id) => id && drawn(id));
      for (const model of raw.models) held[model.id] = (model.boxes ?? []).map((box) => box.id).filter(drawn);
      for (const model of raw.models) for (const row of model.declared.rows) if (row.role !== "inner model" && !listed.has(row.declared_id) && !Object.hasOwn(held, row.declared_id)) (held[row.declared_id] = []), (rows[row.declared_id] = { model: model.id, role: row.role });
      return { held, rows, revision: raw.stamp.manifest.revision };
    })()`);
  /** Whether every value on the pictures drawn now is the reader's own at the time shown, in its run, by its track's policy. */
  const valuesRead = () =>
    evaluate(`(() => {
      const lens = ${LENS}, out = [];
      for (const figure of ${ROOT_}.querySelectorAll("cells-panel .sp-rs")) {
        const block = figure.closest(".sp-modelled-side"), selected = ${VIEWER}.state.selected || "", runId = block?.dataset.run ?? /^spatial(?:-entry)?:([^:]+):/.exec(selected)?.[1];
        const arm = lens.arms.find((item) => item.run.id === runId), time = lens.timeOf(arm), side = lens.player.side;
        for (const item of figure.querySelectorAll("li[data-kind='track']")) {
          const cell = item.querySelector(".sp-rs-value"), place = item.dataset.place;
          if (place === "" || cell.dataset.value === "") continue;
          const read = arm.run.sample(item.dataset.id, time, side, { entity: /^[0-9]+$/.test(place) ? Number(place) : place });
          out.push({ run: runId, id: item.dataset.id, place, shown: Number(cell.dataset.value), read: read.value, ok: read.value === Number(cell.dataset.value) });
        }
      }
      return out;
    })()`);
  /** Whether each arrow drawn is one the package states: a `reads`, a `sets`, or a track one entry sets and another reads. */
  const arrowsStated = async () => {
    const blocks = await stated(), views = await declared();
    const bad = [];
    for (const block of blocks) {
      if (!block.picture) continue;
      const entries = Object.values(views[block.run] ?? {}), own = views[block.run]?.[block.entry] ?? {};
      for (const [way, from, to] of block.picture.arrows) {
        const ok = way === "read" ? to === block.entry && ((own.reads?.tracks ?? []).includes(from) || (own.reads?.fields ?? []).includes(from)) : way === "set" ? from === block.entry && ((own.sets?.tracks ?? []).includes(to) || (own.sets?.event_kinds ?? []).includes(to)) : way === "next" && (own.sets?.tracks ?? []).includes(from) && entries.some((other) => other.id === to && other.id !== block.entry && (other.reads?.tracks ?? []).includes(from));
        if (!ok) bad.push([block.run, block.entry, way, from, to]);
      }
      // And every stated read and set is drawn.
      for (const id of [...(own.reads?.tracks ?? []), ...(own.reads?.fields ?? [])]) if (!block.picture.arrows.some(([way, from]) => way === "read" && from === id)) bad.push([block.run, block.entry, "missing read", id]);
      for (const id of [...(own.sets?.tracks ?? []), ...(own.sets?.event_kinds ?? [])]) if (!block.picture.arrows.some(([way, , to]) => way === "set" && to === id)) bad.push([block.run, block.entry, "missing set", id]);
    }
    return bad;
  };
  /** Whether the pieces, numbers and pictures drawn are each the run's own, and the library's words where it holds a piece. */
  const piecesRead = async () => {
    const blocks = await stated(), views = await declared(), lib = await library(), manifest = await evaluate(`Object.fromEntries((${LENS}.pkg.manifest.parameters ?? []).map((item) => [item.parameter_id, item]))`);
    const bad = [];
    for (const block of blocks) {
      const own = views[block.run]?.[block.entry];
      if (!own) {
        bad.push(["no such entry", block.run, block.entry]);
        continue;
      }
      // The pieces: exactly the entry's own, in its order, each with its role; held where the library holds the id as written.
      if (!same(block.pieces.map((piece) => [piece.id, piece.role]), (own.pieces ?? []).map((piece) => [piece.id, piece.role]))) bad.push(["pieces", block.run, block.entry, block.pieces.map((piece) => piece.id)]);
      for (const piece of block.pieces) {
        const held = Object.hasOwn(lib.held, piece.id);
        if (piece.held !== held) bad.push(["held", piece.id, piece.held]);
        if (held && !(piece.label?.startsWith(piece.id) && piece.whose?.includes(lib.revision.slice(0, 12)) && piece.whose.includes("not the run's") && same(piece.presses, [["sp-piece-card", "laws:" + piece.id], ...lib.held[piece.id].map((place) => ["sp-piece-map", place])]))) bad.push(["library", piece]);
        if (!held && !(piece.notHeld?.includes("does not hold it") && !piece.label && !piece.presses.length)) bad.push(["not held", piece]);
      }
      // The numbers as it ran: exactly the entry's own, each with the manifest's label and unit and the entry's source.
      const numbers = (own.parameters ?? []).map((item) => ({ id: item.parameter_id, value: String(item.value), label: manifest[item.parameter_id]?.label, words: String(item.value) + (manifest[item.parameter_id]?.unit && manifest[item.parameter_id].unit !== "1" ? " " + manifest[item.parameter_id].unit : ""), source: " · from: " + item.source }));
      if (!same(block.numbers, numbers)) bad.push(["numbers", block.run, block.entry, block.numbers, numbers]);
      // A picture only where the entry states what it reads or sets, with the words that it is no account of cause.
      const states = Boolean(own.reads || own.sets);
      if (Boolean(block.picture) !== states || (block.picture && !block.picture.cause.includes("no account of cause"))) bad.push(["picture", block.run, block.entry]);
    }
    return bad;
  };

  // ---- 1. What can be pressed shows that it can: the pointer over the body outlines it on the card, by its own shapes'
  // instances only; let go, the picture is as it was; a press outlines what it chose (a touch's first press chooses).
  if (runs("outline")) {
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
  }

  // ---- 2. A part's card: how it is modelled first (its illustration before anything else), every field of each entry
  // that applies under its own name and as the run wrote it; then how it was recorded and drawn, its state, and what
  // of it is drawn for context last.
  if (runs("card")) {
    await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial:drag-1:shaft-0`);
    const shaft = await card(), runs_ = await declared();
    const fieldsRead = (said, run, of = runs_) => said.entries.length > 0 && said.entries.every((entry) => same(entry.fields, wanted(of[run][entry.id])));
    check("modelled: 2. a part's card says how it is modelled first, its illustration before anything, every field of each entry that applies under its own name, as the run wrote it", shaft.first === "sp-modelled-illustration" && shaft.heading === "How it is modelled" && same(shaft.entries.map((entry) => entry.id), ["invented", "speed-rule"]) && fieldsRead(shaft, "drag-1"), JSON.stringify({ first: shaft.first, entries: shaft.entries }));
    check("modelled: 2. then how it was recorded and how it is drawn, its state at the time shown, and what of it is drawn for context last", same(shaft.facts.slice(4, 7), ["How it was recorded", "How it is drawn", "Drawn as"]) && shaft.facts.at(-1).endsWith(": illustrations") && shaft.facts.includes("Angular speed"), JSON.stringify(shaft.facts));
    // Never a link or a name made from words: the card has no anchor, and each press opens the run's own entry, the next
    // component the package states, or a piece the run names in `pieces` that the viewer's library holds (turned: it held
    // that every press was an entry's own card or a body's tool).
    const wordsOnly = async () => {
      const said = await card(), blocks = await stated(), views = await declared(), lib = await library();
      const targets = await evaluate(`[...${ROOT_}.querySelectorAll("cells-panel .sp-modelled button")].map((button) => [button.className.split(" ").find((name) => name.startsWith("sp-")), button.dataset.target ?? null])`);
      const run = (await evaluate(`${VIEWER}.state.selected`)).split(":")[1], own = Object.values(views[run] ?? {});
      const named = new Set(blocks.flatMap((block) => (views[block.run]?.[block.entry]?.pieces ?? []).map((piece) => piece.id)));
      const ok = targets.every(([cls, target]) => {
        if (cls === "sp-modelled-open" || cls === "sp-rs-open") return own.some((entry) => target === `spatial-entry:${run}:${entry.id}` || target.startsWith(`spatial-entry:${run}:${entry.id}@`));
        if (cls === "sp-piece-card") return named.has(target.slice("laws:".length)) && Object.hasOwn(lib.held, target.slice("laws:".length));
        if (cls === "sp-piece-map") return Object.values(lib.held).some((places) => places.includes(target));
        return cls?.startsWith("sp-part-");
      });
      return said.anchors === 0 && ok && blocks.every((block) => block.pieces.every((piece) => (views[block.run]?.[block.entry]?.pieces ?? []).some((one) => one.id === piece.id)));
    };
    check("modelled: 2. the run's words are words: no anchor, and each press opens the run's own entry, the next component the package states, or a piece the run names in pieces and the viewer's library holds", await wordsOnly(), JSON.stringify((await card()).buttons));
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
    await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial:drag-1:body-0`);
    const illustrationFirst = async () => {
      const said = await card();
      return said.first === "sp-modelled-illustration" && said.firstWords.startsWith("Its shape is an illustration");
    };
    check("modelled: 2. a shape drawn as an illustration says so before anything of how the run models it", await illustrationFirst());
    await caught("an illustration's card that reads as a model of the run", illustrationFirst, `(() => { const lens = ${LENS}, real = lens.inspector.find.bind(lens.inspector); lens.inspector.realFind = real; lens.inspector.find = (id) => { const found = real(id); if (!found) return found; const d = found.describe.bind(found); found.describe = () => { const said = d(); said.modelled.illustration = null; return said; }; return found; }; ${VIEWER}.renderPanel(); return true; })()`, `(() => { const lens = ${LENS}; lens.inspector.find = lens.inspector.realFind; ${VIEWER}.renderPanel(); return true; })()`);
    // Pieces, numbers as it ran and what is read and set stand only where the package gives them (turned: it held that the
    // card had no row of them while the package gave none): `one-only` gives none of them and has none; the drive gives
    // all three, each as the package gives it.
    const blocks = await stated(), only = blocks.find((block) => block.entry === "one-only"), drive = blocks.find((block) => block.entry === "invented");
    check("modelled: 6. pieces, numbers as it ran and what is read and set stand only where the package gives them, each as it gives them", Boolean(only) && !only.pieces.length && !only.numbers.length && !only.picture && Boolean(drive) && drive.pieces.length === 1 && drive.numbers.length === 1 && Boolean(drive.picture) && (await piecesRead()).length === 0, JSON.stringify({ blocks, bad: await piecesRead() }));
    // A piece named in words alone (one-only's model names a piece the library holds) is no piece: none is drawn, and nothing presses to it.
    const fromWords = async () => (await stated()).every((block) => block.pieces.every((piece) => piece.id !== WORDED_PIECE)) &&!(await evaluate(`[...${ROOT_}.querySelectorAll("cells-panel .sp-modelled button")].some((button) => button.dataset.target === "laws:${WORDED_PIECE}")`)) && (await piecesRead()).length === 0;
    check("modelled: 6. a piece named in an entry's words alone, which the viewer's library holds, is no piece of the card: its words stand as written", Object.hasOwn((await library()).held, WORDED_PIECE) && (await fromWords()) && (await card()).entries.find((entry) => entry.id === "one-only")?.fields["The model"]?.endsWith(WORDED_PIECE), JSON.stringify(await stated()));
    await caught("a name made from an entry's words (its model's words read for an id, and looked up)", fromWords, wrap(`(stated, entry) => { const words = entry.fields.find(([name]) => name === "The model")?.[1] ?? "", named = /[a-z][a-z0-9_]*(?:\\.[a-z][a-z0-9_]*)+@[0-9]+/.exec(words); if (named) stated.pieces.push({ id: named[0], role: "kind", held: true, label: named[0], eyebrow: "Kinds · kind", plain: null, declares: [], card: "laws:" + named[0], places: [] }); }`), unwrap);
  }

  // ---- 3. What made the package, where the manifest says it in one of the recorder's three forms (the reader's
  // pkg.source()); anything else passed over. And beside the run's words on a part's card, what the run names as its source.
  if (runs("source")) {
    const madeOf = async (name) => {
      await open(`package=${name}&time=0`);
      return evaluate(`(() => { const found = ${ROOT_}.querySelector(".sp-made-from"); return found ? [found.dataset.form, found.textContent] : null; })()`);
    };
    const made = { snapshot: await madeOf(modelledPackage("snapshot")), producer: await madeOf(modelledPackage("producer")), odd: await madeOf(modelledPackage("odd")), engine: await madeOf(ROTOR) };
    check("modelled: 3. the card says what made the package in the recorder's three forms (a frozen snapshot, a checkout, a producer that ran no engine), and passes over anything else", made.snapshot?.[0] === "snapshot" && made.producer?.[0] === "producer" && made.producer[1].startsWith("Made by an invented producer at revision v0.1.2") && made.engine?.[0] === "checkout" && made.odd === null, JSON.stringify(made));
    await select("spatial:drag-1x:rotor");
    const whose = (await card()).whose, source = await evaluate(`${LENS}.pkg.source()`);
    check("modelled: 3. beside the run's own words a part's card says that they are the run's, and what the run names as its source, as the reader reads it", whose?.startsWith("The run's own words, as it wrote them. Made from a checkout") && source?.form === "checkout" && whose.includes(source.says.trim().replace(/\.$/, "")), JSON.stringify({ whose, source }));
  }

  // ---- 4. Three ways to a component: from the list of what the run models on the card, by each entry's label (a press
  // opens it and marks what it applies to; one of the whole run marks nothing, and says so), from the colour's legend, and
  // from a chart's series.
  if (runs("list")) {
    await open(`package=${modelledPackage("apart")}&time=1.25`);
    const listed = await evaluate(`[...${ROOT_}.querySelectorAll(".sp-models-list > li")].map((item) => [item.dataset.entry, item.textContent, item.querySelector("button").textContent])`);
    const labels = await evaluate(`Object.fromEntries(${LENS}.arms[0].run.view.detail.physical_approximation.map((entry) => [entry.id, entry.label ?? null]))`);
    check("modelled: 4. the list of what the run models names each entry by its label, else by its id", listed.length === 4 && listed.every(([id, , name]) => name === (labels[id] ?? id)) && listed[0][2] === "The invented drive", JSON.stringify({ listed, labels }));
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
  }

  // ---- 5. Two runs side by side: an entry's card sets each run's own entry of that id under its own name; an entry one
  // run alone states is that run's, and the other says it states none. Never the other's in its place.
  const sideRead = async (id = "speed-rule") => {
    const said = await card(), views = await declared(), labels = await evaluate(`Object.fromEntries(${LENS}.arms.map((arm) => [arm.run.id, arm.label]))`);
    return said.sides.length === 2 && said.sides.every((side) => side.arm === labels[side.run] && same(side.fields, wanted(views[side.run][id]))) && !same(said.sides[0].fields, said.sides[1].fields) && (await piecesRead()).length === 0;
  };
  const swap = `(() => { const lens = ${LENS}, real = lens.inspector.find.bind(lens.inspector); lens.inspector.realFind = real; lens.inspector.find = (id) => { const found = real(id); if (!found || !id.startsWith("spatial-entry:")) return found; const d = found.describe.bind(found); found.describe = () => { const said = d(), sides = said.modelled.sides; [sides[0].entry, sides[1].entry] = [sides[1].entry, sides[0].entry]; return said; }; return found; }; ${VIEWER}.renderPanel(); return true; })()`;
  const unswap = `(() => { const lens = ${LENS}; lens.inspector.find = lens.inspector.realFind; ${VIEWER}.renderPanel(); return true; })()`;
  if (runs("sides")) {
    await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial-entry:drag-1:speed-rule`);
    check("modelled: 5. in two runs an entry's card sets each run's own entry of that id side by side, each under its run's name, with its own pieces and numbers", await sideRead(), JSON.stringify({ sides: (await card()).sides, bad: await piecesRead() }));
    await caught("one run's entry shown under the other run's name", sideRead, swap, unswap);
    await select("spatial-entry:drag-1:one-only");
    const alone = await card();
    check("modelled: 5. an entry one run alone states is that run's: the other says it states none, and nothing of the first stands in its place", alone.sides[0].fields["What it says"] === "Invented words of drag-1 alone: the body is held still." && alone.sides[1].none?.startsWith("Drag 2 pN nm s/rad states no entry “one-only”") && Object.keys(alone.sides[1].fields).length === 0, JSON.stringify(alone.sides));
    await picture("spatial-modelled-sides");
  }

  // ---- 7. The address carries the part chosen and the time it was chosen at: a link opens the same card at that time.
  if (runs("address")) {
    await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial-entry:drag-1:speed-rule@shaft-0`);
    const link = await evaluate(`location.search`);
    await page("Page.navigate", { url: `${base}${link}&still=1` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
    const back = { selected: await evaluate(`${VIEWER}.state.selected`), time: await evaluate(`${LENS}.player.time`) };
    // The address written again once the link is open still says that time; a seek while paused moves it.
    await evaluate(`(${LENS}.onAddress?.(), true)`);
    const rewritten = await evaluate(`location.search`);
    await seek(1.5);
    const moved = await evaluate(`location.search`);
    check("modelled: 7. the address carries the entry chosen, the part it was opened from and the time: a link opens the same card at the same time, the address keeps it, and a seek while paused moves it", /select=spatial-entry%3Adrag-1%3Aspeed-rule%40shaft-0/.test(link) && /time=1\.25/.test(link) && back.selected === "spatial-entry:drag-1:speed-rule@shaft-0" && back.time === 1.25 && /time=1\.25/.test(rewritten) && /time=1\.5(&|$)/.test(moved), JSON.stringify({ link, back, rewritten, moved }));
  }

  // ---- 2a. A body among 32: its card charts each of its quantities by a press, a second body is added to a chart of
  // the first, each named by its body; the next and the one before among its type by a control and by the keyboard.
  if (runs("many")) {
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
  }

  // ---- 9. The engine's own run: its entry as the engine wrote it, each field under its own name, the model's words (which
  // name pieces of the engine) shown as words and no link; its two pieces, named in `pieces`, resolved in the viewer's own
  // Laws library: each by the library's label, with what it declares, said to be the library's at the revision it was
  // read at, a press away from its card there and its places on the Engine map; and its drag as it ran, with its source.
  if (runs("engine")) {
    await open(`package=${ROTOR}&time=1&select=spatial:drag-1x:rotor`);
    const rotor = await card(), rotorRuns = await declared();
    const fieldsRead = (said, run, of) => said.entries.length > 0 && said.entries.every((entry) => same(entry.fields, wanted(of[run][entry.id])));
    check("modelled: the engine's run: the rotor's card shows the entry the engine wrote, every field under its own name, its model's words as words", fieldsRead(rotor, "drag-1x", rotorRuns) && same(rotor.entries.map((entry) => entry.id), ["overdamped-rotor"]) && rotor.anchors === 0 && rotor.entries[0].fields["The model"] === rotorRuns["drag-1x"]["overdamped-rotor"].model, JSON.stringify(rotor.entries));
    const blocks = await stated(), lib = await library(), pieces = blocks[0]?.pieces ?? [];
    check("modelled: 5. the engine's run: its rotor's two pieces, named in pieces, are resolved in the viewer's own Laws library, each by the library's label with what it declares, said to be the library's at the revision it was read at, a press from its card there and its places on the Engine map", same(pieces.map((piece) => [piece.id, piece.role, piece.held]), [["cells.model.resolved_pump_tissue@3", "model"], ["cells.kind.transporter@1", "kind"]].map(([id, role]) => [id, role, Object.hasOwn(lib.held, id)])) && (await piecesRead()).length === 0, JSON.stringify({ pieces, revision: lib.revision, bad: await piecesRead() }));
    const numbers = blocks[0]?.numbers ?? [];
    check("modelled: 5. the engine's run: its drag as it ran, with the manifest's label and unit and the run's source, and no number of the library's", same(numbers.map((item) => [item.id, item.value, item.label, item.words]), [["drag_pN_nm_s_per_rad", "0.25", "Drag on the rotor", "0.25 pN nm s/rad"]]) && numbers[0].source.includes("The driver's own setting of the arm"), JSON.stringify(numbers));
    await picture("spatial-modelled-engine");
  }

  // ---- The library's words and numbers never pass for the run's; a piece not held never passes for one held (each a
  // fault planted on the engine's run, whose pieces the library holds, and on the driven shaft, whose it does not).
  if (runs("plants")) {
    await open(`package=${ROTOR}&time=1&select=spatial:drag-1x:rotor`);
    const runsOwn = async () => {
      const said = await card(), views = await declared();
      return said.entries.every((entry) => same(entry.fields, wanted(views["drag-1x"][entry.id]))) && (await piecesRead()).length === 0;
    };
    check("modelled: the library's words and numbers are the library's, each said so, and the run's words and numbers the run's", await runsOwn(), JSON.stringify(await piecesRead()));
    await caught("the library's words shown as the run's (a held piece's words in the entry's What it says)", runsOwn, wrap(`(stated, entry) => { const held = stated.pieces.find((piece) => piece.held); if (held) entry.fields = entry.fields.map(([name, value]) => [name, name === "What it says" ? held.plain : value]); }`), unwrap);
    await caught("the library's words with no word that they are the library's", runsOwn, `(() => { for (const note of ${ROOT_}.querySelectorAll("cells-panel .sp-library-whose")) note.remove(); return true; })()`, `(() => { ${VIEWER}.renderPanel(); return true; })()`);
    await caught("a number of the library's shown as the run's (the model's count of rows for the drag)", runsOwn, wrap(`(stated) => { const rows = stated.pieces.find((piece) => piece.held)?.declares.find(([name]) => name === "Rows")?.[1]; if (rows && stated.numbers[0]) stated.numbers[0] = { ...stated.numbers[0], value: Number(rows), text: String(rows) }; }`), unwrap);
    await open(`package=${MODELLED_PACKAGE}&time=1.25&select=spatial:drag-1:shaft-0`);
    const notHeld = async () => {
      const blocks = await stated();
      return blocks.some((block) => block.pieces.length) && blocks.every((block) => block.pieces.every((piece) => !piece.held && piece.notHeld?.startsWith("This viewer's Laws library does not hold it"))) && (await piecesRead()).length === 0;
    };
    check("modelled: a piece the viewer's library does not hold is shown as its id, with the words that this viewer's library does not hold it, and no press", await notHeld(), JSON.stringify(await stated()));
    await caught("a piece the library does not hold shown as if it did", notHeld, wrap(`(stated) => { stated.pieces = stated.pieces.map((piece) =>({ ...piece, held: true, label: piece.id, eyebrow: "A model · inner model", plain: null, declares: [], card: "laws:" + piece.id, places: [] })); }`), unwrap);
    // An arrow only where the package states one: what each component reads and sets, and the next that reads a track it sets.
    const arrowsOk = async () => (await stated()).some((block) => block.picture?.arrows.length) && (await arrowsStated()).length === 0;
    check("modelled: an arrow stands only where the package states one: what a component reads, what it sets, and the next component that reads a track it sets; with the words that it is no account of cause", (await arrowsOk()) && (await stated()).every((block) => !block.picture || block.picture.cause.startsWith("What the package states this component reads and sets")), JSON.stringify(await arrowsStated()));
    await caught("an arrow the package does not state (the rule's work read from its equations' words)", arrowsOk, wrap(`(stated) => { if (stated.id === "speed-rule" && stated.readsSets) { const work = stated.readsSets.sets.find((item) => item.id === "shaft-heat"); stated.readsSets.reads.push({ ...work, id: "shaft-work", label: "Work done on the shaft" }); } }`), unwrap);
    await picture("spatial-modelled-pieces");
  }

  // ---- A value on the picture of what is read and set is the recorded one at the time shown, by its track's own policy:
  // the reader's own call, and by hand from the fixture's rule (speed = torque / drag), at a saved sample, between two,
  // and at an event and just before it; it follows the playhead as it moves.
  if (runs("values")) {
    await open(`package=${MODELLED_PACKAGE}&time=1.25&select=spatial:drag-1:shaft-0`);
    const valuesOk = async () => {
      const found = await valuesRead();
      return found.length > 0 && found.every((item) => item.ok);
    };
    // By hand: the torque is 64 pN nm until 2 s and -64 from it, the speed the torque over the drag (1); just before the
    // reversal the speed's sample is missing from the run (the fixture's), and the picture says it has no value there.
    const byHand = async (torque, speed) => {
      const rule = (await stated()).find((block) => block.entry === "speed-rule")?.picture?.values ?? [];
      const of = (id) => rule.find((item) => item.id === id);
      return Number(of("shaft-torque")?.value) === torque && (speed === null ? of("shaft-speed")?.value === "" && of("shaft-speed").words === "No value" : Number(of("shaft-speed")?.value) === speed);
    };
    const at = [];
    for (const [time, side, torque, speed] of [[1.25, "at", 64, 64], [1.3, "at", 64, 64], [2, "before", 64, null], [2, "at", -64, -64]]) {
      await seek(time, side);
      at.push({ time, side, reader: await valuesOk(), hand: await byHand(torque, speed), words: (await stated()).find((block) => block.entry === "speed-rule")?.picture?.time });
    }
    check("modelled: each value on the picture of what is read and set is the reader's own at the time shown, and the fixture's rule's by hand (speed = torque / drag), at a saved sample, between two, just before an event (where the speed's sample is missing) and at it, following the playhead", at.every((item) => item.reader && item.hand) && at[2].words.includes("just before the event") && !at[3].words.includes("just before"), JSON.stringify({ at, values: await valuesRead() }));
    await caught("a value that is not the recorded one at the time shown (the picture left where it was drawn as the playhead moves)", async () => {
      await seek(2.5);
      const ok = await valuesOk();
      await seek(1.25);
      return ok && (await valuesOk());
    }, `(() => { const inspector = ${LENS}.inspector; inspector.realLive = inspector.readoutLive; inspector.readoutLive = () => {}; return true; })()`, `(() => { const inspector = ${LENS}.inspector; inspector.readoutLive = inspector.realLive; return true; })()`);
  }

  // ---- The whole picture's package: a body among 32 in a medium. Its card names each entry by its label; the response to
  // the level met reads the level this body met and sets its drive, each its own value, the drive read next by the turning
  // parts' entry; what the bodies take reads the field (no one value) and sets the field's samples and the exchange (no one
  // value) and this body's stock (its own). The list of what the run models by label.
  if (runs("medium")) {
    await open(`package=${MEDIUM}&time=0.53&select=spatial:swimming:body-3`);
    const blocks = await stated(), said = await card();
    const response = blocks.find((block) => block.entry === "response"), uptake = blocks.find((block) => block.entry === "uptake");
    const of = (block, id) => block?.picture?.values.find((item) => item.id === id);
    check("modelled: bodies in a medium: a body's card shows each entry that applies, by its label; what the response reads and sets is this body's own, each the reader's at the time shown, and the turning parts' entry reads the drive it sets", same(said.entries.map((entry) => entry.id), ["invented", "swimming", "response", "uptake"]) && of(response, "level-met")?.place === "3" && of(response, "drive-setting")?.place === "3" && response.picture.arrows.some(([way, from, to]) => way === "next" && from === "drive-setting" && to === "turning-parts") && (await valuesOk_()) && (await arrowsStated()).length === 0 && (await piecesRead()).length === 0, JSON.stringify({ blocks, bad: [await arrowsStated(), await piecesRead()] }));
    check("modelled: bodies in a medium: what the bodies take reads the field and sets its samples and the exchange, each said to have no one value, and this body's own stock", of(uptake, "level")?.kind === "field" && of(uptake, "level").words.startsWith("A value at each place") && of(uptake, "uptake")?.words.startsWith("Its rows") && of(uptake, "level-samples")?.words.startsWith("The field's saved samples") && of(uptake, "stock")?.place === "3" && of(uptake, "stock").value !== "", JSON.stringify(uptake));
    await picture("spatial-modelled-medium");
    await select(null);
    const listed = await evaluate(`[...${ROOT_}.querySelectorAll(".sp-models-list > li")].map((item) => [item.dataset.entry, item.querySelector("button").textContent])`);
    const labels = await evaluate(`Object.fromEntries(${LENS}.arms[0].run.view.detail.physical_approximation.map((entry) => [entry.id, entry.label ?? null]))`);
    check("modelled: bodies in a medium: the list of what the run models names each entry by its label, else its id", listed.length === Object.keys(labels).length && listed.every(([id, name]) => name === (labels[id] ?? id)), JSON.stringify(listed));
  }

  // ---- Two runs of a comparison of the kind `models`, as the reader pairs them (pkg.modelPairs): the entry's card sets the
  // two runs' entries of one id side by side, each under its run's name with its own pieces; an entry only one run has is
  // that run's alone; the list of what the runs model is the reader's pairing.
  if (runs("pairs")) {
    await open(`package=${COMPARED}&compare=two-models&time=0.5&select=spatial-entry:as-set-0:shaft-model@shaft-0`);
    await until(`${ROOT_}.querySelector("cells-panel .sp-modelled")?.dataset.paired === "two-models"`, 10000);
    const paired = await card(), arms = await evaluate(`${LENS}.arms.map((arm) => arm.run.id)`);
    check("modelled: two models: the entry's card sets the two runs' entries of one id side by side as the reader pairs them for the comparison, each under its run's name with its own pieces and numbers", paired.paired === "two-models" && same(arms, ["as-set-0", "with-inertia"]) && (await sideRead("shaft-model")) && (await arrowsStated()).length === 0 && same((await stated()).map((block) => [block.run, block.pieces.map((piece) => piece.id)]), [["as-set-0", ["example.model.shaft@1"]], ["with-inertia", ["example.model.shaft_with_inertia@1"]]]), JSON.stringify({ paired, arms, blocks: await stated() }));
    await caught("one run's entry shown under the other run's name, in two models", () => sideRead("shaft-model"), swap, unswap);
    await select("spatial-entry:with-inertia:inertia");
    await until(`${ROOT_}.querySelector("cells-panel .sp-modelled")?.dataset.paired === "two-models"`, 10000);
    const alone = await card();
    const listed = await evaluate(`(() => { const list = ${ROOT_}.querySelector(".sp-models"); return { paired: list?.dataset.paired ?? null, items: [...(list?.querySelectorAll(".sp-models-list > li") ?? [])].map((item) => [item.dataset.entry, item.textContent]) }; })()`);
    check("modelled: two models: an entry only one run has is that run's alone, and the list of what the runs model is the reader's pairing", alone.sides[0].none?.includes("states no entry “inertia”") && alone.sides[1].fields["What it says"]?.startsWith("Invented: the shaft's inertia") && listed.paired === "two-models" && same(listed.items.map(([id]) => id), ["invented", "shaft-model", "inertia"]) && listed.items[2][1].includes("states none of this id"), JSON.stringify({ alone: alone.sides, listed }));
    await picture("spatial-modelled-two-models");
  }

  // ---- The way back: a visit to the Laws library or the Engine map from a piece on a card returns, by the browser's own
  // back, to the same package, comparison, run, time and part, its card open again.
  if (runs("back")) {
    await open(`package=${ROTOR}&time=1.75&select=spatial:drag-1x:rotor`);
    const where = () => evaluate(`({ lens: ${VIEWER}.state.lens, selected: ${VIEWER}.state.selected, search: location.search, package: ${VIEWER}.state.package?.id ?? null })`);
    const shown = () => evaluate(`({ time: ${LENS}.player?.time ?? null, side: ${LENS}.player?.side ?? null, arms: ${LENS}.arms?.map((arm) => arm.run.id) ?? null, compare: ${LENS}.comparing?.id ?? null, lead: Boolean(${ROOT_}.querySelector("cells-panel .sp-modelled .sp-piece")) })`);
    /** Press a piece's door, wait for its view to show what it names, go back by the browser's own back, and say where it came back to. */
    const visit = async (piece, cls, target, lens) => {
      const before = { ...(await where()), ...(await shown()) };
      await evaluate(`${ROOT_}.querySelector('cells-panel .sp-piece[data-piece="${piece}"] .${cls}[data-target="${target}"]').click()`);
      const arrived = await until(`${VIEWER}.state.lens === "${lens}" && ${VIEWER}.state.selected === "${target}" && Boolean(${ROOT_}.querySelector("cells-panel h2")?.textContent)`, 30000);
      const there = { ...(await where()), heading: await evaluate(`${ROOT_}.querySelector("cells-panel h2")?.textContent ?? null`) };
      await evaluate(`(history.back(), true)`);
      const returned = await until(`${VIEWER}.state.lens === "experiments" && ${LENS}.id === "spatial" && ${VIEWER}.state.selected === "spatial:drag-1x:rotor" && Boolean(${ROOT_}.querySelector("cells-panel .sp-modelled .sp-piece"))`, 30000);
      await atRest();
      const back = { ...(await where()), ...(await shown()) };
      return { piece, cls, arrived, there, returned, before, back, same: back.package === before.package && back.selected === before.selected && back.time === before.time && back.side === before.side && same(back.arms, before.arms) && back.compare === before.compare };
    };
    // Each piece the run names that the library holds: its card, and its first place on the Engine map, as the library gives it now.
    const lib = await library(), doors = ["cells.kind.transporter@1", "cells.model.resolved_pump_tissue@3"].filter((piece) => Object.hasOwn(lib.held, piece)).flatMap((piece) => [[piece, "sp-piece-card", `laws:${piece}`, "laws"], ...lib.held[piece].slice(0, 1).map((place) => [piece, "sp-piece-map", place, "engine"])]);
    const visits = [];
    for (const [piece, cls, target, lens] of doors) visits.push(await visit(piece, cls, target, lens));
    const paused = visits[0]?.before ?? {}, keys = (search) => [...new URLSearchParams(search)].map(([key, value]) => `${key}=${value}`).sort().join("&");
    check("modelled: the way back: a visit from each piece to its card in the Laws library and to its place on the Engine map shows it there, and the browser's back returns to the same package, comparison, run, time and part, its card open, the address as it was", visits.length > 0 && visits.every((one) => one.arrived && one.returned && one.same && one.there.heading && keys(one.back.search) === keys(paused.search)) && paused.time === 1.75 && /compare=/.test(paused.search) && /time=1\.75/.test(paused.search), JSON.stringify(visits));
    // After a play: the playhead's own time is the one returned to, though no address was written while it played.
    await evaluate(`(${LENS}.player.play(), true)`);
    await until(`${LENS}.player.time > 2`, 10000);
    await evaluate(`(${LENS}.player.pause(), true)`);
    await atRest();
    const played = doors.length ? await visit(...doors[0]) : null;
    check("modelled: the way back after the run has played: the browser's back returns to the time the playhead stood at when the piece was pressed, its card open", Boolean(played) && played.arrived && played.returned && played.same && played.before.time > 2 && new RegExp(`time=${String(played.before.time).replace(".", "\\.")}(&|$)`).test(played.back.search), JSON.stringify(played));
  }

  // ---- On a phone's window in the dark theme: the card's lead, with its pieces, its numbers and its picture of what is
  // read and set, stands whole in the window; an entry's card's two runs' columns stack.
  if (runs("phone")) {
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    const fits = () => evaluate(`(() => { const lead = ${ROOT_}.querySelector("cells-panel .sp-modelled"); if (!lead) return null; lead.scrollIntoView({ block: "nearest" }); const box = lead.getBoundingClientRect(), inner = [...lead.querySelectorAll(".sp-piece, .sp-rs, .sp-numbers, .sp-modelled-side")].map((item) => item.getBoundingClientRect()), sides = [...lead.querySelectorAll(".sp-modelled-side")].map((side) => side.getBoundingClientRect()); return { inside: box.left >= 0 && box.right <= innerWidth && inner.every((one) => one.left >= box.left - 1 && one.right <= box.right + 1), stacked: sides.length < 2 || sides[1].top >= sides[0].bottom - 1, dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth, overflow: [...lead.querySelectorAll("*")].every((item) => item.scrollWidth <= item.getBoundingClientRect().width + 1 || getComputedStyle(item).overflowX !== "visible" || item.getBoundingClientRect().width === 0) }; })()`);
    await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial-entry:drag-1:speed-rule@shaft-0`);
    const narrow = await fits();
    await picture("spatial-modelled-phone");
    await open(`package=${ROTOR}&time=1&select=spatial:drag-1x:rotor`);
    const rotor = await fits();
    await picture("spatial-modelled-phone-pieces");
    check("modelled: on a phone's window in the dark theme, an entry's card with its pieces, numbers and picture of what is read and set, and the engine run's card with its library's pieces, stand in the window, two runs' columns one under the other", [narrow, rotor].every((said) => said && Object.values(said).every(Boolean)), JSON.stringify({ narrow, rotor }));
    await page("Emulation.setEmulatedMedia", { features: [] });
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  }

  // ---- The card follows the playhead whole: each fact that is a value at the time shown (its run time, its values, its
  // state, its life) is written again in place as the playhead moves, only where it changed, at most four times a second
  // while the run plays, the panel's scroll kept. By hand from the driven shaft's rule: its speed 64 rad/s until the torque
  // is reversed at 2 s, -64 until it is taken away at 3 s, then 0; the population's member 6 retired at 0.5 s.
  if (runs("follow")) {
    // The panel's body is what scrolls (src/ui/styles.js): its scroll is the visitor's place on the card.
    const factsNow = () => evaluate(`(() => { const body = ${ROOT_}.querySelector("cells-panel > .panel-body"), terms = [...body.querySelectorAll(":scope > .facts > dt")]; return { facts: Object.fromEntries(terms.map((dt) => [dt.textContent, dt.nextElementSibling.textContent])), inPlace: terms.length > 0 && terms.every((dt) => dt.nextElementSibling.dataset.drawn === "1"), lead: body.querySelector(".sp-modelled")?.dataset.drawn === "1", top: body.scrollTop }; })()`);
    /** Mark the facts and the lead as drawn, scroll the panel's body, and count from now the writes to each fact's words, by its label. */
    const watch = (top) => evaluate(`(() => { const body = ${ROOT_}.querySelector("cells-panel > .panel-body"), list = body.querySelector(":scope > .facts"), seen = { written: {}, times: [] }; for (const dd of list.querySelectorAll(":scope > dd")) dd.dataset.drawn = "1"; const lead = body.querySelector(".sp-modelled"); if (lead) lead.dataset.drawn = "1"; body.scrollTop = ${top}; window.cellsFactsSeen = seen; window.cellsFactsWatch?.disconnect(); window.cellsFactsWatch = new MutationObserver((records) => { for (const record of records) { const dd = (record.target.nodeType === 1 ? record.target : record.target.parentElement)?.closest("dd"), label = dd?.previousElementSibling?.textContent; if (!label) continue; seen.written[label] = (seen.written[label] ?? 0) + 1; if (label === "Run time") seen.times.push(performance.now()); } }); window.cellsFactsWatch.observe(list, { subtree: true, childList: true, characterData: true }); return body.scrollTop; })()`);
    const seen = () => evaluate(`(() => { window.cellsFactsWatch?.disconnect(); return window.cellsFactsSeen; })()`);
    /** Seek to a time, the facts watched: what they say then, whether each was written in place, and only those whose words changed. */
    const moved = async (time, side = "at") => {
      const before = await factsNow(), top = await watch(60);
      await seek(time, side);
      const after = await factsNow(), written = (await seen()).written;
      const changed = Object.keys(after.facts).filter((label) => after.facts[label] !== before.facts[label]).sort();
      return { after, top, changed, written, only: JSON.stringify(Object.keys(written).sort()) === JSON.stringify(changed) };
    };
    await open(`package=${MODELLED_PACKAGE}&time=1.25&select=spatial:drag-1:shaft-0`);
    const first = await factsNow(), later = await moved(2.5), last = await moved(3.25);
    const follows = (said, time, speed) => said.after.facts["Run time"] === `${time} s` && said.after.facts["Angular speed"]?.startsWith(`${speed} rad/s`) && said.after.inPlace && said.after.lead && said.after.top === said.top && said.only;
    check("modelled: the card follows the playhead whole: its run time and its values at the time shown are written again in place as it moves, only those whose words changed, the panel's scroll kept", first.facts["Angular speed"]?.startsWith("64 rad/s") && follows(later, 2.5, -64) && follows(last, 3.25, 0) && later.top > 0, JSON.stringify({ first: first.facts, later, last }));
    await caught("a fact left at the time the card was drawn", async () => {
      await seek(3.25);
      return follows(await moved(1.75), 1.75, 64);
    },`(() => { const inspector = ${LENS}.inspector; inspector.realFollow = inspector.followFacts; inspector.followFacts = () => {}; return true; })()`, `(() => { const inspector = ${LENS}.inspector; inspector.followFacts = inspector.realFollow; return true; })()`);
    // While the run plays, the run time is written at most four times a second, and the scroll stays where it was.
    await seek(0.25);
    await watch(60);
    const playing = await evaluate(`(async () => { const lens = ${LENS}; lens.player.play(); await new Promise((resolve) => setTimeout(resolve, 1500)); lens.player.pause(); const times = window.cellsFactsSeen.times, gaps = times.slice(1).map((t, k) => t - times[k]); return { writes: times.length, least: gaps.length ? Math.min(...gaps) : null, top: ${ROOT_}.querySelector("cells-panel > .panel-body").scrollTop }; })()`);
    await seen();
    check("modelled: while the run plays, the card's run time follows it, written at most four times a second, the panel's scroll kept", playing.writes >= 3 && playing.least >= 240 && playing.top === 60, JSON.stringify(playing));
    // An entry's own card follows too; and a member's life where it changes: member 6 retired at 0.5 s.
    await open(`package=${MODELLED_PACKAGE}&time=1.25&select=spatial-entry:drag-1:speed-rule@shaft-0`);
    const entry = await moved(2.5);
    await open(`package=populations&time=0.25&select=spatial:bodies-a:bodies:6`);
    const alive = await factsNow(), gone = await moved(0.75);
    check("modelled: an entry's card's run time follows the playhead, and a member's life where it changes: alive at 0.25 s, not alive at 0.75 s after its retirement at 0.5 s", entry.after.facts["Run time"] === "2.5 s" && entry.after.inPlace && entry.only && alive.facts["Its life in the run"]?.includes("· alive at the time shown") && gone.after.facts["Its life in the run"]?.includes("not alive at the time shown") && gone.after.facts["Run time"] === "0.75 s" && gone.after.top === gone.top, JSON.stringify({ entry: entry.after.facts, alive: alive.facts, gone }));
    // A row of a model with no piece of its own (a fuel kind) is said as the library says it, not as a piece not held. No
    // package names one: the engine run's entry is given one in the page, as a producer naming it would. The row is the
    // library's own, read from its data now (its id, its model and its role).
    await open(`package=${ROTOR}&time=1&select=spatial:drag-1x:rotor`);
    const [FUEL, fuelRow] = Object.entries((await library()).rows)[0] ?? [];
    if (!FUEL) check("modelled: the viewer's Laws library lists no row of a model with no piece of its own: there is none to show", true);
    else {
      await evaluate(`(() => { ${LENS}.arms[0].run.view.detail.physical_approximation[0].pieces.push({ id: "${FUEL}", role: "kind" }); ${VIEWER}.renderPanel(); return true; })()`);
      await atRest();
      const rowSaid = async () => {
        const piece = (await stated())[0]?.pieces.find((one) => one.id === FUEL);
        return Boolean(piece) && piece.held && piece.label === `${FUEL} · A row of ${fuelRow.model} · ${fuelRow.role}` && !piece.notHeld && same(piece.presses, [["sp-piece-card", `laws:${FUEL}`]]) && (await piecesRead()).length === 0;
      };
      check("modelled: a row of a model with no piece of its own (a fuel kind) is said as the library says it: a row of its model, in its role, a press from its card in the Laws library", await rowSaid(), JSON.stringify({ pieces: (await stated())[0]?.pieces, bad: await piecesRead() }));
      await caught("a row of a model with no piece of its own said as a piece not held", rowSaid, wrap(`(stated) => { stated.pieces = stated.pieces.map((piece) => (piece.id === "${FUEL}" ? { id: piece.id, role: piece.role, held: false } : piece)); }`), unwrap);
      await evaluate(`${ROOT_}.querySelector('cells-panel .sp-piece[data-piece="${FUEL}"] .sp-piece-card').click()`);
      const rowCard = await until(`${VIEWER}.state.lens === "laws" && ${VIEWER}.state.selected === "laws:${FUEL}" && (${ROOT_}.querySelector("cells-panel h2")?.textContent ?? "") === "${FUEL}"`, 30000);
      await evaluate(`(history.back(), true)`);
      const rowBack = await until(`${VIEWER}.state.lens === "experiments" && ${VIEWER}.state.selected === "spatial:drag-1x:rotor"`, 30000);
      check("modelled: the fuel kind's card in the Laws library is a press away, and the browser's back returns to the rotor's card", rowCard && rowBack);
      await evaluate(`(() => { ${LENS}.arms[0].run.view.detail.physical_approximation[0].pieces.pop(); ${VIEWER}.renderPanel(); return true; })()`);
    }
    // On a phone's window in the dark theme: the card follows in place, the sheet's scroll kept.
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    await open(`package=${MODELLED_PACKAGE}&time=1.25&select=spatial:drag-1:shaft-0`);
    const phone = await moved(2.5);
    await picture("spatial-modelled-follow-phone");
    check("modelled: on a phone's window in the dark theme the card follows the playhead in place, its scroll kept", follows(phone, 2.5, -64) && (await evaluate(`matchMedia("(prefers-color-scheme: dark)").matches`)), JSON.stringify(phone));
    await page("Emulation.setEmulatedMedia", { features: [] });
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  }

  async function valuesOk_() {
    const found = await valuesRead();
    return found.length > 0 && found.every((item) => item.ok);
  }
}
