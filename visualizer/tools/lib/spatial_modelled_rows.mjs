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
// The owner's sentence, whole ("motor"): on medium-taxon (bodies-in-medium, each entry naming the organism of the viewer's
// own file: tools/lib/spatial_body_packages.mjs), the run paused, a real press on a motor, and the card that opens read
// against the reader's own calls (`run.modelledBy`, `run.physical()`, `pkg.source()`), the playhead's time and the turning
// part's state; what the picture draws at its foot, against the model's own machine and its parts; the door to the
// viewer's Machines side, read from the page's own catalogue, and the browser's back; and on medium-displays, the rate
// placed at the motor. The packages are served under those names by the check (TAXON, DISPLAYS).
//
// `t.only`, where given, is a list of the sections to run (SECTIONS), for a run of some rows alone; the check runs all.
// `t.throttle`, where given, is the protocol's CPU throttle a run of these rows set on the page throughout (none: 1).

import { MEDIUM_PACKAGE, MODELLED_PACKAGE, WORDED_PIECE, modelledPackage } from "./spatial_modelled_packages.mjs";
import { STATUS, seconds } from "../../src/lenses/spatial_words.js";
import { pageId as machinePageId } from "../../src/lenses/machines_data.js";
import { motorPress } from "./spatial_bodies_rows.mjs";
import { seenRow } from "./seen_text.mjs";

/** How the card's line of what made a package begins, in each of the recorder's three forms (spatial_modelled.js, sourceWords). */
const SOURCE_LEADS = Object.freeze({ snapshot: "Made from a frozen snapshot of revision", checkout: "Made from a checkout", producer: "Made by" });
/** What the card's words must name of a source the reader reads (pkg.source()), in its own form: a checkout's own words; a
 * snapshot's revision (its first twelve figures) and name; a producer's name and revision. */
const sourceNamed = (source) => (!source ? "The package names what made it in none of the recorder's three forms." : source.form === "checkout" ? source.says.trim().replace(/\.$/, "") : source.form === "snapshot" ? `revision ${source.git_revision.slice(0, 12)}, “${source.snapshot_name}”` : `${source.name} at revision ${source.revision}`);

export const SECTIONS = Object.freeze(["outline", "card", "source", "list", "sides", "address", "many", "engine", "plants", "values", "medium", "pairs", "back", "phone", "follow", "motor"]);

/** Run the rows. `t` is what the check gives: { page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, ROTOR, MEDIUM, COMPARED, TAXON, DISPLAYS }. */
export async function modelledRows(t) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, ROTOR, MEDIUM = MEDIUM_PACKAGE, COMPARED = "comparisons", TAXON = "medium-taxon", DISPLAYS = "medium-displays" } = t;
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
  /**
   * Whether the card's lead stands whole in the window (on a phone's): each block of it inside it (its pieces, its pictures
   * of what is read and set, its numbers, its two runs' columns, a turning part's state and what is drawn at its foot),
   * two runs' columns one under the other, nothing wider than its box, and the page no wider than the window.
   */
  const fits = () => evaluate(`(() => { const lead = ${ROOT_}.querySelector("cells-panel .sp-modelled"); if (!lead) return null; lead.scrollIntoView({ block: "nearest" }); const box = lead.getBoundingClientRect(), inner = [...lead.querySelectorAll(".sp-piece, .sp-rs, .sp-numbers, .sp-modelled-side, .sp-turning, .sp-ts-list dd, .sp-motor, .sp-motor-door")].map((item) => item.getBoundingClientRect()), sides = [...lead.querySelectorAll(".sp-modelled-side")].map((side) => side.getBoundingClientRect()); return { inside: box.left >= 0 && box.right <= innerWidth && inner.every((one) => one.left >= box.left - 1 && one.right <= box.right + 1), stacked: sides.length < 2 || sides[1].top >= sides[0].bottom - 1, dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth, overflow: [...lead.querySelectorAll("*")].every((item) => item.scrollWidth <= item.getBoundingClientRect().width + 1 || getComputedStyle(item).overflowX !== "visible" || item.getBoundingClientRect().width === 0) }; })()`);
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
    // An event's own line on the run's card offers "How it is modelled" where an entry models what the event names: an
    // entry that applies, by the reader (run.modelledBy), to one of its entities by name, by a track or a shape of it, or
    // to a track the event breaks or keeps; never an entry of the whole run, which speaks of every event alike. A press on
    // it opens that entry's card; a press on the line itself still goes to the event's time, as a press on its mark on the
    // timeline does (the timeline is the time's).
    await open(`package=${modelledPackage("apart")}&time=1.25`);
    const eventLines = () =>
      evaluate(`(() => {
        // In each run shown that records the event (by its id), in the arms' order.
        const wantedOf = (run, event) => {
          const named = new Set();
          for (const entity of event.entity_ids ?? []) if (run.entities.has(entity)) for (const why of run.modelledBy(entity)) if (!why.run) named.add(why.entry.id);
          const tracks = (event.continuity ?? []).map((item) => item.track_id);
          for (const kept of run.physical()) if (Array.isArray(kept.entry.applies_to?.tracks) && kept.entry.applies_to.tracks.some((id) => tracks.includes(id))) named.add(kept.id);
          return run.physical().map((kept) => kept.id).filter((id) => named.has(id)).map((id) => run.id + "/" + id);
        };
        return [...${ROOT_}.querySelectorAll(".sp-event-row")].map((row) => {
          const id = row.dataset.event, wanted = ${LENS}.arms.flatMap((arm) => { const event = arm.run.events.find((one) => one.event_id === id); return event ? wantedOf(arm.run, event) : []; });
          return { id, wanted, shown: [...row.querySelectorAll(".sp-event-modelled")].map((button) => button.dataset.run + "/" + button.dataset.entry) };
        });
      })()`);
    const eventsHeld = async () => {
      const lines = await eventLines();
      return lines.length > 0 && lines.some((line) => line.wanted.length > 0) && lines.every((line) => same(line.shown, line.wanted));
    };
    check("modelled: an event's line on the run's card offers how it is modelled, from each entry that models what the event names and from no entry of the whole run", await eventsHeld(), JSON.stringify(await eventLines()));
    await caught("an entry of the whole run offered on every event's line", eventsHeld, `(() => { const card = ${LENS}.card; card.realModelled = card.eventModelled; card.eventModelled = function (event) { const more = this.realModelled(event), run = ${LENS}.arms[0].run, all = run.physical().filter((kept) => kept.entry.applies_to === "run"); return [...more, ...all.map((kept) => { const b = document.createElement("button"); b.className = "link-button sp-event-modelled"; b.dataset.entry = kept.id; b.dataset.run = run.id; b.textContent = "How it is modelled: " + kept.id; return b; })]; }; ${VIEWER}.renderPanel(); ${LENS}.onChrome?.(); return true; })()`, `(() => { const card = ${LENS}.card; card.eventModelled = card.realModelled; ${VIEWER}.renderPanel(); ${LENS}.onChrome?.(); return true; })()`);
    const firstModelled = (await eventLines()).find((line) => line.wanted.length), [firstRun, firstEntry] = (firstModelled?.wanted[0] ?? "/").split("/");
    await evaluate(`${ROOT_}.querySelector('.sp-event-row .sp-event-modelled[data-run="${firstRun}"][data-entry="${firstEntry}"]')?.click()`);
    await atRest();
    const opened = await evaluate(`${VIEWER}.state.selected`);
    await evaluate(`${ROOT_}.querySelector(".sp-event-row .sp-event-go")?.click()`);
    await atRest();
    const went = await evaluate(`({ time: ${LENS}.player.time, first: ${LENS}.arms[0].run.events.find((event) => event.timing.kind === "exact")?.time ?? null })`);
    check("modelled: a press on how an event is modelled opens that entry's card; a press on the event's line still goes to its time", typeof opened === "string" && Boolean(firstEntry) && opened.startsWith(`spatial-entry:${firstRun}:${firstEntry}`) && went.first !== null && went.time === went.first, JSON.stringify({ opened, went }));
  }

  // ---- 3. What made the package, where the manifest says it in one of the recorder's three forms (the reader's
  // pkg.source()); anything else passed over. And beside the run's words on a part's card, what the run names as its source.
  // The three forms from the three invented variants; the engine's rotor in whichever form its manifest states (a
  // checkout's while the lane's stand-in stood, a frozen snapshot's since the lead recorded it at revision 2.0's
  // promotion): the card's form and words are what the reader reads from the manifest, never a form fixed here.
  if (runs("source")) {
    /** The card's line of what made the package ([form, words], or null) and the reader's pkg.source() of its manifest, asked
     * of the reader's own call (the prototype's), so that a source given to the page's package is never the judge's. */
    const madeNow = () => evaluate(`(() => { const found = ${ROOT_}.querySelector(".sp-made-from"), pkg = ${LENS}.pkg; return { card: found ? [found.dataset.form, found.textContent] : null, source: Object.getPrototypeOf(pkg).source.call(pkg) }; })()`);
    const madeOf = async (name) => {
      await open(`package=${name}&time=0`);
      return madeNow();
    };
    /** The card's line holds the form the reader reads, begins as that form's words begin and names what they name; none where none is read. */
    const heldTo = (made) => (made.source ? made.card?.[0] === made.source.form && made.card[1].startsWith(SOURCE_LEADS[made.source.form]) && made.card[1].includes(sourceNamed(made.source)) : made.card === null);
    const made = {};
    for (const name of ["snapshot", "checkout", "producer", "odd"]) made[name] = await madeOf(modelledPackage(name));
    made.engine = await madeOf(ROTOR);
    check("modelled: 3. the card says what made the package in the recorder's three forms (a frozen snapshot, a checkout, a producer that ran no engine), and passes over anything else", ["snapshot", "checkout", "producer"].every((form) => made[form].source?.form === form) && made.odd.source === null && Object.values(made).every(heldTo) && made.producer.card[1].startsWith("Made by an invented producer at revision v0.1.2") && made.checkout.card[1].includes("not from a frozen snapshot") && ["snapshot", "checkout"].includes(made.engine.source?.form), JSON.stringify(made));
    // Planted: the page's package said to have been made in the other of the engine's two forms than its manifest states
    // (a source given to the page's package alone, the card made again): found.
    const other = made.engine.source?.form === "snapshot" ? { form: "checkout", says: "Made from a checkout, planted." } : { form: "snapshot", git_revision: "0".repeat(40), clean: true, patch_sha256: "0".repeat(64), snapshot_manifest_sha256: "0".repeat(64), snapshot_name: "planted" };
    await caught("the engine's run said to have been made in a form its manifest does not state", async () => heldTo(await madeNow()), `(() => { const pkg = ${LENS}.pkg; pkg.source = () => (${JSON.stringify(other)}); ${VIEWER}.renderChrome(); return true; })()`, `(() => { delete ${LENS}.pkg.source; ${VIEWER}.renderChrome(); return true; })()`);
    await select("spatial:drag-1x:rotor");
    const whose = (await card()).whose, source = await evaluate(`(() => { const pkg = ${LENS}.pkg; return Object.getPrototypeOf(pkg).source.call(pkg); })()`);
    check("modelled: 3. beside the run's own words a part's card says that they are the run's, and what the run names as its source, as the reader reads it", Boolean(source) && whose?.startsWith(`The run's own words, as it wrote them. ${SOURCE_LEADS[source.form]}`) && whose.includes(sourceNamed(source)), JSON.stringify({ whose, source }));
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
    await seenRow({ check, evaluate, where: "how a part is modelled, its pieces", plant: false });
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
    await open(`package=${modelledPackage("apart")}&time=1.25&select=spatial-entry:drag-1:speed-rule@shaft-0`);
    const narrow = await fits();
    await picture("spatial-modelled-phone");
    await open(`package=${ROTOR}&time=1&select=spatial:drag-1x:rotor`);
    const rotor = await fits();
    await picture("spatial-modelled-phone-pieces");
    check("modelled: on a phone's window in the dark theme, an entry's card with its pieces, numbers and picture of what is read and set, and the engine run's card with its library's pieces, stand in the window, two runs' columns one under the other", [narrow, rotor].every((said) => said && Object.values(said).every(Boolean)), JSON.stringify({ narrow, rotor }));
    // And the run's card's events (section 18.4): each press on how an event is modelled stands whole in the window and
    // inside the card, none cut at its side. On a phone the card is folded until its head is pressed.
    await open(`package=${modelledPackage("apart")}&time=1.25`);
    await evaluate(`${ROOT_}.querySelector(".view-toggle").click()`);
    await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    await atRest();
    const eventsNarrow = await evaluate(`(() => {
      const rows = [...${ROOT_}.querySelectorAll(".sp-event-row")], presses = rows.flatMap((row) => [...row.querySelectorAll(".sp-event-modelled")]);
      const inside = presses.map((press) => {
        press.scrollIntoView({ block: "nearest" });
        const r = press.getBoundingClientRect(), card = press.closest(".sp-controls")?.getBoundingClientRect();
        return r.width > 0 && r.left >= 0 && r.right <= innerWidth && Boolean(card) && r.left >= card.left - 0.5 && r.right <= card.right + 0.5;
      });
      return { rows: rows.length, presses: presses.length, inside: inside.filter(Boolean).length, dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: innerWidth };
    })()`);
    await picture("spatial-modelled-phone-events");
    check("modelled: on a phone's window in the dark theme, each event's press on how it is modelled stands whole in the window, inside the run's card", eventsNarrow.presses > 0 && eventsNarrow.inside === eventsNarrow.presses && eventsNarrow.dark && eventsNarrow.wide === 390, JSON.stringify(eventsNarrow));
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
    // While the run plays, the run time is written at most four times a second, and the scroll stays where it was. Each
    // write is timed where it is made (the run time's words given a setter of their own that notes the time and writes
    // through), not where the observer hears of it after the rest of the frame's work; every write the observer hears went
    // through it. (Turned on 10 December 2026: timed by the observer, it read 230 ms between two writes, with the machine's
    // processors busy, where the page timed its quarter second from the start of its writing: section 18.21.) And it follows
    // the frames the page draws, whatever their pace: every frame that begins a third of a second or more after the end of
    // the page's last writing (its own quarter second's start: the card's `live.written`) and moves the time shown writes
    // (none is missed), where before three writes were asked of every play of 1.5 s, which a page starved of frames (two
    // frames 1,730 ms apart, under the throttle with the card busy) cannot give (turned on 11 December 2026: section 18.23).
    const playOnce = async () => {
      await seek(0.25);
      await watch(60);
      const said = await evaluate(`(async () => {
        const lens = ${LENS}, body = ${ROOT_}.querySelector("cells-panel > .panel-body"), dd = [...body.querySelectorAll(":scope > .facts > dt")].find((dt) => dt.textContent === "Run time")?.nextElementSibling;
        if (!dd) return { writes: 0, heard: 0, least: null, top: body.scrollTop };
        const made = [], frames = [], words = Object.getOwnPropertyDescriptor(Node.prototype, "textContent");
        Object.defineProperty(dd, "textContent", { configurable: true, get() { return words.get.call(this); }, set(value) { made.push(performance.now()); words.set.call(this, value); } });
        let watching = true;
        // Each frame by the time it began (the animation frame's own time, before any of its callbacks ran), with the end of
        // the page's last writing and the player's time as it began.
        const frame = (began) => watching && (frames.push({ began, written: lens.inspector?.live?.written ?? -Infinity, time: lens.player.time }), requestAnimationFrame(frame));
        lens.player.play();
        requestAnimationFrame(frame);
        await new Promise((resolve) => setTimeout(resolve, 1500));
        watching = false;
        // The writes made while it played, taken before the pause (whose own write, made at once, the observer hears later).
        const played = made.slice(), heard = window.cellsFactsSeen.times.length;
        lens.player.pause();
        delete dd.textContent;
        const gaps = played.slice(1).map((t, k) => t - played[k]);
        // A frame missed: one that began a third of a second or more after the end of the page's last writing and moved the
        // time shown, with no write before the next frame began.
        let missed = 0;
        for (let k = 0; k + 1 < frames.length; k += 1) {
          const one = frames[k], next = frames[k + 1];
          if (one.began - one.written >= 333 && next.time !== one.time && !played.some((at) => at >= one.began && at < next.began)) missed += 1;
        }
        return { writes: played.length, heard, least: gaps.length ? Math.min(...gaps) : null, top: body.scrollTop, frames: frames.length, missed };
      })()`);
      await seen();
      return said;
    };
    const playingOk = (said) => said.frames >= 2 && said.writes >= 1 && said.missed === 0 && said.heard === said.writes && (said.least === null || said.least >= 240) && said.top === 60;
    const playing = await playOnce();
    check("modelled: while the run plays, the card's run time follows it, written at most four times a second (each write timed where it is made), the panel's scroll kept", playingOk(playing), JSON.stringify(playing));
    await caught("the card's run time written at every drawn frame while the run plays (no quarter second kept)", async () => playingOk(await playOnce()), `(() => { const inspector = ${LENS}.inspector; inspector.realReadout = inspector.readoutLive; inspector.readoutLive = function () { if (this.live) this.live.written = -Infinity; return this.realReadout(); }; return true; })()`, `(() => { const inspector = ${LENS}.inspector; inspector.readoutLive = inspector.realReadout; return true; })()`);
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
    // Where the library no longer lists such a row, the row fails and is not passed holding nothing (choose another it lists).
    if (!FUEL) check("modelled: a row of a model with no piece of its own (a fuel kind) is said as the library says it: the viewer's Laws library lists none to hold it on", false);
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

  // ---- The owner's sentence, whole: "I'd like to be able to be looking at the replay in pause mode then click on different
  // parts like the flagella motor and see how it's modelled." On medium-taxon, the run played and paused, a real press on
  // a motor opens its turning part's card (never its body's), read against the reader's own calls at the playhead's time,
  // with the part's state then and what the picture draws at its foot; the door to the viewer's Machines side and the
  // browser's back; each "never draw" of the card's side with a fault planted.
  if (runs("motor")) {
    const RUN = "swimming"; // the package's own run (bodies-in-medium)
    const partId = (part) => `spatial:${RUN}:${part}`;
    /** A real pointer's press at a point of the page (its pixels): moved there, pressed and let go, as a visitor's mouse. */
    const pointer = async (at) => {
      for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    };
    /**
     * The card drawn now, read against the reader's own calls in the page: the entries `run.modelledBy` names for the part,
     * each as `run.physical()` keeps it (its words, its pieces, its numbers as it ran, each with its declaration's label and
     * its source); `pkg.source()`; the playhead's own time and side; the part as its body's entry binds it
     * (`run.bodyModels()`: its phase track, its state track, what the entry places at its motor), and each line of its state
     * drawn with the reader's own sample at that time; the model's machine and the parts it draws at this foot; and the
     * page's own Machines catalogue's kind of that machine.
     */
    const ownersCard = () =>
      evaluate(`(() => {
        const v = ${VIEWER}, lens = ${LENS}, arm = lens.arms[0], run = arm.run, panel = ${ROOT_}.querySelector("cells-panel"), lead = panel?.querySelector(".sp-modelled");
        const selected = v.state.selected || "", part = /^spatial:[^:]+:(.+)$/.exec(selected)?.[1] ?? null, time = lens.timeOf(arm), side = lens.player.side;
        const facts = Object.fromEntries([...(panel?.querySelectorAll(".facts > dt") ?? [])].map((dt) => [dt.textContent, dt.nextElementSibling.textContent]));
        const fields = (root) => Object.fromEntries([...root.querySelectorAll(".sp-modelled-fields > dt")].map((dt) => [dt.textContent, dt.nextElementSibling.querySelector("ul") ? [...dt.nextElementSibling.querySelectorAll("li")].map((li) => li.textContent) : dt.nextElementSibling.textContent]));
        const shown = [...(lead?.querySelectorAll(".sp-modelled-entry") ?? [])].map((block) => ({ id: block.dataset.entry, fields: fields(block), pieces: [...block.querySelectorAll(".sp-piece")].map((piece) => [piece.dataset.piece, piece.dataset.role]), numbers: [...block.querySelectorAll(".sp-numbers-list dd")].map((dd) => [dd.dataset.parameter, dd.dataset.value, dd.previousElementSibling.textContent, dd.querySelector(".sp-number-source").textContent]) }));
        const applies = new Set(part && run.entities.has(part) ? run.modelledBy(part).map((item) => item.entry.id) : []);
        const expected = run.physical().filter((kept) => applies.has(kept.id)).map((kept) => ({ id: kept.id, entry: kept.entry, pieces: kept.pieces.map((piece) => [piece.id, piece.role]), numbers: kept.parameters.map((item) => [item.parameter_id, String(item.value), item.declaration?.label ?? item.parameter_id, " · from: " + item.source]) }));
        const entry = part ? run.bodyModels().find((one) => one.turning.some((item) => item.entity === part)) ?? null : null, bound = entry?.turning.find((item) => item.entity === part) ?? null;
        const placeIn = (id) => { const track = run.tracks.get(id); return String(track.entities.length === 1 ? 0 : track.entities.indexOf(part)); };
        const lines = bound ? [["angle", run.frames.get(bound.frame).frame.phase_attachment.track_id], ...(bound.state ? [["state", bound.state]] : []), ...entry.places.filter((item) => item.place === "motor" && run.tracks.get(item.track)?.entities?.includes(part)).map((item) => ["motor", item.track])].map(([role, id]) => [role, id, placeIn(id)]) : [];
        const state = [...(lead?.querySelectorAll(".sp-ts-list dd") ?? [])].map((dd) => { const sample = run.sample(dd.dataset.track, time, side, { entity: Number(dd.dataset.place) }); return { role: dd.dataset.role, track: dd.dataset.track, place: dd.dataset.place, value: dd.querySelector(".sp-ts-value").dataset.value, words: dd.querySelector(".sp-ts-value").textContent, how: dd.querySelector(".sp-ts-how").textContent, read: { value: sample.value ?? null, status: sample.status, sampleTime: sample.sampleTime ?? null } }; });
        const model = lens.bodies.of(arm)?.model ?? null, machine = model?.machine ?? null, motor = lead?.querySelector(".sp-motor"), door = motor?.querySelector(".sp-motor-door");
        const kind = machine ? ((v.model.raw.catalogue?.kinds ?? []).find((item) => item.id === machine.id && item.machine_file && (item.species ?? []).includes(machine.species?.id)) ?? null) : null;
        return {
          forms: Boolean(model?.filament),
          selected, part, label: part ? (run.entities.get(part)?.label ?? null) : null, heading: panel?.querySelector("h2")?.textContent ?? null, playing: lens.player.playing, time, side, runTime: facts["Run time"] ?? null,
          shown, expected, whose: lead?.querySelector(".sp-run-whose")?.textContent ?? null, source: lens.pkg.source(),
          turning: lead?.querySelector(".sp-turning")?.dataset.entity ?? null, stateTime: lead?.querySelector(".sp-ts-time")?.textContent ?? null, stateWhose: lead?.querySelector(".sp-turning-whose")?.textContent ?? null, lines, state,
          machine: machine ? { id: machine.id, label: machine.label, species: machine.species, drawn: machine.drawn, why: machine.why ?? null, file: machine.file, taxon: machine.taxon ?? null } : null, parts: machine?.drawn && part ? model.motorParts(part) : null,
          motor: motor ? { drawn: motor.dataset.drawn, whose: motor.querySelector(".sp-motor-whose")?.textContent ?? null, none: motor.querySelector(".sp-motor-none")?.textContent ?? null, turning: [...motor.querySelectorAll('[data-parts="turning"] li')].map((li) => li.textContent), still: [...motor.querySelectorAll('[data-parts="still"] li')].map((li) => li.textContent) } : null,
          door: door ? { target: door.dataset.target, entry: door.dataset.entry ?? null, words: door.textContent } : null, kind: kind?.id ?? null,
        };
      })()`);
    /** What of the card is not the reader's: its entries (each as run.physical() keeps it), whose words they are, and the time shown. */
    const entriesBad = (said) => {
      const bad = [], source = said.source;
      if (!said.part || said.heading !== said.label || said.turning !== said.part) bad.push(["not the turning part's card", said.selected, said.heading, said.turning]);
      if (!said.expected.length || !same(said.shown.map((one) => one.id), said.expected.map((one) => one.id))) bad.push(["entries", said.shown.map((one) => one.id), said.expected.map((one) => one.id)]);
      for (const one of said.expected) {
        const block = said.shown.find((item) => item.id === one.id);
        if (!block || !same(block.fields, wanted(one.entry)) || !same(block.pieces, one.pieces) || !same(block.numbers, one.numbers)) bad.push(["entry", one.id, block?.numbers, one.numbers]);
      }
      const named = sourceNamed(source);
      if (!said.whose?.startsWith("The run's own words, as it wrote them.") || !said.whose.includes(named)) bad.push(["whose", said.whose]);
      const when = `${seconds(said.time)}${said.side === "before" ? ", just before the event" : ""}`;
      if (said.runTime !== when || said.stateTime !== `At ${when}, the time shown:`) bad.push(["time", said.runTime, said.stateTime, when]);
      return bad;
    };
    /** What of the part's state drawn is not the reader's: each line its entry binds, in order, each value the reader's sample at the time shown with how it was got. */
    // Where the model draws its threads in their forms (VIEWER_AND_PACKAGER.md, section 19.6), the run's lines are followed
    // by two more: the motor's sense read from the part's angle (its track the angle's; the run's, read by the picture)
    // and the thread's form (the picture's own). They are no sample of a track, and are judged by rows 15 to 17 of the
    // bodies (tools/lib/spatial_forms_rows.mjs); here, that they stand after the run's lines, and only where the model has the forms.
    const FORMS_LINES = new Set(["sense", "form"]);
    const stateBad = (said) => {
      const bad = [], own = said.state.filter((line) => !FORMS_LINES.has(line.role)), wanted = [...said.lines, ...(said.forms && said.lines.length ? [["sense", said.lines[0][1], ""], ["form", "", ""]] : [])];
      if (!said.lines.length || !same(said.state.map((line) => [line.role, line.track, line.place]), wanted)) bad.push(["lines", said.state.map((line) => [line.role, line.track, line.place]), wanted]);
      for (const line of own) if (line.value !== (line.read.value === null ? "" : String(line.read.value)) || line.how !== `${STATUS[line.read.status]}${line.read.sampleTime !== null ? `, saved at ${seconds(line.read.sampleTime)}` : ""}`) bad.push(["value", line]);
      if (!said.stateWhose?.startsWith("The run's own values")) bad.push(["whose", said.stateWhose]);
      return bad;
    };
    /**
     * What of the foot is not as the model draws it: where the motor is drawn, the viewer's own illustration of its
     * species' machine, every size the file's and none the run's, with the parts the model draws there that turn and that
     * stand; where it is not, why; and the door to the Machines side where the page's catalogue has the machine of that
     * species, labelled as the viewer's own illustration and not the run's (and none where it has not).
     */
    const footBad = (said) => {
      const machine = said.machine, bad = [];
      if (!machine) return ["the model gives no machine"];
      if (machine.drawn) {
        const whose = said.motor?.whose ?? "";
        if (said.motor?.drawn !== "true" || !whose.startsWith(`Where its body is drawn whole and near, the picture draws at this part's foot: the viewer's own illustration of ${machine.species.label}'s `) || !whose.toLowerCase().includes(machine.label.toLowerCase()) || !whose.endsWith(", from its own file: every size is the file's and none the run's; what turns turns by this part's recorded phase and by nothing else; the rest stands still.")) bad.push(["words", whose]);
        if (!said.parts?.turning?.length || !same([said.motor?.turning, said.motor?.still], [said.parts.turning, said.parts.still])) bad.push(["parts", said.motor, said.parts]);
      } else if (said.motor?.drawn !== "false" || !said.motor.none?.startsWith("No motor is drawn at its foot: ")) bad.push(["why", said.motor]);
      // The door: where the run names the organism and the page's catalogue has its machine; else none.
      const door = said.door, ok = said.kind && machine.taxon !== null ? Boolean(door) && door.target === machinePageId(said.kind) && door.entry === machine.species.id && door.words.endsWith(": the viewer's own illustration, not the run's") && door.words.includes(machine.species.label) : !door;
      if (!ok) bad.push(["door", door, said.kind]);
      return bad;
    };
    /**
     * The owner's press on a motor: the camera brought to the machine at a turning part's foot, near enough that it is
     * drawn, and the point where the press meets a part of it that turns, both by the models' hand's own way to it
     * (motorPress, tools/lib/spatial_bodies_rows.mjs: from the model's own rows, each place tried by the page's own pick);
     * then a real pointer's press there. { real, part, at }: `real` where the press was made, `part` the turning part's
     * entity.
     */
    const reach = () => motorPress({ evaluate, until, atRest, VIEWER }, { body: 9, part: 0 });
    const pressMotor = async () => {
      const at = await reach();
      if (!at?.turning) return { real: false, part: at?.entity ?? null, at };
      await pointer(at.turning);
      await atRest();
      return { real: true, part: at.entity, at };
    };
    // Hinted, as before the four additions to an opening (the hint's camera frames the press on body 9's machine), with what
    // the hint's four now add let go as a visitor would: its level the address's slice, as the hint drew it before; no
    // exchange, no trails, no part chosen, so that the press is on the picture it was on before them (section 18.19). Where
    // the run pauses (later on a slower page) another body's thread may stand before the machine: the row below holds it.
    await open(`package=${TAXON}&time=0.5&field=level`);
    await evaluate(`(() => { const lens = ${LENS}; lens.setExchange(null); lens.setTrails(null); ${VIEWER}.select(null); return true; })()`);
    await atRest();
    // In pause mode: the run played, and paused, as a visitor would.
    await evaluate(`(${LENS}.player.play(), true)`);
    await until(`${LENS}.player.time >= 0.55`, 15000);
    await evaluate(`(${LENS}.player.pause(), true)`);
    await atRest();
    const paused = await evaluate(`({ playing: ${LENS}.player.playing, time: ${LENS}.player.time, body: ${LENS}.bodies.id })`);
    const pressed = await pressMotor(), PART = pressed.part;
    const owner = await ownersCard();
    check("modelled: motor: the owner's sentence: with the run paused, a real press on a motor's turning part, at the point the model's own rows draw it, opens that part's card and not its body's", pressed.real && !paused.playing && paused.time > 0.5 && Boolean(paused.body) && owner.selected === partId(pressed.part) && owner.heading === owner.label && owner.turning === pressed.part, JSON.stringify({ paused, pressed, selected: owner.selected, heading: owner.heading }));
    const ownerBad = [...entriesBad(owner), ...stateBad(owner)];
    check("modelled: motor: the owner's sentence: its card read against the reader's own calls: every entry run.modelledBy names for the part, each as run.physical() keeps it (its words, pieces and numbers as it ran), whose words they are by pkg.source(), the playhead's own time, and the part's angle and state then, each the reader's value with how it was got", ownerBad.length === 0 && !owner.playing && owner.time === paused.time, JSON.stringify({ ownerBad, time: [owner.time, paused.time] }));
    check("modelled: motor: what the picture draws at the turning part's foot: the viewer's own illustration of its species' machine, from its own file, every size the file's and none the run's, the parts that turn by the recorded phase and those that stand as the model draws them, by the file's own labels; and the door to the Machines side, read from the page's own catalogue", footBad(owner).length === 0, JSON.stringify({ bad: footBad(owner), machine: owner.machine, motor: owner.motor, door: owner.door, kind: owner.kind }));
    // Each part the card names at the foot is one the machine's own file names: the file the model read, beside the page.
    const named = await evaluate(`(async () => { const machine = ${LENS}.bodies.of(${LENS}.arms[0])?.model?.machine; if (!machine?.file) return null; const file = await (await fetch(machine.file)).json(); return file.parts.map((part) => part.label); })()`);
    check("modelled: motor: each part named at the foot is named so by the machine's own file", Array.isArray(named) && [...(owner.motor?.turning ?? []), ...(owner.motor?.still ?? [])].every((label) => named.includes(label)) && (owner.motor?.turning ?? []).length > 0, JSON.stringify({ named, motor: owner.motor }));
    await picture("spatial-modelled-motor");
    await evaluate(`(${ROOT_}.querySelector("cells-panel .sp-turning")?.scrollIntoView({ block: "start" }), true)`);
    await picture("spatial-modelled-motor-card");
    // A real press on a part of the motor that stands: the picture's own panel, no card of the run's (nor of its body, nor
    // of the Machines side), with its turning part's card a press away.
    const standing = await reach();
    if (standing?.still) {
      await pointer(standing.still);
      await atRest();
    }
    const stood = await evaluate(`(() => { const panel = ${ROOT_}.querySelector("cells-panel"), label = ${LENS}.arms[0].run.entities.get(${JSON.stringify(PART)})?.label ?? ""; return { selected: ${VIEWER}.state.selected, lens: ${VIEWER}.state.lens, heading: panel?.querySelector("h2")?.textContent ?? null, lead: Boolean(panel?.querySelector(".sp-modelled, .sp-turning")), doors: [...(panel?.querySelectorAll("button") ?? [])].filter((button) => button.textContent.trim().endsWith(label)).length }; })()`);
    await evaluate(`(() => { const label = ${LENS}.arms[0].run.entities.get(${JSON.stringify(PART)})?.label ?? ""; [...${ROOT_}.querySelectorAll("cells-panel button")].find((button) => button.textContent.trim().endsWith(label))?.click(); return true; })()`);
    await atRest();
    const thence = await ownersCard();
    check("modelled: motor: a real press on a part of the motor that stands opens the picture's own panel, which is no card of the run's, of its body or of the Machines side, and its turning part's card is a press away from it", Boolean(standing?.still) && stood.lens === "experiments" && stood.selected === `spatial-model:${RUN}:motor:${PART}` && Boolean(stood.heading?.endsWith("the picture's own")) && !stood.lead && stood.doors === 1 && thence.selected === partId(PART) && thence.turning === PART && entriesBad(thence).length === 0, JSON.stringify({ still: standing?.still ?? null, stood, thence: thence.selected }));

    // The card follows the playhead whole: the part's state is said again as the playhead moves while the run stands; just
    // before its body's drive is set to reverse (the run's own event of it, read from the reader) and at it, its state's
    // word changes.
    const BODY = await evaluate(`${LENS}.arms[0].run.bodyModels().find((one) => one.turning.some((item) => item.entity === ${JSON.stringify(PART)})).entity`);
    const REVERSED = await evaluate(`${LENS}.arms[0].run.events.find((event) => (event.entity_ids ?? []).includes(${JSON.stringify(BODY)}) && event.state_change?.to === "reverse")?.time ?? null`);
    const stateAt = async (time, side = "at") => {
      await seek(time, side);
      const said = await ownersCard();
      return { time, side, bad: stateBad(said), state: said.state.map((line) => [line.track, line.words, line.how]) };
    };
    const follows = async () => {
      const seen = [await stateAt(REVERSED, "before"), await stateAt(REVERSED), await stateAt(REVERSED + 0.4)];
      return seen.every((one) => one.bad.length === 0 && one.state.length > 1) && seen[0].state[1][1] !== seen[1].state[1][1];
    };
    check("modelled: motor: the turning part's state follows the playhead: just before its body's drive is set to reverse, at it, and later, each line the reader's value then with how it was got", REVERSED !== null && (await follows()), JSON.stringify({ REVERSED, seen: [await stateAt(REVERSED, "before"), await stateAt(REVERSED)] }));
    await caught("a turning part's state left at the time the card was drawn", follows, `(() => { const inspector = ${LENS}.inspector; inspector.realLive = inspector.readoutLive; inspector.readoutLive = () => {}; return true; })()`, `(() => { const inspector = ${LENS}.inspector; inspector.readoutLive = inspector.realLive; return true; })()`);
    await seek(paused.time);

    // Never drawn: a press on the motor opening the body's card (planted: the card of the body's entity shown for the press).
    const opensPart = async () => {
      await select(null);
      const at = await pressMotor(), said = await ownersCard();
      return at.real && at.part === PART && said.selected === partId(at.part) && said.heading === said.label && said.turning === at.part && entriesBad(said).length === 0;
    };
    await caught("the card of the body's entity shown for a press on its motor", opensPart, `(() => { const lens = ${LENS}, real = lens.inspector.find.bind(lens.inspector); lens.inspector.realFind = real; lens.inspector.find = (id) => (id === ${JSON.stringify(partId(PART))} ? real(${JSON.stringify(partId(BODY))}) : real(id)); return true; })()`, `(() => { const lens = ${LENS}; lens.inspector.find = lens.inspector.realFind; return true; })()`);

    // Never drawn: the machine file's sizes said as the run's (planted: a size of the file put among the numbers as it ran).
    const runsNumbers = async () => {
      const said = await ownersCard();
      return said.expected.length > 0 && entriesBad(said).length === 0 && footBad(said).length === 0;
    };
    await evaluate(`(async () => { const machine = ${LENS}.bodies.of(${LENS}.arms[0])?.model?.machine, file = machine?.file ? await (await fetch(machine.file)).json() : null, part = file?.parts.find((one) => Number.isFinite(one.across_nm?.nm)); window.cellsFileSize = part ? { label: part.label + ", across", nm: part.across_nm.nm } : null; return true; })()`);
    await caught("a size of the machine's file put among the turning part's numbers as it ran", runsNumbers, wrap(`(stated) => { const size = window.cellsFileSize; if (size && stated.id === "turning-parts") stated.numbers.push({ id: "across_nm", label: size.label, value: size.nm, text: String(size.nm), unit: "nm", source: "the machine's file" }); }`), unwrap);

    // The door to the Machines side: a visit to the Machines tab on the species' bench with the machine chosen, the address
    // that of the Machines side's own (lens, entry, select); the browser's back returns to the same package, comparison,
    // run, time and part, its card open, the species as it was and the address as it was; and forward goes there again.
    const where = () => evaluate(`({ lens: ${VIEWER}.state.lens, selected: ${VIEWER}.state.selected, search: location.search, hash: location.hash, package: ${VIEWER}.state.package?.id ?? null, entry: ${VIEWER}.entryShown(), species: ${VIEWER}.current?.id === "spatial" ? null : (${VIEWER}.current?.species ?? null), heading: ${ROOT_}.querySelector("cells-panel h2")?.textContent ?? null, eyebrow: ${ROOT_}.querySelector("cells-panel .eyebrow")?.textContent ?? null })`);
    const shownNow = () => evaluate(`(() => { const lens = ${LENS}; return lens?.id === "spatial" ? { time: lens.player.time, side: lens.player.side, arms: lens.arms.map((arm) => arm.run.id), compare: lens.comparing?.id ?? null, body: lens.bodies.id, open: ${ROOT_}.querySelector("cells-panel .sp-turning")?.dataset.entity ?? null } : null; })()`);
    const keys =(search) => [...new URLSearchParams(search)].map(([key, value]) => `${key}=${value}`).sort().join("&");
    /** Press the door with a real pointer, say where it went, go back by the browser's back, and say where it came back to. */
    const visit = async () => {
      const before = { ...(await where()), ...(await shownNow()) };
      const at = await evaluate(`(() => { const door = ${ROOT_}.querySelector("cells-panel .sp-motor-door"); if (!door) return null; door.scrollIntoView({ block: "center" }); const box = door.getBoundingClientRect(); return { x: box.left + box.width / 2, y: box.top + box.height / 2, target: door.dataset.target, entry: door.dataset.entry, words: door.textContent }; })()`);
      if (!at) return { before, at };
      await pointer(at);
      const arrived = await until(`${VIEWER}.state.lens === "machines" && ${VIEWER}.state.selected === ${JSON.stringify(at.target)} && ${VIEWER}.current?.species === ${JSON.stringify(at.entry)} && Boolean(${ROOT_}.querySelector("cells-panel h2")?.textContent)`, 30000);
      const there = await where(), address = new URLSearchParams(there.search);
      const spatialHas = await evaluate(`[...${VIEWER}.lenses.values()].find((lens) => lens.id === "spatial")?.has(${JSON.stringify(at.target)}) ?? null`);
      await evaluate(`(history.back(), true)`);
      const returned = await until(`${VIEWER}.state.lens === "experiments" && ${LENS}.id === "spatial" && ${VIEWER}.state.selected === ${JSON.stringify(before.selected)} && Boolean(${ROOT_}.querySelector("cells-panel .sp-turning"))`, 30000);
      await atRest();
      const back = { ...(await where()), ...(await shownNow()) };
      return { at, before, arrived, there, spatialHas, returned, back, addressed: address.get("entry") === at.entry && address.get("select") === at.target && (there.hash === "#machines" || address.get("lens") === "machines"), same: back.package === before.package && back.selected === before.selected && back.time === before.time && back.side === before.side && same(back.arms, before.arms) && back.compare === before.compare && back.body === before.body && back.open === before.open && back.entry === before.entry && keys(back.search) === keys(before.search) };
    };
    await select(partId(PART));
    // The page's switch on a species other than the machine's: as the page opened (its address names no entry), or, where it
    // opened on the machine's own, put on the first other the page offers, as a visitor may leave it. The visit shows the
    // machine's species, and the way back the other again.
    const OTHER = await evaluate(`(() => { const v = ${VIEWER}, machine = v.current.bodies.of(v.current.arms[0])?.model?.machine; return v.entryShown() !== machine?.species?.id ? null : (v.speciesChoices().find((id) => id !== machine?.species?.id) ?? null); })()`);
    if (OTHER) await evaluate(`(${VIEWER}.setEntry(${JSON.stringify(OTHER)}, { user: true }), true)`);
    await atRest();
    const first = await visit();
    check("modelled: motor: the door to the Machines side, pressed with a real pointer, opens the Machines tab on the species' bench with the machine chosen, the page's switch on that species, its address the Machines side's own (lens, entry, select), and the run's view has no card of it", Boolean(first.at) && first.at.words.endsWith(": the viewer's own illustration, not the run's") && first.arrived && first.there.entry === first.at.entry && first.addressed && first.spatialHas === false && first.there.heading !== first.before.heading, JSON.stringify(first));
    check("modelled: motor: the browser's back from the Machines side returns to the same package, comparison, run, time and part, its card open, the species shown (which the visit changed) and the address as they were", first.returned && first.same && first.before.entry !== first.at?.entry, JSON.stringify({ before: first.before, back: first.back, visited: first.at?.entry }));
    // Forward again: the Machines side as the visit left it, its species too; and back once more.
    await evaluate(`(history.forward(), true)`);
    const forward = await until(`${VIEWER}.state.lens === "machines" && ${VIEWER}.state.selected === ${JSON.stringify(first.at?.target)} && ${VIEWER}.current?.species === ${JSON.stringify(first.at?.entry)}`, 30000);
    await evaluate(`(history.back(), true)`);
    const again = await until(`${VIEWER}.state.lens === "experiments" && ${VIEWER}.state.selected === ${JSON.stringify(partId(PART))} && Boolean(${ROOT_}.querySelector("cells-panel .sp-turning"))`, 30000);
    await atRest();
    const againAt = await where();
    check("modelled: motor: the browser's forward goes to the Machines side again, on the same species' bench, and back returns again, the switch on the species it showed before the visit", forward && again && againAt.entry === first.before.entry && againAt.package === first.before.package, JSON.stringify({ forward, again, againAt, before: first.before }));
    // A link to where the visit went opens there cold: the Machines tab, the species' bench, the machine chosen (opened
    // after the rows below that go back, since a navigation leaves this page's history).
    const cold = `${base}${first.there.search}&still=1${first.there.hash}`;

    // Never drawn: a card of the Machines side shown as the run's (planted: the door labelled as the run's; the machine's
    // card answered by the run's own panel).
    const machinesOwn = async () => {
      const went = await visit();
      return Boolean(went.at) && went.at.words.endsWith(": the viewer's own illustration, not the run's") && went.arrived && went.spatialHas === false && went.returned && went.same;
    };
    await caught("the door to the Machines side labelled as the run's", machinesOwn, `(() => { const door = ${ROOT_}.querySelector("cells-panel .sp-motor-door"); door.textContent = "Open the run's motor in Machines"; return true; })()`, `(() => { ${VIEWER}.renderPanel(); return true; })()`);
    await caught("the machine's card shown in the run's panel", machinesOwn, `(() => { const lens = ${LENS}, real = lens.inspector.find.bind(lens.inspector), target = ${ROOT_}.querySelector("cells-panel .sp-motor-door")?.dataset.target; lens.inspector.realFind = real; lens.inspector.find = (id) => (id === target ? { id, arm: lens.arms[0], run: lens.arms[0].run, label: id, place: () => ({ none: "" }), describe: () => ({ id, label: id, eyebrow: lens.name, kind: "part", plain: "", facts: [], sources: [] }) } : real(id)); return true; })()`, `(() => { const lens = ${LENS}; lens.inspector.find = lens.inspector.realFind; ${VIEWER}.select(${JSON.stringify(partId(PART))}); return true; })()`);

    // The address the visit went to, opened cold.
    await page("Page.navigate", { url: cold });
    const coldOpen = await until(`Boolean(${VIEWER}?.current) && ${VIEWER}.state.lens === "machines" && ${VIEWER}.state.selected === ${JSON.stringify(first.at?.target)} && ${VIEWER}.current.species === ${JSON.stringify(first.at?.entry)}`, 60000);
    check("modelled: motor: the address the door went to opens cold on the Machines tab, the species' bench, the machine chosen", coldOpen, cold);

    // The rate of each motor, where an entry places one at `motor` (medium-displays): a line of the part's state, the
    // reader's value with how it was got.
    await open(`package=${DISPLAYS}&time=0.53&select=${encodeURIComponent(partId(PART))}`);
    const rated = await ownersCard();
    check("modelled: motor: where the entry places a quantity at the motor, the turning part's state says it, drawn as the entry says, the reader's value at the time shown with how it was got", stateBad(rated).length === 0 && rated.state.some((line) => line.role === "motor") && rated.state.find((line) => line.role === "motor").track === rated.lines.find(([role]) => role === "motor")?.[1], JSON.stringify({ bad: stateBad(rated), state: rated.state, lines: rated.lines }));

    // A body whose entry names no organism (the fixture as it is), drawn by the viewer's model by the visitor's choice: no
    // motor at its foot and why, in the model's own words; no door to the Machines side; its state as anywhere.
    await open(`package=${MEDIUM}&time=0.53&body=${encodeURIComponent(paused.body)}&select=${encodeURIComponent(partId(PART))}`);
    const unnamed = await ownersCard();
    check("modelled: motor: where the run names no organism (the species the visitor's choice), the turning part's card says that no motor is drawn at its foot and why, in the model's own words, offers no door to the Machines side, and says its state as the reader gives it", unnamed.machine?.drawn === false && unnamed.machine.taxon === null && footBad(unnamed).length === 0 && Boolean(unnamed.motor?.none?.includes(String(unnamed.machine.why).slice(1))) && !unnamed.door && stateBad(unnamed).length === 0 && entriesBad(unnamed).length === 0, JSON.stringify({ machine: unnamed.machine, motor: unnamed.motor, door: unnamed.door, bad: [footBad(unnamed), stateBad(unnamed), entriesBad(unnamed)] }));
    await evaluate(`(${ROOT_}.querySelector("cells-panel .sp-motor")?.scrollIntoView({ block: "center" }), true)`);
    await picture("spatial-modelled-motor-none");

    // ---- The owner's press where another body's thread stands before the machine (VIEWER_AND_PACKAGER.md, section 18.21),
    // under a slowed page (the protocol's CPU throttle, four times): paused at 0.64 s, where body 8's thread's room, which
    // draws nothing, lies between the camera and body 9's machine (as a slower page's play overshoots its pause). The press
    // on the machine as drawn meets its parts (motorPress: a place on what turns and one on what stands); and at every place
    // of the machine's box on the screen whose ray meets the machine, a press that chooses another body's thread does so
    // only where that thread, as it is drawn, lies before the machine on the ray (the model's threadOnRay): the room alone,
    // which draws nothing, never takes a press from the machine drawn behind it. Planted: the room giving way to the
    // machine at its own body's foot alone (as before this round): no place of the machine answers. With the threads rigid
    // (the way back, VIEWER_AND_PACKAGER.md section 19.7), as it was written for: in their forms body 8's thread has left
    // its part's axis for the bundle, and no room stands there (the forms' press gives way by the same rule: section 19.10).
    const CROSSED = 0.64;
    const crossed = async (planted) => {
      await page("Emulation.setCPUThrottlingRate", { rate: Math.max(4, t.throttle ?? 1) });
      try {
        await open(`package=${TAXON}&time=${CROSSED}&field=level&body=${encodeURIComponent("rod-bacterium.ecoli;threads=rigid")}`);
        await evaluate(`(() => { const lens = ${LENS}; lens.setExchange(null); lens.setTrails(null); ${VIEWER}.select(null); return true; })()`);
        await atRest();
        if (planted) await evaluate(`(() => { const model = ${LENS}.arms[0].scene.body.model; model.roomGivesWay = function (hit, p) { return this.motorAhead(hit, this.partBody[p]); }; return true; })()`);
        const at = await reach();
        const others = await evaluate(`(() => {
          const v = ${VIEWER}, lens = v.current, arm = lens.arms[0], model = arm.scene.body.model, p = model.partOf(9, 0), V3 = lens.root.position.constructor, M4 = lens.root.matrix.constructor;
          lens.stage.scene.updateMatrixWorld(true);
          const frame = new M4().fromArray(model.scratch, model.footRow(p)).premultiply(arm.scene.group.matrixWorld), { lo, hi, widest } = model.motor, corners = [];
          for (const x of [-widest / 2, widest / 2]) for (const y of [lo, hi]) for (const z of [-widest / 2, widest / 2]) corners.push(v.stage.project(new V3(x, y, z).applyMatrix4(frame), new V3()));
          const left = Math.min(...corners.map((c) => c.x)), right = Math.max(...corners.map((c) => c.x)), up = Math.min(...corners.map((c) => c.y)), down = Math.max(...corners.map((c) => c.y));
          let thread = 0, onIt = 0, machine = 0;
          for (let i = 0; i < 19; i += 1) for (let j = 0; j < 19; j += 1) {
            const x = Math.round(left + ((i + 0.5) / 19) * (right - left)), y = Math.round(up + ((j + 0.5) / 19) * (down - up));
            const hit = v.stage.pick(x, y, lens.pickRoots), met = model.motorMet;
            if (!(met.found && met.part === p)) continue; // the ray meets no part of body 9's machine here
            machine += 1;
            if (!hit || hit.object !== model.rooms) continue;
            const q = model.turning.findIndex((part) => hit.id === "spatial:" + arm.run.id + ":" + part.entity);
            if (q < 0 || model.partBody[q] === 9) continue;
            thread += 1;
            if (model.threadOnRay(model.rooms, q, met.origin, met.direction, met.distance)) onIt += 1;
          }
          return { machine, thread, onIt, time: lens.player.time };
        })()`);
        return { ok: Boolean(at?.turning) && Boolean(at?.still) && others.thread === others.onIt, met: at?.met ?? null, others };
      } finally {
        await page("Emulation.setCPUThrottlingRate", { rate: t.throttle ?? 1 }); // as the page was (a run of these rows slowed throughout gives its rate)
      }
    };
    const crossedNow = await crossed(false);
    check("modelled: motor: under a slowed page, paused where another body's thread's room (which draws nothing) lies between the camera and body 9's machine, the press on the machine as drawn meets its parts, what turns and what stands; where the press meets the other body's thread, it lies on that thread as drawn", crossedNow.ok, JSON.stringify(crossedNow));
    const crossedPlanted = await crossed(true), crossedAgain = await crossed(false);
    check("modelled: a planted fault is caught: a thread's room giving way to the machine at its own body's foot alone (the press on another body's machine behind it meets nothing)", !crossedPlanted.ok && crossedAgain.ok, JSON.stringify({ failedWithTheFault: !crossedPlanted.ok, heldAgain: crossedAgain.ok, planted: crossedPlanted }));

    // On a phone's window in the dark theme: the card's new lines stand in the window.
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    await open(`package=${TAXON}&time=0.53&select=${encodeURIComponent(partId(PART))}`);
    const phone = { fits: await fits(), blocks: await evaluate(`[...${ROOT_}.querySelectorAll("cells-panel .sp-turning, cells-panel .sp-motor")].length`) };
    await evaluate(`${ROOT_}.querySelector("cells-panel .sp-motor")?.scrollIntoView({ block: "center" })`);
    await picture("spatial-modelled-motor-phone");
    check("modelled: motor: on a phone's window in the dark theme, the turning part's state and what is drawn at its foot, with its door, stand in the window", phone.blocks === 2 && Boolean(phone.fits) && Object.values(phone.fits).every(Boolean), JSON.stringify(phone));
    await page("Emulation.setEmulatedMedia", { features: [] });
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

  }

  async function valuesOk_() {
    const found = await valuesRead();
    return found.length > 0 && found.every((item) => item.ok);
  }
}
