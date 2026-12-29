#!/usr/bin/env node
// Checks the Laws library on the map's page (schema/LAWS_LIBRARY.md) with real pointer and key
// input, through the DevTools protocol, in the manner of tools/check_machine.mjs:
//
//   stars, stars-phone    Fly a recorded dependency to its field, restore the shared path,
//            highlight model membership and open the matrix on a desktop or phone.
//   atlas, atlas-phone    Check the earlier model-and-family bridge layout.
//   main     The shelf layout opens, its room clear of the cards on the left, the model
//            families with no rows standing as cases; a real press on a piece's bar chooses it,
//            and the panel says where the engine declares it and that no level is stated; ]
//            steps to the next piece and Escape lets go; a press on a case chooses that model,
//            the List's search finds the cases, and the List names the v58 catalogue's legacy
//            models that have no active entry as historical bookmarks (counted from
//            viewer-ids.json and the manifest); typing in the card's search field finds pieces and the field keeps its focus;
//            the card's Family control goes to a family; the panel's link to the piece's Engine
//            view box opens the Engine view on that box, and the box's door ("Show its N
//            declared pieces in the Laws library") opens the library with them picked out, and
//            the card's Close lets them go; a lost WebGL context, and a lost GPU process, leave
//            the names written on the room as they were.
//   address  select=laws:<id> with no lens opens the library on that piece, in either spelling;
//            so does it from lens=engine. A v58 legacy model with no active entry opens a notice
//            that calls it a historical bookmark; an ID the manifest does not list (an old model
//            family, and an old piece's moved ID), one that says so and never calls it legacy; a
//            model family with no rows, its own panel; the fuel kind, its row.
//            A piece links where it is declared at the manifest's revision. A unit of the
//            Protein atlas opens a declared law through its door, and says of an undeclared one
//            that no active model declares it, with no door; a unit of each mark of the law-port
//            inventory (U42, U47, U37, and for "port as is" the first unit whose every law has a
//            row of that mark and is undeclared, found from the data) says its law and that mark's
//            words, in one line with no door; and a law the table marks that the manifest now
//            declares opens its door, with no mark's words.
//            The claim of finding 10 of the review of 20 December (ideal-flux-sensitivity) opens its card by its address:
//            the Lean project's recorded result whole in its own words, never that its comparisons do not say which piece
//            failed; its links into the repository at the commit lean/ was read at; the engine shown here, the Lean
//            inventory's revision and each comparison's own said apart; and a piece its comparisons ran that it does not
//            name says nothing of it.
//   phone    on a 360 px phone the six views' switch fits the bar (its row scrolls, the library's tab in sight); the library opens on its wall,
//            a piece chosen opens the panel as a sheet, and no room is kept on the left; the claim of finding 10's card, as
//            in the address case, its recorded result inside the sheet.
//   gone     on a check-only scene without the Engine view's box that holds the declared laws'
//            files: no panel links it, and no level of a box is said.
//   text     with no 3D (WebGL switched off), the page says so, and the List gives the library's
//            families, models and cases, and a piece's panel.
//
// The address case also opens the Cell view after the library and holds it to the Cell view
// opened alone: what the library sets on the stage (light, shade, bloom, limits, insets) is not
// left behind.
//
//   node tools/check_laws.mjs [OUT_DIR]
//
// CASE defaults to stars. THEME and NAME control the palette and screenshot filenames.
// Each software-rendered browser takes an assigned CPU slot in tools/lib/browser_lock.mjs.

import { readFile, writeFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { createServer } from "./serve.mjs";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { DEFAULT_RUNS, DEFAULT_SCENE, ROOT } from "./lib/build_page.mjs";
import { seenRow } from "./lib/seen_text.mjs";
import { phraseOf } from "../src/lenses/law_port.js";
import { fieldKey } from "../src/lenses/laws_connections.js";
import { unitLaws } from "../src/lenses/laws_card.js";

const outDir = process.argv[2] ? path.resolve(process.argv[2]) : null;
if (outDir) await mkdir(outDir, { recursive: true });
const CASE = process.env.CASE || "stars";
const ATLAS = CASE === "atlas" || CASE === "atlas-phone";
const STARS = CASE === "stars" || CASE === "stars-phone";
const PHONE = CASE === "phone" || CASE === "atlas-phone" || CASE === "stars-phone";
const WIDTH = Number(process.env.WIDTH || (PHONE ? 360 : 1440)), HEIGHT = Number(process.env.HEIGHT || (PHONE ? 780 : 900));
const NAME = process.env.NAME || `laws-${CASE}`;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const results = [];
const check = (name, ok, detail = "") => {
  results.push(Boolean(ok));
  console.log(`${ok ? "pass" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
};
const note = (text) => console.log(`note  ${text}`);
const pageLog = [];
const release = await acquireBrowser({ wait: Number(process.env.WAIT_MINUTES || 30) * 60 * 1000 });
// "gone": a check-only scene without the Engine view's box of the declared laws, as when the Engine view no longer draws a box a
// piece of the list was read under (CHECK_SCENE names another file to draw instead).
let scene = process.env.CHECK_SCENE || DEFAULT_SCENE;
// The Engine view's box that holds the files the inner model's own laws are declared in (each law's own module since
// seam F's laws as modules), and its door's piece.
const GONE_BOX = "laws.declarations";
const MANIFEST = JSON.parse(await readFile(path.join(ROOT, "data", "engine", "declarations.json"), "utf8"));
// The law-port inventory's table: the mark of each law a unit names that no active model declares.
const PORT = JSON.parse(await readFile(path.join(ROOT, "data", "laws", "law_port.json"), "utf8"));
// What the checks expect is counted from the manifest, never fixed here: it gains pieces at later merges, and a
// piece's file and line are the manifest's own, which the engine's moves change.
const lineOf = (id) => MANIFEST.pieces.find((piece) => piece.declared_id === id)?.line;
const fileOf = (id) => MANIFEST.pieces.find((piece) => piece.declared_id === id)?.module_path;
const literally = (text) => String(text).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
// The units the law-port cases open are found from the data too: a law the table marks may be declared at a later
// merge (the five Kv1 laws of U05–U08 and U10 were, at 1ca5eada), and then its unit opens a door instead.
const DECLARED = new Set(MANIFEST.pieces.flatMap((piece) => [piece.id, piece.declared_id]));
const VIEWER_IDS = JSON.parse(await readFile(path.join(ROOT, "data/engine/viewer-ids.json"), "utf8"));
const aliases = VIEWER_IDS.aliases;
const currentID = id => aliases[id] || id;
// What the library does not show of the models: since 3883e1ccd (26 November 2026, "Update the Laws star atlas for the
// refactored registry") the manifest lists no legacy model IDs; the v58 catalogue's legacy models (viewer-ids.json,
// `historical`) with no active entry now are its historical bookmarks, each under its own ID.
const ACTIVE_MODELS = new Set(MANIFEST.models.map((model) => model.id));
// A model family's panel in the words 3883e1ccd gave it (src/lenses/laws_card.js, MODEL_WORDS), in place of "its laws are
// tables inside it".
const FAMILY_SAYS = /The registry lists this active model with no declared rows\./;
const HISTORICAL = [...new Map((VIEWER_IDS.historical?.legacy || []).filter((id) => !ACTIVE_MODELS.has(currentID(id))).map((id) => [id.split("@")[0].includes(".") ? id : `cells.${id}`, id])).values()];
const declaredLaw = law => DECLARED.has(currentID(law));
const UNITS = JSON.parse(await readFile(DEFAULT_SCENE, "utf8")).entities.filter((entity) => entity.kind === "unit");
const PORT_AS_IS = (() => {
  for (const unit of UNITS) {
    const code = unit.id.replace(/^unit\./, ""), laws = unitLaws(unit);
    const rows = laws.map((law) => PORT.rows.find((row) => row.has_id && row.law === law && row.units.includes(code)));
    if (laws.length && rows.every((row) => row?.mark === "port as is") && !laws.some(declaredLaw)) return [code, laws[0]];
  }
  return null;
})();
const PORT_DECLARED = PORT.rows.find((row) => row.has_id && declaredLaw(row.law)) || null;
const CASES = MANIFEST.models.filter((model) => !model.rows.length).length, RACKS = MANIFEST.models.length - CASES;
// The Lean project's claims as the library reads them (data/laws/claims.json): a piece with a claim whose numerical check
// failed beside one that was checked, and a piece no claim names, found from the file and never fixed here.
const CLAIMS = JSON.parse(await readFile(path.join(ROOT, "data", "laws", "claims.json"), "utf8"));
const claimsOf = (id) => CLAIMS.claims.filter((claim) => claim.about.includes(id));
const MIXED = MANIFEST.pieces.find((piece) => ["failed", "checked"].every((status) => claimsOf(piece.id).some((claim) => claim.numerical === status)))?.id || null;
const UNNAMED = MANIFEST.pieces.find((piece) => !claimsOf(piece.id).length)?.id || null;
// The claim of finding 10 of the review of 20 December: its numerical check failed over comparisons that ran several pieces,
// and its card said they did not say which piece failed, though the Lean project's recorded result says what gave which
// value. Its card gives that result whole in the Lean project's words (src/lenses/laws_claims.js, RESULT_TITLE).
const REVIEWED = CLAIMS.claims.find((claim) => claim.id === "ideal-flux-sensitivity") || null;
const RESULT_TITLE = "Its numerical result, in the Lean project's words";
// A piece the claim's comparisons ran that the claim does not name: the library declares it, and its card says nothing of the claim.
const RAN_ONLY = REVIEWED ? [...new Set(REVIEWED.comparisons.flatMap((comparison) => comparison.pieces))].find((id) => DECLARED.has(id) && !REVIEWED.about.includes(id)) || null : null;
// A piece whose page the tool found in the engine's library at the manifest's revision (data/laws/pieces.json, `page`).
const PAGED = JSON.parse(await readFile(path.join(ROOT, "data", "laws", "pieces.json"), "utf8")).pieces.find((piece) => piece.page?.sentence) || null;
const panelSays = (pattern) => `${pattern}.test(document.querySelector("cells-viewer")?.shadowRoot?.querySelector("cells-panel")?.textContent || "")`;
if (CASE === "gone" && !process.env.CHECK_SCENE) {
  const whole = JSON.parse(await readFile(DEFAULT_SCENE, "utf8"));
  whole.entities = whole.entities.filter((entity) => entity.id !== GONE_BOX);
  whole.relations = whole.relations.filter((relation) => relation.from !== GONE_BOX && relation.to !== GONE_BOX);
  scene = path.join(outDir || path.join(ROOT, "out"), "laws-gone.scene.json");
  await writeFile(scene, JSON.stringify(whole));
}
const server = createServer({ offline: true, scene, runs: DEFAULT_RUNS, log: (line) => pageLog.push(line) });
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const base = `http://127.0.0.1:${server.address().port}/`;
let failed = null, browser = null;
try {
  browser = await launchPage({ profile: release.profile, width: WIDTH, height: HEIGHT, within: 30000, hideScrollbars: true, webgl: CASE !== "text", emulate: { mobile: PHONE, theme: process.env.THEME === "dark" ? "dark" : null } });
  const { page, evaluate } = browser;
  await page("Page.enable");
  await page("Page.addScriptToEvaluateOnNewDocument", {
    source: `window.__pageErrors = []; addEventListener("error", (event) => __pageErrors.push(String(event.error?.stack || event.message))); addEventListener("unhandledrejection", (event) => __pageErrors.push("rejection: " + String(event.reason?.stack || event.reason)));`,
  });
  const V = "document.querySelector('cells-viewer')", L = `${V}.current`;
  const mouse = (type, x, y, extra = {}) => page("Input.dispatchMouseEvent", { type, x, y, button: "left", buttons: 1, clickCount: 1, ...extra });
  const click = async (x, y, wait = 700) => {
    await mouse("mouseMoved", x, y, { button: "none", buttons: 0 });
    await mouse("mousePressed", x, y);
    await mouse("mouseReleased", x, y, { buttons: 0 });
    await sleep(wait);
  };
  const KEYS = { Escape: 27, PageDown: 34, PageUp: 33, "]": 221, "[": 219 };
  const key = async (name) => {
    await page("Input.dispatchKeyEvent", { type: "keyDown", key: name, code: name.length === 1 ? (name === "]" ? "BracketRight" : "BracketLeft") : name, windowsVirtualKeyCode: KEYS[name] || 0 });
    await page("Input.dispatchKeyEvent", { type: "keyUp", key: name, code: name.length === 1 ? (name === "]" ? "BracketRight" : "BracketLeft") : name, windowsVirtualKeyCode: KEYS[name] || 0 });
    await sleep(600);
  };
  /** The middle of what an expression finds, if it is on the screen and nothing lies over it. */
  const placeOf = (expression) =>
    evaluate(`(() => { const root = ${V}.shadowRoot, el = ${expression}; if (!el) return null; el.scrollIntoView({ block: "nearest" }); const r = el.getBoundingClientRect(); if (!r.width || !r.height) return null; const x = r.left + r.width / 2, y = r.top + r.height / 2; const top = root.elementFromPoint(x, y); return top && (top === el || el.contains(top)) ? { x, y, words: el.textContent } : null; })()`);
  const until = async (test, tries = 120) => {
    for (let k = 0; k < tries; k++) {
      if (await evaluate(test).catch(() => false)) return true;
      await sleep(250);
    }
    return false;
  };
  const shot = async (name) => {
    if (!outDir) return;
    await evaluate(`new Promise((done) => { ${V}.stage.invalidate(); requestAnimationFrame(() => requestAnimationFrame(done)); })`);
    await sleep(300);
    const { data } = await page("Page.captureScreenshot", { format: "png" });
    await writeFile(path.join(outDir, `${name}.png`), Buffer.from(data, "base64"));
    note(`wrote ${path.join(outDir, `${name}.png`)}`);
  };
  const open = async (query) => {
    await page("Page.navigate", { url: `${process.env.CHECK_BASE || base}?${STARS ? "" : ATLAS ? "lawLayout=atlas&" : "lawLayout=shelves&"}${query}` });
    const up = await until(CASE === "text" ? `Boolean(${V}?.model)` : `Boolean(${V}?.current)`, 240);
    await sleep(1500);
    return up;
  };
  const state = () =>
    evaluate(`(() => {
      const v = ${V}, root = v.shadowRoot, lens = v.current, panel = root.querySelector("cells-panel");
      return { lens: v.state.lens, selected: v.state.selected, insets: v.stage?.insets || {}, filter: lens?.filter ? { ...lens.filter } : null,
        panel: panel && !panel.hidden ? panel.textContent : "", views: [...root.querySelectorAll(".switch button")].map((b) => ({ id: b.dataset.lens, pressed: b.getAttribute("aria-pressed") })),
        target: v.stage ? v.stage.rig.target.toArray().map((x) => +x.toFixed(2)) : null, distance: v.stage ? +v.stage.rig.distance.toFixed(2) : null, focus: root.activeElement?.id || null };
    })()`);
  /** The names written on the room: how much of their canvas holds ink (0 when it came back blank). */
  const inked = () =>
    evaluate(`(() => { const c = ${L}.plaqueMesh?.material?.map?.image; if (!c) return null; const d = c.getContext("2d").getImageData(0, 0, c.width, Math.min(c.height, 256)).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i]) n++; return n; })()`);
  const barAt = (id) =>
    evaluate(`(() => { const v = ${V}, p = v.current.barPoint(${JSON.stringify(id)}).clone(); const q = v.stage.project(p, p.clone()); const r = v.canvas.getBoundingClientRect(); return { x: r.left + q.x, y: r.top + q.y }; })()`);
  /** Scroll the panel to the head of one of its lists, by the words it begins with, and take a picture. */
  const shotAt = async (title, name) => {
    await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel h4")].find((head) => head.textContent.startsWith(${JSON.stringify(title)}))?.scrollIntoView({ block: "start" })`);
    await sleep(300);
    await shot(name);
  };
  /**
   * The card of the claim of finding 10 of the review of 20 December, by its address, wide or on a phone: the Lean project's
   * recorded result whole, in its own words, and never the sentence that its comparisons do not say which piece failed;
   * every link the card makes into the repository at the commit the viewer read lean/ at; the engine revision shown, the Lean
   * inventory's and each comparison's own said apart; and a piece its comparisons ran that the claim does not name says
   * nothing of the claim.
   */
  const reviewedCard = async () => {
    check(`the claim of finding 10, ideal-flux-sensitivity, is in the claims' file and its numerical check failed`, REVIEWED?.numerical === "failed", String(REVIEWED?.numerical));
    if (!REVIEWED) return;
    await open(`select=${encodeURIComponent(`laws:claim/${REVIEWED.id}`)}`);
    await until(panelSays("/Numerical comparisons/"), 120);
    const card = await evaluate(`(() => {
      const panel = ${V}.shadowRoot.querySelector("cells-panel");
      const head = [...panel.querySelectorAll("h4")].find((one) => one.textContent.startsWith(${JSON.stringify(RESULT_TITLE)}));
      const block = head?.closest(".panel-list");
      const inside = block ? [...block.querySelectorAll("li.item, li.item *")].map((el) => el.getBoundingClientRect()).filter((r) => r.width > 0) : [];
      return {
        selected: ${V}.state.selected,
        text: panel.textContent,
        words: block ? [...block.querySelectorAll("li.item .item-line")].map((line) => line.textContent) : [],
        edges: inside.length ? [Math.min(...inside.map((r) => r.left)), Math.max(...inside.map((r) => r.right))] : null,
        links: [...panel.querySelectorAll("a")].map((a) => ({ href: a.href, text: a.textContent })),
        facts: [...panel.querySelectorAll("dl.facts dt")].map((dt) => [dt.textContent, dt.nextElementSibling?.textContent || ""]),
        wider: document.documentElement.scrollWidth - innerWidth,
      };
    })()`);
    await shot(`${NAME}-claim`);
    await shotAt(RESULT_TITLE, `${NAME}-claim-result`);
    await shotAt("Numerical comparisons", `${NAME}-claim-comparisons`);
    check(`${REVIEWED.id}: its card gives the Lean project's recorded result whole, in its own words, under "${RESULT_TITLE}"`, card.selected === `laws:claim/${REVIEWED.id}` && typeof REVIEWED.result === "string" && card.words.join("\n\n") === REVIEWED.result, JSON.stringify(card.words).slice(0, 300));
    check(`${REVIEWED.id}: its card never says that its comparisons do not say which piece failed`, !/not say which/.test(card.text), card.text.slice(card.text.indexOf("Numerical comparisons"), card.text.indexOf("Numerical comparisons") + 400));
    // Every link the card makes into the repository is at the commit the viewer read lean/ at, by its full hash, the claim's own
    // page among them; an address the record's words hold is theirs, as written.
    const read = CLAIMS.stamp.index.revision;
    const repository = card.links.filter((link) => /^https:\/\/github\.com\/Eidosoma\/Cells\//.test(link.href) && !(REVIEWED.result || "").includes(`(${link.href})`));
    check(`${REVIEWED.id}: every link its card makes into the repository is at the commit lean/ was read at (${read.slice(0, 8)}), its page in the Lean project among them`, repository.length > 0 && repository.every((link) => link.href.startsWith(`https://github.com/Eidosoma/Cells/blob/${read}/`)) && repository.some((link) => link.href === `https://github.com/Eidosoma/Cells/blob/${read}/lean/claims/${REVIEWED.id}.md`), JSON.stringify(repository));
    // The three revisions, each said apart and named for what it is: the engine shown here, the Lean inventory's, and each comparison's own.
    const fact = (label) => card.facts.find(([name]) => name === label)?.[1] || "";
    const registry = CLAIMS.stamp.registry?.revision;
    const each = REVIEWED.comparisons.every((comparison) => !comparison.engine_revision || new RegExp(`${literally(comparison.id)}[\\s\\S]*?tested at engine ${comparison.engine_revision.slice(0, 8)}, recorded at ${(comparison.record_revision || "").slice(0, 8)}`).test(card.text));
    check(`${REVIEWED.id}: the engine shown here (main ${MANIFEST.revision.slice(0, 8)}), the Lean inventory's revision (${registry?.slice(0, 8)}), each comparison's own and the commit lean/ was read at, each said apart`, fact("The engine shown here").startsWith(`main ${MANIFEST.revision.slice(0, 8)}`) && Boolean(registry) && fact("The Lean inventory was made from").startsWith(`engine ${registry.slice(0, 8)}`) && fact("The viewer read lean/ at").startsWith(read.slice(0, 8)) && each, JSON.stringify(card.facts));
    check(`${REVIEWED.id}: on a ${WIDTH} px screen its recorded result stands inside the panel, and the page does not scroll sideways`, Boolean(card.edges) && card.edges[0] >= -0.5 && card.edges[1] <= WIDTH + 0.5 && card.wider <= 0, JSON.stringify([card.edges, card.wider]));
    // A piece the comparisons ran that the claim does not name: its card says nothing of this claim.
    if (RAN_ONLY) {
      await open(`select=laws:${RAN_ONLY}`);
      await until(panelSays("/Proofs in the Lean project[\\s\\S]*(Lean proof:|No direct Lean claim listed)/"), 120);
      const other = (await state()).panel;
      check(`${RAN_ONLY}, which ${REVIEWED.id}'s comparisons ran and which it does not name: its card says nothing of that claim`, /Proofs in the Lean project/.test(other) && !other.includes(REVIEWED.title) && !other.includes(REVIEWED.id), other.slice(other.indexOf("Proofs in"), other.indexOf("Proofs in") + 300));
    }
  };

  /** The star atlas's buttons stand clear over what is under them: on a phone the legend's title, elsewhere the words on how to turn it (planted: at the height they had). */
  const starButtons = async () => {
    const under = (bottom) => evaluate(`(() => { const root = ${V}.shadowRoot, box = root.querySelector(".star-overlay"); box.style.bottom = ${JSON.stringify(bottom)}; const foot = root.querySelector(".star-console").getBoundingClientRect().bottom, top = root.querySelector(${JSON.stringify(PHONE ? ".legend-toggle" : ".hint")}).getBoundingClientRect().top; box.style.bottom = ""; return { foot, top, clear: top > 0 && foot <= top }; })()`);
    const stand = await under(""), lower = await under(PHONE ? "62px" : "28px");
    check(`the star atlas's buttons stand clear over ${PHONE ? "the legend's title" : "the words on how to turn it"}; at the height they had they lay on it`, stand.clear && !lower.clear, JSON.stringify([stand, lower]));
  };
  if (STARS) {
    const root = V + ".shadowRoot";
    const press = async (selector) => {
      const point = await placeOf("root.querySelector("+JSON.stringify(selector)+")");
      if (!point) throw new Error("The control is covered or missing: "+selector);
      await click(point.x, point.y, 80);
    };
    const choose = (key,value) => evaluate(`(()=>{const el=${root}.querySelector('[data-atlas-control="${key}"]'); el.value=${JSON.stringify(value)};el.dispatchEvent(new Event("change",{bubbles:true}));})()`);
    const settled = () => until("!"+V+".stage.rig.flight");
    await open("lens=laws");
    check("every catalogue piece has a star at its own address", await evaluate(`${L}.map.stars.size===${L}.library.pieces.length && ${L}.light.root.parent===${V}.stage.scene`));
    await shot(NAME+"-overview");
    await starButtons();
    const position = await state();
    await choose("model","cells.model.resolved_pump_composite@1");
    check("model membership lights the catalogue in place", await evaluate(`${L}.overviewCount().pieces===${L}.graph.members.get(${L}.primary).size`) &&
      JSON.stringify((await state()).target)===JSON.stringify(position.target));
    await shot(NAME+"-model");
    await choose("family","operator"); await settled();
    check("a family outside the model has no membership link", await evaluate(`!${root}.querySelector('[data-atlas-action="memberships"]') && ${L}.overviewCount().pieces===0`));
    await choose("family","channel"); await settled();
    await evaluate(`${root}.querySelector('[data-atlas-action="memberships"]').click()`);
    check("the selected family opens its recorded model memberships", await evaluate(`${L}.graph.bundles.get(${L}.selected)?.family==="channel" && ${L}.overviewCount().pieces===${L}.graph.bundles.get(${L}.selected).entries.length`));
    await choose("family",""); await settled();
    await press('[data-atlas-action="example"]'); await settled();
    check("the example shows the two real requirements",await evaluate(`${L}.relation==="requires" && ${L}.links.size===2`));
    await shot(NAME+"-requires");
    const destination="laws:cells.operator.scheduled_cell_replacement@1";
    const targetSelector='.label-star-target[data-label="'+destination+'"]:not(.is-off)';
    const target=await placeOf("root.querySelector("+JSON.stringify(targetSelector)+")");
    if (target) await click(target.x,target.y,30);
    else {
      if (PHONE && !(await evaluate(V+".state.viewOpen"))) await press(".view-toggle");
      await press('[data-atlas-action="follow"]');
      if (PHONE && (await evaluate(V+".state.viewOpen"))) await press(".view-toggle");
    }
    check("Follow takes the camera along the drawn curve",await evaluate(`${L}.path[0]?.edge.id===${JSON.stringify(destination)} && ${V}.stage.rig.flight?.path===${L}.path[0].curve`));
    await settled();
    await choose("relation","reads");await settled();
    check("the next stop has the three recorded read fields",await evaluate(`Array.from(${L}.links.values()).map(e=>e.edge.name).join(",")==="volume,extracellular_volume,membrane_area"`));
    await shot(NAME+"-reads");
    const fieldSelector='.label-star-target[data-label*="membrane_area"]:not(.is-off)';
    const field=await placeOf("root.querySelector("+JSON.stringify(fieldSelector)+")");
    if (field) await click(field.x,field.y,20);
    else {
      if (PHONE && !(await evaluate(V+".state.viewOpen"))) await press(".view-toggle");
      await press('.star-destinations button:last-child');
      if (PHONE && (await evaluate(V+".state.viewOpen"))) await press(".view-toggle");
    }
    await settled();
    check("the endpoint and both travelled links stay visible",await evaluate(`${L}.terminal && ${L}.path.length===2 && ${L}.path[1].edge.name==="membrane_area" && ${root}.querySelectorAll("[data-star-stop]").length===3`));
    const query=await evaluate("location.search.slice(1)");
    await open(query);
    check("a shared flight restores the endpoint and its path",await evaluate(`${L}.terminal && ${L}.path.at(-1).edge.name==="membrane_area" && ${L}.path.length===2`));
    await evaluate(`${root}.querySelector('[data-star-stop="0"]').click()`);
    check("a breadcrumb returns to that piece and relation",await evaluate(`${L}.trace==="cells.operator.site_occupant_replacement@1" && ${L}.relation==="requires" && !${L}.path.length`));
    await press('[data-atlas-action="overview"]');
    await press('[data-atlas-action="open-matrix"]');
    check("the matrix compares actual memberships",await evaluate(`${L}.mode==="compare" && ${root}.querySelectorAll(".star-matrix tbody tr").length>0 && ${root}.querySelector(".star-matrix [data-star-group='1']").textContent.includes(String(${L}.graph.compare(${L}.primary,${L}.other)[1].length))`));
    await press('.star-matrix [data-star-group="1"]');
    await shot(NAME+"-matrix");
    await press('[data-atlas-action="close-matrix"]');
    await page("Emulation.setEmulatedMedia",{features:[{name:"prefers-reduced-motion",value:"reduce"}]});
    await press('[data-atlas-action="example"]');
    await evaluate(`${L}.follow(${JSON.stringify(destination)})`);
    check("reduced motion lands immediately without a pulse",await evaluate(`!${V}.stage.rig.flight && !${L}.light.pulse.visible && ${L}.trace==="cells.operator.scheduled_cell_replacement@1"`));
    await open("lens=laws&lawFamily=cycle&still=1");
    check("families are grouped in the catalogue control", await evaluate(`${root}.querySelectorAll('[data-atlas-control="family"] optgroup').length >= 4`));
    await evaluate(`${root}.querySelector('[data-atlas-action="family-routes"]').click()`);
    await settled();
    check("the cycle family maps declared reads to the Binding family", await evaluate(`${L}.showFamilyRoutes && ${L}.familyBounds && ${L}.familyRoutes().get("binding").some(({source,edge})=>source.id==="cells.cycle.atp_driven_transporter_mass_action_positive@2" && edge.verb==="reads")`));
    await shot(NAME+"-family-connections");
    const legacy = new URLSearchParams({
      lens: "laws", trace: "scheduled_cell_replacement@1", lawRelation: "reads",
      lawModel: "resolved_pump_composite@1",
      lawTrail: JSON.stringify(["site_occupant_replacement@1", ["requires","laws:scheduled_cell_replacement@1"],
        ["reads","laws:field/scheduled_cell_replacement%401/reads/membrane_area"]]),
    });
    await open(legacy.toString());
    const currentField = fieldKey(currentID("scheduled_cell_replacement@1"),"reads","membrane_area");
    check("a v58 flight restores the field and both links under canonical IDs", await evaluate(`${L}.terminal && ${L}.path.length===2 && ${L}.path.at(-1).edge.id===${JSON.stringify(currentField)}`));
    await evaluate(`${V}.setLens("engine",true)`);
    check("leaving the atlas releases its sky and controls",await evaluate(`!${root}.querySelector(".laws-space,.star-overlay") && !${V}.stage.scene.children.includes(${V}.lenses.get("laws").light.root)`));
    await open("lens=engine&select=op.site_occupant_replacement@1");
    check("a v58 Engine operator link opens the canonical operator", (await state()).selected==="op.cells.operator.site_occupant_replacement@1");
    const router = "cells.operator.liquid_routing@1";
    await open("lens=engine&select=op." + router);
    const door = `[...${root}.querySelectorAll(".panel-door button")].find(button => button.textContent.includes(${JSON.stringify(router)}))`;
    check("the Liquid routing Engine card shows its verdict and opens Laws", (await state()).selected === "op." + router
      && (await state()).panel.includes("independent checker confirmed") && await evaluate(`Boolean(${door})`));
    await evaluate(`${door}?.click()`);
    await until(`${L}.trace === ${JSON.stringify(router)}`);
    await choose("relation", "scoped_conflict");
    check("the router can trace the shared-slot check with bath composition", await evaluate(`${L}.visibleEdges().some(edge =>
      edge.id === "laws:cells.operator.scheduled_bath_composition@1" && edge.note.includes("check overlap"))`));
    const lumen = "cells.assembly_mechanics.permeating_lumen@1";
    const elasticity = "laws:cells.assembly_mechanics.area_elasticity@1";
    await open(new URLSearchParams({ lens: "laws", select: "laws:" + lumen, lawRelation: "reads", still: "1" }).toString());
    check("the permeating lumen links to area elasticity from its declaration", await evaluate(`${L}.relation === "reads"
      && ${L}.visibleEdges().some(edge => edge.id === ${JSON.stringify(elasticity)} && edge.note.includes("projected area and tension"))`));
  } else if (ATLAS) {
    await open("lens=laws&still=1");
    const root = V + ".shadowRoot";
    const choose = (name, value) =>
      evaluate(
        `(() => { const el=${root}.querySelector('[data-atlas-control="${name}"]'); el.value=${JSON.stringify(value)}; el.dispatchEvent(new Event("change",{bubbles:true})); })()`,
      );
    const tap = (selector) => evaluate(`${root}.querySelector(${JSON.stringify(selector)}).click()`);
    const phoneMenu = async () => {
      if (PHONE && !(await evaluate(V + ".state.viewOpen"))) await tap(".view-toggle");
    };
    check(
      "the Laws tab opens the family atlas",
      await evaluate(L + '.mode==="atlas" && ' + L + ".drawing.anchors.size > " + L + ".library.pieces.length"),
    );
    await shot(NAME + "-map");
    const bridge = await evaluate(
      `(()=>{const v=${V},l=v.current,r=v.canvas.getBoundingClientRect();for(const b of l.graph.bundles.values()){const p=l.drawing.anchors.get(b.id);if(!p)continue;const q=v.stage.project(p,p.clone()),x=q.x+r.left,y=q.y+r.top;if(v.shadowRoot.elementFromPoint(x,y)===v.canvas && v.stage.pick(x,y,l.pickRoots)?.id===b.id)return {x,y,id:b.id};}return null;})()`,
    );
    check("a bridge can be picked in the rendered viewport", Boolean(bridge));
    if (bridge) {
      await click(bridge.x, bridge.y);
      check(
        "a pointer press opens the bridge membership groups",
        await evaluate(`${V}.state.selected===${JSON.stringify(bridge.id)} && ${L}.describe(${JSON.stringify(bridge.id)}).opens.some(g=>g.count>0)`),
      );
      await tap(".exp-back");
    }
    await phoneMenu();
    await choose("model", "");
    check(
      "the overview counts every nonempty model–family bridge",
      await evaluate(root + '.querySelector(".laws-tally").textContent.startsWith(' + L + '.graph.bundles.size+" bridges")'),
    );
    await choose("origin", "design");
    check(
      "the design-note filter has its own URL and shows only design entries",
      await evaluate(`new URL(location.href).searchParams.get("lawWhere")==="design" && ${L}.filtered().length===${L}.library.counts().where.design && ${L}.filtered().every(p=>!p.declared)`),
    );
    await choose("origin", "all");
    await tap('[data-atlas-action="example"]');
    check(
      "the example opens the declared piece with its own URL",
      await evaluate(L + '.mode==="wiring" && new URL(location.href).searchParams.get("trace")===' + L + ".trace"),
    );
    await phoneMenu();
    await choose("relation", "writes");
    check(
      "the write filter only draws declared targets",
      await evaluate("Object.values(" + L + '.traceLayers()).flat().every(e=>e.verb==="writes") && ' + L + ".traceLayers().fields.length>0"),
    );
    await choose("relation", "main");
    if (PHONE && (await evaluate(V + ".state.viewOpen"))) await tap(".view-toggle");
    await shot(NAME + "-wiring");
    await phoneMenu();
    // The field by the operator's current ID, as 3883e1ccd names the star atlas's fields (fieldKey of currentID).
    await choose("neighbour", fieldKey(currentID("site_occupant_replacement@1"), "writes", "site_bound_increment_fmol"));
    check(
      "the written field points to its receiving operator",
      await evaluate(
        L + ".describe(" + L + '.selected)?.opens.some(g=>g.title.includes("Engine map")&&g.items.some(e=>e.id==="laws:cells.operator.site_occupancy@1"))',
      ),
    );
    await tap(".exp-back");
    await phoneMenu();
    await choose("model", "cells.model.resolved_pump_water@2");
    await choose("compare", "cells.model.resolved_pump_replacement@1");
    check(
      "comparison displays each of the two models’ pieces once",
      await evaluate(
        `(()=>{const l=${L}, g=l.graph.compare(l.primary,l.other);return l.mode==="compare" && g.flat().length===new Set(g.flat().map(p=>p.id)).size && [...${root}.querySelectorAll(".laws-sets strong")].every((n,i)=>+n.textContent===g[i].length)})()`,
      ),
    );
    if (PHONE && (await evaluate(V + ".state.viewOpen"))) await tap(".view-toggle");
    await shot(NAME + "-compare");
    const url = await evaluate("location.search.slice(1)");
    await open(url);
    check(
      "reloading the comparison preserves the pair",
      await evaluate(L + '.mode==="compare" && ' + L + '.primary==="cells.model.resolved_pump_water@2" && ' + L + '.other==="cells.model.resolved_pump_replacement@1"'),
    );
    await phoneMenu();
    await choose("piece", "cells.operator.scheduled_cell_replacement@1");
    await phoneMenu();
    await tap('[data-atlas-action="trace"]');
    await tap(".exp-back");
    check(
      "returning to the pair restores the inspected piece",
      await evaluate(L + '.mode==="compare" && ' + L + '.selected==="laws:cells.operator.scheduled_cell_replacement@1"'),
    );
    await open("lens=cell&select=cap.channels&still=1");
    const mapped = await evaluate(
      `[...${root}.querySelectorAll(".panel-door button")].find(b=>b.textContent.includes("mapped")&&b.textContent.includes("Laws atlas"))?.textContent`,
    );
    check("the cell view offers its inventory mapping", Boolean(mapped));
    if (mapped)
      await evaluate(
        `[...${root}.querySelectorAll(".panel-door button")].find(b=>b.textContent.includes("mapped")&&b.textContent.includes("Laws atlas")).click()`,
      );
    check(
      "the cell opens exactly its mapped pieces",
      await until(L + '.anatomy==="cap.channels" && ' + L + ".filtered().length===" + L + '.cellMap.get("cap.channels").size'),
    );
  } else if (CASE === "main") {
    // ---------------------------------------------------------- the fifth view, with its room clear of the cards
    check("the page opens on lens=laws", await open("lens=laws"));
    let s = await state();
    check("the switch offers six views, the Laws library pressed", s.views.length === 6 && s.views.find((view) => view.id === "laws")?.pressed === "true", JSON.stringify(s.views));
    const card = await evaluate(`(() => { const r = ${V}.shadowRoot.querySelector("#cells-view").getBoundingClientRect(); return { right: r.right, hidden: ${V}.shadowRoot.querySelector("#cells-view").hidden }; })()`);
    check("the room is kept clear of the view card on the left (a left inset)", s.insets.left > 0 && Math.abs(s.insets.left - (card.right + 12)) < 30, JSON.stringify([s.insets, card]));
    const corners = await evaluate(`(() => { const v = ${V}, l = v.current, b = l.layout.bounds, w = l.layout.wall; const r = v.canvas.getBoundingClientRect(); const xs = []; for (const x of [b.minX, b.maxX]) for (const y of [0, w.y + w.h]) { const p = new v.stage.camera.position.constructor(x, y, b.maxZ); v.stage.project(p, p); xs.push(r.left + p.x); } return { min: Math.min(...xs), max: Math.max(...xs) }; })()`);
    check("and the room stands right of the card, nothing cut", corners.min >= card.right - 4 && corners.max <= WIDTH + 2, JSON.stringify([corners, card.right]));
    check("the names are written on the room", (await inked()) > 1000);
    const cases = await evaluate(`({ drawn: ${L}.cases.mesh.count, listed: ${L}.library.cases.length, legend: [...${V}.shadowRoot.querySelectorAll("cells-legend .legend-label")].map((label) => label.textContent) })`);
    check("the model families with no rows stand as closed cases, named in the legend", cases.drawn === CASES && cases.listed === CASES && cases.legend.some((text) => /^A closed case: a model family with no rows/.test(text)), JSON.stringify(cases));
    const rest = s;
    await shot(`${NAME}-rest`);
    await seenRow({ check, evaluate, where: "the library at rest" });

    // ---------------------------------------------------------- a real press on a bar
    const id = "cells.cycle.nak_atp_mass_action_positive@1";
    const at = await barAt(id);
    await click(at.x, at.y, 1500);
    s = await state();
    check("a real press on a piece's bar chooses it", s.selected === `laws:${id}`, String(s.selected));
    check("its panel says where the engine declares it", new RegExp(`Declared in\\s*${literally(fileOf(id))}, line ${lineOf(id)}(?!\\d)`).test(s.panel), (s.panel.match(/Declared in.{0,80}/) || [""])[0]);
    // Its status as the engine's files state it, by the one resolver: "not stated" where the manifest gives no level, else its level with its source.
    const stated = MANIFEST.pieces.find((piece) => piece.id === id)?.status;
    check(stated ? "and its level, with its scope in the engine's words and its record beside it" : "and that no level is stated, and says none", stated ? new RegExp(`Status${literally(stated)}[\\s\\S]*How it stands, in the engine's words[\\s\\S]*(Scope, in the engine's words: |Its scope is not given)`).test(s.panel) : /not stated: the engine's declarations give no level for it/.test(s.panel) && !/\b(established|qualified|landed)\b/i.test(s.panel), (s.panel.match(/.{0,60}(Status|established|qualified|landed).{0,80}/i) || [""])[0]);
    check("the panel links its Engine view box", /On the Engine view/.test(s.panel));
    await shot(`${NAME}-piece`);
    await seenRow({ check, evaluate, where: "a piece, its panel open", plant: false });
    const order = await evaluate(`${L}.order()`);
    await evaluate(`${V}.canvas.focus({ preventScroll: true })`);
    await key("]");
    s = await state();
    check("] steps to the next piece of the wall's order", s.selected === order[(order.indexOf(`laws:${id}`) + 1) % order.length], String(s.selected));
    await key("Escape");
    s = await state();
    check("Escape lets go", !s.selected, String(s.selected));

    // ---------------------------------------------------------- a model family: chosen by a press, found in the List; no word says older
    const family = "cells.model.resolved_pump_tissue@2";
    const caseAt = await evaluate(`(() => { const v = ${V}, item = v.current.layout.cases.find((c) => c.id === ${JSON.stringify(family)}); const p = new v.stage.camera.position.constructor(item.x, item.y, item.z + item.d / 2); v.stage.project(p, p); const r = v.canvas.getBoundingClientRect(); return { x: r.left + p.x, y: r.top + p.y }; })()`);
    await click(caseAt.x, caseAt.y, 1500);
    s = await state();
    check("a real press on a model family's case chooses it, and its panel says what it is", s.selected === `laws:${family}` && /A model family with no rows/.test(s.panel) && FAMILY_SAYS.test(s.panel), JSON.stringify([s.selected, s.panel.slice(0, 120)]));
    await shot(`${NAME}-family`);
    await evaluate(`${V}.toggleIndex(true)`);
    await sleep(400);
    const listed = await evaluate(`(() => { const root = ${V}.shadowRoot, search = root.querySelector("#cells-index-search"); search.value = "resolved_pump_tissue"; search.dispatchEvent(new Event("input")); return [...root.querySelectorAll("cells-index section")].map((section) => [section.querySelector("h3").textContent, [...section.querySelectorAll(".index-name")].map((name) => name.textContent)]); })()`);
    check("the List's search finds the model families by name, under Model families with no rows", JSON.stringify(listed.find(([label]) => label === "Model families with no rows")?.[1]) === JSON.stringify(["cells.model.resolved_pump_tissue@1", "cells.model.resolved_pump_tissue@2"]), JSON.stringify(listed));
    await evaluate(`(() => { const search = ${V}.shadowRoot.querySelector("#cells-index-search"); search.value = ""; search.dispatchEvent(new Event("input")); })()`);
    if (!(await evaluate(`${V}.state.legendOpen`))) await evaluate(`${V}.shadowRoot.dispatchEvent(new CustomEvent("cells-legend-toggle"))`);
    await sleep(400);
    await sleep(400);
    // The List names what the wall does not show: the v58 catalogue's legacy models with no active entry, as historical
    // bookmarks (3883e1ccd: the manifest no longer lists legacy model IDs).
    const legacy = await evaluate(`(() => { const section = [...${V}.shadowRoot.querySelectorAll("cells-index section")].find((item) => item.querySelector("h3").textContent.startsWith("Historical model bookmarks")); return section ? [section.querySelector("h3").textContent, section.querySelectorAll(".index-row").length, section.querySelector(".index-more")?.textContent || ""] : null; })()`);
    check("the List names the v58 catalogue's legacy model IDs with no active entry as historical bookmarks", HISTORICAL.length > 12 && legacy && legacy[0] === "Historical model bookmarks · v58" && legacy[1] === 12 && new RegExp(`and ${HISTORICAL.length - 12} more`).test(legacy[2]), JSON.stringify([legacy, HISTORICAL.length]));
    // A cited law's panel: its citation as the manifest states it.
    await evaluate(`${V}.select("laws:cells.route.proton_constant_field_leak@1")`);
    await sleep(1500);
    s = await state();
    check("a cited law's panel says its citation, where in it, its licence and how it departs", /Provenance\s*cited/.test(s.panel) && /Goldman-Hodgkin-Katz/.test(s.panel) && /Where in it\s*docs\/COMPARTMENT_PH_TRANSFER_DESIGN\.md/.test(s.panel) && /Licence\s*no numbers taken/.test(s.panel) && /Departs from it\s*it reads free h/.test(s.panel), s.panel.slice(0, 300));
    await evaluate(`${V}.shadowRoot.dispatchEvent(new CustomEvent("cells-legend-toggle"))`);
    await evaluate(`${V}.toggleIndex(false)`);
    await evaluate(`${V}.canvas.focus({ preventScroll: true })`);
    await key("Escape");
    s = await state();
    check("and Escape lets go of it", !s.selected && !(await evaluate(`${V}.state.legendOpen || ${V}.state.indexOpen`)), String(s.selected));

    // ---------------------------------------------------------- the card's search and its Family control
    const field = await placeOf(`root.querySelector("#cells-find")`);
    check("the card has a search field", Boolean(field));
    if (field) {
      await click(field.x, field.y, 300);
      for (const letter of "calcium") {
        await page("Input.dispatchKeyEvent", { type: "keyDown", key: letter, text: letter });
        await page("Input.dispatchKeyEvent", { type: "keyUp", key: letter });
        await sleep(60);
      }
      await sleep(600);
      s = await state();
      const typed = await evaluate(`${V}.shadowRoot.querySelector("#cells-find")?.value`);
      check("typing finds pieces, and the field keeps its focus and every letter", s.filter.query === "calcium" && typed === "calcium" && s.focus === "cells-find", JSON.stringify([s.filter.query, typed, s.focus]));
      check("and the legend names what the search finds", await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-legend .legend-label")].some((label) => /^Forward: found/.test(label.textContent))`));
      await shot(`${NAME}-search`);
      await evaluate(`(() => { const f = ${V}.shadowRoot.querySelector("#cells-find"); f.value = ""; f.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    }
    const before = await state();
    await evaluate(`(() => { const select = ${V}.shadowRoot.querySelector("#cells-mark"); select.value = "split"; select.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    // In software a frame of this view takes a while: the flight is waited for until it lands.
    const flew = await evaluate(`Boolean(${V}.stage.rig.flight)`);
    const landed = await until(`!${V}.stage.rig.flight`, 240);
    note(`the Family control's flight: started ${flew}, landed ${landed}`);
    s = await state();
    check("the card's Family control chooses a family, and the camera goes to its column", s.filter.family === "split" && (s.distance < before.distance - 1 || s.target.join() !== before.target.join()), JSON.stringify([s.filter.family, before.distance, s.distance]));
    await evaluate(`(() => { const select = ${V}.shadowRoot.querySelector("#cells-mark"); select.value = "all"; select.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    await sleep(1200);

    // ---------------------------------------------------------- the way back to the Engine view, and the door from it
    await evaluate(`${V}.select("laws:${id}", { fly: true })`);
    await sleep(1500);
    const back = await placeOf(`[...root.querySelectorAll("cells-panel .panel-list")].find((list) => list.querySelector("h4")?.textContent.startsWith("On the Engine view"))?.querySelector(".link-button")`);
    check("the panel's link to the piece's box can be pressed", Boolean(back));
    if (back) await click(back.x, back.y, 1800);
    s = await state();
    check("it opens the Engine view on the box that holds the piece's file", s.lens === "engine" && s.selected === GONE_BOX, JSON.stringify([s.lens, s.selected]));
    const words = await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel .panel-door button")].map((button) => button.textContent)`);
    const doorWords = words.find((text) => /in the Laws library/.test(text));
    const inPumps = await evaluate(`${V}.lenses.get("laws").library.inBox("${GONE_BOX}").length`);
    check("the box's panel has a door into the Laws library, with the declared pieces' count", new RegExp(`Show its ${inPumps} declared pieces? in the Laws library`).test(doorWords || ""), JSON.stringify([words, inPumps]));
    await shot(`${NAME}-engine-box`);
    const door = await placeOf(`[...root.querySelectorAll("cells-panel .panel-door button")].find((button) => /in the Laws library/.test(button.textContent))`);
    if (door) await click(door.x, door.y, 2000);
    s = await state();
    check("the door opens the library with the box's pieces picked out", s.lens === "laws" && s.filter.box === GONE_BOX && (await evaluate(`${L}.order().length`)) === inPumps, JSON.stringify([s.lens, s.filter]));
    await until(`!${V}.stage.rig.flight`, 240);
    s = await state();
    check("and the camera goes to them, away from the opening view", s.distance < rest.distance - 1 && s.target.join() !== rest.target.join(), JSON.stringify([rest.distance, s.distance, rest.target, s.target]));
    await shot(`${NAME}-door`);
    const close = await placeOf(`root.querySelector('[data-close="open"]')`);
    check("the card says what is picked out, with a Close", Boolean(close));
    if (close) await click(close.x, close.y, 900);
    s = await state();
    check("Close lets them go", !s.filter.box, JSON.stringify(s.filter));

    // ---------------------------------------------------------- a lost context, and a lost GPU process
    const ink = await inked();
    const lost = await evaluate(`(async () => { const v = ${V}, gl = v.stage.renderer.getContext(), ext = gl.getExtension("WEBGL_lose_context"); if (!ext) return { asked: false };
      const back = new Promise((done) => v.canvas.addEventListener("webglcontextrestored", () => done(true), { once: true }));
      ext.loseContext(); await new Promise((r) => setTimeout(r, 500)); const lostNow = gl.isContextLost(); ext.restoreContext();
      const came = await Promise.race([back, new Promise((r) => setTimeout(() => r(false), 5000))]); return { asked: true, lostNow, came }; })()`);
    await sleep(1500);
    const afterLoss = await inked();
    check("a lost WebGL context that comes back leaves the names written on the room", lost.asked && lost.lostNow && lost.came && afterLoss > 0 && Math.abs(afterLoss - ink) <= ink * 0.01, JSON.stringify([lost, ink, afterLoss]));
    await browser.send("Browser.crashGpuProcess", {});
    await sleep(6000);
    await evaluate(`${V}.stage.invalidate()`);
    await sleep(1500);
    const afterCrash = await inked();
    check("so does a lost GPU process, which takes the 2D canvases on the card with it", afterCrash > 0 && Math.abs(afterCrash - ink) <= ink * 0.01, JSON.stringify([ink, afterCrash]));
    await shot(`${NAME}-after-loss`);
  } else if (CASE === "gone") {
    // ---------------------------------------------------------- a box the Engine view does not draw
    check("the page opens on a piece whose box is not drawn", await open("lens=laws&select=laws:cells.cycle.nak_atp_mass_action_positive@1"));
    const s = await state();
    // The map's levels as the page carries them (the scene's statuses, each id and label, as whole words in any case), so that
    // a level renamed in the map's legend is still caught (17 December 2026: the hard-coded words had become old ones).
    const levels = await evaluate(`${V}.model.raw.statuses.flatMap((status) => [status.id, status.label])`);
    const quoted = (text) => levels.filter((word) => new RegExp(`\\b${word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/[_ ]/g, "[_ ]")}\\b`, "i").test(text));
    check("its panel quotes no level of any box", levels.length >= 14 && quoted(s.panel).length === 0, JSON.stringify(quoted(s.panel)) + " " + s.panel.slice(0, 200));
    check("planted: a level of a box written into the panel is caught", quoted(`${s.panel} In routine use.`).includes("In routine use"), JSON.stringify(quoted(`${s.panel} In routine use.`)));
    check("and offers no link to the box the page does not draw", !/On the Engine view/.test(s.panel));
    const links = await evaluate(`(() => { const v = ${V}, lens = v.current, bad = []; for (const id of [...lens.library.pieces.map((p) => "laws:" + p.id), ...lens.library.frames.map((f) => "laws:" + f.id)]) for (const group of lens.describe(id).related || []) for (const box of group.ids) { const part = v.model.get(box); if (!part || v.model.lensOf(part) !== "engine") bad.push(id + " -> " + box); } return bad; })()`);
    check("no panel of the library links a box the page does not draw", links.length === 0, links.slice(0, 3).join(", "));
    await shot(`${NAME}-piece`);
    check("the Engine view has no such box to open", (await open(`lens=engine&select=${GONE_BOX}`)) && !(await state()).selected);
  } else if (CASE === "address") {
    check("select=laws:<id> with no lens opens the library on that piece", (await open("select=laws:cells.channel.kir2p1_mh2@1")) && (await state()).selected === "laws:cells.channel.kir2p1_mh2@1" && (await state()).lens === "laws", JSON.stringify(await state()));
    await shot(`${NAME}-select`);
    check("and so it does from lens=engine", (await open("lens=engine&select=laws:cells.model.resolved_pump_tissue@3")) && (await state()).lens === "laws" && (await state()).selected === "laws:cells.model.resolved_pump_tissue@3", JSON.stringify(await state()));
    check("#laws in the address opens it too", (await open("x=1#laws")) && (await state()).lens === "laws");
    // Either spelling of a declared ID opens the one piece (the manifest's ID rule).
    await open("select=laws:cells.channel.kv1p5_mh@1");
    check("select=laws:cells.channel.kv1p5_mh@1 opens cells.channel.kv1p5_mh@1, the spelling it is declared with", (await evaluate(`${L}.selected`)) === "laws:cells.channel.kv1p5_mh@1" && /cells.channel.kv1p5_mh@1/.test((await state()).panel), String(await evaluate(`${L}.selected`)));
    // An old link in the other spelling: its piece is chosen, and the camera goes to it as for its own spelling.
    await open("lens=laws");
    const home = await state();
    await open("select=laws:cells.cycle.atp_driven_transporter_mass_action_positive@1");
    await until(`!${V}.stage.rig.flight`, 240);
    const there = await state();
    check("an old link in the other spelling chooses its piece, and the camera goes to it", (await evaluate(`${L}.selected`)) === "laws:cells.cycle.atp_driven_transporter_mass_action_positive@1" && (there.distance < home.distance - 1 || there.target.join() !== home.target.join()), JSON.stringify([home.distance, there.distance, home.target, there.target]));
    // An address naming what the wall does not show: the library opens and says so plainly.
    // Since 3883e1ccd (26 November 2026, "Update the Laws star atlas for the refactored registry") the manifest lists no
    // legacy model IDs, and two IDs these lines named are declared now: cells.model.resolved_tissue@1 is an active model
    // with no rows, and cells.channel.cav1p2_m2h@1 a channel law. Each claim is held on an ID it is still true of.
    const historical = "bioelectric_cell@1", oldPiece = "cells.channel.kv1p5_ml_dynamic_m@1";
    const said = {
      // A v58 legacy model with no active entry: a historical bookmark, in the words 3883e1ccd gave it.
      [historical]: (text) => HISTORICAL.includes(historical) && /Historical model/.test(text) && new RegExp(`${literally(historical)} was listed as a legacy model in the v58 catalogue at ${VIEWER_IDS.historical.revision.slice(0, 8)}\\. The current registry has no active entry for this bookmark\\.`).test(text),
      // IDs the manifest does not list at all, an old piece and an old model family among them: never called legacy.
      "assembly_regulated_cell@1": (text) => /Not declared/.test(text) && /The engine's declarations do not list assembly_regulated_cell@1: no active registry declares it/.test(text) && !/legacy/.test(text),
      // An old piece the engine's move table names (viewer-ids.json) and no active registry declares.
      [oldPiece]: (text) => !DECLARED.has(oldPiece) && Object.values(aliases).includes(oldPiece) && /The engine's declarations do not list cells.channel.kv1p5_ml_dynamic_m@1/.test(text) && !/legacy/.test(text),
    };
    for (const [id, says] of Object.entries(said)) {
      await open(`select=laws:${id}`);
      const s = await state();
      check(`select=laws:${id} opens the library and says plainly it is not shown`, s.lens === "laws" && s.selected === `laws:${id}` && says(s.panel) && (await evaluate(`${L}.litSlots.mesh.count + ${L}.litBars.mesh.count`)) === 0, s.panel.slice(0, 260));
    }
    await shot(`${NAME}-not-shown`);
    // A model family with no rows: its own panel, its case lit.
    await open("select=laws:cells.model.apical_vertex_mechanics@1");
    const family = await state();
    const lit = await evaluate(`${L}.litSlots.mesh.count`);
    check("select=laws:cells.model.apical_vertex_mechanics@1 opens a model family's panel, its case lit", family.selected === "laws:cells.model.apical_vertex_mechanics@1" && /A model family with no rows/.test(family.panel) && FAMILY_SAYS.test(family.panel) && lit === 1, JSON.stringify([family.panel.slice(0, 200), lit]));
    // The fuel kind: a row of the inner model with no piece of its own; its socket lit, and the cycle laws that run on it.
    await open("select=laws:cells.fuel_kind.maintained_chemical_reservoirs@1");
    const fuel = await state();
    check("select=laws:cells.fuel_kind.maintained_chemical_reservoirs@1 opens the inner model's row with no piece, its socket lit", /A row of cells.model.resolved_pump_tissue@3 · fuel kind/.test(fuel.panel) && /cells.cycle.nak_atp_mass_action_positive@1/.test(fuel.panel) && (await evaluate(`${L}.litSlots.mesh.count`)) === 1, fuel.panel.slice(0, 200));
    // A piece links where it is declared at the manifest's revision, and the words beside the link say so where the map's is another.
    await open("select=laws:cells.channel.kv1p5_mh@1");
    const links = await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel .sources li")].map((item) => ({ href: item.querySelector("a")?.href || null, text: item.textContent }))`);
    const meta = await evaluate(`${V}.model.meta`);
    const declared = links.find((link) => link.text.startsWith(fileOf("cells.channel.kv1p5_mh@1")) && new RegExp(`line ${lineOf("cells.channel.kv1p5_mh@1")}(?!\\d)`).test(link.text));
    const other = !meta.source_base_url.includes(MANIFEST.revision);
    check("a piece links the file it is declared in at the manifest's revision, with its line, and says so where the map's is another", Boolean(declared?.href?.includes(`/blob/${MANIFEST.revision}/${fileOf("cells.channel.kv1p5_mh@1")}`)) && (!other || new RegExp(`as declared at main ${MANIFEST.revision.slice(0, 8)}`).test(declared.text)) && links.every((link) => link.href?.includes(`/blob/${MANIFEST.revision}/`)), JSON.stringify([links, meta.revision]));
    // The Lean project's proofs on a piece's card, read beside the page the first time a card asks (src/lenses/laws_claims.js):
    // a failed numerical check said failed, in the same words as one checked; a piece no claim names in the library's words.
    check("a piece with a failed numerical check beside a checked one, and a piece no claim names, are found in the claims", Boolean(MIXED && UNNAMED), JSON.stringify([MIXED, UNNAMED]));
    if (MIXED) {
      await open(`select=laws:${MIXED}`);
      await until(panelSays("/Numerical check:/"), 120);
      const proofs = (await state()).panel;
      const counts = ["checked", "failed"].map((status) => `${new Set(claimsOf(MIXED).filter((claim) => claim.numerical === status).map((claim) => claim.id)).size} ${status}`);
      check(`${MIXED}: its card has its proofs in the Lean project, a failed check said failed beside one checked, with both counts`, /Proofs in the Lean project/.test(proofs) && /Numerical check: failed/.test(proofs) && /Numerical check: checked/.test(proofs) && counts.every((words) => proofs.includes(words)), proofs.slice(proofs.indexOf("Proofs in"), proofs.indexOf("Proofs in") + 400));
      await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel h4")].find((head) => head.textContent.startsWith("Proofs in the Lean project"))?.scrollIntoView({ block: "start" })`);
      await sleep(300);
      await shot(`${NAME}-proofs`);
      // A claim's title on the card opens the claim's own card, by its address.
      const failing = claimsOf(MIXED).find((claim) => claim.numerical === "failed");
      const title = await placeOf(`[...root.querySelectorAll("cells-panel .item-label.link-button")].find((button) => button.textContent === ${JSON.stringify(failing.title)})`);
      if (title) await click(title.x, title.y, 1500);
      await until(panelSays("/Numerical comparisons/"), 120);
      const claimCard = await state();
      check(`a claim's title on ${MIXED}'s card opens that claim's own card, its check said failed`, Boolean(title) && claimCard.selected === `laws:claim/${failing.id}` && /Numerical checkfailed/.test(claimCard.panel), JSON.stringify([Boolean(title), claimCard.selected]));
    }
    if (UNNAMED) {
      await open(`select=laws:${UNNAMED}`);
      await until(panelSays("/No direct Lean claim listed|could not be read/"), 120);
      const none = (await state()).panel;
      const part = none.slice(none.indexOf("Proofs in the Lean project"));
      check(`${UNNAMED}: no claim names it, and its card says "No direct Lean claim listed", never open`, /No direct Lean claim listed/.test(part) && !/\bopen\b/i.test(part.slice(0, part.indexOf("Every claim"))), part.slice(0, 300));
    }
    await open(`select=${encodeURIComponent("laws:claims")}`);
    await until(panelSays("/Naming no piece of the manifest/"), 120);
    const list = (await state()).panel;
    check("select=laws:claims opens the list of every claim, those that name no piece of the manifest first", (await state()).selected === "laws:claims" && /Every claim of the Lean project's index/.test(list) && /Naming no piece of the manifest/.test(list) && new RegExp(`Claims${CLAIMS.claims.length} claims`).test(list), list.slice(0, 400));
    await shot(`${NAME}-claims`);
    await reviewedCard();
    // The engine's page, where there is one: its file linked at the manifest's revision, and its one sentence, said to be the engine's.
    if (PAGED) {
      await open(`select=laws:${PAGED.id}`);
      await until(panelSays("/Status/"), 120);
      const paged = (await state()).panel;
      const pageLink = await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel .sources a")].map((a) => a.href).find((href) => href.includes(${JSON.stringify(PAGED.page.path.replace(/@/g, "%40"))}) || href.includes(${JSON.stringify(PAGED.page.path)})) || null`);
      check(`${PAGED.id}: its card gives its page in the engine's library, linked at the manifest's revision, and its one sentence as the engine's`, paged.includes(`In one sentence, from its page in the engine's library: ${PAGED.page.sentence}`) && Boolean(pageLink?.includes(MANIFEST.revision)), String(pageLink));
    }
    // The Engine map's part with the Lean totals has a door to the list.
    await open("lens=engine&select=val.lean_proofs");
    const leanDoor = await placeOf(`[...root.querySelectorAll("cells-panel .panel-door button")].find((button) => /^List every Lean claim in the Laws library/.test(button.textContent))`);
    if (leanDoor) await click(leanDoor.x, leanDoor.y, 2200);
    await until(panelSays("/Naming no piece of the manifest/"), 120);
    const opened = await state();
    check("the Engine map's Lean part has a door that opens the list of every claim", Boolean(leanDoor) && opened.lens === "laws" && opened.selected === "laws:claims", JSON.stringify([Boolean(leanDoor), opened.lens, opened.selected]));
    // A unit of the Protein atlas: a door onto its declared law, and words with no door for a law the manifest does not list.
    await open("select=unit.U09");
    let unit = await state();
    const unitDoors = await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel .panel-door")].map((door) => ({ text: door.textContent, button: Boolean(door.querySelector("button")) }))`);
    // A declared law's door names it by its current ID; the laws no active model declares are named as the unit's panel
    // names them, by the inventory's own IDs (src/lenses/laws_card.js, doorsFor and unitLaws, which 3883e1ccd left so; the
    // same commit's law-port case below reads those lines by the inventory's ID too).
    check("a unit's panel has a door onto its declared law, and says of each other law that no active model declares it, with no door", unitDoors.some((door) => door.button && /^Explore cells.channel.kv1p5_mh@1 in the Laws atlas/.test(door.text)) && unitDoors.filter((door) => !door.button).length === 1 && /^No active model declares these laws of this unit: kv1p5_ml_dynamic_m@1, kv1p5s_ml_slow_dynamic_m@1\./.test(unitDoors.find((door) => !door.button).text), JSON.stringify([unit.lens, unitDoors]));
    await shot(`${NAME}-unit-doors`);
    const unitDoor = await placeOf(`[...root.querySelectorAll("cells-panel .panel-door button")].find((button) => /^Explore cells.channel.kv1p5_mh@1 in the Laws atlas/.test(button.textContent))`);
    if (unitDoor) await click(unitDoor.x, unitDoor.y, 2200);
    unit = await state();
    check("the unit's door opens the library on that law, chosen", unit.lens === "laws" && (await evaluate(`${L}.selected`)) === "laws:cells.channel.kv1p5_mh@1" && /cells.channel.kv1p5_mh@1/.test(unit.panel), JSON.stringify([unit.lens, unit.selected]));
    // A unit of each mark of the law-port inventory: its law, a colon, and that mark's words, in one line that opens nothing.
    // U41's two laws share the fold mark; U42's law has words of its own since the engine built it again under a new name
    // (law_port.js, MOVED_SINCE; D386), which its line says in the same one line.
    check(`a unit whose every law the law-port table marks "port as is", none of them declared, is found (${PORT_AS_IS?.join(" ")})`, Boolean(PORT_AS_IS));
    for (const [id, law] of [...(PORT_AS_IS ? [PORT_AS_IS] : []), ["U41", "er_calcium_pump_positive@1"], ["U42", "ncx_3na_1ca_symmetric_barrier@1"], ["U47", "mitochondrial_passive_continuous_si@1"], ["U37", "junction_flux() in the nominal profile"]]) {
      const row = PORT.rows.find((item) => item.units.includes(id) && (item.has_id ? item.law === law : true));
      await open(`select=unit.${id}`);
      const doors = await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel .panel-door")].map((door) => ({ text: door.textContent, button: Boolean(door.querySelector("button")) }))`);
      const words = doors.filter((door) => !door.button);
      check(`unit.${id}: one line, ${law} and the words for "${row?.mark}", and no door into the Laws library`, Boolean(row) && words.length === 1 && words[0].text.trim().startsWith(law) && words[0].text.trim().endsWith(`: ${phraseOf(row)}`) && !doors.some((door) => door.button && /Laws library/.test(door.text)), JSON.stringify(doors));
      await evaluate(`${V}.shadowRoot.querySelector("cells-panel .panel-door.quiet")?.scrollIntoView({ block: "center" })`);
      await sleep(300);
      await shot(`${NAME}-unit-${id}`);
    }
    // A law the table marks that the manifest now declares is a door, whatever the table says (schema/LAWS_LIBRARY.md).
    if (PORT_DECLARED) {
      const id = PORT_DECLARED.units[0];
      await open(`select=unit.${id}`);
      const doors = await evaluate(`[...${V}.shadowRoot.querySelectorAll("cells-panel .panel-door")].map((door) => ({ text: door.textContent, button: Boolean(door.querySelector("button")) }))`);
      check(`unit.${id}: ${PORT_DECLARED.law}, which the table marks "${PORT_DECLARED.mark}" and the manifest declares, opens its door, and the mark's words are not said`, doors.some((door) => door.button && new RegExp(`^Explore ${literally(currentID(PORT_DECLARED.law))} in the Laws atlas`).test(door.text.trim())) && !doors.some((door) => !door.button && door.text.includes(PORT_DECLARED.law)), JSON.stringify(doors));
      await shot(`${NAME}-unit-${id}-declared`);
    }
    // What the view leaves behind: the Cell view opened after it is as the Cell view opened alone.
    const look = () => evaluate(`(() => { const v = ${V}, st = v.stage, r = st.renderer; return { sun: st.sun.position.toArray().map((x) => +x.toFixed(3)), shadow: st.sun.castShadow, limits: { ...st.rig.limits }, environment: Boolean(st.scene.environment), exposure: +r.toneMappingExposure.toFixed(3), toneMapping: r.toneMapping, bloom: st.finish?.bloom?.strength ?? 0, insets: st.insets || {}, sky: +st.sky.intensity.toFixed(3) }; })()`);
    await open("lens=cell");
    const alone = await look();
    await open("lens=laws");
    await evaluate(`${V}.setLens("cell", true)`);
    await sleep(2500);
    const after = await look();
    check("the Cell view opened after the library is as it is opened alone: light, shade, bloom, limits and insets", JSON.stringify(after) === JSON.stringify(alone), JSON.stringify([alone, after]));
  } else if (CASE === "text") {
    // Where no 3D can be drawn, the page gives the same content as text: the library's list and panel too.
    check("the page opens on lens=laws without 3D", await open("lens=laws"));
    const said = await evaluate(`${V}.shadowRoot.querySelector(".fallback")?.textContent || ""`);
    check("it says that 3D is not available", /3D drawing is not available/.test(said), said);
    const listed = await evaluate(`${V}.sections().map((section) => [section.label, section.entities.length])`);
    check("the list holds the library's families, models, cases and what it does not show", listed.length >= 15 && listed.some(([label, n]) => label === "Models" && n === RACKS) && listed.some(([label, n]) => label === "Model families with no rows" && n === CASES) && HISTORICAL.length > 0 && listed.some(([label, n]) => label === "Historical model bookmarks · v58" && n === HISTORICAL.length), JSON.stringify([listed.slice(-4), HISTORICAL.length]));
    await evaluate(`${V}.select("laws:cells.channel.kir2p1_mh2@1")`);
    await sleep(800);
    const s = await state().catch(() => null);
    const panel = await evaluate(`(() => { const p = ${V}.shadowRoot.querySelector("cells-panel"); return p && !p.hidden ? p.textContent : ""; })()`);
    // Its Status row is the resolver's (src/lenses/laws_standing.js): "not stated" where the manifest gives no level, else a level with its source.
    const kir = MANIFEST.pieces.find((piece) => piece.id === "cells.channel.kir2p1_mh2@1");
    check("a piece chosen from the list has its panel, its status as the engine's files state it", kir?.status ? new RegExp(`Status${literally(kir.status)}[\\s\\S]*How it stands, in the engine's words[\\s\\S]*(Scope, in the engine's words: |Its scope is not given)`).test(panel) : /not stated: the engine's declarations give no level for it/.test(panel), panel.slice(0, 120));
    // Its proofs in the Lean project come in as text too, read beside the page, and the list of every claim answers.
    await until(panelSays("/Proofs in the Lean project[\\s\\S]*(Lean proof:|No direct Lean claim listed)/"), 120);
    check("where no 3D can be drawn, a piece's card has its proofs in the Lean project", await evaluate(panelSays("/Proofs in the Lean project[\\s\\S]*(Lean proof:|No direct Lean claim listed)/")));
    await evaluate(`${V}.select("laws:claims")`);
    await until(panelSays("/Naming no piece of the manifest/"), 120);
    check("and the list of every claim answers its address", await evaluate(panelSays("/Naming no piece of the manifest/")));
  } else if (CASE === "phone") {
    check("the page opens on lens=laws", await open("lens=laws"));
    // Six tabs may not all fit a narrow phone: the row then scrolls inside the bar, and the tab of the view shown is in sight (viewer.js showPressedTab).
    const fit = await evaluate(`(() => { const root = ${V}.shadowRoot, box = root.querySelector(".switch"), buttons = [...box.querySelectorAll("button")]; const r = box.getBoundingClientRect(), pressed = box.querySelector('[aria-pressed="true"]').getBoundingClientRect(); return { count: buttons.length, scroll: box.scrollWidth - box.clientWidth, left: r.left, right: r.right, seen: pressed.left >= r.left - 0.5 && pressed.right <= r.right + 0.5, page: document.documentElement.scrollWidth - document.documentElement.clientWidth, words: buttons.map((b) => b.textContent) }; })()`);
    check(`the six views' switch fits a ${WIDTH} px phone, the library's tab in sight`, fit.count === 6 && fit.left >= 0 && fit.right <= WIDTH && fit.seen && fit.page <= 0, JSON.stringify(fit));
    let s = await state();
    check("no room is kept on the left on a phone", !s.insets.left, JSON.stringify(s.insets));
    // The phone's second pass (17 November 2026): the bar on one row, every switch of it at least 44 px; the library's card
    // folded to one line under the bar, so that the wall is the picture; a real press opens the card with its search, and folds it.
    const phone = () =>
      evaluate(`(() => {
        const root = ${V}.shadowRoot, shown = (el) => Boolean(el) && el.getClientRects().length > 0, edges = (el) => { const r = el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom].map(Math.round); };
        const kids = [...root.querySelector(".bar").children].filter(shown).map((el) => el.getBoundingClientRect()).filter((r) => r.width > 1); // the page's name put out of sight is 1 px
        const presses = [...root.querySelectorAll(".bar button")].filter(shown).map((el) => { const r = el.getBoundingClientRect(); return Math.round(Math.min(r.width, r.height)); });
        const toggle = root.querySelector(".view-toggle"), card = root.querySelector(".view");
        return { barRow: kids.every((a) => kids.every((b) => a.top < b.bottom - 1 && b.top < a.bottom - 1)), least: Math.min(...presses), squeeze: root.querySelector(".bar").dataset.squeeze || "",
          toggle: shown(toggle) ? { box: edges(toggle), says: toggle.textContent, expanded: toggle.getAttribute("aria-expanded") } : null, card: shown(card) ? edges(card) : null, find: shown(root.querySelector("#cells-find")) };
      })()`);
    let p = await phone();
    check(`on a ${WIDTH} px phone the bar stands on one row, each of its buttons at least 44 px`, p.barRow && p.least >= 44, JSON.stringify(p));
    check("the library's card is folded to one line under the bar, at least 44 px tall, naming the library", Boolean(p.toggle) && p.card === null && p.toggle.box[3] - p.toggle.box[1] >= 44 && /Laws library/.test(p.toggle.says) && p.toggle.expanded === "false", JSON.stringify(p));
    const fold = await placeOf(`root.querySelector(".view-toggle")`);
    if (fold) await click(fold.x, fold.y, 600);
    p = await phone();
    check("a real press opens the card under its line, with its search", Boolean(fold) && Boolean(p.card) && p.toggle.expanded === "true" && p.card[1] >= p.toggle.box[3] && p.find, JSON.stringify(p));
    if (fold) await click(fold.x, fold.y, 600);
    p = await phone();
    check("and a real press on the line folds it again", p.card === null && p.toggle?.expanded === "false", JSON.stringify(p));
    // A piece named in the address on a phone: the room is laid out again for the tall screen after the piece was chosen,
    // and the piece is framed in the new room, in the picture above the panel's sheet (17 November 2026: it stood far above the screen).
    check("select=laws:<id> opens the library on a phone, with the piece chosen", (await open("select=laws:cells.channel.kir2p1_mh2@1")) && (await state()).selected === "laws:cells.channel.kir2p1_mh2@1");
    await sleep(2200);
    const named = await barAt("cells.channel.kir2p1_mh2@1");
    const sheet = await evaluate(`(() => { const p = ${V}.shadowRoot.querySelector("cells-panel"); const r = p && !p.hidden ? p.getBoundingClientRect() : null; return r && r.height ? Math.round(r.top) : ${HEIGHT}; })()`);
    check("the piece named in the address stands in the picture, between the bar and the panel", Boolean(named) && named.x >= 0 && named.x <= WIDTH && named.y >= 56 && named.y <= sheet, JSON.stringify([named, sheet]));
    await shot(`${NAME}-named`);
    await seenRow({ check, evaluate, where: "on a phone, the piece named in the address" });
    await shot(`${NAME}-rest`);
    await evaluate(`${V}.select("laws:cells.cycle.nak_atp_mass_action_positive@1", { fly: true })`);
    await sleep(2000);
    s = await state();
    check("a piece chosen opens the panel as a sheet, and the picture keeps room above it", s.selected === "laws:cells.cycle.nak_atp_mass_action_positive@1" && s.insets.bottom > 0 && !s.insets.left, JSON.stringify(s.insets));
    await shot(`${NAME}-piece`);
    // The claim of finding 10 on a phone: its recorded result whole, inside the sheet.
    await reviewedCard();
    // The star atlas, as a shared link opens it.
    await page("Page.navigate", { url: `${process.env.CHECK_BASE || base}?lens=laws&still=1` });
    await until(`Boolean(${V}?.shadowRoot.querySelector(".star-overlay .star-console button"))`, 240);
    await sleep(1500);
    await starButtons();
    // Held sideways, a small phone has them beside that title, at the foot, not in the middle of the atlas.
    await page("Emulation.setDeviceMetricsOverride", { width: 667, height: 375, deviceScaleFactor: 1, mobile: true });
    await sleep(600);
    const footed = (bottom) => evaluate(`(() => { const root = ${V}.shadowRoot, over = root.querySelector(".star-overlay"); over.style.bottom = ${JSON.stringify(bottom)}; const box = root.querySelector(".star-console").getBoundingClientRect(), title = root.querySelector(".legend-toggle").getBoundingClientRect(); over.style.bottom = ""; return { left: box.left, title: title.right, top: box.top, clear: title.width > 0 && box.left >= title.right && box.top > 280 && box.bottom <= innerHeight }; })()`);
    const atFoot = await footed(""), before = await footed("82px");
    check("on a small phone held sideways the star atlas's buttons stand at the foot, beside the legend's title; at the height an upright phone has they stood in the atlas", atFoot.clear && !before.clear, JSON.stringify([atFoot, before]));
    await shot(`${NAME}-sideways`);
  }
  const errors = pageLog.filter((line) => /error|exception|rejection|blocked/i.test(line));
  check("the page logged no error", errors.length === 0, errors.slice(0, 3).join(" / "));
  const thrown = await evaluate(`(window.__pageErrors || []).slice(0, 3)`);
  check("the page threw no error", thrown.length === 0, thrown.join(" / "));
} catch (error) {
  failed = error;
} finally {
  await browser?.end();
  server.close();
  release();
}
if (failed) {
  console.error(`check_laws: ${failed.stack || failed}`);
  process.exit(2);
}
const passed = results.filter(Boolean).length;
console.log(`${passed} of ${results.length} checks passed`);
process.exit(passed === results.length ? 0 : 1);
