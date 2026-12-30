#!/usr/bin/env node
// Checks a species' life stages in the Scope view (schema/SPECIES_STAGES.md) with real pointer and key input, on a
// check-only scene: the page's own, with a made-up species (tests/fixtures/stages/species/dewkin.json) read in by the
// species and entries readers, and a check-only catalogue of runs holding one made-up run that fills one of its spans.
// The scene and the runs are written under the pictures' folder and never published.
//
//   node tools/check_stages.mjs [PICTURES_DIR]
//   CASE=wide|720|phone|360   the window: 1440 by 900, 1280 by 720, 400 by 844, 360 by 780 (wide by default)
//   THEME=dark                the dark theme (light by default)
//   NAME=...                  the name the pictures are written under (stages-<case> by default)
//
// What it holds: the species opens on the stage its block names (its egg, a cell a millimetre across), not its file's
// own; the strip stands as the page's one timeline, a stop for each stage, the one named and not drawn hollow; play
// shows where the run fills a span and only there; a press on a drawn stage's stop makes the plain change (held, through
// an empty picture, held) with "Illustration: not a run" on the picture, and the address follows (`stage=`); a press on
// the named stage opens what is known of it; the keyboard goes stage by stage; play plays the run's span and stops; the
// Protein atlas says it is the organism's; an address's stage opens it, a named one its card, an unknown one the
// opening stage; a species without stages shows no strip. Every wait is on the page's own state.
//
// And of a drawn life (the repository's own frog): that nothing of it is made or fetched before Play is pressed on the strip of stages, what a press begins and
// how it is left again (the browser's back, the strip's own way out, another species); then, by its link (`life=1`), its stops, its words, a hand on the strip before anything is made, each stop's own link,
// the way from stop to stop with something drawn at every moment, its plain form under "Colour: Status", and its arrival at the adult's own picture.
// The server makes the life's shapes at their first asking (two minutes, or several on a busy machine); they are kept, and a second run does not wait for them.
//
// One browser, through the browser lock (tools/lib/browser_lock.mjs). The first page of the fresh browser is not pictured.

import { spawnSync } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { createServer } from "./serve.mjs";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { DEFAULT_SCENE, ROOT } from "./lib/build_page.mjs";
import { seenRow } from "./lib/seen_text.mjs";
import { syntheticIndex, syntheticRun } from "../tests/helpers/synthetic_replay.mjs";

const CASES = { wide: [1440, 900], 720: [1280, 720], phone: [400, 844], 360: [360, 780] };
const CASE = process.env.CASE || "wide";
const [WIDTH, HEIGHT] = CASES[CASE] || CASES.wide;
const THEME = process.env.THEME || "light";
const NAME = process.env.NAME || `stages-${CASE}`;
const PICTURES = path.resolve(process.argv[2] || path.join(ROOT, "out", "check-stages"));
const HERE = path.join(PICTURES, `${NAME}-scene`);
const RUN_ID = "e07-v1--stages-check--seed1"; // the id the made-up species' span names

const results = [];
const check = (name, ok, detail = "") => {
  results.push(Boolean(ok));
  console.log(`${ok ? "pass" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
};

// ------------------------------------------------------------ the check-only scene and runs

await mkdir(path.join(HERE, "runs"), { recursive: true });
const overlay = JSON.parse(await readFile(path.join(ROOT, "data", "architecture", "overlay.json"), "utf8"));
const capabilities = Object.fromEntries(overlay.capabilities.map((item) => [item.id, item.scale]));
const READER = `
import json, sys
sys.path.insert(0, sys.argv[1])
from lib import entries
request = json.load(sys.stdin)
found, shapes, models, warnings, remarks = entries.read_entries(request["species"], None, None, request["capabilities"])
print(json.dumps({"species": found, "shapes": shapes, "warnings": warnings}))
`;
const read = spawnSync("python3", ["-I", "-c", READER, path.join(ROOT, "tools")], { input: JSON.stringify({ species: path.join(ROOT, "tests", "fixtures", "stages", "species"), capabilities }), encoding: "utf8" });
if (read.status !== 0) throw new Error(`the species reader failed: ${read.stderr}`);
const fixture = JSON.parse(read.stdout);
const scene = JSON.parse(await readFile(DEFAULT_SCENE, "utf8"));
// The same animal under another id, opening on its file's own stage (its block names no other).
const own = JSON.parse(JSON.stringify(fixture.species[0]));
Object.assign(own, { id: "dewkin-own", label: "Dewkin, opening on its adult", order: 96 });
delete own.stages.opens_on;
scene.species = [...scene.species.filter((item) => !item.id.startsWith("dewkin")), ...fixture.species, own];
scene.shapes = { ...(scene.shapes || {}), ...fixture.shapes };
const sceneFile = path.join(HERE, "scene.json");
await writeFile(sceneFile, JSON.stringify(scene));
// One made-up run, a small sheet over three minutes, for the span from the egg to its first division.
const made = syntheticRun({ rings: 1, disc: 1, end: 180, interval: 30, arm: "stages-check", seed: 1 });
made.entry.file = `runs/${RUN_ID}.json`;
await writeFile(path.join(HERE, "runs", `${RUN_ID}.json`), JSON.stringify(made.file));
await writeFile(path.join(HERE, "runs", "index.json"), JSON.stringify(syntheticIndex({ label: "A made-up run for the life stages' check", plain: "Made up for tools/check_stages.mjs." }, [made.entry])));
check("the made-up species is read with its stages, and no warning but the fixture's own default", fixture.species.length === 1 && Boolean(fixture.species[0].stages) && fixture.warnings.every((line) => /default/.test(line)), JSON.stringify(fixture.warnings));
check("the made-up run carries the id its span names", made.entry.id === RUN_ID, made.entry.id);

// ------------------------------------------------------------ the browser

const release = await acquireBrowser();
const server = createServer({ offline: true, scene: sceneFile, runs: path.join(HERE, "runs"), log: () => {} });
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const base = `http://127.0.0.1:${server.address().port}/`;
const thrown = [];
const browser = await launchPage({ profile: release.profile, width: WIDTH, height: HEIGHT, within: 30000, hideScrollbars: true, onMessage: (message) => message.method === "Runtime.exceptionThrown" && thrown.push(message.params.exceptionDetails?.exception?.description?.split("\n").slice(0, 2).join(" ") ?? "an error") });
const { page, evaluate } = browser;
const V = "document.querySelector('cells-viewer')";
const L = `${V}.lenses.get("cell")`;
/** Wait, on the page's own state, until `expression` holds (at most `ms`): its value, or null. */
const waitFor = (expression, ms = 15000) => evaluate(`(async () => { const until = performance.now() + ${ms}; while (performance.now() < until) { try { const value = (${expression}); if (value) return value; } catch {} await new Promise((r) => setTimeout(r, 40)); } return null; })()`);
const drawn = () => evaluate(`new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))`);
const open = async (query, scope = true) => {
  await page("Page.navigate", { url: `${base}?${query}&theme=${THEME}` });
  const ready = await waitFor(`${V} && ${V}.current && ${V}.stage && !${V}.stage.rig.flight && ${scope ? L : "true"} && document.fonts.status === "loaded"`, 30000);
  await drawn();
  return ready;
};
const shot = async (name) => {
  await drawn();
  await writeFile(path.join(PICTURES, `${NAME}-${name}.png`), Buffer.from((await page("Page.captureScreenshot", { format: "png" })).data, "base64"));
};
const mouse = (type, x, y, extra = {}) => page("Input.dispatchMouseEvent", { type, x, y, button: "left", buttons: 1, clickCount: 1, ...extra });
const click = async (x, y) => {
  await mouse("mouseMoved", x, y, { button: "none", buttons: 0 });
  await mouse("mousePressed", x, y);
  await mouse("mouseReleased", x, y, { buttons: 0 });
};
const key = async (name, code) => {
  await page("Input.dispatchKeyEvent", { type: "rawKeyDown", key: name, code: name, windowsVirtualKeyCode: code });
  await page("Input.dispatchKeyEvent", { type: "keyUp", key: name, code: name, windowsVirtualKeyCode: code });
};
/** What the strip and the Scope view show. */
const strip = () =>
  evaluate(`(() => {
    const v = ${V}, root = v.shadowRoot, tl = root.querySelector("cells-timeline"), lens = ${L};
    const box = (el) => { const r = el.getBoundingClientRect(); return [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)]; };
    const shown = (el) => Boolean(el && !el.hidden && el.offsetParent !== null);
    return {
      shown: shown(tl), stages: tl.classList.contains("is-stages"), box: shown(tl) ? box(tl) : null,
      stops: [...tl.querySelectorAll(".tl-stop")].map((b) => ({ stage: b.dataset.stage, named: b.classList.contains("is-named"), current: b.hasAttribute("aria-current"), label: b.getAttribute("aria-label"), box: box(b), name: b.querySelector(".tl-stop-name")?.textContent || null })),
      play: shown(tl.querySelector(".tl-play")), slider: tl.querySelector(".tl-range").getAttribute("aria-label"), value: tl.querySelector(".tl-range").getAttribute("aria-valuetext"),
      read: tl.querySelector(".tl-read")?.textContent, stage: lens.stageId, weight: lens.pictureWeight, changing: Boolean(lens.change),
      levels: lens.currentStops.map((s) => s.id).join(" "), caveat: root.querySelector(".caveat")?.hidden ? null : root.querySelector(".caveat")?.textContent,
      caveatBox: shown(root.querySelector(".caveat")) ? box(root.querySelector(".caveat")) : null,
      barBox: shown(root.querySelector(".scalebar")) ? box(root.querySelector(".scalebar")) : null,
      address: location.search, u: lens.u, playing: lens.stagePlayer.playing, time: lens.stagePlayer.time,
      panel: root.querySelector("cells-panel").hidden ? null : root.querySelector("cells-panel").textContent.slice(0, 400),
    };
  })()`);
const stopAt = async (stage) => (await strip()).stops.find((stop) => stop.stage === stage);
const pressStop = async (stage) => {
  const stop = await stopAt(stage);
  if (!stop) throw new Error(`no stop for ${stage}`);
  await click((stop.box[0] + stop.box[2]) / 2, (stop.box[1] + stop.box[3]) / 2);
};
const overlaps = (a, b) => a && b && a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

try {
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: WIDTH < 760 });
  // The fresh browser's first page is not pictured: a stated window of up to eight seconds for a first WebGL context to be lost and come back.
  await open("lens=engine", false);
  await evaluate(`new Promise((resolve) => { const c = ${V}.shadowRoot.querySelector("canvas"); c.addEventListener("webglcontextrestored", () => resolve("restored")); setTimeout(() => resolve("none in the window"), 8000); })`);

  // It opens on the stage its block names: the egg, one cell a millimetre across, ending at its cell.
  check("the made-up species opens", await open("entry=dewkin&lens=cell"));
  let s = await strip();
  check("it opens on the stage its block names (the egg), not its file's own (the adult)", s.stage === "egg" && s.levels === "molecule cell", JSON.stringify([s.stage, s.levels]));
  check("the address names no stage for the stage it opens on", !/stage=/.test(s.address), s.address);
  check("the strip stands as the page's one timeline, a stop for each of its four stages", s.shown && s.stages && s.stops.map((stop) => stop.stage).join(" ") === "egg two-cell larva adult", JSON.stringify(s.stops.map((stop) => stop.stage)));
  check("the stage named and not drawn is hollow and says so; the others are not", s.stops.filter((stop) => stop.named).map((stop) => stop.stage).join(" ") === "two-cell" && /named, not drawn/.test(s.stops.find((stop) => stop.named).label), JSON.stringify(s.stops.map((stop) => [stop.stage, stop.named, stop.label])));
  check("the stop of the stage shown is marked", s.stops.find((stop) => stop.current)?.stage === "egg");
  check("the slider is named for the stages, and its read-out names the stage shown", s.slider === "Life stage" && /DS 1 · Egg/.test(s.read), JSON.stringify([s.slider, s.read]));
  check(WIDTH >= 760 ? "on a wide window each stop carries its short name" : "on a phone the stops carry no names", WIDTH >= 760 ? s.stops.every((stop) => stop.name) : s.stops.every((stop) => !stop.name), JSON.stringify(s.stops.map((stop) => stop.name)));
  if (WIDTH < 760) check("on a phone each stop is a target as large as a touch needs (44 px)", s.stops.every((stop) => stop.box[2] - stop.box[0] >= 44 && stop.box[3] - stop.box[1] >= 44), JSON.stringify(s.stops.map((stop) => stop.box)));
  // The scale bar's box holds the look's switch and its note, at the right of the foot: at 1280 px the strip ran under the note's first words (19 November 2026).
  check("the strip stands inside the window, and neither the picture's words nor the scale bar with the look's note lie over it", s.box && s.box[0] >= 0 && s.box[2] <= WIDTH && s.box[3] <= HEIGHT && !overlaps(s.box, s.caveatBox) && !overlaps(s.box, s.barBox), JSON.stringify([s.box, s.caveatBox, s.barBox]));
  check("play shows at the egg, where a run fills the span that follows it", (await waitFor(`!${V}.shadowRoot.querySelector("cells-timeline .tl-play").hidden`, 8000)) && (await strip()).play);
  await shot("egg");
  await seenRow({ check, evaluate, where: "the strip of stages, at the egg" });

  // A press on the adult's stop: the plain change, with its words on the picture, through an empty picture.
  await pressStop("adult");
  const during = await waitFor(`${L}.change && ${L}.change.t > 0.2 && ${L}.change.t < 0.8 ? { words: ${V}.shadowRoot.querySelector(".caveat").textContent, weight: ${L}.pictureWeight } : null`, 6000);
  check("the press makes the plain change, and its words stand on the picture", during && /^Illustration: not a run\. A plain change from Egg to Adult; Two cells is named, not drawn/.test(during.words), JSON.stringify(during));
  const empty = await waitFor(`${L}.change && ${L}.pictureWeight < 0.02 ? ${L}.pictureWeight : null`, 6000);
  check("half-way, one picture has given way and the other has not come: nothing is drawn", empty !== null, String(empty));
  await shot("change-middle");
  const arrived = await waitFor(`!${L}.change && ${L}.stageId === "adult" && !${V}.stage.rig.flight`, 10000);
  s = await strip();
  check("it ends at the adult, with every level of its file", arrived && s.levels === "molecule cell tissue organ organism" && s.weight === 1, JSON.stringify([s.stage, s.levels, s.weight]));
  check("the address names the stage chosen", /stage=adult/.test(s.address), s.address);
  check("play does not show where only the viewer's own change would play", !s.play);
  check("at rest at a drawn stage the picture's words are the view's own again", !/Illustration/.test(s.caveat || ""), s.caveat);
  await shot("adult");

  // The larva: it changes only the body's outline; the cell is the file's.
  await pressStop("larva");
  const larva = await waitFor(`!${L}.change && ${L}.stageId === "larva" && !${V}.stage.rig.flight`, 10000);
  check("a press on the larva's stop enters it", larva, larva ? "" : JSON.stringify({ ...(await strip()), change: await evaluate(`${L}.change ? { to: ${L}.change.to, t: ${L}.change.t } : null`), flight: await evaluate(`Boolean(${V}.stage.rig.flight)`), hit: await evaluate(`(() => { const b = [...${V}.shadowRoot.querySelectorAll(".tl-stop")].find((x) => x.dataset.stage === "larva").getBoundingClientRect(); const el = ${V}.shadowRoot.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2); return el ? el.className + " " + (el.dataset?.stage || "") : null; })()`) }).slice(0, 900));
  s = await strip();
  check("the larva has the adult's levels, its body outline its own", s.levels === "molecule cell tissue organ organism" && /stage=larva/.test(s.address), JSON.stringify([s.levels, s.address]));
  await shot("larva");

  // The named stage: its card, and it cannot be entered.
  await pressStop("two-cell");
  const card = await waitFor(`${V}.state.selected === "stage:dewkin.two-cell" && !${V}.shadowRoot.querySelector("cells-panel").hidden`, 6000);
  s = await strip();
  check("a press on the named stage opens what is known of it, and does not enter it", card && s.stage === "larva" && /Named, not drawn/.test(s.panel || ""), JSON.stringify([s.stage, (s.panel || "").slice(0, 120)]));
  await shot("named-card");
  await seenRow({ check, evaluate, where: "the named stage, its card open", plant: false });
  await evaluate(`${V}.select(null)`);

  // The keyboard: stage by stage, named ones too, read out.
  await evaluate(`${V}.shadowRoot.querySelector("cells-timeline .tl-range").focus()`);
  await key("ArrowLeft", 37);
  const onNamed = await waitFor(`(() => { const t = ${V}.shadowRoot.querySelector("cells-timeline"); return ${L}.stagePlayer.time === 1 && /named, not drawn/.test(t.querySelector(".tl-range").getAttribute("aria-valuetext") || t.querySelector(".tl-read").textContent) ? t.querySelector(".tl-read").textContent : null; })()`, 6000);
  check("Left goes to the stage before, the named one, and the read-out says it is not drawn", Boolean(onNamed), String(onNamed));
  s = await strip();
  check("there nothing is drawn, and the picture says why", s.weight === 0 && /named, not drawn/.test(s.caveat || ""), JSON.stringify([s.weight, s.caveat]));
  const hidden = await waitFor(`${L}.zones.every((zone) => !zone.root.visible) && [...${V}.shadowRoot.querySelectorAll(".labels > *")].filter((el) => el.textContent.trim()).every((el) => el.hidden || el.style.display === "none" || getComputedStyle(el).opacity === "0" || getComputedStyle(el).visibility === "hidden") ? true : null`, 6000);
  check("and no part of the cell, nor any of its names, stands on the picture there", Boolean(hidden));
  await shot("named-rest");
  await key("ArrowLeft", 37);
  check("Left again enters the egg", await waitFor(`!${L}.change && ${L}.stageId === "egg" && ${L}.pictureWeight === 1`, 10000));
  await key("PageDown", 34);
  check("Page Down goes to the next stage that can be entered, passing the named one", await waitFor(`!${L}.change && ${L}.stageId === "larva"`, 10000));
  await key("Home", 36);
  check("Home goes to the first stage", await waitFor(`!${L}.change && ${L}.stageId === "egg"`, 10000));

  // Play: the run's span, and only it.
  s = await strip();
  check("at the egg play shows again", s.play);
  const play = await evaluate(`(() => { const b = ${V}.shadowRoot.querySelector("cells-timeline .tl-play").getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top + b.height / 2 }; })()`);
  await click(play.x, play.y);
  // The picture's words follow the play's start by a frame (the page draws its words again on the next one): they are waited for
  // on the page's own state, and what stands there is read if they never come (found under load on 19 November 2026).
  const playing = (await waitFor(`${L}.stagePlayer.playing && /^Prescribed/.test(${V}.shadowRoot.querySelector(".caveat").textContent) ? ${V}.shadowRoot.querySelector(".caveat").textContent : null`, 6000)) ?? (await evaluate(`${V}.shadowRoot.querySelector(".caveat").textContent`));
  check("play plays the run's span, its words on the picture: prescribed by the run's caller, not grown, and not drawn here yet", playing && /^Prescribed by the run's caller: not grown in the run: .*Its frames are not drawn in this view yet\.$/.test(playing), String(playing));
  await shot("run-playing");
  const ended = await waitFor(`!${L}.stagePlayer.playing && ${L}.stagePlayer.time === 1`, 30000);
  s = await strip();
  check("it stops where the run's span ends, at the named two-cell stage, and does not play on into the viewer's own change", ended && !s.play && s.weight === 0, JSON.stringify([s.time, s.playing, s.play, s.weight]));

  // The Protein atlas is the organism's.
  check("the species opens again at its egg", await open("entry=dewkin&lens=proteins&stage=egg", false));
  const atlas = await waitFor(`(() => { const c = ${V}.shadowRoot.querySelector(".caveat"); return c && !c.hidden && /as an organism/.test(c.textContent) ? c.textContent : null; })()`, 8000);
  check("at a stage that is not its file's own the Protein atlas says that it shows the organism's proteins", Boolean(atlas) && /at the stage Egg \(DS 1\) is not in its data/.test(atlas), String(atlas));

  check("the Machines tab opens at the egg too", await open("entry=dewkin&lens=machines&stage=egg", false));
  const bench = await waitFor(`(() => { const c = ${V}.shadowRoot.querySelector(".caveat"); return c && !c.hidden && /as an organism/.test(c.textContent) ? c.textContent : null; })()`, 8000);
  check("and says that it shows the organism's machines, not a stage's", Boolean(bench) && /at the stage Egg \(DS 1\) is not in its data/.test(bench), String(bench));

  // The address.
  check("stage=adult opens the adult", (await open("entry=dewkin&lens=cell&stage=adult")) && (await waitFor(`${L}.stageId === "adult"`, 6000)));
  check("stage=two-cell opens its card over the stage it opens on", (await open("entry=dewkin&lens=cell&stage=two-cell")) && (await waitFor(`${L}.stageId === "egg" && ${V}.state.selected === "stage:dewkin.two-cell"`, 6000)));
  check("a stage the species does not have opens the stage it opens on", (await open("entry=dewkin&lens=cell&stage=pupa")) && (await waitFor(`${L}.stageId === "egg"`, 6000)));
  await evaluate(`${V}.setEntry("mouse", { user: true })`);
  s = await strip();
  check("another species leaves the stage behind: no strip, no stage in the address", !s.shown && !/stage=/.test(s.address), JSON.stringify([s.shown, s.address]));
  await evaluate(`${V}.setEntry("dewkin", { user: true })`);
  check("back on the made-up species, it opens on its egg again", await waitFor(`${L}.stageId === "egg" && !/stage=/.test(location.search)`, 6000));
  // A species whose block names no stage to open on opens on its file's own, its strip at that stage.
  check("a species that names no stage to open on opens on its file's own", (await open("entry=dewkin-own&lens=cell")) && (await waitFor(`${L}.stageId === "adult" && ${L}.stagePlayer.time === 3 && ${L}.pictureWeight === 1 && [...${V}.shadowRoot.querySelectorAll("cells-timeline .tl-stop")].find((b) => b.hasAttribute("aria-current"))?.dataset.stage === "adult"`, 8000)));
  await evaluate(`${V}.setEntry("dewkin", { user: true })`);
  // Every number on the picture of the egg comes from its stage: the cell a millimetre across.
  s = await strip();
  check("the egg is drawn at its own size (a millimetre: about 54 units of the reference cell)", Math.abs(s.u - 1000 / 18.3597385602301) < 1e-6, String(s.u));

  // A drawn life: one form from the egg to the adult, where the address asks for it.
  const LIFE = "egg two-cell four-cell hollow-ball tadpole legs froglet adult", F = `${L}.lifetime`;
  const drawnNow = `Boolean(${F}.egg?.group.visible || ${F}.figure?.group.visible)`;
  const asked = `performance.getEntriesByType("resource").filter(({ name }) => /xenopus-life/.test(name)).length`;
  check("without its word in the address the frog has its stages, a Play, and nothing of a drawn life made or fetched", (await open("entry=xenopus&lens=cell")) && (await evaluate(`${F} === null && ${asked} === 0`)) && (s = await strip()).play && !s.stops.some((stop) => stop.stage === "legs"), JSON.stringify([s.play, await evaluate(asked)]));
  await page("Runtime.enable");
  await page("Page.enable"); // without it the hand below is taken and never comes
  thrown.length = 0;
  // A hand on the strip in the first moment there is one: nothing is made yet.
  const { identifier } = await page("Page.addScriptToEvaluateOnNewDocument", { source: `(() => { let n = 0; const go = () => { const life = document.querySelector("cells-viewer")?.current?.lifetime; if (life?.on && !life.figure?.worn) { window.early = (window.early ?? 0) + 1; life.player.seek(3 + (n++ % 40)); } if (n < 60) requestAnimationFrame(go); }; requestAnimationFrame(go); })()` });
  check("the frog's life opens, and a hand on its strip before anything is made stops nothing", (await open("entry=xenopus&lens=cell&life=1")) && (await waitFor(`window.early > 0 && Boolean(${F}.figure?.worn)`, 600000)) && !thrown.length, thrown[0] ?? "");
  await page("Page.removeScriptToEvaluateOnNewDocument", { identifier });
  check("it opens on its egg, whole", (await open("entry=xenopus&lens=cell&life=1")) && (await waitFor(`${F}.state === "egg" && Boolean(${F}.egg?.worn) && ${L}.pictureWeight < 0.01`, 20000)));
  s = await strip();
  check("its strip has the life's stops, none of them hollow, and play", s.stops.map((stop) => stop.stage).join(" ") === LIFE && !s.stops.some((stop) => stop.named) && s.play, JSON.stringify(s.stops.map((stop) => stop.stage)));
  check("its words stand on the picture: it is no run", /^Illustration: not a run/.test(s.caveat ?? ""), s.caveat);
  await shot("life-egg");
  await seenRow({ check, evaluate, where: "the strip of a drawn life, at its egg", plant: false });
  for (const stage of LIFE.split(" ").slice(1, -1)) {
    const opened = (await open(`entry=xenopus&lens=cell&life=1&stage=${stage}`)) && (await waitFor(`${F}.stop === "${stage}" && ${F}.state === "between" && ${drawnNow} && Boolean(${F}.figure?.worn)`, 60000));
    s = await strip();
    check(`stage=${stage} opens there: the animal alone is drawn, its words on it, the rail at the animal`, opened && !thrown.length && s.weight === 0 && /^Illustration: not a run/.test(s.caveat ?? "") && new RegExp(`stage=${stage}`).test(s.address), thrown[0] ?? JSON.stringify([s.weight, s.address]));
    await shot(`life-${stage}`);
  }
  // From one stop to a far one: through all that lies between, and never an empty picture.
  await open("entry=xenopus&lens=cell&life=1&stage=tadpole");
  await waitFor(`Boolean(${F}.figure?.worn)`, 60000);
  await evaluate(`(() => { const seen = (window.seen = []); const go = () => { seen.push([${F}.at, Boolean(${drawnNow})]); if (seen.length < 4000) requestAnimationFrame(go); }; go(); })()`);
  await pressStop("froglet");
  const there = await waitFor(`!${F}.way && ${F}.at === 54`, 20000), seen = await evaluate("window.seen");
  check("a press on a far stop goes through what lies between, forward all the way, with something drawn at every moment", there && seen.some(([at]) => at > 42 && at < 50) && seen.every(([at, any], i) => any && (!i || at >= seen[i - 1][0])), JSON.stringify([seen.length, seen.at(-1)]));
  // Its card, from the strip's own button.
  await evaluate(`${V}.shadowRoot.querySelector("cells-timeline .tl-about").click()`);
  check("what is known of the stop opens as its card, with its papers", await waitFor(`${V}.state.selected === "stage:xenopus.froglet" && /doi\.org|epa\.gov/.test(${V}.shadowRoot.querySelector("cells-panel").innerHTML)`, 6000));
  await shot("life-card");
  await evaluate(`${V}.select(null)`);
  // Colour: Status. The form alone, plain; nothing of it looks finished.
  await evaluate(`${V}.current.setColourBy("status")`);
  check("by status only its plain form shows", await waitFor(`${F}.figure.worn.plain.group.visible && ${F}.figure.worn.layers.every((layer) => !layer.mesh.visible)`, 10000));
  await shot("life-status");
  await evaluate(`${V}.current.setColourBy("biology")`);
  // Play carries it to the adult, and there the page's own picture stands again.
  await evaluate(`${F}.player.seek(57)`);
  await evaluate(`${V}.shadowRoot.querySelector("cells-timeline .tl-play").click()`);
  check("play carries it to the adult's own picture, with every level of its file", await waitFor(`${F}.state === "adult" && !${F}.player.playing && ${L}.pictureWeight === 1 && ${L}.stageId === "adult" && ${L}.bodies.stands && !${drawnNow}`, 40000), JSON.stringify(await evaluate(`[${F}.state, ${F}.at, ${L}.pictureWeight, ${L}.stageId]`)));
  await shot("life-adult");
  // The way in and the way out: Play on the strip of stages, the browser's back, the strip's own way out, another species.
  const control = async (name) => {
    const box = await evaluate(`(() => { const r = ${V}.shadowRoot.querySelector("cells-timeline ${name}")?.getBoundingClientRect(); return r?.width ? [r.x + r.width / 2, r.y + r.height / 2] : null; })()`);
    if (box) await click(...box);
    return Boolean(box);
  };
  // On a phone it stands in the card that "What is known" opens.
  const door = `[...${V}.shadowRoot.querySelector("cells-panel").querySelectorAll("button")].find((button) => /Back to stages/.test(button.textContent))`;
  const leave = async () => (await control(".tl-leave")) || ((await control(".tl-about")) && Boolean(await waitFor(door, 6000)) && (await evaluate(`${door}.click(), true`)));
  const plays = `${F}?.on && ${F}.player.playing && ${F}.at > 0 && ${F}.at < 20 && ${drawnNow} && ${L}.pictureWeight === 0 && /life=1/.test(location.search)`;
  const stands = (stage) => `!${F}?.on && !/life=1/.test(location.search) && ${L}.stageShown === "${stage}" && ${L}.pictureWeight === 1 && !${V}.stage.cover`;
  const now = () => evaluate(`JSON.stringify([${F}?.on, ${F}?.state, ${F}?.at, ${F}?.player.playing, ${L}.stageShown, ${L}.pictureWeight, location.search])`);
  await open("entry=xenopus&lens=cell&stage=adult");
  await waitFor(`${stands("adult")} && !${V}.stage.rig.flight`, 10000);
  await evaluate(`${V}.stage.rig.setView({ ...${V}.stage.rig.view(), distance: 0.8 * ${V}.stage.rig.distance })`);
  const eye = await evaluate(`${V}.stage.rig.distance`);
  check("Play on the strip of stages begins the life at its egg, wherever the visitor stands, and its address opens it", (await control(".tl-play")) && (await waitFor(plays, 20000)) && (await strip()).stops.map((stop) => stop.stage).join(" ") === LIFE, await now());
  await evaluate("history.back()");
  check("the browser's back gives the stage and the eye that stood before", await waitFor(`${stands("adult")} && Math.abs(${V}.stage.rig.distance / ${eye} - 1) < 0.01`, 10000), `${await now()} ${eye} ${await evaluate(`${V}.stage.rig.distance`)}`);
  await control(".tl-play");
  await waitFor(plays, 20000);
  await evaluate(`${F}.player.seek(57)`);
  await waitFor(`${F}.state === "adult" && !${F}.player.playing`, 40000);
  check("Play again at its end starts at the egg", (await control(".tl-play")) && (await waitFor(plays, 20000)), await now());
  check("the strip's own way out leads back to the stage it was begun from", (await leave()) && (await waitFor(stands("adult"), 10000)) && (await strip()).play, await now());
  await control(".tl-play");
  await waitFor(plays, 20000);
  // A level comes to a picture that rests: the film stands still for one that is chosen, and goes on.
  await evaluate(`${V}.stage.quality.choose("high")`);
  const came = await waitFor(`${V}.stage.level === "high"`, 25000), then = await evaluate(`${F}.at`);
  check("a level chosen while it plays comes, and the film goes on", came && (await waitFor(`${F}.player.playing && ${F}.at > ${then} + 0.3`, 20000)), await now());
  // And for the page's own first step up, where Play is pressed before it: the film would else run to its end at Standard. (A machine the page keeps at Standard plays it there.)
  await leave();
  await waitFor(stands("adult"), 10000);
  await evaluate(`(() => { const own = ${V}.stage.quality; own.facts = own.out = null; own.choose("auto"); own.named = true; })()`);
  const low = await evaluate(`${V}.stage.level === "standard" && ${V}.stage.quality.wondering`), early = await control(".tl-play");
  const begun = await waitFor(`${F}?.on && ${F}.at > 0.3 && ${V}.stage.quality.met && [${V}.stage.level, ${V}.stage.quality.out ?? null, ${F}.at]`, 30000);
  check("Play pressed before the page's own step up from Standard has the film in that level from its start", low && early && Boolean(begun) && (begun[0] !== "standard" || Boolean(begun[1])), `${JSON.stringify([low, early, begun])} ${await now()}`);
  await evaluate(`${V}.stage.quality.choose("standard")`);
  await waitFor(`${V}.stage.level === "standard"`, 25000);
  await evaluate(`${V}.setEntry("mouse", { user: true })`);
  const other = await waitFor(`${L}.file.id === "mouse" && !/life=1/.test(location.search) && ${L}.pictureWeight === 1`, 10000);
  await evaluate(`${V}.setEntry("xenopus", { user: true })`);
  check("another species ends it, and the frog chosen again opens as ever", other && (await waitFor(stands("egg"), 10000)), await now());
  // A link to a later stop shows its form as soon as it can, at Standard, and does not wait for the page's own step up. Written down frame by frame, as the step can come before `open` is back.
  const { identifier: watch } = await page("Page.addScriptToEvaluateOnNewDocument", { source: `(() => { const look = () => { const worn = document.querySelector("cells-viewer")?.current?.lifetime?.figure?.worn; if (worn) window.form = worn.level; else requestAnimationFrame(look); }; requestAnimationFrame(look); })()` });
  await open("entry=xenopus&lens=cell&life=1&stage=tadpole&quality=auto");
  const form = await waitFor("window.form", 30000);
  await page("Page.removeScriptToEvaluateOnNewDocument", { identifier: watch });
  check("a link to the tadpole has its form before the page's own step up from Standard", form === "standard", JSON.stringify(form));
  check("nothing threw while the life was drawn", !thrown.length, thrown[0] ?? "");
  // The wait for its shapes ends with what it was for: the level changed or the frog left while they are on their way, and the card lost while they are made and once more at rest.
  const { identifier: slow } = await page("Page.addScriptToEvaluateOnNewDocument", { source: `(() => { const own = window.fetch; window.fetch = async (...asked) => { if (/xenopus-life/.test(asked[0])) await new Promise((r) => setTimeout(r, 2500)); return own(...asked); }; })()` });
  const made = (more) => `${F}.figure?.worn && ${V}.stage.renderer.getContext().isBuffer(${F}.figure.worn.shape.morphs[0].out[0].buffer) && !${V}.busy().some((one) => /waited for/.test(one)) && ${more}`, told = () => evaluate(`JSON.stringify([${V}.busy(), [...${F}.shapes].map(([name, { job }]) => [name, Boolean(job)]), ${F}.work?.gone ?? null])`);
  const lose = `(() => { const lost = ${V}.stage.renderer.getContext().getExtension("WEBGL_lose_context"); window.lost = true; lost.loseContext(); setTimeout(() => lost.restoreContext(), 300); })()`;
  await open("entry=xenopus&lens=cell&life=1&stage=four-cell");
  await evaluate(`${V}.stage.quality.choose("standard")`);
  await waitFor(`${F}.shapes.has("xenopus standard")`);
  await evaluate(`${V}.stage.quality.choose("high")`);
  const both = await waitFor(`${F}.shapes.size === 2`, 8000);
  await evaluate(`${V}.stage.quality.choose("standard")`);
  check("the level changed while its shapes are on their way: no wait is left once they are drawn", both && (await waitFor(made("true"), 20000)), await told());
  // Left before they came: for another species, and for a view without a picture of the stage's.
  for (const [where, leave] of [["another species", `setEntry("mouse", { user: true })`], ["another tab", `setLens("experiments")`]]) {
    await open("entry=xenopus&lens=cell&life=1&stage=four-cell");
    const waited = await waitFor(`${V}.busy().some((one) => /shapes of a life/.test(one))`, 8000);
    await evaluate(`void ${V}.${leave}`);
    check(`the frog left for ${where} while its shapes are on their way: that view does not wait for them`, waited && (await waitFor(`!${V}.busy().some((one) => /shapes of a life/.test(one))`, 1500)), JSON.stringify([waited, await evaluate(`${V}.busy()`)]));
  }
  await open("entry=xenopus&lens=cell&life=1&stage=four-cell");
  await waitFor(`${F}.shapes.size === 1`, 8000);
  await evaluate(`(() => { const viewer = ${V}, from = viewer.parentNode; viewer.remove(); from.append(viewer); })()`);
  check("the viewer taken from its page meanwhile and put in again: no wait is left of the first time", await waitFor(made("true"), 20000), await evaluate(`JSON.stringify(${V}.busy())`));
  await open("entry=xenopus&lens=cell&life=1&stage=tadpole");
  await evaluate(`(() => { const go = () => (${F}.work && !${F}.work.gone && [...${F}.shapes.values()].some((file) => file.bytes) ? ${lose} : requestAnimationFrame(go)); go(); })()`);
  check("the card lost while they are made: they are made anew", (await waitFor("window.lost", 20000)) && (await waitFor(made("true"), 20000)), await told());
  await evaluate(lose);
  check("the card lost with them on it: they are fetched and made again", await waitFor(made(`${F}.figure.group.visible`), 20000), await told());
  check("and nothing threw", !thrown.length, thrown[0] ?? "");
  await page("Page.removeScriptToEvaluateOnNewDocument", { identifier: slow });
  // A phone held sideways: the room the animal is framed in ends left of the look's switch and over the strip, and beside an open card at the card.
  await page("Emulation.setDeviceMetricsOverride", { width: 640, height: 360, deviceScaleFactor: 1, mobile: true });
  await open("entry=xenopus&lens=cell&life=1&stage=tadpole&still=1");
  const room = async () => JSON.parse(await evaluate(`(() => { const root = ${V}.shadowRoot, { x, y, wide, tall } = ${F}.room(), { insets, width, height } = ${V}.stage, box = (name) => root.querySelector(name).getBoundingClientRect(), panel = root.querySelector("cells-panel"); return JSON.stringify({ right: (width - (insets?.right ?? 0) + wide) / 2 + x, foot: (height - (insets?.bottom ?? 0) + tall) / 2 - y, look: box(".look-switch").left, lookTop: box(".look-switch").top, strip: box("cells-timeline").top, card: panel.hidden ? null : box("cells-panel").left }); })()`));
  const alone = await room();
  check("on a phone held sideways the animal is framed left of the look's switch and over the strip", alone.right <= alone.look && alone.foot <= alone.strip, JSON.stringify(alone));
  await evaluate(`${V}.select("stage:xenopus.tadpole")`);
  await waitFor(`${V}.stage.insets?.right > 100`, 6000);
  const beside = await room();
  check("and beside an open card, over the look's switch", beside.card !== null && beside.right <= beside.card && beside.foot <= beside.lookTop, JSON.stringify(beside));
} catch (error) {
  check("the check ran to its end", false, error.message);
} finally {
  await browser.end();
  server.close();
  release();
}
const failed = results.filter((ok) => !ok).length;
console.log(`${results.length - failed} of ${results.length} checks passed`);
process.exit(failed ? 1 : 0);
