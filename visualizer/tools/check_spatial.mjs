#!/usr/bin/env node
// Checks the spatial replay's view (src/lenses/spatial.js) in a real browser, with real presses through the DevTools
// protocol, on the page as the local server builds it. The packages are the conformance fixtures, whose numbers are
// invented (tools/make_replay_fixtures.py), and the engine's real run of Milestone 0, whose source package is committed
// (tests/engine-packages/m0-free-rotor), all written and packed here in a scratch folder under out/; what the page must
// show of them is written below by hand from the fixtures' own rule and the run's own parameters (speed = torque /
// drag), never read back from the page's reader. The pictures it takes go into OUT_DIR (out/check-spatial unless given).
//
//   node tools/check_spatial.mjs [OUT_DIR]
//
// What it holds:
//   - a page whose server keeps packages lists them on the Experiments landing, and a press opens one in the tab's place;
//     a page whose server keeps none is told of none: no list, and `package=` in its address opens nothing;
//   - a server with packages and no runs of the first path (a fresh checkout's, which has no out/runs) offers the tab all
//     the same: its landing lists the packages and no card, a package opens by a press and by its address, plays, and the
//     way back gives the landing again; a server with neither offers no tab; one with both shows the cards as before;
//   - the values at the playhead are the fixture's own, for both arms, at a time, at an event and just before it;
//   - the mark on the shaft is drawn where the recorded angle puts it (the drawn angle is read from the picture);
//   - the view takes the stage's rich look, its parts cast shadows on one another with nothing drawn under them, each
//     shape is drawn in its finish, and a mark keeps its size on the screen;
//   - playing moves the playhead and the picture, and pausing holds both; a step goes to the next saved sample;
//   - a shape turned too fast to follow is drawn as the form its turn sweeps out, in its own finish, and sharp when paused;
//   - many seeks make no new graphics objects;
//   - "Keep in the middle" centres the picture on a part; the way back returns to the landing;
//   - a part moved by a recorded pose, a heading, points with lives and a curve are drawn where the fixtures' rules put them;
//   - a press on a curve picks the point it falls on, and the inspector names that point by its own id, with its values;
//   - two clocks are each read on their own, a vector is three numbers, a category is its word, and an event known only
//     within an interval is said as the stretch it lies in, with no stop on the timeline;
//   - the words that the numbers are invented stand on the picture and in the legend;
//   - the engine's real run is listed by its title and opens by a press and by its address, on a server with no runs of
//     the first path; its two arms show its own numbers at a time, at a change of the torque and just before it (where
//     the speed is unavailable), draw each mark at its recorded angle, play and pause, and fetch nothing more as they
//     are sought through; it carries no mark of invented numbers, while its shapes are still said to be an
//     illustration and its standing says it is for development and not judged;
//   - two runs lined up at an event are each read at their own time, with their offsets stated, and nothing stretched;
//   - two parts pressed in turn are measured between at the playhead, from their recorded places, in the run's unit;
//   - a run that stopped is gone to at the start and the end of the stretch it has state for;
//   - runs that record no shape are shown as traces on the card, and nothing is drawn;
//   - on a phone's narrow window a mark is drawn no wider than the shaft it marks; the trace view, the lining up and the
//     measuring are looked at there in the dark theme;
//   - colour by value from the card: each shape's colour is its value's at the time on one scale both arms share (centred
//     on zero for a quantity of both signs), a missing value is drawn in the look of no value, a part the quantity does
//     not cover as faint glass, a tube along its points, a category by its tones and words, and nothing chosen undoes it;
//   - a sheet of cells and a body's surface open from the landing's list and are drawn face by face, a sheet with its
//     seams; played across a division the sheet is its new epoch's; a press on a face picks it (a cell, or a face by
//     its epoch and place, with its panel); a face quantity colours each face and a vertex quantity each vertex;
//   - the six forms open from the landing's list, each in its own form, the see-through body as glass from two sides; a
//     real press through it takes what is inside it; the ring and the helix turn sharp, and fast the helix is swept and
//     the ring is not; a camera preset in the turning frame stands where the frame puts it at two times, and a real drag
//     leaves it; the helix's panel says that its shape is an illustration and what of it is recorded;
//   - a flat sheet is drawn as a slab of one depth, its rim walled, before and after a cell divides; the junctions open from
//     the landing's list, four drawn on their cells' edges and one by its segment; a real press on a junction's band
//     chooses it, with its ends and what a positive flow means in its panel; colour by a quantity's member, chosen by its
//     label, then by another, each on its own range, and on a body's faces too; colour by a directed flow, centred on
//     zero, with an arrow on each junction; the sheet's totals on the card under its own name; the bath's panel; and the
//     junctions on a phone's window in the dark theme;
//   - the legend's notes each on a line of its own: the first few, and the rest behind one disclosure that a real press
//     opens and that stays open as the legend is drawn again;
//   - a face's panel names a quantity's members, the one chosen first, and follows a choice made while it is open; the
//     card charts one member of a quantity, chosen by its label; on a phone, a member chosen on the card leaves it open;
//   - no script error, and nothing fetched from outside the page's own server.
//
// Every wait is on the page's own state. Chrome is what CHROME names, in a place taken through tools/lib/browser_lock.mjs.

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { VIEWER, pageWaits, sleep } from "./lib/page_waits.mjs";
import { createServer } from "./serve.mjs";
import { DEFAULT_RUNS, readReplays } from "./lib/build_page.mjs";
import { writeTestPackages } from "./lib/spatial_test_packages.mjs";
import { MARKER_PIXELS, MARK_FLOOR, markPixels } from "../src/lenses/spatial_scene.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// The page's run files (out/runs: build output, never committed) are what the server builds its landing from: without
// their index, or a file it names, the page draws no list and every step below fails at its first wait with no reason.
// Said here, before anything is begun, and the check stops.
{
  const index = await readReplays(DEFAULT_RUNS);
  const lacking = index ? index.runs.map((run) => path.join(DEFAULT_RUNS, path.basename(run.file))).filter((file) => !existsSync(file)) : [path.join(DEFAULT_RUNS, "index.json")];
  if (lacking.length) {
    console.error(`The page's run files are missing: ${lacking.slice(0, 3).map((file) => path.relative(ROOT, file)).join(", ")}${lacking.length > 3 ? ` and ${lacking.length - 3} more` : ""}. The landing draws no list without them, so this check cannot begin: build or copy them into ${path.relative(ROOT, DEFAULT_RUNS)} first.`);
    process.exit(1);
  }
}
const out = path.resolve(process.argv[2] || path.join(ROOT, "out", "check-spatial"));
const WIDTH = Number(process.env.WIDTH || 1440), HEIGHT = Number(process.env.HEIGHT || 900);
const chromeBinary = process.env.CHROME || "google-chrome";
const results = [];
const check = (name, ok, detail = "") => {
  results.push(Boolean(ok));
  console.log(`${ok ? "pass" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// ---------------------------------------------------------------- the packages
mkdirSync(out, { recursive: true });
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "check-spatial-")); // on disk, never under the machine's memory
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const PACKED = ["body-with-part", "curve", "driven-shaft", "forms", "gaps", "heading", "interval", "junctions", "lives", "many-turns", "sheet", "surface", "two-clocks"];
if (python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...PACKED).status !== 0) throw new Error("the fixtures could not be written");
for (const name of PACKED) if (python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status !== 0) throw new Error(`${name} could not be packed`);
// The packages of this check's own, as tests/spatial_view.test.mjs writes them (tools/lib/spatial_test_packages.py):
// "lined-up", two runs of one body whose value is nought until a switch and then rises by 8 a second, sampled every
// 1/8 s from 0 to 1 s, the switch, an exact event, at 0.25 s in one run and at 0.5 s in the other (the tool's two-run
// packages have their events at one time in both runs, and lining two runs up at an event needs two); "flat-sheet",
// the tool's dividing sheet saying that it is flat, drawn as a slab; and "members-one", one body with a quantity of eight
// members (no fixture has members on one part, whose chart is of one member).
const OWN = ["lined-up", "flat-sheet", "members-one"];
writeTestPackages(ROOT, OWN, fixtures, packages);
// The engine's real run of Milestone 0, packed here from the source package committed beside the tests: no invented
// numbers, and nothing of it read from out/ but what this check packs there.
const ROTOR = "m0-free-rotor";
if (python(path.join(ROOT, "tools", "pack_replay.py"), path.join(ROOT, "tests", "engine-packages", ROTOR), path.join(packages, ROTOR)).status !== 0) throw new Error("the engine's run could not be packed");
const LISTED = [...PACKED, ...OWN, ROTOR].sort(); // what the server lists

// ---------------------------------------------------------------- the server, the browser
const pageLog = [], asked = [];
const release = await acquireBrowser();
const withPackages = createServer({ offline: true, packages, log: (line) => pageLog.push(line) });
const without = createServer({ offline: true, log: (line) => pageLog.push(line) });
// And as on a fresh checkout, where no runs of the first path are (out/runs is never committed): with packages, and with neither.
const noRuns = path.join(scratch, "no-runs"); // never made
const packagesOnly = createServer({ offline: true, packages, runs: noRuns, log: (line) => pageLog.push(line) });
const neither = createServer({ offline: true, runs: noRuns, log: (line) => pageLog.push(line) });
for (const server of [withPackages, without, packagesOnly, neither]) await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
withPackages.on("request", (request) => asked.push(request.url));
const askedAlone = []; // what the page of the server with packages alone asked it for
packagesOnly.on("request", (request) => askedAlone.push(new URL(request.url, "http://localhost").pathname));
const base = `http://127.0.0.1:${withPackages.address().port}/`, plain = `http://127.0.0.1:${without.address().port}/`;
const alone = `http://127.0.0.1:${packagesOnly.address().port}/`, bare = `http://127.0.0.1:${neither.address().port}/`;

const outside = [];
const browser = await launchPage({
  chrome: chromeBinary,
  profile: release.profile,
  width: WIDTH,
  height: HEIGHT,
  // What the page's own code fetches (not its fonts, which the page's policy names): never from outside its own server.
  onMessage: (message) => {
    if (message.method === "Network.requestWillBeSent" && ["Fetch", "XHR"].includes(message.params.type) && !/^(http:\/\/127\.0\.0\.1:|data:|blob:|about:)/.test(message.params.request.url)) outside.push(message.params.request.url);
  },
});
const { page, evaluate } = browser;
await page("Network.enable");
await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
const { settled, until } = pageWaits({ evaluate, asked });
const open = async (url) => {
  await page("Page.navigate", { url });
  if (!(await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000))) throw new Error("the page did not start");
};
const middle = (selector) =>
  evaluate(`(() => { const found = ${VIEWER}.shadowRoot.querySelector(${JSON.stringify(selector)}); if (!found) return null; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return { x: box.left + box.width / 2, y: box.top + box.height / 2 }; })()`);
const press = async (selector) => {
  const at = await middle(selector);
  if (!at) throw new Error(`nothing matches ${selector}`);
  for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
};
const picture = async (name) => {
  const { data } = await page("Page.captureScreenshot", { format: "png" });
  writeFileSync(path.join(out, `${name}.png`), Buffer.from(data, "base64"));
};
const LENS = `${VIEWER}.current`;
/** The card's table at the playhead: { "<track label>": ["<arm 1's words>", "<arm 2's words>"] }. */
const values = () => evaluate(`Object.fromEntries([...${VIEWER}.shadowRoot.querySelectorAll(".sp-values .sp-row:not(.sp-head)")].map((row) => [row.querySelector(".sp-name").textContent, [...row.querySelectorAll("strong")].map((cell) => cell.textContent)]))`);
const playhead = () => evaluate(`({ time: ${LENS}.player.time, side: ${LENS}.player.side, playing: ${LENS}.player.playing })`);
const atRest = async () => {
  await until(`${LENS}.built && !${LENS}.waiting`, 30000);
  await settled({ moving: "auto" });
};

try {
  // A fresh browser's first page is loaded and never judged: its first graphics context is lost and made again.
  await open(`${base}?lens=engine&still=1`);
  await sleep(6000);

  // ---- a page whose server keeps no packages is told of none
  await open(`${plain}?lens=experiments&package=driven-shaft&still=1`);
  await until(`Boolean(${VIEWER}.landingView)`, 30000);
  check("a server that keeps no packages: the landing has no list of them", await evaluate(`!${VIEWER}.shadowRoot.querySelector(".landing-local") && ${VIEWER}.packagesBase() === null`));
  check("a server that keeps no packages: `package=` in the address opens nothing", await evaluate(`${VIEWER}.state.landing === true && !${VIEWER}.state.package`));

  // ---- a server that keeps packages and has no runs of the first path, as on a fresh checkout. The page opens on its
  // first tab; the Experiments tab is pressed as a producer would.
  const TAB = `${VIEWER}.shadowRoot.querySelector('.switch [data-lens="experiments"]')`;
  const listedAll = `${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open").length === ${LISTED.length}`;
  // Here a control that is not there fails its row, and the rows after it are still run (a press elsewhere stops the check).
  const pressIf = async (selector) => Boolean(await middle(selector)) && (await press(selector), true);
  await open(`${alone}?still=1`);
  check("packages and no runs: the page offers the Experiments tab", await evaluate(`Boolean(${TAB}) && ${VIEWER}.state.lens === "cell"`));
  const listedAlone = (await pressIf('.switch [data-lens="experiments"]')) && (await until(`${VIEWER}.state.lens === "experiments" && ${VIEWER}.state.landing === true && ${listedAll}`, 30000));
  if (listedAlone) await settled();
  const landingAlone = await evaluate(`(() => { const root = ${VIEWER}.shadowRoot; return { cards: root.querySelectorAll(".landing-card, .landing-band").length, status: Boolean(root.querySelector(".landing-status")?.hidden), words: root.querySelector(".landing")?.textContent || "" }; })()`);
  // Nothing on it speaks of cards: its words are the list's ("On this machine", the packages, "Open a folder…").
  check("packages and no runs: the landing lists the server's packages and no card of the first path, and never asks for the cards' file", listedAlone && landingAlone.cards === 0 && landingAlone.status && !/card/i.test(landingAlone.words) && !askedAlone.some((one) => one.startsWith("/cards")), JSON.stringify({ ...landingAlone, words: landingAlone.words.slice(0, 160), asked: askedAlone.filter((one) => one.startsWith("/cards")) }));
  await picture("spatial-landing-no-runs");
  const openedAlone = (await pressIf('.landing-local-open[data-package="driven-shaft"]')) && (await until(`${VIEWER}.state.package?.id === "driven-shaft" && ${LENS}.id === "spatial" && ${LENS}.built`, 60000)) && (await evaluate(`${VIEWER}.state.lens`)) === "experiments";
  let playedAlone = {}, movedAlone = false;
  if (openedAlone) {
    await atRest();
    await evaluate(`${LENS}.seek(1.25)`);
    await atRest();
    playedAlone = await values();
  }
  // At 1.25 s, by the fixture's rule (torque 64 pN nm, speed = torque / drag, drag 1 and 2): 64 and 32 rad/s, 80 and 40 rad.
  check("packages and no runs: a press opens a package in the tab's place, with the fixture's own numbers", openedAlone && same(playedAlone["Angular speed"], ["64 rad/s", "32 rad/s"]) && same(playedAlone["Shaft angle"], ["80 rad", "40 rad"]), JSON.stringify(playedAlone));
  await picture("spatial-opened-no-runs");
  if (openedAlone && (await pressIf("cells-timeline .tl-play"))) {
    movedAlone = (await until(`${LENS}.player.playing`, 10000)) && (await until(`${LENS}.player.time > 1.45`, 20000));
    movedAlone = (await pressIf("cells-timeline .tl-play")) && movedAlone && (await until(`!${LENS}.player.playing`, 10000));
  }
  check("packages and no runs: the package plays, and pauses", movedAlone, openedAlone ? JSON.stringify(await evaluate(`({ time: ${LENS}.player.time, playing: ${LENS}.player.playing })`)) : "not opened");
  check("packages and no runs: the way back gives the landing again, its packages listed and no card", (await pressIf(".exp-back")) && (await until(`${VIEWER}.state.landing === true && !${VIEWER}.state.package && ${LENS} === ${VIEWER}.landingView && ${listedAll} && !${VIEWER}.shadowRoot.querySelector(".landing-card")`, 20000)));
  await open(`${alone}?lens=experiments&package=many-turns&time=0.25&still=1`);
  const byAddress = await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  if (byAddress) await atRest();
  const atQuarter = byAddress ? await values() : {};
  check("packages and no runs: a package opens by its address: 256 quarter turns at 0.25 s", byAddress && atQuarter["Shaft angle"]?.[0] === "402.12 rad", JSON.stringify(atQuarter)); // 256 * pi / 2 = 402.12
  // An address of the first path's own view (a run) has no view to open on this page: the tab opens on its landing.
  await open(`${alone}?lens=experiments&run=a-run&still=1`);
  check("packages and no runs: an address of a first-path run opens the tab's landing", await until(`${VIEWER}.state.lens === "experiments" && ${VIEWER}.state.landing === true && ${LENS} === ${VIEWER}.landingView && ${listedAll}`, 30000));

  // ---- a server with no packages and no runs of the first path: no Experiments tab, and the address opens the first tab
  await open(`${bare}?lens=experiments&package=driven-shaft&still=1`);
  check("no packages and no runs: no Experiments tab, and its address opens the first tab", await evaluate(`!${TAB} && ${VIEWER}.state.lens === "cell" && !${VIEWER}.state.package && !${VIEWER}.landingView`));

  // ---- the landing's list, and a press that opens a package in the tab's place
  await open(`${base}?lens=experiments&still=1`);
  check("the landing lists the server's packages", await until(`${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open").length === ${LISTED.length}`, 30000), await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open")].map((b) => b.dataset.package).join(", ")`));
  // This server has the first path's runs too (out/runs, which tools/check_all.mjs needs): its cards stand there as before.
  check("packages and runs: the first path's cards stand on the landing below the packages, as before", await until(`${VIEWER}.shadowRoot.querySelectorAll(".landing-band .landing-card").length > 0 && Boolean(${TAB})`, 30000));
  await press('.landing-local-open[data-package="driven-shaft"]');
  check("a press opens the package in the Experiments tab's place", (await until(`${VIEWER}.state.package?.id === "driven-shaft" && ${LENS}.id === "spatial" && ${LENS}.built`, 60000)) && (await evaluate(`${VIEWER}.state.lens`)) === "experiments");
  await atRest();
  const words = await evaluate(`({ heading: ${VIEWER}.shadowRoot.querySelector(".card-title, .view-card h2, .view-card .card-heading")?.textContent || "", question: ${VIEWER}.shadowRoot.querySelector(".sp-question")?.textContent, legend: ${VIEWER}.shadowRoot.querySelector("cells-legend")?.textContent || "", labels: [...${VIEWER}.shadowRoot.querySelectorAll(".label, .label-example")].map((label) => label.textContent), timeline: !${VIEWER}.shadowRoot.querySelector("cells-timeline").hidden })`);
  check("the card gives the package's own question", words.question === "How does twice the drag change the turning of a shaft under one set torque?", words.question);
  check("that the numbers are invented stands on the picture and in the legend", words.labels.some((text) => text.includes("Invented numbers · no run of Cells' engine")) && words.legend.includes("Invented numbers · no run of Cells' engine"), `labels: ${words.labels.join(" | ")}; legend: ${words.legend.slice(0, 120)}`);
  check("the timeline stands, with the run's two events", words.timeline && (await evaluate(`${LENS}.player.run.events.length`)) === 2);
  await picture("spatial-opened");

  // ---- the values at a time, at an event and just before it: the fixture's own rule, by hand.
  // Torque 64 pN nm until 2 s, then -64 until 3 s, then 0; speed = torque / drag; work = heat = torque * speed * time.
  const table = (angle, speed, work, torque) => ({ "Shaft angle": angle.map((v) => `${v} rad`), "Angular speed": speed.map((v) => `${v} rad/s`), "Work done on the shaft": work.map((v) => `${v} pN nm`), "Heat given to the surroundings": work.map((v) => `${v} pN nm`), "Torque set": torque.map((v) => `${v} pN nm`) });
  await evaluate(`${LENS}.seek(1.25)`);
  await atRest();
  let shown = await values();
  check("at 1.25 s both arms show the fixture's own numbers", same(shown, table([80, 40], [64, 32], ["5,120", "2,560"], [64, 64])), JSON.stringify(shown));

  // ---- the drawn angle: the mark is 1.5 nm from the mount's axis, on a mount at (10, 0, 0); at 80 rad it stands at
  // (10 + 1.5 cos 80, 1.5 sin 80, 0) in the run's nanometres, which the picture draws at its own scale.
  // The picture is drawn about the middle of the arm's shapes (`centre`, in the run's own nanometres), at its own scale.
  const drawn = await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], at = arm.scene.placeOf("shaft-mark"); return { x: at.x / lens.scale + arm.centre[0], y: at.y / lens.scale + arm.centre[1], z: at.z / lens.scale + arm.centre[2] }; })()`);
  const wanted = { x: 10 + 1.5 * Math.cos(80), y: 1.5 * Math.sin(80), z: 0 };
  check("the mark is drawn where the recorded angle puts it", ["x", "y", "z"].every((axis) => Math.abs(drawn[axis] - wanted[axis]) < 1e-4), `${JSON.stringify(drawn)} for ${JSON.stringify(wanted)}`);
  await picture("spatial-at-1.25");

  // ---- the look: the stage's own, with shadows the parts cast on one another and nothing drawn under them; each shape
  // in its finish (every shape of this fixture is marked as an illustration); a mark the same size on the screen.
  const look = await evaluate(`(() => {
    const v = ${VIEWER}, stage = v.stage, lens = v.current, scene = lens.arms[0].scene;
    const meshes = []; lens.root.traverse((object) => object.isMesh && meshes.push(object));
    const solid = meshes.filter((mesh) => mesh.material.userData.finish && mesh.material.userData.finish !== "mark");
    const marks = scene.forms.get("sphere:mark"), k = marks.parts.findIndex((item) => item.shape.representation_id === "shaft-mark");
    const matrix = new stage.camera.matrix.constructor(); marks.mesh.getMatrixAt(k, matrix);
    const size = Math.hypot(matrix.elements[0], matrix.elements[1], matrix.elements[2]);
    const at = scene.placeOf("shaft-mark").clone().add(scene.group.position);
    const perUnit = stage.height / (2 * stage.camera.position.distanceTo(at) * Math.tan((stage.camera.fov * Math.PI) / 360)), pixels = size * perUnit;
    // The shaft the mark is on, 0.5 nm round, on the screen there: no mark of it is drawn wider.
    const shaft = 0.5 * lens.scale * perUnit;
    // The light's picture of shadows: how far it reaches across, and how far the arms reach (each 3.2 of the picture's units from its middle).
    const box = stage.sun.shadow.camera, reach = Math.max(...lens.arms.map((arm) => Math.abs(arm.offset))) + 3.2;
    return { rich: stage.look.rich, cast: stage.sun.castShadow, solid: solid.length, shadows: solid.every((mesh) => mesh.castShadow && mesh.receiveShadow), finishes: [...new Set(solid.map((mesh) => mesh.material.userData.finish))], others: meshes.filter((mesh) => !lens.arms.some((arm) => arm.scene.group === mesh.parent)).length, pixels, shaft, across: stage.sun.position.x - stage.sun.target.position.x, box: [box.left, box.right], reach };
  })()`);
  look.wanted = markPixels(look.shaft); // MARKER_PIXELS, or the shaft's own radius on the screen where that is less
  check("the view takes the stage's rich look, and its parts cast soft shadows on one another with no floor under them", look.rich && look.cast && look.solid > 0 && look.shadows && look.others === 0, JSON.stringify(look));
  check("with two arms the light has no part across their row, so no run shades the other, and its shadows cover both", look.across === 0 && look.box[0] <= -look.reach && look.box[1] >= look.reach, JSON.stringify(look));
  check("every shape marked as an illustration is drawn in the illustration's finish", JSON.stringify(look.finishes) === JSON.stringify(["illustrated"]), JSON.stringify(look.finishes));
  check("a mark is drawn the same size on the screen, the picture's own, and no wider than the shaft it marks", Math.abs(look.pixels - look.wanted) < 0.05 && look.wanted <= MARKER_PIXELS, `${look.pixels.toFixed(3)} pixels for ${look.wanted.toFixed(3)}; the shaft ${look.shaft.toFixed(3)}`);

  // ---- a press on a part of the picture opens its panel: the instanced shapes are picked by their entity
  const body = await evaluate(`(() => { const v = ${VIEWER}, arm = v.current.arms[0], out = arm.scene.placeOf("body-shape").clone().add(arm.scene.group.position), at = out.clone(); v.stage.project(out, at); return { x: at.x, y: at.y }; })()`);
  for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: body.x, y: body.y, button: "left", buttons: 1, clickCount: 1, ...extra });
  check("a press on a shape chooses its entity and opens its panel", (await until(`${VIEWER}.state.selected === "spatial:drag-1:body-0"`, 10000)) && (await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel")?.textContent || "").includes("Body")`, 10000)), `${JSON.stringify(body)} ${await evaluate(`${VIEWER}.state.selected`)}`);
  await evaluate(`${VIEWER}.select(null)`);

  // ---- an event, and the state just before it
  await press(".sp-event-before");
  await until(`${LENS}.player.side === "before"`, 10000);
  await atRest();
  shown = await values();
  let head = await playhead();
  // The speed's left-limit sample at a change is masked (the run saves the speed of the step that starts there): no
  // value for it, while the angle, the energies and the torque, still the first, have theirs.
  check("just before the reversal at 2 s the angle and the first torque stand, and the speed has no saved value", head.time === 2 && head.side === "before" && same(shown, { ...table([128, 64], [64, 32], ["8,192", "4,096"], [64, 64]), "Angular speed": ["No value", "No value"] }), JSON.stringify(shown));
  check("the card says the state is the one just before the event", await evaluate(`${VIEWER}.shadowRoot.querySelector(".sp-side").hidden === false`));
  await press(".sp-event-go");
  await until(`${LENS}.player.side === "at"`, 10000);
  await atRest();
  shown = await values();
  head = await playhead();
  check("at the reversal the state is the one after it: the speed and the torque have changed, the angle and the energies have not", head.time === 2 && head.side === "at" && same(shown, table([128, 64], [-64, -32], ["8,192", "4,096"], [-64, -64])), JSON.stringify(shown));

  // ---- a step along the saved samples
  await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".sp-steps button")][1].click()`);
  check("a step goes to the next saved sample, 1/64 s on", await until(`${LENS}.player.time === 2 + 1 / 64`, 10000), JSON.stringify(await playhead()));

  // A drawn frame's stretch of the run, stated by the check: the lens's own rule (sharpen) given the stretch that one
  // frame of 1/60 s covers at `speed` times true speed from the playhead, and each arm placed with it, as a frame drawn
  // while playing would place it. How long a frame takes on the machine then has no part in what a row reads (on a
  // loaded machine a played frame can take long enough for a slow turn to pass the limit).
  const framed = (speed) => evaluate(`(() => { const lens = ${LENS}, side = lens.player.side; for (const arm of lens.arms) { const time = lens.timeOf(arm); lens.sharpen(arm, { from: time, to: time + ${speed} / 60 }); arm.scene.place(time, side, lens.originOf(arm, time, side)); } lens.stage.invalidate(); })()`);

  // ---- playing and pausing, from 0.5 s: the shaft turns fast until 3 s, two and a half seconds of the run to look in.
  // At true speed the shaft turns at 64 rad/s, about a sixth of a turn in a drawn frame of 1/60 s: past an eighth, so the
  // shaft is drawn as the form its turn sweeps out, solid in its place and in its own finish (an illustration's), and the
  // shaft itself is not drawn (section 13.4). Paused, it is sharp again.
  await evaluate(`${LENS}.seek(0.5)`);
  await atRest();
  const sweptNow = () => evaluate(`(() => { const scene = ${LENS}.arms[0].scene, body = scene.bodies[0], form = scene.forms.get("cylinder:illustrated"), k = form.parts.findIndex((item) => item.shape.representation_id === "shaft-shape"), m = new (${VIEWER}.stage.camera.matrix.constructor)(); form.mesh.getMatrixAt(k, m); return { body: body.mesh.visible, solid: body.mesh.material === body.solid, finish: body.mesh.material.userData.finish, shaft: Math.abs(m.determinant()) > 0, time: ${LENS}.player.time }; })()`);
  await framed(1);
  await settled();
  let sweep = await sweptNow();
  check("in a frame drawn at true speed from 0.5 s the shaft is drawn as the form its turn sweeps out, solid, in the illustration's finish, in its place", sweep.body && sweep.solid && sweep.finish === "illustrated" && !sweep.shaft, JSON.stringify(sweep));
  await picture("spatial-swept-shaft");
  // Close, for its finish: the illustration's matte with its fine rings across the turn's axis. Then the opening view again.
  await evaluate(`(() => { const lens = ${LENS}, body = lens.arms[0].scene.bodies[0].mesh; lens.stage.rig.setView({ target: body.getWorldPosition(body.position.clone()), distance: 2.2, azimuth: 0.5, polar: 0.95 }); lens.stage.invalidate(); })()`);
  await settled();
  await picture("spatial-swept-close");
  await evaluate(`${LENS}.fit()`);
  await settled();
  await press("cells-timeline .tl-play");
  check("a press on play plays", await until(`${LENS}.player.playing`, 10000));
  const began = await playhead();
  check("the playhead moves while it plays", await until(`${LENS}.player.time > ${began.time} + 0.2`, 20000), JSON.stringify(await playhead()));
  await press("cells-timeline .tl-play");
  await until(`!${LENS}.player.playing`, 10000);
  await atRest();
  const held = await playhead();
  await sleep(600);
  check("a press on pause holds the playhead and the picture's time", (await playhead()).time === held.time && (await evaluate(`${LENS}.shown.time`)) === held.time, JSON.stringify(held));
  sweep = await sweptNow();
  check("paused, the shaft is drawn sharp at its recorded angle, and its swept form is gone", !sweep.body && sweep.shaft, JSON.stringify(sweep));

  // ---- many seeks make no new graphics objects: the picture's meshes are made once and placed again
  const objects = () => evaluate(`(() => { const memory = ${VIEWER}.stage.renderer.info.memory; return { geometries: memory.geometries, textures: memory.textures }; })()`);
  const before = await objects();
  for (let k = 0; k < 30; k += 1) {
    await evaluate(`${LENS}.seek(${((k * 487) % 3500) / 1000})`);
    await until(`!${LENS}.waiting && ${LENS}.shown.time === ${LENS}.player.time`, 10000);
  }
  await atRest();
  const after = await objects();
  check("thirty seeks leave the picture's graphics objects as they were", same(before, after), `${JSON.stringify(before)} then ${JSON.stringify(after)}`);

  // ---- a part kept in the middle
  await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Keep in the middle"]'); select.value = "shaft-0"; select.dispatchEvent(new Event("change")); })()`);
  await atRest();
  // The shaft's straight part is centred on its frame's origin, which is now the middle of its arm. The body's centre is
  // then where the fixture's rule puts it from there: the shaft's frame is at (10 + cos a, sin a, 0) from the body's, a
  // the angle at the time shown (64 t until 2 s, 128 - 64 (t - 2) until 3 s, then 64), so sqrt(101 + 20 cos a) away.
  const time = (await playhead()).time, angle = time < 2 ? 64 * time : time < 3 ? 128 - 64 * (time - 2) : 64;
  const centred = await evaluate(`(() => { const scene = ${LENS}.arms[0].scene, at = scene.placeOf("shaft-shape"), body = scene.placeOf("body-shape"); return { shaft: Math.hypot(at.x, at.y, at.z), body: Math.hypot(body.x, body.y, body.z) / ${LENS}.scale }; })()`);
  check("the part kept in the middle is drawn at the middle of its arm, and the rest of the picture about it", centred.shaft < 1e-4 && Math.abs(centred.body - Math.sqrt(101 + 20 * Math.cos(angle))) < 1e-4, `${JSON.stringify(centred)} at ${time} s`);
  await picture("spatial-followed");

  // ---- the way back
  await press(".exp-back");
  check("the way back returns to the landing and lets the package go", await until(`${VIEWER}.state.landing === true && !${VIEWER}.state.package && ![...${VIEWER}.lenses.keys()].some((key) => key.startsWith("package:"))`, 20000));

  // ---- by its address, and a single run
  await open(`${base}?lens=experiments&package=many-turns&time=0.25&still=1`);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await atRest();
  shown = await values();
  check("a package opens by its address at a time: 256 quarter turns, and no value between the sparse samples", shown["Shaft angle"]?.[0] === "402.12 rad" && shown["Shaft angle, kept sparsely"]?.[0] === "402.12 rad", JSON.stringify(shown)); // 256 * pi / 2 = 402.12; sample 256 is one of the sparse ones
  await picture("spatial-single");

  // ---- a pose, a heading, and lives: each drawn where its fixture's rule puts it, by hand
  const placeOf = (name) => evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], at = arm.scene.placeOf(${JSON.stringify(name)}); return at ? [0, 1, 2].map((n) => at.getComponent(n) / lens.scale + arm.centre[n]) : null; })()`);
  const close = (found, wanted) => Array.isArray(found) && found.every((value, k) => Math.abs(value - wanted[k]) < 1e-4);
  const openAt = async (name, time) => {
    await open(`${base}?lens=experiments&package=${name}&time=${time}&still=1`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
  };
  // The body stands at (100, 0, 0) at 1/64 s, turned a quarter turn about +z (y goes to -x): its mark at (0, 2, 0) is at (98, 0, 0).
  await openAt("body-with-part", 1 / 64);
  let found = await placeOf("body-mark");
  check("a mark on a body moved by a recorded pose is drawn where the pose puts it", close(found, [98, 0, 0]), JSON.stringify(found));
  // The entity is at (4, 0, 0) at 1/64 s, heading along +y: its glyph's rod is centred there.
  await openAt("heading", 1 / 64);
  found = await placeOf("entity-heading");
  check("a heading is drawn at its recorded place", close(found, [4, 0, 0]), JSON.stringify(found));
  // At 0.5 s the entity that divides is retired and the two new ones are born where it ended, (4, 30, 0). The one retired at 0.75 s is still there.
  await openAt("lives", 0.5);
  const lives = await evaluate(`(() => { const scene = ${LENS}.arms[0].scene; return { drawn: [...scene.placed.keys()].sort(), absent: scene.absent, events: ${LENS}.player.run.events.length }; })()`);
  found = await placeOf("entity-4-mark");
  check("at a division the one that divided is not drawn and the two new ones are, where it ended", same(lives.drawn, ["entity-0-mark", "entity-1-mark", "entity-2-mark", "entity-4-mark", "entity-5-mark"]) && lives.absent === 1 && lives.events === 3 && close(found, [4, 30, 0]), `${JSON.stringify(lives)} ${JSON.stringify(found)}`);
  await picture("spatial-lives");
  // The curve at 0.75 s is on its second set of points, a quarter circle of radius 8 lifted to z = 8 (0.75 - 0.5) = 2: its
  // first point is at (8, 0, 2). Its middle point is missing there, so 8 of its 9 points are drawn.
  await openAt("curve", 0.75);
  found = await placeOf("curve-0-tube");
  shown = await values();
  check("a curve is drawn through its recorded points, and says how many it has", close(found, [8, 0, 2]) && Object.values(shown).some((cells) => cells[0] === "8 of 9 points"), `${JSON.stringify(found)} ${JSON.stringify(shown)}`);
  await picture("spatial-curve");
  // A press on the curve picks the point it falls on, and the inspector shows that point by its own id with the values
  // recorded at it: at 1/4 s p3 is at (2 * 3, 16 * 0.25 * 3, 0) = (6, 12, 0), 6 nm along its material, its value 3 + 8 * 0.25 = 5.
  await openAt("curve", 0.25);
  const p3 = await evaluate(`(() => { const v = ${VIEWER}, scene = v.current.arms[0].scene, sweep = scene.sweeps.find((item) => item.shape.representation_id === "curve-0-tube"); const at = new (v.stage.camera.position.constructor)(sweep.points[9], sweep.points[10], sweep.points[11]).add(scene.group.position); v.stage.project(at, at); return { x: at.x, y: at.y }; })()`);
  for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: p3.x, y: p3.y, button: "left", buttons: 1, clickCount: 1, ...extra });
  const pointPanel = async () => evaluate(`(() => { const terms = [...${VIEWER}.shadowRoot.querySelectorAll("cells-panel .facts dt")]; return { head: ${VIEWER}.shadowRoot.querySelector("cells-panel h2")?.textContent || "", facts: Object.fromEntries(terms.map((term) => [term.textContent, term.nextElementSibling?.textContent || ""])) }; })()`);
  const picked = (await until(`${VIEWER}.state.selected === "spatial-point:curve-a:curve-0-centerline:p3"`, 10000)) && (await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel h2")?.textContent || "") === "Point p3"`, 10000));
  const pointWords = await pointPanel();
  check("a press on a curve picks the point it falls on, and the inspector shows it by its own id with its recorded values", picked && pointWords.facts.Centerline === "(6, 12, 0) nm · simulated" && pointWords.facts["Along its material"] === "6 nm" && pointWords.facts["A value at each point"] === "5 · simulated" && pointWords.facts["Its epoch"] === "e0, point 4 of 5", `${JSON.stringify(p3)} ${await evaluate(`${VIEWER}.state.selected`)} ${JSON.stringify(pointWords)}`);
  await picture("spatial-point-picked");
  await evaluate(`${VIEWER}.select(null)`);
  // Two clocks at 0.3125 s, where the fast one has its event: its value is 20 + 100 after the event. The slow one has no
  // sample there: its vector is half way between (2, 4, -2) and (3, 6, -3), and its category is still the first, "free",
  // until 0.625 s, when it is "held".
  await openAt("two-clocks", 0.3125);
  const said = async () => Object.values(await values()).map((cells) => cells[0]);
  let cells = await said();
  check("two clocks at one time: each track by its own samples, a vector as three numbers, a category by its word", cells.some((text) => text.startsWith("120")) && cells.some((text) => text.startsWith("(2.5, 5, -2.5)")) && cells.includes("free"), JSON.stringify(cells));
  await evaluate(`${LENS}.seek(0.625)`);
  await atRest();
  cells = await said();
  check("the category is its next word from the sample that changes it", cells.includes("held") && !cells.includes("free"), JSON.stringify(cells));
  // An event known only to lie between 0.25 s and 0.375 s: no stop and no tick on the timeline, and its stretch in words.
  await openAt("interval", 0.3);
  const unsure = await evaluate(`({ stops: ${LENS}.player.run.events.length, row: ${VIEWER}.shadowRoot.querySelector(".sp-interval-row")?.textContent || "", buttons: ${VIEWER}.shadowRoot.querySelectorAll(".sp-event-go").length })`);
  check("an event known only within an interval is said as its stretch, with no time to go to", unsure.stops === 0 && unsure.buttons === 0 && unsure.row.startsWith("Some time between 0.25 s and 0.375 s"), JSON.stringify(unsure));

  // Four runs with no shape at all, one that stopped and two that failed: the card still plays their values, offers the
  // runs to choose from, and says of each run that is not complete that it is not, with its own reason.
  await openAt("gaps", 0.625);
  const told = () => evaluate(`({ words: [...${VIEWER}.shadowRoot.querySelectorAll(".sp-completion")].map((p) => p.textContent), runs: [...${VIEWER}.shadowRoot.querySelectorAll(".sp-arms select")].map((select) => [...select.options].map((option) => option.textContent)), shown: ${LENS}.arms.map((arm) => arm.run.id) })`);
  let gaps = await told();
  shown = await values();
  // At 0.625 s the complete run reads 5 on both tracks (sample 5), and the run that stopped at 0.5 s has nothing.
  check("a run that stopped says so, and has no value past where it stopped", same(gaps.shown, ["masked", "stopped"]) && gaps.words.length === 1 && gaps.words[0].includes("the run is not complete") && gaps.words[0].includes("0 s to 0.5 s") && same(Object.values(shown), [["5", "No value"], ["5", "No value"]]), `${JSON.stringify(gaps)} ${JSON.stringify(shown)}`);
  // No run of this package records a shape: the view is one of traces (section 13.3). The card charts each value of one
  // number, both runs on each, the stopped run's line ending at 0.5 s; the picture says where the values are; a press on
  // a trace's middle goes to the middle of the time shown, 0.5 s.
  const traced = await evaluate(`({ charts: [...${VIEWER}.shadowRoot.querySelectorAll(".sp-traces .sp-chart")].map((chart) => [chart.querySelector("figcaption").textContent, chart.querySelectorAll("path.sp-line").length]), note: [...${VIEWER}.shadowRoot.querySelectorAll(".label")].map((label) => label.textContent).find((text) => text.includes("no shape to draw")) || "" })`);
  check("runs with no shape are shown as traces: every value of one number charted, both runs on each, and the picture says so", same(traced.charts, [["A value that rises · 0 to 8", 2], ["A value that is held · 0 to 8", 2]]) && traced.note === "These runs record no shape to draw: their values are traced on the card.", JSON.stringify(traced));
  await evaluate(`${VIEWER}.shadowRoot.querySelector(".sp-traces").scrollIntoView({ block: "start" })`);
  check("where nothing is drawn, the page draws no scale bar", await evaluate(`${LENS}.scaleInfo() === null`));
  await picture("spatial-traces");
  await press(".sp-traces .sp-chart svg");
  check("a press on a trace goes to its time", await until(`Math.abs(${LENS}.player.time - 0.5) < 0.01 && !${LENS}.player.playing`, 10000), JSON.stringify(await playhead()));
  // A real press goes to the end of the stretch the stopped run has state for, 0.5 s, sample 4: it reads 4 there, and
  // the complete run's sample 4 is masked. Then to its start, sample 0: both 0.
  await press(".sp-valid-end");
  await until(`${LENS}.player.time === 0.5`, 10000);
  await atRest();
  shown = await values();
  const atEnd = same(Object.values(shown), [["No value", "4"], ["No value", "4"]]);
  await picture("spatial-valid-end");
  await press(".sp-valid-start");
  await until(`${LENS}.player.time === 0`, 10000);
  await atRest();
  const atStart = await values();
  check("a press goes to the end and to the start of the stretch a run that stopped has state for", atEnd && same(Object.values(atStart), [["0", "0"], ["0", "0"]]), `${JSON.stringify(shown)} ${JSON.stringify(atStart)}`);
  await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelectorAll(".sp-arms select")[1]; select.value = "failed"; select.dispatchEvent(new Event("change")); })()`);
  await until(`${LENS}.built && ${LENS}.arms[1]?.run.id === "failed"`, 20000);
  await atRest();
  gaps = await told();
  // Four runs to choose from: the fourth failed before it had any state.
  check("a run chosen beside it that failed says that it failed, in the run's own words", same(gaps.shown, ["masked", "failed"]) && gaps.words.length === 1 && gaps.words[0].includes("the run failed (An invented numerical failure") && gaps.runs.length === 2 && gaps.runs[0].length === 4, JSON.stringify(gaps));

  // The fourth run failed before it had any state: chosen beside the first, it is still opened, and says so.
  await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelectorAll(".sp-arms select")[1]; select.value = "no-state"; select.dispatchEvent(new Event("change")); })()`);
  await until(`${LENS}.built && ${LENS}.arms[1]?.run.id === "no-state"`, 20000);
  await atRest();
  gaps = await told();
  check("a run that failed before it had any state is opened and says so", same(gaps.shown, ["masked", "no-state"]) && gaps.words.length === 1 && gaps.words[0].includes("the run failed (An invented failure at the start") && gaps.words[0].includes("no time at all"), JSON.stringify(gaps));
  // The pick a check refused is no run: it is not offered as one, and the card gives its reason.
  const picks = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".sp-refused")].map((p) => p.textContent)`);
  check("a pick a check refused is told with its reason, and is not offered as a run", picks.length === 1 && picks[0].startsWith("refused: a check refused this pick before it ran (An invented check refused this pick") && !gaps.runs.flat().some((label) => /refused/i.test(label)), JSON.stringify(picks));

  // What a run declares of its own detail is in the inspector of the part it speaks of (section 10.3).
  await openAt("driven-shaft", 1.25);
  await evaluate(`${VIEWER}.select("spatial:drag-1:shaft-0")`);
  await atRest();
  const declared = await evaluate(`(() => { const terms = [...${VIEWER}.shadowRoot.querySelectorAll(".facts dt")]; return { terms: terms.map((term) => term.textContent).filter((term) => term.startsWith("How it ")), recorded: terms.find((term) => term.textContent === "How it was recorded")?.nextElementSibling?.textContent || "" }; })()`);
  check("the inspector says how a part is modelled, recorded and drawn, in the run's own words", same(declared.terms, ["How it is modelled", "How it was recorded", "How it is drawn"]) && declared.recorded.startsWith("The mechanics are kept at every step of 0.015625 s in 64-bit numbers"), JSON.stringify(declared));
  await picture("spatial-detail");

  // ---- colour by value, chosen on the card. Its colours are written down by hand from the tones they are made of: the
  // viewer's diverging tones (src/ui/tissue_styles.js, light: strong blue #174a8f at the top, grey #cdd2d8 at zero), the
  // page's own ramp of a magnitude (--seq-*), and the categories' first two tones (#0072b2, #e69f00).
  await evaluate(`${VIEWER}.select(null)`);
  const colourBy = async (id) => {
    await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Colour by"]'); select.value = ${JSON.stringify(id)}; select.dispatchEvent(new Event("change")); })()`);
    await until(`!${LENS}.reading && ${id ? `${LENS}.colouring?.trackId === ${JSON.stringify(id)}` : `!${LENS}.colouring`}`, 20000);
    await atRest();
  };
  // A shape's colour as the scene holds it (linear), each of its parts, with whether it is drawn in the look of no value.
  const colourOf = (arm, representation) => evaluate(`(() => { const scene = ${LENS}.arms[${arm}].scene, out = []; for (const form of scene.forms.values()) form.parts.forEach((item, k) => { if (item.shape.representation_id === ${JSON.stringify(representation)}) out.push({ form: form.key, colour: [0, 1, 2].map((n) => form.mesh.instanceColor.array[k * 3 + n]), blank: form.look.getZ(k) }); }); return out; })()`);
  const linear = (hex) => evaluate(`(() => { const c = new (${VIEWER}.stage.sun.color.constructor)(${JSON.stringify(hex)}); return [c.r, c.g, c.b]; })()`);
  const sRGB = (r, g, b) => evaluate(`(() => { const c = new (${VIEWER}.stage.sun.color.constructor)(); c.setRGB(${r}, ${g}, ${b}, "srgb"); return [c.r, c.g, c.b]; })()`);
  const alike = (parts, wanted) => parts.length > 0 && parts.every((part) => part.blank === 0 && part.colour.every((value, n) => Math.abs(value - wanted[n]) < 1e-4));
  const scaleWords = () => evaluate(`(() => { const legend = ${VIEWER}.shadowRoot.querySelector("cells-legend"); return { title: legend.querySelector(".legend-scale-title")?.textContent || "", ticks: [...legend.querySelectorAll(".ramp-ticks span")].map((tick) => tick.textContent), steps: [...legend.querySelectorAll(".ramp-step")].map((step) => step.textContent), said: legend.querySelector(".legend-scale-said")?.textContent || "", text: legend.textContent }; })()`);
  const options = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Colour by"] option')].map((option) => option.textContent)`);
  check("the card offers to colour by nothing, or by each quantity the shaft records", same(options, ["Nothing", "Angular speed (rad/s)", "Work done on the shaft (pN nm)", "Heat given to the surroundings (pN nm)", "Torque set (pN nm)"]), JSON.stringify(options));
  await colourBy("shaft-speed");
  // At 1.25 s drag 1 turns at 64 rad/s, the top of the scale both arms share (they run from -64 to 64): strong blue. Drag 2
  // turns at 32, three quarters up: half way between #8cb8ef and #4a8ee0, (140 + 74) / 2, (184 + 142) / 2, (239 + 224) / 2.
  const [top, three] = [await linear("#174a8f"), await sRGB(107 / 255, 163 / 255, 231.5 / 255)];
  let legendWords = await scaleWords();
  check("coloured by the speed, each arm's shaft takes the colour of its value at the time, on one scale centred on zero", alike(await colourOf(0, "shaft-shape"), top) && alike(await colourOf(1, "shaft-shape"), three) && legendWords.title === "Angular speedrad/s" && same(legendWords.ticks, ["-64", "0", "64"]) && legendWords.said.startsWith("Centred on zero. Saved samples of both runs: -64 rad/s to 64 rad/s."), `${JSON.stringify(await colourOf(0, "shaft-shape"))} ${JSON.stringify(legendWords)}`);
  check("the body, which records no speed, is drawn as faint glass, and the legend says why", (await colourOf(0, "body-shape")).every((part) => part.form === "sphere:faded") && legendWords.text.includes("Glass: not recorded here") && legendWords.text.includes("A coloured illustration: its colour is the recorded quantity, its form an illustration"), legendWords.text.slice(0, 300));
  // The scale takes the legend's room, and the card above it still shows the control that chose the colour and the head of its values.
  const room = await evaluate(`(() => { const v = ${VIEWER}, card = v.viewCard.getBoundingClientRect(), select = v.shadowRoot.querySelector('select[aria-label="Colour by"]').getBoundingClientRect(), table = v.shadowRoot.querySelector(".sp-values").getBoundingClientRect(); return { card: [card.top, card.bottom], select: [select.top, select.bottom], table: [table.top, table.bottom] }; })()`);
  check("while the picture is coloured, the card keeps its Colour by and the head of its values in sight above the legend", room.select[0] >= room.card[0] && room.select[1] <= room.card[1] && room.table[0] + 40 <= room.card[1], JSON.stringify(room));
  await picture("spatial-colour-speed");
  await press(".sp-event-before");
  await until(`${LENS}.player.side === "before"`, 10000);
  await atRest();
  check("just before the reversal the speed has no saved value: the shaft is drawn in the look of no value", (await colourOf(0, "shaft-shape")).every((part) => part.blank === 1), JSON.stringify(await colourOf(0, "shaft-shape")));
  await colourBy("");
  legendWords = await scaleWords();
  check("coloured by nothing again, the picture and the legend are as they were", (await colourOf(0, "body-shape")).every((part) => part.form === "sphere:illustrated") && !legendWords.title, JSON.stringify(legendWords));
  // Along a curve: at 1/4 s point i holds i + 2, on a scale from 0 to 12 (the least and the most over the run): point 1's
  // 3 is a quarter of the way, on the page's second step of its ramp.
  await openAt("curve", 0.25);
  await colourBy("curve-0-value");
  const second = await linear(await evaluate(`getComputedStyle(${VIEWER}).getPropertyValue("--seq-1").trim()`));
  const point = await evaluate(`(() => { const sweep = ${LENS}.arms[0].scene.sweeps.find((item) => item.shape.representation_id === "curve-0-tube"); return [0, 1, 2].map((n) => sweep.colours[3 + n]); })()`);
  legendWords = await scaleWords();
  check("a tube takes its colour along its length from the values on its points, on the page's ramp", point.every((value, n) => Math.abs(value - second[n]) < 1e-4) && same(legendWords.ticks, ["0", "12"]), `${JSON.stringify(point)} ${JSON.stringify(legendWords.ticks)}`);
  await picture("spatial-colour-curve");
  // A category: at 0.3125 s the slow state is "free", its first tone, with its word in the legend.
  await openAt("two-clocks", 0.3125);
  await colourBy("slow-state");
  legendWords = await scaleWords();
  check("a category colours by a tone for each of its words", alike(await colourOf(0, "body-shape"), await linear("#0072b2")) && same(legendWords.steps, ["free", "held"]), JSON.stringify(legendWords.steps));
  await picture("spatial-colour-category");

  // ---- measuring on recorded geometry (section 13.5), with real presses: at 1 s in the lives fixture entity-0 is at
  // (8, 0, 0) and entity-4 at (4, 34, 0), recorded positions: sqrt(4^2 + 34^2) = sqrt(1172) = 34.234 nm. At 0.75 s
  // entity-0 is at (6, 0, 0) and entity-4 half way from (4, 30, 0) to (4, 34, 0), at (4, 32, 0): sqrt(1028) = 32.062 nm.
  await openAt("lives", 1);
  const pressAt = async (representation) => {
    const at = await evaluate(`(() => { const v = ${VIEWER}, scene = v.current.arms[0].scene, out = scene.placeOf(${JSON.stringify(representation)}).clone().add(scene.group.position); v.stage.project(out, out); return { x: out.x, y: out.y }; })()`);
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
  };
  await pressAt("entity-0-mark");
  await until(`${VIEWER}.state.selected === "spatial:lives-a:entity-0" && Boolean(${VIEWER}.shadowRoot.querySelector(".sp-measure-from"))`, 10000);
  await press(".sp-measure-from");
  await until(`${LENS}.measureFrom === "spatial:lives-a:entity-0"`, 10000);
  await pressAt("entity-4-mark");
  await until(`${VIEWER}.state.selected === "spatial:lives-a:entity-4"`, 10000);
  await atRest();
  const measured = () => evaluate(`${VIEWER}.shadowRoot.querySelector(".sp-measured")?.textContent || ""`);
  let distanceWords = await measured();
  check("two parts pressed, the card gives the distance between their recorded places, in the run's own unit, and says what it is between", distanceWords.startsWith("34.234 nm between An entity present throughout and The first entity it divides into at 1 s: the distance between their recorded places"), distanceWords);
  await picture("spatial-measured");
  await evaluate(`${LENS}.seek(0.75)`);
  await atRest();
  distanceWords = await measured();
  check("the distance follows the playhead: at 0.75 s it is the places then", distanceWords.startsWith("32.062 nm between"), distanceWords);
  await press(".sp-measure-stop");
  check("measuring stops on a press", await until(`${LENS}.measureFrom === null && !${VIEWER}.shadowRoot.querySelector(".sp-measured")`, 10000));
  await evaluate(`${VIEWER}.select(null)`);

  // ---- two runs lined up at an event (section 13.3), on the check's own package: the switch at 0.25 s in one run and
  // at 0.5 s in the other, the value 8 max(0, t - switch). At equal time, the default, at 0.625 s: 8 x 0.375 = 3 and 8 x 0.125 = 1.
  await openAt("lined-up", 0.625);
  shown = await values();
  const atEqualTime = same(shown["A value"], ["3", "1"]);
  await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Line the runs up"]'); select.value = "example.switched#1"; select.dispatchEvent(new Event("change")); })()`);
  await until(`${LENS}.lining.choice?.id === "example.switched#1"`, 10000);
  await atRest();
  shown = await values();
  // Lined up, the first run keeps the playhead's clock and the second is read 0.25 s later: at 0.625 s and 0.875 s, each
  // 0.375 s after its switch, both 3. The playhead runs from the second run's start, 0 - 0.25 = -0.25 s, and the switch is one stop.
  const lined = await evaluate(`({ words: ${VIEWER}.shadowRoot.querySelector(".sp-lineup-words")?.textContent || "", now: ${VIEWER}.shadowRoot.querySelector(".sp-lineup-now")?.textContent || "", legend: ${VIEWER}.shadowRoot.querySelector("cells-legend")?.textContent || "", start: ${LENS}.player.start, stops: ${LENS}.player.run.events.map((event) => event.time) })`);
  check("lined up at the switch, each run is read at its own time and the curves meet; the card and the legend give each run's offset and its basis", atEqualTime && same(shown["A value"], ["3", "3"]) && lined.words.includes("Switched at 0.25 s is read at the playhead's own time (offset 0 s), Switched at 0.5 s 0.25 s later (offset +0.25 s)") && lined.legend.includes("Switched at 0.5 s is read 0.25 s later (offset +0.25 s)") && lined.now === "Now Switched at 0.25 s at 0.625 s, Switched at 0.5 s at 0.875 s." && lined.start === -0.25 && same(lined.stops, [0.25]), JSON.stringify({ shown, ...lined, legend: lined.legend.slice(0, 60) }));
  // At 0.875 s the later run would be at 1.125 s, past its end: it shows no value there, and nothing of it is drawn.
  await evaluate(`${LENS}.seek(0.875)`);
  await atRest();
  shown = await values();
  const drawnNow = await evaluate(`${LENS}.arms.map((arm) => [...arm.scene.placed.keys()])`);
  check("a run with no state at its own time shows none: no value, and nothing drawn, while the other plays on", same(shown["A value"], ["5", "No value"]) && same(drawnNow, [["body-shape"], []]), `${JSON.stringify(shown)} ${JSON.stringify(drawnNow)}`);
  await picture("spatial-lined-up");
  // A real press on the switch's stop on the card goes to it in both runs at once, each at its own switch: both nought.
  await press(".sp-event-go");
  await until(`${LENS}.player.time === 0.25`, 10000);
  await atRest();
  shown = await values();
  check("a press on the event goes to it in both runs at once, each at its own recorded time", same(shown["A value"], ["0", "0"]) && same(await evaluate(`${LENS}.arms.map((arm) => ${LENS}.timeOf(arm))`), [0.25, 0.5]), JSON.stringify(shown));

  // ---- the engine's real run: Milestone 0's package (tests/engine-packages/m0-free-rotor), on the server with packages
  // and no runs of the first path, as on a fresh checkout. Its numbers are the engine's. What the page must show of them
  // is written here by hand from the package's parameters, as tests/spatial_replay.test.mjs derives them: a torque of
  // 8 pN nm from 0 s, -8 from 2 s and 0 from 3 s, on a drag of 0.25 and of 0.5 pN nm s/rad; speed = torque / drag, so
  // 32 and 16 rad/s to 2 s, -32 and -16 to 3 s, then 0; the angle 32 t and 16 t to 2 s (64 and 32 rad there), back to
  // 32 and 16 rad at 3 s, where it stays; the work and the heat 256 t and 128 t pN nm to 2 s, in pJ (1e-9 pJ a pN nm).
  const ROTOR_TITLE = "A free rotor under a torque set, reversed and taken away";
  const angleAt = (speed, t) => (t <= 2 ? speed * t : t <= 3 ? 2 * speed - speed * (t - 2) : speed);
  // The recorded place of each arm's mark (4 nm out along +x of the turning frame, on the drawn axis +z through the
  // origin), in the run's nanometres, read from the picture as the shaft's mark is read above.
  const rotorMarks = () => evaluate(`${LENS}.arms.map((arm) => { const at = arm.scene.placeOf("rotor-mark"); return at ? [at.x / ${LENS}.scale + arm.centre[0], at.y / ${LENS}.scale + arm.centre[1], at.z / ${LENS}.scale + arm.centre[2]] : null; })`);
  const marksAt = (angles) => angles.map((angle) => [4 * Math.cos(angle), 4 * Math.sin(angle), 0]);
  const marksClose = (found, wanted) => found.length === wanted.length && found.every((place, k) => close(place, wanted[k]));
  await open(`${alone}?lens=experiments&still=1`);
  const rotorListed = await until(listedAll, 30000);
  if (rotorListed) await settled();
  const entry = await evaluate(`(() => { const found = ${VIEWER}.shadowRoot.querySelector('.landing-local-open[data-package="${ROTOR}"]'); return found ? { text: found.textContent, says: Boolean(found.querySelector(".landing-local-says")), disabled: found.disabled } : null; })()`);
  check("the engine's run is listed on the Experiments landing by its own title, with no word that its numbers are invented", rotorListed && entry?.text === ROTOR_TITLE && !entry.says && !entry.disabled, JSON.stringify(entry));
  const rotorOpened = (await pressIf(`.landing-local-open[data-package="${ROTOR}"]`)) && (await until(`${VIEWER}.state.package?.id === "${ROTOR}" && ${LENS}.id === "spatial" && ${LENS}.built`, 60000));
  if (rotorOpened) await atRest();
  const rotorArms = rotorOpened ? await evaluate(`({ lens: ${VIEWER}.state.lens, runs: ${LENS}.arms.map((arm) => arm.run.id), names: [...${VIEWER}.shadowRoot.querySelectorAll(".label")].map((label) => label.textContent), drawn: ${LENS}.arms.map((arm) => [...arm.scene.placed.keys()].sort()) })`) : {};
  check("a press opens it in the tab's place: two arms side by side, each named over its picture, each with its rotor drawn", rotorOpened && rotorArms.lens === "experiments" && same(rotorArms.runs, ["drag-1x", "drag-2x"]) && ["Drag 0.25 pN nm s/rad", "Drag 0.5 pN nm s/rad"].every((name) => rotorArms.names.includes(name)) && same(rotorArms.drawn, [["rotor-mark", "rotor-shaft"], ["rotor-mark", "rotor-shaft"]]), JSON.stringify(rotorArms));
  if (rotorOpened) {
    await evaluate(`${LENS}.seek(1)`);
    await atRest();
  }
  shown = rotorOpened ? await values() : {};
  const rotorTable = (angle, speed, torque) => ({ "Rotor angle": angle.map((v) => `${v} rad`), "Angular speed": speed.map((v) => (v === null ? "No value" : `${v} rad/s`)), "Outside torque": torque.map((v) => `${v} pN nm`) });
  const rotorShown = (found) => ({ "Rotor angle": found["Rotor angle"], "Angular speed": found["Angular speed"], "Outside torque": found["Outside torque"] });
  // The totals at 1 s, 256 and 128 pN nm, written as the card writes a number under a thousandth: to four figures.
  check("at 1 s both arms show the run's own numbers: the angle 32 and 16 rad, the speed 32 and 16 rad/s, the torque 8 pN nm, and the work and the heat in pJ", same(rotorShown(shown), rotorTable([32, 16], [32, 16], [8, 8])) && same(shown["Work of the outside torque"], ["2.560e-7 pJ", "1.280e-7 pJ"]) && same(shown["Heat of the drag"], ["2.560e-7 pJ", "1.280e-7 pJ"]), JSON.stringify(shown));
  found = rotorOpened ? await rotorMarks() : [];
  check("at 1 s each arm's mark is drawn where its recorded angle puts it, 32 and 16 rad round the drawn axis", marksClose(found, marksAt([32, 16])), `${JSON.stringify(found)} for ${JSON.stringify(marksAt([32, 16]))}`);
  // The event at 2 s, the reversal, and just before it: the speed's row just before a change is masked in the run.
  // What the card says of the speed where it has no value: each arm's cell's title.
  const speedWhy = () => evaluate(`[...([...${VIEWER}.shadowRoot.querySelectorAll(".sp-values .sp-row:not(.sp-head)")].find((row) => row.querySelector(".sp-name").textContent === "Angular speed")?.querySelectorAll("strong") ?? [])].map((cell) => cell.title)`);
  const rotorEvents = rotorOpened ? await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".sp-event-go")].map((button) => button.textContent)`) : [];
  check("the card lists the run's two changes of the torque, at 2 s and at 3 s", same(rotorEvents, ["2 s · The torque is reversed", "3 s · The torque is taken away"]), JSON.stringify(rotorEvents));
  if (rotorOpened) {
    await press(".sp-event-before");
    await until(`${LENS}.player.side === "before" && ${LENS}.player.time === 2`, 10000);
    await atRest();
  }
  shown = rotorOpened ? await values() : {};
  head = rotorOpened ? await playhead() : {};
  const why = rotorOpened ? await speedWhy() : [];
  const sideSaid = rotorOpened && (await evaluate(`${VIEWER}.shadowRoot.querySelector(".sp-side").hidden === false`));
  check("just before the reversal at 2 s: the angle 64 and 32 rad, the torque still 8, and the speed said to be unavailable, the sample missing from the run", head.time === 2 && head.side === "before" && sideSaid && same(rotorShown(shown), rotorTable([64, 32], [null, null], [8, 8])) && same(why, ["This sample is missing from the run.", "This sample is missing from the run."]), `${JSON.stringify(shown)} ${JSON.stringify(why)}`);
  if (rotorOpened) {
    await press(".sp-event-go");
    await until(`${LENS}.player.side === "at" && ${LENS}.player.time === 2`, 10000);
    await atRest();
  }
  shown = rotorOpened ? await values() : {};
  head = rotorOpened ? await playhead() : {};
  found = rotorOpened ? await rotorMarks() : [];
  check("at the reversal: the angle as it was, 64 and 32 rad, the speed -32 and -16 rad/s, the torque -8, and each mark where its angle puts it", head.time === 2 && head.side === "at" && same(rotorShown(shown), rotorTable([64, 32], [-32, -16], [-8, -8])) && marksClose(found, marksAt([64, 32])), `${JSON.stringify(shown)} ${JSON.stringify(found)}`);
  // Playing at the player's speed, true speed, the first arm turns 32 rad/s: about 0.085 of a turn in a drawn frame of
  // 1/60 s, more in a loaded machine's longer frames, so between a sixteenth and an eighth of a turn its mark is drawn
  // partly swept by an amount a frame's length sets: no row here reads that. The rows wait on the playhead in real
  // time, and the run is 3.5 s long: played from 0 s and paused at once once it has moved, so that it never ends itself.
  if (rotorOpened) {
    await evaluate(`${LENS}.seek(0)`);
    await atRest();
    await press("cells-timeline .tl-play");
  }
  const rotorPlayed = rotorOpened && (await until(`${LENS}.player.playing`, 10000)) && (await until(`${LENS}.player.time > 0.1 && ${LENS}.shown.time > 0.1`, 20000));
  if (rotorOpened) await press("cells-timeline .tl-play");
  const rotorPaused = rotorOpened && (await until(`!${LENS}.player.playing`, 10000));
  if (rotorPaused) await atRest();
  const rotorHeld = rotorOpened ? await playhead() : {};
  if (rotorPaused) await sleep(600);
  const rotorStill = rotorPaused && (await playhead()).time === rotorHeld.time && (await evaluate(`${LENS}.shown.time`)) === rotorHeld.time;
  check("the engine's run plays: the playhead and the picture move; a press pauses it, and both hold", rotorPlayed && rotorPaused && rotorStill && rotorHeld.time > 0.1 && rotorHeld.time < 3.5, JSON.stringify(rotorHeld));
  found = rotorPaused ? await rotorMarks() : [];
  check("paused, each arm's mark is drawn where its recorded angle at that time puts it", rotorPaused && marksClose(found, marksAt([angleAt(32, rotorHeld.time), angleAt(16, rotorHeld.time)])), `${JSON.stringify(found)} at ${rotorHeld.time} s`);
  // How the page tells this run from the fixtures: no mark of invented numbers anywhere it speaks of the run (the
  // picture's words, the legend, the card, the bar); its shapes still an illustration, the model having no geometry; and
  // its standing, for development and not judged, on the card and in the bar.
  const rotorWords = rotorOpened
    ? await evaluate(`(() => { const v = ${VIEWER}, root = v.shadowRoot, lens = v.current, meshes = []; lens.root.traverse((object) => object.isMesh && meshes.push(object)); return { labels: [...root.querySelectorAll(".label, .label-example")].map((label) => label.textContent), example: root.querySelectorAll(".label-example").length, legend: root.querySelector("cells-legend")?.textContent || "", card: v.viewCard?.textContent || "", stamp: root.querySelector(".stamp")?.textContent || "", standing: root.querySelector(".sp-standing")?.textContent || "", finishes: [...new Set(meshes.map((mesh) => mesh.material.userData.finish).filter((finish) => finish && finish !== "mark"))] }; })()`)
    : {};
  check("the engine's run carries no mark of invented numbers: not on the picture, in the legend, on the card or in the bar", rotorOpened && rotorWords.example === 0 && ![...rotorWords.labels, rotorWords.legend, rotorWords.card, rotorWords.stamp].some((text) => /invented/i.test(text)), JSON.stringify({ ...rotorWords, legend: rotorWords.legend?.slice(0, 160), card: rotorWords.card?.slice(0, 160) }));
  await evaluate(`${VIEWER}.select("spatial:drag-1x:rotor")`);
  await atRest();
  const rotorPanel = await evaluate(`(() => { const terms = [...${VIEWER}.shadowRoot.querySelectorAll("cells-panel .facts dt")], fact = (name) => terms.find((term) => term.textContent === name)?.nextElementSibling?.textContent || ""; return { drawn: fact("Drawn as"), where: fact("Where it is drawn"), how: fact("How it is drawn"), text: ${VIEWER}.shadowRoot.querySelector("cells-panel")?.textContent || "" }; })()`);
  check("its shapes are still said to be an illustration: drawn in the illustration's finish, keyed so in the legend, and the rotor's panel says the model has no geometry", same(rotorWords.finishes, ["illustrated"]) && rotorWords.legend.includes("Illustration: not a run") && rotorWords.legend.includes("An illustration is drawn for context: the run records its motion and quantities, not its form.") && rotorPanel.drawn === "capsule (an illustration), marker (an illustration)" && rotorPanel.where.includes("has no geometry") && rotorPanel.how.includes("the model has no geometry") && rotorPanel.text.includes("Its shape is an illustration"), JSON.stringify({ finishes: rotorWords.finishes, ...rotorPanel, text: rotorPanel.text.slice(0, 120) }));
  await evaluate(`${VIEWER}.select(null)`);
  const STANDING = "Development run of spatial replay v2, Milestone 0: for development only, not judged";
  check("its standing says it is for development and not judged, on the card and in the bar", rotorWords.standing === `${STANDING} · Not judged` && rotorWords.stamp === STANDING, JSON.stringify([rotorWords.standing, rotorWords.stamp]));
  await picture("spatial-engine-run");
  // Thirty seeks over the run, once it is open, fetch nothing more (each run's few resources were read as it opened) and
  // make no new graphics objects.
  const rotorStore = () => evaluate(`({ fetched: ${LENS}.arms.map((arm) => arm.run.store.held().fetched), memory: (({ geometries, textures }) => ({ geometries, textures }))(${VIEWER}.stage.renderer.info.memory) })`);
  const rotorBefore = rotorOpened ? await rotorStore() : null;
  for (let k = 0; rotorOpened && k < 30; k += 1) {
    await evaluate(`${LENS}.seek(${((k * 487) % 3500) / 1000})`);
    await until(`!${LENS}.waiting && ${LENS}.shown.time === ${LENS}.player.time`, 10000);
  }
  if (rotorOpened) await atRest();
  const rotorAfter = rotorOpened ? await rotorStore() : null;
  check("thirty seeks over the engine's run fetch nothing more once it is open, and leave the picture's graphics objects as they were", rotorOpened && same(rotorBefore, rotorAfter), `${JSON.stringify(rotorBefore)} then ${JSON.stringify(rotorAfter)}`);
  // By its address, at a time: at 3.25 s the torque has been taken away, and both rotors stand at 32 and 16 rad.
  await open(`${alone}?lens=experiments&package=${ROTOR}&time=3.25&still=1`);
  const rotorByAddress = await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  if (rotorByAddress) await atRest();
  shown = rotorByAddress ? await values() : {};
  check("the engine's run opens by its address at a time: at 3.25 s both rotors at rest at 32 and 16 rad, the torque nought, the work and the heat 768 and 384 pN nm in pJ", rotorByAddress && same(rotorShown(shown), rotorTable([32, 16], [0, 0], [0, 0])) && same(shown["Work of the outside torque"], ["7.680e-7 pJ", "3.840e-7 pJ"]) && same(shown["Heat of the drag"], ["7.680e-7 pJ", "3.840e-7 pJ"]), JSON.stringify(shown));

  // ---- marks on a narrow window, a phone's 390 by 844: there the opening view draws the shaft about 2.4 pixels round,
  // and a mark of the picture's 6 would outweigh it. A mark is drawn no wider than the part it marks, nor under 2
  // pixels; the legend says so.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await openAt("driven-shaft", 1.25);
  const narrow = await evaluate(`(() => {
    const v = ${VIEWER}, stage = v.stage, lens = v.current, scene = lens.arms[0].scene, camera = stage.camera;
    const at = scene.placeOf("shaft-mark").clone().add(scene.group.position), perUnit = stage.height / (2 * camera.position.distanceTo(at) * Math.tan((camera.fov * Math.PI) / 360));
    const marks = scene.forms.get("sphere:mark"), k = marks.parts.findIndex((item) => item.shape.representation_id === "shaft-mark");
    const matrix = new camera.matrix.constructor(); marks.mesh.getMatrixAt(k, matrix);
    return { width: stage.width, height: stage.height, mark: Math.hypot(matrix.elements[0], matrix.elements[1], matrix.elements[2]) * perUnit, shaft: 0.5 * lens.scale * perUnit, legend: v.legend?.textContent || v.shadowRoot.querySelector("cells-legend")?.textContent || "" };
  })()`);
  check("on a narrow window a mark is drawn no wider than the shaft it marks, and the legend says its size is the picture's own", narrow.width === 390 && narrow.shaft < MARKER_PIXELS && Math.abs(narrow.mark - markPixels(narrow.shaft)) < 0.05 && narrow.mark <= Math.max(narrow.shaft, MARK_FLOOR) + 0.01 && narrow.legend.includes("A mark's size is the picture's own"), JSON.stringify({ ...narrow, legend: narrow.legend.slice(0, 80) }));
  await picture("spatial-narrow-marks");
  // The landing with packages and no runs of the first path, and a package opened from it, on the phone's window.
  await open(`${alone}?lens=experiments&still=1`);
  const narrowListed = await until(`${listedAll} && !${VIEWER}.shadowRoot.querySelector(".landing-card")`, 30000);
  if (narrowListed) await settled();
  await picture("spatial-landing-no-runs-narrow");
  const narrowOpened = (await pressIf('.landing-local-open[data-package="driven-shaft"]')) && (await until(`${VIEWER}.state.package?.id === "driven-shaft" && ${LENS}.id === "spatial" && ${LENS}.built`, 60000));
  if (narrowOpened) await atRest();
  await picture("spatial-opened-no-runs-narrow");
  check("on a phone's window, packages and no runs: the landing lists the packages and no card, and a press opens one", narrowListed && narrowOpened);
  // ---- the trace view, the lining up and the measuring on the phone's window, in the dark theme. There the card folds
  // to one line; opened, it shows them.
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  const opened = async () => {
    await press(".view-toggle");
    await until(`${VIEWER}.shadowRoot.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    await atRest();
  };
  const inSight = (selector) => evaluate(`(() => { const found = ${VIEWER}.shadowRoot.querySelector(${JSON.stringify(selector)}); if (!found) return false; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.top >= 0 && box.bottom <= innerHeight; })()`);
  await openAt("gaps", 0.625);
  await opened();
  const narrowTraces = await inSight(".sp-traces");
  await picture("spatial-traces-narrow-dark");
  await openAt("lined-up", 0.875);
  await evaluate(`${LENS}.setLineup("example.switched#1")`);
  await atRest();
  await opened();
  const narrowLineup = await inSight(".sp-lineup-words");
  await picture("spatial-lined-up-narrow-dark");
  await openAt("lives", 1);
  await evaluate(`(() => { ${VIEWER}.select("spatial:lives-a:entity-0"); ${LENS}.setMeasure("spatial:lives-a:entity-0"); ${VIEWER}.select("spatial:lives-a:entity-4"); })()`);
  await atRest();
  await opened();
  const narrowMeasure = (await inSight(".sp-measured")) && (await measured()).startsWith("34.234 nm between");
  await picture("spatial-measured-narrow-dark");
  check("on a phone's window in the dark theme, the card opens on the traces, the lining up's words and the distance measured", narrowTraces && narrowLineup && narrowMeasure, JSON.stringify({ narrowTraces, narrowLineup, narrowMeasure }));
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

  // ---- surfaces (sheet_geometry@1, surface_quantity@1), by hand from the fixtures' own numbers: the sheet of seven
  // six-sided cells lying flat at z = 0, cell k about c_k, one of which (cell 3, about (-3, 2)) divides at 0.5 s along
  // its middle into cell 7 (above) and cell 8 (below), a new epoch of eight faces; and a body's surface, a flat fan of six
  // triangles round its middle vertex at the origin, face f (v0, v(f + 1), v(f + 2)), at rest in one run and growing in
  // the other, with f + 4t on each face (face 2's sample at 0.5 s masked) and j + 8t, held, at each vertex.
  const drawnSurface = (arm = 0) => evaluate(`(() => { const drawing = ${LENS}.arms[${arm}].scene.surfaces[0], mesh = drawing.current; return { visible: drawing.mesh.visible, epoch: mesh?.epoch ?? null, faces: mesh?.faceCount ?? 0, built: drawing.meshes.size, seams: drawing.seams.visible, finish: drawing.mesh.material.userData.finish, side: drawing.mesh.material.side }; })()`);
  // A point of an arm's world (its run's nanometres) pressed with a real press, through where the picture draws it.
  const pressWorld = async (arm, point) => {
    const at = await evaluate(`(() => { const v = ${VIEWER}, lens = v.current, a = lens.arms[${arm}], o = lens.originOf(a, lens.timeOf(a), lens.player.side), p = ${JSON.stringify(point)}; const out = new (v.stage.camera.position.constructor)((p[0] - o[0]) * lens.scale, (p[1] - o[1]) * lens.scale, (p[2] - o[2]) * lens.scale).add(a.scene.group.position); v.stage.project(out, out); return { x: out.x, y: out.y }; })()`);
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
  };
  const panelWords = () => evaluate(`(() => { const terms = [...${VIEWER}.shadowRoot.querySelectorAll("cells-panel .facts dt")]; return { head: ${VIEWER}.shadowRoot.querySelector("cells-panel h2")?.textContent || "", facts: Object.fromEntries(terms.map((term) => [term.textContent, term.nextElementSibling?.textContent || ""])) }; })()`);
  // Each corner of face f of an arm's surface as drawn now: its colour (linear) and whether it is in the look of no value.
  const faceLook = (arm, face) => evaluate(`(() => { const mesh = ${LENS}.arms[${arm}].scene.surfaces[0].current, out = []; for (let c = mesh.faceOffsets[${face}]; c < mesh.faceOffsets[${face} + 1]; c += 1) for (let g = c * (mesh.layout === "regions" ? 4 : 1), end = g + (mesh.layout === "regions" ? 4 : 1); g < end; g += 1) out.push({ vertex: mesh.faceVertices[c], colour: [0, 1, 2].map((n) => mesh.colour[g * 3 + n]), blank: mesh.look[g * 4 + 2] }); return out; })()`);
  await open(`${base}?lens=experiments&still=1`);
  await until(`${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open").length === ${LISTED.length}`, 30000);
  await press('.landing-local-open[data-package="sheet"]');
  const sheetOpened = await until(`${VIEWER}.state.package?.id === "sheet" && ${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  let sheet = await drawnSurface();
  check("the sheet opens from the landing's list, its seven cells drawn as the faces of its first epoch, both sides, with their seams", sheetOpened && sheet.visible && sheet.epoch === "e0" && sheet.faces === 7 && sheet.seams && sheet.side === 2, JSON.stringify(sheet));
  await picture("spatial-sheet");
  // A real press near the middle of cell 0, about the origin: that cell is chosen, and its panel says it is drawn as a face of the sheet.
  await pressWorld(0, [0.3, 0.2, 0]);
  const cellChosen = (await until(`${VIEWER}.state.selected === "spatial:sheet-a:cell-0"`, 10000)) && (await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel")?.textContent || "").includes("a face of the surface of A sheet of cells")`, 10000));
  check("a press on a cell of the sheet chooses that cell, and its panel says it is drawn as a face of the sheet", cellChosen, `${await evaluate(`${VIEWER}.state.selected`)} ${JSON.stringify(await panelWords())}`);
  await picture("spatial-cell-picked");
  await evaluate(`${VIEWER}.select(null)`);
  // Played across the division at 0.5 s, the sheet is the second epoch's eight faces, nothing blended across: each
  // epoch's mesh built the first time it is shown, and kept.
  await evaluate(`${LENS}.seek(0.375)`);
  await atRest();
  await press("cells-timeline .tl-play");
  const across = await until(`${LENS}.player.time >= 0.625 && ${LENS}.shown.time >= 0.625`, 20000);
  await press("cells-timeline .tl-play");
  await until(`!${LENS}.player.playing`, 10000);
  await atRest();
  sheet = await drawnSurface();
  check("played across the division, the sheet is drawn as its second epoch's eight faces, each epoch's mesh built once", across && sheet.epoch === "e1" && sheet.faces === 8 && sheet.built === 2, JSON.stringify({ across, ...sheet, time: (await playhead()).time }));
  await evaluate(`${LENS}.seek(0.75)`);
  await atRest();
  await picture("spatial-sheet-divided");
  // Coloured by the cells' value, k + t from 0 (cell 0 at 0 s) to 9 (cell 8 at 1 s): at 0.5 s cell 4, face 4 of the
  // second epoch, holds 4.5, half way up the page's ramp, its third step.
  await evaluate(`${LENS}.seek(0.5)`);
  await atRest();
  await colourBy("cell-value");
  const third = await linear(await evaluate(`getComputedStyle(${VIEWER}).getPropertyValue("--seq-2").trim()`));
  let corners = await faceLook(0, 3);
  check("coloured by the cells' value, each cell's face takes its value's colour on the page's ramp", corners.length === 6 && alike(corners, third), JSON.stringify(corners.slice(0, 1)));
  await picture("spatial-sheet-colour");
  await colourBy("");
  // The body's surface, both runs side by side.
  await press(".exp-back");
  await until(`${VIEWER}.state.landing === true`, 20000);
  await until(`${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open").length === ${LISTED.length}`, 30000);
  await press('.landing-local-open[data-package="surface"]');
  const bodyOpened = await until(`${VIEWER}.state.package?.id === "surface" && ${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  const both = [await drawnSurface(0), await drawnSurface(1)];
  check("the body's surface opens from the landing's list, at rest and growing, each a fan of six faces with no seams", bodyOpened && both.every((item) => item.visible && item.faces === 6 && !item.seams), JSON.stringify(both));
  // Coloured by the value on each face, f + 4t, on one scale both runs share: from 0 to 15, face 11 of the growing run's
  // second epoch at 1 s. At 0.625 s face 5 of the run at rest holds 7.5, the ramp's middle; face 2 has no value (its
  // sample at 0.5 s is masked, so none is given between 0.5 s and 0.75 s).
  await evaluate(`${LENS}.seek(0.625)`);
  await atRest();
  await colourBy("face-value");
  corners = await faceLook(0, 5);
  const two = await faceLook(0, 2);
  legendWords = await scaleWords();
  check("coloured by the value on each face, each face takes its value's colour, and a face with none is drawn in the look of no value", alike(corners, third) && two.every((corner) => corner.blank === 1) && same(legendWords.ticks, ["0", "15"]), `${JSON.stringify(corners.slice(0, 1))} ${JSON.stringify(two.map((corner) => corner.blank))} ${JSON.stringify(legendWords.ticks)}`);
  await picture("spatial-surface-face-colour");
  // Coloured by the value at each vertex, j + 8t, held, from 0 to 14: at 0.25 s vertex 5 holds 7, the ramp's middle, and
  // colours its corner of face 4 (v0, v5, v6), which blends to its other corners.
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  await colourBy("vertex-value");
  corners = await faceLook(0, 4);
  check("coloured by the value at each vertex, each vertex takes its value's colour at its corners", alike(corners.filter((corner) => corner.vertex === 5), third) && !alike(corners.filter((corner) => corner.vertex === 0), third), JSON.stringify(corners));
  await picture("spatial-surface-vertex-colour");
  await colourBy("");
  // A real press on face 0 of the body at rest, inside its triangle (0, 0), (2, 0), (1, 2): the face is chosen by its
  // epoch and its place, and its panel gives its values at 0.25 s, 0 + 1 = 1 on the face and j + 2 at its corners.
  await pressWorld(0, [1, 0.5, 0]);
  const faceChosen = (await until(`${VIEWER}.state.selected === "spatial-face:surface-a:body-0-surface:e0:0"`, 10000)) && (await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel h2")?.textContent || "") === "Face 1"`, 10000));
  const faceWords = await panelWords();
  check("a press on a face of the body picks it, and its panel gives its epoch, its place and the values on it and at its corners", faceChosen && faceWords.facts["Its epoch"] === "e0, face 1 of 6" && faceWords.facts["A value on each face"] === "1 · simulated" && faceWords.facts["A value at each vertex, at its corners"] === "vertex 1: 2 · vertex 2: 3 · vertex 3: 4 · simulated", `${await evaluate(`${VIEWER}.state.selected`)} ${JSON.stringify(faceWords)}`);
  await picture("spatial-face-picked");
  await evaluate(`${VIEWER}.select(null)`);
  // On a phone's window in the dark theme: the divided sheet.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await openAt("sheet", 0.75);
  sheet = await drawnSurface();
  check("on a phone's window in the dark theme, the divided sheet is drawn", sheet.visible && sheet.faces === 8, JSON.stringify(sheet));
  await picture("spatial-sheet-narrow-dark");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

  // ---- the forms (shape_forms@1, camera_presets@1), by hand from the fixture's own numbers: an ellipsoid of radii
  // (6, 4, 3) about the world's origin, seen through, with a box of sides (2, 2, 2) at (-2, 0, 0) inside it, a collar, a
  // tip, and a ring and a helix on a wheel's frame that turns by 2 pi t about +z of a mount at (0, 0, 4); two presets.
  await open(`${base}?lens=experiments&still=1`);
  await until(`${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open").length === ${LISTED.length}`, 30000);
  await press('.landing-local-open[data-package="forms"]');
  const formsOpened = await until(`${VIEWER}.state.package?.id === "forms" && ${LENS}.id === "spatial" && ${LENS}.built && !${LENS}.failed`, 60000);
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  // The filament's place, its helix's middle, at 1/4 s: (2, 0, 2) of the wheel's frame a quarter turn on, (0, 2, 6).
  const formsDrawn = await evaluate(`(() => { const scene = ${LENS}.arms[0].scene; return { forms: [...scene.forms.keys()].sort(), sweeps: scene.sweeps.length }; })()`);
  found = await placeOf("filament-shape");
  // (The body's glass is two meshes, its far sides and its near sides, named by the quarter octave its size in the picture is in.)
  const glassOf = (keys) => keys.map((key) => key.replace(/:(back|front):-?\d+$/, ":$1"));
  check("the forms open from the landing's list: each of the six drawn in its own form, the body seen through as glass, the helix where its turning frame puts it", formsOpened && same(glassOf(formsDrawn.forms), ["box:illustrated", "cone:illustrated", "drum:illustrated", "helix/right/2/8/0.25:illustrated", "ring/0.125:illustrated", "sphere:illustrated:back", "sphere:illustrated:front"]) && formsDrawn.sweeps === 0 && close(found, [0, 2, 6]), `${JSON.stringify(formsDrawn)} ${JSON.stringify(found)}`);
  await picture("spatial-forms");
  // Where the words that the numbers are invented stand on the screen: the middle of their box, in pixels.
  const noteBox = () => evaluate(`(() => { const box = ${VIEWER}.shadowRoot.querySelector(".label-example")?.getBoundingClientRect(); return box && box.width > 0 ? [box.left + box.width / 2, box.top + box.height / 2] : null; })()`);
  const noteOpening = await noteBox();
  // In the opening view they stand over the point they were always given, 1.15 of the arm's reach (3.2) above its middle.
  const noteAnchor = await evaluate(`(() => { const stage = ${VIEWER}.stage, at = new (stage.camera.position.constructor)(0, 3.2 * 1.15, 0); stage.project(at, at); return [at.x, at.y]; })()`);
  // The see-through body from two directions, the box inside it in sight: from its side, as the preset "The body from the
  // side" looks at it (from (0, -24, 8), +z up), and from below it.
  await evaluate(`${LENS}.setPreset("forms-a/overview")`);
  await until(`!${LENS}.flight`, 10000);
  await atRest();
  await picture("spatial-see-through-side");
  // A real press through the body onto the core inside it takes the core; a press on the body where nothing is inside it
  // (at (3, 0, 0), half way from its middle to its end along x) takes the body.
  await pressWorld(0, [-2, 0, 0]);
  const coreTaken = await until(`${VIEWER}.state.selected === "spatial:forms-a:core-0"`, 10000);
  await evaluate(`${VIEWER}.select(null)`);
  await pressWorld(0, [3, 0, 0]);
  const bodyTaken = await until(`${VIEWER}.state.selected === "spatial:forms-a:body-0"`, 10000);
  check("a real press through the see-through body takes the core inside it, and the body where nothing is inside it", coreTaken && bodyTaken, await evaluate(`${VIEWER}.state.selected`));
  await evaluate(`${VIEWER}.select(null)`);
  await evaluate(`(() => { const lens = ${LENS}; lens.setPreset(null); lens.stage.rig.setView({ target: new (lens.stage.camera.position.constructor)(0, 0, 0), distance: 8.5, azimuth: 2.6, polar: 2.3 }); lens.stage.invalidate(); })()`);
  await atRest();
  await picture("spatial-see-through-below");
  await evaluate(`${LENS}.fit()`);
  await atRest();
  // The ring and the helix turning, each in a frame whose stretch of the run the check states (`framed`): at true speed
  // a frame of 1/60 s covers a 60th of a turn of the wheel, and both are drawn sharp; at eight times true speed 8/60 of a
  // turn, past an eighth, and the helix is drawn as what it sweeps out, solid, and the ring, the same all the way round
  // the turn's axis, as it is. (Played for real, the run lasts an eighth of a second of watching at eight times, too
  // short to look at, and at true speed a frame long enough on a loaded machine would pass the limit.)
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  const turning = () => evaluate(`(() => { const scene = ${LENS}.arms[0].scene, form = scene.forms.get("helix/right/2/8/0.25:illustrated"), ring = scene.forms.get("ring/0.125:illustrated"), m = new (${VIEWER}.stage.camera.matrix.constructor)(), n = m.clone(); form.mesh.getMatrixAt(0, m); ring.mesh.getMatrixAt(0, n); return { bodies: scene.bodies.map((body) => body.shape.representation_id), swept: scene.bodies[0]?.mesh.visible ?? false, solid: scene.bodies[0] ? scene.bodies[0].mesh.material === scene.bodies[0].solid : false, helix: Math.abs(m.determinant()) > 0, ring: Math.abs(n.determinant()) > 0 }; })()`);
  await framed(1);
  await settled();
  const sharp = await turning();
  await picture("spatial-forms-turning-sharp");
  await framed(8);
  await settled();
  const swept = await turning();
  await picture("spatial-forms-turning-swept");
  check("turned slowly the ring and the helix are drawn sharp; turned fast the helix is drawn as what it sweeps out, solid, and the ring, the same all round, as it is", same(sharp.bodies, ["filament-shape"]) && !sharp.swept && sharp.helix && sharp.ring && swept.swept && swept.solid && !swept.helix && swept.ring, `${JSON.stringify(sharp)} ${JSON.stringify(swept)}`);
  // A pause is no motion: shown again paused, both are sharp.
  await evaluate(`${LENS}.show(true)`);
  await atRest();
  // A preset chosen on the card: "Riding with the wheel", in the wheel's frame. At 1/4 s the camera stands at (0, 6, 7)
  // looking at (0, 0, 6), +z up; at 1/2 s at (-6, 0, 7), looking at the same. Read back from the picture into the world.
  const cameraNow = () => evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], c = lens.stage.camera, t = lens.stage.rig.target, w = (v) => [(v.x - arm.offset) / lens.scale + arm.centre[0], v.y / lens.scale + arm.centre[1], v.z / lens.scale + arm.centre[2]]; return { position: w(c.position), target: w(t), up: c.up.toArray(), preset: lens.preset?.id ?? null, left: lens.presetLeft, words: ${VIEWER}.shadowRoot.querySelector(".sp-preset-words")?.textContent || "", chosen: ${VIEWER}.shadowRoot.querySelector('select[aria-label="Look from"]')?.selectedOptions[0]?.textContent || "" }; })()`);
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  const presetOptions = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Look from"] option')].map((option) => option.textContent)`);
  await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Look from"]'); select.value = "forms-a/riding"; select.dispatchEvent(new Event("change")); })()`);
  await until(`${LENS}.preset?.id === "forms-a/riding" && !${LENS}.flight`, 10000);
  await atRest();
  const riding1 = await cameraNow();
  await picture("spatial-preset-riding-0.25");
  const noteRiding = await noteBox();
  check("from a preset the words that the numbers are invented stand at the picture's top, where they stand in the opening view, over the point they were given", Array.isArray(noteOpening) && Array.isArray(noteRiding) && Math.abs(noteOpening[0] - noteAnchor[0]) < 2 && noteOpening[1] < noteAnchor[1] && Math.abs(noteRiding[0] - noteOpening[0]) < 2 && Math.abs(noteRiding[1] - noteOpening[1]) < 2, JSON.stringify({ noteAnchor, noteOpening, noteRiding }));
  await evaluate(`${LENS}.seek(0.5)`);
  await atRest();
  const riding2 = await cameraNow();
  await picture("spatial-preset-riding-0.5");
  const standsAt = (found, position, target) => close(found.position, position) && close(found.target, target) && close(found.up, [0, 0, 1]);
  check("the card offers the presets by their labels beside the opening view; one in the turning frame stands where the frame puts it, at two times", same(presetOptions, ["The opening view", "The body from the side", "Riding with the wheel"]) && standsAt(riding1, [0, 6, 7], [0, 0, 6]) && standsAt(riding2, [-6, 0, 7], [0, 0, 6]) && riding1.words.startsWith("It goes with the frame “wheel-frame”"), JSON.stringify({ presetOptions, riding1, riding2 }));
  // A real drag on the picture leaves the preset: the card says so, and the camera's up is the page's again.
  const { left: canvasLeft, top: canvasTop } = await evaluate(`(() => { const box = ${VIEWER}.stage.canvas.getBoundingClientRect(); return { left: box.left + box.width * 0.62, top: box.top + box.height * 0.5 }; })()`);
  await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: canvasLeft, y: canvasTop, button: "none", buttons: 0 });
  await page("Input.dispatchMouseEvent", { type: "mousePressed", x: canvasLeft, y: canvasTop, button: "left", buttons: 1, clickCount: 1 });
  for (let k = 1; k <= 8; k += 1) await page("Input.dispatchMouseEvent", { type: "mouseMoved", x: canvasLeft + 12 * k, y: canvasTop + 3 * k, button: "left", buttons: 1 });
  await page("Input.dispatchMouseEvent", { type: "mouseReleased", x: canvasLeft + 96, y: canvasTop + 24, button: "left", buttons: 0, clickCount: 1 });
  await until(`${LENS}.preset === null && !${LENS}.upEase`, 10000);
  await atRest();
  const leftView = await cameraNow();
  check("a drag leaves the preset: the control says it was left, and the camera's up is the page's again", leftView.preset === null && leftView.left === "Riding with the wheel" && leftView.chosen === "Where you moved the camera" && leftView.words.startsWith("You moved the camera, so it no longer looks from “Riding with the wheel”") && close(leftView.up, [0, 1, 0]), JSON.stringify(leftView));
  await picture("spatial-preset-left");
  await evaluate(`${LENS}.fit()`);
  // The helix's panel says plainly that its shape is an illustration and what of it the run records.
  await evaluate(`${VIEWER}.select("spatial:forms-a:filament-0")`);
  await atRest();
  const helixWords = await panelWords();
  check("the helix's panel says its shape is an illustration, never a recorded curve, and that only its frame's angle is recorded, naming the track", helixWords.facts["A helix: an illustration"]?.startsWith("A helix, drawn as an illustration, never a recorded curve: the run records nothing of its form. Of it the run records only the angle of the frame “wheel-frame”, the track “The wheel's angle”."), JSON.stringify(helixWords));
  await picture("spatial-helix-panel");
  await evaluate(`${VIEWER}.select(null)`);
  // On a phone's window in the dark theme: the forms in their opening view.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await openAt("forms", 0.25);
  const narrowForms = await evaluate(`(() => { const lens = ${LENS}; return { width: lens.stage.width, built: lens.built, failed: lens.failed, glass: [...lens.arms[0].scene.forms.keys()].filter((key) => key.includes(":back:") || key.includes(":front:")).length }; })()`);
  check("on a phone's window in the dark theme, the forms are drawn, the body as glass", narrowForms.width === 390 && narrowForms.built && !narrowForms.failed && narrowForms.glass === 2, JSON.stringify(narrowForms));
  await picture("spatial-forms-narrow-dark");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

  // ---- a flat sheet drawn as a slab (the check's own package, the fixture tool's dividing sheet saying that it is flat):
  // seven hexagons at z = 0 of area 12, so the slab is sqrt(12) / 8 deep, the same in both epochs.
  await openAt("flat-sheet", 0.25);
  const slabNow = async () => evaluate(`(() => { const drawing = ${LENS}.arms[0].scene.surfaces[0]; return { slab: drawing.slab, depth: drawing.depth, epoch: drawing.current?.epoch, walls: drawing.current ? drawing.current.walls.index.count / 6 : null }; })()`);
  const slabOpened = await slabNow();
  await picture("spatial-slab");
  // Tilted, the camera's place stated: from the side and a little below, so that its rim's walls and its bottom show.
  await evaluate(`(() => { const lens = ${LENS}; lens.stage.rig.setView({ target: new (lens.stage.camera.position.constructor)(0, 0, 0), distance: 9, azimuth: 0.7, polar: 1.75 }); lens.stage.invalidate(); })()`);
  await settled();
  await picture("spatial-slab-tilted");
  await evaluate(`${LENS}.seek(0.75)`);
  await atRest();
  const slabDivided = await slabNow();
  check("a flat sheet is drawn as a slab sqrt(12) / 8 deep, its rim walled, the same depth after its cell divides", slabOpened.slab && Math.abs(slabOpened.depth - Math.sqrt(12) / 8) < 1e-12 && slabOpened.walls === 18 && slabDivided.epoch === "e1" && slabDivided.depth === slabOpened.depth && slabDivided.walls === 18, JSON.stringify({ slabOpened, slabDivided }));
  await picture("spatial-slab-divided");

  // ---- junctions and members (junctions@1, quantity_members@1), by hand from the fixture's own numbers: the flat sheet of
  // four square cells of side 2 at z = 0.5 (junctions-a), a slab an eighth of their size, 0.25 nm, deep; seven junctions,
  // four drawn on the edges their cells share, j-0-3 by its segment from (1, 1, 0.5) to (3, 3, 0.5), j-bath and j-node
  // not drawn; the cells' amounts of m0, m1 ("Second", k + t in cell-k) and m2 ("Third", 10 + k); the flow through each
  // junction, directed from_to, 0.5 through each across an edge, 0.25 through j-0-3, 2 then -2 through j-node; and
  // beside the sheet the flat body (members-b), on whose face f m0 is f + 4t.
  await open(`${base}?lens=experiments&still=1`);
  await until(`${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open").length === ${LISTED.length}`, 30000);
  await press('.landing-local-open[data-package="junctions"]');
  const joinsOpened = await until(`${VIEWER}.state.package?.id === "junctions" && ${LENS}.id === "spatial" && ${LENS}.built && !${LENS}.failed`, 60000);
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  const joinsNow = await evaluate(`(() => { const lens = ${LENS}, drawing = lens.arms[0].scene.surfaces[0], edges = drawing.edgesNow; return { slab: drawing.slab, depth: drawing.depth, banded: edges ? [...new Set(Array.from(edges.joinOf, (k) => edges.joins[k].id))] : [], joins: drawing.joins.map((junction) => junction.id), segment: Boolean(lens.arms[0].scene.placeOf("j-0-3-seam")), body: lens.arms[1].scene.surfaces[0].slab, legend: ${VIEWER}.shadowRoot.querySelector("cells-legend")?.textContent || "" }; })()`);
  const fourOnEdges = ["j-0-1", "j-0-2", "j-1-3", "j-2-3"].every((id) => joinsNow.banded.includes(id)) && !["j-0-3", "j-bath", "j-node"].some((id) => joinsNow.joins.includes(id));
  check("the junctions open from the landing's list: the sheet a slab 0.25 nm deep, its four junctions on their cells' edges, one by its segment, and the flat body a skin", joinsOpened && joinsNow.slab && joinsNow.depth === 0.25 && fourOnEdges && joinsNow.segment && joinsNow.body === false && joinsNow.legend.includes("A flat sheet is drawn as a slab whose thickness is the picture's own."), JSON.stringify({ ...joinsNow, legend: joinsNow.legend.slice(0, 80) }));
  // The legend's notes, each a line of its own (src/ui/legend.js): of these two runs, by hand, eight are said, in the
  // order of the legend's table (src/lenses/spatial_legend.js): the numbers invented, the segment drawn for context, the
  // runs side by side, a surface's faces; then the seams, the slab, the junctions and the light, which stand behind the
  // one disclosure, closed.
  const noteLines = () => evaluate(`(() => { const note = ${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note"), lines = note?.querySelector(":scope > .legend-note-lines"), more = lines?.querySelector(":scope > details.legend-note-more"); return { shown: lines ? [...lines.querySelectorAll(":scope > .legend-note-line")].map((line) => line.textContent) : null, summary: more?.querySelector(":scope > summary")?.textContent ?? null, open: more?.open ?? null, hidden: more ? [...more.querySelectorAll(".legend-note-line")].map((line) => line.textContent) : [], disclosures: note?.querySelectorAll("details").length ?? 0 }; })()`);
  const notesNow = await noteLines();
  check("the legend's notes stand each on a line of its own: the first four of eight, the invented numbers first, and the other four behind one closed disclosure", same(notesNow.shown, ["Invented numbers · no run of Cells' engine.", "An illustration is drawn for context: the run records its motion and quantities, not its form.", "The runs are side by side at equal time from each run's start.", "A surface's faces are flat between recorded vertices, cut into triangles for drawing only, and drawn on both sides."]) && notesNow.summary === "4 more notes" && notesNow.open === false && same(notesNow.hidden, ["The seams between a sheet's faces are the picture's own lines.", "A flat sheet is drawn as a slab whose thickness is the picture's own.", "A junction is drawn as a band on the edge its two cells share, or as the line the run states; one with an end that has no shape is listed, not drawn.", "Light and shadow are the picture's own."]) && notesNow.disclosures === 1, JSON.stringify(notesNow));
  await picture("spatial-junctions");
  // A real press on j-0-1's band, on the edge from (2, 0) to (2, 2), where it stands proud of the top (2/28 nm): it is
  // chosen, and its panel names its two ends and what a positive flow through it means.
  await pressWorld(0, [2, 0.6, 0.5 + 1 / 28]);
  const joinChosen = (await until(`${VIEWER}.state.selected === "spatial:junctions-a:j-0-1"`, 10000)) && (await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel h2")?.textContent || "") === "Junction from cell-0 to cell-1"`, 10000));
  const joinWords = await panelWords();
  check("a real press on a junction's band chooses it, and its panel names its two ends, what a positive flow means and its value", joinChosen && joinWords.facts["Its first end"] === "Cell 0" && joinWords.facts["Its second end"] === "Cell 1" && joinWords.facts["The flow through each junction, counted positive"] === "From Cell 0 to Cell 1" && joinWords.facts["The flow through each junction"] === "0.5 amol/s · simulated", `${await evaluate(`${VIEWER}.state.selected`)} ${JSON.stringify(joinWords)}`);
  await picture("spatial-junction-panel");
  await evaluate(`${VIEWER}.select(null)`);
  await atRest();
  // A real press on the disclosure opens it: the other four notes, each a line of its own.
  await press("cells-legend .legend-note-more > summary");
  const notesOpened = await until(`${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note-more")?.open === true`, 10000);
  await settled();
  await picture("spatial-legend-notes");
  // Colour by a member, chosen by its label: m1 runs from 0 to 4, and at 0.25 s cell-1's 1.25 stands at 0.3125 of it, a
  // quarter of the way from the page's ramp's second step to its third; then m2, from 10 to 13, cell-1's 11 a third of the
  // way between the same two. The legend names the member.
  const seq = [await evaluate(`getComputedStyle(${VIEWER}).getPropertyValue("--seq-1").trim()`), await evaluate(`getComputedStyle(${VIEWER}).getPropertyValue("--seq-2").trim()`)];
  const mix = (a, b, f) => sRGB(...[0, 1, 2].map((n) => (parseInt(a.slice(1 + 2 * n, 3 + 2 * n), 16) * (1 - f) + parseInt(b.slice(1 + 2 * n, 3 + 2 * n), 16) * f) / 255));
  const memberBy = async (id) => {
    await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Colour by the member"]'); select.value = ${JSON.stringify(id)}; select.dispatchEvent(new Event("change")); })()`);
    await until(`!${LENS}.reading && ${LENS}.colouring?.member?.member_id === ${JSON.stringify(id)}`, 20000);
    await atRest();
  };
  await colourBy("cell-amount");
  const memberOptions = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Colour by the member"] option')].map((option) => option.textContent)`);
  await memberBy("m1");
  const byM1 = { corners: await faceLook(0, 1), legend: await scaleWords() };
  await picture("spatial-colour-member-second");
  await memberBy("m2");
  const byM2 = { corners: await faceLook(0, 1), legend: await scaleWords() };
  await picture("spatial-colour-member-third");
  check("colour by a quantity's member, chosen by its label: each cell by that member's value on its own range, and the legend names it; then by another", same(memberOptions, ["First", "Second", "Third"]) && alike(byM1.corners, await mix(seq[0], seq[1], 0.25)) && same(byM1.legend.ticks, ["0", "4"]) && byM1.legend.title.startsWith("Amounts in each cell: Second") && alike(byM2.corners, await mix(seq[0], seq[1], 1 / 3)) && same(byM2.legend.ticks, ["10", "13"]) && byM2.legend.title.startsWith("Amounts in each cell: Third"), JSON.stringify({ memberOptions, m1: { corner: byM1.corners[0], legend: byM1.legend.title }, m2: { corner: byM2.corners[0], legend: byM2.legend.title } }));
  // On the flat body's faces the same: at 0.375 s face 3's m0 is 3 + 1.5 = 4.5, the middle of its range from 0 to 9.
  await evaluate(`${LENS}.seek(0.375)`);
  await atRest();
  await colourBy("face-amount");
  await memberBy("m0");
  check("on the flat body's faces, colour by a member colours each face by its value", alike(await faceLook(1, 3), await linear(await evaluate(`getComputedStyle(${VIEWER}).getPropertyValue("--seq-2").trim()`))), JSON.stringify((await faceLook(1, 3))[0]));
  // The panel of that face, the fourth, names the quantity's members by their labels, the one chosen first: m0 ("First")
  // 4.5 and m1 ("Second") 10 + 3 - 1.5 = 11.5. Chosen to colour by Second while the panel is open, the panel says it first.
  await evaluate(`${VIEWER}.select("spatial-face:members-b:body-0-surface:e0:3")`);
  await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel h2")?.textContent || "") === "Face 4"`, 10000);
  const facePanel = (await panelWords()).facts["Two amounts on each face"];
  await memberBy("m1");
  await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel")?.textContent || "").includes("Second: 11.5 amol · First")`, 5000);
  const facePanelThen = (await panelWords()).facts["Two amounts on each face"];
  check("a face's panel names a quantity's members by their labels, the one chosen first, and follows the member chosen while it is open", facePanel === "First: 4.5 amol · Second: 11.5 amol · simulated" && facePanelThen === "Second: 11.5 amol · First: 4.5 amol · simulated", JSON.stringify({ facePanel, facePanelThen }));
  await picture("spatial-face-members");
  await evaluate(`${VIEWER}.select(null)`);
  await evaluate(`${LENS}.seek(0.25)`);
  await atRest();
  // Colour by the flow, directed: on a scale centred on zero, from -2 to 2. At 0.25 s j-0-1's 0.5 stands at 0.625, three
  // quarters of the way from the diverging middle, #cdd2d8, to #8cb8ef; each band carries an arrow that its value does not
  // change, j-0-1's towards cell-1 (+x); the cells are faint glass.
  await colourBy("junction-flow");
  const flowNow = await evaluate(`(() => { const lens = ${LENS}, drawing = lens.arms[0].scene.surfaces[0], edges = drawing.edgesNow, m = edges.arrows.instanceMatrix.array, j = [...edges.joinOf.keys()].find((n) => edges.joins[edges.joinOf[n]].id === "j-0-1"); return { band: Array.from(edges.bands.instanceColor.array.slice(j * 3, j * 3 + 3)), arrows: edges.arrows.count === edges.count, way: [m[j * 16 + 4], m[j * 16 + 5], m[j * 16 + 6]], cells: drawing.mesh.material.userData.finish }; })()`);
  legendWords = await scaleWords();
  check("coloured by the flow, each junction takes its value's colour on a scale centred on zero, with an arrow the value does not change, the cells as glass", alike([{ colour: flowNow.band, blank: 0 }], await sRGB((205 - 0.75 * 65) / 255, (210 - 0.75 * 26) / 255, (216 + 0.75 * 23) / 255)) && flowNow.arrows && flowNow.way[0] > 0 && Math.abs(flowNow.way[1]) < 1e-6 && flowNow.cells === "faded" && same(legendWords.ticks, ["-2", "0", "2"]) && legendWords.text.includes("Arrow: the way it counts positive"), JSON.stringify({ flowNow, ticks: legendWords.ticks }));
  // While colour carries the flow, three notes are said, each a line, with no disclosure: the numbers invented, the
  // segment a coloured illustration, and the arrows.
  const colouredNotes = await noteLines();
  check("coloured by the flow, the legend says three notes, each a line of its own, with no disclosure", same(colouredNotes.shown, ["Invented numbers · no run of Cells' engine.", "A coloured illustration: its colour is the recorded quantity, its form an illustration.", "Each junction's arrow points the way its quantity counts positive; it does not change with the value."]) && colouredNotes.disclosures === 0, JSON.stringify(colouredNotes));
  await picture("spatial-junctions-flow");
  // The same, tilted (the camera's place stated), and close on the segment, its arrow along it towards (3, 3).
  await evaluate(`(() => { const lens = ${LENS}, a = lens.arms[0]; lens.stage.rig.setView({ target: new (lens.stage.camera.position.constructor)(a.offset, 0, 0), distance: 6, azimuth: 0.5, polar: 0.75 }); lens.stage.invalidate(); })()`);
  await settled();
  await picture("spatial-junctions-flow-tilted");
  await evaluate(`(() => { const lens = ${LENS}, a = lens.arms[0], at = a.scene.placeOf("j-0-3-seam").clone().add(a.scene.group.position); lens.stage.rig.setView({ target: at, distance: 2.6, azimuth: 0.35, polar: 0.9 }); lens.stage.invalidate(); })()`);
  await settled();
  await picture("spatial-segment");
  await evaluate(`${LENS}.fit()`);
  await colourBy("");
  // The legend drawn again with its eight notes keeps the disclosure the press opened.
  const notesKept = await noteLines();
  check("a real press opens the legend's disclosure of notes, and it stays open as the legend is drawn again", notesOpened && notesKept.open === true && notesKept.shown?.length === 4 && notesKept.hidden.length === 4 && notesKept.disclosures === 1, JSON.stringify({ notesOpened, notesKept }));
  // The sheet's totals on the card, under its own name: 10 and 0 at every sample; the arm beside it does not record them.
  const groupRow = await evaluate(`(() => { const row = ${VIEWER}.shadowRoot.querySelector(".sp-values .sp-group"); row?.scrollIntoView({ block: "center" }); return row?.textContent ?? ""; })()`);
  shown = await values();
  check("the sheet's totals are on the card under its own name", groupRow === "A sheet of cells" && same(shown["The total of m0"], ["10 amol", "Not recorded"]) && same(shown["What does not close"], ["0 amol", "Not recorded"]), JSON.stringify({ groupRow, shown }));
  await picture("spatial-totals-card");
  // The bath, which no shape draws, chosen from the list of parts: its panel says its level is held by the run's setup.
  await evaluate(`${VIEWER}.select("spatial:junctions-a:bath-0")`);
  await until(`(${VIEWER}.shadowRoot.querySelector("cells-panel h2")?.textContent || "") === "A bath"`, 10000);
  const bathWords = await panelWords();
  check("the bath, which no shape draws, is chosen from the list of parts, and its panel says what its level is and that the run's setup holds it", bathWords.facts["Drawn as"] === "Not drawn: the run gives it no shape" && bathWords.facts["The bath's level"] === "4 amol · prescribed" && bathWords.facts["Where its values come from"] === "The level of m0 the bath is held at: prescribed, the run's setup holds it at this value.", JSON.stringify(bathWords));
  await picture("spatial-bath-panel");
  await evaluate(`${VIEWER}.select(null)`);

  // ---- the chart of one member (the check's own package members-one, by hand): one body with an amount of each of eight
  // members, member k (labelled "Member k + 1") k + 4t amol, saved every 1/4 s from 0 to 1 s and linear between. The card
  // charts it one member at a time, chosen by its label: Member 3 from 2 to 6 amol, its saved samples joined, at
  // x = 4 + 212 t and y = 60 - 14 (v - 2) of the chart's 220 by 64.
  await openAt("members-one", 0.5);
  await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Chart the member"]'); select.value = "m2"; select.dispatchEvent(new Event("change")); })()`);
  await until(`(${VIEWER}.shadowRoot.querySelector(".sp-chart figcaption")?.textContent || "").startsWith("Eight amounts: Member 3 ·")`, 20000);
  const charted = await evaluate(`(() => { const chart = ${VIEWER}.shadowRoot.querySelector(".sp-chart"); return { caption: chart?.querySelector("figcaption")?.textContent ?? null, lines: [...(chart?.querySelectorAll("path.sp-line") ?? [])].map((line) => line.getAttribute("d")), options: [...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Chart the member"] option')].map((option) => option.textContent) }; })()`);
  check("the card charts one member of a quantity, chosen by its label: that member's own samples, on its own range", charted.caption === "Eight amounts: Member 3 · 2 to 6 amol" && same(charted.lines, ["M4.00 60.00L57.00 46.00L110.00 32.00L163.00 18.00L216.00 4.00"]) && charted.options.length === 8 && charted.options[2] === "Member 3", JSON.stringify(charted));
  await picture("spatial-member-chart");
  // On a phone's window in the dark theme: the junctions coloured by the flow.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await openAt("junctions", 0.25);
  await colourBy("junction-flow");
  const narrowJoins = await evaluate(`(() => { const lens = ${LENS}, drawing = lens.arms[0].scene.surfaces[0]; return { width: lens.stage.width, slab: drawing.slab, bands: drawing.edgesNow?.count ?? 0, arrows: drawing.edgesNow?.arrows?.count ?? 0, dark: Boolean(lens.stage.palette?.dark) }; })()`);
  check("on a phone's window in the dark theme, the slab and its junctions are drawn, coloured by the flow, with their arrows", narrowJoins.width === 390 && narrowJoins.slab && narrowJoins.bands >= 4 && narrowJoins.arrows === narrowJoins.bands && narrowJoins.dark, JSON.stringify(narrowJoins));
  await picture("spatial-junctions-narrow-dark");
  // There, with no part chosen, a member chosen on the card (the cells' amounts, then Second) leaves the card open.
  await opened();
  await colourBy("cell-amount");
  await memberBy("m1");
  const cardKept = await evaluate(`${VIEWER}.shadowRoot.querySelector(".view-toggle")?.getAttribute("aria-expanded")`);
  check("on a phone's window, a member chosen on the card with no part chosen leaves the card open", cardKept === "true", String(cardKept));
  await page("Emulation.setEmulatedMedia", { features: [] });
  await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

  const errors = pageLog.filter((line) => /error|rejection|blocked/i.test(line));
  check("no script error and nothing blocked", errors.length === 0, errors.slice(0, 3).join(" | "));
  check("nothing was fetched from outside the page's own server", outside.length === 0, outside.slice(0, 3).join(" "));
} catch (error) {
  check("the check ran to its end", false, String(error?.stack || error).slice(0, 600));
  await picture("spatial-failed").catch(() => {});
} finally {
  browser.close();
  for (const server of [withPackages, without, packagesOnly, neither]) server.close();
  rmSync(scratch, { recursive: true, force: true });
  await release();
}
const failed = results.filter((ok) => !ok).length;
console.log(`${results.length - failed} of ${results.length} checks passed`);
process.exit(failed ? 1 : 0);
