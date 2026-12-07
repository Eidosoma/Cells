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
//   - the charts' workbench (src/lenses/spatial_workbench.js), on a package of this check's own with long series, five
//     parts and their states (tools/make_chart_fixture.py): a package opened with no chart asked for shows the card's
//     one chart as before; a press opens the bench; several charts stand under one cursor, the playhead, also while the
//     run plays; both runs are in every chart; a press on a chart goes to its time and a drag shows that stretch alone;
//     the address carries the charts and opens the same bench again; a step goes to a change of state, just before it
//     and at it; a chart saved is, byte for byte, the file the command line writes (tools/chart_replay.mjs), and a
//     page shown inside another page says that a download may be refused there; the charts are drawn in the theme's
//     own inks in both themes; on a phone's width, and on a wide window, the bench never reaches the timeline; the
//     keyboard reaches it. After each of those rows a fault is planted that the row must catch: its line begins
//     "planted", and passes where the row's own reading then fails;
//   - no script error, and nothing fetched from outside the page's own server.
//
// Every wait is on the page's own state. Chrome is what CHROME names, in a place taken through tools/lib/browser_lock.mjs.

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chartSheet, openRuns } from "./chart_replay.mjs";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { contrast } from "./lib/colour_vision.mjs";
import { VIEWER, pageWaits, sleep } from "./lib/page_waits.mjs";
import { createServer } from "./serve.mjs";
import { MARKER_PIXELS, MARK_FLOOR, markPixels } from "../src/lenses/spatial_scene.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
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
const PACKED = ["body-with-part", "curve", "driven-shaft", "gaps", "heading", "interval", "lives", "many-turns", "two-clocks"];
if (python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...PACKED).status !== 0) throw new Error("the fixtures could not be written");
for (const name of PACKED) if (python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status !== 0) throw new Error(`${name} could not be packed`);
// A package of this check's own, as tests/spatial_view.test.mjs writes it (the same lines), with the fixture tool's own
// functions: the tool's two-run packages have their events at one time in both runs, and lining two runs up at an event
// needs two. Two runs of one body whose value is nought until a switch and then rises by 8 a second, sampled every
// 1/8 s from 0 to 1 s; the switch, an exact event, at 0.25 s in one run and at 0.5 s in the other.
const LINED_UP = `
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import make_replay_fixtures as F
folder, runs, dt = Path(sys.argv[2]) / "lined-up", [], 1.0 / 8.0
for run_id, at in (("early", 0.25), ("late", 0.5)):
    times = [n * dt for n in range(9)]
    arrays = F.Arrays(run_id)
    arrays.add("value-time", "float64", ["sample"], [9], times, times=times)
    arrays.add("value-values", "float64", ["sample", "entity"], [9, 1], [8.0 * max(0.0, t - at) for t in times], index_maps={"entity": ["body-0"]}, times=times)
    view = F.view_of(run_id, 0.0, 1.0, capabilities=["raw_binary@1", "entity_quantity@1", "events@1"], detail=F.invented("The value is nought until the switch, then rises by 8 a second."),
        entities=[{"id": "body-0", "label": "Body", "type": "example.body", "instance_kind": "individual", "lifetime": F.ALWAYS}],
        shapes=[{"representation_id": "body-shape", "entity_id": "body-0", "frame_id": "world", "kind": "sphere", "radius": 2.0, "origin": F.DRAWN}],
        streams=[{"stream_id": "values", "label": "Every 1/8 s", "segments": [{"segment_id": "s0", "support": {"start_s": 0.0, "end_s": 1.0, "end_inclusive": True}, "time": "value-time"}]}],
        tracks=[F.quantity_track("body-value", "values", "A value", "An invented value that rises from the switch", "1", "state", [{"segment_id": "s0", "arrays": {"value": "value-values"}, "interpolation": {"value": "linear", "max_gap_s": dt, "basis": "Invented: a constant rate between samples"}}], entity="body-0")],
        events=[{"event_id": "switched", "kind": "example.switched", "label": "The switch", "timing": {"kind": "exact", "time_s": at, "sequence": 0}, "entity_ids": ["body-0"], "origin": F.SET}])
    F.write_run(folder, run_id, view, arrays)
    runs.append(F.run_entry(run_id, run_id, f"Switched at {at:g} s", {"switch_s": at}))
F.write_json(folder / F.C.MANIFEST_FILE, F.manifest({"id": "fixture-lined-up", "title": "Two switches (a test's own package)", "question": "Do two runs line up at their switch?", "description": "An invented value rises from a switch, at two times. Nothing here is a result."}, [{"id": "subject-0", "label": "An invented body"}], runs, ["raw_binary@1", "entity_quantity@1", "events@1"]))
`;
if (python("-c", LINED_UP, path.join(ROOT, "tools"), fixtures).status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "lined-up"), path.join(packages, "lined-up")).status !== 0) throw new Error("the check's own package could not be written");
// The engine's real run of Milestone 0, packed here from the source package committed beside the tests: no invented
// numbers, and nothing of it read from out/ but what this check packs there.
const ROTOR = "m0-free-rotor";
if (python(path.join(ROOT, "tools", "pack_replay.py"), path.join(ROOT, "tests", "engine-packages", ROTOR), path.join(packages, ROTOR)).status !== 0) throw new Error("the engine's run could not be packed");
// The charts' own package (tools/make_chart_fixture.py): two runs of a wheel, a level with one sample that leaps, a
// total, five parts with states and a gate that opens, 2,049 fast samples a run. Invented numbers, and it says so.
const BUSY = "busy-parts";
if (python(path.join(ROOT, "tools", "make_chart_fixture.py"), fixtures).status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, BUSY), path.join(packages, BUSY)).status !== 0) throw new Error("the charts' package could not be written");
const LISTED = [...PACKED, "lined-up", ROTOR, BUSY].sort(); // what the server lists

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
const { settled, until, stable } = pageWaits({ evaluate, asked });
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

  // ---- playing and pausing, from 0.5 s: the shaft turns fast until 3 s, two and a half seconds of the run to look in
  await evaluate(`${LENS}.seek(0.5)`);
  await atRest();
  await press("cells-timeline .tl-play");
  check("a press on play plays", await until(`${LENS}.player.playing`, 10000));
  const began = await playhead();
  // Playing at true speed from 0.5 s, the shaft turns at 64 rad/s, about a sixth of a turn in a drawn frame of
  // 1/60 s: past an eighth, so the shaft is drawn as the form its turn sweeps out, solid in its place and in its own
  // finish (an illustration's), and the shaft itself is not drawn (section 13.4). Paused, it is sharp again.
  const sweptNow = () => evaluate(`(() => { const scene = ${LENS}.arms[0].scene, body = scene.bodies[0], form = scene.forms.get("cylinder:illustrated"), k = form.parts.findIndex((item) => item.shape.representation_id === "shaft-shape"), m = new (${VIEWER}.stage.camera.matrix.constructor)(); form.mesh.getMatrixAt(k, m); return { body: body.mesh.visible, solid: body.mesh.material === body.solid, finish: body.mesh.material.userData.finish, shaft: Math.abs(m.determinant()) > 0, time: ${LENS}.player.time }; })()`);
  const solid = await until(`(() => { const body = ${LENS}.arms[0].scene.bodies[0]; return body.mesh.visible && body.mesh.material === body.solid; })()`, 5000);
  let sweep = await sweptNow();
  check("playing fast, the shaft is drawn as the form its turn sweeps out, solid, in the illustration's finish, in its place", solid && sweep.finish === "illustrated" && !sweep.shaft, JSON.stringify(sweep));
  await picture("spatial-swept-shaft");
  // Close, for its finish: the illustration's matte with its fine rings across the turn's axis. Then the opening view again.
  await evaluate(`(() => { const lens = ${LENS}, body = lens.arms[0].scene.bodies[0].mesh; lens.stage.rig.setView({ target: body.getWorldPosition(body.position.clone()), distance: 2.2, azimuth: 0.5, polar: 0.95 }); lens.stage.invalidate(); })()`);
  await settled({ moving: true });
  await picture("spatial-swept-close");
  await evaluate(`${LENS}.fit()`);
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
  check("lined up at the switch, each run is read at its own time and the curves meet; the card and the legend give each run's offset and its basis", atEqualTime && same(shown["A value"], ["3", "3"]) && lined.words.includes("Switched at 0.25 s is read at the playhead's own time (offset 0 s), Switched at 0.5 s 0.25 s later (offset +0.25 s)") && lined.legend.includes("Switched at 0.5 s 0.25 s later (offset +0.25 s)") && lined.now === "Now Switched at 0.25 s at 0.625 s, Switched at 0.5 s at 0.875 s." && lined.start === -0.25 && same(lined.stops, [0.25]), JSON.stringify({ shown, ...lined, legend: lined.legend.slice(0, 60) }));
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
  check("its shapes are still said to be an illustration: drawn in the illustration's finish, keyed so in the legend, and the rotor's panel says the model has no geometry", same(rotorWords.finishes, ["illustrated"]) && rotorWords.legend.includes("Illustration: not a run") && rotorWords.legend.includes("A shape marked as an illustration is drawn for context. The run records its motion and its quantities, not its form.") && rotorPanel.drawn === "capsule (an illustration), marker (an illustration)" && rotorPanel.where.includes("has no geometry") && rotorPanel.how.includes("the model has no geometry") && rotorPanel.text.includes("Its shape is an illustration"), JSON.stringify({ finishes: rotorWords.finishes, ...rotorPanel, text: rotorPanel.text.slice(0, 120) }));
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
  check("on a narrow window a mark is drawn no wider than the shaft it marks, and the legend says so", narrow.width === 390 && narrow.shaft < MARKER_PIXELS && Math.abs(narrow.mark - markPixels(narrow.shaft)) < 0.05 && narrow.mark <= Math.max(narrow.shaft, MARK_FLOOR) + 0.01 && narrow.legend.includes("never wider than the part it marks nor smaller than two pixels"), JSON.stringify({ ...narrow, legend: narrow.legend.slice(0, 80) }));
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

  // ---- the charts' workbench (src/lenses/spatial_workbench.js), on the charts' own package. Each row reads the page
  // and judges what it read against numbers written here by hand. Then a fault is planted in the page, the same
  // reading is taken and judged again, and the row must fail: the line that begins "planted" passes where it does.
  const BENCH = `${LENS}.workbench`;
  // A planted fault says something only of a row that passed: where the row before it failed, its line fails too.
  const planted = (name, caught, detail = "") => check(`planted: ${name}`, results.at(-1) === true && caught, results.at(-1) === true ? detail : "the row before it did not pass, so the fault shows nothing");
  const benchRest = async () => {
    await until(`${LENS}.built && !${LENS}.waiting && !${BENCH}.busy`, 30000);
    await settled({ moving: "auto" });
  };
  const openBusy = async (query = "") => {
    await open(`${base}?lens=experiments&package=${BUSY}&still=1${query}`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await benchRest();
  };
  const CHARTS = "line(wheel-level);line(wheel-angle~turns);strip(part-state);rows(part-load,gate-state);pair(part-load,wheel-total)";
  /** The bench as it stands, read in one go: the playhead, the address, the box, and of each chart its head, its plot, its cursor and its lines. */
  const bench = () =>
    evaluate(`(() => {
      const v = ${VIEWER}, lens = v.current, b = lens.workbench, box = b.box, shown = Boolean(box) && !box.hidden && box.getBoundingClientRect().height > 0;
      const rect = (el) => { const r = el.getBoundingClientRect(); return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height }; };
      const address = new URL(location.href).searchParams;
      return {
        shown, open: b.open, time: lens.player.time, side: lens.player.side, playing: lens.player.playing, width: b.width(), window: b.window, address: address.get("charts"), pack: address.get("package"), text: b.address(),
        said: b.status?.textContent || "", runs: shown ? [...box.querySelectorAll(".sp-bench-run")].map((el) => el.textContent) : [],
        box: shown ? rect(box) : null, timeline: rect(v.shadowRoot.querySelector("cells-timeline")), bar: rect(v.bar), page: [innerWidth, innerHeight],
        inside: shown ? [...box.querySelectorAll("button, select, summary")].filter((el) => el.getClientRects().length).every((el) => { const r = el.getBoundingClientRect(), o = box.getBoundingClientRect(); return r.left >= o.left - 0.5 && r.right <= o.right + 0.5; }) : false,
        charts: shown ? b.drawn.map((d) => ({
          kind: d.built.kind, title: d.pic.querySelector(".ch-chart-title")?.textContent || "", plot: d.built.plot, from: d.built.from, to: d.built.to, pic: rect(d.pic),
          // Where the cursor stands as drawn: the middle of its line, from the picture's left edge, in the chart's own pixels.
          cursor: d.cursor ? (d.cursor.style.display === "none" ? null : (((d.cursor.getBoundingClientRect().left + d.cursor.getBoundingClientRect().right) / 2 - d.pic.getBoundingClientRect().left) * b.env.width) / d.pic.getBoundingClientRect().width) : undefined,
          lines: [...d.pic.querySelectorAll("path.ch-line, path.ch-dots")].map((p) => [p.getAttribute("class"), p.getAttribute("stroke")]), // its lines, and its dots where samples stand unjoined
          keys: [...d.pic.querySelectorAll("rect.ch-arm-key")].map((r) => r.getAttribute("fill")),
          rings: d.markers.map((m) => m.ring.style.display !== "none"),
          ink: d.pic.querySelector(".ch-chart-title")?.getAttribute("fill") || "",
          tabbed: d.figure.tabIndex === 0,
        })) : [],
      };
    })()`);

  // ---- a package opened with no chart asked for: the card's one chart, as before, and the door of the workbench
  await openBusy("&time=1.25");
  await until(`(${VIEWER}.shadowRoot.querySelector(".sp-controls .sp-chart figcaption")?.textContent || "").includes("·")`, 20000);
  let b = await bench();
  const cardChart = await evaluate(`(() => { const root = ${VIEWER}.shadowRoot, chart = root.querySelector(".sp-controls .sp-chart"); return { caption: chart?.querySelector("figcaption")?.textContent || "", lines: chart?.querySelectorAll("path.sp-line").length ?? 0, door: root.querySelector(".sp-bench-open")?.textContent || "" }; })()`);
  // The card charts the run's first quantity, the level: a wave between -1 and 1 with one sample that leaps to 50.
  check("a package opened with no chart asked for shows the card's one chart as before, both runs on it, and no workbench", !b.shown && b.address === null && cardChart.caption === "A level · -1 to 50 pN" && cardChart.lines === 2 && cardChart.door === "Open the charts' workbench", JSON.stringify(cardChart));
  await press(".sp-bench-open");
  await until(`${BENCH}.open && Boolean(${BENCH}.box) && !${BENCH}.busy && ${BENCH}.drawn.length === 1`, 20000);
  await benchRest();
  b = await bench();
  const benchOpened = (r) => r.shown && r.charts.length === 1 && r.charts[0].kind === "line" && r.charts[0].title === "A level · -1 to 50 pN" && r.address === "line(wheel-level)" && r.pack === BUSY;
  check("a press on the card's door opens the workbench with the chart the card charts, and the address names it and its package", benchOpened(b), JSON.stringify({ shown: b.shown, address: b.address, pack: b.pack, charts: b.charts.map((c) => c.title) }));
  await evaluate(`${BENCH}.toggle(false)`);
  await benchRest();
  planted("a workbench that was closed again is not read as open", !benchOpened(await bench()));

  // ---- several charts under one cursor, by the address
  await openBusy(`&time=1.25&charts=${encodeURIComponent(CHARTS)}`);
  await until(`${BENCH}.drawn.length === 5 && !${BENCH}.busy`, 30000);
  await benchRest();
  b = await bench();
  // By hand: a plot starts 56 pixels in and ends 10 short of the chart's width, and shows 0 s to 4 s; 1.25 s is 5/16 of the way across.
  const cursorAt = (r, time) => 56 + (time / 4) * (r.width - 66);
  // The cursor is read where the browser laid it out, which it does to a sixty-fourth of a pixel: a twentieth is allowed.
  const underOne = (r) => r.charts.length === 5 && r.charts.filter((c) => c.cursor !== undefined).length === 4 && r.charts.every((c) => c.cursor === undefined || (c.cursor !== null && Math.abs(c.cursor - cursorAt(r, r.time)) < 0.05)) && same(r.charts[4].rings, [true, true]);
  check("five charts stand under one cursor: on each chart with the time axis it is at the playhead's 1.25 s, 5/16 of the way across, and the chart of one quantity against another marks each run's pair", b.time === 1.25 && underOne(b) && same(b.charts.map((c) => c.kind), ["line", "line", "strip", "rows", "pair"]), JSON.stringify({ time: b.time, width: b.width, cursors: b.charts.map((c) => c.cursor), rings: b.charts[4]?.rings }));
  await evaluate(`${BENCH}.drawn[1].cursor.style.marginLeft = "6.5px"`); // its own margin is -0.5 px: seven pixels to the right
  planted("a cursor seven pixels off the playhead is caught", !underOne(await bench()));
  await evaluate(`${BENCH}.drawn[1].cursor.style.marginLeft = ""`);
  // While the run plays: the cursors are read with the playhead's time in one reading, and judged against that time,
  // so that the row does not depend on how long a frame takes.
  await press("cells-timeline .tl-play");
  const benchPlayed = (await until(`${LENS}.player.playing`, 10000)) && (await until(`${LENS}.player.time > 1.5`, 20000));
  b = await bench();
  check("while the run plays, every cursor is where the playhead's time, read with it, puts it", benchPlayed && b.playing && b.time > 1.5 && underOne(b), JSON.stringify({ time: b.time, cursors: b.charts.map((c) => c.cursor) }));
  await press("cells-timeline .tl-play");
  await until(`!${LENS}.player.playing`, 10000);
  await benchRest();

  // ---- both runs in every chart, told apart as the card tells them apart: the page's accent and the card's orange
  const ARM_TONES = { light: ["#1f6fd0", "#c5771f"], dark: ["#5b9dee", "#c5771f"] };
  const bothArms = (r, tones) => same(r.runs, ["Three turns a second", "Five turns a second"]) && [0, 1, 3, 4].every((k) => tones.every((tone, arm) => r.charts[k].lines.some(([cls, stroke]) => cls.includes(`ch-arm-${arm}`) && stroke === tone))) && same(r.charts[2].keys, Array.from({ length: 5 }, () => tones).flat());
  b = await bench();
  check("both runs are in every chart, each in its own tone; of the five parts' states each run has its own strip, marked in its tone", bothArms(b, ARM_TONES.light), JSON.stringify({ runs: b.runs, lines: b.charts.map((c) => c.lines.length), keys: b.charts[2]?.keys.length }));
  await evaluate(`${BENCH}.drawn[0].pic.querySelectorAll("path.ch-arm-1").forEach((mark) => mark.remove())`);
  planted("a chart that lost the second run's line is caught", !bothArms(await bench(), ARM_TONES.light));
  await evaluate(`(() => { ${BENCH}.laid = null; ${BENCH}.layout(); })()`);

  // ---- a press that seeks, and a drag that shows a stretch of time alone
  const plotPoint = (index, fraction) => evaluate(`(() => { const d = ${BENCH}.drawn[${index}]; d.figure.scrollIntoView({ block: "nearest" }); const box = d.pic.getBoundingClientRect(), k = box.width / ${BENCH}.env.width; return { x: box.left + (d.built.plot.x + ${fraction} * d.built.plot.w) * k, y: box.top + (d.built.plot.y + d.built.plot.h / 2) * k }; })()`);
  const mouse = (type, at, extra = {}) => page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
  const pressPlot = async (index, fraction) => {
    const at = await plotPoint(index, fraction);
    await mouse("mouseMoved", at, { button: "none", buttons: 0 });
    await mouse("mousePressed", at);
    await mouse("mouseReleased", at, { buttons: 0 });
  };
  await pressPlot(1, 0.75);
  await until(`!${LENS}.player.playing && ${LENS}.player.time > 2.9`, 10000);
  await benchRest();
  b = await bench();
  // Three quarters of the way across 0 s to 4 s is 3 s. A press is good to half a pixel: 4 s over the plot's width.
  const sought = (r, time) => Math.abs(r.time - time) <= 2 / (r.width - 66) + 1e-9 && !r.playing && underOne(r);
  check("a press on a chart goes to its time: three quarters of the way across is 3 s, and every cursor follows", sought(b, 3), JSON.stringify({ time: b.time, width: b.width }));
  await pressPlot(1, 0.25);
  await until(`${LENS}.player.time < 1.1`, 10000);
  await benchRest();
  planted("a press that went to another time is caught", !sought(await bench(), 3));
  const from = await plotPoint(0, 0.25), to = await plotPoint(0, 0.75);
  await mouse("mouseMoved", from, { button: "none", buttons: 0 });
  await mouse("mousePressed", from);
  for (const part of [0.25, 0.5, 0.75, 1]) await mouse("mouseMoved", { x: from.x + (to.x - from.x) * part, y: from.y });
  await mouse("mouseReleased", to, { buttons: 0 });
  await until(`Boolean(${BENCH}.window)`, 10000);
  await benchRest();
  b = await bench();
  // A quarter to three quarters of the way across is 1 s to 3 s, each end to half a pixel.
  const stretched = (r, least, most) => Array.isArray(r.window) && Math.abs(r.window[0] - least) <= 2 / (r.width - 66) + 1e-9 && Math.abs(r.window[1] - most) <= 2 / (r.width - 66) + 1e-9 && r.charts.filter((c) => c.cursor !== undefined).every((c) => c.from === r.window[0] && c.to === r.window[1]) && r.said.startsWith(`Showing ${r.window[0].toLocaleString("en-US", { maximumSignificantDigits: 5 })} s to ${r.window[1].toLocaleString("en-US", { maximumSignificantDigits: 5 })} s of 0 s to 4 s.`) && r.address === `${CHARTS};t(${r.window[0]},${r.window[1]})`;
  check("a drag across a chart shows that stretch of time alone on every chart, 1 s to 3 s; the bench says so and the address carries it", stretched(b, 1, 3), JSON.stringify({ window: b.window, said: b.said.slice(0, 60), address: b.address?.slice(-40) }));
  await evaluate(`${BENCH}.window = [0, 2]`);
  planted("a stretch of time the charts were not drawn for is caught", !stretched(await bench(), 0, 2));
  await evaluate(`${BENCH}.window = ${JSON.stringify(b.window)}`);
  await press(".sp-bench-whole");
  await until(`${BENCH}.window === null`, 10000);
  await benchRest();
  b = await bench();
  check("Whole run gives the whole of the runs back, and the address names no stretch of time", b.window === null && b.address === CHARTS && b.charts.every((c) => c.cursor === undefined || (c.from === 0 && c.to === 4)), JSON.stringify({ window: b.window, address: b.address }));

  // ---- the address: what the page wrote opens the same bench again; a chart added, changed and taken away is followed
  const writtenAddress = await evaluate("location.href"), stood = b.charts.map((c) => [c.kind, c.title]);
  await open(writtenAddress);
  await until(`${LENS}.id === "spatial" && ${LENS}.built && ${BENCH}.drawn.length === 5 && !${BENCH}.busy`, 60000);
  await benchRest();
  b = await bench();
  const carried = (r) => r.address === CHARTS && r.text === CHARTS && r.pack === BUSY && same(r.charts.map((c) => [c.kind, c.title]), stood);
  check("the address carries the charts in its `charts`, with the package they are of, and opens the same workbench again", carried(b) && same(stood.map((item) => item[1]), ["A level · -1 to 50 pN", "Shaft angle: turns a second · 3 to 10 turns/s", "State (5 parts)", "Load of the first part, The gate", "A total (pN nm) against Load of the first part"]), JSON.stringify({ address: b.address, charts: b.charts.map((c) => c.title) }));
  await evaluate(`history.replaceState(null, "", location.href.replace("wheel-level", "wheel-total"))`);
  planted("an address that names other charts than the bench shows is caught", !carried(await bench()));
  await evaluate(`${LENS}.onAddress()`);
  await evaluate(`(() => { const select = ${BENCH}.box.querySelector(".sp-bench-add"), option = [...select.options].find((item) => item.textContent === "The wheel's mode"); select.value = option.value; select.dispatchEvent(new Event("change")); })()`);
  await until(`${BENCH}.drawn.length === 6 && !${BENCH}.busy`, 20000);
  await benchRest();
  b = await bench();
  const added = b.address === `${CHARTS};strip(wheel-mode)` && b.charts[5]?.kind === "strip" && b.charts[5].title === "The wheel's mode";
  // Its scale set by hand through the chart's own control, at the data's range, then the chart taken away again.
  await evaluate(`(() => { const select = ${BENCH}.drawn[0].figure.querySelector(".sp-bench-scale-kind"); select.value = "set"; select.dispatchEvent(new Event("change")); })()`);
  await until(`Boolean(${BENCH}.charts[0].scale) && !${BENCH}.busy && ${BENCH}.drawn.length === 6`, 20000);
  await benchRest();
  b = await bench();
  const scaled = b.address === `line(wheel-level)!y(-1,50);${CHARTS.split(";").slice(1).join(";")};strip(wheel-mode)` && b.charts[0].title === "A level · -1 to 50 pN · drawn on a scale set by hand, -1 to 50 pN";
  await evaluate(`(() => { const select = ${BENCH}.drawn[0].figure.querySelector(".sp-bench-scale-kind"); select.value = ""; select.dispatchEvent(new Event("change")); })()`);
  await until(`!${BENCH}.charts[0].scale && !${BENCH}.busy`, 20000);
  await benchRest();
  await press('.sp-bench-chart[data-chart="5"] .sp-bench-remove');
  await until(`${BENCH}.drawn.length === 5 && !${BENCH}.busy`, 20000);
  await benchRest();
  b = await bench();
  check("a chart added on the bench stands last, a scale set by hand is said at the chart's head, a chart taken away is gone: the address follows each", added && scaled && b.address === CHARTS && b.charts.length === 5, JSON.stringify({ added, scaled, address: b.address }));

  // ---- a step to a change of state. The gate opens at 1.5 s in the first run and at 2 s in the second: the steps stop
  // just before each and at it, and the card's values are the gate's own words on each side.
  await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="The steps stop at"]'); select.value = "gate-state@body-0"; select.dispatchEvent(new Event("change")); })()`);
  await until(`${BENCH}.steps.choice === "gate-state@body-0"`, 10000);
  await evaluate(`${LENS}.seek(0)`);
  await benchRest();
  const stepWords = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".sp-stepping .sp-steps button")].map((button) => button.textContent)`);
  const stepAfter = () => evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".sp-stepping .sp-steps button")][1].click()`);
  const key = async (name, code, number) => {
    await page("Input.dispatchKeyEvent", { type: "keyDown", key: name, code, windowsVirtualKeyCode: number });
    await page("Input.dispatchKeyEvent", { type: "keyUp", key: name, code, windowsVirtualKeyCode: number });
  };
  const rested = async (time, side) => {
    const there = await until(`${LENS}.player.time === ${time} && ${LENS}.player.side === ${JSON.stringify(side)}`, 10000);
    await atRest();
    return there ? { ...(await playhead()), gate: (await values())["The gate"] } : { ...(await playhead()), gate: null };
  };
  const stops = [];
  await stepAfter();
  stops.push(await rested(1.5, "before"));
  await stepAfter();
  stops.push(await rested(1.5, "at"));
  // And by the timeline's own key, with its slider in focus.
  await evaluate(`${VIEWER}.shadowRoot.querySelector("cells-timeline .tl-range").focus()`);
  await key("ArrowRight", "ArrowRight", 39);
  stops.push(await rested(2, "before"));
  await key("ArrowRight", "ArrowRight", 39);
  stops.push(await rested(2, "at"));
  const stepped = (found) => same(found.map((stop) => [stop.time, stop.side, stop.gate]), [[1.5, "before", ["shut", "shut"]], [1.5, "at", ["open", "shut"]], [2, "before", ["open", "shut"]], [2, "at", ["open", "open"]]]);
  const stepSaid = await evaluate(`${VIEWER}.shadowRoot.querySelector(".sp-steps-said")?.textContent || ""`);
  check("the steps stop exactly at each change of the gate, just before it and at it: 1.5 s in the first run, 2 s in the second, by the card's control and by the timeline's own key", stepped(stops) && same(stepWords, ["Change before", "Change after"]) && stepSaid === "2 changes are saved. A step rests just before a change, then at it.", JSON.stringify({ stops, stepWords, stepSaid }));
  // Planted: the steps set back to saved samples. From 0 s a step is then the next saved sample, 1/512 s on, and no change.
  await evaluate(`(() => { ${BENCH}.steps.set(null); ${LENS}.seek(0); })()`);
  await benchRest();
  await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll(".sp-steps button")].at(-1).click()`);
  await until(`${LENS}.player.time > 0`, 10000);
  await atRest();
  planted("a step along saved samples is not read as a step to a change", !stepped([{ ...(await playhead()), gate: (await values())["The gate"] }, ...stops.slice(1)]), JSON.stringify(await playhead()));

  // ---- saving. A chart saved is the file the command line writes for the same request (tools/chart_replay.mjs), at the
  // width the bench shows it; the browser is told to keep downloads in a folder of this check's own.
  const downloads = path.join(scratch, "downloads");
  mkdirSync(downloads, { recursive: true });
  await browser.send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: downloads, eventsEnabled: true });
  const savedFile = async (name) => {
    const file = path.join(downloads, name);
    for (let k = 0; k < 150; k += 1) {
      if (existsSync(file) && statSync(file).size > 0 && !existsSync(`${file}.crdownload`)) return (await sleep(150), readFileSync(file));
      await sleep(100);
    }
    return null;
  };
  const { pkg: busyPackage, runs: busyRuns } = await openRuns(path.join(packages, BUSY));
  await evaluate(`${LENS}.seek(1.25)`);
  await benchRest();
  b = await bench();
  const fromTool = (charts, theme = "light") => chartSheet({ pkg: busyPackage, runs: busyRuns, charts, size: { width: b.width, plotHeight: 120 }, theme });
  const oneChart = await fromTool("line(wheel-angle~turns)");
  await press('.sp-bench-chart[data-chart="1"] .sp-bench-save-svg');
  const svgFile = await savedFile("busy-parts-chart-2.svg");
  const sameBytes = (bytes, text) => bytes !== null && bytes.toString("utf8") === text;
  const saidSaved = (await bench()).said;
  check("a chart saved as SVG is, byte for byte, the file the command line writes for the same request, and the bench says what it saved", sameBytes(svgFile, oneChart.svg) && saidSaved.includes(`Saved busy-parts-chart-2.svg (${svgFile?.length.toLocaleString("en-US")} bytes).`), `${svgFile?.length} bytes for ${Buffer.byteLength(oneChart.svg)}; ${saidSaved.slice(-80)}`);
  planted("a file drawn in the other theme is not read as the same file", !sameBytes(svgFile, (await fromTool("line(wheel-angle~turns)", "dark")).svg));
  await press('.sp-bench-chart[data-chart="1"] .sp-bench-save-csv');
  const csvFile = await savedFile("busy-parts-chart-2.csv");
  await press('.sp-bench-chart[data-chart="1"] .sp-bench-save-png');
  const pngFile = await savedFile("busy-parts-chart-2.png");
  await press(".sp-bench-bar .sp-bench-save-svg");
  const allFile = await savedFile("busy-parts-charts.svg");
  // A PNG begins with its eight bytes, and gives its width at byte 16: two pixels for each of the sheet's.
  const png = pngFile !== null && pngFile.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) && pngFile.readUInt32BE(16) === 2 * b.width;
  check("saved as CSV it is the command line's file too; as PNG a picture two pixels wide for each of the sheet's; and Save all is the whole sheet the command line writes", sameBytes(csvFile, oneChart.csv().join("")) && png && sameBytes(allFile, (await fromTool(CHARTS)).svg), JSON.stringify({ csv: csvFile?.length, png: pngFile?.length, width: pngFile?.readUInt32BE(16), all: allFile?.length }));
  // Shown inside another page, a frame may refuse a download in silence. The page cannot read its frame's rules, so it
  // says so and puts the file's text beside the words. The check sets the page's one predicate for it by hand.
  await evaluate(`${BENCH}.saver.inFrame = true`);
  await press('.sp-bench-chart[data-chart="1"] .sp-bench-save-svg');
  await until(`${BENCH}.status.textContent.includes("shown inside another page")`, 10000);
  const benchTold = () => evaluate(`({ said: ${BENCH}.status.textContent, copy: ${BENCH}.box.querySelector(".sp-bench-copy-text")?.value ?? null })`);
  const framedSays = (r) => r.said.includes("this page is shown inside another page, whose frame may refuse a download without saying so. If no file came, its text is below to copy.") && r.copy === oneChart.svg;
  let frame = await benchTold();
  check("shown inside another page, the bench says that a download may be refused there, and puts the file's own text beside the words", framedSays(frame), JSON.stringify({ said: frame.said.slice(-150), copy: frame.copy?.length }));
  await evaluate(`${BENCH}.saver.inFrame = false`);
  await press('.sp-bench-chart[data-chart="1"] .sp-bench-save-svg');
  await until(`!${BENCH}.status.textContent.includes("shown inside another page")`, 10000);
  frame = await benchTold();
  planted("a page that is its own window says no such thing, and the row reads the words and not the press", !framedSays(frame), frame.said.slice(-80));

  // ---- both themes: a chart's colours are written into it, so it is drawn again in the theme's own inks
  const inTheme = (r, ink, tones, ground) => r.charts.length === 5 && r.charts.every((c) => c.ink === ink && contrast(c.ink, ground) >= 7) && bothArms(r, tones);
  const groundOf = () => evaluate(`getComputedStyle(${BENCH}.box).backgroundColor`);
  b = await bench();
  const light = inTheme(b, "#12283a", ARM_TONES.light, await groundOf());
  await picture("spatial-bench");
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await until(`${BENCH}.drawn[0]?.pic.querySelector(".ch-chart-title")?.getAttribute("fill") === "#e6edf3"`, 10000);
  await benchRest();
  b = await bench();
  const darkGround = await groundOf();
  check("in both themes the charts are drawn in the theme's own inks and the runs' own tones, each head well clear of the card it stands on", light && inTheme(b, "#e6edf3", ARM_TONES.dark, darkGround), JSON.stringify({ light, ground: darkGround, inks: b.charts.map((c) => c.ink) }));
  await picture("spatial-bench-dark");
  await evaluate(`${BENCH}.drawn[0].pic.querySelector(".ch-chart-title").setAttribute("fill", "#12283a")`);
  planted("a head left in the light theme's ink on the dark card is caught", !inTheme(await bench(), "#e6edf3", ARM_TONES.dark, darkGround));
  await page("Emulation.setEmulatedMedia", { features: [] });
  await until(`${BENCH}.drawn[0]?.pic.querySelector(".ch-chart-title")?.getAttribute("fill") === "#12283a"`, 10000);
  await benchRest();

  // ---- where it stands: beside the picture on a wide window, over it on a phone, and never on the timeline
  const clear = (r) => r.shown && r.box.bottom <= r.timeline.top && r.box.top >= r.bar.bottom && r.box.left >= 0 && r.box.right <= r.page[0] && r.inside && r.charts.every((c) => c.pic.width <= r.box.width && c.tabbed);
  b = await bench();
  const fitted = await evaluate(`({ right: ${VIEWER}.stage.insets.right || 0, box: ${VIEWER}.getBoundingClientRect().right - ${BENCH}.box.getBoundingClientRect().left })`);
  check("on a wide window the workbench stands at the picture's right and ends above the timeline, and the picture is fitted to the room it leaves", clear(b) && b.box.left > b.page[0] / 2 && fitted.right >= fitted.box, JSON.stringify({ box: b.box, timeline: b.timeline.top, fitted }));
  await evaluate(`${BENCH}.box.style.bottom = "0px"`);
  planted("a workbench that reaches down over the timeline is caught", !clear(await bench()));
  await evaluate(`${BENCH}.place()`);
  // With a part's panel open the page moves the timeline aside for the panel, and the bench stands beside the panel.
  const panelBox = () => evaluate(`(() => { const panel = ${VIEWER}.shadowRoot.querySelector("cells-panel"); if (panel.hidden) return null; const r = panel.getBoundingClientRect(); return { left: r.left, top: r.top }; })()`);
  await evaluate(`${VIEWER}.select("spatial:slow-wheel:shaft-0")`);
  await until(`!${VIEWER}.shadowRoot.querySelector("cells-panel").hidden`, 10000);
  await benchRest();
  await settled({ moving: "auto" });
  b = await bench();
  let panelAt = await panelBox();
  check("with a part's panel open on a wide window the workbench stands beside the panel, and still ends above the timeline", panelAt !== null && clear(b) && b.box.right <= panelAt.left, JSON.stringify({ box: b.box, timeline: b.timeline, panel: panelAt }));
  await evaluate(`${VIEWER}.select(null)`);
  await benchRest();
  // The keyboard: a chart in focus steps the playhead with the arrows as the timeline's slider does, shows half as
  // long a stretch with +, and the whole again with Escape. From 1.25 s the next saved sample of the level is 1/512 s on.
  await evaluate(`${BENCH}.drawn[0].figure.focus()`);
  await key("ArrowRight", "ArrowRight", 39);
  const keyed = (await until(`${LENS}.player.time === 1.25 + 1 / 512`, 10000)) && (await evaluate(`${VIEWER}.shadowRoot.activeElement === ${BENCH}.drawn[0].figure`));
  await key("+", "Equal", 187);
  const narrowed = await until(`Boolean(${BENCH}.window) && ${BENCH}.window[1] - ${BENCH}.window[0] === 2`, 10000);
  await key("Escape", "Escape", 27);
  const widened = await until(`${BENCH}.window === null`, 10000);
  await benchRest();
  check("the keyboard reaches the workbench: a chart in focus steps the playhead with the arrows, shows half the stretch of time with + and the whole with Escape", keyed && narrowed && widened, JSON.stringify({ keyed, narrowed, widened, ...(await playhead()) }));
  await evaluate(`${VIEWER}.shadowRoot.activeElement?.blur?.()`);
  const heldAt = (await playhead()).time;
  await key("ArrowRight", "ArrowRight", 39);
  await sleep(400); // the window in which a step would come
  planted("with no chart in focus the arrow steps nothing, so the row reads the chart's own keys", (await playhead()).time === heldAt, JSON.stringify(await playhead()));
  // A phone's window, 390 by 844, in the dark theme and in the light.
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await openBusy(`&time=1.25&charts=${encodeURIComponent(CHARTS)}`);
  await until(`${BENCH}.drawn.length === 5 && !${BENCH}.busy`, 30000);
  await benchRest();
  b = await bench();
  await picture("spatial-bench-narrow-dark");
  const narrowBench = clear(b) && b.page[0] === 390 && underOne(b) && inTheme(b, "#e6edf3", ARM_TONES.dark, await groundOf());
  await page("Emulation.setEmulatedMedia", { features: [] });
  await until(`${BENCH}.drawn[0]?.pic.querySelector(".ch-chart-title")?.getAttribute("fill") === "#12283a"`, 10000);
  await benchRest();
  await picture("spatial-bench-narrow");
  check("on a phone's window the workbench lies between the bar and the timeline with every control inside it, in both themes, under the one cursor", narrowBench && clear(await bench()), JSON.stringify({ box: b.box, timeline: b.timeline.top, bar: b.bar.bottom, inside: b.inside, width: b.width }));
  await evaluate(`${BENCH}.box.style.bottom = "0px"`);
  planted("on a phone's window a workbench that reaches down over the timeline is caught", !clear(await bench()));
  await evaluate(`${BENCH}.place()`);
  // With a part's panel open on a phone the panel is a sheet along the bottom, and the timeline stands above it: the
  // bench's foot follows the timeline up, once the sheet has settled at its height.
  await evaluate(`${VIEWER}.select("spatial:slow-wheel:shaft-0")`);
  await until(`!${VIEWER}.shadowRoot.querySelector("cells-panel").hidden`, 10000);
  await benchRest();
  await settled({ moving: "auto" });
  b = await stable(`(() => { const box = ${BENCH}.box.getBoundingClientRect(), line = ${VIEWER}.shadowRoot.querySelector("cells-timeline").getBoundingClientRect(); return [Math.round(box.bottom), Math.round(line.top)]; })()`).then(() => bench());
  panelAt = await panelBox();
  check("with a part's panel open on a phone's window the timeline stands above the panel's sheet, and the workbench still ends above the timeline", panelAt !== null && clear(b) && b.timeline.bottom <= panelAt.top + 1 && b.box.bottom <= b.timeline.top, JSON.stringify({ box: b.box, timeline: b.timeline, panel: panelAt }));
  await evaluate(`${VIEWER}.select(null)`);
  await benchRest();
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
