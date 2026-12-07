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
//   - a run's body drawn with one of the viewer's body models (decision 15): the card's “Drawn as” and the page's address
//     carry the choice, both runs are drawn with the model under the one playhead, to scale and kept in the middle; each
//     thread stands where the recorded pose and its part's recorded angle put it, takes the tone of its part's recorded
//     state, and is drawn as the form it sweeps out where it turns too far in a frame, the frame's stretch stated by the
//     check itself; the picture, the legend and a part's panel say that the model is an illustration, whose it is and
//     what of it is the run's; following, a press, measuring, colour by value (the envelope takes it) and the chart
//     work as before; a model that does not fit is listed with its reason; and for each of these a planted fault is caught;
//     the model's own key in the legend is read whole without scrolling inside the legend, in both themes and on a
//     phone's window; and a run whose turning parts' mounts are declared illustrations is drawn with the model, each
//     thread's foot at the point of the rod's surface nearest its declared mount, with the words that say so;
//   - the path a part has taken (src/lenses/spatial_path.js): “Path” on the card and the page's address carry the
//     choice; each arm's path is its own run's saved places, each where the fixture's rule puts it, joined; so far
//     ends on the playhead's own saved sample, on both sides of an event; a whole path draws the rest fainter; its
//     colour is the recorded value where the body then was, read by the track's own rule and off the drawn picture;
//     the legend's key and words are in view, in both themes; the card's two presses bring the whole path into the
//     picture and the body back, by an ease the scale bar follows; a body model is drawn on its path, at its far
//     level at the path's scale; and for each of these a planted fault is caught;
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
import * as T from "three";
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
const PACKED = ["body-with-part", "curve", "driven-shaft", "gaps", "heading", "interval", "lives", "many-turns", "moving-rod", "schematic-mounts", "two-clocks"];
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

  // ---- a run's body drawn with one of the viewer's body models (decision 15), on the fixture of a moving rod. What
  // the page must show is written here by hand from the fixture's own rule (tools/make_replay_fixtures.py,
  // moving-rod): every 1/128 s; the rod starts at (40,000, -20,000, 5,000) nm and moves 200 nm a step along its own
  // +x (150 in the second run), rolling one turn every 64 steps (three quarters of that in the second); part k turns
  // (12 + k)/16 of a turn a step about its mount's +z (three quarters of that in the second); part 1 turns in reverse
  // from 0.75 s to 1 s. The model's sizes are the species' file's: a thread 7,500 nm long (the middle of 5 to 10 µm).
  const ROD = "moving-rod", MODEL = "rod-bacterium.ecoli", STEP = 1 / 128, RATES = [1, 0.75];
  const modelWords = "Illustration: not a run · the body is the viewer's model of E. coli, moved as the run recorded";
  /** Part k's mount on the rod, from the fixture's words: its place, and the turn of +z onto its axis (an eighth turn back from the way out). */
  const mountOf = (k) => {
    if (k === 0) return { position: new T.Vector3(-1250, 0, 0), turn: new T.Quaternion(0, -Math.SQRT1_2, 0, Math.SQRT1_2) };
    const [along, around] = [[-500, 0], [-250, (2 * Math.PI) / 3], [250, (4 * Math.PI) / 3], [500, Math.PI]][k - 1], lean = Math.PI / 4;
    const axis = new T.Vector3(-Math.sin(lean), Math.cos(around) * Math.cos(lean), Math.sin(around) * Math.cos(lean));
    return { position: new T.Vector3(along, 500 * Math.cos(around), 500 * Math.sin(around)), turn: new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 0, 1), axis) };
  };
  /** Where a point of thread k (given in its mount's coordinates at no turn) stands from the rod's middle at step n of its first stretch along its path, in nanometres. */
  const threadWanted = (arm, k, point, n) => {
    const rate = RATES[arm], mount = mountOf(k);
    return new T.Vector3(...point).applyAxisAngle(new T.Vector3(0, 0, 1), (2 * Math.PI * rate * (12 + k) * n) / 16).applyQuaternion(mount.turn).add(mount.position).applyAxisAngle(new T.Vector3(1, 0, 0), (2 * Math.PI * rate * n) / 64).toArray();
  };
  // A point of each thread off its axis: a quarter of a winding out, where its helix has opened. Which point it is is the
  // model's; where it stands at a time is the run's.
  const threadPoint = (k) => evaluate(`${LENS}.arms[0].scene.body.model.threadOf(${k}).points[6].toArray()`);
  const threadDrawn = (arm, k, point) => evaluate(`(() => { const lens = ${LENS}, scene = lens.arms[${arm}].scene, model = scene.body.model, at = new (lens.root.position.constructor)(${point.join(", ")}); lens.stage.scene.updateMatrixWorld(true); at.applyMatrix4(model.inMount[${k}].matrixWorld); return [(at.x - scene.group.position.x) / lens.scale, at.y / lens.scale, at.z / lens.scale]; })()`);
  const within = (found, wanted, bound) => Array.isArray(found) && found.every((value, n) => Math.abs(value - wanted[n]) < bound);
  /** What each arm is drawn with: the model's id and whether its body is placed, or "shapes"; and how many of the run's declared shapes are drawn. */
  const drawnWith = () => evaluate(`${LENS}.arms.map((arm) => [arm.scene.body ? arm.scene.body.model.constructor.id + (arm.scene.body.model.bodyShown ? "" : ":unplaced") : "shapes", arm.scene.forms.size])`);
  const pictureWords = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot; return { labels: [...root.querySelectorAll(".label, .label-example, .label-model")].filter((label) => !label.classList.contains("is-off")).map((label) => label.textContent), legend: root.querySelector("cells-legend")?.textContent || "", steps: [...root.querySelectorAll("cells-legend .ramp-step")].map((step) => [step.textContent, step.querySelector("i").style.background]), drawn: root.querySelector('select[aria-label="Drawn as"]')?.value ?? null, says: root.querySelector(".sp-drawn-says")?.textContent || "", refused: [...root.querySelectorAll(".sp-refused")].map((line) => line.textContent), address: location.search }; })()`);
  const chooseOn = async (label, value) => {
    await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label=${JSON.stringify(label)}]'); select.value = ${JSON.stringify(value)}; select.dispatchEvent(new Event("change")); })()`);
    await atRest();
  };
  /**
   * A check that could not fail checks nothing: with a fault planted in the page, the reading that held must fail, and
   * with the fault taken away it must hold again.
   */
  const caught = async (name, reading, plant, undo) => {
    await evaluate(plant);
    await atRest();
    const failed = !(await reading());
    await evaluate(undo);
    await atRest();
    const again = await reading();
    check(`a planted fault is caught: ${name}`, failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
  };
  // The stretch of the run that one drawn frame of 1/60 s covers at a speed, stated by the check and put through the
  // lens's own rule (sharpen) and the scene's own placing, as a frame drawn while playing would be: a row that reads how
  // a turning part is drawn never depends on how long a frame takes on this machine.
  const framed = (speed) => evaluate(`(() => { const lens = ${LENS}, side = lens.player.side; for (const arm of lens.arms) { const time = lens.timeOf(arm); lens.sharpen(arm, { from: time, to: time + ${speed} / 60 }); arm.scene.place(time, side, lens.originOf(arm, time, side)); } lens.stage.invalidate(); })()`);
  const turningDrawn = () => evaluate(`${LENS}.arms.map((arm) => { const body = arm.scene.body; return { threads: body.model.threads.map((thread) => [thread.line, thread.tube].filter(Boolean).every((object) => object.visible)), swept: body.swept.map((swept) => swept.mesh.visible), solid: body.swept.map((swept) => swept.mesh.visible && swept.mesh.material === swept.solid) }; })`);
  const all = (list, value) => list.length === 5 && list.every((item) => item === value);

  await openAt(ROD, 5 * STEP);
  let onPage = await pictureWords();
  const offered = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Drawn as"] option')].map((option) => [option.value, option.textContent, option.disabled])`);
  check("a package opens drawn with the run's own recorded shapes, and the card offers “Drawn as”: those, or the viewer's model of a species that fits", same(await drawnWith(), [["shapes", 5], ["shapes", 5]]) && onPage.drawn === "" && same(offered, [["", "The run's own recorded shapes", false], [MODEL, "The viewer's model of E. coli, a rod-shaped bacterium with flagella", false]]) && !onPage.legend.includes("The viewer's model") && !onPage.labels.includes(modelWords) && !/body=/.test(onPage.address), JSON.stringify({ offered, drawn: await drawnWith(), address: onPage.address }));
  await picture("spatial-body-recorded");
  const bothModelled = async () => same(await drawnWith(), [["rod-bacterium", 0], ["rod-bacterium", 0]]);
  const modelledBefore = await bothModelled();
  await chooseOn("Drawn as", MODEL);
  await until(`${LENS}.bodies.id === ${JSON.stringify(MODEL)} && ${LENS}.arms.every((arm) => arm.scene?.body)`, 20000);
  await atRest();
  onPage = await pictureWords();
  check("the model chosen on the card: both runs are drawn with it under the one playhead, and none of the declared shapes it stands for", !modelledBefore && (await bothModelled()) && onPage.drawn === MODEL && (await playhead()).time === 5 * STEP, JSON.stringify(await drawnWith()));
  check("the page's address carries the choice, with the package: a link opens the same picture", /[?&]package=moving-rod(&|$)/.test(onPage.address) && /[?&]body=rod-bacterium\.ecoli(&|$)/.test(onPage.address), onPage.address);
  check("the picture says that the model is an illustration and whose it is, and still that the numbers are invented", onPage.labels.includes(modelWords) && onPage.labels.some((text) => text.includes("Invented numbers · no run of Cells' engine")), onPage.labels.join(" | "));
  check("the legend says so too, with what of it is the run's, where its sizes come from, and that the run's own shapes are a press away; the card says it under the control", onPage.legend.includes("Illustration: not a run. The viewer's model of E. coli") && onPage.legend.includes("Invented numbers · no run of Cells' engine. Illustration: not a run. The body is the viewer's model of E. coli, moved as the run recorded. The run's own recorded shapes are a press away: “Drawn as” on the card.") && onPage.legend.includes("The viewer's model of E. coli, a rod-shaped bacterium with flagella: the cell its Scope view draws, whole and to scale. The run records where the rod is and how it is turned, and the angle and the state of each of its 5 turning parts: each thread is turned by its part's angle, by the amount recorded and no more. The rod's length and width are the run's too: its declared capsule. The rest is the model's: its other sizes are the species' file's, from") && /its other sizes are the species' file's, from \d+ sources \(Volkmer and Heinemann 2011; Urich and others 2008; and others\)/.test(onPage.legend) && onPage.legend.includes("The run's own recorded shapes are a press away: “Drawn as” on the card.") && onPage.says.startsWith("An illustration, moved by the run's recorded pose and angles."), onPage.legend.slice(0, 500));
  await caught("the picture's and the legend's words of the model, read with the run's own shapes drawn", async () => { const now = await pictureWords(); return now.labels.includes(modelWords) && now.legend.includes("Illustration: not a run. The viewer's model of E. coli"); }, `${LENS}.setBody(null)`, `${LENS}.setBody(${JSON.stringify(MODEL)})`);
  // The model's own key in the legend ("Illustration: not a run. The viewer's model of ...") is read whole without
  // scrolling inside the legend: with the legend not scrolled, the key's box lies in the legend's own box and above the
  // note that stays at the legend's foot. Read as geometry, in the light theme here, in the dark one, and further down
  // on a phone's window in both.
  const keyRead = () => evaluate(`(() => { const legend = ${VIEWER}.shadowRoot.querySelector("cells-legend"), item = [...legend.querySelectorAll(".legend-item")].find((found) => found.textContent.includes("The viewer's model of")), note = legend.querySelector(".legend-note.is-marked"); if (!item || !note) return { found: false }; const box = legend.getBoundingClientRect(), at = item.getBoundingClientRect(), foot = note.getBoundingClientRect(), round = (value) => Math.round(value * 10) / 10; return { found: true, text: item.querySelector(".legend-label").textContent, scrolled: legend.scrollTop, legend: [round(box.top), round(box.bottom)], key: [round(at.top), round(at.bottom)], note: round(foot.top), inside: at.height > 0 && at.top >= box.top && at.bottom <= box.bottom && at.left >= box.left && at.right <= box.right, above: at.bottom <= foot.top + 0.5, shown: getComputedStyle(item).visibility === "visible" && item.offsetParent !== null }; })()`);
  const keyWhole = async () => {
    const key = await keyRead();
    return key.found && key.text === "Illustration: not a run. The viewer's model of E. coli" && key.scrolled === 0 && key.inside && key.above && key.shown;
  };
  check("the model's key in the legend is read whole without scrolling inside the legend: its box lies in the legend's, above the note that stays at the legend's foot", await keyWhole(), JSON.stringify(await keyRead()));
  await caught("the model's key, read with the note at the legend's foot made tall enough to cover it", keyWhole, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = "700px"`, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = ""`);
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await atRest();
  check("in the dark theme too the model's key is read whole without scrolling inside the legend", await keyWhole(), JSON.stringify(await keyRead()));
  await picture("spatial-body-legend-dark");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await atRest();
  // To scale, and kept in the middle: choosing the model keeps the rod in the middle of each arm, and the picture is
  // fitted to the model, which reaches 1,250 + 7,500 + 200 = 8,950 nm from the rod's middle (its far mount, a thread,
  // the thread's wave): 3.2 units of the picture. The envelope's outside as it is drawn is the rod, 2,500 nm long,
  // with the outer membrane's middle 27.345 nm out at each end (the species' file: half the cell membrane's 5.84 nm,
  // the 20.99 nm between the two membranes, half the outer one's 6.87 nm): 2,554.69 x 3.2 / 8,950 units long.
  // Each arm's envelope as drawn (the box about its outside, in the picture): how long it is, and where its middle stands from the arm's.
  const sizedNow = () => evaluate(`(() => { const lens = ${LENS}; lens.stage.scene.updateMatrixWorld(true); return lens.arms.map((arm) => { const model = arm.scene.body.model, shell = model.proxy; shell.geometry.computeBoundingBox(); const box = shell.geometry.boundingBox.clone().applyMatrix4(shell.matrixWorld); return { long: box.max.x - box.min.x, middle: [(box.max.x + box.min.x) / 2 - arm.scene.group.position.x, (box.max.y + box.min.y) / 2, (box.max.z + box.min.z) / 2], thread: model.thread.length, wide: model.thread.radius * 2 }; }); })()`);
  const envelopeDrawn = ((2500 + 2 * (5.84 / 2 + 20.99 + 6.87 / 2)) * 3.2) / 8950;
  const toScale = async () => (await sizedNow()).every((arm) => Math.abs(arm.long - envelopeDrawn) < 1e-4 && Math.abs(arm.thread - 7500) < 1e-6 && Math.abs(arm.wide - 30) < 1e-9);
  const inMiddle = async () => (await sizedNow()).every((arm) => arm.middle.every((value) => Math.abs(value) < 1e-5));
  const keeping = await evaluate(`({ follow: ${LENS}.follow, kept: ${VIEWER}.shadowRoot.querySelector('select[aria-label="Keep in the middle"]').value, bar: ${LENS}.scaleInfo() })`);
  check("the model is to scale: each envelope 2,554.69 nm long by the picture's own scale, the rod with the outer membrane where the species' file measures it, and its threads 7,500 nm long and 30 wide; the scale bar gives 8.95 µm to 3.2 units", (await toScale()) && Math.abs(keeping.bar.micronsPerUnit - 8.95 / 3.2) < 1e-9, JSON.stringify(await sizedNow()));
  await caught("a model drawn a tenth too large", toScale, `${LENS}.arms[1].scene.body.model.cell.scale.multiplyScalar(1.1)`, `${LENS}.arms[1].scene.body.model.cell.scale.multiplyScalar(1 / 1.1)`);
  check("choosing the model keeps its body in the middle: each rod at the middle of its arm, and the scale bar and the card say what is kept there", (await inMiddle()) && keeping.follow === "rod-0" && keeping.kept === "rod-0" && keeping.bar.note === "centred on the part kept in the middle", JSON.stringify(keeping));
  await caught("the rod at the middle of its arm, read with nothing kept in the middle", inMiddle, `${LENS}.setFollow(null)`, `${LENS}.setFollow("rod-0")`);
  // Each thread where the recorded pose and the recorded angle put it, in both arms, each at its own rates: at step 5
  // part 0 of the first run has turned 3.75 turns and part 4 exactly 5; in the second run, three quarters of each.
  const points = [];
  for (let k = 0; k < 5; k += 1) points.push(await threadPoint(k));
  const turnedRight = async () => {
    for (const arm of [0, 1]) for (let k = 0; k < 5; k += 1) if (!within(await threadDrawn(arm, k, points[k]), threadWanted(arm, k, points[k], 5), 1e-2)) return false;
    return true;
  };
  check("each thread stands where the recorded pose and its part's recorded angle put it, in both runs: 3.75 turns of part 1 and 5 of part 5 in the first, three quarters of each in the second", await turnedRight(), `${JSON.stringify(await threadDrawn(0, 0, points[0]))} for ${JSON.stringify(threadWanted(0, 0, points[0], 5))}`);
  await caught("a thread turned a twentieth of a turn more than its part's recorded angle", turnedRight, `(() => { const model = ${LENS}.arms[1].scene.body.model; model.inMount[3].rotateOnAxis(model.out[3], Math.PI / 10); })()`, `(() => { const model = ${LENS}.arms[1].scene.body.model; model.inMount[3].rotateOnAxis(model.out[3], -Math.PI / 10); })()`);
  await picture("spatial-body-two");
  // A recorded state on the part: at 0.8 s part 2 of each run turns in reverse. Its thread takes the second tone of the
  // legend's key, and the others the first; at 0.5 s every one turns forward.
  const tones = () => evaluate(`${LENS}.arms.map((arm) => arm.scene.body.model.threads.map((thread) => { const c = (thread.tube ?? thread.line).material.color; return [c.r, c.g, c.b]; }))`);
  const forward = await linear("#0072b2"), reverse = await linear("#e69f00");
  const stateShown = async () => (await tones()).every((arm) => arm.every((tone, k) => within(tone, k === 1 ? reverse : forward, 1e-4)));
  await evaluate(`${LENS}.seek(0.8)`);
  await atRest();
  onPage = await pictureWords();
  check("a turning part's recorded state is shown on its thread: the part that turns in reverse in the second tone of the legend's key, the others in the first, each tone with its word", (await stateShown()) && onPage.legend.includes("Turning state, on each thread") && same(onPage.steps.map(([text]) => text), ["forward", "reverse"]) && onPage.legend.includes("Each thread takes the tone of its turning part's recorded state: the key gives each tone its word."), JSON.stringify({ tones: await tones(), steps: onPage.steps }));
  await caught("the tone of a part that turns in reverse, read at a time when every part turns forward", stateShown, `${LENS}.seek(0.5)`, `${LENS}.seek(0.8)`);
  // ---- a slow speed where the turning is seen. The parts turn 96 to 128 times a second (72 to 96 in the second run).
  // In one drawn frame of 1/60 s: at true speed 1.2 to 2.1 turns, and at a tenth of it 0.12 to 0.21: past an eighth
  // of a turn for every part but the second run's slowest, so there a thread is drawn as the form it sweeps out.
  // At a hundredth, 0.012 to 0.021 of a turn: under a sixteenth, and every thread is followed turn by turn.
  await press("cells-timeline .tl-speed");
  const speeds = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll("cells-timeline .tl-speed-step b")].map((step) => step.textContent)`);
  await press('cells-timeline .tl-speed-step[data-speed="0.01"]');
  check("the timeline offers a tenth and a hundredth of true speed, and a press takes the hundredth", ["1/100×", "1/10×", "1×"].every((text) => speeds.includes(text)) && (await until(`${LENS}.player.speed === 0.01`, 10000)), speeds.join(" "));
  await evaluate(`${LENS}.seek(0.5)`);
  await atRest();
  await framed(0.01);
  let turning = await turningDrawn();
  const followed = async () => (await turningDrawn()).every((arm) => all(arm.threads, true) && all(arm.swept, false));
  check("in a frame at a hundredth of true speed every thread is followed: drawn as it is, with no swept form", turning.every((arm) => all(arm.threads, true) && all(arm.swept, false)), JSON.stringify(turning));
  await picture("spatial-body-slowed");
  await framed(1);
  turning = await turningDrawn();
  check("in a frame at true speed every thread turns more than a turn: none is drawn, and each is the form its turn sweeps out, solid in its place", turning.every((arm) => all(arm.threads, false) && all(arm.swept, true) && all(arm.solid, true)), JSON.stringify(turning));
  await picture("spatial-body-swept");
  await framed(0.1);
  turning = await turningDrawn();
  // At a tenth: the first run's parts turn 0.16 to 0.21 of a turn, past an eighth: swept. The second run's turn 0.12,
  // 0.13, 0.14, 0.15 and 0.16: its first, between a sixteenth and an eighth, is still drawn, faintly, with its swept
  // form about it; the other four are swept.
  check("in a frame at a tenth of true speed the first run's threads are swept, and the second run's slowest, under an eighth of a turn, is still drawn with its swept form about it", all(turning[0].threads, false) && all(turning[0].solid, true) && same(turning[1].threads, [true, false, false, false, false]) && all(turning[1].swept, true) && same(turning[1].solid, [false, true, true, true, true]), JSON.stringify(turning));
  await framed(0.01);
  await caught("that every thread is followed, read in a frame stated at true speed", followed, `(() => { const lens = ${LENS}; for (const arm of lens.arms) { const time = lens.timeOf(arm); lens.sharpen(arm, { from: time, to: time + 1 / 60 }); arm.scene.place(time, lens.player.side, lens.originOf(arm, time, lens.player.side)); } })()`, `${LENS}.show(true)`);
  // Played at the hundredth, the playhead moves a hundredth as fast as the clock, and a pause holds it: nothing here reads a frame's length.
  await evaluate(`${LENS}.seek(0.5)`);
  await atRest();
  await press("cells-timeline .tl-play");
  const slowPlayed = (await until(`${LENS}.player.playing`, 10000)) && (await until(`${LENS}.player.time > 0.5005 && ${LENS}.shown.time > 0.5005`, 30000));
  await press("cells-timeline .tl-play");
  const slowPaused = await until(`!${LENS}.player.playing`, 10000);
  await atRest();
  const slowAt = await playhead();
  check("played at a hundredth of true speed the playhead and the picture move, slowly; a press pauses them, and every thread is sharp again", slowPlayed && slowPaused && slowAt.time > 0.5005 && slowAt.time < 0.75 && (await followed()), JSON.stringify(slowAt));
  await evaluate(`${LENS}.player.setSpeed(1)`);
  // ---- following, choosing, measuring, colour by value and the chart, with the model drawn.
  await evaluate(`${LENS}.seek(${5 * STEP})`);
  await atRest();
  await chooseOn("Keep in the middle", "part-0");
  // Part 1's mount is at the rod's rear end, 1,250 nm from its middle: kept in the middle, the rod stands that far off.
  const kept = await evaluate(`(() => { const lens = ${LENS}; return lens.arms.map((arm) => { const model = arm.scene.body.model; return { part: Math.hypot(...model.partAt.slice(0, 3)) / lens.scale, rod: Math.hypot(...model.bodyAt) / lens.scale }; }); })()`);
  check("another part kept in the middle: a turning part's mount stands at the middle of its arm and the rod 1,250 nm from it, at the model's own scale", kept.every((arm) => arm.part < 1e-6 && Math.abs(arm.rod - 1250) < 1e-6) && Math.abs((await evaluate(`${LENS}.scale`)) - 3.2 / 8950) < 1e-12, JSON.stringify(kept));
  await chooseOn("Keep in the middle", "rod-0");
  // A press on a thread chooses its turning part, at the level of detail the page opens on, where a thread is a line a
  // pixel wide: the press is taken by the room the thread turns in, which draws nothing. Pressed 3,000 nm along thread 3.
  const pressThread = async () => {
    await evaluate(`${VIEWER}.select(null)`);
    await atRest();
    const at = await evaluate(`(() => { const v = ${VIEWER}, lens = v.current, model = lens.arms[0].scene.body.model, at = model.out[2].clone().multiplyScalar(3000); lens.stage.scene.updateMatrixWorld(true); at.applyMatrix4(model.inMount[2].matrixWorld); v.stage.project(at, at); return { x: at.x, y: at.y }; })()`);
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    return until(`${VIEWER}.state.selected === "spatial:rates-1:part-2"`, 4000);
  };
  const lineLevel = await evaluate(`${LENS}.arms[0].scene.body.model.threads[2].tube === null || !${LENS}.arms[0].scene.body.model.threads[2].tube.parent.visible`);
  check("a press on a thread chooses its turning part, where the thread is drawn as a line", (await pressThread()) && lineLevel, JSON.stringify({ lineLevel, selected: await evaluate(`${VIEWER}.state.selected`) }));
  await caught("a press on a thread, with what a press finds it by taken away", pressThread, `${LENS}.arms[0].scene.body.model.threads.forEach((thread) => (thread.proxy.visible = false))`, `${LENS}.arms[0].scene.body.model.threads.forEach((thread) => (thread.proxy.visible = true))`);
  await evaluate(`${VIEWER}.select(null)`);
  await atRest();
  // A press on the rod chooses the run's own part, and its panel says what it is drawn as.
  const rodOnScreen = await evaluate(`(() => { const v = ${VIEWER}, arm = v.current.arms[0], out = arm.scene.group.position.clone(); v.stage.project(out, out); return { x: out.x, y: out.y }; })()`);
  for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: rodOnScreen.x, y: rodOnScreen.y, button: "left", buttons: 1, clickCount: 1, ...extra });
  const rodChosen = await until(`${VIEWER}.state.selected === "spatial:rates-1:rod-0"`, 10000);
  await atRest();
  const rodPanel = await evaluate(`(() => { const panel = ${VIEWER}.shadowRoot.querySelector("cells-panel"), terms = [...panel.querySelectorAll(".facts dt")], fact = (name) => terms.find((term) => term.textContent === name)?.nextElementSibling?.textContent || ""; return { drawn: fact("Drawn as"), plain: panel.textContent.includes("Invented numbers · no run of Cells' engine. Nothing here is a finding."), heads: [...panel.querySelectorAll(".panel-list h4")].map((head) => head.textContent.trim()), labels: [...panel.querySelectorAll(".item-label")].map((label) => label.textContent), links: panel.querySelectorAll(".item-links a").length, text: panel.textContent }; })()`);
  check("a press on the model chooses the run's own part; its panel says it is drawn as the viewer's model, an illustration, with each size and its source, the picture's own choices, and that the run's shapes are a press away", rodChosen && rodPanel.drawn === "The viewer's model of E. coli, a rod-shaped bacterium with flagella: an illustration, not a run. The run's own shapes (capsule, marker (an illustration)) are a press away, under “Drawn as” on the card." && rodPanel.plain && rodPanel.heads.includes("The model drawn · Illustration: not a run") && ["What it is", "What the run records of it", "The rod", "Its envelope", "Its flagella", "Its ribosomes", "The picture's own choices", "Sources of its sizes"].every((label) => rodPanel.labels.includes(label)) && rodPanel.links >= 8 && rodPanel.text.includes("it does not bend at a hook, trail behind the cell or join a bundle"), JSON.stringify({ ...rodPanel, text: rodPanel.text.slice(0, 200) }));
  await picture("spatial-body-panel");
  // Measured from the rod to a turning part: between their recorded places, the origins of their recorded frames; part
  // 2's mount is 500 nm back and 500 nm out, 707.11 nm from the rod's middle at every time.
  await press(".sp-measure-from");
  await until(`${LENS}.measureFrom === "spatial:rates-1:rod-0"`, 10000);
  await evaluate(`${VIEWER}.select("spatial:rates-1:part-1")`);
  await atRest();
  distanceWords = await measured();
  check("measuring reads the run's recorded places with the model drawn: 707.11 nm from the rod to its second turning part", distanceWords.startsWith("707.11 nm between Rod and Turning part 2 at 0.039063 s: the distance between their recorded places"), distanceWords);
  await press(".sp-measure-stop");
  await evaluate(`${VIEWER}.select(null)`);
  await atRest();
  // Colour by a quantity of the rod: the level is -80 + 40 n / 256 mV at step n (and -80 + 20 n / 256 in the second
  // run), so the scale both arms share runs from -80 to -40. At step 64 the first run's is -70, a quarter of the way:
  // the page's second step of its ramp; the second run's is -75, half way between its first step and its second.
  await evaluate(`${LENS}.seek(0.5)`);
  await atRest();
  await colourBy("rod-level");
  const skins = () => evaluate(`${LENS}.arms.map((arm) => { const model = arm.scene.body.model, c = model.skin?.material.color; return { carrier: model.carrier, skin: Boolean(model.skin?.visible), under: model.inner.visible, colour: c ? [c.r, c.g, c.b] : null, finish: model.skin?.material.userData.finish ?? null, faint: model.threads.map((thread) => (thread.tube ?? thread.line).material.opacity) }; })`);
  const steps = await evaluate(`["--seq-0", "--seq-1"].map((name) => getComputedStyle(${VIEWER}).getPropertyValue(name).trim())`);
  const parse = (hex) => [1, 3, 5].map((n) => parseInt(hex.slice(n, n + 2), 16) / 255);
  const secondStep = await linear(steps[1]), between = await sRGB(...parse(steps[0]).map((value, n) => (value + parse(steps[1])[n]) / 2));
  let skinned = await skins();
  legendWords = await scaleWords();
  const tinted = async () => { const now = await skins(); return now[0].skin && within(now[0].colour, secondStep, 1e-4) && now[1].skin && within(now[1].colour, between, 1e-4); };
  check("coloured by a quantity of the rod, each model's envelope takes the colour of its value at the time on the scale both runs share, in the illustration's finish; the threads, which record none, are faint", (await tinted()) && skinned.every((arm) => arm.carrier === "body" && arm.finish === "illustrated" && !arm.under && arm.faint.every((opacity) => opacity < 0.3)) && legendWords.title === "LevelmV" && same(legendWords.ticks, ["-80", "-40"]) && legendWords.text.includes("A coloured illustration: its colour is the recorded quantity, its form an illustration") && legendWords.text.includes("Glass: not recorded here") && legendWords.text.includes("Illustration: not a run. The viewer's model of E. coli"), `${JSON.stringify(skinned)} ${JSON.stringify(legendWords.ticks)}`);
  await caught("the envelope's colour, read at another time, when the value is another", tinted, `${LENS}.seek(1)`, `${LENS}.seek(0.5)`);
  await picture("spatial-body-coloured");
  // The chart of a track chosen on the card still stands, both runs on it.
  await press('.sp-row .sp-name[title="An invented level of the rod, rising at a constant rate"]');
  const charted = (await until(`${LENS}.plot === "rod-level"`, 10000)) && (await evaluate(`${VIEWER}.shadowRoot.querySelectorAll(".sp-chart .sp-line").length`)) === 2;
  check("the chart of a track chosen on the card stands with the model drawn, both runs on it", charted);
  await colourBy("");
  skinned = await skins();
  check("coloured by nothing again, the model wears its own: its envelope's skin is gone, the cell under it is drawn, and its threads are whole", skinned.every((arm) => arm.carrier === null && !arm.skin && arm.under && arm.faint.every((opacity) => opacity > 0.5)), JSON.stringify(skinned));
  // Many seeks with a model drawn make no new graphics objects: the model is made once and placed again.
  const modelBefore = await objects();
  for (let k = 0; k < 30; k += 1) {
    await evaluate(`${LENS}.seek(${((k * 487) % 2000) / 1000})`);
    await until(`!${LENS}.waiting && ${LENS}.shown.time === ${LENS}.player.time`, 10000);
  }
  await atRest();
  const modelAfter = await objects();
  check("thirty seeks with the model drawn leave the picture's graphics objects as they were", same(modelBefore, modelAfter), `${JSON.stringify(modelBefore)} then ${JSON.stringify(modelAfter)}`);
  // Near: the whole cell as the Scope view draws it, its threads as tubes to scale.
  await evaluate(`${LENS}.seek(0.5)`);
  await evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0]; lens.stage.rig.setView({ target: arm.scene.group.position.clone(), distance: 4.2, azimuth: 0.6, polar: 1.2 }); lens.stage.invalidate(); })()`);
  await atRest();
  await until(`${LENS}.arms[0].scene.body.model.levelId === "near"`, 20000);
  await settled({ moving: "auto" });
  const nearLevel = await evaluate(`(() => { const model = ${LENS}.arms[0].scene.body.model; let ribosomes = 0, hairs = 0; model.root.traverse((object) => { if (object.isInstancedMesh) (object.count > 1000 ? (ribosomes += object.count) : (hairs += object.count)); }); return { level: model.levelId, ribosomes, hairs, tubes: model.threads.every((thread) => thread.tube?.visible), labels: [...${VIEWER}.shadowRoot.querySelectorAll(".label-example, .label-model")].filter((label) => !label.classList.contains("is-off")).map((label) => label.textContent) }; })()`);
  // The file counts 6,800 ribosomes, each drawn as its two subunits, and 200 to 500 hairs, of which the Scope view draws 120.
  check("near, the model is the whole cell: every ribosome the species' file counts, its hairs, and each thread a tube to scale; the picture's words keep their place on the screen", nearLevel.level === "near" && nearLevel.ribosomes === 2 * 6800 && nearLevel.hairs === 120 && nearLevel.tubes && nearLevel.labels.includes(modelWords) && nearLevel.labels.some((text) => text.includes("Invented numbers")), JSON.stringify(nearLevel));
  await picture("spatial-body-near");
  await evaluate(`${LENS}.fit()`);
  // The run's own recorded shapes are a press away: chosen, the picture, the legend and the address are as they opened.
  await chooseOn("Drawn as", "");
  await until(`${LENS}.bodies.id === null`, 10000);
  await atRest();
  onPage = await pictureWords();
  // The rod was last kept in the middle by the card's own control, a visitor's choice: it stays kept, at the scale that fits the whole path.
  const wholeAgain = await evaluate(`({ follow: ${LENS}.follow, whole: ${LENS}.scale === ${LENS}.whole })`);
  check("the run's own recorded shapes again: nothing of the model is left in the picture, its words or the address; the picture is fitted to the whole path, and the part the visitor chose to keep in the middle stays kept", same(await drawnWith(), [["shapes", 5], ["shapes", 5]]) && !onPage.labels.includes(modelWords) && !onPage.legend.includes("The viewer's model") && !/body=/.test(onPage.address) && wholeAgain.follow === "rod-0" && wholeAgain.whole && onPage.legend.includes("A shape the run records: smooth and glossy"), JSON.stringify({ address: onPage.address, ...wholeAgain, legend: onPage.legend.slice(0, 120) }));
  // By its address: the same picture with no press.
  const openByAddress = async (body) => {
    await open(`${base}?lens=experiments&package=${ROD}${body ? `&body=${body}` : ""}&time=${5 * STEP}&still=1`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
  };
  await openByAddress(MODEL);
  onPage = await pictureWords();
  const byAddressDrawn = async () => (await bothModelled()) && (await turnedRight());
  check("a link opens the same picture: the package, drawn with the model, each thread where its recorded angle puts it", (await byAddressDrawn()) && onPage.drawn === MODEL && onPage.labels.includes(modelWords) && onPage.refused.length === 0, JSON.stringify({ drawn: await drawnWith(), labels: onPage.labels }));
  // The same address with its `body=` taken away opens the run's own shapes, so the reading fails; put back, it holds again.
  await openByAddress(null);
  const withoutBody = await byAddressDrawn();
  await openByAddress(MODEL);
  check("a planted fault is caught: the same address with its body= taken away", !withoutBody && (await byAddressDrawn()), JSON.stringify({ failedWithTheFault: !withoutBody }));
  // An address that names a model there is none of says so, and the run's own shapes are drawn.
  await openByAddress("rod-bacterium.nobody");
  onPage = await pictureWords();
  check("an address that names a model there is none of draws the run's own shapes, and the card says why", same(await drawnWith(), [["shapes", 5], ["shapes", 5]]) && onPage.drawn === "" && same(onPage.refused, ["This run cannot be drawn with the model: this viewer has no model “rod-bacterium.nobody” for the species it shows. It is drawn with its own recorded shapes."]) && !onPage.labels.includes(modelWords), JSON.stringify(onPage.refused));
  // ---- a run whose turning parts' mounts are schematic (the fixture schematic-mounts: the first run of the moving
  // rod, each part's frame declared an illustration and its mount on a ring of the rod's own radius, 525 nm beyond the
  // centre of the rod's rear cap, turning about the rod's -x). The run records that each part turns, and not where it
  // stands on the rod: the model puts each thread's foot at the point of the rod's surface nearest the declared mount,
  // 500 nm from the cap's centre (-750, 0, 0) towards the mount 725 nm from it, so at (-750 - 10,500/29,
  // (10,000/29) cos a, (10,000/29) sin a) for part k at a = 72 k degrees, 225 nm from the mount. The thread is turned
  // by its part's recorded angle, (12 + k)/16 of a turn a step, about the axis through that foot, and no more.
  await open(`${base}?lens=experiments&package=schematic-mounts&body=${MODEL}&time=${5 * STEP}&still=1`);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await atRest();
  onPage = await pictureWords();
  const footWanted = (k) => [-750 - 10500 / 29, (10000 / 29) * Math.cos((2 * Math.PI * k) / 5), (10000 / 29) * Math.sin((2 * Math.PI * k) / 5)];
  /** A point given in thread k's mount coordinates, where it is drawn now: in the rod's own frame, in the run's nanometres. */
  const inRod = (k, point) => evaluate(`(() => { const lens = ${LENS}, model = lens.arms[0].scene.body.model, at = new (lens.root.position.constructor)(${point.join(", ")}); lens.stage.scene.updateMatrixWorld(true); return at.applyMatrix4(model.inMount[${k}].matrixWorld).applyMatrix4(model.body.matrixWorld.clone().invert()).toArray(); })()`);
  const feetRight = async () => {
    for (let k = 0; k < 5; k += 1) {
      const point = await threadPoint(k), foot = footWanted(k);
      const turned = new T.Vector3(...point).applyAxisAngle(new T.Vector3(0, 0, 1), (2 * Math.PI * (12 + k) * 5) / 16).applyQuaternion(new T.Quaternion(0, -Math.SQRT1_2, 0, Math.SQRT1_2)).add(new T.Vector3(...foot)).toArray();
      if (!within(await inRod(k, [0, 0, 0]), foot, 1e-3) || !within(await inRod(k, point), turned, 1e-3)) return false;
    }
    return true;
  };
  const footMoves = await evaluate(`[0, 1, 2, 3, 4].map((k) => Math.round(${LENS}.arms[0].scene.body.model.footMoved(k) * 1e6) / 1e6)`);
  check("a run whose mounts are schematic is drawn with the model: each thread's foot stands at the point of the rod's surface nearest its declared mount, 225 nm from it, and the thread is turned by its part's recorded angle about the axis through that foot", same(await drawnWith(), [["rod-bacterium", 0]]) && onPage.drawn === MODEL && onPage.refused.length === 0 && (await feetRight()) && same(footMoves, [225, 225, 225, 225, 225]), JSON.stringify({ drawn: await drawnWith(), refused: onPage.refused, footMoves, foot0: await inRod(0, [0, 0, 0]) }));
  await caught("a thread's foot, read with the model's move taken away, so that it stands on the schematic mount off the rod", feetRight, `(() => { const lens = ${LENS}, model = lens.arms[0].scene.body.model; model.keptShift = [...model.shift]; model.shift.fill(0); model.moved.fill(0); lens.show(true); })()`, `(() => { const lens = ${LENS}, model = lens.arms[0].scene.body.model; model.shift.set(model.keptShift); model.moved.fill(1); lens.show(true); })()`);
  await evaluate(`${VIEWER}.select("spatial:rates-1:part-3")`);
  await atRest();
  const footPanel = await evaluate(`(() => { const panel = ${VIEWER}.shadowRoot.querySelector("cells-panel"); return { labels: [...panel.querySelectorAll(".item-label")].map((label) => label.textContent), text: panel.textContent }; })()`);
  // The legend's words on it are in view, not only there: in the note that stays at the legend's foot, whose box
  // lies in the legend's own with the legend not scrolled; and the model's key above it is read whole here too, where
  // the legend is at its longest.
  const mountsSaid = "The run's mounts are schematic: the model puts each such thread's foot on the rod's surface, at the point nearest its mount.";
  const mountsInView = () => evaluate(`(() => { const legend = ${VIEWER}.shadowRoot.querySelector("cells-legend"), note = legend.querySelector(".legend-note.is-marked"); if (!note) return false; const box = legend.getBoundingClientRect(), at = note.getBoundingClientRect(); return note.textContent.includes(${JSON.stringify(mountsSaid)}) && legend.scrollTop === 0 && at.height > 0 && at.top >= box.top && at.bottom <= box.bottom + 0.5 && at.top >= 0 && at.bottom <= innerHeight; })()`);
  const schematicInView = async () => (await mountsInView()) && (await keyWhole());
  check("the legend says that the run's mounts are schematic and where the model put the feet, in view under the model's key with nothing scrolled, and a part's panel says where its own foot stands", (await schematicInView()) && footPanel.labels.includes("Where its foot stands") && footPanel.text.includes("The run declares this part's mount an illustration: it does not record where the part stands on the rod. The model puts its thread's foot at the point of the rod's surface nearest that mount, 225 nm from it."), JSON.stringify({ labels: footPanel.labels, legend: onPage.legend.slice(0, 160) }));
  await caught("that the legend's words on the schematic mounts are in view, read with the legend scrolled to its other words", schematicInView, `${VIEWER}.shadowRoot.querySelector("cells-legend").scrollTop = 60`, `${VIEWER}.shadowRoot.querySelector("cells-legend").scrollTop = 0`);
  await evaluate(`(${VIEWER}.select(null), ${LENS}.stage.rig.setView({ distance: 1.5, azimuth: -1.2, polar: 1.25 }), ${LENS}.stage.invalidate())`);
  await atRest();
  await picture("spatial-body-schematic");
  // With a colour chosen the legend keeps to its shortest words, and those on the mounts are among them, still in view.
  await chooseOn("Colour by", "rod-level");
  await until(`${LENS}.colourChoice === "rod-level" && !${LENS}.reading`, 20000);
  await atRest();
  check("with a colour chosen the legend still says that the run's mounts are schematic, in view under the model's key", await schematicInView(), JSON.stringify({ key: await keyRead(), mounts: await mountsInView() }));
  await picture("spatial-body-schematic-coloured");
  await chooseOn("Colour by", "");
  await atRest();
  // ---- the path a part has taken (src/lenses/spatial_path.js), on the fixture of the moving rod. What a path must be
  // is written here by hand from the fixture's own rule: the rod starts at (40,000, -20,000, 5,000) nm and moves 200 nm
  // a step (150 in the second run) along its own +x for 96 steps, stands and turns a quarter turn over 32 steps, moves
  // on 64 steps along the world's +y, turns again over 32 steps, and moves on 32 steps along the world's -x. Its
  // reading, on a slower stream of its own, is n/8 at step n by the track's own rule (a straight line between two
  // readings eight steps apart), and nothing from step 33 to step 47 (the reading at step 40 is masked).
  const rodPlace = (n, rate = 1) => {
    const step = 200 * rate;
    if (n <= 96) return [40000 + step * n, -20000, 5000];
    if (n <= 128) return [40000 + step * 96, -20000, 5000];
    if (n <= 192) return [40000 + step * 96, -20000 + step * (n - 128), 5000];
    if (n <= 224) return [40000 + step * 96, -20000 + step * 64, 5000];
    return [40000 + step * 96 - step * (n - 224), -20000 + step * 64, 5000];
  };
  const openPath = async (query) => {
    await open(`${base}?lens=experiments&package=${ROD}${query}`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await until(`!${LENS}.pending`, 30000);
    await atRest();
  };
  /** What each arm draws of its path: how many places, the row it is drawn up to, the rows of the part so far and of the part to come, and whether the part to come is shown. */
  const pathDrawn = () => evaluate(`${LENS}.arms.map((arm) => { const trail = arm.scene.path; if (!trail) return null; const past = trail.drawn("past"), ahead = trail.drawn("ahead"); return { places: trail.places.n, row: trail.row, past: past.map((rows) => [rows[0], rows.at(-1), rows.length]), ahead: ahead.map((rows) => [rows[0], rows.at(-1), rows.length]), whole: trail.drawnAhead.every((line) => line.visible), faint: trail.drawnAhead[0].material.opacity }; })`);
  await openPath(`&time=${64 * STEP}&still=1`);
  const pathOptions = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Path"] option')].map((option) => option.textContent)`);
  const noPath = await pathDrawn();
  await chooseOn("Path", "sofar");
  await until(`${LENS}.paths.mode === "sofar" && !${LENS}.pending`, 20000);
  await atRest();
  const pathChosen = async () => { const drawn = await pathDrawn(); return drawn.every((arm) => arm && arm.places === 257 && arm.row === 64 && same(arm.past, [[0, 64, 65]]) && !arm.whole); };
  onPage = await pictureWords();
  check("“Path” on the card draws each arm's path so far: the rod's 257 saved places, joined up to the playhead's own; the address carries the choice with the package; and no package opens with one", same(pathOptions, ["None", "So far", "Whole"]) && same(noPath, [null, null]) && (await pathChosen()) && /[?&]path=sofar(&|$)/.test(onPage.address) && /[?&]package=moving-rod(&|$)/.test(onPage.address), JSON.stringify({ pathOptions, noPath, drawn: await pathDrawn(), address: onPage.address }));
  await caught("that a path is drawn, read with the path taken away", pathChosen, `${LENS}.setPath(null)`, `${LENS}.setPath("sofar")`);
  await until(`!${LENS}.pending`, 20000);
  // Its points are the saved places, each where it was saved: every one of both arms' against the fixture's rule, and
  // the place at the playhead where the rod itself is drawn.
  const pathPoints = () => evaluate(`${LENS}.arms.map((arm) => { const trail = arm.scene.path, points = trail.past.attributes.position.array; return Array.from({ length: trail.places.n }, (_, row) => [0, 1, 2].map((axis) => points[3 * row + axis] + trail.base[axis])); })`);
  const pointsRight = async () => { const points = await pathPoints(); return points.every((arm, k) => arm.length === 257 && arm.every((point, n) => within(point, rodPlace(n, RATES[k]), 2e-3))); };
  const endAtBody = await evaluate(`(() => { const lens = ${LENS}; lens.stage.scene.updateMatrixWorld(true); return lens.arms.map((arm) => { const trail = arm.scene.path, points = trail.past.attributes.position.array, at = new (lens.root.position.constructor)(points[3 * 64], points[3 * 64 + 1], points[3 * 64 + 2]).applyMatrix4(trail.group.matrixWorld), frame = arm.run.frame("rod-frame", lens.timeOf(arm), "at"), origin = lens.originOf(arm, lens.timeOf(arm), "at"); return [at.x - (arm.offset + (frame.position[0] - origin[0]) * lens.scale), at.y - (frame.position[1] - origin[1]) * lens.scale, at.z - (frame.position[2] - origin[2]) * lens.scale]; }); })()`);
  check("the path's points are the saved places: each of the 257 of each arm where the fixture's rule puts it, and the place at the playhead where the rod itself is drawn", (await pointsRight()) && endAtBody.every((off) => off.every((value) => Math.abs(value) < 1e-6)), JSON.stringify({ endAtBody, sample: (await pathPoints())[1][200] }));
  await caught("a saved place, read with one point of the line moved half a micrometre", pointsRight, `(() => { const trail = ${LENS}.arms[1].scene.path; trail.past.attributes.position.array[3 * 128] += 500; })()`, `(() => { const trail = ${LENS}.arms[1].scene.path; trail.past.attributes.position.array[3 * 128] -= 500; })()`);
  // So far ends on the playhead's own saved sample: on both sides of the event at 0.75 s (step 96, where a part
  // reverses), and on the earlier sample between two.
  const soFarAt = async (time, side) => {
    await evaluate(`${LENS}.seek(${time}, ${JSON.stringify(side)})`);
    await until(`!${LENS}.pending`, 20000);
    await atRest();
    return (await pathDrawn()).map((arm) => [arm.row, arm.past.length, arm.past[0]?.[1]]);
  };
  const sides = { before: await soFarAt(96 * STEP, "before"), at: await soFarAt(96 * STEP, "at"), between: await soFarAt(96.5 * STEP, "at") };
  const endsOnSample = async () => same(await soFarAt(96 * STEP, "at"), [[96, 1, 96], [96, 1, 96]]);
  check("the path so far ends exactly on the playhead's saved sample: just before the event at 0.75 s and at it, and on the earlier sample between two", same(sides.before, [[96, 1, 96], [96, 1, 96]]) && same(sides.at, [[96, 1, 96], [96, 1, 96]]) && same(sides.between, [[96, 1, 96], [96, 1, 96]]), JSON.stringify(sides));
  const oneLater = await soFarAt(97 * STEP, "at");
  check("a planted fault is caught: where the path so far ends, read one saved sample later", !same(oneLater, [[96, 1, 96], [96, 1, 96]]) && (await endsOnSample()), JSON.stringify(oneLater));
  // Whole: every place, the part still to come fainter; and the legend's words, with the path's own key read whole.
  await chooseOn("Path", "whole");
  await until(`${LENS}.paths.mode === "whole" && !${LENS}.pending`, 20000);
  await atRest();
  const wholeDrawn = await pathDrawn();
  onPage = await pictureWords();
  const pathKey = () => evaluate(`(() => { const legend = ${VIEWER}.shadowRoot.querySelector("cells-legend"), item = [...legend.querySelectorAll(".legend-item")].find((found) => found.textContent.includes("The path of Rod")), note = legend.querySelector(".legend-note.is-marked"); if (!item || !note) return { found: false }; const box = legend.getBoundingClientRect(), at = item.getBoundingClientRect(), foot = note.getBoundingClientRect(); return { found: true, text: item.querySelector(".legend-label").textContent, scrolled: legend.scrollTop, inside: at.height > 0 && at.top >= box.top && at.bottom <= box.bottom, above: at.bottom <= foot.top + 0.5, said: note.textContent.includes("The path is the run's saved places of Rod, joined straight from each to the next.") && foot.bottom <= box.bottom + 0.5 }; })()`);
  const pathKeyWhole = async () => { const key = await pathKey(); return key.found && key.text === "The path of Rod: its saved places, joined" && key.scrolled === 0 && key.inside && key.above && key.said; };
  check("a whole path draws every saved place, the part still to come fainter; the legend has the path's own key, read whole without scrolling, and says in view that the path is the run's saved places joined", wholeDrawn.every((arm) => arm.whole && arm.faint < 0.5 && same(arm.past, [[0, 96, 97]]) && same(arm.ahead, [[96, 256, 161]])) && (await pathKeyWhole()) && onPage.legend.includes("Nothing is drawn between two saved places but the straight line that joins them") && onPage.legend.includes("All of the path is drawn: the part still to come is fainter.") && /[?&]path=whole(&|$)/.test(onPage.address), JSON.stringify({ wholeDrawn, key: await pathKey() }));
  await caught("the path's key in the legend, read with the note at the legend's foot made tall enough to cover it", pathKeyWhole, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = "700px"`, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = ""`);
  await picture("spatial-path-whole");
  // Colour along the path: by the reading, which is saved at other times than the rod's places. The scale runs from 0
  // to 32, so the page's ramp of a magnitude has its five stops at steps 0, 64, 128, 192 and 256; three of them are read
  // here (64, 128, 192: #3987e5, #256abf, #184f95), and the places with no value (33 to 47, while the rod moves) are in
  // the look of no value (#5f666d). Then the drawn picture itself is read, with the camera brought near the places
  // about step 40 so that a stretch is some pixels long: every stretch behind the playhead (which stands at step 96)
  // is drawn at its full strength.
  await colourBy("rod-reading");
  await until(`!${LENS}.pending`, 30000);
  await atRest();
  const pathColours = () => evaluate(`(() => { const trail = ${LENS}.arms[0].scene.path; return { at: [64, 128, 192].map((row) => trail.colourAt(row)), none: Array.from({ length: 257 }, (_, row) => row).filter((row) => trail.colourAt(row) === "#5f666d"), values: [4, 96, 112, 250].map((row) => trail.valued.values[row]), at48: trail.colourAt(48), at32: trail.colourAt(32) }; })()`);
  const coloured = await pathColours();
  onPage = await pictureWords();
  const keyWithColour = await pathKeyWhole(); // beside a scale, the path's key is still read whole
  // What the path's colour is stands in the note that stays in the legend's view, not only among the words that scroll.
  const colourInView = (words) => evaluate(`(() => { const legend = ${VIEWER}.shadowRoot.querySelector("cells-legend"), note = legend.querySelector(".legend-note.is-marked"); if (!note) return false; const box = legend.getBoundingClientRect(), at = note.getBoundingClientRect(); return note.textContent.includes(${JSON.stringify(words)}) && legend.scrollTop === 0 && at.top >= box.top && at.bottom <= box.bottom + 0.5 && at.bottom <= innerHeight; })()`);
  const colourSaid = await colourInView("Its colour is the recorded Reading where the body then was.");
  await picture("spatial-path-coloured");
  await evaluate(`(() => { const lens = ${LENS}, trail = lens.arms[0].scene.path, points = trail.past.attributes.position.array; lens.stage.scene.updateMatrixWorld(true); const at = new (lens.root.position.constructor)(points[120], points[121], points[122]).applyMatrix4(trail.group.matrixWorld); lens.stage.rig.setView({ target: at, distance: 1.6, azimuth: 0, polar: 1.12 }); lens.stage.invalidate(); })()`);
  await atRest();
  /**
   * The colours drawn about a point of the first arm's path: `share` of the way from one saved place to the next. A
   * block of the picture's own pixels, read as the frame is drawn.
   */
  const pathPixels = (from, share) => evaluate(`(() => { const v = ${VIEWER}, lens = v.current, trail = lens.arms[0].scene.path, points = trail.past.attributes.position.array, Vector = lens.root.position.constructor; lens.stage.scene.updateMatrixWorld(true); const a = new Vector(points[3 * ${from}], points[3 * ${from} + 1], points[3 * ${from} + 2]), b = new Vector(points[3 * ${from} + 3], points[3 * ${from} + 4], points[3 * ${from} + 5]), at = a.lerp(b, ${share}).applyMatrix4(trail.group.matrixWorld).project(lens.stage.camera); const gl = lens.stage.renderer.getContext(), x = Math.round((at.x + 1) / 2 * gl.drawingBufferWidth), y = Math.round((at.y + 1) / 2 * gl.drawingBufferHeight), size = 3, out = new Uint8Array(size * size * 4); lens.stage.draw(); lens.stage.renderer.setRenderTarget(null); gl.readPixels(x - 1, y - 1, size, size, gl.RGBA, gl.UNSIGNED_BYTE, out); const a2 = new Vector(points[3 * ${from}], points[3 * ${from} + 1], points[3 * ${from} + 2]).applyMatrix4(trail.group.matrixWorld).project(lens.stage.camera), b2 = new Vector(points[3 * ${from} + 3], points[3 * ${from} + 4], points[3 * ${from} + 5]).applyMatrix4(trail.group.matrixWorld).project(lens.stage.camera); return { pixels: Array.from({ length: size * size }, (_, k) => [out[4 * k], out[4 * k + 1], out[4 * k + 2]]), long: Math.hypot((b2.x - a2.x) / 2 * gl.drawingBufferWidth, (b2.y - a2.y) / 2 * gl.drawingBufferHeight) }; })()`);
  const bytesOf = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16));
  const drawnIn = async (from, share, hex) => (await pathPixels(from, share)).pixels.some((pixel) => pixel.every((value, n) => Math.abs(value - bytesOf(hex)[n]) <= 3));
  // The stretch from step 39 to step 40 ends where no value stands: grey. The stretch from 47 to 48 ends at a place with
  // a value, and is in that value's colour from end to end, also right beside the grey place it leaves: no colour is
  // blended from one place to the next. And the stretch from 32 to 33 is grey right beside the coloured place it leaves.
  const stretch = await pathPixels(47, 0.5);
  const drawnRight = async () => (await drawnIn(39, 0.5, "#5f666d")) && (await drawnIn(47, 0.5, coloured.at48)) && (await drawnIn(47, 0.2, coloured.at48)) && !(await drawnIn(47, 0.2, "#5f666d")) && (await drawnIn(32, 0.2, "#5f666d")) && !(await drawnIn(32, 0.2, coloured.at32));
  check("the path's colour is the recorded value where the body then was: the reading's own at steps 64, 128 and 192 by the track's rule, and no value from step 33 to 47; drawn, each stretch is in the colour of the place it ends at from end to end, with none blended from the place before, and grey where no value stands; the legend says so", same(coloured.at, ["#3987e5", "#256abf", "#184f95"]) && same(coloured.none, Array.from({ length: 15 }, (_, k) => 33 + k)) && within(coloured.values, [0.5, 12, 14, 31.25], 1e-9) && keyWithColour && stretch.long > 6 && (await drawnRight()) && colourSaid && onPage.legend.includes("Each stretch of the path takes the colour of the value at the saved place it ends at, read at that place's time by the quantity's own rule, and is grey where no value stands there."), JSON.stringify({ coloured: { ...coloured, none: [coloured.none[0], coloured.none.at(-1), coloured.none.length] }, stretch: { long: stretch.long, middle: stretch.pixels[4] } }));
  await caught("the colours drawn about step 40, read with the place at step 48 painted grey", drawnRight, `(() => { const trail = ${LENS}.arms[0].scene.path, c = trail.colours; trail.keptBytes = [c[144], c[145], c[146]]; c.set([0x5f, 0x66, 0x6d], 144); trail.past.attributes.color.needsUpdate = true; ${LENS}.stage.invalidate(); })()`, `(() => { const trail = ${LENS}.arms[0].scene.path; trail.colours.set(trail.keptBytes, 144); trail.past.attributes.color.needsUpdate = true; ${LENS}.stage.invalidate(); })()`);
  await picture("spatial-path-coloured-near");
  await evaluate(`${LENS}.fit()`);
  await atRest();
  await colourBy("");
  // In the dark theme the path wears the theme's light ink, and its key is still read whole.
  await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await atRest();
  const darkInk = await evaluate(`${LENS}.arms.map((arm) => arm.scene.path.colourAt(64))`);
  check("in the dark theme the path wears the theme's light ink, and its key in the legend is read whole", same(darkInk, ["#dfe6ec", "#dfe6ec"]) && (await pathKeyWhole()), JSON.stringify({ darkInk, key: await pathKey() }));
  await picture("spatial-path-dark");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await atRest();
  const lightInk = await evaluate(`${LENS}.arms.map((arm) => arm.scene.path.colourAt(64))`);
  check("a planted fault is caught: the path's ink, read in the light theme where the dark one's was held", !same(lightInk, ["#dfe6ec", "#dfe6ec"]) && same(lightInk, ["#27313b", "#27313b"]), JSON.stringify(lightInk));
  // By its address: the same picture with no press; and an address that asks for a path the viewer does not draw says so.
  await openPath(`&path=whole&time=${96 * STEP}&still=1`);
  const byPathAddress = async () => { const drawn = await pathDrawn(); return drawn.every((arm) => arm && arm.whole && arm.row === 96 && same(arm.past, [[0, 96, 97]])); };
  const addressed = await byPathAddress();
  await openPath(`&time=${96 * STEP}&still=1`);
  const withoutPath = await pathDrawn();
  await openPath(`&path=backwards&time=${96 * STEP}&still=1`);
  onPage = await pictureWords();
  check("a link opens the same path; the same address with its path= taken away draws none (the planted fault); and a path the viewer does not draw is refused on the card in words", addressed && same(withoutPath, [null, null]) && same(await pathDrawn(), [null, null]) && same(onPage.refused, ["No path is drawn: this viewer draws a path “so far” or “whole”, not “backwards”."]), JSON.stringify({ addressed, withoutPath, refused: onPage.refused }));
  // The card's two presses, with the run playing no more and the picture free to ease (no still): the whole path, and
  // back to the body. The picture eases from the one to the other, the scale bar follows, and the end is the ordinary state.
  await open(`${base}?lens=experiments&package=${ROD}&path=whole&time=${64 * STEP}`);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await evaluate(`(${LENS}.player.pause(), ${LENS}.seek(${64 * STEP}))`);
  await until(`!${LENS}.pending`, 30000);
  await atRest();
  const viewNow = () => evaluate(`(() => { const lens = ${LENS}, root = ${VIEWER}.shadowRoot; return { view: lens.pathView(), follow: lens.follow, larger: lens.scale / lens.whole, easing: Boolean(lens.ease), zoom: lens.zoomNow(), groups: lens.arms.map((arm) => [arm.scene.group.scale.x, arm.scene.group.position.x - arm.offset]), bar: lens.scaleInfo().micronsPerUnit, pressed: [...root.querySelectorAll(".sp-path-views button")].map((button) => button.getAttribute("aria-pressed")) }; })()`);
  const atWhole = await viewNow();
  await press(".sp-path-body");
  const onTheWay = await evaluate(`new Promise((resolve) => { const lens = ${LENS}, seen = []; const look = () => { seen.push([Boolean(lens.ease), lens.zoomNow(), lens.scaleInfo().micronsPerUnit]); if (lens.ease && seen.length < 400) requestAnimationFrame(look); else resolve(seen); }; look(); })`);
  await atRest();
  const atBody = await viewNow();
  const broughtToBody = async () => { const now = await viewNow(); return now.view === "body" && now.follow === "rod-0" && now.larger > 3 && !now.easing && now.zoom === 1 && now.groups.every(([size, moved]) => size === 1 && moved === 0) && same(now.pressed, ["false", "true"]); };
  const easeSteps = onTheWay.filter(([easing]) => easing);
  check("“Back to the body” brings the picture to the rod, kept in the middle at the body's scale, by an ease: the picture is drawn at scales between the two on the way, each larger than the one before, the scale bar gives the scale in effect at each, and at the end nothing of the ease is left", atWhole.view === "whole" && atWhole.follow === null && same(atWhole.pressed, ["true", "false"]) && (await broughtToBody()) && easeSteps.length >= 3 && easeSteps.every(([, zoom], k) => zoom > 0 && zoom <= 1 && (k === 0 || zoom >= easeSteps[k - 1][1])) && easeSteps.every(([, zoom, bar]) => Math.abs(bar * zoom - atBody.bar) < 1e-9 * atBody.bar) && Math.abs(atWhole.bar / atBody.bar - atBody.larger) < 1e-9 * atBody.larger, JSON.stringify({ atWhole, atBody, steps: [easeSteps.length, easeSteps[0], easeSteps.at(-1)] }));
  await picture("spatial-path-body");
  await press(".sp-path-whole");
  await atRest();
  const backAtWhole = await viewNow();
  check("“See the whole path” brings the whole path back into the picture, nothing kept in the middle; the reading that the picture stands at the body then fails (the planted fault)", backAtWhole.view === "whole" && backAtWhole.follow === null && backAtWhole.larger === 1 && !backAtWhole.easing && same(backAtWhole.pressed, ["true", "false"]) && !(await broughtToBody()), JSON.stringify(backAtWhole));
  // With a body model drawn the path is drawn with it: at the body's scale the whole cell on its path, and at the
  // path's scale the model at its far level.
  await openPath(`&path=whole&body=${MODEL}&time=${64 * STEP}&still=1`);
  const modelNear = await evaluate(`({ view: ${LENS}.pathView(), levels: ${LENS}.arms.map((arm) => arm.scene.body.model.levelId), paths: ${LENS}.arms.map((arm) => Boolean(arm.scene.path) && arm.scene.path.row) })`);
  const bothKeys = (await keyWhole()) && (await pathKeyWhole()); // the model's key and the path's, both read whole in one legend
  await picture("spatial-path-model");
  await press(".sp-path-whole");
  await until(`!${LENS}.pending`, 30000);
  await atRest();
  const modelFar = await evaluate(`({ view: ${LENS}.pathView(), follow: ${LENS}.follow, levels: ${LENS}.arms.map((arm) => arm.scene.body.model.levelId), modelled: ${LENS}.arms.map((arm) => arm.scene.body.model.constructor.id), paths: ${LENS}.arms.map((arm) => Boolean(arm.scene.path) && arm.scene.path.row) })`);
  const farLevel = async () => same(await evaluate(`${LENS}.arms.map((arm) => arm.scene.body.model.levelId)`), ["far", "far"]);
  check("a path is drawn with a body model too: at the body's scale the whole cell on its path, with the model's key and the path's both read whole in the legend, and at the path's scale the model at its far level", modelNear.view === "body" && same(modelNear.levels, ["whole", "whole"]) && same(modelNear.paths, [64, 64]) && bothKeys && modelFar.view === "whole" && modelFar.follow === null && same(modelFar.levels, ["far", "far"]) && same(modelFar.paths, [64, 64]), JSON.stringify({ modelNear, modelFar }));
  await picture("spatial-path-model-whole");
  await caught("the model's far level at the path's scale, read with the picture brought back to the body", farLevel, `${LENS}.seePath("body")`, `${LENS}.seePath("whole")`);
  // The longest legend there is: a run with schematic mounts, drawn with the model, its path whole and coloured. Both
  // keys are read whole, and the note that stays says, in view, that the mounts are schematic, that the path is the
  // saved places joined, and what its colour is.
  const openLongest = async () => {
    await open(`${base}?lens=experiments&package=schematic-mounts&body=${MODEL}&path=whole&time=${64 * STEP}&still=1`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await until(`!${LENS}.pending`, 30000);
    await colourBy("rod-reading");
    await until(`!${LENS}.pending`, 30000);
    await atRest();
  };
  const longest = async () => (await keyWhole()) && (await pathKeyWhole()) && (await mountsInView()) && (await colourInView("Its colour is the recorded Reading where the body then was."));
  await openLongest();
  check("the longest legend (schematic mounts, a body model, a path and a colour): the model's key and the path's are read whole, and the note that stays says in view that the mounts are schematic, that the path is the saved places joined, and what its colour is", await longest(), JSON.stringify({ model: await keyRead(), path: await pathKey() }));
  await caught("the longest legend's keys, read with the note at the legend's foot made tall enough to cover them", longest, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = "700px"`, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = ""`);
  await picture("spatial-path-longest-legend");
  // A run the model does not fit: the body of this fixture is a capsule 16 nm long. The model is listed, not offered, with the reason.
  await openAt("body-with-part", 0);
  const unfit = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Drawn as"] option')].map((option) => [option.value, option.textContent, option.disabled, option.title])`);
  check("a run the model does not fit: it is listed, not offered, and says why in words", unfit.length === 2 && unfit[1][0] === MODEL && unfit[1][1] === "The viewer's model of E. coli, a rod-shaped bacterium with flagella: does not fit this run" && unfit[1][2] === true && unfit[1][3].startsWith("This run cannot be drawn with it: its rod is 16 nm long and 4 nm across, more than 2 times away from the 2.5 µm by 1 µm the file of E. coli draws its cell"), JSON.stringify(unfit));
  // A package with no body to bind (a shaft on a body that stands still) is offered no model: its card is as it was
  // before there were any. Asked for by the address all the same, the card says why the run's own shapes are drawn.
  await openAt("driven-shaft", 1.25);
  const noControl = await evaluate(`${VIEWER}.shadowRoot.querySelector('select[aria-label="Drawn as"]') === null && ${VIEWER}.shadowRoot.querySelectorAll(".sp-refused").length === 0`);
  await open(`${base}?lens=experiments&package=driven-shaft&body=${MODEL}&time=1.25&still=1`);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await atRest();
  onPage = await pictureWords();
  check("a run with no recorded pose has no body for a model: its card offers none, and an address that asks for one is told why", noControl && onPage.drawn === null && same(onPage.refused, ["This run cannot be drawn with the model of E. coli, a rod-shaped bacterium with flagella: Drag 1 pN nm s/rad: no entity's frame is moved in the world by a recorded pose, so it has no body for a model to be moved by. It is drawn with its own recorded shapes."]) && same(await drawnWith(), [["shapes", 4], ["shapes", 4]]) && !onPage.labels.includes(modelWords), JSON.stringify({ noControl, drawn: onPage.drawn, refused: onPage.refused }));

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
  // On the phone's window the legend is folded; opened, the model's key is read whole there too, in the dark theme and in the light one.
  await open(`${base}?lens=experiments&package=${ROD}&body=${MODEL}&time=${5 * STEP}&still=1`);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await atRest();
  await press(".legend-toggle");
  await until(`${VIEWER}.shadowRoot.querySelector("cells-legend").classList.contains("is-open")`, 10000);
  await atRest();
  const keyNarrowDark = await keyWhole(), keyNarrowDarkRead = await keyRead();
  // And the picture's own words of the model, which are longer than the phone's window is wide, wrap inside it, and none of the page's controls lies over them (a note takes no press, so its box is compared with theirs).
  const wordsRead = () => evaluate(`(() => { const label = [...${VIEWER}.shadowRoot.querySelectorAll(".label-model")].find((found) => !found.classList.contains("is-off")); if (!label) return null; const box = label.getBoundingClientRect(), over = [...${VIEWER}.shadowRoot.querySelectorAll("button, select, a, input")].filter((control) => { const at = control.getBoundingClientRect(); return at.width > 0 && at.height > 0 && getComputedStyle(control).visibility === "visible" && at.left < box.right && at.right > box.left && at.top < box.bottom && at.bottom > box.top; }).map((control) => control.textContent.trim().slice(0, 30) || control.className); return { text: label.textContent, left: Math.round(box.left), right: Math.round(box.right), top: Math.round(box.top), bottom: Math.round(box.bottom), window: innerWidth, over, uncovered: over.length === 0 }; })()`);
  const wordsClear = async () => {
    const words = await wordsRead();
    return words?.text === modelWords && words.left >= 0 && words.right <= words.window && words.uncovered;
  };
  const wordsNarrow = await wordsRead(), wordsNarrowClear = await wordsClear();
  await caught("the picture's words of the model on the phone, read with them drawn 40 pixels higher, where the page's controls are", wordsClear, `${VIEWER}.shadowRoot.querySelector(".label-model").style.marginTop = "-40px"`, `${VIEWER}.shadowRoot.querySelector(".label-model").style.marginTop = ""`);
  await picture("spatial-body-legend-narrow-dark");
  await page("Emulation.setEmulatedMedia", { features: [] });
  await atRest();
  const keyNarrowLight = await keyWhole();
  check("on a phone's window, with the legend opened, the model's key is read whole without scrolling inside the legend, in the dark theme and in the light one; and the picture's own words of the model lie inside the window, with none of the page's controls over them", keyNarrowDark && keyNarrowLight && wordsNarrowClear, JSON.stringify({ dark: keyNarrowDarkRead, light: await keyRead(), words: wordsNarrow }));
  // The run with schematic mounts on the phone: its legend is the longest, and the key and the words on the mounts are both in view.
  await open(`${base}?lens=experiments&package=schematic-mounts&body=${MODEL}&time=${5 * STEP}&still=1`);
  await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
  await atRest();
  await press(".legend-toggle");
  await until(`${VIEWER}.shadowRoot.querySelector("cells-legend").classList.contains("is-open")`, 10000);
  await atRest();
  check("on a phone's window the legend of a run with schematic mounts shows the model's key whole and its words on the mounts, with nothing scrolled", await schematicInView(), JSON.stringify({ key: await keyRead(), mounts: await mountsInView() }));
  await picture("spatial-body-schematic-narrow");
  // A path on the phone's window: drawn as its address asks, with its key read whole and its words in view in the opened legend.
  await openPath(`&path=whole&time=${96 * STEP}&still=1`);
  await press(".legend-toggle");
  await until(`${VIEWER}.shadowRoot.querySelector("cells-legend").classList.contains("is-open")`, 10000);
  await atRest();
  check("on a phone's window a path is drawn, and in the opened legend its key is read whole with its words in view", (await byPathAddress()) && (await pathKeyWhole()), JSON.stringify({ drawn: await pathDrawn(), key: await pathKey() }));
  await caught("the path's key on the phone, read with the note at the legend's foot made tall enough to cover it", pathKeyWhole, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = "700px"`, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.minHeight = ""`);
  await picture("spatial-path-narrow");
  // And the longest legend on the phone's window, opened.
  await openLongest();
  await press(".legend-toggle");
  await until(`${VIEWER}.shadowRoot.querySelector("cells-legend").classList.contains("is-open")`, 10000);
  await atRest();
  check("on a phone's window the longest legend, opened, has both keys read whole and its words on the mounts, the path and its colour in view", await longest(), JSON.stringify({ model: await keyRead(), path: await pathKey() }));
  await picture("spatial-path-longest-legend-narrow");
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
