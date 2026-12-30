#!/usr/bin/env node
// Checks the spatial replay's view (src/lenses/spatial.js) in a real browser, with real presses through the DevTools
// protocol, on the page as the local server builds it. The packages are the conformance fixtures, whose numbers are
// invented (tools/make_replay_fixtures.py), and the engine's real run of Milestone 0, whose source package is committed
// (tests/engine-packages/m0-free-rotor), all written and packed here in a scratch folder under out/; what the page must
// show of them is written below by hand from the fixtures' own rule and the run's own parameters (speed = torque /
// drag), never read back from the page's reader. The pictures it takes go into OUT_DIR (out/check-spatial unless given).
//
//   node tools/check_spatial.mjs [OUT_DIR]                                   the whole, as one run
//   SPATIAL_PART=<part> node tools/check_spatial.mjs [OUT_DIR]               one part of it (tools/lib/spatial_parts.mjs)
//   node tools/check_spatial.mjs --packages DIR                              the packages alone, made into DIR
//
// In parts (since 12 December 2026, when the whole had reached its scenario's limit of 40 minutes): the whole browser
// check (tools/check_all.mjs) runs each part as its own scenario `spatial-<part>`, side by side, each with its own browser,
// on packages made once before them all (`--packages`, then SPATIAL_PACKAGES=DIR in each part: nothing is made or packed
// again in a part). A part runs its own sections (`section(name)` below) and, at its end, the two closing rows of its own
// page; the helpers that sections of two parts share are made before every part's sections. The rows at 256 bodies
// (CELLS_MEDIUM_256) are in a part of their own (`many`). The whole check's rows at a known head are
// tools/references/spatial_rows.json, each with its part, against which the whole browser check holds the parts' rows.
//
// What it holds:
//   - a page whose server keeps packages lists them on the Experiments landing, and a press opens one in the tab's place;
//     a page whose server keeps none is told of none: no list, and `package=` in its address opens nothing;
//   - no keep on the local page: a package opened twice, to the end of its checks, fetches every data file again at the
//     second visit, and Cache Storage holds nothing of the page's (planted: a cache opened by the page, found);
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
//   - on the same package with a stock (--stock: a held quantity of three members on two parts): the bench's list
//     offers the quantity's members once for each part; added, the member's chart stands with its controls open, and
//     another member chosen there is charted in its place and spelled in the address; a pair of one series that is
//     two parts stands refused in words; the steps stop at the changes of the member the card has chosen, and
//     follow another chosen there; and the total that one run keeps at its saved samples only is drawn as its
//     samples, a mark at each and no line through them, on the bench and on the card, each saying so. With a planted
//     fault after each;
//   - a sheet of cells and a body's surface open from the landing's list and are drawn face by face, a sheet with its
//     seams; played across a division the sheet is its new epoch's; a press on a face picks it (a cell, or a face by
//     its epoch and place, with its panel); a face quantity colours each face and a vertex quantity each vertex;
//   - the six forms open from the landing's list, each in its own form, the see-through body as glass from two sides; a
//     real press through it takes what is inside it; under a camera turned away from the opening view the words that
//     the numbers are invented keep their place at the picture's top; the ring and the helix turn sharp, and fast the
//     helix is swept and the ring is not; the helix's panel says that its shape is an illustration and what of it is
//     recorded;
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
//   - a body model among shapes of every kind (the check's own package): it stands in place of every shape of its own
//     entities, whatever its kind, and of no other's; glass, a form and a surface are drawn with it, and what of the
//     model is see-through is drawn between the glass's far sides and its near sides; a real press through the glass
//     takes the model's body; the member chosen of a quantity colours the model's envelope and the rod's path by the
//     rule that colours a shape; a value on a surface's faces colours the faces and leaves the model faint; and the
//     workbench charts two members of one quantity, asked for by the address;
//   - comparisons (revision 2.0, step 2), on the fixture comparisons and four packages made from it
//     (tools/lib/spatial_compare_packages.mjs): the opening on the first comparison; the card's list of comparisons, a
//     choice that sets the arms and the address that carries it; what was changed in the package's words, its event
//     marked on the timeline and its track charted first; repeats a press away and each a line in its case's tone; the
//     difference, said to be the viewer's; one space where the package says the runs share their coordinates, each in
//     its tone named in the legend, a press picking from either, and side by side where it does not; two models named
//     from their own views with their pairs; a sweep's chart at the playhead with its refused point; no run where
//     neither arm is one, or where the first comparison cannot be read; the page of a package of an earlier revision;
//     no cause and no verdict in the card's own words; and the card and the legend on a phone's window in the dark
//     theme. With a planted fault after each;
//   - a package's hints (revision 2.0, step 7), on the fixtures bodies-in-medium and comparisons with their documents of
//     hints, medium-taxon, and two packages made from the first (tools/lib/spatial_hints_packages.mjs): the hinted
//     opening and what the card says of it, the camera's preset placed and left, the address winning word by word, the
//     viewer's own opening by a press and by `opening=viewer`, applied once, the way back, a dropped document and one not
//     read, the whole picture by itself, and the card on a phone's window in the dark look; and the four additions to an
//     opening (section 18.19: a field's ways, what moved, the trails, a part's card), with field-rule's package of ways it
//     cannot take, each "never draw" planted, and the whole picture by the hint alone against the address that spells it
//     out, at 32 bodies and at 256 where a package of them is given; its rows in tools/lib/spatial_hints_rows.mjs.
//   - a fetch that did not arrive (section 18.10), its rows in tools/lib/spatial_fetch_rows.mjs, on field-grid and two
//     packages made from it (tools/lib/spatial_fetch_packages.mjs): a field's row file dropped once by the browser
//     (the protocol's Fetch domain), tried again and said on the card, the run's check ending sound; dropped until
//     “Try again”, the run not refused, the press bringing it; a file taken away refused at once as not there, and wrong
//     bytes refused, neither waited for; the card's line on a phone's window in the dark theme. With a planted fault after
//     each "never draw" row;
//   - a field given by a rule (revision 2.0, step 3), on the fixture field-rule and five packages made from it
//     (tools/lib/spatial_field_packages.mjs), its rows in tools/lib/spatial_field_rows.mjs: the page with no field chosen
//     as it was; the field offered on the card with its unit, its epoch, form and origin at the playhead, and the address;
//     a slice in the rule's colours, the reader's value at each place read off the picture, only inside a box, moved and
//     turned on the card and opened again by its address, over the scene in sight where a rule has no edge (a gradient
//     with no edge, its ends read at that scene's corners), and the look of no value where no epoch holds the time; a
//     level surface of a gradient, a step's plane as a jump, none for a uniform field or a zero gradient, with the card's
//     words why; one scale for both runs from the rule's own numbers, shared with the level the bodies met, and ends set
//     by hand; a probe's panel with the reader's value, place, epoch, form and origin, or its reason for none, in the
//     world's frame and in a frame of the field's own; the change of epoch at its instant, marked on the timeline; the
//     level met charted with its field's name, and under its own name where it is not sampled from the field; a
//     comparison's change, each arm's rule and each arm's picture saying the same, and one run's field at a time in one
//     space; no fog; bodies coloured by the level met only at its saved samples; and the card and the legend on a phone's
//     window in the dark theme. With a planted fault after each "never draw" row;
//   - a population (revision 2.0, step 5), on the fixture populations, the same at 2,000 bodies (its maker's --members),
//     five packages made from it (tools/lib/spatial_population_packages.mjs) and the check's own bodies in a medium in two
//     runs (bodies-in-medium), its rows in tools/lib/spatial_population_rows.mjs: one draw for each shape, each body
//     given where the fixture's rule puts it and heading where it points, every form a population's shape may have, and
//     a shape not drawn yet named with why; a body followed at a finer step drawn once, by its own shape; a division as
//     recorded and no process, and nothing between samples past the places' policy; flat marks for bodies of a few
//     pixels, said to be the picture's detail; colour by a body's quantity on the scale's own map; a press that picks a
//     body, its panel with its life, its parent and its daughters, kept in the middle, and its path; the list of parts'
//     one line with the viewer's count, and a body found by its number there and on the card; a chart that names a
//     body; the viewer's own count and histogram labelled as its own, and a run's words where it saved only some;
//     lineage off as it opens and labelled as the picture's own; two arms each with a population, side by side and in
//     one space, and a field under them on one scale; and the card and the legend on a phone's window in the dark
//     theme. With a planted fault after each "never draw" row;
//   - a large sheet and a recorded summary (revision 2.0, step 5), their rows in tools/lib/spatial_sheet_rows.mjs: the
//     fixture junctions-compact is the picture of the fixture junctions' sheet stated entity by entity, pixel for pixel,
//     at five times, uncoloured and coloured (against the check's own junctions-recorded, whose seam is stated as the
//     compact form's is), and so is it with its cells numbered apart from their places (sheet-renumbered); a sheet's
//     cells are members, a press away, in the list, charted and counted by the viewer as its own; the fixture
//     populations' summaries said as what they are, the recorded count beside the viewer's and the recorded distribution
//     beside the viewer's histogram, its bins half open; and the card and the legend on a phone's window in the dark
//     theme. With a planted fault after each "never draw" row;
//   - a field given on a grid (revision 2.0, step 6), on the fixture field-grid packed with bricks of 4 cells and four
//     packages made from it (tools/lib/spatial_grid_packages.mjs), its rows in tools/lib/spatial_grid_rows.mjs: the slice
//     at level 0, each cell's pixel the reader's own value and the look of no value where the medium is left out or
//     masked, nothing outside the grid, nothing blended between cells; between saved times by the track's policy (a
//     blend within the largest gap, none past it, a field kept at its saved samples shown as saved with its time);
//     linear nodes blended and nodes known at their node only not; a coarser level drawn as the reader gives it and
//     said, the scale's ends level 0's; a late read never painted; what is held flat over a long play; the volume, its
//     opacity the picture's own and the visitor's, nothing probed in it; the level surface along cell faces, met by the
//     probe's march where the card draws it; the probe at level 0; a grid's epoch after a rule's; a quantity sampled
//     from the field on its scale; the field along a body's path; the address; the card on a phone's window in the dark
//     theme; and each run's whole check, paced on the page: being checked with its rows held, a saved row drawn, probed and
//     charted along a path only once held, a run refused at a level made wrong and its picture kept down, a late check
//     painting nothing, the visitor leaving and coming back, the store's budget held, and the card's lines on a phone's
//     window in the dark theme; the picture drawn last standing, said with its time, where a time's rows are not held
//     yet, and only where it covers what is drawn (a slice moved: the look of loading); how far a check is, said while the bodies play; and a field's read never holding the bodies (section 18.9:
//     its rows slowed, every frame of play places every body). With a planted fault after each "never draw" row;
//   - reads that never hold the bodies (section 18.9), its rows in tools/lib/spatial_reads_rows.mjs: bodies-in-medium by
//     their models with the medium's level shown and its rows slowed, at 32 bodies and at 256 where a package is given;
//   - how a part is modelled (MODELLED_PARTS.md, the view's side), on the fixture driven-shaft and five packages made from
//     it (tools/lib/spatial_modelled_packages.mjs), a run of 32 rods (rods-many) and the engine's own run, its rows in
//   - an exchange between bodies and a field, drawn, and every body's trail at once (section 16; their rows in
//     tools/lib/spatial_exchange_rows.mjs): each mark the reader's own sum on its cell over the stretch shown, every body's
//     or one body's own share, nothing between saved rows, the sign as recorded, no mark from a slot not used, nothing
//     of the field's values read for them, no late read painted, both scales with the field under them; a body's card's
//     total and rows; every body's trail joined only where the run has it, its last stretch coloured; a body's card
//     charting a quantity that lists members; and 32 bodies with five turning parts played, what a frame does counted;
//     tools/lib/spatial_modelled_rows.mjs: what the pointer is over outlined by its own shapes, and what is chosen, moving
//     with them; a part's card that says how it is modelled first, every field of each entry under its own name as the
//     run wrote it, an illustration said before anything, nothing for a part no entry applies to, no link; the source of
//     the run in the recorder's three forms; the list of what the runs model, an entry's card with what it applies to
//     marked, and the ways to it from the legend and a chart; two runs' entries side by side under their own names; the
//     address; a body's charts and its neighbours among 32; the engine's run's card; and the card on a phone's window in
//     the dark theme. With a planted fault after each "never draw" row;
//   - no script error, and nothing fetched from outside the page's own server.
//
// Every wait is on the page's own state. Chrome is what CHROME names, in a place taken through tools/lib/browser_lock.mjs.

import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as T from "three";
import { chartSheet, openRuns } from "./chart_replay.mjs";
import { acquireBrowser } from "./lib/browser_lock.mjs";
import { launchPage } from "./lib/browser_page.mjs";
import { seenRow } from "./lib/seen_text.mjs";
import { contrast } from "./lib/colour_vision.mjs";
import { VIEWER, pageWaits, sleep } from "./lib/page_waits.mjs";
import { createServer } from "./serve.mjs";
import { DEFAULT_RUNS, readReplays } from "./lib/build_page.mjs";
import { writeTestPackages } from "./lib/spatial_test_packages.mjs";
import { writeComparisonPackages } from "./lib/spatial_compare_packages.mjs";
import { FIELD_VARIANTS, writeFieldPackages } from "./lib/spatial_field_packages.mjs";
import { FIELD_PACKAGE, fieldPackage, fieldRows } from "./lib/spatial_field_rows.mjs";
import { POPULATION_VARIANTS, populationPackage, writePopulationPackages } from "./lib/spatial_population_packages.mjs";
import { POPULATION_MANY, POPULATION_MEDIUM, POPULATION_PACKAGE, populationRows } from "./lib/spatial_population_rows.mjs";
import { SHEET_RECORDED, SHEET_RENUMBERED, sheetRows } from "./lib/spatial_sheet_rows.mjs";
import { GRID_PACKAGE, GRID_VARIANTS, gridPackage, writeGridPackages, writeLevelPair } from "./lib/spatial_grid_packages.mjs";
import { gridRows } from "./lib/spatial_grid_rows.mjs";
import { MEDIUM_PACKAGE, MODELLED_PACKAGE, MODELLED_VARIANTS, modelledPackage, writeModelledPackages } from "./lib/spatial_modelled_packages.mjs";
import { modelledRows } from "./lib/spatial_modelled_rows.mjs";
import { exchangeRows } from "./lib/spatial_exchange_rows.mjs";
import { bodiesRows } from "./lib/spatial_bodies_rows.mjs";
import { readsRows } from "./lib/spatial_reads_rows.mjs";
import { writeBodyPackages } from "./lib/spatial_body_packages.mjs";
import { hintsRows } from "./lib/spatial_hints_rows.mjs";
import { FULL_TANK, cardRows } from "./lib/spatial_card_rows.mjs";
import { COMPARED_MEDIUM, COMPARED_MODELS, writeComparedMedium } from "./lib/spatial_card_packages.mjs";
import { writeHintPackages } from "./lib/spatial_hints_packages.mjs";
import { TANK_FRONT, writeTankFront } from "./lib/spatial_tank_front.mjs";
import { drawnRows } from "./lib/spatial_drawn_rows.mjs";
import { fetchRows } from "./lib/spatial_fetch_rows.mjs";
import { speedRows } from "./lib/spatial_speed_rows.mjs";
import { FETCH_VARIANTS, fetchPackage, writeFetchPackages } from "./lib/spatial_fetch_packages.mjs";
import { MARKER_PIXELS, MARK_FLOOR, markPixels } from "../src/lenses/spatial_scene.js";
import { PARTS } from "./lib/spatial_parts.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// `--packages DIR`: the packages made into DIR, with its word that they are made (ready.json), and nothing else (the whole
// browser check makes them once so, before its parts start: tools/check_all.mjs).
const MAKING_ONLY = process.argv[2] === "--packages" ? path.resolve(process.argv[3] || "") : null;
// The part asked for (SPATIAL_PART, one of tools/lib/spatial_parts.mjs's), or the whole; and the packages made before
// (SPATIAL_PACKAGES: a folder whose ready.json says they are made), or made here.
const PART = process.env.SPATIAL_PART || null;
if (PART && !PARTS[PART]) {
  console.error(`No part of the spatial check is named ${PART}: the parts are ${Object.keys(PARTS).join(", ")}.`);
  process.exit(2);
}
/** Whether a section of the check is run: every section in the whole; a part's own in a part. */
const section = (name) => !PART || PARTS[PART].includes(name);
/** The sizes at which a module's rows are run: 32 bodies in its section, 256 in its section of the rows at 256 bodies. */
const sizesOf = (name) => [...(section(name) ? [32] : []), ...(section(`${name}-256`) ? [256] : [])];
// The page's run files (out/runs: build output, never committed) are what the server builds its landing from: without
// their index, or a file it names, the page draws no list and every step below fails at its first wait with no reason.
// Said here, before anything is begun, and the check stops.
if (!MAKING_ONLY) {
  const index = await readReplays(DEFAULT_RUNS);
  const lacking = index ? index.runs.map((run) => path.join(DEFAULT_RUNS, path.basename(run.file))).filter((file) => !existsSync(file)) : [path.join(DEFAULT_RUNS, "index.json")];
  if (lacking.length) {
    console.error(`The page's run files are missing: ${lacking.slice(0, 3).map((file) => path.relative(ROOT, file)).join(", ")}${lacking.length > 3 ? ` and ${lacking.length - 3} more` : ""}. The landing draws no list without them, so this check cannot begin: build or copy them into ${path.relative(ROOT, DEFAULT_RUNS)} first.`);
    process.exit(1);
  }
}
const out = path.resolve((MAKING_ONLY ? null : process.argv[2]) || path.join(ROOT, "out", "check-spatial"));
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
// The packages: made once before into SPATIAL_PACKAGES (its ready.json), or made here (into the folder `--packages` names,
// or this run's own scratch). Made, they are only read: the parts' servers serve one folder side by side.
const SHARED = MAKING_ONLY || (process.env.SPATIAL_PACKAGES ? path.resolve(process.env.SPATIAL_PACKAGES) : null);
const made = Boolean(SHARED) && !MAKING_ONLY && existsSync(path.join(SHARED, "ready.json"));
const fixtures = path.join(scratch, "fixtures"), packages = SHARED || path.join(scratch, "packages");
if (SHARED) mkdirSync(packages, { recursive: true });
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
// A field given on a grid is packed with bricks of 4 cells, as the suite packs it, so that its levels and bricks are read.
const PACKED_WITH = { [GRID_PACKAGE]: ["--brick", "4"] };
const PACKED = ["body-with-part", "curve", "driven-shaft", "field-exchange", "field-rule", GRID_PACKAGE, "forms", "gaps", "heading", "interval", "junctions", "junctions-compact", "lives", "many-turns", "moving-rod", "populations", "schematic-mounts", "sheet", "surface", "two-clocks"];
if (!made) if (python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...PACKED).status !== 0) throw new Error("the fixtures could not be written");
if (!made) for (const name of PACKED) if (python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name), ...(PACKED_WITH[name] ?? [])).status !== 0) throw new Error(`${name} could not be packed`);
// The packages of this check's own, as tests/spatial_view.test.mjs writes them (tools/lib/spatial_test_packages.py):
// "lined-up", two runs of one body whose value is nought until a switch and then rises by 8 a second, sampled every
// 1/8 s from 0 to 1 s, the switch, an exact event, at 0.25 s in one run and at 0.5 s in the other (the tool's two-run
// packages have their events at one time in both runs, and lining two runs up at an event needs two); "flat-sheet",
// the tool's dividing sheet saying that it is flat, drawn as a slab; and "members-one", one body with a quantity of eight
// members (no fixture has members on one part, whose chart is of one member); and "rod-among-kinds", the fixture
// tool's moving rod with shapes of the newer kinds beside it and on it and two amounts of the rod as a quantity's
// members (no fixture has a body a model fits together with a surface, a form or glass).
// And "bodies-in-medium", a population of 24 bodies in a medium whose level a rule states, in two runs that share their
// coordinates (no fixture has a population in two runs, or in a field). And "junctions-recorded", the fixture junctions'
// sheet alone with its seam stated as recorded, as the compact form's is, and "sheet-renumbered", the fixture
// junctions-compact with its cells numbered apart from their faces' places (no fixture states one sheet both ways alike).
const OWN = ["lined-up", "flat-sheet", "members-one", "rod-among-kinds", POPULATION_MEDIUM, SHEET_RECORDED, SHEET_RENUMBERED, "rods-many", "exchange-many"];
if (!made) writeTestPackages(ROOT, OWN, fixtures, packages);
// The engine's real run of Milestone 0, packed here from the source package committed beside the tests: no invented
// numbers, and nothing of it read from out/ but what this check packs there.
// The committed recording (tests/engine-packages/README.md says which is the latest), served under the run's own name.
const ROTOR = "m0-free-rotor", ROTOR_SOURCE = "m0-free-rotor";
if (!made) if (python(path.join(ROOT, "tools", "pack_replay.py"), path.join(ROOT, "tests", "engine-packages", ROTOR_SOURCE), path.join(packages, ROTOR)).status !== 0) throw new Error("the engine's run could not be packed");
// The demonstration full tank (tools/make_demo_full_tank.py: invented numbers, the same bytes on every make; about 20 s to
// make and pack), for the experiments card's rows (tools/lib/spatial_card_rows.mjs).
const demoSource = path.join(fixtures, "..", "demo-source");
if (!made) if (python(path.join(ROOT, "tools", "make_demo_full_tank.py"), demoSource).status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(demoSource, FULL_TANK), path.join(packages, FULL_TANK)).status !== 0) throw new Error("the demonstration full tank could not be packed");
// And the same tank opened by its hint on a preset that frames it from the front across the window, with two charts
// (tools/lib/spatial_tank_front.mjs): the rows of a preset's picture drawn into the room the cards leave (section 18.28).
if (!made) writeTankFront(packages, packages);
// The fixture of the whole picture, `bodies-in-medium` (step 8: 32 bodies in one medium, each with its model, its five
// turning parts, an exchange and what models it), written into a folder of its own (the check's own `bodies-in-medium` is
// another package of the same name) and served as MEDIUM_PACKAGE.
const mediumFixture = path.join(fixtures, "..", "medium-fixture");
if (!made) if (python(path.join(ROOT, "tools", "make_replay_fixtures.py"), mediumFixture, "--only", "bodies-in-medium").status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(mediumFixture, "bodies-in-medium"), path.join(packages, MEDIUM_PACKAGE)).status !== 0) throw new Error("the fixture bodies-in-medium could not be packed");
// The whole picture's medium in two runs under a comparison (tools/lib/spatial_card_packages.mjs), for the experiments card's
// rows: opened as an unlisted experiment's, every choice in view (VIEWER_AND_PACKAGER.md, section 20.13).
if (!made) writeComparedMedium(ROOT, path.join(mediumFixture, "bodies-in-medium"), path.join(scratch, "card-packages"), packages);
// And the same with its bodies drawn by the viewer's model and its walls drawn for context (section 20.14).
if (!made) writeComparedMedium(ROOT, path.join(mediumFixture, "bodies-in-medium"), path.join(scratch, "card-packages"), packages, { models: true });
// The body models' own variants (tools/lib/spatial_body_packages.mjs): a rod whose entry says otherwise than the
// convention would guess, a taxon with no file, a population placed by a pose track, and one placed by its pose track
// alone, from the fixtures; and from its own folder the whole picture with a body that does not fit, with a taxon the
// viewer holds, and with every display a place takes. And the motors that stop, reverse and start again, of one rod and
// of 32 bodies (VIEWER_AND_PACKAGER.md, section 19).
const BODY_WORK = path.join(scratch, "body-variants"), BODY_VARIANTS_SHOWN = ["rod-contrary", "rod-taxon-none", "populations-posed", "populations-pose-only", "medium-mixed", "medium-taxon", "medium-displays", "rod-motors", "medium-motors", "medium-boxed"];
if (!made) writeBodyPackages(ROOT, fixtures, BODY_WORK, packages, ["rod-contrary", "rod-taxon-none", "populations-posed", "populations-pose-only", "rod-motors"]);
if (!made) writeBodyPackages(ROOT, mediumFixture, BODY_WORK, packages, ["medium-mixed", "medium-taxon", "medium-displays", "medium-motors", "medium-boxed"]);
// A package's hints (tools/lib/spatial_hints_packages.mjs): the fixture bodies-in-medium as served here, its document of
// hints dropped (its first chart given a scale), and its document's digest given wrong in the manifest (not read); and the
// fixture field-rule with a document whose field is shown first in ways it cannot take (a volume of a rule, a word no
// reader knows); and field-exchange's two runs, each giving one run alone what the document names.
const HINT_VARIANTS_SHOWN = ["medium-dropped", "medium-unread", "rule-drawn", "exchange-pair"];
if (!made) {
  const hinted = writeHintPackages(packages, path.join(scratch, "hinted"), HINT_VARIANTS_SHOWN, { sources: { "bodies-in-medium": path.join(packages, MEDIUM_PACKAGE) } });
  for (const name of HINT_VARIANTS_SHOWN) cpSync(hinted[name], path.join(packages, name), { recursive: true });
}
// And field-rule's runs with bodies-in-medium's beside them, both giving a field `level`, one on a grid that a volume takes
// and one by a rule that it does not (tools/lib/spatial_grid_packages.mjs, writeLevelPair; section 18.21).
if (!made) writeLevelPair(path.join(packages, "field-rule"), path.join(packages, MEDIUM_PACKAGE), path.join(packages, "level-pair"));
// And bodies-in-medium at 256 bodies where the check is given one, packed (CELLS_MEDIUM_256: the fixture tool's
// --medium-bodies 256, then the packager; about 40 s to pack, so not made here), served as bodies-in-medium-256 for the row
// "bodies: 13"; the row says it is skipped where none is given.
const MANY = process.env.CELLS_MEDIUM_256 && existsSync(path.join(process.env.CELLS_MEDIUM_256, "experiment_package.json")) ? "bodies-in-medium-256" : null;
if (!made) if (MANY) cpSync(process.env.CELLS_MEDIUM_256, path.join(packages, MANY), { recursive: true });
// The charts' own package (tools/make_chart_fixture.py): two runs of a wheel, a level with one sample that leaps, a
// total, five parts with states and a gate that opens, 2,049 fast samples a run. Invented numbers, and it says so.
const BUSY = "busy-parts";
if (!made) if (python(path.join(ROOT, "tools", "make_chart_fixture.py"), fixtures).status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, BUSY), path.join(packages, BUSY)).status !== 0) throw new Error("the charts' package could not be written");
// The same with a stock (--stock, 65 fast samples a run): each of the first two parts has a held quantity of three
// members, part p's member m being (n + 4 p) // (8 (m + 1)) at slow sample n, 1/16 s apart, the same in both runs.
const STOCK = "busy-stock";
if (!made) if (python(path.join(ROOT, "tools", "make_chart_fixture.py"), fixtures, "--stock", "--samples", "65").status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, STOCK), path.join(packages, STOCK)).status !== 0) throw new Error("the charts' package with a stock could not be written");
// The fixture `comparisons` (revision 2.0, step 2: a control, a sweep with a refused point, repeats, two models) and
// four packages made from it (tools/lib/spatial_compare_packages.mjs): neither arm of the opening a run; the first
// comparison of no kind; as-set's runs 12 nm along x; and as-set's lengths in um. And a package of an earlier revision
// of the contract (the driven shaft's manifest written as @2), which this viewer no longer reads.
const COMPARED = "comparisons", COMPARED_VARIANTS = ["neither", "unread", "apart", "in-um"];
if (!made) if (python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", COMPARED).status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, COMPARED), path.join(packages, COMPARED)).status !== 0) throw new Error("the comparisons could not be packed");
if (!made) writeComparisonPackages(path.join(packages, COMPARED), path.join(scratch, "compared"), COMPARED_VARIANTS);
if (!made) for (const name of COMPARED_VARIANTS) cpSync(path.join(scratch, "compared", name), path.join(packages, `${COMPARED}-${name}`), { recursive: true });
const EARLIER = "earlier-revision";
if (!made) cpSync(path.join(packages, "driven-shaft"), path.join(packages, EARLIER), { recursive: true });
if (!made) writeFileSync(path.join(packages, EARLIER, "experiment_package.json"), JSON.stringify({ ...JSON.parse(readFileSync(path.join(packages, "driven-shaft", "experiment_package.json"), "utf8")), format: "cells.experiment_package@2", schema_version: "2.0.0" }));
// And five packages made from the fixture field-rule (tools/lib/spatial_field_packages.mjs): its first epoch begun late
// and its last ended early, a gradient with no edge, a gradient of zero, a field in a frame of its own, and no quantity
// sampled from the field.
if (!made) writeFieldPackages(path.join(packages, FIELD_PACKAGE), path.join(scratch, "fields"), FIELD_VARIANTS);
if (!made) for (const name of FIELD_VARIANTS) cpSync(path.join(scratch, "fields", name), path.join(packages, fieldPackage(name)), { recursive: true });
// And the fixture populations at 2,000 bodies (its maker's own --members), and five packages made from it
// (tools/lib/spatial_population_packages.mjs): a shape of every kind a population's may be, places further apart than
// they allow a value between, places kept at their samples only, a run that says it saved only some, and a see-through shape.
if (!made) if (python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--members", "2000").status !== 0 || python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, POPULATION_MANY), path.join(packages, POPULATION_MANY)).status !== 0) throw new Error("the fixture populations at 2,000 bodies could not be written");
if (!made) writePopulationPackages(path.join(packages, POPULATION_PACKAGE), path.join(scratch, "populations"), POPULATION_VARIANTS);
if (!made) for (const name of POPULATION_VARIANTS) cpSync(path.join(scratch, "populations", name), path.join(packages, populationPackage(name)), { recursive: true });
// And four packages made from the fixture field-grid (tools/lib/spatial_grid_packages.mjs): its solved level kept at its
// saved samples only, its largest gap less than its saved times are apart, its nodes known at their node only, and a
// level of its saved row at 0.75 s made wrong by the reader test's recipe (a fault the reader's whole check refuses).
if (!made) writeGridPackages(path.join(packages, GRID_PACKAGE), path.join(scratch, "grids"), GRID_VARIANTS);
if (!made) for (const name of GRID_VARIANTS) cpSync(path.join(scratch, "grids", name), path.join(packages, gridPackage(name)), { recursive: true });
// And two packages made from the fixture field-grid for the view's fetch (tools/lib/spatial_fetch_packages.mjs): a data file
// of its field's rows taken away (the copy made without it), and that file's first byte changed.
if (!made) writeFetchPackages(path.join(packages, GRID_PACKAGE), path.join(scratch, "fetch"), FETCH_VARIANTS);
if (!made) for (const name of FETCH_VARIANTS) cpSync(path.join(scratch, "fetch", name), path.join(packages, fetchPackage(name)), { recursive: true });
// And five packages made from the fixture driven-shaft (tools/lib/spatial_modelled_packages.mjs): its body modelled by no
// entry, its two runs modelling the shaft at different detail, and its source said in each of the recorder's three
// forms and in one of none.
if (!made) writeModelledPackages(path.join(packages, MODELLED_PACKAGE), path.join(scratch, "modelled"), MODELLED_VARIANTS);
if (!made) for (const name of MODELLED_VARIANTS) cpSync(path.join(scratch, "modelled", name), path.join(packages, modelledPackage(name)), { recursive: true });
// The packages made, said so where they were made for others (ready.json), and the command ends there where it was asked
// only to make them.
if (SHARED && !made) writeFileSync(path.join(packages, "ready.json"), JSON.stringify({ made: new Date().toISOString(), many: MANY }));
if (MAKING_ONLY) {
  rmSync(scratch, { recursive: true, force: true });
  console.log(`the spatial check's packages are made in ${path.relative(process.cwd(), packages) || "."}`);
  process.exit(0);
}
const LISTED = [...PACKED, ...OWN, ROTOR, BUSY, STOCK, COMPARED, ...COMPARED_VARIANTS.map((name) => `${COMPARED}-${name}`), ...FIELD_VARIANTS.map(fieldPackage), POPULATION_MANY, ...POPULATION_VARIANTS.map(populationPackage), ...GRID_VARIANTS.map(gridPackage), ...FETCH_VARIANTS.map(fetchPackage), ...MODELLED_VARIANTS.map(modelledPackage), MEDIUM_PACKAGE, ...BODY_VARIANTS_SHOWN, ...HINT_VARIANTS_SHOWN, "level-pair", EARLIER, FULL_TANK, TANK_FRONT, COMPARED_MEDIUM, COMPARED_MODELS, ...(MANY ? [MANY] : [])].sort(); // what the server lists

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

const heard = new Set(); // listeners of every message of the protocol, for rows that hear the page's events (tools/lib/spatial_fetch_rows.mjs)
const outside = [];
const browser = await launchPage({
  chrome: chromeBinary,
  profile: release.profile,
  width: WIDTH,
  height: HEIGHT,
  // What the page's own code fetches (not its fonts, which the page's policy names): never from outside its own server.
  onMessage: (message) => {
    if (message.method === "Network.requestWillBeSent" && ["Fetch", "XHR"].includes(message.params.type) && !/^(http:\/\/127\.0\.0\.1:|data:|blob:|about:)/.test(message.params.request.url)) outside.push(message.params.request.url);
    for (const listener of heard) listener(message);
  },
});
const { page, evaluate } = browser;
await page("Network.enable");
await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
const { settled, until, stable, quiet } = pageWaits({ evaluate, asked });
const open = async (url) => {
  await page("Page.navigate", { url });
  if (!(await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000))) throw new Error("the page did not start");
};
const middle = (selector) =>
  evaluate(`(() => { const found = ${VIEWER}.shadowRoot.querySelector(${JSON.stringify(selector)}); if (!found) return null; const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return { x: box.left + box.width / 2, y: box.top + box.height / 2 }; })()`);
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
  // And no chrome asked for soon still to be built (a read that ended asks for it after the next frame: section 18.23).
  // Engine's view keeps no word of being built: `settled` alone waits for it.
  await until(`(${LENS}.built || ${LENS}.id === "engine") && !${LENS}.waiting && !${VIEWER}.chromeLater`, 30000);
  await settled({ moving: "auto" });
};

try {
  // A fresh browser's first page is loaded and never judged: its first graphics context is lost and made again.
  await open(`${base}?lens=engine&still=1`);
  await sleep(6000);

  // ---- what the sections of two parts share (tools/lib/spatial_parts.mjs): made here, before any part's sections. Each
  // stood in the section that first used it.
  const listedAll = `${VIEWER}.shadowRoot.querySelectorAll(".landing-local-open").length === ${LISTED.length}`;
  // Here a control that is not there fails its row, and the rows after it are still run (a press elsewhere stops the check).
  const pressIf = async (selector) => Boolean(await middle(selector)) && (await press(selector), true);
  // A second of frames stated at a speed, each a sixtieth of a second played (the play's speed set for the judgement, then
  // put back): what is drawn follows the judgement over the visitor's time (VIEWER_AND_PACKAGER.md, section 19.13), and a
  // second is past its fade. Its text, for a planted fault's.
  const statedFrames = (speed) => `(() => { const lens = ${LENS}, side = lens.player.side, was = lens.player.speed; lens.player.speed = ${speed}; for (let n = 0; n < 60; n += 1) for (const arm of lens.arms) { const time = lens.timeOf(arm); lens.sharpen(arm, { from: time, to: time + ${speed} / 60 }); arm.scene.place(time, side, lens.originOf(arm, time, side)); } lens.player.speed = was; lens.stage.invalidate(); })()`;
  const framed = (speed) => evaluate(statedFrames(speed));
  const objects = () => evaluate(`(() => { const memory = ${VIEWER}.stage.renderer.info.memory; return { geometries: memory.geometries, textures: memory.textures }; })()`);
  const placeOf = (name) => evaluate(`(() => { const lens = ${LENS}, arm = lens.arms[0], at = arm.scene.placeOf(${JSON.stringify(name)}); return at ? [0, 1, 2].map((n) => at.getComponent(n) / lens.scale + arm.centre[n]) : null; })()`);
  const close = (found, wanted) => Array.isArray(found) && found.every((value, k) => Math.abs(value - wanted[k]) < 1e-4);
  const openAt = async (name, time) => {
    await open(`${base}?lens=experiments&package=${name}&time=${time}&still=1`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
  };
  const colourBy = async (id) => {
    await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Colour by"]'); select.value = ${JSON.stringify(id)}; select.dispatchEvent(new Event("change")); })()`);
    await until(`!${LENS}.reading && ${id ? `${LENS}.colouring?.trackId === ${JSON.stringify(id)}` : `!${LENS}.colouring`}`, 20000);
    await atRest();
  };
  const linear = (hex) => evaluate(`(() => { const c = new (${VIEWER}.stage.sun.color.constructor)(${JSON.stringify(hex)}); return [c.r, c.g, c.b]; })()`);
  const sRGB = (r, g, b) => evaluate(`(() => { const c = new (${VIEWER}.stage.sun.color.constructor)(); c.setRGB(${r}, ${g}, ${b}, "srgb"); return [c.r, c.g, c.b]; })()`);
  const alike = (parts, wanted) => parts.length > 0 && parts.every((part) => part.blank === 0 && part.colour.every((value, n) => Math.abs(value - wanted[n]) < 1e-4));
  const scaleWords = () => evaluate(`(() => { const legend = ${VIEWER}.shadowRoot.querySelector("cells-legend"); return { title: legend.querySelector(".legend-scale-title")?.textContent || "", ticks: [...legend.querySelectorAll(".ramp-ticks span")].map((tick) => tick.textContent), steps: [...legend.querySelectorAll(".ramp-step")].map((step) => step.textContent), said: legend.querySelector(".legend-scale-said")?.textContent || "", text: legend.textContent }; })()`);
  const measured = () => evaluate(`${VIEWER}.shadowRoot.querySelector(".sp-measured")?.textContent || ""`);
  const ROD = "moving-rod", MODEL = "rod-bacterium.ecoli", STEP = 1 / 128, RATES = [1, 0.75];
  // The model with its threads rigid, the way back (VIEWER_AND_PACKAGER.md, section 19.7), as the address's word writes it:
  // the rows that hold a thread as one helix along its part's axis, as they were written for, open with it.
  const RIGID = encodeURIComponent(`${MODEL};threads=rigid`);
  const within = (found, wanted, bound) => Array.isArray(found) && found.every((value, n) => Math.abs(value - wanted[n]) < bound);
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
  const opened = async () => {
    await press(".view-toggle");
    await until(`${VIEWER}.shadowRoot.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    await atRest();
  };
  const BENCH = `${LENS}.workbench`;
  // A planted fault says something only of a row that passed: where the row before it failed, its line fails too.
  const planted = (name, caught, detail = "") => check(`planted: ${name}`, results.at(-1) === true && caught, results.at(-1) === true ? detail : "the row before it did not pass, so the fault shows nothing");
  const benchRest = async () => {
    await until(`${LENS}.built && !${LENS}.waiting && !${BENCH}.busy`, 30000);
    await settled({ moving: "auto" });
  };
  // And the values sections of two parts set and read (each set where it was, before it is read).
  let shown, found, legendWords, distanceWords;

  // ======== The landing, the values, playing, the look and the engine's run (the part `pages`'s section; tools/lib/spatial_parts.mjs).
  if (section("pages")) {
    // ---- a page whose server keeps no packages is told of none
    await open(`${plain}?lens=experiments&package=driven-shaft&still=1`);
    await until(`Boolean(${VIEWER}.landingView)`, 30000);
    // Two reads of one page in one state: one row since 14 December 2026 (the test-time audit's merges).
    const unlisted = await evaluate(`!${VIEWER}.shadowRoot.querySelector(".landing-local") && ${VIEWER}.packagesBase() === null`), openedNone = await evaluate(`${VIEWER}.state.landing === true && !${VIEWER}.state.package`);
    check("a server that keeps no packages: the landing has no list of them, and `package=` in the address opens nothing", unlisted && openedNone, JSON.stringify({ unlisted, openedNone }));

    // ---- a server that keeps packages and has no runs of the first path, as on a fresh checkout. The page opens on its
    // first tab; the Experiments tab is pressed as a producer would.
    const TAB = `${VIEWER}.shadowRoot.querySelector('.switch [data-lens="experiments"]')`;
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
    // The question and the timeline, read from one page in one state: one row since 14 December 2026 (the test-time audit's merges).
    const events = await evaluate(`${LENS}.player.run.events.length`);
    check("the card gives the package's own question, and the timeline stands with the run's two events", words.question === "How does twice the drag change the turning of a shaft under one set torque?" && Boolean(words.timeline) && events === 2, JSON.stringify({ question: words.question, timeline: Boolean(words.timeline), events }));
    check("that the numbers are invented stands on the picture and in the legend", words.labels.some((text) => text.includes("Invented numbers · no run of Cells' engine")) && words.legend.includes("Invented numbers · no run of Cells' engine"), `labels: ${words.labels.join(" | ")}; legend: ${words.legend.slice(0, 120)}`);
    await picture("spatial-opened");
    await seenRow({ check, evaluate, where: "a replay open" });

    // ---- the values at a time, at an event and just before it: the fixture's own rule, by hand.
    // Torque 64 pN nm until 2 s, then -64 until 3 s, then 0; speed = torque / drag; work = heat = torque * speed * time.
    const table = (angle, speed, work, torque) => ({ "Shaft angle": angle.map((v) => `${v} rad`), "Angular speed": speed.map((v) => `${v} rad/s`), "Work done on the shaft": work.map((v) => `${v} pN nm`), "Heat given to the surroundings": work.map((v) => `${v} pN nm`), "Torque set": torque.map((v) => `${v} pN nm`) });
    await evaluate(`${LENS}.seek(1.25)`);
    await atRest();
    shown = await values();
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
      const perUnit = (stage.camera.projectionMatrix.elements[5] * stage.height) / (2 * stage.camera.position.distanceTo(at)), pixels = size * perUnit; // by the projection, as the picture is drawn (VIEWER_AND_PACKAGER.md, section 18.28)
      // The shaft the mark is on, 0.5 nm round, on the screen there: no mark of it is drawn wider.
      const shaft = 0.5 * lens.scale * perUnit;
      // The light's picture of shadows: how far it reaches across, and how far the arms reach (each 3.2 of the picture's units from its middle).
      const box = stage.sun.shadow.camera, reach = Math.max(...lens.arms.map((arm) => Math.abs(arm.offset))) + 3.2;
      return { rich: stage.look.rich, cast: stage.sun.castShadow, solid: solid.length, shadows: solid.every((mesh) => mesh.castShadow && mesh.receiveShadow), finishes: [...new Set(solid.map((mesh) => mesh.material.userData.finish))], others: meshes.filter((mesh) => !lens.arms.some((arm) => arm.scene.group === mesh.parent)).length, pixels, shaft, across: stage.sun.position.x - stage.sun.target.position.x, box: [box.left, box.right], reach };
    })()`);
    look.wanted = markPixels(look.shaft); // MARKER_PIXELS, or the shaft's own radius on the screen where that is less
    // Three reads of one evaluate of the look on one page state: one row since 14 December 2026 (the test-time audit's merges).
    check("the view takes the stage's rich look: its parts cast soft shadows on one another with no floor under them; with two arms the light has no part across their row, so no run shades the other and its shadows cover both; every shape marked as an illustration is drawn in the illustration's finish", look.rich && look.cast && look.solid > 0 && look.shadows && look.others === 0 && look.across === 0 && look.box[0] <= -look.reach && look.box[1] >= look.reach && JSON.stringify(look.finishes) === JSON.stringify(["illustrated"]), JSON.stringify(look));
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
    // One press, read twice: one row since 14 December 2026 (the test-time audit's merges).
    const playing = await until(`${LENS}.player.playing`, 10000);
    const began = await playhead();
    const moved = playing && (await until(`${LENS}.player.time > ${began.time} + 0.2`, 20000));
    check("a press on play plays, and the playhead moves while it plays", playing && moved, JSON.stringify({ playing, began, now: await playhead() }));
    await press("cells-timeline .tl-play");
    await until(`!${LENS}.player.playing`, 10000);
    await atRest();
    const held = await playhead();
    await sleep(600);
    check("a press on pause holds the playhead and the picture's time", (await playhead()).time === held.time && (await evaluate(`${LENS}.shown.time`)) === held.time, JSON.stringify(held));
    sweep = await sweptNow();
    check("paused, the shaft is drawn sharp at its recorded angle, and its swept form is gone", !sweep.body && sweep.shaft, JSON.stringify(sweep));

    // ---- many seeks make no new graphics objects: the picture's meshes are made once and placed again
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
    // The body stands at (100, 0, 0) at 1/64 s, turned a quarter turn about +z (y goes to -x): its mark at (0, 2, 0) is at (98, 0, 0).
    await openAt("body-with-part", 1 / 64);
    found = await placeOf("body-mark");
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
    // How it is modelled leads the card (tools/lib/spatial_modelled_rows.mjs holds each of its fields); how it was recorded
    // and how it is drawn stand among its facts.
    const declared = await evaluate(`(() => { const root = ${VIEWER}.shadowRoot, terms = [...root.querySelectorAll("cells-panel .facts > dt")]; return { lead: root.querySelector("cells-panel .sp-modelled h3")?.textContent ?? null, entries: [...root.querySelectorAll("cells-panel .sp-modelled-entry")].map((entry) => entry.dataset.entry), terms: terms.map((term) => term.textContent).filter((term) => term.startsWith("How it ")), recorded: terms.find((term) => term.textContent === "How it was recorded")?.nextElementSibling?.textContent || "" }; })()`);
    check("the inspector says how a part is modelled, recorded and drawn, in the run's own words", declared.lead === "How it is modelled" && same(declared.entries, ["invented", "speed-rule"]) && same(declared.terms, ["How it was recorded", "How it is drawn"]) && declared.recorded.startsWith("The mechanics are kept at every step of 0.015625 s in 64-bit numbers"), JSON.stringify(declared));
    await picture("spatial-detail");
    await seenRow({ check, evaluate, where: "a part's panel, how it is modelled", plant: false });

    // ---- colour by value, chosen on the card. Its colours are written down by hand from the tones they are made of: the
    // viewer's diverging tones (src/ui/tissue_styles.js, light: strong blue #174a8f at the top, grey #cdd2d8 at zero), the
    // page's own ramp of a magnitude (--seq-*), and the categories' first two tones (#0072b2, #e69f00).
    await evaluate(`${VIEWER}.select(null)`);
    // A shape's colour as the scene holds it (linear), each of its parts, with whether it is drawn in the look of no value.
    const colourOf = (arm, representation) => evaluate(`(() => { const scene = ${LENS}.arms[${arm}].scene, out = []; for (const form of scene.forms.values()) form.parts.forEach((item, k) => { if (item.shape.representation_id === ${JSON.stringify(representation)}) out.push({ form: form.key, colour: [0, 1, 2].map((n) => form.mesh.instanceColor.array[k * 3 + n]), blank: form.look.getZ(k) }); }); return out; })()`);
    const options = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Colour by"] option')].map((option) => option.textContent)`);
    check("the card offers to colour by nothing, or by each quantity the shaft records", same(options, ["Nothing", "Angular speed (rad/s)", "Work done on the shaft (pN nm)", "Heat given to the surroundings (pN nm)", "Torque set (pN nm)"]), JSON.stringify(options));
    await colourBy("shaft-speed");
    // At 1.25 s drag 1 turns at 64 rad/s, the top of the scale both arms share (they run from -64 to 64): strong blue. Drag 2
    // turns at 32, three quarters up: half way between #8cb8ef and #4a8ee0, (140 + 74) / 2, (184 + 142) / 2, (239 + 224) / 2.
    const [top, three] = [await linear("#174a8f"), await sRGB(107 / 255, 163 / 255, 231.5 / 255)];
    legendWords = await scaleWords();
    check("coloured by the speed, each arm's shaft takes the colour of its value at the time, on one scale centred on zero", alike(await colourOf(0, "shaft-shape"), top) && alike(await colourOf(1, "shaft-shape"), three) && legendWords.title === "Angular speedrad/s" && same(legendWords.ticks, ["-64", "0", "64"]) && legendWords.said.startsWith("Centred on zero. Saved samples of both runs: -64 rad/s to 64 rad/s."), `${JSON.stringify(await colourOf(0, "shaft-shape"))} ${JSON.stringify(legendWords)}`);
    check("the body, which records no speed, is drawn as faint glass, and the legend says why", (await colourOf(0, "body-shape")).every((part) => part.form === "sphere:faded") && legendWords.text.includes("Glass: not recorded here") && legendWords.text.includes("A coloured illustration: its colour is the recorded quantity, its form an illustration"), legendWords.text.slice(0, 300));
    // The scale takes the legend's room, and the card above it still shows the control that chose the colour and the head of its values
    // (since the card's choices first, 13 December 2026: the heading of the fold that holds them).
    const room = await evaluate(`(() => { const v = ${VIEWER}, card = v.viewCard.getBoundingClientRect(), select = v.shadowRoot.querySelector('select[aria-label="Colour by"]').getBoundingClientRect(), table = v.shadowRoot.querySelector(".sp-fold-values > summary").getBoundingClientRect(); return { card: [card.top, card.bottom], select: [select.top, select.bottom], table: [table.top, table.bottom] }; })()`);
    check("while the picture is coloured, the card keeps its Colour by and the head of its values in sight above the legend", room.select[0] >= room.card[0] && room.select[1] <= room.card[1] && room.table[0] + 40 <= room.card[1], JSON.stringify(room));
    // The card and the legend stand in one column at the left that scrolls as one (viewer.js, fitCard; styles.js,
    // .cards-left): each drawn whole, neither a box that scrolls inside itself either way, nothing standing past the
    // card's right edge, the legend under the card, and the page itself never scrolled sideways. Planted: the card held to
    // a height of its own, as before (a small box with its own scroll bar above a long legend), found.
    const column = () => evaluate(`(() => {
      const v = ${VIEWER}, card = v.viewCard, legend = v.legend, column = card.parentElement, inner = (el) => { const box = el.getBoundingClientRect(); return el.scrollHeight > Math.round(box.height) + 1 || el.scrollWidth > Math.round(box.width) + 1; };
      const edge = card.getBoundingClientRect().right, past = [...card.querySelectorAll("*")].filter((el) => { const b = el.getBoundingClientRect(); return b.width > 0 && b.right > edge + 0.5; }).length;
      // The legend's own lines begin under the card (its box reaches up behind the card, styles.js: its look from there).
      const first = [...legend.querySelectorAll(".legend-body > *")].find((el) => getComputedStyle(el).position !== "sticky" && el.getClientRects().length);
      // Its colour bar block, where it has one: in view at the column's head (pinned at its foot, or in its place), and at the
      // column's end in its place under the card, covering none of it.
      const block = legend.querySelector(".legend-scale-block"), view = column.getBoundingClientRect(), seen = (b) => b.top >= view.top - 0.5 && b.bottom <= view.bottom + 0.5;
      column.scrollTop = 0;
      const atHead = block ? seen(block.getBoundingClientRect()) : true;
      column.scrollTop = column.scrollHeight;
      const atEnd = block ? block.getBoundingClientRect().top >= card.getBoundingClientRect().bottom - 0.5 : true;
      column.scrollTop = 0;
      return { one: column === legend.parentElement && column.classList.contains("cards-left") && getComputedStyle(column).display === "flex", card: inner(card), legend: inner(legend), past, under: !first || first.getBoundingClientRect().top >= card.getBoundingClientRect().bottom, block: Boolean(block), atHead, atEnd, sideways: document.documentElement.scrollWidth > innerWidth || column.scrollWidth > column.getBoundingClientRect().width + 1 };
    })()`);
    const asOne = (found) => found.one && !found.card && !found.legend && found.past === 0 && found.under && found.atHead && found.atEnd && !found.sideways;
    const columnFound = await column();
    check("the card and the legend stand in one column that scrolls as one: each whole, neither scrolling inside itself either way, nothing past the card's edge, the legend under the card, its colour bar in view at the column's head and in its place under the card at its end", asOne(columnFound) && columnFound.block, JSON.stringify(columnFound));
    await evaluate(`(${VIEWER}.viewCard.style.maxHeight = "150px", true)`);
    await atRest();
    const capped = await column();
    await evaluate(`(${VIEWER}.viewCard.style.maxHeight = "", true)`);
    await atRest();
    const freed = await column();
    check("a planted fault is caught: the card held to a height of its own, scrolling inside itself above the legend", !asOne(capped) && capped.card && asOne(freed), JSON.stringify({ capped, freed }));
    // What is pinned at the column's foot is at most PINNED_MOST of its height, given to the colour bar and the keys held
    // in view before an example's note (viewer.js, liftCards): a note of 0.55 of the column's height, which with the bar
    // would pass it, stands in its place in the legend while the bar stays pinned in view; one taller than the column
    // likewise, and the card's head is still met at the column's head. Planted: the long note pinned at the foot as
    // before, over the card; the note pinned before the bar, the bar let go. This package's legend holds no such note
    // here: its last note is marked as one for the row (or one is made), and let go after it. The note is held for the row
    // too (`is-held`: one that says a mark standing nowhere else in view, section 20.12, point 6), since a note not held is
    // never pinned.
    const longNote = (share, plant = "") => evaluate(`(async () => {
      const v = ${VIEWER}, root = v.shadowRoot, column = root.querySelector(".cards-left"), body = v.legend.querySelector(".legend-body"), bar = v.legend.querySelector(".legend-scale-block");
      let note = v.legend.querySelector(".legend-note.is-marked"), marked = false, made = false;
      if (!note) {
        note = [...v.legend.querySelectorAll(".legend-note")].pop() ?? null;
        if (note) {
          note.classList.add("is-marked");
          marked = true;
        } else if (body) {
          note = Object.assign(document.createElement("div"), { className: "legend-note legend-note-plain is-marked" });
          body.append(note);
          made = true;
        }
      }
      if (!note || !bar) return { note: Boolean(note), bar: Boolean(bar) };
      const held = !note.classList.contains("is-held");
      if (held) note.classList.add("is-held");
      const frame = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      note.style.minHeight = Math.ceil(${share} * column.offsetHeight) + 6 + "px";
      v.liftCards();
      ${plant}
      column.scrollTop = 0;
      await frame();
      const c = column.getBoundingClientRect(), card = v.viewCard.getBoundingClientRect(), b = bar.getBoundingClientRect(), hit = root.elementFromPoint(card.left + 40, Math.max(c.top, card.top) + 24);
      const found = { note: true, bar: true, tall: note.offsetHeight > column.offsetHeight, met: Boolean(hit && v.viewCard.contains(hit)), position: getComputedStyle(note).position, barSeen: b.top >= c.top - 0.5 && b.bottom <= c.bottom + 0.5, barPosition: getComputedStyle(bar).position };
      Object.assign(note.style, { minHeight: "", position: "" });
      bar.style.position = "";
      if (held) note.classList.remove("is-held");
      if (marked) note.classList.remove("is-marked");
      if (made) note.remove();
      v.liftCards();
      await frame();
      return { ...found, marked, made };
    })()`);
    const halfFound = await longNote(0.55), longFound = await longNote(1.5);
    const longPlanted = await longNote(1.5, 'note.style.position = "";'), orderPlanted = await longNote(0.55, 'note.style.position = ""; bar.style.position = "static";');
    check("a note of an example's words yields to the colour bar and the keys held in view: at 0.55 of the column's height it stands in its place in the legend and the bar stays pinned in view; taller than the column, likewise, and the card's head is met at the column's head", halfFound.note && halfFound.bar && !halfFound.tall && halfFound.position === "static" && halfFound.barPosition === "sticky" && halfFound.barSeen && longFound.tall && longFound.met && longFound.position === "static" && longFound.barSeen, JSON.stringify({ halfFound, longFound }));
    check("a planted fault is caught: a note taller than the column pinned at its foot as before, over the card", longPlanted.note && longPlanted.tall && !longPlanted.met && longPlanted.position === "sticky", JSON.stringify(longPlanted));
    // (Caught as the row above would catch it: the bar no longer held, or out of view. With the experiments card's choices
    // first and its long words folded, section 20.12, the card is short, and a bar let go stands in its place under it.)
    check("a planted fault is caught: the note pinned before the colour bar, the bar let go out of view", orderPlanted.note && orderPlanted.position === "sticky" && !(orderPlanted.barPosition === "sticky" && orderPlanted.barSeen), JSON.stringify(orderPlanted));
    // The replay's bar clears the left column in every layout a wide window has: as opened, with the charts open, with a
    // part's panel open, and with both, at this window's size and at the narrowest that is still wide (761 pixels; at 760
    // and under the page takes the phone's layout): its play button wholly seen, inside the bar, right of the column, and
    // what a press at its middle and about it meets. Planted: the bar where it stood before the column (268
    // pixels from the left), found where the card reaches the foot.
    const barClear = (plant = "") => evaluate(`(async () => {
      const v = ${VIEWER}, lens = v.current, root = v.shadowRoot, bar = root.querySelector("cells-timeline"), play = bar.querySelector(".tl-play"), column = root.querySelector(".cards-left");
      ${plant}
      const frame = () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const part = "spatial:" + lens.arms[0].run.id + ":" + lens.arms[0].scene.shapes[0].entity_id, found = [];
      for (const [charts, panel] of [[false, false], [true, false], [false, true], [true, true]]) {
        lens.workbench.toggle(charts);
        v.select(panel ? part : null);
        // The column at its head (a long card then stands beside the bar) and at its foot (the legend does).
        for (const at of ["head", "foot"]) {
          await frame();
          column.scrollTop = at === "head" ? 0 : column.scrollHeight;
          await frame();
          // The button is round: a press is met at its middle and at seven tenths of its radius each way along the axes.
          const p = play.getBoundingClientRect(), c = column.getBoundingClientRect(), b = bar.getBoundingClientRect(), x0 = (p.left + p.right) / 2, y0 = (p.top + p.bottom) / 2, r = 0.7 * Math.min(p.width, p.height) / 2;
          const met = [[x0, y0], [x0 - r, y0], [x0 + r, y0], [x0, y0 - r], [x0, y0 + r]].every(([x, y]) => { const hit = root.elementFromPoint(x, y); return hit === play || play.contains(hit); });
          found.push({ charts, panel, at, play: [Math.round(p.left), Math.round(p.right)], column: Math.round(c.right), bar: [Math.round(b.left), Math.round(b.right)], met, clear: p.left >= c.right && p.left >= b.left && p.right <= b.right && met });
        }
      }
      lens.workbench.toggle(false);
      v.select(null);
      column.scrollTop = 0;
      return found;
    })()`);
    const bars = [];
    for (const [width, height] of [[WIDTH, HEIGHT], [761, 800]]) {
      await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await atRest();
      bars.push({ width, layouts: await barClear() });
    }
    check("the replay's bar clears the left column, its play button wholly seen and pressable, as opened, with the charts open, with a part's panel open and with both, wide and at the narrowest wide window (761 pixels)", bars.every((one) => one.layouts.length === 8 && one.layouts.every((layout) => layout.clear)), JSON.stringify(bars));
    const barBefore = await barClear(`bar.style.left = "268px";`);
    await evaluate(`(${VIEWER}.shadowRoot.querySelector("cells-timeline").style.left = "", true)`);
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
    await atRest();
    check("a planted fault is caught: the replay's bar where it stood before the column, its play button under the card", barBefore.some((layout) => !layout.clear), JSON.stringify(barBefore));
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
    distanceWords = await measured();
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
    // is written here by hand from the package's parameters and its driver's schedule, as tests/spatial_replay.test.mjs derives them: a torque of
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
      ? await evaluate(`(() => { const v = ${VIEWER}, root = v.shadowRoot, lens = v.current, meshes = []; lens.root.traverse((object) => object.isMesh && meshes.push(object)); return { labels: [...root.querySelectorAll(".label, .label-example")].map((label) => label.textContent), example: root.querySelectorAll(".label-example").length, legend: root.querySelector("cells-legend")?.textContent || "", card: v.viewCard?.textContent || "", stamp: root.querySelector(".stamp")?.textContent || "", standing: root.querySelector(".sp-experiment-standing")?.textContent || "", finishes: [...new Set(meshes.map((mesh) => mesh.material.userData.finish).filter((finish) => finish && finish !== "mark"))] }; })()`)
      : {};
    check("the engine's run carries no mark of invented numbers: not on the picture, in the legend, on the card or in the bar", rotorOpened && rotorWords.example === 0 && ![...rotorWords.labels, rotorWords.legend, rotorWords.card, rotorWords.stamp].some((text) => /invented/i.test(text)), JSON.stringify({ ...rotorWords, legend: rotorWords.legend?.slice(0, 160), card: rotorWords.card?.slice(0, 160) }));
    await evaluate(`${VIEWER}.select("spatial:drag-1x:rotor")`);
    await atRest();
    const rotorPanel = await evaluate(`(() => { const terms = [...${VIEWER}.shadowRoot.querySelectorAll("cells-panel .facts dt")], fact = (name) => terms.find((term) => term.textContent === name)?.nextElementSibling?.textContent || ""; return { drawn: fact("Drawn as"), where: fact("Where it is drawn"), how: fact("How it is drawn"), text: ${VIEWER}.shadowRoot.querySelector("cells-panel")?.textContent || "" }; })()`);
    check("its shapes are still said to be an illustration: drawn in the illustration's finish, keyed so in the legend, and the rotor's panel says the model has no geometry", same(rotorWords.finishes, ["illustrated"]) && rotorWords.legend.includes("An illustration, not recorded by the run") && rotorWords.legend.includes("An illustration is drawn for context: the run records its motion and quantities, not its form.") && rotorPanel.drawn === "capsule (an illustration), marker (an illustration)" && rotorPanel.where.includes("has no geometry") && rotorPanel.how.includes("the model has no geometry") && rotorPanel.text.includes("Its shape is an illustration"), JSON.stringify({ finishes: rotorWords.finishes, ...rotorPanel, text: rotorPanel.text.slice(0, 120) }));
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
  }

  // ---- no keep on the local page (the view's third speed round; the reader's resolver can keep a package's files in the
  // visitor's browser, and no page passes it a keep): a package opened twice, its second visit fetches again every data
  // file its first fetched, and the browser's Cache Storage holds nothing of the page's origin. Planted: a cache opened
  // by the page, found; then taken away.
  if (section("pages")) {
    const dataOf = (list) => list.map((url) => new URL(url, "http://localhost").pathname).filter((one) => /\/data\//.test(one));
    const visit = async () => {
      const from = asked.length;
      await open(`${base}?lens=experiments&package=driven-shaft&still=1`);
      await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
      await atRest();
      // To the end of every run's whole check (the evidence read later, then each data file), then nothing more asked.
      await until(`${LENS}.arms.length > 0 && ${LENS}.arms.every((arm) => ["sound", "refused"].includes(arm.run.check?.state))`, 120000);
      await quiet(3000);
      return dataOf(asked.slice(from));
    };
    const caches = async () => (await page("CacheStorage.requestCacheNames", { securityOrigin: new URL(base).origin }).catch(() => ({ caches: [] }))).caches ?? [];
    const noKeep = async () => {
      const first = await visit(), second = await visit(), held = await caches();
      return { held: first.length > 0 && first.every((one) => second.includes(one)) && held.length === 0, first: first.length, second: second.length, caches: held.map((one) => one.cacheName) };
    };
    const kept = await noKeep();
    check("no keep: the local page's second visit of a package fetches again every data file its first fetched, and the browser's Cache Storage holds nothing of the page's", kept.held, JSON.stringify(kept));
    await evaluate(`caches.open("cells-packages").then(() => true)`);
    const planted = await noKeep();
    await evaluate(`caches.delete("cells-packages").then(() => true)`);
    check("a planted fault is caught: a page that opened Cache Storage (a keep's own store)", !planted.held && planted.caches.includes("cells-packages") && (await noKeep()).held, JSON.stringify(planted));
  }
  // ---- the experiments card: the visitor's choices first, the long words folded (VIEWER_AND_PACKAGER.md, section 20.12):
  // its rows, in their own module, on the demonstration full tank and the whole picture's medium.
  if (section("pages")) await cardRows({ page, evaluate, check, until, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM: MEDIUM_PACKAGE, COMPARED_MEDIUM, COMPARED_MODELS });

  // ======== A body drawn by a model, a part's path, the phone's window (the part `models`'s section; tools/lib/spatial_parts.mjs).
  if (section("models")) {
    // ---- a run's body drawn with one of the viewer's body models (decision 15), on the fixture of a moving rod. What
    // the page must show is written here by hand from the fixture's own rule (tools/make_replay_fixtures.py,
    // moving-rod): every 1/128 s; the rod starts at (40,000, -20,000, 5,000) nm and moves 200 nm a step along its own
    // +x (150 in the second run), rolling one turn every 64 steps (three quarters of that in the second); part k turns
    // (12 + k)/16 of a turn a step about its mount's +z (three quarters of that in the second); part 1 turns in reverse
    // from 0.75 s to 1 s. The model's sizes are the species' file's: a thread 7,500 nm long (the middle of 5 to 10 µm).
    const modelWords = "The body's form is the viewer's model of E. coli, an illustration; where it is and how it moves is the run's";
    /** Part k's mount on the rod, from the fixture's words: its place, and the turn of +z onto its axis (an eighth turn back from the way out). */
    const mountOf = (k) => {
      if (k === 0) return { position: new T.Vector3(-1250, 0, 0), turn: new T.Quaternion(0, -Math.SQRT1_2, 0, Math.SQRT1_2) };
      const [along, around] = [[-500, 0], [-250, (2 * Math.PI) / 3], [250, (4 * Math.PI) / 3], [500, Math.PI]][k - 1], lean = Math.PI / 4;
      const axis = new T.Vector3(-Math.sin(lean), Math.cos(around) * Math.cos(lean), Math.sin(around) * Math.cos(lean));
      return { position: new T.Vector3(along, 500 * Math.cos(around), 500 * Math.sin(around)), turn: new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 0, 1), axis) };
    };
    const OUT = new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), new T.Vector3(0, 0, 1)); // a thread's +y, the way it leaves the rod (+axis), in its mount
    /** Where a point of thread k (given in its own thread's frame, its +y the way out, at no turn) stands from the rod's middle at step n of its first stretch along its path, in nanometres. */
    const threadWanted = (arm, k, point, n) => {
      const rate = RATES[arm], mount = mountOf(k);
      return new T.Vector3(...point).applyQuaternion(OUT).applyAxisAngle(new T.Vector3(0, 0, 1), (2 * Math.PI * rate * (12 + k) * n) / 16).applyQuaternion(mount.turn).add(mount.position).applyAxisAngle(new T.Vector3(1, 0, 0), (2 * Math.PI * rate * n) / 64).toArray();
    };
    // A point of each thread off its axis: a quarter of a winding out, where its helix has opened. Which point it is is the
    // model's; where it stands at a time is the run's.
    const threadPoint = (k) => evaluate(`${LENS}.arms[0].scene.body.model.threadLine.points[6].toArray()`);
    const threadDrawn = (arm, k, point) => evaluate(`(() => { const lens = ${LENS}, scene = lens.arms[${arm}].scene, model = scene.body.model, at = new (lens.root.position.constructor)(${point.join(", ")}); lens.stage.scene.updateMatrixWorld(true); at.applyMatrix4(model.threadMatrix(${k})).applyMatrix4(scene.group.matrixWorld); return [(at.x - scene.group.position.x) / lens.scale, at.y / lens.scale, at.z / lens.scale]; })()`);
    /** What each arm is drawn with: the model's id and whether its body is placed, or "shapes"; and how many of the run's declared shapes are drawn. */
    const drawnWith = () => evaluate(`${LENS}.arms.map((arm) => [arm.scene.body ? arm.scene.body.model.constructor.id + (arm.scene.body.model.root.visible ? "" : ":unplaced") : "shapes", arm.scene.body ? arm.scene.modelled[arm.scene.shapeIndex.get("rod-shape")] : arm.scene.forms.size])`);
    const pictureWords = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot; return { labels: [...root.querySelectorAll(".label, .label-example, .label-model")].filter((label) => !label.classList.contains("is-off")).map((label) => label.textContent), legend: root.querySelector("cells-legend")?.textContent || "", steps: [...root.querySelectorAll("cells-legend .ramp-step")].map((step) => [step.textContent, step.querySelector("i").style.background]), drawn: root.querySelector('select[aria-label="Drawn as"]')?.value ?? null, says: root.querySelector(".sp-drawn-says")?.textContent || "", refused: [...root.querySelectorAll(".sp-refused")].map((line) => line.textContent), address: location.search }; })()`);
    // The stretch of the run that one drawn frame of 1/60 s covers at a speed, stated by the check and put through the
    // lens's own rule (sharpen) and the scene's own placing, as a frame drawn while playing would be: a row that reads how
    // a turning part is drawn never depends on how long a frame takes on this machine.
    // (`framed`, the stretch of the run a drawn frame covers, is the helper declared with the rotor's rows above.)
    const turningDrawn = () => evaluate(`${LENS}.arms.map((arm) => { const body = arm.scene.body; return { threads: Array.from({ length: body.model.count }, (_, p) => body.model.threadDrawn(p)), swept: body.swept.map((swept) => swept.mesh.visible), solid: body.swept.map((swept) => swept.mesh.visible && swept.mesh.material === swept.solid) }; })`);
    const all = (list, value) => list.length === 5 && list.every((item) => item === value);

    await openAt(ROD, 5 * STEP);
    let onPage = await pictureWords();
    const offered = await evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Drawn as"] option')].map((option) => [option.value, option.textContent, option.disabled])`);
    check("a package opens drawn with the run's own recorded shapes, and the card offers “Drawn as”: those, or the viewer's model of a species that fits", same(await drawnWith(), [["shapes", 5], ["shapes", 5]]) && onPage.drawn === "" && same(offered, [["", "The run's own recorded shapes", false], [MODEL, "The viewer's model of E. coli", false]]) && !onPage.legend.includes("The viewer's model") && !onPage.labels.includes(modelWords) && !/body=/.test(onPage.address), JSON.stringify({ offered, drawn: await drawnWith(), address: onPage.address }));
    await picture("spatial-body-recorded");
    const bothModelled = async () => same(await drawnWith(), [["rod-bacterium", 1], ["rod-bacterium", 1]]);
    const modelledBefore = await bothModelled();
    await chooseOn("Drawn as", MODEL);
    await until(`${LENS}.bodies.id === ${JSON.stringify(MODEL)} && ${LENS}.arms.every((arm) => arm.scene?.body)`, 20000);
    await atRest();
    onPage = await pictureWords();
    check("the model chosen on the card: both runs are drawn with it under the one playhead, and none of the declared shapes it stands for", !modelledBefore && (await bothModelled()) && onPage.drawn === MODEL && (await playhead()).time === 5 * STEP, JSON.stringify(await drawnWith()));
    check("the page's address carries the choice, with the package: a link opens the same picture", /[?&]package=moving-rod(&|$)/.test(onPage.address) && /[?&]body=rod-bacterium\.ecoli(&|$)/.test(onPage.address), onPage.address);
    check("the picture says that the model is an illustration and whose it is, and still that the numbers are invented", onPage.labels.includes(modelWords) && onPage.labels.some((text) => text.includes("Invented numbers · no run of Cells' engine")), onPage.labels.join(" | "));
    check("the legend says so too, with what of it is the run's, where its sizes come from, and that the run's own shapes are a press away; the card says it under the control", onPage.legend.includes("The viewer's model of E. coli: an illustration of the form, not recorded by the run") && onPage.legend.includes("Invented numbers · no run of Cells' engine. The body's form is the viewer's model of E. coli, an illustration; where it is and how it moves is the run's. The run's own recorded shapes are a press away: “Drawn as” on the card.") && onPage.legend.includes("The viewer's model of E. coli, a rod-shaped bacterium with flagella: the cell its Scope view draws, whole and to scale. The run records where the rod is and how it is turned, and the angle and the state of each of its 5 turning parts: each thread is turned by its part's angle, by the amount recorded and no more. The rod's length and width are the run's too: its declared capsule. The rest is the model's: its other sizes are the species' file's, from") && /its other sizes are the species' file's, from \d+ sources \(Volkmer and Heinemann 2011; Urich and others 2008; and others\)/.test(onPage.legend) && onPage.legend.includes("The run's own recorded shapes are a press away: “Drawn as” on the card.") && onPage.says.startsWith("An illustration, moved by the run's recorded pose and angles."), onPage.legend.slice(0, 500));
    await caught("the picture's and the legend's words of the model, read with the run's own shapes drawn", async () => { const now = await pictureWords(); return now.labels.includes(modelWords) && now.legend.includes("The viewer's model of E. coli: an illustration of the form, not recorded by the run"); }, `${LENS}.setBody(null)`, `${LENS}.setBody(${JSON.stringify(MODEL)})`);
    // The model's own key in the legend ("The viewer's model of ...: an illustration of the form, not recorded by the run") is read whole without
    // scrolling inside the legend: with the legend not scrolled, the key's box lies in the legend's own box and above the
    // note that stays at the legend's foot. Read as geometry, in the light theme here, in the dark one, and further down
    // on a phone's window in both.
    const keyRead = () => evaluate(`(() => { const legend = ${VIEWER}.shadowRoot.querySelector("cells-legend"), item = [...legend.querySelectorAll(".legend-item")].find((found) => found.textContent.includes("The viewer's model of")), note = legend.querySelector(".legend-note.is-marked"); if (!item || !note) return { found: false }; const box = legend.getBoundingClientRect(), at = item.getBoundingClientRect(), foot = note.getBoundingClientRect(), round = (value) => Math.round(value * 10) / 10; return { found: true, text: item.querySelector(".legend-label").textContent, scrolled: legend.scrollTop, legend: [round(box.top), round(box.bottom)], key: [round(at.top), round(at.bottom)], note: round(foot.top), inside: at.height > 0 && at.top >= box.top && at.bottom <= box.bottom && at.left >= box.left && at.right <= box.right, above: at.bottom <= foot.top + 0.5, shown: getComputedStyle(item).visibility === "visible" && item.offsetParent !== null }; })()`);
    const keyWhole = async () => {
      const key = await keyRead();
      return key.found && key.text === "The viewer's model of E. coli: an illustration of the form, not recorded by the run" && key.scrolled === 0 && key.inside && key.above && key.shown;
    };
    check("the model's key in the legend is read whole without scrolling inside the legend: its box lies in the legend's, above the note that stays at the legend's foot", await keyWhole(), JSON.stringify(await keyRead()));
    // (Planted with the note held at the foot first: a note of an example's words alone lies at the legend's end in a wide
    // window's column, held there only where it says a mark standing nowhere else in view: section 20.12.)
    await caught("the model's key, read with the note at the legend's foot made tall enough to cover it", keyWhole, `(() => { const note = ${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked"); note.classList.add("is-held", "planted-held"); note.style.minHeight = "700px"; })()`, `(() => { const note = ${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked"); if (note.classList.contains("planted-held")) note.classList.remove("is-held", "planted-held"); note.style.minHeight = ""; })()`);
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    await atRest();
    check("in the dark theme too the model's key is read whole without scrolling inside the legend", await keyWhole(), JSON.stringify(await keyRead()));
    await picture("spatial-body-legend-dark");
    await page("Emulation.setEmulatedMedia", { features: [] });
    await atRest();
    // From here the rows below hold the threads rigid, the way back (VIEWER_AND_PACKAGER.md, section 19.7), as they were
    // written for: each thread one helix along its part's axis, its swept form the view's own. The threads in their forms,
    // the standard picture where the species' file gives them, are the bodies' rows 15 to 17 (tools/lib/spatial_forms_rows.mjs).
    await chooseOn("Threads", "rigid");
    await until(`${LENS}.bodies.threads === "rigid" && ${LENS}.arms.every((arm) => arm.scene?.body && !arm.scene.body.model.threadForm)`, 20000);
    await atRest();
    // To scale, and kept in the middle: choosing the model keeps the rod in the middle of each arm, and the picture is
    // fitted to the model, which reaches 1,250 + 7,500 + 200 = 8,950 nm from the rod's middle (its far mount, a thread,
    // the thread's wave): 3.2 units of the picture. The envelope's outside as it is drawn is the rod, 2,500 nm long,
    // with the outer membrane's middle 27.345 nm out at each end (the species' file: half the cell membrane's 5.84 nm,
    // the 20.99 nm between the two membranes, half the outer one's 6.87 nm): 2,554.69 x 3.2 / 8,950 units long.
    // Each arm's envelope as drawn (the box about its outside, in the picture): how long it is, and where its middle stands from the arm's.
    const sizedNow = () => evaluate(`(() => { const lens = ${LENS}; lens.stage.scene.updateMatrixWorld(true); return lens.arms.map((arm) => { const model = arm.scene.body.model, shell = model.forms[0].proxy, m = new (lens.root.matrixWorld.constructor)(); shell.getMatrixAt(0, m); m.premultiply(shell.matrixWorld); shell.geometry.computeBoundingBox(); const box = shell.geometry.boundingBox.clone().applyMatrix4(m); return { long: box.max.x - box.min.x, middle: [(box.max.x + box.min.x) / 2 - arm.scene.group.position.x, (box.max.y + box.min.y) / 2, (box.max.z + box.min.z) / 2], thread: model.thread.length, wide: model.thread.radius * 2 }; }); })()`);
    const envelopeDrawn = ((2500 + 2 * (5.84 / 2 + 20.99 + 6.87 / 2)) * 3.2) / 8950;
    const toScale = async () => (await sizedNow()).every((arm) => Math.abs(arm.long - envelopeDrawn) < 1e-4 && Math.abs(arm.thread - 7500) < 1e-6 && Math.abs(arm.wide - 30) < 1e-9);
    const inMiddle = async () => (await sizedNow()).every((arm) => arm.middle.every((value) => Math.abs(value) < 1e-5));
    const keeping = await evaluate(`({ follow: ${LENS}.follow, kept: ${VIEWER}.shadowRoot.querySelector('select[aria-label="Keep in the middle"]').value, bar: ${LENS}.scaleInfo() })`);
    check("the model is to scale: each envelope 2,554.69 nm long by the picture's own scale, the rod with the outer membrane where the species' file measures it, and its threads 7,500 nm long and 30 wide; the scale bar gives 8.95 µm to 3.2 units", (await toScale()) && Math.abs(keeping.bar.micronsPerUnit - 8.95 / 3.2) < 1e-9, JSON.stringify(await sizedNow()));
    await caught("a model drawn a tenth too large", toScale, `(() => { const model = ${LENS}.arms[1].scene.body.model; for (let n = 0; n < 12; n += 1) model.cellPlace[n] *= 1.1; ${LENS}.show(true); })()`, `(() => { const model = ${LENS}.arms[1].scene.body.model; for (let n = 0; n < 12; n += 1) model.cellPlace[n] /= 1.1; ${LENS}.show(true); })()`);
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
    await caught("a thread turned a twentieth of a turn more than its part's recorded angle", turnedRight, `(() => { const model = ${LENS}.arms[1].scene.body.model, M = ${LENS}.root.matrixWorld.constructor; new M().fromArray(model.threadLocal, 48).multiply(new M().makeRotationY(Math.PI / 10)).toArray(model.threadLocal, 48); ${LENS}.show(true); })()`, `(() => { const model = ${LENS}.arms[1].scene.body.model, M = ${LENS}.root.matrixWorld.constructor; new M().fromArray(model.threadLocal, 48).multiply(new M().makeRotationY(-Math.PI / 10)).toArray(model.threadLocal, 48); ${LENS}.show(true); })()`);
    await picture("spatial-body-two");
    // A recorded state on the part: at 0.8 s part 2 of each run turns in reverse. Its thread takes the second tone of the
    // legend's key, and the others the first; at 0.5 s every one turns forward.
    const tones = () => evaluate(`${LENS}.arms.map((arm) => Array.from({ length: arm.scene.body.model.count }, (_, p) => Array.from(arm.scene.body.model.tints.array.subarray(3 * p, 3 * p + 3))))`);
    // The key's own tones, as the legend draws them (each state's colour as a tone over the threads' grey, never a repaint:
    // VIEWER_AND_PACKAGER.md, section 19.12), to the key's 8 bits.
    let forward = null, reverse = null;
    const stateShown = async () => (await tones()).every((arm) => arm.every((tone, k) => within(tone, k === 1 ? reverse : forward, 4e-3)));
    await evaluate(`${LENS}.seek(0.8)`);
    await atRest();
    onPage = await pictureWords();
    [forward, reverse] = [await linear(onPage.steps[0]?.[1] ?? "#000"), await linear(onPage.steps[1]?.[1] ?? "#000")];
    const toned = !within(forward, await linear("#0072b2"), 1e-2) && !within(reverse, await linear("#e69f00"), 1e-2);
    check("a turning part's recorded state is shown on its thread, as a tone over its grey: the part that turns in reverse in the second tone of the legend's key, the others in the first, each tone with its word, and the key's tones are those tones, not the states' full colours", (await stateShown()) && toned && onPage.legend.includes("Turning state, on each thread") && same(onPage.steps.map(([text]) => text), ["forward", "reverse"]) && onPage.legend.includes("Each thread takes the tone of its turning part's recorded state: the key gives each tone its word."), JSON.stringify({ tones: await tones(), steps: onPage.steps }));
    await caught("a thread repainted in its state's full colour, not toned as the key draws it", stateShown, `(() => { for (const arm of ${LENS}.arms) arm.scene.body.stateTone = 1; ${LENS}.show(true); return true; })()`, `(() => { for (const arm of ${LENS}.arms) arm.scene.body.stateTone = 0.5; ${LENS}.show(true); return true; })()`);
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
    let rodTurning = await turningDrawn();
    const followed = async () => (await turningDrawn()).every((arm) => all(arm.threads, true) && all(arm.swept, false));
    check("in a frame at a hundredth of true speed every thread is followed: drawn as it is, with no swept form", rodTurning.every((arm) => all(arm.threads, true) && all(arm.swept, false)), JSON.stringify(rodTurning));
    await picture("spatial-body-slowed");
    await framed(1);
    rodTurning = await turningDrawn();
    check("in a frame at true speed every thread turns more than a turn: none is drawn, and each is the form its turn sweeps out, solid in its place", rodTurning.every((arm) => all(arm.threads, false) && all(arm.swept, true) && all(arm.solid, true)), JSON.stringify(rodTurning));
    await picture("spatial-body-swept");
    await framed(0.1);
    rodTurning = await turningDrawn();
    // At a tenth: the first run's parts turn 0.16 to 0.21 of a turn, past an eighth: swept. The second run's turn 0.12,
    // 0.13, 0.14, 0.15 and 0.16: its first, between a sixteenth and an eighth, is still drawn, faintly, with its swept
    // form about it; the other four are swept.
    check("in a frame at a tenth of true speed the first run's threads are swept, and the second run's slowest, under an eighth of a turn, is still drawn with its swept form about it", all(rodTurning[0].threads, false) && all(rodTurning[0].solid, true) && same(rodTurning[1].threads, [true, false, false, false, false]) && all(rodTurning[1].swept, true) && same(rodTurning[1].solid, [false, true, true, true, true]), JSON.stringify(rodTurning));
    await framed(0.01);
    await caught("that every thread is followed, read in a frame stated at true speed", followed, statedFrames(1), `${LENS}.show(true)`);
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
      const at = await evaluate(`(() => { const v = ${VIEWER}, lens = v.current, model = lens.arms[0].scene.body.model, at = new (lens.root.position.constructor)(0, 3000, 0); lens.stage.scene.updateMatrixWorld(true); at.applyMatrix4(model.threadMatrix(2)).applyMatrix4(lens.arms[0].scene.group.matrixWorld); v.stage.project(at, at); return { x: at.x, y: at.y }; })()`);
      for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: at.x, y: at.y, button: "left", buttons: 1, clickCount: 1, ...extra });
      return until(`${VIEWER}.state.selected === "spatial:rates-1:part-2"`, 4000);
    };
    const lineLevel = await evaluate(`!${LENS}.arms[0].scene.body.model.tubes || !${LENS}.arms[0].scene.body.model.tubes.parent.visible`);
    check("a press on a thread chooses its turning part, where the thread is drawn as a line", (await pressThread()) && lineLevel, JSON.stringify({ lineLevel, selected: await evaluate(`${VIEWER}.state.selected`) }));
    await caught("a press on a thread, with what a press finds it by taken away", pressThread, `${LENS}.arms[0].scene.body.model.rooms.visible = false`, `${LENS}.arms[0].scene.body.model.rooms.visible = true`);
    await evaluate(`${VIEWER}.select(null)`);
    await atRest();
    // A press on the rod chooses the run's own part, and its panel says what it is drawn as.
    const rodOnScreen = await evaluate(`(() => { const v = ${VIEWER}, arm = v.current.arms[0], out = arm.scene.group.position.clone(); v.stage.project(out, out); return { x: out.x, y: out.y }; })()`);
    for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: rodOnScreen.x, y: rodOnScreen.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    const rodChosen = await until(`${VIEWER}.state.selected === "spatial:rates-1:rod-0"`, 10000);
    await atRest();
    const rodPanel = await evaluate(`(() => { const panel = ${VIEWER}.shadowRoot.querySelector("cells-panel"), terms = [...panel.querySelectorAll(".facts dt")], fact = (name) => terms.find((term) => term.textContent === name)?.nextElementSibling?.textContent || ""; return { drawn: fact("Drawn as"), plain: panel.textContent.includes("Invented numbers · no run of Cells' engine. Nothing here is a finding."), heads: [...panel.querySelectorAll(".panel-list h4")].map((head) => head.textContent.trim()), labels: [...panel.querySelectorAll(".item-label")].map((label) => label.textContent), links: panel.querySelectorAll(".item-links a").length, text: panel.textContent }; })()`);
    check("a press on the model chooses the run's own part; its panel says it is drawn as the viewer's model, an illustration, with each size and its source, the picture's own choices, and that the run's shapes are a press away", rodChosen && rodPanel.drawn === "The viewer's model of E. coli, a rod-shaped bacterium with flagella: an illustration of the form, not recorded by the run. The run's own shapes (capsule, marker (an illustration)) are a press away, under “Drawn as” on the card." && rodPanel.plain && rodPanel.heads.includes("The model drawn · An illustration, not recorded by the run") && ["What it is", "What the run records of it", "The rod", "Its envelope", "Its flagella", "Its ribosomes", "The picture's own choices", "Sources of its sizes"].every((label) => rodPanel.labels.includes(label)) && rodPanel.links >= 8 && rodPanel.text.includes("it does not bend at a hook, trail behind the cell or join a bundle"), JSON.stringify({ ...rodPanel, text: rodPanel.text.slice(0, 200) }));
    await picture("spatial-body-panel");
    await seenRow({ check, evaluate, where: "a body's panel", plant: false });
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
    const skins = () => evaluate(`${LENS}.arms.map((arm) => { const model = arm.scene.body.model, skin = model.forms[0].skins?.valued, c = skin?.instanceColor && skin.count ? Array.from(skin.instanceColor.array.subarray(0, 3)) : null; return { carrier: model.carrier, skin: Boolean(skin?.visible && skin.count), under: model.inners.some((group) => group.visible), tint: Boolean(skin) && skin.material.transparent && skin.material.opacity < 1 && skin.material.userData.see === "tint", colour: c, finish: skin?.material.userData.finish ?? null, faint: Array.from({ length: model.count }, () => (model.tubeMaterial ?? model.lineMaterial).opacity) }; })`);
    const steps = await evaluate(`["--seq-0", "--seq-1"].map((name) => getComputedStyle(${VIEWER}).getPropertyValue(name).trim())`);
    const parse = (hex) => [1, 3, 5].map((n) => parseInt(hex.slice(n, n + 2), 16) / 255);
    const secondStep = await linear(steps[1]), between = await sRGB(...parse(steps[0]).map((value, n) => (value + parse(steps[1])[n]) / 2));
    let skinned = await skins();
    legendWords = await scaleWords();
    const tinted = async () => { const now = await skins(); return now[0].skin && within(now[0].colour, secondStep, 1e-4) && now[1].skin && within(now[1].colour, between, 1e-4); };
    check("coloured by a quantity of the rod, each model's envelope takes the colour of its value at the time on the scale both runs share, in the illustration's finish, as a tint over the cell, which stays drawn under it, and the legend says it is a tint; the threads, which record none, are faint", (await tinted()) && legendWords.text.includes("the colour is a see-through tint over its cell") && skinned.every((arm) => arm.carrier === "body" && arm.finish === "illustrated" && arm.tint && arm.under && arm.faint.every((opacity) => opacity < 0.3)) && legendWords.title === "LevelmV" && same(legendWords.ticks, ["-80", "-40"]) && legendWords.text.includes("A coloured illustration: its colour is the recorded quantity, its form an illustration") && legendWords.text.includes("Glass: not recorded here") && legendWords.text.includes("The viewer's model of E. coli: an illustration of the form, not recorded by the run"), `${JSON.stringify(skinned)} ${JSON.stringify(legendWords.ticks)}`);
    await caught("the envelope's colour, read at another time, when the value is another", tinted, `${LENS}.seek(1)`, `${LENS}.seek(0.5)`);
    // A tint, never a cover (VIEWER_AND_PACKAGER.md, section 19.12). Planted: the cell hidden under an opaque skin, the look before.
    const tintOver = async () => (await skins()).every((arm) => arm.tint && arm.under);
    const saysTint = async () => (await scaleWords()).text.includes("the colour is a see-through tint over its cell");
    await caught("the legend silent that a model's colour is a tint over its cell", saysTint, `(() => { const lens = ${LENS}; lens.keptChrome = lens.chrome; lens.chrome = function () { const c = lens.keptChrome.call(this); if (c.legend) c.legend = JSON.parse(JSON.stringify(c.legend).split(" On a body drawn by the viewer's model the colour is a see-through tint over its cell, which stays drawn under it: the cell's own tones show through the colour.").join("").split("On a body drawn by the viewer's model the colour is a see-through tint over its cell, which stays drawn under it: the cell's own tones show through the colour.").join("")); return c; }; lens.onChrome?.(); lens.onLegend?.(); return true; })()`, `(() => { const lens = ${LENS}; lens.chrome = lens.keptChrome; delete lens.keptChrome; lens.onChrome?.(); lens.onLegend?.(); return true; })()`);
    await caught("the cell hidden under an opaque skin of the envelope's colour (no tint)", tintOver, `(() => { for (const arm of ${LENS}.arms) { const model = arm.scene.body.model, material = model.forms[0].skins.valued.material; material.userData.keptOpacity = material.opacity; Object.assign(material, { transparent: false, opacity: 1 }); for (const group of model.inners) group.visible = false; } ${LENS}.stage.invalidate(); return true; })()`, `(() => { for (const arm of ${LENS}.arms) { const model = arm.scene.body.model, material = model.forms[0].skins.valued.material; Object.assign(material, { transparent: true, opacity: material.userData.keptOpacity }); model.wearSkin(); } ${LENS}.stage.invalidate(); return true; })()`);
    await picture("spatial-body-coloured");
    // The chart of a track chosen on the card still stands, both runs on it.
    await press('.sp-row .sp-name[title="An invented level of the rod, rising at a constant rate"]');
    const rodCharted = (await until(`${LENS}.plot === "rod-level"`, 10000)) && (await evaluate(`${VIEWER}.shadowRoot.querySelectorAll(".sp-chart .sp-line").length`)) === 2;
    check("the chart of a track chosen on the card stands with the model drawn, both runs on it", rodCharted);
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
    // (A kind of small piece at its lightest is drawn by its form's crowd, every body drawn so in one draw: counted as
    // its pieces for each body it draws; VIEWER_AND_PACKAGER.md, section 19.12.)
    const nearLevel = await evaluate(`(() => { const model = ${LENS}.arms[0].scene.body.model; let ribosomes = 0, hairs = 0; model.root.traverse((object) => { if (object.isInstancedMesh && object.visible && object.count >= 100) (object.count > 1000 ? (ribosomes += object.count) : (hairs += object.count)); }); for (const form of model.forms) for (const crowd of form.crowds?.values() ?? []) if (crowd.mesh.visible && crowd.pieces) ribosomes += crowd.pieces * crowd.n; return { level: model.levelId, ribosomes, hairs, tubes: Boolean(model.tubes?.visible && model.tubes.parent.visible), labels: [...${VIEWER}.shadowRoot.querySelectorAll(".label-example, .label-model")].filter((label) => !label.classList.contains("is-off")).map((label) => label.textContent) }; })()`);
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
    // by its part's recorded angle, (12 + k)/16 of a turn a step, about the axis through that foot, and no more. (With the
    // threads rigid, the way back: each one helix about the axis through its foot.)
    await open(`${base}?lens=experiments&package=schematic-mounts&body=${RIGID}&time=${5 * STEP}&still=1`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
    onPage = await pictureWords();
    const footWanted = (k) => [-750 - 10500 / 29, (10000 / 29) * Math.cos((2 * Math.PI * k) / 5), (10000 / 29) * Math.sin((2 * Math.PI * k) / 5)];
    /** A point given in thread k's mount coordinates, where it is drawn now: in the rod's own frame, in the run's nanometres. */
    const inRod = (k, point) => evaluate(`(() => { const lens = ${LENS}, model = lens.arms[0].scene.body.model, at = new (lens.root.position.constructor)(${point.join(", ")}); lens.stage.scene.updateMatrixWorld(true); return at.applyMatrix4(model.threadMatrix(${k})).applyMatrix4(model.bodyMatrix(0).invert()).toArray(); })()`);
    const feetRight = async () => {
      for (let k = 0; k < 5; k += 1) {
        const point = await threadPoint(k), foot = footWanted(k);
        const turned = new T.Vector3(...point).applyQuaternion(OUT).applyAxisAngle(new T.Vector3(0, 0, 1), (2 * Math.PI * (12 + k) * 5) / 16).applyQuaternion(new T.Quaternion(0, -Math.SQRT1_2, 0, Math.SQRT1_2)).add(new T.Vector3(...foot)).toArray();
        if (!within(await inRod(k, [0, 0, 0]), foot, 1e-3) || !within(await inRod(k, point), turned, 1e-3)) return false;
      }
      return true;
    };
    const footMoves = await evaluate(`[0, 1, 2, 3, 4].map((k) => Math.round(${LENS}.arms[0].scene.body.model.footMoved(k) * 1e6) / 1e6)`);
    check("a run whose mounts are schematic is drawn with the model: each thread's foot stands at the point of the rod's surface nearest its declared mount, 225 nm from it, and the thread is turned by its part's recorded angle about the axis through that foot", same(await drawnWith(), [["rod-bacterium", 1]]) && onPage.drawn === MODEL && onPage.refused.length === 0 && (await feetRight()) && same(footMoves, [225, 225, 225, 225, 225]), JSON.stringify({ drawn: await drawnWith(), refused: onPage.refused, footMoves, foot0: await inRod(0, [0, 0, 0]) }));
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
    // (Planted, the note let go of the foot it holds in view: in a wide window's column the legend no longer scrolls inside
    // itself, and the note, unpinned, lies at the legend's end under the card, out of view; before the column, the legend was
    // scrolled to its other words.)
    await caught("that the legend's words on the schematic mounts are in view, read with the legend scrolled to its other words", schematicInView, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.position = "static"`, `${VIEWER}.shadowRoot.querySelector("cells-legend .legend-note.is-marked").style.position = ""`);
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
    // The card's words of refusal: the path's, after the package's own why it opens with its recorded shapes where its
    // entries name a model and no organism the viewer holds (BodyChoice.opening; section 17.5), read from the page.
    const openingWhy = await evaluate(`${LENS}.bodies.opening().why`);
    check("a link opens the same path; the same address with its path= taken away draws none (the planted fault); and a path the viewer does not draw is refused on the card in words", addressed && same(withoutPath, [null, null]) && same(await pathDrawn(), [null, null]) && same(onPage.refused, [...(openingWhy ? [openingWhy] : []), "No path is drawn: this viewer draws a path “so far” or “whole”, not “backwards”."]), JSON.stringify({ addressed, withoutPath, refused: onPage.refused, openingWhy }));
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
    check("a run the model does not fit: it is listed, not offered, and says why in words", unfit.length === 2 && unfit[1][0] === MODEL && unfit[1][1] === "The viewer's model of E. coli: does not fit this run" && unfit[1][2] === true && unfit[1][3].startsWith("This run cannot be drawn with it: its rod is 16 nm long and 4 nm across, more than 2 times away from the 2.5 µm by 1 µm the file of E. coli draws its cell"), JSON.stringify(unfit));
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
      const at = scene.placeOf("shaft-mark").clone().add(scene.group.position), perUnit = (camera.projectionMatrix.elements[5] * stage.height) / (2 * camera.position.distanceTo(at)); // by the projection (section 18.28)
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
    const inSight = (selector) => evaluate(`(() => { const found = ${VIEWER}.shadowRoot.querySelector(${JSON.stringify(selector)}); if (!found) return false; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.top >= 0 && box.bottom <= innerHeight; })()`);
    await openAt("gaps", 0.625);
    await opened();
    const narrowTraces = await inSight(".sp-traces");
    await picture("spatial-traces-narrow-dark");
    await seenRow({ check, evaluate, where: "on a phone, the traces", plant: false });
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
    // ---- the timeline in reach, by touch. On the phone with the card open, then the legend, then the List: play, a drag of the playhead and
    // the speed each take a real press. On an upright tablet and on a phone held sideways, with a part's panel open: the timeline whole between
    // the window's edge and the panel, the cards at the left folded behind their line, List and About uncovered.
    await page("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 1 });
    const touch = async (from, to = from) => {
      await page("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [from] });
      if (to !== from) for (let k = 1; k <= 6; k++) await page("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x: from.x + ((to.x - from.x) * k) / 6, y: from.y }] });
      await page("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      await sleep(250);
    };
    /** What takes a press at a control's middle: itself (true), or the name of what lies over it. */
    const reach = () => evaluate(`(() => {
      const root = ${VIEWER}.shadowRoot, out = {};
      for (const [name, selector] of [["play", ".tl-play"], ["slider", ".tl-range"], ["speed", ".tl-speed"], ["list", ".bar-end .pill-button:not(.about-button)"], ["about", ".about-button"], ["card", ".view-toggle"]]) {
        const found = root.querySelector(selector), box = found?.getBoundingClientRect();
        if (!box?.width) { out[name] = null; continue; }
        const x = box.left + box.width / 2, y = box.top + box.height / 2, at = root.elementFromPoint(x, y);
        out[name] = { x, y, wide: Math.round(box.width), tall: Math.round(box.height), free: found === at || found.contains(at) || at?.className || at?.tagName };
      }
      return out;
    })()`);
    const inReach = (now, names, least = 100) => names.every((name) => now[name]?.free === true && now[name].tall >= 44) && now.slider.wide >= least;
    await openAt("gaps", 0.625);
    const used = {};
    for (const [name, on, off] of [["card", ".view-toggle", ".view-toggle"], ["legend", ".legend-toggle", ".legend-toggle"], ["List", ".bar-end .pill-button:not(.about-button)", ".bar-end .pill-button:not(.about-button)"]]) {
      await pressIf(on);
      await sleep(400);
      const now = await reach(), player = () => evaluate(`(() => { const { time, playing } = ${LENS}.player; return { time, playing, speeds: !${VIEWER}.shadowRoot.querySelector(".tl-speeds").hidden }; })()`);
      used[name] = { reach: inReach(now, ["play", "slider", "speed"]) };
      if (!used[name].reach) used[name].now = now;
      // Each from the run's beginning: the run is short, and play stops itself at the end.
      const toStart = () => evaluate(`(() => { const { player } = ${LENS}; player.pause(); player.seek(player.start); return player.time; })()`), start = await toStart();
      await touch(now.play);
      used[name].played = (await player()).time > start;
      await toStart();
      await touch(now.slider);
      const atPress = (await player()).time;
      await touch(now.slider, { x: now.slider.x + now.slider.wide / 4, y: now.slider.y });
      used[name].dragged = (await player()).time > atPress;
      await touch(now.speed);
      used[name].speeds = (await player()).speeds;
      await touch(now.speed);
      if (name === "card") await picture("spatial-timeline-card-narrow");
      await pressIf(off);
      await sleep(300);
    }
    check("on a phone, with a replay's card open, its legend, or the List: play, a drag of the playhead and the speed each take a finger's press, 44 pixels tall", Object.values(used).every((now) => now.reach && now.played && now.dragged && now.speeds), JSON.stringify(used));
    // A phone's keyboard over the List's search (its height told as a phone tells it): the List ends above it, and comes back when it goes.
    const keyboard = (tall) => evaluate(`(() => { ${tall ? `Object.defineProperty(visualViewport, "height", { configurable: true, get: () => innerHeight - ${tall} });` : "delete visualViewport.height;"} visualViewport.dispatchEvent(new Event("resize")); return ${VIEWER}.shadowRoot.querySelector("cells-index").getBoundingClientRect().bottom; })()`);
    await pressIf(".bar-end .pill-button:not(.about-button)");
    await sleep(300);
    const without = await keyboard(0), covered = await keyboard(320), after = await keyboard(0);
    await pressIf(".bar-end .pill-button:not(.about-button)");
    check("on a phone, with the keyboard up over its search, the List ends above the keyboard, and comes back when it goes", without > 844 - 320 && covered <= 844 - 320 && after === without, JSON.stringify({ without, covered, after }));
    await pressIf(".view-toggle");
    await caught("the timeline in reach on a phone with the card open, read with the card as tall as it was", async () => inReach(await reach(), ["play", "slider", "speed"]), `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = ".card-folds.view-open .view { max-height: calc(100% - 122px) !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
    // The words on the picture that say what is invented or the viewer's model, and whether each stands under the bar and over what is at the foot.
    const saidOver = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot, box = (selector) => root.querySelector(selector).getBoundingClientRect(), shown = (selector) => Boolean(root.querySelector(selector)?.getClientRects().length); return { panel: shown("cells-panel"), bar: box(".bar").bottom, foot: Math.min(...[".legend-toggle", "cells-timeline"].filter(shown).map((selector) => box(selector).top)), notes: [...root.querySelectorAll(".labels .label-region")].filter((label) => !label.classList.contains("is-off")).map((label) => { const at = label.getBoundingClientRect(); return [label.textContent, Math.round(at.top), Math.round(at.bottom)]; }) }; })()`);
    const clear = (said, count) => said.panel && said.notes.length === count && said.notes.every(([, top, bottom]) => top >= said.bar && bottom <= said.foot);
    for (const [width, height, what] of [[768, 1024, "an upright tablet"], [844, 390, "a phone held sideways"], [667, 375, "a small phone held sideways"], [640, 360, "the smallest phone held sideways"]]) {
      const small = width < 760, slider = small ? 100 : 120; // a small one folds its cards as an upright phone does
      await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await openAt("lives", 1);
      const alone = await reach();
      if (height <= 540 && !small) {
        // The room a phone keeps for its camera at each side (59 pixels): the cards step in by it, and the timeline with them.
        const apart = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot, cards = root.querySelector(".cards-left").getBoundingClientRect(), line = root.querySelector("cells-timeline").getBoundingClientRect(); return { cards: [cards.left, cards.right], line: [line.left, line.right], clear: cards.left >= 56 && cards.right <= line.left && line.right <= innerWidth - 59 }; })()`);
        await page("Emulation.setSafeAreaInsetsOverride", { insets: { left: 59, right: 59, bottom: 21 } });
        await sleep(300);
        const stand = await apart();
        check(`on ${what} with a camera's notch the timeline starts past the cards, which step in by the notch`, stand.clear, JSON.stringify(stand));
        await caught("the timeline past the cards beside a notch, read with the timeline at its fixed place", async () => (await apart()).clear, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = ".frame cells-timeline { left: 300px !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
        const whole = await evaluate(`${VIEWER}.getBoundingClientRect().bottom === innerHeight`);
        await evaluate(`${VIEWER}.select("spatial:lives-a:entity-0")`);
        await atRest();
        const folded = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot, line = root.querySelector(".view-toggle").getBoundingClientRect(), panel = root.querySelector("cells-panel").getBoundingClientRect(); return { line: [line.left, line.right], panel: panel.left, clear: line.width > 0 && line.right <= panel.left }; })()`);
        const fold = await folded();
        check(`on ${what} with a camera's notch the page reaches the window's foot, and the folded card's line ends before an open panel`, whole && fold.clear, JSON.stringify({ whole, fold }));
        await caught("the folded card's line clear of the panel beside a notch, read with the room it had", async () => (await folded()).clear, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = ".frame.has-panel.has-back .view-toggle { max-width: calc(100% - 416px - var(--back-width, 0px)) !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
        await evaluate(`${VIEWER}.select(null)`);
        await page("Emulation.setSafeAreaInsetsOverride", { insets: {} });
        await openAt("lives", 1);
      }
      const listed = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot, play = root.querySelector(".tl-play"), box = play.getBoundingClientRect(), at = root.elementFromPoint(box.left + 2, box.top + box.height / 2), list = root.querySelector("cells-index").getBoundingClientRect(); return list.width > 0 && (list.right <= box.left || list.bottom <= box.top) && (play === at || play.contains(at) || at?.tagName === "CELLS-TIMELINE"); })()`);
      await pressIf(".bar-end .pill-button:not(.about-button)");
      await sleep(300);
      check(`on ${what} the open List leaves the timeline's play button uncovered, to its edge`, await listed());
      await caught(`the play button uncovered on ${what}, read with the List as wide as it was`, listed, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = "cells-index { ${small ? "bottom: 12px" : "width: 300px"} !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
      await pressIf(".bar-end .pill-button:not(.about-button)");
      await evaluate(`${VIEWER}.select("spatial:lives-a:entity-0")`);
      await atRest();
      const waits = await evaluate(`Boolean(${VIEWER}.shadowRoot.querySelector(".intro.is-waiting, .intro[hidden]"))`);
      const said = await saidOver();
      check(`on ${what} with a panel open the picture still says that its numbers are invented, under the bar`, clear(said, 1), JSON.stringify(said));
      const fine = async () => inReach(await reach(), ["play", "slider", "speed", "list", "about", "card"], slider), beside = await reach(), ok = await fine();
      await picture(`spatial-timeline-panel-${width}`);
      await pressIf(".view-toggle");
      const back = await evaluate(`${VIEWER}.shadowRoot.querySelector("${small ? ".view" : ".cards-left"}").getBoundingClientRect().width > 0`);
      await pressIf(".view-toggle");
      check(`on ${what} the timeline has its slider, and with a part's panel open too, beside List and About uncovered; the cards at the left fold behind their line, and a press on it opens them`, inReach(alone, ["play", "slider", "speed", "list", "about"], slider) && ok && back && (height > 540 || waits), JSON.stringify({ alone, beside, back, waits }));
      await caught(`the timeline whole on ${what} with a panel open, read with the timeline where a wide window has it`, fine, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = ".frame.has-panel cells-timeline { left: 300px !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
      if (!small) continue;
      // There the panel stands at the side: nothing at its left meets it or another, the picture has the room beside it; turned upright it is a sheet again, and back.
      const laid = () => evaluate(`(() => { const v = ${VIEWER}, root = v.shadowRoot, boxes = [".bar", ".exp-back", ".view-toggle", ".legend-toggle", "cells-timeline", "cells-panel"].map((name) => [name, root.querySelector(name).getBoundingClientRect()]).filter(([, box]) => box.width > 0), panel = root.querySelector("cells-panel").getBoundingClientRect(); return { shown: boxes.length, meet: boxes.flatMap(([a, p], i) => boxes.slice(i + 1).filter(([, q]) => p.left < q.right && p.right > q.left && p.top < q.bottom && p.bottom > q.top).map(([b]) => a + " " + b)), right: v.stage.insets.right || 0, sheet: Math.round(panel.width) === innerWidth }; })()`);
      const besideIt = (now) => now.shown === 6 && !now.meet.length && now.right > 270 && !now.sheet, stand = await laid();
      await page("Emulation.setDeviceMetricsOverride", { width: height, height: width, deviceScaleFactor: 1, mobile: false });
      await atRest();
      const upright = await laid();
      await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await atRest();
      const again = await laid();
      check(`on ${what} an open panel stands at the side, and meets neither the legend's title, the timeline nor the lines under the bar; turned upright it is a sheet, and turned back a column again`, besideIt(stand) && upright.sheet && upright.right === 0 && besideIt(again), JSON.stringify([stand, upright, again]));
      await caught(`the parts of the page apart on ${what}, read with the panel a sheet over its foot`, async () => besideIt(await laid()), `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = "cells-panel { top: auto !important; left: 0 !important; right: 0 !important; bottom: 0 !important; width: 100% !important; height: 45% !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
      // With none open the legend opens as a column too, down to the foot, the timeline beside it.
      await evaluate(`${VIEWER}.select(null)`);
      await pressIf(".legend-toggle");
      await atRest();
      const read = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot; ${VIEWER}.placeSheet(); const a = root.querySelector("cells-legend").getBoundingClientRect(), b = root.querySelector("cells-timeline").getBoundingClientRect(); return { tall: Math.round(a.height), apart: b.width > 0 && b.right <= a.left && a.bottom <= innerHeight }; })()`);
      const column = await read();
      check(`on ${what} the opened legend stands down to the foot, the timeline beside it`, column.tall >= 140 && column.apart, JSON.stringify(column));
      await caught(`the opened legend's height on ${what}, read with it over the timeline`, async () => (await read()).tall >= 140, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = "cells-legend { bottom: var(--foot) !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
      await pressIf(".legend-toggle");
    }
    // A low phone, 360 by 640: over a replay's panel the words on what is invented and what is the viewer's model stand on the picture, clear
    // of the legend's title; and in Scope the card folds behind a line that names the species, so that the cell is seen, a press away from its choices.
    await page("Emulation.setDeviceMetricsOverride", { width: 360, height: 640, deviceScaleFactor: 1, mobile: false });
    await openPath(`&body=${MODEL}&time=${5 * STEP}&still=1`);
    await evaluate(`(() => { const v = ${VIEWER}; v.toggleIndex(true); v.shadowRoot.querySelector("cells-index .index-row").click(); v.toggleIndex(false); })()`);
    await atRest();
    const both = await saidOver(), clearOver = async () => clear(await saidOver(), 2);
    await picture("spatial-panel-low-phone");
    check("on a low phone with a part's panel open, the picture's words on what is invented and what is the viewer's model stand clear over the legend's title", clear(both, 2), JSON.stringify(both));
    await page("Emulation.setDeviceMetricsOverride", { width: 640, height: 360, deviceScaleFactor: 1, mobile: false });
    await atRest();
    const sideways = await saidOver();
    await picture("spatial-panel-low-sideways");
    check("and on it held sideways, between the lines under the bar and the legend's title", clear(sideways, 2), JSON.stringify(sideways));
    await page("Emulation.setDeviceMetricsOverride", { width: 360, height: 640, deviceScaleFactor: 1, mobile: false });
    await atRest();
    await caught("those words clear of the legend's title, read with the panel as tall as it was", clearOver, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = "cells-panel { max-height: 56% !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
    await open(`${base}?lens=cell&species=human&still=1`);
    await until(`${VIEWER}.current?.id === "cell"`, 60000);
    await settled({ moving: "auto" });
    const scope = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot; return { line: root.querySelector(".view-toggle").textContent, card: root.querySelector(".view").getClientRects().length > 0, picks: root.querySelectorAll(".view .species-pick").length }; })()`);
    const foldedCard = await scope();
    await pressIf(".view-toggle");
    await sleep(300);
    const openCard = await scope();
    await picture("spatial-scope-low-phone");
    check("on a low phone Scope's card folds behind a line that names the species, and a press opens it on its choices", foldedCard.line === "Human" && !foldedCard.card && openCard.card && openCard.picks === 1, JSON.stringify([foldedCard, openCard]));
    // A species with a strip of life stages, by touch: on a tablet the picture's words stand over the strip, which is taller for a finger; on a phone held sideways the Scale's card ends over the scale bar.
    // Then what a drawn life and a living cell add to a phone held sideways: the taller strip, the Scale's card behind its button, and the words on how much time goes by, which stand in the legend there.
    let openHere = "";
    for (const [width, height, over, under, old, species = "xenopus&still=1"] of [[768, 1024, ".caveat", "cells-timeline", ".caveat { bottom: 96px !important; }"], [844, 390, ".rail", ".scalebar-line", ".rail { max-height: calc(100% - 88px - var(--strip)) !important; }"], [1024, 768, "cells-timeline", ".scalebar", ".scalebar { bottom: calc(26px + var(--strip)) !important; }"],
      [667, 375, ".rail-toggle", ".look-switch", ".has-stages .scalebar { bottom: calc(var(--over) + 58px) !important; }", "xenopus&life=1&still=1"],
      [844, 390, ".rail-toggle", ".look-switch", ".frame:not(.has-panel) .picks { top: auto !important; bottom: 16px !important; right: 172px !important; }", "human&living=1&look=full"],
      [844, 390, ".legend-pace", ".legend-lead:not(.legend-pace)", ".legend-pace { display: none; }", "human&living=1&look=full"]]) {
      const beside = width === 1024, living = species.startsWith("human"), what = living ? "a living cell" : species.includes("life=1") ? "a drawn life's strip" : ""; // at 1024 the scale bar stands in the strip's own row, off the names over it
      if (openHere !== `${width} ${species}`) {
        await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
        await open(`${base}?lens=cell&species=${species}`);
        await until(`${VIEWER}.current?.id === "cell" && ${VIEWER}.shadowRoot.querySelector("${living ? ".rail.has-road" : ".tl-stop"}")`, 60000);
        await settled({ moving: "auto" });
        openHere = `${width} ${species}`;
      }
      const stood = () => evaluate(`(() => { const box = (name) => ${VIEWER}.shadowRoot.querySelector(name)?.getBoundingClientRect() ?? { width: 0, height: 0 }, a = box("${over}"), b = box("${under}"); return { foot: a.bottom, top: b.top, clear: a.height > 0 && b.width > 0 && (${beside} ? a.right <= b.left && Math.abs(a.bottom - b.bottom) < 8 : a.bottom <= b.top) }; })()`);
      const stands = await stood();
      await picture(`spatial-stages-${width}${living ? "-living" : species.includes("life=1") ? "-life" : ""}`);
      check(`at ${width} by ${height} with ${what || "a strip of life stages"}, ${over} ends ${beside ? "beside" : "over"} ${under}`, stands.clear, JSON.stringify(stands));
      await caught(`${over} ${beside ? "beside" : "over"} ${under}${what ? ` with ${what}` : ""}, read where it ended before`, async () => (await stood()).clear, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = "${old}"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
    }
    // E. coli on a phone upright. That it has no tissue, organ or body is said in the Scale's list and not on the picture, where the sentence lay on the cell; and where the
    // phone's camera takes 59 pixels at the top, which the document around the page leaves free, Scope's card still stands under the bar.
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await open(`${base}?lens=cell&species=ecoli&still=1`);
    await until(`${VIEWER}.current?.id === "cell"`, 60000);
    await settled({ moving: "auto" });
    const lone = () => evaluate(`(() => { const said = /single-celled/; return { listed: said.test(${VIEWER}.shadowRoot.querySelector(".rail-note")?.textContent), over: ${LENS}.labels.labels.filter((label) => said.test(label.text)).map((label) => label.shown).join() }; })()`);
    const roomy = (yes) => `(async () => { for (const label of ${LENS}.labels.labels) if (/single-celled/.test(label.text)) label.roomy = ${yes}; ${VIEWER}.stage.invalidate(); await new Promise((done) => setTimeout(done, 400)); })()`;
    const sentence = await lone();
    check("on a phone E. coli's sentence on its levels stands in the Scale's list, not over the cell", sentence.listed && sentence.over === "false", JSON.stringify(sentence));
    await caught("the sentence off the picture, read with it for every width", async () => (await lone()).over === "false", roomy(false), roomy(true));
    await page("Emulation.setSafeAreaInsetsOverride", { insets: { top: 59, bottom: 34 } });
    await atRest();
    const headOf = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot, bar = root.querySelector(".switch").getBoundingClientRect(), card = root.querySelector(".view").getBoundingClientRect(); return { page: ${VIEWER}.getBoundingClientRect().top, bar: bar.bottom, card: card.top, under: card.height > 0 && bar.bottom <= card.top }; })()`);
    const head = await headOf();
    await picture("spatial-ecoli-phone");
    check("on a phone with a camera at the top Scope's card stands under the bar", head.page === 59 && head.under, JSON.stringify(head));
    await caught("the card under the bar, read with the camera's room left twice", async () => (await headOf()).under, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = ".bar { padding-block: max(8px, env(safe-area-inset-top, 0px)) 8px !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
    await page("Emulation.setSafeAreaInsetsOverride", { insets: {} });
    // Engine's stack on an upright tablet: the name of each of its layers stands in the picture, none under the card or the bar.
    await page("Emulation.setDeviceMetricsOverride", { width: 768, height: 1024, deviceScaleFactor: 1, mobile: false });
    await open(`${base}?lens=engine&still=1`);
    await until(`${VIEWER}.current?.id === "engine"`, 60000);
    await settled({ moving: "auto" });
    const layers = () => evaluate(`(() => { const { labels } = ${LENS}, names = labels.labels.filter((label) => label.kind === "layer"); return { all: names.length, off: names.filter((label) => !label.shown).map((label) => label.element.textContent) }; })()`);
    const named = await layers();
    await picture("spatial-engine-tablet");
    check("on an upright tablet each layer of Engine has its name in the picture", named.all > 6 && named.off.length <= 2, JSON.stringify(named));
    await caught("Engine's names on a tablet, read with the stack framed for the whole window", async () => (await layers()).off.length <= 2, `(() => { const lens = ${LENS}; lens.tight = () => false; lens.goHome(); })()`, `(() => { const lens = ${LENS}; delete lens.tight; lens.goHome(); })()`);
    // And with a panel open the words on how to turn it end before the panel.
    await evaluate(`(() => { const v = ${VIEWER}, first = v.current.labels.labels.find((label) => label.shown && label.element.dataset.label); v.select(first.element.dataset.label); })()`);
    await atRest();
    const turnWords = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot, a = root.querySelector(".hint").getBoundingClientRect(), b = root.querySelector("cells-panel").getBoundingClientRect(); return { words: [a.left, a.right], panel: b.left, clear: a.width > 0 && b.width > 0 && a.left >= 0 && a.right <= b.left }; })()`);
    const ends = await turnWords();
    check("on an upright tablet the words on how to turn the picture end before an open panel", ends.clear, JSON.stringify(ends));
    await caught("those words before the panel, read in the window's middle", async () => (await turnWords()).clear, `(() => { const style = document.createElement("style"); style.id = "planted"; style.textContent = ".hint { left: 50% !important; }"; ${VIEWER}.shadowRoot.append(style); })()`, `${VIEWER}.shadowRoot.querySelector("#planted").remove()`);
    await page("Emulation.setTouchEmulationEnabled", { enabled: false });
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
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
    // On the narrowest phone the words take three lines, and on the widest window of this kind one: the legend folded, they stand under the controls at both.
    await press(".legend-toggle");
    await until(`!${VIEWER}.shadowRoot.querySelector("cells-legend").classList.contains("is-open")`, 10000);
    const wordsAt = [];
    let wordsAtClear = true;
    for (const [width, height] of [[320, 700], [740, 900], [390, 844]]) {
      await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await atRest();
      wordsAt.push(await wordsRead());
      wordsAtClear &&= await wordsClear();
    }
    check("the picture's words of the model stand clear of the page's controls on the narrowest phone too, on three lines, and on a window of 740 pixels, on one", wordsAtClear && wordsAt[0].bottom - wordsAt[0].top > 40 && wordsAt[1].bottom - wordsAt[1].top < 20, JSON.stringify(wordsAt));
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
  }

  // ======== The charts' workbench (the part `charts`'s section; tools/lib/spatial_parts.mjs).
  if (section("charts")) {
    // ---- the charts' workbench (src/lenses/spatial_workbench.js), on the charts' own package. Each row reads the page
    // and judges what it read against numbers written here by hand. Then a fault is planted in the page, the same
    // reading is taken and judged again, and the row must fail: the line that begins "planted" passes where it does.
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
    // By hand: a plot starts 62 pixels in (56 before its scale's numbers were 12 px high) and ends 10 short of the chart's width, and shows 0 s to 4 s; 1.25 s is 5/16 of the way across.
    const cursorAt = (r, time) => 62 + (time / 4) * (r.width - 72);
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
    const sought = (r, time) => Math.abs(r.time - time) <= 2 / (r.width - 72) + 1e-9 && !r.playing && underOne(r);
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
    const stretched = (r, least, most) => Array.isArray(r.window) && Math.abs(r.window[0] - least) <= 2 / (r.width - 72) + 1e-9 && Math.abs(r.window[1] - most) <= 2 / (r.width - 72) + 1e-9 && r.charts.filter((c) => c.cursor !== undefined).every((c) => c.from === r.window[0] && c.to === r.window[1]) && r.said.startsWith(`Showing ${r.window[0].toLocaleString("en-US", { maximumSignificantDigits: 5 })} s to ${r.window[1].toLocaleString("en-US", { maximumSignificantDigits: 5 })} s of 0 s to 4 s.`) && r.address === `${CHARTS};t(${r.window[0]},${r.window[1]})`;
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
    await seenRow({ check, evaluate, where: "the charts' workbench", plant: false });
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
    await seenRow({ check, evaluate, where: "on a phone, the charts' workbench", plant: false });
    check("on a phone's window the workbench lies between the bar and the timeline with every control inside it, in both themes, under the one cursor", narrowBench && clear(await bench()), JSON.stringify({ box: b.box, timeline: b.timeline.top, bar: b.bar.bottom, inside: b.inside, width: b.width }));
    await evaluate(`${BENCH}.box.style.bottom = "0px"`);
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
    // The card's box is not all: the room there is less than the bench's own head, whose rows must not run on over the timeline.
    const overLine = () => evaluate(`(() => { const root = ${VIEWER}.shadowRoot, line = root.querySelector("cells-timeline").getBoundingClientRect(); let over = 0; for (let x = line.left + 4; x < line.right; x += 8) for (let y = line.top + 4; y < line.bottom; y += 6) if (root.elementFromPoint(x, y)?.closest(".sp-bench")) over += 1; return over; })()`);
    const ranOn = await overLine();
    check("and nothing of the workbench stands over the timeline there: what its card has no room for is reached by scrolling the card", ranOn === 0, `${ranOn} places of the timeline`);
    await evaluate(`${BENCH}.box.style.overflow = "visible"`);
    const ranOnPlanted = await overLine();
    await evaluate(`${BENCH}.box.style.overflow = ""`);
    planted("the same card with its rows let run on is found over the timeline", ranOnPlanted > 0, `${ranOnPlanted} places`);
    await evaluate(`${VIEWER}.select(null)`);
    await benchRest();
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

    // ---- a quantity's members on the workbench (the charts' package with a stock, by hand from its rule). "Add a chart"
    // offers the stock once for each of its two parts, with the member the view has chosen of it, its first, and how
    // many members there are. The second part's chosen, its chart stands last with its own controls open: its bolts,
    // (n + 4) // 8, from 0 to 8 over the run's 65 slow samples, in both runs. Its member is chosen there among the
    // quantity's three, by label: the washers, (n + 4) // 24, are from 0 to 2.
    const openStock = async (query) => {
      await open(`${base}?lens=experiments&package=${STOCK}&still=1${query}`);
      await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
      await benchRest();
    };
    await openStock("&charts=line(wheel-level)");
    await until(`${BENCH}.drawn.length === 1 && !${BENCH}.busy`, 30000);
    const stockOffers = await evaluate(`[...${BENCH}.box.querySelectorAll(".sp-bench-add optgroup")].map((group) => [group.label, [...group.querySelectorAll("option")].map((option) => option.textContent).filter((label) => label.includes("Stock"))]).filter((group) => group[1].length)`);
    await evaluate(`(() => { const select = ${BENCH}.box.querySelector(".sp-bench-add"), option = [...select.options].find((item) => item.textContent.startsWith("Stock · Part 2")); select.value = option.value; select.dispatchEvent(new Event("change")); })()`);
    await until(`${BENCH}.drawn.length === 2 && !${BENCH}.busy`, 20000);
    await benchRest();
    /** The bench's second chart as it stands: what the address spells, its head, and its own choice of member. */
    const memberChart = () =>
      evaluate(`(() => {
        const drawn = ${BENCH}.drawn[1], figure = drawn?.figure, select = figure?.querySelector(".sp-bench-member");
        return {
          address: new URL(location.href).searchParams.get("charts"), title: drawn?.pic.querySelector(".ch-chart-title")?.textContent || "", lines: drawn?.pic.querySelectorAll("path.ch-line").length ?? 0,
          open: Boolean(figure?.querySelector(".sp-bench-edit")?.open), shown: Boolean(select) && select.getClientRects().length > 0, says: select?.getAttribute("aria-label") || "",
          members: select ? [...select.options].map((option) => option.textContent) : [], chosen: select?.value ?? null,
        };
      })()`);
    const withBolts = await memberChart();
    await picture("spatial-bench-member");
    await evaluate(`(() => { const select = ${BENCH}.drawn[1].figure.querySelector(".sp-bench-member"); select.value = "washers"; select.dispatchEvent(new Event("change")); })()`);
    await until(`${BENCH}.charts[1]?.series[0].member_id === "washers" && !${BENCH}.busy && (${BENCH}.drawn[1]?.pic.querySelector(".ch-chart-title")?.textContent || "").includes("Washers")`, 20000);
    await benchRest();
    const withWashers = await memberChart();
    const memberChosen = (first, then) =>
      first.address === "line(wheel-level);line(part-stock@part-1/bolts)" && first.title === "Stock: Bolts · Part 2 · 0 to 8" && first.lines === 2 && first.open && first.shown && first.says === "The member of Stock · Part 2 charted" && same(first.members, ["Bolts", "Nuts", "Washers"]) && first.chosen === "bolts" &&
      then.address === "line(wheel-level);line(part-stock@part-1/washers)" && then.title === "Stock: Washers · Part 2 · 0 to 2" && then.lines === 2 && then.open && then.shown && then.chosen === "washers";
    check("the workbench's list offers a quantity's members once for each part; added, the member's chart stands with its own controls open, and another member chosen there, by label, is charted in its place and spelled in the address", same(stockOffers, [["One member of a quantity, chosen under Change", ["Stock · Part 1: Bolts · one of 3 members", "Stock · Part 2: Bolts · one of 3 members"]]]) && memberChosen(withBolts, withWashers), JSON.stringify({ stockOffers, withBolts, withWashers }));
    planted("a choice of member that left the first member charted is caught", !memberChosen(withBolts, withBolts));

    // A pair takes exactly two series. The stock's bolts with no part named are one series, of two parts: asked for as a
    // pair by the address, the chart stands refused in the kind's own words, with nothing drawn; with each part named,
    // the two are a pair, the first across and the second up.
    const pairChart = () => evaluate(`(() => { const drawn = ${BENCH}.drawn[0]; return { address: new URL(location.href).searchParams.get("charts"), refused: drawn?.built.refused ?? null, plot: Boolean(drawn?.built.plot), words: [...(drawn?.pic.querySelectorAll("text") ?? [])].map((line) => line.textContent).join(" ").replace(/\\s+/g, " "), marks: drawn?.pic.querySelectorAll("path.ch-line, path.ch-dots").length ?? 0 }; })()`);
    await openStock("&charts=pair(part-stock/bolts)");
    await until(`${BENCH}.drawn.length === 1 && !${BENCH}.busy`, 30000);
    const onePair = await pairChart();
    await openStock("&charts=pair(part-stock@part-0/bolts,part-stock@part-1/bolts)");
    await until(`${BENCH}.drawn.length === 1 && !${BENCH}.busy`, 30000);
    const twoPair = await pairChart();
    const NOT_TWO = "One quantity against another takes exactly two series, the first across and the second up: this chart asks for 1. A series that names no part is every part of its track, and is still one series.";
    const pairHeld = (one, two) => one.refused === NOT_TWO && !one.plot && one.marks === 0 && one.words.replace(/ /g, "").includes(NOT_TWO.replace(/ /g, "")) && two.refused === null && two.plot && two.marks > 0 && two.words.includes("Stock: Bolts · Part 2 against Stock: Bolts · Part 1");
    check("a pair asked for with one series that is two parts stands refused in words, with nothing drawn; with each part named the two are drawn one against the other", pairHeld(onePair, twoPair), JSON.stringify({ onePair, twoPair }));
    planted("a pair drawn of one series is not read as refused", !pairHeld(twoPair, twoPair));

    // The steps to a change of a member's state. The steps' list offers the stock once for each part, with the member
    // the view has chosen. The second part's bolts change at 0.25 s, 0.75 s and so on, 8 times: a step rests just
    // before the first and then at it. With the picture coloured by the stock and another member chosen on the card,
    // its nuts, (n + 4) // 16, which change at 0.75 s, 1.75 s, 2.75 s and 3.75 s, the steps follow that member.
    await openStock("");
    const stepsOf = () => evaluate(`[...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="The steps stop at"] option')].map((option) => option.textContent).filter((label) => label.includes("Stock"))`);
    const stepsSaid = () => evaluate(`${VIEWER}.shadowRoot.querySelector(".sp-steps-said")?.textContent || ""`);
    const fromStart = async (...places) => {
      await evaluate(`${LENS}.seek(0)`);
      await atRest();
      const seen = [];
      for (const [time, side] of places) {
        await stepAfter();
        await until(`${LENS}.player.time === ${time} && ${LENS}.player.side === ${JSON.stringify(side)}`, 10000);
        await atRest();
        seen.push(await playhead());
      }
      return seen.map((at) => [at.time, at.side]);
    };
    const offeredBolts = await stepsOf();
    await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="The steps stop at"]'); select.value = "part-stock@part-1"; select.dispatchEvent(new Event("change")); })()`);
    await until(`${BENCH}.steps.choice === "part-stock@part-1"`, 10000);
    const boltStops = await fromStart([0.25, "before"], [0.25, "at"], [0.75, "before"]);
    await until(`(${VIEWER}.shadowRoot.querySelector(".sp-steps-said")?.textContent || "").includes("saved")`, 10000);
    const boltsSaid = await stepsSaid();
    await colourBy("part-stock");
    await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Colour by the member"]'); select.value = "nuts"; select.dispatchEvent(new Event("change")); })()`);
    await until(`!${LENS}.reading && ${LENS}.colouring?.member?.member_id === "nuts"`, 20000);
    await atRest();
    await until(`(${VIEWER}.shadowRoot.querySelector(".sp-steps-said")?.textContent || "").startsWith("4 ")`, 10000);
    const offeredNuts = await stepsOf(), nutsSaid = await stepsSaid(), nutStops = await fromStart([0.75, "before"], [0.75, "at"], [1.75, "before"]);
    const memberStepped = (stops) => same(stops, [[0.75, "before"], [0.75, "at"], [1.75, "before"]]);
    check("the steps stop at the changes of one member of a held quantity, the member the card has chosen: just before a change and at it, and with another member chosen there the steps follow it", same(offeredBolts, ["Changes of Stock · Part 1: Bolts", "Changes of Stock · Part 2: Bolts"]) && same(boltStops, [[0.25, "before"], [0.25, "at"], [0.75, "before"]]) && boltsSaid === "8 changes are saved. A step rests just before a change, then at it." && same(offeredNuts, ["Changes of Stock · Part 1: Nuts", "Changes of Stock · Part 2: Nuts"]) && nutsSaid === "4 changes are saved. A step rests just before a change, then at it." && memberStepped(nutStops), JSON.stringify({ offeredBolts, boltStops, boltsSaid, offeredNuts, nutsSaid, nutStops }));
    planted("steps that stayed at the first member's changes are caught", !memberStepped(boltStops));
    await colourBy("");
    await evaluate(`${BENCH}.steps.set(null)`);

    // ---- a track kept at its saved samples only is drawn as its samples, never joined. The stock's second run keeps
    // its total so, 65 samples a sixteenth of a second apart; the first run joins its own. On the bench the first run's
    // total is one line and the second's is 65 marks from the plot's left edge to its right, in that run's tone, with no
    // line; the chart says so under itself. The card's chart of the total draws the same, and says so.
    await openStock("&charts=line(wheel-total)");
    await until(`${BENCH}.drawn.length === 1 && !${BENCH}.busy`, 30000);
    await evaluate(`${LENS}.setPlot("wheel-total")`);
    await until(`(${VIEWER}.shadowRoot.querySelector(".sp-controls .sp-chart figcaption")?.textContent || "").startsWith("A total ·") && Boolean(${VIEWER}.shadowRoot.querySelector(".sp-controls .sp-chart path.sp-line"))`, 20000);
    await benchRest();
    /** Of each run, on the bench and on the card: how many lines join its samples, and how many marks stand apart, with where the first and the last stand and their tone. */
    const samplesDrawn = () =>
      evaluate(`(() => {
        const starts = (path) => [...((path?.getAttribute("d") || "").matchAll(/M(-?[\\d.]+) (-?[\\d.]+)/g))].map((found) => Number(found[1]));
        const drawn = ${BENCH}.drawn[0], pic = drawn.pic, card = ${VIEWER}.shadowRoot.querySelector(".sp-controls .sp-chart");
        const of = (root, line, marks) => [0, 1].map((arm) => {
          const joined = starts(root.querySelector("path." + line + (line === "ch-line" ? ".ch-arm-" : ".sp-arm-") + arm)), apart = root.querySelector("path." + marks + (line === "ch-line" ? ".ch-arm-" : ".sp-arm-") + arm), at = starts(apart);
          return { joined: joined.length, marks: at.length, first: at[0] ?? null, last: at.at(-1) ?? null, tone: apart ? (line === "ch-line" ? apart.getAttribute("stroke") : getComputedStyle(apart).stroke) : null };
        });
        return { bench: of(pic, "ch-line", "ch-sampled"), wide: drawn.built.plot.w, notes: drawn.built.notes, words: [...pic.querySelectorAll("text")].map((line) => line.textContent).join(" ").replace(/\\s+/g, " "), card: of(card, "sp-line", "sp-marks"), said: card.querySelector(".sp-chart-said")?.textContent || "", cardLine: getComputedStyle(card.querySelector("path.sp-line.sp-arm-0")).stroke };
      })()`);
    const totals = await samplesDrawn();
    await picture("spatial-samples-only");
    const KEPT_SO = "A total (Five turns a second) is kept at its saved samples only: each saved sample is drawn as a mark at its time, and nothing is drawn between two of them.";
    const asSamples = (found, [joinedRun, markedRun]) =>
      found.bench[joinedRun].joined === 1 && found.bench[joinedRun].marks === 0 && found.bench[markedRun].joined === 0 && found.bench[markedRun].marks === 65 && found.bench[markedRun].first === 0 && Math.abs(found.bench[markedRun].last - found.wide) < 0.01 && found.bench[markedRun].tone === ARM_TONES.light[1] &&
      same(found.notes, [KEPT_SO]) && found.words.replace(/ /g, "").includes(KEPT_SO.replace(/ /g, "")) &&
      found.card[joinedRun].joined === 1 && found.card[joinedRun].marks === 0 && found.card[markedRun].joined === 0 && found.card[markedRun].marks === 65 && /^rgb/.test(found.card[markedRun].tone || "") && found.card[markedRun].tone !== found.cardLine &&
      found.said === "One run keeps it at its saved samples only: each saved sample is drawn as a mark at its time, and nothing between two of them.";
    check("a track kept at its saved samples only is drawn as its samples: 65 marks of the run that keeps it so, no line through them, beside the line of the run that joins its own, on the bench and on the card; and each says so", asSamples(totals, [0, 1]), JSON.stringify(totals));
    planted("a run whose samples are joined by a line is not read as drawn at its samples only", !asSamples(totals, [1, 0]));
  }

  // ======== Surfaces, forms, junctions, every kind of shape, comparisons (the part `shapes`'s section; tools/lib/spatial_parts.mjs).
  if (section("shapes")) {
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

    // ---- the forms (shape_forms@1), by hand from the fixture's own numbers: an ellipsoid of radii (6, 4, 3) about the
    // world's origin, seen through, with a box of sides (2, 2, 2) at (-2, 0, 0) inside it, a collar, a tip, and a ring and
    // a helix on a wheel's frame that turns by 2 pi t about +z of a mount at (0, 0, 4).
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
    // The see-through body from two directions, the box inside it in sight: from its side (the camera at (0, -24, 8) of
    // the run's world, looking at (0, 0, 2), stood there through the rig, its up the page's), and from below it.
    await evaluate(`(() => { const lens = ${LENS}, a = lens.arms[0], o = lens.originOf(a, lens.timeOf(a), lens.player.side), V = lens.stage.camera.position.constructor; const at = (p) => new V((p[0] - o[0]) * lens.scale, (p[1] - o[1]) * lens.scale, (p[2] - o[2]) * lens.scale).add(a.scene.group.position); const from = at([0, -24, 8]), to = at([0, 0, 2]), d = from.clone().sub(to), r = d.length(); lens.stage.rig.setView({ target: to, distance: r, azimuth: Math.atan2(d.x, d.z), polar: Math.acos(Math.max(-1, Math.min(1, d.y / r))) }); lens.stage.invalidate(); })()`);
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
    await evaluate(`(() => { const lens = ${LENS}; lens.stage.rig.setView({ target: new (lens.stage.camera.position.constructor)(0, 0, 0), distance: 8.5, azimuth: 2.6, polar: 2.3 }); lens.stage.invalidate(); })()`);
    await atRest();
    await picture("spatial-see-through-below");
    // Under that camera, turned round and under the picture, the words that the numbers are invented still stand at the
    // picture's top, where they stand in the opening view (and there, over the point they were given).
    const noteTurned = await noteBox();
    check("under a camera turned away from the opening view the words that the numbers are invented stand at the picture's top, where they stand in the opening view, over the point they were given", Array.isArray(noteOpening) && Array.isArray(noteTurned) && Math.abs(noteOpening[0] - noteAnchor[0]) < 2 && noteOpening[1] < noteAnchor[1] && Math.abs(noteTurned[0] - noteOpening[0]) < 2 && Math.abs(noteTurned[1] - noteOpening[1]) < 2, JSON.stringify({ noteAnchor, noteOpening, noteTurned }));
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
    // x = 4 + 212 t and y = 60 - 14 (v - 2) of the chart's 220 by 64: each point of the line where it stands in the
    // picture, its own numbers moved as its group is (the chart draws its lines in a group moved by its margin).
    await openAt("members-one", 0.5);
    await evaluate(`(() => { const select = ${VIEWER}.shadowRoot.querySelector('select[aria-label="Chart the member"]'); select.value = "m2"; select.dispatchEvent(new Event("change")); })()`);
    await until(`(${VIEWER}.shadowRoot.querySelector(".sp-chart figcaption")?.textContent || "").startsWith("Eight amounts: Member 3 ·")`, 20000);
    const charted = await evaluate(`(() => { const chart = ${VIEWER}.shadowRoot.querySelector(".sp-chart"); return { caption: chart?.querySelector("figcaption")?.textContent ?? null, lines: [...(chart?.querySelectorAll("path.sp-line") ?? [])].map((line) => { const n = line.getAttribute("d").match(/-?\\d+(\\.\\d+)?/g).map(Number), by = ((line.parentNode.getAttribute?.("transform") || "").match(/-?\\d+(\\.\\d+)?/g) ?? []).map(Number); return Array.from({ length: n.length / 2 }, (_, k) => [n[2 * k] + (by[0] ?? 0), n[2 * k + 1] + (by[1] ?? 0)]); }), options: [...${VIEWER}.shadowRoot.querySelectorAll('select[aria-label="Chart the member"] option')].map((option) => option.textContent) }; })()`);
    check("the card charts one member of a quantity, chosen by its label: that member's own samples, on its own range", charted.caption === "Eight amounts: Member 3 · 2 to 6 amol" && same(charted.lines, [[[4, 60], [57, 46], [110, 32], [163, 18], [216, 4]]]) && charted.options.length === 8 && charted.options[2] === "Member 3", JSON.stringify(charted));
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

    // ---- a body model, a part's path and the charts among shapes of every kind (the check's own package
    // rod-among-kinds, by hand from its own rule, tools/lib/spatial_test_packages.py): the moving rod of the rows above,
    // and lying still in the world a see-through shell of radii (4,000, 3,000, 3,000) nm about the rod's first place,
    // (40,000, -20,000, 5,000), a block, and a plate (a surface) with a value on each face; one more shape of the rod's
    // own, a ring about its middle; and two amounts of the rod as one quantity's members, Alpha 1 + t and Beta 8 - 2t
    // amol in both runs. At step 5 the rod's middle is at (41,000, -20,000, 5,000), inside the shell.
    const AMONG = "rod-among-kinds", ROD_SHAPES = ["rod-shape", "rod-mark", ...[0, 1, 2, 3, 4].flatMap((k) => [`part-${k}-pointer`, `part-${k}-mark`]), "rod-band"];
    const openAmong = async (query) => {
      await open(`${base}?lens=experiments&package=${AMONG}${query}`);
      await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
      await until(`!${LENS}.pending`, 30000);
      await atRest();
    };
    /** What each arm draws: the model, the shapes it stands in place of, the forms drawn with instances, the surfaces, what is lent, and what could not be placed. */
    const amongNow = () => evaluate(`${LENS}.arms.map((arm) => { const scene = arm.scene; return { model: scene.body?.model.constructor.id ?? null, stood: scene.shapes.filter((shape, i) => scene.modelled[i]).map((shape) => shape.representation_id), forms: [...scene.forms.keys()], surfaces: scene.surfaces.length, path: Boolean(scene.path), lent: scene.lent.length, unplaced: scene.unplaced }; })`);
    const GLASS_AND_BLOCK = ["sphere:illustrated:back", "sphere:illustrated:front", "box:illustrated"];
    const amongModel = async (lent) => (await amongNow()).every((arm) => arm.model === "rod-bacterium" && same(arm.stood, ROD_SHAPES.filter((id) => id !== "rod-mark" && id !== "rod-band")) && GLASS_AND_BLOCK.every((key) => glassOf(arm.forms).includes(key)) && arm.surfaces === 1 && arm.lent === lent && arm.path === (lent === 2) && arm.unplaced === 0);
    await openAmong(`&body=${MODEL}&time=${5 * STEP}&still=1`);
    check("a body model among shapes of every kind stands in place of the shape its entry names, the rod's capsule, and of every shape of its turning parts, which its entry binds whole, and of no other: the rod's mark and ring are drawn, and the see-through shell, the block and the plate are drawn with it", await amongModel(1), JSON.stringify((await amongNow())[0]));
    await caught(
      "a model that stands in place of every shape of the run",
      () => amongModel(1),
      `(() => { const lens = ${LENS}; for (const arm of lens.arms) lens.bodies.of(arm).draws = () => true; lens.recolour(); })()`,
      `(() => { const lens = ${LENS}; for (const arm of lens.arms) delete lens.bodies.of(arm).draws; lens.recolour(); })()`
    );
    // What of the model is see-through is drawn among the scene's glass as the scene's own faint glass is: after every
    // far side and before every near side, each mesh in its own order among the others; what is solid keeps its order.
    const glassOrders = () => evaluate(`${LENS}.arms.map((arm) => { const scene = arm.scene, far = [], near = [], see = [], solid = []; for (const form of scene.forms.values()) { if (form.side === "back") far.push(form.mesh.renderOrder); if (form.side === "front") near.push(form.mesh.renderOrder); } for (const guest of scene.lent) guest.group.traverse((node) => { if (!node.material) return; ([].concat(node.material).some((one) => one.transparent) ? see : solid).push([node.renderOrder, node.userData.order ?? node.renderOrder]); }); const last = Math.max(...far), first = Math.min(...near); return { far: last, near: first, see: see.length, own: [...new Set(see.map((one) => one[1]))].sort((a, b) => a - b), between: see.every((one) => one[0] > last && one[0] < first), kept: see.every((a) => see.every((b) => a[1] === b[1] || a[1] < b[1] === a[0] < b[0])), solid: solid.every((one) => one[0] === one[1]) }; })`);
    const ordered = async () => (await glassOrders()).every((arm) => arm.see > 0 && arm.own.length > 1 && arm.between && arm.kept && arm.solid);
    check("the model's see-through meshes are drawn between the glass's far sides and its near sides, in their own order among themselves, and its solid ones in their own order", await ordered(), JSON.stringify((await glassOrders())[0]));
    await caught(
      "a model drawn in its own order among the scene's glass",
      ordered,
      `(() => { const lens = ${LENS}; for (const arm of lens.arms) { const scene = arm.scene; scene.amongOwn = scene.among; scene.among = () => {}; for (const guest of scene.lent) guest.group.traverse((node) => { if (node.userData.order !== undefined) node.renderOrder = node.userData.order; }); } lens.show(true); lens.stage.invalidate(); })()`,
      `(() => { const lens = ${LENS}; for (const arm of lens.arms) { arm.scene.among = arm.scene.amongOwn; delete arm.scene.amongOwn; } lens.show(true); lens.stage.invalidate(); })()`
    );
    await picture("spatial-model-among-kinds");
    // A real press through the shell onto the rod inside it takes the rod, which the model draws; where nothing is
    // inside the shell (2,400 nm ahead of the rod's middle, past its front end and its hairs), it takes the shell.
    await pressWorld(0, [41000, -20000, 5000]);
    const rodTaken = await until(`${VIEWER}.state.selected === "spatial:rates-1:rod-0"`, 10000);
    const rodInGlass = (await panelWords()).facts["Drawn as"] ?? "";
    await evaluate(`${VIEWER}.select(null)`);
    await atRest();
    await pressWorld(0, [43400, -20000, 5000]);
    const shellTaken = await until(`${VIEWER}.state.selected === "spatial:rates-1:shell-0"`, 10000);
    const shellInGlass = (await panelWords()).facts["Drawn as"] ?? "";
    check("a real press through the see-through shell takes the model's body inside it, and the shell where nothing is inside it; the body's panel names the run's own shapes the model stands in place of, the ring among them", rodTaken && shellTaken && rodInGlass.startsWith("The viewer's model of E. coli") && rodInGlass.includes("(capsule, marker (an illustration), ring (an illustration))") && shellInGlass === "ellipsoid (an illustration)", JSON.stringify({ rodTaken, shellTaken, rodInGlass, shellInGlass, selected: await evaluate(`${VIEWER}.state.selected`) }));
    await evaluate(`${VIEWER}.select(null)`);
    await atRest();
    // The run's own shapes are a press away: every shape is drawn by its own kind again, the ring on the rod.
    await chooseOn("Drawn as", "");
    const plainAgain = await amongNow();
    check("with the run's own shapes chosen on the card, nothing is stood for: the rod's capsule and its ring are drawn again, with the glass, the block and the plate", plainAgain.every((arm) => arm.model === null && arm.stood.length === 0 && arm.lent === 0 && arm.surfaces === 1 && arm.forms.some((key) => key.startsWith("ring/")) && arm.forms.includes("cylinder:recorded") && same(glassOf(arm.forms).filter((key) => GLASS_AND_BLOCK.includes(key)), GLASS_AND_BLOCK)), JSON.stringify(plainAgain[0]));

    // The member chosen of a quantity colours the model's envelope and the rod's path by the rule that colours a shape.
    // At 0.5 s (step 64) Beta is 7 on a scale from 4 to 8, three quarters of the way: the ramp's fourth stop; Alpha is
    // 1.5 on a scale from 1 to 3, a quarter of the way: its second. Along the path Beta is 8 - n/64 at step n.
    await openAmong(`&body=${MODEL}&path=whole&time=0.5&still=1`);
    check("the model, the rod's path and the newer kinds in one scene: the path is lent to the scene with the model, and both are drawn with the glass, the block and the plate", await amongModel(2), JSON.stringify((await amongNow())[0]));
    const ramp = await evaluate(`[0, 1, 2, 3, 4].map((n) => getComputedStyle(${VIEWER}).getPropertyValue("--seq-" + n).trim().toLowerCase())`);
    const memberTones = () => evaluate(`${LENS}.arms.map((arm) => { const scene = arm.scene, model = scene.body.model, skin = model.forms[0].skins?.valued, trail = scene.path; return { carrier: model.carrier, skin: skin?.visible && skin.count ? Array.from(skin.instanceColor.array.subarray(0, 3)) : null, key: trail?.valued?.key ?? null, at: trail?.valued ? [0, 64, 128, 192, 256].map((row) => trail.colourAt(row)) : null, values: trail?.valued ? [0, 64, 128, 192, 256].map((row) => trail.valued.values[row]) : null, member: scene.colouring?.memberAt ?? null }; })`);
    const tonedBy = async (member, stop, stops, values) => { const now = await memberTones(); return stop !== null && now[0].carrier === "other" && now[0].skin === null && now[1].carrier === "other" && now[1].skin === null && now[0].key === `rod-amounts\n${member}` && same(now[0].at, stops.map((n) => ramp[n])) && within(now[0].values, values, 1e-9); };
    await colourBy("rod-amounts");
    await memberBy("b");
    await until(`!${LENS}.pending`, 30000);
    await atRest();
    const betaWords = await scaleWords();
    check("coloured by one member of the rod's amounts, which the rod's entry shows at no place of its model (a tint takes a quantity of one number), each model is faint and colours nothing by it, and the rod's path takes the member's colour at each saved place, on the member's own range, which the legend names", (await tonedBy("b", 3, [4, 3, 2, 1, 0], [8, 7, 6, 5, 4])) && betaWords.title.startsWith("Two amounts of the rod: Beta") && same(betaWords.ticks, ["4", "8"]), `${JSON.stringify((await memberTones())[0])} ${JSON.stringify([betaWords.title, betaWords.ticks])}`);
    await caught(
      "an envelope coloured by a quantity its entry shows at no place (the model taking the convention's place for it)",
      () => tonedBy("b", 3, [4, 3, 2, 1, 0], [8, 7, 6, 5, 4]),
      `(() => { const lens = ${LENS}; for (const arm of lens.arms) lens.bodies.of(arm).shownAt = () => ({ place: "envelope", of: "body" }); lens.show(true); lens.stage.invalidate(); })()`,
      `(() => { const lens = ${LENS}; for (const arm of lens.arms) delete lens.bodies.of(arm).shownAt; lens.show(true); lens.stage.invalidate(); })()`
    );
    await picture("spatial-model-path-member");
    await memberBy("a");
    await until(`!${LENS}.pending`, 30000);
    await atRest();
    check("another member chosen colours the envelope and the path by its own values on its own range", await tonedBy("a", 1, [0, 1, 2, 3, 4], [1, 1.5, 2, 2.5, 3]), JSON.stringify((await memberTones())[0]));
    // A value on the plate's faces is no quantity of the rod: the faces take it, the model carries none and is faint, the path keeps its ink.
    await colourBy("plate-face-value");
    await until(`!${LENS}.pending`, 30000);
    await atRest();
    const onFaces = await evaluate(`${LENS}.arms.map((arm) => { const scene = arm.scene; return { covered: scene.shapes.filter((shape, i) => scene.covered[i]).map((shape) => shape.representation_id), carrier: scene.body.model.carrier, valued: scene.path?.valued ?? null, ink: scene.path?.colourAt(64) ?? null }; })`);
    check("coloured by a value on the plate's faces, the faces take it by their own kind; the model has none of it and is faint, and the path keeps its own ink", onFaces.every((arm) => same(arm.covered, ["plate-faces"]) && arm.carrier === "other" && arm.valued === null) && !ramp.includes(onFaces[0].ink), JSON.stringify(onFaces[0]));
    await colourBy("");

    // The workbench charts two members of one quantity in one chart, asked for by the address: Alpha, drawn solid,
    // rises from 1 to 3 and Beta, dashed, falls from 8 to 4, both runs on each (the runs' amounts are the same). The
    // chart's title is wrapped to its width, a line an element: its words are read in the order they stand.
    await openAmong(`&time=0.5&still=1&charts=line(rod-amounts/a,rod-amounts/b)`);
    await benchRest();
    const memberLines = () => evaluate(`(() => { const drawn = ${BENCH}.drawn[0]; if (!drawn) return null; const ends = (d) => { const n = d.match(/-?\\d+(\\.\\d+)?/g).map(Number); return [n[1], n.at(-1)]; }; return { words: [...drawn.pic.querySelectorAll("text")].map((line) => line.textContent).join(" ").replace(/\\s+/g, " "), lines: [...drawn.pic.querySelectorAll("path.ch-line")].map((line) => { const [first, last] = ends(line.getAttribute("d")); return [line.getAttribute("stroke-dasharray") ? "dashed" : "solid", last < first ? "rises" : last > first ? "falls" : "level"]; }), address: new URL(location.href).searchParams.get("charts") }; })()`);
    const membersCharted = async () => { const found = await memberLines(); return Boolean(found) && found.words.includes("Two amounts of the rod: Alpha, Two amounts of the rod: Beta · 1 to 8 amol") && same(found.lines, [["solid", "rises"], ["solid", "rises"], ["dashed", "falls"], ["dashed", "falls"]]) && found.address === "line(rod-amounts/a,rod-amounts/b)"; };
    check("the workbench charts two members of one quantity, asked for by the address: each member's own samples in both runs, named with the member's label, and the address spells them", await membersCharted(), JSON.stringify(await memberLines()));
    await caught(
      "a member charted with another member's samples",
      membersCharted,
      `(() => { const lens = ${LENS}, kept = lens.series; kept.readOwn = kept.read; kept.read = (run, track, entity, member = null) => kept.readOwn(run, track, entity, member === "a" ? "b" : member === "b" ? "a" : member); return ${BENCH}.refresh().then(() => true); })()`,
      `(() => { const lens = ${LENS}, kept = lens.series; delete kept.read; delete kept.readOwn; return ${BENCH}.refresh().then(() => true); })()`
    );
    await picture("spatial-bench-members");
    // A quantity that lists members asked for with no member is not drawn, and the bench says why, in words.
    await openAmong(`&time=0.5&still=1&charts=line(rod-amounts)`);
    await benchRest();
    // (The chart's words are wrapped to its width, line by line: they are read with the breaks taken out.)
    const noMember = await evaluate(`(${VIEWER}.shadowRoot.querySelector(".sp-bench")?.textContent || "").replace(/\\s+/g, "")`);
    check("a quantity that lists members asked for with no member is not charted, and the workbench says which members it has and how one is named", noMember.includes("Two amounts of the rod has 2 members, and one is charted at a time: name one after the quantity, as rod-amounts/a. Its members: a (Alpha), b (Beta).".replace(/\s+/g, "")), noMember.slice(0, 500));

    // ---- comparisons (revision 2.0, step 2; docs/spatial_replay_v2/COMPARISONS.md, "How the view would draw it" and "What
    // the view must never draw"), on the fixture `comparisons` and the packages made from it. What the page must show is
    // written here by hand from the fixture's rule: the speed is the setting over the drag, 8 pN nm to 0.5 s and -4 after
    // it (but in setting-held, 8 throughout), every quarter second to 1 s; so at 0.75 s setting-held turns at 32 rad/s,
    // as-set (drag 0.25) at -16 and drag-doubled (0.5) at -8. Each row is followed by a planted fault it must catch.
    // A package opened by its address, at rest: where no run is open (or it cannot be read) there is no picture to wait for.
    // The fixture comparisons carries a document of hints (revision 2.0, step 7), and so do the packages made from it:
    // these rows hold the viewer's own opening, which the address asks for by `opening=viewer` (the hints' own rows,
    // tools/lib/spatial_hints_rows.mjs, hold the hinted opening).
    const openCompared = async (query) => {
      await open(`${base}?lens=experiments&package=${query}&still=1&opening=viewer`);
      await until(`${LENS}.id === "spatial" && (${LENS}.built || Boolean(${LENS}.idle) || Boolean(${LENS}.failed))`, 60000);
      if (await evaluate(`${LENS}.built`)) await atRest();
      else await settled({ moving: "auto" });
    };
    const ROOT_ = `${VIEWER}.shadowRoot`;
    const cardText = (selector) => evaluate(`[...${ROOT_}.querySelectorAll(${JSON.stringify(selector)})].map((item) => item.textContent)`);
    const armsShown = () => evaluate(`${LENS}.arms.map((arm) => arm.run.id)`);
    // The opening: the package's first comparison, a control: the control, then the first repeat of the other case.
    await openCompared(`${COMPARED}&time=0.75`);
    const openingRead = async () => same(await armsShown(), ["setting-held", "as-set-0"]) && same((await values())["Angular speed"], ["32 rad/s", "-16 rad/s"]) && same(await cardText(".sp-opening"), ["Opened on the package's first comparison, “The setting held, and the setting changed” (a control): “The setting never changed”, and “As set up, first repeat”."]);
    check("comparisons: the package opens on its first comparison, a control: the control beside the first repeat of the changed case, with their own numbers, and the card says what it opened on", await openingRead(), JSON.stringify({ arms: await armsShown(), values: (await values())["Angular speed"], opening: await cardText(".sp-opening") }));
    planted("the opening read with its two arms the other way round", !(await (async () => { await evaluate(`${LENS}.setArms(["as-set-0", "setting-held"])`); await atRest(); return openingRead(); })()));
    await openCompared(`${COMPARED}&time=0.75`);
    await picture("spatial-compare-opening");
    await seenRow({ check, evaluate, where: "a comparison of two runs", plant: false });
    // 1. The comparisons listed on the card by their labels with their kind; one chosen sets its arms, and the address carries it.
    const listedComparisons = await evaluate(`[...${ROOT_}.querySelectorAll('select[aria-label="Comparison"] option')].map((option) => [option.value, option.textContent, option.selected])`);
    await chooseOn("Comparison", "across-drag");
    await until(`${LENS}.built && ${LENS}.arms.map((arm) => arm.run.id).join() === "as-set-0,drag-doubled"`, 20000);
    await atRest();
    const chosenRead = async () => same(await armsShown(), ["as-set-0", "drag-doubled"]) && (await evaluate(`${LENS}.lining.choice?.id`)) === "example.setting_changed#1" && new URL(await evaluate("location.href")).searchParams.get("compare") === "across-drag";
    check("comparisons: the card lists the comparisons by their labels with their kind; one chosen shows its first two points, lined up at its aligned_at, and the address carries it", same(listedComparisons, [["held-against-changed", "The setting held, and the setting changed · a control", true], ["across-drag", "Across the drag · a sweep", false], ["two-models", "With no inertia, and with inertia · two models", false]]) && (await chosenRead()), JSON.stringify({ listedComparisons, arms: await armsShown(), address: await evaluate("location.search") }));
    const address = await evaluate("location.search");
    await open(`${base}${address}`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
    const reopened = await chosenRead();
    await open(`${base}${address.replace(/&?compare=[^&]*/, "")}`);
    await until(`${LENS}.id === "spatial" && ${LENS}.built`, 60000);
    await atRest();
    check("comparisons: a link opens on the comparison it names; the same address with its compare= taken away opens on the first (the planted fault)", reopened && !(await chosenRead()) && same(await armsShown(), ["setting-held", "as-set-0"]), JSON.stringify({ reopened, arms: await armsShown() }));
    // 2. What was changed: the package's words, the parameter's two values and its unit, its event marked on the timeline,
    // its track charted first.
    await openCompared(`${COMPARED}&time=0.75`);
    const changeRead = async () => {
      const said = await evaluate(`({ lines: [...${ROOT_}.querySelectorAll(".sp-compare-line")].map((line) => line.textContent), marked: [...${ROOT_}.querySelectorAll("cells-timeline .tl-stop.is-marked")].map((stop) => [stop.dataset.time, stop.title]), chart: ${ROOT_}.querySelector(".sp-chart:not(.sp-sweep):not(.sp-difference) figcaption")?.textContent || "" })`);
      return { said, ok: said.lines.includes("What was changed in As set up, first repeat (as-set), in the package's words: “At 0.5 s the drive's setting goes from 8 to -4 pN nm.”") && said.lines.includes("The drive's setting held all through: false here, true in the control (no unit).") && said.lines.includes("Its event, marked on the timeline: The setting changes at 0.5 s, of As set up, first repeat (as-set)'s run.") && same(said.marked, [["0.5", "The setting changes: in As set up, first repeat, a change the package names: At 0.5 s the drive's setting goes from 8 to -4 pN nm"]]) && said.chart.startsWith("The drive's setting · -4 to 8 pN nm") };
    };
    check("comparisons: what was changed stands on the card in the package's words, with the parameter's two values and its unit; its event is marked on the timeline, and its track is charted first", (await changeRead()).ok, JSON.stringify((await changeRead()).said));
    await caught("the change's event read with its mark on the timeline taken off", async () => (await changeRead()).ok, `${ROOT_}.querySelector("cells-timeline .tl-stop.is-marked").classList.remove("is-marked")`, `${ROOT_}.querySelector('cells-timeline .tl-stop[data-time="0.5"]').classList.add("is-marked")`);
    // No cause and no verdict: the card's words of the comparison, outside the package's own (quoted), say neither.
    const claims = async () => {
      const said = (await cardText(".sp-compare")).join(" ").replace(/“[^”]*”/g, "");
      return !/\b(because|due to|leads? to|led to|results? in|caus(es|ed|ing)|effect of|explains?)\b/i.test(said) && !/\b(passed|better|worse|wins?|correct|verdict|confirms?|proves?|succeeded)\b/i.test(said);
    };
    check("comparisons: the card's own words of the comparison claim no cause and give no verdict", await claims(), (await cardText(".sp-compare")).join(" ").slice(0, 300));
    await caught("a sentence of the view's own that the change caused what followed", claims, `${ROOT_}.querySelector(".sp-compare-claims").append(" The change caused the speed to fall.")`, `${ROOT_}.querySelector(".sp-compare-claims").textContent = "What was changed is the package's statement: the view repeats it, and concludes nothing from it."`);
    // 3. Repeats: one in space at a time, the other a press away; on the card's chart every repeat a line in its case's tone.
    await evaluate(`${LENS}.setPlot("speed")`);
    await atRest();
    // The chart's lines come when the plotted track is read, which on a busy machine can be after the scene is at rest.
    await until(`${ROOT_}.querySelectorAll(".sp-chart:not(.sp-difference):not(.sp-sweep) path.sp-line").length > 0`, 20000);
    const repeatsRead = async (inSpace) => {
      const found = await evaluate(`({ arms: ${LENS}.arms.map((arm) => arm.run.id), pressed: [...${ROOT_}.querySelectorAll(".sp-repeat")].map((button) => [button.textContent, button.getAttribute("aria-pressed")]), lines: [...${ROOT_}.querySelectorAll(".sp-chart:not(.sp-difference):not(.sp-sweep) path.sp-line")].map((line) => line.getAttribute("class")) })`);
      return { found, ok: same(found.arms, ["setting-held", inSpace]) && same(found.pressed, [["Repeat 0", String(inSpace === "as-set-0")], ["Repeat 1", String(inSpace === "as-set-1")]]) && same(found.lines.map((cls) => cls.replace("sp-line ", "")).sort(), ["sp-arm-0", "sp-arm-1", "sp-arm-1 sp-repeat-line"]) };
    };
    const firstRepeat = await repeatsRead("as-set-0");
    await press('.sp-repeat[aria-pressed="false"]');
    await until(`${LENS}.built && ${LENS}.arms[1]?.run.id === "as-set-1"`, 20000);
    await atRest();
    check("comparisons: a case's repeats: one in space at a time, the other a press away, and every repeat a line in its case's tone on the card's chart, the one in space the wider", firstRepeat.ok && (await repeatsRead("as-set-1")).ok, JSON.stringify({ first: firstRepeat.found, then: (await repeatsRead("as-set-1")).found }));
    await caught("the card's chart with a repeat's line taken away", async () => (await repeatsRead("as-set-1")).ok, `${ROOT_}.querySelector(".sp-chart path.sp-repeat-line").setAttribute("class", "sp-line-gone")`, `${ROOT_}.querySelector(".sp-chart path.sp-line-gone").setAttribute("class", "sp-line sp-arm-1 sp-repeat-line")`);
    await picture("spatial-compare-repeats");
    // 4. The difference, worked out by the viewer and said so: as-set less setting-held, every quarter second: 0, 0, -48, -48, -48.
    const differenceRead = async () => {
      const found = await evaluate(`(() => { const figure = ${ROOT_}.querySelector(".sp-difference"); return figure ? { caption: figure.querySelector("figcaption").textContent, said: figure.querySelector(".sp-difference-said").textContent, filled: (figure.querySelector("path.ch-difference:not(.ch-blended)")?.getAttribute("d").match(/M/g) ?? []).length, rings: figure.querySelectorAll("path.ch-blended").length } : null; })()`);
      return { found, ok: Boolean(found) && found.caption === "Worked out by the viewer: As set up, second repeat less The setting never changed, Angular speed · -48 to 0 rad/s" && found.filled === 5 && found.rings === 0 && found.said.startsWith("5 points: 5 where both runs saved a sample at one time (a filled mark), 0 where only one did") && found.said.includes("it is the viewer's") };
    };
    await until(`Boolean(${ROOT_}.querySelector(".sp-difference path.ch-difference"))`, 20000);
    check("comparisons: the difference of the charted track between the arms is drawn under the card's chart as the viewer's own working out, a mark at each time both runs saved a sample, nothing joined", (await differenceRead()).ok, JSON.stringify((await differenceRead()).found));
    await caught("the difference with the words that the viewer worked it out taken away, as if it were recorded", async () => (await differenceRead()).ok, `${ROOT_}.querySelector(".sp-difference figcaption").textContent = "As set up, second repeat less The setting never changed, Angular speed · -48 to 0 rad/s"`, `${ROOT_}.querySelector(".sp-difference figcaption").textContent = "Worked out by the viewer: As set up, second repeat less The setting never changed, Angular speed · -48 to 0 rad/s"`);
    // 6. In one space, where the comparison says same_world: both arms about one origin, each in its tone, named in the legend.
    await press('.sp-space[aria-pressed="false"]');
    await until(`${LENS}.built && ${LENS}.comparing.overlaid`, 20000);
    await atRest();
    const oneSpaceRead = async () => {
      const found = await evaluate(`({ offsets: ${LENS}.arms.map((arm) => arm.scene.group.position.x), tones: ${LENS}.arms.map((arm) => "#" + arm.scene.colours.simulated.getHexString()), legend: [...${ROOT_}.querySelectorAll("cells-legend .legend-label")].map((item) => item.textContent.trim()).filter(Boolean), address: new URL(location.href).searchParams.get("space"), why: ${ROOT_}.querySelector(".sp-compare-space-why")?.textContent || "" })`);
      return { found, ok: same(found.offsets, [0, 0]) && found.tones[0] !== found.tones[1] && found.tones[1] === "#c5771f" && found.legend.some((text) => text.includes("The setting never changed: its tone")) && found.legend.some((text) => text.includes("As set up, second repeat: its tone")) && found.address === "one" && found.why.startsWith("The package says that these runs share their coordinates (same_world): both are drawn about one origin, each in its own tone.") };
    };
    check("comparisons: in one space where the package says the runs share their coordinates: both arms about one origin, each in a tone of its own that the legend names, and the address carries it", (await oneSpaceRead()).ok, JSON.stringify((await oneSpaceRead()).found));
    await picture("spatial-compare-one-space");
    // A press picks from either: the second arm's mark, at its own place, is the second run's part.
    await evaluate(`${LENS}.seek(0.25)`);
    await atRest();
    const pickAt = await evaluate(`(() => { const lens = ${LENS}, stage = ${VIEWER}.stage, arm = lens.arms[1], at = arm.scene.placeOf("shaft-shape"); if (!at) return null; const world = at.clone().applyMatrix4(arm.scene.group.matrixWorld).project(stage.camera), box = stage.canvas.getBoundingClientRect(); return { x: box.left + ((world.x + 1) / 2) * box.width, y: box.top + ((1 - world.y) / 2) * box.height }; })()`);
    if (pickAt) for (const [type, extra] of [["mouseMoved", { button: "none", buttons: 0 }], ["mousePressed", {}], ["mouseReleased", { buttons: 0 }]]) await page("Input.dispatchMouseEvent", { type, x: pickAt.x, y: pickAt.y, button: "left", buttons: 1, clickCount: 1, ...extra });
    await atRest();
    const pickedInOne = await evaluate(`${VIEWER}.state.selected`);
    check("comparisons: in one space a press picks from either run: the shaft pressed is one run's own part", /^spatial:(as-set-1|setting-held):shaft-0$/.test(pickedInOne ?? ""), String(pickedInOne));
    await evaluate(`${VIEWER}.select(null)`);
    // Two models, which do not say they share coordinates: side by side, and the card says why.
    await chooseOn("Comparison", "two-models");
    await until(`${LENS}.built && ${LENS}.arms.map((arm) => arm.run.id).join() === "as-set-0,with-inertia"`, 20000);
    await atRest();
    const apartRead = async () => {
      const found = await evaluate(`({ offsets: ${LENS}.arms.map((arm) => arm.scene.group.position.x), why: ${ROOT_}.querySelector(".sp-compare-space-why")?.textContent || "" })`);
      return { found, ok: found.offsets[0] !== found.offsets[1] && found.why === "The package does not say that these runs share their coordinates: they are drawn side by side." };
    };
    check("comparisons: two runs whose package does not say they share their coordinates are drawn side by side, and the card says so", (await apartRead()).ok, JSON.stringify((await apartRead()).found));
    await caught("two runs drawn in one space where the package does not say they share their coordinates", async () => (await apartRead()).ok, `(() => { const lens = ${LENS}; lens.comparing.overlayable = () => ({ ok: true, factor: 1, units: ["nm", "nm"] }); lens.comparing.space = "one"; lens.build(lens.arms.map((arm) => arm.surveyed)); })()`, `(() => { const lens = ${LENS}; delete lens.comparing.overlayable; lens.comparing.space = "side"; lens.build(lens.arms.map((arm) => arm.surveyed)); })()`);
    // 7. Two models: each run's model in its own view's words, what they were given alike, and the pairs deciding what is charted against what.
    await evaluate(`${LENS}.setPlot("speed")`);
    await atRest();
    const modelsRead = async () => {
      const found = await evaluate(`({ lines: [...${ROOT_}.querySelectorAll(".sp-model, .sp-model-same, .sp-model-pairs")].map((line) => line.textContent), lines2: [...${ROOT_}.querySelectorAll(".sp-chart:not(.sp-difference):not(.sp-sweep) path.sp-line")].length, caption: ${ROOT_}.querySelector(".sp-chart:not(.sp-sweep):not(.sp-difference) figcaption")?.textContent || "", diff: ${ROOT_}.querySelector(".sp-difference figcaption")?.textContent || "" })`);
      return { found, ok: found.lines.length === 4 && found.lines[0].startsWith("As set up, first repeat: its own view says of its model “Invented numbers: no model was solved.") && found.lines[2] === "What they were given alike, in the package's words: “The same drag and the same schedule of the drive's setting.”" && found.lines[3].startsWith("Charted against each other, as the package pairs them: speed with spin.") && found.lines2 === 3 && found.caption === "Angular speed · -16 to 32 rad/s" && found.diff.startsWith("Worked out by the viewer: Another model: with inertia less As set up, first repeat, Angular speed") };
    };
    await until(`Boolean(${ROOT_}.querySelector(".sp-difference path.ch-difference"))`, 20000);
    check("comparisons: two models, each named from its own view, with what they were given alike; the pairs chart spin against speed, each run's own, and the difference is of those", (await modelsRead()).ok, JSON.stringify((await modelsRead()).found));
    await caught("two models charted with the package's pairs taken away", async () => (await modelsRead()).ok, `(() => { const lens = ${LENS}, shown = lens.comparing.shown(); shown.kept = shown.comparison.pairs; shown.comparison.pairs = { tracks: [] }; lens.onChrome(); })()`, `(() => { const lens = ${LENS}, shown = lens.comparing.shown(); shown.comparison.pairs = shown.kept; lens.onChrome(); })()`);
    // 5. A sweep's chart: the speed against the drag at the playhead, a mark for each run, the refused point at its place.
    await chooseOn("Comparison", "across-drag");
    await until(`${LENS}.built && ${LENS}.arms.map((arm) => arm.run.id).join() === "as-set-0,drag-doubled"`, 20000);
    await evaluate(`${LENS}.seek(0.75)`);
    await atRest();
    await until(`[...${ROOT_}.querySelectorAll(".sp-sweep circle.sp-sweep-mark")].every((mark) => mark.dataset.value)`, 20000);
    const sweepRead = async () => {
      const found = await evaluate(`({ values: [...${ROOT_}.querySelectorAll(".sp-sweep circle.sp-sweep-mark")].map((mark) => [mark.querySelector("title").textContent, mark.dataset.value, Number(mark.getAttribute("cx"))]), refused: [...${ROOT_}.querySelectorAll(".sp-sweep path.sp-sweep-refused")].map((mark) => mark.querySelector("title").textContent), notes: [...${ROOT_}.querySelectorAll(".sp-sweep .sp-chart-said")].map((note) => note.textContent).join(" "), head: ${ROOT_}.querySelector(".sp-sweep figcaption")?.textContent || "" })`);
      const [a, b, c] = found.values;
      return { found, ok: found.values.length === 3 && same([a[1], b[1], c[1]], ["-16", "-16", "-8"]) && a[2] === b[2] && c[2] > a[2] && same(found.refused, ["drag-quadrupled: refused before it ran (An invented check refused this pick: four times the drag is past the range it allows)"]) && found.notes.includes("drag-quadrupled, at 1: a pick a check refused before it ran (An invented check refused this pick: four times the drag is past the range it allows). It keeps its place, as a cross, and nothing of it is a value.") && found.head === "Angular speed (rad/s) against Drag on the part (pN nm s), at the playhead" };
    };
    check("comparisons: a sweep's chart: each run's own speed at the playhead against its drag, two repeats at one place, and the refused point at its own place as a cross, with its reason", (await sweepRead()).ok, JSON.stringify((await sweepRead()).found));
    await caught("the sweep's marks read at another time of the playhead", async () => (await sweepRead()).ok, `${LENS}.seek(0.25)`, `${LENS}.seek(0.75)`);
    await picture("spatial-compare-sweep");
    // 8. Neither arm of the opening is a run: the visitor is told so and chooses among the runs; each refused pick keeps
    // its place in the card's words with its reason, and is no run to choose.
    await openCompared(`${COMPARED}-neither`);
    const neitherRead = async () => {
      const found = await evaluate(`({ arms: ${LENS}.arms.length, built: ${LENS}.built, idle: ${ROOT_}.querySelector(".sp-idle")?.textContent || "", options: [...${ROOT_}.querySelectorAll('select[aria-label="Run"] option')].map((option) => [option.value, option.disabled]), refused: [...${ROOT_}.querySelectorAll(".sp-refused:not(.sp-idle)")].map((line) => line.textContent.split(" (")[0]) })`);
      return { found, ok: found.arms === 0 && !found.built && found.idle.startsWith("Neither arm of “Two models, both refused” is a run (drag-quadrupled, a pick a check refused before it ran") && found.idle.endsWith("so no run is open: choose the runs to show.") && same(found.options, [["", true], ["as-set-0", false], ["as-set-1", false], ["drag-doubled", false], ["setting-held", false], ["with-inertia", false]]) && same(found.refused, ["drag-quadrupled: a check refused this pick before it ran", "with-friction: a check refused this pick before it ran"]) };
    };
    check("comparisons: where neither arm of the opening is a run, no run is open, the card says why, every run stands in the list to choose from, and each refused pick in the card's words with its reason", (await neitherRead()).ok, JSON.stringify((await neitherRead()).found));
    await evaluate(`${LENS}.arms.push({ run: { id: "drag-quadrupled" }, k: 0 })`);
    const withFault = (await neitherRead()).ok;
    await evaluate(`${LENS}.arms.length = 0`);
    check("a planted fault is caught: a refused pick shown in an arm as an empty run", !withFault && (await neitherRead()).ok, JSON.stringify({ failedWithTheFault: !withFault }));
    await picture("spatial-compare-neither");
    await chooseOn("Run", "with-inertia");
    await until(`${LENS}.built`, 20000);
    await atRest();
    check("comparisons: a run chosen there is drawn", same(await armsShown(), ["with-inertia"]) && (await evaluate(`${LENS}.arms[0].scene.forms.size > 0`)), JSON.stringify(await armsShown()));
    // The first comparison of a kind the table has not: no run is open, and the reader's problem is said.
    await openCompared(`${COMPARED}-unread`);
    const unreadRead = async () => {
      const found = await evaluate(`({ arms: ${LENS}.arms.length, idle: ${ROOT_}.querySelector(".sp-idle")?.textContent || "", problems: [...${ROOT_}.querySelectorAll(".sp-problems code")].map((code) => code.textContent) })`);
      return { found, ok: found.arms === 0 && found.idle === "The package's first comparison cannot be read as one (the reader's problems below say why), so it opens on no run: choose the runs to show." && same(found.problems, ["comparison.field"]) };
    };
    check("comparisons: a package whose first comparison cannot be read opens on no run and says why, with the reader's problem, never on two runs as if it stated none", (await unreadRead()).ok, JSON.stringify((await unreadRead()).found));
    // The page of a package of an earlier revision of the contract: it says so, and nothing of it is read on.
    const earlierRead = async () => {
      const found = await evaluate(`({ failed: ${ROOT_}.querySelector(".sp-failed")?.textContent || "", arms: ${LENS}.arms.length })`);
      return { found, ok: found.arms === 0 && found.failed === "This is a package of an earlier revision of the spatial replay (cells.experiment_package@2, of revision 1.6 or 1.7), which this viewer no longer reads." };
    };
    await openCompared(EARLIER);
    const earlierOk = (await earlierRead()).ok, earlierFound = (await earlierRead()).found;
    await openCompared("driven-shaft");
    check("comparisons: the page of a package of an earlier revision says that it is of one, which this viewer no longer reads; the same reading of a package of this revision fails (the planted fault)", earlierOk && !(await earlierRead()).ok, JSON.stringify(earlierFound));
    await openCompared(EARLIER);
    await picture("spatial-earlier-revision");
    // On a phone's window, in the dark theme: the card's comparison, its change, and in one space the legend's keys.
    await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
    await page("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    await openCompared(`${COMPARED}&time=0.75&space=one`);
    await press(".view-toggle");
    await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    await atRest();
    const narrowCompare = await evaluate(`(() => { const root = ${ROOT_}, seen = (selector) => { const found = root.querySelector(selector); if (!found) return false; const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight; }; return { choice: seen('select[aria-label="Comparison"]'), change: seen(".sp-change-says"), space: seen(".sp-space-choice"), overlaid: ${LENS}.comparing.overlaid, dark: matchMedia("(prefers-color-scheme: dark)").matches, wide: document.documentElement.scrollWidth <= innerWidth }; })()`);
    await picture("spatial-compare-narrow-dark");
    await press(".legend-toggle");
    await until(`${ROOT_}.querySelector("cells-legend").classList.contains("is-open")`, 10000);
    const narrowKeys = await evaluate(`[...${ROOT_}.querySelectorAll("cells-legend .legend-label")].map((item) => item.textContent.trim()).filter((text) => text.endsWith("its tone"))`);
    await picture("spatial-compare-legend-narrow-dark");
    check("comparisons: on a phone's window in the dark theme, the card's comparison, its change and the choice of space are each in the window, and in one space the legend names each run's tone", narrowCompare.choice && narrowCompare.change && narrowCompare.space && narrowCompare.overlaid && narrowCompare.dark && narrowCompare.wide && same(narrowKeys, ["The setting never changed: its tone", "As set up, first repeat: its tone"]), JSON.stringify({ narrowCompare, narrowKeys }));
    // And there the difference, the two models' words and the sweep's chart, each whole in the window.
    const narrowWhole = async (selector) => {
      if ((await evaluate(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded")`)) !== "true") {
        await press(".view-toggle");
        await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
      }
      return evaluate(`(() => { const found = ${ROOT_}.querySelector(${JSON.stringify(selector)}); if (!found) return false; const fold = found.closest("details.sp-fold"); if (fold && !fold.open) fold.open = true; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight; })()`);
    };
    await press(".legend-toggle"); // the legend folded again, out of the card's way
    await until(`!${ROOT_}.querySelector("cells-legend").classList.contains("is-open")`, 10000);
    await evaluate(`${LENS}.setPlot("speed")`);
    await until(`Boolean(${ROOT_}.querySelector(".sp-difference path.ch-difference"))`, 20000);
    const narrowDifference = await narrowWhole(".sp-difference");
    await evaluate(`${LENS}.setComparison("two-models")`);
    await until(`${LENS}.built && ${LENS}.arms[1]?.run.id === "with-inertia"`, 20000);
    await atRest();
    const narrowModels = (await narrowWhole(".sp-model-same")) && (await narrowWhole(".sp-model-pairs"));
    await evaluate(`${LENS}.setComparison("across-drag")`);
    await until(`${LENS}.built && ${LENS}.arms[1]?.run.id === "drag-doubled"`, 20000);
    await atRest();
    await until(`[...${ROOT_}.querySelectorAll(".sp-sweep circle.sp-sweep-mark")].every((mark) => mark.dataset.value)`, 20000);
    const narrowSweep = await narrowWhole(".sp-sweep svg");
    await picture("spatial-compare-sweep-narrow-dark");
    check("comparisons: on a phone's window in the dark theme, the difference, the two models' words and the sweep's chart each stand whole in the window", narrowDifference && narrowModels && narrowSweep, JSON.stringify({ narrowDifference, narrowModels, narrowSweep }));
    await page("Emulation.setEmulatedMedia", { features: [] });
    await openCompared(`${COMPARED}-neither`);
    await press(".view-toggle");
    await until(`${ROOT_}.querySelector(".view-toggle")?.getAttribute("aria-expanded") === "true"`, 10000);
    const narrowNeither = await evaluate(`(() => { const found = ${ROOT_}.querySelector(".sp-idle"); if (!found) return false; found.scrollIntoView({ block: "nearest" }); const box = found.getBoundingClientRect(); return box.left >= 0 && box.right <= innerWidth && box.top >= 0 && box.bottom <= innerHeight; })()`);
    check("comparisons: on a phone's window, where neither arm is a run, the card's words of why stand in the window", narrowNeither);
    await page("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  }

  // ---- a field given by a rule (revision 2.0, step 3): its rows, in their own module, on this page.
  await page("Emulation.setEmulatedMedia", { features: [] });
  if (section("fields")) await fieldRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT });

  // ---- a population (revision 2.0, step 5): its rows, in their own module, on this page.
  if (section("populations")) await populationRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT });

  // ---- a large sheet and a recorded summary (revision 2.0, step 5): their rows, in their own module, on this page.
  if (section("sheets")) await sheetRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT });

  // ---- a field given on a grid (revision 2.0, step 6): its rows, in their own module, on this page.
  if (section("grids")) await gridRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT });

  // ---- how a part is modelled (MODELLED_PARTS.md, the view's side): its rows, in their own module, on this page.
  if (section("modelled")) await modelledRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, ROTOR, MEDIUM: MEDIUM_PACKAGE, COMPARED });

  // ---- each body drawn by the model its package names; a population turned by its poses (section 17): their rows.
  if (sizesOf("bodies").length) await bodiesRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT }, { medium: MEDIUM_PACKAGE, many: MANY }, { sizes: sizesOf("bodies") });

  // ---- reads that never hold the bodies (VIEWER_AND_PACKAGER.md, section 18.9): bodies in a medium by their models with
  // the medium's level shown and its rows made slow, at 32 bodies and at 256 where a package of them is served.
  if (sizesOf("reads").length) await readsRows({ page, evaluate, check, until, atRest, picture, base, VIEWER }, { medium: MEDIUM_PACKAGE, many: MANY, sizes: sizesOf("reads") });

  // ---- an exchange's marks, every body's trail, a body's card among many, 32 bodies played (revision 2.0, section 16):
  // their rows, in their own module, on this page.
  if (section("exchanges")) await exchangeRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM: MEDIUM_PACKAGE });

  // ---- a package's hints (revision 2.0, step 7; PRESENTATION.md and VIEWER_AND_PACKAGER.md, section 18): their rows, in
  // their own module, on this page; and the whole picture opening by itself, as far as the hints reach.
  if (sizesOf("hints").length) await hintsRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, MEDIUM: MEDIUM_PACKAGE, COMPARED, TAXON: "medium-taxon", DROPPED: "medium-dropped", UNREAD: "medium-unread", RULE: "rule-drawn", PAIR: "exchange-pair", LEVELS: "level-pair", MANY, sizes: sizesOf("hints"), only: section("hints") ? undefined : ["whole"] });
  // ---- a camera preset's picture drawn into the room the page's cards leave (VIEWER_AND_PACKAGER.md, section 18.28): its
  // rows, in their own module, on this page.
  if (section("hints")) await drawnRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, TANK: TANK_FRONT, MEDIUM: MEDIUM_PACKAGE, COMPARED });

  // ---- a fetch that did not arrive (VIEWER_AND_PACKAGER.md, section 18.10): its rows, in their own module, on this page,
  // the browser's own requests dropped through the protocol's Fetch domain (heard through `hear`).
  if (section("fetches")) await fetchRows({ page, evaluate, check, until, settled, atRest, picture, base, VIEWER, WIDTH, HEIGHT, hear: (listener) => (heard.add(listener), () => heard.delete(listener)) });

  // ---- the whole picture's speed (VIEWER_AND_PACKAGER.md, section 18.23): what a playing frame asks of the page and of the
  // reader, counted, and the first picture waiting for nothing but the bodies (each other file held in turn).
  if (sizesOf("speed").length) await speedRows({ page, evaluate, check, until, atRest, VIEWER, base, TAXON: "medium-taxon", MANY, sizes: sizesOf("speed"), hear: (listener) => (heard.add(listener), () => heard.delete(listener)) });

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
