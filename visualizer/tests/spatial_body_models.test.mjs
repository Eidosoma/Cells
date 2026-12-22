// Bodies drawn by the models their package names, and a population turned by its poses, without a browser
// (docs/spatial_replay_v2/BODY_MODELS.md; VIEWER_AND_PACKAGER.md, section 17): the binding read from each `body_models`
// entry and never guessed where one is given, every body of a run drawn by one drawing of each kind of part, a press
// answered with the entity a port binds or with the picture's own, and a population's shape placed by a pose track;
// a package opened by its model where it names an organism this viewer holds, each body at its own level of detail,
// every display a place takes with its never-draws, a member placed by its pose track alone, the machine at a turning
// part's foot with its never-draws and its counts, every body and turning part placed from one read of every frame (bit
// for bit the reader's `frame()`, its faults planted, what a frame asks of the reader counted), what a fast part
// sweeps begun where its thread begins, above the machine, and a body a few pixels on the screen or wholly off it placed
// whole and drawn as itself with no angle of its parts read and nothing swept (its fault planted, counted at 32 and 256
// bodies, far, near and chosen: about 1.1 s at 32 bodies, the polish round of 10 December 2026, and 10 s more where 256
// bodies are given, five plays of 30 frames each with every frame held to the reader's own; its reason: the rule that
// spares the far bodies' parts is reached by no other test).
//
// What the picture must be is worked out here from each fixture's own rule (tools/make_replay_fixtures.py,
// bodies-in-medium and moving-rod), each variant's (tools/lib/spatial_body_packages.mjs) and the machine's own file
// (data/machines/): never from the view's own answer. The packages are written and packed here, under out/. No engine is
// run and no browser is started. About 13 to 15 seconds (12.9 s by the test runner's own report, 10 December 2026, the
// frames' round, beside other jobs; 15.1 s before it; 8.7 s before the machine's test, which takes about 2 to 4 s of it;
// the read of every frame about 0.5 s, and about 2 s more where 256 bodies are given): it packs three fixtures and ten
// variants of them (the packager's validators each time), builds the whole cell for 32 bodies about a dozen times and
// for 32 and 256 bodies once each, opens eleven lenses and plays 32 bodies with five turning parts each for 30 frames in
// four; it compiles and runs no world. Its reason: the binding read from the entries, the opening, the many bodies'
// drawing and its levels, the displays, a press on the picture's own, a population turned by its poses, the machine at a
// foot (read once from its file, turned by the recorded angle alone, pressed and outlined, and never drawn without a
// taxon or a file that holds), every frame placed from one read of them all and what a fast part sweeps at a foot are
// reached by no other test.
//
//   node --test tests/spatial_body_models.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as T from "three";
import { bindByConvention, bindRun, placeOf } from "../src/bodies/binding.js";
import { bodyChoice, modelOfKind } from "../src/bodies/registry.js";
import { HAIR_LIFT, RodBacterium, WHOLE_SLOTS } from "../src/bodies/rod_bacterium.js";
import { MOST_BEADS } from "../src/bodies/body_model.js";
import { SpatialLens } from "../src/lenses/spatial.js";
import { BodyScene, GUESSED, parseOwnId } from "../src/lenses/spatial_body.js";
import { StoodFor, undrawnCrowd } from "../src/lenses/spatial_kinds.js";
import { ArmScene } from "../src/lenses/spatial_scene.js";
import { Outline } from "../src/lenses/spatial_outline.js";
import { STRIDE } from "../src/lenses/spatial_population.js";
import { entityId } from "../src/lenses/spatial_ids.js";
import { aliveIn, openPackage } from "../src/spatial/package.js";
import { readPlaces } from "../src/spatial/places.js";
import { sourceOf } from "../src/lenses/spatial_path.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { BODY_FIXTURES, posedTurn, writeBodyPackages } from "../tools/lib/spatial_body_packages.mjs";
import { FootMachine } from "../src/bodies/foot_machine.js";
import { MOTOR_LEVEL, byRod } from "../src/bodies/rod_bacterium.js";
import { ownPartId } from "../src/lenses/spatial_body.js";
import { spans } from "../src/lenses/machine_parts.js";
import { CLOUD_ORDER, ENVELOPE_ORDER, OVER_CLOUD, cloudOrder, stopsCloud } from "../src/lenses/spatial_cloud.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-body-models-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...BODY_FIXTURES).status, 0);
for (const name of BODY_FIXTURES) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
writeBodyPackages(ROOT, fixtures, path.join(scratch, "work"), packages);
const open = async (name, run) => (await openPackage(folderResolver(path.join(packages, name)))).openRun(run);
const SCENE = JSON.parse(readFileSync(path.join(ROOT, "data", "architecture", "architecture.scene.json"), "utf8"));
const ID = "rod-bacterium.ecoli", CHOICE = bodyChoice(ID, SCENE.species);
const COLOURS = { simulated: new T.Color("#246"), context: new T.Color("#888"), mark: new T.Color("#c48") };
const near = (found, wanted, bound = 1e-9) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify([...found])} is not ${JSON.stringify(wanted)}`);
async function built(lens) {
  await lens.ready;
  for (let n = 0; n < 1500 && !lens.built && !lens.failed; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  assert.ok(lens.built, lens.failed?.words ?? "the lens did not build");
  return lens;
}

// The moving rod's mounts, from the fixture's words (part 0 at the rear end along -x; the others on its side, each
// axis leaning an eighth turn back from the way out): its place, and the turn of +z onto its axis. bodies-in-medium's
// bodies stand on the same mounts.
const S = Math.SQRT1_2;
function mountOf(k) {
  if (k === 0) return { position: [-1250, 0, 0], orientation: [0, -S, 0, S] };
  const [along, around] = [[-500, 0], [-250, (2 * Math.PI) / 3], [250, (4 * Math.PI) / 3], [500, Math.PI]][k - 1];
  const normal = [0, Math.cos(around), Math.sin(around)], axis = new T.Vector3(-Math.sin(Math.PI / 4), normal[1] * Math.cos(Math.PI / 4), normal[2] * Math.cos(Math.PI / 4));
  return { position: [along, 500 * normal[1], 500 * normal[2]], orientation: new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 0, 1), axis).toArray() };
}
// bodies-in-medium, by hand: body b in row b mod 8 and layer floor(b / 8), from x = -12,000 nm at 6,000 nm/s, y =
// (row - 3.5) 2,000 and z = (layer - 1.5) 2,000, rolling about its own x by pi t.
const bodyAt = (b, t) => ({ position: [-12000 + 6000 * t, ((b % 8) - 3.5) * 2000, (Math.floor(b / 8) - 1.5) * 2000], turn: new T.Quaternion().setFromAxisAngle(new T.Vector3(1, 0, 0), Math.PI * t) });

/** Whether bindings read the rod-contrary variant's entry as written: what the convention would each time have guessed otherwise. */
const readsEntry = (bound, run) => {
  const body = bound.bodies?.[0];
  return Boolean(body) && body.declared && !body.guessed && body.body.capsule?.representation_id === "rod-envelope" && body.body.standsFor === "outer_surface" && body.turning.length === 4 && body.turning.every((part) => part.leaves === -1 && part.state === "part-state") && placeOf(body, run.tracks.get("rod-path")) === null && placeOf(body, run.tracks.get("rod-level")) === "body";
};

test("the binding reads each body_models entry, where a run lists any, in place of every guess of the convention; the convention binds only a run that lists none, and says so", async () => {
  const run = await open("rod-contrary", "rates-1");
  const bound = bindRun(run), by = bindByConvention(run);
  assert.ok(readsEntry(bound, run), JSON.stringify(bound.bodies?.[0], (key, value) => (value instanceof Map ? [...value] : value)));
  // What the convention would have guessed, each a field the entry answers otherwise.
  assert.deepEqual([by.guessed, by.body.capsule.representation_id, by.turning.length, by.turning[0].state, by.turning[0].leaves, placeOf(by, run.tracks.get("rod-path"))], [true, "rod-shape", 5, "part-mode", null, "body"]);
  // A planted fault: the entries dropped, as a binding that went back to guessing would drop them. The reading fails.
  const guessing = bindRun(Object.assign(Object.create(Object.getPrototypeOf(run)), run, { bodyModels: () => [] }));
  assert.ok(!readsEntry(guessing, run), "a binding that guesses where an entry is given is caught");
  // Drawn: each of the four bound threads leaves along -axis; the cell membrane lies inside the declared envelope by
  // the envelope the species' file measures (the outer membrane's middle, 27.345 nm out); no size bound is asked of a
  // run that names no organism but this viewer's own, and the rod fits.
  assert.equal(RodBacterium.misfit(bound.bodies[0], CHOICE.params), null);
  const model = new RodBacterium({ params: CHOICE.params, bindings: bound.bodies });
  model.out.forEach((out) => near(out.toArray(), [0, 0, -1], 1e-12));
  near([model.forms[0].shape.inside_um * 1000, model.forms[0].shape.across_um * 1000, model.forms[0].shape.length_um * 1000], [27.345, 1060 - 2 * 27.345, 2560 - 2 * 27.345], 1e-6);
  assert.match(model.says().sizes[0][1], /^2,560 nm long and 1,060 nm across: the run's own capsule, its outer surface, as the run's entries say: the cell membrane is drawn 27\.3 nm inside it/);
  model.dispose();
  // A run that lists no entries is bound by the convention, and is marked a guess, which the page then says.
  const plain = bindRun(await open("moving-rod", "rates-1"));
  assert.deepEqual([plain.declared, plain.bodies[0].declared, plain.bodies[0].id], [true, true, "rod-0-model"]);
  const shaft = bindRun(await open("bodies-in-medium", "swimming"));
  assert.deepEqual([shaft.bodies.length, shaft.bodies.every((one) => one.declared), shaft.bodies.reduce((n, one) => n + one.turning.length, 0)], [32, true, 160]);
  assert.ok(GUESSED.startsWith("The run names no model of its body: the viewer bound it by its own convention, a guess"));
  // The registry maps the contract's kind to the viewer's model, whose id the address keeps.
  assert.deepEqual([modelOfKind("rod_bacterium"), modelOfKind("no_such_kind"), RodBacterium.id], [RodBacterium, null, "rod-bacterium"]);
});

test("what a viewer holds and a validator does not: a foot not on the declared shape, an organism with no file, a foot the model places; each said in words, and the declared shapes drawn", async () => {
  const lensOf = async (name) => built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, name)), document: null, species: SCENE.species, autoplay: false }));
  // A foot on its mount, 100 nm off the shape its entry names: listed, not offered, with why; the declared shapes drawn.
  const off = await lensOf("rod-off-foot");
  const [offer] = off.bodies.choices();
  assert.deepEqual([offer.id, offer.offered], [ID, false]);
  assert.match(offer.why, /^At the full rates: the mount of its part “part-2” stands 100 nm off the shape its entry names, where the entry says the part stands on its mount/);
  off.setBody(ID);
  assert.deepEqual([off.bodies.id, off.arms[0].scene.body], [null, null]);
  off.dispose();
  // The same mount with its foot the model's to place: the entry fits (the convention would refuse a stated mount off the
  // rod), and the foot stands on the rod's surface, 100 nm from the declared mount.
  const placed = await lensOf("rod-placed");
  placed.setBody(ID);
  const model = placed.arms[0].scene.body.model;
  assert.deepEqual([placed.bodies.id, placed.bodies.refusal, [...model.moved]], [ID, null, [0, 0, 1, 0, 0]]);
  near([model.footMoved(2)], [100], 1e-9);
  assert.match(RodBacterium.misfit(bindByConvention(placed.arms[0].run), CHOICE.params), /stands 100 nm off the rod's surface/);
  assert.match(placed.describe("spatial:rates-1:part-2").sections[0].items.find((item) => item.label === "Where its foot stands").lines[0], /^The run's entry says this part's foot is the model's to place/);
  placed.dispose();
  // An organism named: offered with that organism's file only, and no bound of the viewer's own on its size.
  const named = await lensOf("rod-taxon");
  assert.deepEqual(named.bodies.choices().map((item) => [item.id, item.offered]), [[ID, true]]);
  named.dispose();
  const unheld = await lensOf("rod-taxon-none");
  assert.deepEqual(unheld.bodies.choices(), [{ id: "taxon:562", label: "the organism the run names (taxon 562)", offered: false, why: "this viewer holds no file for the organism of the taxon 562, so the run's own recorded shapes are drawn" }]);
  unheld.dispose();
  // Many bodies, one of them with a foot off its rod: the 31 others are drawn by their models, body 4 by its declared
  // shape, and the card says which and why.
  const mixed = await lensOf("medium-mixed");
  mixed.setBody(ID);
  const scene = mixed.arms[0].scene;
  assert.deepEqual([scene.body.model.bodies, scene.body.binds("body-3"), scene.body.binds("body-4")], [31, false, true]);
  assert.ok(!(scene.kinds[scene.shapeIndex.get("body-3-shape")] instanceof StoodFor) && scene.kinds[scene.shapeIndex.get("body-4-shape")] instanceof StoodFor);
  assert.match(mixed.bodies.refusal, /^One body is drawn with its own recorded shapes, not the model: Body 4: the mount of its part “body-3-part-1” stands 100 nm off the shape its entry names/);
  mixed.dispose();
});

test("32 bodies with five turning parts each, drawn by their models: one drawing for each kind of part, each body and part an instance where its reader puts it; a press by instance", async () => {
  const run = await open("bodies-in-medium", "swimming"), bound = bindRun(run), scale = 0.001, t = 0.25;
  const body = new BodyScene(run, CHOICE, bound.bodies), scene = new ArmScene(run, { scale, colours: COLOURS, body }), model = body.model;
  // Each body's declared capsule stands for nothing drawn: 32 of the run's 32 shapes.
  assert.deepEqual([model.bodies, model.count, scene.modelled.filter(Boolean).length, scene.shapes.length], [32, 160, 32, 32]);
  await run.prepare(t);
  scene.place(t, "at", [0, 0, 0]);
  // One drawing of each kind of part, however many bodies: what a level draws is as many objects for 32 bodies as for one.
  const drawnOf = (of) => {
    let count = 0;
    of.root.traverse((object) => (object.isMesh || object.isLine || object.isPoints) && (count += 1));
    return count;
  };
  const drawn = () => drawnOf(model);
  // (A whole cell is drawn for each of at most WHOLE_SLOTS bodies of a form near the camera, each slot a drawing of its own:
  // here every one of the 32, which share one form; VIEWER_AND_PACKAGER.md, section 19.11.)
  const slots = model.forms[0].slots.length;
  assert.equal(slots, Math.min(WHOLE_SLOTS, 32));
  const one = new RodBacterium({ params: CHOICE.params, bindings: bound.bodies.slice(0, 1) });
  for (const level of [0, 1, 2]) {
    model.setLevel(level);
    one.setLevel(level);
    assert.equal(drawn(), drawnOf(one) + (slots - 1) * one.forms[0].wholeSets[0].length, `at the level ${model.levelId}, 32 bodies are drawn with as many objects as one, and a whole cell for each of ${slots} slots`);
  }
  // (And where the species' file gives a flagellum's forms, three more: the threads in their forms as a line and as a tube,
  // and the room they turn in, VIEWER_AND_PACKAGER.md, section 19.5; and the whole cell's lighter drawings of its finest
  // pieces, section 19.12: six at the whole level (the envelope's three shells each in one pass among them), the
  // ribosomes' eight- and twenty-faced ones between it and the full.)
  const lighter = one.forms[0].wholeSets[0].filter((many) => many.userData.lod === "whole" || many.userData.lod === "between").length;
  // (And a crowd for each kind of small piece and each opaque form at their lightest, every body's in one draw: three,
  // the ribosomes' two subunits and the chromosome. A form that draws nothing, no colour and no depth, is not drawn: the
  // chromatin's, which a press finds it by in the Scope view.)
  const crowds = one.forms[0].crowds?.size ?? 0;
  const colourless = (root) => { let n = 0; root.traverse((object) => object.material && [].concat(object.material).every((material) => material.colorWrite === false && material.depthWrite === false) && !object.userData.pick && (n += 1)); return n; };
  assert.ok(colourless(one.forms[0].template) >= 1 && one.forms[0].wholeSets[0].every((many) => [].concat(many.material).some((material) => material.colorWrite !== false)), "a form that draws nothing is not drawn by a slot");
  assert.ok(lighter === 10 && crowds === 3 && drawn() <= 16 + (model.threadForm ? 3 : 0) + lighter + crowds + (slots - 1) * one.forms[0].wholeSets[0].length, `${drawn()} objects in all, ${lighter} of a cell lighter, ${crowds} crowds`);
  // Its hairs as thin as the species' file gives them, in the glass's pale tone without its darker rim (section 19.12):
  // lit a little from within, no rim of glass seen edge-on. Planted: the glass's rim put back, found.
  {
    const hair = one.forms[0].hairObjects[0].material, pale = (m) => !m.userData.rim && m.emissive.r >= HAIR_LIFT - 1e-9 && m.userData.paleHair === true;
    assert.ok(pale(hair));
    hair.userData.rim = { uRimStrength: { value: 0.2 } };
    assert.equal(pale(hair), false, "planted: the glass's rim, found");
    delete hair.userData.rim;
  }
  one.dispose();
  // What a whole cell costs (VIEWER_AND_PACKAGER.md, section 19.12): at the whole level, a body under 125 pixels long, its
  // pieces finer than a pixel are drawn lighter (the ribosomes four-faced, the chromosome's tube with a quarter of its
  // rings, the messenger threads not drawn), under a tenth of the faces of the full cell, which the near level draws as
  // the Scope view does. Every ribosome stays drawn, each where it was; a ribosome is at most about a pixel there (under two). Planted: the
  // full cell kept at the whole level.
  // (A slot's small pieces at their lightest are drawn by the form's crowds, one draw for every body drawn so: counted
  // with the slot where a crowd draws its row.)
  const crowdsOf = (slot) => [...(model.forms[0].crowds?.values() ?? [])].filter((crowd) => crowd.mesh.visible && [...crowd.rows.array.subarray(0, crowd.n)].includes(slot));
  const facesShown = (slot) => {
    let faces = 0;
    for (const many of model.forms[0].wholeSets[slot]) if (many.visible && many.isMesh) faces += ((many.geometry.index ? many.geometry.index.count : many.geometry.attributes.position.count) / 3) * (many.isInstancedMesh ? many.count : 1);
    for (const crowd of crowdsOf(slot)) faces += crowd.mesh.geometry.index.count / 3;
    return faces;
  };
  const piecesShown = (slot) => model.forms[0].wholeSets[slot].filter((many) => many.visible && many.isInstancedMesh && many.count >= 300).reduce((sum, many) => sum + many.count, 0) + crowdsOf(slot).reduce((sum, crowd) => sum + (crowd.pieces ?? 0), 0);
  model.setLevel(1);
  scene.place(t, "at", [0, 0, 0]);
  const slot0 = model.forms[0].slots.findIndex((b) => b >= 0), atWhole = facesShown(slot0), piecesWhole = piecesShown(slot0);
  model.setLevel(2);
  scene.place(t, "at", [0, 0, 0]);
  const atNear = facesShown(slot0), piecesNear = piecesShown(slot0);
  assert.ok(slot0 >= 0 && atWhole < atNear / 10 && atWhole < 100000 && piecesWhole === piecesNear && piecesNear >= 6000, JSON.stringify({ atWhole, atNear, piecesWhole, piecesNear }));
  // At the whole level the ribosomes of every body drawn whole are two draws for the form (crowdOf), each body a row of
  // them, none drawn by its slot; every piece kept, where it was (its form's corners each a piece's tetrahedron moved by
  // the piece's own matrix). Planted: the crowds' rows not written, so no body's ribosomes drawn at all, found.
  {
    model.setLevel(1);
    scene.place(t, "at", [0, 0, 0]);
    const shownWhole = model.forms[0].slots.filter((b) => b >= 0 && model.bodyShown[b] === 1).length, crowds = [...model.forms[0].crowds.values()];
    const slotDraws = model.forms[0].wholeSets[slot0].filter((many) => many.visible && many.isInstancedMesh && many.count >= 300).length;
    // (And the chromosome's light tube, a third crowd: no slot draws it either.)
    const tubeDraws = model.forms[0].wholeSets[slot0].filter((many) => many.visible && many.userData.lod === "whole" && !many.material.transparent).length;
    assert.deepEqual([crowds.length, crowds.map((crowd) => crowd.n), slotDraws, tubeDraws, piecesShown(slot0)], [3, [shownWhole, shownWhole, shownWhole], 0, 0, piecesNear], "the ribosomes and the chromosome of every body whole in three draws");
    const keep = model.crowdRows;
    for (const crowd of crowds) (crowd.n = 0), (crowd.mesh.visible = false);
    model.crowdRows = () => {};
    scene.place(t, "at", [0, 0, 0]);
    model.placed();
    const planted = piecesShown(slot0);
    model.crowdRows = keep;
    model.placed();
    assert.ok(planted === 0 && piecesShown(slot0) === piecesNear, `planted: the crowds' rows not written, found: ${planted}`);
    model.setLevel(2);
    scene.place(t, "at", [0, 0, 0]);
  }
  const cellLength = model.forms[0].layout.frame.long, ribosome = Math.max(...model.forms[0].wholeSets[slot0].filter((many) => many.userData.lod === "whole" && many.count >= 300).map((many) => { many.geometry.computeBoundingSphere(); return 2 * many.geometry.boundingSphere.radius; }));
  assert.ok(ribosome < 2 * (cellLength / 125), `a ribosome (${ribosome}) is under two pixels at the whole level's largest (a pixel ${cellLength / 125})`);
  // At the near level each part's detail follows its size on the screen (detailOf, section 19.12): a body whose cell is
  // 150 pixels long draws its inside as the whole level does (the ribosomes four-faced, the chromosome light, no messenger
  // threads) and its envelope's three shells from both sides, as near every body does; 500 pixels long, its ribosomes
  // twenty-faced; 1,500, the full cell, as where no screen judged its size and at the motor level whatever its size.
  // Every ribosome drawn at every size. (At the whole level each shell of the envelope is drawn in one pass, the same
  // faces in half the draws.)
  const form0 = model.forms[0], b0 = form0.slots[slot0], perPixel = 1 / (form0.shape.length_um * model.perMicron);
  const lods = () => [...new Set(form0.wholeSets[slot0].filter((many) => many.visible && many.userData.lod).map((many) => many.userData.lod))].sort().join(",");
  const sized = (pixels) => {
    model.bodyPixels[b0] = pixels * perPixel;
    model.detail();
    return { pixels, faces: facesShown(slot0), pieces: piecesShown(slot0), lods: lods() };
  };
  const sizes = [150, 500, 1500].map(sized);
  // (The lightest drawings are the crowds', not the slot's: its own drawings shown are the shells' and the rest, "near".)
  assert.deepEqual(sizes.map((one) => [one.lods, one.pieces]), [["near", piecesNear], ["between,near", piecesNear], ["near", piecesNear]], JSON.stringify(sizes));
  assert.ok(sizes[0].faces === atWhole && sizes[1].faces < atNear / 3 && sizes[2].faces === atNear, JSON.stringify({ atWhole, atNear, sizes }));
  // The whole level's shells: each drawn in one pass, its material's own colours; near, in the Scope view's two.
  {
    model.setLevel(1);
    scene.place(t, "at", [0, 0, 0]);
    const glass = form0.wholeSets[slot0].filter((many) => many.visible && many.material?.transparent && many.material.side === T.DoubleSide);
    const single = glass.filter((many) => many.material.forceSinglePass === true).length;
    model.setLevel(2);
    scene.place(t, "at", [0, 0, 0]);
    const glassNear = form0.wholeSets[slot0].filter((many) => many.visible && many.material?.transparent && many.material.side === T.DoubleSide);
    assert.deepEqual([glass.length, single, glassNear.filter((many) => many.material.forceSinglePass === true).length], [3, 3, 0], "three shells, each in one pass at the whole level, in two near");
    // Planted: the whole level's shells in two passes again, found.
    for (const own of form0.envelope.values()) own.forceSinglePass = false;
    assert.equal(glass.filter((many) => many.material.forceSinglePass === true).length, 0, "planted: two passes, found");
    for (const own of form0.envelope.values()) own.forceSinglePass = true;
  }
  assert.deepEqual([model.tierOf({ from: [0, 100, 200], shown: 0 }, MOTOR_LEVEL, 10), model.tierOf({ from: [0, 100, 200], shown: 2 }, 2, 190), model.tierOf({ from: [0, 100, 200], shown: 1 }, 2, 215)], [2, 2, 1], "the motor level full whatever the size; a drawing kept until the size is clearly another's");
  // A slot's hairs as strong as they are wide on the screen (hairOf, hairStrength): a hair a third of a pixel wide at a
  // third of its strength, a whole one and wider at its own; their width the species' file's. Planted: the strength
  // not following the width (a whole pixel's at every size), found.
  const hair = form0.hairSlots[slot0], hairAt = (across) => (sized(across / hair.across), hair.mesh.material.opacity / hair.from.opacity);
  assert.ok(hair.across > 0 && hair.across < 0.01 && Math.abs(hairAt(1 / 3) - 1 / 3) < 0.01 && hairAt(2) === 1 && Math.abs(hairAt(0.1) - 0.1) < 0.01, JSON.stringify({ across: hair.across }));
  hairAt(2);
  model.hairStrength = () => false;
  assert.ok(hairAt(1 / 3) > 0.9, "planted: the hairs at a whole pixel's strength whatever their width, found");
  delete model.hairStrength;
  // Cells in a cloud (spatial_cloud.js, VIEWER_AND_PACKAGER.md section 20.3): while a cloud is drawn, each body's envelope
  // writes its depth after the body's glass and before the cloud, drawing no colour; what is thin (threads, hairs) is put
  // after the cloud, over it, and put back after; what is opaque stops the cloud, the glass and the thin do not. Planted:
  // the hairs not marked thin, left under the cloud, found.
  {
    const glassOrders = model.root.children.flatMap((group) => { const found = []; group.traverse((o) => o.isMesh && o.material?.transparent && o.renderOrder >= 6 && o.renderOrder <= 8 && found.push(o.renderOrder)); return found; });
    model.cloud(true);
    const envelopes = model.envelopes;
    assert.ok(envelopes.length >= 1 && envelopes.every((proxy) => proxy.renderOrder === ENVELOPE_ORDER && proxy.material.visible && proxy.material.transparent && proxy.material.depthWrite && proxy.material.colorWrite === false), "the envelopes write their depth, drawing no colour");
    assert.ok(Math.max(...glassOrders, 8) < ENVELOPE_ORDER && ENVELOPE_ORDER < CLOUD_ORDER, "after every glass, before the cloud");
    const hairMesh = form0.hairSlots[slot0].mesh, moved = cloudOrder([model.root], true);
    assert.ok(moved > 0 && hairMesh.renderOrder > CLOUD_ORDER && model.lines.renderOrder > CLOUD_ORDER, `the thin after the cloud: ${moved} moved`);
    const crowd = model.forms[0].crowds.values().next().value.mesh, shown = (mesh) => ({ isMesh: true, visible: true, material: mesh.material });
    assert.ok(stopsCloud(shown(crowd)) && !stopsCloud(shown(hairMesh)) && !stopsCloud(envelopes[0]), "the opaque stops the cloud; the hairs and the envelopes (drawn apart) do not");
    cloudOrder([model.root], false);
    model.cloud(false);
    assert.ok(hairMesh.renderOrder < CLOUD_ORDER && envelopes.every((proxy) => !proxy.material.visible && proxy.renderOrder === 0), "put back as they were");
    hairMesh.userData.thin = false;
    cloudOrder([model.root], true);
    assert.ok(hairMesh.renderOrder < CLOUD_ORDER, "planted: the hairs left under the cloud, found");
    cloudOrder([model.root], false);
    hairMesh.userData.thin = true;
    // A thin thing drawn opaque (a trail at full strength) is drawn before everything see-through whatever its order: it
    // is drawn as see-through while a cloud is, and opaque again after.
    const trail = new T.Line(new T.BufferGeometry(), new T.LineBasicMaterial()), group = new T.Group().add(trail);
    cloudOrder([group], true);
    assert.ok(trail.material.transparent && trail.renderOrder === OVER_CLOUD, "an opaque thin thing drawn after the cloud");
    cloudOrder([group], false);
    assert.ok(!trail.material.transparent && trail.renderOrder === 0, "and as it was after");
  }
  // Planted: the full cell at every size and level (a part's lighter drawings never chosen), found at the near level's
  // smallest and at the whole level.
  model.tierOf = (entry) => entry.from.length - 1;
  const plantedNear = sized(150).faces;
  model.setLevel(1);
  scene.place(t, "at", [0, 0, 0]);
  assert.ok(plantedNear === atNear && facesShown(slot0) > 10 * atWhole, "planted: the full cell kept at every size, found");
  delete model.tierOf;
  model.bodyPixels[b0] = 0;
  model.setLevel(0); // far: what a press meets is the envelope and a thread's room
  scene.place(t, "at", [0, 0, 0]);
  // Each body where its recorded pose puts it, and each thread on its mount, turned by its part's recorded angle.
  for (const [b, k] of [[0, 0], [5, 3], [31, 4]]) {
    const { position, turn } = bodyAt(b, t), mount = mountOf(k), p = model.partOf(b, k);
    near(new T.Vector3().setFromMatrixPosition(model.bodyMatrix(b)).toArray(), position.map((value) => value * scale), 1e-9);
    const thread = model.threadMatrix(p), foot = new T.Vector3(...mount.position).applyQuaternion(turn).add(new T.Vector3(...position)).multiplyScalar(scale);
    near(new T.Vector3().setFromMatrixPosition(thread).toArray(), foot.toArray(), 1e-9);
    // Its +y the way out: +axis of its part, (0, 0, 1) in the mount, which the part's own turn leaves where it is.
    const out = new T.Vector3(0, 1, 0).transformDirection(thread), wanted = new T.Vector3(0, 0, 1).applyQuaternion(new T.Quaternion(...mount.orientation)).applyQuaternion(turn);
    near(out.toArray(), wanted.toArray(), 1e-9);
    // Its turn about that axis is the recorded phase, 4 + k turns a second for 0.25 s: its +x, the mount's +x at no
    // turn, turned that far about the mount's +z.
    const side = new T.Vector3(1, 0, 0).transformDirection(thread), phase = 2 * Math.PI * (4 + k) * t;
    const inPicture = new T.Vector3(1, 0, 0).applyAxisAngle(new T.Vector3(0, 0, 1), phase).applyQuaternion(new T.Quaternion(...mount.orientation)).applyQuaternion(turn);
    near(side.toArray(), inPicture.toArray(), 1e-9);
  }
  // A press, by instance: a ray along the bodies' way of moving, at body 9's middle (no other body stands in its row and
  // layer), meets its envelope and chooses body 9; a ray across part 3 of body 20, 3,000 nm out along its thread, meets
  // the room it turns in and chooses that part.
  scene.group.updateMatrixWorld(true);
  const pick = (origin, direction) => {
    for (const hit of new T.Raycaster(origin, direction.normalize()).intersectObject(scene.group, true)) {
      let id = null, shown = true;
      for (let node = hit.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (shown && id) return id;
    }
    return null;
  };
  const middle = new T.Vector3().setFromMatrixPosition(model.bodyMatrix(9));
  assert.equal(pick(middle.clone().add(new T.Vector3(5, 0, 0)), new T.Vector3(-1, 0, 0)), "spatial:swimming:body-9");
  const thread = model.threadMatrix(model.partOf(20, 3)), along = new T.Vector3(0, 3000, 0).applyMatrix4(thread), axis = new T.Vector3(0, 1, 0).transformDirection(thread), across = new T.Vector3().crossVectors(axis, new T.Vector3(1, 0, 0)).normalize();
  assert.equal(pick(along.clone().addScaledVector(across, 3 * 215 * scale), across.clone().negate()), "spatial:swimming:body-20-part-3");
  // Pressed again after the bodies moved 9,000 nm: what a press meets is tested where its instances are now. A ray down
  // the world's -z onto body 31 (the top layer) there passes far from where every body stood at 0.25 s.
  await run.prepare(1.75);
  scene.place(1.75, "at", [0, 0, 0]);
  scene.group.updateMatrixWorld(true);
  const moved = new T.Vector3().setFromMatrixPosition(model.bodyMatrix(31));
  near(moved.toArray(), bodyAt(31, 1.75).position.map((value) => value * scale), 1e-9);
  assert.match(pick(moved.clone().add(new T.Vector3(0, 0, 5)), new T.Vector3(0, 0, -1)) ?? "", /^spatial:swimming:body-31(-part-\d)?$/);
  // Nothing made at a frame: the arrays and the matrices placed into are those the model was made with.
  const held = () => [model.bodyMatrices, model.partMatrices, model.threads.data, model.forms[0].placings.data, model.rooms.instanceMatrix.array, model.tints.array, model.shares.array, model.scratch];
  const before = held(), objects = drawn();
  for (let n = 1; n <= 30; n += 1) {
    await run.prepare(t + n / 240);
    scene.place(t + n / 240, "at", [0, 0, 0]);
  }
  assert.ok(held().every((item, k) => item === before[k]) && drawn() === objects);
  scene.dispose();
  body.dispose();
});

test("a press on a part of the picture that no port binds says that it is the picture's own, and opens no card of the run; 32 bodies played with their models ask the reader for every frame at once, once a frame, and for each part's angle at most twice", async () => {
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "bodies-in-medium")), document: null, species: SCENE.species, autoplay: false }));
  // Opened as every package opens: the run's own shapes; "Drawn as" offers the model the run names.
  assert.deepEqual([lens.bodies.id, lens.bodies.choices().map((item) => [item.id, item.offered])], [null, [[ID, true]]]);
  lens.setBody(ID);
  const scene = lens.arms[0].scene, model = scene.body.model;
  assert.deepEqual([lens.bodies.id, lens.follow, model.bodies], [ID, null, 32], "many bodies: none is kept in the middle for the visitor");
  await lens.arms[0].run.prepare(0.25);
  lens.seek(0.25);
  lens.show(true);
  model.setLevel(1);
  lens.show(true);
  // A hair of body 2, pressed across its middle, along the way round the cell (a line that passes the envelope by): the
  // picture's own, never the body.
  const form = model.forms[0], hairs = form.hairs, n = 17, cell = model.cellMatrix(2);
  const tip = new T.Vector3(hairs[7 * n + 3], hairs[7 * n + 4], hairs[7 * n + 5]).applyMatrix4(cell), base = new T.Vector3(hairs[7 * n], hairs[7 * n + 1], hairs[7 * n + 2]).applyMatrix4(cell);
  scene.group.updateMatrixWorld(true);
  const mid = tip.clone().add(base).multiplyScalar(0.5), long = new T.Vector3(1, 0, 0).transformDirection(cell), round = tip.clone().sub(base).normalize().cross(long).normalize(), world = scene.group.matrixWorld;
  const from = mid.clone().addScaledVector(round, 10 * hairs[7 * n + 6] * new T.Vector3().setFromMatrixScale(cell).x);
  const pressed = () => {
    for (const hit of new T.Raycaster(from.clone().applyMatrix4(world), round.clone().negate().transformDirection(world)).intersectObject(scene.group, true)) {
      let id = null, shown = true;
      for (let node = hit.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (shown && id) return id;
    }
    return null;
  };
  const saysOwn = () => {
    const id = pressed(), named = parseOwnId(id), panel = lens.bodies.pictured(id)?.describe();
    return named?.what === "hairs" && named.entity === "body-2" && !id.startsWith("spatial:") && /^The picture's own: the viewer's model of E\. coli draws \d+ hairs on each cell/.test(panel?.sections[0].items[0].lines[0] ?? "") && panel.facts.some(([label, words]) => label === "Bound by" && /^No port of the run/.test(words));
  };
  assert.ok(saysOwn(), pressed());
  // Planted: the hairs answering with their body's id, a card of the run. The reading fails, and holds again.
  const own = model.own;
  model.own = (what, entity) => entityId(lens.arms[0].run.id, entity);
  assert.ok(!saysOwn(), "a part of the picture that no port binds, opening a card of the run, is caught");
  model.own = own;
  assert.ok(saysOwn());
  // Played: what one drawn frame asks of the reader, counted: what the view asks (`top`), and what the reader asks of
  // itself to answer it (`inner`).
  model.setLevel(0);
  const run = lens.arms[0].run, counted = countCalls(run, ["pose", "frame", "sample", "entitiesAt", "framesAt", "framesAtOnce", "phasesAt", "alive"], [[scene, "frameOf"], [scene.body, "place"]]);
  lens.player.playing = true;
  const seen = [];
  for (let k = 1; k <= 30; k += 1) {
    lens.player.time = 0.25 + k / 60;
    await run.prepare(lens.player.time);
    counted.clear();
    lens.show();
    seen.push(counted.now());
  }
  lens.player.playing = false;
  counted.undo();
  const most = (name) => Math.max(...seen.map((one) => one[name] ?? 0));
  // Every frame of the run read at once, once a frame; while the scene and its model place, no frame, pose or angle asked
  // at all (`scene.`, the reader's own calls among them); each part's angle at most twice in all (the lens's sharpness:
  // the saved sample inside the frame's stretch and its end, spatial.js, sweptTurns); each row the picture shows read once
  // for every entity at once (the parts' state among them), however many bodies. The reader reads each of the 160 phase
  // tracks once for that one read (`inner`). What the lens asks for its own ends, outside the scene, is not this row's.
  // Before the typed read: 32 poses and 32 frames a frame, the same angles (row turned, 10 December 2026: `pose` at most
  // 32, `sample` at most 320, `entitiesAt` at most 8, each counted with the reader's own calls among them).
  // Read in one pass since the view's third speed round (framesAtOnce: each phase track's stream found once, no entitiesAt
  // for each; framesAt and its 160 entitiesAt before), and each body's and part's life by its span (no alive asked).
  assert.ok(most("framesAtOnce") === 1 && most("framesAt") === 0 && most("alive") === 0 && most("scene.frame") === 0 && most("scene.pose") === 0 && most("scene.sample") === 0 && most("sample") + most("inner.sample") <= 2 * 160 && most("entitiesAt") <= 8 && most("inner.entitiesAt") === 0, JSON.stringify(seen.slice(0, 3)));
  lens.dispose();
});

/**
 * Count the calls of a run's reader by name, in place: `now()` gives { name: calls the view made, "inner.name": calls
 * the reader made of itself to answer them, "scene.name": every call, either way, made while the scene or its body model
 * placed (inside the methods `within` lists, [object, name] each) } since `clear()`; `undo()` gives the run and those
 * objects their own calls back.
 */
function countCalls(run, names, within = []) {
  const counts = new Map(), real = new Map(), own = new Set(names.filter((name) => Object.hasOwn(run, name)));
  let depth = 0, inScene = 0;
  const add = (key) => counts.set(key, (counts.get(key) ?? 0) + 1);
  for (const name of names) {
    real.set(name, run[name]);
    run[name] = function (...args) {
      add(depth ? `inner.${name}` : name);
      if (inScene) add(`scene.${name}`);
      depth += 1;
      try {
        return real.get(name).apply(this, args);
      } finally {
        depth -= 1;
      }
    };
  }
  for (const [object, name] of within) {
    const call = object[name];
    object[name] = function (...args) {
      inScene += 1;
      try {
        return call.apply(this, args);
      } finally {
        inScene -= 1;
      }
    };
  }
  const undo = () => {
    real.forEach((call, name) => (own.has(name) ? (run[name] = call) : delete run[name]));
    for (const [object, name] of within) delete object[name];
  };
  return { now: () => Object.fromEntries(counts), clear: () => counts.clear(), undo };
}

// Many bodies placed from one read of every frame (RunView.framesAt; VIEWER_AND_PACKAGER.md, section 18): what the
// scene places is held to the reader's own `frame()`, bit for bit, never to the view's answer. The counts before the
// typed read, by the lane's script of 10 December 2026 (the scene placed alone, over 30 frames): by their models, at 32
// bodies 32 frames, 32 poses and 160 phases asked a frame, 224 lives; at 256, 256, 256, 1,280 and 1,792. As their own
// shapes the scene still asks each body's frame alone (its typed read would read every phase for nothing): 32 and 256.
// At 256 bodies where a package of them is given (CELLS_MEDIUM_256: a packed bodies-in-medium of 256 bodies, the fixture
// tool's --medium-bodies 256), and said to be skipped where none is: packing one takes about 40 s.
test("many bodies placed from one read of every frame: each body and turning part placed bit for bit where the reader's frame() puts it, at several times on both sides (never a frame that differs, each fault planted); what a frame asks of the reader counted at 32 bodies, and at 256 where a package of them is given", async (t) => {
  const scale = 0.001, origin = [0, 0, 0];
  const bits = (a, b) => a.length === b.length && Array.prototype.every.call(a, (value, k) => Object.is(value, b[k]));
  /** Every frame the scene placed at a time, and every body and part the model was given, against the reader's frame(). */
  const placedAsRead = (run, scene, model, time, side) => {
    for (const id of run.frames.keys()) {
      const slot = scene.frameOf(id, time, side), frame = run.frame(id, time, side);
      if (slot.available !== frame.available || (frame.available && !(bits(slot.position, frame.position) && bits(slot.orientation, frame.orientation)))) return false;
    }
    for (let b = 0; b < model.bodies; b += 1) {
      const binding = model.bindings[b], frame = run.frame(binding.body.frame, time, side), shown = run.alive(binding.body.entity, time, side) && frame.available;
      if (model.bodyShown[b] !== (shown ? 1 : 0)) return false;
      if (shown && !(bits(model.bodyAt.subarray(3 * b, 3 * b + 3), frame.position.map((value, n) => (value - origin[n]) * scale)) && bits(model.bodyTurn.subarray(4 * b, 4 * b + 4), frame.orientation))) return false;
    }
    for (let k = 0; k < model.count; k += 1) {
      const part = model.turning[k], frame = run.frame(part.frame, time, side), shown = model.bodyShown[model.partBody[k]] === 1 && run.alive(part.entity, time, side) && frame.available;
      if (model.partShown[k] !== (shown ? 1 : 0)) return false;
      if (shown && !(bits(model.partAt.subarray(3 * k, 3 * k + 3), frame.position.map((value, n) => (value - origin[n]) * scale)) && bits(model.partTurn.subarray(4 * k, 4 * k + 4), frame.orientation))) return false;
    }
    return model.bodies > 0 && model.count > 0;
  };
  const TIMES = [[0, "at"], [0.25, "at"], [0.3, "at"], [0.5, "before"], [0.5, "at"], [1.03125, "at"], [1.75, "before"], [2, "before"], [2, "at"]];
  const run = await open("bodies-in-medium", "swimming"), body = new BodyScene(run, CHOICE, bindRun(run).bodies), scene = new ArmScene(run, { scale, colours: COLOURS, body }), model = body.model;
  assert.ok(scene.typedFrames, "a scene with a body model reads every frame at once");
  const heldEverywhere = async () => {
    for (const [time, side] of TIMES) {
      await run.prepare(time, { side });
      scene.place(time, side, origin);
      if (!placedAsRead(run, scene, model, time, side)) return false;
    }
    return true;
  };
  assert.ok(await heldEverywhere(), "every frame placed as the reader's frame() gives it, bit for bit");
  // Planted: the frames read one saved step (1/16 s) off; and every orientation's sign turned (the same turn, other bits).
  const real = run.framesAtOnce;
  run.framesAtOnce = function (time, side, options) {
    return real.call(this, Math.min(this.end, time + 1 / 16), side, options);
  };
  assert.ok(!(await heldEverywhere()), "planted: a frame read one step off is caught");
  run.framesAtOnce = function (time, side, options) {
    const found = real.call(this, time, side, options);
    for (let n = 0; n < found.orientations.length; n += 1) found.orientations[n] = -found.orientations[n];
    return found;
  };
  assert.ok(!(await heldEverywhere()), "planted: an orientation's sign turned is caught");
  delete run.framesAtOnce;
  assert.ok(await heldEverywhere());
  // Lives that end and begin inside the run, through the body models' own path (SpatialBody.place: each binding's and
  // turning part's place in the spans found once). The bodies here live the whole run, so the spans the scene reads
  // (lifeSpans, read once: scene.spans) and the judge's run.alive are given the same lives: a body dying at 0.5 s, and a
  // turning part of another body born at 1 s where its part has a life of its own. Each is then shown only inside its life.
  // Planted: the scene's death a step late (1/16 s), the judge's not: found at 0.5 s. (The view's third speed round.)
  const lived = run.lifeSpans(), judged = run.alive, dying = lived.index.get(model.bindings[1].body.entity);
  const late = model.turning.findIndex((part, k) => model.partBody[k] !== 1 && lived.index.has(part.entity) && part.entity !== model.bindings[model.partBody[k]].body.entity);
  const livesGiven = (step = 0) => {
    const birth = Float64Array.from(lived.birth), death = Float64Array.from(lived.death);
    death[dying] = 0.5 + step;
    if (late >= 0) birth[lived.index.get(model.turning[late].entity)] = 1;
    return { ...lived, birth, death };
  };
  t.diagnostic(`lives through the models: body 1 dies at 0.5 s; ${late >= 0 ? `turning part ${late} (of body ${model.partBody[late]}) born at 1 s` : "no turning part has a life of its own here"}`);
  const judge = livesGiven();
  run.alive =(id, time, side) => aliveIn(judge, id, time, side) ?? judged.call(run, id, time, side);
  scene.spans = livesGiven();
  assert.ok(await heldEverywhere(), "a body dying and a part born inside the run, each shown only inside its life");
  await run.prepare(0.5, { side: "at" });
  scene.place(0.5, "at", origin);
  assert.equal(model.bodyShown[1], 0, "the body that died at 0.5 s is not shown at 0.5 s");
  scene.spans = livesGiven(1 / 16);
  assert.ok(!(await heldEverywhere()), "planted: a death a step late in the spans the scene reads is caught");
  scene.spans = lived;
  delete run.alive;
  assert.ok(run.alive === judged && (await heldEverywhere()));

  /** What one frame asks of the reader, over 30 frames of play from 0.25 s, the scene placed alone: the most of each count, and whether the view made anything. */
  const framesOf = async (on, scene) => {
    const counted = countCalls(on, ["frame", "framesAt", "framesAtOnce", "phasesAt", "pose", "sample", "entitiesAt", "alive", "posesAt", "lives"]), seen = [];
    await on.prepare(0.25);
    scene.place(0.25, "at", origin);
    const held = () => [scene.frameRead.positions, scene.frameRead.orientations, scene.frameRead.valid, ...scene.frameSlots.values()];
    const before = held();
    for (let k = 1; k <= 30; k += 1) {
      await on.prepare(0.25 + k / 60);
      counted.clear();
      scene.place(0.25 + k / 60, "at", origin);
      seen.push(counted.now());
    }
    counted.undo();
    const after = held(), most = {};
    for (const one of seen) for (const [name, count] of Object.entries(one)) most[name] = Math.max(most[name] ?? 0, count);
    return { most, kept: after.length === before.length && after.every((item, k) => item === before[k]) };
  };
  const countedAt = async (on, n) => {
    const bound = bindRun(on), modelled = new BodyScene(on, CHOICE, bound.bodies), drawn = new ArmScene(on, { scale, colours: COLOURS, body: modelled });
    modelled.model.setLevel(0);
    const models = await framesOf(on, drawn);
    assert.ok(placedAsRead(on, drawn, modelled.model, 0.75, "at"), `${n} bodies placed as the reader's frame() gives them, bit for bit`);
    drawn.dispose();
    modelled.dispose();
    const plain = new ArmScene(on, { scale, colours: COLOURS }), shapes = await framesOf(on, plain);
    // Each shape placed where the reader's frame() puts its frame, bit for bit, at times on both sides.
    const shapesRead = [];
    for (const [time, side] of [[0.5, "before"], [0.75, "at"], [1.03125, "at"]]) {
      await on.prepare(time, { side });
      plain.place(time, side, origin);
      plain.shapes.forEach((shape, i) => {
        const mine = plain.frameAt[i], real = on.frame(shape.frame_id, time, side);
        if (!mine || !real.available) return;
        shapesRead.push(mine.available === true && [0, 1, 2].every((n) => Object.is(mine.position[n], real.position[n])) && [0, 1, 2, 3].every((n) => Object.is(mine.orientation[n], real.orientation[n])));
      });
    }
    assert.ok(shapesRead.length >= n && shapesRead.every(Boolean), `${n} bodies as their own shapes placed as the reader's frame() gives them, bit for bit`);
    plain.dispose();
    console.log(`# a frame of ${n} bodies, what it asks of the reader: by their models ${JSON.stringify(models.most)}; as their own shapes ${JSON.stringify(shapes.most)}`);
    // By their models: one read of every frame (the reader reading each phase track once for it, 5 a body), no frame, pose
    // or phase asked alone, the parts' state row once; nothing made by the view: its buffers and slots the same objects.
    // In one pass since the view's third speed round (framesAtOnce: no entitiesAt for each phase track, 5 a body before),
    // each body's and part's life by its span (no alive asked).
    assert.deepEqual([models.most.framesAtOnce, models.most.framesAt ?? 0, models.most.alive ?? 0, models.most.frame ?? 0, models.most.pose ?? 0, models.most.sample ?? 0, models.most["inner.frame"] ?? 0, models.most["inner.pose"] ?? 0, models.most["inner.sample"] ?? 0, models.most.entitiesAt, models.most["inner.entitiesAt"] ?? 0, models.kept], [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, true], JSON.stringify(models.most));
    // As their own shapes: one read of the frames the scene places (the reader's framesAt with the scene's list, made once:
    // the pose track alone, no phase track), no frame asked alone, nothing made. (Turned on 10 December 2026, the view's
    // round on the reader's two new calls: it held each body's frame asked alone, n a placing, and no read of every frame.)
    assert.deepEqual([shapes.most.framesAtOnce, shapes.most.framesAt ?? 0, shapes.most.alive ?? 0, shapes.most.frame ?? 0, shapes.most.pose ?? 0, shapes.most.sample ?? 0, shapes.most["inner.entitiesAt"] ?? 0, shapes.most["inner.posesAt"], shapes.kept], [1, 0, 0, 0, 0, 0, 0, 1, true], JSON.stringify(shapes.most));
  };
  await countedAt(run, 32);
  const many = process.env.CELLS_MEDIUM_256;
  if (many && existsSync(path.join(many, "experiment_package.json"))) {
    const pkg = await openPackage(folderResolver(many)), big = await pkg.openRun(pkg.runs[0].run_id);
    assert.equal(bindRun(big).bodies.length, 256);
    await countedAt(big, 256);
  } else t.diagnostic("256 bodies: skipped, no package of them given (CELLS_MEDIUM_256)");
  scene.dispose();
  body.dispose();
});

// A body a few pixels on the screen, or wholly off it (VIEWER_AND_PACKAGER.md, section 18, "256 bodies by their models"):
// placed whole by the frames read, and drawn as itself, but no turn of its parts can be seen there, so the lens reads no
// angle of them for their sharpness and what they sweep is neither shown nor placed (spatial_body.js, UNSEEN_PIXELS and
// judge; ArmScene.wantsSharpness; SpatialLens.sharpen). The bound is worked out here from the camera's own numbers and
// the model's room (its thread's helix across), never from the view's judgment. Counted over playing frames as the lens
// plays them (its sharpness's readings included): far (every body under the bound), near body 9 (most bodies off the
// screen, the rest read), and far with body 5 chosen; before (planted: the view judging every body seen, as it did before
// this round) and after. At 32 bodies, and at 256 where a package of them is given (CELLS_MEDIUM_256).
test("a body a few pixels on the screen, or wholly off it, is placed whole by the frames read and drawn as itself: no angle of its turning parts read for their sharpness, what they sweep neither shown nor placed; a body near, whole or chosen read and swept as before; counted at 32 and 256 bodies, far and near (planted: a far body's parts read again)", async (t) => {
  const camera = new T.PerspectiveCamera(45, 1440 / 900, 1e-4, 1e6), height = 900, perUnit = height / (2 * Math.tan((45 * Math.PI) / 360));
  const bits = (a, b) => a.length === b.length && Array.prototype.every.call(a, (value, k) => Object.is(value, b[k]));
  /** The lens on a package, its bodies drawn by the model, its one scene given a screen seen through `camera`. */
  const lensOn = async (resolver) => {
    const lens = await built(new SpatialLens(null, null, { resolver, document: null, species: SCENE.species, autoplay: false }));
    // The rigid helix, the way back (section 19.7): this rule spares the view's own swept forms about each part's axis; in
    // their forms the model's own room about each thread is spared by the same rule (tests/flagella_forms.test.mjs).
    lens.setBody(`${ID};threads=rigid`);
    const arm = lens.arms[0];
    await arm.run.prepare(0.25);
    lens.seek(0.25);
    lens.show(true);
    return lens;
  };
  /** Stand the camera `distance` from `target` (in the arm's group's coordinates, a Vector3) along +z, looking at it. */
  const look = (lens, target, distance) => {
    const scene = lens.arms[0].scene, at = target.clone().add(scene.group.position);
    camera.position.set(at.x, at.y, at.z + distance);
    camera.lookAt(at);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld(true);
    scene.setView({ camera, height });
  };
  /**
   * 30 frames played from 0.25 s a sixtieth of a second apart, as the page plays them: at each, what the view asked of the
   * reader (`sample`: the sharpness's readings), which parts' angles were read for the frame drawn (the phase tracks the
   * lens's sweptTurns read at that frame), which parts' swept forms are shown and placed, and whether every body and part stands
   * where the reader's frame() puts it, bit for bit, and is shown exactly where the frame read is there.
   */
  const play = async (lens) => {
    const arm = lens.arms[0], run = arm.run, scene = arm.scene, body = scene.body, model = body.model, frames = [];
    // From 0.25 s, shown at once (no stretch): the first frame played covers 0.25 to 0.25 + 1/60 s.
    lens.player.time = 0.25;
    await run.prepare(0.25);
    lens.show(true);
    const counted = countCalls(run, ["sample", "frame", "framesAt", "framesAtOnce"], [[scene, "frameOf"], [body, "place"]]);
    const placed = new Set(), places = body.swept.map((swept) => swept && swept.place), held = [model.bodyMatrices, model.partMatrices, model.threads.data, scene.frameRead.positions, ...body.swept];
    body.swept.forEach((swept, k) => swept && (swept.place = function (...args) { placed.add(k); return places[k].apply(this, args); }));
    // The lens's readings of an angle for a frame's sharpness (each reads one part's phase at most twice: sweptTurns), and
    // the phase tracks they read; each part by its phase track.
    let readings = 0;
    const tracksRead = new Set(), trackOf = model.turning.map((part) => run.frames.get(part.frame).frame.phase_attachment.track_id);
    lens.sweptTurns = function (...args) {
      readings += 1;
      tracksRead.add(args[1]);
      return Object.getPrototypeOf(lens).sweptTurns.apply(this, args);
    };
    lens.player.playing = true;
    for (let k = 1; k <= 30; k += 1) {
      lens.player.time = 0.25 + k / 60;
      await run.prepare(lens.player.time);
      counted.clear();
      placed.clear();
      readings = 0;
      tracksRead.clear();
      lens.show();
      const asked = counted.now(), time = lens.timeOf(arm), side = lens.player.side, read = [], swept = [];
      let honest = true;
      for (let p = 0; p < model.count; p += 1) {
        if (tracksRead.has(trackOf[p])) read.push(p);
        if (body.swept[p]?.mesh.visible) swept.push(p);
      }
      for (let b = 0; b < model.bodies && honest; b += 1) {
        const frame = run.frame(model.bindings[b].body.frame, time, side);
        honest = model.bodyShown[b] === (frame.available ? 1 : 0) && (!frame.available || bits(model.bodyTurn.subarray(4 * b, 4 * b + 4), frame.orientation));
      }
      for (let p = 0; p < model.count && honest; p += 1) {
        const frame = run.frame(model.turning[p].frame, time, side);
        honest = model.partShown[p] === (model.bodyShown[model.partBody[p]] && frame.available ? 1 : 0) && (!model.partShown[p] || bits(model.partTurn.subarray(4 * p, 4 * p + 4), frame.orientation));
      }
      frames.push({ readings, samples: asked["sample"] ?? 0, frame: asked["scene.frame"] ?? 0, framesAt: (asked.framesAtOnce ?? 0) + 10 * (asked.framesAt ?? 0), read, swept, placed: [...placed], honest, unseen: [...body.unseen], shares: [...model.partShare] });
    }
    lens.player.playing = false;
    delete lens.sweptTurns;
    counted.undo();
    body.swept.forEach((swept) => swept && delete swept.place);
    const kept = [model.bodyMatrices, model.partMatrices, model.threads.data, scene.frameRead.positions, ...body.swept];
    return { frames, kept: kept.length === held.length && kept.every((item, k) => item === held[k]) };
  };
  /** Each body's room on the screen at its nearest reach to the camera, from the camera's own numbers and the model's sizes. */
  const roomsOf = (lens) => {
    const scene = lens.arms[0].scene, model = scene.body.model, room = 2 * (model.thread.wave.reach + model.thread.radius) * scene.scale, reach = model.reach * scene.scale;
    return Array.from({ length: model.bodies }, (_, b) => (room * perUnit) / (camera.position.distanceTo(new T.Vector3().setFromMatrixPosition(model.bodyMatrix(b)).add(scene.group.position)) - reach));
  };
  /** Planted: the view judging every body seen, as before this round: every far body's parts read and swept again. */
  const plant = (lens) => {
    const body = lens.arms[0].scene.body, judge = body.judge;
    body.judge = function (scene) {
      const screened = judge.call(this, scene);
      this.unseen.fill(0);
      return screened;
    };
    return () => delete body.judge;
  };
  const most = (frames, name) => Math.max(...frames.map((one) => (Array.isArray(one[name]) ? one[name].length : one[name])));
  const counted = async (resolver, n) => {
    const lens = await lensOn(resolver), scene = lens.arms[0].scene, model = scene.body.model, run = lens.arms[0].run;
    assert.equal(model.bodies, n);
    // The middle of the bodies and how far they reach from it, in the picture.
    const middle = new T.Vector3(), places = Array.from({ length: n }, (_, b) => new T.Vector3().setFromMatrixPosition(model.bodyMatrix(b)));
    for (const place of places) middle.addScaledVector(place, 1 / n);
    const spread = Math.max(...places.map((place) => place.distanceTo(middle))) + model.reach * scene.scale;
    // Far: the camera so far that every body's room is under half a pixel at its nearest reach.
    look(lens, middle, spread + 2 * 2 * (model.turnRoom * scene.scale) * perUnit);
    lens.show(true);
    const far = await play(lens), rooms = roomsOf(lens);
    assert.ok(Math.max(...rooms) < 1, `far: every body's room under a pixel (${Math.max(...rooms)})`);
    const undo = plant(lens), before = await play(lens);
    undo();
    // Far with body 5 chosen: its parts read and swept, every other body's not.
    lens.setSelection(entityId(run.id, model.bindings[5].body.entity));
    const chosen = await play(lens);
    lens.setSelection(null);
    // Near body 9: the camera 1.5 of its own lengths off it (most bodies then off the screen, or behind the camera).
    const nine = new T.Vector3().setFromMatrixPosition(model.bodyMatrix(9));
    look(lens, nine, 1.5 * model.span * scene.scale);
    lens.show(true);
    const near = await play(lens), unplant = plant(lens), nearPlanted = await play(lens);
    unplant();
    const partsOf = (b) => Array.from({ length: model.firstPart[b + 1] - model.firstPart[b] }, (_, k) => model.firstPart[b] + k);
    const report = (name, found) => `${name}: angles read ${most(found.frames, "readings")} (samples ${most(found.frames, "samples")}), parts read ${most(found.frames, "read")}, swept shown ${most(found.frames, "swept")}, placed ${most(found.frames, "placed")}`;
    console.log(`# a playing frame of ${n} bodies by their models, the most of 30: ${[["far", far], ["far before (planted)", before], ["far, body 5 chosen", chosen], ["near body 9", near], ["near before (planted)", nearPlanted]].map(([name, found]) => report(name, found)).join("; ")}`);
    // Every body and part placed and shown as the frames read put them, bit for bit, at every frame; one read of every
    // frame a frame and no frame asked alone by the scene; nothing made.
    for (const found of [far, before, chosen, near, nearPlanted]) assert.ok(found.kept && found.frames.every((one) => one.honest && one.framesAt === 1 && one.frame === 0), "every body placed where the frames read put it");
    // Far: no angle read, no swept form shown or placed, every thread drawn as itself (its whole share).
    assert.deepEqual([most(far.frames, "readings"), most(far.frames, "samples"), most(far.frames, "read"), most(far.frames, "swept"), most(far.frames, "placed")], [0, 0, 0, 0, 0], JSON.stringify(far.frames[0]));
    assert.ok(far.frames.every((one) => one.shares.every((share) => share === 1) && one.unseen.every(Boolean)), "far: each thread drawn whole, as itself");
    // Before (planted): every far body's parts read again, and swept: caught.
    assert.ok(most(before.frames, "read") === model.count && most(before.frames, "readings") === model.count && most(before.frames, "swept") > 0, `planted, every far body's parts read and swept again: ${report("before", before)}`);
    // Chosen: body 5's parts alone read and swept; whatever is shown of a sweep was read at the frame drawn.
    const five = partsOf(5);
    assert.ok(chosen.frames.every((one) => JSON.stringify(one.read) === JSON.stringify(five) && one.swept.every((p) => five.includes(p)) && one.readings === five.length) && most(chosen.frames, "swept") > 0, report("chosen", chosen));
    // Near: body 9's parts read and swept, and every sweep shown of a part read at the frame drawn; no more read than before.
    const nineParts = partsOf(9);
    assert.ok(near.frames.every((one) => nineParts.every((p) => one.read.includes(p)) && one.swept.every((p) => one.read.includes(p))) && most(near.frames, "swept") > 0 && most(near.frames, "read") <= most(nearPlanted.frames, "read"), report("near", near));
    for (const found of [far, chosen, near]) assert.ok(found.frames.every((one) => one.swept.every((p) => one.read.includes(p)) && one.placed.every((p) => one.read.includes(p))), "never a sweep shown or placed of a part whose angle was not read at the frame drawn");
    lens.dispose();
    return { far, before, chosen, near, nearPlanted };
  };
  await counted(folderResolver(path.join(packages, "bodies-in-medium")), 32);
  const many = process.env.CELLS_MEDIUM_256;
  if (many && existsSync(path.join(many, "experiment_package.json"))) await counted(folderResolver(many), 256);
  else t.diagnostic("256 bodies: skipped, no package of them given (CELLS_MEDIUM_256)");
});

test("a population's shape placed by a pose track: each member turned by its recorded pose in the one draw, a turn whose w is below naught kept as written, and its outline's hull from the same row", async () => {
  const run = await open("populations-posed", "bodies-a"), boxes = run.shapes.get("body-boxes");
  assert.equal(undrawnCrowd(boxes), null, "drawn, no longer named and refused");
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS }), t = 0.25, n = 2; // saved sample 2 of epoch p0
  await run.prepare(t);
  scene.place(t, "at", [0, 0, 0]);
  const drawing = scene.crowds.find((item) => item.shape.representation_id === "body-boxes"), table = run.population("bodies", t, "at");
  assert.equal(STRIDE, 11);
  const rows = [];
  for (const set of drawing.sets) for (let m = 0; m < set.count; m += 1) rows.push({ number: set.numbers[m], row: Array.from(set.array.subarray(STRIDE * m, STRIDE * m + STRIDE)) });
  const places = run.entitiesAt("places", t, "at");
  assert.ok(rows.length >= 4);
  let below = 0;
  for (const { number, row } of rows) {
    const k = [...table.numbers].indexOf(number), turn = posedTurn(k, n);
    // Its place, the fixture's own; its turn, as written (the world's frame adds none), all four numbers and their sign.
    near(row.slice(0, 3), Array.from(places.values.subarray(3 * k, 3 * k + 3)), 1e-5);
    near(row.slice(7, 11), turn, 1e-6);
    if (turn[3] < 0) below += 1;
    // Its heading, for a press: the box's own axis so turned, by hand, a turn a about z.
    const a = ((k + 1) * (n + 1) * Math.PI) / 5, [ax, ay] = drawing.recipe.axis;
    near(row.slice(3, 6), [ax * Math.cos(a) - ay * Math.sin(a), ax * Math.sin(a) + ay * Math.cos(a), 0], 1e-6);
  }
  assert.ok(below >= 2, "members whose turn's w is below naught are among those drawn");
  // The graphics card's turn (spatial_population.js, CROWD_PLACE: v + 2 q x (q x v + w v)) is the same for q and -q: a
  // corner of the box turned so, by hand.
  const spTurn = (q, v) => {
    const c = new T.Vector3(q[0], q[1], q[2]), u = c.clone().cross(new T.Vector3(...v)).addScaledVector(new T.Vector3(...v), q[3]);
    return new T.Vector3(...v).addScaledVector(c.cross(u), 2).toArray();
  };
  const turn = posedTurn(1, n), corner = [1.5, 0.5, 0.25], a = (2 * 3 * Math.PI) / 5;
  near(spTurn(turn, corner), [1.5 * Math.cos(a) - 0.5 * Math.sin(a), 1.5 * Math.sin(a) + 0.5 * Math.cos(a), 0.25], 1e-12);
  near(spTurn(turn.map((value) => -value), corner), spTurn(turn, corner), 1e-12);
  // The outline of a member: its hull from the member's own row, its turn among it.
  const outline = new Outline({ palette: {} }, new T.Group()), member = rows.find(({ number }) => posedTurn([...table.numbers].indexOf(number), n)[3] < 0);
  outline.set([{ run, scene }], { hover: `spatial:bodies-a:bodies:${member.number}`, chosen: null, marked: null });
  const hull = [...outline.hulls.values()].find((item) => item.crowd === drawing);
  assert.ok(hull && hull.mesh.material.uniforms.uSpPosed.value === 1);
  near(Array.from(hull.row.subarray(7, 11)), member.row.slice(7, 11), 0);
  outline.dispose();
  scene.dispose();
});

test("a package whose entries name an organism this viewer holds a file for opens drawn by its model; one that names none opens with its own shapes, and the card says why; the address keeps a word for the shapes", async () => {
  const lensOf = async (name) => built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, name)), document: null, species: SCENE.species, autoplay: false }));
  const named = await lensOf("medium-taxon");
  assert.deepEqual([named.bodies.id, named.bodies.refusal, named.address().body, named.arms[0].scene.body?.model.bodies], [ID, null, ID, 32]);
  named.setBody(null);
  assert.deepEqual([named.bodies.id, named.address().body, named.arms[0].scene.body], [null, "shapes", null], "the run's own shapes asked for, by a word the address keeps");
  named.setBody(ID);
  assert.equal(named.address().body, ID);
  named.dispose();
  const asked = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "medium-taxon")), document: null, species: SCENE.species, autoplay: false });
  asked.setBody("shapes");
  await built(asked);
  assert.deepEqual([asked.bodies.id, asked.address().body], [null, "shapes"], "a link that asks for the shapes opens with them");
  asked.dispose();
  const none = await lensOf("bodies-in-medium");
  assert.deepEqual([none.bodies.id, none.address().body, none.bodies.refusal], [null, null, "The run names a model of the kind “rod_bacterium” for its bodies, and no organism whose sizes the picture could take: it opens with its own recorded shapes. “Drawn as” offers the model."]);
  none.dispose();
  const unheld = await lensOf("rod-taxon-none");
  assert.match(unheld.bodies.refusal, /and an organism \(taxon 562\) this viewer holds no file for: it opens with its own recorded shapes/);
  unheld.dispose();
});

test("a level of detail for each body by its size on the screen: near one body the others are not whole, far none is; a frame's draws and triangles counted at 32 and at 256 bodies, and the outline of a part of the picture's own", async () => {
  const run = await open("bodies-in-medium", "swimming"), bound = bindRun(run);
  /** The draws and the triangles of what a model would draw now, as a renderer counts them (instances times triangles). */
  const counted = (root) => {
    let draws = 0, triangles = 0;
    root.traverse((object) => {
      for (let node = object; node; node = node.parent) if (!node.visible) return;
      if (object.material?.visible === false) return; // left out of every frame by the renderer
      const geometry = object.geometry, instances = object.isInstancedMesh ? object.count : geometry?.isInstancedBufferGeometry ? geometry.instanceCount : 1;
      if (!(object.isMesh || object.isLine || object.isPoints) || instances <= 0) return;
      const per = object.isMesh ? (geometry.index ? geometry.index.count : (geometry.attributes.position?.count ?? 0)) / 3 : 0;
      if (object.isMesh && per === 0) return;
      draws += 1;
      triangles += instances * per;
    });
    return { draws, triangles };
  };
  /**
   * A model of `n` bodies (bodies-in-medium's, copied under other names) with every level built, body `near` near the
   * camera, or none: its cell `pixels` long on the screen, or its size not judged (0: the near level's full cell).
   */
  const frameOf = (n, near, pixels = 0) => {
    const bindings = Array.from({ length: n }, (_, b) => {
      const from = bound.bodies[b % 32], tag = `-${Math.floor(b / 32)}`;
      return { ...from, body: { ...from.body, entity: from.body.entity + tag }, turning: from.turning.map((part) => ({ ...part, entity: part.entity + tag })), entities: from.entities.map((entity) => entity + tag) };
    });
    const model = new RodBacterium({ params: CHOICE.params, bindings });
    model.setLevel(2);
    model.bodyShown.fill(1);
    model.partShown.fill(1);
    for (let b = 0; b < n; b += 1) model.bodyAt.set([(b % 16) * 3, Math.floor(b / 16) * 3, 0], 3 * b);
    model.wantedLevel.fill(0);
    if (near !== null) (model.wantedLevel[near] = 2), (model.bodyPixels[near] = pixels / (model.forms[model.formOf[near]].shape.length_um * model.perMicron));
    model.assignLevels(2);
    model.apply(0.001);
    // What is built for the bodies: each form's geometry once, whatever their number (its vertices counted).
    const geometries = new Set();
    model.root.traverse((object) => object.geometry && geometries.add(object.geometry.attributes?.position ?? object.geometry));
    const vertices = [...geometries].reduce((sum, position) => sum + (position.count ?? 0), 0);
    return { ...counted(model.root), whole: model.forms[0].slots.filter((b) => b >= 0).length, tubes: model.tubes.count, drums: model.drums.count, geometries: geometries.size, vertices, model };
  };
  const far32 = frameOf(32, null), near32 = frameOf(32, 9), far256 = frameOf(256, null), near256 = frameOf(256, 9);
  assert.deepEqual([far32.whole, far32.tubes, far32.drums, near32.whole, near32.tubes, near32.drums], [0, 0, 0, 1, 5, 5], "far none is whole; near one body, that one alone, its five threads tubes and its five drums");
  assert.deepEqual([far256.whole, near256.whole, near256.tubes], [0, 1, 5]);
  // What one near body adds is the same whatever the number of bodies: its whole cell, its tubes and its drums, in place of its silhouette.
  assert.equal(near256.triangles - far256.triangles, near32.triangles - far32.triangles);
  assert.ok(far256.draws === far32.draws && near256.draws === near32.draws, "the same draws at 256 bodies as at 32");
  assert.equal(far256.triangles, 8 * far32.triangles, "far, each body costs its silhouette alone: eight times the bodies, eight times the triangles");
  assert.deepEqual([far256.geometries, far256.vertices], [far32.geometries, far32.vertices], "what is built for each form is built once, for 256 bodies as for 32");
  // A near body 150 pixels long draws its cell as the whole level does (section 19.12): under a tenth of what it adds
  // full. What a press finds a body by is in no frame: its draws and triangles are not counted. Planted: drawn again
  // (as before, with no colour and no depth), found by its draws.
  const near150 = frameOf(32, 9, 150);
  assert.ok(near150.triangles - far32.triangles < (near32.triangles - far32.triangles) / 10, JSON.stringify({ far: far32.triangles, near: near32.triangles, near150: near150.triangles }));
  far32.model.unseen.visible = true;
  const drawnAgain = counted(far32.model.root);
  far32.model.unseen.visible = false;
  assert.ok(drawnAgain.draws > far32.draws && drawnAgain.triangles > far32.triangles, `planted: what a press finds drawn, found: ${JSON.stringify([drawnAgain, far32.draws, far32.triangles])}`);
  console.log(`# a frame of the models, draws and triangles: 32 far ${far32.draws}, ${far32.triangles}; 32 near ${near32.draws}, ${near32.triangles} (its near body 150 pixels long: ${near150.triangles}); 256 far ${far256.draws}, ${far256.triangles}; 256 near ${near256.draws}, ${near256.triangles}; built: ${far32.geometries} geometries, ${far32.vertices} vertices; what a press finds, drawn before: ${drawnAgain.draws - far32.draws} draws, ${drawnAgain.triangles - far32.triangles} triangles`);
  // The outline of a part of the picture's own (a body's hairs), as a press finds it: its hull from the hairs' own form,
  // placed on the processor. Planted: the model saying it draws no such part.
  const body = new BodyScene(run, CHOICE, bound.bodies), scene = new ArmScene(run, { scale: 0.001, colours: COLOURS, body });
  await run.prepare(0.25);
  body.model.setLevel(1);
  scene.place(0.25, "at", [0, 0, 0]);
  // The model's swept forms in the scene's batches: every part's shown at once is drawn in two draws (solid and clear).
  for (const swept of body.swept) swept?.show(0, true);
  body.batch.update();
  assert.ok(body.swept.filter(Boolean).length === 160 && body.batch.draws >= 1 && body.batch.draws <= 2, `${body.batch.draws} draws for 160 swept forms`);
  for (const swept of body.swept) swept?.show(1, true);
  body.batch.update();
  // As many hairs as the model draws for that body (the species file's number, read from the model, not written here).
  const hairs = (() => {
    const b = body.model.bindings.findIndex((binding) => binding.body.entity === "body-2"), object = body.model.forms[body.model.formOf[b]].hairObjects?.[0];
    return object ? (object.isInstancedMesh ? object.count : 1) : 0;
  })();
  const outlined = () => {
    const outline = new Outline({ palette: {} }, new T.Group());
    outline.set([{ run, scene }], { hover: "spatial-model:swimming:hairs:body-2", chosen: null, marked: null });
    const state = outline.state(), hull = [...outline.hulls.values()][0];
    outline.dispose();
    return state.shown.length === 1 && state.shown[0].own === "hairs" && state.shown[0].drawn && hairs > 0 && hull.mesh.count === hairs;
  };
  assert.ok(outlined(), `a body's hairs outlined, every one of the ${hairs} drawn`);
  const own = body.model.ownHull;
  body.model.ownHull = () => null;
  assert.ok(!outlined(), "planted: no hull where the model says it draws no such part");
  body.model.ownHull = own;
  // A chosen turning part whose thread is thinner on the screen than the outline's band (2.5 pixels each side) is lit in
  // the ink itself, and nothing of it is banded (its form, the room it turns in); a wider one is outlined as any other
  // part, not lit (VIEWER_AND_PACKAGER.md, section 19.12). Planted: the thread's width on the screen not known (the rule
  // before), so a thin thread is banded, found.
  {
    const part = body.model.turning[0].entity, id = `spatial:${run.id}:${part}`, keep = body.model.threadPixels;
    // `then`: the camera moved after the part was chosen, its thread now that wide, and the outline followed.
    const chosen = (pixels, then = undefined) => {
      body.model.threadPixels = () => pixels;
      const outline = new Outline({ palette: {} }, new T.Group());
      outline.set([{ run, scene }], { hover: null, chosen: id, marked: null });
      if (then !== undefined) {
        body.model.threadPixels = () => then;
        outline.follow();
      }
      const ink = outline.uniforms.uInk.value, tint = new T.Color().fromArray(body.model.tints.array, 0);
      // (What the part sweeps where it turns too fast to follow, a wide form, is outlined as any other part: not counted here.)
      // A lit thread's mark of the choice: its form pushed out a pixel each side in the ink (`marks`, and how far, `px`).
      const shown = outline.state().shown, marks = [...outline.hulls.values()].filter((hull) => hull.own?.lit && hull.mesh.visible !== false);
      const found = { shown, bands: shown.filter((hull) => hull.drawn !== false && (hull.own || hull.instances) && !hull.lit).length, marks: marks.length, px: marks.map((hull) => hull.mesh.material.uniforms.uPx.value), lit: Math.abs(tint.r - ink.r) < 1e-6 && Math.abs(tint.g - ink.g) < 1e-6 && Math.abs(tint.b - ink.b) < 1e-6 };
      outline.set([{ run, scene }], { hover: null, chosen: null, marked: null });
      outline.dispose();
      body.model.threadPixels = keep;
      return found;
    };
    const thin = chosen(1);
    assert.deepEqual({ bands: thin.bands, lit: thin.lit, marks: thin.marks, px: thin.px }, { bands: 0, lit: true, marks: 1, px: [1] }, `a thin thread lit in the ink and marked a pixel wider each side, not banded: ${JSON.stringify(thin)}`);
    assert.deepEqual(["thin then wide", "wide then thin"].map((way, n) => { const one = n ? chosen(40, 1) : chosen(1, 40); return [way, one.bands > 0, one.lit]; }), [["thin then wide", true, false], ["wide then thin", false, true]], "found again as the thread's width on the screen crosses the band");
    const wide = chosen(40);
    assert.ok(wide.bands > 0 && !wide.lit, `a wide thread outlined, not lit: ${JSON.stringify(wide)}`);
    const planted = chosen(null);
    assert.notDeepEqual({ bands: planted.bands, lit: planted.lit }, { bands: 0, lit: true }, "planted: a thin thread banded, found");
  }
  scene.dispose();
  body.dispose();
  for (const one of [far32, near32, far256, near256]) one.model.dispose();
});

test("a member of a population placed by its pose track alone: its path, every member's trail and lineage read from the pose's places, the same as from the position track they copy", async () => {
  // populations-pose-only keeps the fixture's places as its pose's positions (tools/lib/spatial_body_packages.mjs): what
  // each reading gives is what the fixture's own position track gives (populations), place for place.
  const posed = await open("populations-pose-only", "bodies-a"), plain = await open("populations", "bodies-a");
  for (const member of ["bodies:2", "bodies:10", "bodies:15"]) {
    const from = sourceOf(posed, member), wanted = sourceOf(plain, member);
    assert.deepEqual([from.track?.id, from.role, wanted.track?.id, wanted.role], ["poses", "position", "places", "value"], member);
    const [got, own] = [await readPlaces(posed, from), await readPlaces(plain, wanted)];
    assert.ok(got.n > 0 && got.n === own.n && got.xyz.every((value, k) => Number.isNaN(value) ? Number.isNaN(own.xyz[k]) : value === own.xyz[k]), `${member}: ${got.n} places`);
  }
  // Lineage: at 0.75 s, the lines from where each parent was last to its daughters, as many as from the position track.
  const lines = async (run, shape) => {
    const scene = new ArmScene(run, { scale: 1, colours: COLOURS, lineage: true });
    await run.prepare(0.75);
    scene.place(0.75, "at", [0, 0, 0]);
    await run.prepare(0.5, { side: "before" });
    scene.place(0.75, "at", [0, 0, 0]);
    const drawn = scene.crowds.find((item) => item.shape.representation_id === shape)?.lineage?.drawn ?? -1;
    scene.dispose();
    return drawn;
  };
  const [byPose, byPlaces] = [await lines(posed, "body-boxes"), await lines(plain, "body-arrows")];
  assert.ok(byPose > 0 && byPose === byPlaces, `${byPose} lines of descent, ${byPlaces} from the position track`);
  // Every member's trail, in a lens.
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "populations-pose-only")), document: null, autoplay: false }));
  lens.setTrails("whole@bodies:2");
  for (let n = 0; n < 400 && lens.trails.busy; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  const trails = [...lens.trails.held.values()][0]?.trails;
  assert.ok(trails && trails.bodies.length > 0 && trails.places > 0, JSON.stringify({ bodies: trails?.bodies.length, places: trails?.places }));
  lens.dispose();
});

test("every display a place may take is drawn: a level fills each cell to its share of the scale, beads cross at each motor as many as the scale says and the way the sign goes; never a level past its scale, a rate counted, or a direction the package does not state (each held with its fault planted)", async () => {
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "medium-displays")), document: null, species: SCENE.species, autoplay: false }));
  const run = lens.arms[0].run, entity = (b) => body.bindings[b].body.entity;
  let scene, body, model;
  const chosen = async (id) => {
    await lens.setColour(id);
    lens.show(true);
    [scene, body, model] = [lens.arms[0].scene, lens.arms[0].scene.body, lens.arms[0].scene.body.model];
  };
  assert.equal(lens.bodies.id, ID, "it opens drawn by its model");
  lens.seek(1);
  await run.prepare(1);
  // A level: the level each body met fills its cytoplasm to the value's share of the scale; the envelope stays glass.
  await chosen("level-met");
  const scale = scene.colouring.scale, value = (track, id) => run.sample(track, 1, "at", { entity: id }).value;
  for (const b of [0, 7, 31]) assert.ok(Math.abs(model.fill[b] - (value("level-met", entity(b)) - scale.low) / (scale.high - scale.low)) < 1e-6, `body ${b}'s level`);
  assert.deepEqual([model.carrier, model.forms[0].skins?.valued.visible ?? false, model.forms[0].fills.count, model.forms[0].fills.visible], ["body", false, 32, true]);
  assert.match(JSON.stringify(lens.chrome().legend), /“[^”]+” fills each cell along its length to its value's share of the scale, in its colour; the envelope stays glass\./);
  // Never a level past its scale: on the scale's middle half, each body whose value lies past it has no level, and no
  // level fills past its cell. Planted: a level not held to its scale.
  const narrowed = { ...scale, low: scale.low + (scale.high - scale.low) / 4, high: scale.high - (scale.high - scale.low) / 4 }, colouring = scene.colouring;
  const levelHeld = () => {
    scene.colouring = { ...colouring, scale: narrowed };
    body.paint(1, "at", scene);
    scene.colouring = colouring;
    let past = 0;
    for (let b = 0; b < model.bodies; b += 1) {
      const v = value("level-met", entity(b)), outside = v < narrowed.low || v > narrowed.high;
      past += outside ? 1 : 0;
      if (outside ? model.fill[b] !== -1 : !(model.fill[b] >= 0 && model.fill[b] <= 1)) return false;
    }
    return past > 0 && body.display.past === past;
  };
  assert.ok(levelHeld(), "a value past the scale draws no level");
  model.fillFor = (v, s) => (v - s.low) / (s.high - s.low);
  assert.ok(!levelHeld(), "planted: a level not held to its scale is caught");
  delete model.fillFor;
  // Beads: the rate of each motor, as many as its share of the scale's largest magnitude (MOST_BEADS there), signed as
  // its value; its threads keep their own dress, and every bead is drawn.
  await chosen("motor-rate");
  const rates = scene.colouring.scale, most = Math.max(-rates.low, rates.high), part = (k) => model.turning[k].entity;
  const beadsHeld = (largest) => {
    let total = 0;
    for (let k = 0; k < model.count; k += 1) {
      const v = value("motor-rate", part(k)), wanted = Math.sign(v) * Math.round(Math.min(1, Math.abs(v) / largest) * MOST_BEADS);
      if (model.beadCount[k] !== wanted || model.tintKind[k] !== 0) return false;
      total += Math.abs(wanted);
    }
    return total > 0 && model.beads.count === total;
  };
  assert.ok(beadsHeld(most), "each motor's beads as its share of the scale says");
  assert.ok([...model.beadCount].some((count) => count > 0) && [...model.beadCount].some((count) => count < 0), "both ways");
  assert.match(JSON.stringify(lens.chrome().legend), /“Motor rate” is drawn as beads crossing the envelope at each motor: 8 at 100 Hz either way, fewer in proportion; a bead is a share of the scale, not a particle\. They move out where the value is positive and in where it is negative: the picture's own way of showing the sign, not a direction the run records; what the sign means is the run's: “Positive where the motor turns counter-clockwise, seen from outside the cell”\./);
  // They move with the playhead, and stand still when it does: where they are is the time's alone (a lap in a fortieth of the run).
  const at = () => Array.from(model.beads.instanceMatrix.array.slice(0, 16 * model.beads.count)), first = at(), clock = model.beadClock;
  assert.equal(clock, (1 - run.start) / ((run.end - run.start) / 40));
  model.placed();
  assert.deepEqual(at(), first, "the same time, the same places");
  model.beadClock = clock + 0.1;
  model.placed();
  assert.notDeepEqual(at(), first, "a later time, further along");
  model.beadClock = clock;
  // Never a rate drawn as a count: on a scale twice as wide the same values draw half the beads, so a bead stands for a
  // share of the scale and never for a number of things. Planted: the value counted.
  const countHeld = () => {
    scene.colouring = { ...scene.colouring, scale: { ...rates, low: 2 * rates.low, high: 2 * rates.high } };
    body.paint(1, "at", scene);
    model.placed();
    scene.colouring = { ...scene.colouring, scale: rates };
    return beadsHeld(2 * most);
  };
  assert.ok(countHeld(), "a bead is a share of the scale");
  model.beadsFor = (v) => Math.round(Math.abs(v));
  assert.ok(!countHeld(), "planted: a rate counted is caught");
  delete model.beadsFor;
  // Never a direction the package does not state: the same quantity with no sign in words draws no beads, and the
  // legend says why. Planted: beads drawn whatever the quantity states.
  const quantity = run.tracks.get("motor-rate").declared.quantity, sign = quantity.sign;
  const unsignedHeld = () => {
    delete quantity.sign;
    body.paint(1, "at", scene);
    model.placed();
    quantity.sign = sign;
    return model.beadCount.every((count) => count === 0) && model.beads.count === 0 && body.display.unsigned;
  };
  assert.ok(unsignedHeld(), "no sign stated, no beads");
  body.signOf = () => "planted";
  assert.ok(!unsignedHeld(), "planted: beads drawn with no sign stated are caught");
  delete body.signOf;
  lens.dispose();
});

test("the machine at a turning part's foot: drawn from the viewer's own machine file where the run names its organism, its parts that turn turned by the recorded angle and nothing else and its other parts still, in the file's sizes; pressed as the turning part or as the picture's own and outlined as pressed; never drawn without a taxon or a file that holds (each never-draw with its fault planted); its counts", async () => {
  // The machine's file, as committed, and what it draws at the level the model draws it at ("Parts"), by its own words:
  // the parts its motion names as the rotor turn, less the start of the filament (the rotor's part furthest out, which
  // the model's thread stands for); every other part stands. Every size below is read from this file and the model.
  const MACHINE = JSON.parse(readFileSync(path.join(ROOT, "data", CHOICE.params.machine.file), "utf8")), at = spans(MACHINE);
  const rotor = new Set(MACHINE.motion.rotor.parts), drawnAt = (part) => (part.levels ?? [1, 2, 3]).includes(2);
  const thread = MACHINE.parts.filter((part) => rotor.has(part.id)).sort((a, b) => at.get(b.id).hi - at.get(a.id).hi)[0];
  const turningLabels = MACHINE.parts.filter((part) => rotor.has(part.id) && part !== thread && drawnAt(part)).map((part) => part.label);
  const stillLabels = MACHINE.parts.filter((part) => !rotor.has(part.id) && drawnAt(part)).map((part) => part.label);
  const top = Math.max(...MACHINE.parts.filter((part) => rotor.has(part.id) && part !== thread && drawnAt(part)).map((part) => at.get(part.id).hi));
  let asked = 0;
  const machines = async (file) => ((asked += 1), JSON.parse(readFileSync(path.join(ROOT, "data", file), "utf8")));
  const lensOf = async (name, load = machines) => {
    const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, name)), document: null, species: SCENE.species, autoplay: false, machines: load }));
    for (let n = 0; n < 400 && lens.pending; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
    return lens;
  };
  /** The machines a model draws with a camera as near as can be: every body asks for the nearest level there is, as far as the slots go. */
  const motorsAt = (model) => {
    const level = model.levelFor(1e9);
    model.setLevel(level);
    model.bodyShown.fill(1);
    model.partShown.fill(1);
    model.wantedLevel.fill(level);
    model.assignLevels(level);
    model.apply(0.001);
    return model.motorsDrawn;
  };

  // ---- Read once, after the model is shown, and said: the machine its species' file names, the run's taxon, drawn.
  const lens = await lensOf("medium-taxon");
  const lensModel = lens.arms[0].scene.body.model, run = lens.arms[0].run, entry = CHOICE.params.machine;
  assert.deepEqual(lensModel.machine, { id: entry.id, label: entry.label, called: entry.called, file: entry.file, species: { id: CHOICE.params.species.id, label: CHOICE.params.species.label }, taxon: CHOICE.taxon, drawn: true, why: null });
  assert.equal(asked, 1, "the file is read once");
  assert.deepEqual(lensModel.motorParts("body-0-part-0"), { turning: turningLabels, still: stillLabels });
  assert.ok(RodBacterium.levels[MOTOR_LEVEL].id === "motor" && RodBacterium.levels[MOTOR_LEVEL].layers.includes("motors") && lensModel.levelFor(1e9) === MOTOR_LEVEL, "a level more, near enough");

  // ---- Drawn: 32 bodies at the machine's level, every one whole (at most WHOLE_SLOTS of a form), so 160 feet with a machine.
  const scale = 0.001, nm = (bindRun(run).bodies[0].perMicron / 1000) * scale; // a nanometre of the file in the picture's units
  const body = new BodyScene(run, CHOICE, bindRun(run).bodies), scene = new ArmScene(run, { scale, colours: COLOURS, body }), model = body.model;
  model.takeMachine({ data: MACHINE });
  model.setLevel(MOTOR_LEVEL);
  const placeAt = async (t) => {
    await run.prepare(t);
    scene.place(t, "at", [0, 0, 0]);
  };
  await placeAt(0.25);
  assert.equal(model.motorsDrawn, Math.min(WHOLE_SLOTS, 32) * 5);
  /**
   * Every machine drawn, by the fixture's own rule: its rows of what stands and of what turns each stand at the foot
   * (the mount, turned with the body, about the origin), their +y along the part's axis, a nanometre of the file a
   * nanometre of the run (unscaled), the parts that stand with the mount's +x (no angle), and the parts that turn with it
   * turned about the axis by the recorded angle, 4 + k turns a second (bodies-in-medium, before any drive reverses).
   */
  const rowsHeld = (t) => {
    let worst = 0;
    for (let k = 0; k < model.motorsDrawn; k += 1) {
      const p = model.motorRowPart[k], b = model.partBody[p], j = p - model.firstPart[b], { position, turn } = bodyAt(b, t), mount = mountOf(j), q = new T.Quaternion(...mount.orientation);
      const foot = new T.Vector3(...mount.position).applyQuaternion(turn).add(new T.Vector3(...position)).multiplyScalar(scale);
      const axis = new T.Vector3(0, 0, 1).applyQuaternion(q).applyQuaternion(turn);
      const still = new T.Vector3(1, 0, 0).applyQuaternion(q).applyQuaternion(turn), turned = new T.Vector3(1, 0, 0).applyAxisAngle(new T.Vector3(0, 0, 1), 2 * Math.PI * (4 + j) * t).applyQuaternion(q).applyQuaternion(turn);
      for (const [data, x] of [[model.motorFeet.data, still], [model.motorTurns.data, turned]]) {
        const e = data.subarray(16 * k, 16 * k + 16), cx = new T.Vector3(e[0], e[1], e[2]), cy = new T.Vector3(e[4], e[5], e[6]);
        worst = Math.max(worst, new T.Vector3(e[12], e[13], e[14]).distanceTo(foot) / nm / 100, Math.abs(cy.length() / nm - 1), cy.normalize().distanceTo(axis), cx.normalize().distanceTo(x));
      }
    }
    return model.motorsDrawn > 0 && worst < 1e-4;
  };
  assert.ok(rowsHeld(0.25), "at 0.25 s");
  await placeAt(0.3);
  assert.ok(rowsHeld(0.3), "at 0.3 s: what turns has turned by the recorded angle, what stands has not");
  // Planted: a part that stands turned by the recorded angle; and the parts that turn turned by more than it.
  model.footRow = model.turnRow;
  await placeAt(0.3);
  assert.ok(!rowsHeld(0.3), "planted: a part that stands turned by the phase is caught");
  delete model.footRow;
  const twist = new T.Matrix4().makeRotationY(0.4), held = new T.Matrix4();
  model.turnRow = function (p) {
    const o = RodBacterium.prototype.turnRow.call(this, p);
    held.fromArray(this.scratch, o).multiply(twist).toArray(this.scratch, o);
    return o;
  };
  await placeAt(0.3);
  assert.ok(!rowsHeld(0.3), "planted: the parts that turn turned by more than the recorded angle are caught");
  delete model.turnRow;
  await placeAt(0.3);
  assert.ok(rowsHeld(0.3));
  // Which parts turn is the file's word: each form drawn is placed by the rows of what turns exactly where its parts are
  // the rotor's, one form for each way a part is drawn however many machines, an instance for each machine.
  assert.deepEqual([model.motor.labels.turning, model.motor.labels.still], [turningLabels, stillLabels]);
  assert.ok(model.motorMeshes.length === model.motor.groups.length && model.motorMeshes.every((mesh, n) => mesh.userData.motor.rows === (model.motor.groups[n].turns ? model.motorTurns : model.motorFeet) && mesh.count === model.motorsDrawn));
  assert.ok(model.motor.parts.every((part) => part.turns === rotor.has(part.id)) && !model.motor.parts.some((part) => part.id === thread.id) && !model.motor.parts.some((part) => (MACHINE.layers ?? []).some((layer) => layer.id === part.id)), "no start of the filament and no envelope of the file's");
  // The file's sizes, unscaled: each ring as wide and as long along the axis as its span in the file; the bent part straight, as wide as its span says.
  for (const part of model.motor.parts) {
    const spec = MACHINE.parts.find((one) => one.id === part.id), span = at.get(part.id);
    if (spec.kind !== "ring" && !spec.bend) continue;
    const form = part.objects.find((object) => object.material.userData.role !== "mark").geometry, position = form.attributes.position;
    let round = 0, low = Infinity, high = -Infinity;
    for (let v = 0; v < position.count; v += 1) (round = Math.max(round, Math.hypot(position.getX(v), position.getZ(v)))), (low = Math.min(low, position.getY(v))), (high = Math.max(high, position.getY(v)));
    near([round, low, high], [span.radius, span.lo, span.hi], 1e-3);
  }
  // The thread begins where the machine's turning line ends: its tube's row moved along its +y by that much of the file.
  for (let k = 0; k < model.motorsDrawn; k += 1) {
    const e = model.motorTurns.data.subarray(16 * k, 16 * k + 16), tube = model.tubeRows.data.subarray(16 * k, 16 * k + 16);
    near([0, 1, 2].map((n) => (tube[12 + n] - e[12 + n]) / nm), [0, 1, 2].map((n) => (top * e[4 + n]) / nm), 1e-2);
  }
  // The envelope's mismatch, said and never fitted: where the machine's file puts each part that stands in a shell,
  // against where the species' file draws that shell (its envelope's own formulas, schema/SPECIES_SHAPES.md).
  const e = CHOICE.params.parts.envelope, shell = { wall: e.membrane_nm / 2 + e.between_nm - e.wall_to_outer_nm - e.wall_nm / 2, "outer membrane": e.membrane_nm / 2 + e.between_nm + e.outer_nm / 2 };
  const layerOf = (part) => MACHINE.layers.find((layer) => layer.id === part.in), shells = MACHINE.parts.filter((part) => !rotor.has(part.id) && drawnAt(part) && layerOf(part) && layerOf(part) !== MACHINE.layers[0]);
  const against = model.envelopeAgainst();
  assert.deepEqual(against.map((one) => one.part), shells.map((part) => part.label));
  against.forEach((one, n) => near([one.at, one.drawn, one.apart], [at.get(shells[n].id).mid, shell[one.shell], at.get(shells[n].id).mid - shell[one.shell]], 1e-9));
  console.log(`# the envelope, square to it: ${against.map((one) => `${one.part} ${one.apart.toFixed(3)} nm outside the drawn ${one.shell}`).join("; ")}`);
  // The machine's zero on the cell membrane as the model draws it, where the declared capsule stands for the outer surface:
  // rod-contrary (its envelope, the shape its entry names, 530 nm round; its mounts the moving rod's, 500 nm round, so each
  // foot 30 nm inside that surface; its threads leave along -axis, inwards, its side axes leaning an eighth of a turn from
  // the surface's normal), its entry given the organism here. Each zero lies on its part's axis through the foot, as far
  // inside the declared surface as the species' file puts the cell membrane (its outer membrane's middle). Planted: the
  // zero left at the foot; and set back the wrong way along the axis.
  const contrary = bindRun(await open("rod-contrary", "rates-1")).bodies.map((binding) => ({ ...binding, taxon: CHOICE.taxon })), envelope = contrary[0].body.capsule;
  const zeroes = (made) => {
    made.takeMachine({ data: MACHINE });
    made.bodyShown.fill(1);
    made.apply(1); // the body's frame the picture's, unscaled
    let worst = 0;
    for (let p = 0; p < made.count; p += 1) {
      const row = new T.Matrix4().fromArray(made.scratch, made.footRow(p)), zero = new T.Vector3().setFromMatrixPosition(row), up = new T.Vector3().setFromMatrixColumn(row, 1).normalize(), foot = new T.Vector3(...made.feet.subarray(3 * p, 3 * p + 3));
      const round = Math.hypot(...byRod(zero.toArray(), envelope.position ?? [0, 0, 0], new T.Vector3(...envelope.axis).normalize(), envelope.length / 2, envelope.radius).away);
      worst = Math.max(worst, Math.abs(round - (envelope.radius - shell["outer membrane"])), zero.clone().sub(foot).cross(up).length());
    }
    made.dispose();
    return worst;
  };
  assert.ok(zeroes(new RodBacterium({ params: CHOICE.params, bindings: contrary })) < 1e-6, "each zero on its axis, on the cell membrane as drawn");
  for (const plant of [(made) => made.motorShift.fill(0), (made) => made.motorShift.forEach((value, p) => (made.motorShift[p] = -value))]) {
    const made = new RodBacterium({ params: CHOICE.params, bindings: contrary });
    plant(made);
    assert.ok(zeroes(made) > 1, "planted: a zero left at the foot, or set back the wrong way, is caught");
  }

  // ---- Never said as the run's: a size of the machine's file or the species' file. Planted: the legend's words saying
  // the machine's sizes are the run's.
  const sizesTheFiles = () => {
    const says = model.says(), size = says.sizes.find(([label]) => label === `Its ${entry.called}`)?.[1] ?? "", words = [says.machine, size, ...says.choices].join(" ");
    return /Every size is that file's, none the run's/.test(says.machine) && /Every size is that file's, in nanometres, none the run's/.test(size) && !/(sizes?|nanometres|across|long)[^.;:]*\b(is|are) the run's/.test(words.replaceAll("none the run's", "")) && says.unrecorded.some((item) => item.startsWith(`the ${entry.called} at each thread's foot`));
  };
  assert.ok(sizesTheFiles());
  const told = model.motorSays;
  model.motorSays = function () {
    const said = told.call(this);
    return { ...said, legend: said.legend.replace("Every size is that file's, none the run's", "Every size is the run's") };
  };
  model.said = null; // the words kept are of the rule before the plant
  assert.ok(!sizesTheFiles(), "planted: the legend saying the machine's sizes are the run's is caught");
  model.motorSays = told;
  model.said = null;

  // ---- Its words written once however often a followed panel asks (four times a second while the run plays), and again
  // when what they are written from changes: the machine's file read, the threads taking their forms. Every answer is what
  // writing them anew gives. Planted: the words kept past the file's reading.
  const talker = new RodBacterium({ params: CHOICE.params, bindings: contrary }), write = talker.writeWords;
  let written = 0;
  talker.writeWords = function () {
    written += 1;
    return write.call(this);
  };
  const asks = () => {
    for (let n = 0; n < 8; n += 1) assert.deepEqual(talker.says(), write.call(talker));
    return written;
  };
  assert.equal(asks(), 1);
  assert.match(talker.says().machine, /is still being read\.$/);
  const early = talker.said;
  talker.takeMachine({ data: MACHINE });
  assert.equal(asks(), 2);
  assert.match(talker.says().machine, /Every size is that file's/);
  talker.said = { ...early, read: talker.machineRead, motor: talker.motor };
  assert.throws(asks, assert.AssertionError, "planted: words kept past the machine's file being read, found");
  talker.said = null;
  talker.goLive();
  assert.equal(asks(), 3);
  assert.equal(talker.says().threads, "Each thread's form, hook, bundle, blur: the picture's own.");
  talker.dispose();

  // ---- A press, as the page's own press picks (src/core/stage.js, pick): the nearest hit that is shown, by its pick,
  // past a form that gives way (pickFilter). At body 0's rear foot (part 0), from outside its rod: a ray at the middle of
  // the first stator unit, along the way round to it, meets the envelope's form first and gives way to the machine
  // there; a ray at the middle of the turning ring below the membrane meets that ring.
  scene.group.updateMatrixWorld(true);
  const pickHits = (origin, direction) => new T.Raycaster(origin, direction.clone().normalize()).intersectObject(scene.group, true);
  const pick = (origin, direction) => {
    for (const hit of pickHits(origin, direction)) {
      if (hit.object.userData.pickFilter && !hit.object.userData.pickFilter(hit)) continue;
      let id = null, shown = true, through = false;
      for (let node = hit.object; node; node = node.parent) {
        if (!node.visible) shown = false;
        if (node.userData.unpickable) through = true;
        if (id === null && node.userData.pick) id = typeof node.userData.pick === "function" ? node.userData.pick(hit) : node.userData.pick;
      }
      if (shown && !through && id) return id;
    }
    return null;
  };
  const stator = MACHINE.parts.find((part) => part.kind === "units" && !rotor.has(part.id)), unitAt = at.get(stator.id).mid, centre = stator.radius_nm.nm + stator.body.across_nm.nm / 2, round = Math.PI / stator.count.n;
  const ring = MACHINE.parts.find((part) => part.kind === "ring" && rotor.has(part.id) && at.get(part.id).hi < 0);
  const k0 = [...model.motorRowPart.subarray(0, model.motorsDrawn)].indexOf(0), still0 = new T.Matrix4().fromArray(model.motorFeet.data, 16 * k0), turn0 = new T.Matrix4().fromArray(model.motorTurns.data, 16 * k0);
  /** A ray from 300 nm off the machine's axis towards a point of it, in a frame of the machine (a row), in the picture. */
  const rayTo = (frame, [x, y, z]) => {
    const to = new T.Vector3(x, y, z).applyMatrix4(frame), from = new T.Vector3(x, 0, z).setLength(300).setY(y).applyMatrix4(frame);
    return [from, to.sub(from)];
  };
  const toStator = rayTo(still0, [Math.sin(round) * centre, unitAt, Math.cos(round) * centre]), toRing = rayTo(turn0, [0, at.get(ring.id).mid, at.get(ring.id).radius]);
  assert.ok(pickHits(...toStator)[0]?.object === model.forms[0].proxy, "the envelope's form is met first on the way to the stator unit");
  const part0 = model.turning[0].entity, body0 = model.bindings[0].body.entity;
  const pressHeld = () => pick(...toStator) === ownPartId(run.id, "motor", part0) && pick(...toRing) === entityId(run.id, part0);
  assert.ok(pressHeld(), JSON.stringify([pick(...toStator), pick(...toRing)]));
  assert.ok(model.motorMet.found && model.motorMet.turns && model.motorMet.label === ring.label, "the ring met is the file's turning ring below the membrane");
  // Planted: the machine's parts answering with the body's entity; and with an id of the Machines side.
  const [own, chosen] = [model.own, model.pick];
  model.own = () => entityId(run.id, body0);
  assert.ok(!pressHeld(), "planted: a part that stands answering with the body's card is caught");
  model.own = () => `machine:${MACHINE.id}:${stator.id}`;
  assert.ok(!pressHeld(), "planted: a part that stands answering with a card of the Machines side is caught");
  model.own = own;
  model.pick = (entity) => entityId(run.id, entity === part0 ? body0 : entity);
  assert.ok(!pressHeld(), "planted: a part that turns answering with the body's card is caught");
  model.pick = chosen;
  assert.ok(pressHeld());
  // Outlined as it is pressed: the turning part with the machine's parts that turn, its parts that stand as their own.
  const outlined = (id) => {
    const outline = new Outline({ palette: {} }, new T.Group());
    outline.set([{ run, scene }], { hover: id, chosen: null, marked: null });
    const state = outline.state(), counts = [...outline.hulls.values()].filter((hull) => hull.own).map((hull) => [hull.own.what, hull.mesh.count]);
    outline.dispose();
    return { own: state.shown.filter((one) => one.own && one.drawn).map((one) => one.own), counts, instances: state.shown.filter((one) => one.instances > 0).length };
  };
  // (The thread is outlined as it is drawn there, a tube to scale, and not by an instance of the room a press finds it by, which is far wider.)
  assert.deepEqual(outlined(entityId(run.id, part0)), { own: ["rotor", "thread"], counts: [["rotor", 1], ["thread", 1]], instances: 0 });
  assert.deepEqual(outlined(ownPartId(run.id, "motor", part0)), { own: ["motor"], counts: [["motor", 1]], instances: 0 });
  const hull = model.ownHull;
  model.ownHull = () => null;
  assert.deepEqual([outlined(entityId(run.id, part0)).own, outlined(ownPartId(run.id, "motor", part0)).own], [[], []], "planted: no hull where the model says it draws no such part");
  model.ownHull = hull;

  // ---- While a part turns too fast to be followed (its frame's sharpness 0: its thread wholly what it sweeps), what its
  // thread sweeps begins where the thread does: where the machine's turning line ends at a foot where the machine is drawn
  // (the thread's tube's row), at the foot where the drum stands. A press at the ring that stands in the wall, across the
  // machine's axis, then meets the machine and not the sweep: the picture's own. Planted: the sweep begun at the mount,
  // over the machine's rings, where a press chooses the turning part.
  for (const part of model.turning) scene.setSharpness(part.frame, 0);
  const wall = at.get(shells[0].id), toWall = rayTo(still0, [0, wall.mid, (wall.radius + wall.bore) / 2]);
  const sweptHeld = async () => {
    await placeAt(0.3);
    scene.group.updateMatrixWorld(true);
    let worst = 0, atMachine = 0, shown = 0;
    for (let p = 0; p < model.count; p += 1) {
      const swept = body.swept[p];
      if (!swept?.mesh.visible) continue;
      shown += 1;
      const k = [...model.motorRowPart.subarray(0, model.motorsDrawn)].indexOf(p);
      const from = k >= 0 ? new T.Vector3().fromArray(model.tubeRows.data, 16 * k + 12) : new T.Vector3().setFromMatrixPosition(model.threadMatrix(p));
      worst = Math.max(worst, swept.mesh.position.distanceTo(from) / nm);
      if (k >= 0) atMachine += 1;
    }
    sweptSeen = { shown, atMachine, motors: model.motorsDrawn, worst, pressed: pick(...toWall) };
    // (Within a hundredth of a nanometre: the rows are drawn in 32-bit numbers, and the turning line ends tens of nanometres out.)
    return shown === model.count && atMachine === model.motorsDrawn && atMachine > 0 && worst < 1e-2 && pick(...toWall) === ownPartId(run.id, "motor", part0);
  };
  let sweptSeen = null;
  assert.ok(await sweptHeld(), JSON.stringify(sweptSeen));
  model.sweptFrom = () => 0;
  assert.ok(!(await sweptHeld()) && sweptSeen.pressed === entityId(run.id, part0), `planted: the sweep begun at the mount, over the machine's rings, where a press chooses the turning part, is caught: ${JSON.stringify(sweptSeen)}`);
  delete model.sweptFrom;
  assert.ok(await sweptHeld());
  for (const part of model.turning) scene.setSharpness(part.frame, 1);
  await placeAt(0.3);
  // Its card, the picture's own (BodyChoice.pictured), on the lens: what stands, by the file's labels; that no port binds
  // it and the run records nothing of it; the turning part it stands at, a press away.
  lensModel.setLevel(MOTOR_LEVEL);
  lens.show(true);
  const card = lens.bodies.pictured(ownPartId(run.id, "motor", part0))?.describe(), words = card?.sections[0].items.map((item) => item.lines[0]).join(" ") ?? "";
  assert.equal(card?.label, `The ${entry.called}'s parts that stand: the picture's own`);
  assert.ok(stillLabels.every((label) => words.includes(label)) && words.includes("No port of the run binds them") && words.includes(`foot of ${run.entities.get(part0).label}`), words);
  assert.deepEqual(card.opens, [{ title: "The turning part it stands at", items: [{ id: entityId(run.id, part0), label: run.entities.get(part0).label }], count: null }]);

  // ---- Beads at a machine drawn (medium-displays): on a path along the machine's axis over its drawn span, beside it,
  // each a tenth of that span across: sizes of the machine's own, read from the model, not the rod's width.
  const shown = await lensOf("medium-displays");
  await shown.setColour("motor-rate");
  const showing = shown.arms[0].scene.body.model;
  showing.setLevel(MOTOR_LEVEL);
  shown.show(true);
  const { lo, hi, widest } = showing.motor, r = (hi - lo) / 20;
  let beads = 0, worstBead = 0;
  for (let p = 0, k = 0; p < showing.count; k += Math.abs(showing.beadCount[p]), p += 1) {
    if (!showing.beadCount[p] || !showing.atMotor(showing.partBody[p])) continue;
    const frame = new T.Matrix4().fromArray(showing.scratch, showing.footRow(p)).invert();
    for (let n = 0; n < Math.abs(showing.beadCount[p]); n += 1) {
      const bead = new T.Matrix4().fromArray(showing.beads.instanceMatrix.array, 16 * (k + n)).premultiply(frame), place = new T.Vector3().setFromMatrixPosition(bead), size = new T.Vector3().setFromMatrixScale(bead);
      worstBead = Math.max(worstBead, Math.abs(place.x - (widest / 2 + r)), Math.abs(place.z), Math.max(0, lo - place.y, place.y - hi), Math.abs(size.x - r), Math.abs(size.y - r));
      beads += 1;
    }
  }
  assert.ok(beads > 0 && worstBead < 1e-3 && Math.abs(r * (showing.perMicron / 1000) - showing.beadPath / 20) > 1, `${beads} beads at machines, ${worstBead}`);
  shown.dispose();

  // ---- Never drawn where the viewer holds no machine for the taxon: a species' file that names none, a file that
  // cannot be read, a file that does not hold. Each said in words, the drum kept. Planted: drawn all the same.
  const bodies = bindRun(run).bodies, noMachine = new RodBacterium({ params: { ...CHOICE.params, machine: null }, bindings: bodies });
  assert.deepEqual([noMachine.machine.drawn, noMachine.machineFile(), motorsAt(noMachine)], [false, null, 0]);
  assert.match(noMachine.machine.why, /^the species' file of .+ names no machine at a flagellum's foot$/);
  noMachine.takeMachine({ data: MACHINE });
  assert.ok(motorsAt(noMachine) > 0, "planted: a machine handed to a model whose species names none is drawn, and caught");
  noMachine.dispose();
  const unread = await lensOf("medium-taxon", () => Promise.reject(new Error("the server answered 404")));
  const lost = unread.arms[0].scene.body.model;
  assert.deepEqual([lost.machine.drawn, lost.machine.why, motorsAt(lost)], [false, `its file (${entry.file}) could not be read: the server answered 404`, 0]);
  assert.match(JSON.stringify(unread.chrome().legend), /At each thread's foot the machine is drawn as a plain drum: its file \([^)]+\) could not be read: the server answered 404\./);
  lost.machineRead = null;
  RodBacterium.prototype.takeMachine.call(lost, { data: MACHINE });
  assert.ok(motorsAt(lost) > 0, "planted: drawn all the same where its file could not be read, and caught");
  unread.dispose();
  const broken = await lensOf("medium-taxon", async () => ({ ...MACHINE, motion: { ...MACHINE.motion, rotor: { ...MACHINE.motion.rotor, parts: [...MACHINE.motion.rotor.parts, stator.id] } } }));
  const faulty = broken.arms[0].scene.body.model;
  assert.deepEqual([faulty.machine.drawn, motorsAt(faulty)], [false, 0]);
  assert.match(faulty.machine.why, /does not hold: the parts that turn \(.+\) are not the rotor's/);
  broken.dispose();
  // Never drawn for a body whose entry names no organism: bodies-in-medium, the model chosen under "Drawn as". Its file is
  // not read, and handed to the model it is still not drawn. Planted: drawn regardless of the taxon.
  asked = 0;
  const untaxed = await lensOf("bodies-in-medium");
  untaxed.setBody(ID);
  for (let n = 0; n < 100 && untaxed.pending; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  const chosenModel = untaxed.arms[0].scene.body.model;
  assert.deepEqual([asked, chosenModel.machine.drawn, chosenModel.machine.taxon, chosenModel.machineFile()], [0, false, null, null]);
  assert.match(chosenModel.machine.why, /^the run names no organism, and the viewer draws an organism's machine only where the run names it$/);
  chosenModel.takeMachine({ data: MACHINE });
  assert.equal(motorsAt(chosenModel), 0, "handed the file, a body that names no organism has no machine drawn");
  chosenModel.motorOf.fill(1);
  assert.ok(motorsAt(chosenModel) > 0, "planted: drawn regardless of the taxon, and caught");
  untaxed.dispose();

  // ---- Its counts: one machine's forms and triangles at the Machines side's levels 1 and 2 (the model draws 2), and a
  // frame of 32 bodies near one (body 9 alone whole) at the machine's level against the level before it: what the
  // machines add is their forms' draws for all of them and their triangles, less the drums'. Nothing is made at a frame
  // once the machine is first shown: the geometries and the materials are the same after 30 frames and a colour chosen.
  const formsOf = (level) => {
    const made = new FootMachine(entry, MACHINE, { level }), out = { draws: made.groups.length, triangles: made.groups.reduce((sum, group) => sum + group.geometry.index.count / 3, 0) };
    made.dispose();
    return out;
  };
  const [one1, one2] = [formsOf(1), formsOf(2)];
  const counted = (root) => {
    let draws = 0, triangles = 0;
    root.traverse((object) => {
      for (let node = object; node; node = node.parent) if (!node.visible) return;
      const geometry = object.geometry, instances = object.isInstancedMesh ? object.count : geometry?.isInstancedBufferGeometry ? geometry.instanceCount : 1;
      if (!(object.isMesh || object.isLine || object.isPoints) || instances <= 0) return;
      const per = object.isMesh ? (geometry.index ? geometry.index.count : (geometry.attributes.position?.count ?? 0)) / 3 : 0;
      if (object.isMesh && per === 0) return;
      draws += 1;
      triangles += instances * per;
    });
    return { draws, triangles };
  };
  const nearFrame = (level) => {
    const made = new RodBacterium({ params: CHOICE.params, bindings: bodies });
    made.takeMachine({ data: MACHINE });
    made.setLevel(level);
    made.bodyShown.fill(1);
    made.partShown.fill(1);
    for (let b = 0; b < made.bodies; b += 1) made.bodyAt.set([(b % 16) * 3, Math.floor(b / 16) * 3, 0], 3 * b);
    made.wantedLevel.fill(0);
    (made.wantedLevel[9] = level), (made.bodyPixels[9] = 1);
    made.assignLevels(level);
    made.apply(0.001);
    return { ...counted(made.root), made };
  };
  const [before, withMotors] = [nearFrame(MOTOR_LEVEL - 1), nearFrame(MOTOR_LEVEL)];
  const drum = before.made.drums.geometry.index.count / 3, drums = before.made.drums.count;
  assert.deepEqual([withMotors.made.motorsDrawn, drums], [5, 5]);
  assert.deepEqual([withMotors.draws - before.draws, withMotors.triangles - before.triangles], [one2.draws - 1, 5 * one2.triangles - drums * drum]);
  console.log(`# a machine at a foot, drawn: ${one1.draws} forms and ${one1.triangles} triangles at the Machines side's level 1, ${one2.draws} forms and ${one2.triangles} at its level 2 (drawn); 32 bodies near body 9: ${before.draws} draws and ${before.triangles} triangles at the level before, ${withMotors.draws} and ${withMotors.triangles} with its five machines`);
  for (const one of [before, withMotors]) one.made.dispose();
  const madeNow = () => {
    const geometries = new Set(), materials = new Set();
    model.root.traverse((object) => {
      if (object.geometry) geometries.add(object.geometry);
      for (const material of [].concat(object.material ?? [])) materials.add(material);
    });
    return [geometries, materials];
  };
  await placeAt(0.25);
  const [geometries, materials] = madeNow();
  for (let n = 1; n <= 30; n += 1) await placeAt(0.25 + n / 240);
  model.carry("body");
  model.carry(null);
  const [after, afterMaterials] = madeNow();
  assert.ok(after.size === geometries.size && [...after].every((geometry) => geometries.has(geometry)) && afterMaterials.size === materials.size && [...afterMaterials].every((material) => materials.has(material)), "no geometry and no material made after the machine is first shown");
  scene.dispose();
  body.dispose();
  lens.dispose();
});
