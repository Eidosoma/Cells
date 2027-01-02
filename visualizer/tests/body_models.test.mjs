// A replay's body drawn with one of the viewer's body models, without a browser (docs/spatial_replay_v2/DECISIONS.md,
// decision 15; VIEWER_AND_PACKAGER.md, section 9): the library (src/bodies/), its binding by convention, the first
// model, and what the spatial replay's view makes of them (src/lenses/spatial_body.js).
//
// What a size must be is worked out here from the species' file as it is committed (data/species/), by the formulas
// its schema states, and what a part's turn must be from the fixture's own rule (tools/make_replay_fixtures.py,
// moving-rod): never from the model's own answer. The packages are the conformance fixtures, whose numbers are
// invented; they are written and packed here, under out/. No engine is run and no browser is started. About four
// seconds: it builds the whole cell (some 13,700 instances) four times, and compiles and runs no world.
//
//   node --test tests/body_models.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as T from "three";
import { CONVENTION, bindByConvention, placeOf } from "../src/bodies/binding.js";
import { BodyModel, FAINT, PLACE_DISPLAYS, Placings, manyOf } from "../src/bodies/body_model.js";
import { BODY_MODELS, bodyChoice, bodyChoices } from "../src/bodies/registry.js";
import { FAR_TONE, RodBacterium } from "../src/bodies/rod_bacterium.js";
import { SpatialLens, VIEW_KEY, viewKey } from "../src/lenses/spatial.js";
import { BodyChoice, BodyScene, ILLUSTRATION, STATE_TONE, stateKey } from "../src/lenses/spatial_body.js";
import { CATEGORY, sequenceStops } from "../src/lenses/spatial_colour.js";
import { StoodFor } from "../src/lenses/spatial_kinds.js";
import { ArmScene } from "../src/lenses/spatial_scene.js";
import { openPackage } from "../src/spatial/package.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { writeTestPackages } from "../tools/lib/spatial_test_packages.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "body-models-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
const PACKED = ["moving-rod", "schematic-mounts", "body-with-part", "driven-shaft", "heading"];
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures, "--only", ...PACKED).status, 0);
for (const name of PACKED) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
// And the checks' own package of the moving rod among shapes of every kind (tools/lib/spatial_test_packages.py), about 0.3 s.
writeTestPackages(ROOT, ["rod-among-kinds"], fixtures, packages);
const open = async (name, run) => (await openPackage(folderResolver(path.join(packages, name)))).openRun(run);
const json = (file) => JSON.parse(readFileSync(path.join(ROOT, file), "utf8"));
const SCENE = json("data/architecture/architecture.scene.json"), FILE = json("data/species/ecoli.json");
const ID = "rod-bacterium.ecoli";
const COLOURS = { simulated: new T.Color("#246"), context: new T.Color("#888"), mark: new T.Color("#c48") };
const near = (found, wanted, bound = 1e-9) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify([...found])} is not ${JSON.stringify(wanted)}`);
const middle = (value) => (Array.isArray(value) ? (value[0] + value[1]) / 2 : value);
/** Until a lens has made its picture: its package read and its scenes built. Its own state is waited on, never a fixed time. */
async function built(lens) {
  await lens.ready;
  for (let n = 0; n < 1500 && !lens.built && !lens.failed; n += 1) await new Promise((resolve) => setTimeout(resolve, 10));
  assert.ok(lens.built, lens.failed?.words ?? "the lens did not build");
  return lens;
}

// The fixture's own rule, by hand (tools/make_replay_fixtures.py, moving-rod, the first run): every 1/128 s; the rod
// starts at (40,000, -20,000, 5,000) nm and moves 200 nm a step along its +x for 96 steps; it rolls one turn every 64
// steps; part k turns (12 + k)/16 of a turn each step about its mount's +z, and part 1 turns back from step 96 to 128.
const DT = 1 / 128, START = [40000, -20000, 5000], S = Math.SQRT1_2;
const BACK = Math.PI / 4; // how far each side mount's axis leans back
/** Part k's mount in the rod's frame, written again here from the fixture's words: its place and the turn of +z onto its axis. */
function mountOf(k) {
  if (k === 0) return { position: [-1250, 0, 0], orientation: [0, -S, 0, S] };
  const [along, around] = [[-500, 0], [-250, (2 * Math.PI) / 3], [250, (4 * Math.PI) / 3], [500, Math.PI]][k - 1];
  const normal = [0, Math.cos(around), Math.sin(around)], axis = new T.Vector3(-Math.sin(BACK), normal[1] * Math.cos(BACK), normal[2] * Math.cos(BACK));
  const turn = new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 0, 1), axis);
  return { position: [along, 500 * normal[1], 500 * normal[2]], orientation: turn.toArray() };
}
/** The rod's pose at step n of its first stretch along its path (n <= 96): where it is, and R_x(roll). */
const rodAt = (n) => ({ position: [START[0] + 200 * n, START[1], START[2]], turn: new T.Quaternion().setFromAxisAngle(new T.Vector3(1, 0, 0), (2 * Math.PI * n) / 64) });

test("the registry: one table of models, each a kind of body that names no species; a species is a choice where its file holds what the model draws", () => {
  assert.deepEqual(Object.keys(BODY_MODELS), ["rod-bacterium"]);
  assert.ok(RodBacterium.prototype instanceof BodyModel && Object.getPrototypeOf(RodBacterium) === BodyModel, "one parent, one level of inheritance");
  const choices = bodyChoices(SCENE.species);
  // Of the scene's species only one has a rod-shaped cell that does not narrow, with flagella.
  const rods = SCENE.species.filter((species) => species.levels.find((level) => level.id === "cell")?.shape?.kind === "capsule" && species.levels.find((level) => level.id === "cell").shape.tip_um === undefined && (species.cell.parts.appendages ?? []).some((item) => item.kind === "flagellum"));
  assert.deepEqual(choices.map((choice) => choice.id), rods.map((species) => `rod-bacterium.${species.id}`));
  assert.deepEqual(choices.map((choice) => choice.id), [ID]);
  assert.equal(choices[0].label, "E. coli, a rod-shaped bacterium with flagella");
  assert.equal(bodyChoice("rod-bacterium.syn3a", SCENE.species), null, "a sphere with no flagella is no rod");
  assert.equal(bodyChoice("no-such-model.ecoli", SCENE.species), null);
  assert.deepEqual(bodyChoices([]), [], "a scene with no species offers no model");
  // The model's code names no species: its choices come from the scene alone.
  for (const file of ["body_model.js", "binding.js", "registry.js", "rod_bacterium.js", "foot_machine.js", "filament_forms.js", "thread_forms.js"]) assert.ok(!/coli|ecoli|Escherichia/i.test(readFileSync(path.join(ROOT, "src", "bodies", file), "utf8")), `${file} names a species`);
  // Nor a form of a flagellum: the forms, their names and their sizes are the species' file's (section 19).
  for (const file of ["rod_bacterium.js", "filament_forms.js", "thread_forms.js"]) assert.ok(!/semi-coiled|curly/i.test(readFileSync(path.join(ROOT, "src", "bodies", file), "utf8")), `${file} names a form`);
  // Its ports: a pose, turning parts with a phase and a state where one is recorded, and places for quantities, each display built.
  assert.equal(RodBacterium.ports.pose, true);
  assert.deepEqual({ ...RodBacterium.ports.turning }, { least: 1, most: Infinity, phase: true, state: "optional" });
  assert.deepEqual(RodBacterium.ports.places.map((place) => [place.id, place.of, place.display, PLACE_DISPLAYS[place.display].built]), [["envelope", "body", "tint", true], ["filament", "turning", "tint", true], ["motor", "turning", "beads", true], ["cytoplasm", "body", "level", true]]);
  assert.deepEqual(RodBacterium.placesOf("body").map((place) => place.id), ["envelope", "cytoplasm"]);
  assert.deepEqual(RodBacterium.placesOf("turning").map((place) => place.id), ["filament", "motor"]);
});

test("the binding by convention, for a run that lists no body_models: the one posed entity is the body, the parts that hang from it by a phase are its turning parts; a run that does not fit is refused in words", async () => {
  // The moving rod lists its body's model (step 8): bound here by the convention, as a run that lists none would be.
  const rod = await open("moving-rod", "rates-1"), choice = bodyChoice(ID, SCENE.species);
  const binding = bindByConvention(rod);
  assert.equal(binding.guessed, true, "what the convention binds is marked a guess");
  assert.deepEqual([binding.unit, binding.perMicron], ["nm", 1000]);
  assert.deepEqual([binding.body.entity, binding.body.frame, binding.body.pose, binding.body.capsule.representation_id], ["rod-0", "rod-frame", "rod-pose", "rod-shape"]);
  assert.deepEqual(binding.turning.map((part) => [part.entity, part.frame, part.phase, part.state]), [0, 1, 2, 3, 4].map((k) => [`part-${k}`, `part-${k}-frame`, `part-${k}-phase`, "part-state"]));
  assert.deepEqual(binding.entities, ["rod-0", "part-0", "part-1", "part-2", "part-3", "part-4"]);
  // The mounts and the axes are the package's own, as written.
  binding.turning.forEach((part, k) => {
    near(part.attachment.mount.position, mountOf(k).position, 1e-9);
    assert.deepEqual(part.attachment.axis_in_mount, [0, 0, 1]);
  });
  assert.equal(RodBacterium.misfit(binding, choice.params), null, "the fixture's rod fits");
  // Which port's place a quantity can be shown at: the rod's at the body's, the parts' state at theirs, a pose at none.
  assert.equal(placeOf(binding, rod.tracks.get("rod-level")), "body");
  assert.equal(placeOf(binding, rod.tracks.get("part-state")), "turning");
  assert.equal(placeOf(binding, rod.tracks.get("rod-pose")), null);

  // A body of another size: the fixture whose body is a capsule 16 nm long and 4 nm across, with one turning part.
  const small = bindByConvention(await open("body-with-part", "body-a"));
  assert.deepEqual([small.body.entity, small.turning.map((part) => part.entity)], ["body-0", ["part-1"]]);
  assert.match(RodBacterium.misfit(small, choice.params), /^its rod is 16 nm long and 4 nm across, more than 2 times away from the 2\.5 µm by 1 µm the file of E\. coli draws its cell \(the bound is this viewer's own/);
  assert.equal(CONVENTION.sizeFactor, 2);
  // No recorded pose at all: a shaft on a body that stands still, and a part that only has a heading.
  for (const [name, run] of [["driven-shaft", "drag-1"], ["heading", "heading-a"]]) {
    const none = bindByConvention(await open(name, run));
    assert.match(none.refused, /^no entity's frame is moved in the world by a recorded pose/, name);
    assert.equal(none.noBody, true, "such a run has no body at all: the view offers it no model, and lists none");
    assert.equal(RodBacterium.misfit(none, choice.params), none.refused);
  }
  // The rest on runs made here, each the fixture's with one thing changed.
  const changed = (edit) => {
    const run = { view: { coordinates: { length_unit: "nm" } }, frames: new Map([...rod.frames].map(([id, found]) => [id, { ...found, frame: structuredClone(found.frame) }])), entities: new Map([...rod.entities].map(([id, entity]) => [id, { ...entity }])), shapes: new Map([...rod.shapes].map(([id, shape]) => [id, structuredClone(shape)])), tracks: rod.tracks };
    edit(run);
    return bindByConvention(run);
  };
  // Two posed entities: the convention cannot tell which is the body, and says so by their names.
  const two = changed((run) => {
    run.frames.set("other-frame", { sound: true, frame: { frame_id: "other-frame", parent_frame_id: "world", pose_track_id: "rod-pose" } });
    run.entities.set("other-0", { id: "other-0", label: "Another rod", frame_id: "other-frame" });
  });
  assert.equal(two.refused, "2 of its entities are each moved by a recorded pose (“Rod”, “Another rod”), and the convention binds one body and cannot tell which: a run names its bodies' models by listing body_models");
  assert.ok(!two.noBody, "it has bodies, and the reason is to be said");
  // A unit the viewer has no size for.
  assert.match(changed((run) => (run.view.coordinates.length_unit = "furlong")).refused, /^its lengths are in “furlong”/);
  // No capsule for the body: nothing says how a rod lies.
  assert.match(RodBacterium.misfit(changed((run) => run.shapes.delete("rod-shape")), choice.params), /^it declares no capsule for its body/);
  // No part that turns on the body.
  assert.match(RodBacterium.misfit(changed((run) => [...run.frames.values()].forEach((found) => delete found.frame.phase_attachment)), choice.params), /^no part of it turns on the body by a recorded angle/);
  // A mount that stands off the rod's surface by more than a tenth of its radius: 100 nm out along its normal.
  const off = changed((run) => (run.frames.get("part-1-frame").frame.phase_attachment.mount.position = [-500, 600, 0]));
  assert.match(RodBacterium.misfit(off, choice.params), /^the mount of its part “part-1” stands 100 nm off the rod's surface/);
  assert.equal(CONVENTION.mountGive, 0.1);
  assert.ok(binding.turning.every((part) => part.schematic === false), "the fixture's mounts are recorded: none is schematic");

  // A mount the run declares an illustration (the fixture schematic-mounts: every part's frame is one, on a ring of
  // the rod's radius 525 nm beyond the centre of its rear cap, 225 nm off the rod's surface) is not held to the
  // surface: the run fits, and each part is bound as schematic. The same run with those frames declared in any other
  // way states where its parts stand, and is refused in the words a recorded mount off the rod always was.
  const drawn = await open("schematic-mounts", "rates-1"), schematic = bindByConvention(drawn);
  assert.deepEqual(schematic.turning.map((part) => [part.entity, part.schematic]), [0, 1, 2, 3, 4].map((k) => [`part-${k}`, true]));
  schematic.turning.forEach((part, k) => near(part.attachment.mount.position, [-1275, 500 * Math.cos((2 * Math.PI * k) / 5), 500 * Math.sin((2 * Math.PI * k) / 5)], 1e-9));
  assert.equal(RodBacterium.misfit(schematic, choice.params), null, "schematic mounts off the rod: the run fits");
  const stated = (kind, only = null) => {
    const run = { view: drawn.view, frames: new Map([...drawn.frames].map(([id, found]) => [id, { ...found, frame: structuredClone(found.frame) }])), entities: drawn.entities, shapes: drawn.shapes, tracks: drawn.tracks };
    for (const [id, found] of run.frames) if (found.frame.phase_attachment && (only === null || only.includes(id))) found.frame.origin = { ...found.frame.origin, kind };
    return bindByConvention(run);
  };
  for (const kind of ["simulated", "reconstructed", "prescribed", "empirical", "observed"]) assert.match(RodBacterium.misfit(stated(kind), choice.params), /^the mount of its part “part-0” stands 225 nm off the rod's surface, and a flagellum starts at the cell membrane \(the bound, a tenth of the rod's radius, is this viewer's own\)$/, kind);
  // A run of both: the schematic mounts are let be, and the first mount that is stated and off the rod is named.
  const mixed = stated("simulated", ["part-3-frame"]);
  assert.deepEqual(mixed.turning.map((part) => part.schematic), [true, true, true, false, true]);
  assert.match(RodBacterium.misfit(mixed, choice.params), /^the mount of its part “part-3” stands 225 nm off the rod's surface/);
  // A schematic mount on the rod's own axis has no nearest point of the surface: refused in words, not placed by a guess.
  const onAxis = { ...schematic, turning: schematic.turning.map((part, k) => (k === 2 ? { ...part, attachment: { ...part.attachment, mount: { ...part.attachment.mount, position: [-300, 0, 0] } } } : part)) };
  assert.equal(RodBacterium.misfit(onAxis, choice.params), "the mount of its part “part-2”, which the run declares an illustration, stands on the rod's own long axis, so no one point of the rod's surface is nearest to it for the model to put a flagellum's foot at");
});

test("sizes to scale from the species' file: the envelope's shells, each thread, the hairs and the ribosomes, in the run's own length unit", async () => {
  const rod = await open("moving-rod", "rates-1"), choice = bodyChoice(ID, SCENE.species), binding = bindByConvention(rod);
  // The preset holds the file's own entries, as the scene carries them: never a number of its own.
  const cell = FILE.levels.find((level) => level.id === "cell"), parts = FILE.cell.parts, flagellum = parts.appendages.find((item) => item.kind === "flagellum"), pilus = parts.appendages.find((item) => item.kind === "pilus");
  assert.deepEqual(choice.params.shape, cell.shape);
  assert.deepEqual(choice.params.flagellum, flagellum);
  assert.deepEqual(choice.params.parts.envelope, parts.envelope);
  assert.equal(choice.params.machine.file, "machines/ecoli.flagellar-motor.json");
  // The rigid helix, the way back (VIEWER_AND_PACKAGER.md, section 19.7), whose sizes this holds; the threads in their forms
  // are held in tests/flagella_forms.test.mjs, and their reach below.
  const model = new RodBacterium({ params: choice.params, bindings: [binding], threads: "rigid" }), form = model.forms[0];
  // The rod is the run's own capsule, 1,500 between its ends' middles and 500 round: 2,500 nm long and 1,000 across,
  // which is also what the file draws (2.5 µm by 1 µm): the cell's frame is then the Scope view's own.
  assert.deepEqual([model.span, form.shape.length_um, form.shape.across_um], [2500, cell.shape.length_um, cell.shape.across_um]);
  near([form.layout.frame.equator.apothem * form.unit], [500], 1e-9);
  // The shells, by the file's envelope (schema/SPECIES_SHAPES.md): to each shell's middle from the cell membrane's.
  const e = parts.envelope, wall = e.membrane_nm / 2 + e.between_nm - e.wall_to_outer_nm - e.wall_nm / 2, outer = e.membrane_nm / 2 + e.between_nm + e.outer_nm / 2;
  near([wall, outer], [15.395, 27.345], 1e-9);
  assert.deepEqual(form.shells.map((shell) => shell.name), ["wall", "outer"]);
  near(form.shells.map((shell) => shell.gap * form.unit), [wall, outer], 1e-9);
  // A thread: the middle of the file's 5 to 10 µm and of its 20 to 40 nm, in nanometres here.
  near([model.thread.length, model.thread.radius * 2], [middle(flagellum.length_um) * 1000, middle(flagellum.width_nm)], 1e-9);
  near([model.thread.length, model.thread.radius], [7500, 15], 1e-9);
  assert.ok(model.reach > 1250 + 7500 && model.reach < 1250 + 7500 + 250, "the model reaches as far as a thread's tip");
  // In their forms (the standard where the file gives them) a thread is its hook longer and its widest form's helix wide:
  // the file's 50 nm and the semi-coiled form's 0.25 µm, read from the file here.
  const shaped = new RodBacterium({ params: choice.params, bindings: [binding] }), widest = Math.max(...flagellum.forms.map((one) => one.radius_um ?? one.across_um / 2)) * 1000;
  near([shaped.reach], [1250 + 7500 + flagellum.hook.length_nm + widest], 1e-9);
  shaped.dispose();
  // The whole cell, built: the hairs and the ribosomes the file counts, each at the file's size, each drawn once for
  // each body (here one: each piece an instance).
  model.setLevel(1);
  assert.equal(model.levelId, "whole");
  const meshes = [];
  // (The full drawings, which the near level draws; the lighter ones of the same pieces, VIEWER_AND_PACKAGER.md section
  // 19.12, are held in tests/spatial_body_models.test.mjs.)
  model.root.traverse((object) => object.isInstancedMesh && object.count >= 100 && (object.userData.lod ?? "near") === "near" && meshes.push(object));
  const counts = meshes.map((mesh) => mesh.count).sort((a, b) => a - b);
  // 120 of the file's 200 to 500 hairs (the Scope view's own most), and both subunits of every one of its 6,800 ribosomes.
  assert.deepEqual(counts, [Math.min(Math.round(middle(pilus.count)), 120), parts.ribosomes, parts.ribosomes]);
  const hair = meshes.find((mesh) => mesh.count === 120).geometry, corners = hair.attributes.position;
  hair.computeBoundingBox();
  const micron = 1 / form.layout.frame.u; // the cell's frame units in a micrometre
  // A hair is a prism of five sides: its corners stand its radius from its own line. Its numbers are held in 32 bits.
  const round = Math.max(...Array.from({ length: corners.count }, (_, v) => Math.hypot(corners.getX(v), corners.getZ(v))));
  near([hair.boundingBox.max.y - hair.boundingBox.min.y, round], [middle(pilus.length_um) * micron, (middle(pilus.width_nm) / 2000) * micron], 1e-5);
  // A thread's tube, once the threads are tubes: one form for every thread, along its own +y from its foot, as long
  // as the thread and as thick.
  model.setLevel(2);
  assert.equal(model.levelId, "near");
  const tube = model.tubes.geometry;
  tube.computeBoundingBox();
  // Its one body placed and near enough to be drawn whole: each of its five threads one instance of the tube.
  model.bodyShown.fill(1);
  model.partShown.fill(1);
  model.bodyTurn[3] = 1;
  for (let p = 0; p < model.count; p += 1) model.partTurn[4 * p + 3] = 1;
  model.wantedLevel.fill(2);
  model.assignLevels(2);
  model.apply(1);
  assert.ok(Math.abs(tube.boundingBox.max.y - tube.boundingBox.min.y - 7500) < 20 && model.tubes.count === 5, "five threads 7,500 nm long, one form, five instances");
  // The same file in a run that counts in micrometres: every size is a thousandth of the number.
  const micro = { ...binding, unit: "um", perMicron: 1, body: { ...binding.body, capsule: { ...binding.body.capsule, length: 1.5, radius: 0.5 } }, turning: binding.turning.map((part) => ({ ...part, attachment: { ...part.attachment, mount: { ...part.attachment.mount, position: part.attachment.mount.position.map((value) => value / 1000) } } })) };
  assert.equal(RodBacterium.misfit(micro, choice.params), null);
  const inMicrons = new RodBacterium({ params: choice.params, bindings: [micro] });
  near([inMicrons.span, inMicrons.thread.length, inMicrons.thread.radius * 2000], [2.5, 7.5, 30], 1e-9);
  near(inMicrons.forms[0].shells.map((shell) => shell.gap * inMicrons.forms[0].unit * 1000), [wall, outer], 1e-9);
  // What it says of itself: each size with where it comes from, and each choice no source settles.
  const says = model.says();
  assert.equal(says.label, "E. coli, a rod-shaped bacterium with flagella");
  assert.match(says.sizes.find(([name]) => name === "The rod")[1], /^2,500 nm long and 1,000 nm across: the run's own capsule, taken as the cell membrane\. The file of E\. coli draws its cell 2\.5 µm long and 1 µm across \(Volkmer and Heinemann 2011;/);
  assert.match(says.sizes.find(([name]) => name === "Its envelope")[1], /^The wall 15\.4 nm outside the cell membrane and the outer membrane 27\.3 nm outside the cell membrane, each where the file measures it \(Matias and others 2003\)\.$/);
  assert.match(says.sizes.find(([name]) => name === "Its flagella")[1], /^5 threads, one for each turning part of the run \(the file gives 1 to 5 on a cell\), each 7,500 nm long and 30 nm wide: the middle of the 5 to 10 µm and 20 to 40 nm the file gives/);
  assert.equal(says.choices.length, 4);
  assert.ok(says.sources.length >= 8 && says.sources.every((source) => FILE.sources[source.id]?.text === source.text), "every source is one of the file's own");
  model.dispose();
  inMicrons.dispose();
});

test("a part turns by its recorded phase and no more: each thread stands in its turning part's frame as the reader composes it", async () => {
  // Bound by the convention (every shape of a bound entity stands for nothing drawn), as a run that lists no entries is.
  const rod = await open("moving-rod", "rates-1"), choice = bodyChoice(ID, SCENE.species), bindings = [bindByConvention(rod)];
  const scale = 0.002, origin = [40000, -20000, 5000];
  // The rigid helix, the way back (section 19.7): each thread one form along +y, held point by point to the fixture's rule.
  const body = new BodyScene(rod, choice, bindings, { threads: "rigid" }), scene = new ArmScene(rod, { scale, colours: COLOURS, body });
  const model = body.model;
  // The shapes the package declares for the rod and its parts are not drawn; their places are still read.
  assert.equal(scene.forms.size, 0);
  assert.equal(scene.rings.length + scene.bodies.length, 0);
  assert.deepEqual([...scene.modelled], new Array(12).fill(1));
  // Every thread is one form, built along +y from its foot (`threadLine`), and stands in its own thread's frame
  // (`threadMatrix`): its mount's coordinates turned so that +y is the way the thread leaves the rod.
  const up = (k) => new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), model.out[k]);
  /** A point of thread k (given along +y from its foot) in the picture, as the model draws it now. */
  const drawn = (k, point) => point.clone().applyMatrix4(model.threadMatrix(k)).toArray();
  /** The same point by the fixture's rule: in the mount's coordinates, then the rod's pose, the mount, the turn by the phase about the mount's +z. */
  const wanted = (k, point, n, phase) => {
    const { position, turn } = rodAt(n), mount = mountOf(k);
    const inRod = point.clone().applyQuaternion(up(k)).applyAxisAngle(new T.Vector3(0, 0, 1), phase).applyQuaternion(new T.Quaternion(...mount.orientation)).add(new T.Vector3(...mount.position));
    return inRod.applyQuaternion(turn).add(new T.Vector3(...position)).sub(new T.Vector3(...origin)).multiplyScalar(scale).toArray();
  };
  // A point off each thread's axis: where its helix has opened, a quarter turn of its winding out.
  const points = [0, 1, 2, 3, 4].map(() => model.threadLine.points[6]);
  assert.ok(points.every((point) => point.clone().cross(new T.Vector3(0, 1, 0)).length() > 20), "each point stands off its thread's axis");
  for (const n of [0, 1, 5, 64]) {
    await rod.prepare(n * DT);
    assert.equal(scene.place(n * DT, "at", origin), 0);
    near([...model.bodyAt], [200 * n * scale, 0, 0], 1e-9);
    for (let k = 0; k < 5; k += 1) near(drawn(k, points[k]), wanted(k, points[k], n, (2 * Math.PI * (12 + k) * n) / 16), 1e-6);
  }
  // One step on, part 0 has turned three quarters of a turn and part 4 a whole turn: its thread stands where it stood, in the rod's frame.
  // Between two saved samples the phase is the track's own interpolation and nothing more: at step 2.5, part 2 at (14/16)(2.5) of a turn.
  await rod.prepare(2.5 * DT);
  scene.place(2.5 * DT, "at", origin);
  const half = rodAt(2.5);
  near([...model.bodyAt], [500 * scale, 0, 0], 1e-9);
  near(drawn(2, points[2]), wanted(2, points[2], 2.5, (2 * Math.PI * 14 * 2.5) / 16), 1e-6);
  assert.ok(half.position[0] === START[0] + 500);
  // Placed twice at one time, nothing has moved on: no clock of the model's own turns anything.
  const once = drawn(3, points[3]);
  scene.place(2.5 * DT, "at", origin);
  assert.deepEqual(drawn(3, points[3]), once);
  // A part recorded as turning the other way turns the other way: part 1 from step 96 on, by 13/16 of a turn a step back.
  // The rod has by then moved for 96 steps and stands, turning about the world's +z: its pose is read, not written again here.
  const reversed = [];
  for (const n of [96, 97]) {
    await rod.prepare(n * DT);
    scene.place(n * DT, "at", origin);
    // The thread's turn about its own axis: the angle of its +x about the mount's +z, seen in the mount's own frame
    // (the body's turn and the mount's undone).
    const local = new T.Vector3(1, 0, 0).transformDirection(model.threadMatrix(1)).applyQuaternion(new T.Quaternion(...model.bodyTurn.subarray(0, 4)).invert()).applyQuaternion(new T.Quaternion(...mountOf(1).orientation).invert());
    reversed.push(Math.atan2(local.y, local.x));
  }
  const turned = (((reversed[1] - reversed[0]) / (2 * Math.PI)) % 1 + 1) % 1;
  near([turned], [1 - 13 / 16], 1e-6);
  // Its recorded state is then "reverse", and its thread takes that tone; the others keep the tone of "forward".
  body.setPalette({ dark: false });
  scene.place(97 * DT, "at", origin);
  model.setLevel(0);
  scene.place(97 * DT, "at", origin);
  // Each thread's tone is its own instance's (the lines' one form, `tints`): the state's colour as a tone over the thread's
  // own grey, half of each (VIEWER_AND_PACKAGER.md, section 19.12), never a repaint; the key's tones are the same.
  // Planted: the state's full colour (a repaint), found.
  const tone = (k) => `#${new T.Color().setRGB(...model.tints.array.subarray(3 * k, 3 * k + 3)).getHexString(T.SRGBColorSpace)}`;
  const toned = (hex) => `#${new T.Color(hex).lerp(body.ghost, 1 - STATE_TONE).getHexString(T.SRGBColorSpace)}`;
  const forward = toned(CATEGORY.light[0]), reverse = toned(CATEGORY.light[1]);
  assert.deepEqual([0, 1, 2, 3, 4].map(tone), [forward, reverse, forward, forward, forward]);
  assert.deepEqual(stateKey([{ text: "forward", colour: CATEGORY.light[0] }], body.ghost).map((step) => `#${new T.Color(step.colour).getHexString(T.SRGBColorSpace)}`), [forward]);
  body.stateTone = 1;
  scene.place(97 * DT, "at", origin);
  assert.equal(tone(1), CATEGORY.light[1], "planted: the state's full colour, a repaint");
  assert.notEqual(tone(1), reverse, "planted: a repaint, found");
  body.stateTone = STATE_TONE;
  scene.place(97 * DT, "at", origin);
  // Too fast to follow, by the view's own word for the part's frame: the thread is not drawn, and what it sweeps is.
  scene.setSharpness("part-2-frame", 0);
  scene.place(97 * DT, "at", origin);
  assert.deepEqual([model.threadDrawn(2), body.swept[2].mesh.visible, model.threadDrawn(3), body.swept[3].mesh.visible], [false, true, true, false]);
  // What a thread sweeps: the ring its helix passes through, 200 nm from its axis and 15 thick, from the mount to its tip.
  const swept = model.sweptOf(2).loops[0];
  near([Math.max(...swept.map(([r]) => r)), Math.max(...swept.map(([, h]) => Math.abs(h))), swept[0][0]], [215, 7500, 15], 1e-9);
  scene.setSharpness("part-2-frame", 1);
  scene.place(97 * DT, "at", origin);
  assert.deepEqual([model.threadDrawn(2), body.swept[2].mesh.visible], [true, false], "sharp again: a pause is no motion");
  // A press finds a thread by the room it turns in, which draws nothing, at every level: here far off, where a thread is
  // a line. A ray across thread 3, 3,000 nm along it, from three of that room's widths away, meets it first, and it
  // names the run's own part: the rooms are one form, the thread its instance.
  scene.group.updateMatrixWorld(true);
  const on = new T.Vector3(0, 3000, 0).applyMatrix4(model.threadMatrix(3)), along = new T.Vector3(0, 1, 0).transformDirection(model.threadMatrix(3));
  const across = new T.Vector3().crossVectors(along, Math.abs(along.z) < 0.9 ? new T.Vector3(0, 0, 1) : new T.Vector3(1, 0, 0)).normalize();
  const hits = new T.Raycaster(on.clone().addScaledVector(across, 3 * 215 * scale), across.clone().negate()).intersectObject(scene.group, true);
  assert.ok(hits.length > 0 && hits[0].object === model.rooms && hits[0].instanceId === 3 && hits[0].object.userData.pick(hits[0]) === "spatial:rates-1:part-3", "the thread's own part");
  assert.ok(model.rooms.material.colorWrite === false, "it draws nothing");
  // A mount the run records is not moved: every foot stands on its mount, and the model's move is exactly nothing.
  assert.deepEqual([[...model.shift].every((value) => value === 0), [...model.moved], [0, 1, 2, 3, 4].map((k) => model.footMoved(k))], [true, [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]);
  assert.throws(() => model.moveFoot(0, 0, 500, 0), /the mount of “part-0” is stated: its foot is not moved/);
  assert.equal(model.says().mounts, null);
  scene.dispose();
  body.dispose();

  // A mount the run declares an illustration (the fixture schematic-mounts: the same rod and the same angles, each
  // mount on a ring 525 nm beyond the centre of the rod's rear cap, turning about the rod's -x). The model puts each
  // thread's foot at the point of the rod's surface nearest the declared mount, written here by hand: 500 nm from the
  // cap's centre (-750, 0, 0) towards the mount 725 nm from it, so (-750 - 10,500/29, (10,000/29) cos a,
  // (10,000/29) sin a) for part k at a = 72 k degrees, 225 nm from the mount. The thread is turned by the recorded
  // phase about the axis through that foot, and no more; the foot's drum and what the thread sweeps stand there too.
  const loose = await open("schematic-mounts", "rates-1"), placed = new BodyScene(loose, choice, [bindByConvention(loose)], { threads: "rigid" }), other = new ArmScene(loose, { scale, colours: COLOURS, body: placed }), moved = placed.model;
  const round = (k) => (2 * Math.PI * k) / 5;
  const footOf = (k) => [-750 - 10500 / 29, (10000 / 29) * Math.cos(round(k)), (10000 / 29) * Math.sin(round(k))];
  for (let k = 0; k < 5; k += 1) {
    near([...moved.feet.subarray(3 * k, 3 * k + 3)], footOf(k), 1e-9);
    near([moved.footMoved(k)], [225], 1e-9);
    near(new T.Vector3().setFromMatrixPosition(new T.Matrix4().fromArray(moved.footLocal, 16 * k)).toArray(), footOf(k), 1e-9); // the drum's foot
    near(moved.out[k].toArray(), [0, 0, 1], 1e-12); // along its axis, on the side that faces away from the rod: the rod's -x
  }
  near([moved.reach], [Math.hypot(750 + 10500 / 29, 10000 / 29) + 7500 + 200], 1e-9);
  /** A point of thread k in the picture by the fixture's rule, its foot where the model's rule puts it. */
  const wantedAt = (k, point, n, phase) => {
    const { position, turn } = rodAt(n);
    const inRod = point.clone().applyQuaternion(new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), moved.out[k])).applyAxisAngle(new T.Vector3(0, 0, 1), phase).applyQuaternion(new T.Quaternion(0, -S, 0, S)).add(new T.Vector3(...footOf(k)));
    return inRod.applyQuaternion(turn).add(new T.Vector3(...position)).sub(new T.Vector3(...origin)).multiplyScalar(scale).toArray();
  };
  const offAxis = [0, 1, 2, 3, 4].map(() => moved.threadLine.points[6]);
  for (const n of [0, 5, 64]) {
    await loose.prepare(n * DT);
    other.place(n * DT, "at", origin);
    for (let k = 0; k < 5; k += 1) {
      near(offAxis[k].clone().applyMatrix4(moved.threadMatrix(k)).toArray(), wantedAt(k, offAxis[k], n, (2 * Math.PI * (12 + k) * n) / 16), 1e-6);
      near(new T.Vector3().applyMatrix4(moved.threadMatrix(k)).toArray(), wantedAt(k, new T.Vector3(), n, 0), 1e-6); // the foot itself
    }
  }
  // What a thread sweeps stands at the same foot: placed by the view's own rule about the package's axis, there.
  other.setSharpness("part-1-frame", 0);
  other.place(64 * DT, "at", origin);
  assert.ok(placed.swept[1].mesh.visible);
  near(placed.swept[1].mesh.position.toArray(), wantedAt(1, new T.Vector3(), 64, 0), 1e-6);
  // What the model says of it: in a line for the legend, among the picture's choices, and for the part's own panel.
  const told = moved.says();
  assert.equal(told.mounts, "The run's mounts are schematic: the model puts each such thread's foot on the rod's surface, at the point nearest its mount.");
  assert.equal(told.choices.length, 5);
  assert.match(told.choices[4], /^The run declares the mounts of its turning parts as illustrations: it records that each such part turns and by how much, and not where the part stands on the rod\. The model puts each such thread's foot at the point of the rod's surface nearest the mount the run declares, .* A mount the run records is never moved\.$/);
  assert.equal(moved.footSays(2), "The run declares this part's mount an illustration: it does not record where the part stands on the rod. The model puts its thread's foot at the point of the rod's surface nearest that mount, 225 nm from it. Kept in the middle, the picture still centres on the mount the run declares; and nothing is measured to this part, since the run records no place for it.");
  other.dispose();
  placed.dispose();
});

test("the levels of detail follow the body's size on the screen: a silhouette, the whole cell with its threads as lines, then as tubes; a model with a machine to show has one level more", async () => {
  // The rigid helix, the way back (section 19.7), whose objects this counts; the threads' forms add theirs (flagella_forms.test.mjs).
  const rod = await open("moving-rod", "rates-1"), choice = bodyChoice(ID, SCENE.species), bindings = [bindByConvention(rod)], model = new RodBacterium({ params: choice.params, bindings, threads: "rigid" });
  // The fourth, the machine at each foot, is shown only where a body has one to show (tests/spatial_body_models.test.mjs):
  // a run bound by the convention names no organism, so it never asks for it, however near.
  assert.deepEqual(RodBacterium.levels.map((level) => [level.id, [...level.layers]]), [["far", ["silhouette", "lines"]], ["whole", ["whole", "lines"]], ["near", ["whole", "tubes"]], ["motor", ["whole", "tubes", "motors"]]]);
  // `pixels` is how many pixels one nanometre covers: the rod is 2,500 nm long.
  const at = (bodyPixels) => model.levelFor(bodyPixels / 2500);
  assert.deepEqual([20, 30, 45, 120, 150, 9000, 9e9].map(at), [0, 0, 1, 1, 2, 2, 2]);
  // The next model, or this one's next level, is a class and its table: a kind of body with a machine 60 nm across at a
  // part's foot is shown closer from where that machine covers 30 pixels, by the parent's own rule and no new branch.
  class WithMachine extends BodyModel {
    static levels = [{ id: "far", layers: ["silhouette"] }, { id: "near", layers: ["whole"], from: { body: 100 } }, { id: "close", layers: ["whole", "machines"], from: { machine: 30 } }];
    built = [];
    get span() {
      return 2500;
    }
    get machineSpan() {
      return 60;
    }
    buildLayer(name) {
      this.built.push(name);
    }
  }
  const other = new WithMachine({ params: {}, bindings });
  assert.deepEqual([50, 200, 1200, 1500].map((bodyPixels) => other.levelFor(bodyPixels / 2500)), [0, 1, 1, 2], "a machine 60 nm across covers 36 pixels where the body covers 1,500: clearly past its 30");
  other.setLevel(2);
  assert.deepEqual([other.levelId, other.built], ["close", ["whole", "machines"]], "only the layers of the level shown are built");
  other.dispose();
  // In a view with a stage, a level not built yet is built after the frame that first wants it and not in it: that
  // frame is drawn with the level the model had (its first, where it had none), and the lens is not at rest meanwhile.
  // The stand-in model again, which builds nothing: what is seen is the order of things.
  let frames = 0;
  const stage = { afterRender: new Set(), invalidate: () => (frames += 1) }, bodies = new BodyChoice({ stage, arms: [], built: true });
  // (A camera that sees the body: a body off the screen asks for no level, BodyScene.fit.)
  const slow = new BodyScene(rod, { model: WithMachine, params: {} }, bindings), seen = { view: { camera: new T.PerspectiveCamera(50, 1, 0.1, 100), height: 800 }, group: new T.Group(), scale: 1, pixelsPerUnit: () => 200 / 2500 };
  seen.view.camera.position.z = 5;
  seen.view.camera.updateMatrixWorld();
  slow.later = (owing) => bodies.owe(owing);
  // Its one body placed, as `apply` leaves it.
  slow.model.bodyShown[0] = 1;
  slow.model.root.visible = true;
  slow.fit(seen);
  assert.deepEqual([slow.model.levelId, slow.model.built, bodies.owing, stage.afterRender.size, frames], ["far", ["silhouette"], true, 1, 1], "the frame that first wants the nearer level is drawn with the first, and a frame is asked for");
  slow.fit(seen);
  assert.deepEqual([slow.model.levelId, stage.afterRender.size], ["far", 1], "asked again in the same frame, it still waits");
  for (const drawn of [...stage.afterRender]) drawn(); // that frame is drawn
  assert.deepEqual([slow.model.levelId, bodies.owing, stage.afterRender.size], ["far", true, 0], "not built in the frame's own task");
  const ended = async () => { for (let n = 0; n < 200 && (bodies.owing || bodies.building); n += 1) await new Promise((resolve) => setTimeout(resolve, 5)); };
  await ended();
  assert.deepEqual([slow.model.levelId, slow.model.built, bodies.owing, frames], ["near", ["silhouette", "whole"], false, 2], "built in a task of its own, shown, and one more frame asked for, to draw it");
  // A run's check waits while it is built, and until the frame that draws it (BodyChoice.forming; spatial_checks.js, `stands`).
  const forming = [bodies.forming];
  for (const drawn of [...stage.afterRender]) drawn();
  assert.deepEqual([...forming, bodies.forming, stage.afterRender.size], [true, false, 0]);
  // And the body drawn at it in that frame, with the camera and the time still (nothing judges the levels again).
  assert.equal(slow.model.bodyLevel[0], slow.model.level, "the body at the level it asked for once it is built");
  slow.fit(seen);
  assert.deepEqual([slow.model.levelId, bodies.owing], ["near", false], "a level that is built is shown at once");
  // Without a view to build it later (a scene made alone), a level is built where it is first wanted.
  const alone = new BodyScene(rod, { model: WithMachine, params: {} }, bindings);
  alone.model.bodyShown[0] = 1;
  alone.model.root.visible = true;
  alone.fit(seen);
  assert.equal(alone.model.levelId, "near");
  // A layer that gives its work in pieces (BodyModel.buildNext): as many a task as its slice has room for (here none: a piece
  // a task), the page free between them, and nothing of the level shown, nor the lens at rest, before the last; a scene let go
  // half built is owed no more, and builds no more.
  const { slice } = BodyChoice;
  assert.equal(slice, 8);
  BodyChoice.slice = 0;
  class InPieces extends WithMachine {
    *buildLayer(name) {
      for (const k of name === "whole" ? [1, 2, 3] : [0]) {
        this.built.push(`${name} ${k}`);
        yield;
      }
    }
  }
  const inPieces = () => {
    const made = new BodyScene(rod, { model: InPieces, params: {} }, bindings);
    made.later = (owing) => bodies.owe(owing);
    made.model.bodyShown[0] = 1;
    made.model.root.visible = true;
    bodies.scenes.set(rod, made);
    made.fit(seen);
    for (const drawn of [...stage.afterRender]) drawn();
    return made;
  };
  // Seen a little smaller meanwhile, within the give of the level it asked for (100 pixels, less a tenth): the level is still
  // asked for, as it is of a body drawn at it already.
  const smaller = { ...seen, pixelsPerUnit: () => 95 / 2500 };
  // What is done as each turn begins: turns are given by messages, and Node may bring several before its next timer.
  const before = (work) => (bodies.build = function () { work(); return BodyChoice.prototype.build.call(this); });
  const pieces = inPieces(), steps = [];
  before(() => {
    pieces.fit(smaller); // a frame drawn between two pieces asks again, and starts nothing twice
    steps.push([pieces.model.levelId, pieces.model.built.length - 1]);
  });
  await ended();
  assert.deepEqual(steps, [["far", 0], ["far", 1], ["far", 2], ["far", 3]], "a piece a task, the first level drawn until all are built");
  assert.deepEqual([pieces.model.levelId, pieces.model.bodyLevel[0], pieces.model.built, bodies.owing], ["near", 1, ["silhouette 0", "whole 1", "whole 2", "whole 3"], false], "then shown at once");
  bodies.drop(rod);
  const left = inPieces();
  let turn = 0;
  before(() => (turn += 1) === 2 && bodies.drop(rod));
  await ended();
  assert.deepEqual([left.model.built.length, bodies.owing, bodies.building, turn], [2, false, null, 2], "let go with one piece of three built: the lens owes nothing, and no turn is to come");
  delete bodies.build;
  BodyChoice.slice = 1000;
  const quick = inPieces();
  await ended();
  assert.deepEqual([quick.model.levelId, quick.model.built.length, bodies.owing], ["near", 4, false], "small pieces: as many a task as there is room for");
  bodies.drop(rod);
  BodyChoice.slice = slice;
  // Built where it stands (no view to build it later), whole at once, whatever was built of it before.
  const once = new InPieces({ params: {}, bindings });
  once.setLevel(0);
  assert.deepEqual([once.buildNext(1), once.has(1), once.levelId], [false, false, "far"]);
  once.setLevel(1);
  assert.deepEqual([once.has(1), once.levelId, once.built.length], [true, "near", 4]);
  once.dispose();
  for (const made of [slow, alone]) made.dispose();
  bodies.dispose();
  // Nothing is built before it is shown, and a level shown keeps its place until the size is clearly another's.
  const meshes = () => {
    let count = 0;
    model.root.traverse((object) => (object.isMesh || object.isLine) && (count += 1));
    return count;
  };
  assert.equal(meshes(), 0);
  model.setLevel(at(30));
  assert.deepEqual([model.levelId, meshes()], ["far", 5], "one silhouette, one line for all five threads, and one form each that a press chooses the rod, each of the five threads and the picture's own parts by");
  // Its tone (VIEWER_AND_PACKAGER.md, section 19.12): lit as the cell is, in the colour found so that it comes to what a
  // whole cell comes to on the screen just above the size where the level changes (FAR_TONE, measured), in each theme,
  // not the membrane's teal. Planted: the membrane's teal, found.
  const farTones = () => {
    const found = [];
    model.layer("silhouette").traverse((object) => object.isMesh && !(object.material.colorWrite === false) && found.push(object.material.isMeshStandardMaterial ? `#${object.material.color.getHexString(T.SRGBColorSpace)}` : null));
    return found;
  };
  assert.deepEqual(farTones(), [FAR_TONE.light], "a far body in the tone a whole cell comes to on the screen");
  model.setPalette({ ...model.palette, dark: false, bioMembrane: "#2fb3a3", ghost: "#8a94a0" });
  assert.deepEqual(farTones(), [FAR_TONE.light], "kept as the page's colours are set again");
  model.setPalette({ ...model.palette, dark: true, bioMembrane: "#2aa596", ghost: "#8a94a0" });
  assert.deepEqual(farTones(), [FAR_TONE.dark], "the dark theme's");
  model.setPalette({ ...model.palette, dark: false });
  model.layer("silhouette").traverse((object) => object.isMesh && object.material.color.set("#2fb3a0"));
  assert.notDeepEqual(farTones(), [FAR_TONE.light], "planted: the membrane's teal, found");
  model.setLevel(at(45));
  assert.equal(model.levelId, "whole");
  assert.equal(at(34), 1, "just under the level's size, it holds");
  assert.equal(at(30), 0);
  model.dispose();
});

// What an opening builds, counted and not timed: each form of cell (bodies of one length and width) once, in small pieces, and
// of each of its drawings one set of the pieces' matrices and colours, however many bodies of that form are drawn whole. And
// what is let go gives back all it put on the graphics card, half built or whole.
test("bodies of several lengths are built a form at a time, each form's pieces placed once for all its bodies, and let go whole", async () => {
  const rod = await open("moving-rod", "rates-1"), choice = bodyChoice(ID, SCENE.species), own = bindByConvention(rod), capsule = own.body.capsule;
  // Five bodies of three lengths: two forms of two bodies, and one of one.
  const bindings = [1, 1.1, 1, 1.2, 1.1].map((times) => ({ ...own, body: { ...own.body, capsule: { ...capsule, length: capsule.length * times } } })), model = new RodBacterium({ params: choice.params, bindings });
  const whole = () => model.layers.get("whole").groups[0], disposed = new Set(), hears = (item) => (item.addEventListener("dispose", () => disposed.add(item)), item);
  model.setLevel(0);
  const built = [], drawings = () => model.forms.map((form) => form.wholeSets.map((set) => set.length)), sum = () => drawings().flat().reduce((a, b) => a + b, 0);
  let before = 0, most = 0, pieces = 0;
  for (; !model.buildNext(1) && pieces < 999; pieces += 1) {
    most = Math.max(most, sum() - before);
    before = sum();
    const now = JSON.stringify([model.levelId, whole().visible, drawings().map((form) => form.some(Boolean))]);
    if (now !== built.at(-1)) built.push(now);
  }
  assert.deepEqual(built.map((now) => JSON.parse(now)), [0, 1, 2, 3].map((n) => ["far", false, [n > 0, n > 1, n > 2]]), "a form after another, none shown");
  // One part of one body's cell a piece, in each of its drawings (detailOf: four at most). A whole form was one piece, tens of them.
  assert.ok(most <= 4 && pieces > 100, `${most} drawings in one piece, ${pieces} pieces`);
  model.setLevel(1);
  assert.deepEqual([model.levelId, whole().visible], ["whole", true]);
  // The threads' centrelines in the bundle, once the motors are read: three.js's own way of a point asked for none (30,060 before).
  const curve = T.CatmullRomCurve3.prototype, plain = curve.getPoint;
  let points = 0;
  curve.getPoint = function (...given) {
    points += 1;
    return plain.apply(this, given);
  };
  try {
    model.goLive();
  } finally {
    curve.getPoint = plain;
  }
  assert.deepEqual([model.formsLive, points], [true, 0]);
  // Each drawing of a form's second body reads the matrices and the colours of its first's, and its faces: nothing sent twice.
  const sharing = (form) => form.wholeSets[1].map((mesh, k) => [mesh.instanceMatrix === form.wholeSets[0][k].instanceMatrix, mesh.instanceColor === form.wholeSets[0][k].instanceColor, mesh.geometry.attributes.position === form.wholeSets[0][k].geometry.attributes.position]);
  for (const form of model.forms.slice(0, 2)) assert.ok(sharing(form).length > 8 && sharing(form).flat().every(Boolean), "one set for the form");
  const drawn = (slot, held) => manyOf(new T.InstancedMesh(new T.BoxGeometry(), new T.MeshStandardMaterial(), 3), new T.Matrix4(), model.forms[0].wholePlacings, slot, held);
  assert.ok(drawn(1).instanceMatrix !== drawn(0).instanceMatrix, "planted: a drawing made with none before it to read, found");
  // Let go: every instanced mesh, and every texture of placings, by its own word (three.js frees each when it hears it).
  const meshes = [], placings = Object.values(model).filter((item) => item instanceof Placings).concat(model.forms.flatMap((form) => [form.placings, form.wholePlacings]));
  model.root.traverse((object) => object.isInstancedMesh && meshes.push(hears(object)));
  for (const item of placings) hears(item.texture);
  model.dispose();
  assert.ok(meshes.length > 50 && placings.length > 8, `${meshes.length} meshes, ${placings.length} textures`);
  assert.deepEqual([meshes.filter((item) => !disposed.has(item)).length, placings.filter((item) => !disposed.has(item.texture)).length], [0, 0], "nothing left for the browser to clear");
  // Left half built, the same, wherever it stopped: in the first form's own parts, between two drawings of a body's cell, and past the first form.
  for (const [pieces, least] of [[20, 1], [60, 20], [100, 50]]) {
    const half = new RodBacterium({ params: choice.params, bindings }), some = [];
    half.setLevel(0);
    for (let k = 0; k < pieces; k += 1) half.buildNext(1);
    half.root.traverse((object) => object.isInstancedMesh && some.push(hears(object), hears(object.geometry)));
    half.dispose();
    assert.ok(!half.has(1) && some.length >= least && some.every((item) => disposed.has(item)), `a model let go after ${pieces} pieces, ${some.length} things made`);
  }
});

test("many turning parts: 96 of them placed for a frame with nothing made, and a frame's cost that of the parts alone", () => {
  // A run built here, with no fixture: a rod 2,500 nm long and 1,000 across whose pose and whose parts' frames the
  // reader gives in objects made once, so that what is seen is the model's and the view's own work. 96 parts stand
  // round the rod's straight side, each turning about the way out of it. Every other one has a mount the run declares
  // an illustration, 200 nm off the rod's surface: the model moves each such foot onto the surface, and at each frame
  // turns that move with the rod. About a second, without a browser.
  const N = 96, IDENTITY = [0, 0, 0, 1];
  const frames = new Map([["rod-frame", { sound: true, frame: { frame_id: "rod-frame", parent_frame_id: "world", pose_track_id: "rod-pose" } }]]);
  const entities = new Map([["rod-0", { id: "rod-0", label: "Rod", frame_id: "rod-frame", lifetime: { birth_s: null, death_s: null } }]]);
  const shapes = new Map([["rod-shape", { representation_id: "rod-shape", entity_id: "rod-0", frame_id: "rod-frame", kind: "capsule", axis: [1, 0, 0], length: 1500, radius: 500, origin: { kind: "simulated" } }]]);
  const tracks = new Map([["rod-pose", { id: "rod-pose", kind: "rigid_pose", entities: ["rod-0"], declared: { origin: { kind: "simulated" } } }]]);
  const poses = new Map([["rod-frame", { available: true, position: [0, 0, 0], orientation: [...IDENTITY] }]]);
  for (let n = 0; n < N; n += 1) {
    const around = (2 * Math.PI * n) / 12, along = -700 + 200 * Math.floor(n / 12), normal = new T.Vector3(0, Math.cos(around), Math.sin(around));
    const out = n % 2 ? 700 : 500; // an odd part's mount is schematic, and stands off the rod
    const mount = { position: [along, out * normal.y, out * normal.z], orientation: new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 0, 1), normal).toArray() };
    frames.set(`part-${n}-frame`, { sound: true, frame: { frame_id: `part-${n}-frame`, parent_frame_id: "rod-frame", origin: { kind: n % 2 ? "illustrative" : "simulated" }, phase_attachment: { track_id: `part-${n}-phase`, axis_in_mount: [0, 0, 1], mount, rest: { position: [0, 0, 0], orientation: [...IDENTITY] } } } });
    entities.set(`part-${n}`, { id: `part-${n}`, label: `Part ${n}`, frame_id: `part-${n}-frame`, lifetime: { birth_s: null, death_s: null } });
    tracks.set(`part-${n}-phase`, { id: `part-${n}-phase`, kind: "phase", entities: [`part-${n}`], declared: { origin: { kind: "simulated" } } });
    poses.set(`part-${n}-frame`, { available: true, position: [...mount.position], orientation: [...mount.orientation] });
  }
  let asked = 0;
  const run = {
    id: "many",
    view: { coordinates: { length_unit: "nm" }, domains: [] },
    frames, entities, shapes, tracks,
    alive: () => true,
    frame(id, time) {
      asked += 1;
      const pose = poses.get(id);
      if (id === "rod-frame") pose.position[0] = 1000 * time;
      else pose.position[0] = frames.get(id).frame.phase_attachment.mount.position[0] + 1000 * time;
      return pose;
    },
    sample: () => ({ status: "unavailable" }),
  };
  const choice = bodyChoice(ID, SCENE.species), binding = bindByConvention(run);
  assert.equal(binding.turning.length, N);
  assert.equal(RodBacterium.misfit(binding, choice.params), null);
  const body = new BodyScene(run, choice, [binding]), scene = new ArmScene(run, { scale: 0.001, colours: COLOURS, body }), model = body.model;
  assert.deepEqual([...model.moved], Array.from({ length: N }, (_, n) => n % 2), "every other foot is the model's to place");
  near(Array.from({ length: N }, (_, n) => model.footMoved(n)), Array.from({ length: N }, (_, n) => (n % 2 ? 200 : 0)), 1e-9);
  model.setLevel(2);
  scene.place(0);
  const objects = () => {
    let count = 0;
    scene.group.traverse(() => (count += 1));
    return count;
  };
  // What a frame writes into: the ports' arrays, the matrices composed, the rows of placings and of colour each thread's
  // instance is drawn by, the swept forms, the scene's and the body's scratch.
  const held = () => [model.bodyAt, model.bodyTurn, model.partAt, model.partTurn, model.partShown, model.feet, model.shift, model.moved, model.bodyMatrices, model.partMatrices, model.threads.data, model.footings.data, model.forms[0].placings.data, model.rooms.instanceMatrix.array, model.tints.array, model.shares.array, model.scratch, body.at, body.colour, body.rgb, body.ask, body.swept, scene.frameSlots, ...body.swept.map((swept) => swept.mesh.geometry)];
  const before = held(), count = objects();
  asked = 0;
  const FRAMES = 120, began = performance.now();
  for (let k = 1; k <= FRAMES; k += 1) scene.place(k / 60);
  const each = (performance.now() - began) / FRAMES;
  assert.ok(held().every((item, k) => item === before[k]), "the arrays, the matrices and the scratch are the ones it was made with");
  assert.equal(objects(), count, "placing adds no object to the picture");
  assert.equal(asked, FRAMES * (N + 1), "one frame read for the rod and one for each part, at each frame, and no more");
  near([model.bodyAt[0], model.partAt[0]], [2 * 1000 * 0.001, (2 * 1000 - 700) * 0.001], 1e-9); // at 2 s
  // A foot the model moved is drawn that much from where the reader puts its part's frame, the move turned with the rod
  // (here not turned at all): part 1, round the rod by a twelfth of a turn, 200 nm nearer the rod's axis.
  near(new T.Vector3().setFromMatrixPosition(model.partMatrix(1)).toArray(), [(2 * 1000 - 700) * 0.001, 500 * Math.cos(Math.PI / 6) * 0.001, 500 * Math.sin(Math.PI / 6) * 0.001], 1e-9);
  near(new T.Vector3().setFromMatrixPosition(model.partMatrix(0)).toArray(), [(2 * 1000 - 700) * 0.001, 500 * 0.001, 0], 1e-9);
  console.log(`# a body with ${N} turning parts: placed in ${each.toFixed(3)} ms a frame over ${FRAMES} frames (${N + 1} frames read, ${N + 1} matrices composed and ${N / 2} moved feet turned with the rod, and the rows of placings written, each), without a browser`);
  // The model's own share, with the reader's answers already in its arrays.
  const alone = performance.now();
  for (let k = 0; k < 1000; k += 1) model.apply(0.001);
  console.log(`# its matrices alone: ${((performance.now() - alone) / 1000).toFixed(4)} ms a frame`);
  scene.dispose();
  body.dispose();
});

test("in the view: “Drawn as” offers a model that fits and says why another does not; the choice is kept in the middle, to scale, with its words; and a quantity of the body tints its envelope", async () => {
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "moving-rod")), document: null, species: SCENE.species }));
  // Every package opens with the run's own recorded shapes, and the legend is the one it had.
  assert.deepEqual([lens.bodies.id, lens.follow, lens.scale === lens.whole], [null, null, true]);
  const plain = JSON.stringify(lens.chrome().legend);
  assert.ok(!plain.includes(ILLUSTRATION) || !plain.includes("model"));
  assert.deepEqual(lens.bodies.choices(), [{ id: ID, label: "E. coli, a rod-shaped bacterium with flagella", offered: true, why: null }]);
  let addressed = 0;
  lens.onAddress = () => (addressed += 1);
  lens.setBody(ID);
  assert.equal(addressed, 1, "the page's address is told");
  // Both arms are drawn with the model; the rod is kept in the middle, and the picture is fitted to the model: it reaches 3.2 units.
  assert.deepEqual([lens.bodies.id, lens.follow, lens.arms.map((arm) => arm.scene.body.model.constructor.id)], [ID, "rod-0", ["rod-bacterium", "rod-bacterium"]]);
  const reach = lens.arms[0].scene.body.model.reach;
  near([lens.scale * reach], [3.2], 1e-9);
  assert.ok(lens.scale > lens.whole, "larger than when the whole path is fitted");
  assert.equal(lens.scaleInfo().note, "centred on the part kept in the middle");
  // The legend: that it is an illustration and whose model, what is the run's, that the run's shapes are a press away,
  // the key to the recorded state's tones, and still that the numbers are invented. The note that stays in the
  // legend's view keeps to the marks, so that the model's key above it has its room; the rest stands in `more`, which
  // scrolls with the keys.
  const legend = lens.chrome().legend;
  // The run's entry names the one shape the model stands in place of (BODY_MODELS.md, point 7): the turning parts' own
  // pointers and marks stay drawn, and keep their keys after the model's.
  // (`held`: kept in view at the foot of a wide window's column, legend.js.)
  assert.deepEqual(legend.items[0], { label: "The viewer's model of E. coli: an illustration of the form, not recorded by the run", swatch: "sp-model", passive: true, held: "said" });
  assert.ok(legend.items.slice(1).every((item) => ["sp-context", "sp-mark"].includes(item.swatch)), JSON.stringify(legend.items));
  assert.equal(legend.note.text, "Invented numbers · no run of Cells' engine. The body's form is the viewer's model of E. coli, an illustration; where it is and how it moves is the run's. The run's own recorded shapes are a press away: “Drawn as” on the card.");
  assert.ok(legend.note.more.startsWith("The viewer's model of E. coli, a rod-shaped bacterium with flagella: the cell its Scope view draws, whole and to scale. The run records"), legend.note.more);
  assert.ok(!/schematic/.test(JSON.stringify(legend)), "its mounts are recorded: nothing is said of schematic ones");
  assert.match(legend.note.more, /The run records where the rod is and how it is turned, and the angle and the state of each of its 5 turning parts: each thread is turned by its part's angle, by the amount recorded and no more\. The rod's length and width are the run's too: its declared capsule\. The rest is the model's: its other sizes are the species' file's, from \d+ sources \(Volkmer and Heinemann 2011; Urich and others 2008; and others\), which a part's panel lists with the picture's own choices\./);
  // What the run's entry binds and what the run does not record stand in a part's panel, not in the legend, which has
  // no room for them on a phone's window; the rod's own mark, drawn beside the model, keeps its words.
  assert.match(legend.note.more, /which a part's panel lists with the picture's own choices\. Each thread takes the tone of its turning part's recorded state: the key gives each tone its word\. .*The runs are side by side at equal time from each run's start\. .*Light and shadow are the picture's own\.$/);
  assert.ok(!/The run names its body's model|Not recorded by the run/.test(JSON.stringify(legend)), "those words stand in a part's panel");
  assert.equal(legend.example, "Invented numbers · no run of Cells' engine");
  // The words over the picture keep their place on the screen (BodyChoice.pin), from where the camera stands now, also
  // when it moved since the last frame was drawn and no frame follows (section 19.12: a camera set at once). Planted: the
  // pin from the matrices of the frame before, found (the words mid-picture).
  {
    const camera = new T.PerspectiveCamera(34, 1440 / 813, 0.01, 1000), stage = { camera, width: 1440, height: 813, insets: { left: 296, right: 0 }, cardsLeft: 296, rig: { distance: 0 } };
    // Placed as the rig places it, its position and its turn set, its matrices not made (lookAt would make them).
    const aim = new T.PerspectiveCamera();
    const look = (at) => (aim.position.set(...at), aim.lookAt(0, 0, 0), camera.position.copy(aim.position), camera.quaternion.copy(aim.quaternion), (stage.rig.distance = camera.position.length()));
    look([3, -9, 25]);
    camera.updateMatrixWorld(); // the frame before, drawn
    const onScreen = (fault) => {
      look([3 * 2.2, -9 * 2.2, 25 * 2.2]); // moved, no frame drawn
      const notes = [{ anchor: new T.Vector3() }], kept = camera.updateMatrixWorld;
      if (fault) camera.updateMatrixWorld = () => {};
      BodyChoice.prototype.pin.call({ id: ID }, notes, stage);
      camera.updateMatrixWorld = kept;
      camera.updateMatrixWorld();
      const v = notes[0].anchor.clone().project(camera);
      look([3, -9, 25]);
      camera.updateMatrixWorld();
      return [Math.round(((v.x + 1) / 2) * 1440), Math.round(((1 - v.y) / 2) * 813)];
    };
    assert.deepEqual(onScreen(false), [868, 150], "the words at the picture's top, clear of the cards, after a move with no frame drawn");
    assert.notDeepEqual(onScreen(true), [868, 150], "planted: pinned from the frame before, found");
    // And pinned again where the camera only turned, standing where it stood (its up brought back to the page's): the
    // frame's step looks at its turn too (viewKey). Planted: the key without the turn (the step before), found blind to it.
    const before = viewKey(camera, stage, new Float64Array(VIEW_KEY));
    camera.quaternion.multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 0, 1), 0.6));
    const turned = viewKey(camera, stage, new Float64Array(VIEW_KEY)), same = (a, b) => a.every((value, k) => value === b[k]);
    const blind = (key) => [...key.slice(0, 3), ...key.slice(7)];
    assert.deepEqual([same(before, turned), same(blind(before), blind(turned))], [false, true], "a turn alone is seen; planted: without the turn, not seen");
    // The lens's own step: told of the turn, it pins the words again.
    let pins = 0;
    const kept = lens.bodies.pin;
    lens.bodies.pin = (...args) => ((pins += 1), kept.apply(lens.bodies, args));
    const keptStage = lens.stage, keptPinned = lens.pinned;
    lens.stage = { ...stage, invalidate() {}, rig: { ...stage.rig, azimuth: 0, polar: 0 }, renderer: null };
    lens.pinned = [{ anchor: new T.Vector3() }];
    lens.seen = null;
    lens.watch();
    const first = pins;
    lens.watch();
    camera.quaternion.multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 0, 1), -0.6));
    lens.watch();
    assert.deepEqual([first, pins], [1, 2], "pinned once, not again while nothing moved, and again after a turn alone");
    // A preset's up eased back to the page's turns the camera after the lens's own step, its last step with no frame
    // after it: the lens is told of the turn then (spatial_presets.js, easeUp). Planted: the step not told, found.
    const presets = lens.hints.camera, view = presets.view;
    const eased = (fault) => {
      camera.up.set(1, 0, 0); // the preset's own up, the camera turned by it
      lens.stage.rig.target = new T.Vector3();
      camera.lookAt(lens.stage.rig.target);
      lens.seen = null;
      lens.watch();
      presets.upEase = { from: camera.up.clone(), elapsed: 0, duration: 400 };
      if (fault) presets.view = new Proxy(view, { get: (target, key) => (key === "watch" ? undefined : target[key]) });
      presets.easeUp(500);
      presets.view = view;
      const now = viewKey(camera, lens.stage, new Float64Array(VIEW_KEY));
      return [presets.upEase, now.every((value, k) => value === lens.seen[k])];
    };
    assert.deepEqual(eased(false), [null, true], "the lens told of the camera's last turn");
    assert.deepEqual(eased(true), [null, false], "planted: not told, found");
    camera.up.set(0, 1, 0);
    lens.bodies.pin = kept;
    lens.stage = keptStage;
    lens.pinned = keptPinned;
    lens.seen = null;
  }
  // The key's tones are those the threads are drawn in: each state's colour as a tone over their grey (section 19.12).
  const keyTone = (hex) => new T.Color(hex).lerp(new T.Color("#8a94a0"), 1 - STATE_TONE).getStyle();
  assert.deepEqual([legend.scale.label, legend.scale.steps], ["Turning state, on each thread", [{ colour: keyTone(CATEGORY.light[0]), text: "forward" }, { colour: keyTone(CATEGORY.light[1]), text: "reverse" }]]);
  assert.ok(!/smooth and glossy/.test(JSON.stringify(legend.items)), "no key of the declared capsule the model stands in place of");
  // A part's panel: what it is drawn as, that it is an illustration, what the run records of it, each size with its source.
  const panel = lens.describe("spatial:rates-1:part-1"), fact = (name) => panel.facts.find(([label]) => label === name)?.[1];
  assert.equal(fact("Drawn as"), "The viewer's model of E. coli, a rod-shaped bacterium with flagella: an illustration of the form, not recorded by the run. The run's own shapes (capsule (an illustration), marker (an illustration)) are a press away, under “Drawn as” on the card.");
  assert.equal(panel.plain, "Invented numbers · no run of Cells' engine. Nothing here is a finding.");
  assert.equal(panel.sections[0].title, "The model drawn · An illustration, not recorded by the run");
  assert.deepEqual(panel.sections[0].items.map((item) => item.label), ["What it is", "What the run records of it", "What the run's entry binds", "The rod", "Its envelope", "Its flagella", "Type 1 fimbriae", "Its ribosomes", "Its chromosome", "Its threads' forms", "What the run does not record", "The picture's own choices", "Sources of its sizes"]);
  assert.equal(panel.sections[0].items[2].lines[0], "The run's entry “rod-0-model” binds this part: a flagellum, its frame “part-1-frame”, leaving along +axis, its foot on its mount, its state the track “part-state”.");
  assert.match(panel.sections[0].items[1].lines[0], /^This part's angle and its state:/);
  assert.ok(!panel.sections[0].items.some((item) => item.label === "Where its foot stands"), "its mount is recorded: the foot stands on it, and nothing more is said");
  assert.ok(panel.sections[0].items.at(-1).links.every((link) => /^https:\/\//.test(link.url)) && panel.sections[0].items.at(-1).links.length >= 8);
  assert.match(lens.describe("spatial:rates-1:rod-0").sections[0].items[1].lines[0], /^The run records where the rod is and how it is turned/);
  // Measuring and the values still read the run: between the rod and part 1's recorded places, 500 * sqrt(2) nm at any time.
  lens.seek(0.5);
  await lens.arms[0].run.prepare(0.5);
  lens.setSelection("spatial:rates-1:rod-0");
  lens.setMeasure("spatial:rates-1:rod-0");
  lens.setSelection("spatial:rates-1:part-1");
  near([lens.measurement().distance], [Math.hypot(500, 500)], 1e-6);
  // Colour by a quantity of the rod: its level is -80 + 40 n / 256 mV at step n, and -80 + 20 n / 256 in the second run,
  // so the scale runs from -80 to -40. At 0.5 s (step 64) the first run's is -70, a quarter of the way: the ramp's second stop.
  await lens.arms[1].run.prepare(0.5);
  await lens.setColour("rod-level");
  lens.show(true);
  // Each body's skin is an instance of its form's skins (in its colour, or in the look of no value), its colour its own.
  const first = lens.arms[0].scene.body.model, second = lens.arms[1].scene.body.model;
  const skin = (model) => model.forms[0].skins.valued, colourOf = (model) => new T.Color().fromArray(skin(model).instanceColor.array, 0);
  // A tint over the cell, never a cover (VIEWER_AND_PACKAGER.md, section 19.12): the skin is see-through glass in its
  // colour, drawn over the cell's own glass, and the cell under it stays drawn. Planted: the cell hidden under an opaque
  // skin (the look before), found.
  const tints = (model) => model.inners.every((group) => group.visible) && skin(model).material.transparent && skin(model).material.opacity < 1 && skin(model).material.userData.see === "tint" && skin(model).renderOrder > 7;
  assert.deepEqual([first.carrier, skin(first).visible, skin(first).count, tints(first)], ["body", true, 1, true]);
  {
    const material = skin(first).material, was = { transparent: material.transparent, opacity: material.opacity };
    Object.assign(material, { transparent: false, opacity: 1 });
    for (const group of first.inners) group.visible = false;
    assert.equal(tints(first), false, "planted: an opaque skin over a hidden cell, found");
    Object.assign(material, was);
    first.wearSkin();
  }
  assert.equal(`#${colourOf(first).getHexString(T.SRGBColorSpace)}`, sequenceStops(null, false)[1]);
  assert.equal(skin(first).material.userData.finish, "illustrated", "its form is still an illustration's");
  // The second run's is -75, an eighth of the way: between the ramp's first two stops.
  const mixed = new T.Color(sequenceStops(null, false)[0]).lerp(new T.Color(sequenceStops(null, false)[1]), 0.5);
  assert.ok(colourOf(second).sub(mixed).toArray().every((value) => Math.abs(value) < 0.02));
  // The threads have no value of it: faint glass, and the legend's keys say so.
  // The rod's own mark, drawn beside the model (its entry names the capsule alone), keeps its key: a point.
  assert.deepEqual(lens.chrome().legend.items.map((item) => item.label), ["The viewer's model of E. coli: an illustration of the form, not recorded by the run", "A point: no size in the run", "No value at this time", "Glass: not recorded here"]);
  assert.match(lens.chrome().legend.note.text, /A coloured illustration: its colour is the recorded quantity, its form an illustration\./);
  assert.equal(lens.chrome().legend.scale.label, "Level");
  assert.equal(first.shareOf("turning"), FAINT);
  // Colour by the parts' own state: the threads carry it, and the rod is faint.
  await lens.setColour("part-state");
  lens.show(true);
  assert.deepEqual([first.carrier, skin(first).visible, first.inners.every((group) => group.visible), first.shareOf("body")], ["turning", false, true, FAINT]);
  await lens.setColour(null);
  // The run's own shapes again: nothing of the model is left in the picture, and the picture is as it opened.
  lens.setBody(null);
  assert.deepEqual([lens.bodies.id, lens.follow, lens.scale === lens.whole, lens.arms[0].scene.body, lens.bodies.scenes.size], [null, null, true, null, 0]);
  assert.equal(JSON.stringify(lens.chrome().legend), plain);
  // A part the visitor keeps in the middle is not let go when the model is: the choice was theirs.
  lens.setFollow("part-2");
  lens.setBody(ID);
  lens.setBody(null);
  assert.equal(lens.follow, "part-2");
  lens.setFollow(null);
  // A model that is not known is not drawn, and the card is given the reason.
  lens.setBody("rod-bacterium.nobody");
  assert.deepEqual([lens.bodies.id, lens.bodies.refusal], [null, "This run cannot be drawn with the model: this viewer has no model “rod-bacterium.nobody” for the species it shows. It is drawn with its own recorded shapes."]);
  lens.dispose();

  // Asked for before the package is read, as the page's address asks: taken up once the runs are there.
  const early = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "moving-rod")), document: null, species: SCENE.species });
  early.setBody(ID);
  assert.equal(early.bodies.id, null);
  await built(early);
  assert.deepEqual([early.bodies.id, early.follow], [ID, "rod-0"]);
  early.dispose();

  // A run the model does not fit: listed, not offered, with the reason; asked for all the same, it says so and draws the run's own shapes.
  const small = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "body-with-part")), document: null, species: SCENE.species }));
  const [offer] = small.bodies.choices();
  assert.deepEqual([offer.id, offer.offered], [ID, false]);
  assert.match(offer.why, /^its rod is 16 nm long and 4 nm across, more than 2 times away/);
  small.setBody(ID);
  assert.equal(small.bodies.id, null);
  assert.match(small.bodies.refusal, /^This run cannot be drawn with the model of E\. coli, a rod-shaped bacterium with flagella: its rod is 16 nm long and 4 nm across, .* It is drawn with its own recorded shapes\.$/);
  assert.ok(small.arms[0].scene.forms.size > 0 && small.arms[0].scene.body === null);
  small.dispose();
  // A run with no body at all (a shaft on a body that stands still) is offered no model and none is listed: its card is
  // as it was before there were models. Asked for all the same, as an address may, it says why.
  const still = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "driven-shaft")), document: null, species: SCENE.species }));
  assert.deepEqual(still.bodies.choices(), []);
  still.setBody(ID);
  assert.equal(still.bodies.refusal, "This run cannot be drawn with the model of E. coli, a rod-shaped bacterium with flagella: Drag 1 pN nm s/rad: no entity's frame is moved in the world by a recorded pose, so it has no body for a model to be moved by. It is drawn with its own recorded shapes.");
  still.dispose();
  // A run whose turning parts' mounts are schematic (the fixture schematic-mounts) fits the model: it is offered and
  // drawn, the legend says that the mounts are schematic and where the model put the feet, and so does a part's panel.
  const loose = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "schematic-mounts")), document: null, species: SCENE.species }));
  assert.deepEqual(loose.bodies.choices().map((offer) => [offer.id, offer.offered, offer.why]), [[ID, true, null]]);
  loose.setBody(ID);
  assert.deepEqual([loose.bodies.id, loose.bodies.refusal], [ID, null]);
  // That the mounts are schematic is among the words that stay in the legend's view, under the model's key, and not
  // among those that scroll; and it stays with a colour chosen, when the legend keeps to its shortest words.
  const said = loose.chrome().legend;
  // The fixture's entry says each part's foot is the model's to place (foot: "placed"), on frames the run declares
  // illustrations: the legend says that its mounts are schematic.
  assert.equal(said.note.text, "Invented numbers · no run of Cells' engine. The body's form is the viewer's model of E. coli, an illustration; where it is and how it moves is the run's. The run's mounts are schematic: the model puts each such thread's foot on the rod's surface, at the point nearest its mount. The run's own recorded shapes are a press away: “Drawn as” on the card.");
  assert.ok(!/schematic/.test(said.note.more) && said.note.more.startsWith("The viewer's model of E. coli, a rod-shaped bacterium with flagella:"), said.note.more);
  await loose.setColour("rod-level");
  assert.ok(loose.chrome().legend.note.text.startsWith("Invented numbers · no run of Cells' engine. The body's form is the viewer's model of E. coli, an illustration; where it is and how it moves is the run's. The run's mounts are schematic: the model puts each such thread's foot on the rod's surface, at the point nearest its mount. The run's own recorded shapes are a press away: “Drawn as” on the card."), loose.chrome().legend.note.text);
  await loose.setColour(null);
  assert.equal(loose.describe("spatial:rates-1:part-3").sections[0].items[1].lines[0], "This part's angle and its state: its thread turns as the part's own frame turns, by the amount recorded and no more. Where the thread stands is not the run's: see below.");
  const footSaid = loose.describe("spatial:rates-1:part-3").sections[0].items.find((item) => item.label === "Where its foot stands");
  assert.deepEqual(footSaid.lines, ["The run declares this part's mount an illustration: it does not record where the part stands on the rod. The model puts its thread's foot at the point of the rod's surface nearest that mount, 225 nm from it. Kept in the middle, the picture still centres on the mount the run declares; and nothing is measured to this part, since the run records no place for it."]);
  assert.match(loose.describe("spatial:rates-1:rod-0").sections[0].items.find((item) => item.label === "The picture's own choices").lines.at(-1), /^The run declares the mounts of its turning parts as illustrations/);
  // Measuring still reads the run and nothing of the model: the run records no place for a part whose frame it
  // declares an illustration, so nothing is measured to it, in the view's own words, and not to the foot the model drew.
  loose.setSelection("spatial:rates-1:rod-0");
  loose.setMeasure("spatial:rates-1:rod-0");
  loose.setSelection("spatial:rates-1:part-3");
  assert.match(loose.measurement().text, /^Nothing can be measured between Rod and Turning part 4, which needs a recorded place of each: Turning part 4: the place of Turning part 4 is an illustration: its frame “part-3-frame” is drawn for context/);
  // Kept in the middle, the picture centres on the mount the run declares: the part's frame, as the reader gives it.
  loose.setFollow("part-3");
  assert.equal(loose.follow, "part-3");
  loose.dispose();
  // A view that is given no species offers no model, and a package's own shapes are all there is.
  const bare = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "moving-rod")), document: null }));
  assert.deepEqual(bare.bodies.choices(), []);
  bare.dispose();
});

test("a model among shapes of every kind: it stands in place of its own entity's shapes and of no other's; glass, a form and a surface are drawn with it; the member chosen of a quantity colours its envelope and its path by the scene's one rule", async () => {
  // The checks' own package (tools/lib/spatial_test_packages.py, rod-among-kinds): the moving rod, and lying still in
  // the world a see-through shell it starts inside, a block and a plate (a surface with a value on each face, f + 4t);
  // one more shape of the rod's own, a ring; and two amounts of the rod as one quantity's members, a = 1 + t and
  // b = 8 - 2t amol in both runs, saved every 1/2 s and linear between. About 0.7 s; no world is run.
  const lens = await built(new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "rod-among-kinds")), document: null, species: SCENE.species }));
  const settle = async () => { for (let n = 0; n < 800 && lens.pending; n += 1) await new Promise((resolve) => setTimeout(resolve, 10)); };
  const scene = () => lens.arms[0].scene, at = (id) => scene().shapeIndex.get(id);
  const drawnWith = (id) => [...scene().forms.values()].flatMap((form) => form.parts).filter((item) => item.si === at(id)).length;
  const bound = new Set(["rod-0", "part-0", "part-1", "part-2", "part-3", "part-4"]);
  // With the run's own shapes every shape is of its own kind and is drawn: the ring on the rod, the glass in two passes.
  assert.ok(scene().kinds.every((kind) => !(kind instanceof StoodFor)) && !scene().modelled.some(Boolean));
  assert.deepEqual(["rod-shape", "rod-band", "shell-shape", "block-shape"].map(drawnWith), [3, 1, 2, 1]);
  assert.deepEqual([scene().surfaces.length, scene().lent.length], [1, 0]);

  // "Drawn as" the model: the rod's capsule, the shape its entry names, stands for nothing drawn, and so does every shape
  // of its turning parts, which the entry binds whole to the model's turning port; the rod's other shapes, its mark and
  // its ring, are drawn (BODY_MODELS.md, point 7); no shape of another entity stands for nothing, and each of those is
  // drawn as it was.
  lens.setBody(ID);
  lens.show(true);
  scene().shapes.forEach((shape, i) => assert.equal(scene().kinds[i] instanceof StoodFor, shape.representation_id === "rod-shape" || (bound.has(shape.entity_id) && shape.entity_id !== "rod-0"), shape.representation_id));
  assert.deepEqual(scene().shapes.map((shape, i) => [shape.representation_id, scene().modelled[i]]).filter(([id]) => ["rod-shape", "shell-shape", "block-shape", "plate-faces"].includes(id)), [["rod-shape", 1], ["shell-shape", 0], ["block-shape", 0], ["plate-faces", 0]]);
  assert.deepEqual(["rod-shape", "shell-shape", "block-shape"].map(drawnWith), [0, 2, 1]);
  assert.deepEqual(["rod-shape", "rod-mark", "rod-band", "part-0-pointer"].map((id) => scene().body.draws(scene().shapes[at(id)].entity_id, scene().shapes[at(id)])), [true, false, false, true], "asked of each shape, the model stands in place of the one its entry names and of its turning parts'");
  assert.deepEqual([scene().surfaces.length, scene().drawings.length, scene().lent.length, scene().lent[0] === scene().body, scene().unplaced], [1, 1, 1, true, 0]);
  // The places of the shapes stood for are still read: the rod is kept in the middle, and the ring stands where it does.
  assert.deepEqual([lens.follow, scene().shown[at("rod-band")], scene().shown[at("rod-shape")]], ["rod-0", 1, 1]);
  near(scene().at[at("rod-band")].toArray(), scene().at[at("rod-shape")].toArray(), 1e-12);
  // The panels: the rod's names the run's own shapes the model stands in place of, the ring among them; the shell's is as it was.
  const fact = (id, name) => lens.describe(`spatial:rates-1:${id}`).facts.find(([label]) => label === name)?.[1];
  assert.equal(fact("rod-0", "Drawn as"), "The viewer's model of E. coli, a rod-shaped bacterium with flagella: an illustration of the form, not recorded by the run. The run's own shapes (capsule, marker (an illustration), ring (an illustration)) are a press away, under “Drawn as” on the card.");
  assert.equal(fact("shell-0", "Drawn as"), "ellipsoid (an illustration)");
  // The legend keeps the keys of what is still drawn of the run beside the model's: a shape that is no illustration
  // (the plate), an illustration (the shell, the block), the surface and the glass.
  // And the key of the parts' marks, drawn beside the model; and of the rod's own mark, a point, once the scene asks the
  // model of each shape (the patch that lands with this).
  const swatches = lens.chrome().legend.items.map((item) => item.swatch), drawnKeys = ["sp-model", "sp-simulated", "sp-context", "sp-surface", "sp-see", "sp-mark"];
  assert.ok([drawnKeys, [...drawnKeys, "sp-mark"]].some((wanted) => JSON.stringify(wanted) === JSON.stringify(swatches)), JSON.stringify(swatches));

  // Colour by one member of the rod's amounts. b is 8 - 2t in both runs: the scale runs from 4 to 8, and at 0.5 s it
  // is 7, three quarters of the way: the ramp's fourth stop on the model's envelope. Then a, 1 + t: from 1 to 3, and
  // 1.5 at 0.5 s, a quarter of the way: the second stop. One rule with the scene's shapes: the member chosen is asked.
  const stops = sequenceStops(null, false);
  await Promise.all(lens.arms.map((arm) => arm.run.prepare(0.5)));
  lens.seek(0.5);
  await lens.setColour("rod-amounts", "b");
  lens.show(true);
  assert.deepEqual([lens.colouring.member.member_id, lens.colouring.scale.low, lens.colouring.scale.high, scene().colouring.memberAt, scene().colouring.ask("rod-0")], ["b", 4, 8, 1, { entity: "rod-0", member: 1 }]);
  // The rod's entry shows the level on its envelope and the parts' state on its threads, and nothing else (its `places`;
  // a tint takes a quantity of one number, so no entry can place one of members): the model colours nothing by the
  // amounts, and is faint, as a shape the quantity is not recorded for. The convention would have tinted the envelope.
  assert.deepEqual([scene().body.model.carrier, scene().body.model.forms[0].skins], ["other", null]);
  await lens.setMember("rod-amounts", "a");
  lens.show(true);
  assert.deepEqual([lens.colouring.scale.low, lens.colouring.scale.high, scene().colouring.memberAt, scene().body.model.carrier, scene().body.model.forms[0].skins], [1, 3, 0, "other", null]);  // The path of the rod takes the same member's colour at each saved place: a is 1 + n/128 at step n, so the ramp's
  // five stops stand at steps 0, 64, 128, 192 and 256; and b's, 8 - n/64, stand there in the other order.
  lens.setPath("whole");
  await settle();
  const trail = lens.paths.of(lens.arms[0]);
  assert.deepEqual([scene().lent.length, scene().lent.includes(trail), trail.valued.key], [2, true, "rod-amounts\na"]);
  near([0, 64, 128, 192, 256].map((n) => trail.valued.values[n]), [1, 1.5, 2, 2.5, 3], 1e-12);
  assert.deepEqual([0, 64, 128, 192, 256].map((n) => trail.colourAt(n)), stops);
  await lens.setMember("rod-amounts", "b");
  await settle();
  const again = lens.paths.of(lens.arms[0]);
  assert.equal(again.valued.key, "rod-amounts\nb");
  near([0, 64, 128, 192, 256].map((n) => again.valued.values[n]), [8, 7, 6, 5, 4], 1e-12);
  assert.deepEqual([0, 64, 128, 192, 256].map((n) => again.colourAt(n)), [...stops].reverse());
  // The legend names the member with the quantity, on its scale and in the path's words.
  const coloured = lens.chrome().legend;
  assert.equal(coloured.scale.label, "Two amounts of the rod: Beta");
  assert.ok(coloured.note.text.includes("Its colour is the recorded Two amounts of the rod: Beta where the body then was."), coloured.note.text);

  // Colour by the value on the plate's faces: the plate's faces take it, by their own kind; it is no quantity of the
  // rod, so the model carries none of it and is faint, and the path keeps its own ink.
  await lens.setColour("plate-face-value");
  await settle();
  lens.show(true);
  assert.equal(placeOf(scene().body.binding, lens.arms[0].run.tracks.get("plate-face-value")), null);
  assert.deepEqual([scene().shapes.filter((shape, i) => scene().covered[i]).map((shape) => shape.representation_id), scene().body.model.carrier, lens.paths.of(lens.arms[0]).valued], [["plate-faces"], "other", null]);
  // Opened from the card while the card charts a member, the workbench starts with that member: the address spells
  // it, and its one row is Beta's own samples, 8 - 2t at 0, 0.5, 1, 1.5 and 2 s, in both runs.
  lens.setPlot("rod-amounts");
  await lens.setMember("rod-amounts", "b");
  lens.workbench.toggle(true);
  assert.deepEqual([lens.workbench.address(), lens.address().charts], ["line(rod-amounts/b)", "line(rod-amounts/b)"]);
  await lens.workbench.refresh();
  assert.deepEqual(lens.workbench.specs.map((spec) => [spec.kind, spec.problems, spec.rows.map((row) => [row.label, row.member_id, row.parts.map((part) => [...part.series.v])])]), [["line", [], [["Two amounts of the rod: Beta", "b", [[8, 7, 6, 5, 4], [8, 7, 6, 5, 4]]]]]]);
  lens.workbench.toggle(false);
  // And the run's own shapes are a press away: every shape of its own kind again, the ring drawn.
  lens.setBody(null);
  assert.ok(scene().kinds.every((kind) => !(kind instanceof StoodFor)));
  assert.equal(drawnWith("rod-band"), 1);
  lens.dispose();
});
