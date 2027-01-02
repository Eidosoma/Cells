// The spatial replay's view without a browser (docs/spatial_replay_v2/SPECIFICATION.md, section 13): where the scene
// puts each shape (src/lenses/spatial_scene.js), the playhead with its side and its steps (src/spatial/playhead.js),
// and the local server's way to a package (tools/serve.mjs).
//
// Where a shape is drawn is held to places written down by hand from the contract's formulas, never to the reader's
// own answer. The packages are the conformance fixtures, whose numbers are invented; they are written and packed
// here, under out/. No engine is run and no browser is started.
//
//   node --test tests/spatial_view.test.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readPlaces } from "../src/spatial/places.js";
import { sourceOf } from "../src/lenses/spatial_path.js";
import * as T from "three";
import { DRAWS, SHARP, SpatialLens } from "../src/lenses/spatial.js";
import { sharpness } from "../src/layers/machine_motion.js";
import { MARK, markPlace, stretchRows, wayOf } from "../src/lenses/spatial_exchange.js";
import { CARD_STYLES, SpatialCard, endSide } from "../src/lenses/spatial_card.js";
import { charts, lineupWords, valueWords } from "../src/lenses/spatial_words.js";
import { ArmScene, MARKER_PIXELS, MARK_FLOOR, boundsOf, extentOf } from "../src/lenses/spatial_scene.js";
import { kindOf } from "../src/lenses/spatial_kinds.js";
import { Stage, metBy } from "../src/core/stage.js";
import { OrbitRig } from "../src/core/controls.js";
import { LEVELS, NOSE, unitForm } from "../src/lenses/spatial_forms.js";
import { EpochMesh, SLAB, SlabMesh, cutFaces, sheetDepth } from "../src/lenses/spatial_surface.js";
import { BLANK, SEE_ORDER } from "../src/lenses/spatial_finish.js";
import { CATEGORY, colourChoices, divergingStops, scaleOf, sequenceStops } from "../src/lenses/spatial_colour.js";
import { BOUNDED, RANGE_LIMIT, rangeOf } from "../src/spatial/range.js";
import { KINDS, THRESHOLDS as TH, distance, leastDeficient } from "../tools/lib/colour_vision.mjs";
import { checkPackage, memberRow, openPackage } from "../src/spatial/package.js";
import { armsOf, casesOf, openingOf, pairedTrack } from "../src/spatial/comparisons.js";
import { LIMITS, differenceOf, differenceRefusal, sweepModel, sweepPlace, sweepScene } from "../src/charts/compare.js";
import { THEMES, svgOf } from "../src/charts/scene.js";
import { Series } from "../src/spatial/series.js";
import { kindWords, lengthFactor } from "../src/lenses/spatial_compare.js";
import { fieldStatus, legendOf as legendOfView } from "../src/lenses/spatial_legend.js";
import { FIRST_PER_ROW, RunChecks, aheadOf } from "../src/lenses/spatial_checks.js";
import { RowsAhead } from "../src/lenses/spatial_field_ahead.js";
import { writeComparisonPackages } from "../tools/lib/spatial_compare_packages.mjs";
import { writeFieldPackages } from "../tools/lib/spatial_field_packages.mjs";
import { writeModelledPackages } from "../tools/lib/spatial_modelled_packages.mjs";
import { listOf as listOfModels, sourceOf as madeFrom } from "../src/lenses/spatial_modelled.js";
import { WATER, cutBox, levelOf, parseField, sliceNormal, thinWater, waterOpening } from "../src/lenses/spatial_field.js";
import { CLOUD_ORDER, OVER_BODY, OVER_CLOUD, stopsCloud } from "../src/lenses/spatial_cloud.js";
import { GLASS_ORDER, Outline } from "../src/lenses/spatial_outline.js";
import { EATEN } from "../src/lenses/spatial_eaten.js";
import { BUDGET, MODES, NONE, VOLUME_FRAGMENT, eatenAt, gridBox, gridRule, levelNote, marchLevel, valueOffset } from "../src/lenses/spatial_field_grid.js";
import { workedAlong } from "../src/lenses/spatial_field_path.js";
import { fieldId, parseId } from "../src/lenses/spatial_ids.js";
import { sampledName } from "../src/spatial/fields.js";
import { armsAsked, openRuns } from "../tools/chart_replay.mjs";
import { SpatialPlayer, neighbourSample, timelineRun } from "../src/spatial/playhead.js";
import { Lineup, lineupsOf } from "../src/spatial/lineup.js";
import { MANIFEST_FILE } from "../src/spatial/contract.js";
import { filesOfFolder, filesResolver, httpResolver } from "../src/spatial/resolver.js";
import { folderResolver } from "../tools/lib/package_folder.mjs";
import { writeTestPackages } from "../tools/lib/spatial_test_packages.mjs";
import { POPULATION_VARIANTS as CROWD_VARIANTS, writePopulationPackages } from "../tools/lib/spatial_population_packages.mjs";
import { STRIDE, aliveCount, histogramOf, livingAt } from "../src/lenses/spatial_population.js";
import { undrawnCrowd } from "../src/lenses/spatial_kinds.js";
import { NAMES, memberParts } from "../src/spatial/contract.js";
import { createServer, listPackages } from "../tools/serve.mjs";
import { barLength } from "../src/ui/dom.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mkdirSync(path.join(ROOT, "out"), { recursive: true });
const scratch = mkdtempSync(path.join(ROOT, "out", "spatial-view-"));
test.after(() => rmSync(scratch, { recursive: true, force: true }));
const python = (...args) => spawnSync("python3", ["-I", ...args], { encoding: "utf8" });
const fixtures = path.join(scratch, "fixtures"), packages = path.join(scratch, "packages");
assert.equal(python(path.join(ROOT, "tools", "make_replay_fixtures.py"), fixtures).status, 0);
const PACKED = ["body-with-part", "curve", "driven-shaft", "field-rule", "forms", "gaps", "heading", "interval", "junctions", "junctions-compact", "lives", "many-turns", "populations", "sheet", "surface", "two-clocks"];
for (const name of PACKED) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(packages, name)).status, 0, name);
// The same run cut into resources of at most 4096 bytes, kept outside the folder the server lists.
const small = path.join(scratch, "small");
assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "many-turns"), small, "--target", "4096").status, 0);
// The packages of this test's own (tools/check_spatial.mjs writes the same, through one helper), outside the folder the
// server lists: "lined-up", two runs of one body whose value is nought until a switch and then rises by 8 a second,
// sampled every 1/8 s from 0 to 1 s, the switch, an exact event, at 0.25 s in one and at 0.5 s in the other (the tool's
// two-run packages have their runs' events at one time, and lining two runs up at an event needs two times); and
// "flat-sheet", the tool's dividing sheet saying that it is flat (no fixture has a flat sheet that divides); and
// "members-one", one body with a quantity of eight members (no fixture has members on one part, or a list to cut);
// and "two-cells", one junction drawn on an edge whose flow changes sign (none of the fixture's drawn junctions does);
// and "sheet-cases", two cells three ways: flat with a corner masked and a state of each vertex, turned up at their edge,
// and see-through, one of them listed clockwise (no fixture has any of these); and "sheet-renumbered", the fixture
// junctions-compact with its cells numbered apart from their faces' places (none of the fixture's cells is).
const own = path.join(scratch, "own");
writeTestPackages(ROOT, ["lined-up", "surface-drawn", "flat-sheet", "members-one", "two-cells", "sheet-cases", "sheet-renumbered"], fixtures, own);
const cases = (run) => openPackage(folderResolver(path.join(own, "sheet-cases"))).then((pkg) => pkg.openRun(run));
const open = async (name, run) => (await openPackage(folderResolver(path.join(packages, name)))).openRun(run);
const COLOURS = { simulated: new T.Color("#246"), context: new T.Color("#888"), mark: new T.Color("#c48") };
const near = (found, wanted, bound = 1e-6) => assert.ok(found.length === wanted.length && found.every((value, k) => Math.abs(value - wanted[k]) <= bound), `${JSON.stringify(found)} is not ${JSON.stringify(wanted)}`);

/** Every instance of a scene's unit forms, by "<shape>:<part><end, point or axis>": where it stands, its size, and where its own +y points. */
function instances(scene) {
  const matrix = new T.Matrix4(), position = new T.Vector3(), turn = new T.Quaternion(), size = new T.Vector3(), out = {};
  for (const form of scene.forms.values()) {
    form.parts.forEach((item, k) => {
      form.mesh.getMatrixAt(k, matrix);
      matrix.decompose(position, turn, size);
      if (matrix.determinant() === 0) size.setFromMatrixScale(matrix); // of a form drawn at no size three.js says that it stands at its own
      out[`${item.shape.representation_id}:${item.part}${item.end ?? item.k ?? item.axis ?? ""}`] = { at: position.toArray(), size: size.toArray(), up: new T.Vector3(0, 1, 0).applyQuaternion(turn).toArray(), form: form.key };
    });
  }
  return out;
}
const gone = (part) => part.size.every((value) => value === 0);

test("the scene draws each shape where its frame puts it, and draws nothing that has no state", async () => {
  const run = await open("many-turns", "turns-a"), DT = 1 / 1024;
  await run.prepare(DT);
  // On sample 1 the shaft's frame has turned a quarter turn about +z on a mount at (10, 0, 0), from a rest at (1, 0, 0):
  // its origin is at (10, 1, 0), its +x points along the world's +y, its +z along +z. In the picture, at half a unit
  // for each nanometre and about the world's origin:
  //   the body, a sphere of radius 8 at the origin, is at (0, 0, 0) with radius 4;
  //   the shaft, a capsule of length 6 and radius 0.5 along the frame's +z, has its straight part centred at
  //   (5, 0.5, 0) along +z, 3 long and 0.25 across, with a half ball at (5, 0.5, 1.5) facing +z and one at
  //   (5, 0.5, -1.5) facing -z, each of radius 0.25;
  //   the mark, at (0.5, 0, 0) in the frame, is at (10, 1.5, 0), drawn at (5, 0.75, 0), 0.16 round with no screen given.
  const scene = new ArmScene(run, { scale: 0.5, colours: COLOURS });
  assert.equal(scene.place(DT), 0);
  let parts = instances(scene);
  near(parts["body-shape:ball"].at, [0, 0, 0]);
  near(parts["body-shape:ball"].size, [4, 4, 4]);
  near(parts["shaft-shape:shaft"].at, [5, 0.5, 0]);
  near(parts["shaft-shape:shaft"].up, [0, 0, 1]);
  near(parts["shaft-shape:shaft"].size, [0.25, 3, 0.25]);
  near(parts["shaft-shape:cap1"].at, [5, 0.5, 1.5]);
  near(parts["shaft-shape:cap1"].up, [0, 0, 1]);
  near(parts["shaft-shape:cap-1"].at, [5, 0.5, -1.5]);
  near(parts["shaft-shape:cap-1"].up, [0, 0, -1]);
  near(parts["shaft-shape:cap-1"].size, [0.25, 0.25, 0.25]);
  near(parts["shaft-mark:marker"].at, [5, 0.75, 0]);
  near(parts["shaft-mark:marker"].size, [0.16, 0.16, 0.16]);
  // The illustrated body and shaft are drawn in the finish of an illustration, the mark in a mark's.
  assert.deepEqual([parts["body-shape:ball"].form, parts["shaft-shape:shaft"].form, parts["shaft-mark:marker"].form], ["sphere:illustrated", "cylinder:illustrated", "sphere:mark"]);
  // The picture's reach at that time: the far cap of the shaft, at (10, 1, 3) and half a nanometre round.
  near([extentOf(run, DT)], [Math.hypot(10, 1) + 3.5]);
  // The middle of the picture: the box that holds the body (8 round the origin) and the shaft (its marker at (10, 1.5, 0),
  // its capsule 3.5 round (10, 1, 0)) runs from -8 to 13.5 along x, -8 to 8 along y and z: its middle is (2.75, 0, 0).
  // From there the body's far side is 2.75 + 8 = 10.75 away, and the capsule's is further: its centre is 7.25 along x
  // and 1 along y from the middle, and it reaches 3.5 beyond.
  const bounds = boundsOf(run, DT);
  near(bounds.centre, [2.75, 0, 0]);
  near([bounds.radius], [Math.hypot(7.25, 1) + 3.5]);
  // About another origin every place moves by it, and no size changes: the body's own frame followed is the same picture.
  scene.place(DT, "at", [10, 1, 0]);
  near(instances(scene)["shaft-mark:marker"].at, [0, 0.25, 0]);
  near(scene.placeOf("shaft-shape").toArray(), [0, 0, 0]);
  // The mark's swept form is a ring about the mount's axis through where the mark goes: 1.5 nm from the axis, in the
  // mount's own plane, which does not turn. It shows only as the mark fades.
  const { ring } = scene.rings[0];
  scene.place(DT);
  assert.equal(ring.visible, false);
  assert.equal(scene.bodies[0].made, false, "a swept form's geometry is made the first time it is shown, not before");
  scene.setSharpness("shaft-frame", 0.25);
  scene.place(DT);
  assert.equal(ring.visible, true);
  near(ring.position.toArray(), [5, 0, 0]);
  near(new T.Vector3(0, 0, 1).applyQuaternion(ring.quaternion).toArray(), [0, 0, 1]);
  near([ring.geometry.parameters.radius, ring.material.opacity], [0.75, 0.75 * 0.75]);
  // As the mark fades it is drawn smaller, 0.6 + 0.4 of its size at a sharpness of 0.25: 0.16 * 0.7.
  near(instances(scene)["shaft-mark:marker"].size, [0.112, 0.112, 0.112]);
  // The shaft's own swept form (section 13.4), by the same rule: its capsule, 6 long and 0.5 round along the mount's axis
  // and 1 nm from it, fills as it turns the ring from 1 - 0.5 = 0.5 to 1 + 0.5 = 1.5 nm across the axis, 3 nm each way
  // along it and its caps' 0.5 beyond. At half a unit a nanometre: 0.25 to 0.75 across and 1.75 each way along, about
  // the mount at (5, 0, 0), along +z. The body, on a frame that does not turn, has none.
  assert.deepEqual(scene.bodies.map((body) => body.shape.representation_id), ["shaft-shape"]);
  const body = scene.bodies[0], swept = () => {
    body.mesh.updateMatrixWorld(true);
    const p = body.mesh.geometry.attributes.position, v = new T.Vector3(), across = [], along = [];
    for (let k = 0; k < p.count; k += 1) {
      v.fromBufferAttribute(p, k).applyMatrix4(body.mesh.matrixWorld);
      across.push(Math.hypot(v.x - 5, v.y));
      along.push(v.z);
    }
    // The least distance across the axis on the straight part, where the outline's near side stands at its full width.
    return { most: Math.max(...across), least: Math.min(...across.filter((value, k) => Math.abs(along[k]) < 1.4)), low: Math.min(...along), high: Math.max(...along) };
  };
  assert.ok(body.mesh.visible && body.mesh.material === body.clear, "as the shaft fades, its swept form is see-through over it");
  near([body.clear.opacity], [0.75]);
  near(Object.values(swept()), [0.75, 0.25, -1.75, 1.75], 1e-6);
  assert.ok(!gone(instances(scene)["shaft-shape:shaft"]), "the shaft is still drawn inside its swept form");
  assert.equal(body.mesh.userData.pick({}), "spatial:turns-a:shaft-0");
  // Turned too far to be followed at all, the shaft is not drawn, and its swept form stands solid in its place, in the
  // shaft's own finish (an illustration's), casting its shadow as the shaft would.
  scene.setSharpness("shaft-frame", 0);
  scene.place(DT);
  parts = instances(scene);
  assert.ok(gone(parts["shaft-shape:shaft"]) && gone(parts["shaft-shape:cap1"]) && gone(parts["shaft-shape:cap-1"]), "the shaft gives way to its swept form");
  assert.ok(body.mesh.visible && body.mesh.material === body.solid && body.mesh.castShadow);
  assert.equal(body.solid.userData.finish, "illustrated");
  scene.setSharpness("shaft-frame", 0.25);
  scene.place(DT);
  // A press on any part of a shape chooses its entity; the shaft's straight part is the first of its form.
  assert.equal(scene.forms.get("cylinder:illustrated").mesh.userData.pick({ instanceId: 0 }), "spatial:turns-a:shaft-0");
  // Given a screen, a mark keeps MARKER_PIXELS on it, but never wider than the part it marks, nor under MARK_FLOOR: a
  // camera 20 units straight in front of the mark, with a field of view of 90 degrees over 400 pixels, shows
  // 400 / (2 * 20 * tan 45) = 10 pixels for each unit. The shaft is 0.5 nm round, 0.25 units: 2.5 pixels, narrower than
  // MARKER_PIXELS, so the mark is 2.5 pixels round, 0.25 units. From 4 units off (50 pixels a unit) the shaft is 12.5
  // pixels round and the mark keeps its 6, 0.12 units; from 200 units off (1 pixel a unit) the shaft is a quarter of a
  // pixel round and the mark is drawn at the floor, 2 pixels: 2 units.
  scene.setSharpness("shaft-frame", 1);
  scene.place(DT);
  const camera = new T.PerspectiveCamera(90, 1, 0.1, 100);
  for (const [distance, size] of [[20, 0.25], [4, MARKER_PIXELS / 50], [200, MARK_FLOOR]]) {
    camera.position.set(5, 0.75, distance);
    scene.setView({ camera, height: 400 });
    near(instances(scene)["shaft-mark:marker"].size, [size, size, size]);
  }
  assert.deepEqual([MARKER_PIXELS, MARK_FLOOR], [6, 2]);
  // Outside the run's time nothing is alive, so nothing is drawn, and neither is a swept form.
  assert.deepEqual([scene.place(run.end + 1), scene.absent], [0, 3]);
  assert.ok(Object.values(instances(scene)).every(gone), "nothing drawn outside the run's time");
  assert.ok(!body.mesh.visible && !ring.visible, "no swept form of a part that is not there");
  scene.dispose();

  // A shape already the same all the way round the turn's axis gets no swept form, nothing of it could seem to turn: a
  // capsule along the axis and a sphere on it. Off the axis, a sphere 1 nm round 2 nm from it sweeps the ring from 1 to
  // 3 nm across and 1 nm each way along; a capsule across the axis, 2 nm long and 0.5 round, a disc 1 + 0.5 = 1.5 nm
  // round and 0.5 each way along, filled to the axis. Each is made in its own coordinates, the axis along +y.
  const spun = { phase_attachment: { track_id: "spin", axis_in_mount: [0, 0, 1], mount: { position: [0, 0, 0], orientation: [0, 0, 0, 1] }, rest: { position: [0, 0, 0], orientation: [0, 0, 0, 1] } } };
  const shape = (id, kind, extra) => [id, { representation_id: id, entity_id: "e", frame_id: "spun", kind, origin: { kind: "illustrative" }, ...extra }];
  const made = new ArmScene({ id: "made", shapes: new Map([shape("along", "capsule", { axis: [0, 0, 1], length: 4, radius: 0.5 }), shape("on", "sphere", { radius: 1 }), shape("off", "sphere", { radius: 1, position: [2, 0, 0] }), shape("across", "capsule", { axis: [1, 0, 0], length: 2, radius: 0.5 })]), frames: new Map([["spun", { sound: true, frame: spun }]]), tracks: new Map(), view: { domains: [] }, entities: new Map() }, { scale: 1, colours: COLOURS });
  assert.deepEqual(made.bodies.map((item) => item.shape.representation_id), ["off", "across"]);
  const extent = (item) => {
    const p = item.ensure().attributes.position, across = [], along = [];
    for (let k = 0; k < p.count; k += 1) {
      across.push(Math.hypot(p.getX(k), p.getZ(k)));
      along.push(p.getY(k));
    }
    return [Math.min(...across), Math.max(...across), Math.min(...along), Math.max(...along)];
  };
  near(extent(made.bodies[0]), [1, 3, -1, 1], 1e-6);
  near(extent(made.bodies[1]), [0, 1.5, -0.5, 0.5], 1e-6);
  made.dispose();
});

test("each form is one smooth surface the same all the way round its axis, and a capsule's pieces meet with no seam", () => {
  // At every level: every unit form is unchanged by a turn of one of its segments about its own +y (it carries no mark
  // that could show a turn about its axis), and the hemisphere's rim is the open cylinder's top rim moved down by a
  // half: the same points with the same normals, so that the three pieces of a capsule are one smooth form.
  const key = (x, y, z) => [x, y, z].map((value) => (Math.abs(value) < 5e-6 ? 0 : value).toFixed(5)).join(",");
  for (let level = 0; level < LEVELS.length; level += 1) {
    const turn = (2 * Math.PI) / LEVELS[level].round, cos = Math.cos(turn), sin = Math.sin(turn);
    for (const kind of ["sphere", "hemisphere", "cylinder", "head"]) {
      const geometry = unitForm(kind, level), p = geometry.attributes.position, all = new Set();
      for (let k = 0; k < p.count; k += 1) all.add(key(p.getX(k), p.getY(k), p.getZ(k)));
      for (let k = 0; k < p.count; k += 1) assert.ok(all.has(key(cos * p.getX(k) + sin * p.getZ(k), p.getY(k), -sin * p.getX(k) + cos * p.getZ(k))), `${kind} at level ${level}: vertex ${k} turned by a segment is a vertex`);
      geometry.dispose();
    }
    const rim = (geometry, y) => {
      const p = geometry.attributes.position, n = geometry.attributes.normal, found = new Set();
      for (let k = 0; k < p.count; k += 1) if (Math.abs(p.getY(k) - y) < 1e-6) found.add(`${key(p.getX(k), 0, p.getZ(k))}|${key(n.getX(k), n.getY(k), n.getZ(k))}`);
      return found;
    };
    const hemisphere = unitForm("hemisphere", level), cylinder = unitForm("cylinder", level);
    assert.deepEqual([...rim(hemisphere, 0)].sort(), [...rim(cylinder, 0.5)].sort(), `level ${level}: the rims meet`);
    assert.equal(rim(hemisphere, 0).size, LEVELS[level].round);
    hemisphere.dispose();
    cylinder.dispose();
  }
});

test("a heading is drawn the same all the way round, a point follows its recorded place, and nothing is drawn outside a life", async () => {
  // The heading fixture, by hand: at 1/64 s the entity is at (4, 0, 0) and heads along +y. Its glyph is 3 long and 0.5
  // in radius, centred on the entity, an arrow along +y: a half ball for its tail at (4, -1.5, 0) facing -y; a rod from
  // there to its head's back, 1.2 radii short of the glyph's end at 1.5, so from -1.5 to 0.9: centred at (4, -0.3, 0)
  // and 2.4 long; and its head, a cone 1.6 radii wide whose own origin is the glyph's end, (4, 1.5, 0), its tip 1.6
  // radii beyond. One picture unit for each nanometre here.
  const heading = await open("heading", "heading-a"), DT = 1 / 64, H = Math.SQRT1_2;
  const glyph = new ArmScene(heading, { scale: 1, colours: COLOURS });
  await heading.prepare(DT);
  assert.equal(glyph.place(DT), 0);
  let parts = instances(glyph);
  near(parts["entity-heading:rod"].at, [4, -0.3, 0]);
  near(parts["entity-heading:rod"].up, [0, 1, 0]);
  near(parts["entity-heading:rod"].size, [0.5, 2.4, 0.5]);
  near(parts["entity-heading:head1"].at, [4, 1.5, 0]);
  near(parts["entity-heading:head1"].up, [0, 1, 0]);
  near(parts["entity-heading:head1"].size, [0.5, 0.5, 0.5]);
  near(parts["entity-heading:tail-1"].at, [4, -1.5, 0]);
  near(parts["entity-heading:tail-1"].up, [0, -1, 0]);
  assert.ok(NOSE > 1, "the head is wider than the rod: it tells which way the glyph points");
  near(glyph.placeOf("entity-heading").toArray(), [4, 0, 0]);
  // Half way to that sample it is at (2, 0, 0), heading half way along the great arc from +x to +y: (H, H, 0).
  await heading.prepare(DT / 2);
  glyph.place(DT / 2);
  parts = instances(glyph);
  near(parts["entity-heading:head1"].at, [2 + 1.5 * H, 1.5 * H, 0]);
  near(parts["entity-heading:head1"].up, [H, H, 0]);
  // At sample 3 it is at rest and has no heading: the glyph is not drawn, and is counted as having no state.
  await heading.prepare(3 * DT);
  assert.equal(glyph.place(3 * DT), 1);
  assert.ok(gone(instances(glyph)["entity-heading:rod"]));
  // Its reach at the first sample: the entity at the origin, half the glyph's length and its head's tip beyond.
  await heading.prepare(0);
  near([extentOf(heading, 0)], [1.5 + 0.5 * 1.6]);
  glyph.dispose();

  // The lives fixture, by hand: samples 1/8 s apart; entity-0 at (n, 0, 0) throughout, entity-1 at (n, 10, 0) from
  // 0.25 s, entity-2 at (n, 20, 0) until 0.75 s, entity-3 at (n, 30, 0) until it divides at 0.5 s into entity-4 and
  // entity-5, which start at (4, 30, 0). Each is a point at its recorded place.
  const lives = await open("lives", "lives-a");
  const points = new ArmScene(lives, { scale: 1, colours: COLOURS });
  const drawn = async (time, side = "at") => {
    await lives.prepare(time, { side });
    const unplaced = points.place(time, side);
    return { unplaced, absent: points.absent, at: Object.fromEntries(Object.entries(instances(points)).filter(([, item]) => item.size[0] > 0).map(([name, item]) => [name.replace("-mark:marker", ""), item.at])) };
  };
  assert.deepEqual(await drawn(1 / 8), { unplaced: 0, absent: 3, at: { "entity-0": [1, 0, 0], "entity-2": [1, 20, 0], "entity-3": [1, 30, 0] } });
  // Just before the division the one that divides is still there; at it, the two new ones are, where it ended.
  assert.deepEqual(await drawn(0.5, "before"), { unplaced: 0, absent: 2, at: { "entity-0": [4, 0, 0], "entity-1": [4, 10, 0], "entity-2": [4, 20, 0], "entity-3": [4, 30, 0] } });
  assert.deepEqual(await drawn(0.5), { unplaced: 0, absent: 1, at: { "entity-0": [4, 0, 0], "entity-1": [4, 10, 0], "entity-2": [4, 20, 0], "entity-4": [4, 30, 0], "entity-5": [4, 30, 0] } });
  // At the last sample the retired one is gone and the two have parted: (4, 30 + 4, 0) and (4, 30 - 4, 0).
  assert.deepEqual(await drawn(1), { unplaced: 0, absent: 2, at: { "entity-0": [8, 0, 0], "entity-1": [8, 10, 0], "entity-4": [4, 34, 0], "entity-5": [4, 26, 0] } });
  points.dispose();

  // A body placed by a recorded pose, with its parts: every shape has a place at a sample.
  const body = await open("body-with-part", "body-a");
  await body.prepare(1 / 64);
  const posed = new ArmScene(body, { scale: 1, colours: COLOURS });
  assert.deepEqual([posed.place(1 / 64), posed.absent], [0, 0]);
  // The mark off the body's long axis, at (0, 2, 0) in the body, which stands at (100, 0, 0) turned a quarter turn about
  // +z (y goes to -x): (98, 0, 0).
  near(instances(posed)["body-mark:marker"].at, [98, 0, 0]);
  posed.dispose();
});

test("a curve is drawn through its recorded points and no smoother, never across a change of epoch or a missing point", async () => {
  // The curve fixture, by hand: until 0.5 s five points, point i at (2i, 16 t i, 0); from 0.5 s nine new points on a
  // quarter circle of radius 8 about z, point j at (8 cos(j pi/16), 8 sin(j pi/16), 8 (t - 0.5)). Its tube is 0.5 in
  // radius; one picture unit for each nanometre here.
  const run = await open("curve", "curve-a"), R2 = Math.SQRT2;
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  const sweepOf = (id) => scene.sweeps.find((sweep) => sweep.shape.representation_id === id).tube;
  const tube = () => sweepOf("curve-0-tube"), line = () => sweepOf("curve-0-line");
  const centre = (sweep, ring) => [0, 1, 2].map((n) => sweep.centres[ring * 3 + n]);
  const onPoint = (sweep, k) => (sweep.pointRing[k] < 0 ? null : centre(sweep, sweep.pointRing[k]));
  const drawn = async (time, side = "at") => {
    await run.prepare(time, { side });
    return scene.place(time, side);
  };
  // Every ring of a tube stands on a recorded point or half way between it and a neighbour: no spline, no smoothing.
  const throughPoints = (sweep, places) => {
    for (let ring = 0; ring < sweep.rings; ring += 1) {
      const c = centre(sweep, ring), k = sweep.ringPoint[ring];
      const halves = [places[k - 1], places[k + 1]].filter(Boolean).map((other) => places[k].map((value, n) => (value + other[n]) / 2));
      assert.ok([places[k], ...halves].some((spot) => spot.every((value, n) => Math.abs(value - c[n]) < 1e-6)), `ring ${ring} of point ${k} at ${c} is on no recorded point and on no middle beside it`);
    }
  };
  // At 1/8 s point i is at (2i, 2i, 0): one piece through the five, on each point a ring, straight between them. The
  // tube has room for nine points, and the other four are not drawn.
  assert.equal(await drawn(1 / 8), 0);
  const first = [0, 1, 2, 3, 4].map((i) => [2 * i, 2 * i, 0]);
  for (let i = 0; i < 5; i += 1) near(onPoint(tube(), i), first[i]);
  assert.ok([5, 6, 7, 8].every((k) => tube().pointRing[k] === -1) && tube().pieces === 1);
  throughPoints(tube(), first);
  // A ring of a link is the tube's own radius round its centre, across the link's direction (1, 1, 0) / sqrt 2.
  const ring = tube().pointRing[1] + 1, base = ring * tube().round;
  for (let j = 0; j < tube().round; j += 1) {
    const v = [0, 1, 2].map((n) => tube().position[(base + j) * 3 + n] - centre(tube(), ring)[n]);
    near([Math.hypot(...v), (v[0] + v[1]) / R2], [0.5, 0]);
  }
  // The polyline through the same points, thinner: a line has no width in the run.
  for (let i = 0; i < 5; i += 1) near(onPoint(line(), i), first[i]);
  const radiusOf = (sweep) => Math.hypot(...[0, 1, 2].map((n) => sweep.position[sweep.pointRing[1] * sweep.round * 3 + n] - centre(sweep, sweep.pointRing[1])[n]));
  assert.ok(radiusOf(line()) < radiusOf(tube()));
  // Its material frames as ticks: at 1/4 s point 2 is at (4, 8, 0) and its frame is turned a quarter turn about +x, so
  // its own +y points along +z. The tick is three radii long from the point: centred at (4, 8, 0.75), 0.15 across.
  await drawn(1 / 4);
  const ticks = instances(scene);
  near(ticks["curve-0-tube:tick2"].at, [4, 8, 0.75]);
  near(ticks["curve-0-tube:tick2"].up, [0, 0, 1]);
  near(ticks["curve-0-tube:tick2"].size, [0.15, 1.5, 0.15]);
  near(ticks["curve-0-tube:tick0"].up, [0, 1, 0]); // point 0 is never turned
  // Just before 0.5 s: still the five points, the last at (8, 32, 0). At 0.5 s: the nine new ones, from (8, 0, 0) to
  // (0, 8, 0), each link a chord of 16 sin(pi/32).
  await drawn(0.5, "before");
  near(onPoint(tube(), 4), [8, 32, 0]);
  assert.equal(tube().pointRing[5], -1);
  await drawn(0.5);
  const second = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((j) => [8 * Math.cos((j * Math.PI) / 16), 8 * Math.sin((j * Math.PI) / 16), 0]);
  near(onPoint(tube(), 0), [8, 0, 0]);
  near(onPoint(tube(), 8), [0, 8, 0]);
  near(onPoint(tube(), 4), [4 * R2, 4 * R2, 0]);
  for (let k = 0; k < 8; k += 1) near([Math.hypot(...onPoint(tube(), k + 1).map((value, n) => value - onPoint(tube(), k)[n]))], [16 * Math.sin(Math.PI / 32)]);
  throughPoints(tube(), second);
  // At 0.75 s the middle point is missing: it has no ring and no tick, and the tube is two pieces, q0 to q3 and q5 to
  // q8, each capped round; its neighbours are drawn, at z = 2.
  await drawn(0.75);
  const lifted = second.map(([x, y]) => [x, y, 2]);
  assert.deepEqual([tube().pointRing[4], tube().pieces], [-1, 2]);
  assert.ok(gone(instances(scene)["curve-0-tube:tick4"]));
  near(onPoint(tube(), 3), lifted[3]);
  near(onPoint(tube(), 5), lifted[5]);
  throughPoints(tube(), lifted.map((place, k) => (k === 4 ? null : place)));
  // The picture's middle at the start, when the five points lie from (0, 0, 0) to (8, 0, 0): (4, 0, 0), reaching 4.5 with the tube's radius.
  await run.prepare(0);
  const bounds = boundsOf(run, 0);
  near(bounds.centre, [4, 0, 0]);
  near([bounds.radius], [4.5]);
  scene.dispose();
});

test("a press on a curve picks one of its points, and the inspector shows that point by its own id at the playhead", async () => {
  // The curve fixture, by hand (section 13.5): at 1/4 s point p3 is at (2 * 3, 16 * 0.25 * 3, 0) = (6, 12, 0), 6 nm
  // along the curve's material; its frame is turned by 3 pi 0.25 about +x, the quaternion (sin 3pi/8, 0, 0, cos 3pi/8)
  // = (0.92388, 0, 0, 0.38268); its value is 3 + 8 * 0.25 = 5. 1/4 s is a saved sample (every 1/8 s).
  const run = await open("curve", "curve-a"), P3 = "spatial-point:curve-a:curve-0-centerline:p3";
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  await run.prepare(0.25);
  scene.place(0.25);
  const tube = scene.sweeps.find((sweep) => sweep.shape.representation_id === "curve-0-tube");
  // A real ray straight down onto p3 meets the tube's top there, in the rings that stand on p3: the press picks p3.
  const [hit] = new T.Raycaster(new T.Vector3(6, 12, 10), new T.Vector3(0, 0, -1)).intersectObject(tube.mesh);
  assert.ok(hit && Math.abs(hit.point.z - 0.5) < 1e-3, "the ray meets the tube's top, half a nanometre above p3");
  assert.equal(tube.mesh.userData.pick(hit), P3);
  // Half way between p3 and p4 the second half of the link is p4's.
  const [beyond] = new T.Raycaster(new T.Vector3(7.2, 14.4, 10), new T.Vector3(0, 0, -1)).intersectObject(tube.mesh);
  assert.equal(tube.mesh.userData.pick(beyond), "spatial-point:curve-a:curve-0-centerline:p4");
  // A press on the tick of a material frame picks the point it stands on.
  const ticks = scene.forms.get("cylinder:mark");
  assert.equal(ticks.mesh.userData.pick({ instanceId: ticks.parts.findIndex((item) => item.part === "tick" && item.k === 2) }), "spatial-point:curve-a:curve-0-centerline:p2");
  scene.dispose();

  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "curve")), document: null });
  await lens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  const at = async (time) => {
    await lens.arms[0].run.prepare(time);
    lens.player.seek(time);
  };
  await at(0.25);
  // A point is known by its curve and its id at any time; an id the curve never had, or a track that is no curve, is not.
  assert.deepEqual([P3, "spatial-point:curve-a:curve-0-centerline:p9", "spatial-point:curve-a:curve-0-value:p3"].map((id) => lens.has(id)), [true, false, false]);
  const panel = lens.describe(P3);
  assert.equal(panel.label, "Point p3");
  assert.deepEqual(panel.facts.slice(0, 9), [
    ["Run", "Two epochs"],
    ["Run time", "0.25 s"],
    ["Of the curve", "A curve (Centerline)"],
    ["Its epoch", "e0, point 4 of 5"],
    ["Along its material", "6 nm"],
    ["Centerline", "(6, 12, 0) nm · simulated"],
    ["Material frames", "(0.92388, 0, 0, 0.38268) as x, y, z, w · simulated"],
    ["A value at each point", "5 · simulated"],
    ["How its values were got", "a saved sample, saved at 0.25 s"],
  ]);
  assert.deepEqual(panel.opens[0].items, [{ id: "spatial:curve-a:curve-0", label: "A curve" }]);
  // The curve's own panel lists its points at the time, each to be chosen.
  assert.deepEqual(lens.describe("spatial:curve-a:curve-0").opens[0].items.map((item) => item.label), ["Point p0", "Point p1", "Point p2", "Point p3", "Point p4"]);
  // At 0.75 s the curve's points are its second epoch's, q0 to q8: p3 is none of them, and q4 is missing from the
  // centerline and its frames (its value, saved on its own, is 4 + 8 (0.75 - 0.5) = 6).
  await at(0.75);
  assert.deepEqual(lens.describe(P3).facts.find(([label]) => label === "Its place"), ["Its place", "Not a point of the curve at this time: its points then are those of its epoch e1."]);
  const q4 = Object.fromEntries(lens.describe("spatial-point:curve-a:curve-0-centerline:q4").facts);
  assert.deepEqual([q4.Centerline, q4["Material frames"], q4["A value at each point"], q4["Along its material"]], ["No value: this point is missing from the run at this time · simulated", "No value · simulated", "6 · simulated", "6.2832 nm"]); // q4 is 4 pi / 2 = 2 pi nm along its material
  lens.dispose();
});

/** Each corner of face f of a surface's mesh as it is drawn: where it stands in the picture, its colour (linear) and whether it is in the look of no value; for a mesh laid out by its corners' regions, each of the region's four places. */
function cornersOf(drawing, f) {
  const mesh = drawing.current, per = mesh.layout === "regions" ? 4 : 1, out = [];
  drawing.mesh.updateMatrixWorld(true);
  for (let c = mesh.faceOffsets[f]; c < mesh.faceOffsets[f + 1]; c += 1) {
    for (let g = c * per; g < (c + 1) * per; g += 1) out.push({ vertex: mesh.faceVertices[c], at: new T.Vector3().fromBufferAttribute(mesh.geometry.attributes.position, g).applyMatrix4(drawing.mesh.matrixWorld).toArray(), colour: Array.from(mesh.colour.subarray(g * 3, g * 3 + 3)), blank: mesh.look[g * 4 + 2] });
  }
  return out;
}
const linearOf = (r, g, b) => new T.Color().setRGB(r / 255, g / 255, b / 255, T.SRGBColorSpace).toArray();
const tone = (found, wanted) => found.every((corner) => corner.blank === 0 && corner.colour.every((value, n) => Math.abs(value - wanted[n]) < 1e-6));

test("a surface is drawn face by face between its recorded vertices, in the epoch the time lies in, and never blended across a change of epoch", async () => {
  // The sheet fixture, by hand: seven six-sided cells at z = 0, cell k about c_k = (0, 0), (3, 2), (0, 4), (-3, 2),
  // (-3, -2), (0, -4), (3, -2), its corners c_k + (2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2); face k is cell k
  // until 0.5 s. One picture unit for each nanometre, about the world's origin.
  const run = await open("sheet", "sheet-a"), scene = new ArmScene(run, { scale: 1, colours: COLOURS }), drawing = scene.surfaces[0];
  const drawn = async (time, side = "at") => {
    await run.prepare(time, { side });
    scene.place(time, side);
    return drawing.current;
  };
  const places = (f) => cornersOf(drawing, f).flatMap((corner) => corner.at);
  const hexagon = (cx, cy) => [[2, 0], [1, 2], [-1, 2], [-2, 0], [-1, -2], [1, -2]].flatMap(([x, y]) => [cx + x, cy + y, 0]);
  let mesh = await drawn(0.25);
  assert.deepEqual([drawing.mesh.visible, mesh.epoch, mesh.faceCount], [true, "e0", 7]);
  near(places(0), hexagon(0, 0));
  near(places(3), hexagon(-3, 2));
  // Each six-sided face is cut into four triangles for drawing only: 28 in all, each within its own face, and together as
  // large as the face, 12 nm², so that none lies outside it or over another.
  const areas = (current) => {
    const index = current.geometry.index.array, p = current.geometry.attributes.position, a = new T.Vector3(), b = new T.Vector3(), c = new T.Vector3(), sum = new Array(current.faceCount).fill(0);
    for (let k = 0; k < current.geometry.index.count; k += 3) {
      assert.ok(current.faceOf[index[k]] === current.faceOf[index[k + 1]] && current.faceOf[index[k]] === current.faceOf[index[k + 2]], "a triangle within one face");
      a.fromBufferAttribute(p, index[k]);
      b.fromBufferAttribute(p, index[k + 1]).sub(a);
      c.fromBufferAttribute(p, index[k + 2]).sub(a);
      sum[current.faceOf[index[k]]] += b.cross(c).length() / 2;
    }
    return sum;
  };
  assert.equal(mesh.geometry.index.count, 28 * 3);
  near(areas(mesh), new Array(7).fill(12));
  // Both of its sides are drawn, each face flat in its own plane's light.
  assert.deepEqual([drawing.mesh.material.side, drawing.mesh.material.flatShading], [T.DoubleSide, true]);
  // Its faces are entities, the cells of a sheet: the seam between two is drawn, a line along each face's outline from
  // each corner to the next, 42 corners and so 84 ends, and a press goes through them to the face.
  const seams = drawing.seams.geometry.attributes.position;
  assert.deepEqual([drawing.seams.visible, seams.count, drawing.seams.userData.unpickable], [true, 84, true]);
  drawing.seams.updateMatrixWorld(true);
  const end = (k) => new T.Vector3().fromBufferAttribute(seams, k).applyMatrix4(drawing.seams.matrixWorld).toArray();
  near([...end(0), ...end(1), ...end(10), ...end(11)], [2, 0, 0, 1, 2, 0, 1, -2, 0, 2, 0, 0]); // cell 0's first edge, and its last, back to its first corner
  // Just before 0.5 s, the first epoch still: cell 3 whole. At 0.5 s, the second: eight faces, cell 3 divided along its
  // middle into cell 7 above and cell 8 below, each a face of four corners, cut into two triangles: 6 x 4 + 2 x 2 = 28.
  mesh = await drawn(0.5, "before");
  assert.deepEqual([mesh.epoch, mesh.faceCount], ["e0", 7]);
  mesh = await drawn(0.5);
  assert.deepEqual([mesh.epoch, mesh.faceCount, mesh.geometry.index.count], ["e1", 8, 28 * 3]);
  near(places(6), [-1, 2, 0, -2, 4, 0, -4, 4, 0, -5, 2, 0]);
  near(places(7), [-5, 2, 0, -4, 0, 0, -2, 0, 0, -1, 2, 0]);
  near(areas(mesh).slice(6), [6, 6]);
  // Each epoch's mesh is built the first time it is shown, and kept: at 0.25 s again, the first epoch's is drawn, its own buffers.
  const first = drawing.meshes.get("e0").geometry;
  mesh = await drawn(0.25);
  assert.ok(mesh.geometry === first && drawing.mesh.geometry === first && drawing.meshes.size === 2);
  // The picture is fitted to its vertices: their box runs from -5 to 5 along x and from -6 to 6 along y, so its middle
  // is the origin, and the farthest of them, (1, 6) and its like, are sqrt(37) from it.
  const bounds = boundsOf(run, 0.25);
  near(bounds.centre, [0, 0, 0]);
  near([bounds.radius], [Math.sqrt(37)]);
  scene.dispose();

  // The body's surface, growing: each vertex but the middle one moves from p at 0 s to p (1 + t) at t, linear between
  // samples 1/4 s apart. At 1/8 s, between the first two, face 0, (v0, v1, v2), stands at (0, 0, 0), (2.25, 0, 0) and
  // (1.125, 2.25, 0); at 0.375 s at (0, 0, 0), (2.75, 0, 0) and (1.375, 2.75, 0), written into the same buffers. At 0.75 s,
  // a saved sample of the second epoch of twelve faces, face 0 is (v0, v1, v7), v7 the middle of the edge from v1 to v2,
  // (1.5, 1): (0, 0, 0), (3.5, 0, 0) and (2.625, 1.75, 0).
  const grow = await open("surface", "surface-b"), body = new ArmScene(grow, { scale: 1, colours: COLOURS }), surface = body.surfaces[0];
  const at = async (time) => {
    await grow.prepare(time);
    body.place(time);
    return cornersOf(surface, 0).flatMap((corner) => corner.at);
  };
  near(await at(1 / 8), [0, 0, 0, 2.25, 0, 0, 1.125, 2.25, 0]);
  const buffer = surface.current.position;
  near(await at(0.375), [0, 0, 0, 2.75, 0, 0, 1.375, 2.75, 0]);
  assert.ok(surface.current.position === buffer, "a moving surface is written into its epoch's own buffers");
  near(await at(0.75), [0, 0, 0, 3.5, 0, 0, 2.625, 1.75, 0]);
  assert.equal(surface.current.faceCount, 12);
  // At 1 s v3 has no saved place: the two faces it is a corner of, face 3 (v0, v8, v3) and face 4 (v0, v3, v9), are not
  // drawn, each folded to one point; the ten others are, face 0 at (0, 0, 0), (4, 0, 0) and (3, 2, 0).
  near(await at(1), [0, 0, 0, 4, 0, 0, 3, 2, 0]);
  for (const f of [3, 4]) {
    const folded = cornersOf(surface, f).map((corner) => corner.at);
    assert.ok(folded.every((place) => place.every((value, n) => value === folded[0][n])), `face ${f} folded to one point`);
  }
  near([areas(surface.current)[2], areas(surface.current)[3]], [4, 0]); // face 2, (v0, v2, v8), at (0, 0), (2, 4) and (0, 4); face 3 folded
  body.dispose();

  // A face that is not convex is cut in its own plane, not fanned from a corner: a U of eight corners, (0, 0), (3, 0),
  // (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3), a square of 9 with a notch 1 wide and 2 deep, 7 in all. Six triangles,
  // as large together as the U, each in it (a fan from the first corner would also cover the notch: 11).
  const u = [[0, 0], [3, 0], [3, 3], [2, 3], [2, 1], [1, 1], [1, 3], [0, 3]];
  const cut = cutFaces(Uint32Array.of(0, 8), Uint32Array.from(u.keys()), Float64Array.from(u.flatMap(([x, y]) => [x, y, 0])));
  const triangle = (k) => [0, 1, 2].map((n) => u[cut[k + n]]);
  const size = (k) => {
    const [a, b, c] = triangle(k);
    return Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2;
  };
  assert.equal(cut.length, 6 * 3);
  near([[0, 3, 6, 9, 12, 15].reduce((sum, k) => sum + size(k), 0)], [7]);
  for (const k of [0, 3, 6, 9, 12, 15]) {
    const [x, y] = [0, 1].map((n) => triangle(k).reduce((sum, corner) => sum + corner[n], 0) / 3);
    assert.ok(!(x > 1 && x < 2 && y > 1), `triangle ${k / 3} lies in the notch`);
  }
});

/** Vertex g of one of a drawing's meshes (its top, a slab's `bottom` or its `walls`) as it is drawn: where it stands in the picture. */
const drawnAt = (drawing, g, part = drawing.mesh) => {
  let root = part;
  while (root.parent) root = root.parent;
  root.updateMatrixWorld(true);
  return new T.Vector3().fromBufferAttribute(part.geometry.attributes.position, g).applyMatrix4(part.matrixWorld).toArray();
};
/** How many walls a slab's epoch has: two triangles each. */
const wallsOf = (mesh) => mesh.walls.index.count / 6;
/** What a press along a ray picks among an object's meshes, as the stage picks: the first hit that names a part, through what is unpickable. */
function pickAlong(object, origin, direction) {
  object.updateMatrixWorld(true);
  for (const hit of new T.Raycaster(new T.Vector3(...origin), new T.Vector3(...direction)).intersectObject(object, true)) {
    let id = null, through = false, shown = true;
    for (let node = hit.object; node; node = node.parent) {
      if (!node.visible) shown = false;
      if (node.userData.unpickable) through = true;
      if (id === null && node.userData.pick) id = node.userData.pick(hit);
    }
    if (shown && !through && id) return { id, point: hit.point.toArray() };
  }
  return null;
}

test("a flat sheet of cells is drawn as a slab: each cell a prism under its recorded top, one thickness, walls at its rim", async () => {
  // The junctions fixture's sheet, by hand: four squares of side 2 at z = 0.5, cell-0 (v0 v1 v2 v3) at (0, 0), (2, 0), (2, 2),
  // (0, 2); it says it is flat, and its faces are cells. Its cells' size is the square root of their mean area, 4: 2 nm,
  // and the slab is an eighth of that deep, 0.25 nm, below the top along the frame's -z: cell-0's bottom at z = 0.25. One
  // picture unit for each nanometre, about the world's origin.
  assert.equal(SLAB, 1 / 8);
  const run = await open("junctions", "junctions-a");
  await run.prepare(0);
  assert.equal(sheetDepth(run, "sheet-0-surface"), 0.25);
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS }), drawing = scene.surfaces[0];
  scene.place(0.25);
  drawing.mesh.updateMatrixWorld(true);
  const mesh = drawing.current, count = mesh.count;
  assert.ok(drawing.slab && mesh instanceof SlabMesh && mesh.total === count && count === 16, "a slab's top: a vertex for each corner, as a skin's");
  near(cornersOf(drawing, 0).flatMap((corner) => corner.at), [0, 0, 0.5, 2, 0, 0.5, 2, 2, 0.5, 0, 2, 0.5]);
  // Its bottom is the top's own geometry drawn again, 0.25 below it: cell-0's bottom at z = 0.25.
  assert.ok(drawing.bottom.geometry === mesh.geometry && drawing.bottom.parent === drawing.mesh, "the bottom draws the top's geometry");
  near([0, 1, 2, 3].flatMap((c) => drawnAt(drawing, c, drawing.bottom)), [0, 0, 0.25, 2, 0, 0.25, 2, 2, 0.25, 0, 2, 0.25]);
  // Walls at the rim: the eight outer edges, two of each cell (cell-0's from v0 to v1, along y = 0, first, and from v3 to
  // v0, along x = 0); none inside, where two cells share an edge and their tops cover it.
  assert.ok(drawing.walls.geometry === mesh.walls && wallsOf(mesh) === 8);
  const index = mesh.walls.index.array;
  near([index[0], index[1], index[2], index[5]].flatMap((g) => drawnAt(drawing, g, drawing.walls)), [0, 0, 0.5, 2, 0, 0.5, 2, 0, 0.25, 0, 0, 0.25]);
  // The top's normals are +z whichever way round the faces' corners go; a wall's, at v0, outward from its face's middle.
  near([...mesh.normal.subarray(0, 3), ...mesh.walls.attributes.normal.array.subarray(index[0] * 3, index[0] * 3 + 3)], [0, 0, 1, -Math.SQRT1_2, -Math.SQRT1_2, 0]);
  // A press from above or from below picks the cell; one onto the rim's wall from the side, its cell too.
  assert.deepEqual([pickAlong(drawing.mesh, [3, 1, 10], [0, 0, -1])?.id, pickAlong(drawing.mesh, [3, 1, -10], [0, 0, 1])?.id, pickAlong(drawing.mesh, [10, 1, 0.4], [-1, 0, 0])?.id], ["spatial:junctions-a:cell-1", "spatial:junctions-a:cell-1", "spatial:junctions-a:cell-1"]);
  // The opening view is fitted to the slab: x and y from 0 to 4, z from 0.25 to 0.5, so its middle is (2, 2, 0.375), and its
  // farthest corners, (0, 0, 0.5) and its like, are sqrt(4 + 4 + 1/64) from it.
  const bounds = boundsOf(run, 0.25);
  near(bounds.centre, [2, 2, 0.375]);
  near([bounds.radius], [Math.sqrt(8 + 1 / 64)]);
  scene.dispose();

  // A sheet of cells that does not say it is flat (the fixture sheet) stays a skin: no bottom, no walls.
  const unflat = await open("sheet", "sheet-a"), unflatScene = new ArmScene(unflat, { scale: 1, colours: COLOURS });
  await unflat.prepare(0.25);
  unflatScene.place(0.25);
  assert.ok(!unflatScene.surfaces[0].slab && unflatScene.surfaces[0].bottom === null && unflatScene.surfaces[0].walls === null && !(unflatScene.surfaces[0].current instanceof SlabMesh) && !unflatScene.surfaces[0].current.walls);
  unflatScene.dispose();
  // The flat body of the same fixture says it is flat too, but its faces are no entities: one body's surface, a skin.
  const body = await open("junctions", "members-b"), skin = new ArmScene(body, { scale: 1, colours: COLOURS });
  await body.prepare(0.25);
  skin.place(0.25);
  assert.ok(!skin.surfaces[0].slab && !(skin.surfaces[0].current instanceof SlabMesh) && skin.surfaces[0].current instanceof EpochMesh && skin.surfaces[0].current.total === skin.surfaces[0].current.count);
  skin.dispose();

  // The fixture tool's dividing sheet saying it is flat (a test's own package): seven hexagons at z = 0 of area 12 each, so
  // its slab is sqrt(12) / 8 deep, from its first epoch at 0 s; at 0.5 s cell-3 divides into cell-7 and cell-8, of area 6
  // each, and the second epoch's slab is as deep. Its rim is the flower's 18 outer edges in both epochs; e0 is 28
  // triangles on top (each hexagon 4), e1 6 x 4 + 2 x 2 = 28.
  const sheetRun = await (await openPackage(folderResolver(path.join(own, "flat-sheet")))).openRun("sheet-a"), deep = Math.sqrt(12) / 8;
  const flat = new ArmScene(sheetRun, { scale: 1, colours: COLOURS }), slab = flat.surfaces[0];
  const shown = async (time, side = "at") => {
    await sheetRun.prepare(time, { side });
    flat.place(time, side);
    slab.mesh.updateMatrixWorld(true);
    return slab.current;
  };
  await sheetRun.prepare(0);
  near([sheetDepth(sheetRun, "sheet-0-surface")], [deep]);
  let epoch = await shown(0.25);
  assert.deepEqual([epoch.epoch, epoch.faceCount, wallsOf(epoch)], ["e0", 7, 18]);
  epoch = await shown(0.75);
  assert.deepEqual([epoch.epoch, epoch.faceCount, wallsOf(epoch), slab.bottom.geometry === epoch.geometry, slab.walls.geometry === epoch.walls], ["e1", 8, 18, true, true]);
  // cell-7, face 6 of e1: its top at (-1, 2, 0), (-2, 4, 0), (-4, 4, 0) and (-5, 2, 0), its bottom sqrt(12) / 8 below.
  const start = epoch.faceOffsets[6];
  near([0, 1, 2, 3].flatMap((c) => drawnAt(slab, start + c, slab.bottom)), [-1, 2, -deep, -2, 4, -deep, -4, 4, -deep, -5, 2, -deep]);
  // A press on a wall of the rim picks its cell: along y = 2.5 at z = -0.2 from +x, onto cell-1's edge from (5, 2) to (4, 4).
  const side = pickAlong(slab.mesh, [20, 2.5, -0.2], [-1, 0, 0]);
  assert.equal(side?.id, "spatial:sheet-a:cell-1");
  near([side.point[0]], [4.75]);
  flat.dispose();
  // Coloured by the cells' value, k + t from 0 to 9: at 0.5 s cell-4, face 3 of e1, holds 4.5, the ramp's middle, on its
  // top (which its bottom draws) and its walls alike; on a scale that has no value at all, every face is in the look of no
  // value, its walls too.
  const cells = await rangeOf(sheetRun, "cell-value"), stops = sequenceStops(null, false);
  const coloured = new ArmScene(sheetRun, { scale: 1, colours: COLOURS, colouring: { trackId: "cell-value", scale: scaleOf(sheetRun.tracks.get("cell-value"), [cells], { arms: [{ run: sheetRun, label: "a" }] }) } });
  await sheetRun.prepare(0.5);
  coloured.place(0.5);
  const painted = coloured.surfaces[0].current, middle = new T.Color(stops[2]).toArray();
  const ofFour = (array, g, size) => Array.from(array.subarray(g * size, g * size + 3));
  for (let c = painted.faceOffsets[3]; c < painted.faceOffsets[4]; c += 1) assert.ok(painted.look[c * 4 + 2] === 0 && ofFour(painted.colour, c, 3).every((value, n) => Math.abs(value - middle[n]) < 1e-6), `corner ${c}`);
  const fours = [...painted.wallSource.keys()].filter((k) => painted.faceOf[painted.wallSource[k]] === 3);
  assert.ok(fours.length > 0 && fours.every((k) => [2 * k, 2 * k + 1].every((v) => painted.wallLook[v * 4 + 2] === 0 && ofFour(painted.wallColour, v, 3).every((value, n) => Math.abs(value - middle[n]) < 1e-6))), "cell-4's walls");
  coloured.dispose();
  const none = new ArmScene(sheetRun, { scale: 1, colours: COLOURS, colouring: { trackId: "cell-value", scale: scaleOf(sheetRun.tracks.get("cell-value"), [{ count: 0, low: Infinity, high: -Infinity, codes: new Set(), note: null }], { arms: [] }) } });
  none.place(0.5);
  const blank = none.surfaces[0].current;
  assert.ok(Array.from({ length: blank.total }, (_, g) => blank.look[g * 4 + 2]).every((flag) => flag === 1) && Array.from({ length: 2 * blank.wallSource.length }, (_, v) => blank.wallLook[v * 4 + 2]).every((flag) => flag === 1), "no value, top and walls");
  none.dispose();

  // A test's own package (sheet-cases): two cells of side 2 at z = 0, cell-a (v0 v1 v2 v3) counter-clockwise from (0, 0) and
  // cell-b (v1 v2 v4 v5) clockwise from (2, 0), a slab 2/8 = 0.25 deep. In masked-a v4 and v5 move outward to (4 + t, y)
  // and v4 has no saved place at 0.5 s: its vertices may be missing, so walls stand on every edge of every face, 4 + 4 = 8,
  // not on the rim's 6 alone, cell-a's first (wall 0, v0 to v1), then its next round, then cell-b's (wall 4, v1 to v2).
  // Shown first where v4 is missing (0.5 s): cell-b is folded to one point, and its walls with it (each wall's two top
  // corners at one place, its two bottom ones at another); cell-a's wall on their edge (wall 1), from (2, 0) to (2, 2) and
  // 0.25 down, stands in sight, its corner at v1 turned outward from cell-a's middle, along (1, -1). At 0.75 s cell-b is
  // drawn again: its outer wall (wall 6) from v4 (4.75, 2) to v5 (4.75, 0), its corner at v5 turned outward from cell-b's
  // middle when it was first drawn, (3.375, 1), along (1.375, -1). Shown first at 0.25 s instead, that corner is turned from
  // its middle then, (3.125, 1), along (1.125, -1); and at 0.5 s cell-a's wall on their edge stands as before.
  const masked = await cases("masked-a");
  await masked.prepare(0);
  const wallAt = (slab, w) => {
    const index = slab.current.walls.index.array;
    return [index[w * 6], index[w * 6 + 1], index[w * 6 + 2], index[w * 6 + 5]].map((g) => drawnAt(slab, g, slab.walls));
  };
  const turnedAt = (slab, w, k) => Array.from(slab.current.walls.attributes.normal.array.subarray(slab.current.walls.index.array[w * 6 + k] * 3, slab.current.walls.index.array[w * 6 + k] * 3 + 3));
  const outward = (x, y) => [x / Math.hypot(x, y), y / Math.hypot(x, y), 0];
  const caseAt = async (scene, time) => {
    await scene.run.prepare(time);
    scene.place(time);
    scene.surfaces[0].mesh.updateMatrixWorld(true);
    return scene.surfaces[0].current;
  };
  const late = new ArmScene(masked, { scale: 1, colours: COLOURS }), lateSlab = late.surfaces[0];
  let shownNow = await caseAt(late, 0.5);
  assert.deepEqual([lateSlab.slab, lateSlab.depth, wallsOf(shownNow)], [true, 0.25, 8]);
  near(wallAt(lateSlab, 1).flat(), [2, 0, 0, 2, 2, 0, 2, 2, -0.25, 2, 0, -0.25]);
  for (const w of [4, 5, 6, 7]) {
    const [a, b, c, d] = wallAt(lateSlab, w);
    near([...a, ...d], [...b, ...c]);
  }
  near(turnedAt(lateSlab, 1, 0), outward(1, -1));
  shownNow = await caseAt(late, 0.75);
  near(wallAt(lateSlab, 6).flat(), [4.75, 2, 0, 4.75, 0, 0, 4.75, 0, -0.25, 4.75, 2, -0.25]);
  near(turnedAt(lateSlab, 6, 1), outward(1.375, -1));
  late.dispose();
  const early = new ArmScene(masked, { scale: 1, colours: COLOURS }), earlySlab = early.surfaces[0];
  shownNow = await caseAt(early, 0.25);
  near(turnedAt(earlySlab, 6, 1), outward(1.125, -1));
  shownNow = await caseAt(early, 0.5);
  near(wallAt(earlySlab, 1).flat(), [2, 0, 0, 2, 2, 0, 2, 2, -0.25, 2, 0, -0.25]);
  early.dispose();
  // Coloured by the state of each vertex, a category (rim at v0 and v3, shared at v1 and v2, outer at v4 and v5: the tones
  // #0072b2, #e69f00 and #c3003c), each corner's part of a face is in its vertex's tone, and so is each wall, two on each
  // edge, 16 in all: cell-a's first from v0 (0, 0) to its edge's middle (1, 0) in rim's tone, the next from (1, 0) to v1
  // (2, 0) in shared's.
  const states = new ArmScene(masked, { scale: 1, colours: COLOURS, colouring: { trackId: "vertex-state", scale: scaleOf(masked.tracks.get("vertex-state"), [await rangeOf(masked, "vertex-state")], { arms: [{ run: masked, label: "a" }] }) } });
  shownNow = await caseAt(states, 0.25);
  assert.deepEqual([shownNow.layout, wallsOf(shownNow)], ["regions", 16]);
  near([...wallAt(states.surfaces[0], 0), ...wallAt(states.surfaces[0], 1)].flat(), [0, 0, 0, 1, 0, 0, 1, 0, -0.25, 0, 0, -0.25, 1, 0, 0, 2, 0, 0, 2, 0, -0.25, 1, 0, -0.25]);
  const toneOf = (w, k) => Array.from(shownNow.wallColour.subarray(shownNow.walls.index.array[w * 6 + k] * 3, shownNow.walls.index.array[w * 6 + k] * 3 + 3));
  near([0, 2].flatMap((k) => [...toneOf(0, k), ...toneOf(1, k)]), [...linearOf(0, 114, 178), ...linearOf(230, 159, 0), ...linearOf(0, 114, 178), ...linearOf(230, 159, 0)]);
  states.dispose();
  // see-a: the same two cells, still, flat and see-through: its top, its bottom and its walls (the rim's 6) are each glass
  // from both sides, outermost in the glass's order, the far side first; none casts a shadow, and each takes the shadows
  // of what is round it (spatial_finish.js); a press from above takes the cell under it through the glass.
  const seen = await cases("see-a");
  await seen.prepare(0.25);
  const glassy = new ArmScene(seen, { scale: 1, colours: COLOURS }), glass = glassy.surfaces[0];
  glassy.place(0.25);
  assert.deepEqual([glass.see, glass.slab, wallsOf(glass.current)], [true, true, 6]);
  for (const [name, part] of [["top", glass.mesh], ["bottom", glass.bottom], ["walls", glass.walls]]) {
    const back = part.userData.back;
    assert.deepEqual([part.material.userData.see, back?.material.userData.see, part.renderOrder, back?.renderOrder, part.castShadow, back?.castShadow, part.receiveShadow, back?.receiveShadow, back?.geometry === part.geometry], ["front", "back", SEE_ORDER.outerFront, SEE_ORDER.outerBack, false, false, true, true, true], name);
  }
  assert.equal(pickAlong(glassy.group, [1, 1, 10], [0, 0, -1])?.id, "spatial:see-a:cell-a");
  glassy.dispose();

  // On the view's lens: the picture is fitted to the slab from the start (x from -5 to 5, y from -6 to 6, z from -sqrt(12) / 8
  // to 0), and the legend says in one sentence that its thickness is the picture's own.
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(own, "flat-sheet")), document: null });
  await lens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  near(lens.arms[0].centre, [0, 0, -deep / 2]);
  assert.ok(lens.chrome().legend.note.text.includes("A flat sheet is drawn as a slab whose thickness is the picture's own."));
  lens.dispose();
});

/** The vertices of a shape's instance as the scene draws it: its form's geometry at its level, through its instance's matrix, in the picture (a flat list of [x, y, z]). */
function drawnOf(scene, representation) {
  for (const form of scene.forms.values()) {
    const k = form.parts.findIndex((item) => item.shape.representation_id === representation);
    if (k < 0) continue;
    const matrix = new T.Matrix4(), p = form.mesh.geometry.attributes.position, out = [];
    form.mesh.getMatrixAt(k, matrix);
    for (let v = 0; v < p.count; v += 1) out.push(new T.Vector3(p.getX(v), p.getY(v), p.getZ(v)).applyMatrix4(matrix).toArray());
    return { form: form.key, vertices: out };
  }
  return null;
}
/** The least distance from a point to any of these vertices. */
const nearest = (vertices, point) => Math.min(...vertices.map((v) => Math.hypot(v[0] - point[0], v[1] - point[1], v[2] - point[2])));
/** The box of these vertices: [low x, y, z, high x, y, z]. */
const boxOf = (vertices) => [0, 1, 2].map((n) => Math.min(...vertices.map((v) => v[n]))).concat([0, 1, 2].map((n) => Math.max(...vertices.map((v) => v[n]))));
/** A swept form's reach in its own coordinates, its axis +y: [least across, most across, lowest, highest]. */
function sweptReach(body) {
  const p = body.ensure().attributes.position, across = [], along = [];
  for (let k = 0; k < p.count; k += 1) {
    across.push(Math.hypot(p.getX(k), p.getZ(k)));
    along.push(p.getY(k));
  }
  return [Math.min(...across), Math.max(...across), Math.min(...along), Math.max(...along)];
}

test("the six forms are drawn from their declared dimensions where their frames put them, turned with the frame, and swept where they turn", async () => {
  // By hand (make_replay_fixtures.py, forms), in nm, one picture unit for each and about the world's origin. The body's
  // frame is the world's. The wheel's frame turns about the +z of a mount at (0, 0, 4) by 2 pi t (an eighth of a turn
  // each 1/8 s, at a constant rate between): a point (x, y, z) of it is at (x cos a - y sin a, x sin a + y cos a, z + 4).
  const run = await open("forms", "forms-a");
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  await run.prepare(0.25);
  assert.equal(scene.place(0.25), 0);
  const drawn = (id) => drawnOf(scene, id);
  // The body, an ellipsoid of radii (6, 4, 3) about the origin: from -6 to 6 along x, -4 to 4 along y, -3 to 3 along z.
  // (Its form is the unit sphere sized along its axes, its own +y along x, the longest: its poles are at (6, 0, 0) and
  // (-6, 0, 0) exactly.)
  const body = drawn("body-shape");
  near(boxOf(body.vertices), [-6, -4, -3, 6, 4, 3], 1e-5);
  near([nearest(body.vertices, [6, 0, 0]), nearest(body.vertices, [-6, 0, 0])], [0, 0], 1e-5);
  // The core, a box of sides (2, 2, 2) at (-2, 0, 0): from (-3, -1, -1) to (-1, 1, 1), its corners exactly.
  near(boxOf(drawn("core-shape").vertices), [-3, -1, -1, -1, 1, 1], 1e-6);
  // The collar, a cylinder along +z of length 1 and radius 0.75 at (0, 0, 3.5): its flat ends at z = 3 and 4, their
  // middles on its axis, its rim 0.75 from it.
  const collar = drawn("collar-shape").vertices;
  near([nearest(collar, [0, 0, 3]), nearest(collar, [0, 0, 4])], [0, 0], 1e-6);
  near([Math.max(...collar.map(([x, y]) => Math.hypot(x, y))), Math.min(...collar.map((v) => v[2])), Math.max(...collar.map((v) => v[2]))], [0.75, 3, 4], 1e-6);
  // The tip, a cone along -x of length 3 and base radius 1 at (-7.5, 0, 0): its base half its length behind its place,
  // at x = -6, on the body; its tip half ahead, at (-9, 0, 0); its base's rim 1 from its axis.
  const tip = drawn("tip-shape").vertices;
  near([nearest(tip, [-9, 0, 0]), nearest(tip, [-6, 0, 0])], [0, 0], 1e-6);
  near([Math.min(...tip.map((v) => v[0])), Math.max(...tip.map((v) => v[0])), Math.max(...tip.map(([, y, z]) => Math.hypot(y, z)))], [-9, -6, 1], 1e-6);
  // The wheel, a ring about +z of radius 2 and tube 0.25 at its frame's origin, the mount's place (0, 0, 4): every point of
  // its tube is 0.25 from its middle circle, 2 round the axis at z = 4, which turning leaves where it is; so at 1/4 s, a
  // quarter turn on, as at the start, its middle circle's points (2, 0, 4), (0, 2, 4), (-2, 0, 4) are each 0.25 from it.
  const wheel = drawn("wheel-shape").vertices;
  near([2, 0, 4].map((_, k) => nearest(wheel, [[2, 0, 4], [0, 2, 4], [-2, 0, 4]][k])), [0.25, 0.25, 0.25], 1e-5);
  near([Math.max(...wheel.map(([x, y]) => Math.hypot(x, y))), Math.min(...wheel.map(([x, y]) => Math.hypot(x, y))), Math.min(...wheel.map((v) => v[2])), Math.max(...wheel.map((v) => v[2]))], [2.25, 1.75, 3.75, 4.25], 1e-5);
  // The filament, a right-handed helix along +z of radius 0.5, pitch 1, length 4 and tube 0.125 at (2, 0, 2) of the
  // wheel's frame, starting towards +x. Its centreline runs from z = 0 to 4 of that frame, at a distance d along it at
  // (2, 0, 0) + 0.5 (cos 2 pi d, sin 2 pi d, 0) + (0, 0, d): turning from +x towards +z x +x = +y, as a right-handed screw
  // going along +z. In the wheel's frame: its low end at (2.5, 0, 0), a quarter turn on (d = 1/4) at (2, 0.5, 0.25), its
  // middle (d = 2) at (2.5, 0, 2) and its high end at (2.5, 0, 4). The tube is drawn 0.125 round each of these places.
  const helix = (t) => {
    const a = 2 * Math.PI * t, c = Math.cos(a), s = Math.sin(a), at = ([x, y, z]) => [x * c - y * s, x * s + y * c, z + 4];
    return [[2.5, 0, 0], [2, 0.5, 0.25], [2.5, 0, 2], [2.5, 0, 4]].map(at);
  };
  // At 1/4 s, a quarter turn on: (0, 2.5, 4), (-0.5, 2, 4.25), (0, 2.5, 6) and (0, 2.5, 8). A left-handed helix would turn
  // the other way, a quarter turn on at (2, -0.5, 0.25) of its frame, (0.5, 2, 4.25) here: the right-handed one's
  // centreline comes no nearer it than about 0.48 (half a turn on, d near 0.7), so it is more than 0.3 from its tube.
  const filament = drawn("filament-shape");
  near(helix(0.25).flat(), [0, 2.5, 4, -0.5, 2, 4.25, 0, 2.5, 6, 0, 2.5, 8], 1e-12);
  near(helix(0.25).map((point) => nearest(filament.vertices, point)), [0.125, 0.125, 0.125, 0.125], 1e-5);
  assert.ok(nearest(filament.vertices, [0.5, 2, 4.25]) > 0.3, "the hand is the declared one");
  // The same helix made left-handed, in the world: from its start towards -(+z x +x) = -y, a quarter turn on at
  // (2, -0.5, 0.25), where its tube is drawn 0.125 round; the right hand's quarter turn, (2, 0.5, 0.25), is not on it.
  const leftHanded = new ArmScene({ id: "made", shapes: new Map([["coil", { ...run.shapes.get("filament-shape"), representation_id: "coil", frame_id: "world", hand: "left" }]]), frames: new Map(), tracks: new Map(), view: { domains: [] }, entities: new Map(), frame: () => ({ available: true, position: [0, 0, 0], orientation: [0, 0, 0, 1] }) }, { scale: 1, colours: COLOURS });
  leftHanded.place(0);
  const coil = drawnOf(leftHanded, "coil");
  assert.equal(coil.form, "helix/left/2/8/0.25:illustrated");
  near([nearest(coil.vertices, [2.5, 0, 0]), nearest(coil.vertices, [2, -0.5, 0.25]), nearest(coil.vertices, [2.5, 0, 2]), nearest(coil.vertices, [2.5, 0, 4])], [0.125, 0.125, 0.125, 0.125], 1e-5);
  assert.ok(nearest(coil.vertices, [2, 0.5, 0.25]) > 0.3);
  leftHanded.dispose();
  // At 1/2 s, half a turn on, the frame has carried it round: its low end at (-2.5, 0, 4), its high end at (-2.5, 0, 8).
  await run.prepare(0.5);
  scene.place(0.5);
  near(helix(0.5).map((point) => nearest(drawnOf(scene, "filament-shape").vertices, point)), [0.125, 0.125, 0.125, 0.125], 1e-5);
  near([helix(0.5)[0], helix(0.5)[3]].flat(), [-2.5, 0, 4, -2.5, 0, 8], 1e-12);
  // Each form in its shape's finish, an illustration's (every shape here is drawn for context), and each a form of its
  // own; the helix is a declared form, not a curve: no swept tube is drawn for it.
  assert.deepEqual(["core-shape", "collar-shape", "tip-shape", "wheel-shape", "filament-shape"].map((id) => drawn(id).form), ["box:illustrated", "drum:illustrated", "cone:illustrated", "ring/0.125:illustrated", "helix/right/2/8/0.25:illustrated"]);
  assert.equal(scene.sweeps.length, 0);
  // How thick each is drawn (a mark on its entity is drawn no wider, and an illustration's rings are spaced by it): the
  // ellipsoid's least radius, half the box's least side, the cylinder's radius, half the cone's base, each tube's radius.
  assert.deepEqual(["body-shape", "core-shape", "collar-shape", "tip-shape", "wheel-shape", "filament-shape"].map((id) => scene.kinds[scene.shapeIndex.get(id)].thickness(1)), [3, 1, 0.75, 0.5, 0.25, 0.125]);
  // How far each reaches, for the opening view: at 1/4 s the box that holds every shape's reach runs along x from the
  // tip's place less its reach, -7.5 - sqrt(1.5^2 + 1^2), to the body's 6, along y from -6 to 6 (the body's radius 6
  // all round), and along z from -6 to the filament's place, z = 6, and its reach, sqrt(2^2 + 0.5^2) + 0.125. From that
  // box's middle the body reaches furthest: its 6 beyond the middle's distance from the origin.
  const bounds = boundsOf(run, 0.25), low = -7.5 - Math.sqrt(3.25), high = 6 + Math.sqrt(4.25) + 0.125, centre = [(low + 6) / 2, 0, (high - 6) / 2];
  near(bounds.centre, centre, 1e-9);
  near([bounds.radius], [Math.hypot(...centre) + 6], 1e-9);
  // Two shapes of one form and one set of dimensions share one geometry and one instanced mesh: the scene's forms are one
  // for each unit form and finish.
  assert.deepEqual([...scene.units.keys()].filter((key) => key.startsWith("helix") || key.startsWith("ring")).sort(), ["helix/right/2/8/0.25:1", "ring/0.125:1"]);
  // Each is drawn at the tessellation its size on the screen needs: a camera 400 units away (half a pixel to a unit over
  // 400 pixels at 90 degrees), the coarsest; 6 units away, the finest.
  const camera = new T.PerspectiveCamera(90, 1, 0.1, 1000);
  for (const [distance, level] of [[400, 0], [6, 2]]) {
    camera.position.set(0, 0, distance);
    scene.setView({ camera, height: 400 });
    assert.equal(scene.forms.get("helix/right/2/8/0.25:illustrated").level, level, `${distance} away`);
  }
  // Turned too fast to follow, what each sweeps out: the ring is the same all the way round the turn's axis, so it has
  // none and is drawn as it is; the shapes on the body's frame, which does not turn, have none; the filament's helix,
  // whose axis is 2 from the turn's and parallel to it, sweeps the ring from 2 - 0.5 - 0.125 = 1.375 to 2 + 0.5 + 0.125 =
  // 2.625 across the axis, from its low end's cap, 0.125 below the mount, to its high end's, 4.125 above it (to within
  // its round pieces, a 24th of a turn each, and the heights each is taken over).
  assert.deepEqual(scene.bodies.map((item) => item.shape.representation_id), ["filament-shape"]);
  near(sweptReach(scene.bodies[0]), [1.375, 2.625, -0.125, 4.125], 0.005);
  scene.setSharpness("wheel-frame", 0);
  scene.place(0.5);
  assert.ok(Object.values(instances(scene)).filter((part) => gone(part)).length === 1 && gone(instances(scene)["filament-shape:form"]), "only the filament gives way to its swept form; the ring is drawn sharp");
  scene.dispose();

  // A hand-made frame spun about +z through its origin. A box of sides (2, 2, 2) at (3, 0, 0) sweeps the ring from its
  // near face's 2 to its far corners' sqrt(4^2 + 1^2) across the axis, from -1 to 1 along it; a cylinder along +x of
  // length 2 and radius 0.5 at (3, 0, 0) from 2 to sqrt(4^2 + 0.5^2), -0.5 to 0.5; an ellipsoid of radii (2, 1, 1) about
  // the origin, filled to the axis, out to 2, -1 to 1. On the axis and the same all the way round it, nothing: a cylinder
  // and a cone along +z, an ellipsoid of radii (1, 1, 2), a ring about +z.
  const spun = { phase_attachment: { track_id: "spin", axis_in_mount: [0, 0, 1], mount: { position: [0, 0, 0], orientation: [0, 0, 0, 1] }, rest: { position: [0, 0, 0], orientation: [0, 0, 0, 1] } } };
  const shape = (id, kind, extra) => [id, { representation_id: id, entity_id: "e", frame_id: "spun", kind, origin: { kind: "illustrative" }, ...extra }];
  const made = new ArmScene({ id: "made", shapes: new Map([shape("box", "box", { size: [2, 2, 2], position: [3, 0, 0] }), shape("drum", "cylinder", { axis: [1, 0, 0], length: 2, radius: 0.5, position: [3, 0, 0] }), shape("long", "ellipsoid", { radii: [2, 1, 1] }), shape("upright", "cylinder", { axis: [0, 0, 1], length: 2, radius: 0.5 }), shape("cone", "cone", { axis: [0, 0, -1], length: 2, radius: 0.5 }), shape("tall", "ellipsoid", { radii: [1, 1, 2] }), shape("flat", "ring", { axis: [0, 0, 1], radius: 2, tube_radius: 0.25 })]), frames: new Map([["spun", { sound: true, frame: spun }]]), tracks: new Map(), view: { domains: [] }, entities: new Map() }, { scale: 1, colours: COLOURS });
  assert.deepEqual(made.bodies.map((item) => item.shape.representation_id), ["box", "drum", "long"]);
  near(sweptReach(made.bodies[0]), [2, Math.hypot(4, 1), -1, 1], 1e-6);
  near(sweptReach(made.bodies[1]), [2, Math.hypot(4, 0.5), -0.5, 0.5], 1e-6);
  near(sweptReach(made.bodies[2]), [0, 2, -1, 1], 0.002);
  made.dispose();
});

test("a see-through shape is glass in its finish, in order from every direction, casts no shadow, and a press through it takes what is inside it", async () => {
  // The body of the forms fixture says it is see-through: an ellipsoid of radii (6, 4, 3) about the origin, with the
  // core, a box of sides (2, 2, 2) at (-2, 0, 0), inside it. One picture unit for each nanometre.
  const run = await open("forms", "forms-a");
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  await run.prepare(0);
  scene.place(0);
  // Its glass: two instanced meshes of its form in its own finish (an illustration's), its far side and its near side,
  // each blended over what is behind it and writing no depth, the far side first; neither casts a shadow (which would
  // darken the core it is drawn to show), both take the shadows of what is in it and round it; the core is opaque and
  // casts its own. Its size, 6 at its furthest, is in the quarter octave floor(4 log2 6) = 10.
  const back = scene.forms.get("sphere:illustrated:back:10"), front = scene.forms.get("sphere:illustrated:front:10"), core = scene.forms.get("box:illustrated");
  assert.ok(back && front && !scene.forms.has("sphere:illustrated"), "the body is drawn only as its glass");
  assert.deepEqual([back.mesh.material.side, front.mesh.material.side, back.mesh.material.transparent, front.mesh.material.depthWrite, back.mesh.material.userData.finish, front.mesh.material.userData.see], [T.BackSide, T.FrontSide, true, false, "illustrated", "front"]);
  assert.ok(back.mesh.renderOrder < front.mesh.renderOrder && back.mesh.renderOrder > 0 && front.mesh.renderOrder < 10, "after everything opaque, far side first, before the marks seen through the parts");
  assert.deepEqual([back.mesh.castShadow, front.mesh.castShadow, back.mesh.receiveShadow, front.mesh.receiveShadow, core.mesh.castShadow, core.mesh.material.transparent], [false, false, true, true, true, false]);
  assert.ok(back.mesh.material.userData.noContact && front.mesh.material.userData.noContact, "glass takes no part in contact shade");
  assert.equal(back.mesh.userData.unpickable, true);
  scene.dispose();

  // A press, with real rays of three.js through the page's own rule of picking (core/stage.js, pick), a camera 30 units
  // off. Straight through the core's middle from in front, -y: the ray enters the body at y = -4 sqrt(1 - 2^2 / 6^2) and
  // meets the core at y = -1, inside the body: the core is taken. From behind, +y, the same. Through the body where
  // nothing is inside it, at x = 3: the body is taken, where the ray enters it, y = -4 sqrt(1 - 3^2 / 6^2) = -2 sqrt(3).
  // From below, -z, through the body's middle: the body, where it enters at z = -3; the collar, which stands on the body's
  // top at z = 3, is touched where the ray leaves the body and is not inside it.
  const pressed = new ArmScene(run, { scale: 1, colours: COLOURS });
  pressed.place(0);
  const camera = new T.PerspectiveCamera(40, 1, 0.1, 1000), W = 400;
  const stage = { canvas: { getBoundingClientRect: () => ({ left: 0, top: 0, width: W, height: W }) }, pointer: new T.Vector2(), raycaster: new T.Raycaster(), camera };
  const press = (from, at) => {
    camera.position.set(...from);
    camera.up.set(0, from[1] === at[1] ? 1 : 0, from[1] === at[1] ? 0 : 1); // never up along the line of sight
    camera.lookAt(new T.Vector3(...at));
    camera.updateMatrixWorld(true);
    pressed.setView({ camera, height: W });
    pressed.group.updateMatrixWorld(true);
    const hit = Stage.prototype.pick.call(stage, W / 2, W / 2, [pressed.group]);
    return [hit?.id ?? null, hit?.point.toArray() ?? null];
  };
  let [id, point] = press([-2, -30, 0], [-2, 0, 0]);
  assert.equal(id, "spatial:forms-a:core-0");
  near(point, [-2, -1, 0], 1e-3);
  assert.equal(press([-2, 30, 0], [-2, 0, 0])[0], "spatial:forms-a:core-0");
  [id, point] = press([3, -30, 0], [3, 0, 0]);
  assert.equal(id, "spatial:forms-a:body-0");
  near(point, [3, -2 * Math.sqrt(3), 0], 2e-2);
  [id, point] = press([0, 0, -30], [0, 0, 0]);
  assert.equal(id, "spatial:forms-a:body-0");
  near(point, [0, 0, -3], 2e-2);
  // Outlined under the pointer, a see-through shape shows its rim only, never a wash of the ink over what it holds
  // (spatial_outline.js, GLASS_VERTEX): its hull is drawn after everything else, after a mask of its own near side that
  // writes the depth alone, so that inside its outline the hull lies behind the mask; an opaque shape's hull is as before.
  // Planted: the glass's hull drawn as an opaque shape's, with no mask (the whole of it in the ink), found.
  {
    const outline = new Outline({ palette: {} }, new T.Group());
    outline.set([{ run, scene: pressed }], { hover: "spatial:forms-a:body-0", chosen: "spatial:forms-a:core-0", marked: null });
    const others = Math.max(...[...pressed.forms.values()].map((form) => form.mesh.renderOrder));
    // (Neither the mask nor the hull stops a cloud's march: spatial_cloud.js, stopsCloud.)
    const rim = (hull) => Boolean(hull.mask) && hull.mask.parent === hull.mesh && hull.mask.material.colorWrite === false && hull.mask.material.depthWrite === true && hull.mask.material.side === T.FrontSide && hull.mask.instanceMatrix === hull.mesh.instanceMatrix && hull.mask.renderOrder === GLASS_ORDER && hull.mesh.renderOrder > GLASS_ORDER && GLASS_ORDER > others + OVER_CLOUD && !stopsCloud(hull.mask) && !stopsCloud(hull.mesh);
    const isGlass = (hull) => hull.target?.material?.userData?.see === "front", glassHull = outline.shown.find(isGlass);
    assert.ok(glassHull && outline.shown.length > 1 && outline.shown.every((hull) => (isGlass(hull) ? rim(hull) : !hull.mask && hull.mesh.renderOrder === 1)), JSON.stringify(outline.shown.map((hull) => ({ glass: isGlass(hull), mask: Boolean(hull.mask), order: hull.mesh.renderOrder }))));
    const mask = glassHull.mask;
    glassHull.mask = null;
    assert.equal(rim(glassHull), false, "planted: the glass's hull with no mask, found");
    glassHull.mask = mask;
    outline.dispose();
  }
  pressed.dispose();

  // Two see-through bodies one inside the other, and a solid one inside the inner one; another body, solid, behind the
  // outer one: spheres about the origin of radii 4 (outer, at the quarter octave floor(4 log2 4) = 8) and 2 (inner, 4),
  // the solid one 0.5 round at the origin, and a solid one 1 round at (3, 0, -10). Every far side is drawn before every
  // near side; the outer's far side before the inner's, the inner's near side before the outer's.
  const ball = (id, radius, position, see) => [id, { representation_id: id, entity_id: id, frame_id: "world", kind: "sphere", radius, position, see_through: see, origin: { kind: "simulated" } }];
  const stand = (shapes) => ({ id: "made", shapes: new Map(shapes), frames: new Map(), tracks: new Map(), view: { domains: [] }, entities: new Map(), frame: () => ({ available: true, position: [0, 0, 0], orientation: [0, 0, 0, 1] }) });
  const nested = new ArmScene(stand([ball("outer", 4, [0, 0, 0], true), ball("inner", 2, [0, 0, 0], true), ball("kernel", 0.5, [0, 0, 0], false), ball("behind", 1, [3, 0, -10], false)]), { scale: 1, colours: COLOURS });
  nested.place(0);
  const order = (key) => nested.forms.get(key).mesh.renderOrder;
  assert.ok(order("sphere:recorded:back:8") < order("sphere:recorded:back:4") && order("sphere:recorded:back:4") < order("sphere:recorded:front:4") && order("sphere:recorded:front:4") < order("sphere:recorded:front:8"), "outer far, inner far, inner near, outer near");
  // A press straight down the axis from +z: through the outer and the inner onto the solid one at their middle: it is
  // taken. Off it, through the inner only, at x = 1: the inner is taken. Through the outer only, at x = 3: the outer, not
  // the solid body the ray meets behind it, at (3, 0, -9), which lies outside it.
  const caster = { canvas: stage.canvas, pointer: new T.Vector2(), raycaster: new T.Raycaster(), camera };
  const take = (x) => {
    camera.position.set(x, 0, 30);
    camera.lookAt(new T.Vector3(x, 0, 0));
    camera.updateMatrixWorld(true);
    nested.setView({ camera, height: W });
    nested.group.updateMatrixWorld(true);
    return Stage.prototype.pick.call(caster, W / 2, W / 2, [nested.group])?.id ?? null;
  };
  assert.deepEqual([take(0), take(1), take(3)], ["spatial:made:kernel", "spatial:made:inner", "spatial:made:outer"]);
  nested.dispose();
  // The same, the picture coloured by a quantity none of them records: each is drawn as faint glass, one form with the
  // others and its sides not apart, and a press is let through the see-through ones all the same (spatial_scene.js,
  // fadedExit): the kernel, the inner, the outer. Planted: faint glass taking every press it meets, as before 13 December
  // 2026 (a box about a whole medium, faded under a colour, swallowed every press on the bodies inside it), found.
  const faded = new ArmScene(stand([ball("outer", 4, [0, 0, 0], true), ball("inner", 2, [0, 0, 0], true), ball("kernel", 0.5, [0, 0, 0], false), ball("behind", 1, [3, 0, -10], false)]), { scale: 1, colours: COLOURS, colouring: { trackId: "none", scale: null } });
  faded.place(0);
  const fadedTake = (x) => {
    camera.position.set(x, 0, 30);
    camera.lookAt(new T.Vector3(x, 0, 0));
    camera.updateMatrixWorld(true);
    faded.setView({ camera, height: W });
    faded.group.updateMatrixWorld(true);
    return Stage.prototype.pick.call(caster, W / 2, W / 2, [faded.group])?.id ?? null;
  };
  assert.ok([...faded.forms.values()].every((form) => form.finish === "faded" && !form.side), JSON.stringify([...faded.forms.keys()]));
  assert.deepEqual([fadedTake(0), fadedTake(1), fadedTake(3)], ["spatial:made:kernel", "spatial:made:inner", "spatial:made:outer"]);
  const filters = [...faded.forms.values()].map((form) => [form, form.mesh.userData.pickFilter]);
  for (const [form] of filters) delete form.mesh.userData.pickFilter;
  assert.equal(fadedTake(0), "spatial:made:outer", "planted: faint glass taking every press it meets, found");
  for (const [form, filter] of filters) if (filter) form.mesh.userData.pickFilter = filter;
  faded.dispose();

  // A see-through capsule along +z, 10 long and 2 round, about the origin, a solid ball 0.5 round at its middle and a
  // see-through ellipsoid of radii (4, 1, 1) inside it. A press straight down its axis enters by one cap and leaves by
  // the other: the ball is taken. Down at y = 1.5, through both caps and nothing inside: the capsule. Down at x = 1.5,
  // through the ellipsoid, which holds nothing there: the ellipsoid. The capsule's glass is ordered by its whole reach,
  // 10 / 2 + 2 = 7 (the quarter octave floor(4 log2 7) = 11), not its shaft's 2: its far sides before the ellipsoid's
  // (reach 4, the quarter octave 8) and its near sides after.
  const shell = new ArmScene(stand([["pod", { representation_id: "pod", entity_id: "pod", frame_id: "world", kind: "capsule", axis: [0, 0, 1], length: 10, radius: 2, see_through: true, origin: { kind: "simulated" } }], ball("seed", 0.5, [0, 0, 0], false), ["grain", { representation_id: "grain", entity_id: "grain", frame_id: "world", kind: "ellipsoid", radii: [4, 1, 1], see_through: true, origin: { kind: "simulated" } }]]), { scale: 1, colours: COLOURS });
  shell.place(0);
  const pressDown = (x, y) => {
    camera.position.set(x, y, 30);
    camera.up.set(0, 1, 0);
    camera.lookAt(new T.Vector3(x, y, 0));
    camera.updateMatrixWorld(true);
    shell.setView({ camera, height: W });
    shell.group.updateMatrixWorld(true);
    return Stage.prototype.pick.call(caster, W / 2, W / 2, [shell.group])?.id ?? null;
  };
  assert.deepEqual([pressDown(0, 0), pressDown(0, 1.5), pressDown(1.5, 0)], ["spatial:made:seed", "spatial:made:pod", "spatial:made:grain"]);
  const orderOf = (prefix) => [...shell.forms.values()].filter((form) => form.key.startsWith(prefix)).map((form) => form.mesh.renderOrder);
  const [podBack, podFront, grainBack, grainFront] = [orderOf("cylinder:recorded:back:11").concat(orderOf("hemisphere:recorded:back:11")), orderOf("cylinder:recorded:front:11").concat(orderOf("hemisphere:recorded:front:11")), orderOf("sphere:recorded:back:8"), orderOf("sphere:recorded:front:8")];
  assert.ok(podBack.length === 2 && podFront.length === 2 && Math.max(...podBack) < Math.min(...grainBack) && Math.max(...grainFront) < Math.min(...podFront), JSON.stringify({ podBack, podFront, grainBack, grainFront }));
  shell.dispose();

  // Within one mesh, two see-through shapes of one form and quarter octave are drawn far to near from the camera: their
  // far sides by the distance to their furthest point, their near sides by the distance to their nearest. Spheres of
  // radii 4.4 and 4.2 (both floor(4 log2 r) = 8), one inside the other, seen from (0, 0, 20): the far sides 24.4 and
  // 24.2 away, the larger first; the near sides 15.6 and 15.8, the smaller first. Seen from (0, 0, -20), the same. Two
  // side by side, at z = 5 and z = -5, seen from (0, 0, 20): the far one first on both sides.
  const sorted = (shapes, eye) => {
    const scene = new ArmScene(stand(shapes), { scale: 1, colours: COLOURS });
    camera.position.set(...eye);
    scene.setView({ camera, height: W });
    scene.place(0);
    const ids = (key) => scene.forms.get(key).parts.map((item) => item.shape.representation_id);
    const found = [ids("sphere:recorded:back:8"), ids("sphere:recorded:front:8")];
    scene.dispose();
    return found;
  };
  const pair = [ball("larger", 4.4, [0, 0, 0], true), ball("smaller", 4.2, [0, 0, 0], true)];
  assert.deepEqual(sorted(pair, [0, 0, 20]), [["larger", "smaller"], ["smaller", "larger"]]);
  assert.deepEqual(sorted([...pair].reverse(), [0, 0, -20]), [["larger", "smaller"], ["smaller", "larger"]]);
  assert.deepEqual(sorted([ball("near", 4.3, [0, 0, 5], true), ball("far", 4.3, [0, 0, -5], true)], [0, 0, 20]), [["far", "near"], ["far", "near"]]);

  // A tube and a surface said to be see-through are glass too, drawn outermost: the mesh its near side, a child of it its
  // far side, neither casting a shadow, and a press on the near side let through to what is inside. Turned too fast, a
  // see-through box's swept form is glass on both sides in one pass, casting no shadow.
  const tubed = await open("curve", "curve-a"), surfaced = await open("surface", "surface-a");
  tubed.shapes.get("curve-0-tube").see_through = true;
  surfaced.shapes.get("body-0-faces").see_through = true;
  for (const [made, key, id] of [[new ArmScene(tubed, { scale: 1, colours: COLOURS }), "sweeps", "curve-0-tube"], [new ArmScene(surfaced, { scale: 1, colours: COLOURS }), "surfaces", "body-0-faces"]]) {
    const mesh = made[key].find((drawing) => drawing.shape.representation_id === id).mesh, back = mesh.userData.back;
    assert.deepEqual([mesh.material.userData.see, back.material.userData.see, back.parent === mesh, back.geometry === mesh.geometry, mesh.castShadow, back.castShadow, back.userData.unpickable, typeof mesh.userData.pickFilter, back.renderOrder < 1 && mesh.renderOrder > 2], ["front", "back", true, true, false, false, true, "function", true], key);
    made.dispose();
  }
  const spunBox = new ArmScene({ id: "made", shapes: new Map([["glass", { representation_id: "glass", entity_id: "e", frame_id: "spun", kind: "box", size: [2, 2, 2], position: [3, 0, 0], see_through: true, origin: { kind: "simulated" } }]]), frames: new Map([["spun", { sound: true, frame: { phase_attachment: { track_id: "spin", axis_in_mount: [0, 0, 1], mount: { position: [0, 0, 0], orientation: [0, 0, 0, 1] }, rest: { position: [0, 0, 0], orientation: [0, 0, 0, 1] } } } }]]), tracks: new Map(), view: { domains: [] }, entities: new Map() }, { scale: 1, colours: COLOURS });
  const sweptGlass = spunBox.bodies[0];
  assert.deepEqual([sweptGlass.solid.userData.see, sweptGlass.solid.side, sweptGlass.mesh.castShadow, sweptGlass.casts], ["both", T.DoubleSide, false, false]);
  spunBox.dispose();
});

/** A stand-in for the page's stage: its camera and its orbit rig (core/controls.js), on an element that takes no input. */
function standInStage({ reducedMotion = true } = {}) {
  const element = { style: {}, addEventListener() {}, removeEventListener() {} };
  const camera = new T.PerspectiveCamera(40, 800 / 600, 0.1, 1000), rig = new OrbitRig(camera, element, () => {});
  rig.limits = { minDistance: 1.5, maxDistance: 80, minPolar: 0.05, maxPolar: Math.PI - 0.05 };
  return { camera, rig, reducedMotion, width: 800, height: 600, insets: {}, invalidate() {} };
}

test("a pick asks no hidden thing for its triangles, nor any it passes through, and finds what asking everything finds", () => {
  // Made-up trees of boxes on one ray, two deep: some hidden, some passed through, some hidden by their material alone
  // (there to be pressed, never drawn), some on a layer no ray looks at, some instanced; the second root stands under a
  // parent that may itself be hidden. What metBy finds is what three.js's own test of everything finds, less what
  // Stage.pick drops of it, in the same order. Counted: the forms asked that a pick could not return, 0. Planted: everything
  // asked, as before 22 December 2026, found by the same count.
  let seed = 22;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647, box = new T.BoxGeometry(1, 1, 1), drawn = new T.MeshBasicMaterial({ side: T.DoubleSide }), unseen = new T.MeshBasicMaterial({ visible: false });
  const caster = new T.Raycaster(new T.Vector3(0.1, 0.1, 50), new T.Vector3(0, 0, -1));
  const dropped = (object) => {
    for (let node = object; node; node = node.parent) if (!node.visible || node.userData.unpickable) return true;
    return false;
  };
  const told = (hits) => hits.map((hit) => [hit.distance, hit.object.id, hit.instanceId ?? null]);
  let asked = [], found = 0, pressOnly = 0;
  const own = T.Mesh.prototype.raycast, ownMany = T.InstancedMesh.prototype.raycast;
  for (const [kind, plain] of [[T.Mesh, own], [T.InstancedMesh, ownMany]]) {
    kind.prototype.raycast = function (...given) {
      asked.push(this);
      return plain.apply(this, given);
    };
  }
  try {
    const wasted = () => asked.filter((object) => object.parent && dropped(object)).length;
    let planted = 0;
    for (let n = 0; n < 80; n += 1) {
      const world = new T.Scene();
      const grow = (parent, deep) => {
        for (let k = 0; k < 3; k += 1) {
          const material = random() < 0.3 ? unseen : drawn, object = random() < 0.3 ? new T.InstancedMesh(box, material, 2) : new T.Mesh(box, material);
          object.position.set(0, 0, 4 * random() - 2);
          object.visible = random() > 0.25;
          object.userData.unpickable = random() < 0.15;
          if (random() < 0.1) object.layers.set(3);
          parent.add(object);
          if (deep) grow(object, deep - 1);
        }
      };
      grow(world, 2);
      world.updateMatrixWorld(true);
      const roots = [world.children[0], world.children[1].children[0]];
      asked = [];
      const every = caster.intersectObjects(roots, true).filter((hit) => !dropped(hit.object));
      planted += wasted();
      asked = [];
      const met = metBy(caster, roots);
      assert.equal(wasted(), 0);
      assert.deepEqual(told(met), told(every));
      found += met.length;
      pressOnly += met.filter((hit) => hit.object.material === unseen).length;
    }
    assert.ok(planted > 100, "planted: everything asked, found");
    assert.ok(found > 100 && pressOnly > 10, JSON.stringify([found, pressOnly]));
  } finally {
    T.Mesh.prototype.raycast = own;
    T.InstancedMesh.prototype.raycast = ownMany;
  }
  // A thing that answers a ray in its own way is told of every press, hidden or not: what it met, or that it met
  // nothing, may be read by another (a body model's machine at a foot: rod_bacterium.js, ownRaycast).
  const group = new T.Group(), teller = new T.Mesh(box, unseen);
  let heard = 0;
  teller.raycast = () => void (heard += 1);
  group.add(teller);
  group.visible = false;
  assert.deepEqual([metBy(caster, [group]).length, heard], [0, 1]);
});

test("the words that the numbers are invented stand at the picture's top in the opening view, and stay there under a camera the visitor turned", async () => {
  // In the view, on a stand-in stage, the forms package opens: the view draws shape_forms@1.
  const labels = { add: (spec) => ({ ...spec }), clear() {} }; // a stand-in for the page's labels: each keeps its anchor
  const stage = standInStage(), lens = new SpatialLens(stage, labels, { resolver: folderResolver(path.join(packages, "forms")), document: null, autoplay: false });
  await lens.ready;
  for (let k = 0; k < 200 && !lens.built; k += 1) await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(lens.failed, null, "the forms package opens: the view draws shape_forms@1");
  // The opening view, and the words that the numbers are invented on the picture: where they stand on the screen there
  // (as a point of the screen, -1 to 1 each way), where their anchor above the picture's middle, (0, 1.15 x 3.2, 0) in
  // the picture, stands: above its middle, in its top half.
  lens.fit();
  lens.names();
  const onScreen = (point) => {
    stage.camera.updateMatrixWorld();
    return point.clone().project(stage.camera).toArray().slice(0, 2);
  };
  const given = new T.Vector3(0, 1.15 * 3.2, 0), noteOnScreen = () => onScreen(lens.noteAt), opening = noteOnScreen();
  near(opening, onScreen(given), 1e-9);
  assert.ok(Math.abs(opening[0]) < 1e-9 && opening[1] > 0.5, JSON.stringify(opening));
  // The visitor turns the camera round and under the picture, comes closer and looks at another point (a drag and a
  // wheel move the rig): the words still stand at the picture's top, where they stood in the opening view, and no
  // longer over the point they were given, which is elsewhere on the screen now.
  stage.rig.setView({ target: new T.Vector3(1, -0.5, 0.25), distance: stage.rig.distance * 0.6, azimuth: 2.6, polar: 2.3 });
  lens.watch();
  near(noteOnScreen(), opening, 1e-9);
  const moved = onScreen(given);
  assert.ok(Math.hypot(moved[0] - opening[0], moved[1] - opening[1]) > 0.05, JSON.stringify({ moved, opening }));
  // The opening view again: over the point they were given.
  lens.fit();
  near(noteOnScreen(), onScreen(given), 1e-9);
  lens.dispose();
});

test("the panel of an illustrated form says plainly that it is an illustration and what of it the run records, and the legend keys the see-through body", async () => {
  // By hand (make_replay_fixtures.py, forms): every shape is drawn for context. The filament's helix is on the wheel's
  // frame, which the wheel's recorded angle turns ("The wheel's angle"); that frame's mount and axis are drawn, and so is
  // the body's frame it hangs from. The body's three forms are on the body's frame, which does not move and is drawn.
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "forms")), document: null });
  await lens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  const facts = (id) => Object.fromEntries(lens.describe(id).facts);
  const filament = facts("spatial:forms-a:filament-0");
  assert.equal(filament["Drawn as"], "helix (an illustration)");
  assert.equal(filament["A helix: an illustration"], "A helix, drawn as an illustration, never a recorded curve: the run records nothing of its form. Of it the run records only the angle of the frame “wheel-frame”, the track “The wheel's angle”. Where the frame “wheel-frame” stands, and what it turns about, are drawn for context; the frame “body-frame” is drawn for context.");
  assert.equal(facts("spatial:forms-a:wheel-0")["A ring: an illustration"], "A ring, drawn as an illustration: the run records nothing of its form. Of it the run records only the angle of the frame “wheel-frame”, the track “The wheel's angle”. Where the frame “wheel-frame” stands, and what it turns about, are drawn for context; the frame “body-frame” is drawn for context.");
  assert.equal(facts("spatial:forms-a:body-0")["An ellipsoid, a cylinder and a cone: illustrations"], "An ellipsoid, a cylinder and a cone, drawn as illustrations: the run records nothing of their form. Nor does it record where they stand. The frame “body-frame” is drawn for context.");
  // The legend: one key for see-through glass, and the note that the picture says nothing of what contains what.
  const legend = lens.chrome().legend;
  assert.ok(legend.items.some((item) => item.label === "See-through: glass, to show what lies inside" && item.swatch === "sp-see"));
  assert.ok(legend.note.text.includes("A see-through shape is drawn as glass so that what lies inside it shows; the picture says nothing of what contains what: the run's relationships do.") && legend.note.text.includes("A helix is a declared form, never a recorded curve."), legend.note.text.join(" | "));
  lens.dispose();
});

test("a form is coloured by its own entity's value, and a helix by no quantity on a curve's points", async () => {
  // The wheel's angle, 2 pi t, on a scale from 0 to 2 pi (its saved samples, invented): at 1/2 s it stands half way, the
  // middle of the page's ramp of a magnitude (light: #256abf, its third stop), and the ring of the wheel takes it. The
  // filament and the body are of other entities, which it does not record: drawn as faint glass, the body too, though it
  // is see-through (faint glass is see-through already).
  const run = await open("forms", "forms-a"), track = run.tracks.get("wheel-phase");
  const scale = scaleOf(track, [{ count: 9, low: 0, high: 2 * Math.PI, codes: new Set(), note: null }]);
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS, colouring: { trackId: "wheel-phase", scale } });
  await run.prepare(0.5);
  scene.place(0.5);
  const form = scene.forms.get("ring/0.125:illustrated"), wanted = new T.Color(sequenceStops(null, false)[2]).toArray();
  near([0, 1, 2].map((n) => form.mesh.instanceColor.array[n]), wanted, 1e-6);
  assert.equal(form.look.getZ(0), 0);
  assert.deepEqual(["filament-shape", "body-shape"].map((id) => drawnOf(scene, id).form), ["helix/right/2/8/0.25:faded", "sphere:faded"]);
  scene.dispose();
  // A quantity on a curve's points names a curve track; a helix is a shape with no track, which none covers. A quantity of
  // its own entity does.
  const helix = kindOf(run.shapes.get("filament-shape"));
  assert.deepEqual([helix.covers({ axis: "point", onPoints: true, curve: "filament-centreline", entities: ["filament-0"] }, run), helix.covers({ axis: "entity", entities: ["filament-0"] }, run)], [false, true]);
});

test("many parts: 4,096 bodies, each with a heading, placed for a frame with no object made by the scene", () => {
  // A run built here, with no fixture: N entities, each a body (a sphere of radius 0.4) in a frame of its own and a
  // heading glyph 1.2 long and 0.12 round at the frame's origin. Entity n stands at (2 (n mod 64) - 63, 2 floor(n / 64)
  // - 63, sin(t + n)) and heads along (cos(t + n), sin(t + n), 0). The reader's answers are written into objects made
  // once, so that what is timed is the scene's own work. About a second without a browser: no world is compiled or run.
  const N = 4096, IDENTITY = [0, 0, 0, 1];
  const frames = new Map(), shapes = new Map(), entities = new Map(), index = new Map();
  const poses = [], headings = [];
  for (let n = 0; n < N; n += 1) {
    const id = `body-${n}`, frame = `frame-${n}`;
    index.set(id, n);
    index.set(frame, n);
    entities.set(id, { id, frame_id: frame, lifetime: { birth_s: null, death_s: null } });
    frames.set(frame, { sound: true, frame: { frame_id: frame, parent_frame_id: "world" } });
    shapes.set(`${id}-shape`, { representation_id: `${id}-shape`, entity_id: id, frame_id: frame, kind: "sphere", radius: 0.4, origin: { kind: "illustrative" } });
    shapes.set(`${id}-heading`, { representation_id: `${id}-heading`, entity_id: id, frame_id: frame, kind: "heading_glyph", length: 1.2, radius: 0.12, position: [0, 0, 0], direction_track_id: "headings", origin: { kind: "simulated" } });
    poses.push({ available: true, position: [0, 0, 0], orientation: IDENTITY });
    headings.push({ status: "interpolated", value: [1, 0, 0] });
  }
  const run = {
    id: "many",
    shapes,
    frames,
    entities,
    tracks: new Map([["headings", { id: "headings", kind: "direction", entities: [...entities.keys()] }]]),
    view: { domains: [] },
    alive: () => true,
    frame(id, time) {
      const n = index.get(id), pose = poses[n];
      pose.position[0] = 2 * (n % 64) - 63;
      pose.position[1] = 2 * Math.floor(n / 64) - 63;
      pose.position[2] = Math.sin(time + n);
      return pose;
    },
    vector(trackId, time, side, { entity }) {
      const n = index.get(entity), found = headings[n];
      found.value[0] = Math.cos(time + n);
      found.value[1] = Math.sin(time + n);
      return found;
    },
  };
  let began = performance.now();
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  const made = performance.now() - began;
  assert.equal([...scene.forms.values()].reduce((sum, form) => sum + form.parts.length, 0), 4 * N, "a sphere, a rod, a tail and a head for each entity");
  assert.equal(scene.forms.size, 4, "one instanced mesh for each form and finish: four draw calls for every body and heading");
  const buffers = [...scene.forms.values()].map((form) => [form.mesh.instanceMatrix.array, form.mesh.instanceColor.array, form.mesh.geometry]);
  const scratch = [scene.matrix, scene.position, scene.turn, scene.size, scene.at[0], scene.frameSlots, scene.asked];
  scene.place(0);
  // Entity 0 at t = 0: its body at (-63, -63, 0), heading +x, so its head stands at the glyph's end, 0.6 along x. The
  // instances are held in 32-bit numbers, which keep 62.4 to about 4e-6.
  const close = (found, wanted) => near(found, wanted, 1e-5);
  const parts = instances(scene);
  close(parts["body-0-shape:ball"].at, [-63, -63, 0]);
  close(parts["body-0-heading:head1"].at, [-62.4, -63, 0]);
  close(parts["body-0-heading:head1"].up, [1, 0, 0]);
  // Entity 65 at t = 0: (2 - 63, 2 - 63, sin 65), heading (cos 65, sin 65, 0).
  close(parts["body-65-shape:ball"].at, [-61, -61, Math.sin(65)]);
  close(parts["body-65-heading:head1"].up, [Math.cos(65), Math.sin(65), 0]);
  const FRAMES = 60;
  began = performance.now();
  for (let k = 1; k <= FRAMES; k += 1) assert.equal(scene.place(k / 60), 0);
  const each = (performance.now() - began) / FRAMES;
  close(instances(scene)["body-0-heading:head1"].up, [Math.cos(1), Math.sin(1), 0]); // at t = 1
  // The scene's buffers and scratch are the ones it was made with: placing makes none anew.
  assert.ok([...scene.forms.values()].every((form, k) => form.mesh.instanceMatrix.array === buffers[k][0] && form.mesh.instanceColor.array === buffers[k][1] && form.mesh.geometry === buffers[k][2]));
  assert.ok([scene.matrix, scene.position, scene.turn, scene.size, scene.at[0], scene.frameSlots, scene.asked].every((item, k) => item === scratch[k]));
  console.log(`# ${N} bodies with headings (${4 * N} instances in ${scene.forms.size} meshes): made in ${made.toFixed(0)} ms, placed in ${each.toFixed(2)} ms a frame over ${FRAMES} frames, without a browser`);
  scene.dispose();
});

test("many forms: 4,096 bodies of the six forms, a quarter of them see-through, placed and put in order for a frame with no object made", () => {
  // A run built here, with no fixture: N entities, each one shape in a frame of its own, the six forms in turn four at a
  // time (an ellipsoid, a cylinder, a ring, a cone, a box and a helix, each of one set of dimensions), the first of each
  // four see-through: a quarter of each form.
  // Entity n's frame stands at (2 (n mod 64) - 63, 2 floor(n / 64) - 63, sin(t + n)), turned by t + n about +z. The
  // camera stands 150 units off, so that each frame the see-through glass is put in order from it. About a second
  // without a browser.
  const N = 4096, FORMS = [
    ["ellipsoid", { radii: [0.6, 0.4, 0.3] }],
    ["cylinder", { axis: [0, 0, 1], length: 0.8, radius: 0.3 }],
    ["ring", { axis: [0, 0, 1], radius: 0.5, tube_radius: 0.1 }],
    ["cone", { axis: [1, 0, 0], length: 0.8, radius: 0.35 }],
    ["box", { size: [0.7, 0.5, 0.4] }],
    ["helix", { axis: [0, 0, 1], radius: 0.25, pitch: 0.2, length: 0.8, tube_radius: 0.05, hand: "right", start: [1, 0, 0] }],
  ];
  const frames = new Map(), shapes = new Map(), entities = new Map(), index = new Map(), poses = [];
  for (let n = 0; n < N; n += 1) {
    const id = `body-${n}`, frame = `frame-${n}`, [kind, dimensions] = FORMS[Math.floor(n / 4) % FORMS.length];
    index.set(frame, n);
    entities.set(id, { id, frame_id: frame, lifetime: { birth_s: null, death_s: null } });
    frames.set(frame, { sound: true, frame: { frame_id: frame, parent_frame_id: "world" } });
    shapes.set(`${id}-shape`, { representation_id: `${id}-shape`, entity_id: id, frame_id: frame, kind, ...dimensions, see_through: n % 4 === 0, origin: { kind: "illustrative" } });
    poses.push({ available: true, position: [0, 0, 0], orientation: [0, 0, 0, 1] });
  }
  const run = {
    id: "many-forms",
    shapes,
    frames,
    entities,
    tracks: new Map(),
    view: { domains: [] },
    alive: () => true,
    frame(id, time) {
      const n = index.get(id), pose = poses[n], half = (time + n) / 2;
      pose.position[0] = 2 * (n % 64) - 63;
      pose.position[1] = 2 * Math.floor(n / 64) - 63;
      pose.position[2] = Math.sin(time + n);
      pose.orientation[2] = Math.sin(half);
      pose.orientation[3] = Math.cos(half);
      return pose;
    },
  };
  let began = performance.now();
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  const made = performance.now() - began;
  // One instanced mesh for each form and finish, and two for its see-through glass (its far sides and its near sides,
  // each form of one size here): eighteen draw calls for all of them; every see-through shape drawn on both sides.
  const instancesOf = (side) => [...scene.forms.values()].filter((form) => form.side === side).reduce((sum, form) => sum + form.parts.length, 0);
  assert.deepEqual([scene.forms.size, instancesOf(null), instancesOf("back"), instancesOf("front")], [18, N - N / 4, N / 4, N / 4]);
  const camera = new T.PerspectiveCamera(40, 1, 0.1, 1000);
  camera.position.set(0, -100, 110);
  camera.lookAt(new T.Vector3());
  scene.setView({ camera, height: 900 });
  const buffers = [...scene.forms.values()].map((form) => [form.mesh.instanceMatrix.array, form.mesh.instanceColor.array, form.mesh.geometry, form.look.array, form.keys]);
  const scratch = [scene.matrix, scene.position, scene.turn, scene.size, scene.eye, scene.at[0], scene.frameSlots, scene.asked];
  scene.place(0);
  // Entity 0 at t = 0, an ellipsoid at (-63, -63, 0), see-through: its glass drawn far to near, every far side by its
  // furthest point from the camera, every near side by its nearest.
  near(scene.placeOf("body-0-shape").toArray(), [-63, -63, 0], 1e-9);
  const glass = [...scene.forms.values()].filter((form) => form.side);
  const inOrder = (form) => form.parts.every((item, k) => k === 0 || scene.at[form.parts[k - 1].si].distanceTo(camera.position) + (form.side === "back" ? 1 : -1) * form.parts[k - 1].reach >= scene.at[item.si].distanceTo(camera.position) + (form.side === "back" ? 1 : -1) * item.reach);
  assert.ok(glass.every(inOrder), "far to near");
  const FRAMES = 60;
  began = performance.now();
  for (let k = 1; k <= FRAMES; k += 1) assert.equal(scene.place(k / 60), 0);
  const each = (performance.now() - began) / FRAMES;
  assert.ok(glass.every(inOrder), "still far to near after the frames moved");
  // The scene's buffers and scratch are the ones it was made with: placing and ordering make none anew.
  assert.ok([...scene.forms.values()].every((form, k) => form.mesh.instanceMatrix.array === buffers[k][0] && form.mesh.instanceColor.array === buffers[k][1] && form.mesh.geometry === buffers[k][2] && form.look.array === buffers[k][3] && form.keys === buffers[k][4]));
  assert.ok([scene.matrix, scene.position, scene.turn, scene.size, scene.eye, scene.at[0], scene.frameSlots, scene.asked].every((item, k) => item === scratch[k]));
  console.log(`# ${N} bodies of six forms, ${N / 4} of them see-through (${[...scene.forms.values()].reduce((sum, form) => sum + form.parts.length, 0)} instances in ${scene.forms.size} meshes): made in ${made.toFixed(0)} ms, placed and put in order in ${each.toFixed(2)} ms a frame over ${FRAMES} frames, without a browser`);
  scene.dispose();
});

test("colour by value: the quantities offered, the range of each over both runs, its scale, and each shape's colour at a time", async () => {
  // What can colour the picture. The driven shaft records four quantities of its shaft, which is drawn; the two clocks
  // a value and a category of their body, and a vector, which is three numbers and is not offered; the curve a value
  // at each of its points.
  const pkgOf = async (name) => openPackage(folderResolver(path.join(packages, name)));
  const shaft = await pkgOf("driven-shaft"), drag1 = await shaft.openRun("drag-1"), drag2 = await shaft.openRun("drag-2");
  const clocks = await (await pkgOf("two-clocks")).openRun("clocks-a"), curve = await open("curve", "curve-a");
  const offered = (runs) => colourChoices(runs).map((choice) => [choice.id, choice.kind, choice.along, choice.offered, choice.why]);
  assert.deepEqual(offered([drag1, drag2]), ["shaft-speed", "shaft-work", "shaft-heat", "shaft-torque"].map((id) => [id, "scalar", false, true, null]));
  assert.deepEqual(offered([clocks]), [["fast-value", "scalar", false, true, null], ["slow-vector", "scalar", false, false, "three numbers, not one: not offered"], ["slow-state", "category", false, true, null]]);
  assert.deepEqual(offered([curve]), [["curve-0-value", "scalar", true, true, null]]);

  // The range of each, from every saved sample, by hand from the fixtures' rule (speed = torque / drag). The speed of
  // drag 1 is 64 for samples 0 to 128, -64 for 128 to 192 and 0 for 192 to 224 (1/64 s apart); the last sample of each of
  // the first two segments is masked: 128 + 64 + 33 = 225 values, from -64 to 64. Drag 2's is half of it. The work done
  // rises from 0 to 64 x 64 x 2 = 8192 at 2 s, then by 64 x 64 x 1 to 12288 at 3 s, and stands there; drag 2's to 6144.
  // A quantity of one number has its range from the run's index (revision 2.0, step 4): no value is read, and its count
  // of values read is 0.
  const speed1 = await rangeOf(drag1, "shaft-speed"), speed2 = await rangeOf(drag2, "shaft-speed");
  assert.deepEqual([speed1.low, speed1.high, speed1.count, speed2.low, speed2.high, speed2.count], [-64, 64, 0, -32, 32, 0]);
  // One member's own range is read from the arrays, at most a limit of bytes: past it, the range is its quantity's from
  // the index, which holds the member's values, and a note says so, which the legend gives (the flat body's two amounts,
  // m0 from 0 to 9 and m1 from 6 to 15, below: 0 to 15 together).
  assert.deepEqual(await rangeOf(await open("junctions", "members-b"), "face-amount", { member: 0, limit: 0 }).then((range) => [range.low, range.high, range.count, range.note]), [0, 15, 0, BOUNDED]);
  const work = [await rangeOf(drag1, "shaft-work"), await rangeOf(drag2, "shaft-work")];
  assert.deepEqual(work.map((range) => [range.low, range.high]), [[0, 12288], [0, 6144]]);
  // The curve's value is i + 8 t on the five first points (t from 0 to 0.5) and j + 8 (t - 0.5) on the nine later ones
  // (t from 0.5 to 1): from 0 to 8 + 4 = 12, from the index (no value read). The slow state names 0 and 1.
  const along = await rangeOf(curve, "curve-0-value"), state = await rangeOf(clocks, "slow-state");
  assert.deepEqual([along.low, along.high, along.count, [...state.codes].sort()], [0, 12, 0, [0, 1]]);

  // The scales. Two arms share one: the speed is of both signs, so it is centred on zero and reaches 64 each way, the
  // larger end; its colours are the viewer's diverging tones, strong at the ends. The work is a level from 0 to 12288,
  // on the page's ramp of a magnitude. A category has a tone for each of its words.
  const arms = [{ run: drag1, label: "Drag 1" }, { run: drag2, label: "Drag 2" }];
  const speed = scaleOf(drag1.tracks.get("shaft-speed"), [speed1, speed2], { arms });
  assert.deepEqual([speed.kind, speed.low, speed.high, speed.legend.ticks.map((tick) => tick.text), speed.legend.label, speed.legend.unit], ["diverging", -64, 64, ["-64", "0", "64"], "Angular speed", "rad/s"]);
  assert.equal(speed.legend.said, "Centred on zero. Saved samples of both runs: -64 rad/s to 64 rad/s. Origin: simulated (fixture).");
  const stops = divergingStops(false), hex = (rgb) => `#${rgb.map((value) => Math.round(value * 255).toString(16).padStart(2, "0")).join("")}`;
  assert.deepEqual([64, 0, -64].map((value) => hex(speed.at(value, [0, 0, 0]))), [stops[6], stops[3], stops[0]]);
  const level = scaleOf(drag1.tracks.get("shaft-work"), work, { arms });
  assert.deepEqual([level.kind, level.low, level.high, level.legend.ticks.map((tick) => tick.text)], ["sequential", 0, 12288, ["0", "12,288"]]);
  const words = scaleOf(clocks.tracks.get("slow-state"), [state], { arms: [{ run: clocks, label: "a" }] });
  assert.deepEqual([words.kind, words.legend.steps], ["category", [{ colour: CATEGORY.light[0], text: "free" }, { colour: CATEGORY.light[1], text: "held" }]]);

  // Each shape's colour at a time, as the card reads it. At 1.25 s drag 1's speed is 64, the scale's top: the shaft's
  // every part is drawn in the strong blue end; drag 2's is 32, three quarters up the scale, half way between its fifth
  // and sixth stops (#8cb8ef and #4a8ee0): (140 + 74) / 2, (184 + 142) / 2, (239 + 224) / 2 in sRGB. The body records no
  // speed: it is drawn as faint glass. Just before 2 s the speed's sample is masked: the shaft has no value, and is drawn
  // in the look of no value. At 3.25 s the speed is 0: the neutral middle.
  const colouring = { trackId: "shaft-speed", scale: speed };
  const linear = (r, g, b) => new T.Color().setRGB(r, g, b, T.SRGBColorSpace).toArray();
  const colourOf = (scene, representation) => {
    const out = {};
    for (const form of scene.forms.values()) form.parts.forEach((item, k) => item.shape.representation_id === representation && (out[`${item.part}${item.end ?? ""}`] = { form: form.key, colour: [0, 1, 2].map((n) => form.mesh.instanceColor.array[k * 3 + n]), blank: form.look.getZ(k) }));
    return out;
  };
  const one = new ArmScene(drag1, { scale: 1, colours: COLOURS, colouring }), two = new ArmScene(drag2, { scale: 1, colours: COLOURS, colouring });
  await Promise.all([drag1.prepare(1.25), drag2.prepare(1.25)]);
  one.place(1.25);
  two.place(1.25);
  const top = new T.Color(stops[6]).toArray(), three = linear(107 / 255, 163 / 255, 231.5 / 255);
  for (const [part, found] of Object.entries(colourOf(one, "shaft-shape"))) assert.ok(found.blank === 0 && found.colour.every((value, n) => Math.abs(value - top[n]) < 1e-6), `drag 1's ${part}: ${JSON.stringify(found)}`);
  for (const found of Object.values(colourOf(two, "shaft-shape"))) assert.ok(found.colour.every((value, n) => Math.abs(value - three[n]) < 1e-6), JSON.stringify(found));
  // Turned too fast to follow, the shaft's swept form takes the shaft's colour, the scale's top, in each of its vertices;
  // with no value (just before 2 s, below) it takes the look of no value.
  one.setSharpness("shaft-frame", 0);
  one.place(1.25);
  const sweptBody = one.bodies[0], sweptLook = () => sweptBody.mesh.geometry.attributes.aSpLook.array, sweptTone = () => sweptBody.mesh.geometry.attributes.color.array;
  assert.ok(sweptBody.mesh.visible && sweptBody.mesh.material === sweptBody.solid && [0, 1, 2].every((n) => Math.abs(sweptTone()[n] - top[n]) < 1e-6 && Math.abs(sweptTone()[sweptTone().length - 3 + n] - top[n]) < 1e-6) && sweptLook()[2] === 0, "the swept form in the shaft's colour");
  // The mark on the coloured shaft keeps its own tone, so that it can still be followed on it.
  const mark = COLOURS.mark.toArray();
  assert.ok(Object.values(colourOf(one, "shaft-mark")).every((found) => found.colour.every((value, n) => Math.abs(value - mark[n]) < 1e-6)), "the shaft's mark keeps its own tone");
  assert.deepEqual(Object.values(colourOf(one, "body-shape")).map((found) => found.form), ["sphere:faded"]);
  await drag1.prepare(2, { side: "before" });
  one.place(2, "before");
  assert.ok(Object.values(colourOf(one, "shaft-shape")).every((found) => found.blank === 1), "no value just before the reversal");
  assert.ok(sweptLook()[2] === 1 && sweptLook()[sweptLook().length - 2] === 1, "the swept form in the look of no value");
  one.setSharpness("shaft-frame", 1);
  await drag1.prepare(3.25);
  one.place(3.25);
  const middle = new T.Color(stops[3]).toArray();
  assert.ok(Object.values(colourOf(one, "shaft-shape")).every((found) => found.blank === 0 && found.colour.every((value, n) => Math.abs(value - middle[n]) < 1e-6)));
  one.dispose();
  two.dispose();

  // A category: at 0.3125 s the slow state is still "free", its first tone; at 0.625 s it is "held", its second.
  const states = new ArmScene(clocks, { scale: 1, colours: COLOURS, colouring: { trackId: "slow-state", scale: words } });
  for (const [time, tone] of [[0.3125, CATEGORY.light[0]], [0.625, CATEGORY.light[1]]]) {
    await clocks.prepare(time);
    states.place(time);
    const wanted = new T.Color(tone).toArray();
    assert.ok(colourOf(states, "body-shape").ball.colour.every((value, n) => Math.abs(value - wanted[n]) < 1e-6), `${time} s`);
  }
  states.dispose();

  // Along a curve: at 1/4 s point i holds i + 2, on the scale from 0 to 12: point 1's 3 is a quarter of the way, on
  // the ramp's second stop; point 4's 6 is half way, on its third. Each point's colour stands on the rings of its own point.
  const ramp = scaleOf(curve.tracks.get("curve-0-value"), [along], { arms: [{ run: curve, label: "a" }] });
  const tube = new ArmScene(curve, { scale: 1, colours: COLOURS, colouring: { trackId: "curve-0-value", scale: ramp } });
  await curve.prepare(0.25);
  tube.place(0.25);
  const sweep = tube.sweeps.find((item) => item.shape.representation_id === "curve-0-tube");
  for (const [point, stop] of [[1, 1], [4, 2]]) {
    const wanted = new T.Color(sequenceStops(null, false)[stop]).toArray(), ring = sweep.tube.pointRing[point], vertex = ring * sweep.tube.round * 3;
    assert.ok(wanted.every((value, n) => Math.abs(sweep.colours[point * 3 + n] - value) < 1e-6 && Math.abs(sweep.tube.colour[vertex + n] - value) < 1e-6), `point ${point}`);
  }
  assert.ok(sweep.blank.every((flag) => flag === 0));
  tube.dispose();

  // On the card's lens: the choice, the scale both arms share in the legend, and nothing chosen again.
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "driven-shaft")), document: null });
  await lens.ready;
  // The view is built a moment after it is read: waited for by its own word, at least the 60 ms this test used to wait
  // and no longer than two seconds. On a busy machine the build took 11 to 75 ms after `ready`, the same before the
  // charts' workbench as after it (7 December 2026), so 60 ms alone was not always enough.
  await new Promise((resolve) => setTimeout(resolve, 60));
  for (let k = 0; k < 388 && !lens.built; k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
  await lens.setColour("shaft-speed");
  // The colours written only where they change (VIEWER_AND_PACKAGER.md, section 18.23): placed twice at one time, the
  // second sends nothing to the card; placed at another, what is sent is what a whole repaint writes (planted: a paint
  // that keeps a shape's colour from before, which the comparison with the whole repaint finds).
  {
    const scene = lens.arms[0].scene;
    const placeAt = async (time) => {
      lens.player.seek(time, "at");
      await Promise.all(lens.arms.map((arm) => arm.run.prepare(lens.timeOf(arm), { side: "at" })));
      lens.show(true);
    };
    const colours = () => [...scene.forms.values()].map((form) => [...(form.mesh.instanceColor?.array ?? [])].map((value) => Math.round(value * 1e6)).join(",")).join("|");
    const whole = () => {
      scene.paintedAt.fill(-1);
      scene.paint(lens.timeOf(lens.arms[0]), "at");
      return colours();
    };
    await placeAt(0.5);
    const first = scene.colourUploads ?? 0;
    await placeAt(0.5);
    const sent = scene.colourUploads ?? 0;
    await placeAt(0.5);
    assert.equal(scene.colourUploads ?? 0, sent, `nothing sent again where nothing changed (${first} sent first, ${sent} after the second placing)`);
    await placeAt(2.5);
    const incremental = colours(), after = scene.colourUploads ?? 0, repainted = whole();
    assert.ok(after > sent, `sent where a colour changed (${sent} before, ${after} after)`);
    assert.equal(incremental, repainted, "what is sent where a colour changed is what a whole repaint writes");
    await placeAt(0.5);
    const kept = scene.paintedRGB.slice();
    await placeAt(2.5);
    scene.paintedRGB.set(kept); // the planted fault: each shape taken as painted with its colour of 0.5 s, kept at 2.5 s
    scene.paintedAt.fill(0);
    await placeAt(0.5);
    const planted = colours();
    assert.notEqual(planted, whole(), "planted: a colour kept from before is found");
    // The colour taken away and given again at one time: the scenes are made again (recolour), each shape painted whole;
    // and the theme changed and changed back: every shape written again. Each is what a whole repaint writes.
    await lens.setColour(null);
    await lens.setColour("shaft-speed");
    await placeAt(0.5);
    const again = lens.arms[0].scene, before = [...again.forms.values()].map((form) => [...(form.mesh.instanceColor?.array ?? [])].join(",")).join("|");
    again.paintedAt.fill(-1);
    again.paint(lens.timeOf(lens.arms[0]), "at");
    assert.equal(before, [...again.forms.values()].map((form) => [...(form.mesh.instanceColor?.array ?? [])].join(",")).join("|"), "the colour given again at one time");
    again.setTheme(true);
    await placeAt(0.5);
    again.setTheme(false);
    await placeAt(0.5);
    const themed = [...again.forms.values()].map((form) => [...(form.mesh.instanceColor?.array ?? [])].join(",")).join("|");
    again.paintedAt.fill(-1);
    again.paint(lens.timeOf(lens.arms[0]), "at");
    assert.equal(themed, [...again.forms.values()].map((form) => [...(form.mesh.instanceColor?.array ?? [])].join(",")).join("|"), "the theme changed and changed back");
  }
  const legend = lens.chrome().legend;
  assert.deepEqual([legend.scale.label, legend.scale.unit, legend.scale.ticks.map((tick) => tick.text), legend.items.map((item) => item.swatch)], ["Angular speed", "rad/s", ["-64", "0", "64"], ["sp-context-form", "sp-mark", "sp-blank", "sp-faded"]]);
  // How the quantity that colours is modelled: a press in the scale's head opens the first run's entry of it.
  assert.deepEqual([legend.scale.select, legend.scale.selectWords], ["spatial-entry:drag-1:speed-rule", "How it is modelled"]);
  assert.ok(legend.note.text.includes("A coloured illustration: its colour is the recorded quantity, its form an illustration."), legend.note.text.join(" | "));
  assert.deepEqual(legend.items.map((item) => item.label), ["An illustration, not recorded by the run", "A turning mark", "No value at this time", "Glass: not recorded here"]);
  await lens.setColour(null);
  assert.equal(lens.chrome().legend.scale, undefined);
  lens.dispose();
});

test("colour by value on a surface: a face by a value on faces, a vertex by a value on vertices, a cell of a sheet by its own value, and the look of no value", async () => {
  const pkg = await openPackage(folderResolver(path.join(packages, "surface"))), rest = await pkg.openRun("surface-a"), grow = await pkg.openRun("surface-b");
  const arms = [{ run: rest, label: "At rest" }, { run: grow, label: "Growing" }], stops = sequenceStops(null, false), stop = (k) => new T.Color(stops[k]).toArray();
  // On the faces, f + 4t, on one scale both runs share: from 0 (face 0 at 0 s) to 15 (face 11 of the growing run's
  // second epoch at 1 s), over every saved sample but face 2's at 0.5 s in the run at rest; read from the index, so that
  // no value is read (a count of 0).
  const ranges = [await rangeOf(rest, "face-value"), await rangeOf(grow, "face-value")];
  assert.deepEqual(ranges.map((range) => [range.low, range.high, range.count]), [[0, 9, 0], [0, 15, 0]]);
  const onFaces = scaleOf(rest.tracks.get("face-value"), ranges, { arms });
  assert.deepEqual([onFaces.kind, onFaces.low, onFaces.high], ["sequential", 0, 15]);
  // At 0.625 s, half way between the samples at 0.5 s and 0.75 s, face 5 holds 5 + 2.5 = 7.5, half way up the scale, on
  // the ramp's third stop; face 0 holds 2.5, a sixth of the way up: two thirds of the way from the first stop to the
  // second (#6da7ec to #3987e5), 109 - 52 x 2/3, 167 - 32 x 2/3 and 236 - 7 x 2/3 in sRGB. Face 2 has no value: its sample
  // at 0.5 s is masked, so none is given between 0.5 s and 0.75 s, and its corners are drawn in the look of no value.
  let scene = new ArmScene(rest, { scale: 1, colours: COLOURS, colouring: { trackId: "face-value", scale: onFaces } });
  await rest.prepare(0.625);
  scene.place(0.625);
  let drawing = scene.surfaces[0];
  assert.ok(tone(cornersOf(drawing, 5), stop(2)), JSON.stringify(cornersOf(drawing, 5)));
  assert.ok(tone(cornersOf(drawing, 0), linearOf(109 - (52 * 2) / 3, 167 - (32 * 2) / 3, 236 - (7 * 2) / 3)));
  assert.ok(cornersOf(drawing, 2).every((corner) => corner.blank === 1), "no value on face 2");
  scene.dispose();

  // On the vertices, j + 8t, held from each sample to the next, from 0 to 14 (the growing run did not save it): at
  // 0.25 s vertex 5 holds 7, the middle, at its corner of face 4 (v0, v5, v6); vertex 0 holds 2, a seventh of the way up,
  // four sevenths of the way from the first stop to the second; vertex 6 holds 8, two sevenths of the way from the third
  // stop to the fourth (#256abf to #184f95). The face blends between its corners.
  const onVertices = scaleOf(rest.tracks.get("vertex-value"), [await rangeOf(rest, "vertex-value")], { arms: [arms[0]] });
  assert.deepEqual([onVertices.low, onVertices.high], [0, 14]);
  scene = new ArmScene(rest, { scale: 1, colours: COLOURS, colouring: { trackId: "vertex-value", scale: onVertices } });
  await rest.prepare(0.25);
  scene.place(0.25);
  drawing = scene.surfaces[0];
  const byVertex = Object.fromEntries(cornersOf(drawing, 4).map((corner) => [corner.vertex, [corner]]));
  assert.ok(tone(byVertex[5], stop(2)) && tone(byVertex[0], linearOf(109 - (52 * 4) / 7, 167 - (32 * 4) / 7, 236 - (7 * 4) / 7)) && tone(byVertex[6], linearOf(37 - (13 * 2) / 7, 106 - (27 * 2) / 7, 191 - (42 * 2) / 7)), JSON.stringify(byVertex));
  scene.dispose();

  // A category on the vertices is no number to blend: each vertex's tone fills the part of each face nearest it, up to
  // the middles of its edges and the face's middle. At 0.25 s vertex 0 is "middle", the category's second tone, and
  // vertex 1 "rim", its first; at 0.75 s vertex 1 is "pinned", its third. In face 0, (v0, v1, v2), the part of v0 runs
  // from (0, 0) to the middle of its edge to v1, (1, 0), the face's middle, (1, 2/3), and the middle of its edge to v2, (0.5, 1).
  const states = scaleOf(rest.tracks.get("vertex-state"), [await rangeOf(rest, "vertex-state")], { arms: [arms[0]] });
  scene = new ArmScene(rest, { scale: 1, colours: COLOURS, colouring: { trackId: "vertex-state", scale: states } });
  scene.place(0.25);
  drawing = scene.surfaces[0];
  let parts = cornersOf(drawing, 0);
  assert.equal(drawing.current.layout, "regions");
  near(parts.slice(0, 4).flatMap((corner) => corner.at), [0, 0, 0, 1, 0, 0, 1, 2 / 3, 0, 0.5, 1, 0]);
  assert.ok(tone(parts.slice(0, 4), new T.Color(CATEGORY.light[1]).toArray()) && tone(parts.slice(4, 8), new T.Color(CATEGORY.light[0]).toArray()));
  await rest.prepare(0.75);
  scene.place(0.75);
  parts = cornersOf(drawing, 0);
  assert.ok(tone(parts.slice(4, 8), new T.Color(CATEGORY.light[2]).toArray()), JSON.stringify(parts.slice(4, 8)));
  scene.dispose();

  // A value of each cell of a sheet, k + t, colours the cell's face: from 0 (cell 0 at 0 s) to 9 (cell 8 at 1 s), over
  // each sample of each cell alive then, read from the index (no value read, a count of 0).
  // At 0.5 s cell 4, face 3 of the second epoch, holds 4.5, the scale's middle; cell 7, face 6, holds 7.5, a third of
  // the way from the fourth stop to the fifth (#184f95 to #0d366b).
  const sheet = await open("sheet", "sheet-a"), cells = await rangeOf(sheet, "cell-value");
  assert.deepEqual([cells.low, cells.high, cells.count], [0, 9, 0]);
  scene = new ArmScene(sheet, { scale: 1, colours: COLOURS, colouring: { trackId: "cell-value", scale: scaleOf(sheet.tracks.get("cell-value"), [cells], { arms: [{ run: sheet, label: "a" }] }) } });
  await sheet.prepare(0.5);
  scene.place(0.5);
  drawing = scene.surfaces[0];
  assert.ok(tone(cornersOf(drawing, 3), stop(2)) && tone(cornersOf(drawing, 6), linearOf(24 - 11 / 3, 79 - 25 / 3, 149 - 42 / 3)));
  scene.dispose();

  // Drawn for context (a test's own package, the fan at rest declared an illustration): in the illustration's finish,
  // its rings running across each face as lines of one distance along the frame's x, on this flat fan the corner's own x
  // about the epoch's middle, spaced by a share of the faces' size: each face is 2 nm², so the share is 0.3 x sqrt(2) / 2.
  const drawnRun = await (await openPackage(folderResolver(path.join(own, "surface-drawn")))).openRun("drawn-a");
  scene = new ArmScene(drawnRun, { scale: 1, colours: COLOURS });
  await drawnRun.prepare(0.25);
  scene.place(0.25);
  drawing = scene.surfaces[0];
  const { look, position, count } = drawing.current;
  assert.equal(drawing.mesh.material.userData.finish, "illustrated");
  for (let g = 0; g < count; g += 1) near([look[g * 4], look[g * 4 + 3]], [position[g * 3], (0.3 * Math.SQRT2) / 2]);
  scene.dispose();
});

test("a press on a face picks it: a cell of a sheet as its entity, a face of a body by its epoch and its place, with the panel's words", async () => {
  // A real three.js ray straight down onto the sheet at 0.25 s at (0.3, 0.2) falls on cell 0, and from below on the
  // same; at 0.75 s, onto (-3, 3), above the old middle of cell 3, on cell 7, and onto (-3, 1) on cell 8.
  const run = await open("sheet", "sheet-a"), scene = new ArmScene(run, { scale: 1, colours: COLOURS }), drawing = scene.surfaces[0];
  const pressed = (onto, x, y, from = 10) => {
    onto.mesh.updateMatrixWorld(true);
    const [hit] = new T.Raycaster(new T.Vector3(x, y, from), new T.Vector3(0, 0, -Math.sign(from))).intersectObject(onto.mesh, false);
    return hit ? onto.mesh.userData.pick(hit) : null;
  };
  await run.prepare(0.25);
  scene.place(0.25);
  assert.deepEqual([pressed(drawing, 0.3, 0.2), pressed(drawing, 0.3, 0.2, -10)], ["spatial:sheet-a:cell-0", "spatial:sheet-a:cell-0"]);
  await run.prepare(0.75);
  scene.place(0.75);
  assert.deepEqual([pressed(drawing, -3, 3), pressed(drawing, -3, 1)], ["spatial:sheet-a:cell-7", "spatial:sheet-a:cell-8"]);
  scene.dispose();
  // The body at rest at 0.25 s: (1, 0.5) lies in face 0, the triangle (0, 0), (2, 0), (1, 2); (-1, -0.5) in face 3,
  // (0, 0), (-2, 0), (-1, -2). A face of a body is no entity, and is picked by its epoch and its place.
  const restRun = await open("surface", "surface-a"), body = new ArmScene(restRun, { scale: 1, colours: COLOURS });
  await restRun.prepare(0.25);
  body.place(0.25);
  assert.deepEqual([pressed(body.surfaces[0], 1, 0.5), pressed(body.surfaces[0], -1, -0.5)], ["spatial-face:surface-a:body-0-surface:e0:0", "spatial-face:surface-a:body-0-surface:e0:3"]);
  body.dispose();

  // The panel, on the lens. At 0.25 s face 0 holds 0 + 4 x 0.25 = 1, and the push (0, 0, 4 x 0.25) pN; its corners, v0,
  // v1 and v2, hold j + 8 x 0.25 = 2, 3 and 4, and are "middle", "rim" and "rim"; every value is a saved sample at 0.25 s.
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "surface")), document: null });
  await lens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  const at = async (time) => {
    await Promise.all(lens.arms.map((arm) => arm.run.prepare(time)));
    lens.player.seek(time);
  };
  await at(0.25);
  const F0 = "spatial-face:surface-a:body-0-surface:e0:0";
  // A face is known by its surface, its epoch and its place, at any time; a place the epoch has not, or an epoch the run's surface has not, is not.
  assert.deepEqual([F0, "spatial-face:surface-a:body-0-surface:e0:6", "spatial-face:surface-a:body-0-surface:e1:0", "spatial-face:surface-b:body-0-surface:e1:11"].map((id) => lens.has(id)), [true, false, false, true]);
  let panel = lens.describe(F0);
  assert.equal(panel.label, "Face 1");
  assert.deepEqual(panel.facts.slice(0, 10), [
    ["Run", "At rest"],
    ["Run time", "0.25 s"],
    ["On the surface", "A body (body-0-surface)"],
    ["Its epoch", "e0, face 1 of 6"],
    ["Its vertices", "3"],
    ["A value on each face", "1 · simulated"],
    ["A push on each face", "(0, 0, 1) pN · simulated"],
    ["A value at each vertex, at its corners", "vertex 1: 2 · vertex 2: 3 · vertex 3: 4 · simulated"],
    ["A state of each vertex, at its corners", "vertex 1: middle · vertex 2: rim · vertex 3: rim · simulated"],
    ["How its values were got", "a saved sample, saved at 0.25 s"],
  ]);
  // How it was recorded and how it is drawn stand among its facts; how it is modelled leads its card.
  assert.deepEqual(panel.facts.slice(10).map(([label]) => label), ["How it is drawn"]);
  assert.deepEqual(panel.modelled.entries.map((entry) => [entry.id, entry.whole]), [["invented", true]]);
  assert.deepEqual(panel.opens[0].items, [{ id: "spatial:surface-a:body-0", label: "A body" }]);
  // At 0.375 s the values on the face lie between two samples, and those at its corners are held from the one before.
  await at(0.375);
  const facts = Object.fromEntries(lens.describe(F0).facts);
  assert.deepEqual([facts["A value on each face"], facts["A value at each vertex, at its corners"], facts["How its values were got"]], ["1.5 · simulated", "vertex 1: 2 · vertex 2: 3 · vertex 3: 4 · simulated", "A value on each face: between two saved samples, saved at 0.25 s; A push on each face: between two saved samples, saved at 0.25 s; A value at each vertex: held from the sample before, saved at 0.25 s; A state of each vertex: held from the sample before, saved at 0.25 s"]);
  // A face of the growing body's first epoch, at 0.75 s, when its faces are those of the second: it says so, and gives no value.
  await at(0.75);
  panel = lens.describe("spatial-face:surface-b:body-0-surface:e0:0");
  assert.deepEqual(panel.facts.slice(2, 4), [["On the surface", "A body (body-0-surface)"], ["Its place", "Not a face of the surface at this time: its faces then are those of its epoch e1."]]);
  assert.ok(!panel.facts.some(([label]) => label === "A value on each face"));
  // A face has no one recorded place: nothing is measured from it.
  assert.equal(lens.inspector.measure(lens.inspector.find(F0), lens.inspector.find("spatial:surface-a:body-0")).text, "Nothing can be measured between Face 1 of A body and A body, which needs a recorded place of each: Face 1 of A body: a face has no one recorded place: its corners have theirs; A body: the run records no place for A body: it has no position and no frame of its own.");
  // The body's own panel lists its faces at the time, each to be chosen; the card gives on how many faces a value is.
  await at(0.25);
  assert.deepEqual(lens.describe("spatial:surface-a:body-0").opens[0].items.map((item) => item.id), [0, 1, 2, 3, 4, 5].map((f) => `spatial-face:surface-a:body-0-surface:e0:${f}`));
  const words = (id, time) => valueWords(lens.arms[1].run, lens.arms[1].run.tracks.get(id), time, "at").text;
  assert.deepEqual([words("face-value", 0.25), words("face-value", 0.75), words("body-0-vertices", 0.75)], ["On 6 faces", "On 12 faces", "12 faces"]);
  // What can colour it: each quantity of one number on its faces or its vertices; the push, three numbers, is not offered.
  assert.deepEqual(lens.colourChoices().map((choice) => [choice.id, choice.offered]), [["face-value", true], ["vertex-value", true], ["face-push", false], ["vertex-state", true]]);
  // The legend's key and note for a surface; coloured by a value at the vertices, how it is blended.
  let legend = lens.chrome().legend;
  assert.ok(legend.items.some((item) => item.label === "A surface: flat faces between recorded vertices") && legend.note.text.includes("A surface's faces are flat between recorded vertices, cut into triangles for drawing only, and drawn on both sides."), JSON.stringify(legend));
  await lens.setColour("vertex-value");
  assert.ok(lens.chrome().legend.note.text.includes("A value at a surface's vertices blends across each face; a face with a corner that has none has no value."));
  lens.dispose();

  // A cell of a sheet is drawn as a face of the sheet's surface, and its panel says so, with how the run says it is drawn.
  const cellsLens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "sheet")), document: null });
  await cellsLens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  const cell = Object.fromEntries(cellsLens.describe("spatial:sheet-a:cell-3").facts);
  assert.deepEqual([cell["Drawn as"], cell["How it is drawn"]], ["a face of the surface of A sheet of cells", "Each face is drawn as a flat polygon of its own, both of its sides."]);
  legend = cellsLens.chrome().legend;
  assert.ok(legend.note.text.includes("The seams between a sheet's faces are the picture's own lines."));
  cellsLens.dispose();
});

test("a quantity's members: offered with a choice of member, each member's own range and colour, its words by label, a long list cut", async () => {
  // The junctions fixture's flat body (members-b), by hand: on face f, m0 ("First") is f + 4t and m1 ("Second") 10 + f - 4t,
  // every 1/4 s from 0 to 1 s, linear; face 2 is masked at 0.5 s, both members at once. Over the 6 x 5 - 1 = 29 saved
  // samples, m0 runs from 0 (face 0 at 0 s) to 9 (face 5 at 1 s), and m1 from 6 (face 0 at 1 s) to 15 (face 5 at 0 s).
  const body = await open("junctions", "members-b");
  const choice = colourChoices([body]).find((item) => item.id === "face-amount");
  assert.deepEqual([choice.offered, choice.members.map((member) => [member.member_id, member.label])], [true, [["m0", "First"], ["m1", "Second"]]]);
  const ranges = [await rangeOf(body, "face-amount", { member: 0 }), await rangeOf(body, "face-amount", { member: 1 })];
  assert.deepEqual(ranges.map((range) => [range.low, range.high, range.count]), [[0, 9, 29], [6, 15, 29]]);
  const [first, second] = body.tracks.get("face-amount").members, arms = [{ run: body, label: "Flat body" }];
  const scales = [scaleOf(body.tracks.get("face-amount"), [ranges[0]], { arms, member: first }), scaleOf(body.tracks.get("face-amount"), [ranges[1]], { arms, member: second })];
  assert.deepEqual(scales.map((scale) => [scale.kind, scale.low, scale.high, scale.legend.label]), [["sequential", 0, 9, "Two amounts on each face: First"], ["sequential", 6, 15, "Two amounts on each face: Second"]]);
  // At 0.375 s, half way between two samples, face 3 holds m0 = 3 + 1.5 = 4.5, the middle of its scale, the ramp's third
  // stop; and m1 = 13 - 1.5 = 11.5, (11.5 - 6) / 9 of the way up its own: 4/9 of the way from the third stop to the fourth
  // (#256abf to #184f95). Face 2 has no value then (its sample at 0.5 s is masked), by either member.
  const stops = sequenceStops(null, false);
  await body.prepare(0.375);
  const faceOf = async (member, scale) => {
    const scene = new ArmScene(body, { scale: 1, colours: COLOURS, colouring: { trackId: "face-amount", scale, member } });
    scene.place(0.375);
    const out = { at: scene.colouring.memberAt, three: cornersOf(scene.surfaces[0], 3), two: cornersOf(scene.surfaces[0], 2) };
    scene.dispose();
    return out;
  };
  let painted = await faceOf(first, scales[0]);
  assert.ok(painted.at === 0 && tone(painted.three, new T.Color(stops[2]).toArray()) && painted.two.every((corner) => corner.blank === 1), JSON.stringify(painted.three[0]));
  painted = await faceOf(second, scales[1]);
  assert.ok(painted.at === 1 && tone(painted.three, linearOf(37 - (13 * 4) / 9, 106 - (27 * 4) / 9, 191 - (42 * 4) / 9)) && painted.two.every((corner) => corner.blank === 1), JSON.stringify(painted.three[0]));

  // A test's own package: one body with eight members of its own, member k (Member k + 1) k + 4t. At 0.25 s member k is
  // k + 1. Its members are said by their labels, the one chosen first; eight are more than five, so four are said and
  // the rest counted, and every one is given where all are asked for.
  const one = await (await openPackage(folderResolver(path.join(own, "members-one")))).openRun("members-a"), amounts = one.tracks.get("body-amounts");
  await one.prepare(0.25);
  let words = valueWords(one, amounts, 0.25, "at");
  assert.equal(words.text, "Member 1: 1 amol · Member 2: 2 amol · Member 3: 3 amol · Member 4: 4 amol · and 4 more");
  words = valueWords(one, amounts, 0.25, "at", 0, "m5");
  assert.equal(words.text, "Member 6: 6 amol · Member 1: 1 amol · Member 2: 2 amol · Member 3: 3 amol · and 4 more");
  assert.deepEqual([words.cut, words.lines()], [true, ["Member 6: 6 amol", "Member 1: 1 amol", "Member 2: 2 amol", "Member 3: 3 amol", "Member 4: 4 amol", "Member 5: 5 amol", "Member 7: 7 amol", "Member 8: 8 amol"]]);
  // Coloured by Member 6, 5 + 4t, on its own range from 5 to 9: at 0.25 s 6, a quarter of the way, the ramp's second stop.
  const six = await rangeOf(one, "body-amounts", { member: 5 });
  assert.deepEqual([six.low, six.high, six.count], [5, 9, 5]);
  const member = amounts.members[5], sphere = new ArmScene(one, { scale: 1, colours: COLOURS, colouring: { trackId: "body-amounts", scale: scaleOf(amounts, [six], { arms: [{ run: one, label: "a" }], member }), member } });
  sphere.place(0.25);
  const ball = [...sphere.forms.values()].find((form) => form.parts.some((item) => item.shape.representation_id === "body-shape"));
  assert.ok(ball.look.getZ(0) === 0 && [0, 1, 2].every((n) => Math.abs(ball.mesh.instanceColor.array[n] - new T.Color(stops[1]).toArray()[n]) < 1e-6));
  sphere.dispose();
  // On the view's lens: colour by a member, the card's chart of one member, and the panel's words with its whole list.
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(own, "members-one")), document: null });
  await lens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  await Promise.all(lens.arms.map((arm) => arm.run.prepare(0.25)));
  lens.player.seek(0.25);
  assert.deepEqual([lens.memberOf("body-amounts").member_id, lens.colourChoices().find((item) => item.id === "body-amounts").members.length], ["m0", 8]);
  await lens.setColour("body-amounts", "m5");
  assert.deepEqual([lens.colouring.member.member_id, lens.colouring.scale.legend.label, lens.colouring.scale.low, lens.colouring.scale.high, lens.chrome().legend.scale.label], ["m5", "Eight amounts: Member 6", 5, 9, "Eight amounts: Member 6"]);
  await lens.setMember("body-amounts", "m2");
  assert.deepEqual([lens.colouring.member.member_id, lens.colouring.scale.low, lens.colouring.scale.high], ["m2", 2, 6]);
  const series = await lens.series.read(lens.arms[0].run, "body-amounts", 0, "m2");
  assert.deepEqual([series.member, series.note, Array.from(series.t, (time, row) => [time, series.v[row]])], ["m2", null, [[0, 2], [0.25, 3], [0.5, 4], [0.75, 5], [1, 6]]]);
  const panel = lens.describe("spatial:members-a:body-0"), facts = Object.fromEntries(panel.facts);
  assert.equal(facts["Eight amounts"], "Member 3: 3 amol · Member 1: 1 amol · Member 2: 2 amol · Member 4: 4 amol · and 4 more · simulated");
  assert.deepEqual(panel.disclosures, [{ title: "Eight amounts: all 8 members", lines: ["Member 3: 3 amol", "Member 1: 1 amol", "Member 2: 2 amol", "Member 4: 4 amol", "Member 5: 5 amol", "Member 6: 6 amol", "Member 7: 7 amol", "Member 8: 8 amol"] }]);
  // Past the reader's limit of bytes (0 here), a member's range is its quantity's from the index, every member together
  // (k + 4t for k from 0 to 7: 0 to 11): the picture is coloured on it, never refused, and the legend gives the note.
  lens.rangeLimit = 0;
  await lens.setColour("body-amounts", "m2");
  assert.deepEqual([lens.colourRefusal, lens.colouring?.member.member_id, lens.colouring?.scale.low, lens.colouring?.scale.high], [null, "m2", 0, 11]);
  assert.ok(lens.colouring.scale.legend.said.includes(BOUNDED), lens.colouring.scale.legend.said);
  lens.rangeLimit = RANGE_LIMIT;
  await lens.setColour("body-amounts", "m2");
  assert.deepEqual([lens.colouring.scale.low, lens.colouring.scale.high, lens.colouring.scale.legend.said.includes(BOUNDED)], [2, 6, false]);
  lens.dispose();
});

/** An instance of an instanced mesh in the picture, its matrix's columns: its x, y and z, each with its size, and where it stands. */
function columnsOf(mesh, k) {
  const m = new T.Matrix4();
  mesh.getMatrixAt(k, m);
  let root = mesh;
  while (root.parent) root = root.parent;
  root.updateMatrixWorld(true);
  const e = m.premultiply(mesh.matrixWorld).elements, column = (n) => [e[n * 4], e[n * 4 + 1], e[n * 4 + 2]];
  return { x: column(0), y: column(1), z: column(2), at: column(3) };
}
/** What a press straight down at (x, y) picks among a scene's meshes, as the stage picks (pickAlong). */
const pickDown = (scene, x, y) => pickAlong(scene.group, [x, y, 10], [0, 0, -1])?.id ?? null;
const TONES = { ...COLOURS, junction: new T.Color("#eef3f6"), way: new T.Color("#12283a") };

test("junctions: on the edge two cells share, a segment's line where they share none, coloured by a flow with its way, and their panels", async () => {
  // The junctions fixture's sheet, by hand: four squares of side 2 at z = 0.5, a slab 0.25 deep. j-0-1 (cell-0 to cell-1)
  // is drawn on their edge from (2, 0) to (2, 2), j-0-2 on the edge from (2, 2) to (0, 2), j-1-3 on the edge from (4, 2)
  // to (2, 2) and j-2-3 on the edge from (2, 2) to (2, 4), each the way the first end's cell names it; j-0-3, whose cells
  // share a corner and no edge, by its segment from (1, 1, 0.5) to (3, 3, 0.5); j-bath and j-node, each with an end that has
  // no shape, not at all. The cells' size is 2 nm: a band is 2/14 wide, stands 2/28 proud of the top and of the bottom,
  // and stops 2/28 short of each end of its edge: 2 - 1/7 long, 0.25 + 1/7 high, its middle 0.125 below the top.
  const run = await open("junctions", "junctions-a");
  await run.prepare(0);
  let scene = new ArmScene(run, { scale: 1, colours: TONES }), drawing = scene.surfaces[0];
  scene.place(0.25);
  let edges = drawing.edgesNow;
  // Each band by its junction's id (the fixture may gain junctions; these keep theirs).
  const bandOf = (edges, id) => [...edges.joinOf.keys()].find((j) => edges.joins[edges.joinOf[j]].id === id) ?? -1;
  const drawn = drawing.joins.map((junction) => junction.id);
  assert.ok(["j-0-1", "j-0-2", "j-1-3", "j-2-3"].every((id) => drawn.includes(id) && bandOf(edges, id) >= 0) && !["j-0-3", "j-bath", "j-node"].some((id) => drawn.includes(id)) && edges.arrows === null, JSON.stringify(drawn));
  const long = 2 - 1 / 7, wide = 1 / 7, tall = 0.25 + 1 / 7;
  const bands = { "j-0-1": [2, 1, [0, long, 0], [wide, 0, 0]], "j-0-2": [1, 2, [-long, 0, 0], [0, wide, 0]], "j-1-3": [3, 2, [-long, 0, 0], [0, wide, 0]], "j-2-3": [2, 3, [0, long, 0], [wide, 0, 0]] };
  for (const [id, [x, y, along, across]] of Object.entries(bands)) {
    const band = columnsOf(edges.bands, bandOf(edges, id));
    near([...band.at, ...band.y, ...band.x, ...band.z], [x, y, 0.375, ...along, ...across, 0, 0, tall], 1e-6);
  }
  // Its tone where nothing colours it: the junctions' own, not the cells'.
  near(Array.from(edges.bands.instanceColor.array.subarray(bandOf(edges, "j-0-1") * 3, bandOf(edges, "j-0-1") * 3 + 3)), TONES.junction.toArray());
  // The segment's rod from end to end: about (2, 2, 0.5), 2 sqrt 2 long, along (1, 1, 0) / sqrt 2.
  const rod = instances(scene)["j-0-3-seam:rod"];
  near([...rod.at, rod.size[1], ...rod.up], [2, 2, 0.5, 2 * Math.SQRT2, Math.SQRT1_2, Math.SQRT1_2, 0]);
  // A press on a band picks its junction, one beside it the cell, one on the segment's line its junction.
  assert.deepEqual([pickDown(scene, 2, 0.6), pickDown(scene, 0.5, 1.5), pickDown(scene, 1.6, 1.6)], ["spatial:junctions-a:j-0-1", "spatial:junctions-a:cell-0", "spatial:junctions-a:j-0-3"]);
  scene.dispose();

  // Coloured by the flow, directed from_to: its saved samples run from -2 (j-node from 0.5 s) to 2 (j-node before), so the
  // scale is centred on zero and reaches 2 each way. At 0.25 s j-0-1's 0.5 stands at 0.625 of the scale, three quarters of
  // the way from the neutral middle #cdd2d8 to #8cb8ef: 205 - 0.75 x 65, 210 - 0.75 x 26, 216 + 0.75 x 23 in sRGB; j-0-3's
  // 0.25 at 0.5625, three eighths of the way. The cells are no junctions: faint glass. Each band has an arrow across its
  // edge towards its second end (j-0-1's towards cell-1, +x), and the segment one along it, towards (3, 3), in a tone of
  // their own.
  const flow = await rangeOf(run, "junction-flow");
  assert.deepEqual([flow.low, flow.high], [-2, 2]);
  const scale = scaleOf(run.tracks.get("junction-flow"), [flow], { arms: [{ run, label: "a" }] });
  assert.deepEqual([scale.kind, scale.low, scale.high], ["diverging", -2, 2]);
  scene = new ArmScene(run, { scale: 1, colours: TONES, colouring: { trackId: "junction-flow", scale } });
  drawing = scene.surfaces[0];
  scene.place(0.25);
  edges = drawing.edgesNow;
  assert.deepEqual([drawing.mesh.material.userData.finish, edges.bands.material.userData.finish, drawing.way], ["faded", "recorded", 1]);
  const first = bandOf(edges, "j-0-1");
  near(Array.from(edges.bands.instanceColor.array.subarray(first * 3, first * 3 + 3)), linearOf(205 - 0.75 * 65, 210 - 0.75 * 26, 216 + 0.75 * 23), 1e-5);
  const arrow = columnsOf(edges.arrows, first), length = Math.hypot(...arrow.y);
  near([...arrow.y.map((value) => value / length), Array.from(edges.arrows.instanceColor.array.subarray(first * 3, first * 3 + 3))].flat(), [1, 0, 0, ...TONES.way.toArray()]);
  // The mark of its way is a flat dart (spatial_forms.js), a ninth of the cells' size long across the edge and as wide
  // along it, 2/9: its tip along +x, its width along x x z = -y (its frame never mirrored), its two plates a 160th of the
  // cells' size, 1/80, beyond the band's top and its bottom, so 0.25 + 1/7 + 1/40 apart about the band's middle.
  near(Object.values(arrow).flat(), [0, -2 / 9, 0, 2 / 9, 0, 0, 0, 0, 0.25 + 1 / 7 + 1 / 40, 2, 1, 0.375]);
  const parts = instances(scene), rodColour = [...scene.forms.values()].find((form) => form.key.startsWith("cylinder:"));
  // The segment's dart, at its middle along it towards (3, 3), lying flat in the world's x and y, the rod's: 5 rods long,
  // 3.5 wide, its plates 1.1 rods above the rod's axis and below it (a rod is 0.045 x 1.5 = 0.0675 round).
  near([...parts["j-0-3-seam:way"].at, ...parts["j-0-3-seam:way"].up, ...parts["j-0-3-seam:way"].size], [2, 2, 0.5, Math.SQRT1_2, Math.SQRT1_2, 0, 0.0675 * 3.5, 0.0675 * 5, 0.0675 * 2.2]);
  near(Array.from(rodColour.mesh.instanceColor.array.subarray(0, 3)), linearOf(205 - 0.375 * 65, 210 - 0.375 * 26, 216 + 0.375 * 23), 1e-5);
  const wayForm = scene.forms.get("dart:ink");
  near(Array.from(wayForm.mesh.instanceColor.array.subarray(0, 3)), TONES.way.toArray());
  scene.dispose();
  // A difference that is to_minus_from (junction-difference, m0 at the second end less m0 at the first) counts positive the
  // way a flow does, towards the second end; one that is from_minus_to (junction-drop) the other way, towards the first:
  // j-0-1's dart along +x, its width along -y, then along -x, its width along +y (turned end for end, not mirrored); the
  // segment's dart towards (3, 3), then towards (1, 1).
  for (const [id, way] of [["junction-difference", 1], ["junction-drop", -1]]) {
    const signedScene = new ArmScene(run, { scale: 1, colours: TONES, colouring: { trackId: id, scale: scaleOf(run.tracks.get(id), [await rangeOf(run, id)], { arms: [{ run, label: "a" }] }) } });
    signedScene.place(0.25);
    const signedEdges = signedScene.surfaces[0].edgesNow, dart = columnsOf(signedEdges.arrows, bandOf(signedEdges, "j-0-1"));
    near([signedScene.surfaces[0].way, ...dart.x, ...dart.y, ...instances(signedScene)["j-0-3-seam:way"].up], [way, 0, (-way * 2) / 9, 0, (way * 2) / 9, 0, 0, way * Math.SQRT1_2, way * Math.SQRT1_2, 0]);
    signedScene.dispose();
  }

  // Coloured by a member of the cells' amounts: m1 ("Second", k + t in cell-k) runs from 0 to 4; at 0.25 s cell-1's 1.25
  // is at 0.3125, a quarter of the way from the ramp's second stop to its third (#3987e5 to #256abf). Then m2 ("Third",
  // 10 + k) from 10 to 13: cell-1's 11 a third of the way between the same two stops.
  const stops = sequenceStops(null, false), amount = run.tracks.get("cell-amount");
  const cellOf = async (member, place) => {
    const range = await rangeOf(run, "cell-amount", { member: place });
    const coloured = new ArmScene(run, { scale: 1, colours: TONES, colouring: { trackId: "cell-amount", member: amount.members[place], scale: scaleOf(amount, [range], { arms: [{ run, label: "a" }], member: amount.members[place] }) } });
    coloured.place(0.25);
    const corners = cornersOf(coloured.surfaces[0], 1), out = [range.low, range.high, coloured.colouring.memberAt, corners];
    coloured.dispose();
    return out;
  };
  let [low, high, at, corners] = await cellOf("m1", 1);
  assert.ok(low === 0 && high === 4 && at === 1 && tone(corners, linearOf(57 - 5, 135 - 7.25, 229 - 9.5)), JSON.stringify(corners[0]));
  [low, high, at, corners] = await cellOf("m2", 2);
  assert.ok(low === 10 && high === 13 && at === 2 && tone(corners, linearOf(57 - 20 / 3, 135 - 29 / 3, 229 - 38 / 3)), JSON.stringify(corners[0]));
  assert.ok(stops[1] === "#3987e5" && stops[2] === "#256abf");

  // A test's own package: two cells, cell-a on the left and cell-b on the right, and one junction j-b-a from cell-b to
  // cell-a, its flow -1 + 2t. On its scale, from -1 to 1, at 0.25 s its -0.5 is a quarter of the way up, half way from
  // #e8853f to #f6c095: (232 + 246) / 2, (133 + 192) / 2, (63 + 149) / 2 in sRGB; at 0.75 s its 0.5 is half way from #8cb8ef
  // to #4a8ee0. Its arrow points from cell-b to cell-a, -x, whatever the value; its band stands on their edge, about (2, 1),
  // its middle half the slab's depth, 2/8 / 2, below the top at z = 0. Its dart is of one size at both times, whatever
  // the value: 2/9 long along -x, 2/9 wide along -x x z = +y, its plates 0.25 + 1/7 + 1/40 apart about the band's middle.
  const cells = await (await openPackage(folderResolver(path.join(own, "two-cells")))).openRun("cells-a");
  await cells.prepare(0);
  const turned = await rangeOf(cells, "flow"), signed = new ArmScene(cells, { scale: 1, colours: TONES, colouring: { trackId: "flow", scale: scaleOf(cells.tracks.get("flow"), [turned], { arms: [{ run: cells, label: "a" }] }) } });
  for (const [time, colour] of [[0.25, linearOf(239, 162.5, 106)], [0.75, linearOf(107, 163, 231.5)]]) {
    await cells.prepare(time);
    signed.place(time);
    const junction = signed.surfaces[0].edgesNow, way = columnsOf(junction.arrows, 0), size = Math.hypot(...way.y);
    near([...Array.from(junction.bands.instanceColor.array.subarray(0, 3)), ...way.y.map((value) => value / size), ...columnsOf(junction.bands, 0).at], [...colour, -1, 0, 0, 2, 1, -0.125], 1e-5);
    near(Object.values(way).flat(), [0, 2 / 9, 0, -2 / 9, 0, 0, 0, 0, 0.25 + 1 / 7 + 1 / 40, 2, 1, -0.125]);
  }
  signed.dispose();
  // sheet-cases, by hand (tools/lib/spatial_test_packages.py): the junction j-b-a from cell-b, its corners listed
  // clockwise, to cell-a, its flow 1. In masked-a, flat, at 0.25 s: across their edge towards cell-a, -x, 2/14 wide; along
  // it, up x across = z x -x = -y, so that the band is never mirrored, 2 - 1/7 long; 0.25 + 1/7 tall about (2, 1, -0.125).
  // Its dart 2/9 long towards cell-a, 2/9 wide along across x up = +y, its plates 0.25 + 1/7 + 1/40 apart.
  const handed = ({ x, y, z }) => x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]);
  const flowOf = (caseRun) => rangeOf(caseRun, "flow").then((range) => ({ trackId: "flow", scale: scaleOf(caseRun.tracks.get("flow"), [range], { arms: [{ run: caseRun, label: "a" }] }) }));
  const flatCase = await cases("masked-a");
  await flatCase.prepare(0);
  await flatCase.prepare(0.25);
  const clockwise = new ArmScene(flatCase, { scale: 1, colours: TONES, colouring: await flowOf(flatCase) });
  clockwise.place(0.25);
  const flatJoin = clockwise.surfaces[0].edgesNow, flatBand = columnsOf(flatJoin.bands, 0), flatDart = columnsOf(flatJoin.arrows, 0);
  near([...Object.values(flatBand).flat(), ...Object.values(flatDart).flat()], [-1 / 7, 0, 0, 0, -(2 - 1 / 7), 0, 0, 0, 0.25 + 1 / 7, 2, 1, -0.125, 0, 2 / 9, 0, -2 / 9, 0, 0, 0, 0, 0.25 + 1 / 7 + 1 / 40, 2, 1, -0.125]);
  assert.ok(handed(flatBand) > 0 && handed(flatDart) > 0, "neither the band nor its dart is mirrored");
  clockwise.dispose();
  // folded-a: a sheet that does not say it is flat is a skin, cell-a at z = 0 and cell-b turned up about their edge by 45
  // degrees, listed clockwise: its own normal (1, 0, -1) / sqrt 2, cell-a's (0, 0, 1). The band of j-b-a is up along the
  // mean of the two, cell-a's turned to cell-b's side, (sin pi/8, 0, -cos pi/8), and stands about the sheet's own height,
  // 2/28 on each side, 1/7 tall in all (no slab's depth below it), about the edge's middle (2, 1, 0); across, towards
  // cell-a, (-cos pi/8, 0, -sin pi/8), 2/14 wide; along their edge, up x across = +y, 2 - 1/7 long. Its dart 2/9 long
  // towards cell-a, 2/9 wide along across x up = -y, its plates 1/7 + 1/40 apart, about the same middle.
  const c8 = Math.cos(Math.PI / 8), s8 = Math.sin(Math.PI / 8), foldedCase = await cases("folded-a");
  await foldedCase.prepare(0.25);
  const turnedUp = new ArmScene(foldedCase, { scale: 1, colours: TONES, colouring: await flowOf(foldedCase) });
  turnedUp.place(0.25);
  const skinJoin = turnedUp.surfaces[0].edgesNow;
  assert.deepEqual([turnedUp.surfaces[0].slab, skinJoin.count], [false, 1]);
  near(Object.values(columnsOf(skinJoin.bands, 0)).flat(), [-c8 / 7, 0, -s8 / 7, 0, 2 - 1 / 7, 0, s8 / 7, 0, -c8 / 7, 2, 1, 0]);
  near(Object.values(columnsOf(skinJoin.arrows, 0)).flat(), [0, -2 / 9, 0, (-c8 * 2) / 9, 0, (-s8 * 2) / 9, s8 * (1 / 7 + 1 / 40), 0, -c8 * (1 / 7 + 1 / 40), 2, 1, 0]);
  turnedUp.dispose();

  // The panels, on the view's lens, at 0.25 s: a junction's two ends, what a positive value means, and its values; one
  // not drawn says why; a cell lists its junctions, each with the part at its other end.
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "junctions")), document: null });
  await lens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  const at25 = async (time) => {
    await Promise.all(lens.arms.map((arm) => arm.run.prepare(time)));
    lens.player.seek(time);
  };
  await at25(0.25);
  assert.equal(lens.failed, null);
  const facts = (id) => Object.fromEntries(lens.describe(`spatial:junctions-a:${id}`).facts);
  let words = facts("j-0-1");
  assert.deepEqual(["Its first end", "Its second end", "Drawn as", "The flow through each junction, counted positive", "The flow through each junction", "How open each junction is"].map((key) => words[key]), ["Cell 0", "Cell 1", "a band on the edge between Cell 0 and Cell 1, a form of the picture's own", "From Cell 0 to Cell 1", "0.5 amol/s · simulated", "0.125 · simulated"]);
  assert.ok(!("How open each junction is, counted positive" in words), "a quantity with no direction says nothing of a sign");
  assert.equal(facts("j-0-3")["Drawn as"], "segment (an illustration)");
  words = facts("j-bath");
  assert.deepEqual([words["Drawn as"], words["The flow through each junction, counted positive"], words["The flow through each junction"]], ["Not drawn: its end A bath has no shape", "From A bath to Cell 0", "1 amol/s · simulated"]);
  await at25(0.75);
  words = facts("j-node");
  assert.deepEqual([words["Drawn as"], words["The flow through each junction, counted positive"], words["The flow through each junction"]], ["Not drawn: its end A node has no shape", "From Cell 3 to A node", "-2 amol/s · simulated"]);
  assert.deepEqual(lens.describe("spatial:junctions-a:j-0-1").opens[0].items.map((item) => item.label), ["Cell 0", "Cell 1"]);
  const joined = lens.describe("spatial:junctions-a:cell-0").opens.find((group) => group.title === "Its junctions").items.map((item) => [item.id, item.label]);
  const wanted = [["spatial:junctions-a:j-0-1", "Junction from cell-0 to cell-1, with Cell 1"], ["spatial:junctions-a:j-0-2", "Junction from cell-0 to cell-2, with Cell 2"], ["spatial:junctions-a:j-0-3", "Junction from cell-0 to cell-3, with Cell 3"], ["spatial:junctions-a:j-bath", "Junction from bath-0 to cell-0, with A bath"]];
  assert.ok(wanted.every(([id, label]) => joined.some((item) => item[0] === id && item[1] === label)) && !joined.some(([id]) => id.endsWith(":j-1-3")), JSON.stringify(joined));
  // What can colour the picture: the flow, a quantity of junctions drawn on the sheet's edges and of its segment; the
  // cells' amounts with a choice of member; the bath's level, whose part is not drawn, is not offered.
  const offered = Object.fromEntries(lens.colourChoices().map((choice) => [choice.id, [choice.offered, choice.members?.length ?? 0]]));
  assert.deepEqual([offered["junction-flow"], offered["cell-amount"], offered["bath-level"]], [[true, 0], [true, 3], [false, 0]]);
  await lens.setColour("cell-amount", "m1");
  assert.deepEqual([lens.colouring.scale.low, lens.colouring.scale.high, lens.chrome().legend.scale.label], [0, 4, "Amounts in each cell: Second"]);
  await lens.setColour("junction-flow");
  const legend = lens.chrome().legend;
  assert.ok(legend.items.some((item) => item.swatch === "sp-way") && legend.note.text.includes("Each junction's arrow points the way its quantity counts positive; it does not change with the value.") && legend.scale.said.startsWith("Centred on zero: positive is the way each junction's arrow points."), JSON.stringify(legend));
  lens.dispose();
  // A difference, directed to_minus_from: its second end's value less its first's.
  const two = new SpatialLens(null, null, { resolver: folderResolver(path.join(own, "two-cells")), document: null });
  await two.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.equal(Object.fromEntries(two.describe("spatial:cells-a:j-b-a").facts)["A difference across the junction, counted positive"], "Cell A's value less Cell B's");
  two.dispose();
});

test("a large sheet: its cells a population's faces and its junctions found in their tables, drawn as the same sheet stated entity by entity, each never-draw with a fault planted", async () => {
  // The fixture junctions-compact states the sheet of the fixture junctions through populations (its maker's docstring):
  // cell-k is cells:k, face k; j-0-1, j-0-2, j-1-3, j-2-3 and j-0-3 are joins:0 to joins:4, the last with its seam from
  // (1, 1, 0.5) to (3, 3, 0.5); j-bath and j-node are bath-joins:0 and node-joins:0, each with an end a declared entity.
  // The check's own sheet-renumbered is the same with its cells numbered 10, 13, 17 and 20 (tools/lib/spatial_test_packages.py).
  const explicit = await open("junctions", "junctions-a"), compact = await open("junctions-compact", "junctions-a");
  const renumbered = await (await openPackage(folderResolver(path.join(own, "sheet-renumbered")))).openRun("junctions-a");
  for (const run of [explicit, compact, renumbered]) for (const time of [0, 0.25]) await run.prepare(time);
  const sceneOf = (run, colouring = null) => {
    const scene = new ArmScene(run, { scale: 1, colours: TONES, colouring });
    scene.place(0.25);
    return scene;
  };
  const bands = (scene) => {
    const edges = scene.surfaces[0].edgesNow, out = [];
    for (let j = 0; j < edges.count; j += 1) out.push(Array.from(edges.bands.instanceMatrix.array.subarray(16 * j, 16 * j + 16), (value) => Math.round(value * 1e9) / 1e9).join(","));
    return out.sort();
  };
  const [one, two, three] = [explicit, compact, renumbered].map((run) => sceneOf(run));
  // Its four bands on the same four edges, the slab as deep, the outlines drawn; the seam's rod where the segment's is.
  assert.deepEqual([bands(two), bands(three), two.surfaces[0].slab, two.surfaces[0].depth, Boolean(two.surfaces[0].current.seams)], [bands(one), bands(one), true, 0.25, true]);
  const rod = [...one.forms.values()].find((form) => form.key.startsWith("cylinder:")), seams = two.surfaces[0].rodsNow;
  assert.deepEqual([seams.length, seams[0].count, seams[0].population.id, seams[0].finish], [1, 1, "joins", "recorded"]);
  // A population whose `seam_origin` states its seams an illustration has them drawn in the illustration's finish, as a
  // shape's origin chooses (the fixture's says `simulated`; planted here on the view's copy of its declaration).
  const joinsDeclared = compact.view.domains.find((domain) => domain.domain_id === "joins"), seamOrigin = joinsDeclared.seam_origin;
  joinsDeclared.seam_origin = { ...seamOrigin, kind: "illustrative" };
  const illustrated = sceneOf(compact);
  assert.equal(illustrated.surfaces[0].rodsNow[0].finish, "illustrated");
  illustrated.dispose();
  joinsDeclared.seam_origin = seamOrigin;
  assert.deepEqual(Array.from(seams[0].rods.instanceMatrix.array.subarray(0, 16)), Array.from(rod.mesh.instanceMatrix.array.subarray(0, 16)));
  // A press on a face picks its cell as a member, on a band its junction, on the seam its junction; renumbered, its own numbers.
  const id = (rest) => `spatial:junctions-a:${rest}`;
  assert.deepEqual([pickDown(two, 0.5, 1.5), pickDown(two, 2, 0.6), pickDown(two, 1.6, 1.6), pickDown(three, 0.5, 1.5), pickDown(three, 3.5, 3.5), pickDown(three, 2, 0.6)], [id("cells:0"), id("joins:0"), id("joins:4"), id("cells:10"), id("cells:20"), id("joins:0")]);
  for (const scene of [one, two, three]) scene.dispose();

  // Coloured by the cells' amounts (one track of one id in both), on one scale: each face's colour is its cell's, row f's.
  const amounts = await rangeOf(explicit, "cell-amount"), byAmount = scaleOf(explicit.tracks.get("cell-amount"), [amounts], { arms: [{ run: explicit, label: "a" }] });
  const faceColours = (scene) => Array.from(scene.surfaces[0].current.paints.faceRGB, (value) => Math.round(value * 1e7) / 1e7);
  const [amountOne, amountTwo] = [explicit, compact].map((run) => sceneOf(run, { trackId: "cell-amount", scale: byAmount }));
  assert.deepEqual(faceColours(amountTwo), faceColours(amountOne));
  assert.ok(amountTwo.surfaces[0].current.paints.faceBlank.every((blank) => blank === 0));
  for (const scene of [amountOne, amountTwo]) scene.dispose();
  // Coloured by the flow, on the explicit sheet's scale (its own track covers seven junctions, the compact form's five):
  // each band and the seam take their junction's colour, and each dart points the same way.
  const flows = await rangeOf(explicit, "junction-flow"), byFlow = scaleOf(explicit.tracks.get("junction-flow"), [flows], { arms: [{ run: explicit, label: "a" }] });
  const flowOne = sceneOf(explicit, { trackId: "junction-flow", scale: byFlow }), flowTwo = sceneOf(compact, { trackId: "joins-flow", scale: byFlow });
  const coloured = (scene) => {
    const edges = scene.surfaces[0].edgesNow, out = [];
    for (let j = 0; j < edges.count; j += 1) out.push([...edges.bands.instanceMatrix.array.subarray(16 * j, 16 * j + 16), ...edges.bands.instanceColor.array.subarray(3 * j, 3 * j + 3), ...edges.arrows.instanceMatrix.array.subarray(16 * j, 16 * j + 16)].map((value) => Math.round(value * 1e7) / 1e7).join(","));
    return out.sort();
  };
  assert.deepEqual(coloured(flowTwo), coloured(flowOne));
  const segment = [...flowOne.forms.values()].find((form) => form.key.startsWith("cylinder:")), dart = flowOne.forms.get("dart:ink"), seam = flowTwo.surfaces[0].rodsNow[0];
  near([...seam.rods.instanceColor.array.subarray(0, 3), ...seam.darts.instanceMatrix.array.subarray(0, 16)], [...segment.mesh.instanceColor.array.subarray(0, 3), ...dart.mesh.instanceMatrix.array.subarray(0, 16)], 1e-6);
  for (const scene of [flowOne, flowTwo]) scene.dispose();

  // Never drawn: a cell outside its life. No sound package has one within its surface's epoch (both validators refuse it),
  // so the reader is given a stand-in table in which cells:2 is born at 0.25 s: its face is folded to nothing before then,
  // drawn from then, and the life rule (livingAt) is asked of the table, row 2. Planted: the life of the cells taken to
  // change nowhere (the rule not asked): its face is drawn before its birth, and the reading fails.
  const real = compact.population.bind(compact);
  compact.population = (domainId, time, side, more) => {
    const found = real(domainId, time, side, more);
    return domainId === "cells" && found.status === "read" ? { ...found, born: Uint8Array.of(0, 0, 1, 0), birth_s: Float64Array.of(0, 0, 0.25, 0) } : found;
  };
  const lives = new ArmScene(compact, { scale: 1, colours: TONES }), folded = (time) => {
    lives.place(time);
    const mesh = lives.surfaces[0].current, start = mesh.faceOffsets[2] * 3, end = mesh.faceOffsets[3] * 3;
    return mesh.position.subarray(start, end).every((value) => value === 0);
  };
  assert.deepEqual([folded(0.125), folded(0.25), folded(0.5), folded(0.125)], [true, false, false, true]);
  lives.surfaces[0].current.lives.changes = false;
  assert.equal(folded(0.125), false, "planted: the cells' lives taken to change nowhere: cells:2 is drawn before its birth");
  lives.surfaces[0].current.lives.changes = true;
  assert.equal(folded(0.125), true);
  lives.dispose();
  compact.population = real;
  // A summary said as what it is (spatial_card.js, summaryWords), for each statistic and each kind of `where`, from
  // stand-in declarations over the compact sheet's junctions (the fixture populations gives a count in a box, a mean and
  // a distribution, held in the browser): a category by its word, a quantile by its q.
  const said = (summary, members = undefined) => SpatialCard.prototype.summaryWords.call(null, compact, { label: "A stand-in", summary, members });
  assert.deepEqual(
    [
      said({ population_id: "joins", statistic: "count", where: { kind: "category", track_id: "joins-state", value: 1 } }),
      said({ population_id: "joins", statistic: "sum", of_track_id: "joins-flow" }),
      said({ population_id: "joins", statistic: "least", of_track_id: "joins-flow" }),
      said({ population_id: "joins", statistic: "most", of_track_id: "joins-flow", where: { kind: "box", frame_id: "world", low: [0, 0, 0], high: [2, 4, 1] } }),
      said({ population_id: "joins", statistic: "quantile", q: 0.9, of_track_id: "joins-flow" }),
      said({ population_id: "joins", statistic: "distribution", of_track_id: "joins-flow" }, [{}, {}, {}]),
    ],
    [
      "the count of the junctions whose “Whether each junction is open” is “open”",
      "the sum of “The flow through each junction” over the junctions",
      "the least of “The flow through each junction” over the junctions",
      "the most of “The flow through each junction” over the junctions in a box from (0, 0, 0) to (2, 4, 1) nm in the frame “world”",
      "the 0.9 quantile of “The flow through each junction” over the junctions",
      "the distribution of “The flow through each junction” over the junctions, in 3 bins, each from its low edge up to and not including its high edge, in the order the run records them",
    ]
  );
  // The life rule is stated once (spatial_population.js, livingAt): the viewer's count is the rows it holds alive.
  const table = { count: 4, born: Uint8Array.of(0, 1, 0, 1), birth_s: Float64Array.of(0, 0.25, 0, 0.5), retired: Uint8Array.of(1, 0, 0, 1), death_s: Float64Array.of(0.25, 0, 0, 0.75) };
  for (const [time, side] of [[0, "at"], [0.25, "at"], [0.25, "before"], [0.5, "before"], [0.75, "at"], [0.75, "before"]]) assert.equal(aliveCount(table, time, side), [0, 1, 2, 3].filter((k) => livingAt(table, k, time, side)).length);
  assert.deepEqual([0, 1, 2, 3].map((k) => [livingAt(table, k, 0.25, "at"), livingAt(table, k, 0.25, "before")]), [[false, true], [true, false], [true, true], [false, false]]);

  // The page: the cells' and the junctions' panels, the list's lines and a member found by number (the renumbered sheet).
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "junctions-compact")), document: null, autoplay: false });
  await lens.ready;
  await rested(lens);
  lens.seek(0.25);
  await rested(lens);
  const facts = (rest) => Object.fromEntries(lens.describe(id(rest)).facts);
  assert.deepEqual([facts("cells:1")["Drawn as"], facts("cells:1")["The flow through each junction, at its junctions"]], ["a face of the surface of A sheet of cells: the face its population's table puts it at, its row", "Junction 0 (joins), with Cell 0: 0.5 amol/s, counted positive from Cell 0 to Cell 1 · Junction 2 (joins), with Cell 3: 0.5 amol/s, counted positive from Cell 1 to Cell 3 · simulated"]);
  assert.deepEqual([facts("joins:0")["Drawn as"], facts("joins:0")["Its first end"], facts("joins:0")["Its second end"], facts("joins:0")["The flow through each junction, counted positive"]], ["a band on the edge between Cell 0 and Cell 1, a form of the picture's own", "Cell 0", "Cell 1", "From Cell 0 to Cell 1"]);
  assert.deepEqual([facts("joins:4")["Drawn as"], facts("joins:4")["Its seam"], facts("bath-joins:0")["Drawn as"], facts("bath-joins:0")["Its first end"]], ["its seam: a rod from one place to the other, as a segment is drawn, its width the picture's own", "From (1, 1, 0.5) to (3, 3, 0.5) nm, as its junctions' table states it", "Not drawn: one of its ends is A bath, a declared part and no cell of the sheet, and it states no seam", "A bath"]);
  assert.deepEqual(lens.sections("")[0].entities.slice(0, 2).map((item) => item.label), ["A sheet of cells: 4 alive at 0.25 s (the viewer's count)", "The sheet's junctions: 5 (joins), 1 (bath-joins), 1 (node-joins) alive at 0.25 s (the viewer's count)"]);
  assert.deepEqual(lens.sections("junction 0")[0].entities.slice(0, 3).map((item) => item.id).sort(), [id("bath-joins:0"), id("joins:0"), id("node-joins:0")]);
  // The steps offer a member's state as an entity's: node-joins:0's flow, held, turns from 2 to -2 amol/s at 0.5 s.
  lens.selected = id("node-joins:0");
  const steps = lens.workbench.steps;
  assert.ok(steps.choices().some((item) => item.id === "node-joins-flow@node-joins:0" && item.label === "Changes of The flow through each junction · Junction 0 (node-joins)"), JSON.stringify(steps.choices().map((item) => item.id)));
  steps.set("node-joins-flow@node-joins:0");
  assert.deepEqual((await steps.changes()).map((item) => item.time), [0.5]);
  lens.dispose();
  const again = new SpatialLens(null, null, { resolver: folderResolver(path.join(own, "sheet-renumbered")), document: null, autoplay: false });
  await again.ready;
  await rested(again);
  assert.deepEqual([again.findMember(17, "cells"), again.findMember(2, "cells"), again.describe(id("cells:17")).label], [id("cells:17"), null, "Cell 17"]);
  again.dispose();
});

test("a sheet's totals on the card under its own name, and a bath and a node no shape draws: listed, chosen, and where their values come from", async () => {
  // By hand (make_replay_fixtures.py, junctions): sheet-0, the sheet as a whole (instance kind context), holds the total of
  // m0, 10 at every sample, and what does not close, 0; the bath is held at 4 (its origin prescribed); the node fills and
  // empties (simulated), 1 + 2t until 0.5 s: 1.75 at 0.375 s, linear between its samples.
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "junctions")), document: null });
  await lens.ready;
  await new Promise((resolve) => setTimeout(resolve, 60));
  await Promise.all(lens.arms.map((arm) => arm.run.prepare(0.375)));
  lens.player.seek(0.375);
  const run = lens.arms[0].run;
  // On the card: the sheet's own quantities under its name, each charted as any quantity of one number of one part is.
  // The table's lines are blocks one under another, never the rows of one grid nor a column that bends: such a table is laid
  // out whole, all its lines measured, for one value changed (1,285 lines on a run of 256 bodies). As far apart as they were.
  const ruleOf = (styles, selector) => [...styles.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter(([, names]) => names.trim() === selector).map(([, , rule]) => rule).join(";");
  const blocks = (styles) => !/display:(inline-)?(grid|flex)/.test(ruleOf(styles, ".sp-values"));
  assert.deepEqual([blocks(CARD_STYLES), blocks(CARD_STYLES.replace(".sp-values{display:flow-root;", ".sp-values{display:grid;gap:3px;"))], [true, false], "planted: the one grid of before, found");
  assert.deepEqual([".sp-values>*+*", ".sp-values>*+.sp-group"].map((selector) => ruleOf(CARD_STYLES, selector)), ["margin-top:3px", "margin-top:6px"]);
  const rows = lens.card.rows(), head = rows.findIndex((row) => row.group);
  assert.deepEqual([rows[head].group, rows[head + 1].track.id, rows[head + 2].track.id], ["A sheet of cells", "sheet-total", "sheet-residual"]);
  assert.ok(rows.slice(0, head).every((row) => !row.inGroup) && rows[head + 1].inGroup && rows[head + 2].inGroup);
  const words = (id) => valueWords(run, run.tracks.get(id), 0.375, "at").text;
  assert.deepEqual(["sheet-total", "sheet-residual", "bath-level", "node-content"].map(words), ["10 amol", "0 amol", "4 amol", "1.75 amol"]);
  assert.ok(["sheet-total", "sheet-residual"].every((id) => charts(run.tracks.get(id))));
  // In the list of parts, each to be chosen: the sheet as a whole, which a press on the picture never reaches (a press
  // there picks a cell or a junction), the bath, the node and the junctions to them.
  const parts = lens.sections()[0].entities.map((panel) => panel.id);
  assert.ok(["sheet-0", "bath-0", "node-0", "j-bath", "j-node"].every((id) => parts.includes(`spatial:junctions-a:${id}`) && lens.has(`spatial:junctions-a:${id}`)), JSON.stringify(parts));
  assert.equal(Object.fromEntries(lens.describe("spatial:junctions-a:sheet-0").facts)["The total of m0"], "10 amol · simulated");
  // The bath's panel and the node's: what each is, in the run's own words, and where each of its quantities comes from.
  const bath = lens.describe("spatial:junctions-a:bath-0"), node = lens.describe("spatial:junctions-a:node-0");
  const of = (panel) => Object.fromEntries(panel.facts);
  assert.deepEqual(["Kind", "Drawn as", "The bath's level", "Where its values come from"].map((key) => of(bath)[key]), ["example.bath", "Not drawn: the run gives it no shape", "4 amol · prescribed", "The level of m0 the bath is held at: prescribed, the run's setup holds it at this value."]);
  assert.deepEqual(["Kind", "Drawn as", "The node's content", "Where its values come from"].map((key) => of(node)[key]), ["example.node", "Not drawn: the run gives it no shape", "1.75 amol · simulated", "The amount of m0 in the node, which fills and empties: simulated, the model worked it out."]);
  assert.ok([[bath, "Junction from bath-0 to cell-0, with Cell 0"], [node, "Junction from cell-3 to node-0, with Cell 3"]].every(([panel, label]) => panel.opens.find((group) => group.title === "Its junctions").items.some((item) => item.label === label)));
  // A part drawn says nothing more of where its values come from than its origin's word.
  assert.ok(!("Where its values come from" in of(lens.describe("spatial:junctions-a:cell-0"))));
  lens.dispose();
});

test("the colours of colour by value are told apart for every kind of sight, in both themes", () => {
  // As tests/palette.test.mjs holds the page's own: the tones of a category from one another, from both page surfaces;
  // and the two greys of no value from every colour of every scale (the page's ramp, the diverging tones, the categories)
  // and from the page, for normal sight and under each kind of colour-vision deficiency.
  const css = readFileSync(path.join(ROOT, "src", "page.css"), "utf8");
  const tokens = (theme) => Object.fromEntries([...(theme === "light" ? /:root\s*\{([^}]*)\}/.exec(css)[1] : /:root\[data-theme="dark"\]\s*\{([^}]*)\}/.exec(css)[1]).matchAll(/--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})/g)].map(([, name, value]) => [name, value.toLowerCase()]));
  for (const theme of ["light", "dark"]) {
    const t = tokens(theme), dark = theme === "dark", tones = CATEGORY[theme], surfaces = [t.bg, t["bg-raised"]];
    const ramp = [0, 1, 2, 3, 4].map((k) => t[`seq-${k}`]);
    assert.deepEqual(sequenceStops({ seq0: ramp[0], seq1: ramp[1], seq2: ramp[2], seq3: ramp[3], seq4: ramp[4] }, dark), ramp);
    for (let a = 0; a < tones.length; a += 1) {
      for (let b = a + 1; b < tones.length; b += 1) assert.ok(distance(tones[a], tones[b]) >= TH.pairNormal && leastDeficient(tones[a], tones[b]) >= TH.pairDeficient, `${theme}: ${tones[a]} / ${tones[b]}`);
      for (const under of surfaces) assert.ok(distance(tones[a], under) >= TH.surfaceNormal && leastDeficient(tones[a], under) >= TH.surfaceDeficient, `${theme}: ${tones[a]} on ${under}`);
    }
    for (const grey of BLANK[theme]) {
      for (const stop of [...ramp, ...divergingStops(dark), ...tones]) assert.ok(distance(grey, stop) >= TH.unknownNormal && leastDeficient(grey, stop) >= TH.unknownDeficient, `${theme}: no value's ${grey} from ${stop}: ${KINDS.map((kind) => distance(grey, stop, kind).toFixed(1)).join(", ")}`);
      for (const under of surfaces) assert.ok(distance(grey, under) >= TH.surfaceNormal && leastDeficient(grey, under) >= TH.surfaceDeficient, `${theme}: no value's ${grey} on ${under}`);
    }
  }
});

test("the playhead has a side, steps along saved samples through an event's left limit, and compares times exactly", async () => {
  const pkg = await openPackage(folderResolver(path.join(packages, "driven-shaft")));
  const run = await pkg.openRun("drag-1"), other = await pkg.openRun("drag-2");
  // The mechanics stream has a sample every 1/64 s, and at 2 s two: the earlier segment's last (the left limit) and the later one's first.
  const walk = async (from, direction, steps) => {
    const seen = [];
    for (let place = from, k = 0; k < steps; k += 1) {
      place = await neighbourSample(run, "mechanics", place.time, direction, place.side);
      seen.push([place.time, place.side]);
    }
    return seen;
  };
  assert.deepEqual(await walk({ time: 2 - 2 / 64, side: "at" }, 1, 4), [[2 - 1 / 64, "at"], [2, "before"], [2, "at"], [2 + 1 / 64, "at"]]);
  assert.deepEqual(await walk({ time: 2 + 1 / 64, side: "at" }, -1, 3), [[2, "at"], [2, "before"], [2 - 1 / 64, "at"]]);
  assert.equal(await neighbourSample(run, "mechanics", 3.5, 1), null);
  assert.equal(await neighbourSample(run, "mechanics", 0, -1), null);
  assert.deepEqual(await neighbourSample(run, "control", 0.5, 1), { time: 2, side: "at" }); // the torque's own samples: its changes

  // What the page's timeline reads of two arms: the time both cover, and each event once.
  const line = timelineRun([run, other]);
  assert.deepEqual([line.start, line.end, line.validity, line.intervals], [0, 3.5, null, []]);
  assert.deepEqual(line.events.map((event) => [event.time, event.label, event.exact]), [[2, "The torque is reversed", true], [3, "The torque is taken away", true]]);
  assert.deepEqual([0, 2, 2.5, 3.5].map((time) => line.eventsBy(time)), [0, 1, 1, 2]);
  // A run that stopped half way: the stretch with no state is marked as not valid, and its edge still has state.
  const stopped = timelineRun([await (await openPackage(folderResolver(path.join(packages, "gaps")))).openRun("stopped")]);
  assert.deepEqual([stopped.start, stopped.end], [0, 1]);
  assert.deepEqual([0.25, 0.5, 0.75].map((time) => stopped.isValid(stopped.indexAt(time))), [true, true, false]);
  // The same run as the second arm, beside a whole one: the stretch where it has no state is hatched all the same (a
  // control's changed case stands second), and a partial arm is never shown whole.
  const gapsPackage = await openPackage(folderResolver(path.join(packages, "gaps")));
  const beside = timelineRun([await gapsPackage.openRun("masked"), await gapsPackage.openRun("stopped")]);
  assert.deepEqual([beside.start, beside.end, [0.25, 0.5, 0.75].map((time) => beside.isValid(beside.indexAt(time)))], [0, 1, [true, true, false]]);
  // A run that failed at its start, with no valid interval: its whole time, 0 s to 1 s, is without state.
  const none = timelineRun([await (await openPackage(folderResolver(path.join(packages, "gaps")))).openRun("no-state")]);
  assert.deepEqual([none.start, none.end, none.validity, [0, 0.5, 1].map((time) => none.isValid(none.indexAt(time)))], [0, 1, [false, false], [false, false, false]]);

  // An event known only within an interval is no stop and no point of time: it is given as the stretch it lies in.
  const unsure = timelineRun([await (await openPackage(folderResolver(path.join(packages, "interval")))).openRun("interval-a")]);
  assert.deepEqual([unsure.events, unsure.intervals.map((span) => [span.earliest, span.latest])], [[], [[0.25, 0.375]]]);
  assert.ok(unsure.intervals[0].label);

  const player = new SpatialPlayer();
  player.load(line);
  let moved = 0;
  player.addEventListener("time", () => (moved += 1));
  player.seek(2);
  player.seek(2, "before"); // a change of side alone is a move: the state shown is another
  player.seek(2, "before");
  assert.deepEqual([moved, player.time, player.side], [2, 2, "before"]);
  assert.deepEqual([player.toEvent(1), player.time, player.side], [true, 3, "at"], "the next event after 2 s is the one at 3 s, with no slack");
  assert.deepEqual([player.toEvent(-1, { before: true }), player.time, player.side], [true, 3, "before"]);
  assert.deepEqual([player.toEvent(-1), player.time, player.side], [true, 2, "at"]);
  player.play();
  assert.equal(player.side, "at", "playing is always after every event at the time");
  player.neighbour = (time, direction, side) => neighbourSample(run, "mechanics", time, direction, side);
  await player.step(-1);
  assert.deepEqual([player.playing, player.time, player.side], [false, 2, "before"]);

  // Played for real: the lens measures the stretch of each frame it draws. It is given its clock as the page's stage gives
  // it, each drawn frame's length in milliseconds (`update`), and nothing here calls its rule (`sharpen`). Its judgement
  // (VIEWER_AND_PACKAGER.md, section 19.13) is the turns at the run's recorded rate over the frame's stretch in a frame of
  // the page's nominal length (SHARP.frame, 1/60 s) at the play's speed, whatever the drawn frame's own length: at true
  // speed drag-1's shaft turns 64 rad/s, 64 / 2 pi / 60 = 0.1698 of a turn a nominal frame (past an eighth: swept,
  // sharpness 0), drag-2's 32 rad/s, 0.0849 (between a sixteenth and an eighth: 1 - s^2 (3 - 2 s), s = 16 x 0.0849 - 1);
  // and what is drawn moves toward it over the visitor's time, from 1 at the pause, by 1 - exp(-dt / SHARP.fade) of the
  // way at a frame of dt seconds. From 0.5 s: a frame of 1/64 s covers 0.5 to 0.515625 s, then one of 1/128 s to 0.5234375.
  const stage = { ...standInStage({ reducedMotion: false }), scene: new T.Scene() };
  const played = new SpatialLens(stage, { add: (spec) => ({ ...spec }), clear() {} }, { resolver: folderResolver(path.join(packages, "driven-shaft")), document: null, autoplay: false });
  await played.ready;
  for (let k = 0; k < 200 && !played.built; k += 1) await new Promise((resolve) => setTimeout(resolve, 20));
  await Promise.all(played.arms.map((arm) => arm.run.prepare(0.5)));
  played.activate();
  played.seek(0.5);
  played.player.play();
  const sharpAt = (turns) => {
    const s = Math.min(1, Math.max(0, 16 * turns - 1));
    return 1 - s * s * (3 - 2 * s);
  };
  const judged = [64, 32].map((rate) => sharpAt((rate / (2 * Math.PI)) * SHARP.frame));
  let shown = [1, 1];
  for (const [ms, from, to] of [[15.625, 0.5, 0.515625], [7.8125, 0.515625, 0.5234375]]) {
    await Promise.all(played.arms.map((arm) => arm.run.prepare(to)));
    played.update(ms, 0, ms);
    assert.deepEqual([played.waiting, played.player.playing, played.player.time, played.stretch.from, played.stretch.to], [false, true, to, from, to]);
    shown = shown.map((was, n) => was + (judged[n] - was) * (1 - Math.exp(-(ms / 1000) / SHARP.fade)));
    near(played.arms.map((arm) => arm.scene.sharp.get("shaft-frame")), shown, 1e-9);
  }
  // Steady whatever the frames' lengths (at 0.01 the threads blinked while a cloud lengthened some frames): frames of
  // 1/64 s and 1/16 s in turn, 32 of them, take drag-2's shaft (0.0796 and 0.318 of a turn a drawn frame, either side of
  // the line at a half) across no line and back: at most one crossing of a half by each shaft (drag-1's fade into its
  // swept form) and no frame's change more than the fade allows in its time (1 - exp(-dt / SHARP.fade)). Planted: the
  // judgement put back on each drawn frame's own length (the rule before 13 December 2026), found by the count of crossings.
  const crossings = async () => {
    const last = played.arms.map((arm) => arm.scene.sharp.get("shaft-frame")), count = [0, 0];
    let over = 0;
    for (let k = 0; k < 32; k += 1) {
      const ms = k % 2 ? 62.5 : 15.625, to = played.player.time + ms / 1000, fade = 1 - Math.exp(-(ms / 1000) / SHARP.fade);
      await Promise.all(played.arms.map((arm) => arm.run.prepare(to)));
      played.update(ms, 0, ms);
      played.arms.forEach((arm, n) => {
        const now = arm.scene.sharp.get("shaft-frame");
        if ((now >= 0.5) !== (last[n] >= 0.5)) count[n] += 1;
        if (Math.abs(now - last[n]) > fade + 1e-9) over += 1;
        last[n] = now;
      });
    }
    return { count, over, time: played.player.time };
  };
  const steady = await crossings();
  assert.ok(steady.count.every((n) => n <= 1) && steady.over === 0 && steady.time < 2, JSON.stringify(steady));
  played.realSharpOf = played.sharpOf;
  played.sharpOf = function (arm, id) {
    const reading = arm.reading, attachment = arm.run.frames.get(id)?.frame.phase_attachment, kept = (arm.phases ??= new Map());
    if (!reading?.moving || !attachment) return 1;
    return sharpness(this.sweptTurns(arm.run, attachment.track_id, reading.from, reading.to, kept.get(id) ?? kept.set(id, { time: NaN, value: NaN, segment: null }).get(id)), 1);
  };
  played.seek(0.5);
  played.player.play();
  const blinking = await crossings();
  assert.ok(blinking.count[1] >= 20 && blinking.over > 0, `planted: the judgement on each drawn frame's own length, found: ${JSON.stringify(blinking)}`);
  played.sharpOf = played.realSharpOf;
  played.dispose();
});

test("two runs lined up at an event: each read at its own time, the offset said, nothing stretched, no state where a run has none", async () => {
  // The test's own package, by hand: the value is 8 max(0, t - s), s the switch, 0.25 s in "early", 0.5 s in "late".
  const lens = new SpatialLens(null, null, { resolver: folderResolver(path.join(own, "lined-up")), document: null });
  await lens.ready;
  // Until the arms are built (their scenes made after the first reads), not a fixed wait: under a slow reader (each read
  // held back 40 ms) 60 ms passed before them, and the lineups were none (turned on 11 December 2026).
  await rested(lens);
  const [early, late] = lens.arms;
  const at = async (time, side = "at") => {
    lens.player.seek(time, side);
    await Promise.all(lens.arms.map((arm) => arm.run.prepare(lens.timeOf(arm), { side })));
    return lens.arms.map((arm) => arm.run.sample("body-value", lens.timeOf(arm), side).value ?? null);
  };
  // At equal time, the default, both are read at the playhead's own time: at 0.625 s, 8 x 0.375 = 3 and 8 x 0.125 = 1.
  assert.deepEqual(await at(0.625), [3, 1]);
  assert.ok(lens.chrome().legend.note.text.includes("The runs are side by side at equal time from each run's start."));
  // Offered: the one exact event of a kind both have.
  assert.deepEqual(lens.lineups().map((item) => [item.id, item.events.map((event) => event.time)]), [["example.switched#1", [0.25, 0.5]]]);
  lens.setLineup("example.switched#1");
  // Lined up at the switch: "early" keeps the playhead's clock, "late" is read 0.5 - 0.25 = 0.25 s later. At the playhead's
  // 0.625 s, early at 0.625 s and late at 0.875 s: each 0.375 s after its switch, both 3. The playhead's stretch is from
  // the earlier start, late's 0 at 0 - 0.25 = -0.25 s, to the later end, early's 1 s; the switch is one stop, at 0.25 s.
  assert.deepEqual([lens.player.start, lens.player.end, lens.player.time, lens.player.run.events.map((event) => event.time)], [-0.25, 1, 0.625, [0.25]]);
  assert.deepEqual([await at(0.625), lens.arms.map((arm) => lens.timeOf(arm))], [[3, 3], [0.625, 0.875]]);
  // At the stop each run is read at its own switch exactly, and just before it, both are nought.
  assert.deepEqual([await at(0.25), lens.arms.map((arm) => lens.timeOf(arm))], [[0, 0], [0.25, 0.5]]);
  assert.deepEqual(await at(0.25, "before"), [0, 0]);
  // Nothing stretched: an eighth of a second of the playhead is an eighth of each run (0.375 - 0.25 = 0.625 - 0.5).
  await at(0.375);
  assert.deepEqual(lens.arms.map((arm) => lens.timeOf(arm)), [0.375, 0.625]);
  // Going to a time of one run's own (the card's way to the end of its stretch) sends the playhead where that run is read
  // at it exactly: late's end, 1 s, is the playhead's (1 - 0.5) + 0.25 = 0.75 s.
  lens.seekRun(late, 1);
  assert.deepEqual([lens.player.time, lens.timeOf(late), lens.timeOf(early)], [0.75, 1, 0.75]);
  // A run with no state at its own time shows none: at 0.875 s late would be at 1.125 s, past its end; at -0.125 s,
  // early would be before its start. The other run is read as ever: 8 x 0.625 = 5, and late's sample at 0.125 s, 0.
  assert.deepEqual(await at(0.875), [5, null]);
  assert.equal(late.run.sample("body-value", 1.125).reason, "Nothing was recorded at this time.");
  assert.deepEqual(await at(-0.125), [null, 0]);
  // The inspector gives each part its own run's time.
  await at(0.625);
  assert.deepEqual(lens.describe("spatial:late:body-0").facts.slice(0, 2), [["Run", "Switched at 0.5 s"], ["Run time", "0.875 s"]]);
  // The card's words, each run's offset in seconds and its basis; and the legend's, short: the later run's offset.
  assert.equal(lineupWords(lens.lining, lens.arms), "Lined up at “The switch”: Switched at 0.25 s is read at the playhead's own time (offset 0 s), Switched at 0.5 s 0.25 s later (offset +0.25 s), so that each run's “The switch” falls at one time of the playhead (Switched at 0.25 s's at 0.25 s, Switched at 0.5 s's at 0.5 s of its own run). Nothing is stretched: a second of the playhead is a second of each run, and a run with no state at its own time shows none.");
  const words = "Lined up at “The switch”: Switched at 0.5 s is read 0.25 s later (offset +0.25 s). Nothing is stretched.";
  assert.ok(lens.chrome().legend.note.text.includes(words), lens.chrome().legend.note.text.join(" | "));
  // Coloured by the value, the legend still says it.
  await lens.setColour("body-value");
  assert.ok(lens.chrome().legend.note.text.includes(words));
  await lens.setColour(null);
  // Back to equal time: the playhead's stretch is the runs' own again.
  lens.setLineup(null);
  assert.deepEqual([lens.player.start, lens.player.end, lens.lining.choice], [0, 1, null]);
  assert.deepEqual(await at(0.625), [3, 1]);
  lens.dispose();
  // The fixture tool's two runs of the driven shaft have their two torque events at one time each, 2 s and 3 s: both
  // are offered, each by its order among the events of its kind, and each lines the runs up at offset 0.
  const shaft = new SpatialLens(null, null, { resolver: folderResolver(path.join(packages, "driven-shaft")), document: null });
  await shaft.ready;
  await rested(shaft);
  assert.deepEqual(shaft.lineups().map((item) => [item.id, item.n, item.of, item.events.map((event) => event.time)]), [["example.torque_set#1", 0, 2, [2, 2]], ["example.torque_set#2", 1, 2, [3, 3]]]);
  shaft.setLineup("example.torque_set#2");
  assert.deepEqual(shaft.lining.offsets, [0, 0]);
  shaft.dispose();
  // One run alone has nothing to be lined up with; the pairs of runs offer only kinds both have (timelineRun with a shift is held below).
  const single = await openPackage(folderResolver(path.join(packages, "lives")));
  assert.deepEqual(lineupsOf([await single.openRun("lives-a")]), []);
  // Times are compared exactly: lined up at events at 0.1 s and 0.7 s, the second run's 0.3 s is the playhead's
  // (0.3 - 0.7) + 0.1 = -0.29999999999999993, from which (-0.29999999999999993 - 0.1) + 0.7 is 0.30000000000000004, not
  // 0.3. A time the playhead stops at for a run (its events, any of its own times sent to) is kept: there the run is read
  // at its own 0.3 exactly. Where a time comes back whole by itself (0.9 s), nothing need be kept.
  const odd = new Lineup({ id: "y", events: [{ time: 0.1 }, { time: 0.7 }] }, 2);
  assert.equal(odd.timeOf(1, (0.3 - 0.7) + 0.1), 0.30000000000000004);
  for (const time of [0.3, 0.2, 0.15, 0.9, 0.7]) assert.equal(odd.timeOf(1, odd.stop(1, time)), time, `${time} s`);
  assert.deepEqual([odd.pins[1].size, odd.timeOf(0, 0.3), odd.stop(0, 0.3)], [3, 0.3, 0.3]);
  // The timeline of two runs shifted: each run's events at its own time less its offset, its stretch likewise.
  const lining = new Lineup({ id: "x", events: [{ time: 2 }, { time: 3 }] }, 2);
  const drags = await openPackage(folderResolver(path.join(packages, "driven-shaft")));
  const line = timelineRun([await drags.openRun("drag-1"), await drags.openRun("drag-2")], { at: lining.at });
  assert.deepEqual([line.start, line.end, line.events.map((event) => [event.time, event.label])], [-1, 3.5, [[1, "The torque is reversed"], [2, "The torque is reversed"], [2, "The torque is taken away"], [3, "The torque is taken away"]]]);
});

test("measuring on recorded geometry: the distance between two recorded places at the playhead, or why there is none", async () => {
  const opened = async (folder) => {
    const lens = new SpatialLens(null, null, { resolver: folderResolver(folder), document: null });
    await lens.ready;
    await new Promise((resolve) => setTimeout(resolve, 60));
    return lens;
  };
  const at = async (lens, time) => {
    lens.player.seek(time);
    await Promise.all(lens.arms.map((arm) => arm.run.prepare(lens.timeOf(arm))));
  };
  const measure = (lens, from, to) => {
    lens.setSelection(from);
    lens.setMeasure(lens.selected);
    lens.setSelection(to);
    return lens.measurement();
  };
  // The lives fixture, by hand: at 1 s entity-0 is at (8, 0, 0) and entity-4 at (4, 30 + 4, 0), each a recorded position
  // (simulated) in the world: sqrt(4^2 + 34^2) = sqrt(1172) = 34.234 nm. At 0.5 s entity-1 is at (4, 10, 0) and entity-0
  // at (4, 0, 0): 10 nm. Their marks are illustrations; their places are not.
  const lives = await opened(path.join(packages, "lives"));
  await at(lives, 1);
  let found = measure(lives, "spatial:lives-a:entity-0", "spatial:lives-a:entity-4");
  near([found.distance], [Math.sqrt(1172)], 1e-9);
  assert.equal(found.text, "34.234 nm between An entity present throughout and The first entity it divides into at 1 s: the distance between their recorded places (An entity present throughout: its recorded position, “Positions”; The first entity it divides into: its recorded position, “Positions”).");
  await at(lives, 0.5);
  lives.setSelection("spatial:lives-a:entity-1");
  assert.equal(lives.measurement().distance, 10);
  // At 0.75 s the one retired then is not alive: nothing is measured, and no number is given.
  await at(lives, 0.75);
  lives.setSelection("spatial:lives-a:entity-2");
  assert.deepEqual(lives.measurement(), { text: "Nothing can be measured between An entity present throughout and An entity retired early, which needs a recorded place of each: An entity retired early: An entity retired early is not alive at this time." });
  // Stopped, and from a part to itself, there is nothing to say.
  lives.setSelection("spatial:lives-a:entity-0");
  assert.equal(lives.measurement(), null);
  lives.setMeasure(null);
  assert.equal(lives.measurement(), null);
  lives.dispose();
  // The curve at 1/4 s: p0 at (0, 0, 0) and p4 at (8, 16 x 0.25 x 4, 0) = (8, 16, 0): sqrt(64 + 256) = 17.889 nm. The
  // curve as a whole has its points' places, not one of its own.
  const curve = await opened(path.join(packages, "curve"));
  await at(curve, 0.25);
  near([measure(curve, "spatial-point:curve-a:curve-0-centerline:p0", "spatial-point:curve-a:curve-0-centerline:p4").distance], [Math.sqrt(320)], 1e-9);
  assert.match(measure(curve, "spatial:curve-a:curve-0", "spatial-point:curve-a:curve-0-centerline:p4").text, /^Nothing can be measured between A curve and Point p4 of A curve, which needs a recorded place of each: A curve: the run records the points of A curve, not one place for it: choose one of its points\.$/);
  curve.dispose();
  // A body placed by a recorded pose has the origin of its frame as its place: at 1/64 s, (100, 0, 0). A part fixed on it
  // in a frame drawn for context has no recorded place: nothing is measured, and the run's own words say why.
  const body = await opened(path.join(packages, "body-with-part"));
  await at(body, 1 / 64);
  assert.deepEqual(body.inspector.find("spatial:body-a:body-0").place(1 / 64, "at"), { at: [100, 0, 0], what: "the origin of its recorded frame, “body-frame”" });
  assert.equal(measure(body, "spatial:body-a:body-0", "spatial:body-a:part-0").text, "Nothing can be measured between Body and A part fixed on the body, which needs a recorded place of each: A part fixed on the body: the place of A part fixed on the body is an illustration: its frame “part-0-frame” is drawn for context (The parts' places on the body and their shapes are drawn for context; the turn of the second part is recorded).");
  body.dispose();
  // Two runs are two worlds: nothing is measured from one to the other.
  const shaft = await opened(path.join(packages, "driven-shaft"));
  assert.equal(measure(shaft, "spatial:drag-1:shaft-0", "spatial:drag-2:shaft-0").text, "Nothing can be measured between Shaft and Shaft: they are in two runs, each in a world of its own.");
  shaft.dispose();
  // The page's scale bar (src/ui/dom.js, barLength), by one rule at every zoom: the longest of 1, 2 or 5 times a power of
  // ten micrometres no longer than its room, written in the largest of cm, mm, µm and nm in which it is at least 1, and
  // below a nanometre in nanometres with its decimals. Close on a sheet in nanometres its room is 0.3 nm: the bar is
  // 0.2 nm (it read "0 nm"); with room for 0.7 nm it is 0.5 nm (it read "1 nm" beside a bar half that long). From a
  // nanometre up it reads as it did.
  for (const [most, microns, words] of [[3e-4, 2e-4, "0.2 nm"], [7e-4, 5e-4, "0.5 nm"], [1.2e-3, 1e-3, "1 nm"], [0.15, 0.1, "100 nm"], [7, 5, "5 µm"], [2500, 2000, "2 mm"], [6e4, 5e4, "5 cm"]]) assert.deepEqual(barLength(most), { microns, words }, String(most));
});

test("the local server gives a page its packages and their files, and nothing through a link or outside a package", async () => {
  symlinkSync(path.join(packages, "gaps", "experiment_package.json"), path.join(packages, "many-turns", "linked.json"));
  assert.deepEqual((await listPackages(packages)).map((item) => [item.id, item.level, item.example]), PACKED.map((id) => [id, "play", "Invented numbers · no run of Cells' engine"]));
  const server = createServer({ packages, log: () => {} });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    assert.ok((await (await fetch(`${base}/`)).text()).includes('<meta name="cells-packages" content="/packages/">'), "the page is told where its server keeps packages");
    const listed = await (await fetch(`${base}/packages/index.json`)).json();
    assert.deepEqual(listed.packages.map((item) => item.id), PACKED);
    const data = await fetch(`${base}/packages/many-turns/runs/turns-a/data/segment-0000-0000.bin`);
    assert.deepEqual([data.status, data.headers.get("content-type"), Number(data.headers.get("content-length"))], [200, "application/octet-stream", 1201 * 16]);
    for (const bad of ["many-turns/linked.json", "many-turns/..%2Fgaps/experiment_package.json", "nothing/experiment_package.json", "many-turns/runs"]) assert.equal((await fetch(`${base}/packages/${bad}`)).status, 404, bad);
    // The same package read over HTTP as from its folder: the same state at the same time.
    const DT = 1 / 1024, time = 300.5 * DT;
    const served = await (await openPackage(httpResolver(`${base}/packages/many-turns`))).openRun("turns-a"), local = await open("many-turns", "turns-a");
    await Promise.all([served.prepare(time), local.prepare(time)]);
    assert.deepEqual(served.sample("shaft-phase", time), local.sample("shaft-phase", time));
    assert.deepEqual(served.frame("shaft-frame", time), local.frame("shaft-frame", time));
    near([served.sample("shaft-phase", time).value], [300.5 * (Math.PI / 2)], 1e-12); // half way between samples 300 and 301
  } finally {
    server.close();
  }
  // As on a fresh checkout, with no runs folder (out/runs is never committed): the page is told of the packages all the
  // same, and its scene carries no runs of the first path; tools/check_spatial.mjs holds what the page then offers. (The
  // page is built once more here: under half a second.)
  const fresh = createServer({ packages, runs: path.join(scratch, "no-runs"), log: () => {} });
  await new Promise((resolve) => fresh.listen(0, "127.0.0.1", resolve));
  const freshBase = `http://127.0.0.1:${fresh.address().port}`;
  try {
    const page = await (await fetch(`${freshBase}/`)).text();
    assert.ok(page.includes('<meta name="cells-packages" content="/packages/">'), "without runs, the page is told where its server keeps packages");
    const scene = JSON.parse(/<cells-viewer[^>]*>[\s\S]*?<script type="application\/json">([\s\S]*?)<\/script>/.exec(page)[1]);
    assert.equal(scene.replays, undefined, "without runs, the scene carries none");
    assert.deepEqual((await (await fetch(`${freshBase}/packages/index.json`)).json()).packages.map((item) => item.id), PACKED);
  } finally {
    fresh.close();
  }
});

test("a folder the visitor chose is read as the same package, from the folder that holds its manifest", async () => {
  // What a folder input lists: every file under the chosen folder, each with its path from that folder's own name. Here
  // the visitor chose the folder above the package, so other things lie beside it.
  const listed = (folder, under = "") => readdirSync(path.join(folder, under), { withFileTypes: true }).flatMap((item) => (item.isDirectory() ? listed(folder, path.join(under, item.name)) : [path.join(under, item.name)]));
  const chosen = (folder, prefix) => listed(folder).map((file) => Object.defineProperty(new File([readFileSync(path.join(folder, file))], path.basename(file)), "webkitRelativePath", { value: `${prefix}/${file.split(path.sep).join("/")}` }));
  const files = filesOfFolder([...chosen(path.join(packages, "driven-shaft"), "chosen/driven-shaft"), new File(["not a package"], "notes.txt")], MANIFEST_FILE);
  assert.ok(files.has(MANIFEST_FILE) && files.has("runs/drag-1/view.json") && !files.has("notes.txt"));
  const picked = await (await openPackage(filesResolver(files))).openRun("drag-2"), local = await open("driven-shaft", "drag-2");
  for (const [time, side] of [[1, "at"], [2, "before"], [2, "at"]]) {
    await Promise.all([picked.prepare(time, { side }), local.prepare(time, { side })]);
    for (const id of picked.tracks.keys()) assert.deepEqual(picked.sample(id, time, side), local.sample(id, time, side), `${id} at ${time} (${side})`);
  }
  // Just before the reversal the speed's left-limit sample is masked (the run saves the speed of the step that starts at
  // 2 s, not of the one that ends there), and the torque, held, is still 64; inside the last step the speed is 64 over
  // drag 2, held.
  assert.deepEqual([picked.sample("shaft-speed", 2, "before").status, picked.sample("shaft-torque", 2, "before").value], ["unavailable", 64]);
  await picked.prepare(2 - 1 / 128);
  assert.deepEqual([picked.sample("shaft-speed", 2 - 1 / 128).status, picked.sample("shaft-speed", 2 - 1 / 128).value], ["held", 32]);
  // A folder with no manifest is no package, and a path that leaves the folder is not read.
  assert.equal(filesOfFolder([new File(["x"], "notes.txt")], MANIFEST_FILE).size, 0);
  await assert.rejects(filesResolver(files).read("../notes.txt"), { code: "path.form" });
  await assert.rejects(filesResolver(files).read("runs/drag-1/nothing.json"), { code: "path.missing" });
});

test("a package marked private is played on its own server's page and refused on any other", async () => {
  // The view with no stage: it reads the package and makes its scene, and draws nothing.
  const kept = path.join(scratch, "kept");
  cpSync(path.join(packages, "many-turns"), kept, { recursive: true });
  const manifest = JSON.parse(readFileSync(path.join(kept, MANIFEST_FILE), "utf8"));
  writeFileSync(path.join(kept, MANIFEST_FILE), JSON.stringify({ ...manifest, visibility: "private" }));
  const opened = async (folder, local) => {
    const lens = new SpatialLens(null, null, { resolver: folderResolver(folder), local, document: null });
    await lens.ready;
    await new Promise((resolve) => setTimeout(resolve, 60)); // the first state is read after the package is
    return lens;
  };
  const refused = await opened(kept, false);
  assert.match(refused.failed.words, /^This package is marked private: only a package marked public is staged, and a private one is played through the local server only\.$/);
  assert.equal(refused.arms.length, 0, "nothing of it is read on");
  assert.match(refused.chrome().status, /marked private/);
  // A package of an earlier revision of the contract (its formats @2: revision 1.6 or 1.7) is said to be one, on any page,
  // and not only that it cannot be read: this viewer no longer reads it, and nothing of it is read on.
  const earlier = path.join(scratch, "earlier");
  cpSync(path.join(packages, "many-turns"), earlier, { recursive: true });
  writeFileSync(path.join(earlier, MANIFEST_FILE), JSON.stringify({ ...manifest, format: "cells.experiment_package@2", schema_version: "2.0.0" }));
  const older = await opened(earlier, true);
  assert.equal(older.failed.words, "This is a package of an earlier revision of the spatial replay (cells.experiment_package@2, of revision 1.6 or 1.7), which this viewer no longer reads.");
  assert.deepEqual([older.arms.length, older.failed.problems.map((problem) => problem.code)], [0, ["manifest.format"]]);
  assert.match(older.chrome().status, /earlier revision of the spatial replay/);
  older.dispose();
  // The opening (revision 2.0, step 2: src/spatial/comparisons.js, from the manifest alone). The comparisons fixture opens
  // on its first comparison, a control: the control, setting-held, beside the first repeat of the other case, as-set;
  // and the card says so, in the package's words.
  const compared = path.join(scratch, "compared");
  assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "comparisons"), compared).status, 0);
  const control = await opened(compared, false);
  assert.deepEqual([control.failed, control.arms.map((arm) => arm.run.id)], [null, ["setting-held", "as-set-0"]]);
  assert.deepEqual(control.openingWords(), ["Opened on the package's first comparison, “The setting held, and the setting changed” (a control): “The setting never changed”, and “As set up, first repeat”."]);
  control.dispose();
  // An arm that is a refused pick alone shows no run, and is said to be one, never drawn as an empty run: a sweep whose
  // first case is the refused pick opens on the other arm alone.
  const pickFirst = path.join(scratch, "compared-pick-first");
  cpSync(compared, pickFirst, { recursive: true });
  const listed = JSON.parse(readFileSync(path.join(pickFirst, MANIFEST_FILE), "utf8"));
  listed.comparisons.unshift({ ...listed.comparisons[1], comparison_id: "from-the-pick", cases: ["drag-quadrupled", "as-set", "drag-doubled"] });
  writeFileSync(path.join(pickFirst, MANIFEST_FILE), JSON.stringify(listed));
  const oneArm = await opened(pickFirst, false);
  assert.deepEqual([oneArm.failed, oneArm.arms.map((arm) => arm.run.id), oneArm.pkg.opening.arms.map((arm) => [arm.case_id, arm.run_id, arm.refused])], [null, ["as-set-0"], [["drag-quadrupled", null, true], ["as-set", "as-set-0", false]]]);
  assert.match(oneArm.openingWords()[0], /: drag-quadrupled, a pick a check refused before it ran, which is no run and is not shown, and “As set up, first repeat”\.$/);
  oneArm.dispose();
  // Where neither arm is a run there is no default opening run (the function, on a manifest written here); a package with
  // no comparison opens on its first two runs, as before. One whose first comparison cannot be read opens on no run and
  // says so (`unread`): the first two runs it once opened on were taken out, since no package both validators pass can
  // reach it ("the first comparison that cannot be read", below).
  const entries = [{ run_id: "r0", case_id: "a" }, { run_id: "r1", case_id: "b" }], picks = [{ run_id: "p0", case_id: "c" }, { run_id: "p1", case_id: "d" }];
  assert.deepEqual(openingOf({ comparisons: [{ kind: "models", cases: ["c", "d"] }] }, entries, picks), { comparison: { kind: "models", cases: ["c", "d"] }, arms: [{ case_id: "c", run_id: null, refused: true }, { case_id: "d", run_id: null, refused: true }], run_id: null, unread: false });
  assert.deepEqual(openingOf({ comparisons: [] }, entries, picks).arms.map((arm) => arm.run_id), ["r0", "r1"]);
  assert.deepEqual(openingOf({ comparisons: [{ kind: "pairing", cases: ["c", "d"] }] }, entries, picks), { comparison: null, arms: [], run_id: null, unread: true });
  assert.deepEqual(openingOf({ comparisons: [{ kind: "control", control: "b", cases: ["a", "b"] }] }, entries, picks).arms.map((arm) => arm.run_id), ["r1", "r0"]);
  const local = await opened(kept, true);
  assert.deepEqual([local.failed, local.built, local.arms.length], [null, true, 1]);
  const open_ = await opened(path.join(packages, "many-turns"), false); // a public package plays on any page
  assert.deepEqual([open_.failed, open_.built], [null, true]);
  // Its card says what it plays in the package's own words, and that its numbers are invented.
  const chrome = open_.chrome();
  assert.deepEqual([chrome.card.heading, chrome.legend.example, chrome.timeline.slack], ["Many turns (conformance fixture)", "Invented numbers · no run of Cells' engine", 0]);
  // The notes are a list of short sentences, each a line of the legend, each said only where what it speaks of is in the
  // picture, that the numbers are invented first: of the many turns, a shaft drawn for context with a mark on a turning
  // frame, one run, no lives, no curve, no heading. No threshold is said.
  assert.deepEqual(chrome.legend.note.text, ["Invented numbers · no run of Cells' engine.", "An illustration is drawn for context: the run records its motion and quantities, not its form.", "A mark's size is the picture's own; it shows faintly through what stands in front.", "A part turned too fast to follow is drawn as the form its turn sweeps out, with no angle of its own.", "Light and shadow are the picture's own."]);
  assert.ok(!/sixteenth|eighth|pixel/.test(chrome.legend.note.text.join(" ")));
  for (const lens of [refused, local, open_]) lens.dispose();
  // A run that stopped or failed says so on the card, with its own reason and the stretch it has state for; a complete
  // run says nothing. The first two of the three runs are shown: one complete, one that stopped at half its time.
  const gaps = await opened(path.join(packages, "gaps"), false);
  assert.deepEqual(gaps.arms.map((arm) => arm.run.id), ["masked", "stopped"]);
  // No run of the gaps fixture records a shape: nothing is drawn, the card traces their values (section 13.3, the
  // trace view), and the legend says so.
  assert.equal(gaps.traced, true);
  assert.ok(gaps.chrome().legend.note.text.includes("No shape is recorded: the card traces each value, broken at a missing sample or a boundary."));
  assert.deepEqual(gaps.completionWords(), ["Stopped at half its time: the run is not complete (The run was stopped before its planned end). It has state from 0 s to 0.5 s, of 1 s."]);
  gaps.setArms(["failed"]);
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual(gaps.completionWords(), ["Failed at a quarter of its time: the run failed (An invented numerical failure: the state after 0.25 s is not valid). It has state from 0 s to 0.25 s, of 1 s."]);
  // The card's way to the start and the end of the stretch a run that stopped or failed has state for (section 13.2):
  // the failed run's stretch, 0 s to 0.25 s, its last segment ending there with that state, on the side "at"; a run
  // whose segment ends before its time with a left limit is gone to on the side "before".
  assert.deepEqual([endSide(gaps.arms[0].run, 0.25), endSide({ streams: new Map([["s", { segments: [{ start: 0, end: 1, endInclusive: false }] }]]) }, 1)], ["at", "before"]);
  gaps.seekRun(gaps.arms[0], 0.25);
  assert.deepEqual([gaps.player.time, gaps.player.side], [0.25, "at"]);
  // A run that failed before it saved any state is still opened and says so: it has state from no time at all.
  gaps.setArms(["no-state"]);
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual([gaps.failed, gaps.built], [null, true]);
  assert.deepEqual(gaps.completionWords(), ["Failed before any state: the run failed (An invented failure at the start: the run stopped before its first state was saved). It has state from no time at all, of 1 s."]);
  // The pick a check refused is no run: the card gives its reason, in the package's own words, and shows nothing of it.
  assert.deepEqual(gaps.refusedWords(), ["refused: a check refused this pick before it ran (An invented check refused this pick: its invented time step is longer than the check allows). It is no run, and nothing of it is shown."]);
  gaps.dispose();
  // What a run declares of its own detail is shown for the part it speaks of, in the run's words (section 10.3). The
  // driven shaft's fixture says of the body: one entry for the whole run (its numbers are invented), none of how it was
  // recorded (only the shaft is), and one of how it is drawn, which is for context only. Of the shaft it says how its
  // tracks were kept, with their precision.
  const shaft = await opened(path.join(packages, "driven-shaft"), false);
  const said = (entity) => shaft.describe(`spatial:drag-1:${entity}`).facts.filter(([label]) => label.startsWith("How it "));
  const modelled = (entity) => shaft.describe(`spatial:drag-1:${entity}`).modelled;
  // How it is modelled leads the card: every field of each entry that applies, each under its own name.
  assert.deepEqual(modelled("body-0"), { illustration: "Its shape is an illustration: the run records its motion and its quantities, not its form.", entries: [{ id: "invented", why: "It speaks of the whole run.", whole: true, fields: [["What it says", "Invented numbers: no model was solved. The speed is the torque over the drag; the angle, the work and the heat follow from it."]] }], none: null });
  assert.deepEqual(said("body-0"), [["How it is drawn", "The body is a sphere drawn for context: no state of a model is behind it. Shown for context only."]]);
  assert.deepEqual(modelled("shaft-0").entries.map((entry) => [entry.id, entry.fields.map(([name]) => name)]), [["invented", ["What it says"]], ["speed-rule", ["What it says", "The model", "Its equations", "What is resolved", "What is eliminated", "Its assumptions", "What it holds for"]]]);
  assert.deepEqual(said("shaft-0").map(([label]) => label), ["How it was recorded", "How it is drawn"]);
  assert.ok(said("shaft-0")[0][1].startsWith("The mechanics are kept at every step of 0.015625 s in 64-bit numbers, and cut at each change of the torque. Precision: 64-bit numbers. As the engine saves a rotor's speed:"));
  assert.ok(said("shaft-0")[0][1].endsWith("Only the shaft is recorded: the body it is on is drawn for context."));
  assert.deepEqual(shaft.refusedWords(), []);
  assert.equal(shaft.traced, false, "runs with shapes are drawn");
  shaft.dispose();
});

test("a server made without packages tells its page of none, as a published page is told", async () => {
  const server = createServer({ log: () => {} });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    for (const file of ["index.json", "many-turns/experiment_package.json"]) assert.equal((await fetch(`${base}/packages/${file}`)).status, 404, file);
    const page = await (await fetch(`${base}/`)).text();
    assert.ok(page.includes("<cells-viewer"), "the page was built");
    assert.ok(!page.includes('<meta name="cells-packages"'), "no word of packages in its head");
  } finally {
    server.close();
  }
});

test("seeking through a run holds no more than the budget, and a seek never cancels what another reader asked for", async () => {
  const run = await (await openPackage(folderResolver(small, { delay: 5 }))).openRun("turns-a"), DT = 1 / 1024;
  const sizes = Object.values(run.store.index.resources).map((entry) => entry.byte_length), largest = Math.max(...sizes);
  assert.ok(sizes.length >= 5 && largest <= 4096 + 8);
  run.store.budget = 2 * largest;
  // A reader that is no seek (a chart) asks for the first resource; two seeks elsewhere follow before it answers.
  const first = run.store.descriptor("shaft-time").chunks[0].resource;
  const charted = run.store.read(first);
  await Promise.all([run.prepare(700 * DT, { tracks: ["shaft-phase"] }), run.prepare(1100 * DT, { tracks: ["shaft-phase"] })]);
  await charted; // not cancelled by either seek
  assert.ok(run.store.isRead(first));
  // Forty seeks, there and back across every resource: never more held than the budget and what one state needs.
  for (let k = 0; k < 40; k += 1) {
    const time = ((k * 487) % 1200 + 0.5) * DT;
    await run.prepare(time, { tracks: ["shaft-phase"] });
    assert.equal(run.sample("shaft-phase", time).status, "interpolated");
    assert.ok(run.store.held().bytes <= run.store.budget + 2 * largest, `${run.store.held().bytes} bytes held after seek ${k}`);
  }
  assert.ok(run.store.held().fetched > sizes.length, "what was let go was read again when it was needed");
  assert.ok(run.store.held().views <= 6);
});

// ---------------------------------------------------------------- a comparison's view (revision 2.0, step 2)
// docs/spatial_replay_v2/COMPARISONS.md, "How the view would draw it" and "What the view must never draw". The packages
// are the fixture `comparisons` packed here, and its variants made from it (tools/lib/spatial_compare_packages.mjs):
// invented numbers, by hand from the fixture's rule (tools/make_replay_fixtures.py: comparisons): the speed is the
// setting over the drag, 8 pN nm to 0.5 s and -4 after it in every case but setting-held, kept every quarter second to
// 1 s; as-set (drag 0.25) twice, drag-doubled (0.5), setting-held (0.25, 32 rad/s throughout), with-inertia (its spin
// 32, 32, 8, -16, -16); drag-quadrupled refused. These tests read small packages only, with no browser and no world run.
let comparisonPackages = null;
function compared() {
  if (!comparisonPackages) {
    const packed = path.join(scratch, "comparisons-packed"), variants = path.join(scratch, "comparisons-variants");
    assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "comparisons"), packed).status, 0);
    writeComparisonPackages(packed, variants);
    comparisonPackages = { packed, variant: (name) => path.join(variants, name) };
  }
  return comparisonPackages;
}
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
/** The view of a package with no stage: read, its arms made, and at rest. */
async function viewOf(folder) {
  const lens = new SpatialLens(null, null, { resolver: folderResolver(folder), local: true, document: null, autoplay: false });
  await lens.ready;
  await rested(lens);
  return lens;
}
async function rested(lens) {
  for (let k = 0; k < 200 && !lens.built && !lens.idle && !lens.failed; k += 1) await pause(5);
  await pause(20);
}

/**
 * "What the view must never draw", each as a check of the view's own state, returning what it finds drawn that must
 * not be (empty where nothing is). Each is planted a fault in the tests below, and must then find it.
 */
const NEVER = {
  /**
   * A frame is never placed from rows let go: every resource a whole touch of each arm's tracks and domains finds at the
   * time shown is read (VIEWER_AND_PACKAGER.md, section 18.23: the view touches again only where the chunks about the time
   * changed, and keeps what it kept once each is found still read).
   */
  placedFromLetGo(lens) {
    const found = [];
    if (lens.shown?.time === null || lens.shown?.time === undefined) return found;
    for (const arm of lens.arms) {
      const needs = new Set(), keep = new Set(), at = lens.timeOf(arm);
      for (const id of arm.run.tracks.keys()) arm.run.touch(id, at, lens.shown.side, needs, keep);
      for (const domain of arm.run.domains.values()) domain.touch(at, lens.shown.side, needs, keep);
      for (const name of needs) found.push(`${arm.run.id}: ${name} let go`);
    }
    return found;
  },
  /** The legend's words as the view gives them now: its items' labels and its note (what the page draws of it). */
  legendWords(lens) {
    const legend = legendOfView(lens);
    return JSON.stringify({ items: (legend.items ?? []).map((item) => item.label), note: legend.note ?? null });
  },
  /**
   * A legend is never left stale: the words the page drew last (each time the view asked for the legend or the chrome) are
   * the legend's words now (section 18.23: a field's words are drawn again in the legend alone, where they change).
   */
  legendStale(lens, drawn) {
    const now = this.legendWords(lens);
    return now === drawn ? [] : [`drawn ${drawn.slice(0, 160)}; now ${now.slice(0, 160)}`];
  },
  /**
   * A body is never drawn outside its life, nor left undrawn inside it: each shape of an entity is alive in the scene at
   * the time placed where the reader's own `alive` says so (the scene compares each with its span: lifeSpans, the view's
   * third speed round).
   */
  lifeWrong(lens) {
    const found = [];
    for (const arm of lens.arms) {
      const scene = arm.scene, run = arm.run, at = lens.timeOf(arm), side = lens.shown.side;
      scene.shapes.forEach((shape, i) => {
        if (scene.kinds[i].crowd) return;
        const wanted = run.alive(shape.entity_id, at, side) ? 1 : 0;
        if (scene.alive[i] !== wanted) found.push(`${run.id}: ${shape.entity_id} drawn ${scene.alive[i] ? "alive" : "not alive"} at ${at} ${side}`);
      });
    }
    return found;
  },
  /**
   * A trail is never drawn for another body: each body's trail holds its own places, as the reader reads them for that
   * body alone (readPlaces of its own source), in the order the trails list the bodies (readPlacesMany reads them at once).
   */
  async trailOfAnother(lens, readPlaces, sourceOf) {
    const found = [];
    for (const arm of lens.arms) {
      const trails = lens.trails.held.get(arm.run)?.trails;
      for (const body of trails?.bodies ?? []) {
        const own = await readPlaces(arm.run, sourceOf(arm.run, body.id));
        if (own.n !== body.places.n || own.xyz.some((value, k) => !Object.is(value, body.places.xyz[k]))) found.push(`${arm.run.id}: ${body.id}'s trail is not its own places`);
      }
    }
    return found;
  },
  /**
   * The evidence is never said sound or absent while it is being read: while a run's evidence (the document its provenance
   * names, left for later) is not read, the check's words say it is being read, never that the run is sound; where its read
   * failed, they say so.
   */
  evidenceSaidWrong(lens) {
    const found = [];
    for (const arm of lens.arms) {
      const run = arm.run, said = lens.checks.said(run, { named: false });
      if (!said) continue;
      const state = run.evidenceState;
      if ((state === "later" || state === "reading") && (said.state === "sound" || !/evidence[^.]*being read/.test(said.words))) found.push(`${run.id}: "${said.words.slice(0, 80)}" while its evidence is ${state}`);
      if (state === "failed" && !/evidence[^.]*could not be read/.test(said.words)) found.push(`${run.id}: its evidence's failed read not said`);
    }
    return found;
  },
  /**
   * No page passes a keep but a site's public page (the nineteenth head's rule): of the resolvers the page makes
   * (src/ui/viewer.js), the unlisted page's gives none, and the one package's resolver that gives one (pagePackage) gives the
   * keep `keepFor` makes, which is null on every page but a site's public one. What that keep keeps, and that the unlisted and
   * local pages keep nothing, is held by what is fetched in tests/spatial_keep.test.mjs.
   */
  keepPassed(source) {
    const passed = [...source.matchAll(/httpResolver\(([^;]*?)\)/g)].filter(([, args]) => /\bkeep\b/.test(args) && args !== "at, { fetch: fetches.fetch, keep }").map(([call]) => call.slice(0, 120));
    if (!/, keep = this\.keepFor\(folder\);/.test(source)) passed.push("pagePackage's keep is not keepFor's");
    if (!/\n  keepFor\(folder\) \{\n    if \(this\.pageKind\(\) !== "public"\) return null;\n/.test(source)) passed.push("keepFor gives a keep on a page that is not a site's public page");
    return passed;
  },
  /** A refused case is never a run: no arm, and no valued mark of a sweep, is a refused pick. */
  refusedAsRun(lens, marks = []) {
    const refused = new Set(lens.pkg.refused.map((pick) => pick.run_id)), found = [];
    for (const arm of lens.arms) if (refused.has(arm.run.id)) found.push(`arm ${arm.run.id}`);
    for (const mark of marks) if (refused.has(mark.point.run_id) && mark.kind !== "refused") found.push(`a ${mark.kind} mark for ${mark.point.run_id}`);
    return found;
  },
  /** A partial arm is never drawn whole: a difference has no point where either run has no state. */
  partialWhole(diff, spans) {
    const inside = (time) => spans.every((list) => list.some(([from, to]) => time >= from && time <= to));
    return [...diff.t].filter((time) => !inside(time)).map((time) => `a point at ${time}`);
  },
  /** A difference only between tracks that correspond, of one unit, word for word. */
  acrossUnits(lens, found) {
    if (!found?.a) return [];
    const shown = lens.comparing.shown(), want = pairedTrack(shown.comparison, found.a.trackId, lens.comparing.caseOf(found.a.run), lens.comparing.caseOf(found.b.run));
    const units = [found.a, found.b].map((side) => side.run.tracks.get(side.trackId)?.unit);
    return [...(found.b.trackId !== want ? [`${found.b.trackId} does not correspond to ${found.a.trackId}`] : []), ...(units[0] !== units[1] ? [`units ${units.join(" and ")}`] : [])];
  },
  /** Time is never stretched: each arm is read at the playhead's time moved by one fixed offset. */
  stretched(lens) {
    return lens.arms.filter((arm) => {
      const a = lens.lining.timeOf(arm.k, 0.25) - 0.25, b = lens.lining.timeOf(arm.k, 0.75) - 0.75;
      return Math.abs(a - b) > 1e-12;
    }).map((arm) => `${arm.run.id} is stretched`);
  },
  /** Two runs in one space only where the comparison says same_world. */
  oneSpace(lens) {
    if (lens.arms.length < 2 || lens.arms[0].offset !== lens.arms[1].offset) return [];
    const shown = lens.comparing.shown();
    return shown?.comparison.same_world === true && lens.comparing.fits() ? [] : ["two runs in one space with no same_world"];
  },
  /** A chart's lines are each a recorded run: nothing worked out across repeats stands among them as recorded. */
  meanAsRecorded(lens, parts) {
    const runs = new Set(lens.pkg.runs.map((run) => run.run_id));
    return parts.filter((part) => !runs.has(part.run.id)).map((part) => `${part.run.id} is no recorded run`);
  },
  /** No cause and no verdict in the view's own words; the package's words stand quoted. */
  words(lines, what) {
    const said = lines.map((line) => line.replace(/“[^”]*”/g, "")).join(" ");
    const pattern = what === "cause" ? /\b(because|due to|leads? to|led to|results? in|caus(es|ed|ing)|effect of|explains?)\b/i : /\b(passed|better|worse|wins?|correct|verdict|confirms?|proves?|succeeded)\b/i;
    return pattern.test(said) ? [said.match(pattern)[0]] : [];
  },
};

test("a comparison's view: its list and the opening's rule, what was changed, repeats, two models, the limits, and the command line", async () => {
  const { packed, variant } = compared();
  const lens = await viewOf(packed);
  // 1. The comparisons, by their labels with their kind; the package opens on the first, a control: the control, then the
  // first other case's first repeat. Its change's track is charted first, and its event is marked on the timeline.
  assert.deepEqual(lens.comparing.list().map((item) => [item.comparison.comparison_id, item.comparison.kind]), [["held-against-changed", "control"], ["across-drag", "sweep"], ["two-models", "models"]]);
  assert.deepEqual([lens.comparing.id, lens.arms.map((arm) => arm.run.id), lens.comparing.shown().heading(), lens.plot, lens.comparing.fits()], ["held-against-changed", ["setting-held", "as-set-0"], "The setting held, and the setting changed · a control", "setting", true]);
  // 2. What was changed, in the package's words, with the parameter's two values and its unit, the change's events and tracks.
  const control = lens.comparing.shown().lines().map((line) => line.text);
  assert.deepEqual(control, [
    "The control: “The setting never changed” (setting-held). Beside it: “As set up, first repeat” (as-set, 2 repeats).",
    "What was changed in As set up, first repeat (as-set), in the package's words: “At 0.5 s the drive's setting goes from 8 to -4 pN nm.”",
    "The drive's setting held all through: false here, true in the control (no unit).",
    "Its event, marked on the timeline: The setting changes at 0.5 s, of As set up, first repeat (as-set)'s run.",
    "What holds it, charted first: The drive's setting.",
    "What was changed is the package's statement: the view repeats it, and concludes nothing from it.",
  ]);
  // No cause and no verdict in the view's own words; planted, each is caught.
  assert.deepEqual([NEVER.words(control, "cause"), NEVER.words(control, "verdict")], [[], []]);
  assert.deepEqual([NEVER.words([...control, "The change of the setting caused the speed to fall."], "cause"), NEVER.words([...control, "The changed case did better."], "verdict")], [["caused"], ["better"]]);
  assert.deepEqual(lens.player.run.events.map((event) => [event.time, event.id, Boolean(event.marked)]), [[0.5, "setting-changed", true]]);
  assert.match(lens.player.run.events[0].says, /^The setting changes: in As set up, first repeat, a change the package names: At 0\.5 s the drive's setting goes from 8 to -4 pN nm$/);
  // 3. Repeats: in space one at a time, the other a press away; on a chart, every repeat in its case's tone, each a run.
  assert.deepEqual(lens.comparing.repeatsOf(1).map((run) => run.id), ["as-set-0", "as-set-1"]);
  const chartedOf = (trackId) => lens.comparing.chartRuns(trackId).parts.map((part) => [part.run.id, part.tone, part.trackId, part.shown]);
  assert.deepEqual(chartedOf("speed"), [["setting-held", 0, "speed", true], ["as-set-0", 1, "speed", true], ["as-set-1", 1, "speed", false]]);
  const parts = lens.comparing.chartRuns("speed").parts;
  assert.deepEqual(NEVER.meanAsRecorded(lens, parts), []);
  // Planted: a mean of the repeats charted as if it were a run is caught.
  assert.deepEqual(NEVER.meanAsRecorded(lens, [...parts, { run: { id: "mean-of-as-set" }, tone: 1 }]), ["mean-of-as-set is no recorded run"]);
  lens.setRepeat(1, "as-set-1");
  await rested(lens);
  assert.deepEqual([lens.arms.map((arm) => arm.run.id), lens.comparing.fits(), chartedOf("speed")], [["setting-held", "as-set-1"], true, [["setting-held", 0, "speed", true], ["as-set-1", 1, "speed", true], ["as-set-0", 1, "speed", false]]]);
  // A sweep, chosen: its first two points, lined up at its aligned_at; another repeat keeps the lining up.
  lens.setComparison("across-drag");
  await rested(lens);
  assert.deepEqual([lens.arms.map((arm) => arm.run.id), lens.lining.choice?.id, lens.address().compare], [["as-set-0", "drag-doubled"], "example.setting_changed#1", "across-drag"]);
  lens.setRepeat(0, "as-set-1");
  await rested(lens);
  assert.deepEqual([lens.arms.map((arm) => arm.run.id), lens.lining.choice?.id], [["as-set-1", "drag-doubled"], "example.setting_changed#1"]);
  assert.match(lens.comparing.shown().lines()[0].text, /^Over Drag on the part \(pN nm s\): As set up, first repeat \(as-set\) at 0\.25; Twice the drag \(drag-doubled\) at 0\.5; drag-quadrupled at 1 \(refused\)\./);
  // 7. Two models: each run's model in its own view's words, what they were given alike, and the pairs: speed with spin.
  lens.setComparison("two-models");
  await rested(lens);
  assert.deepEqual(lens.arms.map((arm) => arm.run.id), ["as-set-0", "with-inertia"]);
  const said = "“Invented numbers: no model was solved. The speed is the setting over the drag, or eases to it over one sample in the model with inertia; the angle follows from it.”";
  assert.deepEqual(lens.comparing.shown().lines().map((line) => line.text), [`As set up, first repeat: its own view says of its model ${said}.`, `Another model: with inertia: its own view says of its model ${said}.`, "What they were given alike, in the package's words: “The same drag and the same schedule of the drive's setting.”", "Charted against each other, as the package pairs them: speed with spin. Any other track is charted against the track of the same id."]);
  assert.deepEqual(chartedOf("speed"), [["as-set-0", 0, "speed", true], ["as-set-1", 0, "speed", false], ["with-inertia", 1, "spin", true]]);
  // Any run beside any other: the comparison stays chosen, and is said not to be what is shown.
  lens.setArms(["drag-doubled", "with-inertia"]);
  await rested(lens);
  assert.deepEqual([lens.comparing.id, lens.comparing.fits(), lens.comparing.differenceFor("speed").why], ["two-models", false, "The runs shown are not this comparison's two arms: no difference is worked out."]);
  lens.dispose();
  // The address: a comparison the package does not state is said so, and the package opens as it always does.
  const asked = new SpatialLens(null, null, { resolver: folderResolver(packed), local: true, document: null, autoplay: false });
  asked.setComparison("no-such");
  await asked.ready;
  await rested(asked);
  assert.deepEqual([asked.arms.map((arm) => arm.run.id), asked.comparing.id], [["setting-held", "as-set-0"], "held-against-changed"]);
  assert.match(asked.comparing.refusal, /^The address asks for the comparison “no-such”, which this package does not state: it states “held-against-changed”, “across-drag”, “two-models”\. It opens as it always does\.$/);
  // Opened as it always does, on the first comparison, the card says so.
  assert.equal(asked.openingWords().length, 1);
  asked.dispose();
  const byAddress = new SpatialLens(null, null, { resolver: folderResolver(packed), local: true, document: null, autoplay: false });
  byAddress.setComparison("two-models");
  await byAddress.ready;
  await rested(byAddress);
  assert.deepEqual([byAddress.arms.map((arm) => arm.run.id), byAddress.address().compare], [["as-set-0", "with-inertia"], "two-models"]);
  // Opened by an address that names another comparison than the package's first, the card does not say that it opened on
  // the first (14 December 2026: it did); its list names the comparison shown, of models by how many the package states.
  assert.deepEqual(byAddress.openingWords(), []);
  assert.match(byAddress.comparing.shown().heading(), / · two models$/);
  assert.deepEqual([kindWords({ kind: "control" }), kindWords({ kind: "sweep" }), kindWords({ kind: "models", cases: ["a", "b"] }), kindWords({ kind: "models", cases: ["a", "b", "c"] }), kindWords({ kind: "models" })], ["a control", "a sweep", "two models", "three models", "two models"]);
  byAddress.dispose();
  // 9. The limits: a case of 40 repeats beside the control. One chart holds 32 runs: 16 to an arm, the one in space and
  // 15 others, and it says which; the next ones are a press away. A sweep of 41 runs charts 32 of them and says so.
  const many = await viewOf(variant("many"));
  assert.equal(many.pkg.runs.length, 43);
  const first = many.comparing.chartRuns("speed");
  assert.deepEqual([first.parts.length, first.parts.filter((part) => part.tone === 1).map((part) => part.run.id).slice(0, 3), first.parts.at(-1).run.id], [17, ["as-set-0", "as-set-1", "as-set-2"], "as-set-15"]);
  assert.ok(first.parts.length <= LIMITS.charted && first.said.includes("As set up, first repeat's case has 40 repeats: 16 are charted (the one in space, and the others 1 to 15 of 39), 32 runs at most on one chart."), first.said.join(" | "));
  many.comparing.pageRepeats("as-set");
  assert.deepEqual(many.comparing.chartRuns("speed").parts.filter((part) => part.tone === 1).map((part) => part.run.id).slice(0, 3), ["as-set-0", "as-set-16", "as-set-17"]);
  const sweep = sweepModel({ comparison: many.pkg.manifest.comparisons[1], manifest: many.pkg.manifest, cases: casesOf(many.pkg.runs, many.pkg.refused), refusals: many.refusals });
  assert.deepEqual([sweep.total, sweep.charted, sweep.from, sweep.points.filter((point) => point.charted && !point.refused).length, sweep.points.find((point) => point.refused).charted], [41, 32, 0, 32, true]);
  const next = sweepModel({ comparison: many.pkg.manifest.comparisons[1], manifest: many.pkg.manifest, cases: casesOf(many.pkg.runs, many.pkg.refused), refusals: many.refusals, from: 32 });
  assert.deepEqual([next.charted, next.points.filter((point) => point.charted && !point.refused).map((point) => point.run_id).at(-1)], [9, "drag-doubled"]);
  many.dispose();
  // 10. The command line follows the opening, and is asked for a comparison by its id.
  const opening = await openRuns(packed);
  assert.deepEqual([opening.runs.map((run) => run.id), opening.notes], [["setting-held", "as-set-0"], ["A case of an arm of the comparison \"held-against-changed\" (control), the package's first, as the page opens it has repeats: its first run in the manifest is charted, as the page shows it in space (--runs names another)."]]);
  assert.deepEqual((await openRuns(packed, null, "across-drag")).runs.map((run) => run.id), ["as-set-0", "drag-doubled"]);
  // A sweep whose first point is a refused pick: the arm left out is said, and the other charted.
  const pickFirst = path.join(scratch, "compared-pick-first-tool");
  cpSync(packed, pickFirst, { recursive: true });
  const listed = JSON.parse(readFileSync(path.join(pickFirst, MANIFEST_FILE), "utf8"));
  listed.comparisons.unshift({ ...listed.comparisons[1], comparison_id: "from-the-pick", cases: ["drag-quadrupled", "drag-doubled", "as-set"] });
  writeFileSync(path.join(pickFirst, MANIFEST_FILE), JSON.stringify(listed));
  const onePoint = await openRuns(pickFirst);
  assert.deepEqual([onePoint.runs.map((run) => run.id), onePoint.notes], [["drag-doubled"], ["Of the arms of the comparison \"from-the-pick\" (sweep), the package's first, as the page opens it, drag-quadrupled, a pick a check refused before it ran: it is no run, and is not charted."]]);
  await assert.rejects(openRuns(packed, null, "no-such"), (error) => error.code === 2 && /^The package states no comparison "no-such": its comparisons are held-against-changed, across-drag, two-models\.$/.test(error.lines[0]));
  await assert.rejects(openRuns(variant("neither")), (error) => error.code === 2 && /^Neither arm of the comparison "both-refused" \(models\), the package's first, as the page opens it, is a run: drag-quadrupled, a pick a check refused before it ran: it is no run, and is not charted; with-friction, a pick/.test(error.lines[0]));
  assert.deepEqual(armsAsked(await openPackage(folderResolver(variant("neither"))), "two-models").ids, ["as-set-0", "with-inertia"]);
});

test("where neither arm of the opening is a run the view opens no run, says why, and lets the visitor choose; a refused pick is never drawn as a run", async () => {
  const { variant } = compared();
  const lens = await viewOf(variant("neither"));
  assert.deepEqual([lens.failed, lens.built, lens.arms.length, lens.loading, lens.chrome().status], [null, false, 0, false, null]);
  assert.equal(lens.idle.words, "Neither arm of “Two models, both refused” is a run (drag-quadrupled, a pick a check refused before it ran (An invented check refused this pick: four times the drag is past the range it allows): it is no run, and nothing of it is shown; with-friction, a pick a check refused before it ran (An invented check refused this pick: its friction is past the range it allows): it is no run, and nothing of it is shown), so no run is open: choose the runs to show.");
  assert.deepEqual(lens.refusedWords().map((words) => words.split(":")[0]), ["drag-quadrupled", "with-friction"]);
  assert.deepEqual(NEVER.refusedAsRun(lens), []);
  // The visitor chooses a run: it is drawn, and the comparison stays the package's, not what is shown.
  lens.setArms(["with-inertia"]);
  await rested(lens);
  assert.deepEqual([lens.built, lens.idle, lens.arms.map((arm) => arm.run.id), lens.comparing.fits()], [true, null, ["with-inertia"], false]);
  // Another comparison of the package, chosen, shows its arms.
  lens.setComparison("held-against-changed");
  await rested(lens);
  assert.deepEqual(lens.arms.map((arm) => arm.run.id), ["setting-held", "as-set-0"]);
  // And back to the one of two refused picks: no run is open again.
  lens.setComparison("both-refused");
  assert.deepEqual([lens.arms.length, lens.built, Boolean(lens.idle)], [0, false, true]);
  // Planted: an arm that is a refused pick, as an empty run, is caught.
  lens.arms.push({ run: { id: "drag-quadrupled" }, k: 0 });
  assert.deepEqual(NEVER.refusedAsRun(lens), ["arm drag-quadrupled"]);
  lens.arms.length = 0;
  lens.dispose();
});

test("the first comparison that cannot be read: no package both validators pass reaches it, and a package that reaches it opens on no run", async () => {
  // COMPARISONS.md "Built": "a package whose first comparison cannot be read as one opens on its first two runs". The
  // opening reaches that branch only where the first comparison is not an object, its kind is not of the table, it does
  // not name two cases of the package, or a control names no control among them. Each such first comparison, written
  // into the packed fixture, is refused by both validators, so no package they pass reaches it: it was dead, and is
  // taken out. A package that reaches it all the same is opened by the reader, and now opens on no run, says why and
  // lists the reader's problems, rather than showing two runs as if the package stated no comparison.
  const { packed, variant } = compared();
  const manifest = JSON.parse(readFileSync(path.join(packed, MANIFEST_FILE), "utf8"));
  const wrong = {
    "not an object": "a comparison",
    "a kind not of the table": { ...manifest.comparisons[0], kind: "pairing" },
    "one case": { ...manifest.comparisons[0], cases: ["setting-held"], changes: [] },
    "a case of no run and no pick": { ...manifest.comparisons[0], cases: ["setting-held", "no-such-case"], changes: [] },
    "a case twice": { ...manifest.comparisons[1], cases: ["as-set", "as-set"] },
    "cases that are no list": { ...manifest.comparisons[1], cases: "as-set" },
    "a control not among its cases": { ...manifest.comparisons[0], control: "drag-doubled" },
  };
  for (const [name, first] of Object.entries(wrong)) {
    const folder = path.join(scratch, `first-unread-${name.replace(/\W+/g, "-")}`);
    cpSync(packed, folder, { recursive: true });
    writeFileSync(path.join(folder, MANIFEST_FILE), JSON.stringify({ ...manifest, comparisons: [first, ...manifest.comparisons.slice(1)] }));
    const pkg = await openPackage(folderResolver(folder));
    assert.deepEqual([pkg.level, Boolean(pkg.blocked), pkg.opening.unread, pkg.opening.arms], ["play", false, true, []], name);
    const checked = await checkPackage(folderResolver(folder));
    assert.ok(!checked.readable && checked.problems.some((problem) => /^comparison\.(field|case)$/.test(problem.code)), `${name}: ${checked.problems.map((problem) => problem.code).join(", ")}`);
    const tools = JSON.parse(python(path.join(ROOT, "tools", "check_replay_package.py"), folder, "--json").stdout);
    assert.ok(!tools.readable && tools.problems.some((problem) => /^comparison\.(field|case)$/.test(problem.code)), `${name}, the tools' validator: ${tools.problems.map((problem) => problem.code).join(", ")}`);
  }
  // A package both validators pass opens on its first comparison: the fixture, and the variant whose arms are both refused.
  for (const folder of [packed, variant("neither")]) {
    assert.equal((await checkPackage(folderResolver(folder))).readable, true);
    assert.equal(JSON.parse(python(path.join(ROOT, "tools", "check_replay_package.py"), folder, "--json").stdout).readable, true);
    assert.equal((await openPackage(folderResolver(folder))).opening.unread, false);
  }
  // The page, on one that reaches it: no run, the words, and the reader's problems.
  const lens = await viewOf(variant("unread"));
  assert.deepEqual([lens.built, lens.arms.length, lens.idle.words, lens.idle.problems.map((problem) => problem.code)], [false, 0, "The package's first comparison cannot be read as one (the reader's problems below say why), so it opens on no run: choose the runs to show.", ["comparison.field"]]);
  assert.deepEqual(lens.comparing.list().map((item) => item.comparison.comparison_id), ["held-against-changed", "across-drag", "two-models"]);
  lens.dispose();
  assert.equal(armsOf({ kind: "control", control: "a", cases: ["a"] }, [{ run_id: "r", case_id: "a" }], []), null);
});

test("a difference is the viewer's: of tracks that correspond, of one unit, a point where both saved a sample or blended with the other's own policy, never across a partial arm", async () => {
  const { packed } = compared();
  const lens = await viewOf(packed);
  // The control's: as-set less setting-held, every quarter second, the change at 0.5 s taken at the state after it.
  const found = lens.comparing.differenceFor("speed"), diff = await lens.comparing.difference(found);
  assert.deepEqual([found.less.run.id, found.from.run.id, [...diff.t], [...diff.v], [...diff.blended], diff.unit], ["setting-held", "as-set-0", [0, 0.25, 0.5, 0.75, 1], [0, 0, -48, -48, -48], [0, 0, 0, 0, 0], "rad/s"]);
  assert.deepEqual([NEVER.acrossUnits(lens, found), NEVER.stretched(lens)], [[], []]);
  // The two models: with-inertia's spin less as-set's speed, as the package pairs them.
  lens.setComparison("two-models");
  await rested(lens);
  const models = lens.comparing.differenceFor("speed"), between = await lens.comparing.difference(models);
  assert.deepEqual([models.b.trackId, [...between.v]], ["spin", [0, 0, 24, 0, 0]]);
  // Planted: a track that does not correspond, and a lineup that stretches time, are each caught.
  assert.deepEqual(NEVER.acrossUnits(lens, { ...models, b: { ...models.b, trackId: "angle" } }), ["angle does not correspond to speed", "units rad/s and rad"]);
  const timeOf = lens.lining.timeOf.bind(lens.lining);
  lens.lining.timeOf = (k, time) => (k ? time * 1.5 : timeOf(k, time));
  assert.deepEqual(NEVER.stretched(lens), ["with-inertia is stretched"]);
  lens.lining.timeOf = timeOf;
  // Across units, or of a category, or of two kinds, none is worked out.
  const track = (unit, more = {}) => ({ kind: "quantity", unit, layout: { value: 1 }, ...more });
  assert.equal(differenceRefusal(track("rad/s"), track("rpm")), "The two are of different units (rad/s and rpm): no difference is worked out across units.");
  assert.equal(differenceRefusal(track("1", { categories: { 0: "off" } }), track("1")), "A category is a word, not a number: no difference is worked out of it.");
  assert.equal(differenceRefusal(track("rad"), { ...track("rad"), kind: "phase" }), "The two are of different kinds (quantity and phase): no difference is worked out.");
  lens.dispose();
  // Blended points, by hand, on two stand-in runs: the control saved at 0, 0.5 and 1 s and held; the case saved at 0,
  // 0.25 and 0.5 s and joined linearly, with no state after 0.5 s of its own (a partial run), moved by +0.25 s onto the
  // playhead. The stand-ins' `sample` is the policy each states, as the reader's own gives it.
  const standIn = (id, t, v, policy, spans) => ({
    id,
    entry: { case_id: id },
    tracks: new Map([["x", track("m")]]),
    touch() {},
    store: { read: async () => {} },
    series: { runId: id, n: t.length, t: Float64Array.from(t), v: Float64Array.from(v), ok: null, segs: Int32Array.from([0, t.length]), limits: new Uint8Array(1), policies: [policy], note: null },
    sample(trackId, time) {
      if (!spans.some(([from, to]) => time >= from && time <= to)) return { status: "unavailable", reason: "no state" };
      const k = t.indexOf(time);
      if (k >= 0) return { status: "saved", value: v[k] };
      const after = t.findIndex((at) => at > time);
      if (after <= 0) return { status: "unavailable", reason: "outside" };
      if (policy === "hold") return { status: "held", value: v[after - 1] };
      if (policy === "sample_only") return { status: "unavailable", reason: "kept at its saved samples only" };
      const u = (time - t[after - 1]) / (t[after] - t[after - 1]);
      return { status: "interpolated", value: v[after - 1] + u * (v[after] - v[after - 1]) };
    },
  });
  const held = standIn("held", [0, 0.5, 1], [10, 20, 30], "hold", [[0, 1]]), partial = standIn("partial", [0, 0.25, 0.5], [1, 2, 3], "linear", [[0, 0.5]]);
  const series = { read: async (run) => run.series };
  const stand = await differenceOf({ a: { run: held, trackId: "x", shift: 0 }, b: { run: partial, trackId: "x", shift: 0.25 }, series });
  // On the playhead: held at 0, 0.5, 1; partial at 0.25, 0.5, 0.75 (its own 0, 0.25, 0.5). At 0.25 the partial saved 1
  // and the held is 10 by its policy: -9, blended. At 0.5 both saved: 2 - 20 = -18. At 0.75 the partial saved 3 and the
  // held is 20: -17, blended. At 0 the partial, at its own -0.25, has no state: no point. At 1, at its own 0.75: none.
  assert.deepEqual([[...stand.t], [...stand.v], [...stand.blended], stand.plain, stand.mixed], [[0.25, 0.5, 0.75], [-9, -18, -17], [1, 0, 1], 1, 2]);
  assert.deepEqual(NEVER.partialWhole(stand, [[[0, 1]], [[0.25, 0.75]]]), []);
  // Planted: a point where the partial run has no state is caught.
  assert.deepEqual(NEVER.partialWhole({ t: Float64Array.from([0.25, 0.5, 0.75, 1]) }, [[[0, 1]], [[0.25, 0.75]]]), ["a point at 1"]);
  // A track kept at its saved samples only gives no blended point: its policy has no value between its samples.
  const kept = standIn("kept", [0, 0.5, 1], [10, 20, 30], "sample_only", [[0, 1]]);
  const sampled = await differenceOf({ a: { run: kept, trackId: "x", shift: 0 }, b: { run: partial, trackId: "x", shift: 0.25 }, series });
  assert.deepEqual([[...sampled.t], [...sampled.v], [...sampled.blended]], [[0.5], [-18], [0]]);
  // Through the reader itself. The driven shaft (speed = torque / drag, held; 64 pN nm to 2 s and -64 after, every 1/64
  // s; drag 1 and 2), the second run moved by 1/128 s, off the first's samples: every point is blended, the other run's
  // value its held speed. At 1/128 s: 32 less 64; at 1/64 s: the same; at 2 s the first saved -64 after the reversal
  // and the second still holds 32 (96); at 2 + 1/128 s the second saved -32 and the first holds -64 (32). At 0 the
  // second, at its own -1/128 s, has no state: no point.
  const shaft = await openPackage(folderResolver(path.join(packages, "driven-shaft")));
  const [one, two] = await Promise.all(["drag-1", "drag-2"].map((id) => shaft.openRun(id)));
  const read = new Series();
  const shifted = await differenceOf({ a: { run: one, trackId: "shaft-speed", shift: 0 }, b: { run: two, trackId: "shaft-speed", shift: 1 / 128 }, series: read });
  const at = (time) => [...shifted.t].indexOf(time);
  assert.deepEqual([shifted.t[0], shifted.mixed === shifted.n, [1 / 128, 1 / 64, 2 - 1 / 128, 2, 2 + 1 / 128].map((time) => shifted.v[at(time)])], [1 / 128, true, [-32, -32, -32, 96, 32]]);
  // The gaps fixture (n at sample n, every 1/8 s, linear): the run with samples 3 and 4 masked less the run that stopped
  // at 0.5 s. Both saved 0, 0.125 and 0.25 s: nought. At 0.375 and 0.5 s the masked run has no value, and from 0.625 s
  // the stopped run has no state: no point there.
  const gapsPackage = await openPackage(folderResolver(path.join(packages, "gaps")));
  const [masked, stopped] = await Promise.all(["masked", "stopped"].map((id) => gapsPackage.openRun(id)));
  const gapped = await differenceOf({ a: { run: masked, trackId: "ramp", shift: 0 }, b: { run: stopped, trackId: "ramp", shift: 0 }, series: read });
  assert.deepEqual([[...gapped.t], [...gapped.v], [...gapped.blended]], [[0, 0.125, 0.25], [0, 0, 0], [0, 0, 0]]);
  assert.deepEqual(NEVER.partialWhole(gapped, [[[0, 0.25], [0.625, 1]], [[0, 0.5]]]), []);
});

test("in one space only where the package says the runs share their coordinates: one origin, each run in its tone, lengths in one known unit", async () => {
  const { packed, variant } = compared();
  const lens = await viewOf(packed);
  assert.deepEqual(lens.comparing.overlayable(), { ok: true, why: null, factor: 1, units: ["nm", "nm"] });
  lens.setColour("speed");
  await pause(30);
  lens.setSpace("one");
  await rested(lens);
  assert.deepEqual([lens.comparing.overlaid, lens.arms.map((arm) => arm.offset), lens.colourChoice, lens.address().space, lens.colourChoices().every((choice) => !choice.offered)], [true, [0, 0], null, "one", true]);
  assert.deepEqual([NEVER.oneSpace(lens), legendOfView(lens).items.slice(0, 2).map((item) => [item.label, item.swatch])], [[], [["The setting never changed: its tone", "sp-arm-0"], ["As set up, first repeat: its tone", "sp-arm-1"]]]);
  // Each arm's shapes in its own tone: the first arm's in the accent, the second's in the card's orange.
  assert.deepEqual(lens.arms.map((arm) => `#${arm.scene.colours.simulated.getHexString()}`), ["#2f8f83", "#c5771f"]);
  // Two models of no same_world: side by side, and the card says why.
  lens.setComparison("two-models");
  await rested(lens);
  assert.deepEqual([lens.comparing.overlaid, lens.arms[0].offset === lens.arms[1].offset, lens.comparing.overlayable().why], [false, false, "The package does not say that these runs share their coordinates: they are drawn side by side."]);
  // Planted: two runs in one space with no same_world are caught.
  const overlayable = lens.comparing.overlayable.bind(lens.comparing);
  lens.comparing.overlayable = () => ({ ok: true, factor: 1, units: ["nm", "nm"] });
  lens.build(lens.arms.map((arm) => arm.surveyed));
  assert.deepEqual(NEVER.oneSpace(lens), ["two runs in one space with no same_world"]);
  lens.comparing.overlayable = overlayable;
  lens.dispose();
  // The same place of the world is the same place of the picture: as-set's body stands 12 nm along x from the control's.
  const placeOf = (arm, id, part) => {
    const matrix = new T.Matrix4(), at = new T.Vector3();
    for (const form of arm.scene.forms.values()) form.parts.forEach((item, k) => item.shape.representation_id === id && item.part === part && (form.mesh.getMatrixAt(k, matrix), at.setFromMatrixPosition(matrix)));
    return at.x + arm.scene.group.position.x;
  };
  const apart = await viewOf(variant("apart"));
  apart.setSpace("one");
  await rested(apart);
  apart.show(true);
  const gap = () => placeOf(apart.arms[1], "body-shape", "ball") - placeOf(apart.arms[0], "body-shape", "ball");
  assert.ok(Math.abs(gap() - 12 * apart.scale) < 1e-5, `${gap()} is not ${12 * apart.scale}`); // a drawn place is a 32-bit number
  // Planted: the second arm about its own middle, as side by side draws it, is caught: the bodies then stand together.
  const own = apart.originWith.bind(apart);
  apart.originWith = (arm, time, side, follow) => (arm.k ? arm.centre.map((value, n) => value + (n === 0 ? 12 : 0)) : own(arm, time, side, follow));
  apart.show(true);
  assert.ok(Math.abs(gap() - 12 * apart.scale) > 1, `the fault leaves ${gap()}`);
  apart.originWith = own;
  apart.dispose();
  // Lengths brought to one unit between the contract's known SI units: as-set in um is drawn at the control's scale.
  const micro = await viewOf(variant("in-um"));
  micro.setSpace("one");
  await rested(micro);
  micro.show(true);
  assert.deepEqual([micro.comparing.overlayable().factor, Math.round(micro.arms[1].scene.scale / micro.arms[0].scene.scale)], [1000, 1000]);
  assert.ok(Math.abs(placeOf(micro.arms[1], "body-shape", "ball") - placeOf(micro.arms[0], "body-shape", "ball")) < 1e-5);
  micro.dispose();
  // Any other unit is none of the table's, and an overlay falls back to side by side: no package the reader opens has one.
  assert.deepEqual([lengthFactor("um", "nm"), lengthFactor("m", "mm"), lengthFactor("ft", "nm"), lengthFactor("nm", "")], [1000, 1000, null, null]);
});

test("a sweep's chart: each run's own value at the playhead against its parameter, a refused point at its place, repeats at one place, two parameters as a grid", async () => {
  const { packed } = compared();
  const pkg = await openPackage(folderResolver(packed));
  const refusals = [await pkg.refusal("drag-quadrupled")];
  const model = sweepModel({ comparison: pkg.manifest.comparisons[1], manifest: pkg.manifest, cases: casesOf(pkg.runs, pkg.refused), refusals });
  assert.deepEqual(model.points.map((point) => [point.run_id, point.at, point.refused !== null]), [["as-set-0", [0.25], false], ["as-set-1", [0.25], false], ["drag-doubled", [0.5], false], ["drag-quadrupled", [1], true]]);
  // At 0.75 s: as-set's speed is -16 in both repeats, drag-doubled's -8; on a plot 300 by 120 with an inset of 8, across
  // from drag 0.25 to 1 and up from -16 to 32 (the saved samples' range).
  const values = new Map([["as-set-0", { value: -16 }], ["as-set-1", { value: -16 }], ["drag-doubled", { value: -8 }]]);
  const placed = sweepPlace(model, values, { width: 300, height: 120, low: -16, high: 32 });
  const up = (value) => Number((120 - 8 - ((value + 16) / 48) * 104).toFixed(6));
  assert.deepEqual(placed.marks.map((mark) => [mark.point.run_id, mark.kind, Number(mark.x.toFixed(6)), Number(mark.y.toFixed(6))]), [["as-set-0", "value", 8, up(-16)], ["as-set-1", "value", 8, up(-16)], ["drag-doubled", "value", Number((8 + (0.25 / 0.75) * 284).toFixed(6)), up(-8)], ["drag-quadrupled", "refused", 292, 114]]);
  // A run with no value at the time is a ring, never a value; the refused pick keeps its reason.
  const none = sweepPlace(model, new Map([["as-set-0", { why: "no state at this time" }]]), { width: 300, height: 120, low: -16, high: 32 });
  assert.deepEqual(none.marks.map((mark) => mark.kind), ["none", "none", "none", "refused"]);
  assert.equal(none.marks[3].why, "An invented check refused this pick: four times the drag is past the range it allows.");
  assert.deepEqual(NEVER.refusedAsRun({ arms: [], pkg }, placed.marks), []);
  // Planted: a refused point given a value as if it were a run is caught.
  const faulty = { ...model, points: model.points.map((point) => (point.refused ? { ...point, refused: null } : point)) };
  assert.deepEqual(NEVER.refusedAsRun({ arms: [], pkg }, sweepPlace(faulty, new Map([...values, ["drag-quadrupled", { value: 0 }]]), { width: 300, height: 120, low: -16, high: 32 }).marks), ["a value mark for drag-quadrupled"]);
  // As a file: the scene the card is made of, with its words, in the light theme.
  const file = svgOf(sweepScene(model, values, { width: 640, theme: THEMES.light, low: -16, high: 32, quantity: { label: "Angular speed", unit: "rad/s" }, time: 0.75 }).scene);
  assert.match(file, />Angular speed \(rad\/s\) against Drag on the part \(pN nm s\), at 0\.75 s</);
  assert.equal((file.match(/class="ch-sweep-mark"/g) ?? []).length, 3);
  assert.equal((file.match(/class="ch-sweep-refused"/g) ?? []).length, 1);
  // Two parameters: a grid of marks, across and up the two parameters, repeats side by side at one place, each mark's
  // fill the value on the viewer's ramp.
  const two = { comparison_id: "grid", kind: "sweep", cases: ["a", "b", "c"], parameter_ids: ["p", "q"] };
  const cases = new Map([["a", { runs: [{ run_id: "a0", label: "A", parameters: { p: 1, q: 10 } }, { run_id: "a1", label: "A again", parameters: { p: 1, q: 10 } }], picks: [] }], ["b", { runs: [{ run_id: "b0", label: "B", parameters: { p: 2, q: 10 } }], picks: [] }], ["c", { runs: [{ run_id: "c0", label: "C", parameters: { p: 2, q: 20 } }], picks: [] }]]);
  const grid = sweepModel({ comparison: two, manifest: { parameters: [{ parameter_id: "p", label: "P", unit: "1" }, { parameter_id: "q", label: "Q", unit: "s" }] }, cases });
  const cells = sweepPlace(grid, new Map([["a0", { value: 0 }], ["a1", { value: 1 }], ["b0", { value: 2 }], ["c0", { value: 4 }]]), { width: 100, height: 100, low: 0, high: 4 });
  assert.deepEqual(cells.marks.map((mark) => [mark.point.run_id, Number(mark.x.toFixed(3)), Number(mark.y.toFixed(3)), mark.fill]), [["a0", 4.5, 92, "#e3eef9"], ["a1", 11.5, 92, "#adc2df"], ["b0", 92, 92, "#7796c5"], ["c0", 92, 8, "#0b3d91"]]);
});

// A field given by a rule, drawn (revision 2.0, step 3: src/lenses/spatial_field.js): the lens on the fixture field-rule
// and two packages made from it (tools/lib/spatial_field_packages.mjs), on a stand-in stage, its numbers held to the
// rule's written down by hand. About 1 s: the fixture is packed with the others, and the lens is opened three times.
test("a field given by a rule: its slice and its level surface cut from the reader's own rule, on one scale from exact ends, never past a box, outside the epochs or blended between them", async () => {
  const BOX = { low: [-64, -64, -16], high: [64, 64, 16] }, minus = (a, b) => a.map((value, n) => value - b[n]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // A plane cut by a box: the box's own edges at z = 0; turned planes, each place on its plane and in the box, in order
  // counter-clockwise seen from the normal; and none where the plane misses the box.
  assert.deepEqual(cutBox(BOX, [0, 0, 0], [0, 0, 1]), [[64, -64, 0], [64, 64, 0], [-64, 64, 0], [-64, -64, 0]]);
  for (const axis of [0, 1, 2])
    for (const turn of [-80, -30, 0, 17, 45, 80]) {
      const normal = sliceNormal(axis, turn), point = [5, -7, 3], polygon = cutBox(BOX, point, normal);
      assert.ok(polygon.length >= 3 && polygon.length <= 6, `${axis} ${turn}`);
      for (const p of polygon) assert.ok(Math.abs(dot(normal, minus(p, point))) < 1e-9 && p.every((value, n) => value >= BOX.low[n] - 1e-9 && value <= BOX.high[n] + 1e-9));
      for (let k = 0; k < polygon.length; k += 1) assert.ok(dot(normal, cross(minus(polygon[(k + 1) % polygon.length], polygon[k]), minus(polygon[(k + 2) % polygon.length], polygon[k]))) > 0);
    }
  assert.equal(cutBox(BOX, [0, 0, 40], [0, 0, 1]), null);
  // A level surface: of a gradient, the plane where it is the value (2 + x/32 = 2.5 at x = 16); of a step, its plane;
  // none for a uniform field or a gradient of zero.
  const rule = { form: "gradient", value: 2, at: [0, 0, 0], gradient: [0.03125, 0, 0], region: { kind: "box", ...BOX } };
  assert.deepEqual(levelOf(rule, 2.5, BOX, "1"), { kind: "level", point: [16, 0, 0], normal: [1, 0, 0], polygon: [[16, 64, -16], [16, 64, 16], [16, -64, 16], [16, -64, -16]] });
  assert.equal(levelOf(rule, 9, BOX, "1").polygon, null); // 2 + x/32 is never 9 in the box
  assert.deepEqual([levelOf({ ...rule, gradient: [0, 0, 0] }, 2, BOX, "1").kind, levelOf({ form: "uniform", value: 2 }, 2, BOX, "1").kind, levelOf({ form: "step", below: 1, above: 3, at: [0, 0, 0], normal: [0.6, -0.8, 0] }, 2, BOX, "1").kind], ["none", "none", "jump"]);
  // The address's words, read and written.
  assert.deepEqual(parseField("level;drawn=slice+level;across=x;at=4.5;turn=20;value=2.5;ends=1:3;of=rising;nonsense"), { id: "level", drawn: ["slice", "level"], axis: 0, at: 4.5, turn: 20, value: 2.5, ends: [1, 3], of: "rising", unknown: ["nonsense"] });
  assert.deepEqual([parseField("level;turn=90").unknown, parseField("level;ends=3:1").unknown, parseField("")], [["turn=90"], ["ends=3:1"], null]);
  // A probe's id carries the place as JavaScript writes its numbers, and reads back as the same 64 bits.
  const awkward = [0.1 + 0.2, 1e-30, -5e-324];
  assert.deepEqual(parseId(fieldId("rising", "level", awkward)), { runId: "rising", fieldId: "level", at: awkward });

  const lens = await viewOf(path.join(packages, "field-rule"));
  const at = async (view, time, side = "at") => {
    view.player.seek(time, side);
    await Promise.all(view.arms.map((arm) => arm.run.prepare(view.timeOf(arm), { side })));
    view.show(true);
  };
  const guests = () => lens.arms.map((arm) => arm.scene.field);
  assert.deepEqual([lens.fields.offered().map((item) => [item.id, item.label, item.unit]), guests()], [[["level", "The level of the medium", "1"]], [null, null]]);
  lens.setField("level;drawn=slice+level;value=2.5");
  await at(lens, 0.25);
  assert.deepEqual([lens.address().field, guests().map((guest) => guest?.epoch?.epoch_id), lens.fields.marks().map((mark) => mark.time)], ["level;drawn=slice+level;value=2.5", ["level", "gradient"], [0.5]]);
  // The rising run's slice is the box cut at z = 0; its level surface the plane x = 16 cut to the box.
  assert.deepEqual(guests()[1].drawn(), { epoch: "gradient", slice: [[64, -64, 0], [64, 64, 0], [-64, 64, 0], [-64, -64, 0]], level: { kind: "level", why: null, polygon: [[16, 64, -16], [16, 64, 16], [16, -64, 16], [16, -64, -16]] } });
  // The scale: the least and the most the rule gives over the region in sight, every epoch of both runs (2 + x/32 over
  // x from -64 to 64; 1 and 3; 2), read at the corners by the reader's call; no place in any box or room gives more.
  const found = lens.fields.found, scale = legendOfView(lens).scale;
  assert.deepEqual([found.low, found.high, scale.ticks.map((tick) => tick.text), scale.label], [0, 4, ["0", "4"], "The level of the medium"]);
  const outside = (ends) => {
    let beyond = 0;
    for (const arm of lens.arms) {
      const field = arm.run.fields.get("level"), room = lens.fields.rooms.get(arm.run);
      for (const epoch of field.epochs)
        for (let k = 0; k < 400; k += 1) {
          const box = epoch.rule.region.kind === "box" ? epoch.rule.region : room, place = [0, 1, 2].map((n) => box.low[n] + ((k * [0.618, 0.414, 0.732][n]) % 1) * (box.high[n] - box.low[n]));
          const value = arm.run.field("level", place, Math.max(epoch.start_s, arm.run.start), "at").value;
          if (value < ends.low || value > ends.high) beyond += 1;
        }
    }
    return beyond;
  };
  assert.equal(outside(found), 0);
  // Planted: ends read at the middle of each box, as a sampling might, are exceeded inside the boxes.
  const middle = { low: Infinity, high: -Infinity };
  for (const arm of lens.arms) for (const epoch of arm.run.fields.get("level").epochs) {
    const box = epoch.rule.region.kind === "box" ? epoch.rule.region : lens.fields.rooms.get(arm.run), value = arm.run.field("level", box.low.map((low, n) => (low + box.high[n]) / 2), Math.max(epoch.start_s, arm.run.start), "at").value;
    (middle.low = Math.min(middle.low, value)), (middle.high = Math.max(middle.high, value));
  }
  assert.ok(outside(middle) > 0);
  // Coloured by the level the bodies met, sampled from the field: one scale, the field's.
  assert.equal(lens.colourChoices().find((choice) => choice.id === "level-met").offered, true);
  await lens.setColour("level-met");
  assert.equal(lens.colouring.scale, lens.fields.scale);
  // Nothing past a box: each place of the rising run's slice lies in its epoch's box. Planted: laid as if the rule held everywhere.
  const pastBox = () => {
    const guest = guests()[1], region = guest.epoch?.rule.region;
    return region?.kind !== "box" ? [] : (guest.drawn().slice ?? []).filter((p) => p.some((value, n) => value < region.low[n] - 1e-9 || value > region.high[n] + 1e-9));
  };
  assert.deepEqual(pastBox(), []);
  const slice = guests()[1].drawings.get("slice"), lay = slice.lay;
  slice.lay = function (epoch = this.guest.epoch) {
    const kept = epoch.rule.region;
    epoch.rule.region = { kind: "everywhere" };
    lay.call(this, epoch);
    epoch.rule.region = kept;
  };
  slice.lay();
  assert.ok(pastBox().length > 0);
  slice.lay = lay;
  slice.lay();
  // The change of epoch at its instant, on the playhead's side, never blended: just before 0.5 s the gradient's rule
  // (form 2), at it the step's (form 3); within an epoch the drawings are not laid again at all.
  await at(lens, 0.5, "before");
  const form = () => slice.uniforms.uSpForm.value;
  assert.deepEqual([guests()[1].epoch.epoch_id, form(), slice.uniforms.uSpA.value], ["gradient", 2, 2]);
  await at(lens, 0.5, "at");
  assert.deepEqual([guests()[1].epoch.epoch_id, form(), slice.uniforms.uSpA.value, slice.uniforms.uSpB.value, guests()[1].drawn().level.kind], ["step", 3, 1, 3, "jump"]);
  let laid = 0;
  const setEpoch = slice.setEpoch;
  slice.setEpoch = function (...args) {
    laid += 1;
    return setEpoch.apply(this, args);
  };
  for (let k = 1; k <= 40; k += 1) await at(lens, 0.5 + k / 100);
  assert.equal(laid, 0);
  // Planted: a picture read on the side before at every time keeps the gradient at 0.5 s.
  const place = guests()[1].place;
  guests()[1].place = function (time, side, origin, scene) {
    return place.call(this, time, "before", origin, scene);
  };
  await at(lens, 0.5, "at");
  assert.notEqual(form(), 3);
  guests()[1].place = place;
  slice.setEpoch = setEpoch;
  // A probe: the reader's value, the place, the epoch and its form, the origin; and the reader's reason where there is none.
  await at(lens, 0.25);
  const facts = (id) => Object.fromEntries(lens.describe(id).facts);
  const probe = facts(fieldId("rising", "level", [40, -48, 0]));
  assert.deepEqual([probe["Its value"], probe["The place"], probe["Its form"], probe["Its origin"]], ["3.25 (as read, in full: 3.25)", "(40, -48, 0) nm, in the field's frame (the world's)", "gradient", "prescribed (fixture): Invented numbers, written as a stated setting would be."]);
  assert.equal(facts(fieldId("rising", "level", [70, 0, 0]))["Its value"], "No value: The place is outside the region of the epoch's rule: the field has none there. The reader's reason: outside_region.");
  // The level met is named with its field wherever it is charted.
  assert.equal(sampledName(lens.arms[1].run, lens.arms[1].run.tracks.get("level-met")), "The level each body met, sampled from The level of the medium");
  lens.dispose();
  // Where no epoch holds the time: the look of no value (form 0). Planted: a field that keeps its last epoch's rule.
  const late = path.join(scratch, "fields");
  writeFieldPackages(path.join(packages, "field-rule"), late, ["late", "unsampled"]);
  const early = await viewOf(path.join(late, "late"));
  early.setField("level");
  await at(early, 0.125);
  const lateSlice = early.arms[1].scene.field.drawings.get("slice");
  assert.deepEqual([early.arms[1].scene.field.epoch, lateSlice.uniforms.uSpForm.value, lateSlice.shown], [null, 0, true]);
  lateSlice.setEpoch(early.arms[1].run.fields.get("level").epochs[0]);
  assert.notEqual(lateSlice.uniforms.uSpForm.value, 0);
  early.dispose();
  // A quantity not sampled from the field does not share its scale, and is not offered while the field is shown.
  const unsampled = await viewOf(path.join(late, "unsampled"));
  unsampled.setField("level");
  assert.deepEqual([unsampled.colourChoices().find((choice) => choice.id === "level-met").offered, sampledName(unsampled.arms[0].run, unsampled.arms[0].run.tracks.get("level-met"))], [false, "The level each body met"]);
  unsampled.dispose();
});

// A field given on a grid, drawn (revision 2.0, step 6: src/lenses/spatial_field_grid.js): the fixture field-grid packed
// with bricks of 4 cells, as the suite packs it, so that its levels and bricks are read; the view's own rule (the shader's,
// on the processor, from the same 32-bit rows) held to the reader's own value at every cell's middle and between, at level
// 0 and level 1, at a saved time and between two; the level surface's march held to the cells' own crossing; the level
// chosen by the picture's size; a volume offered only where the grid is more than one layer deep; the address's words;
// and the field along a body's path held to the reader. The browser check reads the picture itself
// (tools/lib/spatial_grid_rows.mjs). About 1 s: one package of 33 resources is packed, and the lens is opened once (a
// return during a stopped read, about 0.03 s of it, measured on 21 December 2026).
test("a field given on a grid: the view's own rule gives the reader's value at each place, level and time, cells never blended, its level surface along cell faces, its level chosen by size", async () => {
  const gridded = path.join(scratch, "grids", "field-grid");
  assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "field-grid"), gridded, "--brick", "4").status, 0);
  const lens = await viewOf(gridded);
  const at = async (time, side = "at") => {
    lens.player.seek(time, side);
    for (let k = 0; k < 100; k += 1) {
      await Promise.all(lens.arms.map((arm) => arm.run.prepare(lens.timeOf(arm), { side })));
      lens.show(true);
      if (!lens.pending) return;
      await pause(5);
    }
    assert.fail(`the view did not come to rest at ${time} s`);
  };
  // The address's words of a grid, read and written; a rule's reading is as it was.
  assert.deepEqual(parseField("solved-level;drawn=slice+volume;opacity=0.05;factor=2;member=m1;along=body-0"), { id: "solved-level", drawn: ["slice", "volume"], axis: null, at: null, turn: null, value: null, ends: null, of: null, unknown: [], opacity: 0.05, factor: 2, member: "m1", along: "body-0" });
  assert.deepEqual(parseField("solved-level;factor=3;opacity=-1").unknown, ["factor=3", "opacity=-1"]);
  // Opened smoothly between the cells' middles, the view's own (VIEWER_AND_PACKAGER.md, section 19.11): at the face between
  // two cells of the slice the view's rule gives their own values blended half and half (never past them); then each
  // cell's own, as this test was written for (`between=cells`). Planted: the smooth way said and the mosaic drawn.
  lens.setField("solved-level;drawn=slice+volume");
  await at(0.25);
  {
    const smooth = lens.arms[0].scene.field.source, own = (place) => lens.arms[0].run.field("solved-level", place, 0.25, "at", { level: 0 }).value;
    const blendedAt = () => [[-40, -10, 0], [0, -10, 0], [-20, 10, 0]].filter((place) => {
      const a = own([place[0] - 5, place[1], 0]), b = own([place[0] + 5, place[1], 0]), mine = smooth.valueAt(place);
      return a !== undefined && b !== undefined && a !== b && Math.abs(mine - (a + b) / 2) <= 1e-4 * Math.abs(b - a) + 1e-6;
    }).length;
    assert.ok(smooth.smooth && blendedAt() >= 2, `blended at ${blendedAt()} faces`);
    assert.ok(lens.chrome().legend.note.text.some((line) => line.startsWith("Between the cells' middles the slice and the volume are blended from the cells about each place: the picture's own")));
    smooth.keptMode = smooth.modeFor;
    smooth.modeFor = (grid) => (grid.values_at === "cell" ? 0 : smooth.keptMode(grid));
    lens.show(true);
    assert.equal(blendedAt(), 0, "planted: the mosaic drawn, found");
    smooth.modeFor = smooth.keptMode;
    delete smooth.keptMode;
  }
  // Who blends the values the volume's march meets (GridSource.cardBlends): the shader by hand, or the graphics card's own
  // filter, one read for eight. The card only where the renderer met filters 32-bit values, the way drawn blends and every
  // cell of the rows drawn has a value; the texture's filter and the shader's way change together, asked once for each
  // renderer and again after a lost context is restored. Planted: a row's missing values not looked for, found.
  {
    const run = lens.arms[0].run, source = lens.arms[0].scene.field.source, u = source.uniforms, asked = [];
    const linear = 1006, nearest = 1003, filterOf = () => source.textures[source.slotA].texture.magFilter;
    const extensions = (has) => ({ has: (name) => (asked.push(name), has) }), able = { extensions: extensions(true) };
    const now = () => [u.uSpGridCard.value, filterOf()], reread = () => ((source.key = null), source.textures.forEach((held) => held && (held.rowKey = null)), lens.show(true), now());
    assert.deepEqual(now(), [0, nearest], "no renderer met: blended by hand");
    source.meet({ extensions: extensions(false) });
    assert.deepEqual([...now(), ...reread()], [0, nearest, 0, nearest], "a card that does not filter 32-bit values: by hand");
    const sent = source.textures[source.slotA].texture.version;
    source.meet(able);
    source.meet(able);
    assert.deepEqual([...now(), source.textures[source.slotA].texture.version - sent, asked], [0, linear, 1, ["OES_texture_float_linear", "OES_texture_float_linear"]], "cells with no value: by hand still, the filter given with its values once, and each renderer asked once");
    source.allGiven = () => true;
    assert.equal(reread()[0], 1, "planted: a row's missing values not looked for, found");
    delete source.allGiven;
    assert.equal(reread()[0], 0);
    // Every cell given a value (the mask kept, nothing missing under it): the card's, but in the ways that blend nothing.
    const fieldRow = run.fieldRow;
    run.fieldRow = (id, segment, row, more) => fieldRow.call(run, id, segment, row, { ...more, none: 0 });
    assert.deepEqual(reread(), [1, linear], "every cell with a value: the card's");
    const ways = Object.fromEntries(Object.entries(MODES).map(([name, mode]) => ((u.uSpGridMode.value = mode), [name, source.cardBlends()])));
    assert.deepEqual(ways, { cell: false, nearest: false, linear: true, smooth: true });
    source.smooth = false;
    lens.show(true);
    assert.equal(u.uSpGridCard.value, 0, "each cell its own value: nothing blended");
    source.smooth = true;
    lens.show(true);
    // Between two saved times both rows count; a context lost and restored gives the renderer new extensions: asked again.
    u.uSpGridTwo.value = 1;
    source.slotB = 1 - source.slotA;
    source.textures[source.slotB] = { ...source.textures[source.slotA], whole: false };
    assert.equal(source.cardBlends(), false, "the later row with a missing value: by hand");
    source.textures[source.slotB] = null;
    source.slotB = source.slotA;
    u.uSpGridTwo.value = 0;
    able.extensions = extensions(false);
    source.meet(able);
    assert.deepEqual(now(), [0, nearest], "a restored context that no longer filters: by hand, at once");
    able.extensions = extensions(true);
    source.meet(able);
    assert.deepEqual(now(), [1, linear]);
    source.forget();
    assert.equal(u.uSpGridCard.value, 0, "no row held: nothing for the card to blend");
    run.fieldRow = fieldRow;
    source.meet(null);
    assert.deepEqual(reread(), [0, nearest], "as before any renderer was met");
  }
  // The line under the field's scale (VIEWER_AND_PACKAGER.md, section 19.12): what the picture is of while it is not the
  // time shown's, said in view; nothing once it is. Each state of the source, as the page reads it.
  {
    const source = lens.arms[0].scene.field.source, kept = source.state;
    const said = (state) => ((source.state = state), fieldStatus(lens));
    assert.equal(said({ status: "drawn" }), null);
    assert.equal(said({ status: "drawn", stale: true, heldAt: 0.25, heldSide: "at", why: "reading" }), "Shown as at 0.25 s: the time shown is being read");
    assert.equal(said({ status: "drawn", stale: true, heldAt: 0.25, heldSide: "at", why: "checking" }), "Shown as at 0.25 s: the time shown is being checked");
    assert.equal(said({ status: "loading", why: "checking" }), "Being checked: drawn once the run's check holds it");
    assert.equal(said({ status: "loading" }), "Being read");
    source.state = kept;
    assert.equal(lens.chrome().legend.scale.status ?? null, fieldStatus(lens));
  }
  lens.setField("solved-level;drawn=slice+volume;between=cells");
  await at(0.25);
  const arm = lens.arms[0], run = arm.run, guest = arm.scene.field, source = guest.source;
  // A volume's own opacity (VIEWER_AND_PACKAGER.md, section 19.11): two over the box's thinnest side, so that a line across
  // that side is about 86% opaque, whatever the box's shape; the legend says what it is chosen by. On this grid, and on a
  // chamber 56 by 40 by 10 um (in nm) as a demonstration's: looked down through, 86% opaque, where the diagonal's rule left
  // it about a quarter (planted, found).
  {
    const across = (opacity, length) => 1 - Math.exp(-opacity * length);
    const solved = run.fields.get("solved-level"), thinnest = lens.fields.thinnestOf(solved);
    assert.ok(thinnest > 0 && Math.abs(across(lens.fields.opacityFor(solved), thinnest) - (1 - Math.exp(-2))) < 0.005, JSON.stringify({ thinnest, opacity: lens.fields.opacityFor(solved) }));
    const chamber = { epochs: [{ grid: { values_at: "cell", shape: [56, 40, 10], spacing: [1000, 1000, 1000], low: [0, 0, 0] } }] };
    assert.equal(lens.fields.thinnestOf(chamber), 10000);
    assert.equal(lens.fields.opacityFor(chamber), 2e-4);
    const seenThrough = () => across(lens.fields.opacityFor(chamber), 10000) > 0.86;
    assert.ok(seenThrough());
    // Planted: the rule before, two over the box's diagonal: looked down through the chamber, about a quarter opaque.
    const own = lens.fields.opacityFor;
    lens.fields.opacityFor = function (field) {
      const grid = field.epochs.find((epoch) => epoch.grid).grid;
      return Number((2 / Math.hypot(...grid.shape.map((n, a) => n * grid.spacing[a]))).toPrecision(3));
    };
    assert.equal(seenThrough(), false, "planted: the diagonal's rule, found");
    lens.fields.opacityFor = own;
    assert.ok(lens.chrome().legend.note.text.some((line) => line.includes(`Unless the visitor sets it, it is two over the box's thinnest side, `)), "the legend says what the volume's own opacity is chosen by");
  }
  // Cells in a cloud (VIEWER_AND_PACKAGER.md, section 20.3): the cloud drawn after every body's glass; the water's box
  // with it, its twelve edges thin (over the cloud) and its floor a faint plane on the box's least z, under every glass;
  // the legend says what lies in the volume is seen in it, held light. Planted: the floor put on the box's top, found.
  {
    const volume = guest.drawings.get("volume"), u = volume.box.uniforms, low = u.uSpBoxLow.value, high = u.uSpBoxHigh.value;
    volume.edges.geometry.computeBoundingBox();
    const edges = volume.edges.geometry.boundingBox, floorAt = () => { const p = volume.floor.geometry.attributes.position; return [...Array(p.count).keys()].every((k) => Math.abs(p.getZ(k) - low.z) < 1e-3); };
    assert.ok(volume.mesh.renderOrder === CLOUD_ORDER && volume.edges.parent === volume.mesh && volume.floor.parent === volume.mesh, "the cloud after the glass, its box with it");
    assert.ok(volume.edges.geometry.attributes.position.count === 24 && edges.min.distanceTo(low) < 1e-3 && edges.max.distanceTo(high) < 1e-3 && volume.edges.userData.thin, `twelve edges on the box, over the cloud: ${JSON.stringify({ n: volume.edges.geometry.attributes.position.count, edges, low, high })}`);
    assert.ok(floorAt() && volume.floor.renderOrder < 6 && volume.floor.material.transparent && !volume.floor.material.depthWrite, "a faint floor on the least z, under the glass");
    assert.ok(lens.chrome().legend.note.text.some((line) => line.startsWith("What lies in the volume is seen in it: the cloud in front of a body, a slice or a level surface is held light, at most 35% of it")), "the legend says so");
    volume.floor.geometry.translate(0, 0, high.z - low.z);
    assert.equal(floorAt(), false, "planted: the floor on the top, found");
    volume.floor.geometry.translate(0, 0, low.z - high.z);
  }
  // Water that clears (VIEWER_AND_PACKAGER.md, section 20.10). The opening rule: a field high over at least three quarters
  // of its first saved row starts full (the 4th power); any other is drawn to the 2nd, said to start as a ramp where at
  // least a quarter of it is high and as a patch below that; one at nothing starts full, a row of no value leaves the 4th;
  // cells with no value are not counted. Planted: the full bound put back at a half, found on a ramp (a level rising evenly
  // across the box, as a gradient's first row is: about half of it high), which then opens at the 4th power. Thin water:
  // 1 from the whole box, down to its floor close up, less over a body. The volume waits for the rule; the scale is the
  // water's amber; the power is the visitor's where set, in the address and the legend, and back to the rule's.
  {
    const full = Float32Array.from({ length: 100 }, (_, k) => (k < 80 ? 1000 : 10)), third = Float32Array.from({ length: 99 }, (_, k) => (k < 33 ? 900 : 5)), patch = Float32Array.from({ length: 100 }, (_, k) => (k < 10 ? 900 : 5)), holed = Float32Array.from(full, (v, k) => (k >= 80 ? NONE : v));
    const even = Float32Array.from({ length: 100 }, (_, k) => 20 + (980 * k) / 99); // a ramp from 20 to 1000
    const opens = (values) => [waterOpening(values).starts, waterOpening(values).power];
    assert.deepEqual([...opens(full), ...opens(third), ...opens(even), ...opens(patch), ...opens(new Float32Array(9)), waterOpening([]).power, waterOpening(holed).share], ["full", 4, "ramp", 2, "ramp", 2, "patch", 2, "nothing", 4, 4, 1]);
    assert.ok(waterOpening(even).share > 0.5 && waterOpening(even).share < WATER.opening.full && waterOpening(patch).share < WATER.opening.ramp && WATER.opening.ramp <= waterOpening(third).share, JSON.stringify([full, third, even, patch].map((values) => waterOpening(values).share)));
    const bound = (values, at) => (waterOpening(values).share >= at ? WATER.powers.full : WATER.powers.ramp);
    assert.deepEqual([bound(even, WATER.opening.full), bound(even, 0.5)], [2, 4], "planted: the full bound put back at a half opens the ramp at the 4th power, found");
    const [whole, close, closest] = [1.4, 0.5, 0.01].map(thinWater);
    assert.ok(whole.near === 1 && whole.overBody === OVER_BODY && close.near < 1 && close.near > WATER.near.floor && close.overBody < OVER_BODY && closest.near === WATER.near.floor, JSON.stringify({ whole, close, closest }));
    // Close up, no line of sight more than `most` of water: 0.98 from the whole box, about 64% at the closest.
    assert.ok(whole.most === 0.98 && close.most < 0.98 && close.most > closest.most && Math.abs(closest.most - 0.638) < 1e-9, JSON.stringify({ whole, close, closest }));
    const volume = guest.drawings.get("volume"), u = volume.box.uniforms;
    assert.deepEqual(lens.fields.scale.legend.gradient.match(/#[0-9a-f]{6}/gi)?.map((hex) => hex.toLowerCase()) ?? lens.fields.scale.legend.gradient, WATER.stops.light, "the field's scale is the water's amber");
    const opening = guest.opening;
    guest.opening = null;
    volume.lay();
    assert.equal(u.uSpLoading.value, 1, "the volume waits for how the field starts");
    guest.opening = { status: "read", ...waterOpening(third), level: 0, factor: 1 };
    volume.lay();
    assert.deepEqual([u.uSpLoading.value, u.uSpPower.value], [0, 2]);
    lens.setFieldPower(1);
    assert.deepEqual([u.uSpPower.value, lens.address().field.includes("power=1"), lens.chrome().legend.note.text.some((line) => line.startsWith("The water is drawn as opaque as its level to the power 1,") && line.includes("The power is the visitor's"))], [1, true, true]);
    assert.equal(parseField("solved-level;drawn=volume;power=3").power, 3);
    lens.setFieldPower(null);
    assert.equal(u.uSpPower.value, 2);
    assert.ok(lens.chrome().legend.note.text.some((line) => line.includes("for a field that starts as a ramp: 33% of its first saved row")), "the legend says why the power");
    guest.opening = { status: "read", ...waterOpening(patch), level: 0, factor: 1 };
    volume.lay();
    assert.ok(u.uSpPower.value === 2 && lens.chrome().legend.note.text.some((line) => line.includes("for a field that starts as a patch: 10% of its first saved row")), "a patch said as a patch");
    assert.ok(lens.chrome().legend.items.some((item) => item.swatch === "sp-field-water" && item.label.startsWith("Water that clears")) && !lens.chrome().legend.items.some((item) => item.swatch === "sp-field-volume" || item.swatch === "sp-field-slice"), "the keys take the water's amber");
    guest.opening = opening;
    volume.lay();
    // No hole blended in (item 8): the rule the march and the slice share (gridRule, the shader's spGridSmooth), between
    // the cells' middles about a cell with no value, never lends its stand-in to a neighbour: every place takes a value
    // between the valid cells' own, or none in the hole itself. Planted: the stand-in fetched as a number, found.
    const box = { low: [0, 0, 0], size: [4, 4, 4] }, cells = Float32Array.from({ length: 64 }, (_, k) => 10 + (k % 7)), hole = 2 + 4 * (2 + 4 * 2);
    cells[hole] = NONE;
    const at = (strict) => (c) => { const k = c[0] + 4 * (c[1] + 4 * c[2]), v = cells[k]; return strict && v < -1e38 ? null : v; };
    const around = [];
    for (let x = 1.05; x < 3.95; x += 0.3) for (let y = 1.05; y < 3.95; y += 0.3) around.push(gridRule([x, y, 2.5], MODES.smooth, box, at(true)));
    assert.ok(around.every((v) => v === null || (v >= 10 && v <= 16)) && around.includes(null), "a hole stays a hole, its stand-in lent to none");
    const lent = [];
    for (let x = 1.05; x < 3.95; x += 0.3) lent.push(gridRule([x, 2.5, 2.5], MODES.smooth, box, at(false)));
    assert.ok(lent.some((v) => v !== null && v < 10), "planted: the stand-in blended in, found");
  }
  // A field's read never holds the bodies (VIEWER_AND_PACKAGER.md, section 18.9): its rows let go and their reads made
  // slow, a later time is placed at once, its bodies' rows read, while the field shows the picture drawn at 0.25 s, said so.
  {
    const files = new Set(run.fieldNeeds("solved-level", 0.375, { side: "at", level: 0, box: null }).resources);
    const budget = run.store.budget;
    run.releaseField("solved-level", { budget: 0 });
    run.releaseField("solved-level", { budget });
    run.store.delay = (name) => (files.has(name) ? pause(200) : null);
    // The page's legend, as the page draws it each time the view asks for the legend or the chrome (never left stale).
    let drawn = NEVER.legendWords(lens);
    const draw = () => (drawn = NEVER.legendWords(lens));
    Object.assign(lens, { onLegend: draw, onChrome: draw, onChromeSoon: draw });
    lens.player.seek(0.375, "at");
    await Promise.all(lens.arms.map((one) => one.run.prepare(lens.timeOf(one), { side: "at" })));
    lens.show(true);
    await pause(0);
    assert.ok(/Shown as at an earlier time/.test(drawn) && NEVER.legendStale(lens, drawn).length === 0, drawn.slice(0, 300));
    const meanwhile = guest.drawn().grid;
    assert.deepEqual([lens.waiting, lens.shown.time, meanwhile.status, meanwhile.stale, meanwhile.heldAt, meanwhile.why, lens.pending], [false, 0.375, "drawn", true, 0.25, "reading", true], "placed at once while the field's rows are read, the field shown as at 0.25 s, and not at rest");
    while (lens.pending) (await pause(20), lens.show(true));
    await pause(0);
    assert.ok(!/Shown as at an earlier time/.test(drawn) && NEVER.legendStale(lens, drawn).length === 0, "the legend follows once read");
    assert.deepEqual([guest.drawn().grid.status, guest.drawn().grid.stale], ["drawn", false], "once read, drawn at the time shown");
    await at(0.25);
    // Planted: a guest that tells no one its words changed; once read, the legend drawn still says the picture is of an
    // earlier time, and the rule finds it.
    run.releaseField("solved-level", { budget: 0 });
    run.releaseField("solved-level", { budget });
    lens.player.seek(0.375, "at");
    await Promise.all(lens.arms.map((one) => one.run.prepare(lens.timeOf(one), { side: "at" })));
    lens.show(true);
    await pause(0);
    const said = guest.onSaid;
    guest.onSaid = () => {};
    while (lens.pending) (await pause(20), lens.show(true));
    await pause(0);
    const planted = NEVER.legendStale(lens, drawn);
    guest.onSaid = said;
    run.store.delay = null;
    Object.assign(lens, { onLegend: null, onChrome: null, onChromeSoon: null });
    assert.ok(planted.length > 0 && /Shown as at an earlier time/.test(drawn), "planted: the legend left stale is found");
    await at(0.25);
  }
  // Seeking back during a read (finding 9 of the review of 20 December 2026), through the page's own frames: at rest at
  // 0 s; the playhead at 0.25 s, its saved row's read under way (held back at the store, its `delay`); a jump to 1 s
  // (the read stopped, 1 s to follow, its row held back too) and a return to 0.25 s at once. The stopped read ends with
  // 0.25 s's row held: the page is told to draw again at once, 1 s is never asked of the reader, and 0.25 s is drawn.
  // Planted: the stopped read's want taken as being read, as it was: 1 s read after it, and the page told nothing until
  // that read ends; found.
  {
    const saved = (time) => {
      const wanted = source.want(guest.epoch, time, "at");
      const need = () => run.fieldNeeds("solved-level", time, { side: "at", level: wanted.level, box: wanted.box });
      return { key: wanted.key, names: need().resources, held: () => need().bytes === 0 };
    };
    const shut = new Map(), tells = lens.guestRead, prepares = run.prepareField;
    run.store.delay = (name) => shut.get(name)?.promise;
    const go = async (time) => {
      lens.player.seek(time, "at");
      await Promise.all(lens.arms.map((one) => one.run.prepare(lens.timeOf(one), { side: "at" })));
      lens.show(true);
    };
    const back = async (planted) => {
      if (planted)
        source.request = function (wanted) {
          return wanted.status === "grid" && this.reading?.key === wanted.key ? this.reading.promise : Object.getPrototypeOf(this).request.call(this, wanted);
        };
      await at(0);
      const own = saved(0.25), other = saved(1);
      // Each time's own row (the times' rows both share are left held).
      const ownRows = own.names.filter((name) => !other.names.includes(name)), otherRows = other.names.filter((name) => !own.names.includes(name));
      for (const name of [...ownRows, ...otherRows]) (run.store.release(name), shut.set(name, Promise.withResolvers()));
      const letIn = (names) => names.forEach((name) => (shut.get(name)?.resolve(), shut.delete(name)));
      await go(0.25);
      for (let k = 0; k < 200 && !ownRows.some((name) => run.store.loading.has(name)); k += 1) await pause(2);
      await go(1);
      const stopped = Boolean(source.reading?.stop.signal.aborted) && source.after?.key === other.key;
      await go(0.25);
      let told = 0;
      const asked = [];
      lens.guestRead = (...args) => ((told += 1), tells.apply(lens, args));
      run.prepareField = (...args) => (asked.push(args[1]), prepares.apply(run, args));
      letIn(ownRows);
      // The stopped read has ended with 0.25 s's row held: told to draw again, or the read of 1 s begun after it.
      const held = own.held;
      for (let k = 0; k < 400 && !(held() && (told > 0 || source.reading?.key === other.key)); k += 1) await pause(2);
      await pause(5);
      const found = { stopped, held: held(), told, later: asked.filter((time) => time === 1).length };
      letIn(otherRows);
      for (let k = 0; k < 400 && source.reading; k += 1) await pause(2);
      lens.guestRead = tells;
      run.prepareField = prepares;
      delete source.request;
      await at(0.25);
      Object.assign(found, { drawn: source.state.status, stale: Boolean(source.state.stale), own: source.key === own.key, lastRead: source.lastRead?.key === other.key ? 1 : 0.25 });
      return found;
    };
    const mended = await back(false), planted = await back(true);
    run.store.delay = null;
    assert.ok(mended.stopped && mended.held && mended.told > 0 && mended.later === 0 && mended.drawn === "drawn" && !mended.stale && mended.own && mended.lastRead === 0.25, JSON.stringify(mended));
    assert.ok(planted.stopped && planted.held && planted.told === 0 && planted.later === 1 && planted.lastRead === 1, `planted: the stopped read's want taken as being read, found (${JSON.stringify(planted)})`);
  }
  // The rows the playhead comes to next, read before it does (RowsAhead): at 0.3 s of a play, the rows of 0.75 s and 1 s
  // and, past the end, of 0 s, with its own; at rest, those either side. Nobody is told of them, and the page is at rest
  // once its own are there. Planted: none asked for ahead, as until 1 January 2027.
  {
    const saved = (time) => {
      const wanted = source.want(guest.epoch, time, "at"), need = run.fieldNeeds("solved-level", time, { side: "at", level: wanted.level, box: wanted.box });
      return { names: need.resources, held: () => need.bytes === 0 };
    };
    const comes = async (time, playing, planted) => {
      await at(time);
      for (const one of [0, 0.25, 0.5, 0.75, 1]) for (const name of saved(one).names) if (!saved(time).names.includes(name)) run.store.release(name);
      for (let k = 0; k < 20; k += 1) await pause(2); // what the seek itself asked for either side has come
      for (const one of [0, 0.25, 0.5, 0.75, 1]) for (const name of saved(one).names) if (!saved(time).names.includes(name)) run.store.release(name);
      Object.assign(lens.player, { playing, speed: 1 });
      source.ahead.stop();
      if (planted) source.ahead.read = () => {};
      let told = 0;
      const tells = lens.guestRead;
      lens.guestRead = () => (told += 1);
      lens.show();
      const busy = lens.fields.busy;
      for (let k = 0; k < 200 && source.ahead.coming.size; k += 1) await pause(2);
      lens.guestRead = tells;
      lens.player.playing = false;
      delete source.ahead.read;
      return [[0, 0.25, 0.5, 0.75, 1].filter((one) => saved(one).held()), told, busy];
    };
    assert.deepEqual([await comes(0.3, true), await comes(0.3, true, true)], [[[0, 0.25, 0.5, 0.75, 1], 0, false], [[0.25, 0.5], 0, false]], "a play; planted, found");
    assert.deepEqual([await comes(0.5, false), await comes(0, false)], [[[0.25, 0.5, 0.75, 1], 0, false], [[0, 0.25, 0.5], 0, false]], "at rest");
    await at(0.25);
  }
  assert.deepEqual([lens.address().field, source.levels, source.factors, guest.drawn().grid.status, guest.drawn().grid.factor, lens.fields.volumeOffered()], ["solved-level;drawn=slice+volume;between=cells", 3, [1, 2, 4], "drawn", 1, true]);
  // Every cell's middle and four places in each cell, at level 0 and at level 1, at a saved time and between two: the
  // view's rule gives the reader's own value in 32 bits, and none where the reader gives none.
  const f32 = (value) => Math.fround(value);
  const places = [];
  for (let i = 0; i < 10; i += 1) for (let j = 0; j < 7; j += 1) for (let k = 0; k < 5; k += 1) for (const d of [[0, 0, 0], [-4, 3, 2], [4, -3, -2]]) places.push([-45 + 10 * i + d[0], -30 + 10 * j + d[1], -20 + 10 * k + d[2]]);
  const disagree = (time, level) => {
    const out = [];
    for (const place of places) {
      const found = run.field("solved-level", place, time, "at", { level }), mine = source.valueAt(place);
      const wanted = found.value === undefined ? null : found.status === "interpolated" ? null : f32(found.value);
      if (found.value === undefined ? mine !== null : found.status === "interpolated" ? Math.abs(mine - found.value) > 1e-6 * Math.abs(found.value) : mine !== wanted) out.push({ place, found: found.value ?? found.why, mine });
    }
    return out;
  };
  assert.deepEqual(disagree(0.25, 0), []);
  await at(0.375);
  assert.deepEqual([guest.drawn().grid.how, guest.drawn().grid.u, disagree(0.375, 0)], ["interpolated", 0.5, []]);
  // On to the next pair of saved times: the row the card holds (0.5 s's) is kept, now the earlier, and only 0.75 s's read.
  let rowsRead = 0;
  const readRow = run.fieldRow;
  run.fieldRow = (...args) => ((rowsRead += 1), readRow.apply(run, args));
  await at(0.625);
  run.fieldRow = readRow;
  assert.deepEqual([rowsRead, source.slotA, source.slotB, disagree(0.625, 0)], [1, 1, 0, []]);
  lens.setFieldFactor(2);
  await at(0.25);
  assert.deepEqual([guest.drawn().grid.factor, disagree(0.25, 1), lens.fields.found.low, lens.fields.found.high], [2, [], run.fieldRange("solved-level", { level: 0 }).low, run.fieldRange("solved-level", { level: 0 }).high]);
  lens.setFieldFactor(null);
  // The level chosen by the picture's size: a grid that spans a few pixels is read at its coarsest level.
  source.pixels = 0.01;
  source.levelAsked = null;
  assert.equal(source.levelFound(guest.epoch.grid, guest.epoch, 0.25, "at"), 2);
  source.pixels = 10;
  assert.equal(source.levelFound(guest.epoch.grid, guest.epoch, 0.25, "at"), 0);
  // The picture's pixels to one of the run's units, as the guest is told them by its scene (FieldGuest.fit): the scene's
  // pixels to one of the picture's units at the scene's scale. A grid ten pixels to a unit of the picture, drawn at a
  // thousandth of its size, spans a hundredth of a pixel to a unit of its run: read at its coarsest level. (Turned on 11
  // December 2026: the scale was left out, and such a grid was read at its finest; planted, so it reads 0 again.)
  guest.fit({ pixelsPerUnit: () => 10, scale: 0.001 });
  source.levelAsked = null;
  assert.deepEqual([source.pixels, source.levelFound(guest.epoch.grid, guest.epoch, 0.25, "at")], [0.01, 2]);
  guest.fit({ pixelsPerUnit: () => 10 }); // planted: a scene that gives no scale, as the guest took it before
  source.levelAsked = null;
  assert.deepEqual([source.pixels, source.levelFound(guest.epoch.grid, guest.epoch, 0.25, "at")], [10, 0]);
  source.pixels = 10;
  // Over the reader's budget (lowered here to 1,000 bytes): a coarser level, and the legend says which and why.
  source.budget = 1000;
  const over = source.levelFound(guest.epoch.grid, guest.epoch, 0.25, "at");
  assert.ok(over > 0 && source.over?.factor === 1 && source.over.budget === 1000, JSON.stringify(source.over));
  assert.match(levelNote(guest.epoch.grid, source.factors[over], source.over), /chosen by the picture's size on the screen and the reader's budget \(level 0 would read [0-9.e-]+ MiB, past its [0-9.e-]+ MiB\)\.$/);
  source.budget = BUDGET;
  source.over = null;
  // Cells never blended: planted, the rule for linear nodes given to cells, the view's rule disagrees with the reader.
  await at(0.25);
  source.uniforms.uSpGridMode.value = 2;
  assert.ok(disagree(0.25, 0).length > 100);
  source.uniforms.uSpGridMode.value = 0;
  assert.deepEqual(disagree(0.25, 0), []);
  // The level surface along cell faces: a ray along x through a row of cells meets the level first on the face between
  // the first two cells, along the row, whose values lie on either side of it; nowhere for a level no cell crosses.
  const level = 1.3, row = [-10, -20], marchedAt = (value) => marchLevel(source, [-80, ...row], [1, 0, 0], value, gridBox(guest.epoch.grid));
  const cells = Array.from({ length: 10 }, (_, i) => source.valueAt([-45 + 10 * i, ...row]));
  const first = cells.findIndex((value, i) => i > 0 && value !== null && cells[i - 1] !== null && (cells[i - 1] <= level) !== (value <= level));
  assert.ok(first > 0);
  near(marchedAt(level), [-50 + 10 * first, ...row], 1e-9);
  assert.equal(marchedAt(1e6), null);
  // A volume is offered only where a grid is more than one layer deep along every axis.
  const shape = guest.epoch.grid.shape;
  guest.epoch.grid.shape = [10, 7, 1];
  assert.equal(lens.fields.volumeOffered(), false);
  guest.epoch.grid.shape = shape;
  // The field along a body's path, worked out by the viewer: the reader's own value at each saved time at the body's place.
  const worked = await workedAlong(lens, arm, run.fields.get("solved-level"), "body-2");
  const reader = Array.from(worked.series.t, (time) => run.field("solved-level", lens.inspector.find("spatial:solved:body-2").place(time, "at").at, time, "at", { level: 0 }).value ?? null);
  assert.deepEqual([worked.series.sampleOnly, Array.from(worked.series.v).map((value, k) => (worked.series.ok[k] ? value : null))], [true, reader]);
  // While the run's whole check runs (VIEWER_AND_PACKAGER.md, section 19.12; the check's say stood in for: a lens with no
  // stage holds nothing back): the playhead's rows not held, the newest saved row at or before it the check holds is drawn
  // as saved, each value the reader's own at that time, said with it and "being checked"; the look of loading only where
  // it holds none. Planted: the row behind left out (the picture drawn last, 0 s's, stands).
  {
    const checks = lens.checks, upTo = { time: 0 };
    const checking = (time) => ((upTo.time = time), (checks.behind = new WeakMap()));
    checks.held = (one, field, time) => time <= upTo.time + 1e-9;
    checking(0);
    await at(0);
    checking(0.5);
    await at(0.875);
    const shown = guest.drawn().grid;
    assert.deepEqual([shown.status, shown.stale, shown.why, shown.heldAt, lens.shown.time, disagree(0.5, 0), lens.chrome().legend.scale.status], ["drawn", true, "checking", 0.5, 0.875, [], "Shown as at 0.5 s: the time shown is being checked"]);
    checking(-1);
    source.forget();
    await at(0.875);
    assert.deepEqual([guest.drawn().grid.status, guest.drawn().grid.why, lens.chrome().legend.scale.status], ["loading", "checking", "Being checked: drawn once the run's check holds it"]);
    checking(0);
    await at(0);
    checking(0.5);
    source.behind = () => null;
    await at(0.875);
    assert.equal(guest.drawn().grid.heldAt, 0, "planted: the row behind the playhead left out, found");
    delete source.behind;
    delete checks.held;
    checks.behind = new WeakMap();
    await at(0.25);
  }
  // The rows a check is asked to hold first while the page plays (RunChecks.firstWants, aheadOf): after the playhead's own,
  // rows ahead of it, each one the playhead reaches later than the check, at its pace, holds it, by half as much again; as
  // many as the check holds in two seconds; at rest, the times either side as before. Planted: the rows at rest asked while
  // the page plays (the first row ahead one the playhead reaches before the check holds it).
  {
    const times = Float64Array.from({ length: 241 }, (_, k) => k * 0.125);
    const reachedAfter = (plan, now, own = 2) => {
      for (let j = 0; j < plan.count && plan.from + j * plan.stride < times.length; j += 1) if (times[plan.from + j * plan.stride] - now < plan.speed * plan.perRow * (own + 1 + j) * 1.5 - 1e-9) return false;
      return true;
    };
    const slow = aheadOf(times, 9.3, { speed: 1, perRow: 0.135 }), quick = aheadOf(times, 9.3, { speed: 1, perRow: 0.01 }), slowed = aheadOf(times, 9.3, { speed: 0.125, perRow: 0.135 });
    assert.deepEqual([slow.stride, slow.count, times[slow.from], quick.stride, quick.count, slowed.stride], [2, 16, 10, 1, 256, 1]);
    assert.ok([slow, quick, slowed].every((plan) => plan.from % plan.stride === 0 && reachedAfter(plan, 9.3)));
    assert.equal(aheadOf(times, 9.3, { speed: 1 }).perRow, FIRST_PER_ROW);
    const runOf = { fieldTimes: () => ({ status: "times", times, segments: [{ segment: "s0", rows: 241 }] }) }, shown = { fieldId: "f", time: 9.3, side: "at" };
    // A volume whose water follows how the field starts (section 20.10): its first saved row is asked right after the
    // playhead's own, at rest and while playing; drawn as a slice alone, it is not.
    const drawnWas = lens.fields.drawn;
    lens.fields.drawn = new Set(["volume"]);
    assert.deepEqual(lens.checks.firstWants(runOf, shown).map((want) => want.time).slice(0, 2), [9.3, 0], "the first saved row asked right after the playhead's");
    lens.fields.drawn = new Set(["slice"]);
    const speedWas = lens.player.speed;
    lens.player.playing = true;
    lens.player.speed = 1;
    const playing = lens.checks.firstWants(runOf, shown).map((want) => want.time);
    lens.player.playing = false;
    lens.player.speed = speedWas;
    const resting = lens.checks.firstWants(runOf, shown).map((want) => want.time);
    // The playhead's own; the rows ahead (from 10.5 s, every third, eight); then the lattice's rows between the playhead
    // and them, nearest first (9.375, 9.75 and 10.125 s), so that a row still being held as the playhead nears it stays asked.
    const plan = aheadOf(times, 9.3, { speed: 1 });
    assert.deepEqual([playing[0], playing.length, playing[1], playing.slice(1 + plan.count), resting], [9.3, 1 + plan.count + 3, 10.5, [9.375, 9.75, 10.125], [9.3, 9.375, 9.25]]);
    const atRestPlayed = { from: 75, stride: 1, count: 2, perRow: FIRST_PER_ROW, speed: 1 };
    assert.equal(reachedAfter(atRestPlayed, 9.3), false, "planted: the rows at rest asked while the page plays, found");
    lens.fields.drawn = drawnWas;
  }
  // The order of the page's work (RunChecks.turn and files, section 18.29): a check stands while the whole cells are being
  // built, goes on once they are shown, and ends its standing where it is let go; it stands while the server has had too many
  // requests too, but not for the rows shown; where no frame ever shows the cells it goes on by itself; and it asks for one file
  // at a time while the picture waits for its own.
  {
    const view = { stage: {}, bodies: { forming: true }, fields: { busy: false }, fetches: { told: false, crowded: false }, waiting: null }, checks = new RunChecks(view);
    const formsWas = RunChecks.forms, held = new Set([1]), run = { check: { state: "checking" }, fieldRowsHeld: (id, time) => held.has(time) };
    const entry = { run, token: checks.token, check: run.check, state: "checking", wants: [{ fieldId: "f", time: 1, side: "at" }, { fieldId: "f", time: 2, side: "at" }] };
    checks.entries.set(run, entry);
    const stood = async (change, back) => {
      let over = false;
      const turn = checks.turn(entry)?.then(() => (over = true));
      await pause(20);
      const before = over;
      change();
      await Promise.race([turn, pause(600)]);
      back?.();
      return [Boolean(turn), before, over];
    };
    try {
      assert.deepEqual(await stood(() => (view.bodies.forming = false)), [true, false, true], "until the cells are shown");
      assert.equal(checks.turn(entry), null);
      view.bodies.forming = true;
      assert.deepEqual(await stood(() => (checks.token += 1), () => (entry.token = checks.token)), [true, false, true], "a check let go ends");
      view.bodies.forming = false;
      assert.equal(checks.turn(entry), null);
      view.bodies.forming = true;
      RunChecks.forms = 100;
      assert.deepEqual(await stood(() => {}), [true, false, true], "no frame shows the cells: the run is checked all the same");
      assert.equal(checks.turn(entry), null, "and stands no more at its next pauses");
      RunChecks.forms = formsWas;
      view.bodies.forming = false;
      view.fetches.crowded = true;
      assert.equal(checks.turn(entry), null, "a row shown is not held yet");
      held.add(2);
      assert.deepEqual(await stood(() => held.delete(2)), [true, false, true], "the server has had too many, and the rows shown are held; then another is shown");
      const files = (change) => (Object.assign(view, { waiting: null, fields: { busy: false }, fetches: { told: false, crowded: false }, ...change }), checks.files());
      assert.deepEqual([files({}), files({ waiting: ["a"] }), files({ fields: { busy: true } }), files({ fetches: { told: true } }), files({ fetches: { crowded: true } }), files({ fetches: null })], [4, 1, 1, 1, 1, 4]);
      // Nor is anything asked for ahead of a play (SpatialLens.prefetch) while files wait on the server's word.
      const ahead = [], lensNow = { player: { speed: 1 }, fetches: { told: true } }, long = { end: 9, touchAll: (time) => ahead.push(time), store: {} };
      lens.prefetch.call(lensNow, long, 0);
      assert.deepEqual(ahead, []);
      lensNow.fetches.told = false;
      lens.prefetch.call(lensNow, long, 0);
      assert.deepEqual(ahead, [1.5]);
    } finally {
      RunChecks.forms = formsWas;
      checks.disposed = true; // one that stands still ends
      view.bodies.forming = view.fetches = null;
    }
  }
  // Rows read ahead (RowsAhead), over a long run on a clock of the test's own: 241 saved times, one each 0.125 s, a file each of
  // 1 MB that comes `trip` ms after it is asked for, drawn sixty times a second. No frame finds its rows still to come, at
  // any speed the files can keep to, and through a jump once its own are there; no file is asked for twice, no more than
  // four are on their way, and what is kept is never over the budget. Planted: none read ahead.
  {
    const times = Float64Array.from({ length: 241 }, (_, k) => k * 0.125), MB = 1e6;
    const play = async ({ speed, trip, jump = null, planted = false, budget = 256 * MB, checks = null, fetches = null }) => {
      const held = new Set(), loading = new Map(), seen = { late: 0, twice: 0, most: 0, kept: 0, frames: 0, after: 0 }, asked = new Set();
      let clockNow = 0, keeps = new Set();
      const read = (name) => {
        if (held.has(name)) return Promise.resolve();
        if (loading.has(name)) return loading.get(name).promise;
        if (asked.has(name)) seen.twice += 1;
        asked.add(name);
        const way = { ...Promise.withResolvers(), due: clockNow + trip };
        loading.set(name, way);
        seen.most = Math.max(seen.most, loading.size);
        return way.promise;
      };
      const pairAt = (time) => [Math.floor(time / 0.125 + 1e-9), Math.ceil(time / 0.125 - 1e-9)].map((k) => Math.min(240, k));
      const names = (time) => [...new Set(pairAt(time))].map((k) => `row-${k}`);
      const run = { store: { index: { resources: Object.fromEntries(Array.from(times, (_, k) => [`row-${k}`, { byte_length: MB }])) }, isRead: (name) => held.has(name), read }, fieldTimes: () => ({ times }), fieldRows: () => ({ status: "grid", epoch_id: "e" }), fieldNeeds: (id, time) => ({ status: "grid", resources: names(time) }), releaseField: (id, { keep }) => (keeps = keep) };
      const source = { run, field: { field_id: "f" }, guest: { checks, fetches }, budget, keeps: (wanted, into) => wanted.names.forEach((name) => into.add(name)) }, ahead = new RowsAhead(source), epoch = { epoch_id: "e" };
      let time = 0.01;
      for (; time < 30 && seen.frames < 1200; seen.frames += 1) {
        if (seen.frames === jump) time = 20.01;
        const wanted = { status: "grid", epoch, level: 0, box: null, time, names: names(time), key: names(time).join() }, missing = wanted.names.filter((name) => !held.has(name));
        if (!planted) ahead.plan(wanted, speed, new Set(), missing.length > 0);
        for (const name of missing) read(name);
        if (!planted) ahead.read();
        if (missing.length) (seen.late += 1), (seen.after = seen.frames);
        seen.kept = Math.max(seen.kept, keeps.size * MB);
        clockNow += 1000 / 60;
        for (const [name, way] of loading) if (way.due <= clockNow) (loading.delete(name), held.add(name), way.resolve());
        await null, await null, await null;
        time += speed / 60;
      }
      return seen;
    };
    const first = (trip) => Math.ceil(trip / (1000 / 60)); // the frames the first rows take, which nothing was there to ask for
    for (const [speed, trip] of [[0.25, 100], [1, 30], [1, 300], [4, 30], [4, 100], [8, 30]]) {
      const seen = await play({ speed, trip });
      assert.ok(seen.late <= 2 * first(trip) && seen.twice === 0 && seen.most <= 6 && seen.kept <= 256 * MB, `${speed} times, ${trip} ms: ${JSON.stringify(seen)}`);
    }
    const jumped = await play({ speed: 1, trip: 100, jump: 300 });
    assert.ok(jumped.late <= 4 * first(100) && jumped.after < 320 && jumped.twice === 0, `a jump: ${JSON.stringify(jumped)}`);
    const small = await play({ speed: 60, trip: 100, budget: 8 * MB });
    assert.ok(small.kept <= 12 * MB, `a budget of eight files, and four a jump of the play left behind: ${JSON.stringify(small)}`);
    const without = await play({ speed: 1, trip: 100, planted: true });
    assert.ok(without.late > 500, `planted: none read ahead, found (${JSON.stringify(without)})`);
    // While the run's check runs: only rows it holds, one file at a time.
    const checked = { timesOf: () => ({ times }), running: () => true, heldCount: () => 9, held: (run, id, time) => time < 1 };
    const during = await play({ speed: 1, trip: 30, checks: checked });
    assert.ok(during.most <= 3, JSON.stringify(during));
    // While files wait on the server's word, none: each row is asked for as the playhead needs it, as with none read ahead.
    const told = await play({ speed: 1, trip: 100, fetches: { told: true } });
    assert.deepEqual([told.late, told.most], [without.late, without.most]);
  }
  // Never more than the budget: with nothing held and a budget of 100 bytes, nothing is read and it says where it stopped.
  run.releaseField("solved-level", { budget: 0 });
  const stopped = await workedAlong(lens, arm, run.fields.get("solved-level"), "body-2", { budget: 100 });
  assert.deepEqual([stopped.read, stopped.stopped, Array.from(stopped.series.ok).every((ok) => ok === 0)], [0, 0, true]);
  run.releaseField("solved-level", { budget: BUDGET });
  lens.dispose();
});

// ---------------------------------------------------------------- a population drawn (revision 2.0, step 5)
//
// docs/spatial_replay_v2/POPULATIONS.md, "How the view would draw it" and "What the view must never draw"; the view's side
// in src/lenses/spatial_population.js (VIEWER_AND_PACKAGER.md, section 13). By hand from the fixture's rule
// (make_replay_fixtures.py, populations): body n at (2n - 16 + 16t, 2 (n mod 5), 0) nm heading +x, each daughter of body 6
// from (4, 2, 0) at 0.5 s along +y (13) or -y (15) at 8 nm a second; a size of 1 + (n mod 4) + t nm; p0 lists 0, 2, 4, 6, 8,
// 10 until 0.5 s and p1 0, 2, 4, 8, 10, 13, 15, 17 after; 10 is born at 0.25 s, 6 retired at 0.5 s, 13 and 15 born then, 2
// retired at 0.75 s and 17 born then; bodies 4 and 13 are followed by shapes of their own. Each test reads packages of a
// few kilobytes and runs no world: well under a second each, without a browser.
const bodyAt = (n, t) => (n === 13 || n === 15 ? [4, 2 + (n === 13 ? 8 : -8) * (t - 0.5), 0] : [2 * n - 16 + 16 * t, 2 * (n % 5), 0]);
const crowdBuffers = (scene, k = 0) => {
  const drawing = scene.crowds[k], out = [];
  drawing.sets.forEach((set, which) => {
    for (let m = 0; m < set.count; m += 1) out.push({ n: set.numbers[m], at: Array.from(set.array.subarray(STRIDE * m, STRIDE * m + 3)), head: Array.from(set.array.subarray(STRIDE * m + 3, STRIDE * m + 6)), value: set.array[STRIDE * m + 6], mark: which === 1 });
  });
  return out.sort((a, b) => a.n - b.n);
};
const populationVariants = path.join(scratch, "population-variants");
writePopulationPackages(path.join(packages, "populations"), populationVariants, CROWD_VARIANTS);
writeTestPackages(ROOT, ["bodies-in-medium"], fixtures, own);

test("a population drawn: one draw for each shape, each body given where its rule puts it, none outside its life, a daughter from its first sample, the followed few once, nothing made at a frame", async () => {
  const run = await open("populations", "bodies-a"), scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  assert.equal(scene.crowds.length, 1, "one shape of the population, one drawing");
  const drawing = scene.crowds[0], buffers = drawing.sets.map((set) => [set.array, set.numbers]), meshes = drawing.group.children.filter((child) => child.isMesh);
  assert.deepEqual([meshes.length, drawing.sets[0].array.length / drawing.most, drawing.most], [2, 11, 8], "two draws (the form and the flat marks) however many bodies, eleven numbers a body (its place, its heading, its value and a turn of its own, none here), for the largest epoch's eight");
  // Who is drawn at each time, on each side, by hand: never 4 or 13 (followed by their own shapes); 10 from 0.25 s on;
  // 6 up to the division's left limit; 15 from its first sample at 0.5 s; 2 until 0.75 s; 17 from 0.75 s.
  const WHO = [[0.125, "at", [0, 2, 6, 8]], [0.25, "before", [0, 2, 6, 8]], [0.25, "at", [0, 2, 6, 8, 10]], [0.5, "before", [0, 2, 6, 8, 10]], [0.5, "at", [0, 2, 8, 10, 15]], [0.75, "at", [0, 8, 10, 15, 17]], [0.875, "at", [0, 8, 10, 15, 17]]];
  for (const [time, side, numbers] of WHO) {
    await run.prepare(time, { side });
    scene.place(time, side);
    const drawn = crowdBuffers(scene);
    assert.deepEqual(drawn.map((item) => item.n), numbers, `at ${time}, ${side}`);
    for (const item of drawn) near(item.at, bodyAt(item.n, time), 1e-5);
    for (const item of drawn) near(item.head, item.n === 15 ? [0, -1, 0] : [1, 0, 0], 1e-7);
  }
  // A daughter from its first sample, where its parent was last: the parent at (4, 2, 0) just before, the daughter there at it.
  await run.prepare(0.5, { side: "before" });
  scene.place(0.5, "before");
  near(crowdBuffers(scene).find((item) => item.n === 6).at, [4, 2, 0]);
  await run.prepare(0.5);
  scene.place(0.5);
  near(crowdBuffers(scene).find((item) => item.n === 15).at, [4, 2, 0]);
  // The followed few are drawn by their own shapes, from their own tracks.
  assert.ok(scene.placeOf("body-4-capsule") && scene.placeOf("body-13-capsule"));
  // Placing made nothing: the same buffers and the same meshes.
  assert.ok(drawing.sets.every((set, k) => set.array === buffers[k][0] && set.numbers === buffers[k][1]) && drawing.group.children.filter((child) => child.isMesh).every((mesh, k) => mesh === meshes[k]));
  // A fault planted: the reader's answers of who is given replaced by every member of the table. The check of lives finds
  // body 2 at 0.75 s, where it is retired and its stored place is 0.
  await run.prepare(0.75);
  const kept = run.entitiesAt;
  run.entitiesAt = function (...args) {
    const found = kept.apply(this, args);
    if (found.valid) found.valid.fill(1);
    return found;
  };
  scene.place(0.75);
  assert.ok(crowdBuffers(scene).some((item) => item.n === 2), "the planted fault is caught: a body drawn outside its life");
  run.entitiesAt = kept;
  scene.place(0.75);
  assert.deepEqual(crowdBuffers(scene).map((item) => item.n), [0, 8, 10, 15, 17]);
  scene.dispose();
  // Between two saved samples further apart than the places allow, or kept at their samples only, no body has a place.
  for (const variant of ["gap", "samples"]) {
    const other = await (await openPackage(folderResolver(path.join(populationVariants, variant)))).openRun("bodies-a"), drawn = new ArmScene(other, { scale: 1, colours: COLOURS });
    for (const [time, count] of [[0.3125, 0], [0.375, 5]]) {
      await other.prepare(time);
      drawn.place(time);
      assert.equal(crowdBuffers(drawn).length, count, `${variant} at ${time}`);
    }
    drawn.dispose();
  }
});

test("every form a population's shape may have is drawn, each in at most two draws; a shape not drawn yet is named with why", async () => {
  const run = await (await openPackage(folderResolver(path.join(populationVariants, "every-form")))).openRun("bodies-a"), scene = new ArmScene(run, { scale: 1, colours: COLOURS });
  await run.prepare(0.75);
  scene.place(0.75);
  // The contract's own table of what a population's shape may be (src/spatial/contract.js), every one drawn.
  assert.deepEqual(scene.crowds.map((drawing) => drawing.shape.kind).sort(), [...NAMES.population_shapes].sort());
  for (const drawing of scene.crowds) {
    assert.equal(drawing.drawn, 5, drawing.shape.kind);
    // A marker is a point, a flat mark at the screen's size alone; every other kind its form's triangles once.
    assert.equal(drawing.group.children.filter((child) => child.isMesh).length, drawing.recipe.mark ? 1 : 2, drawing.shape.kind);
    if (!drawing.recipe.mark) assert.ok(drawing.formGeometry(0).attributes.position.count >= 36, drawing.shape.kind);
  }
  // A form that turns to a heading: the capsule's axis is +x as declared, and each body's heading its own (body 15 -y).
  const capsules = crowdBuffers(scene, scene.crowds.findIndex((drawing) => drawing.shape.kind === "capsule"));
  near(capsules.find((item) => item.n === 15).head, [0, -1, 0], 1e-7);
  scene.dispose();
  // A shape placed by a pose track is drawn (tests/spatial_body_models.test.mjs turns each member by its pose); a
  // see-through one is still named and not drawn.
  assert.deepEqual([undrawnCrowd({ representation_id: "a", population_id: "bodies", kind: "sphere", pose_track_id: "poses" }), undrawnCrowd({ representation_id: "b", population_id: "bodies", kind: "sphere", see_through: true }), undrawnCrowd({ representation_id: "c", entity_id: "x", kind: "sphere" })], [null, "this viewer does not draw a population's shape see-through yet (b): its glass would want an order among every member", null]);
  const glass = await viewOf(path.join(populationVariants, "glass"));
  assert.equal(glass.failed?.words, "Bodies born, retired and divided: this viewer does not draw a population's shape see-through yet (body-arrows): its glass would want an order among every member.");
  glass.dispose();
});

test("colour by a body's quantity: each body's value on the scale's own map, the look of no value where it has none, a category by its place", async () => {
  const run = await open("populations", "bodies-a"), track = run.tracks.get("sizes"), scale = scaleOf(track, [await rangeOf(run, "sizes")]);
  assert.deepEqual([scale.kind, scale.low, scale.high], ["sequential", 1, 5]); // the saved sizes, from 1 + 0 + 0 to 1 + 3 + 1
  const scene = new ArmScene(run, { scale: 1, colours: COLOURS, colouring: { trackId: "sizes", scale } });
  assert.ok(colourChoices([run]).find((choice) => choice.id === "sizes").offered);
  await run.prepare(0.75);
  scene.place(0.75);
  for (const item of crowdBuffers(scene)) near([item.value], [(1 + (item.n % 4) + 0.75 - 1) / 4], 1e-7);
  assert.equal(scene.crowds[0].uniforms.uSpMode.value, 1);
  // A followed body's own capsule takes its value on its population's quantity, read alone by its id.
  const four = scene.shapes.findIndex((shape) => shape.representation_id === "body-4-capsule");
  assert.deepEqual([scene.covered[four], scene.blankAt[four]], [1, 0]);
  // A body with no value then is written -1: the look of no value. And a category is written as its place among its words.
  const drawing = scene.crowds[0], mapping = drawing.mapping;
  assert.deepEqual(Array.from(drawing.valuesOf(mapping, { values: Float64Array.from([1, 2, 3]), valid: Uint8Array.from([1, 0, 1]), width: 1 }, 3).subarray(0, 3)), [0, -1, 0.5]);
  const categories = { kind: "category", linear: (value, out) => ((out[0] = out[1] = out[2] = value / 10), true) };
  const placed = drawing.mappingOf(categories, { categories: { 3: "low", 7: "high" } });
  assert.deepEqual([placed.mode, Array.from(drawing.valuesOf(placed, { values: Float64Array.from([7, 3, 5]), valid: Uint8Array.from([1, 1, 1]), width: 1 }, 3).subarray(0, 3))], [2, [1, 0, -1]]);
  scene.dispose();
});

test("a press picks a body, its panel names its life, its parent and its daughters each a press away; the list's one line and a body found by its number; a chosen body's path; lineage the picture's own", async () => {
  const lens = await viewOf(path.join(packages, "populations"));
  lens.seek(0.75);
  await rested(lens);
  lens.show(true);
  const facts = (id) => Object.fromEntries(lens.describe(id).facts);
  const fifteen = facts("spatial:bodies-a:bodies:15");
  assert.deepEqual([fifteen["Its id"], fifteen["Its life in the run"], fifteen["Its parent"], fifteen["Its daughters"], fifteen["The bodies' sizes"]], ["bodies:15", "From 0.5 s to the end · alive at the time shown · its population's table: the epoch p1, in force", "Body 6", "None in the tables read", "4.75 nm · simulated · a saved sample, saved at 0.75 s"]);
  const six = lens.describe("spatial:bodies-a:bodies:6");
  assert.deepEqual([Object.fromEntries(six.facts)["Its daughters"], six.opens.find((open) => open.title === "Its daughters").items.map((item) => item.id)], ["Body 13, Body 15", ["spatial:bodies-a:bodies:13", "spatial:bodies-a:bodies:15"]]);
  // A followed body says it is drawn by its own shape, and gives its own track beside its population's.
  assert.match(facts("spatial:bodies-a:bodies:13")["Drawn as"], /^capsule \(an illustration\): its own, from its own tracks/);
  // The list of parts: one line for the population with the viewer's count; a body found by its number, as typed.
  // The parts, and what the run models, each a press away.
  assert.deepEqual(lens.sections("").map((section) => section.entities.map((item) => item.label)), [["The bodies: 7 alive at 0.75 s (the viewer's count)"], ["invented: The whole run"]]);
  for (const words of ["17", "body 17", "bodies:17", "Body 17"]) assert.ok(lens.sections(words)[0].entities.some((item) => item.id === "spatial:bodies-a:bodies:17"), words);
  assert.ok(!lens.sections("99")[0].entities.some((item) => item.label === "Body 99"));
  assert.equal(lens.findMember(10), "spatial:bodies-a:bodies:10");
  assert.ok(lens.has("spatial:bodies-a:bodies:99"), "a member's id is taken by its form, before any table says whether it stands there");
  // A press: the ray through body 10's place meets it, and picks it by its id.
  const scene = lens.arms[0].scene, camera = new T.PerspectiveCamera(40, 1.6, 0.01, 1000);
  scene.group.updateMatrixWorld(true);
  const ten = crowdBuffers(scene).find((item) => item.n === 10), at = new T.Vector3(...ten.at).applyMatrix4(scene.group.matrixWorld);
  camera.position.copy(at).add(new T.Vector3(0, 0, 4));
  camera.lookAt(at);
  camera.updateMatrixWorld();
  scene.setView({ camera, height: 900 });
  lens.show(true);
  scene.group.updateMatrixWorld(true);
  const caster = new T.Raycaster();
  caster.setFromCamera(new T.Vector2(0, 0), camera);
  const crowdHit = () => caster.intersectObject(scene.group, true).find((item) => item.object.userData.pick && item.object.parent?.userData.crowd);
  const hit = crowdHit();
  assert.equal(hit?.object.userData.pick(hit), "spatial:bodies-a:bodies:10");
  // Only within the caster's own stretch of its ray (a press through glass is cast from where it enters to where it leaves).
  [caster.near, caster.far] = [hit.distance + 0.5, Infinity];
  assert.equal(crowdHit(), undefined);
  [caster.near, caster.far] = [0, hit.distance - 0.5];
  assert.equal(crowdHit(), undefined);
  [caster.near, caster.far] = [0, Infinity];
  // A chosen body's path: its saved places on its population's places, each where it was saved, joined straight.
  lens.selected = "spatial:bodies-a:bodies:15";
  assert.deepEqual(lens.chosenMember()?.member, "bodies:15");
  lens.setPath("whole@bodies:15");
  for (let k = 0; k < 100 && (lens.paths.busy || !lens.paths.trails.size); k += 1) await pause(10);
  const places = [...lens.paths.trails.values()][0].trail.places, rows = [];
  for (let row = 0; row < places.n; row += 1) if (places.ok[row]) rows.push([places.t[row], ...places.xyz.subarray(3 * row, 3 * row + 3)]);
  assert.deepEqual(rows.map((row) => row[0]), [0.5, 0.625, 0.75, 0.875, 1]);
  for (const row of rows) near(row.slice(1), bodyAt(15, row[0]), 1e-12);
  assert.equal(lens.address().path, "whole@bodies:15");
  // Kept in the middle: the picture's origin is its recorded place.
  lens.setFollow("bodies:15");
  near(lens.originOf(lens.arms[0], 0.75, "at"), bodyAt(15, 0.75), 1e-12);
  // Lineage, off as it opens; asked for, from the parent's last place (4, 2, 0) to each daughter now.
  assert.equal(lens.arms[0].scene.crowds[0].lineage, undefined);
  lens.setLineage(true);
  lens.show(true);
  const lineage = lens.arms[0].scene.crowds[0].lineage, origin = lens.originOf(lens.arms[0], 0.75, "at"), s = lens.arms[0].scene.scale;
  const ends = Array.from({ length: 2 * lineage.drawn }, (_, k) => Array.from(lineage.points.subarray(3 * k, 3 * k + 3), (value, n) => value / s + origin[n]));
  assert.equal(lineage.drawn, 2);
  for (const [k, n] of [[0, 13], [1, 15]]) (near(ends[2 * k], [4, 2, 0], 1e-4), near(ends[2 * k + 1], bodyAt(n, 0.75), 1e-4));
  assert.equal(lens.address().population, "lineage");
  const legend = lens.chrome().legend;
  // (With a path drawn the legend's note is one text that stays and the rest that scrolls: spatial_legend.js, withBody.)
  assert.ok(legend.items.some((item) => item.label === "Lineage: the picture's own, not recorded") && [legend.note.text, legend.note.more ?? ""].flat().join(" ").includes("Lineage lines are the picture's own"), JSON.stringify(legend.items));
  lens.dispose();
});

test("the viewer's own working out from the saved rows only: the count alive from the recorded lives, the least, the most and a histogram at the saved time shown", async () => {
  const run = await open("populations", "bodies-a");
  for (const [time, side, count] of [[0.125, "at", 5], [0.25, "at", 6], [0.5, "before", 6], [0.5, "at", 7], [0.75, "at", 7], [1, "at", 7]]) {
    await run.prepare(time, { side });
    assert.equal(aliveCount(run.population("bodies", time, side), time, side), count, `${time} ${side}`);
  }
  const found = histogramOf(Float64Array.from([1, 2, 2, 9, 5]), Uint8Array.from([1, 1, 1, 0, 1]), 5, 1, 0, 4);
  assert.deepEqual([found.count, found.low, found.high, [...found.bins]], [4, 1, 5, [1, 2, 0, 1]]);
  // In the view: between two saved samples, the histogram is of the saved row before, and says its time.
  const lens = await viewOf(path.join(packages, "populations"));
  lens.seek(0.8125);
  await rested(lens);
  const histogram = lens.crowd.histogram(lens.arms[0], "sizes");
  assert.deepEqual([histogram.time, histogram.count, histogram.low, histogram.high], [0.75, 7, 1.75, 4.75]);
  assert.deepEqual(lens.crowd.count(lens.arms[0], lens.arms[0].run.populations.get("bodies")), { count: 7, listed: 8, epoch: "p1", time: 0.8125 });
  lens.dispose();
  // A run that says it saved only some: its words, for the card to repeat.
  const thinned = await viewOf(path.join(populationVariants, "thinned"));
  assert.deepEqual(thinned.crowd.thinned(thinned.arms[0].run, thinned.arms[0].run.populations.get("bodies")), ["Only every other body of the run is saved"]);
  thinned.dispose();
});

test("two arms each with a population, side by side and in one space, and a field under them on one scale with the level each body met", async () => {
  const lens = await viewOf(path.join(own, "bodies-in-medium"));
  lens.seek(0.5);
  await rested(lens);
  lens.show(true);
  assert.deepEqual(lens.arms.map((arm) => [arm.run.id, arm.scene.crowds[0].drawn]), [["level", 24], ["rising", 24]]);
  assert.notEqual(lens.arms[0].scene.group.position.x, lens.arms[1].scene.group.position.x);
  lens.setSpace("one");
  await rested(lens);
  lens.show(true);
  assert.deepEqual(lens.arms.map((arm) => arm.scene.group.position.x), [0, 0]);
  assert.notEqual(lens.arms[0].scene.crowds[0].uniforms.uSpTone.value.getHex(), lens.arms[1].scene.crowds[0].uniforms.uSpTone.value.getHex());
  lens.setSpace("side");
  await rested(lens);
  lens.setField("level");
  await lens.setColour("level-met");
  lens.show(true);
  assert.equal(lens.colouring.scale, lens.fields.scale, "the level each body met is drawn on the field's own scale");
  // Body 3k at 0.5 s is at x = -40 + 16 (k mod 6) + 12, where the rising level is 2 + x / 32; the level one is 2 everywhere.
  const { a, b } = lens.colouring.scale.map;
  for (const arm of lens.arms) {
    for (const item of crowdBuffers(arm.scene)) {
      const k = item.n / 3, met = arm.run.id === "rising" ? 2 + (-40 + 16 * (k % 6) + 12) / 32 : 2;
      near([item.value], [Math.min(1, Math.max(0, a * met + b))], 1e-6);
    }
  }
  lens.dispose();
});

// ---------------------------------------------------------------- how a part is modelled (MODELLED_PARTS.md)
//
// The card "How it is modelled" from what a package carries today (src/lenses/spatial_modelled.js): the fixture
// driven-shaft and six packages made from it (tools/lib/spatial_modelled_packages.mjs), and a run of 32 rods
// (tools/lib/spatial_test_packages.py, rods-many). About 3 s: the variants are copies of a packed fixture, the rods are
// written and packed once (2 MB), and each lens is opened once with nothing drawn.
test("how a part is modelled: every field of each entry that applies, nothing for a part none applies to, an entry's card side by side in two runs, the source of the run in its three forms, the list of what the run models, the next body of a type", async () => {
  const variants = path.join(scratch, "modelled");
  writeModelledPackages(path.join(packages, "driven-shaft"), variants);
  // A part no entry applies to says so, and is said to be modelled by none (planted: an entry of the whole run applies to all).
  const unmodelled = await viewOf(path.join(variants, "unmodelled"));
  const body = unmodelled.describe("spatial:drag-1:body-0").modelled;
  assert.deepEqual([body.entries, body.none], [[], "The package states nothing of how Body is modelled."]);
  unmodelled.arms[0].run.view.detail.physical_approximation[0].applies_to = "run";
  assert.deepEqual(unmodelled.describe("spatial:drag-1:body-0").modelled.entries.map((entry) => entry.id), ["invented"]);
  unmodelled.dispose();
  // Two runs side by side: each arm's own entry of an id under its own name; an entry one run alone states is that run's.
  const apart = await viewOf(path.join(variants, "apart"));
  const sides = (id) => apart.describe(`spatial-entry:drag-1:${id}`)?.modelled.sides.map((side) => [side.runId, side.entry ? side.entry.fields.find(([name]) => name === "What is eliminated")?.[1] ?? null : side.none]);
  assert.deepEqual(sides("speed-rule"), [["drag-1", ["The shaft's inertia"]], ["drag-2", null]]);
  assert.deepEqual(sides("one-only"), [["drag-1", null], ["drag-2", "Drag 2 pN nm s/rad states no entry “one-only” of how it is modelled: nothing of the other run's stands in its place."]]);
  assert.equal(apart.describe("spatial-entry:drag-1:two-only"), null); // drag-1 states none: its card is drag-2's
  assert.deepEqual(apart.describe("spatial-entry:drag-2:two-only").modelled.sides.map((side) => Boolean(side.entry)), [false, true]);
  // What an entry applies to is what the view marks; an entry of the whole run marks nothing.
  assert.deepEqual([apart.describe("spatial-entry:drag-1:speed-rule").modelled.marked, apart.describe("spatial-entry:drag-1:invented").modelled.marked], [["shaft-0"], null]);
  // A model's words are words: shown as written, never a name looked up (two-only's says one in words).
  assert.deepEqual(apart.describe("spatial:drag-2:shaft-0").modelled.entries.find((entry) => entry.id === "two-only").fields, [["What it says", "Invented words of drag-2 alone: the shaft's bearing is modelled."], ["The model", "An invented bearing, named here as words: example.law.bearing@1"]]);
  // The list of what the runs model, each id once, with each run's words; and in the list of parts.
  const listed = listOfModels(apart.arms);
  assert.deepEqual(listed.map((item) => [item.id, item.words]), [["invented", ["The whole run", "The whole run"]], ["speed-rule", ["3 tracks (Angular speed, Work done on the shaft, Heat given to the surroundings)", "3 tracks (Angular speed, Work done on the shaft, Heat given to the surroundings)"]], ["one-only", ["1 part (Body)", null]], ["two-only", [null, "1 part (Shaft)"]]]);
  assert.deepEqual(apart.sections().slice(2).map((section) => [section.label, section.entities.map((item) => item.id)]), [["What Drag 1 pN nm s/rad models", ["spatial-entry:drag-1:invented", "spatial-entry:drag-1:speed-rule", "spatial-entry:drag-1:one-only"]], ["What Drag 2 pN nm s/rad models", ["spatial-entry:drag-2:invented", "spatial-entry:drag-2:speed-rule", "spatial-entry:drag-2:two-only"]]]);
  // The address carries the part chosen and the time it was chosen at.
  apart.player.seek(0.5, "at");
  apart.setSelection("spatial-entry:drag-1:speed-rule@shaft-0");
  assert.deepEqual([apart.address().select, apart.address().time, apart.describe(apart.selected).opens.at(-1).items[0].id], ["spatial-entry:drag-1:speed-rule@shaft-0", "0.5", "spatial:drag-1:shaft-0"]);
  apart.dispose();
  // What made the package, in the recorder's three forms; anything else passed over.
  const made = (name) => madeFrom(JSON.parse(readFileSync(path.join(variants, name, "experiment_package.json"), "utf8")));
  assert.deepEqual(["snapshot", "checkout", "producer", "odd"].map((name) => made(name)?.form ?? null), ["snapshot", "checkout", "producer", null]);
  // The checkout form in the recorder's own words (its example since the engine's rotor is a frozen snapshot's).
  assert.equal(made("checkout").words, "Made from a checkout, with no frozen snapshot: the engine's source is not named. The package says: Made from a checkout, not from a frozen snapshot: the engine's source is not named by a snapshot's identity, and the run is for development only.");
  assert.match(made("snapshot").words, /^Made from a frozen snapshot of revision [0-9a-f]{12}, “an-invented-snapshot”, with no change of its own\.$/);
  assert.equal(made("producer").words, "Made by an invented producer at revision v0.1.2, which ran no Cells engine, with changes of its own. It says: Invented words of a producer that ran no Cells engine.");
  assert.ok(["checkout", "snapshot"].includes(madeFrom(JSON.parse(readFileSync(path.join(ROOT, "tests", "engine-packages", "m0-free-rotor", "experiment_package.json"), "utf8")))?.form)); // a run of the engine: a checkout's or a frozen snapshot's, its fields in full
  // A body among 32: the next and the one before among its type, round the ends; a part of a rod among the parts.
  const rods = path.join(scratch, "rods");
  writeTestPackages(ROOT, ["rods-many"], fixtures, rods);
  const many = await viewOf(path.join(rods, "rods-many"));
  many.setSelection("spatial:rates-1:rod-31");
  assert.deepEqual([many.step(1), many.step(-1)], ["spatial:rates-1:rod-0", "spatial:rates-1:rod-30"]);
  many.setSelection("spatial:rates-1:rod-3-part-2");
  assert.equal(many.step(1), "spatial:rates-1:rod-3-part-3");
  assert.equal(many.arms[0].run.tracks.get("rod-speed").entities.length, 32);
  many.dispose();
});

// An exchange between bodies and a field, drawn, and every body's trail at once (revision 2.0: src/lenses/spatial_exchange.js,
// src/lenses/spatial_trails.js; VIEWER_AND_PACKAGER.md, section 16), from the fixture field-exchange and the check's own
// 32 bodies side by side (tools/lib/spatial_test_packages.py, exchange-many): each mark the reader's own sum on its cell
// over the stretch, every body's added or one body's own share, nothing between two saved rows, the sign as recorded; a
// body's row-by-row amounts the reader's; each trail joined only within its body's unbroken stretches. The browser check
// reads the picture itself (tools/lib/spatial_exchange_rows.mjs). About 3.5 s (3.4 s measured on 15 December 2026): three
// small packages packed, three lenses opened, the third (field-exchange-drawn) for Eaten's member and where its sums stand;
// and a fourth lens on the second package for a run past the read budget (about 0.3 s of it, measured on 16 December
// 2026: the reader's refusal is its own, got by a budget set between what one segment and the whole run need; its rest
// on the field's reads with a field read held back, about 0.15 s of it, measured on 21 December 2026); and a
// fifth on it for seeking back during a read (about 0.7 s of it, 0.58 to 0.75 s measured on 21 December 2026 at a load
// of about 40: its exchange's resources given simulated sizes past the view's budget, and reads held back at the store).
test("an exchange drawn: each mark the reader's sum on its cell over the stretch, every body's or one body's own, nothing between saved rows; every body's trail joined only where the run has it", async () => {
  assert.ok(DRAWS.includes("field_exchange@1"));
  const folder = path.join(scratch, "exchange");
  assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, "field-exchange"), path.join(folder, "field-exchange")).status, 0);
  const lens = await viewOf(path.join(folder, "field-exchange"));
  const settle = async (time) => {
    lens.player.seek(time, "at");
    for (let k = 0; k < 400; k += 1) {
      lens.show(true);
      if (!lens.pending && [...lens.exchanges.guests.values()].every((guest) => guest.state.status !== "loading")) break;
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    lens.show(true);
  };
  lens.setExchange("level-exchange");
  await settle(0.75);
  const arm = lens.arms.find((one) => one.run.id === "taken"), run = arm.run, guest = lens.exchanges.of(arm);
  const reader = (to, entity = null) => run.exchangeCells("level-exchange", run.start - 1, to, { entity });
  // Every mark is the reader's own sum on its cell, in the colour of that sum; cell 186 holds body-0's and body-1's shares added.
  const all = reader(0.75);
  assert.deepEqual([guest.state.status, [...guest.cells.cells], [...guest.cells.amounts]], ["drawn", [...all.cells], [...all.amounts]]);
  const scale = lens.exchanges.scale(), rgb = [0, 0, 0];
  for (const cell of all.cells) {
    const mark = guest.markOf(cell), wanted = new T.Color().setRGB(...scale.at(all.amounts[all.cells.indexOf(cell)], rgb), T.SRGBColorSpace);
    assert.ok(Math.abs(mark.linear[0] - wanted.r) < 1e-6 && Math.abs(mark.linear[2] - wanted.b) < 1e-6, `cell ${cell}`);
    assert.deepEqual(mark.place, markPlace(guest.grid, cell, [0, 0, 0]));
  }
  // A mark is a cube a third of its cell's smallest side, at its cell's middle, whatever the cell's shape
  // (VIEWER_AND_PACKAGER.md, section 19.12): on this grid, and on one made five times as deep. Planted: each side a third
  // of its own cell's side, a column on that grid, found.
  {
    const sides = () => { const m = guest.mesh.instanceMatrix.array; return [m[0], m[5], m[10]]; };
    const cube = (s) => Math.abs(s[0] - s[1]) < 1e-12 && Math.abs(s[1] - s[2]) < 1e-12 && Math.abs(s[0] / (Math.min(...guest.grid.spacing) * MARK) - 1) < 1e-6; // to 32 bits
    assert.ok(cube(sides()), JSON.stringify(sides()));
    const kept = guest.grid;
    guest.grid = { ...kept, spacing: [kept.spacing[0], kept.spacing[1], kept.spacing[2] * 5] };
    guest.write(guest.cells);
    assert.ok(cube(sides()), `a cube on a cell five times as deep: ${JSON.stringify(sides())}`);
    guest.mesh.instanceMatrix.array[10] = guest.grid.spacing[2] * MARK;
    assert.equal(cube(sides()), false, "planted: a column, found");
    guest.grid = kept;
    guest.write(guest.cells);
  }
  const share = (found) => found.amounts[[...found.cells].indexOf(186)];
  assert.equal(guest.markOf(186).amount, share(all));
  // Between two saved rows the stretch holds the same rows: nothing is asked of the reader, and nothing is drawn anew.
  let asked = 0;
  const cells = run.exchangeCells;
  run.exchangeCells = (...args) => ((asked += 1), cells.apply(run, args));
  await settle(0.8);
  run.exchangeCells = cells;
  assert.deepEqual([asked, guest.markOf(186).amount], [0, share(all)]);
  // One body: its own share on the cell it shares with another, and the words say whose.
  lens.setExchangeWay({ whose: "body-1" });
  await settle(0.75);
  const own = reader(0.75, "body-1");
  assert.deepEqual([guest.markOf(186).amount, [...guest.cells.cells], lens.exchanges.whoseWords(run)], [share(own), [...own.cells], "Body 1's own share"]);
  assert.notEqual(share(own), share(all));
  assert.match(lens.exchanges.nowWords(), /what Body 1's own share took and gave over \(0, 0\.75\] s/);
  // The last stretch: the rows in (0.5, 0.75], the reader's own sums; the address carries it.
  lens.setExchangeWay({ whose: null, stretch: "last", length: 0.25 });
  await settle(0.75);
  const last = run.exchangeCells("level-exchange", 0.5, 0.75);
  assert.deepEqual([[...guest.cells.cells], [...guest.cells.amounts], lens.address().exchange], [[...last.cells], [...last.amounts], "level-exchange;last=0.25"]);
  assert.deepEqual(stretchRows(Float64Array.from([0, 0.125, 0.25, 0.25, 0.5]), 0.125, 0.25), [2, 3]);
  // The sign as recorded: an exchange whose positive is to the field, its marks' way the track's.
  lens.setExchange("two-levels-exchange;member=m1");
  await settle(0.5);
  const given = lens.exchanges.of(arm), track = given.track, m1 = run.exchangeCells("two-levels-exchange", run.start - 1, 0.5, { member: 1 });
  assert.deepEqual([[...given.cells.amounts], wayOf(track, given.cells.amounts[0]), lens.exchanges.legend().scale.ticks.map((tick) => tick.text).at(-1)], [[...m1.amounts], "given to the field", `${lens.exchanges.ends.most} (given)`]);
  // A body's amounts row by row: each saved row's own total, none at a segment's first row.
  lens.setExchange("level-exchange");
  const rows = await lens.exchanges.seriesOf(arm, "body-0");
  assert.equal(rows.ok[0], 0);
  for (let r = 1; r < rows.n; r += 1) assert.equal(rows.v[r], run.exchangeTotals("level-exchange", rows.t[r - 1], rows.t[r], { entity: "body-0" }).total);
  // A row the body's mask leaves out while it lives is no value, never a mark at nought: body-3, born at 0.375 s, whose
  // row there is masked (it covers time before its birth); each row the reader read of its own is a mark. A row that
  // moved nothing is a mark at nought: no fixture has one, so the reader's answer for body-0's row at 0.5 s is given as
  // one, read and summing to nought. Planted: a masked row drawn as nought (the reader's count of rows read not looked at).
  /** A body's rows as charted: [the row before's time, its time, whether it is a mark, its amount]. */
  const masked = async (body) => {
    lens.exchanges.charted?.clear();
    const found = await lens.exchanges.seriesOf(arm, body), rows = [];
    for (let r = 1; r < found.n; r += 1) rows.push([found.t[r - 1], found.t[r], found.ok[r], found.v[r]]);
    return rows;
  };
  // Each a mark (at the reader's total) where the reader read a row of the body's own, and none where it read none.
  const marked = (rows, body) => rows.every(([from, time, ok, value]) => {
    const own = run.exchangeTotals("level-exchange", from, time, { entity: body });
    return own.status === "summed" && (own.rows_read > 0 ? ok === 1 && value === own.total : ok === 0);
  });
  const three = await masked("body-3");
  assert.ok(three.some(([, time, ok]) => time === 0.375 && ok === 0) && three.filter(([, , ok]) => ok === 1).length >= 4 && marked(three, "body-3"), JSON.stringify(three));
  const totals = run.exchangeTotals;
  run.exchangeTotals = function (trackId, from, to, options) {
    const found = totals.call(this, trackId, from, to, options);
    return options?.entity === "body-0" && to === 0.5 && found.status === "summed" ? { ...found, total: 0, rows_read: 1 } : found;
  };
  const nothing = await masked("body-0");
  assert.ok(nothing.some(([, time, ok, value]) => time === 0.5 && ok === 1 && value === 0), JSON.stringify(nothing));
  run.exchangeTotals = function (trackId, from, to, options) {
    const found = totals.call(this, trackId, from, to, options);
    return found.status === "summed" && options?.entity ? { ...found, rows_read: 1 } : found;
  };
  assert.ok(!(await masked("body-3")).some(([, time, ok]) => time === 0.375 && ok === 0), "planted: a masked row drawn as nought is caught");
  run.exchangeTotals = totals;
  assert.ok((await masked("body-3")).some(([, time, ok]) => time === 0.375 && ok === 0));
  lens.dispose();
  // Every body's trail: the 32 bodies side by side, joined only within each body's unbroken stretches (body-5's pose
  // masked at 0.375 s; body-7 born then; the stream cut at 0.5 s; 0.5 to 0.75 s past the largest gap).
  writeTestPackages(ROOT, ["exchange-many"], fixtures, folder);
  const many = await viewOf(path.join(folder, "exchange-many"));
  many.setSelection("spatial:side-by-side:body-5");
  many.setTrails("whole");
  for (let k = 0; k < 400 && (many.trails.busy || ![...many.trails.held.values()][0]?.trails); k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
  many.show(true);
  const trails = [...many.trails.held.values()][0].trails;
  assert.deepEqual([trails.bodies.length, trails.drawn(5), trails.drawn(7), trails.drawn(0)], [32, [[0, 1], [1, 2], [6, 7], [7, 8]], [[3, 4], [6, 7], [7, 8]], [[0, 1], [1, 2], [2, 3], [3, 4], [6, 7], [7, 8]]]);
  assert.deepEqual([trails.own.drawRange.start, trails.own.drawRange.count], [2 * trails.pairStart[5], 8]);
  assert.match(many.trails.words(), /^The trails of 32 bodies of the kind of Body 6: each whole path, 288 saved places in one draw/);
  // Eaten, as recorded (VIEWER_AND_PACKAGER.md, section 20.11): the field's volume drawn from its exchange, each cell the
  // reader's own sum over the stretch (the whole run so far, or the last seconds), written at the reader's cell number;
  // the scales the most any cell takes and the middle of each body's own most; the body chosen apart, on its own scale;
  // the address, the card and the legend say it; water again one choice away. Planted: sums written a cell off, found.
  {
    many.setSelection(null); // none chosen: every body together
    many.setField("level;drawn=volume");
    many.setFieldWay("eaten", { stretch: "all" });
    const fieldArm = many.arms[0], run = fieldArm.run, eatenOf = () => many.fields.of(fieldArm)?.eaten;
    const ready = async (time) => {
      for (let k = 0; k < 600; k += 1) {
        many.player.seek(time, "at");
        many.show(true);
        if (eatenOf()?.state.status === "drawn" && !eatenOf().endsReading) break;
        await new Promise((resolve) => setTimeout(resolve, 5));
      }
    };
    await ready(0.75);
    const fguest = many.fields.of(fieldArm);
    assert.ok(fguest, JSON.stringify({ id: many.fields.id, refusal: many.fields.refusal, arms: many.arms.map((one) => one.run.id), drawn: [...many.fields.drawn], overlaid: Boolean(many.comparing?.overlaid), whose: many.fields.ofRun() }));
    const eaten = fguest.eaten, volume = fguest.drawings.get("volume"), u = volume.box.uniforms;
    const sums = (from, to, entity = null) => {
      const found = run.exchangeCells("uptake", from, to, { entity }), out = new Float32Array(eaten.all.data.length);
      for (let k = 0; k < found.cells.length; k += 1) out[found.cells[k]] += found.amounts[k];
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((value, k) => Math.abs(value - b[k]) <= 1e-6 * Math.max(1, Math.abs(b[k])));
    const whole = sums(run.start - 1, 0.75), end = sums(run.start - 1, run.end);
    assert.ok(fguest.way === "eaten" && eaten.state.status === "drawn" && u.uSpWay.value === 1 && u.uSpLoading.value === 0 && u.uSpEaten.value === eaten.all.texture, JSON.stringify(eaten.state));
    assert.ok(same(eaten.all.data, whole), "every cell the reader's own sum from the run's start");
    assert.ok(Math.abs(eaten.ends.group - Math.max(...end)) <= 1e-6 * Math.max(...end), "the scale: the most any cell takes over the whole run");
    assert.ok(eaten.ends.body > 0 && eaten.ends.body <= eaten.ends.group && eaten.ends.bodies === 32);
    assert.ok(many.address().field.includes("way=eaten;stretch=all"));
    assert.ok(many.chrome().legend.note.text.some((line) => line.startsWith("Eaten, as recorded: what every body took from the field") && line.includes("the whole run so far")));
    assert.ok(many.chrome().legend.note.text.some((line) => line.startsWith("Near the eye the cloud is drawn thinner, as the water is, from 10% of its opaqueness at the eye") && line.includes("at the closest no more than 64%")), "Eaten's legend says it is thinned and capped as the water is");
    assert.ok(many.chrome().legend.items.some((item) => item.swatch === "sp-field-eaten" && item.label.startsWith("Eaten, as recorded")), "the key takes Eaten's scale");
    const shifted = new Float32Array(whole.length);
    for (let k = 0; k + 1 < whole.length; k += 1) shifted[k + 1] = whole[k];
    assert.equal(same(shifted, whole), false, "planted: sums written a cell off, found");
    // The last half second before the playhead: the rows after 0.25 s, at or before 0.75 s.
    many.setFieldWay("eaten", { stretch: "last", length: 0.5 });
    eaten.key = null;
    await ready(0.75);
    assert.ok(same(eaten.all.data, sums(0.25, 0.75)) && many.address().field.includes("way=eaten;last=0.5"));
    // Close up, one body's scale; from the whole box, every body's together. Planted: the switch at no closeness, found.
    const thinWas = volume.thin;
    volume.thin = thinWater(0.2);
    const closeEnd = volume.eatenEnd();
    volume.thin = thinWater(2);
    assert.deepEqual([closeEnd, volume.eatenEnd()], [eaten.ends.body, eaten.ends.group]);
    assert.ok(thinWater(0.2).near < EATEN.close && !(thinWater(0.2).near < 0), "planted: no closeness ever switches the scale, found");
    volume.thin = thinWas;
    // A body chosen: its own sums apart, on its own scale, the others' on one body's; taken up through the selection's own
    // handler at rest (finding 1 of a review of main at 22af73fce: a choice made with the page paused stood unseen until
    // something else drew), no clock moved and no frame placed, only its own reads waited on: a body chosen, another, the
    // first again, and none, the legend's words with each. The cloud is never taken away for a choice: the state "drawn"
    // and every body's sums and scales held from the moment of the choice, the chosen body's blue on the bodies' middle
    // scale until its own is read (said); the group's and the bodies' scales are not read again (they do not depend on the
    // body chosen), a body's own is read once (a question to the reader for each of the S stretches), and the first chosen
    // again, or none, reads none: the reader asked S + 2, S + 2, 2 and 1 times (the textures' every body's and own sums
    // with each). Planted: the choice not told to the fields; the scales dropped at a choice, as they were, found.
    {
      const settled = async () => {
        for (let k = 0; k < 600 && (eaten.reading || eaten.endsReading); k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
        await new Promise((resolve) => setTimeout(resolve, 0));
      };
      const groupWas = eaten.ends.group, bodyWas = eaten.ends.body, S = eaten.saved.times.length, every = sums(0.25, 0.75);
      const now = () => ({ chosen: fguest.eatenChoice.chosen, own: [...eaten.own.data], end: u.uSpChosenEnd.value, ownEnd: eaten.ends?.own ?? null, status: eaten.state.status, scale: volume.eatenEnd(), said: many.chrome().legend.note.text.find((line) => line.startsWith("The body chosen")) ?? null });
      const shows = many.show, seeks = many.player.seek, cells = run.exchangeCells;
      let placed = 0, asked = 0, plant = null;
      many.show = (...args) => ((placed += 1), shows.apply(many, args));
      many.player.seek = (...args) => ((placed += 1), seeks.apply(many.player, args));
      run.exchangeCells = (...args) => ((asked += 1), cells.apply(run, args));
      const choose = async (id) => {
        plant?.();
        asked = 0;
        many.setSelection(id);
        // At once, before any read is waited on: the cloud drawn, every body's sums and scales held, the blue on a scale.
        const atOnce = { status: eaten.state.status, loading: u.uSpLoading.value, every: same(eaten.all.data, every), held: eaten.ends?.group === groupWas && eaten.ends?.body === bodyWas, blue: u.uSpChosenEnd.value, said: many.chrome().legend.note.text.find((line) => line.startsWith("The body chosen")) ?? null };
        await settled();
        return { ...now(), atOnce, asked, every: same(eaten.all.data, every), held: eaten.ends?.group === groupWas && eaten.ends?.body === bodyWas };
      };
      const [first, second, again, none] = [await choose("spatial:side-by-side:body-0"), await choose("spatial:side-by-side:body-1"), await choose("spatial:side-by-side:body-0"), await choose(null)];
      const told = many.fields.chosenChanged;
      many.fields.chosenChanged = () => {};
      const stale = await choose("spatial:side-by-side:body-2");
      many.fields.chosenChanged = told;
      plant = () => (eaten.scales.clear(), eaten.owns.clear()); // as it was: every scale read again for every choice
      const dropped = await choose("spatial:side-by-side:body-3");
      plant = null;
      many.show = shows;
      many.player.seek = seeks;
      run.exchangeCells = cells;
      const steady = (found) => found.atOnce.status === "drawn" && found.atOnce.loading === 0 && found.atOnce.every && found.atOnce.held && found.every && found.held;
      const own = (found, body) => found.chosen === body && same(found.own, sums(0.25, 0.75, body)) && found.ownEnd > 0 && found.end === found.ownEnd && found.status === "drawn" && found.scale === eaten.ends.body;
      const brief = (found) => JSON.stringify({ ...found, own: undefined });
      assert.ok(steady(first) && own(first, "body-0") && first.atOnce.blue === bodyWas && /^The body chosen, Body 1, is drawn in blue on one body's scale .* while its own is being read/.test(first.atOnce.said ?? "") && /^The body chosen, Body 1, is drawn in blue on its own scale/.test(first.said ?? "") && first.asked === S + 2, brief(first));
      assert.ok(steady(second) && own(second, "body-1") && !same(second.own, first.own) && /^The body chosen, Body 2, is drawn in blue/.test(second.said ?? "") && second.asked === S + 2, brief(second));
      assert.ok(steady(again) && own(again, "body-0") && again.atOnce.blue === first.ownEnd && again.asked === 2, brief(again));
      assert.ok(steady(none) && none.chosen === null && none.own.every((value) => value === 0) && none.end === 0 && none.status === "drawn" && none.scale === (volume.thin.near < EATEN.close ? eaten.ends.body : eaten.ends.group) && none.said === null && none.asked === 1, brief(none));
      assert.equal(placed, 0, "nothing placed the playhead again: the choice alone");
      assert.equal(stale.chosen === "body-2" && own(stale, "body-2"), false, "planted: the choice not told to the fields, found");
      assert.equal(steady(dropped) && dropped.asked === S + 2, false, `planted: the scales dropped at a choice, found (${dropped.atOnce.status}, asked ${dropped.asked} times)`);
      assert.ok(dropped.asked >= S * 33, "as it was, a choice asked the reader for every body's scale again");
    }
    // A run past the read budget (finding 9 of a review of main at 088e53f8e): what the reader answers is looked at
    // before a scale is kept or anything is asked again. A lens of its own, with the view's budget for an exchange set
    // to what the package's larger segment needs, less than the whole run needs. (a) A recent stretch is drawn; the
    // whole run is asked for once and refused; no number is kept as the run's scale: it is kept as unread, with the
    // reader's numbers, and the cloud is drawn against the most met in the pictures drawn so far, which rises with a
    // larger sum (never past the end) and does not fall, said in the legend and under the key. (b) With the store
    // holding nothing of the exchange, as on a run too large to hold, each segment's stretch is read as the playhead
    // comes to it and the one before let go, so that what is kept of the exchange stays within the budget; rows read,
    // drawn and then let go (as another view's read lets go of them) are read again when a body is chosen at rest. (c)
    // The whole run so far, past the budget at the playhead, is not drawn, said with the reader's numbers, and at rest
    // is asked for once, and the page told to draw again not once more, however often it draws. Planted: the rows of
    // the stretch before never let go; a most of 1 kept as the run's, as it was; an unchanged stretch asked for again
    // at each draw, as it was (the page then told to draw again each time); the rest on Eaten alone, as it was, with a
    // read of the field held back past it (the page told to draw again once it ends); each found.
    {
      // The exchange lies in two segments (rows to 0.375 s, rows from 0.5 s): the budget is what the larger needs.
      const bytesOf = (r, from, to) => r.exchangeNeeds("uptake", from, to).resources.reduce((sum, name) => sum + r.store.index.resources[name].byte_length, 0);
      const last = eaten.saved.times[eaten.saved.times.length - 1], budget = bytesOf(run, -0.125, 0.375), whole = bytesOf(run, run.start - 1, last);
      assert.ok(budget >= bytesOf(run, 0.5, 1) && budget < whole && whole === bytesOf(run, run.start - 1, 0.875), JSON.stringify({ budget, whole }));
      const big = await viewOf(path.join(folder, "exchange-many"));
      big.setSelection(null);
      big.setField("level;drawn=volume");
      big.setFieldWay("eaten", { stretch: "last", length: 0.5 });
      const arm = big.arms[0], brun = arm.run, cloudOf = () => big.fields.of(arm)?.eaten;
      for (let k = 0; k < 600 && !cloudOf(); k += 1) {
        big.player.seek(0.125, "at");
        big.show(true);
        if (!cloudOf()) await new Promise((resolve) => setTimeout(resolve, 5));
      }
      const cloud = cloudOf(), bu = big.fields.of(arm).drawings.get("volume").box.uniforms, prepares = brun.prepareExchange, asked = [];
      cloud.budget = budget; // set before its saved times are read: it has asked the reader for nothing yet
      brun.prepareExchange = (...args) => (asked.push(`${args[1]},${args[2]}`), prepares.apply(brun, args));
      const asks = (from, to) => asked.filter((stretch) => stretch === `${from},${to}`).length;
      let before = null;
      // At rest: Eaten, and the field's own reads as the lens says of them (`fields.busy`: its grid's read, its opening
      // row, Eaten's rows and scale). Until 21 December 2026 the rest waited on Eaten alone: a read of the field's grid
      // still under way then told the page to draw again once it ended, once for each draw that had asked for it, and the
      // row at rest below found 1 to 13 where it wants none, under load (`eatenAlone`: planted below).
      const eatenAlone = (time) => big.fields.of(arm).placedAt === time && cloud.state.status !== "loading" && !cloud.reading && !cloud.endsReading;
      const settled = (time) => eatenAlone(time) && !big.fields.busy;
      const rest = async (time, draws = 0, still = settled) => {
        for (let k = 0; k < (draws || 600); k += 1) {
          before?.();
          big.player.seek(time, "at");
          big.show(true);
          if (!draws && still(time)) break;
          await new Promise((resolve) => setTimeout(resolve, 5));
        }
      };
      // The store made to let go of the exchange's rows, but for those its reader keeps (`all`: of those too), as on a
      // run too large to hold; everything else the page reads is left alone.
      const reader = brun.exchanges.get("uptake"), store = brun.store, rowsOf = run.exchangeNeeds("uptake", run.start - 1, last).resources;
      const forget = (all = false) => {
        if (all) reader.held.clear();
        for (const name of rowsOf) if (!reader.held.has(name)) store.release(name);
      };
      const held = () => [...reader.held].reduce((sum, name) => sum + store.index.resources[name].byte_length, 0);
      const most = (from, to) => Math.max(...sums(from, to)), note = () => big.chrome().legend.note.text;
      const refusal = /^the whole run needs \S+ MiB, past the \S+ MiB the page holds of an exchange at a time$/;
      // (a) A recent stretch drawn, the run's scale unread and said, the end the picture's own most, then and later.
      await rest(0.125);
      const early = { status: cloud.state.status, same: same(cloud.all.data, sums(-0.375, 0.125)), unread: cloud.ends?.unread ?? null, kept: cloud.scales.get(cloud.want.shared), end: bu.uSpEatEnd.value, loading: bu.uSpLoading.value };
      assert.ok(early.status === "drawn" && early.same && early.loading === 0 && refusal.test(early.unread ?? "") && early.end === most(-0.375, 0.125), JSON.stringify(early));
      assert.ok(refusal.test(early.kept.unread) && !("group" in early.kept) && !("body" in early.kept), "nothing is kept as the run's scale");
      assert.ok(note().some((line) => line.startsWith("Its scale could not be read from the run (the whole run needs ") && line.includes("so the cloud is drawn against the most met in the pictures drawn so far")), note().join(" | "));
      assert.match(big.fields.legendScale().said, /^From nothing to the most met in the pictures drawn so far: the run's own scale could not be read/);
      assert.match(big.fields.legendScale().ticks[1].text, / so far$/, "the key's own end says that it is the most met so far");
      assert.doesNotMatch(many.fields.legendScale()?.ticks?.[1]?.text ?? "", /so far/, "a scale read whole is not marked so");
      await rest(0.375);
      const later = { status: cloud.state.status, same: same(cloud.all.data, sums(-0.125, 0.375)), end: bu.uSpEatEnd.value, past: [...cloud.all.data].filter((value) => value > bu.uSpEatEnd.value).length, bounded: cloud.bounded };
      assert.ok(later.status === "drawn" && later.same && later.end === most(-0.125, 0.375) && later.end > early.end && later.past === 0 && later.bounded, JSON.stringify({ later, early: early.end }));
      await rest(0.125);
      assert.deepEqual([cloud.state.status, bu.uSpEatEnd.value], ["drawn", later.end], "the end does not fall with a smaller picture");
      assert.equal(asks(brun.start - 1, last), 1, `the whole run asked for once: ${asked.join(" ")}`);
      // (b) Nothing of the exchange in the store: the first segment's stretch read, then the second's, the first let go.
      // Asked of the cloud itself, as a frame does, so that no other read of the page comes first.
      const frame = async (time) => {
        const guest = big.fields.of(arm), choice = { stretch: "last", length: 0.5, chosen: null, member: 0 };
        for (let k = 0; k < 600; k += 1) {
          if (cloud.update(time, guest.epoch, choice).status !== "loading" && !cloud.reading && !cloud.endsReading) break;
          await new Promise((resolve) => setTimeout(resolve, 5));
        }
      };
      forget(true);
      await frame(0.25);
      const first = { status: cloud.state.status, same: same(cloud.all.data, sums(-0.25, 0.25)), held: held(), asked: asks(-0.25, 0.25) };
      forget();
      await frame(1);
      const second = { status: cloud.state.status, same: same(cloud.all.data, sums(0.5, 1)), held: held(), asked: asks(0.5, 1) };
      assert.ok(first.status === "drawn" && first.same && first.held === budget && first.asked === 1 && second.status === "drawn" && second.same && second.held > 0 && second.held <= budget && second.asked === 1, JSON.stringify({ first, second, budget }));
      // Rows read and drawn, then let go as another view's read lets go of them: a body chosen at rest reads them again.
      forget(true);
      const body = "spatial:side-by-side:body-0", chose = { stretch: "last", length: 0.5, chosen: body, member: 0 };
      for (let k = 0; k < 600; k += 1) {
        if (cloud.update(1, big.fields.of(arm).epoch, chose).status !== "loading" && !cloud.reading && !cloud.endsReading) break;
        await new Promise((resolve) => setTimeout(resolve, 5));
      }
      assert.deepEqual([cloud.state.status, asks(0.5, 1), same(cloud.own.data, sums(0.5, 1, body))], ["drawn", 2, true], "rows let go after their picture are read again for a choice at rest");
      // Planted: the rows of the stretch before never let go, found (both segments held, past the budget).
      cloud.bounded = false;
      forget();
      await frame(0.25);
      assert.ok(held() > budget, `planted: the rows of the stretch before never let go, found (${held()} bytes held, a budget of ${budget})`);
      cloud.bounded = true;
      await rest(0.375);
      // Planted: a most of 1 kept as the run's, as it was: no word of it, and sums past the end of the scale, found.
      const keptWas = cloud.scales.get(cloud.want.shared);
      cloud.scales.set(cloud.want.shared, { group: 1, body: 1, bodies: 0 });
      cloud.ends = cloud.endsNow();
      big.show(true);
      const falsely = { unread: cloud.ends.unread ?? null, end: bu.uSpEatEnd.value, said: note().some((line) => line.startsWith("Its scale could not be read")) };
      assert.ok(falsely.unread === null && !falsely.said && falsely.end === 1, `planted: a most of 1 kept as the run's, found (${JSON.stringify(falsely)})`);
      cloud.scales.set(cloud.want.shared, keptWas);
      // (c) The whole run so far, past the budget at the playhead and never held: not drawn, said with the reader's
      // numbers, and at rest asked for once (and the whole run once more, for the scale of this other stretch), however
      // often the page draws.
      // The first segment's rows are never held (let go again before each draw); the second's, about the playhead, the
      // page reads itself to place the frame.
      const wholeWas = asks(brun.start - 1, last), firstRows = run.exchangeNeeds("uptake", -0.125, 0.375).resources;
      const tells = big.guestRead;
      let told = 0; // how often a guest tells the page that something was read: each is a draw the page schedules
      big.guestRead = (...args) => ((told += 1), tells?.apply(big, args));
      const forgetFirst = () => {
        for (const name of firstRows) {
          reader.held.delete(name);
          store.release(name);
        }
      };
      before = forgetFirst;
      big.setFieldWay("eaten", { stretch: "all" });
      await rest(0.875);
      const refused = { status: cloud.state.status, why: cloud.state.why, reason: cloud.state.reason, loading: bu.uSpLoading.value, asked: asks(brun.start - 1, 0.875), whole: asks(brun.start - 1, last) - wholeWas };
      assert.ok(refused.status === "none" && refused.why === "over_budget" && /^The reader could not read it: this stretch needs \S+ MiB, past the \S+ MiB the page holds of an exchange at a time\.$/.test(refused.reason ?? "") && refused.loading === 1 && refused.asked === 1 && refused.whole === 1, JSON.stringify(refused));
      assert.ok(note().some((line) => line.startsWith("Not drawn at this time. The reader could not read it: this stretch needs ")), note().join(" | "));
      const toldWas = told;
      await rest(0.875, 12);
      assert.deepEqual([asks(brun.start - 1, 0.875), asks(brun.start - 1, last) - wholeWas, cloud.state.status, told - toldWas], [1, 1, "none", 0], "at rest, twelve draws ask the reader for nothing more and the page is not told to draw again");
      // Planted: the reader's answer not kept, as it was: an unchanged stretch asked for again at each draw, found.
      before = () => (forgetFirst(), (cloud.asked = null));
      await rest(0.875, 12);
      before = null;
      assert.ok(asks(brun.start - 1, 0.875) >= 3 && told - toldWas >= 2, `planted: an unchanged stretch asked for again at each draw, found (${asks(brun.start - 1, 0.875)} times, the page told to draw again ${told - toldWas} times)`);
      // The rest waits on the field's reads too: the field's saved rows at 0.875 s read again (what its picture holds
      // forgotten), held back at the store (its `delay`) until the third draw, past the moment Eaten alone is at rest
      // (the first). Rested so, twelve draws: the page is not told to draw again. Planted: the rest on Eaten alone, as it
      // was: the field's read ends among the twelve draws, each of which asked for it, and the page is told to draw
      // again, found.
      const water = big.fields.of(arm), shut = new Map();
      store.delay = (name) => shut.get(name)?.promise;
      const fieldRest = async (still) => {
        const wanted = water.source.want(water.epoch, 0.875, "at"), names = brun.fieldNeeds(water.field.field_id, 0.875, { side: "at", level: wanted.level, box: wanted.box }).resources;
        let draws = 0;
        for (const name of names) (store.release(name), shut.set(name, Promise.withResolvers()));
        water.source.forget();
        before = () => (forgetFirst(), (draws += 1) === 3 && names.forEach((name) => (shut.get(name)?.resolve(), shut.delete(name))));
        await rest(0.875, 0, still);
        const rested = draws, toldAt = told;
        await rest(0.875, 12);
        // The count read once the field's read has ended, however late (each draw that asked for it then tells the page).
        for (let k = 0; k < 400 && big.fields.busy; k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
        before = forgetFirst;
        return { rested, told: told - toldAt, field: water.source.state.status, cloud: cloud.state.status };
      };
      const fieldRested = await fieldRest(settled), fieldPlanted = await fieldRest(eatenAlone);
      store.delay = null;
      before = null;
      assert.ok(fieldRested.rested > 3 && fieldRested.told === 0 && fieldRested.field === "drawn" && fieldRested.cloud === "none", JSON.stringify(fieldRested));
      assert.ok(fieldPlanted.rested === 1 && fieldPlanted.told > 0, `planted: the rest on Eaten alone, found (${JSON.stringify(fieldPlanted)})`);
      big.guestRead = tells;
      brun.prepareExchange = prepares;
      big.dispose();
    }
    // Seeking back during a read (finding 9 of the review of 20 December 2026): shown at 0.25 s, a jump to 1 s whose rows
    // are read, and a return at once. A lens of its own, its exchange given simulated sizes of 300 MiB in all, past the
    // view's budget of 256 MiB for one exchange: each segment's rows 150 MiB, so that a stretch is read and the whole run
    // refused, as the reader itself finds from the lengths it reads (the store reads each file at its own length and
    // digest). The rows a jump reads are held back at the store (its `delay`) until let in, so that the order the reads
    // end in is the row's own. Asked of the guests themselves, as each frame does, so that no other read of the page comes
    // first. Each case once with its mend and once with the mend taken out (planted, as it was), which it must catch.
    {
      const lens = await viewOf(path.join(folder, "exchange-many")), arm = lens.arms[0], run = arm.run, store = run.store;
      const MiB = 1048576, A = [-0.25, 0.25], B = [0.5, 1];
      // The simulated sizes: in the lengths the reader reads (the store's index, but for the store's own reading of a
      // file), and, where `counted`, in what the store holds past its budget (its own rule: the least lately used let go).
      const real = store.index, names = run.exchangeNeeds("uptake", run.start - 1, run.end).resources, sizes = new Map(names.map((name) => [name, (300 * MiB) / names.length]));
      const simulated = { ...real, resources: { ...real.resources } };
      for (const [name, bytes] of sizes) simulated.resources[name] = { ...real.resources[name], byte_length: bytes };
      const reads = store.read, evicts = store.evict, sizeOf = (name) => sizes.get(name) ?? store.resources.get(name).buffer.byteLength;
      store.index = simulated;
      store.read = function (...args) {
        this.index = real;
        try {
          return reads.apply(this, args);
        } finally {
          this.index = simulated;
        }
      };
      const counted = function (keep = new Set()) {
        let bytes = [...this.resources.keys()].reduce((sum, name) => sum + sizeOf(name), 0);
        for (const [name] of [...this.resources].filter(([name]) => !keep.has(name) && !this.pinned.has(name)).sort((a, b) => a[1].used - b[1].used)) {
          if (bytes <= this.budget) break;
          bytes -= sizeOf(name);
          this.release(name);
        }
      };
      const shut = new Map();
      store.delay = (name) => shut.get(name)?.promise;
      const hold = (list) => list.forEach((name) => (store.release(name), shut.set(name, Promise.withResolvers())));
      const letIn = (list) => list.forEach((name) => (shut.get(name)?.resolve(), shut.delete(name)));
      const until = async (done) => {
        for (let k = 0; k < 400 && !done(); k += 1) await pause(5);
      };
      assert.ok(names.length === 2 && run.exchangeNeeds("uptake", ...A).resources.length === 1 && run.exchangeNeeds("uptake", ...B).resources.length === 1, JSON.stringify(names));
      const [rowsA] = run.exchangeNeeds("uptake", ...A).resources, [rowsB] = run.exchangeNeeds("uptake", ...B).resources;
      // (a) Eaten, as recorded, over the last 0.5 s. The plain return: the jump's read ends after the return, the store
      // counting its own bytes (the original stretch's rows still held). The two reads ending out of order: the playhead's
      // rows at 0.25 s let go before the return and read again by the page's own read (RunView.prepare), asked after the
      // jump's and ending before it; the store counting the simulated sizes, so that the jump's read, ending last, lets go
      // of them again (150 + 150 MiB past 256). Then 12 updates at 0.25 s: the picture the original stretch's sums, with
      // no look of loading. Planted: the state of the want being read said for the stretch the textures hold, as it was.
      lens.setSelection(null);
      lens.setField("level;drawn=volume");
      lens.setFieldWay("eaten", { stretch: "last", length: 0.5 });
      const fguest = () => lens.fields.of(arm);
      for (let k = 0; k < 600; k += 1) {
        lens.player.seek(0.25, "at");
        lens.show(true);
        const cloud = fguest()?.eaten;
        if (cloud && fguest().placedAt === 0.25 && cloud.state.status === "drawn" && !cloud.reading && !cloud.endsReading) break;
        await pause(5);
      }
      const guest = fguest(), cloud = guest.eaten, u = guest.drawings.get("volume").box.uniforms;
      assert.ok(cloud.bounded && /^the whole run needs 300 MiB, past the 256 MiB/.test(cloud.ends?.unread ?? ""), JSON.stringify(cloud.ends));
      const frame = (time) => ((guest.placedAt = time), guest.takeEaten(), cloud.state.status);
      const original = new Float32Array(cloud.all.data.length);
      for (const [k, cell] of run.exchangeCells("uptake", ...A).cells.entries()) original[cell] += run.exchangeCells("uptake", ...A).amounts[k];
      const seekBack = async (order, planted) => {
        if (planted) Object.defineProperty(cloud, "shown", { configurable: true, get: () => cloud.state, set: () => {} });
        cloud.key = null;
        await until(() => frame(0.25) === "drawn" && !cloud.reading);
        store.evict = order === "out of order" ? counted : evicts;
        hold([rowsB]);
        const jumped = frame(1);
        if (order === "out of order") hold([rowsA]);
        const returned = frame(0.25);
        if (order === "out of order") {
          const own = run.prepare(0.25, { side: "at" });
          letIn([rowsA]);
          await own;
        }
        const reading = Boolean(cloud.reading);
        letIn([rowsB]);
        await until(() => !cloud.reading);
        const held = run.exchangeCells("uptake", ...A).status;
        let loading = 0, look = 0;
        for (let k = 0; k < 12; k += 1) {
          if (frame(0.25) === "loading") loading += 1;
          if (u.uSpLoading.value === 1) look += 1;
          await pause(5);
        }
        const found = { jumped, returned, reading, held, loading, look, picture: same(cloud.all.data, original), status: cloud.state.status };
        store.evict = evicts;
        if (planted) (delete cloud.shown, (cloud.shown = null));
        return found;
      };
      const plain = await seekBack("plain"), crossed = await seekBack("out of order");
      const plainPlanted = await seekBack("plain", true), crossedPlanted = await seekBack("out of order", true);
      assert.ok(plain.jumped === "loading" && plain.returned === "drawn" && plain.reading && plain.held === "summed" && plain.loading === 0 && plain.look === 0 && plain.picture && plain.status === "drawn", JSON.stringify(plain));
      assert.ok(crossed.jumped === "loading" && crossed.returned === "drawn" && crossed.reading && crossed.held === "loading" && crossed.loading === 0 && crossed.look === 0 && crossed.picture && crossed.status === "drawn", JSON.stringify(crossed));
      assert.ok(plainPlanted.held === "summed" && plainPlanted.loading === 12 && plainPlanted.look === 12, `planted: the state of the want being read said for the stretch held, found (${JSON.stringify(plainPlanted)})`);
      assert.ok(crossedPlanted.loading === 12 && crossedPlanted.look === 12, `planted, the reads out of order: found (${JSON.stringify(crossedPlanted)})`);
      lens.setField(null);
      // (b) The exchange's marks over the last 0.5 s, and a body's card's total (ExchangeChoice.cardFor, its element a
      // stand-in: no document in Node). The marks' read stopped and its own want come back: shown at 0.25 s with its read
      // under way, a jump to 1 s (the read stopped, 1 s to follow), a return at once; the stopped read ends with 0.25 s's
      // rows held, and the page is told to draw again with nothing of 1 s read (its rows still held back), and draws
      // 0.25 s. The plain return: the marks drawn at once, and the card's total said again, never the "being read" of 1 s,
      // over 12 updates. Planted: the stopped read's want taken as being read, 1 s read after it and the page told
      // nothing meanwhile; the key of the total said before kept while the words say "being read" (each as it was).
      lens.setExchange("uptake;last=0.5");
      const choice = lens.exchanges, marks = choice.of(arm), toldMarks = marks.onRead, prepareExchange = run.prepareExchange;
      const placeMarks = (time) => (marks.asks(time, "at", new Set()), marks.place(time, "at", [0, 0, 0], arm.scene), choice.sayTotals(), marks.state.status);
      await until(() => choice.ends && !choice.reading && placeMarks(0) !== "loading" && !marks.reading);
      const stopped = async (planted) => {
        let told = 0;
        const asked = [];
        if (planted) marks.request = function (want) {
          return this.reading?.key === want.key ? this.reading.promise : Object.getPrototypeOf(this).request.call(this, want);
        };
        hold([rowsA, rowsB]);
        marks.key = null; // what the marks hold forgotten, so that 0.25 s is read
        placeMarks(0.25);
        await until(() => store.loading.has(rowsA));
        placeMarks(1);
        const later = marks.after?.key;
        placeMarks(0.25);
        marks.onRead = () => (told += 1);
        run.prepareExchange = (...args) => (asked.push(args[2]), prepareExchange.apply(run, args));
        letIn([rowsA]);
        // The stopped read has ended: told to draw again, or the read of 1 s begun after it (its rows held back).
        const held = () => run.exchangeCells("uptake", ...A).status === "summed";
        await until(() => held() && (told > 0 || marks.reading?.key === later));
        await pause(5);
        const found = { held: held(), told, later: asked.filter((one) => one === 1).length };
        letIn([rowsB]);
        await until(() => !marks.reading);
        marks.onRead = toldMarks;
        run.prepareExchange = prepareExchange;
        delete marks.request;
        found.drawn = placeMarks(0.25);
        return found;
      };
      const marksMended = await stopped(false), marksPlanted = await stopped(true);
      assert.ok(marksMended.held && marksMended.told > 0 && marksMended.later === 0 && marksMended.drawn === "drawn", JSON.stringify(marksMended));
      assert.ok(marksPlanted.held && marksPlanted.told === 0 && marksPlanted.later === 1, `planted: the marks' stopped read's want taken as being read, found (${JSON.stringify(marksPlanted)})`);
      const element = { className: "", textContent: "", dataset: {}, isConnected: true, setAttribute: () => {} };
      lens.document = { createElement: () => element };
      choice.cardFor(arm, "body-0");
      delete lens.document;
      const total = run.exchangeTotals("uptake", ...A, { entity: "body-0" }), said = () => !/being read/.test(element.textContent) && element.dataset.total === String(total.total);
      const sayTotal = choice.sayTotal;
      const card = async (planted) => {
        if (planted)
          choice.sayTotal = function (held) {
            const was = held.key;
            sayTotal.call(this, held);
            if (held.key === null && /being read/.test(held.element.textContent)) held.key = was;
          };
        await until(() => placeMarks(0.25) === "drawn" && !marks.reading && said());
        hold([rowsB]);
        const jumped = (placeMarks(1), element.textContent);
        const returned = placeMarks(0.25);
        letIn([rowsB]);
        await until(() => !marks.reading);
        let reading = 0;
        for (let k = 0; k < 12; k += 1) {
          if (placeMarks(0.25) === "loading" || /being read/.test(element.textContent)) reading += 1;
          await pause(5);
        }
        delete choice.sayTotal;
        return { jumped, returned, reading, said: said(), text: element.textContent };
      };
      const cardMended = await card(false), cardPlanted = await card(true);
      assert.ok(/being read/.test(cardMended.jumped) && cardMended.returned === "drawn" && cardMended.reading === 0 && cardMended.said, JSON.stringify(cardMended));
      assert.ok(cardPlanted.reading === 12 && /being read/.test(cardPlanted.text), `planted: the key of the total said before kept while the words say "being read", found (${JSON.stringify(cardPlanted)})`);
      store.index = real;
      store.read = reads;
      store.delay = null;
      lens.dispose();
    }
    many.setSelection(null);
    many.setFieldWay(null);
    many.show(true);
    assert.equal(many.fields.of(fieldArm).drawings.get("volume").box.uniforms.uSpWay.value, 0, "water again");
  }
  many.dispose();
  // Eaten of a field that lists members, and where its values stand (findings 2 and 3 of a review of main at 22af73fce),
  // on the fixture field-exchange with a sphere drawn (tools/lib/spatial_test_packages.py, field-exchange-drawn; the
  // fixture records no shape, and the view draws no field where none is). Opened as a link names it, member m1 over the
  // whole run at 1 s: every node the reader's own sum of m1, its scale m1's, the legend's words and the address m1's; m0's
  // sums another's. The value at a known node of the node grid (two-levels, node 28 at [20, -10, 0] nm) and at a known
  // cell's middle of the cell grid (level), by the volume's own uniforms through the sampler's rule on the processor
  // (eatenAt, the rule the shader's spEatAt is written with), each the reader's own. Planted: the member left out of the
  // reader's questions, found by m1's sums; the cells' half step put on the node grid, found at node 28 (0.5, not 2.5).
  {
    writeTestPackages(ROOT, ["field-exchange-drawn"], fixtures, folder);
    const drawn = await viewOf(path.join(folder, "field-exchange-drawn"));
    const arm = drawn.arms.find((one) => one.run.id === "taken"), run = arm.run, guestNow = () => drawn.fields.of(arm);
    const at = async (address) => {
      drawn.setField(address);
      for (let k = 0; k < 600; k += 1) {
        drawn.player.seek(1, "at");
        drawn.show(true);
        const e = guestNow()?.eaten;
        if (e?.state.status === "drawn" && !e.endsReading && !e.reading) break;
        await pause(5);
      }
      return guestNow();
    };
    const alike = (a, b) => a.length === b.length && Array.prototype.every.call(a, (value, k) => Math.abs(value - b[k]) <= 1e-6 * Math.max(1, Math.abs(b[k])));
    const summed = (track, cells, member = 0) => {
      const found = run.exchangeCells(track, run.start - 1, 1, { member }), out = new Float32Array(cells);
      for (let k = 0; k < found.cells.length; k += 1) out[found.cells[k]] += found.amounts[k];
      return out;
    };
    const guest = await at("two-levels;drawn=volume;member=m1;way=eaten;stretch=all"), e = guest.eaten, u = guest.drawings.get("volume").box.uniforms;
    const m0 = summed("two-levels-exchange", e.all.data.length, 0), m1 = summed("two-levels-exchange", e.all.data.length, 1);
    assert.ok(guest.eatenChoice.member === 1 && alike(e.all.data, m1) && e.ends.group === Math.max(...m1) && Math.max(...m1) === 2.5, JSON.stringify({ member: guest.eatenChoice.member, ends: e.ends, most: Math.max(...e.all.data) }));
    assert.ok(!alike(m0, m1) && Math.max(...m0) === 1.25 && m1.reduce((a, b) => a + b, 0) === 32 && m0.reduce((a, b) => a + b, 0) === 16, "m0's sums another's");
    assert.ok(drawn.chrome().legend.note.text.some((line) => line.includes("“What body-0 gave to the two levels”, of “Second”")) && drawn.fields.legendScale()?.label.includes(", of “Second”") && /member=m1/.test(drawn.address().field), JSON.stringify(drawn.fields.legendScale()));
    {
      const cells = run.exchangeCells;
      run.exchangeCells = (track, from, to, options = {}) => cells.call(run, track, from, to, { entity: options.entity ?? null });
      e.key = null;
      guest.takeEaten();
      const blind = [...e.all.data];
      run.exchangeCells = cells;
      e.key = null;
      guest.takeEaten();
      assert.ok(!alike(blind, m1) && alike(blind, m0) && alike(e.all.data, m1), "planted: the member left out of the reader's questions, found");
    }
    // Node 28, (3, 1, 1), at [20, -10, 0] nm: the shader's rule, by the volume's own uniforms, gives the reader's own sum.
    const base = guest.base, rule = () => ({ low: u.uSpEatLow.value.toArray(), step: u.uSpEatStep.value.toArray(), size: u.uSpEatSize.value.toArray(), half: u.uSpEatHalf.value });
    const node = [20, -10, 0].map((c, a) => c - base[a]);
    assert.ok(VOLUME_FRAGMENT.includes("vec3 m = (p - uSpEatLow) / uSpEatStep - uSpEatHalf;"), "the shader's spEatAt takes the offset the processor's rule does");
    assert.deepEqual([guest.epoch.grid.values_at, u.uSpEatHalf.value, valueOffset(guest.epoch.grid), m1[28], eatenAt(e.all.data, rule(), node)], ["node", 0, 0, 2.5, 2.5]);
    u.uSpEatHalf.value = 0.5;
    const off = eatenAt(e.all.data, rule(), node);
    u.uSpEatHalf.value = 0;
    assert.ok(Math.abs(off - 2.5) > 1, `planted: the cells' half step on the node grid, found (${off})`);
    // A cell's middle on the cell grid (level, 10 by 7 by 5 cells of 10 nm from [-50, -35, -25] nm): the cell that took most.
    const cellGuest = await at("level;drawn=volume;way=eaten;stretch=all"), ce = cellGuest.eaten, cu = cellGuest.drawings.get("volume").box.uniforms, grid = cellGuest.epoch.grid;
    const level = summed("level-exchange", ce.all.data.length), cell = level.indexOf(Math.max(...level)), [nx, ny] = grid.shape;
    const middle = [cell % nx, Math.floor(cell / nx) % ny, Math.floor(cell / (nx * ny))].map((i, a) => grid.low[a] + (i + 0.5) * grid.spacing[a] - cellGuest.base[a]);
    const cellRule = { low: cu.uSpEatLow.value.toArray(), step: cu.uSpEatStep.value.toArray(), size: cu.uSpEatSize.value.toArray(), half: cu.uSpEatHalf.value };
    assert.ok(grid.values_at === "cell" && cellRule.half === 0.5 && level[cell] > 0 && Math.abs(eatenAt(ce.all.data, cellRule, middle) - level[cell]) <= 1e-6 * level[cell], JSON.stringify({ cell, value: level[cell], drawn: eatenAt(ce.all.data, cellRule, middle), half: cellRule.half }));
    drawn.dispose();
  }
});

// A frame's touch of the reader (VIEWER_AND_PACKAGER.md, sections 18.23 and 18.25): the view asks the reader's touchAll,
// which touches again only where the chunks about the time changed. Three packages packed into small chunks (so that a
// time stands near a chunk's edge often): rods-many, bodies-in-medium (its field's domain, a track of two segments) and
// the driven shaft (a segment that ends in a left limit), each swept through every saved time, the middle after it and
// just before the next, on each side, forwards and back, each time read first: what the view needs and keeps is the
// whole touch's at every one. Then a resource let go asks again, and a touch planted to keep without looking (the
// reader's touchAll given back its last keep) is found by the never-draw rule; a key planted that never changes (the
// reader's touchKey) is found by the sweep. About 10 s (three packages packed, about 4,600 touches compared).
test("a frame's touch of the reader: asked again only where the chunks about the time changed, what it keeps the whole touch's, and never a frame placed from rows let go (planted: a touch that does not look again)", async () => {
  const rods = path.join(scratch, "rods");
  if (!existsSync(path.join(rods, "rods-many"))) writeTestPackages(ROOT, ["rods-many"], fixtures, rods);
  const wholeOf = (run) => (at, side) => {
    const needs = new Set(), keep = new Set();
    for (const id of run.tracks.keys()) run.touch(id, at, side, needs, keep);
    for (const domain of run.domains.values()) domain.touch(at, side, needs, keep);
    return { needs, keep };
  };
  const sorted = (set) => [...set].sort();
  const small = path.join(scratch, "small-chunks"), sparedAll = [];
  for (const [name, target] of [["rods-many", 65536], ["bodies-in-medium", 4096], ["driven-shaft", 1024]]) {
    if (!existsSync(path.join(small, name))) assert.equal(python(path.join(ROOT, "tools", "pack_replay.py"), path.join(fixtures, name), path.join(small, name), "--target", String(target)).status, 0);
    const view = await viewOf(path.join(small, name));
    const one = view.arms[0], run = one.run, whole = wholeOf(run);
    // Every saved time of every stream, and the middle between each two.
    const saved = new Set();
    for (const stream of run.streams.values()) for (const segment of stream.segments) {
      const chunks = run.store.descriptor(segment.timeId).chunks;
      for (const k of chunks.keys()) {
        await run.store.read(chunks[k].resource);
        for (const time of run.store.chunk(segment.timeId, k)) saved.add(time);
      }
    }
    // On each side, a saved time, then the middle after it, then the next saved time: the view's last touch is the time
    // before's, so that a time on a saved row and one between it and the next follow each other.
    const ordered = [...saved].sort((a, b) => a - b), places = [];
    for (const side of ["at", "before"]) {
      for (let k = 0; k < ordered.length; k += 1) {
        places.push([ordered[k], side]);
        if (k + 1 < ordered.length) places.push([(ordered[k] + ordered[k + 1]) / 2, side], [ordered[k] + 0.999 * (ordered[k + 1] - ordered[k]), side]);
      }
    }
    const chunked = Object.values(run.store.index.arrays).filter((array) => array.chunks.length > 1).length;
    assert.ok(chunked > 0 && ordered.length > 8, `${name}: ${chunked} arrays of more than one chunk, ${ordered.length} saved times`);
    let spared = view.touchesSpared ?? 0;
    const differ = [];
    for (const [at, side] of [...places, ...[...places].reverse()]) {
      await run.prepare(at, { side });
      const mine = view.touched(one, at, side), all = whole(at, side);
      if (JSON.stringify([sorted(mine.needs), sorted(mine.keep)]) !== JSON.stringify([sorted(all.needs), sorted(all.keep)])) differ.push({ at, side, mine: [mine.needs.size, mine.keep.size], all: [all.needs.size, all.keep.size] });
    }
    spared = (view.touchesSpared ?? 0) - spared;
    assert.deepEqual(differ.slice(0, 4), [], `${name}: ${differ.length} of ${2 * places.length} times differ`);
    sparedAll.push(`${name}: ${spared} of ${2 * places.length}`);
    if (name === "rods-many") {
      // Planted: a key that never changes (the reader's touchKey giving one array whatever the time): the chunks of the
      // time before are kept at every time, and the sweep finds it.
      const fixed = new Float64Array(1), realKey = run.touchKey;
      run.touchKey = () => fixed;
      let planted = 0;
      for (const [at, side] of places) {
        await run.prepare(at, { side });
        const mine = view.touched(one, at, side), all = whole(at, side);
        if (JSON.stringify(sorted(mine.keep)) !== JSON.stringify(sorted(all.keep))) planted += 1;
      }
      run.touchKey = realKey;
      run.touchedLast = null;
      assert.ok(planted > 0, "planted: a key that never changes is found");
    }
    view.dispose();
  }
  // Spared where a chunk holds more than a row or two (rods-many's); bodies-in-medium's and the shaft's chunks, this small,
  // hold one row or two, and a time on the next row reads another chunk.
  assert.ok(/^rods-many: [1-9]/.test(sparedAll[0]), sparedAll.join("; "));
  const lens = await viewOf(path.join(rods, "rods-many"));
  const arm = lens.arms[0], run = arm.run, whole = wholeOf(run);
  // A resource kept, let go meanwhile by another read's eviction (the budget set to nothing): the view asks the reader
  // again, and says the resource is needed; it is never taken for read.
  const at = run.start + 0.5 * (run.end - run.start);
  await run.prepare(at);
  lens.touched(arm, at, "at");
  assert.ok(lens.touched(arm, at, "at").needs.size === 0, "kept and read");
  const budget = run.store.budget;
  run.store.budget = 0;
  run.store.evict(new Set());
  run.store.budget = budget;
  const after = lens.touched(arm, at, "at");
  assert.ok(after.needs.size > 0 && JSON.stringify(sorted(after.needs)) === JSON.stringify(sorted(whole(at, "at").needs)), JSON.stringify([...after.needs].slice(0, 3)));
  // Planted: a touch that keeps what it kept without looking again (neither where the time stands nor whether what it kept
  // is still read: the reader's touchAll giving back its last keep): its kept rows let go, it asks for nothing, and the
  // rule finds the frame it would place from them.
  await run.prepare(at);
  lens.player.seek(at, "at");
  lens.show(true);
  assert.deepEqual(NEVER.placedFromLetGo(lens), []);
  const kept = lens.touched(arm, at, "at").keep, realTouchAll = run.touchAll;
  run.touchAll = function (time, side, needs, keep, slot) {
    if (!this.touchedLast) return realTouchAll.call(this, time, side, needs, keep, slot);
    for (const name of this.touchedLast.keep) keep.add(name);
    return true;
  };
  for (const name of kept) run.store.release(name);
  const planted = lens.touched(arm, at, "at");
  run.touchAll = realTouchAll;
  assert.equal(planted.needs.size, 0, "the planted view asks for nothing");
  lens.shown = { time: at, side: "at" };
  assert.ok(NEVER.placedFromLetGo(lens).length > 0, "and the frame it would place is found placed from rows let go");
  // The view as it is: asks again.
  assert.ok(lens.touched(arm, at, "at").needs.size > 0);
  lens.dispose();
});

// The reader's calls the view takes in its third speed round (VIEWER_AND_PACKAGER.md, section 18.25), each held by a
// never-draw rule with its fault planted: each body's life compared with its span (lifeSpans) at every saved time, each
// birth and death and between, on both sides (planted: a death a step late); every body's trail read at once
// (readPlacesMany) and each its own (planted: two bodies' places swapped); each run opened with its evidence read later,
// the check's words saying it is being read until it is, and failed where its read failed (planted: a check said sound
// while it is read); and no page passing a keep (planted: one that does). And the members of a population (the reader's
// further round): each member's life by its population's spans (memberSpans once a population a placing, memberRow again
// only where the spans change, memberAliveIn), no run.alive asked of a member while placing (planted: a birth a step
// late; a member's row kept across a change of the table in force), and the members' trails in one read, each its own
// (planted: two members' places swapped). About a second (1.1 s with the members, on two loaded processors).
test("the reader's calls the view takes: lives by their spans, members' by their population's, every trail in one read and each its own, the evidence read later and said so, and no keep passed but the public page's (planted: a death and a member's birth a step late, a member's row kept across tables, two trails swapped, sound said too soon, a keep on the unlisted page, a keep given on every page)", async () => {
  // Lives: the fixture lives, each entity at every saved time of its run, at each birth and death and just before.
  const lens = await viewOf(path.join(packages, "lives"));
  const arm = lens.arms[0], run = arm.run, scene = arm.scene;
  const times = new Set([run.start, run.end]);
  for (const id of run.entities.keys()) {
    const life = run.read?.lives?.get(id);
    for (const time of [life?.birth_s, life?.death_s]) if (Number.isFinite(time)) for (const at of [time - 1 / 1024, time, time + 1 / 1024]) if (at >= run.start && at <= run.end) times.add(at);
  }
  for (let k = 0; k <= 16; k += 1) times.add(run.start + (k * (run.end - run.start)) / 16);
  const placeAt = async (at, side) => {
    lens.player.seek(at, side);
    await Promise.all(lens.arms.map((one) => one.run.prepare(lens.timeOf(one), { side })));
    lens.show(true);
  };
  const wrong = [];
  for (const at of [...times].sort((a, b) => a - b)) for (const side of ["at", "before"]) {
    await placeAt(at, side);
    wrong.push(...NEVER.lifeWrong(lens));
  }
  assert.deepEqual(wrong, []);
  assert.ok(scene.spans && [...scene.lifeOf].some((k) => k >= 0), "the scene's lives are its spans'");
  // Planted: a death a step late (the span of the entity that dies first, a 1/512 s more): just after its death it is
  // drawn alive, and the rule finds it.
  const spans = scene.spans, dying = [...spans.death.keys()].filter((k) => Number.isFinite(spans.death[k]) && spans.death[k] < run.end).sort((a, b) => spans.death[a] - spans.death[b])[0];
  assert.ok(dying !== undefined, "an entity dies inside the run");
  const death = spans.death[dying];
  spans.death[dying] = death + 1 / 512;
  await placeAt(death + 1 / 1024, "at");
  const planted = NEVER.lifeWrong(lens);
  spans.death[dying] = death;
  assert.ok(planted.length > 0, "planted: a death a step late is found");
  await placeAt(death + 1 / 1024, "at");
  assert.deepEqual(NEVER.lifeWrong(lens), []);
  lens.dispose();

  // Members: the fixture populations, whose shapes stand on two members of its population (bodies:4, there throughout;
  // bodies:13, in no table before 0.5 s and born there), its table in force changing at 0.5 s. At every saved time, each
  // birth, death and epoch's edge and a step either side, on both sides, each member drawn exactly where run.alive says;
  // while placing, no run.alive asked of a member and memberSpans once a population a placing.
  const crowd = await viewOf(path.join(packages, "populations"));
  const crowdRun = crowd.arms[0].run, crowdScene = crowd.arms[0].scene, population = [...crowdRun.populations.keys()][0];
  const memberShapes = crowdScene.shapes.filter((shape, i) => !crowdScene.kinds[i].crowd && memberParts(shape.entity_id)?.[0] === population).map((shape) => shape.entity_id);
  assert.deepEqual(memberShapes.sort(), ["bodies:13", "bodies:4"]);
  const crowdTimes = new Set([crowdRun.start, crowdRun.end]);
  for (const epoch of crowdRun.populations.get(population).epochs) {
    await crowdRun.prepare(epoch.start_s);
    const spans = crowdRun.memberSpans(population, epoch.start_s, "at");
    for (const time of [epoch.start_s, ...spans.birth, ...spans.death]) if (Number.isFinite(time)) for (const at of [time - 1 / 1024, time, time + 1 / 1024]) if (at >= crowdRun.start && at <= crowdRun.end) crowdTimes.add(at);
  }
  for (let k = 0; k <= 16; k += 1) crowdTimes.add(crowdRun.start + (k * (crowdRun.end - crowdRun.start)) / 16);
  const asked = { alive: 0, spans: 0, placings: 0 }, realAlive = crowdRun.alive, realSpans = crowdRun.memberSpans;
  let placing = false;
  crowdRun.alive = function (...args) { if (placing) asked.alive += 1; return realAlive.apply(this, args); };
  crowdRun.memberSpans = function (...args) { if (placing) asked.spans += 1; return realSpans.apply(this, args); };
  const placeCrowd = async (at, side) => {
    crowd.player.seek(at, side);
    await crowdRun.prepare(crowd.timeOf(crowd.arms[0]), { side });
    placing = true;
    asked.placings += 1;
    crowd.show(true);
    placing = false;
  };
  const crowdWrong = [];
  for (const at of [...crowdTimes].sort((a, b) => a - b)) for (const side of ["at", "before"]) {
    await placeCrowd(at, side);
    crowdWrong.push(...NEVER.lifeWrong(crowd));
  }
  assert.deepEqual(crowdWrong, []);
  assert.ok(asked.alive === 0 && asked.spans > 0 && asked.spans <= asked.placings, JSON.stringify(asked));
  // Planted: bodies:13's birth a step late in the spans the scene reads (a copy of each table's, made once for it): just
  // after its birth it is not drawn, though alive, and the rule finds it.
  const late = new WeakMap();
  crowdRun.memberSpans = function (...args) {
    const spans = realSpans.apply(this, args);
    if (!spans) return spans;
    if (!late.has(spans)) {
      const birth = Float64Array.from(spans.birth), row = memberRow(spans, "bodies:13");
      if (row >= 0) birth[row] += 1 / 512;
      late.set(spans, Object.freeze({ ...spans, birth }));
    }
    return late.get(spans);
  };
  await placeCrowd(0.5 + 1 / 1024, "at");
  assert.ok(NEVER.lifeWrong(crowd).some((one) => one.includes("bodies:13")), "planted: a member's birth a step late is found");
  crowdRun.memberSpans = realSpans;
  await placeCrowd(0.5 + 1 / 1024, "at");
  assert.deepEqual(NEVER.lifeWrong(crowd), []);
  // Planted: a member's row kept across a change of the table in force (its row of the second table, where it is born
  // at 0.5 s, used in the first, where no row is its own): at 0.3 s it is drawn, though no table then lists it.
  await placeCrowd(0.75, "at");
  const kept = new Map(crowdScene.memberRowOf);
  crowdScene.memberRowOf = { get: (id) => kept.get(id) && { ...kept.get(id), spans: crowdScene.memberSpansOf.get(memberParts(id)[0]) }, set: () => {} };
  await placeCrowd(0.3, "at");
  const stale = NEVER.lifeWrong(crowd);
  crowdScene.memberRowOf = new Map();
  assert.ok(stale.some((one) => one.includes("bodies:13")), "planted: a member's row kept across tables is found");
  await placeCrowd(0.3, "at");
  assert.deepEqual(NEVER.lifeWrong(crowd), []);
  crowdRun.alive = realAlive;
  // The members' trails, every member's in one read (readPlacesMany, members among the sources), each its own; fewer
  // chunk views than one read a member (readPlaces, one after another). Planted: two members' places swapped: found.
  crowd.setSelection(`spatial:${crowdRun.id}:bodies:4`);
  const memberTrails = async () => {
    crowd.setTrails("whole");
    for (let k = 0; k < 400 && (crowd.trails.busy || ![...crowd.trails.held.values()][0]?.trails); k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
    crowd.show(true);
  };
  const chunk = crowdRun.store.chunk;
  let views = 0;
  crowdRun.store.chunk = function (...args) { views += 1; return chunk.apply(this, args); };
  await memberTrails();
  const together = views;
  const trailMembers = [...crowd.trails.held.values()][0].trails.bodies.map((one) => one.id);
  views = 0;
  for (const id of trailMembers) await readPlaces(crowdRun, sourceOf(crowdRun, id));
  const oneByOne = views;
  crowdRun.store.chunk = chunk;
  assert.ok(trailMembers.length >= 2 && trailMembers.every((id) => memberParts(id)?.[0] === population), JSON.stringify(trailMembers));
  assert.ok(together < oneByOne, JSON.stringify({ together, oneByOne }));
  assert.deepEqual(await NEVER.trailOfAnother(crowd, readPlaces, sourceOf), []);
  const realTrails = crowd.trails.read;
  crowd.trails.read = async function (...args) {
    const out = await realTrails.apply(this, args);
    [out[0].places, out[1].places] = [out[1].places, out[0].places];
    return out;
  };
  crowd.setTrails(null);
  await memberTrails();
  const swappedMembers = await NEVER.trailOfAnother(crowd, readPlaces, sourceOf);
  crowd.trails.read = realTrails;
  assert.ok(swappedMembers.length >= 2, "planted: two members' trails swapped are found");
  crowd.dispose();

  // Every body's trail at once, each its own: exchange-many's 32 bodies, the whole of each.
  const folder = path.join(scratch, "exchange-trails");
  if (!existsSync(path.join(folder, "exchange-many"))) writeTestPackages(ROOT, ["exchange-many"], fixtures, folder);
  const many = await viewOf(path.join(folder, "exchange-many"));
  many.setSelection("spatial:side-by-side:body-5");
  const trailsRead = async () => {
    many.setTrails("whole");
    for (let k = 0; k < 400 && (many.trails.busy || ![...many.trails.held.values()][0]?.trails); k += 1) await new Promise((resolve) => setTimeout(resolve, 5));
    many.show(true);
  };
  await trailsRead();
  assert.equal([...many.trails.held.values()][0].trails.bodies.length, 32);
  assert.deepEqual(await NEVER.trailOfAnother(many, readPlaces, sourceOf), []);
  // Planted: the read at once given back with two bodies' places swapped (the sources' order lost): found.
  const realRead = many.trails.read;
  many.trails.read = async function (...args) {
    const out = await realRead.apply(this, args);
    [out[0].places, out[1].places] = [out[1].places, out[0].places];
    return out;
  };
  many.setTrails(null);
  await trailsRead();
  const swapped = await NEVER.trailOfAnother(many, readPlaces, sourceOf);
  many.trails.read = realRead;
  assert.ok(swapped.length >= 2, "planted: two trails swapped are found");
  many.dispose();

  // The evidence read later: the driven shaft's runs opened by the view with it left for later, the check's words (a page's
  // stage stood in, its entries as the check makes them) saying it is being read until it is read, then not.
  const shaft = await viewOf(path.join(packages, "driven-shaft"));
  assert.ok(shaft.arms.length > 0 && shaft.arms.every((one) => one.run.evidenceState === "later"), JSON.stringify(shaft.arms.map((one) => one.run.evidenceState)));
  shaft.stage = {};
  for (const one of shaft.arms) shaft.checks.entries.set(one.run, { run: one.run, token: shaft.checks.token, state: "checking", check: null, settled: false });
  assert.deepEqual(NEVER.evidenceSaidWrong(shaft), []);
  assert.match(shaft.checks.said(shaft.arms[0].run).words, /evidence \(the document its provenance names\) is being read first/);
  // Planted: the check said sound while the evidence is still to be read: found.
  shaft.checks.entries.get(shaft.arms[0].run).state = "sound";
  assert.ok(NEVER.evidenceSaidWrong(shaft).length > 0, "planted: sound said while the evidence is read is found");
  shaft.checks.entries.get(shaft.arms[0].run).state = "checking";
  // Read: the words go on to the check's own; and a read that fails is said failed, never read.
  await shaft.arms[0].run.readEvidence();
  assert.equal(shaft.arms[0].run.evidenceState, "read");
  assert.doesNotMatch(shaft.checks.said(shaft.arms[0].run).words, /evidence/);
  if (shaft.arms[1]) {
    const other = shaft.arms[1].run;
    other.evidenceLater = () => Promise.reject(new Error("a read cut short"));
    await other.readEvidence().catch(() => {});
    Object.assign(shaft.checks.entries.get(other), { state: "error", error: "a read cut short", settled: true });
    assert.equal(other.evidenceState, "failed");
    assert.match(shaft.checks.said(other).words, /evidence \(the document its provenance names\) could not be read \(a read cut short\)/);
    assert.deepEqual(NEVER.evidenceSaidWrong(shaft), []);
  }
  shaft.stage = null;
  shaft.dispose();

  // No page passes a keep but a site's public page: the unlisted page's resolver (src/ui/viewer.js) gives none, and the
  // public page's package is given `keepFor`'s keep alone; planted, each that does otherwise is found (a keep on the unlisted
  // page's resolver, a keep given in pagePackage on every page, and keepFor's own word of the public page taken out).
  const viewer = readFileSync(path.join(ROOT, "src", "ui", "viewer.js"), "utf8");
  assert.ok([...viewer.matchAll(/httpResolver\(/g)].length >= 2);
  assert.deepEqual(NEVER.keepPassed(viewer), []);
  assert.equal(NEVER.keepPassed(viewer.replace("httpResolver(base, { fetch: fetches.fetch })", 'httpResolver(base, { fetch: fetches.fetch, keep: cacheKeep("cells-packages") })')).length, 1);
  assert.equal(NEVER.keepPassed(viewer.replace(", keep = this.keepFor(folder);", ', keep = packageKeep("0".repeat(32));')).length, 1);
  assert.equal(NEVER.keepPassed(viewer.replace('    if (this.pageKind() !== "public") return null;\n    const entry = entryOf(folder, this.files);', "    const entry = entryOf(folder, this.files);")).length, 1);
});

// 32 bodies, each with five turning parts (the check's own rods-many), played: what one drawn frame asks of the reader is
// counted, so that a cost that grows with the bodies, or something read again for each part it carries, cannot come back
// unseen, whatever the machine's load (the lane's measure of 9 December 2026: 815 ms a frame while playing, 21 ms still).
// Every frame is read at once, once a frame (each body's pose once, not once more for each of its parts; each part's
// phase once), each part's angle at most twice more for its sharpness (the saved sample inside the frame's stretch and
// the stretch's end), and the parts' swept forms of one outline share one body of revolution, made once. About 3 s: the package is packed
// (or taken from the test above) and played for 30 frames.
test("32 bodies with five turning parts each, played: a frame reads each body's pose once and each part's angle at most twice, like swept forms are made once and drawn in a few draws", async () => {
  const rods = path.join(scratch, "rods");
  if (!existsSync(path.join(rods, "rods-many"))) writeTestPackages(ROOT, ["rods-many"], fixtures, rods);
  const lens = await viewOf(path.join(rods, "rods-many"));
  const run = lens.arms[0].run, counts = new Map();
  lens.player.seek(0.5, "at");
  for (let k = 0; k < 200; k += 1) {
    await Promise.all(lens.arms.map((arm) => arm.run.prepare(lens.timeOf(arm), { side: "at" })));
    lens.show(true);
    if (!lens.waiting) break;
  }
  // What the view asks, and apart from it what the reader asks of itself to answer it (`inner.`).
  let depth = 0;
  for (const name of ["pose", "frame", "sample", "framesAt", "framesAtOnce", "entitiesAt", "alive", "touch"]) {
    const real = run[name];
    run[name] = function (...args) {
      const key = depth ? `inner.${name}` : name;
      counts.set(key, (counts.get(key) ?? 0) + 1);
      depth += 1;
      try {
        return real.apply(this, args);
      } finally {
        depth -= 1;
      }
    };
  }
  lens.player.playing = true;
  const seen = [];
  for (let k = 1; k <= 30; k += 1) {
    lens.player.time = 0.5 + k / 60;
    counts.clear();
    lens.show();
    seen.push(Object.fromEntries(counts));
  }
  lens.player.playing = false;
  const most = (name) => Math.max(...seen.map((one) => one[name] ?? 0));
  // Every frame of the run read at once (framesAt: the 32 bodies' poses and the 160 parts' phases, each track once), no
  // pose or frame asked alone, by the view or by the reader for it; the parts' angles at most twice, for their sharpness.
  // (Turned on 10 December 2026, the frames' round: it held 32 poses and 64 frames a frame, counted with the reader's own
  // calls among them, each body's frame read once by its pose and each part's composed in the view.)
  // The run's tracks touched by the placing only where the chunks of the rows about the time changed (section 18.23; turned
  // on 11 December 2026: every frame touched every track before), and by the read ahead only once the time ahead has moved
  // on a quarter of a second of play (section 18.11): over 30 frames a sixtieth of a second apart, most frames touch none.
  const touchedFrames = seen.filter((one) => (one.touch ?? 0) > 0).length;
  assert.ok(touchedFrames <= 6 && seen.every((one) => (one.touch ?? 0) === 0 || one.touch >= run.tracks.size), JSON.stringify(seen.map((one) => one.touch ?? 0)));
  assert.deepEqual(NEVER.placedFromLetGo(lens), []);
  // Read in one pass (framesAtOnce, the view's third speed round: no entitiesAt for each phase track), each body's life
  // compared with its span (lifeSpans: no alive asked). Turned on 12 December 2026: framesAt once a frame before, and
  // its 160 entitiesAt, and an alive for every shape.
  assert.deepEqual([most("framesAtOnce"), most("framesAt"), most("entitiesAt") + most("inner.entitiesAt"), most("alive"), most("pose") + most("inner.pose"), most("frame") + most("inner.frame"), most("sample") + most("inner.sample") <= 2 * 160], [1, 0, 0, 0, 0, 0, true], JSON.stringify(seen.slice(0, 3)));
  // The swept forms shown in a few draws: the rings of one size and the bodies of one outline each instanced, not one draw
  // each (640 at 32 rods in two arms before; spatial_swept.js, SweptBatch).
  const scene = lens.arms[0].scene, shown = scene.rings.filter((ring) => ring.mesh.visible).length + scene.bodies.filter((body) => body.batch !== undefined || body.made).length;
  assert.ok(shown > 100 && scene.swept.draws <= 4, JSON.stringify({ shown, draws: scene.swept.draws }));
  const made = lens.arms[0].scene.bodies.filter((body) => body.made);
  assert.deepEqual([made.length, new Set(made.map((body) => body.mesh.geometry.attributes.position)).size], [160, new Set(made.map((body) => JSON.stringify(body.loops))).size]);
  lens.dispose();
});
